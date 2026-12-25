"""Gemini Batch API path for stylization (Google AI Studio & Google Cloud Vertex AI).

Trade-offs vs the sync path (overripe/core/stylize.py):
- **50% cost** at the same quality (both AI Studio Batch and Vertex AI Batch Prediction).
- **Higher rate limits** (dynamic capacity pool without strict interactive RPM caps).
- **Async**, SLO 24h but usually minutes. The CLI blocks on polling unless `overripe batch submit` is used.
- **Not available for Veo** — video generation still uses the sync path.

Backends:
- **Google AI Studio:** uploads inline-base64 JSONL to the Gemini File API and downloads `job.dest.file_name`.
- **Google Cloud Vertex AI:** uploads source frames + `fileData` JSONL to Google Cloud Storage (`gs://`),
  submits a Vertex Batch Prediction job on the model's required location (e.g. `global` for Nano Banana 3),
  and downloads sharded `predictions*.jsonl` results from `job.dest.gcs_uri`.

Batch jobs survive the process that submitted them: the job name is persisted
to `{session_dir}/batch_jobs.json` so a re-invocation with the same
`--session_id` can pick up an in-flight job instead of resubmitting.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import os
import re
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

from google import genai
from google.genai import types
from PIL import Image

from overripe.core.config import atomic_write_json
from overripe.core.models import FrameInfo, QuotaExceededError, UsageMetrics
from overripe.core.catalog import (
    api_model_and_image_size,
    model_cache_slug,
    supports_sampling_params,
)
from overripe.core.client import client_for_model, is_vertex_client
from overripe.core.vertex_guard import (
    ClientRefresher,
    OAUTH_REFRESH_INTERVAL_SEC,
    VERTEX_BATCH_MAX_ROW_BYTES,
    check_disk_space,
    compact_image_for_batch,
    is_auth_error,
    save_image_bytes,
    validate_batch_jsonl_row_sizes,
    validate_nb3_params,
)

REGISTRY_FILENAME = "batch_jobs.json"

# Terminal Batch API states. Mirrors Google's documented enum.
_TERMINAL_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
}


class BatchJobFailed(Exception):
    """Raised when a batch job reaches a non-success terminal state."""


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def _registry_path(session_dir: str) -> str:
    return os.path.join(session_dir, REGISTRY_FILENAME)


def load_registry(session_dir: str) -> Dict[str, Dict[str, Any]]:
    path = _registry_path(session_dir)
    if not os.path.exists(path):
        return {}
    with open(path, "r") as f:
        return json.load(f)


def save_registry(session_dir: str, registry: Dict[str, Dict[str, Any]]) -> None:
    atomic_write_json(_registry_path(session_dir), registry)


def compute_batch_key(model_id: str, stylize_items: List[Dict]) -> str:
    """Stable key for a batch: model + sorted frame paths. Re-submitting the
    same set of frames under the same model will hit the same registry entry."""
    h = hashlib.md5()
    h.update(model_id.encode())
    for item in sorted(stylize_items, key=lambda x: x["key"]):
        h.update(item["key"].encode())
        h.update(item["frame_path"].encode())
        h.update(item["prompt"].encode())
    return f"{model_id}:{h.hexdigest()[:12]}"


# ---------------------------------------------------------------------------
# GCS helpers (Vertex AI Batch Prediction)
# ---------------------------------------------------------------------------

def resolve_gcs_bucket(client: Any, gcs_bucket: Optional[str] = None) -> Optional[str]:
    """Resolve the GCS bucket name (without gs://) for Vertex AI batch jobs."""
    raw = gcs_bucket or os.getenv("OVERRIPE_GCS_BUCKET")
    if raw:
        cleaned = raw.strip()
        if cleaned.startswith("gs://"):
            cleaned = cleaned[5:]
        return cleaned.strip("/").split("/")[0] or None
    api = getattr(client, "_api_client", None)
    project = getattr(api, "project", None)
    if isinstance(project, str) and project.strip():
        slug = re.sub(r"[^a-z0-9-]+", "-", project.strip().lower()).strip("-")
        return f"overripe-batch-{slug}"
    return None


def _ensure_gcs_bucket(bucket: str, project: Optional[str] = None, location: str = "US") -> None:
    """Ensure gs://<bucket> exists, creating it in `project` if needed."""
    probe = subprocess.run(
        ["gcloud", "storage", "buckets", "describe", f"gs://{bucket}", "--format=value(name)"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if probe.returncode == 0:
        return
    cmd = [
        "gcloud", "storage", "buckets", "create", f"gs://{bucket}",
        f"--location={location}",
        "--uniform-bucket-level-access",
    ]
    if project:
        cmd.append(f"--project={project}")
    logging.info(f"Batch (Vertex): creating GCS bucket gs://{bucket} (location={location})...")
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to create GCS bucket gs://{bucket}: {res.stderr.strip() or res.stdout.strip()}"
        )


def _gcs_upload_file(local_path: str, gcs_uri: str) -> None:
    res = subprocess.run(
        ["gcloud", "storage", "cp", "--quiet", local_path, gcs_uri],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"Failed to upload {local_path} to {gcs_uri}: {res.stderr.strip() or res.stdout.strip()}"
        )


def _gcs_list_jsonl(gcs_prefix: str) -> List[str]:
    prefix = gcs_prefix.rstrip("/")
    res = subprocess.run(
        ["gcloud", "storage", "ls", "-r", f"{prefix}/**"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res.returncode != 0:
        # Fallback to plain ls in case prefix is already a file or flat folder.
        res = subprocess.run(
            ["gcloud", "storage", "ls", prefix],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode != 0:
            raise BatchJobFailed(
                f"Failed to list Vertex batch outputs at {gcs_prefix}: {res.stderr.strip() or res.stdout.strip()}"
            )
    uris = [
        line.strip()
        for line in res.stdout.splitlines()
        if line.strip().startswith("gs://") and line.strip().endswith(".jsonl")
    ]
    return sorted(uris)


def _gcs_read_text(gcs_uri: str) -> str:
    res = subprocess.run(
        ["gcloud", "storage", "cat", gcs_uri],
        capture_output=True,
        timeout=600,
    )
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace").strip()
        raise BatchJobFailed(f"Failed to download Vertex batch output {gcs_uri}: {err}")
    return res.stdout.decode("utf-8")


# ---------------------------------------------------------------------------
# JSONL serialization
# ---------------------------------------------------------------------------

_DIRECT_MIME_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
}


def _prepare_frame_file(frame_path: str, work_dir: str, key: str) -> Tuple[str, str, str]:
    """Ensure a local frame file is in a Gemini-supported format and within Vertex Batch limits.

    Returns (local_path, mime_type, ext).
    """
    ext = os.path.splitext(frame_path)[1].lower()
    mime = _DIRECT_MIME_TYPES.get(ext)
    if mime is not None:
        compact_path, compact_mime, compact_ext = compact_image_for_batch(
            frame_path,
            max_bytes=VERTEX_BATCH_MAX_ROW_BYTES,
            dest_dir=work_dir,
        )
        return str(compact_path), compact_mime, compact_ext

    if ext in (".heic", ".heif"):
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError as e:
            raise RuntimeError("HEIC input requires the `pillow-heif` package.") from e

    os.makedirs(work_dir, exist_ok=True)
    out_path = os.path.join(work_dir, f"{key}.png")
    with Image.open(frame_path) as img:
        img.save(out_path, format="PNG")
    compact_path, compact_mime, compact_ext = compact_image_for_batch(
        out_path,
        max_bytes=VERTEX_BATCH_MAX_ROW_BYTES,
        dest_dir=work_dir,
    )
    return str(compact_path), compact_mime, compact_ext


def _encode_frame_inline(frame_path: str) -> Tuple[str, str]:
    """Return (mime_type, base64_data) for a source image, transcoding formats Gemini cannot read inline."""
    ext = os.path.splitext(frame_path)[1].lower()
    mime = _DIRECT_MIME_TYPES.get(ext)
    if mime is not None:
        with open(frame_path, "rb") as f:
            return mime, base64.b64encode(f.read()).decode("ascii")

    if ext in (".heic", ".heif"):
        try:
            from pillow_heif import register_heif_opener
            register_heif_opener()
        except ImportError as e:
            raise RuntimeError("HEIC input requires the `pillow-heif` package.") from e

    with Image.open(frame_path) as img:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
    return "image/png", base64.b64encode(buf.getvalue()).decode("ascii")


def _build_gen_config(
    temperature: float,
    top_p: float,
    top_k: int,
    *,
    image_size: Optional[str] = None,
    include_sampling_params: bool = True,
    camel_case: bool = False,
) -> Dict[str, Any]:
    gen_cfg: Dict[str, Any] = {
        "responseModalities": ["TEXT", "IMAGE"],
    }
    if include_sampling_params:
        gen_cfg["temperature"] = temperature
        gen_cfg["topP" if camel_case else "top_p"] = top_p
        gen_cfg["topK" if camel_case else "top_k"] = top_k
    if image_size:
        gen_cfg["imageConfig"] = {"imageSize": image_size}
    return gen_cfg


def _frame_to_request(
    item: Dict,
    temperature: float,
    top_p: float,
    top_k: int,
    image_size: Optional[str] = None,
    include_sampling_params: bool = True,
) -> Dict:
    """Build one JSONL line for a single AI Studio Batch stylization request."""
    mime_type, image_b64 = _encode_frame_inline(item["frame_path"])
    gen_cfg = _build_gen_config(
        temperature, top_p, top_k,
        image_size=image_size,
        include_sampling_params=include_sampling_params,
        camel_case=False,
    )
    return {
        "key": item["key"],
        "request": {
            "contents": [
                {
                    "parts": [
                        {"text": item["prompt"]},
                        {"inlineData": {"mimeType": mime_type, "data": image_b64}},
                    ],
                    "role": "user",
                }
            ],
            "generation_config": gen_cfg,
        },
    }


def _frame_to_vertex_request(
    item: Dict,
    gcs_uri: str,
    mime_type: str,
    temperature: float,
    top_p: float,
    top_k: int,
    *,
    image_size: Optional[str] = None,
    include_sampling_params: bool = True,
) -> Dict:
    """Build one Vertex AI Batch Prediction JSONL line using a gs:// fileData reference."""
    gen_cfg = _build_gen_config(
        temperature, top_p, top_k,
        image_size=image_size,
        include_sampling_params=include_sampling_params,
        camel_case=True,
    )
    return {
        "request": {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": item["prompt"]},
                        {"fileData": {"fileUri": gcs_uri, "mimeType": mime_type}},
                    ],
                }
            ],
            "generationConfig": gen_cfg,
        }
    }


def _write_jsonl(
    stylize_items: List[Dict],
    temperature: float,
    top_p: float,
    top_k: int,
    out_path: str,
    image_size: Optional[str] = None,
    include_sampling_params: bool = True,
) -> int:
    """Write the AI Studio batch input JSONL. Returns number of requests written."""
    n = 0
    with open(out_path, "w", encoding="utf-8") as f:
        for item in stylize_items:
            f.write(
                json.dumps(
                    _frame_to_request(
                        item, temperature, top_p, top_k,
                        image_size=image_size,
                        include_sampling_params=include_sampling_params,
                    )
                )
                + "\n"
            )
            n += 1
    return n


# ---------------------------------------------------------------------------
# Submission
# ---------------------------------------------------------------------------

def _submit_vertex_batch(
    client: genai.Client,
    stylize_items: List[Dict],
    model_id: str,
    session_dir: str,
    temperature: float,
    top_p: float,
    top_k: int,
    display_name: Optional[str] = None,
    gcs_bucket: Optional[str] = None,
) -> str:
    """Upload input frames + Vertex JSONL to GCS and submit a Vertex Batch Prediction job."""
    os.makedirs(session_dir, exist_ok=True)
    api_model, image_size = api_model_and_image_size(model_id)
    include_sampling = supports_sampling_params(model_id)
    batch_client = client_for_model(client, api_model)
    project = getattr(getattr(batch_client, "_api_client", None), "project", None)
    bucket = resolve_gcs_bucket(batch_client, gcs_bucket=gcs_bucket)
    if not bucket:
        raise ValueError(
            "Vertex AI batch requires a GCS bucket (--gcs-bucket or OVERRIPE_GCS_BUCKET, "
            "or a configured GOOGLE_CLOUD_PROJECT)."
        )
    _ensure_gcs_bucket(bucket, project=project if isinstance(project, str) else None)

    batch_key = compute_batch_key(model_id, stylize_items)
    batch_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", batch_key)
    run_tag = f"{batch_slug}_{int(time.time())}"
    gcs_base = f"gs://{bucket}/overripe/{run_tag}"
    transcode_dir = os.path.join(session_dir, "_vertex_batch_inputs")
    jsonl_path = os.path.join(session_dir, f"batch_input_{model_cache_slug(model_id)}.jsonl")

    lines = []
    for item in stylize_items:
        local_path, mime_type, ext = _prepare_frame_file(item["frame_path"], transcode_dir, item["key"])
        frame_gcs_uri = f"{gcs_base}/inputs/{item['key']}{ext}"
        _gcs_upload_file(local_path, frame_gcs_uri)
        lines.append(
            _frame_to_vertex_request(
                item,
                gcs_uri=frame_gcs_uri,
                mime_type=mime_type,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                image_size=image_size,
                include_sampling_params=include_sampling,
            )
        )

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for rec in lines:
            f.write(json.dumps(rec) + "\n")
    max_row = validate_batch_jsonl_row_sizes(jsonl_path)
    logging.info(
        f"Batch (Vertex): wrote {len(lines)} requests to {jsonl_path} "
        f"(max row={max_row / 1024:.1f} KB)"
    )

    input_gcs_uri = f"{gcs_base}/batch_input.jsonl"
    dest_gcs_uri = f"{gcs_base}/output/"
    _gcs_upload_file(jsonl_path, input_gcs_uri)
    logging.info(f"Batch (Vertex): uploaded input JSONL to {input_gcs_uri}")

    job = batch_client.batches.create(
        model=api_model,
        src=input_gcs_uri,
        config={
            "dest": dest_gcs_uri,
            "display_name": display_name or f"overripe-batch-{int(time.time())}",
        },
    )
    logging.info(f"Batch (Vertex): created job {job.name} (model={api_model}, dest={dest_gcs_uri})")
    return job.name


def submit_stylize_batch(
    client: genai.Client,
    stylize_items: List[Dict],
    model_id: str,
    session_dir: str,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 40,
    display_name: Optional[str] = None,
    gcs_bucket: Optional[str] = None,
) -> str:
    """Submit a stylization batch on AI Studio (File API) or Vertex AI (GCS).

    Returns the batch job name ('batches/...' or 'projects/.../batchPredictionJobs/...').
    """
    if is_vertex_client(client):
        return _submit_vertex_batch(
            client, stylize_items, model_id, session_dir,
            temperature=temperature, top_p=top_p, top_k=top_k,
            display_name=display_name, gcs_bucket=gcs_bucket,
        )

    os.makedirs(session_dir, exist_ok=True)
    api_model, image_size = api_model_and_image_size(model_id)
    include_sampling = supports_sampling_params(model_id)
    jsonl_path = os.path.join(session_dir, "batch_input.jsonl")
    n = _write_jsonl(
        stylize_items, temperature, top_p, top_k, jsonl_path,
        image_size=image_size,
        include_sampling_params=include_sampling,
    )
    logging.info(f"Batch: wrote {n} requests to {jsonl_path}")

    uploaded = client.files.upload(
        file=jsonl_path,
        config=types.UploadFileConfig(
            display_name=display_name or f"overripe-batch-{int(time.time())}",
            mime_type="jsonl",
        ),
    )
    logging.info(f"Batch: uploaded input file {uploaded.name}")

    job = client.batches.create(
        model=api_model,
        src=uploaded.name,
        config={"display_name": display_name or f"overripe-batch-{int(time.time())}"},
    )
    logging.info(f"Batch: created job {job.name} (model={api_model})")
    return job.name


def get_or_submit_job(
    client: genai.Client,
    stylize_items: List[Dict],
    model_id: str,
    session_dir: str,
    temperature: float,
    top_p: float,
    top_k: int,
    gcs_bucket: Optional[str] = None,
) -> Tuple[str, bool]:
    """Return (job_name, was_resumed). If a prior registry entry exists for
    this exact batch and the job is still alive or succeeded, reuse it.
    Otherwise submit fresh."""
    registry = load_registry(session_dir)
    key = compute_batch_key(model_id, stylize_items)
    existing = registry.get(key)
    if existing and existing.get("job_name"):
        state = existing.get("state")
        if state in (None, "JOB_STATE_PENDING", "JOB_STATE_RUNNING", "JOB_STATE_QUEUED", "JOB_STATE_SUCCEEDED"):
            logging.info(f"Batch: resuming existing job {existing['job_name']} (state={state})")
            return existing["job_name"], True
        logging.info(
            f"Batch: registry shows prior job {existing['job_name']} terminated "
            f"as {state} — submitting a fresh job."
        )

    job_name = submit_stylize_batch(
        client, stylize_items, model_id, session_dir, temperature, top_p, top_k,
        gcs_bucket=gcs_bucket,
    )
    registry[key] = {
        "job_name": job_name,
        "state": "JOB_STATE_PENDING",
        "submitted_at": time.time(),
        "n_requests": len(stylize_items),
        "model_id": model_id,
    }
    save_registry(session_dir, registry)
    return job_name, False


# ---------------------------------------------------------------------------
# Polling
# ---------------------------------------------------------------------------

def _client_for_job(client: genai.Client, job_name: str, model_id: Optional[str] = None) -> genai.Client:
    """Ensure Vertex batch polling hits the location embedded in `job_name` (e.g. `global`)."""
    if not is_vertex_client(client):
        return client
    if model_id:
        return client_for_model(client, model_id)
    m = re.search(r"/locations/([^/]+)/", job_name)
    if m and m.group(1) == "global":
        return client_for_model(client, "gemini-nano-banana-3")
    return client


def poll_batch_job(
    client: genai.Client,
    job_name: str,
    session_dir: Optional[str] = None,
    poll_interval: int = 30,
    max_wait_hours: float = 24.0,
    model_id: Optional[str] = None,
) -> Any:
    """Block until the batch reaches a terminal state. Returns the final job
    object. Updates the registry on each poll so a Ctrl-C leaves accurate state.
    On non-success terminal states raises BatchJobFailed; on quota-shaped
    errors raises QuotaExceededError so main.py's handler triggers.
    """
    poll_client = _client_for_job(client, job_name, model_id=model_id)
    api = getattr(poll_client, "_api_client", None)
    vertex_project = getattr(api, "project", None)
    vertex_location = getattr(api, "location", None)

    def _refresh_client():
        if is_vertex_client(poll_client) and isinstance(vertex_project, str) and vertex_project:
            from overripe.core.client import get_genai_client
            return get_genai_client(
                use_vertexai=True,
                project=vertex_project,
                location=vertex_location or "global",
            )
        return poll_client

    refresher = ClientRefresher(
        poll_client,
        client_factory=_refresh_client if is_vertex_client(poll_client) else None,
        refresh_interval_sec=OAUTH_REFRESH_INTERVAL_SEC,
    )
    deadline = time.time() + max_wait_hours * 3600
    registry_key = None
    registry: Dict[str, Dict[str, Any]] = {}
    if session_dir:
        registry = load_registry(session_dir)
        for k, v in registry.items():
            if v.get("job_name") == job_name:
                registry_key = k
                break

    while True:
        if time.time() > deadline:
            raise BatchJobFailed(f"Batch job {job_name} exceeded {max_wait_hours}h wait.")
        poll_client = refresher.maybe_refresh()
        try:
            job = poll_client.batches.get(name=job_name)
        except Exception as e:
            if is_auth_error(e):
                logging.warning(f"Batch poll auth error (refreshing OAuth client): {e}")
                poll_client = refresher.force_refresh()
                time.sleep(5)
                continue
            msg = str(e).lower()
            if "quota" in msg or "per day" in msg:
                raise QuotaExceededError(f"Quota hit while polling batch {job_name}: {e}")
            logging.warning(f"Batch poll error (will retry): {e}")
            time.sleep(poll_interval)
            continue

        state = job.state.name if hasattr(job.state, "name") else str(job.state)
        if session_dir and registry_key is not None:
            registry[registry_key]["state"] = state
            save_registry(session_dir, registry)

        if state in _TERMINAL_STATES:
            logging.info(f"Batch {job_name} reached terminal state: {state}")
            if state not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
                err = getattr(job, "error", None)
                raise BatchJobFailed(f"Batch {job_name} ended in {state}: {err}")
            return job

        logging.info(f"Batch {job_name} state={state}; sleeping {poll_interval}s...")
        time.sleep(poll_interval)


# ---------------------------------------------------------------------------
# Result processing
# ---------------------------------------------------------------------------

def _decode_inline_image(part: Dict) -> Optional[bytes]:
    """Extract raw image bytes from one response part. Handles both the
    snake_case (inline_data) and camelCase (inlineData) key styles that
    appear depending on how the JSONL was produced."""
    inline = part.get("inlineData") or part.get("inline_data")
    if not inline:
        return None
    data = inline.get("data")
    if not data:
        return None
    return base64.b64decode(data)


def _extract_item_key_from_record(rec: Dict[str, Any], by_key: Dict[str, Dict]) -> Optional[str]:
    """Resolve an output JSONL line back to its stylize_item key.

    Supports:
      1. AI Studio top-level `key` field.
      2. Vertex AI echoed `request.contents[*].parts[*].fileData.fileUri` (stem matches `item["key"]`).
    """
    key = rec.get("key")
    if key and key in by_key:
        return key
    req = rec.get("request") or {}
    for content in req.get("contents") or []:
        for part in content.get("parts") or []:
            fd = part.get("fileData") or part.get("file_data") or {}
            uri = fd.get("fileUri") or fd.get("file_uri")
            if isinstance(uri, str) and uri:
                stem = os.path.splitext(os.path.basename(uri.rstrip("/")))[0]
                if stem in by_key:
                    return stem
    return None


def _read_batch_result_lines(client: genai.Client, job: Any) -> List[str]:
    """Read raw JSONL output lines from either AI Studio File API (`dest.file_name`)
    or Vertex AI GCS (`dest.gcs_uri`)."""
    dest = getattr(job, "dest", None)
    file_name = getattr(dest, "file_name", None) if dest else None
    gcs_uri = getattr(dest, "gcs_uri", None) if dest else None

    # Prefer AI Studio file_name when it's a real string (handles MagicMock where both attrs exist).
    if isinstance(file_name, str) and file_name:
        logging.info(f"Batch: downloading results from {file_name}")
        raw = client.files.download(file=file_name)
        content = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else raw
        return [line.strip() for line in content.splitlines() if line.strip()]

    if isinstance(gcs_uri, str) and gcs_uri:
        logging.info(f"Batch (Vertex): listing results under {gcs_uri}")
        jsonl_uris = _gcs_list_jsonl(gcs_uri)
        if not jsonl_uris:
            raise BatchJobFailed(f"Batch job {getattr(job, 'name', '?')} produced no .jsonl files under {gcs_uri}")
        lines: List[str] = []
        for uri in jsonl_uris:
            logging.info(f"Batch (Vertex): downloading {uri}")
            text = _gcs_read_text(uri)
            lines.extend(line.strip() for line in text.splitlines() if line.strip())
        return lines

    raise BatchJobFailed(
        f"Batch job {getattr(job, 'name', '?')} has neither dest.file_name nor dest.gcs_uri — "
        "cannot retrieve results."
    )


def process_batch_results(
    client: genai.Client,
    job: Any,
    stylize_items: List[Dict],
    output_dir: str,
    cache_dir: str,
    model_id: str,
    metrics: Optional[UsageMetrics] = None,
) -> List[FrameInfo]:
    """Download the batch result file(s), parse each response, write images to
    `output_dir/stylized_{index:06d}.png` and to the content-addressable cache
    at `cache_dir/{frame_hash}_{model_slug}.png` (same naming as the sync
    stylizer so reruns can hit the cache).
    """
    from overripe.core.stylize import get_file_hash  # reuse to keep cache keys aligned

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

    model_slug = model_cache_slug(model_id)
    by_key = {item["key"]: item for item in stylize_items}

    raw_lines = _read_batch_result_lines(client, job)

    results: List[FrameInfo] = []
    for line in raw_lines:
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            logging.warning(f"Batch: skipping unparseable result line: {line[:120]}")
            continue

        key = _extract_item_key_from_record(rec, by_key)
        if key is None:
            logging.warning(f"Batch: result has unknown key {rec.get('key')}")
            continue
        item = by_key[key]

        if rec.get("error"):
            logging.warning(f"Batch: request {key} failed: {rec['error']}")
            continue
        if rec.get("status"):
            logging.warning(f"Batch: request {key} returned status error: {rec['status']}")
            continue

        response = rec.get("response") or {}
        if metrics is not None:
            metrics.add_usage(response, model_id, is_batch=True)
        candidates = response.get("candidates") or []
        if not candidates:
            logging.warning(f"Batch: no candidates in response for {key}")
            continue
        parts = (candidates[0].get("content") or {}).get("parts") or []

        img_bytes = None
        for part in parts:
            if part.get("thought"):
                continue
            img_bytes = _decode_inline_image(part)
            if img_bytes:
                break
        if not img_bytes:
            logging.warning(f"Batch: no inline image in response for {key}")
            continue

        orig_index = item["original_frame_index"]
        out_name = f"stylized_{orig_index:06d}.png"
        out_path = os.path.join(output_dir, out_name)
        save_image_bytes(out_path, img_bytes)

        # Content-addressable cache (matches sync stylizer naming).
        frame_hash = get_file_hash(item["frame_path"])
        cache_path = os.path.join(cache_dir, f"{frame_hash}_{model_slug}.png")
        save_image_bytes(cache_path, img_bytes)

        results.append({"path": out_path, "original_frame_index": orig_index})

    results.sort(key=lambda x: x["original_frame_index"])
    logging.info(f"Batch: processed {len(results)}/{len(stylize_items)} results")
    return results


# ---------------------------------------------------------------------------
# High-level orchestrator
# ---------------------------------------------------------------------------

def run_stylize_batch(
    client: genai.Client,
    stylize_items: List[Dict],
    model_id: str,
    output_dir: str,
    cache_dir: str,
    session_dir: str,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 40,
    poll_interval: int = 30,
    max_wait_hours: float = 24.0,
    metrics: Optional[UsageMetrics] = None,
    gcs_bucket: Optional[str] = None,
) -> List[FrameInfo]:
    """End-to-end: submit-or-resume -> poll -> process. Called once per stylizer model per run."""
    job_name, _was_resumed = get_or_submit_job(
        client, stylize_items, model_id, session_dir, temperature, top_p, top_k,
        gcs_bucket=gcs_bucket,
    )
    job = poll_batch_job(
        client, job_name, session_dir=session_dir,
        poll_interval=poll_interval, max_wait_hours=max_wait_hours,
        model_id=model_id,
    )
    return process_batch_results(
        client, job, stylize_items, output_dir, cache_dir, model_id, metrics=metrics,
    )
