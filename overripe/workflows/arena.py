"""Reusable MKBHD-style Blind Image Model Shootout Arena workflow.

Subcommands:
  overripe arena run            Run automated cloud (Vertex) + local (ComfyUI) contenders,
                                emit manual ChatGPT Images 2.6 drop queue, register in Foundry.
  overripe arena import-manual  Import dropped ChatGPT Images 2.6 PNG/JPG/WebP files idempotently.
  overripe arena export         Export opaque-named WebP images + static JSON for carteakey.dev.
  overripe arena score          Summarize Blind Arena votes into a leaderboard + category matrix.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import io
import json
import logging
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import yaml
from dotenv import load_dotenv
from PIL import Image

from overripe.core.catalog import (
    api_model_and_image_size,
    default_vertex_location,
    supports_sampling_params,
)
from overripe.core.client import client_for_model, get_genai_client
from overripe.core.models import IMAGE_OUTPUT_PRICE, UsageMetrics
from overripe.foundry import registry as foundry
from overripe.foundry import spend as spend_report

DEFAULT_SPEC_PATH = "prompts/arena_v2.yaml"
DEFAULT_OUTPUT_ROOT = "data/output/arena_v2"
DEFAULT_VOTES_PATH = str(foundry.STATE_DIR / "arena_votes.json")
DEFAULT_BLIND_SALT = "mkbhd-arena-v2-2026"
ROUTER_DEFAULT = "http://127.0.0.1:8080"
DIRECT_COMFY_DEFAULT = "http://127.0.0.1:8188"
COMFY_ROUTE = "/comfyui"
ALLOWED_UPLOAD_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp")


@dataclass
class ArenaContender:
    id: str
    label: str
    backend: str  # vertex | comfyui | manual
    model_id: str
    tier: str = "cloud"  # cloud | local
    vendor: str = ""
    est_cost_usd: float = 0.0
    notes: str = ""


@dataclass
class ArenaPrompt:
    id: str
    title: str
    category: str
    prompt: str
    style_target: str = ""
    aspect_ratio: str = "1:1"
    image_size: str = "1K"
    width: int = 1024
    height: int = 1024
    anchor_v1: bool = False
    trap_note: str = ""
    text_targets: List[str] = field(default_factory=list)
    subject_requirements: List[str] = field(default_factory=list)


@dataclass
class ArenaSpec:
    arena_id: str
    title: str
    foundry_project: str
    foundry_root_id: str
    seed: int
    contenders: List[ArenaContender]
    prompts: List[ArenaPrompt]


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def prompt_asset_id(root_id: str, prompt_id: str) -> str:
    token = re.sub(r"[^A-Z0-9]+", "-", prompt_id.upper()).strip("-")
    return f"{root_id}-{token}"


def load_arena_spec(path: str | Path) -> ArenaSpec:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    defaults = raw.get("defaults") or {}
    default_ar = str(defaults.get("aspect_ratio", "1:1"))
    default_size = str(defaults.get("image_size", "1K"))
    default_w = int(defaults.get("width", 1024))
    default_h = int(defaults.get("height", 1024))
    default_seed = int(defaults.get("seed", 20261216))

    contenders: List[ArenaContender] = []
    for c in raw.get("contenders") or []:
        contenders.append(
            ArenaContender(
                id=slugify(c["id"]),
                label=str(c["label"]),
                backend=str(c["backend"]).lower(),
                model_id=str(c["model_id"]),
                tier=str(c.get("tier", "cloud")),
                vendor=str(c.get("vendor", "")),
                est_cost_usd=float(c.get("est_cost_usd", 0.0)),
                notes=str(c.get("notes", "")),
            )
        )
    prompts: List[ArenaPrompt] = []
    for p in raw.get("prompts") or []:
        prompts.append(
            ArenaPrompt(
                id=slugify(p["id"]),
                title=str(p.get("title", p["id"])),
                category=str(p.get("category", "uncategorized")),
                prompt=str(p["prompt"]).strip(),
                style_target=str(p.get("style_target", defaults.get("style_target", ""))).strip(),
                aspect_ratio=str(p.get("aspect_ratio", default_ar)),
                image_size=str(p.get("image_size", default_size)),
                width=int(p.get("width", default_w)),
                height=int(p.get("height", default_h)),
                anchor_v1=bool(p.get("anchor_v1", False)),
                trap_note=str(p.get("trap_note", "")).strip(),
                text_targets=list(p.get("text_targets") or []),
                subject_requirements=list(p.get("subject_requirements") or []),
            )
        )
    if not contenders:
        raise ValueError(f"No contenders found in {path}")
    if not prompts:
        raise ValueError(f"No prompts found in {path}")
    return ArenaSpec(
        arena_id=slugify(str(raw.get("arena_id", "arena_v2"))),
        title=str(raw.get("title", "Image Arena")),
        foundry_project=str(raw.get("foundry_project", "overripe")),
        foundry_root_id=str(raw.get("foundry_root_id", "OVR-ARENA-V2")),
        seed=default_seed,
        contenders=contenders,
        prompts=prompts,
    )


def build_generation_prompt(p: ArenaPrompt) -> str:
    parts = [p.prompt]
    if p.style_target:
        parts.append(f"Visual style: {p.style_target}.")
    if p.text_targets:
        quoted = ", ".join(f"'{t}'" for t in p.text_targets)
        parts.append(f"Render exact legible text: {quoted}. Do not add any other text.")
    else:
        parts.append("Do not add any extra text, captions, watermarks, or logos.")
    return " ".join(parts)


def image_output_path(out_dir: str | Path, prompt_id: str, contender_id: str) -> Path:
    return Path(out_dir) / "images" / prompt_id / f"{contender_id}.png"


def blind_order_for_prompt(
    arena_id: str,
    prompt_id: str,
    contender_ids: Sequence[str],
    salt: str = DEFAULT_BLIND_SALT,
) -> List[str]:
    """Deterministic per-prompt permutation so Model A..F never leaks identity."""
    def _sort_key(cid: str) -> str:
        raw = f"{salt}:{arena_id}:{prompt_id}:{cid}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    return sorted(contender_ids, key=_sort_key)


def blind_asset_token(
    arena_id: str,
    prompt_id: str,
    contender_id: str,
    salt: str = DEFAULT_BLIND_SALT,
) -> str:
    raw = f"tok:{salt}:{arena_id}:{prompt_id}:{contender_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:10]


def resolve_comfy_endpoint(
    url: Optional[str] = None,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[str, str]:
    """Match l3ms/media-models/comfy_endpoint.py precedence."""
    e = os.environ if env is None else env
    base = (url or e.get("L2M2_COMFY_URL") or "").strip()
    key = (e.get("LLAMA_SWAP_API_KEY") or "").strip()
    if base:
        return base.rstrip("/"), key
    router = (e.get("LLAMA_SWAP_URL") or "").strip()
    if not router and key:
        router = ROUTER_DEFAULT
    if not router:
        return DIRECT_COMFY_DEFAULT, key
    router = router.rstrip("/")
    if not router.endswith(COMFY_ROUTE):
        router = router + COMFY_ROUTE
    return router, key


def build_comfy_graph(
    model_id: str,
    prompt: str,
    width: int = 1024,
    height: int = 1024,
    seed: int = 20261216,
    filename_prefix: str = "arena_v2",
) -> Dict[str, Dict[str, Any]]:
    """Build verified API-format ComfyUI graphs matching l3ms media-models on yeti."""
    mid = model_id.strip().lower()
    if mid == "qwen-image-2.1":
        return {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "qwen_image_2.1_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_8b_int8_convrot.safetensors",
                    "type": "qwen_image",
                    "device": "default",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "qwen_image_2.1_vae_bf16.safetensors"},
            },
            "4": {
                "class_type": "TextEncodeQwenImage21",
                "inputs": {
                    "clip": ["2", 0],
                    "prompt": prompt,
                    "negative_prompt": "",
                    "resolution": max(width, height),
                },
            },
            "5": {
                "class_type": "EmptyLatentImage",
                "inputs": {"width": width, "height": height, "batch_size": 1},
            },
            "6": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["4", 0],
                    "negative": ["4", 1],
                    "latent_image": ["5", 0],
                    "seed": seed,
                    "steps": 25,
                    "cfg": 2.5,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "7": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["6", 0], "vae": ["3", 0]},
            },
            "8": {
                "class_type": "SaveImage",
                "inputs": {"images": ["7", 0], "filename_prefix": filename_prefix},
            },
        }

    if mid == "minimax-h3-image":
        # Verified against l3ms/workflows/minimax-h3-image/image_minimax_h3_image_t2i_gguf.json
        # and vendor/ComfyUI/comfy_extras/nodes_minimax_h3.py (MiniMaxH3ImageConditioning).
        w32 = max(512, (width // 32) * 32)
        h32 = max(512, (height // 32) * 32)
        return {
            "1": {
                "class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": "MiniMax-H3-Image-Pruned-Q4_K_M.gguf"},
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors",
                    "type": "minimax",
                    "device": "default",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "minimax_h3_image_vae_fp16.safetensors"},
            },
            "4": {
                "class_type": "MiniMaxH3ImageConditioning",
                "inputs": {
                    "clip": ["2", 0],
                    "vae": ["3", 0],
                    "prompt": prompt,
                    "width": w32,
                    "height": h32,
                },
            },
            "5": {
                "class_type": "ConditioningZeroOut",
                "inputs": {"conditioning": ["4", 0]},
            },
            "6": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "latent_image": ["4", 1],
                    "seed": seed,
                    "steps": 6,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "7": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["6", 0], "vae": ["3", 0]},
            },
            "8": {
                "class_type": "SaveImage",
                "inputs": {"images": ["7", 0], "filename_prefix": filename_prefix},
            },
        }

    if mid == "flux-3-klein":
        w16 = max(256, (width // 16) * 16)
        h16 = max(256, (height // 16) * 16)
        return {
            "1": {
                "class_type": "UNETLoader",
                "inputs": {
                    "unet_name": "flux3_image_klein_int8_convrot.safetensors",
                    "weight_dtype": "default",
                },
            },
            "2": {
                "class_type": "CLIPLoader",
                "inputs": {
                    "clip_name": "qwen3vl_4b_int8_convrot.safetensors",
                    "type": "flux3",
                    "device": "default",
                },
            },
            "3": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": "flux2-vae.safetensors"},
            },
            "4": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["2", 0], "text": prompt},
            },
            "5": {
                "class_type": "CLIPTextEncode",
                "inputs": {"clip": ["2", 0], "text": ""},
            },
            "6": {
                "class_type": "EmptyFlux2LatentImage",
                "inputs": {"width": w16, "height": h16, "batch_size": 1},
            },
            "7": {
                "class_type": "KSampler",
                "inputs": {
                    "model": ["1", 0],
                    "positive": ["4", 0],
                    "negative": ["5", 0],
                    "latent_image": ["6", 0],
                    "seed": seed,
                    "steps": 16,
                    "cfg": 1.0,
                    "sampler_name": "euler",
                    "scheduler": "simple",
                    "denoise": 1.0,
                },
            },
            "8": {
                "class_type": "VAEDecode",
                "inputs": {"samples": ["7", 0], "vae": ["3", 0]},
            },
            "9": {
                "class_type": "SaveImage",
                "inputs": {"images": ["8", 0], "filename_prefix": filename_prefix},
            },
        }

    raise ValueError(f"Unsupported ComfyUI arena model: {model_id}")


def _http_request(
    url: str,
    api_key: str = "",
    payload: Optional[Dict[str, Any]] = None,
    timeout: float = 60.0,
) -> bytes:
    headers: Dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data: Optional[bytes] = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def generate_comfyui_image(
    contender: ArenaContender,
    prompt: ArenaPrompt,
    out_path: Path,
    *,
    comfy_url: str,
    api_key: str = "",
    seed: int = 20261216,
    warm_timeout: float = 360.0,
    job_timeout: float = 900.0,
) -> Dict[str, Any]:
    """Warm ComfyUI via llama-swap if needed, execute graph, and save PNG atomically."""
    full_prompt = build_generation_prompt(prompt)
    prefix = f"arena/{prompt.id}_{contender.id}"
    graph = build_comfy_graph(
        contender.model_id,
        full_prompt,
        width=prompt.width,
        height=prompt.height,
        seed=seed,
        filename_prefix=prefix,
    )
    # 2. Submit & poll with automatic resubmission if llama-swap evicts/restarts ComfyUI mid-job
    started = time.time()
    image_meta: Optional[Dict[str, Any]] = None
    max_submits = 6
    for submit_attempt in range(max_submits):
        try:
            _http_request(f"{comfy_url}/system_stats", api_key=api_key, timeout=warm_timeout)
            raw_sub = _http_request(
                f"{comfy_url}/prompt",
                api_key=api_key,
                payload={"prompt": graph},
                timeout=warm_timeout,
            )
            sub = json.loads(raw_sub.decode("utf-8"))
        except (TimeoutError, urllib.error.URLError, OSError) as exc:
            logging.warning(
                "Transient ComfyUI submit wait for %s/%s (%d/%d): %s",
                contender.id,
                prompt.id,
                submit_attempt + 1,
                max_submits,
                exc,
            )
            time.sleep(5.0)
            continue
        prompt_id = sub.get("prompt_id")
        if not prompt_id:
            raise RuntimeError(f"ComfyUI /prompt did not return prompt_id: {sub}")

        deadline = time.time() + job_timeout
        evicted = False
        miss_checks = 0
        while time.time() < deadline:
            try:
                raw_hist = _http_request(
                    f"{comfy_url}/history/{urllib.parse.quote(prompt_id)}",
                    api_key=api_key,
                    timeout=120.0,
                )
                hist = json.loads(raw_hist.decode("utf-8"))
            except (TimeoutError, urllib.error.URLError, OSError) as exc:
                logging.warning("Transient ComfyUI poll wait for %s/%s: %s", contender.id, prompt.id, exc)
                time.sleep(3.0)
                continue
            entry = hist.get(prompt_id)
            if entry:
                status = entry.get("status") or {}
                if status.get("status_str") == "error":
                    raise RuntimeError(f"ComfyUI error for {contender.id}/{prompt.id}: {status}")
                for node_out in (entry.get("outputs") or {}).values():
                    imgs = node_out.get("images") or []
                    if imgs:
                        image_meta = imgs[0]
                        break
                if image_meta:
                    break
            else:
                # Check if ComfyUI was evicted & restarted by llama-swap (job disappeared from /queue)
                try:
                    q_raw = _http_request(f"{comfy_url}/queue", api_key=api_key, timeout=30.0)
                    q = json.loads(q_raw.decode("utf-8"))
                    active_ids = {
                        item[1]
                        for bucket in (q.get("queue_running") or [], q.get("queue_pending") or [])
                        for item in bucket
                        if isinstance(item, list) and len(item) > 1
                    }
                    if prompt_id not in active_ids:
                        miss_checks += 1
                        if miss_checks >= 2:
                            logging.warning(
                                "ComfyUI job %s vanished from queue/history (likely llama-swap eviction); resubmitting %s/%s (%d/%d)",
                                prompt_id,
                                contender.id,
                                prompt.id,
                                submit_attempt + 1,
                                max_submits,
                            )
                            evicted = True
                            break
                    else:
                        miss_checks = 0
                except Exception:
                    pass
            time.sleep(3.0)

        if image_meta:
            break
        if not evicted:
            break

    if not image_meta:
        raise TimeoutError(f"Timed out waiting for ComfyUI {contender.id}/{prompt.id}")

    # 4. Download via /view and write atomically
    qs = urllib.parse.urlencode(
        {
            "filename": image_meta["filename"],
            "subfolder": image_meta.get("subfolder", ""),
            "type": image_meta.get("type", "output"),
        }
    )
    img_bytes = _http_request(f"{comfy_url}/view?{qs}", api_key=api_key, timeout=60.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".png.tmp")
    with Image.open(io.BytesIO(img_bytes)) as im:
        im.save(tmp, format="PNG")
    os.replace(tmp, out_path)
    return {
        "status": "generated",
        "elapsed_sec": round(time.time() - started, 2),
        "cost_usd": 0.0,
    }


def _append_vertex_ledger(
    arena_id: str,
    prompt_id: str,
    contender: ArenaContender,
    metrics: UsageMetrics,
    location: str,
    ledger_path: Path = spend_report.SPRINT_LEDGER,
) -> float:
    est_usd = metrics._compute_cost()
    if est_usd <= 0:
        est_usd = IMAGE_OUTPUT_PRICE.get(contender.model_id, contender.est_cost_usd)
    fx = float(os.getenv("OVERRIPE_USD_TO_CAD", str(spend_report.DEFAULT_FX)))
    rec = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source": "overripe",
        "workflow": f"arena:{arena_id}",
        "session_id": f"{prompt_id}/{contender.id}",
        "style": arena_id,
        "backend": f"Google Cloud Vertex AI ({location})",
        "model_tier": contender.model_id,
        "images_by_model": {contender.model_id: 1},
        "tokens_by_model": dict(metrics.tokens),
        "est_cost_usd": round(est_usd, 6),
        "est_cost_cad": round(est_usd * fx, 6),
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return est_usd


def generate_vertex_image(
    client: Any,
    contender: ArenaContender,
    prompt: ArenaPrompt,
    out_path: Path,
    *,
    arena_id: str,
    max_retries: int = 3,
    ledger_path: Path = spend_report.SPRINT_LEDGER,
) -> Dict[str, Any]:
    from google.genai import types

    api_model, variant_image_size = api_model_and_image_size(contender.model_id)
    effective_size = variant_image_size or prompt.image_size
    full_prompt = build_generation_prompt(prompt)
    routed_client = client_for_model(client, contender.model_id)
    loc = default_vertex_location(contender.model_id)
    metrics = UsageMetrics(model_tier=contender.model_id, backend=f"Vertex ({loc})")
    started = time.time()

    for attempt in range(max_retries):
        try:
            if api_model.startswith("imagen-"):
                response = routed_client.models.generate_images(
                    model=api_model,
                    prompt=full_prompt,
                    config=types.GenerateImagesConfig(
                        number_of_images=1,
                        aspect_ratio=prompt.aspect_ratio,
                        output_mime_type="image/png",
                    ),
                )
                generated = (getattr(response, "generated_images", None) or [None])[0]
                img_obj = getattr(generated, "image", None)
                if img_obj is None:
                    raise RuntimeError("No image returned by Imagen")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = out_path.with_suffix(".png.tmp")
                if hasattr(img_obj, "save"):
                    img_obj.save(str(tmp))
                else:
                    tmp.write_bytes(getattr(img_obj, "image_bytes"))
                os.replace(tmp, out_path)
                metrics.add_image(contender.model_id)
                cost = _append_vertex_ledger(arena_id, prompt.id, contender, metrics, loc, ledger_path)
                return {
                    "status": "generated",
                    "elapsed_sec": round(time.time() - started, 2),
                    "cost_usd": round(cost, 6),
                }

            cfg_kwargs: Dict[str, Any] = {
                "response_modalities": ["IMAGE"],
                "image_config": types.ImageConfig(
                    aspect_ratio=prompt.aspect_ratio,
                    image_size=effective_size,
                ),
            }
            if supports_sampling_params(contender.model_id):
                cfg_kwargs["temperature"] = 1.0
            response = routed_client.models.generate_content(
                model=api_model,
                contents=[full_prompt],
                config=types.GenerateContentConfig(**cfg_kwargs),
            )
            saved = False
            for part in getattr(response, "parts", []) or []:
                if getattr(part, "thought", False):
                    continue
                if getattr(part, "inline_data", None) is not None:
                    img = part.as_image()
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    tmp = out_path.with_suffix(".png.tmp")
                    img.save(str(tmp))
                    os.replace(tmp, out_path)
                    saved = True
                    break
            if not saved:
                raise RuntimeError("No image part in Gemini response")
            metrics.add_usage(response, contender.model_id)
            metrics.add_image(contender.model_id)
            cost = _append_vertex_ledger(arena_id, prompt.id, contender, metrics, loc, ledger_path)
            return {
                "status": "generated",
                "elapsed_sec": round(time.time() - started, 2),
                "cost_usd": round(cost, 6),
            }
        except Exception as e:
            msg = str(e)
            retryable = any(code in msg for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "500"))
            if retryable and attempt < max_retries - 1:
                wait = (2 ** attempt) * 8
                logging.warning(
                    "Vertex retry %d/%d for %s/%s after %ds: %s",
                    attempt + 1,
                    max_retries,
                    contender.id,
                    prompt.id,
                    wait,
                    msg[:160],
                )
                time.sleep(wait)
                continue
            raise

    raise RuntimeError(f"Exhausted retries for {contender.id}/{prompt.id}")


def manual_uploads_dir(out_dir: str | Path) -> Path:
    return Path(out_dir) / "manual_uploads"


def write_manual_queue(spec: ArenaSpec, out_dir: str | Path) -> Path:
    """Emit chatgpt_queue.md and manual_uploads/ drop directory."""
    out_root = Path(out_dir)
    uploads = manual_uploads_dir(out_root)
    uploads.mkdir(parents=True, exist_ok=True)
    manual_contender = next((c for c in spec.contenders if c.backend == "manual"), None)
    cid = manual_contender.id if manual_contender else "chatgpt_2_6"
    label = manual_contender.label if manual_contender else "ChatGPT Images 2.6"

    lines = [
        f"# {label} — Manual Drop Queue ({spec.arena_id})",
        "",
        "Generate each prompt below in ChatGPT Images 2.6 (or your Codex chat window) at `1:1` aspect ratio.",
        f"Save each image into `{uploads}/` using the target filename (PNG, JPG, or WebP all accepted).",
        "Then run:",
        "",
        f"```bash\noverripe arena import-manual --out {out_root}\n```",
        "",
        "| # | Status | Prompt ID | Drop Filename | Category |",
        "|---:|:---:|---|---|---|",
    ]
    for idx, p in enumerate(spec.prompts, start=1):
        done = image_output_path(out_root, p.id, cid).exists()
        mark = "DONE" if done else "TODO"
        drop_name = f"{idx:02d}_{p.id}.png"
        lines.append(f"| {idx:02d} | {mark} | `{p.id}` | `{drop_name}` | {p.category} |")

    lines.append("")
    lines.append("## Copy-Paste Prompts")
    lines.append("")
    for idx, p in enumerate(spec.prompts, start=1):
        drop_name = f"{idx:02d}_{p.id}.png"
        full_prompt = build_generation_prompt(p)
        lines.extend(
            [
                f"### {idx:02d}. {p.title} (`{p.id}`)",
                f"- **Save as:** `{uploads / drop_name}` (also accepted: `{p.id}.png` or `{p.id}__chatgpt.png`)",
                f"- **Trap:** {p.trap_note}" if p.trap_note else "",
                "",
                "```text",
                full_prompt,
                "```",
                "",
            ]
        )

    queue_path = out_root / "chatgpt_queue.md"
    queue_path.parent.mkdir(parents=True, exist_ok=True)
    queue_path.write_text("\n".join(line for line in lines if line is not None) + "\n", encoding="utf-8")
    return queue_path


def _find_manual_drop_file(uploads_dir: Path, idx: int, prompt_id: str, contender_id: str) -> Optional[Path]:
    if not uploads_dir.exists():
        return None
    candidate_stems = [
        f"{idx:02d}_{prompt_id}",
        f"{prompt_id}__{contender_id}",
        f"{prompt_id}__chatgpt",
        f"{prompt_id}__chatgpt_2_6",
        prompt_id,
        f"{idx:02d}",
    ]
    for stem in candidate_stems:
        for ext in ALLOWED_UPLOAD_SUFFIXES:
            cand = uploads_dir / f"{stem}{ext}"
            if cand.is_file():
                return cand
    return None


def import_manual_uploads(
    spec: ArenaSpec,
    out_dir: str | Path,
    *,
    register_foundry: bool = True,
) -> Dict[str, Any]:
    out_root = Path(out_dir)
    uploads = manual_uploads_dir(out_root)
    manual_contenders = [c for c in spec.contenders if c.backend == "manual"]
    if not manual_contenders:
        return {"imported": [], "already_present": [], "missing": []}

    contender = manual_contenders[0]
    imported: List[str] = []
    already_present: List[str] = []
    missing: List[str] = []

    for idx, p in enumerate(spec.prompts, start=1):
        dest = image_output_path(out_root, p.id, contender.id)
        drop = _find_manual_drop_file(uploads, idx, p.id, contender.id)
        if drop is not None:
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(".png.tmp")
            with Image.open(drop) as im:
                im.save(tmp, format="PNG")
            os.replace(tmp, dest)
            imported.append(p.id)
        elif dest.exists():
            already_present.append(p.id)
        else:
            missing.append(p.id)

    write_manual_queue(spec, out_root)
    manifest = build_and_save_manifest(spec, out_root)
    if register_foundry:
        register_arena_in_foundry(spec, out_root)
    return {
        "contender_id": contender.id,
        "imported": imported,
        "already_present": already_present,
        "missing": missing,
        "manifest_path": str(out_root / "arena_manifest.json"),
        "completed_total": len(imported) + len(already_present),
        "total_prompts": len(spec.prompts),
        "manifest": manifest,
    }


def build_and_save_manifest(
    spec: ArenaSpec,
    out_dir: str | Path,
    timings: Optional[Dict[str, Dict[str, Any]]] = None,
    salt: str = DEFAULT_BLIND_SALT,
) -> Dict[str, Any]:
    out_root = Path(out_dir)
    manifest_path = out_root / "arena_manifest.json"
    prev_meta: Dict[str, Dict[str, Any]] = {}
    if manifest_path.exists():
        try:
            old = json.loads(manifest_path.read_text(encoding="utf-8"))
            for p_entry in old.get("prompts") or []:
                for cand in p_entry.get("candidates") or []:
                    key = f"{p_entry['id']}/{cand['contender_id']}"
                    prev_meta[key] = {
                        "elapsed_sec": cand.get("elapsed_sec"),
                        "cost_usd": cand.get("cost_usd"),
                    }
        except Exception:
            pass

    timings = timings or {}
    contender_ids = [c.id for c in spec.contenders]
    contenders_map = {
        c.id: {
            "id": c.id,
            "label": c.label,
            "backend": c.backend,
            "model_id": c.model_id,
            "tier": c.tier,
            "vendor": c.vendor,
            "est_cost_usd": c.est_cost_usd,
            "notes": c.notes,
        }
        for c in spec.contenders
    }

    prompt_entries: List[Dict[str, Any]] = []
    for p in spec.prompts:
        order = blind_order_for_prompt(spec.arena_id, p.id, contender_ids, salt=salt)
        candidates: List[Dict[str, Any]] = []
        slot_idx = 0
        for cid in order:
            img_path = image_output_path(out_root, p.id, cid)
            if not img_path.exists():
                continue
            width = height = 0
            try:
                with Image.open(img_path) as im:
                    width, height = im.size
            except Exception:
                pass
            key = f"{p.id}/{cid}"
            meta = timings.get(key) or prev_meta.get(key) or {}
            candidates.append(
                {
                    "slot": chr(ord("A") + slot_idx),
                    "blind_id": blind_asset_token(spec.arena_id, p.id, cid, salt=salt),
                    "contender_id": cid,
                    "path": str(img_path.resolve()),
                    "width": width,
                    "height": height,
                    "elapsed_sec": meta.get("elapsed_sec"),
                    "cost_usd": meta.get("cost_usd", contenders_map[cid]["est_cost_usd"]),
                }
            )
            slot_idx += 1

        prompt_entries.append(
            {
                "id": p.id,
                "asset_id": prompt_asset_id(spec.foundry_root_id, p.id),
                "title": p.title,
                "category": p.category,
                "anchor_v1": p.anchor_v1,
                "trap_note": p.trap_note,
                "prompt": p.prompt,
                "full_prompt": build_generation_prompt(p),
                "style_target": p.style_target,
                "text_targets": p.text_targets,
                "subject_requirements": p.subject_requirements,
                "candidates": candidates,
                "missing_contenders": [
                    cid for cid in contender_ids if not image_output_path(out_root, p.id, cid).exists()
                ],
            }
        )

    payload = {
        "version": 2,
        "arena_id": spec.arena_id,
        "title": spec.title,
        "foundry_project": spec.foundry_project,
        "foundry_root_id": spec.foundry_root_id,
        "updated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "blind_salt": salt,
        "contenders": contenders_map,
        "prompts": prompt_entries,
    }
    out_root.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, manifest_path)
    return payload


def register_arena_in_foundry(spec: ArenaSpec, out_dir: str | Path) -> Dict[str, Any]:
    """Register OVR-ARENA-V2 root and child OVR-ARENA-V2-<PROMPT> assets in Asset Foundry."""
    out_root = Path(out_dir)
    registered_variants = 0
    registered_prompts = 0
    first_image: Optional[Path] = None

    for p in spec.prompts:
        aid = prompt_asset_id(spec.foundry_root_id, p.id)
        full_prompt = build_generation_prompt(p)
        prompt_has_any = False
        for c in spec.contenders:
            img_path = image_output_path(out_root, p.id, c.id)
            if not img_path.exists():
                continue
            if first_image is None:
                first_image = img_path
            prompt_has_any = True
            foundry.register_variant(
                project=spec.foundry_project,
                asset_id=aid,
                category="arena",
                name=p.title,
                series=spec.title,
                path=str(img_path.resolve()),
                variant=f"{aid}-{c.id}",
                label=c.label,
                model=c.model_id,
                cost_usd=c.est_cost_usd,
                prompt=full_prompt,
                tags=["arena", spec.arena_id, p.category, c.tier, f"contender:{c.id}"],
                parent_id=spec.foundry_root_id,
                slot=f"prompt:{p.id}",
            )
            registered_variants += 1
        if prompt_has_any:
            registered_prompts += 1

    if first_image is not None:
        foundry.register_variant(
            project=spec.foundry_project,
            asset_id=spec.foundry_root_id,
            category="arena",
            name=spec.title,
            series=spec.title,
            path=str(first_image.resolve()),
            variant=f"{spec.foundry_root_id}-cover",
            label="Arena Overview",
            model="arena-suite",
            cost_usd=0.0,
            prompt=f"Blind Arena v2 root ({len(spec.prompts)} prompts x {len(spec.contenders)} contenders).",
            tags=["arena", spec.arena_id, "root"],
        )

    return {
        "root_id": spec.foundry_root_id,
        "prompts_registered": registered_prompts,
        "variants_registered": registered_variants,
    }


def export_static_arena(
    spec: ArenaSpec,
    out_dir: str | Path,
    *,
    img_dest_dir: str | Path,
    data_out_path: str | Path,
    img_url_prefix: str = "/img/arena-v2",
    max_edge: int = 1280,
    webp_quality: int = 84,
    salt: str = DEFAULT_BLIND_SALT,
) -> Dict[str, Any]:
    """Export opaque-named WebPs + static JSON payload for carteakey.dev."""
    out_root = Path(out_dir)
    dest_root = Path(img_dest_dir)
    dest_root.mkdir(parents=True, exist_ok=True)
    manifest = build_and_save_manifest(spec, out_root, salt=salt)
    prefix = img_url_prefix.rstrip("/")

    exported_images = 0
    static_prompts: List[Dict[str, Any]] = []
    for p_entry in manifest["prompts"]:
        pid = p_entry["id"]
        static_cands: List[Dict[str, Any]] = []
        for cand in p_entry["candidates"]:
            src_path = Path(cand["path"])
            if not src_path.exists():
                continue
            token = cand["blind_id"]
            rel_img = f"{pid}/{token}.webp"
            target_webp = dest_root / rel_img
            target_webp.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src_path) as im:
                rgb = im.convert("RGB")
                if max(rgb.size) > max_edge:
                    rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
                w, h = rgb.size
                tmp = target_webp.with_suffix(".webp.tmp")
                rgb.save(tmp, format="WEBP", quality=webp_quality, method=6)
                os.replace(tmp, target_webp)
            exported_images += 1
            static_cands.append(
                {
                    "slot": cand["slot"],
                    "blind_id": token,
                    "contender_id": cand["contender_id"],
                    "src": f"{prefix}/{rel_img}",
                    "width": w,
                    "height": h,
                    "elapsed_sec": cand.get("elapsed_sec"),
                }
            )
        static_prompts.append(
            {
                "id": pid,
                "title": p_entry["title"],
                "category": p_entry["category"],
                "anchor_v1": p_entry["anchor_v1"],
                "trap_note": p_entry["trap_note"],
                "prompt": p_entry["prompt"],
                "style_target": p_entry["style_target"],
                "text_targets": p_entry["text_targets"],
                "candidates": static_cands,
            }
        )

    export_payload = {
        "version": 2,
        "arena_id": spec.arena_id,
        "title": spec.title,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "contenders": manifest["contenders"],
        "prompts": static_prompts,
    }
    data_out = Path(data_out_path)
    data_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = data_out.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(export_payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_json, data_out)
    return {
        "exported_images": exported_images,
        "prompts": len(static_prompts),
        "img_dest_dir": str(dest_root),
        "data_out_path": str(data_out),
    }


def compute_leaderboard(
    manifest: Dict[str, Any],
    votes_data: Dict[str, Any],
) -> Dict[str, Any]:
    """Compute overall rankings, win rates, category breakdown, and cloud vs local split."""
    contenders = manifest.get("contenders") or {}
    prompt_by_id = {p["id"]: p for p in (manifest.get("prompts") or [])}
    arena_votes = votes_data.get(manifest.get("arena_id", "arena_v2")) or votes_data

    stats: Dict[str, Dict[str, Any]] = {}
    for cid, meta in contenders.items():
        stats[cid] = {
            "contender_id": cid,
            "label": meta.get("label", cid),
            "tier": meta.get("tier", "cloud"),
            "vendor": meta.get("vendor", ""),
            "grid_wins": 0,
            "grid_runner_ups": 0,
            "ko_champ_wins": 0,
            "ko_match_wins": 0,
            "ko_match_losses": 0,
            "points": 0,
            "appearances": 0,
            "by_category": {},
        }

    for p in manifest.get("prompts") or []:
        for cand in p.get("candidates") or []:
            cid = cand["contender_id"]
            if cid in stats:
                stats[cid]["appearances"] += 1

    grid_picks = arena_votes.get("grid") or {}
    voted_prompts = 0
    for pid, pick in grid_picks.items():
        if pid not in prompt_by_id:
            continue
        cat = prompt_by_id[pid]["category"]
        winner = pick.get("winner")
        runner = pick.get("runner_up")
        if winner in stats:
            voted_prompts += 1
            stats[winner]["grid_wins"] += 1
            stats[winner]["points"] += 3
            stats[winner]["by_category"][cat] = stats[winner]["by_category"].get(cat, 0) + 1
        if runner in stats and runner != winner:
            stats[runner]["grid_runner_ups"] += 1
            stats[runner]["points"] += 1

    ko_picks = arena_votes.get("knockout") or {}
    ko_prompts = 0
    for pid, rec in ko_picks.items():
        if pid not in prompt_by_id:
            continue
        cat = prompt_by_id[pid]["category"]
        champ = rec.get("champion")
        if champ in stats:
            ko_prompts += 1
            stats[champ]["ko_champ_wins"] += 1
            stats[champ]["points"] += 2
            stats[champ]["by_category"][cat] = stats[champ]["by_category"].get(cat, 0) + 1
        for m in rec.get("matches") or []:
            w = m.get("winner")
            l = m.get("loser")
            if w in stats:
                stats[w]["ko_match_wins"] += 1
                stats[w]["points"] += 1
            if l in stats:
                stats[l]["ko_match_losses"] += 1

    rankings = []
    for row in stats.values():
        total_wins = row["grid_wins"] + row["ko_champ_wins"]
        denom = max(1, voted_prompts + ko_prompts)
        row["total_prompt_wins"] = total_wins
        row["win_rate"] = round(total_wins / denom, 4) if (voted_prompts + ko_prompts) else 0.0
        ko_total = row["ko_match_wins"] + row["ko_match_losses"]
        row["ko_match_rate"] = round(row["ko_match_wins"] / ko_total, 4) if ko_total else 0.0
        rankings.append(row)

    rankings.sort(
        key=lambda r: (r["points"], r["total_prompt_wins"], r["ko_match_wins"], r["label"]),
        reverse=True,
    )

    tier_summary: Dict[str, Dict[str, Any]] = {
        "cloud": {"points": 0, "wins": 0, "models": 0},
        "local": {"points": 0, "wins": 0, "models": 0},
    }
    for r in rankings:
        t = r["tier"] if r["tier"] in tier_summary else "cloud"
        tier_summary[t]["points"] += r["points"]
        tier_summary[t]["wins"] += r["total_prompt_wins"]
        tier_summary[t]["models"] += 1

    return {
        "arena_id": manifest.get("arena_id", "arena_v2"),
        "voted_grid_prompts": voted_prompts,
        "voted_ko_prompts": ko_prompts,
        "total_prompts": len(prompt_by_id),
        "rankings": rankings,
        "tier_summary": tier_summary,
    }


def run_arena(args: argparse.Namespace) -> Dict[str, Any]:
    load_dotenv()
    spec = load_arena_spec(args.spec)
    out_root = Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    selected_models: Optional[set[str]] = None
    if args.models:
        selected_models = {slugify(m) for m in args.models.split(",") if m.strip()}
    selected_prompts: Optional[set[str]] = None
    if args.prompts:
        selected_prompts = {slugify(p) for p in args.prompts.split(",") if p.strip()}

    prompts = [p for p in spec.prompts if not selected_prompts or p.id in selected_prompts]
    contenders = [c for c in spec.contenders if not selected_models or c.id in selected_models]

    # Always emit manual queue so ChatGPT Images 2.6 drop pack is ready immediately.
    queue_path = write_manual_queue(spec, out_root)
    logging.info("Manual ChatGPT queue ready at %s", queue_path)

    timings: Dict[str, Dict[str, Any]] = {}
    spent_this_run = 0.0
    max_budget = float(args.max_budget_usd)

    # 1. Run Vertex contenders sequentially (concurrency=1, sleep between calls)
    vertex_contenders = [c for c in contenders if c.backend == "vertex"]
    if vertex_contenders and not args.skip_vertex:
        client = get_genai_client(use_vertexai=True)
        for c in vertex_contenders:
            for p in prompts:
                out_path = image_output_path(out_root, p.id, c.id)
                if out_path.exists() and not args.force:
                    logging.info("CACHE hit %s/%s", c.id, p.id)
                    continue
                if spent_this_run + c.est_cost_usd > max_budget:
                    logging.warning(
                        "Budget cap $%.2f reached (spent $%.2f); stopping Vertex loop.",
                        max_budget,
                        spent_this_run,
                    )
                    break
                logging.info("Vertex generating %s / %s ...", c.id, p.id)
                res = generate_vertex_image(
                    client,
                    c,
                    p,
                    out_path,
                    arena_id=spec.arena_id,
                    max_retries=args.max_retries,
                )
                spent_this_run += float(res.get("cost_usd", 0.0))
                timings[f"{p.id}/{c.id}"] = res
                logging.info(
                    "  saved %s (%.1fs, $%.4f)",
                    out_path.name,
                    res["elapsed_sec"],
                    res["cost_usd"],
                )
                if args.sleep_seconds > 0:
                    time.sleep(args.sleep_seconds)

    # 2. Run local ComfyUI contenders (model-outer loop to minimize VRAM reloads)
    comfy_contenders = [c for c in contenders if c.backend == "comfyui"]
    if comfy_contenders and not args.skip_local:
        env_for_comfy = dict(os.environ)
        if not env_for_comfy.get("LLAMA_SWAP_API_KEY"):
            try:
                import subprocess

                out_env = subprocess.check_output(
                    ["systemctl", "--user", "show-environment"],
                    text=True,
                    timeout=5,
                )
                for line in out_env.splitlines():
                    if line.startswith("LLAMA_SWAP_API_KEY="):
                        env_for_comfy["LLAMA_SWAP_API_KEY"] = line.split("=", 1)[1].strip()
                        break
            except Exception:
                pass
        comfy_url, comfy_key = resolve_comfy_endpoint(args.comfy_url, env=env_for_comfy)
        logging.info("Using ComfyUI endpoint: %s (auth=%s)", comfy_url, bool(comfy_key))
        for c in comfy_contenders:
            for idx, p in enumerate(prompts):
                out_path = image_output_path(out_root, p.id, c.id)
                if out_path.exists() and not args.force:
                    logging.info("CACHE hit %s/%s", c.id, p.id)
                    continue
                logging.info("ComfyUI generating %s / %s ...", c.id, p.id)
                res = generate_comfyui_image(
                    c,
                    p,
                    out_path,
                    comfy_url=comfy_url,
                    api_key=comfy_key,
                    seed=spec.seed + idx,
                )
                timings[f"{p.id}/{c.id}"] = res
                logging.info("  saved %s (%.1fs)", out_path.name, res["elapsed_sec"])

    # 3. Import any already-dropped manual files
    import_manual_uploads(spec, out_root, register_foundry=False)

    # 4. Save manifest & register into Asset Foundry
    manifest = build_and_save_manifest(spec, out_root, timings=timings)
    foundry_summary = None
    if not args.no_foundry:
        foundry_summary = register_arena_in_foundry(spec, out_root)
        logging.info("Registered in Asset Foundry: %s", foundry_summary)

    return {
        "out_dir": str(out_root),
        "spent_usd": round(spent_this_run, 4),
        "queue_path": str(queue_path),
        "foundry": foundry_summary,
        "manifest_path": str(out_root / "arena_manifest.json"),
        "prompts": len(manifest["prompts"]),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="overripe arena",
        description="MKBHD-style Blind Image Model Shootout Arena.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_run = sub.add_parser("run", help="Run automated models, emit manual queue, register in Foundry.")
    p_run.add_argument("--spec", default=DEFAULT_SPEC_PATH)
    p_run.add_argument("--out", default=DEFAULT_OUTPUT_ROOT)
    p_run.add_argument("--models", default=None, help="Comma-separated contender IDs to run.")
    p_run.add_argument("--prompts", default=None, help="Comma-separated prompt IDs to run.")
    p_run.add_argument("--sleep-seconds", type=float, default=6.0)
    p_run.add_argument("--max-budget-usd", type=float, default=5.0)
    p_run.add_argument("--max-retries", type=int, default=3)
    p_run.add_argument("--comfy-url", default=None)
    p_run.add_argument("--skip-vertex", action="store_true")
    p_run.add_argument("--skip-local", action="store_true")
    p_run.add_argument("--no-foundry", action="store_true")
    p_run.add_argument("--force", action="store_true")
    p_run.add_argument("--verbose", action="store_true")

    p_imp = sub.add_parser("import-manual", help="Import dropped ChatGPT Images 2.6 files idempotently.")
    p_imp.add_argument("--spec", default=DEFAULT_SPEC_PATH)
    p_imp.add_argument("--out", default=DEFAULT_OUTPUT_ROOT)
    p_imp.add_argument("--no-foundry", action="store_true")
    p_imp.add_argument("--verbose", action="store_true")

    p_exp = sub.add_parser("export", help="Export static WebP images + JSON for carteakey.dev.")
    p_exp.add_argument("--spec", default=DEFAULT_SPEC_PATH)
    p_exp.add_argument("--out", default=DEFAULT_OUTPUT_ROOT)
    p_exp.add_argument("--dest", required=True, help="Output directory for opaque WebP images.")
    p_exp.add_argument("--data-out", required=True, help="Output JSON path (e.g. src/_data/arenaV2.json).")
    p_exp.add_argument("--img-url-prefix", default="/img/arena-v2")
    p_exp.add_argument("--max-edge", type=int, default=1280)
    p_exp.add_argument("--webp-quality", type=int, default=84)
    p_exp.add_argument("--verbose", action="store_true")

    p_sc = sub.add_parser("score", help="Summarize arena votes into a leaderboard.")
    p_sc.add_argument("--spec", default=DEFAULT_SPEC_PATH)
    p_sc.add_argument("--out", default=DEFAULT_OUTPUT_ROOT)
    p_sc.add_argument("--votes", default=DEFAULT_VOTES_PATH)
    p_sc.add_argument("--json", dest="as_json", action="store_true")
    p_sc.add_argument("--verbose", action="store_true")

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(getattr(args, "verbose", False))

    if args.subcommand == "run":
        res = run_arena(args)
        print(json.dumps(res, indent=2))
        return 0

    if args.subcommand == "import-manual":
        spec = load_arena_spec(args.spec)
        res = import_manual_uploads(spec, args.out, register_foundry=not args.no_foundry)
        print(json.dumps({k: v for k, v in res.items() if k != "manifest"}, indent=2))
        return 0

    if args.subcommand == "export":
        spec = load_arena_spec(args.spec)
        res = export_static_arena(
            spec,
            args.out,
            img_dest_dir=args.dest,
            data_out_path=args.data_out,
            img_url_prefix=args.img_url_prefix,
            max_edge=args.max_edge,
            webp_quality=args.webp_quality,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.subcommand == "score":
        spec = load_arena_spec(args.spec)
        manifest = build_and_save_manifest(spec, args.out)
        votes_path = Path(args.votes)
        votes = json.loads(votes_path.read_text(encoding="utf-8")) if votes_path.exists() else {}
        board = compute_leaderboard(manifest, votes)
        if args.as_json:
            print(json.dumps(board, indent=2))
        else:
            print(f"=== {spec.title} Leaderboard ===")
            print(f"Grid prompts voted: {board['voted_grid_prompts']}/{board['total_prompts']} | KO prompts: {board['voted_ko_prompts']}/{board['total_prompts']}")
            for idx, r in enumerate(board["rankings"], start=1):
                print(
                    f"  {idx}. {r['label']:22s} [{r['tier']:5s}] "
                    f"pts={r['points']:3d}  wins={r['total_prompt_wins']:2d}  "
                    f"2nd={r['grid_runner_ups']:2d}  KO={r['ko_match_wins']}-{r['ko_match_losses']}"
                )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
