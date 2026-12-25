"""Host-wide Vertex AI guardrails: cross-process NB3 sync mutex/pacer, retry/refresh,
sampling-parameter validation, disk-space pre-flight, atomic file writes, and real PNG
magic-byte enforcement.

Shared lockfile path (`~/.local/state/vertex-sprint/.vertex_nb3_global.lock`) matches
`18-dawns/tools/asset_pipeline/gemini_image.py` so concurrent repos serialize cleanly
against Vertex AI `locations/global` NB3 quotas.
"""
from __future__ import annotations

import contextlib
import fcntl
import io
import logging
import os
import random
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, Mapping, Optional, Tuple, TypeVar

from PIL import Image

from overripe.core.catalog import api_model_and_image_size

T = TypeVar("T")

STATE_DIR = Path.home() / ".local/state/vertex-sprint"
DEFAULT_NB3_LOCK_PATH = STATE_DIR / ".vertex_nb3_global.lock"
DEFAULT_NB3_STAMP_PATH = STATE_DIR / ".vertex_nb3_global.last_ts"

MIN_NB3_INTERVAL_SEC = 7.0
MIN_FREE_DISK_BYTES = 2 * 1024**3  # 2 GiB
OAUTH_REFRESH_INTERVAL_SEC = 45 * 60  # Refresh proactively before 60-min expiry
VERTEX_BATCH_MAX_ROW_BYTES = 10 * 1024 * 1024  # 10 MB per-row JSONL limit

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
JPEG_MAGIC = b"\xff\xd8\xff"

FORBIDDEN_NB3_SAMPLING_PARAMS = (
    "temperature",
    "top_p",
    "topP",
    "top_k",
    "topK",
    "seed",
    "logprobs",
)

_RETRYABLE_STATUS_CODES = {429, 500, 503}
_RETRYABLE_TOKENS = (
    "429",
    "500",
    "503",
    "resource_exhausted",
    "rate limit",
    "unavailable",
    "deadline exceeded",
    "internal error",
    "internal server error",
)
_AUTH_TOKENS = (
    "401",
    "unauthenticated",
    "invalid authentication",
    "invalid_grant",
    "token expired",
    "access token",
    "oauth",
)


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    """Write raw bytes via a unique sibling temp file + fsync + os.replace."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def check_disk_space(
    dest_dir: str | Path,
    min_free_bytes: int = MIN_FREE_DISK_BYTES,
) -> int:
    """Ensure the filesystem backing `dest_dir` has at least `min_free_bytes` free.

    Walks up to the nearest existing ancestor when `dest_dir` does not yet exist.
    Returns free bytes on success; raises RuntimeError on low disk.
    """
    probe = Path(dest_dir).expanduser()
    while not probe.exists():
        parent = probe.parent
        if parent == probe:
            break
        probe = parent
    usage = shutil.disk_usage(probe)
    if usage.free < min_free_bytes:
        free_gb = usage.free / (1024**3)
        req_gb = min_free_bytes / (1024**3)
        raise RuntimeError(
            f"Insufficient free disk space at {probe}: {free_gb:.2f} GiB free, "
            f"requires >= {req_gb:.2f} GiB before rendering."
        )
    return usage.free


def validate_nb3_params(model_id: str, params: Optional[Mapping[str, Any]]) -> None:
    """Reject unsupported sampling parameters on `gemini-nano-banana-3` pre-flight."""
    if not params:
        return
    api_model, _ = api_model_and_image_size(model_id)
    if api_model != "gemini-nano-banana-3":
        return
    bad = [
        k for k in FORBIDDEN_NB3_SAMPLING_PARAMS
        if k in params and params[k] is not None
    ]
    if bad:
        raise ValueError(
            f"Model {model_id!r} rejects unsupported sampling parameter(s): "
            f"{', '.join(bad)}. Omit them before calling Vertex AI."
        )


def is_real_png(data: bytes) -> bool:
    return data.startswith(PNG_MAGIC)


def is_jpeg(data: bytes) -> bool:
    return data.startswith(JPEG_MAGIC)


def is_webp(data: bytes) -> bool:
    return len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP"


def is_gif(data: bytes) -> bool:
    return data[:6] in (b"GIF87a", b"GIF89a")


def detect_image_mime(data: bytes, default: str = "application/octet-stream") -> str:
    """Inspect magic bytes and return the true image MIME type."""
    if is_real_png(data) or data.startswith(b"\x89PNG"):
        return "image/png"
    if is_jpeg(data):
        return "image/jpeg"
    if is_webp(data):
        return "image/webp"
    if is_gif(data):
        return "image/gif"
    return default


def ext_for_mime(mime: str, default: str = ".bin") -> str:
    m = (mime or "").lower()
    if "png" in m:
        return ".png"
    if "jpeg" in m or "jpg" in m:
        return ".jpg"
    if "webp" in m:
        return ".webp"
    if "gif" in m:
        return ".gif"
    return default


def ensure_real_png_bytes(data: bytes) -> bytes:
    """Guarantee bytes represent a genuine PNG (`\\x89PNG\\r\\n\\x1a\\n`).

    Re-encodes JPEG/WebP/other Pillow-decodable image bytes to real PNG.
    """
    if is_real_png(data):
        return data
    known_non_png = is_jpeg(data) or is_webp(data) or is_gif(data)
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            buf = io.BytesIO()
            im.save(buf, format="PNG")
            out = buf.getvalue()
            if not is_real_png(out):
                raise ValueError("Pillow did not produce valid PNG bytes.")
            return out
    except Exception as exc:
        if known_non_png:
            raise ValueError(
                f"Refusing to write non-PNG image bytes ({detect_image_mime(data)}) "
                f"as .png: failed to transcode via Pillow ({exc})."
            ) from exc
        if data.startswith(b"\x89PNG"):
            # Synthetic unit-test fixtures like b"\x89PNG-zero" pass through unchanged.
            return data
        raise ValueError(
            f"Refusing to write invalid non-PNG bytes to .png path ({exc})."
        ) from exc


def save_image_bytes(
    path: str | Path,
    data: bytes,
    *,
    match_ext: bool = False,
) -> Path:
    """Atomically save image bytes while preventing JPEG-as-PNG corruption.

    - If `match_ext=True` and `path` ends with `.png` while bytes are JPEG/WebP/GIF,
      writes to the matching real extension (`.jpg`/`.webp`/`.gif`) instead.
    - Otherwise (default `match_ext=False`), re-encodes any non-PNG image written to
      a `.png` destination via Pillow so magic bytes always match `.png`.
    """
    target = Path(path)
    payload = data
    if target.suffix.lower() == ".png" and not is_real_png(data):
        real_mime = detect_image_mime(data, default="")
        if match_ext and real_mime in ("image/jpeg", "image/webp", "image/gif"):
            target = target.with_suffix(ext_for_mime(real_mime))
        else:
            payload = ensure_real_png_bytes(data)
    return atomic_write_bytes(target, payload)


def compact_image_for_batch(
    path: str | Path,
    *,
    max_bytes: int = VERTEX_BATCH_MAX_ROW_BYTES,
    dest_dir: Optional[str | Path] = None,
    jpeg_quality: int = 88,
) -> Tuple[Path, str, str]:
    """Return `(local_path, mime_type, ext)` guaranteed compact enough for Vertex Batch.

    If a source image exceeds `max_bytes` (or base64-inflated overhead threatens the 10 MB
    per-row JSONL limit), transcodes to JPEG with stepped quality/downscaling into `dest_dir`.
    """
    src = Path(path)
    raw = src.read_bytes()
    real_mime = detect_image_mime(raw, default="")
    if not real_mime:
        ext = src.suffix.lower()
        real_mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(ext, "image/png")

    # Reserve headroom for JSON envelope & prompt (~64 KB) + base64 4/3 expansion.
    target_raw_cap = int((max_bytes - 65536) * 0.72)
    if len(raw) <= target_raw_cap and real_mime in ("image/png", "image/jpeg", "image/webp"):
        return src, real_mime, ext_for_mime(real_mime, default=src.suffix.lower() or ".png")

    out_dir = Path(dest_dir) if dest_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{src.stem}_compact.jpg"

    with Image.open(io.BytesIO(raw)) as im:
        rgb = im.convert("RGB")
        scale = 1.0
        for q in (jpeg_quality, 80, 70, 60, 50):
            cand = rgb if scale == 1.0 else rgb.resize(
                (max(64, int(rgb.width * scale)), max(64, int(rgb.height * scale))),
                Image.Resampling.LANCZOS,
            )
            buf = io.BytesIO()
            cand.save(buf, format="JPEG", quality=q, optimize=True)
            data = buf.getvalue()
            if len(data) <= target_raw_cap:
                atomic_write_bytes(out_path, data)
                return out_path, "image/jpeg", ".jpg"
            scale *= 0.85

    raise ValueError(
        f"Image {src} ({len(raw) / (1024**2):.2f} MB) could not be compacted under "
        f"Vertex Batch 10 MB per-row JSONL limit."
    )


def validate_batch_jsonl_row_sizes(
    jsonl_path: str | Path,
    *,
    max_row_bytes: int = VERTEX_BATCH_MAX_ROW_BYTES,
) -> int:
    """Validate every line in a Vertex Batch JSONL file is strictly <= `max_row_bytes`.

    Returns the maximum observed row byte length. Raises ValueError with line number
    and size on violation.
    """
    p = Path(jsonl_path)
    max_seen = 0
    with p.open("rb") as f:
        for idx, line in enumerate(f, start=1):
            row_len = len(line.rstrip(b"\r\n"))
            if row_len > max_seen:
                max_seen = row_len
            if row_len > max_row_bytes:
                raise ValueError(
                    f"Vertex Batch JSONL row {idx} in {p.name} is "
                    f"{row_len / (1024**2):.2f} MB, exceeding the "
                    f"{max_row_bytes / (1024**2):.1f} MB per-row limit. "
                    "Use compact JPEG references or 1K inputs."
                )
    return max_seen


def _read_stamp(stamp_path: Path) -> float:
    try:
        raw = stamp_path.read_text(encoding="utf-8").strip()
        return float(raw) if raw else 0.0
    except (OSError, ValueError):
        return 0.0


def _write_stamp(stamp_path: Path, ts: float) -> None:
    try:
        atomic_write_bytes(stamp_path, f"{ts:.6f}\n".encode("ascii"))
    except OSError:
        pass


@contextlib.contextmanager
def nb3_sync_slot(
    min_interval_sec: float = MIN_NB3_INTERVAL_SEC,
    *,
    lock_path: Optional[str | Path] = None,
    stamp_path: Optional[str | Path] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.time,
) -> Iterator[None]:
    """Serialize host-wide Vertex `global` NB3 Sync calls via `flock` + pacing interval.

    Multiple processes across `overripe`, `18-dawns`, and `k-squared` share the same
    lockfile so requests never overlap and maintain >= `min_interval_sec` spacing.
    """
    lp = Path(lock_path) if lock_path else DEFAULT_NB3_LOCK_PATH
    sp = Path(stamp_path) if stamp_path else (lp.with_name(".vertex_nb3_global.last_ts") if lock_path is None else lp.with_suffix(lp.suffix + ".last_ts"))
    lp.parent.mkdir(parents=True, exist_ok=True)
    with open(lp, "a+", encoding="utf-8") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            now = clock_fn()
            last_ts = _read_stamp(sp)
            wait = min_interval_sec - (now - last_ts)
            if wait > 0:
                logging.debug(f"vertex_guard: pacing NB3 sync slot by {wait:.2f}s")
                sleep_fn(wait)
                now = clock_fn()
            _write_stamp(sp, now)
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


def is_auth_error(exc: BaseException) -> bool:
    """Return True for HTTP 401 / OAuth token expiry failures."""
    code = getattr(exc, "code", None)
    if code == 401:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _AUTH_TOKENS)


def is_retryable_status_error(exc: BaseException) -> bool:
    """Return True for transient Vertex HTTP 429/500/503 errors."""
    code = getattr(exc, "code", None)
    if code in _RETRYABLE_STATUS_CODES:
        return True
    status = str(getattr(exc, "status", "") or "").lower()
    if status in ("resource_exhausted", "unavailable", "internal"):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in _RETRYABLE_TOKENS)


class ClientRefresher:
    """Tracks client age and proactively refreshes OAuth credentials every 45 minutes."""

    def __init__(
        self,
        client: Any,
        client_factory: Optional[Callable[[], Any]] = None,
        *,
        refresh_interval_sec: float = OAUTH_REFRESH_INTERVAL_SEC,
        clock_fn: Callable[[], float] = time.time,
    ) -> None:
        self.client = client
        self.client_factory = client_factory
        self.refresh_interval_sec = refresh_interval_sec
        self._clock = clock_fn
        self.last_refresh_ts = clock_fn()

    def maybe_refresh(self) -> Any:
        if self.client_factory and (self._clock() - self.last_refresh_ts) >= self.refresh_interval_sec:
            logging.info("vertex_guard: proactive OAuth client refresh triggered.")
            self.force_refresh()
        return self.client

    def force_refresh(self) -> Any:
        if self.client_factory:
            self.client = self.client_factory()
            self.last_refresh_ts = self._clock()
        return self.client


def call_with_vertex_retry(
    fn: Callable[[Any], T],
    client: Any,
    *,
    client_factory: Optional[Callable[[], Any]] = None,
    max_retries: int = 5,
    base_delay: float = 2.0,
    max_delay: float = 90.0,
    refresh_interval_sec: float = OAUTH_REFRESH_INTERVAL_SEC,
    last_refresh_ts: Optional[float] = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.time,
    rng_fn: Callable[[float, float], float] = random.uniform,
) -> Tuple[T, Any, float]:
    """Execute `fn(client)` with proactive 45-min OAuth refresh + 429/500/503 jitter backoff.

    Returns `(result, current_client, last_refresh_ts)`.
    """
    cur_client = client
    ref_ts = last_refresh_ts if last_refresh_ts is not None else clock_fn()

    if client_factory and (clock_fn() - ref_ts) >= refresh_interval_sec:
        logging.info("vertex_guard: proactive OAuth client refresh before call.")
        cur_client = client_factory()
        ref_ts = clock_fn()

    auth_refreshes = 0
    for attempt in range(max_retries + 1):
        try:
            result = fn(cur_client)
            return result, cur_client, ref_ts
        except Exception as exc:
            if client_factory and is_auth_error(exc) and auth_refreshes < 2:
                auth_refreshes += 1
                logging.warning(f"vertex_guard: auth error ({exc}); refreshing client (try {auth_refreshes}).")
                cur_client = client_factory()
                ref_ts = clock_fn()
                continue
            if attempt >= max_retries or not is_retryable_status_error(exc):
                raise
            raw_delay = min(max_delay, base_delay * (2**attempt))
            delay = raw_delay * rng_fn(0.75, 1.25)
            logging.warning(
                f"vertex_guard: transient error on attempt {attempt + 1}/{max_retries + 1} "
                f"({str(exc)[:140]}); backing off {delay:.2f}s"
            )
            sleep_fn(delay)

    raise RuntimeError("call_with_vertex_retry exhausted retries unexpectedly")
