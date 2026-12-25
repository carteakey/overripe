import logging
import threading
from typing import TypedDict, List, Dict, Tuple, Optional

# Pricing reference: https://ai.google.dev/gemini-api/docs/pricing (Google Gemini API, paid tier, standard pricing,
# prompts <= 200k tokens). Update when that page changes.

# (input_per_1M, output_per_1M). Output price already includes thinking tokens
# per Google's pricing page.
TOKEN_RATES: Dict[str, Tuple[float, float]] = {
    "gemini-2.5-flash-image":         (0.30, 2.50),
    "gemini-3.1-flash-lite-preview":  (0.25, 1.50),
    "gemini-3.1-flash-image-preview": (0.50, 3.00),
    "gemini-3.1-flash-image":         (0.50, 3.00),
    "gemini-3-pro-image-preview":     (2.00, 12.00),
    "gemini-3-pro-image-preview-2k":  (2.00, 12.00),
    "gemini-nano-banana-3":           (1.50, 7.50),
    "gemini-nano-banana-3-2k":        (1.50, 7.50),
    "gemini-nano-banana-3-4k":        (1.50, 7.50),
    "gemini-nano-banana-3-8k":        (1.50, 7.50),
    "gemini-3-flash-preview":         (0.50, 3.00),
    "gemini-3.8-flash":               (0.50, 3.00),
    "gemini-4-neon":                  (0.50, 3.00),
    "gemini-3.1-pro":                 (2.00, 12.00),
    "gemini-3.1-pro-preview":         (2.00, 12.00),
    "gpt-image-1.5":                  (5.00, 10.00),
}

# Per-image output price at 1K or 2K resolution. The pipeline caps frames at
# 1920x1080 (extractor.py), so 1K/2K tier applies; 4K is not reachable.
IMAGE_OUTPUT_PRICE: Dict[str, float] = {
    "gemini-2.5-flash-image":         0.039,
    "gemini-3.1-flash-image-preview": 0.067,
    "gemini-3.1-flash-image":         0.067,
    "gemini-3-pro-image-preview":     0.134,
    "gemini-3-pro-image-preview-2k":  0.134,
    "gemini-nano-banana-3":           0.0336,
    "gemini-nano-banana-3-2k":        0.0504,
    "gemini-nano-banana-3-4k":        0.1134,
    "gemini-nano-banana-3-8k":        0.3402,
    "gpt-image-1.5":                  0.133,
    "imagen-4.0-fast-generate-001":   0.020,
    "imagen-4.0-generate-001":        0.040,
    "imagen-4.0-ultra-generate-001":  0.060,
}

# Veo: per-second price at 720p/1080p ("Standard" resolution in the pricing doc).
# Rates in VEO_RATE_PER_SEC reflect audio-on generation (generate_audio=True).
VEO_RATE_PER_SEC: Dict[str, float] = {
    "veo-3.1-fast-generate-001":     0.15,
    "veo-3.1-generate-001":          0.40,
    "veo-3.1-lite-generate-001":     0.10,
    "veo-3.1-fast-generate-preview": 0.15,
    "veo-3.1-generate-preview":      0.40,
    "veo-3.0-fast-generate-001":     0.15,
    "veo-3.0-generate-001":          0.40,
    "veo-2.0-generate-001":          0.35,
}

# Video-only Veo rates when generate_audio=False.
VEO_RATE_PER_SEC_NO_AUDIO: Dict[str, float] = {
    "veo-3.1-fast-generate-001":     0.10,
    "veo-3.1-generate-001":          0.20,
    "veo-3.1-lite-generate-001":     0.05,
    "veo-3.1-fast-generate-preview": 0.10,
    "veo-3.1-generate-preview":      0.20,
    "veo-3.0-fast-generate-001":     0.10,
    "veo-3.0-generate-001":          0.20,
    "veo-2.0-generate-001":          0.35,
}


def veo_rate_per_sec(model_id: str, *, generate_audio: bool = True) -> Optional[float]:
    """Return per-second Veo USD price parameterized by `generate_audio`."""
    table = VEO_RATE_PER_SEC if generate_audio else VEO_RATE_PER_SEC_NO_AUDIO
    return table.get(model_id)

# Gemini Batch API bills at 50% of interactive rates. Apply to both token and
# image costs for any call routed through client.batches.*.
BATCH_MULT: float = 0.5
_BATCH_SUFFIX: str = ":batch"


def _bucket_key(model_id: str, is_batch: bool) -> str:
    """Return the dict key we store costs under. Batch calls get a ':batch'
    suffix so sync and batch costs stay separated per model."""
    return f"{model_id}{_BATCH_SUFFIX}" if is_batch else model_id


def _split_key(key: str) -> Tuple[str, bool]:
    """Inverse of _bucket_key. Returns (base_model_id, is_batch)."""
    if key.endswith(_BATCH_SUFFIX):
        return key[: -len(_BATCH_SUFFIX)], True
    return key, False


class UsageMetrics:
    def __init__(self, model_tier: str = "flash", backend: Optional[str] = None):
        self.model_tier = model_tier
        self.backend = backend
        self._lock = threading.Lock()
        self.tokens: Dict[str, Dict[str, int]] = {}
        self.images_by_model: Dict[str, int] = {}
        self.videos_by_model: Dict[str, Dict[str, float]] = {}
        self.descriptions_generated = 0

    def add_usage(self, response, model_id: str, is_batch: bool = False):
        if isinstance(response, dict):
            meta = response.get("usageMetadata") or response.get("usage_metadata")
        else:
            meta = getattr(response, "usage_metadata", None)
        if meta is None:
            logging.debug(f"No usage_metadata on response from {model_id}; tokens not counted.")
            return
        if isinstance(meta, dict):
            prompt = meta.get("promptTokenCount") or meta.get("prompt_token_count") or 0
            candidates = meta.get("candidatesTokenCount") or meta.get("candidates_token_count") or 0
            thoughts = meta.get("thoughtsTokenCount") or meta.get("thoughts_token_count") or 0
            cached = meta.get("cachedContentTokenCount") or meta.get("cached_content_token_count") or 0
        else:
            prompt = getattr(meta, "prompt_token_count", 0) or 0
            candidates = getattr(meta, "candidates_token_count", 0) or 0
            thoughts = getattr(meta, "thoughts_token_count", 0) or 0
            cached = getattr(meta, "cached_content_token_count", 0) or 0
        key = _bucket_key(model_id, is_batch)
        with self._lock:
            bucket = self.tokens.setdefault(
                key, {"input": 0, "output": 0, "thoughts": 0, "cached": 0}
            )
            bucket["input"] += prompt
            bucket["output"] += candidates
            bucket["thoughts"] += thoughts
            bucket["cached"] += cached

    def add_image(self, model_id: str, is_batch: bool = False):
        key = _bucket_key(model_id, is_batch)
        with self._lock:
            self.images_by_model[key] = self.images_by_model.get(key, 0) + 1

    def add_description(self):
        with self._lock:
            self.descriptions_generated += 1

    def add_video(self, model_id: str, seconds: float, is_batch: bool = False, *, generate_audio: bool = True):
        # Veo is not supported by the Batch API today, so is_batch is accepted
        # for API symmetry but should never be True in practice.
        key = _bucket_key(model_id, is_batch)
        with self._lock:
            bucket = self.videos_by_model.setdefault(
                key, {"count": 0, "seconds": 0.0, "audio_seconds": 0.0, "no_audio_seconds": 0.0}
            )
            bucket["count"] += 1
            bucket["seconds"] += seconds
            if generate_audio:
                bucket["audio_seconds"] = bucket.get("audio_seconds", 0.0) + seconds
            else:
                bucket["no_audio_seconds"] = bucket.get("no_audio_seconds", 0.0) + seconds

    @property
    def total_images(self) -> int:
        return sum(self.images_by_model.values())

    @property
    def total_video_seconds(self) -> float:
        return sum(b["seconds"] for b in self.videos_by_model.values())

    @property
    def total_videos(self) -> int:
        return int(sum(b["count"] for b in self.videos_by_model.values()))

    @property
    def total_input_tokens(self) -> int:
        return sum(b["input"] for b in self.tokens.values())

    @property
    def total_output_tokens(self) -> int:
        # Thinking is billed at the output rate; report them together.
        return sum(b["output"] + b["thoughts"] for b in self.tokens.values())

    def _compute_cost(self) -> float:
        total = 0.0
        for key, bucket in self.tokens.items():
            base, is_batch = _split_key(key)
            rates = TOKEN_RATES.get(base)
            if rates is None:
                logging.debug(f"No token rate known for {key}; excluded from cost.")
                continue
            in_rate, out_rate = rates
            mult = BATCH_MULT if is_batch else 1.0
            total += (bucket["input"] / 1_000_000 * in_rate) * mult
            total += ((bucket["output"] + bucket["thoughts"]) / 1_000_000 * out_rate) * mult
        for key, n in self.images_by_model.items():
            base, is_batch = _split_key(key)
            rate = IMAGE_OUTPUT_PRICE.get(base)
            if rate is None:
                logging.debug(f"No image rate known for {key}; excluded from cost.")
                continue
            mult = BATCH_MULT if is_batch else 1.0
            total += n * rate * mult
        for key, bucket in self.videos_by_model.items():
            base, is_batch = _split_key(key)
            rate_audio = veo_rate_per_sec(base, generate_audio=True)
            rate_no_audio = veo_rate_per_sec(base, generate_audio=False)
            if rate_audio is None and rate_no_audio is None:
                logging.debug(f"No video rate known for {key}; excluded from cost.")
                continue
            mult = BATCH_MULT if is_batch else 1.0
            if "audio_seconds" in bucket or "no_audio_seconds" in bucket:
                a_secs = float(bucket.get("audio_seconds", 0.0))
                n_secs = float(bucket.get("no_audio_seconds", 0.0))
                total += (a_secs * (rate_audio or 0.0) + n_secs * (rate_no_audio or rate_audio or 0.0)) * mult
            else:
                total += bucket["seconds"] * (rate_audio or 0.0) * mult
        return total

    def __str__(self):
        total_cost = self._compute_cost()
        lines = [
            "",
            "=" * 44,
            f"   ESTIMATED SESSION COST ({self.model_tier.upper()})",
            "=" * 44,
        ]
        if self.backend:
            lines.append(f"Backend                : {self.backend}")
        lines.extend([
            f"Descriptions generated : {self.descriptions_generated}",
            f"Images stylized        : {self.total_images}",
            f"Veo videos             : {self.total_videos} ({self.total_video_seconds:.1f}s)",
        ])
        if self.images_by_model:
            lines.append("-" * 44)
            lines.append("Images by model:")
            for key, n in self.images_by_model.items():
                base, is_batch = _split_key(key)
                tag = " [batch 50%]" if is_batch else ""
                lines.append(f"  {base}{tag}: {n}")
        if self.tokens:
            lines.append("-" * 44)
            lines.append("Tokens by model:")
            for key, bucket in self.tokens.items():
                base, is_batch = _split_key(key)
                tag = " [batch 50%]" if is_batch else ""
                line = f"  {base}{tag}: {bucket['input']} in / {bucket['output']} out"
                if bucket["thoughts"]:
                    line += f" (+{bucket['thoughts']} thought)"
                if bucket["cached"]:
                    line += f" [{bucket['cached']} cached]"
                lines.append(line)
        lines.append("-" * 44)
        lines.append(f"Total Est. Cost: ${total_cost:.4f}")
        lines.append("=" * 44)
        return "\n".join(lines)


    @property
    def total_cost_usd(self) -> float:
        return self._compute_cost()

    def record_to_ledger(
        self,
        *,
        session_id: str = "",
        workflow: str = "overripe",
        style: str = "",
        ledger_path: Optional[str] = None,
    ) -> Optional[str]:
        """Append a single JSONL cost entry to the shared sprint spend ledger when billable work occurred."""
        if self.total_images == 0 and self.total_videos == 0 and self.total_input_tokens == 0 and self.total_output_tokens == 0:
            return None
        import datetime, json, os
        target = ledger_path or os.getenv("OVERRIPE_LEDGER_PATH") or os.path.expanduser(
            "~/.local/state/vertex-sprint/ledger.jsonl"
        )
        os.makedirs(os.path.dirname(target), exist_ok=True)
        cost_usd = round(self._compute_cost(), 6)
        fx_cad = float(os.getenv("OVERRIPE_USD_TO_CAD", "1.387"))
        entry = {
            "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "source": "overripe",
            "workflow": workflow,
            "session_id": session_id,
            "style": style,
            "backend": self.backend or "",
            "model_tier": self.model_tier,
            "images_by_model": dict(self.images_by_model),
            "videos_by_model": {k: dict(v) for k, v in self.videos_by_model.items()},
            "tokens_by_model": {k: dict(v) for k, v in self.tokens.items()},
            "est_cost_usd": cost_usd,
            "est_cost_cad": round(cost_usd * fx_cad, 6),
        }
        with open(target, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
        return target


def estimate_images_cost_usd(model_ids: List[str], count: int, *, is_batch: bool = False) -> float:
    """Estimate total USD cost for `count` images spread round-robin across `model_ids`."""
    if count <= 0 or not model_ids:
        return 0.0
    mult = BATCH_MULT if is_batch else 1.0
    total = 0.0
    for i in range(count):
        m = model_ids[i % len(model_ids)]
        rate = IMAGE_OUTPUT_PRICE.get(m, 0.0504)
        total += rate * mult
    return total


class FrameInfo(TypedDict):
    path: str
    original_frame_index: int


class QuotaExceededError(Exception):
    pass


class Scene(TypedDict, total=False):
    scene_index: int
    start_frame: int
    end_frame: int
    frames: List[FrameInfo]
    stylized_frames: List[FrameInfo]
    description: str
