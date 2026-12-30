import logging
import threading
from typing import TypedDict, List, Dict, Tuple, Optional

from overripe.core.catalog import MODEL_SPECS, model_spec

# Pricing lives in the ModelSpec catalog (overripe/core/catalog.py). The dicts
# below are computed views kept for backwards compatibility with existing
# importers; token output rates already include thinking tokens per Google's
# pricing page, and image prices are the 1K/2K tier (the pipeline caps frames
# at 1920x1080, so 4K is not reachable).
TOKEN_RATES: Dict[str, Tuple[float, float]] = {
    model_id: (spec.input_per_1m, spec.output_per_1m)
    for model_id, spec in MODEL_SPECS.items()
    if spec.input_per_1m is not None and spec.output_per_1m is not None
}

IMAGE_OUTPUT_PRICE: Dict[str, float] = {
    model_id: spec.image_output_price
    for model_id, spec in MODEL_SPECS.items()
    if spec.image_output_price is not None
}

VEO_RATE_PER_SEC: Dict[str, float] = {
    model_id: spec.veo_rate_per_sec
    for model_id, spec in MODEL_SPECS.items()
    if spec.veo_rate_per_sec is not None
}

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

    def add_video(self, model_id: str, seconds: float, is_batch: bool = False):
        # Veo is not supported by the Batch API today, so is_batch is accepted
        # for API symmetry but should never be True in practice.
        key = _bucket_key(model_id, is_batch)
        with self._lock:
            bucket = self.videos_by_model.setdefault(key, {"count": 0, "seconds": 0.0})
            bucket["count"] += 1
            bucket["seconds"] += seconds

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
            spec = model_spec(base)
            if spec is None or spec.input_per_1m is None or spec.output_per_1m is None:
                logging.debug(f"No token rate known for {key}; excluded from cost.")
                continue
            mult = BATCH_MULT if is_batch else 1.0
            total += (bucket["input"] / 1_000_000 * spec.input_per_1m) * mult
            total += ((bucket["output"] + bucket["thoughts"]) / 1_000_000 * spec.output_per_1m) * mult
        for key, n in self.images_by_model.items():
            base, is_batch = _split_key(key)
            spec = model_spec(base)
            if spec is None or spec.image_output_price is None:
                logging.debug(f"No image rate known for {key}; excluded from cost.")
                continue
            mult = BATCH_MULT if is_batch else 1.0
            total += n * spec.image_output_price * mult
        for key, bucket in self.videos_by_model.items():
            base, is_batch = _split_key(key)
            spec = model_spec(base)
            if spec is None or spec.veo_rate_per_sec is None:
                logging.debug(f"No video rate known for {key}; excluded from cost.")
                continue
            mult = BATCH_MULT if is_batch else 1.0
            total += bucket["seconds"] * spec.veo_rate_per_sec * mult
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
