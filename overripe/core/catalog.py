"""Model catalog: the single registry of every model the pipeline can name.

One frozen ``ModelSpec`` per canonical model ID carries everything that used
to be scattered across parallel ``if/elif`` chains and dicts: the wire (API)
model ID and synthetic-variant image size, the cache slug and display label,
the provider, per-surface aliases (stylizer rotation vs. image grid), and
pricing (token rates, per-image output price, Veo per-second rate).

``STYLIZER_ALIASES`` / ``IMAGE_GRID_ALIASES`` and the ``model_*`` helpers are
derived views over ``MODEL_SPECS`` so existing callers keep working unchanged.
Pricing lives here now; ``overripe.core.models`` re-exports computed
``TOKEN_RATES`` / ``IMAGE_OUTPUT_PRICE`` / ``VEO_RATE_PER_SEC`` views and
``UsageMetrics`` reads rates through ``model_spec()``.

Pricing reference: https://ai.google.dev/gemini-api/docs/pricing (Google
Gemini API, paid tier, standard pricing, prompts <= 200k tokens; per-image
prices at the 1K/2K tier the pipeline caps frames at; Veo at 720p/1080p
"Standard"). Update the specs here when that page changes.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple


def _fallback_slug(model_id: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_id.lower()).strip("_")


def _infer_provider(model_id: str) -> str:
    if model_id.startswith("gemini-"):
        return "google"
    if model_id.startswith("imagen-"):
        return "google"
    if model_id.startswith("gpt-image-"):
        return "openai"
    if model_id.startswith("manual-"):
        return "manual"
    return "unknown"


@dataclass(frozen=True)
class ModelSpec:
    """One canonical model: wire mapping, cache identity, aliases, pricing."""

    model_id: str
    api_model: Optional[str] = None        # real provider ID (default: model_id)
    image_size: Optional[str] = None       # synthetic variant size, e.g. "2K"
    cache_slug: str = ""                   # derived from model_id when empty
    label: str = ""                        # derived from cache slug when empty
    provider: str = ""                     # derived from the ID prefix when empty
    input_per_1m: Optional[float] = None   # token pricing, per 1M tokens
    output_per_1m: Optional[float] = None  # output rate includes thinking tokens
    image_output_price: Optional[float] = None
    veo_rate_per_sec: Optional[float] = None
    stylizer_aliases: Tuple[str, ...] = ()
    grid_aliases: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.api_model is None:
            object.__setattr__(self, "api_model", self.model_id)
        if not self.cache_slug:
            object.__setattr__(self, "cache_slug", _fallback_slug(self.model_id))
        if not self.label:
            object.__setattr__(self, "label", self.cache_slug.upper())
        if not self.provider:
            object.__setattr__(self, "provider", _infer_provider(self.model_id))


# The video Director and the grid judge are the same job (a strong pro model
# reading visual content), so one canonical ID serves both. The legacy
# "gemini-3.1-pro" spec below is retained so historical usage under that ID
# stays priced; new calls use DIRECTOR_MODEL / JUDGE_MODEL.
DIRECTOR_MODEL = "gemini-3.1-pro-preview"
JUDGE_MODEL = "gemini-3.1-pro-preview"


MODEL_SPECS: Dict[str, ModelSpec] = {
    spec.model_id: spec
    for spec in [
        ModelSpec(
            "gemini-2.5-flash-image",
            cache_slug="nano_banana", label="NANO-BANANA",
            input_per_1m=0.30, output_per_1m=2.50, image_output_price=0.039,
            stylizer_aliases=("nano-banana", "gemini-2.5-flash-image"),
            grid_aliases=("nano-banana", "gemini-2.5-flash-image"),
        ),
        ModelSpec(
            "gemini-3.1-flash-image-preview",
            cache_slug="flash", label="FLASH",
            input_per_1m=0.50, output_per_1m=3.00, image_output_price=0.067,
            stylizer_aliases=("flash", "nano-banana-2", "gemini-3.1-flash-image-preview"),
            grid_aliases=("nano-banana-2", "flash-image", "gemini-3.1-flash-image-preview"),
        ),
        ModelSpec(
            "gemini-3-pro-image-preview",
            cache_slug="pro", label="PRO",
            input_per_1m=2.00, output_per_1m=12.00, image_output_price=0.134,
            stylizer_aliases=("pro", "nano-banana-pro", "gemini-3-pro-image-preview"),
            grid_aliases=("nano-banana-pro", "pro-image", "gemini-3-pro-image-preview"),
        ),
        ModelSpec(
            "gemini-3-pro-image-preview-2k",
            api_model="gemini-3-pro-image-preview", image_size="2K",
            cache_slug="pro_2k", label="PRO-2K",
            input_per_1m=2.00, output_per_1m=12.00, image_output_price=0.134,
            stylizer_aliases=("pro-2k", "nano-banana-pro-2k", "gemini-3-pro-image-preview-2k"),
        ),
        ModelSpec(
            "gemini-nano-banana-3",
            cache_slug="nano_banana_3", label="NANO-BANANA-3",
            input_per_1m=1.50, output_per_1m=7.50, image_output_price=0.0336,
            stylizer_aliases=("nano-banana-3", "nb3", "gemini-nano-banana-3"),
            grid_aliases=("nano-banana-3", "nb3", "gemini-nano-banana-3"),
        ),
        ModelSpec(
            "gemini-nano-banana-3-2k",
            api_model="gemini-nano-banana-3", image_size="2K",
            cache_slug="nano_banana_3_2k", label="NANO-BANANA-3-2K",
            input_per_1m=1.50, output_per_1m=7.50, image_output_price=0.0504,
            stylizer_aliases=("nano-banana-3-2k", "nb3-2k", "gemini-nano-banana-3-2k"),
            grid_aliases=("nano-banana-3-2k", "nb3-2k", "gemini-nano-banana-3-2k"),
        ),
        ModelSpec(
            "gemini-nano-banana-3-4k",
            api_model="gemini-nano-banana-3", image_size="4K",
            cache_slug="nano_banana_3_4k", label="NANO-BANANA-3-4K",
            input_per_1m=1.50, output_per_1m=7.50, image_output_price=0.1134,
            stylizer_aliases=("nano-banana-3-4k", "nb3-4k", "gemini-nano-banana-3-4k"),
            grid_aliases=("nano-banana-3-4k", "nb3-4k", "gemini-nano-banana-3-4k"),
        ),
        ModelSpec(
            "gemini-nano-banana-3-8k",
            api_model="gemini-nano-banana-3", image_size="8K",
            cache_slug="nano_banana_3_8k", label="NANO-BANANA-3-8K",
            input_per_1m=1.50, output_per_1m=7.50, image_output_price=0.3402,
            stylizer_aliases=("nano-banana-3-8k", "nb3-8k", "gemini-nano-banana-3-8k"),
            grid_aliases=("nano-banana-3-8k", "nb3-8k", "gemini-nano-banana-3-8k"),
        ),
        ModelSpec(
            "gpt-image-1.5",
            cache_slug="gpt_image_1_5_high", label="GPT-IMAGE-1.5-HIGH",
            input_per_1m=5.00, output_per_1m=10.00, image_output_price=0.133,
            stylizer_aliases=("gpt-image-1.5", "gpt-image-1.5-high-fidelity"),
        ),
        ModelSpec(
            "manual-chatgpt-images",
            cache_slug="chatgpt_manual", label="CHATGPT-MANUAL",
            stylizer_aliases=("chatgpt", "chatgpt-manual", "manual-chatgpt", "manual-chatgpt-images"),
        ),
        ModelSpec(
            "imagen-4.0-fast-generate-001",
            cache_slug="imagen_4_fast", label="IMAGEN-4-FAST",
            image_output_price=0.020,
            grid_aliases=("imagen-4-fast", "imagen-fast", "imagen-4.0-fast-generate-001"),
        ),
        ModelSpec(
            "imagen-4.0-generate-001",
            cache_slug="imagen_4_standard", label="IMAGEN-4-STANDARD",
            image_output_price=0.040,
            grid_aliases=("imagen-4", "imagen-4-standard", "imagen-standard", "imagen-4.0-generate-001"),
        ),
        ModelSpec(
            "imagen-4.0-ultra-generate-001",
            cache_slug="imagen_4_ultra", label="IMAGEN-4-ULTRA",
            image_output_price=0.060,
            grid_aliases=("imagen-4-ultra", "imagen-ultra", "imagen-4.0-ultra-generate-001"),
        ),
        # Text models (describer / director / judge): token-priced, no image rate.
        ModelSpec("gemini-3.1-flash-lite-preview", input_per_1m=0.25, output_per_1m=1.50),
        ModelSpec("gemini-3-flash-preview", input_per_1m=0.50, output_per_1m=3.00),
        ModelSpec("gemini-3.1-pro", input_per_1m=2.00, output_per_1m=12.00),
        ModelSpec("gemini-3.1-pro-preview", input_per_1m=2.00, output_per_1m=12.00),
        # Veo video models: per-second pricing only.
        ModelSpec("veo-3.1-fast-generate-preview", veo_rate_per_sec=0.15),
        ModelSpec("veo-3.1-generate-preview", veo_rate_per_sec=0.40),
        ModelSpec("veo-3.0-fast-generate-001", veo_rate_per_sec=0.15),
        ModelSpec("veo-3.0-generate-001", veo_rate_per_sec=0.40),
        ModelSpec("veo-2.0-generate-001", veo_rate_per_sec=0.35),
    ]
}


def _alias_table(field: str) -> Dict[str, str]:
    table: Dict[str, str] = {}
    for spec in MODEL_SPECS.values():
        for alias in getattr(spec, field):
            table[alias] = spec.model_id
    return table


STYLIZER_ALIASES: Dict[str, str] = _alias_table("stylizer_aliases")
IMAGE_GRID_ALIASES: Dict[str, str] = _alias_table("grid_aliases")


def model_spec(model_id: str) -> Optional[ModelSpec]:
    """The spec for a canonical model ID, or None if the ID is not catalogued."""
    return MODEL_SPECS.get(model_id)


def normalize_stylizer_model(value: str) -> str:
    key = value.strip().lower()
    if key in STYLIZER_ALIASES:
        return STYLIZER_ALIASES[key]
    raise ValueError(f"Unknown stylizer model: {value}")


def normalize_stylizer_models(values: Iterable[str]) -> List[str]:
    models = []
    for raw in values:
        for part in str(raw).split(","):
            part = part.strip()
            if part:
                models.append(normalize_stylizer_model(part))
    if not models:
        models.append(STYLIZER_ALIASES["flash"])
    return models


def normalize_image_grid_model(value: str) -> str:
    key = value.strip().lower()
    if key in IMAGE_GRID_ALIASES:
        return IMAGE_GRID_ALIASES[key]
    raise ValueError(f"Unknown image grid model: {value}")


def normalize_image_grid_models(values: Iterable[str]) -> List[str]:
    models = []
    for raw in values:
        for part in str(raw).split(","):
            part = part.strip()
            if part:
                models.append(normalize_image_grid_model(part))
    if not models:
        models = [
            IMAGE_GRID_ALIASES["nano-banana-3"],
            IMAGE_GRID_ALIASES["nano-banana-pro"],
            IMAGE_GRID_ALIASES["nano-banana-2"],
            IMAGE_GRID_ALIASES["imagen-4-fast"],
            IMAGE_GRID_ALIASES["imagen-4-standard"],
            IMAGE_GRID_ALIASES["imagen-4-ultra"],
        ]
    return models


def model_cache_slug(model_id: str) -> str:
    spec = MODEL_SPECS.get(model_id)
    if spec is not None:
        return spec.cache_slug
    return _fallback_slug(model_id)


def model_label(model_id: str) -> str:
    spec = MODEL_SPECS.get(model_id)
    if spec is not None:
        return spec.label
    return _fallback_slug(model_id).upper()


def model_provider(model_id: str) -> str:
    spec = MODEL_SPECS.get(model_id)
    if spec is not None:
        return spec.provider
    return _infer_provider(model_id)


def api_model_and_image_size(model_id: str) -> Tuple[str, Optional[str]]:
    """Map synthetic catalog variants (e.g. pro-2k, nano-banana-3-2k) to the real provider model ID and image size."""
    spec = MODEL_SPECS.get(model_id)
    if spec is not None:
        return spec.api_model or spec.model_id, spec.image_size
    return model_id, None


def rotation_signature(model_ids: List[str]) -> str:
    if len(model_ids) == 1:
        return model_cache_slug(model_ids[0])
    digest = hashlib.md5(",".join(model_ids).encode()).hexdigest()[:8]
    return f"rot_{digest}"
