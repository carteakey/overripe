import dataclasses
import os
import sys
import tempfile
import unittest


from overripe.workflows.trailer import load_config
from overripe.workflows.batch_pull import _resolve_model_id
from overripe.core.catalog import (
    DIRECTOR_MODEL,
    IMAGE_GRID_ALIASES,
    JUDGE_MODEL,
    MODEL_SPECS,
    STYLIZER_ALIASES,
    api_model_and_image_size,
    model_cache_slug,
    model_label,
    model_provider,
    model_spec,
    normalize_image_grid_model,
    normalize_image_grid_models,
    normalize_stylizer_model,
    normalize_stylizer_models,
    rotation_signature,
)
from overripe.core.models import IMAGE_OUTPUT_PRICE, TOKEN_RATES, VEO_RATE_PER_SEC


# Golden tables from before the ModelSpec unification (commit 1e1c14c pricing
# and aliases). The catalog must preserve every entry exactly.
EXPECTED_STYLIZER_ALIASES = {
    "nano-banana": "gemini-2.5-flash-image",
    "gemini-2.5-flash-image": "gemini-2.5-flash-image",
    "flash": "gemini-3.1-flash-image-preview",
    "nano-banana-2": "gemini-3.1-flash-image-preview",
    "gemini-3.1-flash-image-preview": "gemini-3.1-flash-image-preview",
    "pro": "gemini-3-pro-image-preview",
    "nano-banana-pro": "gemini-3-pro-image-preview",
    "gemini-3-pro-image-preview": "gemini-3-pro-image-preview",
    "pro-2k": "gemini-3-pro-image-preview-2k",
    "nano-banana-pro-2k": "gemini-3-pro-image-preview-2k",
    "gemini-3-pro-image-preview-2k": "gemini-3-pro-image-preview-2k",
    "nano-banana-3": "gemini-nano-banana-3",
    "nb3": "gemini-nano-banana-3",
    "gemini-nano-banana-3": "gemini-nano-banana-3",
    "nano-banana-3-2k": "gemini-nano-banana-3-2k",
    "nb3-2k": "gemini-nano-banana-3-2k",
    "gemini-nano-banana-3-2k": "gemini-nano-banana-3-2k",
    "nano-banana-3-4k": "gemini-nano-banana-3-4k",
    "nb3-4k": "gemini-nano-banana-3-4k",
    "gemini-nano-banana-3-4k": "gemini-nano-banana-3-4k",
    "nano-banana-3-8k": "gemini-nano-banana-3-8k",
    "nb3-8k": "gemini-nano-banana-3-8k",
    "gemini-nano-banana-3-8k": "gemini-nano-banana-3-8k",
    "gpt-image-1.5": "gpt-image-1.5",
    "gpt-image-1.5-high-fidelity": "gpt-image-1.5",
    "chatgpt": "manual-chatgpt-images",
    "chatgpt-manual": "manual-chatgpt-images",
    "manual-chatgpt": "manual-chatgpt-images",
    "manual-chatgpt-images": "manual-chatgpt-images",
}
EXPECTED_IMAGE_GRID_ALIASES = {
    "nano-banana": "gemini-2.5-flash-image",
    "gemini-2.5-flash-image": "gemini-2.5-flash-image",
    "nano-banana-2": "gemini-3.1-flash-image-preview",
    "flash-image": "gemini-3.1-flash-image-preview",
    "gemini-3.1-flash-image-preview": "gemini-3.1-flash-image-preview",
    "nano-banana-pro": "gemini-3-pro-image-preview",
    "pro-image": "gemini-3-pro-image-preview",
    "gemini-3-pro-image-preview": "gemini-3-pro-image-preview",
    "nano-banana-3": "gemini-nano-banana-3",
    "nb3": "gemini-nano-banana-3",
    "gemini-nano-banana-3": "gemini-nano-banana-3",
    "nano-banana-3-2k": "gemini-nano-banana-3-2k",
    "nb3-2k": "gemini-nano-banana-3-2k",
    "gemini-nano-banana-3-2k": "gemini-nano-banana-3-2k",
    "nano-banana-3-4k": "gemini-nano-banana-3-4k",
    "nb3-4k": "gemini-nano-banana-3-4k",
    "gemini-nano-banana-3-4k": "gemini-nano-banana-3-4k",
    "nano-banana-3-8k": "gemini-nano-banana-3-8k",
    "nb3-8k": "gemini-nano-banana-3-8k",
    "gemini-nano-banana-3-8k": "gemini-nano-banana-3-8k",
    "imagen-4-fast": "imagen-4.0-fast-generate-001",
    "imagen-fast": "imagen-4.0-fast-generate-001",
    "imagen-4.0-fast-generate-001": "imagen-4.0-fast-generate-001",
    "imagen-4": "imagen-4.0-generate-001",
    "imagen-4-standard": "imagen-4.0-generate-001",
    "imagen-standard": "imagen-4.0-generate-001",
    "imagen-4.0-generate-001": "imagen-4.0-generate-001",
    "imagen-4-ultra": "imagen-4.0-ultra-generate-001",
    "imagen-ultra": "imagen-4.0-ultra-generate-001",
    "imagen-4.0-ultra-generate-001": "imagen-4.0-ultra-generate-001",
}
EXPECTED_TOKEN_RATES = {
    "gemini-2.5-flash-image": (0.30, 2.50),
    "gemini-3.1-flash-lite-preview": (0.25, 1.50),
    "gemini-3.1-flash-image-preview": (0.50, 3.00),
    "gemini-3-pro-image-preview": (2.00, 12.00),
    "gemini-3-pro-image-preview-2k": (2.00, 12.00),
    "gemini-nano-banana-3": (1.50, 7.50),
    "gemini-nano-banana-3-2k": (1.50, 7.50),
    "gemini-nano-banana-3-4k": (1.50, 7.50),
    "gemini-nano-banana-3-8k": (1.50, 7.50),
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-pro": (2.00, 12.00),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gpt-image-1.5": (5.00, 10.00),
}
EXPECTED_IMAGE_OUTPUT_PRICE = {
    "gemini-2.5-flash-image": 0.039,
    "gemini-3.1-flash-image-preview": 0.067,
    "gemini-3-pro-image-preview": 0.134,
    "gemini-3-pro-image-preview-2k": 0.134,
    "gemini-nano-banana-3": 0.0336,
    "gemini-nano-banana-3-2k": 0.0504,
    "gemini-nano-banana-3-4k": 0.1134,
    "gemini-nano-banana-3-8k": 0.3402,
    "gpt-image-1.5": 0.133,
    "imagen-4.0-fast-generate-001": 0.020,
    "imagen-4.0-generate-001": 0.040,
    "imagen-4.0-ultra-generate-001": 0.060,
}
EXPECTED_VEO_RATE_PER_SEC = {
    "veo-3.1-fast-generate-preview": 0.15,
    "veo-3.1-generate-preview": 0.40,
    "veo-3.0-fast-generate-001": 0.15,
    "veo-3.0-generate-001": 0.40,
    "veo-2.0-generate-001": 0.35,
}
EXPECTED_SLUGS = {
    "gemini-2.5-flash-image": "nano_banana",
    "gemini-3.1-flash-image-preview": "flash",
    "gemini-3-pro-image-preview": "pro",
    "gemini-3-pro-image-preview-2k": "pro_2k",
    "gemini-nano-banana-3": "nano_banana_3",
    "gemini-nano-banana-3-2k": "nano_banana_3_2k",
    "gemini-nano-banana-3-4k": "nano_banana_3_4k",
    "gemini-nano-banana-3-8k": "nano_banana_3_8k",
    "gpt-image-1.5": "gpt_image_1_5_high",
    "manual-chatgpt-images": "chatgpt_manual",
    "imagen-4.0-fast-generate-001": "imagen_4_fast",
    "imagen-4.0-generate-001": "imagen_4_standard",
    "imagen-4.0-ultra-generate-001": "imagen_4_ultra",
}
EXPECTED_LABELS = {
    "gemini-2.5-flash-image": "NANO-BANANA",
    "gemini-3.1-flash-image-preview": "FLASH",
    "gemini-3-pro-image-preview": "PRO",
    "gemini-3-pro-image-preview-2k": "PRO-2K",
    "gemini-nano-banana-3": "NANO-BANANA-3",
    "gemini-nano-banana-3-2k": "NANO-BANANA-3-2K",
    "gemini-nano-banana-3-4k": "NANO-BANANA-3-4K",
    "gemini-nano-banana-3-8k": "NANO-BANANA-3-8K",
    "gpt-image-1.5": "GPT-IMAGE-1.5-HIGH",
    "manual-chatgpt-images": "CHATGPT-MANUAL",
    "imagen-4.0-fast-generate-001": "IMAGEN-4-FAST",
    "imagen-4.0-generate-001": "IMAGEN-4-STANDARD",
    "imagen-4.0-ultra-generate-001": "IMAGEN-4-ULTRA",
}
EXPECTED_API_AND_SIZE = {
    "gemini-3-pro-image-preview-2k": ("gemini-3-pro-image-preview", "2K"),
    "gemini-nano-banana-3-2k": ("gemini-nano-banana-3", "2K"),
    "gemini-nano-banana-3-4k": ("gemini-nano-banana-3", "4K"),
    "gemini-nano-banana-3-8k": ("gemini-nano-banana-3", "8K"),
}


class TestModelCatalog(unittest.TestCase):
    def test_aliases_normalize_to_model_ids(self):
        self.assertEqual(
            normalize_stylizer_model("flash"),
            "gemini-3.1-flash-image-preview",
        )
        self.assertEqual(
            normalize_stylizer_model("nano-banana"),
            "gemini-2.5-flash-image",
        )
        self.assertEqual(
            normalize_stylizer_model("nano-banana-pro-2k"),
            "gemini-3-pro-image-preview-2k",
        )

    def test_rotation_list_parses_commas_and_lists(self):
        self.assertEqual(
            normalize_stylizer_models(["flash, pro-2k", "pro"]),
            [
                "gemini-3.1-flash-image-preview",
                "gemini-3-pro-image-preview-2k",
                "gemini-3-pro-image-preview",
            ],
        )

    def test_openai_high_fidelity_alias_maps_to_api_model(self):
        self.assertEqual(
            normalize_stylizer_model("gpt-image-1.5-high-fidelity"),
            "gpt-image-1.5",
        )
        self.assertEqual(model_provider("gpt-image-1.5"), "openai")

    def test_manual_chatgpt_alias_maps_to_manual_provider(self):
        self.assertEqual(
            normalize_stylizer_model("chatgpt-manual"),
            "manual-chatgpt-images",
        )
        self.assertEqual(model_cache_slug("manual-chatgpt-images"), "chatgpt_manual")
        self.assertEqual(model_provider("manual-chatgpt-images"), "manual")

    def test_cache_slugs_are_distinct(self):
        self.assertEqual(model_cache_slug("gemini-3-pro-image-preview"), "pro")
        self.assertEqual(model_cache_slug("gemini-3-pro-image-preview-2k"), "pro_2k")
        self.assertEqual(model_cache_slug("imagen-4.0-fast-generate-001"), "imagen_4_fast")

    def test_image_grid_aliases_include_imagen_and_nano_banana(self):
        self.assertEqual(
            normalize_image_grid_model("nano-banana-2"),
            "gemini-3.1-flash-image-preview",
        )
        self.assertEqual(
            normalize_image_grid_model("nano-banana"),
            "gemini-2.5-flash-image",
        )
        self.assertEqual(
            normalize_image_grid_model("imagen-4-ultra"),
            "imagen-4.0-ultra-generate-001",
        )
        self.assertEqual(
            normalize_image_grid_models(["nano-banana-pro, imagen-4-fast"]),
            [
                "gemini-3-pro-image-preview",
                "imagen-4.0-fast-generate-001",
            ],
        )
        self.assertEqual(model_provider("imagen-4.0-generate-001"), "google")
        self.assertEqual(model_provider("gemini-2.5-flash-image"), "google")

    def test_rotation_signature_changes_for_mixed_models(self):
        single = rotation_signature(["gemini-3.1-flash-image-preview"])
        mixed = rotation_signature([
            "gemini-3.1-flash-image-preview",
            "gemini-3-pro-image-preview-2k",
        ])
        self.assertEqual(single, "flash")
        self.assertTrue(mixed.startswith("rot_"))

    def test_empty_config_loads_as_empty_dict(self):
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
            path = f.name
        try:
            self.assertEqual(load_config(path), {})
        finally:
            os.unlink(path)

    def test_pro_2k_maps_to_real_api_model_with_2k_image_size(self):
        self.assertEqual(
            api_model_and_image_size("gemini-3-pro-image-preview-2k"),
            ("gemini-3-pro-image-preview", "2K"),
        )
        self.assertEqual(
            api_model_and_image_size("gemini-3-pro-image-preview"),
            ("gemini-3-pro-image-preview", None),
        )

    def test_batch_pull_normalizes_model_aliases(self):
        self.assertEqual(_resolve_model_id("nano-banana-2"), "gemini-3.1-flash-image-preview")
        self.assertEqual(model_cache_slug(_resolve_model_id("nano-banana-2")), "flash")

    def test_nano_banana_3_aliases_slugs_and_resolution_variants(self):
        self.assertEqual(normalize_stylizer_model("nano-banana-3"), "gemini-nano-banana-3")
        self.assertEqual(normalize_stylizer_model("nb3"), "gemini-nano-banana-3")
        self.assertEqual(normalize_stylizer_model("nb3-2k"), "gemini-nano-banana-3-2k")
        self.assertEqual(normalize_stylizer_model("nano-banana-3-4k"), "gemini-nano-banana-3-4k")
        self.assertEqual(normalize_stylizer_model("nb3-8k"), "gemini-nano-banana-3-8k")
        self.assertEqual(normalize_image_grid_model("nb3"), "gemini-nano-banana-3")
        self.assertIn("gemini-nano-banana-3", normalize_image_grid_models([]))
        self.assertEqual(model_cache_slug("gemini-nano-banana-3"), "nano_banana_3")
        self.assertEqual(model_cache_slug("gemini-nano-banana-3-2k"), "nano_banana_3_2k")
        self.assertEqual(model_provider("gemini-nano-banana-3"), "google")
        self.assertEqual(api_model_and_image_size("gemini-nano-banana-3"), ("gemini-nano-banana-3", None))
        self.assertEqual(api_model_and_image_size("gemini-nano-banana-3-2k"), ("gemini-nano-banana-3", "2K"))
        self.assertEqual(api_model_and_image_size("gemini-nano-banana-3-4k"), ("gemini-nano-banana-3", "4K"))
        self.assertEqual(api_model_and_image_size("gemini-nano-banana-3-8k"), ("gemini-nano-banana-3", "8K"))

    def test_alias_tables_preserve_pre_unification_mappings(self):
        self.assertEqual(STYLIZER_ALIASES, EXPECTED_STYLIZER_ALIASES)
        self.assertEqual(IMAGE_GRID_ALIASES, EXPECTED_IMAGE_GRID_ALIASES)

    def test_pricing_views_preserve_pre_unification_rates(self):
        self.assertEqual(TOKEN_RATES, EXPECTED_TOKEN_RATES)
        self.assertEqual(IMAGE_OUTPUT_PRICE, EXPECTED_IMAGE_OUTPUT_PRICE)
        self.assertEqual(VEO_RATE_PER_SEC, EXPECTED_VEO_RATE_PER_SEC)

    def test_every_spec_preserves_slug_label_wire_and_pricing(self):
        expected_ids = (
            set(EXPECTED_TOKEN_RATES)
            | set(EXPECTED_IMAGE_OUTPUT_PRICE)
            | set(EXPECTED_VEO_RATE_PER_SEC)
            | {"manual-chatgpt-images"}
        )
        self.assertEqual(set(MODEL_SPECS), expected_ids)
        for model_id, spec in MODEL_SPECS.items():
            with self.subTest(model_id=model_id):
                self.assertEqual(spec.model_id, model_id)
                self.assertEqual(model_spec(model_id), spec)
                if model_id in EXPECTED_SLUGS:
                    self.assertEqual(model_cache_slug(model_id), EXPECTED_SLUGS[model_id])
                    self.assertEqual(spec.cache_slug, EXPECTED_SLUGS[model_id])
                if model_id in EXPECTED_LABELS:
                    self.assertEqual(model_label(model_id), EXPECTED_LABELS[model_id])
                    self.assertEqual(spec.label, EXPECTED_LABELS[model_id])
                if model_id in EXPECTED_TOKEN_RATES:
                    self.assertEqual((spec.input_per_1m, spec.output_per_1m), EXPECTED_TOKEN_RATES[model_id])
                else:
                    self.assertIsNone(spec.input_per_1m)
                    self.assertIsNone(spec.output_per_1m)
                self.assertEqual(spec.image_output_price, EXPECTED_IMAGE_OUTPUT_PRICE.get(model_id))
                self.assertEqual(spec.veo_rate_per_sec, EXPECTED_VEO_RATE_PER_SEC.get(model_id))
                expected_api = EXPECTED_API_AND_SIZE.get(model_id, (model_id, None))
                self.assertEqual(api_model_and_image_size(model_id), expected_api)
                self.assertEqual((spec.api_model, spec.image_size), expected_api)

    def test_provider_rules_preserved_for_catalog_and_unknown_ids(self):
        self.assertEqual(model_provider("gemini-3-pro-image-preview"), "google")
        self.assertEqual(model_provider("imagen-4.0-generate-001"), "google")
        self.assertEqual(model_provider("gpt-image-1.5"), "openai")
        self.assertEqual(model_provider("manual-chatgpt-images"), "manual")
        self.assertEqual(model_provider("veo-3.1-fast-generate-preview"), "unknown")
        self.assertEqual(model_provider("gemini-some-future-model"), "google")
        self.assertEqual(model_provider("imagen-some-future"), "google")
        self.assertEqual(model_provider("something-else"), "unknown")

    def test_unknown_ids_fall_back_like_before(self):
        self.assertEqual(model_cache_slug("Some Model!"), "some_model")
        self.assertEqual(model_label("Some Model!"), "SOME_MODEL")
        self.assertEqual(api_model_and_image_size("some-model"), ("some-model", None))
        self.assertIsNone(model_spec("some-model"))

    def test_specs_are_frozen(self):
        spec = MODEL_SPECS["gemini-nano-banana-3"]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            spec.label = "CHANGED"

    def test_director_and_judge_models_are_unified_in_catalog(self):
        self.assertEqual(DIRECTOR_MODEL, "gemini-3.1-pro-preview")
        self.assertEqual(JUDGE_MODEL, DIRECTOR_MODEL)
        for model_id in (DIRECTOR_MODEL, JUDGE_MODEL):
            spec = model_spec(model_id)
            self.assertIsNotNone(spec)
            self.assertEqual((spec.input_per_1m, spec.output_per_1m), (2.00, 12.00))
        # The legacy director ID remains catalogued and priced for old usage.
        self.assertEqual(TOKEN_RATES["gemini-3.1-pro"], (2.00, 12.00))
        from overripe.workflows import grid
        self.assertEqual(grid.JUDGE_MODEL, JUDGE_MODEL)


if __name__ == "__main__":
    unittest.main()
