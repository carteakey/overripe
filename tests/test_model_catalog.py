import os
import sys
import tempfile
import unittest


from overripe.workflows.trailer import load_config
from overripe.workflows.batch_pull import _resolve_model_id
from overripe.core.catalog import (
    api_model_and_image_size,
    model_cache_slug,
    model_provider,
    normalize_image_grid_model,
    normalize_image_grid_models,
    normalize_stylizer_model,
    normalize_stylizer_models,
    rotation_signature,
)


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


if __name__ == "__main__":
    unittest.main()
