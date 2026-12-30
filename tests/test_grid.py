import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image
from google.genai import errors

from overripe.core.catalog import JUDGE_MODEL
from overripe.core.models import UsageMetrics
from overripe.workflows import grid
from overripe.workflows.grid import (
    GridPrompt,
    estimated_image_cost,
    generate_image,
    score_image,
    write_html_report,
)


def _prompt(**overrides):
    fields = {
        "id": "p1",
        "category": "test",
        "prompt": "draw a red bike",
        "style_target": "watercolor",
        "aspect_ratio": "1:1",
        "image_size": "1K",
        "text_targets": [],
        "subject_requirements": ["a red bike"],
    }
    fields.update(overrides)
    return GridPrompt(**fields)


class _FakePart:
    thought = False
    inline_data = object()

    def as_image(self):
        return Image.new("RGB", (8, 8), "red")


class _FakeImageResponse:
    usage_metadata = None

    def __init__(self):
        self.parts = [_FakePart()]


class _FakeModels:
    def __init__(self, script):
        self._script = list(script)
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        action = self._script.pop(0)
        if isinstance(action, BaseException):
            raise action
        return action


def _api_error(code, status):
    return errors.APIError(code, {"error": {"message": "boom", "status": status}})


class TestGridHardening(unittest.TestCase):
    def test_generate_image_retries_on_api_error_429_then_succeeds(self):
        models = _FakeModels([_api_error(429, "RESOURCE_EXHAUSTED"), _FakeImageResponse()])
        client = SimpleNamespace(models=models)
        metrics = UsageMetrics(model_tier="image_grid")
        with tempfile.TemporaryDirectory() as d:
            out_path = os.path.join(d, "images", "p1", "nano_banana_3.png")
            with patch("overripe.workflows.grid.time.sleep") as sleep:
                result = generate_image(client, _prompt(), "gemini-nano-banana-3", out_path, metrics, 3)
            self.assertEqual(result, {"status": "generated", "path": out_path})
            self.assertTrue(os.path.exists(out_path))
            self.assertEqual(len(models.calls), 2)
            sleep.assert_called_once_with(60)
            self.assertEqual(metrics.total_images, 1)

    def test_generate_image_non_429_api_error_fails_cleanly_without_raising(self):
        models = _FakeModels([_api_error(400, "INVALID_ARGUMENT"), _api_error(400, "INVALID_ARGUMENT")])
        client = SimpleNamespace(models=models)
        metrics = UsageMetrics(model_tier="image_grid")
        with tempfile.TemporaryDirectory() as d:
            out_path = os.path.join(d, "images", "p1", "nano_banana_3.png")
            with patch("overripe.workflows.grid.time.sleep"):
                result = generate_image(client, _prompt(), "gemini-nano-banana-3", out_path, metrics, 2)
            self.assertEqual(result, {"status": "failed", "path": ""})
            self.assertEqual(len(models.calls), 2)
            self.assertFalse(os.path.exists(out_path))

    def test_score_image_uses_catalog_judge_model(self):
        score_text = (
            '{"subject_adherence": 8, "text_rendering": 7, "editability": 9, '
            '"style_drift": 10, "overall": 8, "notes": "ok"}'
        )
        models = _FakeModels([SimpleNamespace(text=score_text, usage_metadata=None)])
        client = SimpleNamespace(models=models)
        metrics = UsageMetrics(model_tier="image_grid")
        with tempfile.TemporaryDirectory() as d:
            image_path = os.path.join(d, "img.png")
            Image.new("RGB", (8, 8), "blue").save(image_path)
            score = score_image(client, _prompt(), "gemini-nano-banana-3", image_path, metrics, 1)
            self.assertEqual(models.calls[0]["model"], JUDGE_MODEL)
            self.assertEqual(grid.JUDGE_MODEL, JUDGE_MODEL)
            self.assertEqual(score["judge_model"], JUDGE_MODEL)
            self.assertEqual(score["overall"], 8)

    def test_write_html_report_escapes_notes_ids_and_labels(self):
        with tempfile.TemporaryDirectory() as d:
            quoted = os.path.join(d, "a'b.png")
            Image.new("RGB", (8, 8), "red").save(quoted)
            rows = [
                {
                    "prompt_id": "p<script>alert(1)</script>",
                    "model_label": "M<img src=x onerror=alert(2)>",
                    "image_path": "",
                    "notes": '<script>alert(3)</script> & "quoted"',
                    "overall": 9,
                    "subject_adherence": 8,
                    "text_rendering": 7,
                    "editability": 6,
                    "style_drift": 5,
                    "estimated_cost_usd": 0.1,
                },
                {
                    "prompt_id": "p<script>alert(1)</script>",
                    "model_label": "FLASH",
                    "image_path": quoted,
                    "notes": "fine",
                    "overall": 0,
                    "subject_adherence": None,
                    "text_rendering": None,
                    "editability": None,
                    "style_drift": None,
                    "estimated_cost_usd": 0.0,
                },
            ]
            write_html_report(d, rows)
            with open(os.path.join(d, "report.html")) as f:
                content = f.read()
            self.assertNotIn("<script>alert", content)
            self.assertNotIn("<img src=x", content)
            self.assertNotIn("a'b.png", content)
            self.assertIn("&lt;script&gt;alert(3)&lt;/script&gt;", content)
            self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", content)
            self.assertIn("&lt;img src=x onerror=alert(2)&gt;", content)
            self.assertIn("&amp;", content)
            self.assertIn("a&#x27;b.png", content)
            self.assertIn("overall: 9", content)
            self.assertIn("overall: 0", content)

    def test_estimated_image_cost_comes_from_catalog(self):
        self.assertEqual(estimated_image_cost("gemini-nano-banana-3-8k"), 0.3402)
        self.assertEqual(estimated_image_cost("gemini-3-pro-image-preview-2k"), 0.134)
        self.assertEqual(estimated_image_cost("gemini-3.1-pro-preview"), 0.0)
        self.assertEqual(estimated_image_cost("no-such-model"), 0.0)


if __name__ == "__main__":
    unittest.main()
