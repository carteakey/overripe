import inspect
import os
import tempfile
import unittest
from types import SimpleNamespace

from overripe.core import styles
from overripe.core.catalog import DIRECTOR_MODEL
from overripe.video import director
from overripe.video.director import build_director_prompt, get_video_script


class _FakeState:
    name = "ACTIVE"


class _FakeFile:
    name = "files/123"
    state = _FakeState()


class _FakeFiles:
    def upload(self, file=None):
        return _FakeFile()

    def get(self, name=None):
        return _FakeFile()

    def delete(self, name=None):
        pass


class _FakeModels:
    def __init__(self):
        self.calls = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(text="[]")


def _run_director(**kwargs):
    with tempfile.TemporaryDirectory() as d:
        proxy = os.path.join(d, "analysis_proxy.mp4")
        with open(proxy, "wb") as f:
            f.write(b"fake-video")
        models = _FakeModels()
        client = SimpleNamespace(files=_FakeFiles(), models=models)
        result = get_video_script(client, proxy, d, **kwargs)
        return result, models.calls[0]


class TestDirectorPrompt(unittest.TestCase):
    def test_default_prompt_is_style_neutral(self):
        prompt = build_director_prompt()
        self.assertTrue(prompt.startswith(
            "You are an expert film editor and animation director. Watch this video"
        ))
        self.assertNotIn("visual style;", prompt)
        self.assertIn("Output ONLY valid JSON.", prompt)
        self.assertEqual(build_director_prompt(""), prompt)
        self.assertEqual(build_director_prompt("   "), prompt)

    def test_prompt_adapts_to_style_name_and_style_object(self):
        by_name = build_director_prompt("watercolor")
        self.assertIn("The trailer will use the 'watercolor' visual style;", by_name)
        self.assertIn("favor segments that best showcase that look.", by_name)
        by_object = build_director_prompt(styles.PRESETS["watercolor"])
        self.assertEqual(by_object, by_name)
        self.assertIn("Output ONLY valid JSON.", by_name)

    def test_director_defaults_to_catalog_model_with_neutral_prompt(self):
        result, call = _run_director()
        self.assertEqual(result, [])
        self.assertEqual(call["model"], DIRECTOR_MODEL)
        self.assertEqual(call["contents"][1], build_director_prompt())

    def test_director_accepts_style_and_model_parameters(self):
        result, call = _run_director(style="watercolor", model="custom-model-x")
        self.assertEqual(result, [])
        self.assertEqual(call["model"], "custom-model-x")
        self.assertEqual(call["contents"][1], build_director_prompt("watercolor"))

    def test_director_accepts_style_object(self):
        _, call = _run_director(style=styles.PRESETS["painterly"])
        self.assertIn("'painterly' visual style", call["contents"][1])

    def test_director_module_has_no_hardcoded_style_or_model_strings(self):
        source = inspect.getsource(director)
        self.assertNotIn("Ghibli", source)
        self.assertNotIn('"gemini-3.1-pro"', source)
        self.assertNotIn("gemini-3.1-pro-preview", source)


if __name__ == "__main__":
    unittest.main()
