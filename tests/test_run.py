"""The shared engine, overripe.core.run.stylize_scenes, with the provider calls mocked."""
import os
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from overripe.core import styles
from overripe.core.models import UsageMetrics
from overripe.core.run import stylize_scenes
from overripe.core.stylize import get_file_hash
from overripe.core.catalog import model_cache_slug

FLASH = "gemini-3.1-flash-image-preview"


def _client(vertex=False):
    c = MagicMock()
    c._api_client.vertexai = vertex
    return c


class TestStylizeScenes(unittest.TestCase):
    def setUp(self):
        self.d = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.d)
        self.src = os.path.join(self.d, "src")
        os.makedirs(self.src)
        self.scenes = []
        for i, colour in enumerate(["red", "blue"]):
            p = os.path.join(self.src, f"{i}.png")
            Image.new("RGB", (8, 8), colour).save(p)
            self.scenes.append({"scene_index": i, "frames": [{"path": p, "original_frame_index": i}]})
        self.out = os.path.join(self.d, "out")

    def _run(self, style, cache_dir, **kw):
        def fake_stylize(frames, output_dir, **k):
            got = []
            for f in frames:
                path = os.path.join(output_dir, f"stylized_{f['original_frame_index']:06d}.png")
                Image.new("RGB", (8, 8), "white").save(path)
                got.append({"path": path, "original_frame_index": f["original_frame_index"]})
            fake_stylize.calls.append(k)
            return got
        fake_stylize.calls = []
        saves = []
        with patch("overripe.core.run.get_scene_description", return_value="a thing"), \
             patch("overripe.core.run.stylize_frames", side_effect=fake_stylize):
            frames = stylize_scenes(
                kw.pop("client", _client()), self.scenes, model_ids=[FLASH], style=style, stylized_dir=self.out,
                cache_dir=cache_dir, session_dir=self.d, metrics=UsageMetrics(), save_progress=lambda: saves.append(1), **kw,
            )
        return frames, fake_stylize.calls, saves

    def test_restyles_every_frame_with_the_style_prompt_and_saves_progress(self):
        style = styles.PRESETS["watercolor"]
        frames, calls, saves = self._run(style, os.path.join(self.d, "cache", style.slug))
        self.assertEqual([f["original_frame_index"] for f in frames], [0, 1])
        self.assertEqual({c["style_prompt"] for c in calls}, {style.image})
        self.assertEqual({c["scene_description"] for c in calls}, {"a thing"})
        self.assertGreaterEqual(len(saves), 3)    # once before the work, once per scene, once at the end
        self.assertTrue(all(s["stylized_frames"] for s in self.scenes))

    def test_a_cached_frame_is_reused_only_for_its_own_style(self):
        cache_root = os.path.join(self.d, "cache")
        ink = styles.PRESETS["painterly"]
        ink_cache = os.path.join(cache_root, ink.slug)
        os.makedirs(ink_cache)
        frame0 = self.scenes[0]["frames"][0]["path"]
        cached = os.path.join(ink_cache, f"{get_file_hash(frame0)}_{model_cache_slug(FLASH)}.png")
        Image.new("RGB", (8, 8), "green").save(cached)

        _, calls, _ = self._run(ink, ink_cache)
        self.assertEqual(len(calls), 1)                          # only scene 1 went to the model

        shutil.rmtree(self.out)
        other = styles.PRESETS["watercolor"]
        _, calls, _ = self._run(other, os.path.join(cache_root, other.slug))
        self.assertEqual(len(calls), 2)                          # the painterly frame was not reused for watercolor

    def test_frames_already_in_the_session_are_not_redone(self):
        style = styles.PRESETS["painterly"]
        os.makedirs(self.out)
        Image.new("RGB", (8, 8)).save(os.path.join(self.out, "stylized_000000.png"))
        Image.new("RGB", (8, 8)).save(os.path.join(self.out, "stylized_000001.png"))
        frames, calls, _ = self._run(style, os.path.join(self.d, "cache", style.slug))
        self.assertEqual(calls, [])
        self.assertEqual(len(frames), 2)

    def test_batch_on_vertex_falls_back_to_concurrent(self):
        style = styles.PRESETS["painterly"]
        with patch("overripe.core.run.batch_stylizer.run_stylize_batch") as batch:
            _, calls, _ = self._run(style, os.path.join(self.d, "cache", style.slug), client=_client(vertex=True), batch=True)
        batch.assert_not_called()
        self.assertEqual(len(calls), 2)

    def test_batch_sends_the_style_prompt_with_the_description(self):
        style = styles.PRESETS["watercolor"]
        with patch("overripe.core.run.batch_stylizer.run_stylize_batch", return_value=[]) as batch:
            self._run(style, os.path.join(self.d, "cache", style.slug), batch=True)
        items = batch.call_args.args[1]
        self.assertEqual({i["prompt"] for i in items}, {styles.scene_prompt(style, "a thing")})

    def test_describe_false_skips_scene_descriptions(self):
        style = styles.PRESETS["painterly"]
        with patch("overripe.core.run.get_scene_description") as desc, \
             patch("overripe.core.run.stylize_frames", return_value=[]) as sf:
            stylize_scenes(
                _client(), self.scenes, model_ids=[FLASH], style=style, stylized_dir=self.out,
                cache_dir=os.path.join(self.d, "cache", style.slug), session_dir=self.d,
                metrics=UsageMetrics(), describe=False,
            )
        desc.assert_not_called()
        self.assertEqual(sf.call_count, 2)
        for call in sf.call_args_list:
            self.assertEqual(call.kwargs["scene_description"], "")


if __name__ == "__main__":
    unittest.main()
