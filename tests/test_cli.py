import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from overripe import cli


class TestCli(unittest.TestCase):
    def test_help_lists_the_workflows(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli.main([]), 0)
        for name in ("images", "batch submit", "trailer"):
            self.assertIn(name, buf.getvalue())

    def test_version_flag(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli.main(["--version"]), 0)
        self.assertIn("overripe", buf.getvalue())

    def test_batch_help_without_subcommand(self):
        for args in (["batch"], ["batch", "--help"]):
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(cli.main(args), 0)
            self.assertIn("batch submit", buf.getvalue())
            self.assertIn("batch pull", buf.getvalue())

    def test_unknown_workflow_exits_with_the_list(self):
        with self.assertRaises(SystemExit) as e:
            cli.main(["nope"])
        self.assertIn("unknown workflow", str(e.exception.code))

    def test_dispatches_with_the_remaining_arguments(self):
        mod = MagicMock()
        mod.main.return_value = None
        with patch("overripe.cli.importlib.import_module", return_value=mod) as imp:
            self.assertEqual(cli.main(["images", "photos/", "--style", "watercolor"]), 0)
        imp.assert_called_once_with("overripe.workflows.images")
        mod.main.assert_called_once_with(["photos/", "--style", "watercolor"])

    def test_batch_takes_a_second_word(self):
        mod = MagicMock()
        mod.main.return_value = 0
        with patch("overripe.cli.importlib.import_module", return_value=mod) as imp:
            cli.main(["batch", "pull", "--job_name", "j"])
        imp.assert_called_once_with("overripe.workflows.batch_pull")
        mod.main.assert_called_once_with(["--job_name", "j"])

    def test_every_workflow_imports_and_has_main(self):
        import importlib
        for name, path in cli.WORKFLOWS.items():
            with self.subTest(name=name):
                self.assertTrue(callable(importlib.import_module(path).main))

    def test_images_workflow_accepts_aistudio_and_api_key_flags(self):
        from overripe.workflows.images import build_parser
        args = build_parser().parse_args([
            "photos/", "-o", "/tmp/out", "--aistudio", "--api-key", "k123",
            "--stylizer-model", "nb3-2k", "--session-id", "fam", "--no-describe",
        ])
        self.assertIs(args.vertexai, False)
        self.assertEqual(args.api_key, "k123")
        self.assertEqual(args.stylizer_model, "nb3-2k")
        self.assertEqual(args.session_id, "fam")
        self.assertEqual(args.output_dir, "/tmp/out")
        self.assertIs(args.describe, False)

    def test_resolve_cache_base_env_and_outside_checkout(self):
        import os, tempfile
        from overripe.workflows.common import resolve_cache_base

        with patch.dict(os.environ, {"OVERRIPE_CACHE_DIR": "/tmp/custom-cache"}, clear=False):
            self.assertEqual(resolve_cache_base(), "/tmp/custom-cache")

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            os.chdir(d)
            try:
                with patch.dict(os.environ, {"XDG_CACHE_HOME": "/tmp/xdg-cache"}, clear=False):
                    os.environ.pop("OVERRIPE_CACHE_DIR", None)
                    self.assertEqual(resolve_cache_base(), "/tmp/xdg-cache/overripe")
            finally:
                os.chdir(cwd)

    def test_write_gallery_html_outputs_side_by_side_html(self):
        import os, tempfile
        from PIL import Image
        from overripe.workflows.images import write_gallery_html

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "orig.jpg")
            styled_dir = os.path.join(d, "stylized_frames")
            os.makedirs(styled_dir)
            styled = os.path.join(styled_dir, "stylized_000000.png")
            Image.new("RGB", (8, 8), "red").save(src)
            Image.new("RGB", (8, 8), "blue").save(styled)

            scenes = [{
                "scene_index": 0,
                "description": "A sunny family portrait",
                "frames": [{"path": src, "original_frame_index": 0}],
                "stylized_frames": [{"path": styled, "original_frame_index": 0}],
            }]
            out = write_gallery_html(d, scenes, style_name="ghibli-homage", model_label_str="gemini-nano-banana-3-2k")
            self.assertTrue(os.path.exists(out))
            with open(out, encoding="utf-8") as f:
                body = f.read()
            self.assertIn("orig.jpg", body)
            self.assertIn("stylized_frames/stylized_000000.png", body)
            self.assertIn("A sunny family portrait", body)

    def test_missing_video_dependency_blames_video_extra(self):
        err = ImportError("No module named 'cv2'", name="cv2")
        with patch("overripe.cli.importlib.import_module", side_effect=err):
            with self.assertRaises(SystemExit) as e:
                cli.main(["trailer"])
        self.assertIn("overripe[video]", str(e.exception.code))

    def test_nested_video_dependency_blames_video_extra(self):
        err = ImportError("No module named 'scenedetect'", name="scenedetect.detector")
        with patch("overripe.cli.importlib.import_module", side_effect=err):
            with self.assertRaises(SystemExit) as e:
                cli.main(["trailer"])
        self.assertIn("overripe[video]", str(e.exception.code))

    def test_unrelated_import_error_is_not_masked_by_video_hint(self):
        err = ImportError("No module named 'requests'", name="requests")
        with patch("overripe.cli.importlib.import_module", side_effect=err):
            with self.assertRaises(ImportError) as e:
                cli.main(["images"])
        self.assertIs(e.exception, err)

    def test_images_workflow_does_not_need_opencv(self):
        import subprocess, sys
        code = ("import sys; sys.modules['cv2'] = None; sys.modules['scenedetect'] = None; "
                "import overripe.workflows.images, overripe.workflows.batch_submit, overripe.workflows.batch_pull")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
