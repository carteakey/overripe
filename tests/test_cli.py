import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import MagicMock, patch

from nanoghibli import cli


class TestCli(unittest.TestCase):
    def test_help_lists_the_workflows(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(cli.main([]), 0)
        for name in ("images", "batch submit", "trailer"):
            self.assertIn(name, buf.getvalue())

    def test_unknown_workflow_exits_with_the_list(self):
        with self.assertRaises(SystemExit) as e:
            cli.main(["nope"])
        self.assertIn("unknown workflow", str(e.exception.code))

    def test_dispatches_with_the_remaining_arguments(self):
        mod = MagicMock()
        mod.main.return_value = None
        with patch("nanoghibli.cli.importlib.import_module", return_value=mod) as imp:
            self.assertEqual(cli.main(["images", "photos/", "--style", "watercolor"]), 0)
        imp.assert_called_once_with("nanoghibli.workflows.images")
        mod.main.assert_called_once_with(["photos/", "--style", "watercolor"])

    def test_batch_takes_a_second_word(self):
        mod = MagicMock()
        mod.main.return_value = 0
        with patch("nanoghibli.cli.importlib.import_module", return_value=mod) as imp:
            cli.main(["batch", "pull", "--job_name", "j"])
        imp.assert_called_once_with("nanoghibli.workflows.batch_pull")
        mod.main.assert_called_once_with(["--job_name", "j"])

    def test_every_workflow_imports_and_has_main(self):
        import importlib
        for name, path in cli.WORKFLOWS.items():
            with self.subTest(name=name):
                self.assertTrue(callable(importlib.import_module(path).main))

    def test_images_workflow_does_not_need_opencv(self):
        import subprocess, sys
        code = ("import sys; sys.modules['cv2'] = None; sys.modules['scenedetect'] = None; "
                "import nanoghibli.workflows.images, nanoghibli.workflows.batch_submit, nanoghibli.workflows.batch_pull")
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
