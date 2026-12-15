import os
import shutil
import tempfile
import unittest
from unittest.mock import patch, MagicMock
from PIL import Image

from overripe.video.assemble import create_video_from_frames
from overripe.video.veo import (
    DEFAULT_MAX_WAIT_SECONDS,
    DEFAULT_PERSON_GENERATION,
    DEFAULT_VEO_MODEL,
    generate_scene_video,
    resolve_animator_settings,
)

class TestAnimator(unittest.TestCase):
    def setUp(self):
        self.output_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.output_dir, True)
        
        # Create some dummy images
        self.dummy_frames = []
        for i in range(3):
            path = os.path.join(self.output_dir, f"frame_{i}.png")
            img = Image.new("RGB", (100, 100), color=(i*50, 0, 0))
            img.save(path)
            self.dummy_frames.append({"path": path, "original_frame_index": i})

    @patch("cv2.VideoWriter")
    def test_create_video(self, mock_videowriter):
        mock_out = MagicMock()
        mock_videowriter.return_value = mock_out
        
        output_path = os.path.join(self.output_dir, "test_video.mp4")
        create_video_from_frames(self.dummy_frames, output_path, fps=30.0)
        
        mock_videowriter.assert_called()
        self.assertEqual(mock_out.write.call_count, 3)
        mock_out.release.assert_called()

    @patch("PIL.Image.Image.save")
    def test_create_gif(self, mock_save):
        output_path = os.path.join(self.output_dir, "test_video.gif")
        create_video_from_frames(self.dummy_frames, output_path, fps=10.0)
        
        # PIL's save is called once for the first image with append_images
        mock_save.assert_called()
        # Verify duration is set correctly (1000/10 = 100)
        args, kwargs = mock_save.call_args
        self.assertEqual(kwargs["duration"], 100)

class _FakeVideo:
    video_bytes = b"fake-video-bytes"

    def save(self, path):  # pragma: no cover - exercised via _FailingSaveVideo
        with open(path, "wb") as f:
            f.write(b"fake-video-bytes")


class _FailingSaveVideo:
    video_bytes = None

    def save(self, path):
        raise OSError("disk full")


class _FakeOperation:
    def __init__(self, generated_videos, done=True, error=None):
        self.done = done
        self.error = error
        self.response = MagicMock(generated_videos=generated_videos) if generated_videos is not None else None


class _FakeVeoClient:
    """Records generate_videos kwargs; operations.get returns a scripted operation."""

    def __init__(self, operation, polled_operation=None):
        self._operation = operation
        self._polled_operation = polled_operation if polled_operation is not None else operation
        self.generate_calls = []
        self.get_calls = 0
        self.models = self
        self.operations = self
        self.files = self

    def generate_videos(self, **kwargs):
        self.generate_calls.append(kwargs)
        return self._operation

    def get(self, operation):
        self.get_calls += 1
        return self._polled_operation

    def download(self, file=None):
        pass


def _generated(video):
    return [MagicMock(video=video)]


class TestVeoGenerateSceneVideo(unittest.TestCase):
    def setUp(self):
        self.output_dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.output_dir, True)
        self.src = os.path.join(self.output_dir, "frame_0.png")
        Image.new("RGB", (10, 10), color=(0, 0, 0)).save(self.src)
        self.frames = [{"path": self.src, "original_frame_index": 0}]
        self.out_path = os.path.join(self.output_dir, "scene.mp4")

    def test_success_returns_output_path_and_writes_bytes(self):
        client = _FakeVeoClient(_FakeOperation(_generated(_FakeVideo())))
        result = generate_scene_video(self.frames, self.out_path, client=client)
        self.assertEqual(result, self.out_path)
        with open(self.out_path, "rb") as f:
            self.assertEqual(f.read(), b"fake-video-bytes")

    def test_missing_generated_video_returns_none(self):
        client = _FakeVeoClient(_FakeOperation([], error="no videos"))
        result = generate_scene_video(self.frames, self.out_path, client=client)
        self.assertIsNone(result)
        self.assertFalse(os.path.exists(self.out_path))

    def test_no_response_returns_none(self):
        client = _FakeVeoClient(_FakeOperation(None, error="blocked"))
        result = generate_scene_video(self.frames, self.out_path, client=client)
        self.assertIsNone(result)
        self.assertFalse(os.path.exists(self.out_path))

    def test_save_failure_returns_none_not_output_path(self):
        client = _FakeVeoClient(_FakeOperation(_generated(_FailingSaveVideo())))
        result = generate_scene_video(self.frames, self.out_path, client=client)
        self.assertIsNone(result)
        self.assertFalse(os.path.exists(self.out_path))

    def test_poll_timeout_returns_none_cleanly(self):
        stuck = _FakeOperation(None, done=False)
        client = _FakeVeoClient(stuck, polled_operation=stuck)
        result = generate_scene_video(
            self.frames, self.out_path, client=client,
            max_wait_seconds=0.05, poll_interval_seconds=0.01,
        )
        self.assertIsNone(result)
        self.assertGreaterEqual(client.get_calls, 1)
        self.assertLess(client.get_calls, 50)

    def test_configured_animator_model_and_person_generation_used(self):
        client = _FakeVeoClient(_FakeOperation(_generated(_FakeVideo())))
        config = {"models": {"animator": {
            "name": "veo-configured-model", "person_generation": "allow_all", "max_wait_seconds": 60,
        }}}
        result = generate_scene_video(self.frames, self.out_path, client=client, config=config)
        self.assertEqual(result, self.out_path)
        kwargs = client.generate_calls[0]
        self.assertEqual(kwargs["model"], "veo-configured-model")
        self.assertEqual(kwargs["config"].person_generation, "allow_all")

    def test_explicit_model_and_person_generation_win_over_config(self):
        client = _FakeVeoClient(_FakeOperation(_generated(_FakeVideo())))
        config = {"models": {"animator": {"name": "veo-from-config", "person_generation": "allow_all"}}}
        generate_scene_video(
            self.frames, self.out_path, client=client, config=config,
            model_id="veo-explicit", person_generation="",
        )
        kwargs = client.generate_calls[0]
        self.assertEqual(kwargs["model"], "veo-explicit")
        # Explicit "" means omit person_generation from the request config.
        self.assertIsNone(kwargs["config"].person_generation)

    def test_resolve_animator_settings_defaults_and_precedence(self):
        resolved = resolve_animator_settings()
        self.assertEqual(resolved["model_id"], DEFAULT_VEO_MODEL)
        self.assertEqual(resolved["person_generation"], DEFAULT_PERSON_GENERATION)
        self.assertEqual(resolved["max_wait_seconds"], DEFAULT_MAX_WAIT_SECONDS)

        resolved = resolve_animator_settings(
            config={"models": {"animator": {"name": "cfg-model", "max_wait_seconds": 42}}},
        )
        self.assertEqual(resolved["model_id"], "cfg-model")
        self.assertEqual(resolved["person_generation"], DEFAULT_PERSON_GENERATION)
        self.assertEqual(resolved["max_wait_seconds"], 42.0)

        resolved = resolve_animator_settings(model_id="explicit-model", max_wait_seconds=7)
        self.assertEqual(resolved["model_id"], "explicit-model")
        self.assertEqual(resolved["max_wait_seconds"], 7.0)

    def test_resolve_animator_settings_rejects_negative_timeout(self):
        with self.assertRaises(ValueError):
            resolve_animator_settings(max_wait_seconds=-1)


if __name__ == "__main__":
    unittest.main()
