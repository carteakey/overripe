import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


from overripe.core.client import (
    client_backend_label,
    get_genai_client,
    is_vertex_client,
    resolve_genai_config,
)
from overripe.core import stylize as stylizer
from overripe.video import veo as veo_animator


class BareClient:
    """A client double with no `_api_client` attribute at all."""
class TestGenaiClientConfig(unittest.TestCase):
    def setUp(self):
        self.env_backup = dict(os.environ)
        for key in [
            "GOOGLE_GENAI_USE_VERTEXAI",
            "GOOGLE_GENAI_USE_ENTERPRISE",
            "VERTEXAI",
            "GOOGLE_CLOUD_PROJECT",
            "GCLOUD_PROJECT",
            "PROJECT_ID",
            "GOOGLE_CLOUD_LOCATION",
            "CLOUD_ML_REGION",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
            "VERTEX_API_KEY",
        ]:
            os.environ.pop(key, None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.env_backup)

    def test_default_without_env_or_config(self):
        is_vertex, project, location, creds_path, api_key = resolve_genai_config()
        self.assertFalse(is_vertex)
        self.assertIsNone(project)
        self.assertIsNone(location)
        self.assertIsNone(creds_path)
        self.assertIsNone(api_key)

    def test_explicit_vertexai_flag_and_args(self):
        is_vertex, project, location, creds_path, api_key = resolve_genai_config(
            use_vertexai=True,
            project="test-project-123",
            location="europe-west1",
            credentials_path="/path/to/key.json",
        )
        self.assertTrue(is_vertex)
        self.assertEqual(project, "test-project-123")
        self.assertEqual(location, "europe-west1")
        self.assertEqual(creds_path, "/path/to/key.json")

    def test_default_location_when_vertex_enabled(self):
        is_vertex, project, location, creds_path, api_key = resolve_genai_config(
            use_vertexai=True,
            project="test-project-123",
        )
        self.assertTrue(is_vertex)
        self.assertEqual(location, "us-central1")

    def test_config_dict_resolution(self):
        cfg = {
            "google_cloud": {
                "use_vertexai": True,
                "project": "cfg-project",
                "location": "us-west1",
                "credentials": "/cfg/key.json",
            }
        }
        is_vertex, project, location, creds_path, api_key = resolve_genai_config(config=cfg)
        self.assertTrue(is_vertex)
        self.assertEqual(project, "cfg-project")
        self.assertEqual(location, "us-west1")
        self.assertEqual(creds_path, "/cfg/key.json")

    def test_environment_variables_resolution(self):
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
        os.environ["GOOGLE_CLOUD_PROJECT"] = "env-project-456"
        os.environ["GOOGLE_CLOUD_LOCATION"] = "asia-northeast1"
        os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "/env/creds.json"

        is_vertex, project, location, creds_path, api_key = resolve_genai_config()
        self.assertTrue(is_vertex)
        self.assertEqual(project, "env-project-456")
        self.assertEqual(location, "asia-northeast1")
        self.assertEqual(creds_path, "/env/creds.json")

    def test_enterprise_env_var_alias(self):
        os.environ["GOOGLE_GENAI_USE_ENTERPRISE"] = "1"
        os.environ["PROJECT_ID"] = "enterprise-proj"
        is_vertex, project, location, _, _ = resolve_genai_config()
        self.assertTrue(is_vertex)
        self.assertEqual(project, "enterprise-proj")
        self.assertEqual(location, "us-central1")

    def test_cli_overrides_config_and_env(self):
        os.environ["GOOGLE_CLOUD_PROJECT"] = "env-project"
        cfg = {"google_cloud": {"project": "cfg-project"}}
        is_vertex, project, _, _, _ = resolve_genai_config(
            project="cli-project",
            config=cfg,
        )
        self.assertEqual(project, "cli-project")

    def test_inferred_vertex_when_project_set_and_no_ai_studio_key(self):
        os.environ["GOOGLE_CLOUD_PROJECT"] = "trial-project-789"
        is_vertex, project, location, _, _ = resolve_genai_config()
        self.assertTrue(is_vertex)
        self.assertEqual(project, "trial-project-789")

    def test_google_api_key_prefers_ai_studio_even_with_gcp_project(self):
        os.environ["GOOGLE_CLOUD_PROJECT"] = "trial-project-789"
        os.environ["GOOGLE_API_KEY"] = "ai-studio-key-123"
        is_vertex, _, _, _, api_key = resolve_genai_config()
        self.assertFalse(is_vertex)
        self.assertEqual(api_key, "ai-studio-key-123")

    def test_config_none_use_vertexai_falls_through_to_env(self):
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
        os.environ["GOOGLE_CLOUD_PROJECT"] = "env-proj"
        is_vertex, project, _, _, _ = resolve_genai_config(config={"google_cloud": {"use_vertexai": None}})
        self.assertTrue(is_vertex)
        self.assertEqual(project, "env-proj")

    def test_explicit_aistudio_overrides_vertex_env_and_config(self):
        os.environ["GOOGLE_GENAI_USE_VERTEXAI"] = "true"
        os.environ["GEMINI_API_KEY"] = "studio-key"
        cfg = {"google_cloud": {"use_vertexai": True, "project": "cfg-proj"}}
        is_vertex, _, _, _, api_key = resolve_genai_config(use_vertexai=False, config=cfg)
        self.assertFalse(is_vertex)
        self.assertEqual(api_key, "studio-key")

    def test_env_mapping_vertex_api_key_selected_when_vertex_inferred(self):
        is_vertex, project, _, _, api_key = resolve_genai_config(
            env={"GOOGLE_CLOUD_PROJECT": "p", "VERTEX_API_KEY": "vkey-123"}
        )
        self.assertTrue(is_vertex)
        self.assertEqual(project, "p")
        self.assertEqual(api_key, "vkey-123")

    def test_env_mapping_is_pure_and_ignores_os_environ(self):
        os.environ["GOOGLE_CLOUD_PROJECT"] = "os-env-proj"
        os.environ["GEMINI_API_KEY"] = "os-key"
        is_vertex, project, _, _, api_key = resolve_genai_config(env={})
        self.assertFalse(is_vertex)
        self.assertIsNone(project)
        self.assertIsNone(api_key)

    def test_env_mapping_missing_keys_match_os_environ_get(self):
        # Missing keys in the mapping yield None (like os.environ.get) rather
        # than leaking process values; with an AI Studio key present Vertex
        # is not inferred, so no default location is filled in either.
        is_vertex, project, location, creds_path, api_key = resolve_genai_config(
            env={"GOOGLE_CLOUD_PROJECT": "p", "GEMINI_API_KEY": "studio-key"}
        )
        self.assertFalse(is_vertex)
        self.assertEqual(project, "p")
        self.assertIsNone(location)
        self.assertIsNone(creds_path)
        self.assertEqual(api_key, "studio-key")

    def test_no_vertexai_flag_overrides_config_true(self):
        import argparse

        from overripe.workflows.common import add_common_args

        parser = argparse.ArgumentParser()
        add_common_args(parser)
        self.assertIsNone(parser.parse_args([]).vertexai)
        self.assertTrue(parser.parse_args(["--vertexai"]).vertexai)
        self.assertIs(parser.parse_args(["--no-vertexai"]).vertexai, False)
        self.assertIs(parser.parse_args(["--no_vertexai"]).vertexai, False)

        args = parser.parse_args(["--no-vertexai"])
        cfg = {"google_cloud": {"use_vertexai": True, "project": "cfg-proj"}}
        is_vertex, _, _, _, api_key = resolve_genai_config(
            use_vertexai=args.vertexai, config=cfg, env={"GEMINI_API_KEY": "studio-key"}
        )
        self.assertFalse(is_vertex)
        self.assertEqual(api_key, "studio-key")


class TestIsVertexClient(unittest.TestCase):
    def test_bare_client_returns_false_without_attribute_error(self):
        self.assertFalse(is_vertex_client(BareClient()))
        self.assertEqual(client_backend_label(BareClient()), "Google AI Studio")

    def test_none_client_returns_false(self):
        self.assertFalse(is_vertex_client(None))
        self.assertEqual(client_backend_label(None), "Google AI Studio")

    def test_stub_clients(self):
        vertex = BareClient()
        vertex._api_client = MagicMock()
        vertex._api_client.vertexai = True
        vertex._api_client.project = "proj-1"
        self.assertTrue(is_vertex_client(vertex))
        self.assertEqual(client_backend_label(vertex), "Google Cloud Vertex AI (Project: proj-1)")

        studio = BareClient()
        studio._api_client = MagicMock()
        studio._api_client.vertexai = False
        self.assertFalse(is_vertex_client(studio))
        self.assertEqual(client_backend_label(studio), "Google AI Studio")


class TestGetGenaiClient(unittest.TestCase):
    def setUp(self):
        self.env_backup = dict(os.environ)
        for key in [
            "GOOGLE_GENAI_USE_VERTEXAI",
            "GOOGLE_GENAI_USE_ENTERPRISE",
            "GOOGLE_CLOUD_PROJECT",
            "GOOGLE_CLOUD_LOCATION",
            "GOOGLE_APPLICATION_CREDENTIALS",
            "GEMINI_API_KEY",
            "GOOGLE_API_KEY",
        ]:
            os.environ.pop(key, None)

    def tearDown(self):
        os.environ.clear()
        os.environ.update(self.env_backup)

    def test_missing_auth_raises_helpful_error(self):
        with self.assertRaises(ValueError) as ctx:
            get_genai_client()
        self.assertIn("GEMINI_API_KEY", str(ctx.exception))
        self.assertIn("Google Cloud ($300 free trial / Vertex AI)", str(ctx.exception))

    def test_ai_studio_client_initialization(self):
        client = get_genai_client(api_key="fake-ai-studio-key")
        self.assertFalse(client._api_client.vertexai)

    def test_vertex_ai_client_initialization(self):
        client = get_genai_client(
            use_vertexai=True,
            project="my-gcp-trial-project",
            location="us-central1",
        )
        self.assertTrue(client._api_client.vertexai)
        self.assertEqual(client._api_client.project, "my-gcp-trial-project")
        self.assertEqual(client._api_client.location, "us-central1")

    def test_vertex_ai_missing_credentials_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            get_genai_client(
                use_vertexai=True,
                project="my-project",
                credentials_path="/nonexistent/path/to/sa.json",
            )


class TestClientPassingInModules(unittest.TestCase):
    def test_stylize_frames_accepts_client(self):
        mock_client = MagicMock()
        # Verify function accepts client keyword argument without error
        import inspect
        sig = inspect.signature(stylizer.stylize_frames)
        self.assertIn("client", sig.parameters)

    def test_veo_animator_accepts_client(self):
        import inspect
        sig = inspect.signature(veo_animator.generate_scene_video)
        self.assertIn("client", sig.parameters)

    def test_resolve_genai_config_does_not_load_cwd_dotenv(self):
        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, ".env"), "w", encoding="utf-8") as f:
                f.write("GEMINI_API_KEY=leak-from-dotenv\n")
            os.chdir(d)
            try:
                os.environ.pop("GEMINI_API_KEY", None)
                _, _, _, _, api_key = resolve_genai_config()
                self.assertIsNone(api_key)
            finally:
                os.chdir(cwd)

    def test_resolve_genai_config_treats_empty_env_vars_as_none(self):
        is_vertex, project, location, creds, api_key = resolve_genai_config(
            env={"GEMINI_API_KEY": "", "GOOGLE_API_KEY": "", "VERTEXAI": "", "PROJECT_ID": ""}
        )
        self.assertFalse(is_vertex)
        self.assertIsNone(project)
        self.assertIsNone(location)
        self.assertIsNone(creds)
        self.assertIsNone(api_key)

    def test_stylize_pro_2k_calls_real_model_with_2k_image_config(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.png")
            out_dir = os.path.join(d, "out")
            cache_dir = os.path.join(d, "cache")
            os.makedirs(out_dir)
            Image.new("RGB", (8, 8), "red").save(src)

            part = MagicMock()
            part.thought = False
            part.inline_data = b"img"
            part.as_image.return_value = Image.new("RGB", (8, 8), "blue")
            resp = MagicMock()
            resp.parts = [part]
            resp.usage_metadata = None
            client = MagicMock()
            client.models.generate_content.return_value = resp

            res = stylizer.process_single_frame(
                client,
                {"path": src, "original_frame_index": 0},
                out_dir,
                model_id="gemini-3-pro-image-preview-2k",
                cache_dir=cache_dir,
            )
            self.assertIsNotNone(res)
            call_kwargs = client.models.generate_content.call_args.kwargs
            self.assertEqual(call_kwargs["model"], "gemini-3-pro-image-preview")
            self.assertEqual(call_kwargs["config"].image_config.image_size, "2K")
            self.assertIn("IMAGE", call_kwargs["config"].response_modalities)
            self.assertTrue(any(fn.endswith("_pro_2k.png") for fn in os.listdir(cache_dir)))

    def test_stylize_nano_banana_3_2k_and_no_image_does_not_overcount_metrics(self):
        from PIL import Image
        from overripe.core.models import UsageMetrics

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.png")
            out_dir = os.path.join(d, "out")
            cache_dir = os.path.join(d, "cache")
            os.makedirs(out_dir)
            Image.new("RGB", (8, 8), "red").save(src)

            empty_resp = MagicMock()
            empty_resp.parts = []
            empty_resp.candidates = []
            empty_resp.usage_metadata = None

            part = MagicMock()
            part.thought = False
            part.inline_data = b"img"
            part.as_image.return_value = Image.new("RGB", (8, 8), "green")
            ok_resp = MagicMock()
            ok_resp.parts = [part]
            ok_resp.usage_metadata = None

            client = MagicMock()
            client.models.generate_content.side_effect = [empty_resp, ok_resp]
            metrics = UsageMetrics(model_tier="nano_banana_3_2k")

            res = stylizer.process_single_frame(
                client,
                {"path": src, "original_frame_index": 0},
                out_dir,
                model_id="gemini-nano-banana-3-2k",
                cache_dir=cache_dir,
                max_retries=2,
                metrics=metrics,
            )
            self.assertIsNotNone(res)
            self.assertEqual(metrics.total_images, 1)
            call_kwargs = client.models.generate_content.call_args.kwargs
            self.assertEqual(call_kwargs["model"], "gemini-nano-banana-3")
            self.assertEqual(call_kwargs["config"].image_config.image_size, "2K")
            self.assertTrue(any(fn.endswith("_nano_banana_3_2k.png") for fn in os.listdir(cache_dir)))


class TestBareClientHandlingInCallers(unittest.TestCase):
    """run/director/veo must not raise AttributeError on a client without `_api_client`."""

    def test_stylize_scenes_batch_true_with_bare_client(self):
        from PIL import Image

        from overripe.core import styles
        from overripe.core.models import UsageMetrics
        from overripe.core.run import stylize_scenes

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.png")
            Image.new("RGB", (8, 8), "red").save(src)
            out_dir = os.path.join(d, "out")
            scenes = [{
                "scene_index": 0,
                "frames": [{"path": src, "original_frame_index": 0}],
                "description": "a thing",
            }]

            def fake_batch(client, items, **kwargs):
                got = []
                for item in items:
                    path = os.path.join(out_dir, f"stylized_{item['original_frame_index']:06d}.png")
                    Image.new("RGB", (8, 8), "white").save(path)
                    got.append({"path": path, "original_frame_index": item["original_frame_index"]})
                return got

            with patch("overripe.core.run.batch_stylizer.run_stylize_batch", side_effect=fake_batch) as batch:
                frames = stylize_scenes(
                    BareClient(), scenes,
                    model_ids=["gemini-3.1-flash-image-preview"],
                    style=styles.PRESETS["painterly"],
                    stylized_dir=out_dir, cache_dir=os.path.join(d, "cache"), session_dir=d,
                    metrics=UsageMetrics(), batch=True, describe=False,
                )
            batch.assert_called_once()
            self.assertEqual([f["original_frame_index"] for f in frames], [0])

    def test_director_with_bare_client_uses_aistudio_path(self):
        from overripe.video.director import get_video_script

        with tempfile.TemporaryDirectory() as d:
            proxy = os.path.join(d, "analysis_proxy.mp4")
            with open(proxy, "wb") as f:
                f.write(b"fake-video")

            class FakeState:
                name = "ACTIVE"

            class FakeFile:
                name = "files/123"
                state = FakeState()

            class FakeFiles:
                def upload(self, file=None):
                    return FakeFile()

                def get(self, name=None):
                    return FakeFile()

                def delete(self, name=None):
                    pass

            class FakeResponse:
                text = "[]"

            class FakeModels:
                def generate_content(self, **kwargs):
                    return FakeResponse()

            client = BareClient()
            client.files = FakeFiles()
            client.models = FakeModels()
            self.assertEqual(get_video_script(client, proxy, d), [])

    def test_veo_with_bare_client_downloads_via_files(self):
        from PIL import Image

        from overripe.video.veo import generate_scene_video

        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src.png")
            Image.new("RGB", (8, 8), "red").save(src)
            out_path = os.path.join(d, "out.mp4")

            class FakeVideo:
                video_bytes = None

                def save(self, path):
                    with open(path, "wb") as f:
                        f.write(b"fake-video")

            class FakeGeneratedVideo:
                video = FakeVideo()

            class FakeResponse:
                generated_videos = [FakeGeneratedVideo()]

            class FakeOperation:
                done = True
                response = FakeResponse()
                error = None

            class FakeModels:
                def generate_videos(self, **kwargs):
                    return FakeOperation()

            class FakeOperations:
                def get(self, operation):
                    return operation

            class FakeFiles:
                downloaded = False

                def download(self, file=None):
                    self.downloaded = True

            client = BareClient()
            client.models = FakeModels()
            client.operations = FakeOperations()
            client.files = FakeFiles()

            result = generate_scene_video([{"path": src}], out_path, client=client)
            self.assertEqual(result, out_path)
            self.assertTrue(os.path.exists(out_path))
            self.assertTrue(client.files.downloaded)


if __name__ == "__main__":
    unittest.main()
