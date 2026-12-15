import base64
import json
import os
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch


from overripe.core import batch as batch_stylizer
from overripe.core.batch import (
    BatchJobFailed,
    REGISTRY_FILENAME,
    compute_batch_key,
    get_or_submit_job,
    load_registry,
    poll_batch_job,
    process_batch_results,
    save_registry,
    submit_stylize_batch,
    _frame_to_request,
)
from overripe.core.models import QuotaExceededError, UsageMetrics


def _fake_job(state: str, file_name: str = "files/result-123", name: str = "batches/abc"):
    """Build a MagicMock that mimics the SDK's job object shape."""
    job = MagicMock()
    job.name = name
    job.state.name = state
    job.dest.file_name = file_name
    job.error = None if state == "JOB_STATE_SUCCEEDED" else {"message": "something"}
    return job


class TestBatchKeyAndRegistry(unittest.TestCase):
    def test_compute_key_stable_for_same_inputs(self):
        items_a = [{"key": "f1", "frame_path": "/a/1.jpg", "prompt": "p1"},
                   {"key": "f2", "frame_path": "/a/2.jpg", "prompt": "p2"}]
        items_b = list(reversed(items_a))  # same set, different order
        self.assertEqual(
            compute_batch_key("m", items_a),
            compute_batch_key("m", items_b),
        )

    def test_compute_key_differs_on_model_change(self):
        items = [{"key": "f1", "frame_path": "/a/1.jpg", "prompt": "p1"}]
        self.assertNotEqual(
            compute_batch_key("flash", items),
            compute_batch_key("pro", items),
        )

    def test_compute_key_changes_on_file_content_and_sampling_params(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "f.jpg")
            with open(path, "wb") as f:
                f.write(b"version-1")
            items = [{"key": "f1", "frame_path": path, "prompt": "p"}]
            base = compute_batch_key("m", items)
            self.assertEqual(base, compute_batch_key("m", items))
            # Sampling params are part of the key.
            self.assertNotEqual(base, compute_batch_key("m", items, temperature=0.9))
            self.assertNotEqual(base, compute_batch_key("m", items, top_p=0.5))
            self.assertNotEqual(base, compute_batch_key("m", items, top_k=10))
            # Changing the source bytes (same path) changes the key.
            with open(path, "wb") as f:
                f.write(b"version-2-changed")
            changed = compute_batch_key("m", items)
            self.assertNotEqual(base, changed)

    def test_registry_roundtrip(self):
        with tempfile.TemporaryDirectory() as session_dir:
            self.assertEqual(load_registry(session_dir), {})
            save_registry(session_dir, {"k": {"job_name": "batches/1"}})
            self.assertEqual(
                load_registry(session_dir),
                {"k": {"job_name": "batches/1"}},
            )
            # File was written at the expected path.
            self.assertTrue(os.path.exists(os.path.join(session_dir, REGISTRY_FILENAME)))


class TestJSONLSerialization(unittest.TestCase):
    def test_frame_to_request_includes_image_and_prompt(self):
        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tf:
            tf.write(b"fake-image-bytes")
            frame_path = tf.name
        try:
            item = {
                "key": "frame_42",
                "frame_path": frame_path,
                "original_frame_index": 42,
                "prompt": "stylize it",
            }
            req = _frame_to_request(item, temperature=0.5, top_p=0.9, top_k=40)

            self.assertEqual(req["key"], "frame_42")
            parts = req["request"]["contents"][0]["parts"]
            self.assertEqual(parts[0]["text"], "stylize it")
            # Image payload is base64 of the file bytes.
            decoded = base64.b64decode(parts[1]["inlineData"]["data"])
            self.assertEqual(decoded, b"fake-image-bytes")
            # Image generation requires responseModalities.
            self.assertIn("IMAGE", req["request"]["generation_config"]["responseModalities"])
            self.assertEqual(req["request"]["generation_config"]["temperature"], 0.5)
        finally:
            os.unlink(frame_path)

    def test_frame_to_request_preserves_png_and_transcodes_bmp(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as d:
            png_path = os.path.join(d, "a.png")
            bmp_path = os.path.join(d, "b.bmp")
            Image.new("RGB", (4, 4), "red").save(png_path, format="PNG")
            Image.new("RGB", (4, 4), "blue").save(bmp_path, format="BMP")

            png_req = _frame_to_request({"key": "k1", "frame_path": png_path, "prompt": "p"}, 0.7, 0.95, 40)
            bmp_req = _frame_to_request({"key": "k2", "frame_path": bmp_path, "prompt": "p"}, 0.7, 0.95, 40, image_size="2K")

            self.assertEqual(png_req["request"]["contents"][0]["parts"][1]["inlineData"]["mimeType"], "image/png")
            bmp_inline = bmp_req["request"]["contents"][0]["parts"][1]["inlineData"]
            self.assertEqual(bmp_inline["mimeType"], "image/png")
            self.assertTrue(base64.b64decode(bmp_inline["data"]).startswith(b"\x89PNG"))
            self.assertEqual(bmp_req["request"]["generation_config"]["imageConfig"], {"imageSize": "2K"})

    def test_submit_maps_pro_2k_to_real_api_model_and_2k_config(self):
        with tempfile.TemporaryDirectory() as d:
            img_path = os.path.join(d, "f.png")
            with open(img_path, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\nfake")
            client = MagicMock()
            client.files.upload.return_value.name = "files/in"
            client.batches.create.return_value.name = "batches/1"

            submit_stylize_batch(
                client,
                [{"key": "frame_000000", "frame_path": img_path, "prompt": "p"}],
                model_id="gemini-3-pro-image-preview-2k",
                session_dir=d,
            )
            self.assertEqual(client.batches.create.call_args.kwargs["model"], "gemini-3-pro-image-preview")
            jsonl_files = sorted(f for f in os.listdir(d) if f.startswith("batch_input_") and f.endswith(".jsonl"))
            self.assertEqual(len(jsonl_files), 1)
            self.assertIn("pro_2k", jsonl_files[0])
            with open(os.path.join(d, jsonl_files[0]), encoding="utf-8") as f:
                line = json.loads(f.readline())
            self.assertEqual(line["request"]["generation_config"]["imageConfig"], {"imageSize": "2K"})

    def test_two_models_in_one_session_produce_distinct_jsonl_files(self):
        with tempfile.TemporaryDirectory() as d:
            img_path = os.path.join(d, "f.png")
            with open(img_path, "wb") as f:
                f.write(b"\x89PNG\r\n\x1a\nfake")
            items = [{"key": "frame_000000", "frame_path": img_path, "prompt": "p"}]
            for model_id in ("gemini-3.1-flash-image-preview", "gemini-3-pro-image-preview"):
                client = MagicMock()
                client.files.upload.return_value.name = "files/in"
                client.batches.create.return_value.name = "batches/1"
                submit_stylize_batch(client, items, model_id=model_id, session_dir=d)
            jsonl_files = sorted(f for f in os.listdir(d) if f.startswith("batch_input_") and f.endswith(".jsonl"))
            self.assertEqual(len(jsonl_files), 2)
            self.assertTrue(any("flash" in name for name in jsonl_files))
            self.assertTrue(any("pro" in name and "flash" not in name for name in jsonl_files))
            # Neither file was overwritten by the second submission: both parse.
            for name in jsonl_files:
                with open(os.path.join(d, name), encoding="utf-8") as f:
                    line = json.loads(f.readline())
                self.assertEqual(line["key"], "frame_000000")


class TestGetOrSubmitJob(unittest.TestCase):
    def test_resumes_existing_running_job_without_resubmission(self):
        with tempfile.TemporaryDirectory() as session_dir:
            items = [{"key": "f1", "frame_path": "/a/1.jpg", "prompt": "p"}]
            key = compute_batch_key("flash-img", items)
            save_registry(session_dir, {
                key: {"job_name": "batches/existing", "state": "JOB_STATE_RUNNING"},
            })
            client = MagicMock()
            name, resumed = get_or_submit_job(
                client, items, "flash-img", session_dir,
                temperature=0.7, top_p=0.95, top_k=40,
            )
            self.assertEqual(name, "batches/existing")
            self.assertTrue(resumed)
            # No submission attempted.
            client.files.upload.assert_not_called()
            client.batches.create.assert_not_called()

    def test_resubmits_if_prior_job_failed(self):
        with tempfile.TemporaryDirectory() as session_dir:
            items = [{"key": "f1", "frame_path": "/a/1.jpg", "prompt": "p"}]
            key = compute_batch_key("flash-img", items)
            save_registry(session_dir, {
                key: {"job_name": "batches/old", "state": "JOB_STATE_FAILED"},
            })
            client = MagicMock()
            client.files.upload.return_value = MagicMock(name="files/new-input")
            client.files.upload.return_value.name = "files/new-input"
            client.batches.create.return_value = MagicMock(name="batches/fresh")
            client.batches.create.return_value.name = "batches/fresh"

            with patch.object(batch_stylizer, "_write_jsonl", return_value=1):
                name, resumed = get_or_submit_job(
                    client, items, "flash-img", session_dir,
                    temperature=0.7, top_p=0.95, top_k=40,
                )
            self.assertEqual(name, "batches/fresh")
            self.assertFalse(resumed)
            client.batches.create.assert_called_once()


class TestPolling(unittest.TestCase):
    def test_returns_job_on_success(self):
        client = MagicMock()
        client.batches.get.side_effect = [
            _fake_job("JOB_STATE_RUNNING"),
            _fake_job("JOB_STATE_SUCCEEDED"),
        ]
        with patch("time.sleep"):
            job = poll_batch_job(client, "batches/abc", poll_interval=0, max_wait_hours=1)
        self.assertEqual(job.state.name, "JOB_STATE_SUCCEEDED")

    def test_raises_on_failed_terminal_state(self):
        client = MagicMock()
        client.batches.get.return_value = _fake_job("JOB_STATE_FAILED")
        with patch("time.sleep"), self.assertRaises(BatchJobFailed):
            poll_batch_job(client, "batches/abc", poll_interval=0, max_wait_hours=1)

    def test_quota_error_translates_to_QuotaExceededError(self):
        client = MagicMock()
        client.batches.get.side_effect = RuntimeError("RESOURCE_EXHAUSTED: quota exceeded")
        with patch("time.sleep"), self.assertRaises(QuotaExceededError):
            poll_batch_job(client, "batches/abc", poll_interval=0, max_wait_hours=1)

    def test_quota_error_carries_metrics_snapshot(self):
        client = MagicMock()
        client.batches.get.side_effect = RuntimeError("RESOURCE_EXHAUSTED: quota exceeded per day")
        metrics = UsageMetrics()
        with patch("time.sleep"):
            with self.assertRaises(QuotaExceededError) as ctx:
                poll_batch_job(client, "batches/abc", poll_interval=0, max_wait_hours=1, metrics=metrics)
        self.assertIs(ctx.exception.metrics_snapshot, metrics)

    def test_registry_updated_on_each_poll(self):
        with tempfile.TemporaryDirectory() as session_dir:
            save_registry(session_dir, {
                "k": {"job_name": "batches/abc", "state": "JOB_STATE_PENDING"},
            })
            client = MagicMock()
            client.batches.get.side_effect = [
                _fake_job("JOB_STATE_RUNNING"),
                _fake_job("JOB_STATE_SUCCEEDED"),
            ]
            with patch("time.sleep"):
                poll_batch_job(
                    client, "batches/abc",
                    session_dir=session_dir, poll_interval=0, max_wait_hours=1,
                )
            reg = load_registry(session_dir)
            self.assertEqual(reg["k"]["state"], "JOB_STATE_SUCCEEDED")


class TestProcessResults(unittest.TestCase):
    def _write_png(self, path):
        # Tiny valid PNG (1x1 white). Not strictly required to be valid for
        # these tests, but makes debug output sensible.
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\nfake-image")

    def test_processes_jsonl_and_writes_output_plus_cache(self):
        with tempfile.TemporaryDirectory() as workdir:
            frame_path = os.path.join(workdir, "f1.jpg")
            self._write_png(frame_path)

            stylize_items = [{
                "key": "frame_000042",
                "frame_path": frame_path,
                "original_frame_index": 42,
                "prompt": "stylize",
            }]

            # Fake result JSONL (one line per request, camelCase inlineData).
            image_bytes = b"\x89PNG\r\n\x1a\n-result-bytes-"
            result_line = json.dumps({
                "key": "frame_000042",
                "response": {
                    "candidates": [{
                        "content": {"parts": [
                            {"text": "ok"},
                            {"inlineData": {"mimeType": "image/png",
                                             "data": base64.b64encode(image_bytes).decode()}},
                        ]},
                    }],
                },
            })

            client = MagicMock()
            client.files.download.return_value = (result_line + "\n").encode("utf-8")
            job = _fake_job("JOB_STATE_SUCCEEDED", file_name="files/result-xyz")

            output_dir = os.path.join(workdir, "out")
            cache_dir = os.path.join(workdir, "cache")
            results = process_batch_results(
                client, job, stylize_items, output_dir, cache_dir,
                model_id="gemini-3.1-flash-image-preview",
            )
            self.assertEqual(len(results), 1)
            self.assertEqual(results[0]["original_frame_index"], 42)
            # Output file exists with the expected naming.
            expected = os.path.join(output_dir, "stylized_000042.png")
            self.assertTrue(os.path.exists(expected))
            with open(expected, "rb") as f:
                self.assertEqual(f.read(), image_bytes)
            # Cache populated under MD5 + model slug.
            cache_files = os.listdir(cache_dir)
            self.assertEqual(len(cache_files), 1)
            self.assertTrue(cache_files[0].endswith("_flash.png"))

    def test_skips_thought_images_and_records_batch_usage(self):
        with tempfile.TemporaryDirectory() as workdir:
            frame_path = os.path.join(workdir, "f1.jpg")
            self._write_png(frame_path)
            stylize_items = [{
                "key": "frame_000001",
                "frame_path": frame_path,
                "original_frame_index": 1,
                "prompt": "stylize",
            }]
            thought_bytes = b"\x89PNG\r\n\x1a\nthought-draft"
            final_bytes = b"\x89PNG\r\n\x1a\nfinal-render"
            result_line = json.dumps({
                "key": "frame_000001",
                "response": {
                    "usageMetadata": {
                        "promptTokenCount": 300,
                        "candidatesTokenCount": 150,
                        "thoughtsTokenCount": 50,
                    },
                    "candidates": [{
                        "content": {"parts": [
                            {"thought": True, "inlineData": {"mimeType": "image/png", "data": base64.b64encode(thought_bytes).decode()}},
                            {"inlineData": {"mimeType": "image/png", "data": base64.b64encode(final_bytes).decode()}},
                        ]},
                    }],
                },
            })
            client = MagicMock()
            client.files.download.return_value = (result_line + "\n").encode("utf-8")
            job = _fake_job("JOB_STATE_SUCCEEDED", file_name="files/result-xyz")
            metrics = UsageMetrics()
            output_dir = os.path.join(workdir, "out")
            cache_dir = os.path.join(workdir, "cache")

            results = process_batch_results(
                client, job, stylize_items, output_dir, cache_dir,
                model_id="gemini-3-pro-image-preview", metrics=metrics,
            )
            self.assertEqual(len(results), 1)
            with open(results[0]["path"], "rb") as f:
                self.assertEqual(f.read(), final_bytes)
            self.assertEqual(metrics.total_input_tokens, 300)
            self.assertEqual(metrics.total_output_tokens, 200)

    def test_raises_if_job_has_no_dest_file(self):
        with tempfile.TemporaryDirectory() as workdir:
            client = MagicMock()
            job = MagicMock()
            job.name = "batches/x"
            job.dest = None
            with self.assertRaises(BatchJobFailed):
                process_batch_results(
                    client, job, [], os.path.join(workdir, "o"),
                    os.path.join(workdir, "c"), "gemini-3.1-flash-image-preview",
                )


class TestBatchSubmitWorkflow(unittest.TestCase):
    def _write_image(self, path, data=b"fake-image-bytes"):
        with open(path, "wb") as f:
            f.write(data)

    def _mock_client(self):
        client = MagicMock()
        client._api_client.vertexai = False
        return client

    def test_rejects_openai_and_manual_models(self):
        from overripe.workflows import batch_submit
        with tempfile.TemporaryDirectory() as d:
            input_dir = os.path.join(d, "in")
            session_dir = os.path.join(d, "session")
            os.makedirs(input_dir)
            self._write_image(os.path.join(input_dir, "a.jpg"))
            for model in ("gpt-image-1.5", "chatgpt-manual", "manual-chatgpt-images"):
                with patch.object(batch_stylizer, "get_or_submit_job") as submit_mock:
                    rc = batch_submit.main([
                        "--input-dir", input_dir, "--session-dir", session_dir,
                        "--model", model, "--config", os.path.join(d, "missing.yaml"),
                    ])
                self.assertNotEqual(rc, 0, model)
                submit_mock.assert_not_called()

    def test_rejects_vertex_flag_cleanly(self):
        from overripe.workflows import batch_submit
        with tempfile.TemporaryDirectory() as d:
            input_dir = os.path.join(d, "in")
            session_dir = os.path.join(d, "session")
            os.makedirs(input_dir)
            self._write_image(os.path.join(input_dir, "a.jpg"))
            with patch.object(batch_stylizer, "get_or_submit_job") as submit_mock:
                rc = batch_submit.main([
                    "--input-dir", input_dir, "--session-dir", session_dir,
                    "--model", "nano-banana-3", "--vertexai",
                    "--config", os.path.join(d, "missing.yaml"),
                ])
            self.assertNotEqual(rc, 0)
            submit_mock.assert_not_called()

    def test_rejects_vertex_client_cleanly(self):
        from overripe.workflows import batch_submit
        with tempfile.TemporaryDirectory() as d:
            input_dir = os.path.join(d, "in")
            session_dir = os.path.join(d, "session")
            os.makedirs(input_dir)
            self._write_image(os.path.join(input_dir, "a.jpg"))
            client = self._mock_client()
            client._api_client.vertexai = True
            with patch("overripe.workflows.batch_submit.get_genai_client", return_value=client), \
                    patch.object(batch_stylizer, "get_or_submit_job") as submit_mock:
                rc = batch_submit.main([
                    "--input-dir", input_dir, "--session-dir", session_dir,
                    "--model", "nano-banana-3",
                    "--config", os.path.join(d, "missing.yaml"),
                ])
            self.assertNotEqual(rc, 0)
            submit_mock.assert_not_called()

    def test_skips_cached_and_present_outputs_but_submits_rest(self):
        from overripe.workflows import batch_submit
        from overripe.core.catalog import model_cache_slug
        from overripe.core.stylize import get_file_hash
        with tempfile.TemporaryDirectory() as d:
            input_dir = os.path.join(d, "in")
            session_dir = os.path.join(d, "session")
            cache_dir = os.path.join(d, "cache", "stylized", "painterly")
            output_dir = os.path.join(session_dir, "stylized_frames")
            os.makedirs(input_dir)
            os.makedirs(cache_dir)
            os.makedirs(output_dir)
            p_a = os.path.join(input_dir, "a.jpg")
            p_b = os.path.join(input_dir, "b.png")
            p_c = os.path.join(input_dir, "c.webp")
            self._write_image(p_a, b"a-bytes")
            self._write_image(p_b, b"b-bytes")
            self._write_image(p_c, b"c-bytes")
            # a.jpg is in the per-style cache; b.png already has an output.
            model_id = "gemini-nano-banana-3"
            cached = os.path.join(cache_dir, f"{get_file_hash(p_a)}_{model_cache_slug(model_id)}.png")
            self._write_image(cached, b"cached")
            # Sorted order from list_photo_paths is a, b, c -> indices 0,1,2.
            self._write_image(os.path.join(output_dir, "stylized_000001.png"), b"out")
            client = self._mock_client()
            with patch("overripe.workflows.batch_submit.get_genai_client", return_value=client), \
                    patch.object(batch_stylizer, "get_or_submit_job", return_value=("batches/new", False)) as submit_mock:
                rc = batch_submit.main([
                    "--input-dir", input_dir, "--session-dir", session_dir,
                    "--model", "nano-banana-3", "--cache-dir", cache_dir,
                    "--config", os.path.join(d, "missing.yaml"),
                ])
            self.assertEqual(rc, 0)
            submit_mock.assert_called_once()
            submitted_items = submit_mock.call_args.args[1]
            self.assertEqual([i["frame_path"] for i in submitted_items], [p_c])
            self.assertEqual(submitted_items[0]["original_frame_index"], 2)

    def test_uses_supported_extensions_case_insensitively(self):
        from overripe.workflows import batch_submit
        with tempfile.TemporaryDirectory() as d:
            input_dir = os.path.join(d, "in")
            session_dir = os.path.join(d, "session")
            os.makedirs(input_dir)
            for name in ("a.HEIC", "b.heif", "c.BMP", "d.TIF", "e.tiff", "f.JPG"):
                self._write_image(os.path.join(input_dir, name), b"x")
            self._write_image(os.path.join(input_dir, "ignore.txt"), b"x")
            client = self._mock_client()
            with patch("overripe.workflows.batch_submit.get_genai_client", return_value=client), \
                    patch.object(batch_stylizer, "get_or_submit_job", return_value=("batches/new", False)) as submit_mock:
                rc = batch_submit.main([
                    "--input-dir", input_dir, "--session-dir", session_dir,
                    "--model", "nano-banana-3",
                    "--config", os.path.join(d, "missing.yaml"),
                ])
            self.assertEqual(rc, 0)
            submitted_items = submit_mock.call_args.args[1]
            self.assertEqual(len(submitted_items), 6)

    def test_loads_config_defaults_for_model_and_sampling(self):
        from overripe.workflows import batch_submit
        with tempfile.TemporaryDirectory() as d:
            input_dir = os.path.join(d, "in")
            session_dir = os.path.join(d, "session")
            os.makedirs(input_dir)
            self._write_image(os.path.join(input_dir, "a.jpg"))
            cfg = os.path.join(d, "config.yaml")
            with open(cfg, "w", encoding="utf-8") as f:
                f.write(
                    "style: watercolor\n"
                    "models:\n"
                    "  stylizer:\n"
                    "    name: flash\n"
                    "    temperature: 0.9\n"
                    "    top_p: 0.8\n"
                    "    top_k: 12\n"
                )
            client = self._mock_client()
            with patch("overripe.workflows.batch_submit.get_genai_client", return_value=client) as factory_mock, \
                    patch.object(batch_stylizer, "get_or_submit_job", return_value=("batches/new", False)) as submit_mock:
                rc = batch_submit.main([
                    "--input-dir", input_dir, "--session-dir", session_dir,
                    "--config", cfg,
                ])
            self.assertEqual(rc, 0)
            # Config is forwarded to the client factory (vertex settings etc.).
            self.assertIn("config", factory_mock.call_args.kwargs)
            args = submit_mock.call_args.args
            self.assertEqual(args[2], "gemini-3.1-flash-image-preview")
            self.assertEqual(args[4:], (0.9, 0.8, 12))
            # Style also comes from config.
            self.assertIn("watercolor", submit_mock.call_args.args[1][0]["prompt"].lower())


if __name__ == "__main__":
    unittest.main()
