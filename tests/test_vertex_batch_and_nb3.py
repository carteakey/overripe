"""Unit tests for Vertex AI NB3 routing, sampling-param stripping, GCS Batch, budget caps, and gamification styles."""
import base64
import json
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from PIL import Image

from overripe.core import batch as batch_mod
from overripe.core import styles
from overripe.core.catalog import default_vertex_location, supports_sampling_params
from overripe.core.client import client_for_model, is_vertex_client
from overripe.core.models import UsageMetrics, estimate_images_cost_usd
from overripe.core.run import stylize_scenes
from overripe.core.stylize import process_single_frame


class TestNB3ModelRules(unittest.TestCase):
    def test_nb3_disables_sampling_params_and_routes_global(self):
        for m in (
            "gemini-nano-banana-3",
            "gemini-nano-banana-3-2k",
            "gemini-nano-banana-3-4k",
            "gemini-nano-banana-3-8k",
        ):
            self.assertFalse(supports_sampling_params(m))
            self.assertEqual(default_vertex_location(m), "global")

        self.assertTrue(supports_sampling_params("gemini-3.1-flash-image-preview"))
        self.assertTrue(supports_sampling_params("gemini-3-pro-image-preview-2k"))
        self.assertEqual(default_vertex_location("veo-3.1-fast-generate-preview"), "us-central1")
        self.assertEqual(default_vertex_location("imagen-4.0-ultra-generate-001"), "us-central1")

    def test_sync_nb3_omits_sampling_params_in_generate_content_config(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "in.png")
            out_dir = os.path.join(d, "out")
            cache_dir = os.path.join(d, "cache")
            os.makedirs(out_dir)
            Image.new("RGB", (8, 8), "red").save(src)

            part = MagicMock()
            part.thought = False
            part.inline_data = b"img"
            part.as_image.return_value = Image.new("RGB", (8, 8), "green")
            resp = MagicMock()
            resp.parts = [part]
            resp.usage_metadata = None
            client = MagicMock()
            client._api_client.vertexai = False
            client.models.generate_content.return_value = resp

            res = process_single_frame(
                client,
                {"path": src, "original_frame_index": 0},
                out_dir,
                model_id="gemini-nano-banana-3-2k",
                cache_dir=cache_dir,
                temperature=0.9,
                top_p=0.95,
                top_k=40,
            )
            self.assertIsNotNone(res)
            cfg = client.models.generate_content.call_args.kwargs["config"]
            self.assertIsNone(cfg.temperature)
            self.assertIsNone(cfg.top_p)
            self.assertIsNone(cfg.top_k)
            self.assertEqual(cfg.image_config.image_size, "2K")

    def test_client_for_model_routes_vertex_nb3_to_global(self):
        parent = MagicMock()
        parent._api_client.vertexai = True
        parent._api_client.project = "proj-123"
        parent._api_client.location = "us-central1"
        parent._api_client._credentials = "fake-creds"
        parent._vertex_location_clients = {}

        with patch("overripe.core.client.genai.Client") as mock_ctor:
            sibling = MagicMock()
            mock_ctor.return_value = sibling
            routed = client_for_model(parent, "gemini-nano-banana-3")
            self.assertIs(routed, sibling)
            mock_ctor.assert_called_once_with(
                vertexai=True,
                project="proj-123",
                location="global",
                credentials="fake-creds",
            )
            # Second call reuses cached sibling
            self.assertIs(client_for_model(parent, "gemini-nano-banana-3-2k"), sibling)
            self.assertEqual(mock_ctor.call_count, 1)

        # Already matching location returns parent unchanged
        self.assertIs(client_for_model(parent, "veo-3.1-fast-generate-preview"), parent)


class TestVertexGCSBatch(unittest.TestCase):
    def test_vertex_batch_submit_uses_gcs_filedata_and_omits_nb3_sampling(self):
        with tempfile.TemporaryDirectory() as d:
            img0 = os.path.join(d, "a.png")
            img1 = os.path.join(d, "b.jpg")
            Image.new("RGB", (8, 8), "red").save(img0)
            Image.new("RGB", (8, 8), "blue").save(img1)

            client = MagicMock()
            client._api_client.vertexai = True
            client._api_client.project = "my-gcp-proj"
            client._api_client.location = "global"
            client.batches.create.return_value.name = "projects/my-gcp-proj/locations/global/batchPredictionJobs/999"

            items = [
                {"key": "frame_000000", "frame_path": img0, "original_frame_index": 0, "prompt": "p0"},
                {"key": "frame_000001", "frame_path": img1, "original_frame_index": 1, "prompt": "p1"},
            ]
            uploaded = []
            with patch("overripe.core.batch._ensure_gcs_bucket") as ensure_bkt, \
                 patch("overripe.core.batch._gcs_upload_file", side_effect=lambda lp, uri: uploaded.append((lp, uri))):
                job_name = batch_mod.submit_stylize_batch(
                    client, items, model_id="gemini-nano-banana-3-2k", session_dir=d,
                    gcs_bucket="gs://test-bucket/",
                )

            self.assertEqual(job_name, "projects/my-gcp-proj/locations/global/batchPredictionJobs/999")
            ensure_bkt.assert_called_once_with("test-bucket", project="my-gcp-proj")
            self.assertEqual(len(uploaded), 3)  # 2 frames + 1 jsonl
            self.assertTrue(uploaded[-1][1].endswith("/batch_input.jsonl"))

            create_kwargs = client.batches.create.call_args.kwargs
            self.assertEqual(create_kwargs["model"], "gemini-nano-banana-3")
            self.assertTrue(create_kwargs["src"].startswith("gs://test-bucket/overripe/"))
            self.assertTrue(create_kwargs["config"]["dest"].endswith("/output/"))

            jsonl_path = os.path.join(d, "batch_input_nano_banana_3_2k.jsonl")
            with open(jsonl_path, encoding="utf-8") as f:
                lines = [json.loads(line) for line in f]
            self.assertEqual(len(lines), 2)
            req0 = lines[0]["request"]
            self.assertIn("fileData", req0["contents"][0]["parts"][1])
            self.assertTrue(req0["contents"][0]["parts"][1]["fileData"]["fileUri"].endswith("/frame_000000.png"))
            gen_cfg = req0["generationConfig"]
            self.assertEqual(gen_cfg["imageConfig"], {"imageSize": "2K"})
            self.assertNotIn("temperature", gen_cfg)
            self.assertNotIn("topP", gen_cfg)
            self.assertNotIn("topK", gen_cfg)

    def test_vertex_batch_process_results_correlates_out_of_order_gcs_shards(self):
        with tempfile.TemporaryDirectory() as d:
            img0 = os.path.join(d, "a.png")
            img1 = os.path.join(d, "b.png")
            Image.new("RGB", (4, 4), "red").save(img0)
            Image.new("RGB", (4, 4), "blue").save(img1)
            out_dir = os.path.join(d, "out")
            cache_dir = os.path.join(d, "cache")

            # Fake PNG payloads
            b64_0 = base64.b64encode(b"\x89PNG-zero").decode()
            b64_1 = base64.b64encode(b"\x89PNG-one").decode()

            # Vertex returns frame_000001 BEFORE frame_000000 and omits top-level `key`
            shard_text = "\n".join([
                json.dumps({
                    "request": {
                        "contents": [{"role": "user", "parts": [
                            {"text": "p1"},
                            {"fileData": {"fileUri": "gs://bkt/overripe/run/inputs/frame_000001.png", "mimeType": "image/png"}},
                        ]}]
                    },
                    "response": {
                        "candidates": [{"content": {"parts": [{"inlineData": {"mimeType": "image/png", "data": b64_1}}]}}],
                        "usageMetadata": {"promptTokenCount": 1120, "candidatesTokenCount": 1680},
                    },
                }),
                json.dumps({
                    "request": {
                        "contents": [{"role": "user", "parts": [
                            {"text": "p0"},
                            {"fileData": {"fileUri": "gs://bkt/overripe/run/inputs/frame_000000.png", "mimeType": "image/png"}},
                        ]}]
                    },
                    "response": {
                        "candidates": [{"content": {"parts": [
                            {"thought": True, "text": "thinking..."},
                            {"inlineData": {"mimeType": "image/png", "data": b64_0}},
                        ]}}],
                        "usageMetadata": {"promptTokenCount": 1120, "candidatesTokenCount": 1680},
                    },
                }),
            ])

            job = MagicMock()
            job.name = "projects/p/locations/global/batchPredictionJobs/1"
            job.dest.file_name = None
            job.dest.gcs_uri = "gs://bkt/overripe/run/output/"

            items = [
                {"key": "frame_000000", "frame_path": img0, "original_frame_index": 0, "prompt": "p0"},
                {"key": "frame_000001", "frame_path": img1, "original_frame_index": 1, "prompt": "p1"},
            ]
            metrics = UsageMetrics(model_tier="nano_banana_3_2k")
            client = MagicMock()
            client._api_client.vertexai = True

            with patch("overripe.core.batch._gcs_list_jsonl", return_value=["gs://bkt/overripe/run/output/predictions.jsonl"]), \
                 patch("overripe.core.batch._gcs_read_text", return_value=shard_text):
                got = batch_mod.process_batch_results(
                    client, job, items, out_dir, cache_dir,
                    model_id="gemini-nano-banana-3-2k", metrics=metrics,
                )

            self.assertEqual([g["original_frame_index"] for g in got], [0, 1])
            with open(os.path.join(out_dir, "stylized_000000.png"), "rb") as f:
                self.assertEqual(f.read(), b"\x89PNG-zero")
            with open(os.path.join(out_dir, "stylized_000001.png"), "rb") as f:
                self.assertEqual(f.read(), b"\x89PNG-one")
            self.assertEqual(metrics.total_input_tokens, 2240)

    def test_run_routes_vertex_batch_when_project_or_bucket_set_and_enforces_budget(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "a.png")
            Image.new("RGB", (8, 8), "red").save(src)
            scenes = [{"scene_index": 0, "frames": [{"path": src, "original_frame_index": 0}]}]

            client = MagicMock()
            client._api_client.vertexai = True
            client._api_client.project = "proj-abc"

            # Budget cap triggers before any API call
            with self.assertRaises(ValueError):
                stylize_scenes(
                    client, scenes, model_ids=["gemini-nano-banana-3-4k"],
                    style=styles.PRESETS["pixel-rpg"],
                    stylized_dir=os.path.join(d, "out"),
                    cache_dir=os.path.join(d, "cache"),
                    session_dir=d,
                    metrics=UsageMetrics(),
                    batch=False,
                    describe=False,
                    max_budget_usd=0.01,
                )

            # Vertex batch routes to run_stylize_batch with derived gcs_bucket
            with patch("overripe.core.run.batch_stylizer.run_stylize_batch", return_value=[]) as run_b:
                stylize_scenes(
                    client, scenes, model_ids=["gemini-nano-banana-3-2k"],
                    style=styles.PRESETS["pixel-rpg"],
                    stylized_dir=os.path.join(d, "out"),
                    cache_dir=os.path.join(d, "cache"),
                    session_dir=d,
                    metrics=UsageMetrics(),
                    batch=True,
                    describe=False,
                    max_budget_usd=1.0,
                )
            run_b.assert_called_once()
            self.assertEqual(run_b.call_args.kwargs["gcs_bucket"], "overripe-batch-proj-abc")


class TestGamificationStylesAndLedger(unittest.TestCase):
    def test_gamification_presets_exist(self):
        for name in ("pixel-rpg", "mythic-hades", "cozy-stardew", "ps2-cover", "trading-card"):
            st = styles.resolve(name=name)
            self.assertEqual(st.name, name)
            self.assertIn("Keep the exact same structural composition", st.image)

    def test_ledger_recording_and_cost_estimator(self):
        self.assertAlmostEqual(estimate_images_cost_usd(["gemini-nano-banana-3-2k"], 10, is_batch=False), 0.504, places=4)
        self.assertAlmostEqual(estimate_images_cost_usd(["gemini-nano-banana-3-2k"], 10, is_batch=True), 0.252, places=4)

        with tempfile.TemporaryDirectory() as d:
            ledger = os.path.join(d, "ledger.jsonl")
            m = UsageMetrics(model_tier="nano_banana_3_2k", backend="Google Cloud Vertex AI")
            m.add_image("gemini-nano-banana-3-2k", is_batch=True)
            m.add_image("gemini-nano-banana-3-2k", is_batch=True)
            written = m.record_to_ledger(session_id="s1", workflow="images", style="pixel-rpg", ledger_path=ledger)
            self.assertEqual(written, ledger)
            with open(ledger, encoding="utf-8") as f:
                rec = json.loads(f.readline())
            self.assertEqual(rec["session_id"], "s1")
            self.assertAlmostEqual(rec["est_cost_usd"], 0.0504, places=4)
            self.assertGreater(rec["est_cost_cad"], rec["est_cost_usd"])


class TestImgCartSync(unittest.TestCase):
    def test_pull_matches_prefix_tag_and_inbox_without_duplicates(self):
        from overripe.workflows import imgcart as ic

        lib_resp = {
            "images": [
                {"key": "overripe/personal/trip1.jpg", "tags": []},
                {"key": "private/portrait.png", "tags": ["overripe-gamify"]},
                {"key": "carteakey/photos/unrelated.webp", "tags": ["site-photo"]},
            ],
            "pagination": {"hasMore": False},
        }
        inbox_resp = {
            "items": [
                {"id": "_inbox/123-abc.heic", "note": "overripe pixel-rpg", "originalName": "IMG_1001.heic"},
                {"id": "_inbox/456-def.jpg", "note": "blog post", "originalName": "blog.jpg"},
            ],
            "pagination": {"hasMore": False},
        }

        def fake_get_json(url, token, timeout=30):
            return lib_resp if "/api/images" in url else inbox_resp

        with tempfile.TemporaryDirectory() as d:
            with patch.object(ic, "_get_json", side_effect=fake_get_json), \
                 patch.object(ic, "_download_bytes", return_value=b"fake-img"):
                r1 = ic.pull_from_imgcart(d, base_url="https://img.example", token="tok")
                self.assertEqual(r1["downloaded"], 3)
                self.assertEqual(r1["skipped"], 0)
                # Second run skips all 3 already-downloaded items
                r2 = ic.pull_from_imgcart(d, base_url="https://img.example", token="tok")
                self.assertEqual(r2["downloaded"], 0)
                self.assertEqual(r2["skipped"], 3)


class TestFoundryPackage(unittest.TestCase):
    def test_register_and_winner_uniqueness(self):
        from pathlib import Path
        from overripe.foundry import registry

        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            img1 = tmp / "a.png"
            img2 = tmp / "b.png"
            Image.new("RGB", (16, 16), "red").save(img1)
            Image.new("RGB", (16, 16), "blue").save(img2)

            with patch.object(registry, "STATE_DIR", tmp), \
                 patch.object(registry, "MANIFEST_DIR", tmp / "manifests"), \
                 patch.object(registry, "REVIEWS_PATH", tmp / "reviews.json"), \
                 patch.object(registry, "EVENTS_PATH", tmp / "events.jsonl"):
                v1 = registry.register_variant(
                    project="18-dawns", asset_id="18D-PROP-TEST", category="prop",
                    name="Test Prop", path=str(img1),
                )
                v2 = registry.register_variant(
                    project="18-dawns", asset_id="18D-PROP-TEST", category="prop",
                    name="Test Prop", path=str(img2),
                )
                self.assertEqual(v1["variant_id"], "18D-PROP-TEST-v01")
                self.assertEqual(v2["variant_id"], "18D-PROP-TEST-v02")
                registry.save_review("18D-PROP-TEST", v1["variant_id"], "winner", project="18-dawns")
                registry.save_review("18D-PROP-TEST", v2["variant_id"], "winner", project="18-dawns")
                revs = registry.load_reviews()
                # Selecting a new winner demotes the previous winner to approved
                self.assertEqual(revs[v1["variant_id"]]["status"], "approved")
                self.assertEqual(revs[v2["variant_id"]]["status"], "winner")

    def test_hierarchy_tree_and_variant_order(self):
        from pathlib import Path
        from overripe.foundry import registry
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            old_state, old_man, old_rev, old_ev = (
                registry.STATE_DIR, registry.MANIFEST_DIR, registry.REVIEWS_PATH, registry.EVENTS_PATH
            )
            try:
                registry.STATE_DIR = tdp
                registry.MANIFEST_DIR = tdp / "manifests"
                registry.REVIEWS_PATH = tdp / "reviews.json"
                registry.EVENTS_PATH = tdp / "events.jsonl"
                img = tdp / "sprite.png"
                img2 = tdp / "sprite2.png"
                img.write_bytes(b"fake")
                img2.write_bytes(b"fake2")

                # Register out-of-order variants and verify natural sort + hierarchy inference
                registry.register_variant(project="18-dawns", asset_id="18D-CHAR-TESTHERO", category="character", name="Test Hero", path=str(img2), variant="v02")
                registry.register_variant(project="18-dawns", asset_id="18D-CHAR-TESTHERO", category="character", name="Test Hero", path=str(img), variant="v01")
                registry.register_variant(project="18-dawns", asset_id="18D-VAR-TESTHERO", category="character", name="Test Hero Vars", path=str(img), variant="v01")
                registry.register_variant(project="18-dawns", asset_id="18D-ANIM-TESTHERO-BREATH", category="spritesheet", name="Breath", path=str(img), variant="v01")
                registry.register_variant(project="18-dawns", asset_id="18D-ANIM-TESTHERO-WALK", category="spritesheet", name="Walk", path=str(img), variant="v01")

                tree = registry.build_tree("18-dawns")
                self.assertEqual(len(tree), 1)
                root = tree[0]
                self.assertEqual(root["id"], "18D-CHAR-TESTHERO")
                self.assertEqual([v["variant_id"] for v in root["variants"]], ["18D-CHAR-TESTHERO-v01", "18D-CHAR-TESTHERO-v02"])
                self.assertEqual([c["slot"] for c in root["children"]], ["variations", "anim:breath", "anim:walk"])
                self.assertEqual(root["stats"]["anim_count"], 2)
                self.assertEqual(root["stats"]["var_groups"], 1)
                self.assertEqual(root["stats"]["total_variants"], 5)
            finally:
                registry.STATE_DIR, registry.MANIFEST_DIR, registry.REVIEWS_PATH, registry.EVENTS_PATH = (
                    old_state, old_man, old_rev, old_ev
                )

if __name__ == "__main__":
    unittest.main()
