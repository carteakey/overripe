"""Comprehensive tests for overripe hardening, Asset Foundry upgrades, spend anchor,
vertex_guard, real PNG magic bytes, 10 MB batch row guard, and Logan v3 video helpers.
"""
from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PIL import Image

from overripe.core import batch as batch_mod
from overripe.core import vertex_guard as vg
from overripe.core.models import (
    VEO_RATE_PER_SEC,
    VEO_RATE_PER_SEC_NO_AUDIO,
    UsageMetrics,
    veo_rate_per_sec,
)
from overripe.foundry import registry, spend
from overripe.foundry import server as foundry_server
from overripe.video import director, gridlock, veo


def _make_jpeg_bytes(size=(16, 16), color=(200, 80, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG", quality=85)
    raw = buf.getvalue()
    assert raw.startswith(b"\xff\xd8\xff")
    return raw


class TestVertexGuard(unittest.TestCase):
    def test_validate_nb3_params_rejects_forbidden_sampling(self):
        for key in ("temperature", "top_p", "topP", "top_k", "topK", "seed", "logprobs"):
            with self.assertRaises(ValueError):
                vg.validate_nb3_params("gemini-nano-banana-3-2k", {key: 0.5})
        # None values are allowed (omitted)
        vg.validate_nb3_params("gemini-nano-banana-3", {"temperature": None, "top_p": None})
        # Non-NB3 models are allowed
        vg.validate_nb3_params("gemini-3.1-flash-image-preview", {"temperature": 0.7})

    def test_check_disk_space_enforces_threshold(self):
        with tempfile.TemporaryDirectory() as d:
            free = vg.check_disk_space(d, min_free_bytes=1)
            self.assertGreater(free, 0)
            with self.assertRaises(RuntimeError):
                vg.check_disk_space(d, min_free_bytes=10**18)

    def test_save_image_bytes_reencodes_jpeg_to_real_png(self):
        jpg = _make_jpeg_bytes((20, 12))
        with tempfile.TemporaryDirectory() as d:
            png_path = Path(d) / "out.png"
            written = vg.save_image_bytes(png_path, jpg)
            self.assertEqual(written, png_path)
            data = png_path.read_bytes()
            self.assertTrue(data.startswith(vg.PNG_MAGIC))
            with Image.open(png_path) as im:
                self.assertEqual(im.format, "PNG")
                self.assertEqual(im.size, (20, 12))

            # With match_ext=True, saves as .jpg instead of re-encoding
            jpg_out = vg.save_image_bytes(Path(d) / "alt.png", jpg, match_ext=True)
            self.assertEqual(jpg_out.suffix, ".jpg")
            self.assertTrue(jpg_out.read_bytes().startswith(vg.JPEG_MAGIC))

    def test_nb3_sync_slot_enforces_spacing_and_lock(self):
        with tempfile.TemporaryDirectory() as d:
            lock_p = Path(d) / ".vertex_nb3_global.lock"
            sleeps = []
            now = [100.0]

            def fake_clock():
                return now[0]

            def fake_sleep(dt):
                sleeps.append(dt)
                now[0] += dt

            with vg.nb3_sync_slot(7.0, lock_path=lock_p, sleep_fn=fake_sleep, clock_fn=fake_clock):
                pass
            # Second call 2s later must wait 5s
            now[0] = 102.0
            with vg.nb3_sync_slot(7.0, lock_path=lock_p, sleep_fn=fake_sleep, clock_fn=fake_clock):
                pass
            self.assertEqual(len(sleeps), 1)
            self.assertAlmostEqual(sleeps[0], 5.0, places=3)

    def test_call_with_vertex_retry_backoff_and_proactive_refresh(self):
        calls = {"n": 0, "refresh": 0}
        sleeps = []
        now = [3000.0]

        def factory():
            calls["refresh"] += 1
            return f"client-{calls['refresh']}"

        def flaky(c):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED")
            if calls["n"] == 2:
                raise RuntimeError("503 UNAVAILABLE")
            return f"ok:{c}"

        res, client, ref_ts = vg.call_with_vertex_retry(
            flaky,
            "client-0",
            client_factory=factory,
            max_retries=4,
            base_delay=1.0,
            last_refresh_ts=0.0,  # older than 45 min (3000s > 2700s) -> proactive refresh triggers
            sleep_fn=lambda s: sleeps.append(s),
            clock_fn=lambda: now[0],
            rng_fn=lambda a, b: 1.0,
        )
        self.assertEqual(res, "ok:client-1")
        self.assertEqual(client, "client-1")
        self.assertEqual(calls["refresh"], 1)
        self.assertEqual(ref_ts, 3000.0)
        self.assertEqual(sleeps, [1.0, 2.0])

        # Also test 401 refresh mid-call
        auth_calls = {"n": 0}

        def auth_flaky(c):
            auth_calls["n"] += 1
            if auth_calls["n"] == 1:
                raise RuntimeError("401 UNAUTHENTICATED: token expired")
            return f"recovered:{c}"

        res2, client2, _ = vg.call_with_vertex_retry(
            auth_flaky,
            "client-1",
            client_factory=factory,
            last_refresh_ts=1000.0,
            clock_fn=lambda: 1005.0,
        )
        self.assertEqual(res2, "recovered:client-2")
        self.assertEqual(client2, "client-2")

    def test_batch_10mb_row_limit_guard_and_compaction(self):
        with tempfile.TemporaryDirectory() as d:
            ok_jsonl = Path(d) / "ok.jsonl"
            ok_jsonl.write_text('{"request": {"text": "hi"}}\n', encoding="utf-8")
            self.assertGreater(vg.validate_batch_jsonl_row_sizes(ok_jsonl, max_row_bytes=1024), 0)

            big_jsonl = Path(d) / "big.jsonl"
            big_jsonl.write_text('{"blob": "' + ("A" * 2048) + '"}\n', encoding="utf-8")
            with self.assertRaises(ValueError):
                vg.validate_batch_jsonl_row_sizes(big_jsonl, max_row_bytes=1024)

            # Force compaction on an oversized PNG
            arr = np.random.default_rng(42).integers(0, 255, size=(256, 256, 3), dtype=np.uint8)
            big_png = Path(d) / "big.png"
            Image.fromarray(arr).save(big_png, format="PNG")
            out_p, mime, ext = vg.compact_image_for_batch(big_png, max_bytes=120_000, dest_dir=d)
            self.assertEqual(mime, "image/jpeg")
            self.assertEqual(ext, ".jpg")
            self.assertLess(out_p.stat().st_size, 120_000)

    def test_batch_process_results_converts_jpeg_to_real_png(self):
        jpg = _make_jpeg_bytes((10, 10))
        b64_jpg = base64.b64encode(jpg).decode("ascii")
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "src.png"
            Image.new("RGB", (10, 10), "blue").save(src)
            out_dir = Path(d) / "out"
            cache_dir = Path(d) / "cache"
            shard = json.dumps({
                "key": "k0",
                "response": {
                    "candidates": [{"content": {"parts": [
                        {"inlineData": {"mimeType": "image/jpeg", "data": b64_jpg}},
                    ]}}],
                },
            })
            job = MagicMock()
            job.dest.file_name = None
            job.dest.gcs_uri = "gs://bkt/out/"
            items = [{"key": "k0", "frame_path": str(src), "original_frame_index": 0, "prompt": "p0"}]
            with patch("overripe.core.batch._gcs_list_jsonl", return_value=["gs://bkt/out/p.jsonl"]), \
                 patch("overripe.core.batch._gcs_read_text", return_value=shard):
                res = batch_mod.process_batch_results(
                    MagicMock(), job, items, str(out_dir), str(cache_dir), "gemini-nano-banana-3"
                )
            self.assertEqual(len(res), 1)
            written = Path(res[0]["path"]).read_bytes()
            self.assertTrue(written.startswith(vg.PNG_MAGIC))


class TestFoundryRegistryHardening(unittest.TestCase):
    def test_concurrent_register_and_review_locking(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            imgs = {}
            for i in range(1, 21):
                p = tmp / f"x_{i:02d}.png"
                Image.new("RGB", (8, 8), "green").save(p)
                imgs[i] = p

            with patch.object(registry, "STATE_DIR", tmp), \
                 patch.object(registry, "MANIFEST_DIR", tmp / "manifests"), \
                 patch.object(registry, "REVIEWS_PATH", tmp / "reviews.json"), \
                 patch.object(registry, "EVENTS_PATH", tmp / "events.jsonl"):

                def reg_one(i: int):
                    registry.register_variant(
                        project="18-dawns",
                        asset_id="18D-PROP-RACE",
                        category="prop",
                        name="Race Prop",
                        path=str(imgs[i]),
                        variant=f"v{i:02d}",
                        tags=["wave7b"],
                    )
                    registry.save_review("18D-PROP-RACE", f"18D-PROP-RACE-v{i:02d}", "approved", project="18-dawns")

                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
                    list(ex.map(reg_one, range(1, 21)))

                manifest = registry.load_manifest("18-dawns")
                self.assertEqual(len(manifest["assets"]), 1)
                self.assertEqual(len(manifest["assets"][0]["variants"]), 20)
                reviews = registry.load_reviews()
                self.assertEqual(len(reviews), 20)
                # Lock files created, no stray .tmp files left behind
                self.assertEqual(list((tmp / "manifests").glob("*.tmp")), [])
                self.assertEqual(list(tmp.glob("*.tmp")), [])

    def test_any_variant_approval_and_query_and_forgiving_register(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            img1 = tmp / "v1.png"
            img2 = tmp / "v2.png"
            Image.new("RGB", (8, 8), "red").save(img1)
            Image.new("RGB", (8, 8), "blue").save(img2)

            with patch.object(registry, "STATE_DIR", tmp), \
                 patch.object(registry, "MANIFEST_DIR", tmp / "manifests"), \
                 patch.object(registry, "REVIEWS_PATH", tmp / "reviews.json"), \
                 patch.object(registry, "EVENTS_PATH", tmp / "events.jsonl"):
                # Forgiving CLI register: infers project + category + name from ID, accepts --file & --playtest-url
                registry.main([
                    "register", "--id", "18D-PROP-LAMP", "--file", str(img1),
                    "--variant", "v01", "--tags", "wave7b,courtyard", "--playtest-url", "https://example/play",
                ])
                registry.main([
                    "register", "--id", "18D-PROP-LAMP", "--path", str(img2),
                    "--variant", "v02", "--status", "approved", "--note", "looks crisp",
                ])

                # Approval matches v02 even though v01 is pending!
                self.assertTrue(registry.is_asset_approved("18D-PROP-LAMP"))
                hit = registry.asset_approval_status("18D-PROP-LAMP")
                self.assertIsNotNone(hit)
                self.assertEqual(hit["variant_id"], "18D-PROP-LAMP-v02")

                rows = registry.query_assets(project="18-dawns", wave="wave7b")
                self.assertEqual(len(rows), 1)
                self.assertTrue(rows[0]["approved_any_variant"])
                self.assertEqual(rows[0]["approved_variant_id"], "18D-PROP-LAMP-v02")
                self.assertEqual(rows[0]["playtest_url"], "https://example/play")

                # Bulk mark pending leaves existing approved/winner untouched
                res = registry.bulk_update_reviews(
                    [
                        {"asset_id": "18D-PROP-LAMP", "variant_id": "18D-PROP-LAMP-v01", "project": "18-dawns"},
                        {"asset_id": "18D-PROP-LAMP", "variant_id": "18D-PROP-LAMP-v02", "project": "18-dawns"},
                    ],
                    status="approved",
                    only_if_pending=True,
                )
                self.assertEqual(res["updated"], 1)
                self.assertEqual(res["skipped"], 1)
                self.assertEqual(registry.load_reviews()["18D-PROP-LAMP-v02"]["note"], "looks crisp")

                # Test `query --json` CLI output
                buf = io.StringIO()
                with patch("sys.stdout", buf):
                    registry.main(["query", "--project", "18-dawns", "--asset-id", "18D-PROP-LAMP", "--json"])
                parsed = json.loads(buf.getvalue())
                self.assertEqual(len(parsed), 1)
                self.assertEqual(parsed[0]["asset_id"], "18D-PROP-LAMP")


class TestVeoPricingAndSpendAnchor(unittest.TestCase):
    def test_veo_generate_audio_pricing(self):
        self.assertEqual(VEO_RATE_PER_SEC["veo-3.1-generate-001"], 0.40)
        self.assertEqual(VEO_RATE_PER_SEC_NO_AUDIO["veo-3.1-generate-001"], 0.20)
        self.assertEqual(veo_rate_per_sec("veo-3.1-fast-generate-001", generate_audio=True), 0.15)
        self.assertEqual(veo_rate_per_sec("veo-3.1-fast-generate-001", generate_audio=False), 0.10)

        m = UsageMetrics()
        m.add_video("veo-3.1-generate-001", 5, generate_audio=True)   # $2.00
        m.add_video("veo-3.1-generate-001", 5, generate_audio=False)  # $1.00
        m.add_video("veo-3.1-fast-generate-001", 4, generate_audio=False)  # $0.40
        self.assertAlmostEqual(m.total_cost_usd, 3.40, places=6)

    def test_billing_anchor_math_and_reconcile(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            ledger = tmp / "ledger.jsonl"
            dawns = tmp / "usage.jsonl"
            anchor_p = tmp / "billing_anchor.json"
            ledger.write_text("\n".join([
                # Before anchor timestamp
                json.dumps({"ts": "2026-12-22T20:00:00+00:00", "source": "overripe", "images_by_model": {"nb3": 10}, "est_cost_usd": 100.0, "est_cost_cad": 138.70}),
                # After anchor timestamp (2026-12-22T18:16:00-05:00 == 2026-12-22T23:16:00+00:00)
                json.dumps({"ts": "2026-12-22T23:30:00+00:00", "source": "overripe", "images_by_model": {"nb3": 5}, "est_cost_usd": 10.0, "est_cost_cad": 13.87}),
            ]) + "\n", encoding="utf-8")

            with patch.object(spend, "SPRINT_LEDGER", ledger), \
                 patch.object(spend, "DAWNS_LEDGER", dawns), \
                 patch.object(spend, "BILLING_ANCHOR_PATH", anchor_p):
                spend.save_billing_anchor(
                    credit_cad_total=415.91,
                    actual_billed_cad=153.45,
                    billed_as_of="2026-12-22T18:16:00-05:00",
                    reserve_usd=30.0,
                    reserve_note="ImgCart personal photos",
                    expires_on="2026-12-25",
                )
                rep = spend.compute_spend_report(since_date="2026-12-15", fx=1.387)
                anc = rep["anchor"]
                self.assertIsNotNone(anc)
                self.assertAlmostEqual(anc["post_anchor_cad"], 13.87, places=2)
                self.assertAlmostEqual(anc["anchored_spent_cad"], 153.45 + 13.87, places=2)
                self.assertAlmostEqual(anc["anchored_remaining_cad"], 415.91 - (153.45 + 13.87), places=2)
                self.assertAlmostEqual(anc["reserve_cad"], 30.0 * 1.387, places=2)
                self.assertAlmostEqual(
                    anc["available_after_reserve_cad"],
                    415.91 - (153.45 + 13.87) - (30.0 * 1.387),
                    places=2,
                )


class TestFoundryUIContract(unittest.TestCase):
    def test_ui_contains_autosave_playtest_filters_and_bulk_action(self):
        html = foundry_server.DASHBOARD_HTML
        self.assertIn("data-st=\"unreviewed\"", html)
        self.assertIn("data-st=\"reviewed\"", html)
        self.assertIn("Mark wave reviewed", html)
        self.assertIn("/api/review/bulk", html)
        self.assertIn("playtest_url", html)
        self.assertIn("note-status", html)
        self.assertIn("Saved", html)
        self.assertIn("600", html)


class TestLoganV3VideoModules(unittest.TestCase):
    def test_fade_envelope_and_negative_prompt_and_sanitizer(self):
        lumas = [0.0, 4.0, 10.0, 20.0, 35.0, 50.0, 55.0, 56.0, 55.0, 56.0, 55.0, 56.0, 55.0, 30.0, 12.0, 0.0]
        env = director.compute_fade_envelope(lumas)
        self.assertTrue(len(env["fade_in_frames"]) == 2)
        self.assertTrue(len(env["fade_out_frames"]) == 2)
        self.assertLess(env["fade_alpha"][0], env["fade_alpha"][6])
        self.assertLess(env["fade_alpha"][-1], env["fade_alpha"][6])

        neg_static = director.normalize_negative_prompt("blurry", "LOCKED_STATIC")
        self.assertIn("zooming in", neg_static)
        self.assertIn("fade from black", neg_static)

        neg_dolly = director.normalize_negative_prompt("blurry", "DOLLY_IN")
        self.assertNotIn("zooming in", neg_dolly)

    def test_gridlock_auto_slicer_and_prohibited_detection(self):
        canvas = np.zeros((gridlock.GRID_H, gridlock.GRID_W, 3), dtype=np.uint8)
        for box in gridlock.panel_expected_boxes(gridlock.GRID_W, gridlock.GRID_H):
            x0, y0, x1, y1 = box
            canvas[y0:y1, x0:x1] = (120, 180, 220)

        det = gridlock.detect_grid_panel_boxes(canvas)
        self.assertEqual(det["detection_mode"], "auto_detected")
        self.assertEqual(len(det["boxes"]), 6)

        with tempfile.TemporaryDirectory() as d:
            grid_path = Path(d) / "grid.png"
            cv2.imwrite(str(grid_path), canvas)
            sliced = gridlock.slice_grid_panels(grid_path, Path(d) / "panels", [0, 3, 6, 9, 12, 15])
            self.assertEqual(len(sliced["saved_panels"]), 6)
            for p in sliced["saved_panels"]:
                self.assertTrue(Path(p).read_bytes().startswith(vg.PNG_MAGIC))

        self.assertTrue(gridlock.is_prohibited_content_error(RuntimeError("IMAGE_PROHIBITED_CONTENT")))
        self.assertFalse(gridlock.is_prohibited_content_error(RuntimeError("timeout")))

    def test_veo_dual_kf_no_audio_and_prohibited_fallback_routing(self):
        with tempfile.TemporaryDirectory() as d:
            s_path = Path(d) / "start.png"
            e_path = Path(d) / "end.png"
            out_mp4 = Path(d) / "out.mp4"
            fb_json = Path(d) / "fallback_to_veo.json"
            s_path.write_bytes(_make_jpeg_bytes((12, 12)))  # JPEG magic under .png extension!
            Image.new("RGB", (12, 12), "cyan").save(e_path)

            client = MagicMock()
            client._api_client.vertexai = True
            client._api_client.project = "p"
            client._api_client.location = "us-central1"
            client.models.generate_videos.side_effect = RuntimeError("IMAGE_PROHIBITED_CONTENT blocked")

            routed = []
            res = veo.generate_scene_video(
                [{"path": str(s_path), "original_frame_index": 0}],
                str(out_mp4),
                duration_seconds="4",
                client=client,
                model_id="veo-3.1-generate-001",
                generate_audio=False,
                camera_motion="LOCKED_STATIC",
                last_frame_path=str(e_path),
                seg_id="seg_028_S16",
                fallback_manifest_path=fb_json,
                fallback_handler=lambda entry: routed.append(entry) or "FALLBACK",
            )
            self.assertEqual(res, "FALLBACK")
            self.assertEqual(len(routed), 1)
            self.assertTrue(fb_json.exists())
            kwargs = client.models.generate_videos.call_args.kwargs
            # Magic-byte MIME detection picks image/jpeg for start frame
            self.assertEqual(kwargs["image"].mime_type, "image/jpeg")
            self.assertEqual(kwargs["config"].generate_audio, False)
            self.assertIsNotNone(kwargs["config"].last_frame)
            self.assertIn("zooming in", kwargs["config"].negative_prompt)


if __name__ == "__main__":
    unittest.main()
