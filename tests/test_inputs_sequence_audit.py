import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from overripe.core.inputs import (
    collect_indexed_images,
    get_photos_from_directory,
    list_photo_paths,
    parse_range_indices,
    parse_ranges,
)
from overripe.workflows import audit
from overripe.workflows.sequence import (
    _apply_sequence_preset,
    _build_mux_command,
    _crop_black_borders,
    build_parser,
)


def _preset(source_fit_mode, generated_fit_mode, preset="clean_still_trailer"):
    return _apply_sequence_preset(
        preset,
        source_ranges="",
        title_source_ranges="",
        tail_source_range="",
        source_black_mean_threshold=None,
        source_black_max_threshold=45,
        crop_source_bars=False,
        source_fit_mode=source_fit_mode,
        generated_fit_mode=generated_fit_mode,
        overlay_letterbox_pixels=None,
    )


class TestInputs(unittest.TestCase):
    def test_mixed_case_photo_extensions(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("01.Jpg", "02.Heic", "03.PNG", "04.JPEG", "05.heif", "06.Tiff", "notes.txt"):
                Path(tmp, name).touch()
            found = [os.path.basename(p) for p in list_photo_paths(tmp)]
            self.assertEqual(found, ["01.Jpg", "02.Heic", "03.PNG", "04.JPEG", "05.heif", "06.Tiff"])

            scenes, fps = get_photos_from_directory(tmp)
            self.assertEqual(fps, 1.0)
            self.assertEqual(len(scenes), 6)
            self.assertEqual(
                [os.path.basename(s["frames"][0]["path"]) for s in scenes],
                found,
            )

    def test_list_photo_paths_missing_directory(self):
        self.assertEqual(list_photo_paths("/nonexistent-overripe-dir"), [])

    def test_collect_indexed_images_mixed_case(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("stylized_000002.PNG", "frame_000001.Jpg", "frame_000010.webp", "no_index.png", "frame_000003.txt"):
                Path(tmp, name).touch()
            indexed = collect_indexed_images(tmp)
            self.assertEqual(sorted(indexed), [1, 2, 10])
            self.assertEqual(indexed[2].name, "stylized_000002.PNG")
            self.assertEqual(collect_indexed_images(Path(tmp, "missing")), {})

    def test_parse_ranges_and_indices(self):
        self.assertEqual(parse_ranges(""), [])
        self.assertEqual(parse_ranges("0-2,5, 7-7"), [(0, 2), (5, 5), (7, 7)])
        self.assertEqual(parse_range_indices("0-2,5"), {0, 1, 2, 5})
        self.assertEqual(parse_range_indices(""), set())
        with self.assertRaises(ValueError):
            parse_ranges("5-2")


class TestSequencePresetAndParser(unittest.TestCase):
    def test_clean_preset_defaults_fit_modes_to_cover(self):
        values = _preset(None, None)
        self.assertEqual(values["source_fit_mode"], "cover")
        self.assertEqual(values["generated_fit_mode"], "cover")

    def test_clean_preset_preserves_explicit_contain(self):
        values = _preset("contain", "contain")
        self.assertEqual(values["source_fit_mode"], "contain")
        self.assertEqual(values["generated_fit_mode"], "contain")

    def test_clean_preset_fit_modes_are_independent(self):
        values = _preset("contain", None)
        self.assertEqual(values["source_fit_mode"], "contain")
        self.assertEqual(values["generated_fit_mode"], "cover")

    def test_manual_preset_defaults_fit_modes_to_contain(self):
        values = _preset(None, None, preset="manual")
        self.assertEqual(values["source_fit_mode"], "contain")
        self.assertEqual(values["generated_fit_mode"], "contain")

    def test_parser_fit_mode_defaults_are_none_and_offset_zero(self):
        args = build_parser().parse_args([
            "--preset", "clean_still_trailer",
            "--image_dir", "imgs", "--audio_source", "a.wav",
            "--output", "out.mp4", "--input_fps", "12",
            "--source_fit_mode", "contain",
        ])
        self.assertEqual(args.source_fit_mode, "contain")
        self.assertIsNone(args.generated_fit_mode)
        self.assertEqual(args.source_index_offset, 0)

        args = build_parser().parse_args([
            "--image_dir", "imgs", "--audio_source", "a.wav",
            "--output", "out.mp4", "--input_fps", "12",
        ])
        self.assertIsNone(args.source_fit_mode)
        self.assertIsNone(args.generated_fit_mode)


class TestCropBlackBorders(unittest.TestCase):
    def test_crops_black_bars(self):
        frame = Image.new("RGB", (100, 80), "black")
        for y in range(10, 70):
            for x in range(20, 80):
                frame.putpixel((x, y), (255, 255, 255))
        cropped = _crop_black_borders(frame)
        self.assertEqual(cropped.size, (60, 60))
        self.assertEqual(cropped.getpixel((0, 0)), (255, 255, 255))

    def test_crops_dark_gray_bars(self):
        frame = Image.new("RGB", (100, 80), (10, 10, 10))
        for y in range(10, 70):
            for x in range(20, 80):
                frame.putpixel((x, y), (255, 255, 255))
        cropped = _crop_black_borders(frame)
        self.assertEqual(cropped.size, (60, 60))

    def test_no_bars_unchanged(self):
        frame = Image.new("RGB", (64, 36), (200, 100, 50))
        self.assertEqual(_crop_black_borders(frame).size, (64, 36))

    def test_small_bars_below_min_crop_unchanged(self):
        frame = Image.new("RGB", (100, 80), (255, 255, 255))
        for y in range(0, 4):
            for x in range(100):
                frame.putpixel((x, y), (0, 0, 0))
        self.assertEqual(_crop_black_borders(frame).size, (100, 80))


class TestMuxCommand(unittest.TestCase):
    def test_copies_video_when_not_looping(self):
        cmd = _build_mux_command("v.mp4", "a.wav", "out.mp4", audio_start=1.0, total_duration=5.0, video_duration=10.0)
        self.assertIn("copy", cmd)
        self.assertNotIn("libx264", cmd)
        self.assertNotIn("-stream_loop", cmd)

    def test_reencodes_video_when_looping(self):
        cmd = _build_mux_command("v.mp4", "a.wav", "out.mp4", audio_start=0.0, total_duration=20.0, video_duration=10.0)
        self.assertIn("-stream_loop", cmd)
        self.assertIn("libx264", cmd)
        self.assertNotIn("copy", cmd)


class TestAuditEmptyDirectories(unittest.TestCase):
    def test_empty_directories_return_clean_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            stylized = Path(tmp) / "stylized"
            out = Path(tmp) / "out"
            source.mkdir()
            stylized.mkdir()
            result = audit.main([
                "--source_dir", str(source),
                "--stylized_dir", str(stylized),
                "--output_dir", str(out),
            ])
            self.assertEqual(result, 0)
            report = json.loads((out / "frame_audit.json").read_text())
            self.assertEqual(report["expected_frames"], 0)
            self.assertEqual(report["source"]["count"], 0)
            self.assertEqual(report["stylized"]["count"], 0)
            self.assertEqual(report["missing_stylized_ranges"], [])

    def test_one_empty_directory_still_audits_the_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            stylized = Path(tmp) / "stylized"
            out = Path(tmp) / "out"
            source.mkdir()
            stylized.mkdir()
            Image.new("RGB", (8, 8), "black").save(stylized / "stylized_000000.PNG")
            result = audit.main([
                "--source_dir", str(source),
                "--stylized_dir", str(stylized),
                "--output_dir", str(out),
            ])
            self.assertEqual(result, 0)
            report = json.loads((out / "frame_audit.json").read_text())
            self.assertEqual(report["expected_frames"], 1)
            self.assertEqual(report["stylized"]["count"], 1)
            self.assertEqual(report["missing_stylized_ranges"], [])


class TestOptionalExtraIsolation(unittest.TestCase):
    def test_non_trailer_workflows_import_without_cv2_or_scenedetect(self):
        code = (
            "import sys; sys.modules['cv2'] = None; sys.modules['scenedetect'] = None; "
            "from overripe.cli import WORKFLOWS; "
            "import importlib; "
            "[importlib.import_module(m) for n, m in sorted(WORKFLOWS.items()) if n != 'trailer']; "
            "import overripe.video.ffmpeg"
        )
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
