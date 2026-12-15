import unittest
from unittest.mock import patch

from overripe.video import ffmpeg
from overripe.workflows import trailer


class TestResolveSessionId(unittest.TestCase):
    def test_single_input_keeps_session_id_as_is(self):
        self.assertEqual(trailer.resolve_session_id("mysession", ["a/film.mp4"], 0), "mysession")

    def test_multiple_inputs_scope_per_input_slug(self):
        inputs = ["a/first.mp4", "b/second.mp4"]
        self.assertEqual(trailer.resolve_session_id("mysession", inputs, 0), "mysession_first")
        self.assertEqual(trailer.resolve_session_id("mysession", inputs, 1), "mysession_second")

    def test_duplicate_slugs_are_disambiguated_by_index(self):
        inputs = ["x/film.mp4", "y/film.mp4"]
        first = trailer.resolve_session_id("mysession", inputs, 0)
        second = trailer.resolve_session_id("mysession", inputs, 1)
        self.assertNotEqual(first, second)
        self.assertEqual(first, "mysession_film_0")
        self.assertEqual(second, "mysession_film_1")

    def test_no_session_id_generates_slug_suffixed_name(self):
        with patch("overripe.workflows.trailer.uuid.uuid4") as mock_uuid:
            mock_uuid.return_value.hex = "abcd1234efgh5678"
            result = trailer.resolve_session_id(None, ["a/film.mp4"], 0)
        self.assertEqual(result, "abcd1234_film")


class TestFfmpegAudioHelpers(unittest.TestCase):
    def test_should_mux_audio_matrix(self):
        self.assertTrue(ffmpeg.should_mux_audio("mp4", True))
        self.assertFalse(ffmpeg.should_mux_audio("mp4", False))
        self.assertFalse(ffmpeg.should_mux_audio("gif", True))
        self.assertFalse(ffmpeg.should_mux_audio("GIF", True))
        self.assertFalse(ffmpeg.should_mux_audio("gif", False))

    def test_has_audio_stream_true_and_false(self):
        with patch("overripe.video.ffmpeg.run_json", return_value={"streams": [{"codec_type": "video"}, {"codec_type": "audio"}]}):
            self.assertTrue(ffmpeg.has_audio_stream("movie.mp4"))
        with patch("overripe.video.ffmpeg.run_json", return_value={"streams": [{"codec_type": "video"}]}):
            self.assertFalse(ffmpeg.has_audio_stream("silent.mp4"))

    def test_has_audio_stream_probe_failure_is_false(self):
        with patch("overripe.video.ffmpeg.run_json", side_effect=FileNotFoundError("no ffprobe")):
            self.assertFalse(ffmpeg.has_audio_stream("movie.mp4"))

    def test_build_mux_command_encodes_aac(self):
        cmd = ffmpeg.build_mux_command("in.mp4", "src.mp4", "out_with_audio.mp4")
        self.assertIn("-c:a", cmd)
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "aac")
        self.assertIn("1:a:0?", cmd)


class TestTrailerAudioMux(unittest.TestCase):
    def test_gif_output_skips_audio_mux_without_calling_ffmpeg(self):
        with patch("overripe.workflows.trailer.has_audio_stream", return_value=True) as mock_probe, \
                patch("overripe.workflows.trailer.subprocess.run") as mock_run:
            result = trailer.add_source_audio("trailer.gif", "src.mp4", "gif")
        self.assertIsNone(result)
        mock_run.assert_not_called()
        mock_probe.assert_not_called()

    def test_silent_source_skips_audio_mux_without_calling_ffmpeg(self):
        with patch("overripe.workflows.trailer.has_audio_stream", return_value=False), \
                patch("overripe.workflows.trailer.subprocess.run") as mock_run:
            result = trailer.add_source_audio("trailer.mp4", "silent.mp4", "mp4")
        self.assertIsNone(result)
        mock_run.assert_not_called()

    def test_mp4_with_audio_muxes_aac(self):
        with patch("overripe.workflows.trailer.has_audio_stream", return_value=True), \
                patch("overripe.workflows.trailer.subprocess.run") as mock_run:
            result = trailer.add_source_audio("trailer.mp4", "src.mp4", "mp4")
        self.assertEqual(result, "trailer_with_audio.mp4")
        mock_run.assert_called_once()
        cmd = mock_run.call_args[0][0]
        self.assertIn("-c:a", cmd)
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "aac")

    def test_sync_command_without_audio_has_no_aac_mux(self):
        cmd = trailer.build_sync_command("seg.mp4", "src.mp4", "sync.mp4", 1.0, 2.0, 4.0, include_audio=False)
        self.assertNotIn("-c:a", cmd)
        self.assertNotIn("1:a:0?", cmd)
        self.assertNotIn("aac", cmd)

    def test_sync_command_with_audio_muxes_aac(self):
        cmd = trailer.build_sync_command("seg.mp4", "src.mp4", "sync.mp4", 1.0, 2.0, 4.0, include_audio=True)
        self.assertIn("1:a:0?", cmd)
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "aac")

    def test_gif_concat_reencodes_instead_of_stream_copy(self):
        gif_cmd = trailer.build_concat_command("list.txt", "trailer_veo.gif", "gif")
        self.assertNotIn("-c", gif_cmd)
        self.assertNotIn("copy", gif_cmd)
        mp4_cmd = trailer.build_concat_command("list.txt", "trailer_veo.mp4", "mp4")
        self.assertIn("-c", mp4_cmd)
        self.assertEqual(mp4_cmd[mp4_cmd.index("-c") + 1], "copy")


if __name__ == "__main__":
    unittest.main()
