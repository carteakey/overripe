"""Shared ffprobe helpers. Stdlib only: no OpenCV or scene-detect dependency."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import List, Union


def run_json(cmd: List[str]) -> dict:
    result = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(result.stdout)


_run_json = run_json


def media_duration(path: Union[str, Path]) -> float:
    data = run_json([
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ])
    return float(data["format"]["duration"])


def has_audio_stream(path: Union[str, Path]) -> bool:
    """True when ffprobe finds an audio stream; False when there is none or probing fails."""
    try:
        data = run_json([
            "ffprobe", "-v", "error",
            "-show_entries", "stream=codec_type",
            "-of", "json",
            str(path),
        ])
    except (subprocess.CalledProcessError, FileNotFoundError, ValueError, KeyError):
        return False
    return any(stream.get("codec_type") == "audio" for stream in data.get("streams", []))


def should_mux_audio(output_format: str, has_audio: bool) -> bool:
    """Mux source audio only into audio-capable outputs that actually have audio.

    GIF has no audio track, so AAC must never be muxed into a .gif output.
    """
    if not has_audio:
        return False
    return (output_format or "mp4").lower() != "gif"


def build_mux_command(video_path: Union[str, Path], source_path: Union[str, Path], output_path: Union[str, Path]) -> List[str]:
    """ffmpeg command copying the video and re-encoding the source audio as AAC."""
    return [
        "ffmpeg", "-y",
        "-i", str(video_path),
        "-i", str(source_path),
        "-c:v", "copy",
        "-c:a", "aac",
        "-map", "0:v:0",
        "-map", "1:a:0?",
        "-shortest",
        str(output_path),
    ]
