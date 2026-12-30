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
