import os
import re
import time
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel

from overripe.core.client import client_for_model
from overripe.core.models import UsageMetrics
from overripe.core.vertex_guard import call_with_vertex_retry

DEFAULT_MOTION_DIRECTOR_MODEL = "gemini-4-neon"
DEFAULT_MOTION_DIRECTOR_FPS = 8.0

ALLOWED_CAMERA_MOTIONS = (
    "LOCKED_STATIC",
    "SLOW_TRACK",
    "HANDHELD",
    "DOLLY_IN",
    "DOLLY_OUT",
    "PAN",
)

REQUIRED_NEG_BASE = (
    "fade from black",
    "fade to black",
    "darkening frame",
    "extra text",
    "letterboxing",
)
REQUIRED_NEG_NO_DOLLY = (
    "zooming in",
    "dolly in",
    "pan in",
    "Ken Burns effect",
)


class MotionDirectorOutput(BaseModel):
    camera_motion: Literal["LOCKED_STATIC", "SLOW_TRACK", "HANDHELD", "DOLLY_IN", "DOLLY_OUT", "PAN"]
    camera_instruction: str
    subject_choreography: str
    negative_prompt: str
    is_closeup_actor_portrait: bool
    recommended_route: Literal["GRIDLOCK_ACTION", "VEO_PORTRAIT"]


MOTION_DIRECTOR_SYSTEM_PROMPT = (
    "You are an expert cinematography and animation Motion Director analyzing live-action reference clips for 2D anime video generation. "
    "Watch the clip carefully at 8fps and analyze ONLY the true physical camera behavior and subject spatial trajectory from 0.0s to end. "
    "IGNORE black fade-in / fade-out transitions at clip edges: do NOT describe fading in from black, fading out to black, or darkening the frame. "
    "Classify camera_motion strictly as one of: LOCKED_STATIC, SLOW_TRACK, HANDHELD, DOLLY_IN, DOLLY_OUT, PAN. "
    "When camera_motion != DOLLY_IN, explicitly forbid zoom-in, dolly-in, and pan-in drift in camera_instruction and negative_prompt. "
    "Use strictly generic non-IP descriptions for subjects (never character, actor, franchise, or studio names)."
)

def create_lowres_proxy(video_path: str, output_path: str):
    """
    Creates a small, low-bitrate version of the video for AI analysis.
    """
    if os.path.exists(output_path):
        return output_path
        
    logging.info(f"Creating low-res proxy for analysis: {output_path}")
    try:
        # Scale to 480p, no audio, high compression
        subprocess.run([
            "ffmpeg", "-y", "-i", video_path,
            "-vf", "scale=-2:480",
            "-c:v", "libx264", "-crf", "30", "-preset", "veryfast",
            "-an", 
            output_path
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return output_path
    except Exception as e:
        logging.warning(f"FFmpeg proxy creation failed: {e}. Using original file.")
        return video_path

def get_video_script(
    client: genai.Client,
    video_path: str,
    session_dir: str,
    metrics: UsageMetrics = None,
    *,
    director_model: str = "gemini-3.1-pro",
    video_fps: Optional[float] = None,
) -> list:
    """
    Uploads the video to Gemini and generates a content-aware edit script.
    """
    proxy_path = os.path.join(session_dir, "analysis_proxy.mp4")
    proxy_path = create_lowres_proxy(video_path, proxy_path)

    # 1. Prepare video content for Gemini
    video_content = None
    video_file = None
    if getattr(client._api_client, "vertexai", False):
        logging.info(f"Loading {proxy_path} as inline video for Vertex AI analysis...")
        with open(proxy_path, "rb") as f:
            video_bytes = f.read()
        if video_fps is not None:
            video_content = types.Part(
                inline_data=types.Blob(data=video_bytes, mime_type="video/mp4"),
                video_metadata=types.VideoMetadata(fps=float(video_fps)),
            )
        else:
            video_content = types.Part.from_bytes(data=video_bytes, mime_type="video/mp4")
    else:
        # Upload to File API (Gemini Developer API / AI Studio)
        logging.info(f"Uploading {proxy_path} to Gemini for analysis...")
        video_file = client.files.upload(file=proxy_path)
        
        # Poll for completion
        while video_file.state.name == "PROCESSING":
            logging.info("Gemini is analyzing the video file...")
            time.sleep(5)
            video_file = client.files.get(name=video_file.name)
            
        if video_file.state.name == "FAILED":
            logging.error("Gemini video processing failed.")
            return []
        video_content = video_file

    # 2. Ask the Director
    prompt = (
        "You are an expert film editor and animation director. "
        "Watch this video and generate a structured 'Director's Script' for a trailer. "
        "Identify the most visually iconic and narratively important segments. "
        "Return a JSON list of objects, each containing: "
        " - start_time: float (seconds) "
        " - end_time: float (seconds) "
        " - type: string (one of 'dialogue', 'action', 'landscape', 'portrait', 'transition') "
        " - description: string (brief 15-word visual description focusing on subjects and lighting) "
        " - importance: integer (1-10, where 10 is critical for the trailer) "
        "\nRules: "
        "1. Capture dialogue segments accurately. "
        "2. Ensure scenes are at least 1.5 seconds long. "
        "3. Focus on clarity and visual beauty. "
        "4. Output ONLY valid JSON."
    )

    logging.info(f"Requesting Edit Script from Gemini Director ({director_model})...")
    try:
        req_client = client_for_model(client, director_model)
        cfg_kwargs: Dict[str, Any] = {"response_mime_type": "application/json"}
        if director_model != "gemini-4-neon":
            cfg_kwargs["temperature"] = 0.2 # Lower temperature for structural accuracy
        response = req_client.models.generate_content(
            model=director_model,
            contents=[video_content, prompt],
            config=types.GenerateContentConfig(**cfg_kwargs),
        )

        if metrics:
            metrics.add_usage(response, director_model)

        script = json.loads(response.text)
        logging.info(f"Director identified {len(script)} key segments.")
        return script

    except Exception as e:
        logging.error(f"Failed to generate Director Script: {e}")
        if 'response' in locals():
            logging.debug(f"Raw Response: {response.text}")
        return []
    finally:
        if video_file is not None:
            try:
                client.files.delete(name=video_file.name)
            except Exception as e:
                logging.debug(f"Could not delete uploaded file {video_file.name}: {e}")


def compute_fade_envelope(lumas: Sequence[float]) -> Dict[str, Any]:
    """Detect contiguous black-edge fade-in / fade-out transitions from per-frame mean luminance.

    Returns dict with `mean_luma_per_frame`, `min_luma`, `max_luma`, `plateau_luma`,
    `fade_in_frames`, `fade_out_frames`, and per-frame `fade_alpha` in [0.0, 1.0].
    """
    n = len(lumas)
    arr = np.asarray(lumas, dtype=np.float32)
    if n == 0:
        return {
            "mean_luma_per_frame": [],
            "min_luma": 0.0,
            "max_luma": 0.0,
            "plateau_luma": 0.0,
            "fade_in_frames": [],
            "fade_out_frames": [],
            "fade_alpha": [],
        }

    if n >= 12:
        pad = max(2, n // 6)
        interior = arr[pad : n - pad]
        plateau = float(np.percentile(interior, 75)) if len(interior) else float(np.percentile(arr, 75))
    else:
        plateau = float(np.percentile(arr, 75))

    alpha = np.ones(n, dtype=np.float32)
    fade_in_frames: List[int] = []
    fade_out_frames: List[int] = []

    if plateau > 8.0:
        dark_edge_rel = 0.35
        dark_edge_abs = 28.0
        full_thresh = 0.92

        if arr[0] < plateau * dark_edge_rel and arr[0] < dark_edge_abs:
            max_in = min(n - 1, max(12, int(n * 0.6)))
            end_in = next((i for i in range(max_in) if arr[i] >= plateau * full_thresh), None)
            if end_in is not None and end_in >= 2 and (arr[end_in] - arr[0]) > 8.0:
                fade_in_frames = [0, end_in - 1]
                for i in range(end_in):
                    alpha[i] = float(np.clip(arr[i] / plateau, 0.0, 1.0))

        if arr[n - 1] < plateau * dark_edge_rel and arr[n - 1] < dark_edge_abs:
            max_out = min(n - 1, max(12, int(n * 0.6)))
            start_out = next(
                (i for i in range(n - 1, n - 1 - max_out, -1) if arr[i] >= plateau * full_thresh),
                None,
            )
            if start_out is not None and (n - 1 - start_out) >= 2 and (arr[start_out] - arr[n - 1]) > 8.0:
                fade_out_frames = [start_out + 1, n - 1]
                for i in range(start_out + 1, n):
                    alpha[i] = float(np.clip(arr[i] / plateau, 0.0, 1.0))

    if fade_in_frames and fade_out_frames and fade_in_frames[1] >= fade_out_frames[0]:
        mid = n // 2
        fade_in_frames = [0, mid - 1]
        fade_out_frames = [mid, n - 1]

    return {
        "mean_luma_per_frame": [round(float(x), 3) for x in arr],
        "min_luma": round(float(arr.min()), 3),
        "max_luma": round(float(arr.max()), 3),
        "plateau_luma": round(float(plateau), 3),
        "fade_in_frames": fade_in_frames,
        "fade_out_frames": fade_out_frames,
        "fade_alpha": [round(float(x), 4) for x in alpha],
    }


def sanitize_ip_text(
    text: str,
    patterns: Sequence[Tuple[re.Pattern[str], str]] = (),
) -> Tuple[str, List[str]]:
    """Apply regex replacements to strip IP/actor terms, returning `(sanitized_text, hit_patterns)`."""
    hits: List[str] = []
    out = text
    for pat, repl in patterns:
        if pat.search(out):
            hits.append(pat.pattern)
            out = pat.sub(repl, out)
    return out, hits


def normalize_negative_prompt(neg: str, camera_motion: str) -> str:
    """Enforce baseline anti-fade and (when not DOLLY_IN) anti-zoom negative prompt terms."""
    parts = [p.strip() for p in (neg or "").split(",") if p.strip()]
    seen_lower = {p.lower() for p in parts}
    required = list(REQUIRED_NEG_BASE)
    if (camera_motion or "").strip().upper() != "DOLLY_IN":
        required.extend(REQUIRED_NEG_NO_DOLLY)
    for req in required:
        if req.lower() not in seen_lower:
            parts.append(req)
            seen_lower.add(req.lower())
    return ", ".join(parts)


def direct_clip_motion(
    client: genai.Client,
    clip_path: str | Path,
    *,
    seg_id: str = "",
    frame_count: int = 0,
    duration_sec: float = 0.0,
    model_id: str = DEFAULT_MOTION_DIRECTOR_MODEL,
    fps: float = DEFAULT_MOTION_DIRECTOR_FPS,
    ip_patterns: Sequence[Tuple[re.Pattern[str], str]] = (),
    metrics: Optional[UsageMetrics] = None,
    max_retries: int = 4,
) -> Dict[str, Any]:
    """Analyze a cropped reference shot clip at `fps` (default 8.0) using `gemini-4-neon`."""
    req_client = client_for_model(client, model_id)
    video_bytes = Path(clip_path).read_bytes()
    user_prompt = (
        f"Analyze clip {seg_id or Path(clip_path).stem} "
        f"({frame_count} frames, {duration_sec:.3f}s). "
        "Ignore any black fade-in or fade-out at clip edges. Return exact camera_motion, "
        "camera_instruction, beat-by-beat generic non-IP subject_choreography (0.0s -> end), "
        "negative_prompt, is_closeup_actor_portrait, and recommended_route."
    )

    def _invoke(c):
        return c.models.generate_content(
            model=model_id,
            contents=[
                types.Part(
                    inline_data=types.Blob(data=video_bytes, mime_type="video/mp4"),
                    video_metadata=types.VideoMetadata(fps=float(fps)),
                ),
                user_prompt,
            ],
            config=types.GenerateContentConfig(
                system_instruction=MOTION_DIRECTOR_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=MotionDirectorOutput,
            ),
        )

    response, _, _ = call_with_vertex_retry(_invoke, req_client, max_retries=max_retries)
    if metrics:
        metrics.add_usage(response, model_id)
    parsed = json.loads(response.text)
    cam = str(parsed["camera_motion"]).strip().upper()
    if cam not in ALLOWED_CAMERA_MOTIONS:
        raise ValueError(f"Invalid camera_motion returned: {cam!r}")

    cam_inst, hits1 = sanitize_ip_text(str(parsed["camera_instruction"]).strip(), ip_patterns)
    subj, hits2 = sanitize_ip_text(str(parsed["subject_choreography"]).strip(), ip_patterns)
    neg = normalize_negative_prompt(str(parsed["negative_prompt"]), cam)
    rec_route = str(parsed.get("recommended_route") or "").strip().upper()
    is_closeup = bool(parsed.get("is_closeup_actor_portrait", False))
    if rec_route not in ("GRIDLOCK_ACTION", "VEO_PORTRAIT"):
        rec_route = "VEO_PORTRAIT" if is_closeup else "GRIDLOCK_ACTION"

    return {
        "seg_id": seg_id or Path(clip_path).stem,
        "model": model_id,
        "fps": float(fps),
        "frames": frame_count,
        "duration_sec": duration_sec,
        "camera_motion": cam,
        "camera_instruction": cam_inst,
        "subject_choreography": subj,
        "negative_prompt": neg,
        "is_closeup_actor_portrait": is_closeup,
        "recommended_route": rec_route,
        "ip_sanitized_hits": sorted(set(hits1 + hits2)),
    }
