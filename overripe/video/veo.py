import os
import time
import logging
from pathlib import Path
from google import genai
from google.genai import types, errors
from google.api_core import exceptions
from typing import Any, Callable, Dict, List, Optional

from overripe.core.models import FrameInfo, UsageMetrics, QuotaExceededError
from overripe.core.client import client_for_model, get_genai_client, is_vertex_client
from overripe.core.vertex_guard import (
    atomic_write_bytes,
    check_disk_space,
    detect_image_mime,
    is_retryable_status_error,
)
from overripe.video.director import normalize_negative_prompt
from overripe.video.gridlock import append_fallback_entry, is_prohibited_content_error

from overripe.core import styles

DEFAULT_VIDEO_PROMPT = styles.PRESETS[styles.DEFAULT].video


def _load_image_part(path: str | Path) -> types.Image:
    p = Path(path)
    raw = p.read_bytes()
    mime = detect_image_mime(raw, default="image/png")
    return types.Image(image_bytes=raw, mime_type=mime)


def generate_scene_video(
    stylized_frames: List[FrameInfo],
    output_path: str,
    duration_seconds: str = "4",
    scene_description: str = "",
    metrics: UsageMetrics = None,
    client: Optional[genai.Client] = None,
    video_prompt: str = DEFAULT_VIDEO_PROMPT,
    model_id: str = "veo-3.1-fast-generate-preview",
    person_generation: str = "allow_adult",
    *,
    generate_audio: bool = False,
    negative_prompt: Optional[str] = None,
    camera_motion: Optional[str] = None,
    last_frame_path: Optional[str] = None,
    seg_id: Optional[str] = None,
    fallback_manifest_path: Optional[str | Path] = None,
    fallback_handler: Optional[Callable[[Dict[str, Any]], Any]] = None,
):
    """
    Uses Veo to generate a video for a specific scene.
    Supports Zero-Drift dual-keyframe conditioning (`last_frame`), `generate_audio=False`
    (video-only pricing), anti-zoom `negative_prompt` enforcement, disk-space pre-flight,
    atomic MP4 writes, and `IMAGE_PROHIBITED_CONTENT` fallback routing.
    """
    if client is None:
        client = get_genai_client()
    client = client_for_model(client, model_id)
    
    logging.info(f"Generating Veo video ({model_id}) for scene ({len(stylized_frames)} frames) -> {output_path} (Duration: {duration_seconds}s, audio={generate_audio})")
    
    if not stylized_frames:
        logging.warning("No frames provided for Veo generation.")
        return

    out_dir = os.path.dirname(output_path) or "."
    check_disk_space(out_dir)

    # Prepare first image as the primary visual reference (magic-byte MIME detection)
    first_image = _load_image_part(stylized_frames[0]["path"])

    # Build smart video prompt with MAXIMUM CONTEXT
    if len(stylized_frames) > 1 or last_frame_path:
        flow_desc = f" This scene progresses through {max(2, len(stylized_frames))} key moments, starting from the visual state of the provided image and ending exactly as described in the scene context."
    else:
        flow_desc = ""

    context_prefix = f"Video of: {scene_description}.{flow_desc} " if scene_description else ""
    full_video_prompt = f"{context_prefix}{video_prompt}"

    veo_seconds = int(float(duration_seconds))

    kwargs = {
        "model": model_id,
        "prompt": full_video_prompt,
        "image": first_image
    }

    config_kwargs: Dict[str, Any] = {
        "duration_seconds": veo_seconds,
        "generate_audio": bool(generate_audio),
    }
    if person_generation:
        config_kwargs["person_generation"] = person_generation
    if negative_prompt or camera_motion:
        config_kwargs["negative_prompt"] = normalize_negative_prompt(
            negative_prompt or "",
            camera_motion or "LOCKED_STATIC",
        )
    
    if last_frame_path:
        config_kwargs["last_frame"] = _load_image_part(last_frame_path)
    elif len(stylized_frames) >= 2:
        # Use interpolation between first and last frame of the scene
        config_kwargs["last_frame"] = _load_image_part(stylized_frames[-1]["path"])

    kwargs["config"] = types.GenerateVideosConfig(**config_kwargs)

    def _route_fallback(reason: str) -> Any:
        entry = {
            "seg_id": seg_id or Path(output_path).stem,
            "reason": reason,
            "model_id": model_id,
            "output_path": output_path,
            "start_frame_path": stylized_frames[0]["path"],
            "last_frame_path": last_frame_path or (stylized_frames[-1]["path"] if len(stylized_frames) >= 2 else None),
            "duration_seconds": veo_seconds,
        }
        if fallback_manifest_path:
            append_fallback_entry(fallback_manifest_path, entry)
        if fallback_handler is not None:
            return fallback_handler(entry)
        return None

    max_retries = 5
    operation = None
    for attempt in range(max_retries):
        try:
            operation = client.models.generate_videos(**kwargs)
            break
        except (exceptions.ResourceExhausted, errors.APIError) as e:
            if is_prohibited_content_error(e):
                logging.warning(f"Veo safety/prohibited-content block for {output_path}: {e}")
                return _route_fallback(str(e))
            if isinstance(e, errors.APIError) and e.code != 429 and getattr(e, "status", None) != "RESOURCE_EXHAUSTED" and not is_retryable_status_error(e):
                raise e
            error_msg = str(e).lower()
            if "quota" in error_msg or "per day" in error_msg:
                logging.error(f"Daily quota hit for Veo: {e}. Exiting so you can resume later.")
                qe = QuotaExceededError("Veo daily quota exceeded.")
                if metrics is not None:
                    qe.metrics_snapshot = metrics
                raise qe
            
            wait_time = 60
            logging.warning(f"Veo rate limit hit (RPM). Waiting {wait_time}s... Error: {e}")
            time.sleep(wait_time)
        except Exception as e:
            if is_prohibited_content_error(e):
                logging.warning(f"Veo safety/prohibited-content block for {output_path}: {e}")
                return _route_fallback(str(e))
            logging.warning(f"Veo generation error on attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (2 ** attempt))
            else:
                logging.error(f"Failed to initiate Veo generation after {max_retries} attempts.")
                return None

    if not operation:
        return None

    # Poll the operation status
    start_time = time.time()
    while not operation.done:
        elapsed = time.time() - start_time
        logging.info(f"Waiting for Veo 3.1 video generation ({output_path})... Elapsed: {elapsed:.1f}s")
        time.sleep(15)
        try:
            operation = client.operations.get(operation)
        except Exception as e:
            logging.warning(f"Error polling Veo operation: {e}. Retrying...")

    # Download the video
    if operation.response and operation.response.generated_videos:
        video = operation.response.generated_videos[0]
        
        if out_dir and not os.path.exists(out_dir):
            os.makedirs(out_dir)
            
        try:
            if getattr(video.video, "video_bytes", None):
                atomic_write_bytes(output_path, video.video.video_bytes)
            else:
                if not is_vertex_client(client):
                    client.files.download(file=video.video)
                tmp_path = f"{output_path}.tmp"
                video.video.save(tmp_path)
                os.replace(tmp_path, output_path)
            if metrics:
                metrics.add_video(model_id, veo_seconds, generate_audio=generate_audio)
            logging.info(f"Veo 3.1 generated video saved to {output_path}")
        except Exception as e:
            logging.warning(f"Could not save video directly: {e}")
    else:
        err = operation.error if operation.error else "Unknown"
        logging.error(f"No video was generated by Veo. Error: {err}")
        if is_prohibited_content_error(err):
            return _route_fallback(str(err))
        
    return output_path
