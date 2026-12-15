import os
import time
import logging
from google import genai
from google.genai import types, errors
from google.api_core import exceptions
from typing import List, Optional

from overripe.core.models import FrameInfo, UsageMetrics, QuotaExceededError
from overripe.core.client import get_genai_client, is_vertex_client

from overripe.core import styles

DEFAULT_VIDEO_PROMPT = styles.PRESETS[styles.DEFAULT].video

DEFAULT_VEO_MODEL = "veo-3.1-fast-generate-preview"
DEFAULT_PERSON_GENERATION = "allow_adult"
DEFAULT_MAX_WAIT_SECONDS = 1800.0
DEFAULT_POLL_INTERVAL_SECONDS = 15.0


def _animator_config(config) -> dict:
    """The models.animator mapping from a full config dict (or a bare animator dict)."""
    if not isinstance(config, dict) or not config:
        return {}
    models = config.get("models")
    if isinstance(models, dict) and isinstance(models.get("animator"), dict):
        return models["animator"]
    if any(key in config for key in ("name", "model", "person_generation", "max_wait_seconds")):
        return config
    return {}


def resolve_animator_settings(model_id=None, person_generation=None, config=None, max_wait_seconds=None) -> dict:
    """Resolve Veo settings: explicit argument > config.models.animator > defaults.

    `person_generation=""` (explicit) is preserved and means "omit it from the
    Veo request config"; `None` means "not specified, resolve it".
    """
    animator = _animator_config(config)
    resolved_model = model_id or animator.get("name") or animator.get("model") or DEFAULT_VEO_MODEL
    if person_generation is None:
        resolved_person = animator["person_generation"] if "person_generation" in animator else DEFAULT_PERSON_GENERATION
    else:
        resolved_person = person_generation
    if max_wait_seconds is None:
        resolved_max_wait = float(animator.get("max_wait_seconds", DEFAULT_MAX_WAIT_SECONDS))
    else:
        resolved_max_wait = float(max_wait_seconds)
    if resolved_max_wait < 0:
        raise ValueError(f"max_wait_seconds must be >= 0, got {resolved_max_wait}")
    return {
        "model_id": resolved_model,
        "person_generation": resolved_person,
        "max_wait_seconds": resolved_max_wait,
    }


def generate_scene_video(
    stylized_frames: List[FrameInfo],
    output_path: str,
    duration_seconds: str = "4",
    scene_description: str = "",
    metrics: UsageMetrics = None,
    client: Optional[genai.Client] = None,
    video_prompt: str = DEFAULT_VIDEO_PROMPT,
    model_id: Optional[str] = None,
    person_generation: Optional[str] = None,
    config=None,
    max_wait_seconds: Optional[float] = None,
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
):
    """
    Uses Veo to generate a video for a specific scene.
    Uses all available stylized frames as mental context via the prompt to ensure consistency.

    Returns output_path on success, or None when Veo produced no video, polling
    timed out, or saving failed (never a path that was not written).
    """
    settings = resolve_animator_settings(
        model_id=model_id, person_generation=person_generation, config=config, max_wait_seconds=max_wait_seconds,
    )
    model_id = settings["model_id"]
    person_generation = settings["person_generation"]
    max_wait_seconds = settings["max_wait_seconds"]

    if client is None:
        client = get_genai_client()

    logging.info(f"Generating Veo video ({model_id}) for scene ({len(stylized_frames)} frames) -> {output_path} (Duration: {duration_seconds}s)")
    
    if not stylized_frames:
        logging.warning("No frames provided for Veo generation.")
        return None

    # Prepare first image as the primary visual reference
    with open(stylized_frames[0]["path"], "rb") as f:
        first_image = types.Image(image_bytes=f.read(), mime_type="image/png")

    # Build smart video prompt with MAXIMUM CONTEXT
    # We describe the journey from frame 1 to the end
    if len(stylized_frames) > 1:
        flow_desc = f" This scene progresses through {len(stylized_frames)} key moments, starting from the visual state of the provided image and ending exactly as described in the scene context."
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

    config_kwargs = {}
    config_kwargs["duration_seconds"] = veo_seconds
    if person_generation:
        config_kwargs["person_generation"] = person_generation
    
    if len(stylized_frames) >= 2:
        # Use simple interpolation between first and last frame of the scene
        with open(stylized_frames[-1]["path"], "rb") as f:
            last_image = types.Image(image_bytes=f.read(), mime_type="image/png")
        config_kwargs["last_frame"] = last_image

    kwargs["config"] = types.GenerateVideosConfig(**config_kwargs)

    max_retries = 5
    operation = None
    for attempt in range(max_retries):
        try:
            operation = client.models.generate_videos(**kwargs)
            break
        except (exceptions.ResourceExhausted, errors.APIError) as e:
            if isinstance(e, errors.APIError) and e.code != 429 and getattr(e, "status", None) != "RESOURCE_EXHAUSTED":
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
            logging.warning(f"Veo generation error on attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (2 ** attempt))
            else:
                logging.error(f"Failed to initiate Veo generation after {max_retries} attempts.")
                return None

    if not operation:
        return None

    # Poll the operation status, bounded by max_wait_seconds so a stuck
    # operation fails cleanly instead of polling forever.
    start_time = time.time()
    while not operation.done:
        elapsed = time.time() - start_time
        if elapsed >= max_wait_seconds:
            logging.error(
                f"Veo generation timed out after {elapsed:.1f}s (max {max_wait_seconds:.1f}s) "
                f"waiting for {output_path}; giving up on this operation."
            )
            return None
        logging.info(f"Waiting for Veo 3.1 video generation ({output_path})... Elapsed: {elapsed:.1f}s")
        time.sleep(poll_interval_seconds)
        try:
            operation = client.operations.get(operation)
        except Exception as e:
            logging.warning(f"Error polling Veo operation: {e}. Retrying...")

    operation_error = getattr(operation, "error", None)
    response = getattr(operation, "response", None)
    generated_videos = getattr(response, "generated_videos", None) if response else None
    if not generated_videos:
        logging.error(f"No video was generated by Veo. Error: {operation_error if operation_error else 'Unknown'}")
        return None

    video = generated_videos[0]

    # Ensure output directory exists
    out_dir = os.path.dirname(output_path)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir)

    try:
        if getattr(video.video, "video_bytes", None):
            with open(output_path, "wb") as f:
                f.write(video.video.video_bytes)
        else:
            if not is_vertex_client(client):
                client.files.download(file=video.video)
            video.video.save(output_path)
    except Exception as e:
        logging.error(f"Could not save Veo video to {output_path}: {e}")
        return None

    if not os.path.exists(output_path):
        logging.error(f"Veo video save did not produce a file at {output_path}")
        return None

    if metrics:
        metrics.add_video(model_id, veo_seconds)
    logging.info(f"Veo 3.1 generated video saved to {output_path}")
    return output_path
