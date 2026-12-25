import os
import shutil
import time
import logging
import hashlib
import base64
import io
from concurrent.futures import ThreadPoolExecutor, as_completed
from google import genai
from google.genai import types, errors
from google.api_core import exceptions
from PIL import Image
from tqdm import tqdm
from typing import List, Optional

from overripe.core.models import FrameInfo, UsageMetrics, QuotaExceededError
from overripe.core.catalog import (
    api_model_and_image_size,
    model_cache_slug,
    model_provider,
    supports_sampling_params,
)
from overripe.core.client import client_for_model, get_genai_client, is_vertex_client
from overripe.core import styles
from overripe.core.vertex_guard import (
    atomic_write_bytes,
    check_disk_space,
    nb3_sync_slot,
    save_image_bytes,
    validate_nb3_params,
)

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    register_heif_opener = None

# The default style's image prompt, for callers that pass none (see overripe/core/styles.py for the presets).
DEFAULT_PROMPT = styles.PRESETS[styles.DEFAULT].image

def get_file_hash(file_path: str) -> str:
    """Returns MD5 hash of a file."""
    hasher = hashlib.md5()
    with open(file_path, 'rb') as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()

def get_scene_description(client: genai.Client, frame_path: str, metrics: UsageMetrics = None) -> str:
    """
    Asks Gemini to briefly describe the scene to use as a context prompt.
    """
    try:
        if frame_path.lower().endswith((".heic", ".heif")) and register_heif_opener is None:
            raise RuntimeError("HEIC input requires the `pillow-heif` package.")
        prompt = "Describe the main subjects, setting, and lighting in this image in one short sentence (max 15 words). Focus on what is visible."
        desc_model = "gemini-3.8-flash" if is_vertex_client(client) else "gemini-3.1-flash-lite-preview"
        desc_client = client_for_model(client, desc_model)
        with Image.open(frame_path) as image:
            response = desc_client.models.generate_content(
                model=desc_model,
                contents=[prompt, image]
            )
        if metrics:
            metrics.add_usage(response, desc_model)
            metrics.add_description()
        description = response.text.strip()
        logging.info(f"Generated scene description: {description}")
        return description
    except Exception as e:
        logging.warning(f"Failed to generate scene description: {e}")
        return ""


def _openai_size_for_image(image: Image.Image) -> str:
    w, h = image.size
    if w > h * 1.15:
        return "1536x1024"
    if h > w * 1.15:
        return "1024x1536"
    return "1024x1024"


def _generate_openai_image(input_path: str, prompt: str, model_id: str):
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError(
            "OpenAI stylization requires the `openai` package. "
            "Install `pip install 'overripe[openai]'` and set OPENAI_API_KEY."
        ) from e

    if input_path.lower().endswith((".heic", ".heif")) and register_heif_opener is None:
        raise RuntimeError("HEIC input requires the `pillow-heif` package.")

    with Image.open(input_path) as image_for_size:
        size = _openai_size_for_image(image_for_size)

    client = OpenAI()
    with open(input_path, "rb") as image_file:
        response = client.images.edit(
            model=model_id,
            image=image_file,
            prompt=prompt,
            size=size,
            quality="high",
            input_fidelity="high",
        )

    b64 = response.data[0].b64_json
    return Image.open(io.BytesIO(base64.b64decode(b64)))

def process_single_frame(client: genai.Client, frame_info: FrameInfo, output_dir: str, model_id: str = "gemini-3.1-flash-image-preview", cache_dir: str = "data/cache/stylized", max_retries: int = 5, temperature: float = 0.7, top_p: float = 0.95, top_k: int = 40, scene_description: str = "", metrics: UsageMetrics = None, style_prompt: str = DEFAULT_PROMPT) -> Optional[FrameInfo]:
    input_path = frame_info["path"]
    orig_index = frame_info.get("original_frame_index", 0)
    
    # 1. Check Global Cache
    # Append model_id type to hash to ensure different models have different cache entries
    frame_hash = get_file_hash(input_path)
    model_slug = model_cache_slug(model_id)
    cache_path = os.path.join(cache_dir, f"{frame_hash}_{model_slug}.png")
    out_name = f"stylized_{orig_index:06d}.png"
    out_path = os.path.join(output_dir, out_name)
    
    if os.path.exists(cache_path):
        if not os.path.exists(out_path):
            shutil.copy(cache_path, out_path)
        return {
            "path": out_path,
            "original_frame_index": orig_index
        }
        
    if os.path.exists(out_path):
        return {
            "path": out_path,
            "original_frame_index": orig_index
        }
        
    # Build smart prompt
    context_prefix = f"The scene contains: {scene_description}. " if scene_description else ""
    full_prompt = f"{context_prefix}{style_prompt}"

    api_model, image_size = api_model_and_image_size(model_id)
    check_disk_space(output_dir)

    for attempt in range(max_retries):
        try:
            if input_path.lower().endswith((".heic", ".heif")) and register_heif_opener is None:
                raise RuntimeError("HEIC input requires the `pillow-heif` package.")
            if model_provider(model_id) == "openai":
                out_img = _generate_openai_image(input_path, full_prompt, model_id)
                out_img.save(out_path)
                if not os.path.exists(cache_dir):
                    os.makedirs(cache_dir)
                out_img.save(cache_path)
                if metrics:
                    metrics.add_image(model_id)
                return {
                    "path": out_path,
                    "original_frame_index": orig_index
                }

            api_model, image_size = api_model_and_image_size(model_id)
            req_client = client_for_model(client, api_model)
            config_kwargs = {
                "response_modalities": ["TEXT", "IMAGE"],
                "http_options": {"timeout": 120000 if api_model == "gemini-nano-banana-3" else 60000},
            }
            if supports_sampling_params(model_id):
                config_kwargs["temperature"] = temperature
                config_kwargs["top_p"] = top_p
                config_kwargs["top_k"] = top_k
            validate_nb3_params(model_id, config_kwargs)
            if image_size:
                config_kwargs["image_config"] = types.ImageConfig(image_size=image_size)
            with Image.open(input_path) as image:
                if is_vertex_client(req_client) and api_model == "gemini-nano-banana-3":
                    with nb3_sync_slot():
                        response = req_client.models.generate_content(
                            model=api_model,
                            contents=[full_prompt, image],
                            config=types.GenerateContentConfig(**config_kwargs),
                        )
                else:
                    response = req_client.models.generate_content(
                        model=api_model,
                        contents=[full_prompt, image],
                        config=types.GenerateContentConfig(**config_kwargs),
                    )
            if metrics:
                metrics.add_usage(response, model_id)
            
            for part in (response.parts or []):
                if getattr(part, 'thought', False):
                    continue
                if part.inline_data is not None:
                    raw_data = getattr(part.inline_data, "data", None)
                    if isinstance(raw_data, (bytes, bytearray)) and len(raw_data) >= 8:
                        save_image_bytes(out_path, bytes(raw_data))
                        save_image_bytes(cache_path, bytes(raw_data))
                    else:
                        out_img = part.as_image()
                        raw_img_bytes = getattr(out_img, "image_bytes", None)
                        if isinstance(out_img, Image.Image):
                            buf = io.BytesIO()
                            out_img.save(buf, format="PNG")
                            png_bytes = buf.getvalue()
                            atomic_write_bytes(out_path, png_bytes)
                            atomic_write_bytes(cache_path, png_bytes)
                        elif isinstance(raw_img_bytes, (bytes, bytearray)):
                            save_image_bytes(out_path, bytes(raw_img_bytes))
                            save_image_bytes(cache_path, bytes(raw_img_bytes))
                        else:
                            if not os.path.exists(cache_dir):
                                os.makedirs(cache_dir)
                            out_img.save(out_path)
                            out_img.save(cache_path)
                    if metrics:
                        metrics.add_image(model_id)
                    
                    return {
                        "path": out_path,
                        "original_frame_index": orig_index
                    }
                    
            finish_reason = None
            if getattr(response, "candidates", None) and len(response.candidates) > 0:
                finish_reason = getattr(response.candidates[0], "finish_reason", None)
            reason_str = f" (finish_reason: {finish_reason})" if finish_reason else ""
            logging.warning(f"No image returned for {input_path} on attempt {attempt+1}{reason_str}")
        except (exceptions.ResourceExhausted, errors.APIError) as e:
            if isinstance(e, errors.APIError) and e.code != 429 and getattr(e, "status", None) != "RESOURCE_EXHAUSTED":
                raise e
            error_msg = str(e).lower()
            if "quota" in error_msg or "per day" in error_msg:
                logging.error(f"Daily quota hit for Stylizer: {e}. Exiting so you can resume later.")
                qe = QuotaExceededError("Stylizer daily quota exceeded.")
                if metrics is not None:
                    qe.metrics_snapshot = metrics
                raise qe
            
            wait_time = 60 # Handle RPM limits
            logging.warning(f"Rate limit hit for {input_path} (RPM). Waiting {wait_time}s... Error: {e}")
            time.sleep(wait_time)
        except Exception as e:
            msg = str(e).lower()
            if model_provider(model_id) == "openai" and ("quota" in msg or "billing" in msg):
                qe = QuotaExceededError("OpenAI image quota exceeded.")
                if metrics is not None:
                    qe.metrics_snapshot = metrics
                raise qe
            if model_provider(model_id) == "openai" and "rate limit" in msg:
                wait_time = 60
                logging.warning(f"OpenAI rate limit hit for {input_path}. Waiting {wait_time}s... Error: {e}")
                time.sleep(wait_time)
                continue
            logging.warning(f"Error stylizing {input_path} on attempt {attempt+1}: {e}")
            if attempt < max_retries - 1:
                time.sleep(5 * (2 ** attempt)) # Standard exponential backoff
            
    logging.error(f"Failed to stylize {input_path} after {max_retries} attempts.")
    return None

def stylize_frames(
    frames: List[FrameInfo],
    output_dir: str,
    model_id: str = "gemini-3.1-flash-image-preview",
    cache_dir: str = "data/cache/stylized",
    max_workers: int = 4,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 40,
    scene_description: str = "",
    metrics: UsageMetrics = None,
    client: Optional[genai.Client] = None,
    style_prompt: str = DEFAULT_PROMPT,
) -> List[FrameInfo]:
    """
    Takes a list of frame dicts and stylizes each concurrently using the Gemini API.
    Uses scene_description to maintain consistency.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if not os.path.exists(cache_dir):
        os.makedirs(cache_dir)

    if client is None:
        client = get_genai_client()
    stylized_frames: List[FrameInfo] = []
    failed = 0
    quota_hit: Optional[QuotaExceededError] = None

    logging.info(f"Stylizing {len(frames)} frames with model {model_id} and description: '{scene_description}'")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                process_single_frame, client, f, output_dir, model_id, cache_dir,
                5, temperature, top_p, top_k, scene_description, metrics, style_prompt,
            ): f for f in frames
        }
        try:
            for future in tqdm(as_completed(futures), total=len(frames)):
                try:
                    result = future.result()
                except QuotaExceededError as e:
                    # Daily quota — stop eagerly so siblings don't burn calls.
                    quota_hit = e
                    for pending in futures:
                        pending.cancel()
                    break
                if result:
                    stylized_frames.append(result)
                else:
                    failed += 1
        finally:
            # cancel_futures requires Python 3.9+; guard for older runtimes.
            try:
                executor.shutdown(wait=True, cancel_futures=(quota_hit is not None))
            except TypeError:
                executor.shutdown(wait=True)

    if quota_hit is not None:
        raise quota_hit

    if failed:
        logging.warning(
            f"Stylization: {failed}/{len(frames)} frames failed for this scene "
            f"(model={model_id}). Continuing with {len(stylized_frames)} frames."
        )

    stylized_frames.sort(key=lambda x: x["original_frame_index"])
    return stylized_frames
