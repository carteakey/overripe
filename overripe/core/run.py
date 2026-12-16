"""Restyle a list of scenes: the engine every workflow shares.

A scene is {"scene_index", "frames": [{"path", "original_frame_index"}], ...}; a photo folder is one scene per photo,
a video one scene per shot. For each scene this
  1. writes a one-line description (Flash-Lite), used as context in the prompt;
  2. reuses any frame already in the session's output or in the style's cache (by file hash and model);
  3. restyles the rest: through the Gemini Batch API (half price, asynchronous) when `batch` is set, otherwise
     concurrently; frames are spread across `model_ids` in turn, and manual (ChatGPT) slots are queued for you;
  4. sets scene["stylized_frames"] and calls `save_progress()` after every scene, so a quota stop can resume.
"""
from __future__ import annotations

import logging
import os
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional

from overripe.core import batch as batch_stylizer
from overripe.core import styles
from overripe.core.catalog import model_cache_slug, model_label, model_provider
from overripe.core.client import is_vertex_client
from overripe.core.manual import queue_manual_frames
from overripe.core.models import UsageMetrics, estimate_images_cost_usd
from overripe.core.stylize import get_file_hash, get_scene_description, stylize_frames


def stylize_scenes(
    client,
    scenes: List[dict],
    *,
    model_ids: List[str],
    style: styles.Style,
    stylized_dir: str,
    cache_dir: str,
    session_dir: str,
    metrics: UsageMetrics,
    batch: bool = False,
    batch_poll_interval: int = 30,
    batch_max_wait_hours: float = 24.0,
    max_workers: int = 4,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 40,
    describe: bool = True,
    save_progress: Optional[Callable[[], None]] = None,
    gcs_bucket: Optional[str] = None,
    max_budget_usd: Optional[float] = None,
) -> List[dict]:
    """Restyle every frame of every scene; returns all stylized frames in order. `cache_dir` should be per style."""
    save = save_progress or (lambda: None)
    os.makedirs(stylized_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)
    rotation_label = "+".join(model_label(m) for m in model_ids)

    # Pass 1: optional per-scene descriptions (concurrent when >1 scene needs one), then cache/output check.
    if describe:
        to_describe = [s for s in scenes if not s.get("description") and s.get("frames")]
        if len(to_describe) == 1:
            to_describe[0]["description"] = get_scene_description(
                client, to_describe[0]["frames"][0]["path"], metrics=metrics
            )
        elif len(to_describe) > 1:
            workers = max(1, min(max_workers, len(to_describe)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [
                    (s, pool.submit(get_scene_description, client, s["frames"][0]["path"], metrics=metrics))
                    for s in to_describe
                ]
                for s, fut in futs:
                    s["description"] = fut.result()

    scene_buckets = []  # [{"scene": ..., "need": [...], "done": [...]}]
    frame_model_counter = 0
    for scene in scenes:
        need, done = [], []
        for f in scene["frames"]:
            model_for_frame = model_ids[frame_model_counter % len(model_ids)]
            frame_model_counter += 1
            out_path = os.path.join(stylized_dir, f"stylized_{f['original_frame_index']:06d}.png")
            if os.path.exists(out_path):
                done.append({"path": out_path, "original_frame_index": f["original_frame_index"]})
                continue
            cache_path = os.path.join(cache_dir, f"{get_file_hash(f['path'])}_{model_cache_slug(model_for_frame)}.png")
            if os.path.exists(cache_path):
                shutil.copy(cache_path, out_path)
                done.append({"path": out_path, "original_frame_index": f["original_frame_index"]})
            else:
                f = dict(f)
                f["stylizer_model_id"] = model_for_frame
                need.append(f)
        scene_buckets.append({"scene": scene, "need": need, "done": done})
    save()  # persist descriptions before the expensive work

    if batch and is_vertex_client(client):
        resolved_bucket = batch_stylizer.resolve_gcs_bucket(client, gcs_bucket=gcs_bucket)
        if resolved_bucket:
            logging.info(f"Routing Vertex AI batch through GCS bucket gs://{resolved_bucket} (50% batch discount).")
            gcs_bucket = resolved_bucket
        else:
            logging.warning(
                "Vertex AI batch requested without a GCS bucket or GOOGLE_CLOUD_PROJECT. "
                "Pass --gcs-bucket (or set OVERRIPE_GCS_BUCKET). Falling back to concurrent stylization."
            )
            batch = False

    if max_budget_usd is not None:
        pending_models = [f["stylizer_model_id"] for b in scene_buckets for f in b["need"]]
        est_usd = estimate_images_cost_usd(pending_models, len(pending_models), is_batch=batch)
        if est_usd > max_budget_usd:
            raise ValueError(
                f"Estimated run cost ${est_usd:.2f} USD for {len(pending_models)} uncached frame(s) "
                f"exceeds --max-budget-usd ${max_budget_usd:.2f}. Reduce inputs or raise the cap."
            )
        logging.info(f"Budget check OK: est ${est_usd:.2f} USD <= cap ${max_budget_usd:.2f} USD ({len(pending_models)} uncached frames)")

    def sync(frames, model_id, description):
        return stylize_frames(
            frames, stylized_dir, model_id=model_id, cache_dir=cache_dir, max_workers=max_workers,
            temperature=temperature, top_p=top_p, top_k=top_k, scene_description=description,
            metrics=metrics, client=client, style_prompt=style.image,
        )

    def manual(frames, description):
        return queue_manual_frames(
            frames, styles.scene_prompt(style, description),
            session_dir=session_dir, output_dir=stylized_dir, cache_dir=cache_dir,
        )

    if batch:
        logging.info(f"Restyling through the Batch API ({rotation_label}), style {style.name}")
        items_by_model = defaultdict(list)
        for b in scene_buckets:
            desc = b["scene"].get("description", "")
            for f in b["need"]:
                items_by_model[f["stylizer_model_id"]].append({
                    "key": f"frame_{f['original_frame_index']:06d}",
                    "frame_path": f["path"],
                    "original_frame_index": f["original_frame_index"],
                    "prompt": styles.scene_prompt(style, desc),
                    "scene_description": desc,
                })

        results = []
        for model_id, items in items_by_model.items():
            if not items:
                continue
            logging.info(f"Submitting batch of {len(items)} frames across {len(scene_buckets)} scenes using {model_id}...")
            provider = model_provider(model_id)
            if provider == "google":
                got = batch_stylizer.run_stylize_batch(
                    client, items, model_id=model_id, output_dir=stylized_dir, cache_dir=cache_dir,
                    session_dir=session_dir, temperature=temperature, top_p=top_p, top_k=top_k,
                    poll_interval=batch_poll_interval, max_wait_hours=batch_max_wait_hours, metrics=metrics,
                    gcs_bucket=gcs_bucket,
                )
                # The batch response has no reliable per-request usage; bill per image at the batch rate.
                for _ in got:
                    metrics.add_image(model_id, is_batch=True)
            else:
                if provider != "manual":
                    logging.info(f"Model {model_id} is not supported by Gemini Batch; restyling its share synchronously.")
                got = []
                by_desc = defaultdict(list)
                for item in items:
                    by_desc[item.get("scene_description", "")].append(item)
                for desc, group in by_desc.items():
                    frames = [{"path": i["frame_path"], "original_frame_index": i["original_frame_index"]} for i in group]
                    got.extend(manual(frames, desc) if provider == "manual" else sync(frames, model_id, desc))
            results.extend(got)

        by_idx = {r["original_frame_index"]: r for r in results}
        for b in scene_buckets:
            b["done"].extend(by_idx[f["original_frame_index"]] for f in b["need"] if f["original_frame_index"] in by_idx)
    else:
        # Scene by scene, saving after each, so a quota stop mid-way leaves durable progress.
        for b in scene_buckets:
            scene = b["scene"]
            if b["need"]:
                by_model = defaultdict(list)
                for f in b["need"]:
                    by_model[f["stylizer_model_id"]].append(f)
                logging.info(f"Stylizing scene {scene['scene_index']} ({len(b['need'])} frames) using {rotation_label}, style {style.name}...")
                desc = scene.get("description", "")
                for model_id, frames in by_model.items():
                    b["done"].extend(manual(frames, desc) if model_provider(model_id) == "manual" else sync(frames, model_id, desc))
            b["done"].sort(key=lambda x: x["original_frame_index"])
            scene["stylized_frames"] = b["done"]
            save()

    all_frames = []
    for b in scene_buckets:
        b["done"].sort(key=lambda x: x["original_frame_index"])
        b["scene"]["stylized_frames"] = b["done"]
        all_frames.extend(b["done"])
    save()
    return all_frames
