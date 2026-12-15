"""Restyle a list of scenes: the engine every workflow shares.

A scene is {"scene_index", "frames": [{"path", "original_frame_index"}], ...}; a photo folder is one scene per photo,
a video one scene per shot. For each scene this
  1. writes a one-line description (Flash-Lite), used as context in the prompt;
  2. reuses a frame already in the session's output only when the session manifest
     (`stylized_manifest.json` in the output dir) proves it was produced from the
     same source bytes, style, and model -- otherwise it reuses the style's cache
     entry for that exact source+model, or restyles;
  3. restyles the rest: through the Gemini Batch API (half price, asynchronous) when `batch` is set, otherwise
     concurrently; frames are spread across `model_ids` in turn, and manual (ChatGPT) slots are queued for you;
  4. sets scene["stylized_frames"] and calls `save_progress()` after every scene, so a quota stop can resume.

Session resume guard: an existing `stylized_{idx:06d}.png` is never trusted just
because the file exists. The manifest records, per frame index, the source
MD5, the assigned model id, and the output name, plus the session style slug
and a hash of the full style prompt. Switching --style or --style-text (new
slug/prompt hash), changing the model rotation for a frame, or inserting /
reordering photos (source hash at an index changes) invalidates the old
output; the frame is then served from the per-style cache when possible and
restyled otherwise. Sessions from before the manifest existed have no entries
to validate against, so their outputs are revalidated through the cache (a
cache hit copies atomically) or restyled on the first resumed run. Manifest
entries are written only after the corresponding output file is in place, and
the manifest itself is written atomically, so a crash cannot leave it claiming
a frame that was never finished.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, List, Optional

from overripe.core import batch as batch_stylizer
from overripe.core import styles
from overripe.core.cache import FrameCache, atomic_copy, get_file_hash
from overripe.core.client import is_vertex_client
from overripe.core.config import atomic_write_json
from overripe.core.catalog import model_label, model_provider
from overripe.core.manual import queue_manual_frames
from overripe.core.models import UsageMetrics
from overripe.core.stylize import get_scene_description, stylize_frames


STYLIZED_MANIFEST_FILENAME = "stylized_manifest.json"
MANIFEST_VERSION = 1


def style_prompt_hash(style: styles.Style) -> str:
    """SHA-256 of a style's full image prompt; part of the session identity."""
    return hashlib.sha256(style.image.encode()).hexdigest()


def _manifest_path(stylized_dir: str) -> str:
    return os.path.join(stylized_dir, STYLIZED_MANIFEST_FILENAME)


def _load_manifest(stylized_dir: str) -> dict:
    path = _manifest_path(stylized_dir)
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as e:
        logging.warning(f"Ignoring unreadable session manifest {path}: {e}")
        return {}
    return data if isinstance(data, dict) else {}


def _save_manifest(stylized_dir: str, manifest: dict) -> None:
    atomic_write_json(_manifest_path(stylized_dir), manifest)


def _new_manifest(style: styles.Style, model_ids: List[str]) -> dict:
    return {
        "version": MANIFEST_VERSION,
        "style_slug": style.slug,
        "style_name": style.name,
        "style_prompt_hash": style_prompt_hash(style),
        "model_ids": list(model_ids),
        "frames": {},
    }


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
) -> List[dict]:
    """Restyle every frame of every scene; returns all stylized frames in order. `cache_dir` should be per style."""
    save = save_progress or (lambda: None)
    os.makedirs(stylized_dir, exist_ok=True)
    cache = FrameCache(cache_dir)
    rotation_label = "+".join(model_label(m) for m in model_ids)

    manifest = _new_manifest(style, model_ids)
    existing = _load_manifest(stylized_dir)
    existing_frames = existing.get("frames") if isinstance(existing.get("frames"), dict) else {}
    manifest_compatible = (
        existing.get("style_slug") == style.slug
        and existing.get("style_prompt_hash") == style_prompt_hash(style)
        and bool(existing_frames)
    )
    # Per-frame facts captured in pass 1, reused when recording producer results.
    frame_facts = {}

    def record(idx: int) -> None:
        facts = frame_facts.get(idx) or {}
        manifest["frames"][str(idx)] = {
            "original_frame_index": idx,
            "source_path": facts.get("source_path"),
            "source_hash": facts.get("source_hash"),
            "model_id": facts.get("model_id"),
            "output": f"stylized_{idx:06d}.png",
        }

    def record_results(results) -> None:
        for r in results or []:
            try:
                idx = r["original_frame_index"]
                path = r["path"]
            except (KeyError, TypeError):
                continue
            if path and os.path.exists(path):
                record(idx)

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
            idx = f["original_frame_index"]
            out_path = os.path.join(stylized_dir, f"stylized_{idx:06d}.png")
            try:
                source_hash = get_file_hash(f["path"])
            except OSError as e:
                logging.warning(f"Cannot hash source frame {f['path']}: {e}")
                source_hash = None
            frame_facts[idx] = {
                "source_path": f["path"],
                "source_hash": source_hash,
                "model_id": model_for_frame,
            }
            entry = existing_frames.get(str(idx)) if manifest_compatible else None
            session_valid = (
                source_hash is not None
                and os.path.isfile(out_path)
                and isinstance(entry, dict)
                and entry.get("source_hash") == source_hash
                and entry.get("model_id") == model_for_frame
                and entry.get("original_frame_index", idx) == idx
            )
            if session_valid:
                record(idx)
                done.append({"path": out_path, "original_frame_index": idx})
                continue
            cached_path = (
                cache.get(f["path"], model_for_frame, source_hash=source_hash)
                if source_hash is not None
                else None
            )
            if cached_path is not None:
                atomic_copy(cached_path, out_path)
                record(idx)
                done.append({"path": out_path, "original_frame_index": idx})
            else:
                f = dict(f)
                f["stylizer_model_id"] = model_for_frame
                need.append(f)
        scene_buckets.append({"scene": scene, "need": need, "done": done})
    save()  # persist descriptions before the expensive work
    _save_manifest(stylized_dir, manifest)  # proven-done frames only

    if batch and is_vertex_client(client):
        logging.warning(
            "Gemini Batch API file upload is only supported on Google AI Studio. "
            "On Google Cloud Vertex AI, batch requires Google Cloud Storage (gs://) input/output. "
            "Automatically routing through concurrent multithreaded stylization with global caching."
        )
        batch = False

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

        record_results(results)
        _save_manifest(stylized_dir, manifest)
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
                produced = []
                for model_id, frames in by_model.items():
                    produced.extend(manual(frames, desc) if model_provider(model_id) == "manual" else sync(frames, model_id, desc))
                b["done"].extend(produced)
                record_results(produced)
                _save_manifest(stylized_dir, manifest)
            b["done"].sort(key=lambda x: x["original_frame_index"])
            scene["stylized_frames"] = b["done"]
            save()

    all_frames = []
    for b in scene_buckets:
        b["done"].sort(key=lambda x: x["original_frame_index"])
        b["scene"]["stylized_frames"] = b["done"]
        all_frames.extend(b["done"])
    _save_manifest(stylized_dir, manifest)
    save()
    return all_frames
