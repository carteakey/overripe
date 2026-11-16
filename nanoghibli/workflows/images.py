"""nanoghibli images: restyle every image in one or more folders.

    nanoghibli images photos/ [more/ ...] [--style watercolor | --style-text "..."] [--batch] [--session_id NAME]

Each folder gets a session in data/output/<session_id>/ with stylized_frames/ and scenes.json (the descriptions and
which frames are done). Rerun with the same --session_id to resume after a quota stop; frames already made, in this
session or any earlier one with the same style and model, are reused, never paid for twice.
Needs only the core install (no OpenCV).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import uuid

from nanoghibli.core.inputs import get_photos_from_directory
from nanoghibli.core.run import stylize_scenes
from nanoghibli.workflows.common import OUTPUT_BASE, add_common_args, get_slug, run_guarded, setup


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="nanoghibli images", description="Restyle every image in one or more folders.")
    p.add_argument("inputs", nargs="+", help="Folder(s) of images (jpg, png, webp, heic, ...).")
    add_common_args(p)
    return p


def run(argv=None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    S = setup(args, parser)

    for folder in args.inputs:
        if not os.path.isdir(folder):
            logging.error(f"Not a folder: {folder}")
            continue
        session_id = args.session_id or f"{uuid.uuid4().hex[:8]}_{get_slug(folder)}"
        if args.session_id and len(args.inputs) > 1:
            session_id = f"{args.session_id}_{get_slug(folder)}"
        base_dir = os.path.join(OUTPUT_BASE, session_id)
        stylized_dir = os.path.join(base_dir, "stylized_frames")
        os.makedirs(stylized_dir, exist_ok=True)
        logging.info(f"=== {folder} (session {session_id}) ===")

        scenes_file = os.path.join(base_dir, "scenes.json")
        scenes, _ = get_photos_from_directory(folder)
        if os.path.exists(scenes_file):  # keep the descriptions already paid for
            with open(scenes_file) as f:
                old = {s["frames"][0]["path"]: s.get("description") for s in json.load(f)["scenes"]}
            for s in scenes:
                s["description"] = s.get("description") or old.get(s["frames"][0]["path"])
        if not scenes:
            logging.warning(f"No images in {folder}.")
            continue

        def save():
            with open(scenes_file, "w") as f:
                json.dump({"style": S.style.name, "scenes": scenes}, f, indent=2)

        done = stylize_scenes(
            S.client, scenes, model_ids=S.model_ids, style=S.style, stylized_dir=stylized_dir, cache_dir=S.cache_dir,
            session_dir=base_dir, metrics=S.metrics, batch=S.batch, batch_poll_interval=S.batch_poll_interval,
            batch_max_wait_hours=S.batch_max_wait_hours, max_workers=S.max_workers, temperature=S.temperature,
            top_p=S.top_p, top_k=S.top_k, save_progress=save,
        )
        logging.info(f"Done: {len(done)} of {len(scenes)} images restyled -> {stylized_dir}")
    print(S.metrics)


def main(argv=None) -> None:
    run_guarded(lambda: run(argv))


if __name__ == "__main__":
    main()
