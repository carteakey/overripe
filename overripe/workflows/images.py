"""overripe images: restyle every image in one or more folders.

    overripe images photos/ [more/ ...] [--style watercolor | --style-text "..."] [--batch] [--session_id NAME]

Each folder gets a session in data/output/<session_id>/ with stylized_frames/ and scenes.json (the descriptions and
which frames are done). Rerun with the same --session_id to resume after a quota stop; frames already made, in this
session or any earlier one with the same style and model, are reused, never paid for twice.
Needs only the core install (no OpenCV).
"""
from __future__ import annotations

import argparse
import html
import json
import logging
import os
import uuid
from pathlib import Path

from overripe.core.config import atomic_write_json
from overripe.core.inputs import get_photos_from_directory
from overripe.core.run import style_prompt_hash, stylize_scenes
from overripe.workflows.common import OUTPUT_BASE, add_common_args, get_slug, run_guarded, setup


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="overripe images", description="Restyle every image in one or more folders.")
    p.add_argument("inputs", nargs="+", help="Folder(s) of images (jpg, png, webp, heic, ...).")
    p.add_argument("-o", "--output", dest="output_dir", default=None,
                   help="Write session output to this directory instead of data/output/<session_id>.")
    add_common_args(p)
    return p


def write_gallery_html(base_dir: str, scenes: list[dict], *, style_name: str, model_label_str: str) -> str:
    """Write a lightweight side-by-side HTML gallery comparing originals and stylized outputs."""
    out_path = os.path.join(base_dir, "gallery.html")
    base_abs = os.path.abspath(base_dir)
    cards = []
    for scene in scenes:
        src = scene["frames"][0]["path"]
        styled_list = scene.get("stylized_frames") or []
        styled = styled_list[0]["path"] if styled_list else ""
        desc = html.escape(scene.get("description") or "")
        title = html.escape(os.path.basename(src))
        src_uri = Path(os.path.abspath(src)).as_uri()
        styled_rel = html.escape(os.path.relpath(os.path.abspath(styled), base_abs)) if styled and os.path.exists(styled) else ""
        right_html = (
            f"<img src='{styled_rel}' alt='stylized {title}'>"
            if styled_rel
            else "<div class='pending'>not generated</div>"
        )
        desc_html = f"<p class='desc'>{desc}</p>" if desc else ""
        cards.append(
            f"<section class='pair'>"
            f"<h2>{title}</h2>"
            f"{desc_html}"
            f"<div class='cols'>"
            f"<figure><img src='{html.escape(src_uri)}' alt='original {title}'><figcaption>Original</figcaption></figure>"
            f"<figure>{right_html}<figcaption>{html.escape(style_name)} ({html.escape(model_label_str)})</figcaption></figure>"
            f"</div></section>"
        )
    doc = (
        "<!doctype html><meta charset='utf-8'>"
        f"<title>overripe gallery — {html.escape(style_name)}</title>"
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,sans-serif;margin:24px;background:#f7f5ef;color:#222}"
        "h1{margin:0 0 8px}p.sub{margin:0 0 24px;color:#555}"
        ".pair{background:#fff;border:1px solid #ddd;border-radius:10px;padding:16px;margin-bottom:20px}"
        ".pair h2{margin:0 0 6px;font-size:16px}.desc{margin:0 0 12px;color:#555;font-size:13px}"
        ".cols{display:grid;grid-template-columns:1fr 1fr;gap:14px}"
        "figure{margin:0}img{width:100%;height:auto;border-radius:6px;display:block;background:#eee}"
        "figcaption{font-size:12px;color:#666;margin-top:6px}"
        ".pending{min-height:180px;background:#eee;border-radius:6px;display:grid;place-items:center;color:#777}"
        "</style>"
        f"<h1>overripe gallery</h1>"
        f"<p class='sub'>Style: <b>{html.escape(style_name)}</b> · Model: <b>{html.escape(model_label_str)}</b> · {len(scenes)} image(s)</p>"
        + "\n".join(cards)
    )
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(doc)
    return out_path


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
        if args.output_dir:
            base_dir = os.path.join(args.output_dir, get_slug(folder)) if len(args.inputs) > 1 else args.output_dir
        else:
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
            atomic_write_json(scenes_file, {
                "style": S.style.name,
                "style_slug": S.style.slug,
                "style_prompt_hash": style_prompt_hash(S.style),
                "model_ids": list(S.model_ids),
                "scenes": scenes,
            })

        done = stylize_scenes(
            S.client, scenes, model_ids=S.model_ids, style=S.style, stylized_dir=stylized_dir, cache_dir=S.cache_dir,
            session_dir=base_dir, metrics=S.metrics, batch=S.batch, batch_poll_interval=S.batch_poll_interval,
            batch_max_wait_hours=S.batch_max_wait_hours, max_workers=S.max_workers, temperature=S.temperature,
            top_p=S.top_p, top_k=S.top_k, describe=S.describe, save_progress=save,
        )
        gallery_path = write_gallery_html(
            base_dir, scenes, style_name=S.style.name, model_label_str=",".join(S.model_ids),
        )
        logging.info(f"Done: {len(done)} of {len(scenes)} images restyled -> {stylized_dir} (gallery: {gallery_path})")
    print(S.metrics)


def main(argv=None) -> None:
    run_guarded(lambda: run(argv))


if __name__ == "__main__":
    main()
