from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from overripe.core import batch as batch_stylizer
from overripe.core import styles
from overripe.core.catalog import model_cache_slug, model_provider, normalize_stylizer_model
from overripe.core.config import load_config, pick
from overripe.core.inputs import list_photo_paths
from overripe.workflows.common import resolve_cache_base

try:
    from overripe.core.client import get_genai_client
except Exception:  # pragma: no cover
    get_genai_client = None  # type: ignore[assignment]

_ORIGINAL_GET_GENAI_CLIENT = get_genai_client


def _resolve_client_factory():
    current_global = globals().get("get_genai_client")
    try:
        from overripe.core.client import get_genai_client as current_client_module
    except Exception:
        return current_global
    if current_global is not _ORIGINAL_GET_GENAI_CLIENT:
        return current_global
    return current_client_module


def _file_hash(file_path: str) -> str:
    """MD5 of file bytes, matching the sync stylizer's cache keys."""
    hasher = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def image_paths(input_dir: str):
    return [Path(p) for p in list_photo_paths(input_dir)]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="overripe batch submit", description="Submit still frames to Gemini Batch image stylization.")
    parser.add_argument("--config", default=None, help="Path to config file (default: config.yaml if present).")
    parser.add_argument("--input-dir", "--input_dir", dest="input_dir", required=True)
    parser.add_argument("--session-dir", "--session_dir", dest="session_dir", required=True)
    parser.add_argument("--model", "--model-id", "--model_id", "--stylizer-model", "--stylizer_model", dest="model", default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--top-p", "--top_p", dest="top_p", type=float, default=None)
    parser.add_argument("--top-k", "--top_k", dest="top_k", type=int, default=None)
    parser.add_argument("--style", default=None, help="A style preset (see overripe.core.styles); default painterly.")
    parser.add_argument("--style-text", dest="style_text", default=None, help="Your own style, in words.")
    parser.add_argument("--style-file", dest="style_file", default=None, help="Your own style, from a text file.")
    parser.add_argument("--output-dir", "--output_dir", "--output", "-o", dest="output_dir", default=None,
                        help="Directory holding already-stylized outputs (default: <session-dir>/stylized_frames).")
    parser.add_argument("--cache-dir", "--cache_dir", dest="cache_dir", default=None,
                        help="Per-style cache directory override (default: <cache>/stylized/<style slug>).")
    parser.add_argument("--force", action="store_true", help="Submit even frames already cached or present in the output directory.")
    parser.add_argument("--vertexai", "--use-vertex", "--use_vertex", "--enterprise", dest="vertexai", action="store_true", default=None)
    parser.add_argument("--aistudio", "--ai-studio", dest="vertexai", action="store_false")
    parser.add_argument("--api-key", "--api_key", dest="api_key", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--location", default=None)
    parser.add_argument("--credentials", default=None)
    return parser


def _is_vertex_client(client) -> bool:
    api = getattr(client, "_api_client", None)
    return getattr(api, "vertexai", False) is True


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config_path = args.config or "config.yaml"
    config = load_config(config_path, warn_missing=args.config is not None)
    stylizer_cfg = config.get("models", {}).get("stylizer", {}) if isinstance(config, dict) else {}

    try:
        style = styles.resolve(args.style or config.get("style"), args.style_text, args.style_file)
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    raw_model = pick(args.model, stylizer_cfg.get("name"), "nano-banana-3")
    try:
        model_id = normalize_stylizer_model(str(raw_model))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if model_provider(model_id) != "google":
        print(
            f"error: batch submit only supports Google models; {model_id!r} is a "
            f"{model_provider(model_id)} model. Use a Gemini/Nano Banana model (e.g. nano-banana-3, flash, pro) or the sync workflow for this model.",
            file=sys.stderr,
        )
        return 2

    if args.vertexai is True:
        print(
            "error: batch submit is not supported on Vertex AI (the Batch file-upload path needs Google AI Studio). "
            "Re-run with --aistudio or remove --vertexai.",
            file=sys.stderr,
        )
        return 2

    temperature = pick(args.temperature, stylizer_cfg.get("temperature"), 0.7)
    top_p = pick(args.top_p, stylizer_cfg.get("top_p"), 0.95)
    top_k = pick(args.top_k, stylizer_cfg.get("top_k"), 40)

    load_dotenv()
    frames = image_paths(args.input_dir)
    if not frames:
        print(f"error: No image frames found in {args.input_dir}", file=sys.stderr)
        return 2

    os.makedirs(args.session_dir, exist_ok=True)
    session_path = Path(args.session_dir)
    output_dir = Path(args.output_dir) if args.output_dir else session_path / "stylized_frames"
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path(resolve_cache_base()) / "stylized" / style.slug
    model_slug = model_cache_slug(model_id)

    items = []
    skipped = 0
    for i, path in enumerate(frames):
        out_path = output_dir / f"stylized_{i:06d}.png"
        if not args.force:
            if out_path.is_file() or (session_path / f"stylized_{i:06d}.png").is_file():
                skipped += 1
                continue
            try:
                cache_path = cache_dir / f"{_file_hash(str(path))}_{model_slug}.png"
            except OSError:
                cache_path = None
            if cache_path is not None and cache_path.is_file():
                skipped += 1
                continue
        items.append({
            "key": f"frame_{i:06d}",
            "frame_path": str(path),
            "original_frame_index": i,
            "prompt": style.image,
            "scene_description": "",
        })

    if not items:
        result = {
            "job_name": None,
            "resumed": False,
            "model_id": model_id,
            "n_requests": 0,
            "n_skipped": skipped,
            "n_frames": len(frames),
            "input_dir": args.input_dir,
            "session_dir": args.session_dir,
        }
        print(json.dumps(result, indent=2))
        return 0

    factory = _resolve_client_factory()
    try:
        client = factory(
            use_vertexai=args.vertexai,
            project=args.project,
            location=args.location,
            credentials_path=args.credentials,
            api_key=args.api_key,
            config=config,
        )
    except TypeError:
        # Tolerate factories (e.g. test doubles) that do not accept config=.
        client = factory(
            use_vertexai=args.vertexai,
            project=args.project,
            location=args.location,
            credentials_path=args.credentials,
            api_key=args.api_key,
        )
    except Exception as e:
        print(f"error: authentication / client initialization failed: {e}", file=sys.stderr)
        return 2

    if _is_vertex_client(client):
        print(
            "error: batch submit is not supported on Vertex AI (the Batch file-upload path needs Google AI Studio). "
            "Re-run with --aistudio or remove --vertexai.",
            file=sys.stderr,
        )
        return 2

    job_name, resumed = batch_stylizer.get_or_submit_job(
        client,
        items,
        model_id,
        args.session_dir,
        temperature,
        top_p,
        top_k,
    )
    result = {
        "job_name": job_name,
        "resumed": resumed,
        "model_id": model_id,
        "n_requests": len(items),
        "n_skipped": skipped,
        "n_frames": len(frames),
        "input_dir": args.input_dir,
        "session_dir": args.session_dir,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
