from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from overripe.core import batch as batch_stylizer
from overripe.core.catalog import normalize_stylizer_model
from overripe.core.inputs import list_photo_paths
from overripe.core import styles


def image_paths(input_dir: str):
    return [Path(p) for p in list_photo_paths(input_dir)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="overripe batch submit", description="Submit still frames to Gemini Batch image stylization.")
    parser.add_argument("--input-dir", "--input_dir", dest="input_dir", required=True)
    parser.add_argument("--session-dir", "--session_dir", dest="session_dir", required=True)
    parser.add_argument("--model", default="nano-banana-3")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", "--top_p", dest="top_p", type=float, default=0.95)
    parser.add_argument("--top-k", "--top_k", dest="top_k", type=int, default=40)
    parser.add_argument("--style", default=None, help="A style preset (see overripe.core.styles); default painterly.")
    parser.add_argument("--style-text", dest="style_text", default=None, help="Your own style, in words.")
    parser.add_argument("--style-file", dest="style_file", default=None, help="Your own style, from a text file.")
    parser.add_argument("--vertexai", "--use-vertex", "--use_vertex", "--enterprise", dest="vertexai", action="store_true", default=None)
    parser.add_argument("--aistudio", "--ai-studio", dest="vertexai", action="store_false")
    parser.add_argument("--api-key", "--api_key", dest="api_key", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--location", default=None)
    parser.add_argument("--credentials", default=None)
    parser.add_argument("--gcs-bucket", "--gcs_bucket", dest="gcs_bucket", default=None)
    args = parser.parse_args(argv)
    style = styles.resolve(args.style, args.style_text, args.style_file)

    load_dotenv(Path(".env"))
    model_id = normalize_stylizer_model(args.model)
    frames = image_paths(args.input_dir)
    if not frames:
        raise ValueError(f"No image frames found in {args.input_dir}")

    os.makedirs(args.session_dir, exist_ok=True)
    items = [
        {
            "key": f"frame_{i:06d}",
            "frame_path": str(path),
            "original_frame_index": i,
            "prompt": style.image,
            "scene_description": "",
        }
        for i, path in enumerate(frames)
    ]

    from overripe.core.client import get_genai_client
    client = get_genai_client(
        use_vertexai=args.vertexai,
        project=args.project,
        location=args.location,
        credentials_path=args.credentials,
        api_key=args.api_key,
    )
    job_name, resumed = batch_stylizer.get_or_submit_job(
        client,
        items,
        model_id,
        args.session_dir,
        args.temperature,
        args.top_p,
        args.top_k,
        gcs_bucket=args.gcs_bucket,
    )
    result = {
        "job_name": job_name,
        "resumed": resumed,
        "model_id": model_id,
        "n_requests": len(items),
        "input_dir": args.input_dir,
        "session_dir": args.session_dir,
    }
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
