import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from overripe.core.batch import _client_for_job, poll_batch_job, process_batch_results
from overripe.core.catalog import normalize_stylizer_model
from overripe.core.inputs import list_photo_paths
from overripe.core.models import UsageMetrics
from overripe.core import styles
from overripe.workflows.common import resolve_cache_base


def _image_paths(input_dir: str):
    return [Path(p) for p in list_photo_paths(input_dir)]


def _resolve_model_id(raw: str) -> str:
    try:
        return normalize_stylizer_model(raw)
    except ValueError:
        return raw.strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="overripe batch pull",
        description="Poll and pull a known Gemini Batch image-stylization job."
    )
    parser.add_argument("--job-name", "--job_name", dest="job_name", required=True)
    parser.add_argument("--input-dir", "--input_dir", dest="input_dir", required=True)
    parser.add_argument("--session-dir", "--session_dir", dest="session_dir", required=True)
    parser.add_argument("--model", "--model-id", "--model_id", dest="model_id", required=True)
    parser.add_argument("--poll", action="store_true")
    parser.add_argument("--poll-interval", "--poll_interval", dest="poll_interval", type=int, default=30)
    parser.add_argument("--max-wait-hours", "--max_wait_hours", dest="max_wait_hours", type=float, default=24.0)
    parser.add_argument("--style", default=None, help="A style preset (see overripe.core.styles); default painterly.")
    parser.add_argument("--style-text", dest="style_text", default=None, help="Your own style, in words.")
    parser.add_argument("--style-file", dest="style_file", default=None, help="Your own style, from a text file.")
    parser.add_argument("--vertexai", "--use-vertex", "--use_vertex", "--enterprise", dest="vertexai", action="store_true", default=None)
    parser.add_argument("--aistudio", "--ai-studio", dest="vertexai", action="store_false")
    parser.add_argument("--api-key", "--api_key", dest="api_key", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--location", default=None)
    parser.add_argument("--credentials", default=None)
    args = parser.parse_args(argv)
    style = styles.resolve(args.style, args.style_text, args.style_file)

    load_dotenv(Path(".env"))
    from overripe.core.client import get_genai_client
    client = get_genai_client(
        use_vertexai=args.vertexai,
        project=args.project,
        location=args.location,
        credentials_path=args.credentials,
        api_key=args.api_key,
    )

    frames = _image_paths(args.input_dir)
    if not frames:
        print(f"No images found in {args.input_dir}", file=sys.stderr)
        return 2

    session_dir = Path(args.session_dir)
    output_dir = session_dir / "stylized_frames"
    cache_dir = Path(resolve_cache_base()) / "stylized" / style.slug
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(cache_dir, exist_ok=True)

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

    model_id = _resolve_model_id(args.model_id)
    if args.poll:
        job = poll_batch_job(
            client,
            args.job_name,
            session_dir=args.session_dir,
            poll_interval=args.poll_interval,
            max_wait_hours=args.max_wait_hours,
            model_id=model_id,
        )
    else:
        poll_client = _client_for_job(client, args.job_name, model_id=model_id)
        job = poll_client.batches.get(name=args.job_name)
        state = job.state.name if hasattr(job.state, "name") else str(job.state)
        if state not in ("JOB_STATE_SUCCEEDED", "JOB_STATE_PARTIALLY_SUCCEEDED"):
            print(f"{args.job_name} is {state}; not pulling yet.")
            return 1

    metrics = UsageMetrics(model_tier=model_id)
    results = process_batch_results(
        client,
        job,
        items,
        output_dir=str(output_dir),
        cache_dir=str(cache_dir),
        model_id=model_id,
        metrics=metrics,
    )
    for _ in results:
        metrics.add_image(model_id, is_batch=True)
    metrics.record_to_ledger(
        session_id=os.path.basename(os.path.normpath(args.session_dir)),
        workflow="batch_pull",
        style=style.name,
    )
    print(f"Pulled {len(results)}/{len(items)} results into {output_dir}")
    print(metrics)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
