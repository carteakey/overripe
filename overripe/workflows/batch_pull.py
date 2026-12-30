import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from overripe.core.batch import poll_batch_job, process_batch_results
from overripe.core import styles
from overripe.core.catalog import model_provider, normalize_stylizer_model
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


def _image_paths(input_dir: str):
    return [Path(p) for p in list_photo_paths(input_dir)]


# Backwards-compatible helper: earlier code swallowed unknown models and
# returned the raw string; batch pull now honours normalize_stylizer_model()
# strictly so cache slugs never diverge from batch submit.
def _resolve_model_id(raw: str) -> str:
    return normalize_stylizer_model(raw)


def _is_vertex_client(client) -> bool:
    api = getattr(client, "_api_client", None)
    return getattr(api, "vertexai", False) is True


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="overripe batch pull",
        description="Poll and pull a known Gemini Batch image-stylization job."
    )
    parser.add_argument("--config", default=None, help="Path to config file (default: config.yaml if present).")
    parser.add_argument("--job-name", "--job_name", dest="job_name", required=True)
    parser.add_argument("--input-dir", "--input_dir", dest="input_dir", required=True)
    parser.add_argument("--session-dir", "--session_dir", dest="session_dir", required=True)
    parser.add_argument("--model", "--model-id", "--model_id", "--stylizer-model", "--stylizer_model", dest="model_id", default=None)
    parser.add_argument("--poll", action="store_true")
    parser.add_argument("--poll-interval", "--poll_interval", dest="poll_interval", type=int, default=30)
    parser.add_argument("--max-wait-hours", "--max_wait_hours", dest="max_wait_hours", type=float, default=24.0)
    parser.add_argument("--style", default=None, help="A style preset (see overripe.core.styles); default painterly.")
    parser.add_argument("--style-text", dest="style_text", default=None, help="Your own style, in words.")
    parser.add_argument("--style-file", dest="style_file", default=None, help="Your own style, from a text file.")
    parser.add_argument("--output-dir", "--output_dir", "--output", "-o", dest="output_dir", default=None,
                        help="Directory for stylized outputs (default: <session-dir>/stylized_frames).")
    parser.add_argument("--cache-dir", "--cache_dir", dest="cache_dir", default=None,
                        help="Per-style cache directory override (default: <cache>/stylized/<style slug>).")
    parser.add_argument("--vertexai", "--use-vertex", "--use_vertex", "--enterprise", dest="vertexai", action="store_true", default=None)
    parser.add_argument("--aistudio", "--ai-studio", dest="vertexai", action="store_false")
    parser.add_argument("--api-key", "--api_key", dest="api_key", default=None)
    parser.add_argument("--project", default=None)
    parser.add_argument("--location", default=None)
    parser.add_argument("--credentials", default=None)
    return parser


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

    raw_model = pick(args.model_id, stylizer_cfg.get("name"), None)
    if not raw_model:
        print("error: --model is required (or set models.stylizer.name in config.yaml)", file=sys.stderr)
        return 2
    try:
        model_id = _resolve_model_id(str(raw_model))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if model_provider(model_id) != "google":
        print(
            f"error: batch pull only supports Google models; {model_id!r} is a "
            f"{model_provider(model_id)} model.",
            file=sys.stderr,
        )
        return 2

    if args.vertexai is True:
        print(
            "error: batch pull is not supported on Vertex AI (Batch file upload needs Google AI Studio). "
            "Re-run with --aistudio or remove --vertexai.",
            file=sys.stderr,
        )
        return 2

    load_dotenv()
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
            "error: batch pull is not supported on Vertex AI (Batch file upload needs Google AI Studio). "
            "Re-run with --aistudio or remove --vertexai.",
            file=sys.stderr,
        )
        return 2

    frames = _image_paths(args.input_dir)
    if not frames:
        print(f"No images found in {args.input_dir}", file=sys.stderr)
        return 2

    session_dir = Path(args.session_dir)
    output_dir = Path(args.output_dir) if args.output_dir else session_dir / "stylized_frames"
    cache_dir = Path(args.cache_dir) if args.cache_dir else Path(resolve_cache_base()) / "stylized" / style.slug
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

    if args.poll:
        job = poll_batch_job(
            client,
            args.job_name,
            session_dir=args.session_dir,
            poll_interval=args.poll_interval,
            max_wait_hours=args.max_wait_hours,
        )
    else:
        job = client.batches.get(name=args.job_name)
        state = job.state.name if hasattr(job.state, "name") else str(job.state)
        if state != "JOB_STATE_SUCCEEDED":
            print(f"{args.job_name} is {state}; not pulling yet.")
            return 1

    results = process_batch_results(
        client,
        job,
        items,
        output_dir=str(output_dir),
        cache_dir=str(cache_dir),
        model_id=model_id,
    )
    print(f"Pulled {len(results)}/{len(items)} results into {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
