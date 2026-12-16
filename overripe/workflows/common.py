"""What every workflow shares: the flags for config, backend, models and style, and turning them into a client,
a model rotation, a style, a per-style cache folder and a cost meter."""
from __future__ import annotations

import argparse
import logging
import os
import re
import sys
from dataclasses import dataclass
from typing import List

from dotenv import load_dotenv

from overripe.core import styles
from overripe.core.catalog import (
    model_label,
    model_provider,
    normalize_stylizer_model,
    normalize_stylizer_models,
    rotation_signature,
)
from overripe.core.client import get_genai_client
from overripe.core.config import load_config, pick
from overripe.core.models import QuotaExceededError, UsageMetrics

CACHE_BASE = os.path.join("data", "cache")
OUTPUT_BASE = os.path.join("data", "output")


def resolve_cache_base() -> str:
    """Resolve the cache root: OVERRIPE_CACHE_DIR, else ./data/cache inside a repo checkout, else ~/.cache/overripe."""
    env_dir = os.getenv("OVERRIPE_CACHE_DIR")
    if env_dir:
        return os.path.expanduser(env_dir)
    if os.path.isdir("data") or os.path.isfile("config.yaml"):
        return CACHE_BASE
    xdg_cache = os.getenv("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(xdg_cache, "overripe")


def get_slug(path: str) -> str:
    """A filename-safe slug from a file or folder name."""
    name = os.path.basename(os.path.normpath(path)).split(".")[0]
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def setup_logging(verbose: bool) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", default=None, help="Path to config file (default: config.yaml if present).")
    parser.add_argument("--session-id", "--session_id", dest="session_id", default=None,
                        help="Session ID to resume, or to name the output folder.")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose debug logging.")

    s = parser.add_argument_group("style")
    s.add_argument("--style", default=None, help=f"A preset: {', '.join(sorted(styles.PRESETS))} (default {styles.DEFAULT}).")
    s.add_argument("--style-text", dest="style_text", default=None, help="Your own style, in words.")
    s.add_argument("--style-file", dest="style_file", default=None, help="Your own style, from a text file.")
    s.add_argument("--describe", dest="describe", action="store_true", default=None,
                   help="Generate a one-line scene description per photo/scene (default).")
    s.add_argument("--no-describe", "--no_describe", dest="describe", action="store_false",
                   help="Skip Flash-Lite scene descriptions before stylizing.")

    m = parser.add_argument_group("models")
    m.add_argument("--stylizer-model", "--stylizer_model", dest="stylizer_model", default=None,
                   help="Single stylizer model or alias: nano-banana-3 (nb3, nb3-2k, nb3-4k), flash, pro, pro-2k.")
    m.add_argument("--stylizer-models", "--stylizer_models", dest="stylizer_models", default=None,
                   help="Comma-separated rotation. Example: nano-banana-3,flash,pro-2k")
    m.add_argument("--temperature", type=float, help="Temperature for the stylizer model.")
    m.add_argument("--top-p", "--top_p", dest="top_p", type=float, help="Top_p for the stylizer model.")
    m.add_argument("--top-k", "--top_k", dest="top_k", type=int, help="Top_k for the stylizer model.")
    m.add_argument("--batch", action="store_true", help="Restyle through the Gemini Batch API (50%% cost, async, 24h SLO).")

    g = parser.add_argument_group("backend (Google AI Studio by default)")
    g.add_argument("--vertexai", "--use-vertex", "--use_vertex", "--enterprise", dest="vertexai", action="store_true", default=None,
                   help="Use Google Cloud Vertex AI instead of Google AI Studio.")
    g.add_argument("--aistudio", "--ai-studio", dest="vertexai", action="store_false",
                   help="Force Google AI Studio (Gemini Developer API) even if Vertex AI is configured.")
    g.add_argument("--api-key", "--api_key", dest="api_key", default=None,
                   help="Direct Google AI Studio API key (overrides GEMINI_API_KEY / GOOGLE_API_KEY).")
    g.add_argument("--project", default=None, help="Google Cloud project ID (Vertex AI).")
    g.add_argument("--location", default=None, help="Google Cloud region (default: us-central1; NB3 auto-routes to global).")
    g.add_argument("--credentials", default=None, help="Path to a service account JSON key.")
    g.add_argument("--gcs-bucket", "--gcs_bucket", dest="gcs_bucket", default=None,
                   help="GCS bucket for Vertex AI batch jobs (default: OVERRIPE_GCS_BUCKET or overripe-batch-<project>).")
    g.add_argument("--max-budget-usd", "--max_budget_usd", dest="max_budget_usd", type=float, default=None,
                   help="Abort before calling the API if estimated uncached image spend exceeds this USD cap.")


@dataclass
class Setup:
    config: dict
    client: object
    model_ids: List[str]
    model_tier: str
    style: styles.Style
    metrics: UsageMetrics
    cache_dir: str          # <cache_base>/stylized/<style slug>
    temperature: float
    top_p: float
    top_k: int
    batch: bool
    batch_poll_interval: int
    batch_max_wait_hours: float
    max_workers: int
    describe: bool = True
    gcs_bucket: str | None = None
    max_budget_usd: float | None = None


def setup(args: argparse.Namespace, parser: argparse.ArgumentParser) -> Setup:
    """Config, keys, client, models and style from the parsed flags. Exits with a message when something is missing."""
    setup_logging(args.verbose)
    config_path = args.config or "config.yaml"
    config = load_config(config_path, warn_missing=args.config is not None)
    proc = config.get("processing", {})
    stylizer_cfg = config.get("models", {}).get("stylizer", {})

    try:
        style = styles.resolve(args.style or config.get("style"), args.style_text, args.style_file)
    except (ValueError, OSError) as e:
        parser.error(str(e))

    load_dotenv()
    try:
        client = get_genai_client(use_vertexai=args.vertexai, project=args.project, location=args.location,
                                  credentials_path=args.credentials, api_key=args.api_key, config=config)
    except Exception as e:
        sys.exit(f"Authentication / client initialization failed: {e}")

    # A rotation spreads image requests across model-specific daily buckets; a single model keeps the old behaviour.
    cfg_rotation = stylizer_cfg.get("rotation") or stylizer_cfg.get("models")
    try:
        if args.stylizer_models:
            model_ids = normalize_stylizer_models([args.stylizer_models])
        elif args.stylizer_model:
            model_ids = [normalize_stylizer_model(args.stylizer_model)]
        elif cfg_rotation:
            model_ids = normalize_stylizer_models(cfg_rotation)
        else:
            model_ids = [normalize_stylizer_model(stylizer_cfg.get("name", "flash"))]
    except ValueError as e:
        parser.error(str(e))
    logging.info("Stylizer model rotation: " + ", ".join(f"{model_label(m)} ({m})" for m in model_ids))
    logging.info(f"Style: {style.name}")
    if any(model_provider(m) == "openai" for m in model_ids) and not os.getenv("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set, but the stylizer rotation includes an OpenAI model.")

    api = getattr(client, "_api_client", None)
    backend = (f"Google Cloud Vertex AI (Project: {getattr(api, 'project', 'default')})"
               if getattr(api, "vertexai", False) else "Google AI Studio")
    model_tier = rotation_signature(model_ids)
    cache_dir = os.path.join(resolve_cache_base(), "stylized", style.slug)
    os.makedirs(cache_dir, exist_ok=True)
    return Setup(
        config=config, client=client, model_ids=model_ids, model_tier=model_tier, style=style,
        metrics=UsageMetrics(model_tier=model_tier, backend=backend), cache_dir=cache_dir,
        temperature=pick(args.temperature, stylizer_cfg.get("temperature"), 0.7),
        top_p=pick(args.top_p, stylizer_cfg.get("top_p"), 0.95),
        top_k=pick(args.top_k, stylizer_cfg.get("top_k"), 40),
        # store_true flags: either the CLI or the config can turn them on
        batch=args.batch or bool(proc.get("batch_enabled", False)),
        batch_poll_interval=int(proc.get("batch_poll_interval", 30)),
        batch_max_wait_hours=float(proc.get("batch_max_wait_hours", 24.0)),
        max_workers=proc.get("max_workers", 4),
        describe=bool(pick(args.describe, proc.get("describe"), True)),
        gcs_bucket=pick(args.gcs_bucket, config.get("google_cloud", {}).get("gcs_bucket"), None),
        max_budget_usd=pick(args.max_budget_usd, proc.get("max_budget_usd"), None),
    )


def run_guarded(fn) -> None:
    """Run a workflow; on a daily quota stop, print the resume hint and the costs so far instead of a traceback."""
    try:
        fn()
    except QuotaExceededError as e:
        logging.error(f"Daily quota exhausted: {e}. Partial state is saved in data/output/<session_id>/; "
                      "rerun with the same --session_id after the quota resets to resume.")
        metrics = getattr(e, "metrics_snapshot", None)
        if metrics is not None:
            print(metrics)
        sys.exit(2)
