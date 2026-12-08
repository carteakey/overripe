"""config.yaml loading, atomic JSON persistence, and the CLI-over-config-over-default rule."""
import json
import logging
import os
import tempfile

import yaml


def load_config(config_path: str, *, warn_missing: bool = True) -> dict:
    if not os.path.exists(config_path):
        if warn_missing:
            logging.warning(f"Config file {config_path} not found. Using defaults.")
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def atomic_write_json(path: str, payload) -> None:
    """Write JSON via a sibling temp file so an interrupted write never truncates state."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        dir=parent or ".",
        prefix=f".{os.path.basename(path)}.",
        suffix=".tmp",
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp_path, path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def pick(cli_val, cfg_val, default):
    """CLI wins if the user set it, else config, else default.
    Unlike `a or b`, 0 / 0.0 count as user-provided values.
    """
    if cli_val is not None:
        return cli_val
    if cfg_val is not None:
        return cfg_val
    return default
