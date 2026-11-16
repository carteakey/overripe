"""config.yaml loading and the CLI-over-config-over-default rule."""
import logging
import os

import yaml


def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        logging.warning(f"Config file {config_path} not found. Using defaults.")
        return {}
    with open(config_path, "r") as f:
        return yaml.safe_load(f) or {}


def pick(cli_val, cfg_val, default):
    """CLI wins if the user set it, else config, else default.
    Unlike `a or b`, 0 / 0.0 count as user-provided values.
    """
    if cli_val is not None:
        return cli_val
    if cfg_val is not None:
        return cfg_val
    return default
