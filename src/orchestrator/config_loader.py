"""
Configuration loading and argument construction for distributed training.

Reads YAML configuration files, merges CLI overrides, and constructs the
run-time arguments structure consumed by each process in the distributed
training pipeline.

Source reference: dreamerv3/main.py (config loading and args construction)
"""

import logging
from pathlib import Path
from typing import Any, Dict, Optional

import ruamel.yaml as yaml

logger = logging.getLogger(__name__)


def load_config(
    config_path: str,
    overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Load training configuration from a YAML file with optional overrides.

    Args:
        config_path: Path to the YAML configuration file.
        overrides: Dictionary of key-value pairs to override in the config.

    Returns:
        Merged configuration dictionary.

    Raises:
        FileNotFoundError: If the config file does not exist.
        ValueError: If the config file is malformed.
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    loader = yaml.YAML(typ="safe")
    with open(config_path, "r") as f:
        config = loader.load(f)

    if config is None:
        raise ValueError(f"Config file is empty or malformed: {config_path}")

    if overrides:
        config = _deep_update(config, overrides)

    logger.info("Loaded configuration from %s", config_path)
    return config


def build_run_args(config: Dict[str, Any], logdir: str) -> Dict[str, Any]:
    """Extract and flatten the run-time arguments needed by all processes.

    Combines the top-level training parameters with the nested ``run`` section
    into a single flat dictionary that each process function can consume.

    Args:
        config: Full merged configuration dictionary.
        logdir: Path to the log/checkpoint directory.

    Returns:
        Flat arguments dictionary with keys consumed by process functions.
    """
    run = config.get("run", {})
    args = {
        # Identifiers
        "logdir": logdir,
        # Training dimensions
        "batch_size": config["batch_size"],
        "batch_length": config["batch_length"],
        "report_length": config.get("report_length", 32),
        "consec_train": config.get("consec_train", 1),
        "consec_report": config.get("consec_report", 1),
        "replay_context": config.get("replay_context", 1),
        # Run schedule
        "steps": int(float(run.get("steps", 1e10))),
        "duration": int(float(run.get("duration", 0))),
        "train_ratio": float(run.get("train_ratio", 32.0)),
        "log_every": float(run.get("log_every", 120)),
        "report_every": float(run.get("report_every", 300)),
        "save_every": float(run.get("save_every", 900)),
        "envs": int(run.get("envs", 16)),
        "eval_envs": int(run.get("eval_envs", 4)),
        "eval_eps": int(run.get("eval_eps", 1)),
        "report_batches": int(run.get("report_batches", 1)),
        "from_checkpoint": run.get("from_checkpoint", ""),
        "from_checkpoint_regex": run.get("from_checkpoint_regex", ""),
        "episode_timeout": float(run.get("episode_timeout", 180)),
        # Distributed addresses
        "actor_addr": run.get("actor_addr", "localhost:{auto}"),
        "replay_addr": run.get("replay_addr", "localhost:{auto}"),
        "logger_addr": run.get("logger_addr", "localhost:{auto}"),
        "actor_batch": int(run.get("actor_batch", -1)),
        "actor_threads": int(run.get("actor_threads", 1)),
        "agent_process": bool(run.get("agent_process", False)),
        "remote_replay": bool(run.get("remote_replay", False)),
        "remote_envs": bool(run.get("remote_envs", False)),
        # Monitoring
        "usage": run.get("usage", {"psutil": True, "nvsmi": True}),
        "debug": bool(run.get("debug", True)),
    }
    return args


def _deep_update(base: Dict, updates: Dict) -> Dict:
    """Recursively merge *updates* into *base*, returning a new dict."""
    result = base.copy()
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_update(result[key], value)
        else:
            result[key] = value
    return result
