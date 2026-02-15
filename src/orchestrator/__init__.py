"""Orchestrator module: configuration loading, process spawning, and lifecycle management."""

from .config_loader import load_config, build_run_args
from .launcher import launch_distributed_training
