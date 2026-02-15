#!/usr/bin/env python3
"""
Launch distributed parallel DreamerV3 training.

Spawns separate processes for the actor (policy inference), learner (gradient
updates), replay buffer server, logger, and per-environment workers. All
processes communicate via Portal RPC.

Usage:
    # Basic launch with default config
    python scripts/train_distributed.py --config config/default.yaml

    # Override environment and number of workers
    python scripts/train_distributed.py \\
        --config config/default.yaml \\
        --task atari_pong \\
        --envs 8 \\
        --eval-envs 2

    # Multi-machine: specify addresses explicitly
    python scripts/train_distributed.py \\
        --config config/default.yaml \\
        --actor-addr 10.0.0.1:5000 \\
        --replay-addr 10.0.0.2:5001 \\
        --logger-addr 10.0.0.1:5002

    # Resume from checkpoint
    python scripts/train_distributed.py \\
        --config config/default.yaml \\
        --logdir /path/to/existing/logdir
"""

import argparse
import logging
import os
import sys
from functools import partial as bind
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.orchestrator.config_loader import load_config, build_run_args

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/default.yaml",
        help="Path to YAML configuration file (default: config/default.yaml)",
    )
    parser.add_argument(
        "--logdir",
        type=str,
        default=None,
        help="Log/checkpoint directory (default: logs/<task>/<timestamp>)",
    )
    parser.add_argument(
        "--task",
        type=str,
        default=None,
        help="Override task (e.g., atari_pong, dmc_walker_walk)",
    )
    parser.add_argument(
        "--envs",
        type=int,
        default=None,
        help="Number of parallel training environments",
    )
    parser.add_argument(
        "--eval-envs",
        type=int,
        default=None,
        help="Number of parallel evaluation environments",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=None,
        help="Gradient steps per environment step",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Training batch size",
    )
    parser.add_argument(
        "--actor-addr",
        type=str,
        default=None,
        help="Actor server address (e.g., localhost:5000)",
    )
    parser.add_argument(
        "--replay-addr",
        type=str,
        default=None,
        help="Replay server address",
    )
    parser.add_argument(
        "--logger-addr",
        type=str,
        default=None,
        help="Logger server address",
    )
    parser.add_argument(
        "--agent-process",
        action="store_true",
        default=None,
        help="Run agent in a separate OS process (for memory isolation)",
    )
    parser.add_argument(
        "--from-checkpoint",
        type=str,
        default=None,
        help="Path to pretrained checkpoint for fine-tuning",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Apply CLI overrides
    overrides = {}
    if args.task is not None:
        overrides["task"] = args.task
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    run_overrides = {}
    if args.envs is not None:
        run_overrides["envs"] = args.envs
    if args.eval_envs is not None:
        run_overrides["eval_envs"] = args.eval_envs
    if args.train_ratio is not None:
        run_overrides["train_ratio"] = args.train_ratio
    if args.actor_addr is not None:
        run_overrides["actor_addr"] = args.actor_addr
    if args.replay_addr is not None:
        run_overrides["replay_addr"] = args.replay_addr
    if args.logger_addr is not None:
        run_overrides["logger_addr"] = args.logger_addr
    if args.agent_process is not None:
        run_overrides["agent_process"] = args.agent_process
    if args.from_checkpoint is not None:
        run_overrides["from_checkpoint"] = args.from_checkpoint
    if run_overrides:
        overrides["run"] = run_overrides
    if overrides:
        from src.orchestrator.config_loader import _deep_update
        config = _deep_update(config, overrides)

    # Resolve logdir
    if args.logdir:
        logdir = args.logdir
    else:
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        logdir = str(Path("logs") / config.get("task", "default") / timestamp)
    os.makedirs(logdir, exist_ok=True)

    # Build run arguments
    run_args = build_run_args(config, logdir)

    logger.info("Task: %s", config.get("task", "N/A"))
    logger.info("Logdir: %s", logdir)
    logger.info("Training envs: %d, Eval envs: %d", run_args["envs"], run_args["eval_envs"])
    logger.info("Batch size: %d, Train ratio: %.1f", run_args["batch_size"], run_args["train_ratio"])

    # --- Import DreamerV3 and construct factories ---
    # NOTE: The actual DreamerV3 agent, environment, and replay construction
    # requires the full dreamerv3 package with JAX, embodied, elements, etc.
    # The factories below demonstrate the intended wiring. In production,
    # these would call the actual dreamerv3 make_* functions.
    try:
        import elements as el
        import embodied
        import portal

        # Setup Portal
        portal.setup(
            errfile=os.path.join(logdir, "error"),
            initfns=[lambda: None],
        )

        # Import DreamerV3 factories
        # These assume the dreamerv3 package is importable
        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        from dreamerv3.main import make_agent, make_env, make_replay, make_stream, make_logger

        agent_config = el.Config(config)
        from src.orchestrator.launcher import launch_distributed_training

        launch_distributed_training(
            make_agent=bind(make_agent, agent_config),
            make_replay_train=bind(make_replay, agent_config, "replay"),
            make_replay_eval=bind(make_replay, agent_config, "replay_eval", "eval"),
            make_env_train=bind(make_env, agent_config),
            make_env_eval=bind(make_env, agent_config),
            make_stream=bind(make_stream, agent_config),
            make_logger=bind(make_logger, agent_config),
            args=run_args,
        )

    except ImportError as e:
        logger.error(
            "Could not import required packages: %s\n"
            "Distributed training requires: dreamerv3, elements, embodied, "
            "portal, jax, ninjax, cloudpickle.\n"
            "Install with: pip install -r requirements.txt",
            e,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
