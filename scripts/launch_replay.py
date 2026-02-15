#!/usr/bin/env python3
"""
Launch a standalone replay buffer server for distributed DreamerV3 training.

Use this script to run the replay process on a dedicated machine with
large memory capacity, separate from the agent and environment workers.

Usage:
    python scripts/launch_replay.py \\
        --config config/default.yaml \\
        --replay-addr 0.0.0.0:5001 \\
        --logger-addr 10.0.0.1:5002 \\
        --logdir /data/replay_checkpoints
"""

import argparse
import logging
import sys
from functools import partial as bind
from pathlib import Path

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
    parser.add_argument("--config", type=str, default="config/default.yaml")
    parser.add_argument("--replay-addr", type=str, required=True,
                        help="Address to serve the replay RPC on")
    parser.add_argument("--logger-addr", type=str, required=True,
                        help="Logger server address")
    parser.add_argument("--logdir", type=str, required=True,
                        help="Directory for replay checkpoints")
    args = parser.parse_args()

    config = load_config(args.config)
    run_args = build_run_args(config, args.logdir)
    run_args["replay_addr"] = args.replay_addr
    run_args["logger_addr"] = args.logger_addr

    try:
        import portal

        portal.setup(initfns=[lambda: None])

        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        from dreamerv3.main import make_replay, make_stream
        import elements as el

        agent_config = el.Config(config)

        from src.processes.replay_server import parallel_replay

        logger.info("Starting replay server on %s", args.replay_addr)
        parallel_replay(
            make_replay_train=bind(make_replay, agent_config, "replay"),
            make_replay_eval=bind(make_replay, agent_config, "replay_eval", "eval"),
            make_stream=bind(make_stream, agent_config),
            args=run_args,
        )

    except ImportError as e:
        logger.error("Missing dependencies: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
