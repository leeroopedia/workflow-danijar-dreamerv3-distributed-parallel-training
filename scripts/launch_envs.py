#!/usr/bin/env python3
"""
Launch remote environment workers for distributed DreamerV3 training.

Use this script to run environment processes on a separate machine from
the agent/learner. The environments connect to the actor BatchServer at
the specified address.

Usage:
    # Launch 16 train + 4 eval envs connecting to a remote actor
    python scripts/launch_envs.py \\
        --config config/default.yaml \\
        --actor-addr 10.0.0.1:5000 \\
        --logger-addr 10.0.0.1:5002

    # Launch a single environment (e.g., for debugging)
    python scripts/launch_envs.py \\
        --config config/default.yaml \\
        --actor-addr localhost:5000 \\
        --envs 1 --eval-envs 0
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
    parser.add_argument("--actor-addr", type=str, required=True,
                        help="Actor BatchServer address to connect to")
    parser.add_argument("--logger-addr", type=str, required=True,
                        help="Logger server address")
    parser.add_argument("--envs", type=int, default=None,
                        help="Number of training envs")
    parser.add_argument("--eval-envs", type=int, default=None,
                        help="Number of eval envs")
    parser.add_argument("--task", type=str, default=None,
                        help="Override task name")
    args = parser.parse_args()

    config = load_config(args.config)
    overrides = {"run": {}}
    if args.task:
        overrides["task"] = args.task
    if args.envs is not None:
        overrides["run"]["envs"] = args.envs
    if args.eval_envs is not None:
        overrides["run"]["eval_envs"] = args.eval_envs
    overrides["run"]["actor_addr"] = args.actor_addr
    overrides["run"]["logger_addr"] = args.logger_addr

    from src.orchestrator.config_loader import _deep_update
    config = _deep_update(config, overrides)
    run_args = build_run_args(config, "/tmp/env_workers")
    run_args["actor_addr"] = args.actor_addr
    run_args["logger_addr"] = args.logger_addr

    try:
        import cloudpickle
        import portal

        portal.setup(initfns=[lambda: None])

        sys.path.insert(0, str(Path(__file__).parent.parent.parent))
        from dreamerv3.main import make_env
        import elements as el

        agent_config = el.Config(config)

        from src.processes.env_worker import parallel_env

        workers = []
        make_env_bytes = cloudpickle.dumps(bind(make_env, agent_config))
        for i in range(run_args["envs"]):
            workers.append(
                portal.Process(parallel_env, make_env_bytes, i, run_args)
            )
        for i in range(run_args["envs"], run_args["envs"] + run_args["eval_envs"]):
            workers.append(
                portal.Process(parallel_env, make_env_bytes, i, run_args, True)
            )

        logger.info(
            "Launching %d train + %d eval environment workers",
            run_args["envs"],
            run_args["eval_envs"],
        )
        portal.run(workers)

    except ImportError as e:
        logger.error("Missing dependencies: %s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
