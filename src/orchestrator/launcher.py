"""
Process launcher for distributed DreamerV3 training.

Orchestrates the spawning of all process roles (agent, replay, logger,
environments) using the Portal framework. Handles address auto-assignment,
factory function serialization, and process lifecycle management.

Source reference: embodied/run/parallel.py:L15-59 (combined function)
"""

import logging
from typing import Any, Callable, Dict

import cloudpickle
import portal

from ..processes.agent_host import parallel_agent
from ..processes.replay_server import parallel_replay
from ..processes.logger_server import parallel_logger
from ..processes.env_worker import parallel_env

logger = logging.getLogger(__name__)


def launch_distributed_training(
    make_agent: Callable,
    make_replay_train: Callable,
    make_replay_eval: Callable,
    make_env_train: Callable,
    make_env_eval: Callable,
    make_stream: Callable,
    make_logger: Callable,
    args: Dict[str, Any],
) -> None:
    """Launch the full distributed training pipeline.

    This is the main entry point for distributed training. It:

    1. Resolves network addresses (auto-assigns free ports where needed).
    2. Serializes all factory functions with cloudpickle for cross-process use.
    3. Spawns processes for each role: agent (actor + learner), logger,
       replay server, and per-environment workers.
    4. Blocks until all processes complete or one raises an error.

    Args:
        make_agent: Factory that returns an initialized DreamerV3 agent.
        make_replay_train: Factory that returns the training replay buffer.
        make_replay_eval: Factory that returns the evaluation replay buffer.
        make_env_train: Factory ``(index) -> Env`` for training environments.
        make_env_eval: Factory ``(index) -> Env`` for evaluation environments.
        make_stream: Factory ``(replay, mode) -> Stream`` for data iterators.
        make_logger: Factory that returns a configured logger.
        args: Run-time arguments dictionary (from ``build_run_args``).

    Raises:
        RuntimeError: If a worker process terminates with an error.
    """
    # --- Step 1: Resolve network addresses ---
    args = _resolve_addresses(args)
    logger.info(
        "Resolved addresses: actor=%s  replay=%s  logger=%s",
        args["actor_addr"],
        args["replay_addr"],
        args["logger_addr"],
    )

    # --- Step 2: Auto-set actor batch size ---
    if args["actor_batch"] <= 0:
        args["actor_batch"] = max(1, args["envs"] // 2)
    assert args["actor_batch"] <= args["envs"], (
        f"actor_batch ({args['actor_batch']}) must be <= envs ({args['envs']})"
    )

    # --- Step 3: Serialize factory functions ---
    serialized = {
        "make_agent": cloudpickle.dumps(make_agent),
        "make_replay_train": cloudpickle.dumps(make_replay_train),
        "make_replay_eval": cloudpickle.dumps(make_replay_eval),
        "make_env_train": cloudpickle.dumps(make_env_train),
        "make_env_eval": cloudpickle.dumps(make_env_eval),
        "make_stream": cloudpickle.dumps(make_stream),
        "make_logger": cloudpickle.dumps(make_logger),
    }

    # --- Step 4: Spawn worker processes ---
    workers = []

    # Agent process (contains actor + learner threads)
    if args["agent_process"]:
        workers.append(
            portal.Process(parallel_agent, serialized["make_agent"], args)
        )
    else:
        workers.append(
            portal.Thread(parallel_agent, serialized["make_agent"], args)
        )
    logger.info(
        "Agent will run as %s",
        "Process" if args["agent_process"] else "Thread",
    )

    # Logger process
    workers.append(
        portal.Process(parallel_logger, serialized["make_logger"], args)
    )

    # Environment processes
    if not args["remote_envs"]:
        for i in range(args["envs"]):
            workers.append(
                portal.Process(parallel_env, serialized["make_env_train"], i, args)
            )
        for i in range(args["envs"], args["envs"] + args["eval_envs"]):
            workers.append(
                portal.Process(
                    parallel_env, serialized["make_env_eval"], i, args, True
                )
            )
        logger.info(
            "Spawning %d train + %d eval environment processes",
            args["envs"],
            args["eval_envs"],
        )

    # Replay process
    if not args["remote_replay"]:
        workers.append(
            portal.Process(
                parallel_replay,
                serialized["make_replay_train"],
                serialized["make_replay_eval"],
                serialized["make_stream"],
                args,
            )
        )
        logger.info("Spawning local replay process")

    logger.info("Starting %d workers via portal.run()", len(workers))
    portal.run(workers)


def _resolve_addresses(args: Dict[str, Any]) -> Dict[str, Any]:
    """Replace ``{auto}`` placeholders with free TCP ports."""
    args = args.copy()
    for key in ("actor_addr", "replay_addr", "logger_addr"):
        if "{auto}" in args[key]:
            args[key] = args[key].format(auto=portal.free_port())
    return args
