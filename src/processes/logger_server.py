"""
Logger process: centralized metrics aggregation and writing.

Receives metrics from all other processes (actor, learner, replay) via RPC,
reconstructs episode statistics from per-step transitions, and periodically
writes aggregated metrics to configured logging backends.

Source reference: embodied/run/parallel.py:L317-413 (parallel_logger)
"""

import collections
import logging
import time
from typing import Any, Callable, Dict, Union

import cloudpickle
import elements
import embodied
import numpy as np
import portal

logger = logging.getLogger(__name__)


@elements.timer.section("logger")
def parallel_logger(
    make_logger: Union[bytes, Callable],
    args: Dict[str, Any],
) -> None:
    """Run the centralized logger process.

    The logger process:
    1. Constructs a logger with configured backends (JSONL, TensorBoard, etc.).
    2. Starts an RPC server with two endpoints:

       - ``add(metrics)``: Directly add pre-aggregated metrics (from learner,
         replay, env workers).
       - ``tran(trans)``: Process individual transitions to reconstruct episode
         statistics (scores, lengths, reward distributions).

    3. Periodically flushes aggregated metrics to all logger outputs.
    4. Drops stale episode statistics when an environment stops reporting.

    Args:
        make_logger: Factory that returns a configured ``elements.Logger``.
        args: Run-time arguments.
    """
    if isinstance(make_logger, bytes):
        make_logger = cloudpickle.loads(make_logger)

    log = make_logger()
    should_log = _make_local_clock(args["log_every"])

    usage_args = args["usage"].copy() if isinstance(args["usage"], dict) else dict(args["usage"])
    usage_args["nvsmi"] = False
    usage = elements.Usage(**usage_args)

    # Checkpoint for the global step counter
    active = elements.Counter()
    should_save = _make_local_clock(args["save_every"])
    cp = elements.Checkpoint(elements.Path(args["logdir"]) / "ckpt/logger")
    cp.step = log.step
    cp.load_or_save()

    # Episode tracking structures
    parallel_agg = elements.Agg()
    epstats = elements.Agg()
    episodes: Dict[int, elements.Agg] = collections.defaultdict(elements.Agg)
    updated: Dict[int, float] = collections.defaultdict(lambda: None)
    dones: Dict[int, bool] = collections.defaultdict(lambda: True)

    @elements.timer.section("addfn")
    def addfn(metrics: Dict[str, Any]) -> None:
        """RPC handler: add pre-aggregated metrics."""
        active.increment()
        log.add(metrics)

    @elements.timer.section("tranfn")
    def tranfn(trans: Dict[str, np.ndarray]) -> None:
        """RPC handler: process a batch of transitions for episode tracking."""
        active.increment()
        now = time.time()
        envid = trans.pop("envid")
        log.step.increment((~trans["is_eval"]).sum())
        parallel_agg.add("ep_starts", trans["is_first"].sum(), agg="sum")
        parallel_agg.add("ep_ends", trans["is_last"].sum(), agg="sum")

        for i, addr in enumerate(envid):
            tran = {k: v[i] for k, v in trans.items()}
            updated[addr] = now
            episode = episodes[addr]

            if tran["is_first"]:
                episode.reset()
                parallel_agg.add(
                    "ep_abandoned", int(not dones[addr]), agg="sum"
                )
            dones[addr] = tran["is_last"]

            episode.add("score", tran["reward"], agg="sum")
            episode.add("length", 1, agg="sum")
            episode.add("rewards", tran["reward"], agg="stack")

            # Track images and log keys for the first active episode
            first_addr = next(iter(episodes.keys()))
            for key, value in tran.items():
                if value.dtype == np.uint8 and value.ndim == 3:
                    if addr == first_addr:
                        episode.add(f"policy_{key}", value, agg="stack")
                elif key.startswith("log/"):
                    assert value.ndim == 0, (key, value.shape, value.dtype)
                    episode.add(key + "/avg", value, agg="avg")
                    episode.add(key + "/max", value, agg="max")
                    episode.add(key + "/sum", value, agg="sum")

            if tran["is_last"]:
                result = episode.result()
                log.add(
                    {
                        "score": result.pop("score"),
                        "length": result.pop("length") - 1,
                    },
                    prefix="episode",
                )
                rew = result.pop("rewards")
                if len(rew) > 1:
                    result["reward_rate"] = (
                        np.abs(rew[1:] - rew[:-1]) >= 0.01
                    ).mean()
                epstats.add(result)

        # Drop stale episodes
        for addr, last in list(updated.items()):
            if now - last >= args["episode_timeout"]:
                logger.warning(
                    "Dropping episode statistics for env %s (timeout)", addr
                )
                del episodes[addr]
                del updated[addr]

    # --- Start RPC server ---
    server = portal.Server(args["logger_addr"], "Logger")
    server.bind("add", addfn)
    server.bind("tran", tranfn)
    server.start(block=False)
    logger.info("Logger server started on %s", args["logger_addr"])

    last_step = int(log.step)
    while True:
        time.sleep(1)
        if should_log() and active > 0:
            active.reset()
            with elements.timer.section("metrics"):
                log.add({"timer/logger": elements.timer.stats()["summary"]})
                log.add(parallel_agg.result(), prefix="parallel")
                log.add(epstats.result(), prefix="epstats")
                log.add(usage.stats(), prefix="usage/logger")
                log.add(server.stats(), prefix="server/logger")
            if log.step == last_step:
                continue
            log.write()
            last_step = int(log.step)
        if should_save():
            cp.save()


def _make_local_clock(every: float):
    """Create a simple wall-clock based scheduler."""
    state = {"prev": None, "every": every}

    def should():
        if state["every"] <= 0:
            return state["every"] < 0
        now = time.time()
        if state["prev"] is None:
            state["prev"] = now
            return False
        if now >= state["prev"] + state["every"]:
            state["prev"] = now
            return True
        return False

    return should
