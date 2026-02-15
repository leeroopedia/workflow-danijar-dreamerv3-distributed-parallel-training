"""
Environment worker process: independent env step loop.

Each environment runs as its own OS process, stepping the environment,
sending observations to the actor via RPC, and receiving actions back.
Handles disconnections gracefully by reconnecting and resetting.

Source reference: embodied/run/parallel.py:L416-473 (parallel_env)
"""

import logging
import time
from typing import Any, Callable, Dict, Union

import cloudpickle
import elements
import numpy as np
import portal

from ..utils.metrics import prefix_dict

logger = logging.getLogger(__name__)


@elements.timer.section("env")
def parallel_env(
    make_env: Union[bytes, Callable],
    envid: int,
    args: Dict[str, Any],
    is_eval: bool = False,
) -> None:
    """Run a single environment worker process.

    The environment worker:
    1. Constructs the environment from a (possibly serialized) factory.
    2. Connects to the actor BatchServer as an RPC client.
    3. Runs a tight step loop: step env → send obs to actor → receive action.
    4. Reconnects automatically if the actor process restarts.
    5. For env 0 only: reports FPS and resource usage to the logger.

    Args:
        make_env: Factory ``(index) -> Env``, possibly cloudpickle-serialized.
        envid: Unique integer identifier for this environment instance.
        is_eval: Whether this is an evaluation environment.
        args: Run-time arguments.
    """
    if isinstance(make_env, bytes):
        make_env = cloudpickle.loads(make_env)

    assert envid >= 0, envid
    name = f"Env{envid:05}"
    _print = lambda x: elements.print(f"[{name}] {x}", flush=True)

    should_log = _make_local_clock(args["log_every"])
    fps = elements.FPS()

    # Only env 0 reports its own metrics
    if envid == 0:
        usage_args = args["usage"].copy() if isinstance(args["usage"], dict) else dict(args["usage"])
        usage_args["nvsmi"] = False
        logger_client = portal.Client(
            args["logger_addr"], f"{name}Logger", maxinflight=1
        )
        usage = elements.Usage(**usage_args)

    _print("Constructing environment")
    env = make_env(envid)

    actor = portal.Client(args["actor_addr"], name, autoconn=False)
    actor.connect()

    done = True
    score = 0.0
    length = 0

    while True:
        if done:
            act = {k: v.sample() for k, v in env.act_space.items()}
            act["reset"] = True
            score, length = 0, 0

        scope_name = "reset" if act["reset"] else "step"
        with elements.timer.section(scope_name):
            obs = env.step(act)
        obs = {k: np.asarray(v, order="C") for k, v in obs.items()}
        obs["is_eval"] = is_eval
        score += obs["reward"]
        length += 1
        fps.step(1)
        done = obs["is_last"]

        if done and envid == 0:
            _print(f"Episode of length {length} with score {score:.2f}")

        try:
            with elements.timer.section("request"):
                future = actor.act({"envid": envid, **obs})
            with elements.timer.section("response"):
                act = future.result()
        except portal.Disconnected:
            _print("Lost connection to actor, reconnecting...")
            actor.connect()
            done = True

        if should_log() and envid == 0:
            stats = {}
            stats["fps/env"] = fps.result()
            stats["timer/env"] = elements.timer.stats()["summary"]
            stats.update(prefix_dict(usage.stats(), "usage/env"))
            stats.update(
                prefix_dict(logger_client.stats(), "client/env_logger")
            )
            stats.update(prefix_dict(actor.stats(), "client/env_actor"))
            logger_client.add(stats)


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
