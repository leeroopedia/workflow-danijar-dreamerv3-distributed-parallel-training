"""
Actor process: batched policy inference server.

Receives observations from environment workers via a Portal BatchServer,
runs the agent's policy network to produce actions, and forwards transitions
to the replay and logger processes asynchronously.

Source reference: embodied/run/parallel.py:L73-127 (parallel_actor)
"""

import collections
import logging
import threading
from typing import Any, Dict

import elements
import numpy as np
import portal

from ..utils.metrics import prefix_dict

logger = logging.getLogger(__name__)


@elements.timer.section("actor")
def parallel_actor(
    agent: Any,
    barrier: threading.Barrier,
    args: Dict[str, Any],
) -> None:
    """Run the actor inference server.

    The actor:
    1. Starts a ``portal.BatchServer`` listening on ``args['actor_addr']``.
    2. For each batch of observations received from env workers, runs
       ``agent.policy(carry, obs)`` to produce actions.
    3. Maintains per-environment recurrent carry states in a dictionary.
    4. Asynchronously sends transitions to replay and metrics to logger.

    Args:
        agent: Shared DreamerV3 agent object with a ``policy`` method.
        barrier: Synchronization barrier (waits for learner checkpoint restore).
        args: Run-time arguments with ``actor_addr``, ``actor_batch``, etc.
    """
    actor_batch = args["actor_batch"]
    islist = lambda x: isinstance(x, list)

    # Initialize default carry state for new environments
    initial = agent.init_policy(actor_batch)
    initial = elements.tree.map(lambda x: x[0], initial, isleaf=islist)
    carries: Dict[int, Any] = collections.defaultdict(lambda: initial)

    # Wait for learner to restore checkpoint before collecting data
    barrier.wait()
    logger.info("Actor: barrier passed, starting data collection")

    fps = elements.FPS()
    should_log = _make_local_clock(args["log_every"])
    backlog = 8 * args["actor_threads"]
    logger_client = portal.Client(
        args["logger_addr"], "ActorLogger", maxinflight=backlog
    )
    replay_client = portal.Client(
        args["replay_addr"], "ActorReplay", maxinflight=backlog
    )

    @elements.timer.section("workfn")
    def workfn(obs: Dict[str, np.ndarray]) -> tuple:
        """Process a batch of observations through the policy."""
        envid = obs.pop("envid")
        assert envid.shape == (actor_batch,), envid.shape
        is_eval = obs.pop("is_eval")
        fps.step(obs["is_first"].size)

        # Gather per-environment carry states
        with elements.timer.section("get_states"):
            carry = [carries[a] for a in envid]
            carry = elements.tree.map(lambda *xs: list(xs), *carry)

        # Separate log keys from observation keys
        logs = {k: v for k, v in obs.items() if k.startswith("log/")}
        obs = {k: v for k, v in obs.items() if not k.startswith("log/")}

        # Run policy inference
        carry, acts, outs = agent.policy(carry, obs)
        assert all(k not in acts for k in outs), (
            list(outs.keys()),
            list(acts.keys()),
        )

        # Scatter carry states back per environment
        with elements.timer.section("put_states"):
            for i, a in enumerate(envid):
                carries[a] = elements.tree.map(
                    lambda x: x[i], carry, isleaf=islist
                )

        trans = {
            "envid": envid,
            "is_eval": is_eval,
            **obs,
            **acts,
            **outs,
            **logs,
        }
        for x in trans.values():
            x.setflags(write=False)
        acts = {**acts, "reset": obs["is_last"].copy()}
        return acts, trans

    @elements.timer.section("donefn")
    def postfn(trans: Dict[str, np.ndarray]) -> None:
        """Forward transitions to replay and logger."""
        logs = {k: v for k, v in trans.items() if k.startswith("log/")}
        trans = {k: v for k, v in trans.items() if not k.startswith("log/")}
        replay_client.add_batch(trans)
        logger_client.tran({**trans, **logs})
        if should_log():
            stats = {}
            stats["fps/policy"] = fps.result()
            stats["parallel/ep_states"] = len(carries)
            stats.update(prefix_dict(server.stats(), "server/actor"))
            stats.update(
                prefix_dict(logger_client.stats(), "client/actor_logger")
            )
            stats.update(
                prefix_dict(replay_client.stats(), "client/actor_replay")
            )
            logger_client.add(stats)

    server = portal.BatchServer(args["actor_addr"], name="Actor")
    server.bind("act", workfn, postfn, actor_batch, args["actor_threads"])
    logger.info("Actor server starting on %s", args["actor_addr"])
    server.start()


def _make_local_clock(every: float):
    """Create a simple wall-clock based scheduler."""
    import time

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
