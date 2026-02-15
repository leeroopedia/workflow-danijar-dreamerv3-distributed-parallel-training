"""
Learner process: gradient updates on replay samples.

Continuously fetches batches from the replay server, performs training steps
on the shared agent, runs periodic evaluation reports, and forwards metrics
to the logger process.

Source reference: embodied/run/parallel.py:L130-218 (parallel_learner)
"""

import collections
import logging
import threading
import time
from functools import partial as bind
from typing import Any, Dict

import elements
import embodied
import portal

from ..utils.metrics import prefix_dict

logger = logging.getLogger(__name__)


@elements.timer.section("learner")
def parallel_learner(
    agent: Any,
    barrier: threading.Barrier,
    args: Dict[str, Any],
) -> None:
    """Run the learner training loop.

    The learner:
    1. Restores the agent checkpoint (if available).
    2. Signals the actor via the barrier that training may begin.
    3. Continuously fetches training batches from the replay process.
    4. Executes ``agent.train()`` and sends replay updates back.
    5. Periodically runs ``agent.report()`` on held-out data.
    6. Forwards all metrics to the logger process.
    7. Periodically saves agent checkpoints.

    Args:
        agent: Shared DreamerV3 agent object (same object as actor).
        barrier: Synchronization barrier (released after checkpoint restore).
        args: Run-time arguments.
    """
    batch_size = args["batch_size"]
    batch_steps = batch_size * args["batch_length"]

    agg = elements.Agg()
    usage = elements.Usage(**args["usage"])
    should_log = embodied.LocalClock(args["log_every"])
    should_report = embodied.GlobalClock(args["report_every"])
    should_save = embodied.LocalClock(args["save_every"])
    fps = elements.FPS()

    # --- Checkpoint setup ---
    cp = elements.Checkpoint(elements.Path(args["logdir"]) / "ckpt/agent")
    cp.agent = agent
    if args["from_checkpoint"]:
        elements.checkpoint.load(
            args["from_checkpoint"],
            dict(
                agent=bind(
                    agent.load, regex=args.get("from_checkpoint_regex", "")
                )
            ),
        )
    cp.load_or_save()
    logger.info("Learner checkpoint restored or initialized")

    # RPC clients
    logger_client = portal.Client(
        args["logger_addr"], "LearnerLogger", maxinflight=1
    )
    updater = portal.Client(
        args["replay_addr"], "LearnerReplayUpdater", maxinflight=8
    )

    # Signal actor that checkpoint is ready
    barrier.wait()
    logger.info("Learner: barrier passed, entering training loop")

    # --- Streaming data from replay ---
    replays: Dict[str, portal.Client] = {}
    received: Dict[str, int] = collections.defaultdict(int)

    def parallel_stream(source: str, prefetch: int = 2):
        """Yield batches from the replay process via RPC with prefetching."""
        replay = portal.Client(
            args["replay_addr"], f"LearnerReplay{source.title()}"
        )
        replays[source] = replay
        call = getattr(replay, f"sample_batch_{source}")
        futures = collections.deque([call() for _ in range(prefetch)])
        while True:
            futures.append(call())
            with elements.timer.section(f"stream_{source}_response"):
                data = futures.popleft().result()
            received[source] += 1
            yield data

    def evaluate(stream) -> Dict[str, Any]:
        """Run a set of report batches through agent.report()."""
        carry = agent.init_report(batch_size)
        eval_agg = elements.Agg()
        for _ in range(args["consec_report"] * args["report_batches"]):
            batch = next(stream)
            carry, metrics = agent.report(carry, batch)
            eval_agg.add(metrics)
        return eval_agg.result()

    # Wrap streams through the agent's stream processor
    stream_train = iter(
        agent.stream(embodied.streams.Stateless(parallel_stream("train")))
    )
    stream_report = iter(
        agent.stream(embodied.streams.Stateless(parallel_stream("report")))
    )
    stream_eval = iter(
        agent.stream(embodied.streams.Stateless(parallel_stream("eval")))
    )
    carry = agent.init_train(batch_size)

    # --- Main training loop ---
    logger.info("Learner entering main training loop")
    while True:
        # Fetch and train
        with elements.timer.section("batch_next"):
            batch = next(stream_train)
        with elements.timer.section("train_step"):
            carry, outs, mets = agent.train(carry, batch)

        # Send replay metadata updates (e.g., priorities)
        if "replay" in outs:
            with elements.timer.section("replay_update"):
                updater.update(outs["replay"])

        time.sleep(0.0001)  # Yield to other threads
        agg.add(mets)
        fps.step(batch_steps)

        # Periodic evaluation report
        if should_report(skip=not received["report"]):
            logger.info("Running evaluation report...")
            with elements.timer.section("report"):
                logger_client.add(
                    prefix_dict(evaluate(stream_report), "report")
                )
                if args["eval_envs"] and received["eval"]:
                    logger_client.add(
                        prefix_dict(evaluate(stream_eval), "eval")
                    )
            logger.info("Evaluation report complete")

        # Periodic metric logging
        if should_log():
            with elements.timer.section("metrics"):
                stats = {}
                stats["fps/train"] = fps.result()
                stats["timer/agent"] = elements.timer.stats()["summary"]
                stats.update(prefix_dict(agg.result(), "train"))
                stats.update(prefix_dict(usage.stats(), "usage/agent"))
                stats.update(
                    prefix_dict(logger_client.stats(), "client/learner_logger")
                )
                for source, client in replays.items():
                    stats.update(
                        prefix_dict(client.stats(), f"client/replay_{source}")
                    )
            logger_client.add(stats)

        # Periodic checkpoint save
        if should_save():
            logger.info("Saving agent checkpoint")
            cp.save()
