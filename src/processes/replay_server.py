"""
Replay process: experience buffer management and rate-limited sampling.

Manages training and evaluation replay buffers, serves batch sampling via
RPC endpoints, and enforces the configured training ratio through a
SamplesPerInsert rate limiter.

Source reference: embodied/run/parallel.py:L221-314 (parallel_replay)
"""

import logging
import time
from typing import Any, Callable, Dict, Union

import cloudpickle
import elements
import embodied
import portal

from ..communication.rate_limiter import SamplesPerInsert, wait_for_condition
from ..utils.metrics import prefix_dict

logger = logging.getLogger(__name__)


def parallel_replay(
    make_replay_train: Union[bytes, Callable],
    make_replay_eval: Union[bytes, Callable],
    make_stream: Union[bytes, Callable],
    args: Dict[str, Any],
) -> None:
    """Run the replay buffer server process.

    The replay process:
    1. Constructs training and evaluation replay buffers.
    2. Creates data stream iterators for train/report/eval sampling.
    3. Initializes a ``SamplesPerInsert`` rate limiter to enforce the
       training ratio between environment steps and gradient steps.
    4. Starts an RPC server exposing insertion and sampling endpoints.
    5. Periodically saves replay buffer checkpoints.

    RPC Endpoints:
        - ``add_batch(data)``: Insert a batch of transitions (actor → replay).
        - ``sample_batch_train()``: Sample a training batch (learner ← replay).
        - ``sample_batch_report()``: Sample a report batch.
        - ``sample_batch_eval()``: Sample an evaluation batch.
        - ``update(data)``: Update replay metadata (e.g., priorities).

    Args:
        make_replay_train: Factory for the training replay buffer.
        make_replay_eval: Factory for the evaluation replay buffer.
        make_stream: Factory ``(replay, mode) -> Stream``.
        args: Run-time arguments.
    """
    # Deserialize factories
    if isinstance(make_replay_train, bytes):
        make_replay_train = cloudpickle.loads(make_replay_train)
    if isinstance(make_replay_eval, bytes):
        make_replay_eval = cloudpickle.loads(make_replay_eval)
    if isinstance(make_stream, bytes):
        make_stream = cloudpickle.loads(make_stream)

    # Construct replay buffers
    replay_train = make_replay_train()
    replay_eval = make_replay_eval()
    logger.info("Replay buffers constructed")

    # Create data streams
    stream_train = iter(make_stream(replay_train, "train"))
    stream_report = iter(make_stream(replay_train, "report"))
    stream_eval = iter(make_stream(replay_eval, "eval"))

    # Monitoring
    usage_args = args["usage"].copy() if isinstance(args["usage"], dict) else dict(args["usage"])
    usage_args["nvsmi"] = False
    should_log = _make_local_clock(args["log_every"])
    logger_client = portal.Client(
        args["logger_addr"], "ReplayLogger", maxinflight=1
    )
    usage = elements.Usage(**usage_args)
    limit_agg = elements.Agg()
    active = elements.Counter()

    # Rate limiter
    batch_size = args["batch_size"]
    limiter = SamplesPerInsert(
        samples_per_insert=args["train_ratio"] / args["batch_length"],
        tolerance=4 * batch_size,
        minsize=batch_size * replay_train.length,
    )

    # --- RPC endpoint: insert transitions ---
    def add_batch(data: Dict[str, Any]) -> Dict:
        active.increment()
        for i, envid in enumerate(data.pop("envid")):
            tran = {k: v[i] for k, v in data.items()}
            if tran.pop("is_eval", False):
                replay_eval.add(tran, envid)
                continue
            with elements.timer.section("replay_insert_wait"):
                dur = wait_for_condition(
                    limiter.want_insert,
                    "Replay insert waiting",
                    limiter.__dict__,
                )
                limit_agg.add("insert_wait_dur", dur, agg="sum")
                limit_agg.add("insert_wait_count", dur > 0, agg="sum")
                limit_agg.add("insert_wait_frac", dur > 0, agg="avg")
                limiter.insert()
                replay_train.add(tran, envid)
        return {}

    # --- RPC endpoint: sample training batch ---
    def sample_batch_train() -> Any:
        active.increment()
        with elements.timer.section("replay_sample_wait"):
            for _ in range(batch_size):
                dur = wait_for_condition(
                    limiter.want_sample,
                    "Replay sample waiting",
                    limiter.__dict__,
                )
                limit_agg.add("sample_wait_dur", dur, agg="sum")
                limit_agg.add("sample_wait_count", dur > 0, agg="sum")
                limit_agg.add("sample_wait_frac", dur > 0, agg="avg")
                limiter.sample()
        return next(stream_train)

    def sample_batch_report() -> Any:
        active.increment()
        return next(stream_report)

    def sample_batch_eval() -> Any:
        active.increment()
        return next(stream_eval)

    # --- Checkpoint ---
    should_save = _make_local_clock(args["save_every"])
    cp = elements.Checkpoint(elements.Path(args["logdir"]) / "ckpt/replay")
    cp.replay_train = replay_train
    cp.replay_eval = replay_eval
    cp.limiter = limiter
    cp.load_or_save()
    logger.info("Replay checkpoint restored or initialized")

    # --- Start RPC server ---
    server = portal.Server(args["replay_addr"], name="Replay")
    server.bind("add_batch", add_batch, workers=1)
    server.bind("sample_batch_train", sample_batch_train, workers=1)
    server.bind("sample_batch_report", sample_batch_report, workers=1)
    server.bind("sample_batch_eval", sample_batch_eval, workers=1)
    server.bind("update", lambda data: replay_train.update(data), workers=1)
    server.start(block=False)
    logger.info("Replay server started on %s", args["replay_addr"])

    # --- Main loop: periodic checkpoint and stats ---
    while True:
        if should_save() and active > 0:
            active.reset()
            cp.save()
        if should_log():
            stats = {}
            stats["timer/replay"] = elements.timer.stats()["summary"]
            stats.update(prefix_dict(limit_agg.result(), "limiter"))
            stats.update(prefix_dict(replay_train.stats(), "replay"))
            stats.update(prefix_dict(replay_eval.stats(), "replay_eval"))
            stats.update(prefix_dict(usage.stats(), "usage/replay"))
            stats.update(
                prefix_dict(logger_client.stats(), "client/replay_logger")
            )
            stats.update(prefix_dict(server.stats(), "server/replay"))
            logger_client.add(stats)
        time.sleep(1)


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
