"""
Rate limiter for balancing data collection and gradient updates.

Implements the SamplesPerInsert mechanism that enforces a target ratio
between environment steps (inserts) and training steps (samples). This
prevents either the actor or learner from running too far ahead.

Source reference: embodied/core/limiters.py
"""

import logging
import threading
import time
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)


def wait_for_condition(
    predicate: Callable[[], bool],
    message: str,
    info: Optional[Dict[str, Any]] = None,
    sleep: float = 0.01,
    notify: float = 60,
) -> float:
    """Block until a predicate returns True, with periodic logging.

    Args:
        predicate: Callable returning True when the wait should end.
        message: Description logged periodically while waiting.
        info: Optional dictionary logged alongside the message.
        sleep: Seconds between predicate checks.
        notify: Seconds between progress log messages.

    Returns:
        Total wall-clock seconds spent waiting (0 if no wait needed).
    """
    if predicate():
        return 0.0
    start = last_notify = time.time()
    while not predicate():
        now = time.time()
        if now - last_notify > notify:
            dur = now - start
            logger.info("%s %.1fs: %s", message, dur, info)
            last_notify = time.time()
        time.sleep(sleep)
    return time.time() - start


class SamplesPerInsert:
    """Rate limiter enforcing a target samples-per-insert ratio.

    This class tracks the balance between data inserted into the replay
    buffer (from the actor) and data sampled from it (by the learner).
    It exposes ``want_insert()`` and ``want_sample()`` predicates that
    the replay process uses to block one side when the other falls behind.

    The ``tolerance`` parameter controls how far the balance can drift
    before blocking kicks in, providing a buffer for bursty workloads.

    Args:
        samples_per_insert: Target ratio (e.g., ``train_ratio / batch_length``).
        tolerance: How many samples of imbalance to tolerate before blocking.
        minsize: Minimum number of inserts before any sampling is allowed.

    Example::

        limiter = SamplesPerInsert(
            samples_per_insert=32.0 / 64,
            tolerance=4 * 16,
            minsize=16 * 65,
        )
        # In the insert path:
        wait_for_condition(limiter.want_insert, "Insert waiting")
        limiter.insert()
        # In the sample path:
        wait_for_condition(limiter.want_sample, "Sample waiting")
        limiter.sample()
    """

    def __init__(
        self,
        samples_per_insert: float,
        tolerance: int,
        minsize: int,
    ) -> None:
        assert minsize >= 1, f"minsize must be >= 1, got {minsize}"
        self.samples_per_insert = samples_per_insert
        self.minsize = minsize
        self.avail = -minsize
        self.min_avail = -tolerance
        self.max_avail = tolerance * samples_per_insert
        self.size = 0
        self.lock = threading.Lock()

    def save(self) -> Dict[str, Any]:
        """Serialize limiter state for checkpointing."""
        return {"size": self.size, "avail": self.avail}

    def load(self, data: Dict[str, Any]) -> None:
        """Restore limiter state from a checkpoint."""
        self.size = data["size"]
        self.avail = data["avail"]

    def want_insert(self) -> bool:
        """Return True if an insert is currently allowed."""
        if self.size < self.minsize:
            return True
        if self.samples_per_insert <= 0:
            return True
        if self.avail < self.max_avail:
            return True
        return False

    def want_sample(self) -> bool:
        """Return True if a sample is currently allowed."""
        if self.size < self.minsize:
            return False
        if self.samples_per_insert <= 0:
            return True
        if self.min_avail < self.avail:
            return True
        return False

    def insert(self) -> None:
        """Record one insert and update the balance."""
        with self.lock:
            self.size += 1
            if self.size >= self.minsize:
                self.avail += self.samples_per_insert

    def sample(self) -> None:
        """Record one sample and update the balance."""
        with self.lock:
            self.avail -= 1
