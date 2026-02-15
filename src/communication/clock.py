"""
Time-based scheduling clocks for periodic actions.

Provides LocalClock (single-process) and GlobalClock (multi-replica
synchronized) schedulers used to control logging, reporting, and
checkpointing intervals.

Source reference: embodied/core/clock.py
"""

import time
from typing import Optional


class LocalClock:
    """Wall-clock based scheduler for periodic actions within a single process.

    Args:
        every: Seconds between activations. 0 = never, negative = always.
        first: Whether to activate on the first call.

    Example::

        should_log = LocalClock(every=120)
        while True:
            if should_log():
                write_metrics()
    """

    def __init__(self, every: float, first: bool = False) -> None:
        self.every = every
        self.prev: Optional[float] = None
        self.first = first

    def __call__(
        self,
        step: Optional[int] = None,
        skip: Optional[bool] = None,
    ) -> bool:
        """Check whether the interval has elapsed.

        Args:
            step: Unused, kept for API compatibility.
            skip: If True, always return False.

        Returns:
            True if the action should be performed now.
        """
        if skip:
            return False
        if self.every == 0:
            return False
        if self.every < 0:
            return True
        now = time.time()
        if self.prev is None:
            self.prev = now
            return self.first
        if now >= self.prev + self.every:
            self.prev = now
            return True
        return False


class GlobalClock:
    """Clock that synchronizes across replicas via RPC.

    Falls back to ``LocalClock`` when running in single-replica mode
    (no Portal clock server is available).

    Args:
        every: Seconds between activations.
        first: Whether to activate on the first call.
    """

    def __init__(self, every: float, first: bool = False) -> None:
        # In this standalone implementation, always use local clock.
        # Multi-host synchronization requires a Portal clock server.
        self.clock = LocalClock(every, first)

    def __call__(
        self,
        step: Optional[int] = None,
        skip: Optional[bool] = None,
    ) -> bool:
        """Check whether the interval has elapsed."""
        return self.clock(step, skip)
