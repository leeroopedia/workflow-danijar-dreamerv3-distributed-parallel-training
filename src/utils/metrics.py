"""
Metrics utilities: dictionary prefixing and lightweight aggregation.

Source reference: embodied/run/parallel.py:L12 (prefix helper)
"""

from typing import Any, Dict


def prefix_dict(d: Dict[str, Any], prefix: str) -> Dict[str, Any]:
    """Prefix all keys in a dictionary with ``prefix/``.

    Args:
        d: Input dictionary.
        prefix: String prefix to prepend to each key.

    Returns:
        New dictionary with prefixed keys.

    Example::

        >>> prefix_dict({"loss": 0.5, "lr": 1e-4}, "train")
        {"train/loss": 0.5, "train/lr": 1e-4}
    """
    return {f"{prefix}/{k}": v for k, v in d.items()}


class MetricsAggregator:
    """Simple metrics accumulator supporting sum, mean, and count.

    This is a lightweight alternative to ``elements.Agg`` for contexts
    where the full elements library is not available.

    Example::

        agg = MetricsAggregator()
        agg.add("loss", 0.5)
        agg.add("loss", 0.3)
        result = agg.result()  # {"loss": 0.4}
    """

    def __init__(self) -> None:
        self._sums: Dict[str, float] = {}
        self._counts: Dict[str, int] = {}

    def add(self, key: str, value: float) -> None:
        """Accumulate a value for averaging."""
        self._sums[key] = self._sums.get(key, 0.0) + value
        self._counts[key] = self._counts.get(key, 0) + 1

    def result(self) -> Dict[str, float]:
        """Return averaged metrics and reset the accumulator."""
        result = {}
        for key in self._sums:
            result[key] = self._sums[key] / self._counts[key]
        self._sums.clear()
        self._counts.clear()
        return result
