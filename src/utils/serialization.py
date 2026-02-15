"""
Serialization helpers for cross-process factory function transfer.

Uses cloudpickle to serialize callable factory functions so they can be
transmitted to worker processes via Portal RPC.
"""

import logging
from typing import Any, Callable, Union

import cloudpickle

logger = logging.getLogger(__name__)


def serialize_factory(fn: Callable) -> bytes:
    """Serialize a factory function for cross-process transfer.

    Args:
        fn: Any callable (function, bound method, partial, lambda).

    Returns:
        Cloudpickle-serialized bytes.
    """
    return cloudpickle.dumps(fn)


def deserialize_factory(data: Union[bytes, Callable]) -> Callable:
    """Deserialize a factory function, or return it unchanged if not bytes.

    Args:
        data: Either cloudpickle-serialized bytes or an already-callable object.

    Returns:
        The deserialized callable.
    """
    if isinstance(data, bytes):
        return cloudpickle.loads(data)
    return data
