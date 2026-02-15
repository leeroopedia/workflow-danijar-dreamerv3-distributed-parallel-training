"""
Agent host process: spawns actor and learner as sibling threads.

The agent host deserializes the agent factory, constructs the shared agent
object, and starts the actor and learner threads with a barrier to ensure
checkpoint restoration completes before data collection begins.

Source reference: embodied/run/parallel.py:L62-70 (parallel_agent)
"""

import logging
import threading
from typing import Any, Callable, Dict, Union

import cloudpickle
import portal

from .actor import parallel_actor
from .learner import parallel_learner

logger = logging.getLogger(__name__)


def parallel_agent(
    make_agent: Union[bytes, Callable],
    args: Dict[str, Any],
) -> None:
    """Host process that creates the agent and runs actor + learner threads.

    The agent object is shared between the actor and learner threads via
    Python's GIL. A ``threading.Barrier(2)`` synchronizes the two threads
    so that the actor does not begin collecting data until the learner has
    restored any saved checkpoint.

    Args:
        make_agent: Either a cloudpickle-serialized factory function (bytes)
            or a callable that returns an initialized agent.
        args: Run-time arguments dictionary.
    """
    if isinstance(make_agent, bytes):
        make_agent = cloudpickle.loads(make_agent)

    logger.info("Constructing agent...")
    agent = make_agent()
    logger.info("Agent constructed successfully")

    barrier = threading.Barrier(2)
    workers = [
        portal.Thread(parallel_actor, agent, barrier, args),
        portal.Thread(parallel_learner, agent, barrier, args),
    ]
    logger.info("Starting actor and learner threads")
    portal.run(workers)
