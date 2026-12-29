# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run the initializers that PyRIT doesn't wait for, those with ``background`` set."""

import logging
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

from pyrit.common.azure_storage import redact_urls
from pyrit.setup.background_jobs import BackgroundJobs, JobEnding, JobResult
from pyrit.setup.pyrit_initializer import PyRITInitializer

logger = logging.getLogger(__name__)


def _create_jobs() -> BackgroundJobs[PyRITInitializer, None]:
    return BackgroundJobs(name="Background initializers")


# Keyed by instance, so the same initializer can be configured twice, for example to load two sets of datasets.
_jobs = _create_jobs()
_held: ContextVar[list[PyRITInitializer] | None] = ContextVar("held_background_initializers", default=None)


def get_initializer_jobs() -> BackgroundJobs[PyRITInitializer, None]:
    """
    Get the jobs of the background initializers, to see which still run or to wait for one.

    Each job's key is its initializer. One that has ended is no longer listed, and the log says how it ended.
    Setting PyRIT up again replaces these jobs, so call this each time instead of keeping the result.

    Returns:
        BackgroundJobs[PyRITInitializer, None]: The jobs of the current setup.
    """
    return _jobs


@contextmanager
def hold_background_initializers() -> Generator[Callable[[], None], None, None]:
    """
    Hold the background initializers of a setup inside this block until the yielded function is called.

    The backend uses this to restore its saved entries first, so background initializers see those too.

    Yields:
        Callable[[], None]: Starts the held initializers. If it's never called, they don't run.
    """
    held: list[PyRITInitializer] = []
    token = _held.set(held)
    try:
        yield lambda: _start(held)
    finally:
        _held.reset(token)


def start_background_initializers(initializers: Sequence[PyRITInitializer]) -> None:
    """
    Start each initializer and return, or hold them for ``hold_background_initializers``.

    Args:
        initializers (Sequence[PyRITInitializer]): The validated initializers to run.
    """
    held = _held.get()
    if held is not None:
        held.extend(initializers)
        return
    _start(initializers)


async def stop_background_initializers_async() -> None:
    """Stop the background initializers that are still running, and wait until they have stopped."""
    global _jobs
    jobs, _jobs = _jobs, _create_jobs()
    await jobs.shutdown_async()


def _start(initializers: Sequence[PyRITInitializer]) -> None:
    for initializer in initializers:
        name = type(initializer).__name__
        logger.info(f"Executing initializer in the background: {name}")
        with _jobs.reserve(initializer):
            _jobs.start(
                key=initializer,
                job=None,
                run=initializer.initialize_async,
                finish=partial(_log_ending_async, name=name),
            )


async def _log_ending_async(result: JobResult[None], *, name: str) -> None:
    """Log how an initializer ended, since setup has already returned."""
    if result.ending is JobEnding.COMPLETED:
        logger.info(f"Background initializer {name} finished")
    elif result.error is not None:
        reason = f"{type(result.error).__name__}: {redact_urls(str(result.error))}"
        logger.error(f"Background initializer {name} failed: {reason}")
    else:
        logger.info(f"Background initializer {name} was stopped before it finished; it runs again at the next start")
