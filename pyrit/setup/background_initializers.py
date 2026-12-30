# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run the initializers that PyRIT doesn't wait for, and hold the ones that run after the others."""

import logging
import traceback
from collections.abc import Awaitable, Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

from pyrit.common.azure_storage import redact_urls
from pyrit.common.background_jobs import BackgroundJobs, JobEnding, JobResult
from pyrit.setup.pyrit_initializer import PyRITInitializer

logger = logging.getLogger(__name__)


def _create_jobs() -> BackgroundJobs[PyRITInitializer, PyRITInitializer]:
    return BackgroundJobs(name="Background initializers")


# Keyed by instance, so the same initializer can be configured twice, for example to load two sets of datasets.
_jobs = _create_jobs()
_held: ContextVar[list[Callable[[], Awaitable[None]]] | None] = ContextVar("held_last_initializers", default=None)


def get_initializer_jobs() -> BackgroundJobs[PyRITInitializer, PyRITInitializer]:
    """
    Get the jobs of the background initializers, to see which still run or to wait for one.

    Each job's key is its initializer. One that has ended is no longer listed, and the log says how it ended.
    Setting PyRIT up again replaces these jobs, so call this each time instead of keeping the result.

    Returns:
        BackgroundJobs[PyRITInitializer, PyRITInitializer]: The jobs of the current setup.
    """
    return _jobs


@contextmanager
def hold_last_initializers() -> Generator[Sequence[Callable[[], Awaitable[None]]], None, None]:
    """
    Hold the initializers that a setup inside this block runs after the others, so the caller can run them later.

    Those are the ones with ``runs_last`` or ``background`` set. The backend uses this to restore its saved entries
    first, so they see those too.

    Yields:
        Sequence[Callable[[], Awaitable[None]]]: What the setup held, to run in order. Running it all waits for the
            initializers that aren't in the background and starts the others. What the caller skips never runs.
    """
    held: list[Callable[[], Awaitable[None]]] = []
    token = _held.set(held)
    try:
        yield held
    finally:
        _held.reset(token)


async def run_last_async(steps: Sequence[Callable[[], Awaitable[None]]]) -> None:
    """
    Run what a setup does after its other initializers, or hold it for ``hold_last_initializers``.

    Args:
        steps (Sequence[Callable[[], Awaitable[None]]]): What to run, in order.
    """
    held = _held.get()
    if held is None:
        for run_async in steps:
            await run_async()
    else:
        held.extend(steps)


async def stop_background_initializers_async() -> None:
    """Stop the background initializers that are still running, and wait until they have stopped."""
    global _jobs
    jobs, _jobs = _jobs, _create_jobs()
    await jobs.shutdown_async()


async def stop_background_work_async() -> None:
    """Stop what a setup started and may not have waited for: background initializers and capability detection."""
    # Imported here because this module loads before the registries do.
    from pyrit.registry import TargetRegistry

    try:
        # First, because an initializer can be what queues the detections.
        await stop_background_initializers_async()
    finally:
        await TargetRegistry.get_registry_singleton().stop_capability_detection_async()


def start_background_initializers(initializers: Sequence[PyRITInitializer]) -> None:
    """
    Start each initializer and return.

    Args:
        initializers (Sequence[PyRITInitializer]): The validated initializers to run.
    """
    for initializer in initializers:
        name = type(initializer).__name__
        logger.info(f"Executing initializer in the background: {name}")
        with _jobs.reserve(initializer):
            _jobs.start(
                key=initializer,
                job=initializer,
                run=initializer.initialize_async,
                finish=partial(_log_ending_async, name=name),
            )


async def _log_ending_async(result: JobResult[None], *, name: str) -> None:
    """Log how an initializer ended, since setup has already returned."""
    if result.ending is JobEnding.COMPLETED:
        logger.info(f"Background initializer {name} finished")
    elif result.error is not None:
        details = "".join(traceback.format_exception(result.error)).rstrip()
        logger.error(redact_urls(f"Background initializer {name} failed:\n{details}"))
    else:
        logger.info(f"Background initializer {name} was stopped before it finished")
