# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run the initializers that PyRIT doesn't wait for, those with ``background`` set."""

import logging
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial

from pyrit.common.azure_storage import redact_urls
from pyrit.common.background_jobs import BackgroundJobs
from pyrit.setup.pyrit_initializer import PyRITInitializer

logger = logging.getLogger(__name__)

_held: ContextVar[list[PyRITInitializer] | None] = ContextVar("held_background_initializers", default=None)
_jobs = BackgroundJobs()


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
    Start each initializer in its own task and return, or hold them for ``hold_background_initializers``.

    Args:
        initializers (Sequence[PyRITInitializer]): The validated initializers to run.
    """
    held = _held.get()
    if held is not None:
        held.extend(initializers)
        return
    _start(initializers)


async def cancel_background_initializers_async() -> None:
    """Stop the background initializers that are still running, and wait until they have stopped."""
    await _jobs.stop_async()


def _start(initializers: Sequence[PyRITInitializer]) -> None:
    for initializer in initializers:
        name = type(initializer).__name__
        logger.info(f"Executing initializer in the background: {name}")
        _jobs.start(name=f"background initializer {name}", run=partial(_run_async, initializer))


async def _run_async(initializer: PyRITInitializer) -> None:
    """Run one initializer, logging an error that stops it, since setup has already returned."""
    name = type(initializer).__name__
    try:
        await initializer.initialize_async()
    except Exception as error:
        logger.error(f"Background initializer {name} failed: {type(error).__name__}: {redact_urls(str(error))}")
    else:
        logger.info(f"Background initializer {name} finished")
