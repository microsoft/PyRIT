# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
from collections.abc import Callable
from contextvars import copy_context
from functools import partial
from typing import ParamSpec, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


async def run_legacy_sync_async(operation: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> R:
    """
    Finish a legacy operation off-loop before propagating cancellation.

    Returns:
        R: The operation result.

    Raises:
        asyncio.CancelledError: After the worker finishes when the caller cancels.
    """
    # Loop shutdown cancels every Task, even one behind shield. Keep the executor future directly.
    call = partial(operation, *args, **kwargs)
    worker = asyncio.get_running_loop().run_in_executor(None, copy_context().run, call)
    try:
        return await asyncio.shield(worker)
    except asyncio.CancelledError:
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError:
                continue
            except Exception:
                break
        if not worker.cancelled() and worker.exception() is not None:
            raise asyncio.CancelledError from worker.exception()
        raise
