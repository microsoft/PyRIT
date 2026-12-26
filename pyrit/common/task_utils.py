# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
from collections.abc import Awaitable, Iterable
from typing import TypeVar

TaskResultT = TypeVar("TaskResultT")


async def gather_with_cleanup_async(tasks: Iterable[Awaitable[TaskResultT]]) -> list[TaskResultT]:
    """
    Gather ordered results, cancelling and draining siblings on failure or cancellation.

    A failure while consuming ``tasks`` counts too: awaitables scheduled before the iterable
    raised are cancelled and drained before the error reaches the caller.

    Caller cancellation is handled here rather than forwarded by the initial gather.
    Children already processing cancellation are only drained. Further caller cancellation
    is delivered after cleanup, and cleanup errors must not replace the original failure.

    Returns:
        list[TaskResultT]: Results in input order.
    """
    scheduled_tasks: list[asyncio.Future[TaskResultT]] = []
    group: asyncio.Future[list[TaskResultT]] | None = None
    try:
        # Not a comprehension: tasks scheduled before the iterable raises must stay reachable for cleanup.
        for awaitable in tasks:
            scheduled_tasks.append(asyncio.ensure_future(awaitable))  # noqa: PERF401
        group = asyncio.gather(*scheduled_tasks)
        return await asyncio.shield(group)
    except BaseException:
        for task in scheduled_tasks:
            if not task.done() and (not isinstance(task, asyncio.Task) or not task.cancelling()):
                task.cancel()
        # Finished children may still have the original gather's callbacks queued.
        pending = scheduled_tasks if group is None else [group, *scheduled_tasks]
        drain = asyncio.gather(*pending, return_exceptions=True)
        outer_cancellation: asyncio.CancelledError | None = None
        while not drain.done():
            try:
                await asyncio.shield(drain)
            except asyncio.CancelledError as cancellation:
                outer_cancellation = cancellation
        drain.result()
        if outer_cancellation:
            raise outer_cancellation from None
        raise
