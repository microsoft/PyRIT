# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run work that nothing waits for, and stop it cleanly."""

import asyncio
from collections.abc import Callable, Coroutine
from typing import Any


class BackgroundJobs:
    """
    Jobs that run at the same time on the event loop that started them, while their caller continues.

    Each owner keeps its own instance, so stopping one owner's jobs leaves the others running. A job handles its
    own errors, because no caller is left to raise them to.
    """

    def __init__(self) -> None:
        """Start with no jobs."""
        # Keeps the running tasks referenced, so they aren't garbage collected.
        self._tasks: set[asyncio.Task[None]] = set()

    def start(self, *, name: str, run: Callable[[], Coroutine[Any, Any, None]]) -> None:
        """
        Start a job and return without waiting for it.

        Args:
            name (str): What the job is called in task listings.
            run (Callable[[], Coroutine[Any, Any, None]]): The work to do.
        """
        task = asyncio.create_task(run(), name=name)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def stop_async(self) -> None:
        """Cancel the jobs that are still running, and wait until they have stopped."""
        # A task from an earlier event loop, such as another asyncio.run call, stopped with that loop.
        tasks = [task for task in self._tasks if task.get_loop() is asyncio.get_running_loop()]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
