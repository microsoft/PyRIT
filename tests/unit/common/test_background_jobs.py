# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio

from pyrit.common.background_jobs import BackgroundJobs


async def test_start_does_not_wait_and_jobs_run_at_the_same_time_async() -> None:
    jobs = BackgroundJobs()
    first_ran, second_ran = asyncio.Event(), asyncio.Event()

    async def first_async() -> None:
        first_ran.set()
        await second_ran.wait()

    async def second_async() -> None:
        await first_ran.wait()
        second_ran.set()

    jobs.start(name="first", run=first_async)
    jobs.start(name="second", run=second_async)
    assert not first_ran.is_set()

    async with asyncio.timeout(5):
        await second_ran.wait()


async def test_stop_waits_for_cleanup_and_leaves_other_owners_running_async() -> None:
    jobs, other_jobs = BackgroundJobs(), BackgroundJobs()
    started, release = asyncio.Event(), asyncio.Event()
    events: list[str] = []

    async def stopped_async() -> None:
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            events.append("cleaned up")

    async def other_async() -> None:
        await release.wait()
        events.append("other finished")

    jobs.start(name="stopped", run=stopped_async)
    other_jobs.start(name="other", run=other_async)
    await started.wait()

    await jobs.stop_async()
    assert events == ["cleaned up"]

    release.set()
    await asyncio.gather(*other_jobs._tasks)
    assert events == ["cleaned up", "other finished"]


def test_stop_ignores_jobs_of_an_earlier_event_loop() -> None:
    jobs = BackgroundJobs()

    async def forever_async() -> None:
        await asyncio.Event().wait()

    earlier_loop = asyncio.new_event_loop()
    try:

        async def start_async() -> None:
            jobs.start(name="earlier", run=forever_async)

        earlier_loop.run_until_complete(start_async())
        asyncio.run(jobs.stop_async())
        (task,) = jobs._tasks
        assert not task.cancelling()
        task.cancel()
        earlier_loop.run_until_complete(asyncio.gather(task, return_exceptions=True))
    finally:
        earlier_loop.close()
