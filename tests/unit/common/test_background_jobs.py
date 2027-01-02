# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import contextvars
import logging
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import suppress
from typing import Any

import pytest

from pyrit.common.background_jobs import (
    BackgroundJobs,
    JobAdmissionClosedError,
    JobConflictError,
    JobEnding,
    JobResult,
    JobState,
)

Jobs = BackgroundJobs[str, object]
Finish = Callable[[JobResult[Any]], Awaitable[None]]


class _Results(dict[str, list[JobResult[Any]]]):
    """What each job's finish heard."""

    def record(self, key: str) -> Finish:
        async def finish_async(result: JobResult[Any]) -> None:
            self.setdefault(key, []).append(result)

        return finish_async

    def endings(self) -> dict[str, list[JobEnding]]:
        return {key: [result.ending for result in results] for key, results in self.items()}


def _start(jobs: Jobs, key: str, run: Callable[[], Coroutine[Any, Any, Any]], finish: Finish) -> None:
    with jobs.reserve(key):
        jobs.start(key=key, job=None, run=run, finish=finish)


async def _run_forever_async() -> None:
    await asyncio.Event().wait()


async def _return_async() -> int:
    return 5


async def _return_later_async() -> None:
    await asyncio.sleep(0)


async def _raise_async() -> None:
    raise OSError("run failed")


async def _return_when_cancelled_async() -> int:
    with suppress(asyncio.CancelledError):
        await asyncio.Event().wait()
    return 5


async def _cancel_itself_async() -> None:
    raise asyncio.CancelledError


async def _fail_to_finish_async(result: JobResult[Any]) -> None:
    raise RuntimeError("couldn't save")


@pytest.fixture
def results() -> _Results:
    return _Results()


async def test_a_job_stopped_before_it_runs_still_finishes_once_async(results: _Results) -> None:
    jobs = Jobs(name="Test jobs", max_running=1)
    ran: list[str] = []

    async def run_async() -> None:
        ran.append("ran")

    _start(jobs, "holds the slot", _run_forever_async, results.record("holds the slot"))
    _start(jobs, "waiting", run_async, results.record("waiting"))
    await asyncio.sleep(0)
    assert (jobs.get_state("holds the slot"), jobs.get_state("waiting")) == (JobState.RUNNING, JobState.WAITING)
    assert await jobs.stop_async("waiting") is JobEnding.STOPPED
    await jobs.stop_async("holds the slot")

    _start(jobs, "just started", run_async, results.record("just started"))
    assert await jobs.stop_async("just started") is JobEnding.STOPPED

    assert ran == []
    assert results.endings() == {
        "waiting": [JobEnding.STOPPED],
        "holds the slot": [JobEnding.STOPPED],
        "just started": [JobEnding.STOPPED],
    }


@pytest.mark.parametrize(
    ("run", "stops", "ending"),
    [
        (_return_async, [], JobEnding.COMPLETED),
        (_return_when_cancelled_async, ["stop"], JobEnding.COMPLETED),
        (_raise_async, [], JobEnding.FAILED),
        (_run_forever_async, ["stop"], JobEnding.STOPPED),
        (_run_forever_async, ["shutdown"], JobEnding.INTERRUPTED),
        (_cancel_itself_async, [], JobEnding.INTERRUPTED),
        (_run_forever_async, ["stop", "shutdown"], JobEnding.STOPPED),
        (_run_forever_async, ["shutdown", "stop"], JobEnding.INTERRUPTED),
    ],
)
async def test_the_ending_says_what_run_did_async(
    results: _Results, run: Callable[[], Coroutine[Any, Any, Any]], stops: list[str], ending: JobEnding
) -> None:
    jobs = Jobs(name="Test jobs")
    _start(jobs, "job", run, results.record("job"))
    await asyncio.sleep(0)

    await asyncio.gather(*(jobs.stop_async("job") if stop == "stop" else jobs.shutdown_async() for stop in stops))
    await jobs.wait_async("job")

    ((result,),) = results.values()
    assert result.ending is ending
    assert result.value == (5 if ending is JobEnding.COMPLETED else None)
    assert isinstance(result.error, OSError) is (ending is JobEnding.FAILED)


async def test_stop_and_shutdown_wait_for_finish_and_keep_its_ending_async() -> None:
    jobs = Jobs(name="Test jobs")
    finishing, release = asyncio.Event(), asyncio.Event()
    finished: list[JobEnding] = []

    async def finish_async(result: JobResult[Any]) -> None:
        finishing.set()
        await release.wait()
        finished.append(result.ending)

    _start(jobs, "job", _return_async, finish_async)
    await finishing.wait()
    stop, shutdown = asyncio.create_task(jobs.stop_async("job")), asyncio.create_task(jobs.shutdown_async())
    await asyncio.sleep(0)
    assert jobs.get_state("job") is JobState.FINISHING
    assert not stop.done()
    assert not shutdown.done()

    release.set()
    assert await stop is JobEnding.COMPLETED
    await shutdown
    assert finished == [JobEnding.COMPLETED]


@pytest.mark.parametrize("limit", [1, 2])
async def test_waiting_jobs_run_in_order_when_a_slot_is_free_async(limit: int) -> None:
    jobs = Jobs(name="Test jobs", max_running=limit)
    keys = ["a", "b", "c", "d", "e", "f"]
    holding: list[str] = []
    ran: list[str] = []
    most = 0

    def add(key: str) -> None:
        async def run_async() -> None:
            nonlocal most
            ran.append(key)
            holding.append(key)
            most = max(most, len(holding))
            await asyncio.sleep(0)
            if key == "a":
                await asyncio.Event().wait()
            if key == "b":
                raise OSError("run failed")

        async def finish_async(result: JobResult[Any]) -> None:
            await asyncio.sleep(0)
            if key in holding:
                holding.remove(key)
            if key == "c":
                raise RuntimeError("couldn't save")

        _start(jobs, key, run_async, finish_async)

    for key in keys:
        add(key)
    # A job that never got a slot must not free one, and a stopped, failed, or badly finished job must.
    await jobs.stop_async("d")
    while "a" not in ran:
        await asyncio.sleep(0)
    await jobs.stop_async("a")
    await jobs.wait_async("f")

    assert ran == ["a", "b", "c", "e", "f"]
    assert most == limit


def test_a_limit_below_one_is_refused() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        Jobs(name="Test jobs", max_running=0)


async def test_a_reserved_key_is_taken_until_the_block_or_its_job_ends_async(results: _Results) -> None:
    jobs = Jobs(name="Test jobs")
    job = object()

    with pytest.raises(OSError, match="before starting"):
        with jobs.reserve("key"):
            assert (jobs.get("key"), jobs.get_state("key")) == (None, JobState.RESERVED)
            assert jobs.active_keys() == {"key"}
            with pytest.raises(JobConflictError), jobs.reserve("key"):
                pass
            raise OSError("before starting")
    assert not jobs.has_active_work()
    with pytest.raises(ValueError, match="Reserve key"):
        jobs.start(key="key", job=job, run=_return_async, finish=results.record("key"))

    with jobs.reserve("key"):
        assert jobs.has_active_work()
        jobs.start(key="key", job=job, run=_run_forever_async, finish=results.record("key"))
        with pytest.raises(ValueError, match="Reserve key"):
            jobs.start(key="key", job=job, run=_return_async, finish=results.record("key"))
    assert jobs.get("key") is job
    with pytest.raises(JobConflictError), jobs.reserve("key"):
        pass

    await jobs.stop_async("key")
    assert (jobs.get("key"), jobs.get_state("key"), jobs.active_keys()) == (None, None, frozenset())
    assert await jobs.stop_async("key") is None


async def test_leaving_a_block_late_keeps_the_next_callers_reservation_async(results: _Results) -> None:
    jobs = Jobs(name="Test jobs")
    first, second = jobs.reserve("key"), jobs.reserve("key")

    with first:
        jobs.start(key="key", job=None, run=_return_async, finish=results.record("key"))
        await jobs.wait_async("key")
        second.__enter__()
    jobs.start(key="key", job=None, run=_return_async, finish=results.record("key"))
    second.__exit__(None, None, None)
    await jobs.wait_async("key")

    assert results.endings() == {"key": [JobEnding.COMPLETED] * 2}


async def test_a_reservation_outlives_the_end_of_admission_but_not_a_shutdown_async(results: _Results) -> None:
    jobs = Jobs(name="Test jobs")
    with jobs.reserve("early"), jobs.reserve("late"):
        jobs.stop_admission()
        with pytest.raises(JobAdmissionClosedError), jobs.reserve("new"):
            pass
        jobs.start(key="early", job=None, run=_run_forever_async, finish=results.record("early"))
        await jobs.shutdown_async()
        await jobs.shutdown_async()
        with pytest.raises(JobAdmissionClosedError):
            jobs.start(key="late", job=None, run=_return_async, finish=results.record("late"))

    assert results.endings() == {"early": [JobEnding.INTERRUPTED]}


async def test_an_error_in_finish_is_logged_once_and_reaches_everyone_who_waits_async(
    results: _Results, caplog: pytest.LogCaptureFixture
) -> None:
    jobs = Jobs(name="Test jobs")
    for key in ("stopped", "shut down", "shut down too"):
        _start(jobs, key, _run_forever_async, _fail_to_finish_async)
    _start(jobs, "healthy", _run_forever_async, results.record("healthy"))

    with caplog.at_level(logging.ERROR):
        errors = await asyncio.gather(jobs.stop_async("stopped"), jobs.stop_async("stopped"), return_exceptions=True)
        assert [str(error) for error in errors] == ["couldn't save", "couldn't save"]
        with pytest.raises(ExceptionGroup) as shutdown_error:
            await jobs.shutdown_async()

    assert [str(error) for error in shutdown_error.value.exceptions] == ["couldn't save"] * 2
    assert [record.getMessage() for record in caplog.records] == [
        "Test jobs: couldn't finish the job for stopped.",
        "Test jobs: couldn't finish the job for shut down.",
        "Test jobs: couldn't finish the job for shut down too.",
    ]
    assert all(record.exc_info and str(record.exc_info[1]) == "couldn't save" for record in caplog.records)
    assert results.endings() == {"healthy": [JobEnding.INTERRUPTED]}


async def test_finish_waits_for_the_cleanup_of_a_stopped_run_and_nothing_cuts_it_short_async(
    results: _Results,
) -> None:
    jobs = Jobs(name="Test jobs")
    cleaning, release = asyncio.Event(), asyncio.Event()
    events: list[str] = []

    async def run_async() -> None:
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            events.append("cleaned up")

    async def finish_async(result: JobResult[Any]) -> None:
        events.append("finished")

    _start(jobs, "job", run_async, finish_async)
    _start(jobs, "quick", _run_forever_async, results.record("quick"))
    await asyncio.sleep(0)
    first = asyncio.create_task(jobs.stop_async("job"))
    await cleaning.wait()
    others = [asyncio.create_task(jobs.stop_async("job")), asyncio.create_task(jobs.shutdown_async())]
    await jobs.wait_async("quick")
    for _ in range(3):
        await asyncio.sleep(0)
    assert [task.done() for task in others] == [False, False]
    assert jobs.get_state("job") is JobState.RUNNING
    assert events == []

    release.set()
    await asyncio.gather(first, *others)
    assert events == ["cleaned up", "finished"]


async def test_a_cancelled_finish_is_an_error_async(caplog: pytest.LogCaptureFixture) -> None:
    jobs = Jobs(name="Test jobs")

    async def cancel_finish_async(result: JobResult[Any]) -> None:
        raise asyncio.CancelledError

    _start(jobs, "job", _return_async, cancel_finish_async)
    with pytest.raises(ExceptionGroup) as error:
        await jobs.shutdown_async()

    assert [str(each) for each in error.value.exceptions] == ["Recording how the job ended was cancelled."]
    assert "couldn't finish the job for job" in caplog.text


@pytest.mark.parametrize("wait", ["wait", "stop", "shutdown"])
async def test_cancelling_a_waiter_cancels_only_its_wait_async(wait: str) -> None:
    jobs = Jobs(name="Test jobs")
    release = asyncio.Event()
    endings: list[JobEnding] = []

    async def finish_async(result: JobResult[Any]) -> None:
        await release.wait()
        endings.append(result.ending)

    _start(jobs, "job", _run_forever_async, finish_async)
    waits = {
        "wait": lambda: jobs.wait_async("job"),
        "stop": lambda: jobs.stop_async("job"),
        "shutdown": jobs.shutdown_async,
    }
    waiter = asyncio.create_task(waits[wait]())
    await asyncio.sleep(0)
    waiter.cancel()
    await asyncio.wait([waiter])
    assert waiter.cancelled()

    await jobs.wait_async("job", timeout=0)
    assert jobs.get_state("job") is (JobState.RUNNING if wait == "wait" else JobState.FINISHING)
    release.set()
    await jobs.stop_async("job")
    assert endings == [JobEnding.INTERRUPTED if wait == "shutdown" else JobEnding.STOPPED]


async def test_a_job_that_waited_sees_its_own_callers_context_async() -> None:
    jobs = Jobs(name="Test jobs", max_running=1)
    caller: contextvars.ContextVar[str] = contextvars.ContextVar("caller")
    release = asyncio.Event()
    seen: list[str] = []

    async def wait_async() -> None:
        await release.wait()

    async def run_async() -> None:
        seen.append(caller.get())

    async def finish_async(result: JobResult[Any]) -> None:
        seen.append(caller.get())

    caller.set("first")
    _start(jobs, "first", wait_async, _Results().record("first"))
    caller.set("second")
    _start(jobs, "second", run_async, finish_async)
    caller.set("later")
    release.set()
    await jobs.wait_async("second")

    assert seen == ["second", "second"]


def test_a_job_that_never_got_to_start_before_asyncio_run_ended_frees_its_key(results: _Results) -> None:
    jobs = Jobs(name="Test jobs", max_running=1)

    async def start_async() -> None:
        _start(jobs, "job", _return_async, results.record("job"))

    async def end_before_the_job_starts_async() -> None:
        started.append(asyncio.create_task(start_async()))

    started: list[asyncio.Task[None]] = []
    asyncio.run(end_before_the_job_starts_async())
    assert not jobs.has_active_work()

    async def start_and_wait_async() -> None:
        await start_async()
        await jobs.wait_async("job")

    asyncio.run(start_and_wait_async())
    assert results.endings() == {"job": [JobEnding.COMPLETED]}


@pytest.mark.parametrize("limit", [None, 1])
def test_jobs_finish_when_asyncio_run_ends_and_the_next_run_can_reuse_their_keys(
    results: _Results, limit: int | None
) -> None:
    jobs = Jobs(name="Test jobs", max_running=limit)

    async def start_async() -> None:
        for key in ("completes", "waits", "stays"):
            _start(jobs, key, _run_forever_async if key == "stays" else _return_later_async, results.record(key))
        await jobs.wait_async("waits")

    for _ in range(2):
        asyncio.run(start_async())
        assert not jobs.has_active_work()

    assert results.endings() == {
        "completes": [JobEnding.COMPLETED] * 2,
        "waits": [JobEnding.COMPLETED] * 2,
        "stays": [JobEnding.INTERRUPTED] * 2,
    }
