# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import contextvars
import logging
from collections.abc import Awaitable, Callable, Coroutine
from contextlib import suppress
from typing import Any

import pytest

from pyrit.setup import (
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


async def test_waiting_jobs_run_in_order_once_the_one_before_has_finished_async() -> None:
    jobs = Jobs(name="Test jobs", max_running=1)
    events: list[str] = []

    def add(key: str) -> None:
        async def run_async() -> None:
            events.append(f"run {key}")

        async def finish_async(result: JobResult[Any]) -> None:
            await asyncio.sleep(0)
            events.append(f"finish {key}")
            if key == "first":
                raise RuntimeError("couldn't save")

        _start(jobs, key, run_async, finish_async)

    for key in ("first", "second", "third"):
        add(key)
    await jobs.wait_async("third")

    assert events == ["run first", "finish first", "run second", "finish second", "run third", "finish third"]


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
        jobs.start(key="key", job=job, run=_run_forever_async, finish=results.record("key"))
    assert jobs.get("key") is job
    with pytest.raises(JobConflictError), jobs.reserve("key"):
        pass

    await jobs.stop_async("key")
    assert (jobs.get("key"), jobs.get_state("key"), jobs.active_keys()) == (None, None, frozenset())
    assert await jobs.stop_async("key") is None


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
    for key in ("stopped", "shut down"):
        _start(jobs, key, _run_forever_async, _fail_to_finish_async)
    _start(jobs, "healthy", _run_forever_async, results.record("healthy"))

    with caplog.at_level(logging.ERROR):
        errors = await asyncio.gather(jobs.stop_async("stopped"), jobs.stop_async("stopped"), return_exceptions=True)
        assert [str(error) for error in errors] == ["couldn't save", "couldn't save"]
        with pytest.raises(ExceptionGroup) as shutdown_error:
            await jobs.shutdown_async()

    assert [str(error) for error in shutdown_error.value.exceptions] == ["couldn't save"]
    assert [record.getMessage() for record in caplog.records] == [
        "Test jobs: couldn't finish the job for stopped.",
        "Test jobs: couldn't finish the job for shut down.",
    ]
    assert results.endings() == {"healthy": [JobEnding.INTERRUPTED]}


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


def test_a_job_finishes_when_asyncio_run_ends_and_the_next_run_can_reuse_its_key(results: _Results) -> None:
    jobs = Jobs(name="Test jobs")

    async def start_async() -> None:
        _start(jobs, "job", _run_forever_async, results.record("job"))

    for _ in range(2):
        asyncio.run(start_async())
        assert not jobs.has_active_work()

    assert results.endings() == {"job": [JobEnding.INTERRUPTED] * 2}
