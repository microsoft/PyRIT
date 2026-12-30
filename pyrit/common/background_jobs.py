# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Start, limit, stop, and shut down work that runs while its caller continues."""

from __future__ import annotations

import asyncio
import logging
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Generic, TypeVar

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine, Generator, Hashable

logger = logging.getLogger(__name__)

KeyT = TypeVar("KeyT", bound="Hashable")
JobT = TypeVar("JobT")
ResultT = TypeVar("ResultT")


class JobState(StrEnum):
    """What a listed job is doing."""

    RESERVED = "reserved"
    WAITING = "waiting"
    RUNNING = "running"
    FINISHING = "finishing"


class JobEnding(StrEnum):
    """How a job's ``run`` ended. ``STOPPED`` means someone stopped it, ``INTERRUPTED`` that a shutdown did."""

    COMPLETED = "completed"
    FAILED = "failed"
    STOPPED = "stopped"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, kw_only=True)
class JobResult(Generic[ResultT]):
    """
    What a job's ``finish`` hears.

    Attributes:
        ending: How ``run`` ended.
        value: What ``run`` returned, if it completed.
        error: What ``run`` raised, if it failed.
    """

    ending: JobEnding
    value: ResultT | None = None
    error: Exception | None = None


class JobConflictError(RuntimeError):
    """The key already has a job or a reservation."""


class JobAdmissionClosedError(RuntimeError):
    """These jobs are shutting down, so no new ones are accepted."""


@dataclass(eq=False, kw_only=True)
class _Job(Generic[KeyT, JobT]):
    """
    A started job. Only ``work`` is ever cancelled.

    A second task ends the job, because asyncio never enters a task that is cancelled before its first step.
    """

    key: KeyT
    job: JobT
    state: JobState = JobState.WAITING
    holds_slot: bool = False
    asked: JobEnding | None = None
    ending: JobEnding | None = None
    finish_error: Exception | None = None
    work: asyncio.Task[Any] = field(init=False)
    end: asyncio.Task[None] = field(init=False)


class BackgroundJobs(Generic[KeyT, JobT]):
    """
    One owner's background jobs. Jobs of different owners never wait for each other.

    A job is a ``run`` that can be stopped and a ``finish`` that can't, so every job can record how it ended.
    ``finish`` is called exactly once, even when ``asyncio.run`` ends while the job is running. Only a job that
    hasn't started by then ends without it.

    With ``max_running``, further jobs wait in the order they started. Scans keep their own queue instead,
    because their order and state are saved.
    """

    def __init__(self, *, name: str, max_running: int | None = None) -> None:
        """
        Start with no jobs.

        Args:
            name (str): What the jobs are called in logs and errors.
            max_running (int | None): How many jobs can hold a slot at once. None means no limit.

        Raises:
            ValueError: If ``max_running`` is below 1.
        """
        if max_running is not None and max_running < 1:
            raise ValueError(f"max_running must be at least 1, not {max_running}.")
        self._name = name
        self._max_running = max_running
        self._slots: asyncio.Semaphore | None = None
        self._jobs: dict[KeyT, _Job[KeyT, JobT]] = {}
        # Each reservation has its own token, so leaving its block never releases a later one of the same key.
        self._reserved: dict[KeyT, object] = {}
        self._admits = True
        self._shut_down = False

    @contextmanager
    def reserve(self, key: KeyT) -> Generator[None, None, None]:
        """
        Claim a key before saving anything for its job. Leaving the block without starting releases it.

        Args:
            key (KeyT): The key to start a job under.

        Raises:
            JobAdmissionClosedError: If no new jobs are accepted.
            JobConflictError: If the key already has a job or a reservation.
        """
        if not self._admits:
            raise JobAdmissionClosedError(f"{self._name} are shutting down.")
        if key in self._reserved or key in self._jobs:
            raise JobConflictError(f"{self._name} already have a job for {key}.")
        token = object()
        self._reserved[key] = token
        try:
            yield
        finally:
            if self._reserved.get(key) is token:
                del self._reserved[key]

    def start(
        self,
        *,
        key: KeyT,
        job: JobT,
        run: Callable[[], Coroutine[Any, Any, ResultT]],
        finish: Callable[[JobResult[ResultT]], Awaitable[None]],
    ) -> None:
        """
        Start a job under a reserved key and return without waiting for it.

        Both callables see the caller's context variables. An error that ``finish`` raises is logged, and
        reaches whoever waits in ``stop_async`` or ``shutdown_async``.

        Args:
            key (KeyT): A key reserved with ``reserve``. A reservation made before ``stop_admission`` still counts.
            job (JobT): The owner's own object for this job. ``get`` returns it; nothing here reads it.
            run (Callable[[], Coroutine[Any, Any, ResultT]]): The work. It isn't called if the job is stopped
                before it gets a slot.
            finish (Callable[[JobResult[ResultT]], Awaitable[None]]): Called once ``run`` has ended, cleanup
                included. The job keeps its key and slot until it returns.

        Raises:
            JobAdmissionClosedError: If ``shutdown_async`` was called.
            ValueError: If the key isn't reserved.
        """
        if self._shut_down:
            raise JobAdmissionClosedError(f"{self._name} have shut down.")
        if key not in self._reserved:
            raise ValueError(f"Reserve {key} before starting its job.")
        if self._max_running is not None and not self._jobs:
            # A semaphore belongs to the event loop it first waited in, and every slot is free here.
            self._slots = asyncio.Semaphore(self._max_running)
        entry = _Job[KeyT, JobT](key=key, job=job)
        entry.work = asyncio.create_task(self._work_async(entry=entry, run=run), name=f"{self._name}: {key}")
        entry.end = asyncio.create_task(self._end_async(entry=entry, finish=finish), name=f"{self._name}: end {key}")
        del self._reserved[key]
        self._jobs[key] = entry
        # A callback, because an event loop that is ending can cancel the task before its first step.
        entry.end.add_done_callback(lambda _: self._remove(entry))

    def get(self, key: KeyT) -> JobT | None:
        """
        Look up the owner's object of a job that hasn't ended.

        Returns:
            JobT | None: The object passed to ``start``, or None if there is no job or only a reservation.
        """
        entry = self._jobs.get(key)
        return entry.job if entry is not None else None

    def get_state(self, key: KeyT) -> JobState | None:
        """
        Look up what a job or reservation is doing.

        Returns:
            JobState | None: The state, or None if the key is free.
        """
        entry = self._jobs.get(key)
        if entry is not None:
            return entry.state
        return JobState.RESERVED if key in self._reserved else None

    def active_keys(self) -> frozenset[KeyT]:
        """
        List the keys that have a job or a reservation.

        Returns:
            frozenset[KeyT]: The keys.
        """
        return frozenset((*self._jobs, *self._reserved))

    def has_active_work(self) -> bool:
        """
        Report whether there is any job or reservation.

        Returns:
            bool: True while a key is in use.
        """
        return bool(self._jobs or self._reserved)

    async def wait_async(self, key: KeyT, *, timeout: float | None = None) -> None:
        """
        Wait until a job has ended, or the time runs out. This never raises what the job raised.

        Args:
            key (KeyT): The job's key. Without a job, this returns at once.
            timeout (float | None): How many seconds to wait. None waits until the job ends.
        """
        entry = self._jobs.get(key)
        if entry is not None:
            await asyncio.wait([entry.end], timeout=timeout)

    async def stop_async(self, key: KeyT) -> JobEnding | None:
        """
        Stop a job and wait for its ``finish``. Cancelling the caller cancels only its wait.

        Args:
            key (KeyT): The job's key.

        Returns:
            JobEnding | None: How the job ended, which can still be ``COMPLETED``, or None if there is no job.

        Raises:
            Exception: What ``finish`` raised.
        """
        entry = self._jobs.get(key)
        if entry is None:
            return None
        self._ask(entry=entry, ending=JobEnding.STOPPED)
        await asyncio.wait([entry.end])
        if entry.finish_error is not None:
            raise entry.finish_error
        return entry.ending

    def stop_admission(self) -> None:
        """Refuse new reservations. Keys that are already reserved can still start."""
        self._admits = False

    async def shutdown_async(self) -> None:
        """
        Accept no more jobs, stop every job, and wait for each ``finish``.

        Cancelling the caller cancels only its wait. Calling this again is safe. Jobs that an earlier event loop
        left behind are skipped, because they can't run anymore.

        Raises:
            ExceptionGroup: What the ``finish`` calls raised.
        """
        self._admits = False
        self._shut_down = True
        loop = asyncio.get_running_loop()
        entries = [entry for entry in self._jobs.values() if entry.end.get_loop() is loop]
        for entry in entries:
            self._ask(entry=entry, ending=JobEnding.INTERRUPTED)
        if entries:
            await asyncio.wait([entry.end for entry in entries])
        errors = [entry.finish_error for entry in entries if entry.finish_error is not None]
        if errors:
            raise ExceptionGroup(f"{self._name} couldn't record how they ended.", errors)

    @staticmethod
    def _ask(*, entry: _Job[KeyT, JobT], ending: JobEnding) -> None:
        # Cancelled once: a second cancel would cut the cleanup that the first one started short.
        if entry.asked is None and not entry.work.done():
            entry.asked = ending
            entry.work.cancel()

    async def _work_async(self, *, entry: _Job[KeyT, JobT], run: Callable[[], Coroutine[Any, Any, ResultT]]) -> ResultT:
        if self._slots is not None:
            await self._slots.acquire()
            entry.holds_slot = True
        entry.state = JobState.RUNNING
        return await run()

    async def _end_async(
        self, *, entry: _Job[KeyT, JobT], finish: Callable[[JobResult[ResultT]], Awaitable[None]]
    ) -> None:
        try:
            while not entry.work.done():
                # Only an event loop that is ending cancels this task. The job's work is cancelled then too.
                with suppress(asyncio.CancelledError):
                    await asyncio.wait([entry.work])
            entry.state = JobState.FINISHING
            result = self._get_result(entry)
            entry.ending = result.ending
            await finish(result)
        except (Exception, asyncio.CancelledError) as error:
            # A cancelled finish may not have recorded anything, so it counts as an error too.
            if isinstance(error, asyncio.CancelledError):
                entry.finish_error = RuntimeError("Recording how the job ended was cancelled.")
            else:
                entry.finish_error = error
            logger.exception(f"{self._name}: couldn't finish the job for {entry.key}.")

    def _remove(self, entry: _Job[KeyT, JobT]) -> None:
        del self._jobs[entry.key]
        if self._slots is not None and entry.holds_slot:
            self._slots.release()

    @staticmethod
    def _get_result(entry: _Job[KeyT, JobT]) -> JobResult[Any]:
        if entry.work.cancelled():
            return JobResult(ending=entry.asked or JobEnding.INTERRUPTED)
        error = entry.work.exception()
        if error is None:
            return JobResult(ending=JobEnding.COMPLETED, value=entry.work.result())
        # Anything else, such as KeyboardInterrupt, ends the process rather than failing the job.
        return (
            JobResult(ending=JobEnding.FAILED, error=error)
            if isinstance(error, Exception)
            else JobResult(ending=JobEnding.INTERRUPTED)
        )
