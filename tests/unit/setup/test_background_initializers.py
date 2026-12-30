# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for initializers that run in the background."""

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import nullcontext
from unittest.mock import AsyncMock, patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS

from pyrit.common.background_jobs import JobConflictError
from pyrit.registry import TargetRegistry
from pyrit.setup import (
    IN_MEMORY,
    ConfigurationLoader,
    background_initializers,
    get_initializer_jobs,
    initialize_pyrit_async,
)
from pyrit.setup.background_initializers import hold_last_initializers, stop_background_initializers_async
from pyrit.setup.pyrit_initializer import PyRITInitializer


class _Record(PyRITInitializer):
    """Record when it ran, after waiting for an optional gate."""

    def __init__(self, *, ran: list[str], name: str, gate: asyncio.Event | None = None) -> None:
        super().__init__()
        self._ran, self._name, self._gate = ran, name, gate

    async def initialize_async(self) -> None:
        if self._gate is not None:
            await self._gate.wait()
        self._ran.append(self._name)


class _RecordInBackground(_Record):
    """Record in the background."""

    background = True


class _RecordLast(_Record):
    """Record after the other initializers."""

    runs_last = True


class _RejectSetting(_RecordInBackground):
    """Reject its configuration."""

    async def check_configuration_async(self) -> None:
        raise ValueError("No such dataset")


class _FailInBackground(PyRITInitializer):
    """Fail in the background with a secret in the error's URL."""

    background = True

    async def initialize_async(self) -> None:
        raise PermissionError("401 for https://example.test/data?token=hunter2")


@pytest.fixture(autouse=True)
async def no_leftover_tasks(patch_central_database: None) -> AsyncIterator[None]:
    yield
    await stop_background_initializers_async()


async def _initialize_async(*initializers: PyRITInitializer) -> None:
    await initialize_pyrit_async(memory_db_type=IN_MEMORY, initializers=initializers, load_defaults=False)


async def _finish_async() -> None:
    jobs = get_initializer_jobs()
    for key in jobs.active_keys():
        await jobs.wait_async(key)


async def test_setup_starts_background_initializers_last_and_does_not_wait_async() -> None:
    ran: list[str] = []
    gate = asyncio.Event()

    await _initialize_async(
        _RecordInBackground(ran=ran, name="slow", gate=gate),
        _RecordInBackground(ran=ran, name="quick"),
        _Record(ran=ran, name="normal"),
    )
    assert ran == ["normal"]

    await asyncio.sleep(0)
    assert ran == ["normal", "quick"]
    gate.set()
    await _finish_async()
    assert ran == ["normal", "quick", "slow"]


async def test_a_caller_can_see_what_still_runs_and_wait_for_it_async() -> None:
    ran: list[str] = []
    gate = asyncio.Event()
    slow = _RecordInBackground(ran=ran, name="slow", gate=gate)
    quick = _RecordInBackground(ran=ran, name="quick")
    await _initialize_async(slow, quick)
    assert get_initializer_jobs().active_keys() == {slow, quick}
    assert get_initializer_jobs().get(slow) is slow

    await get_initializer_jobs().wait_async(quick)
    assert get_initializer_jobs().active_keys() == {slow}

    gate.set()
    await get_initializer_jobs().wait_async(slow)
    assert not get_initializer_jobs().has_active_work()
    assert ran == ["quick", "slow"]


async def test_turning_background_off_makes_setup_wait_async() -> None:
    ran: list[str] = []
    initializer = _RecordInBackground(ran=ran, name="waited_for")
    initializer.background = False

    await _initialize_async(initializer)

    assert ran == ["waited_for"]


@pytest.mark.parametrize("raises", [True, False])
async def test_a_wrong_setting_stops_setup_before_any_background_initializer_starts_async(raises: bool) -> None:
    ran: list[str] = []

    with pytest.raises(ValueError, match="No such dataset") if raises else nullcontext():
        await initialize_pyrit_async(
            memory_db_type=IN_MEMORY,
            initializers=[
                _RecordInBackground(ran=ran, name="other"),
                _RejectSetting(ran=ran, name="rejected"),
                _Record(ran=ran, name="normal"),
            ],
            raise_on_initializer_error=raises,
        )
    await _finish_async()

    assert ran == (["normal"] if raises else ["normal", "other"])


async def test_an_initializer_that_runs_last_is_waited_for_after_the_others_async() -> None:
    ran: list[str] = []

    await _initialize_async(
        _RecordInBackground(ran=ran, name="background"),
        _RecordLast(ran=ran, name="last"),
        _Record(ran=ran, name="normal"),
    )

    assert ran == ["normal", "last"]
    await _finish_async()
    assert ran == ["normal", "last", "background"]


@pytest.mark.parametrize("raises", [True, False])
async def test_an_initializer_that_runs_last_fails_setup_unless_errors_are_skipped_async(
    raises: bool, caplog: pytest.LogCaptureFixture
) -> None:
    ran: list[str] = []
    failing = _FailInBackground()
    failing.background, failing.runs_last = False, True

    with hold_last_initializers() as held:
        await initialize_pyrit_async(
            memory_db_type=IN_MEMORY,
            initializers=[failing, _RecordLast(ran=ran, name="last")],
            raise_on_initializer_error=raises,
        )
        with pytest.raises(PermissionError) if raises else nullcontext():
            for run_async in held:
                await run_async()

    assert ran == ([] if raises else ["last"])
    assert "Error executing initializer _FailInBackground" in caplog.text


async def test_background_failure_is_logged_with_its_traceback_but_not_its_secrets_async(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ran: list[str] = []

    with caplog.at_level(logging.ERROR):
        await _initialize_async(_FailInBackground(), _RecordInBackground(ran=ran, name="other"))
        await _finish_async()

    assert ran == ["other"]
    assert "Background initializer _FailInBackground failed:\nTraceback" in caplog.text
    assert "in initialize_async" in caplog.text
    assert "PermissionError: 401" in caplog.text
    assert "hunter2" not in caplog.text


@pytest.mark.parametrize("starts", [True, False])
async def test_held_initializers_run_only_when_started_async(starts: bool) -> None:
    ran: list[str] = []

    with hold_last_initializers() as held:
        await _initialize_async(_RecordInBackground(ran=ran, name="held"), _RecordLast(ran=ran, name="last"))
        await asyncio.sleep(0)
        assert ran == []
        if starts:
            for run_async in held:
                assert not get_initializer_jobs().has_active_work()
                await run_async()
            assert ran == ["last"]
    await _finish_async()

    assert ran == (["last", "held"] if starts else [])


async def test_initializing_again_stops_what_still_runs_async(caplog: pytest.LogCaptureFixture) -> None:
    ran: list[str] = []
    caplog.set_level(logging.INFO, logger=background_initializers.__name__)
    await _initialize_async(_RecordInBackground(ran=ran, name="first", gate=asyncio.Event()))

    await _initialize_async(_RecordInBackground(ran=ran, name="second"))
    await _finish_async()

    assert "Background initializer _RecordInBackground was stopped before it finished" in caplog.text
    assert ran == ["second"]


def test_setup_works_after_another_event_loop_left_an_initializer_running(patch_central_database: None) -> None:
    ran: list[str] = []
    abandoned = asyncio.new_event_loop()
    left = _RecordInBackground(ran=ran, name="left", gate=asyncio.Event())
    abandoned.run_until_complete(_initialize_async(left))
    pending = asyncio.all_tasks(abandoned)

    async def initialize_again_async() -> None:
        await _initialize_async(_RecordInBackground(ran=ran, name="second"))
        await _finish_async()

    try:
        asyncio.run(asyncio.wait_for(initialize_again_async(), timeout=TEST_WATCHDOG_SECONDS))
    finally:
        for task in pending:
            task.cancel()
        abandoned.run_until_complete(asyncio.gather(*pending, return_exceptions=True))
        abandoned.close()

    assert ran == ["second"]


async def test_failed_setup_stops_the_background_initializers_it_started_async() -> None:
    ran: list[str] = []
    slow = _RecordInBackground(ran=ran, name="slow", gate=asyncio.Event())

    with pytest.raises(JobConflictError):
        await _initialize_async(slow, slow)

    assert not get_initializer_jobs().has_active_work()
    assert ran == []


async def test_initializing_again_stops_capability_detection_async() -> None:
    with patch.object(TargetRegistry, "stop_capability_detection_async", AsyncMock()) as stop:
        await _initialize_async()

    stop.assert_awaited_once()


async def test_detection_stops_after_the_initializers_even_when_stopping_them_fails_async() -> None:
    stopped: list[str] = []

    async def fail_async() -> None:
        stopped.append("initializers")
        raise RuntimeError("stop failed")

    async def stop_detection_async(_: TargetRegistry) -> None:
        stopped.append("detection")

    with (
        patch.object(background_initializers, "stop_background_initializers_async", fail_async),
        patch.object(TargetRegistry, "stop_capability_detection_async", stop_detection_async),
        pytest.raises(RuntimeError, match="stop failed"),
    ):
        await background_initializers.stop_background_work_async()

    assert stopped == ["initializers", "detection"]


def test_configuration_can_make_startup_wait() -> None:
    config = ConfigurationLoader(
        initializers=["load_datasets", {"name": "load_datasets", "background": False}, "load_default_datasets"]
    )

    assert [initializer.background for initializer in config.resolve_initializers()] == [True, False, False]


def test_configuration_refuses_background_for_an_initializer_that_does_not_support_it() -> None:
    config = ConfigurationLoader(initializers=[{"name": "target", "background": True}])

    with pytest.raises(ValueError, match="'target' doesn't support running in the background"):
        config.resolve_initializers()


def test_configuration_refuses_a_background_value_that_is_not_a_boolean() -> None:
    with pytest.raises(TypeError, match="'background' must be a bool"):
        ConfigurationLoader(initializers=[{"name": "load_datasets", "background": "yes"}])
