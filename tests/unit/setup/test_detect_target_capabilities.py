# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the DetectTargetCapabilities initializer."""

import asyncio
import logging
from collections.abc import Callable, Iterator
from unittest.mock import AsyncMock, patch

import pytest
from unit.async_utils import wait_for_event_async
from unit.mocks import MockPromptTarget

from pyrit.auth import caller_principal_scope
from pyrit.common import Singleton
from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.models import TargetCapabilities
from pyrit.prompt_target import PromptTarget, RoundRobinTarget
from pyrit.prompt_target.common.discover_target_capabilities import CapabilityDiscoveryError
from pyrit.registry import TargetRegistry, owner_metadata
from pyrit.setup import IN_MEMORY, initialize_pyrit_async
from pyrit.setup.initializers import DetectTargetCapabilities

_DISCOVER = "pyrit.prompt_target.discover_target_capabilities_async"


class _ProbedTarget(MockPromptTarget):
    """A target whose class has capability checks."""

    _SUPPORTS_CHAT_CAPABILITY_PROBES = True


@pytest.fixture(autouse=True)
def registry(patch_central_database: None) -> Iterator[TargetRegistry]:
    TargetRegistry.reset_registry_singleton()
    yield TargetRegistry.get_registry_singleton()
    TargetRegistry.reset_registry_singleton()


def _discover(
    change: Callable[[PromptTarget], dict[str, bool]] = lambda _: {"supports_json_output": True},
) -> AsyncMock:
    async def discover_async(*, target: PromptTarget, **_: object) -> TargetCapabilities:
        return target.capabilities.model_copy(update=change(target))

    return AsyncMock(side_effect=discover_async)


async def _detect_async(discover: AsyncMock) -> list[PromptTarget]:
    """Run detection to the end and return the targets it checked, in order."""
    with patch(_DISCOVER, discover):
        await DetectTargetCapabilities().initialize_async()
    return [call.kwargs["target"] for call in discover.await_args_list]


async def test_detection_applies_what_every_registered_target_supports_async(registry: TargetRegistry) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    registry.instances.register(first, name="first")
    registry.instances.register(second, name="second")

    assert await _detect_async(_discover()) == [first, second]

    assert first.capabilities.supports_json_output
    assert second.capabilities.supports_json_output


@pytest.mark.parametrize("memory_is_new", [True, False])
async def test_stopping_setup_while_it_detects_stops_the_checks_before_memory_closes_async(
    registry: TargetRegistry, monkeypatch: pytest.MonkeyPatch, memory_is_new: bool
) -> None:
    for name in ("first", "second"):
        registry.instances.register(_ProbedTarget(id=name), name=name)
    if memory_is_new:
        monkeypatch.setattr(CentralMemory, "_memory_instance", None)
        monkeypatch.setattr(Singleton, "_instances", {})
    initializer = DetectTargetCapabilities()
    initializer.background = False
    checking = asyncio.Event()
    events: list[str] = []
    dispose_engine_async = SQLiteMemory.dispose_engine_async

    async def discover_async(**_: object) -> None:
        events.append("check started")
        checking.set()
        try:
            await asyncio.Event().wait()
        finally:
            events.append("check stopped")

    async def dispose_async(memory: SQLiteMemory) -> None:
        events.append("memory closed")
        await dispose_engine_async(memory)

    with patch(_DISCOVER, discover_async), patch.object(SQLiteMemory, "dispose_engine_async", dispose_async):
        setup = asyncio.create_task(
            initialize_pyrit_async(memory_db_type=IN_MEMORY, initializers=[initializer], load_defaults=False)
        )
        await wait_for_event_async(event=checking, tasks=[setup])
        setup.cancel()
        with pytest.raises(asyncio.CancelledError):
            await setup

    assert events == ["check started", "check stopped", *(["memory closed"] if memory_is_new else [])]
    entries = registry.instances.get_all_instances()
    assert [registry.get_capability_detection_state(entry.instance) for entry in entries] == [None, None]


async def test_failed_target_keeps_its_capabilities_and_the_rest_are_checked_async(
    registry: TargetRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    broken, working = _ProbedTarget(id="broken"), _ProbedTarget(id="working")
    declared = broken.capabilities
    registry.instances.register(broken, name="a_broken")
    registry.instances.register(working, name="b_working")

    def reject() -> None:
        raise KeyError("key-" + "1234")

    def change(target: PromptTarget) -> dict[str, bool]:
        if target is broken:
            try:
                reject()
            except KeyError as error:
                raise CapabilityDiscoveryError("credentials rejected") from error
        return {"supports_json_output": True}

    with caplog.at_level(logging.DEBUG):
        await _detect_async(_discover(change))

    assert broken.capabilities == declared
    assert broken.capability_detection_error == "credentials rejected"
    assert working.capability_detection_error is None
    assert working.capabilities.supports_json_output
    assert "target 'a_broken': credentials rejected" in caplog.text
    assert ", in reject\n" in caplog.text
    assert "key-1234" not in caplog.text


async def test_targets_without_checks_and_private_targets_are_sent_nothing_async(registry: TargetRegistry) -> None:
    registry.instances.register(MockPromptTarget(), name="no_checks")
    registry.instances.register(_ProbedTarget(), name="private", metadata=owner_metadata("someone", private=True))

    # The owner's own code can see the private target, but this still leaves it to them to detect.
    with caller_principal_scope("someone"):
        assert await _detect_async(_discover()) == []


async def test_round_robin_combines_its_inner_targets_without_checking_them_again_async(
    registry: TargetRegistry,
) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    round_robin = RoundRobinTarget(targets=[first, second])
    registry.instances.register(first, name="first")
    registry.instances.register(first, name="first_alias")
    registry.instances.register(round_robin, name="round_robin")

    checked = await _detect_async(
        _discover(lambda target: {"supports_json_output": True, "supports_json_schema": target is first})
    )

    assert checked == [first, second]
    assert round_robin.capabilities.supports_json_output
    assert not round_robin.capabilities.supports_json_schema


async def test_round_robin_keeps_its_capabilities_when_an_inner_target_fails_async(registry: TargetRegistry) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    round_robin = RoundRobinTarget(targets=[first, second])
    declared = round_robin.capabilities
    registry.instances.register(round_robin, name="round_robin")

    def change(target: PromptTarget) -> dict[str, bool]:
        if target is second:
            raise CapabilityDiscoveryError("unavailable")
        return {"supports_json_output": True}

    round_robin.record_capability_detection_error(reason="Detection timed out.")
    await _detect_async(_discover(change))

    assert round_robin.capabilities == declared
    assert round_robin.capability_detection_error == "Inner target 2: unavailable"

    # The round robin reads the inner target's error, so it goes away with it.
    second._reset_credential_status()
    assert round_robin.capability_detection_error is None


async def test_round_robin_is_left_alone_after_a_registered_inner_target_failed_async(registry: TargetRegistry) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    round_robin = RoundRobinTarget(targets=[first, second])
    declared = round_robin.capabilities
    assert declared.supports_multi_turn
    registry.instances.register(first, name="first")
    registry.instances.register(second, name="second")
    registry.instances.register(round_robin, name="round_robin")

    def change(target: PromptTarget) -> dict[str, bool]:
        if target is second:
            raise CapabilityDiscoveryError("unavailable")
        return {"supports_multi_turn": False}

    # Checking the failed inner target again, or combining without it, would change what the round robin declares.
    assert await _detect_async(_discover(change)) == [first, second]
    assert not first.capabilities.supports_multi_turn
    assert round_robin.capabilities == declared


async def test_round_robin_does_not_trust_an_inner_target_whose_failure_was_cleared_async(
    registry: TargetRegistry,
) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    round_robin = RoundRobinTarget(targets=[first, second])
    declared = round_robin.configuration
    registry.instances.register(first, name="first")
    registry.instances.register(second, name="second")
    registry.instances.register(round_robin, name="round_robin")

    def change(target: PromptTarget) -> dict[str, bool]:
        if target is first:
            raise CapabilityDiscoveryError("bad key")
        first._reset_credential_status()
        return {"supports_json_output": True}

    await _detect_async(_discover(change))

    assert first.capability_detection_error is None
    assert round_robin.configuration is declared
    assert round_robin.capability_detection_error == "Inner target 1 (_ProbedTarget): bad key"


async def test_checking_a_round_robin_clears_an_inner_targets_old_error_async(registry: TargetRegistry) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    round_robin = RoundRobinTarget(targets=[first, second])
    registry.instances.register(round_robin, name="round_robin")
    second.record_capability_detection_error(reason="unavailable")
    assert round_robin.capability_detection_error == "Inner target 2: unavailable"

    await _detect_async(_discover())

    assert second.capability_detection_error is None
    assert round_robin.capability_detection_error is None


@pytest.mark.parametrize(
    ("times_out", "reason"),
    [
        (True, "Detection timed out."),
        (False, "The target changed during capability detection, so the result wasn't used. Detect it again."),
    ],
)
async def test_round_robin_does_not_show_an_inner_targets_old_error_as_its_own_failure_async(
    registry: TargetRegistry, monkeypatch: pytest.MonkeyPatch, times_out: bool, reason: str
) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    round_robin = RoundRobinTarget(targets=[first, second])
    registry.instances.register(round_robin, name="round_robin")
    for inner in (first, second):
        inner.record_capability_detection_error(reason="HTTP 429")

    async def fail_async(**_: object) -> TargetCapabilities:
        if times_out:
            await asyncio.Event().wait()
        first._reset_credential_status()
        raise CapabilityDiscoveryError("expired key")

    if times_out:
        monkeypatch.setattr("pyrit.prompt_target.common.discover_target_capabilities.DETECTION_TIMEOUT_SECONDS", 0.1)
    assert await _detect_async(AsyncMock(side_effect=fail_async)) == [first]

    assert round_robin.capability_detection_error == reason
    assert second.capability_detection_error == "HTTP 429"


async def test_result_is_dropped_when_the_target_is_replaced_during_its_check_async(registry: TargetRegistry) -> None:
    target, replacement = _ProbedTarget(id="target"), _ProbedTarget(id="replacement")
    registry.instances.register(target, name="target")

    def replace(_: PromptTarget) -> dict[str, bool]:
        registry.instances.unregister("target")
        registry.instances.register(replacement, name="target")
        return {"supports_json_output": True}

    assert await _detect_async(_discover(replace)) == [target]
    assert not target.capabilities.supports_json_output
    assert not replacement.capabilities.supports_json_output


async def test_target_deleted_while_it_waits_is_sent_nothing_async(registry: TargetRegistry) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    registry.instances.register(first, name="first")
    registry.instances.register(second, name="second")

    def delete_second(_: PromptTarget) -> dict[str, bool]:
        registry.instances.unregister("second")
        return {}

    assert await _detect_async(_discover(delete_second)) == [first]


@pytest.mark.parametrize("while_checking", [True, False])
async def test_target_with_another_name_is_still_checked_after_one_is_deleted_async(
    registry: TargetRegistry, while_checking: bool
) -> None:
    other, target = _ProbedTarget(id="other"), _ProbedTarget(id="target")
    registry.instances.register(other, name="a_other")
    registry.instances.register(target, name="b_target")
    registry.instances.register(target, name="c_alias")

    def delete_a_name(checked: PromptTarget) -> dict[str, bool]:
        if (checked is target) is while_checking:
            registry.instances.unregister("b_target")
        return {"supports_json_output": True}

    assert await _detect_async(_discover(delete_a_name)) == [other, target]

    assert target.capabilities.supports_json_output
    assert target.capability_detection_error is None


async def test_failure_that_quotes_a_key_is_shown_and_logged_without_it_async(
    registry: TargetRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    alone, *inner_targets = [_ProbedTarget(id=name) for name in ("alone", "first", "second")]
    round_robin = RoundRobinTarget(targets=inner_targets)
    registry.instances.register(alone, name="alone")
    registry.instances.register(round_robin, name="round_robin")
    key = "key-" + "1234"

    def reject(_: PromptTarget) -> dict[str, bool]:
        raise CapabilityDiscoveryError(f"Incorrect API key {key}")

    with (
        patch.object(_ProbedTarget, "_credential_values", return_value=(key,)),
        caplog.at_level(logging.DEBUG),
    ):
        await _detect_async(_discover(reject))

    for target in (alone, inner_targets[0], round_robin):
        assert "Incorrect API key" in (target.capability_detection_error or "")
        assert key not in (target.capability_detection_error or "")
    assert "target 'round_robin'" in caplog.text
    assert key not in caplog.text


async def test_inner_target_failure_with_replaced_credentials_does_not_blame_the_new_ones_async(
    registry: TargetRegistry,
) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    round_robin = RoundRobinTarget(targets=[first, second])
    registry.instances.register(round_robin, name="round_robin")

    def replace_credentials(target: PromptTarget) -> dict[str, bool]:
        if target is second:
            second._reset_credential_status()
            raise CapabilityDiscoveryError("expired key")
        return {}

    await _detect_async(_discover(replace_credentials))

    assert second.capability_detection_error is None
    assert round_robin.capability_detection_error == (
        "The target changed during capability detection, so the result wasn't used. Detect it again."
    )


async def test_failure_with_replaced_credentials_does_not_blame_the_new_ones_async(registry: TargetRegistry) -> None:
    target = _ProbedTarget()
    registry.instances.register(target, name="target")

    def replace_credentials(_: PromptTarget) -> dict[str, bool]:
        target._reset_credential_status()
        raise CapabilityDiscoveryError("expired key")

    await _detect_async(_discover(replace_credentials))

    assert target.capability_detection_error == (
        "The target changed during capability detection, so the result wasn't used. Detect it again."
    )


async def test_change_made_during_the_checks_is_kept_async(registry: TargetRegistry) -> None:
    target = _ProbedTarget()
    registry.instances.register(target, name="target")
    changed = target.capabilities.model_copy(update={"supports_json_schema": True})

    def change_target(_: PromptTarget) -> dict[str, bool]:
        target.apply_capabilities(capabilities=changed)
        return {"supports_json_schema": False}

    await _detect_async(_discover(change_target))

    assert target.capabilities == changed


async def test_round_robin_a_user_checks_during_detection_keeps_that_result_async(registry: TargetRegistry) -> None:
    round_robin = RoundRobinTarget(targets=[_ProbedTarget(id="first"), _ProbedTarget(id="second")])
    registry.instances.register(round_robin, name="round_robin")
    newer = round_robin.capabilities.model_copy(update={"supports_json_schema": True})

    def check_round_robin(_: PromptTarget) -> dict[str, bool]:
        round_robin.apply_detected_capabilities(capabilities=newer)
        return {"supports_json_output": True}

    await _detect_async(_discover(check_round_robin))

    assert round_robin.capabilities == newer


async def test_reading_the_initializers_info_sends_nothing_async(registry: TargetRegistry) -> None:
    registry.instances.register(_ProbedTarget(), name="target")
    discover = _discover()

    with patch(_DISCOVER, discover):
        await DetectTargetCapabilities.get_info_async()

    discover.assert_not_awaited()
