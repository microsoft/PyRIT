# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the DetectTargetCapabilities initializer."""

import asyncio
import logging
from collections.abc import Callable, Iterator
from unittest.mock import AsyncMock, patch

import pytest
from unit.async_utils import settle_tasks_async, wait_for_completion_async, wait_for_event_async
from unit.mocks import MockPromptTarget

from pyrit.models import TargetCapabilities
from pyrit.prompt_target import PromptTarget, RoundRobinTarget
from pyrit.prompt_target.common.discover_target_capabilities import CapabilityDiscoveryError, exclusive_detection_async
from pyrit.registry import TargetRegistry, owner_metadata
from pyrit.setup import IN_MEMORY, capability_detection, initialize_pyrit_async
from pyrit.setup.capability_detection import defer_capability_detection
from pyrit.setup.initializers import DetectTargetCapabilities
from pyrit.setup.pyrit_initializer import PyRITInitializer

_DISCOVER = "pyrit.setup.capability_detection.discover_target_capabilities_async"


class _ProbedTarget(MockPromptTarget):
    """A target whose class has capability checks."""

    _SUPPORTS_CHAT_CAPABILITY_PROBES = True


@pytest.fixture(autouse=True)
def registry(patch_central_database: None) -> Iterator[TargetRegistry]:
    TargetRegistry.reset_registry_singleton()
    capability_detection._detection = None
    yield TargetRegistry.get_registry_singleton()
    capability_detection._detection = None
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
        assert capability_detection._detection is not None
        await wait_for_completion_async(future=capability_detection._detection)
    return [call.kwargs["target"] for call in discover.await_args_list]


async def test_detection_applies_what_every_registered_target_supports_async(registry: TargetRegistry) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    registry.instances.register(first, name="first")
    registry.instances.register(second, name="second")

    assert await _detect_async(_discover()) == [first, second]

    assert first.capabilities.supports_json_output
    assert second.capabilities.supports_json_output


async def test_initializer_returns_before_detection_finishes_async(registry: TargetRegistry) -> None:
    target = _ProbedTarget()
    registry.instances.register(target, name="target")
    started, never = asyncio.Event(), asyncio.Event()

    async def wait_async(**_: object) -> None:
        started.set()
        await never.wait()

    with patch(_DISCOVER, side_effect=wait_async):
        await DetectTargetCapabilities().initialize_async()
        detection = capability_detection._detection
        assert detection is not None
        await wait_for_event_async(event=started, tasks=[detection])
        assert not detection.done()
        detection.cancel()
        await settle_tasks_async(detection)


async def test_failed_target_keeps_its_capabilities_and_the_rest_are_checked_async(
    registry: TargetRegistry, caplog: pytest.LogCaptureFixture
) -> None:
    broken, working = _ProbedTarget(id="broken"), _ProbedTarget(id="working")
    declared = broken.capabilities
    registry.instances.register(broken, name="a_broken")
    registry.instances.register(working, name="b_working")

    def change(target: PromptTarget) -> dict[str, bool]:
        if target is broken:
            raise CapabilityDiscoveryError("credentials rejected")
        return {"supports_json_output": True}

    with caplog.at_level(logging.WARNING):
        await _detect_async(_discover(change))

    assert broken.capabilities == declared
    assert broken.capability_detection_error == "credentials rejected"
    assert working.capability_detection_error is None
    assert working.capabilities.supports_json_output
    assert "target 'a_broken': credentials rejected" in caplog.text


async def test_targets_without_checks_and_private_targets_are_sent_nothing_async(registry: TargetRegistry) -> None:
    registry.instances.register(MockPromptTarget(), name="no_checks")
    registry.instances.register(_ProbedTarget(), name="private", metadata=owner_metadata("someone", private=True))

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

    await _detect_async(_discover(change))

    assert round_robin.capabilities == declared
    assert round_robin.capability_detection_error == "Inner target 2: unavailable"

    # The round robin reads the inner target's error, so it goes away with it.
    second._reset_credential_status()
    assert round_robin.capability_detection_error is None


async def test_detection_stops_when_the_registry_is_replaced_async(registry: TargetRegistry) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    registry.instances.register(first, name="first")
    registry.instances.register(second, name="second")

    def replace_registry(_: PromptTarget) -> dict[str, bool]:
        TargetRegistry.reset_registry_singleton()
        return {}

    assert await _detect_async(_discover(replace_registry)) == [first]


async def test_deferred_detection_checks_targets_registered_before_it_starts_async(registry: TargetRegistry) -> None:
    restored = _ProbedTarget()
    discover = _discover()
    with patch(_DISCOVER, discover):
        with defer_capability_detection() as start_detection:
            await DetectTargetCapabilities().initialize_async()
            await asyncio.sleep(0)
            registry.instances.register(restored, name="restored")
            discover.assert_not_awaited()
            start_detection()
        assert capability_detection._detection is not None
        await wait_for_completion_async(future=capability_detection._detection)

    assert [call.kwargs["target"] for call in discover.await_args_list] == [restored]


async def test_initializing_again_replaces_a_running_detection_async(registry: TargetRegistry) -> None:
    with defer_capability_detection():
        await DetectTargetCapabilities().initialize_async()
        first = capability_detection._detection
        await DetectTargetCapabilities().initialize_async()
        second = capability_detection._detection
    assert first is not None and second is not None
    await asyncio.wait([first])

    assert first.cancelled()
    assert not second.done()
    second.cancel()
    await settle_tasks_async(second)


async def test_target_deleted_while_it_waits_is_sent_nothing_async(registry: TargetRegistry) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    registry.instances.register(first, name="first")
    registry.instances.register(second, name="second")

    def delete_second(_: PromptTarget) -> dict[str, bool]:
        registry.instances.unregister("second")
        return {}

    assert await _detect_async(_discover(delete_second)) == [first]


async def test_failure_with_replaced_credentials_is_not_recorded_async(registry: TargetRegistry) -> None:
    target = _ProbedTarget()
    registry.instances.register(target, name="target")

    def replace_credentials(_: PromptTarget) -> dict[str, bool]:
        target._reset_credential_status()
        raise CapabilityDiscoveryError("expired key")

    await _detect_async(_discover(replace_credentials))

    assert target.capability_detection_error is None


async def test_target_another_detection_just_checked_is_not_checked_again_async(registry: TargetRegistry) -> None:
    target = _ProbedTarget()
    registry.instances.register(target, name="target")
    discover = _discover()

    with patch(_DISCOVER, discover):
        async with exclusive_detection_async(targets=[target]):
            await DetectTargetCapabilities().initialize_async()
            detection = capability_detection._detection
            assert detection is not None
            await asyncio.sleep(0)
            target.apply_detected_capabilities(
                capabilities=target.capabilities.model_copy(update={"supports_json_output": True})
            )
        await wait_for_completion_async(future=detection)

    discover.assert_not_awaited()


async def test_target_a_user_checks_before_its_turn_is_not_checked_again_async(registry: TargetRegistry) -> None:
    first, second = _ProbedTarget(id="first"), _ProbedTarget(id="second")
    registry.instances.register(first, name="first")
    registry.instances.register(second, name="second")

    def check_second(_: PromptTarget) -> dict[str, bool]:
        second.apply_detected_capabilities(
            capabilities=second.capabilities.model_copy(update={"supports_json_output": True})
        )
        return {}

    assert await _detect_async(_discover(check_second)) == [first]
    assert second.capabilities.supports_json_output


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


async def test_detection_covers_targets_that_later_initializers_register_async(patch_central_database: None) -> None:
    late = _ProbedTarget()

    class RegisterLate(PyRITInitializer):
        """Register a target after yielding to the event loop."""

        async def initialize_async(self) -> None:
            await asyncio.sleep(0)
            TargetRegistry.get_registry_singleton().instances.register(late, name="late")

    discover = _discover()
    with patch(_DISCOVER, discover):
        await initialize_pyrit_async(
            memory_db_type=IN_MEMORY, initializers=[DetectTargetCapabilities(), RegisterLate()], load_defaults=False
        )
        detection = capability_detection._detection
        assert detection is not None
        await wait_for_completion_async(future=detection)

    assert [call.kwargs["target"] for call in discover.await_args_list] == [late]


async def test_reading_the_initializers_info_starts_no_detection_async() -> None:
    await DetectTargetCapabilities.get_info_async()

    assert capability_detection._detection is None
