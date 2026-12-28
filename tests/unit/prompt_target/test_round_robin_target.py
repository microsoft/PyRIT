# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
from contextlib import ExitStack
from functools import partial
from unittest.mock import AsyncMock, patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget

from pyrit.models import CapabilityName, Message, PromptDataType
from pyrit.prompt_target import OpenAIChatTarget, RoundRobinTarget, TargetCapabilities, TargetConfiguration

# ── Construction validation ──────────────────────────────────────────────────


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("error", [None, ValueError, asyncio.CancelledError])
async def test_dispatch_capabilities_are_scoped_and_restored_async(error: type[BaseException] | None) -> None:
    children = [MockPromptTarget(), MockPromptTarget()]
    parent = RoundRobinTarget(targets=children)
    parent.apply_capabilities(capabilities=parent.capabilities.model_copy(update={"supports_json_output": True}))
    configurations = [child.configuration for child in children]
    identifiers = [child.get_identifier().hash for child in children]

    async def send_async(*, target: MockPromptTarget, normalized_conversation: list[Message]) -> list[Message]:
        config = target._get_json_response_config(message_piece=normalized_conversation[-1].get_piece())
        assert config.enabled
        index = children.index(target)
        assert target.configuration is configurations[index]
        assert not target.configuration.capabilities.supports_json_output
        assert target.get_identifier().hash == identifiers[index]
        assert all(not other.capabilities.supports_json_output for other in children if other is not target)
        if error is not None:
            raise error("Dispatch interrupted")
        return [Message.from_prompt(role="assistant", prompt="{}")]

    with ExitStack() as stack:
        for child in children:
            stack.enter_context(
                patch.object(
                    child, "_send_prompt_to_target_async", new=AsyncMock(side_effect=partial(send_async, target=child))
                )
            )
        message = Message.from_prompt(role="user", prompt="Return JSON.")
        message.get_piece().prompt_metadata["response_format"] = "json"
        if error is None:
            await parent.send_prompt_async(message=message)
        else:
            with pytest.raises(error):
                await parent.send_prompt_async(message=message)
        for child in children:
            assert not child.capabilities.supports_json_output
            with pytest.raises(ValueError, match="JSON response format"):
                await child.send_prompt_async(message=message)
    assert all(child.configuration is original for child, original in zip(children, configurations, strict=True))


@pytest.mark.usefixtures("patch_central_database")
async def test_dispatch_capabilities_do_not_leak_to_concurrent_child_send_async() -> None:
    children = [MockPromptTarget(), MockPromptTarget()]
    parent = RoundRobinTarget(targets=children)
    parent.apply_capabilities(capabilities=parent.capabilities.model_copy(update={"supports_json_output": True}))
    entered = asyncio.Event()
    release = asyncio.Event()
    original = children[0].configuration

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        config = children[0]._get_json_response_config(message_piece=normalized_conversation[-1].get_piece())
        assert config.enabled
        entered.set()
        await asyncio.wait_for(release.wait(), timeout=TEST_WATCHDOG_SECONDS)
        return [Message.from_prompt(role="assistant", prompt="{}")]

    with patch.object(children[0], "_send_prompt_to_target_async", new=AsyncMock(side_effect=send_async)):
        message = Message.from_prompt(role="user", prompt="Return JSON.")
        message.get_piece().prompt_metadata["response_format"] = "json"
        sending = asyncio.create_task(parent.send_prompt_async(message=message))
        try:
            await asyncio.wait_for(entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
            assert children[0].configuration is original
            assert not children[0].capabilities.supports_json_output
            with pytest.raises(ValueError, match="JSON response format"):
                await children[0].send_prompt_async(message=message)
        finally:
            release.set()
            responses = await sending
        assert responses[0].get_piece().original_value == "{}"
    assert children[0].configuration is original
    assert not children[0].capabilities.supports_json_output


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_fewer_than_two_targets():
    with pytest.raises(ValueError, match="at least 2 targets"):
        RoundRobinTarget(targets=[MockPromptTarget()])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_empty_targets():
    with pytest.raises(ValueError, match="at least 2 targets"):
        RoundRobinTarget(targets=[])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_nested_round_robin():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])
    with pytest.raises(ValueError, match="Nesting RoundRobinTarget"):
        RoundRobinTarget(targets=[rr, rr])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_duplicate_instance():
    t1 = MockPromptTarget()
    with pytest.raises(ValueError, match="same target instance more than once"):
        RoundRobinTarget(targets=[t1, t1])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_mixed_classes():
    from pyrit.prompt_target import TextTarget

    with pytest.raises(ValueError, match="same concrete class"):
        RoundRobinTarget(targets=[MockPromptTarget(), TextTarget()])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_mismatched_weights_length():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    with pytest.raises(ValueError, match="weights length"):
        RoundRobinTarget(targets=[t1, t2], weights=[1, 2, 3])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_zero_weight():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    with pytest.raises(ValueError, match="positive integers"):
        RoundRobinTarget(targets=[t1, t2], weights=[1, 0])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_negative_weight():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    with pytest.raises(ValueError, match="positive integers"):
        RoundRobinTarget(targets=[t1, t2], weights=[1, -1])


@pytest.mark.usefixtures("patch_central_database")
def test_init_succeeds_with_valid_same_class_targets():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])
    assert rr._targets == [t1, t2]
    assert rr._weights == [1, 1]


@pytest.mark.usefixtures("patch_central_database")
def test_init_succeeds_with_weights():
    t1, t2, t3 = MockPromptTarget(), MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2, t3], weights=[2, 1, 1])
    assert rr._weights == [2, 1, 1]
    assert rr._rotation == [0, 0, 1, 2]


# ── Configuration validation ─────────────────────────────────────────────────


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("enabled", [False, True])
def test_prefill_support_requires_all_children(enabled: bool) -> None:
    targets = [MockPromptTarget(), MockPromptTarget()]
    for target in targets:
        target.apply_capabilities(capabilities=target.capabilities.model_copy(update={"supports_prefill": enabled}))
    assert RoundRobinTarget(targets=targets).capabilities.supports_prefill is enabled


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("enabled_first", [False, True])
def test_mixed_prefill_support_is_rejected(enabled_first: bool) -> None:
    targets = [MockPromptTarget(), MockPromptTarget()]
    for target, enabled in zip(targets, [enabled_first, not enabled_first], strict=True):
        target.apply_capabilities(capabilities=target.capabilities.model_copy(update={"supports_prefill": enabled}))
    with pytest.raises(ValueError, match="identical configurations"):
        RoundRobinTarget(targets=targets)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("capability", list(CapabilityName))
def test_aggregate_capabilities_requires_every_child_for_feature_support(capability: CapabilityName) -> None:
    children = [MockPromptTarget(), MockPromptTarget()]
    target = RoundRobinTarget(targets=children)
    supported = children[0].capabilities.model_copy(update={capability.value: True})
    unsupported = supported.model_copy(update={capability.value: False})

    assert target.aggregate_capabilities(child_capabilities=[supported, supported]).includes(capability=capability)
    assert not target.aggregate_capabilities(child_capabilities=[supported, unsupported]).includes(
        capability=capability
    )
    assert not target.aggregate_capabilities(child_capabilities=[unsupported, supported]).includes(
        capability=capability
    )


@pytest.mark.usefixtures("patch_central_database")
def test_aggregate_capabilities_intersects_input_combinations_and_unions_possible_outputs() -> None:
    children = [MockPromptTarget(), MockPromptTarget()]
    target = RoundRobinTarget(targets=children)
    original_configurations = [child.configuration for child in children]
    first = TargetCapabilities(
        input_modalities=frozenset({frozenset({"text"}), frozenset({"text", "image_path"}), frozenset({"audio_path"})}),
        output_modalities=frozenset({frozenset({"text"})}),
    )
    second = TargetCapabilities(
        input_modalities=frozenset({frozenset({"text"}), frozenset({"image_path"}), frozenset({"text", "audio_path"})}),
        output_modalities=frozenset({frozenset({"text", "image_path"})}),
    )

    result = target.aggregate_capabilities(child_capabilities=[first, second])

    assert result.input_modalities == frozenset({frozenset({"text"})})
    assert result.output_modalities == frozenset({frozenset({"text"}), frozenset({"text", "image_path"})})
    assert all(
        child.configuration is original for child, original in zip(children, original_configurations, strict=True)
    )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        ({"*/*"}, {"*/*"}, {"*/*"}),
        ({"*/*"}, {"application/pdf", "text/*"}, {"application/pdf", "text/*"}),
        ({"text/*", "application/pdf"}, {"text/plain", "application/json"}, {"text/plain"}),
        ({"application/pdf"}, {"image/png"}, set()),
    ],
)
def test_aggregate_capabilities_keeps_file_types_every_child_accepts(
    first: set[str], second: set[str], expected: set[str]
) -> None:
    target = RoundRobinTarget(targets=[MockPromptTarget(), MockPromptTarget()])
    capabilities = [TargetCapabilities(input_file_types=frozenset(file_types)) for file_types in (first, second)]

    assert target.aggregate_capabilities(child_capabilities=capabilities).input_file_types == frozenset(expected)
    assert target.aggregate_capabilities(child_capabilities=capabilities[::-1]).input_file_types == frozenset(expected)


@pytest.mark.usefixtures("patch_central_database")
def test_aggregate_capabilities_drops_file_input_without_a_shared_file_type() -> None:
    target = RoundRobinTarget(targets=[MockPromptTarget(), MockPromptTarget()])
    file_input = frozenset({"text", "binary_path"})

    def child(*file_types: str, modalities: frozenset[frozenset[PromptDataType]]) -> TargetCapabilities:
        return TargetCapabilities(input_modalities=modalities, input_file_types=frozenset(file_types))

    text_and_files = frozenset({frozenset({"text"}), file_input})
    result = target.aggregate_capabilities(
        child_capabilities=[
            child("application/pdf", modalities=text_and_files),
            child("text/plain", modalities=text_and_files),
        ]
    )
    assert result.input_modalities == frozenset({frozenset({"text"})})
    assert result.input_file_types == frozenset()

    with pytest.raises(ValueError, match="no shared"):
        target.aggregate_capabilities(
            child_capabilities=[
                child("application/pdf", modalities=frozenset({file_input})),
                child("text/plain", modalities=frozenset({file_input})),
            ]
        )


@pytest.mark.usefixtures("patch_central_database")
def test_aggregate_capabilities_rejects_missing_results_and_disjoint_inputs() -> None:
    target = RoundRobinTarget(targets=[MockPromptTarget(), MockPromptTarget()])
    with pytest.raises(ValueError, match="every round-robin child"):
        target.aggregate_capabilities(child_capabilities=[])
    with pytest.raises(ValueError, match="every round-robin child"):
        target.aggregate_capabilities(child_capabilities=[TargetCapabilities()])
    with pytest.raises(ValueError, match="no shared"):
        target.aggregate_capabilities(
            child_capabilities=[
                TargetCapabilities(),
                TargetCapabilities(input_modalities=frozenset({frozenset({"image_path"})})),
            ]
        )


def _chat_target_declaring(*names: str, parameters: dict[str, object] | None = None) -> OpenAIChatTarget:
    declarations = [
        {"type": "function", "function": {"name": name, "parameters": parameters or {"type": "object"}}}
        for name in names
    ]
    return OpenAIChatTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        extra_body_parameters={"tools": declarations},
    )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "second", [("read_ticket", "send_email"), ("send_email", "read_ticket")], ids=["same-order", "reordered"]
)
async def test_get_tool_definitions_reports_the_tools_every_target_advertises(second: tuple[str, ...]) -> None:
    target = RoundRobinTarget(
        targets=[_chat_target_declaring("read_ticket", "send_email"), _chat_target_declaring(*second)]
    )

    definitions = await target.get_tool_definitions_async()

    assert definitions is not None
    assert [definition.name for definition in definitions] == ["read_ticket", "send_email"]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("names", "parameters"),
    [
        pytest.param(("send_email",), None, id="different-tools"),
        pytest.param(
            ("read_ticket",), {"type": "object", "properties": {"id": {"type": "string"}}}, id="different-definitions"
        ),
    ],
)
async def test_get_tool_definitions_raises_when_targets_advertise_different_tools(
    names: tuple[str, ...], parameters: dict[str, object] | None
) -> None:
    target = RoundRobinTarget(
        targets=[_chat_target_declaring("read_ticket"), _chat_target_declaring(*names, parameters=parameters)]
    )

    with pytest.raises(ValueError, match="must advertise the same function tools") as error:
        await target.get_tool_definitions_async()

    assert f"Tools by target: target 0: ['read_ticket']; target 1: {list(names)}" in str(error.value)


@pytest.mark.usefixtures("patch_central_database")
async def test_get_tool_definitions_reports_none_when_targets_cannot_report_their_tools() -> None:
    target = RoundRobinTarget(targets=[MockPromptTarget(), MockPromptTarget()])

    assert await target.get_tool_definitions_async() is None


@pytest.mark.usefixtures("patch_central_database")
def test_configuration_adopted_from_inner_targets():
    """Round-robin adopts the inner targets' shared configuration unchanged."""
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])

    assert rr.configuration.as_identifier_params() == t1.configuration.as_identifier_params()


@pytest.mark.usefixtures("patch_central_database")
def test_detection_does_not_change_which_targets_can_be_combined():
    """Targets are compared as declared, so a saved round robin can be rebuilt before detection runs again."""
    same, also_same, different = MockPromptTarget(), MockPromptTarget(), MockPromptTarget()
    declared = same.capabilities
    json_schema = declared.model_copy(update={"supports_json_schema": True})
    different._configuration = TargetConfiguration(capabilities=json_schema)
    same.apply_detected_capabilities(capabilities=json_schema)

    rr = RoundRobinTarget(targets=[same, also_same])
    assert rr.capabilities == rr.aggregate_capabilities(child_capabilities=[json_schema, declared])
    assert rr.declared_configuration.capabilities == declared
    assert same.configuration.as_identifier_params() == different.configuration.as_identifier_params()
    with pytest.raises(ValueError, match="identical configurations"):
        RoundRobinTarget(targets=[same, different])


@pytest.mark.usefixtures("patch_central_database")
def test_inner_detection_error_replaces_an_earlier_one_of_the_round_robin():
    """The latest failure is shown, and it's gone once the inner target works again."""
    first, second = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[first, second])
    rr.record_capability_detection_error(reason="Detection timed out.")
    assert rr.capability_detection_error == "Detection timed out."

    first.record_capability_detection_error(reason="HTTP 500")
    rr.record_capability_detection_error(reason="Child 1 failed")
    assert rr.capability_detection_error == "Inner target 1: HTTP 500"

    first.apply_detected_capabilities(capabilities=first.capabilities)
    assert rr.capability_detection_error is None


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_mismatched_capabilities():
    """Targets with different capabilities are rejected."""
    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t2._configuration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_multi_message_pieces=False,
            supports_system_prompt=False,
            supports_editable_history=True,
        )
    )

    with pytest.raises(ValueError, match="identical configurations"):
        RoundRobinTarget(targets=[t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_mismatched_modalities():
    text_only = frozenset({frozenset({"text"})})
    text_and_image = frozenset({frozenset({"text"}), frozenset({"image_path"})})

    t1 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_editable_history=True,
            input_modalities=text_and_image,
            output_modalities=text_only,
        )
    )
    t2 = MockPromptTarget()
    t2._configuration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_editable_history=True,
            input_modalities=text_only,
            output_modalities=text_only,
        )
    )

    with pytest.raises(ValueError, match="identical configurations"):
        RoundRobinTarget(targets=[t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_mismatched_policy():
    from pyrit.prompt_target import (
        CapabilityHandlingPolicy,
        CapabilityName,
        UnsupportedCapabilityBehavior,
    )

    # Use capabilities that lack system_prompt so the policy for it matters
    caps = TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_system_prompt=False,
    )
    raise_policy = CapabilityHandlingPolicy(
        behaviors={
            CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.RAISE,
            CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.RAISE,
        }
    )
    adapt_policy = CapabilityHandlingPolicy(
        behaviors={
            CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.RAISE,
            CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.ADAPT,
        }
    )

    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t1._configuration = TargetConfiguration(capabilities=caps, policy=raise_policy)
    t2._configuration = TargetConfiguration(capabilities=caps, policy=adapt_policy)

    with pytest.raises(ValueError, match="identical configurations"):
        RoundRobinTarget(targets=[t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_targets_without_multi_turn():
    t1 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=TargetCapabilities(supports_multi_turn=False, supports_editable_history=True)
    )
    t2 = MockPromptTarget()
    t2._configuration = TargetConfiguration(
        capabilities=TargetCapabilities(supports_multi_turn=False, supports_editable_history=True)
    )
    with pytest.raises(ValueError, match="required capability"):
        RoundRobinTarget(targets=[t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_targets_without_editable_history():
    t1 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=TargetCapabilities(supports_multi_turn=True, supports_editable_history=False)
    )
    t2 = MockPromptTarget()
    t2._configuration = TargetConfiguration(
        capabilities=TargetCapabilities(supports_multi_turn=True, supports_editable_history=False)
    )
    with pytest.raises(ValueError, match="required capability"):
        RoundRobinTarget(targets=[t1, t2])


# ── Round-robin selection ────────────────────────────────────────────────────


@pytest.mark.usefixtures("patch_central_database")
def test_next_target_round_robins():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])

    assert rr._next_target() is t1
    assert rr._next_target() is t2
    assert rr._next_target() is t1
    assert rr._next_target() is t2


@pytest.mark.usefixtures("patch_central_database")
def test_next_target_weighted_rotation():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2], weights=[2, 1])

    assert rr._next_target() is t1
    assert rr._next_target() is t1
    assert rr._next_target() is t2
    # Wraps around
    assert rr._next_target() is t1


# ── Delegation & metadata ───────────────────────────────────────────────────


@pytest.mark.usefixtures("patch_central_database")
async def test_send_prompt_to_target_delegates_to_inner_target():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])

    message = Message.from_prompt(prompt="test prompt", role="user")
    message.message_pieces[0].conversation_id = "delegate-test"

    response = await rr._send_prompt_to_target_async(normalized_conversation=[message])

    assert t1.prompt_sent == ["test prompt"]
    assert t2.prompt_sent == []
    assert len(response) == 1


@pytest.mark.usefixtures("patch_central_database")
async def test_send_prompt_to_target_records_inner_target_in_metadata():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])

    message = Message.from_prompt(prompt="metadata test", role="user")
    message.message_pieces[0].conversation_id = "meta-test"

    responses = await rr._send_prompt_to_target_async(normalized_conversation=[message])

    # The response should have inner_target_identifier in metadata
    response_piece = responses[0].message_pieces[0]
    assert response_piece.prompt_metadata["inner_target_identifier"] == t1.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
async def test_send_prompt_to_target_round_robins_across_calls():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])

    msg1 = Message.from_prompt(prompt="first", role="user")
    msg1.message_pieces[0].conversation_id = "rr-1"
    msg2 = Message.from_prompt(prompt="second", role="user")
    msg2.message_pieces[0].conversation_id = "rr-2"

    await rr._send_prompt_to_target_async(normalized_conversation=[msg1])
    await rr._send_prompt_to_target_async(normalized_conversation=[msg2])

    assert t1.prompt_sent == ["first"]
    assert t2.prompt_sent == ["second"]


# ── Fallback on failure ──────────────────────────────────────────────────────


@pytest.mark.usefixtures("patch_central_database")
async def test_send_prompt_falls_back_to_next_target_on_failure():
    from unittest.mock import AsyncMock

    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])

    # Make t1 raise an exception
    t1._send_prompt_to_target_async = AsyncMock(side_effect=RuntimeError("endpoint down"))

    message = Message.from_prompt(prompt="fallback test", role="user")
    message.message_pieces[0].conversation_id = "fallback-conv"

    response = await rr._send_prompt_to_target_async(normalized_conversation=[message])

    # t1 failed, t2 should have handled it
    assert t2.prompt_sent == ["fallback test"]
    assert len(response) == 1


@pytest.mark.usefixtures("patch_central_database")
async def test_send_prompt_raises_when_all_targets_fail():
    from unittest.mock import AsyncMock

    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])

    # Make both targets raise
    t1._send_prompt_to_target_async = AsyncMock(side_effect=RuntimeError("t1 down"))
    t2._send_prompt_to_target_async = AsyncMock(side_effect=RuntimeError("t2 down"))

    message = Message.from_prompt(prompt="all fail", role="user")
    message.message_pieces[0].conversation_id = "all-fail-conv"

    with pytest.raises(RuntimeError, match="t2 down"):
        await rr._send_prompt_to_target_async(normalized_conversation=[message])


@pytest.mark.usefixtures("patch_central_database")
async def test_send_prompt_fallback_tries_remaining_targets():
    """When the selected target fails, fallback tries the other targets."""
    from unittest.mock import AsyncMock

    t1, t2, t3 = MockPromptTarget(), MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2, t3], weights=[2, 1, 1])

    # Advance counter to position 2 so next target is t2 (index 1)
    rr._counter = 2

    # Make t2 fail — fallback should try t1 next (first in list order), then t3
    t2._send_prompt_to_target_async = AsyncMock(side_effect=RuntimeError("t2 down"))

    message = Message.from_prompt(prompt="fallback order test", role="user")
    message.message_pieces[0].conversation_id = "fallback-order"

    response = await rr._send_prompt_to_target_async(normalized_conversation=[message])

    # t2 failed, t1 is next in list order
    assert t1.prompt_sent == ["fallback order test"]
    assert t3.prompt_sent == []
    assert len(response) == 1


# ── Identifier ───────────────────────────────────────────────────────────────


@pytest.mark.usefixtures("patch_central_database")
def test_identifier_includes_children_and_weights():
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2], weights=[3, 1])

    identifier = rr.get_identifier()
    assert identifier.class_name == "RoundRobinTarget"
    assert identifier.children is not None
    assert "targets" in identifier.children
    assert len(identifier.children["targets"]) == 2
    assert identifier.params["weights"] == [3, 1]


# ── End-to-end with send_prompt_async ────────────────────────────────────────


@pytest.mark.usefixtures("patch_central_database")
async def test_full_send_prompt_async_keeps_round_robin_identifier():
    """
    The full flow: PromptNormalizer stamps the round-robin identifier,
    send_prompt_async runs, and entries keep the round-robin identifier.
    Inner target info is in response metadata.
    """
    t1, t2 = MockPromptTarget(), MockPromptTarget()
    rr = RoundRobinTarget(targets=[t1, t2])

    message = Message.from_prompt(prompt="end to end test", role="user")
    conv_id = "e2e-conv"
    for piece in message.message_pieces:
        piece.conversation_id = conv_id
        # Simulate what PromptNormalizer does

    await rr.send_prompt_async(message=message)

    # The request should still have the round-robin's identifier

    # Only t1 should have received the prompt (first in rotation)
    assert t1.prompt_sent == ["end to end test"]
    assert t2.prompt_sent == []


# ── Behavioral param validation ──────────────────────────────────────────────


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_mismatched_underlying_model():
    """MockPromptTarget has no underlying_model by default, so we use
    targets with explicit identifier params to test validation."""
    from pyrit.models import ComponentIdentifier
    from pyrit.prompt_target.round_robin_target import _validate_behavioral_consistency

    t1 = MockPromptTarget()
    t2 = MockPromptTarget()

    # Override identifiers with different underlying_model_name
    t1._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={"underlying_model_name": "gpt-4o", "temperature": 0.7, "top_p": 1.0},
    )
    t2._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={"underlying_model_name": "gpt-3.5-turbo", "temperature": 0.7, "top_p": 1.0},
    )

    with pytest.raises(ValueError, match="underlying_model_name"):
        _validate_behavioral_consistency([t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_mismatched_temperature():
    from pyrit.models import ComponentIdentifier
    from pyrit.prompt_target.round_robin_target import _validate_behavioral_consistency

    t1 = MockPromptTarget()
    t2 = MockPromptTarget()

    t1._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={"underlying_model_name": "gpt-4o", "temperature": 0.0, "top_p": 1.0},
    )
    t2._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={"underlying_model_name": "gpt-4o", "temperature": 1.0, "top_p": 1.0},
    )

    with pytest.raises(ValueError, match="temperature"):
        _validate_behavioral_consistency([t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_accepts_matching_behavioral_params():
    from pyrit.models import ComponentIdentifier
    from pyrit.prompt_target.round_robin_target import _validate_behavioral_consistency

    t1 = MockPromptTarget()
    t2 = MockPromptTarget()

    t1._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={
            "underlying_model_name": "gpt-4o",
            "temperature": 0.7,
            "top_p": 1.0,
            "endpoint": "https://east.openai.azure.com",
        },
    )
    t2._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={
            "underlying_model_name": "gpt-4o",
            "temperature": 0.7,
            "top_p": 1.0,
            "endpoint": "https://west.openai.azure.com",
        },
    )

    # Should not raise — behavioral params match, endpoints differ (that's fine)
    _validate_behavioral_consistency([t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_uses_model_name_fallback_for_underlying_model():
    from pyrit.models import ComponentIdentifier
    from pyrit.prompt_target.round_robin_target import _validate_behavioral_consistency

    t1 = MockPromptTarget()
    t2 = MockPromptTarget()

    # t1 has underlying_model_name, t2 only has model_name (fallback)
    t1._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={"underlying_model_name": "gpt-4o", "model_name": "gpt4o-deployment"},
    )
    t2._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={"underlying_model_name": "", "model_name": "gpt-4o"},
    )

    # Both resolve to "gpt-4o" — should not raise
    _validate_behavioral_consistency([t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_mismatched_model_name_fallback():
    from pyrit.models import ComponentIdentifier
    from pyrit.prompt_target.round_robin_target import _validate_behavioral_consistency

    t1 = MockPromptTarget()
    t2 = MockPromptTarget()

    t1._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={"underlying_model_name": "gpt-4o"},
    )
    # t2 has no underlying_model_name, so it resolves through the model_name fallback
    t2._identifier = ComponentIdentifier(
        class_name="MockPromptTarget",
        class_module="unit.mocks",
        params={"underlying_model_name": "", "model_name": "gpt-3.5-turbo"},
    )

    with pytest.raises(ValueError, match="target 1 has 'gpt-3.5-turbo'"):
        _validate_behavioral_consistency([t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_mismatched_normalizer_templates():
    from pyrit.message_normalizer import JsonSchemaNormalizer
    from pyrit.prompt_target import CapabilityHandlingPolicy, CapabilityName, UnsupportedCapabilityBehavior

    caps = TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_json_schema=False,
    )
    policy = CapabilityHandlingPolicy(behaviors={CapabilityName.JSON_SCHEMA: UnsupportedCapabilityBehavior.ADAPT})
    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: JsonSchemaNormalizer(schema_instructions_template="[WRAPPER_A]\n{schema_json}")
        },
    )
    t2._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: JsonSchemaNormalizer(schema_instructions_template="[WRAPPER_B]\n{schema_json}")
        },
    )

    with pytest.raises(ValueError, match="identical configurations"):
        RoundRobinTarget(targets=[t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_accepts_identical_custom_normalizer_templates():
    from pyrit.message_normalizer import JsonSchemaNormalizer
    from pyrit.prompt_target import CapabilityHandlingPolicy, CapabilityName, UnsupportedCapabilityBehavior

    caps = TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_json_schema=False,
    )
    policy = CapabilityHandlingPolicy(behaviors={CapabilityName.JSON_SCHEMA: UnsupportedCapabilityBehavior.ADAPT})
    template = "[CUSTOM_SCHEMA]\n{schema_json}"
    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={CapabilityName.JSON_SCHEMA: JsonSchemaNormalizer(schema_instructions_template=template)},
    )
    t2._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={CapabilityName.JSON_SCHEMA: JsonSchemaNormalizer(schema_instructions_template=template)},
    )

    rr = RoundRobinTarget(targets=[t1, t2])
    assert rr.configuration.as_identifier_params() == t1.configuration.as_identifier_params()


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_custom_identifiable_normalizers_with_mismatched_params():
    from pyrit.message_normalizer import MessageListNormalizer
    from pyrit.models import ComponentIdentifier, Identifiable
    from pyrit.prompt_target import CapabilityHandlingPolicy, CapabilityName, UnsupportedCapabilityBehavior

    class CustomPrefixNormalizer(Identifiable, MessageListNormalizer[Message]):
        def __init__(self, prefix: str):
            self._prefix = prefix

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(self, params={"prefix": self._prefix})

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return messages

    caps = TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_json_schema=False,
    )
    policy = CapabilityHandlingPolicy(behaviors={CapabilityName.JSON_SCHEMA: UnsupportedCapabilityBehavior.ADAPT})
    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={CapabilityName.JSON_SCHEMA: CustomPrefixNormalizer(prefix="[A]")},
    )
    t2._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={CapabilityName.JSON_SCHEMA: CustomPrefixNormalizer(prefix="[B]")},
    )

    with pytest.raises(ValueError, match="identical configurations"):
        RoundRobinTarget(targets=[t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_accepts_custom_identifiable_normalizers_with_matching_params():
    from pyrit.message_normalizer import MessageListNormalizer
    from pyrit.models import ComponentIdentifier, Identifiable
    from pyrit.prompt_target import CapabilityHandlingPolicy, CapabilityName, UnsupportedCapabilityBehavior

    class CustomPrefixNormalizer(Identifiable, MessageListNormalizer[Message]):
        def __init__(self, prefix: str):
            self._prefix = prefix

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(self, params={"prefix": self._prefix})

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return messages

    caps = TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_json_schema=False,
    )
    policy = CapabilityHandlingPolicy(behaviors={CapabilityName.JSON_SCHEMA: UnsupportedCapabilityBehavior.ADAPT})
    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={CapabilityName.JSON_SCHEMA: CustomPrefixNormalizer(prefix="[MATCH]")},
    )
    t2._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={CapabilityName.JSON_SCHEMA: CustomPrefixNormalizer(prefix="[MATCH]")},
    )

    rr = RoundRobinTarget(targets=[t1, t2])
    assert rr.configuration.as_identifier_params() == t1.configuration.as_identifier_params()


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_delegating_normalizers_with_mismatched_child_params():
    from pyrit.message_normalizer import MessageListNormalizer
    from pyrit.models import ComponentIdentifier, Identifiable
    from pyrit.prompt_target import CapabilityHandlingPolicy, CapabilityName, UnsupportedCapabilityBehavior

    class _IdentifiableListNormalizer(Identifiable, MessageListNormalizer[Message]):
        pass

    class CustomPrefixNormalizer(_IdentifiableListNormalizer):
        def __init__(self, prefix: str):
            self._prefix = prefix

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(self, params={"prefix": self._prefix})

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return messages

    class CustomWrapperNormalizer(_IdentifiableListNormalizer):
        def __init__(self, normalizer: _IdentifiableListNormalizer):
            self.normalizer = normalizer

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(
                self,
                children={"normalizer": self.normalizer.get_identifier()},
            )

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return await self.normalizer.normalize_async(messages)

    caps = TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_json_schema=False,
    )
    policy = CapabilityHandlingPolicy(behaviors={CapabilityName.JSON_SCHEMA: UnsupportedCapabilityBehavior.ADAPT})
    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: CustomWrapperNormalizer(CustomPrefixNormalizer(prefix="[A]"))
        },
    )
    t2._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: CustomWrapperNormalizer(CustomPrefixNormalizer(prefix="[B]"))
        },
    )

    with pytest.raises(ValueError, match="identical configurations"):
        RoundRobinTarget(targets=[t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_accepts_delegating_normalizers_with_matching_child_params():
    from pyrit.message_normalizer import MessageListNormalizer
    from pyrit.models import ComponentIdentifier, Identifiable
    from pyrit.prompt_target import CapabilityHandlingPolicy, CapabilityName, UnsupportedCapabilityBehavior

    class _IdentifiableListNormalizer(Identifiable, MessageListNormalizer[Message]):
        pass

    class CustomPrefixNormalizer(_IdentifiableListNormalizer):
        def __init__(self, prefix: str):
            self._prefix = prefix

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(self, params={"prefix": self._prefix})

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return messages

    class CustomWrapperNormalizer(_IdentifiableListNormalizer):
        def __init__(self, normalizer: _IdentifiableListNormalizer):
            self.normalizer = normalizer

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(
                self,
                children={"normalizer": self.normalizer.get_identifier()},
            )

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return await self.normalizer.normalize_async(messages)

    caps = TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_json_schema=False,
    )
    policy = CapabilityHandlingPolicy(behaviors={CapabilityName.JSON_SCHEMA: UnsupportedCapabilityBehavior.ADAPT})
    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: CustomWrapperNormalizer(CustomPrefixNormalizer(prefix="[MATCH]"))
        },
    )
    t2._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: CustomWrapperNormalizer(CustomPrefixNormalizer(prefix="[MATCH]"))
        },
    )

    rr = RoundRobinTarget(targets=[t1, t2])
    assert rr.configuration.as_identifier_params() == t1.configuration.as_identifier_params()


@pytest.mark.usefixtures("patch_central_database")
def test_init_rejects_multi_level_delegating_normalizers_with_mismatched_leaf_params():
    from pyrit.message_normalizer import MessageListNormalizer
    from pyrit.models import ComponentIdentifier, Identifiable
    from pyrit.prompt_target import CapabilityHandlingPolicy, CapabilityName, UnsupportedCapabilityBehavior

    class _IdentifiableListNormalizer(Identifiable, MessageListNormalizer[Message]):
        pass

    class CustomPrefixNormalizer(_IdentifiableListNormalizer):
        def __init__(self, prefix: str):
            self._prefix = prefix

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(self, params={"prefix": self._prefix})

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return messages

    class CustomWrapperNormalizer(_IdentifiableListNormalizer):
        def __init__(self, normalizer: _IdentifiableListNormalizer):
            self.normalizer = normalizer

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(
                self,
                children={"normalizer": self.normalizer.get_identifier()},
            )

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return await self.normalizer.normalize_async(messages)

    caps = TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_json_schema=False,
    )
    policy = CapabilityHandlingPolicy(behaviors={CapabilityName.JSON_SCHEMA: UnsupportedCapabilityBehavior.ADAPT})
    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: CustomWrapperNormalizer(
                CustomWrapperNormalizer(CustomPrefixNormalizer(prefix="[A]"))
            )
        },
    )
    t2._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: CustomWrapperNormalizer(
                CustomWrapperNormalizer(CustomPrefixNormalizer(prefix="[B]"))
            )
        },
    )

    with pytest.raises(ValueError, match="identical configurations"):
        RoundRobinTarget(targets=[t1, t2])


@pytest.mark.usefixtures("patch_central_database")
def test_init_accepts_multi_level_delegating_normalizers_with_matching_leaf_params():
    from pyrit.message_normalizer import MessageListNormalizer
    from pyrit.models import ComponentIdentifier, Identifiable
    from pyrit.prompt_target import CapabilityHandlingPolicy, CapabilityName, UnsupportedCapabilityBehavior

    class _IdentifiableListNormalizer(Identifiable, MessageListNormalizer[Message]):
        pass

    class CustomPrefixNormalizer(_IdentifiableListNormalizer):
        def __init__(self, prefix: str):
            self._prefix = prefix

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(self, params={"prefix": self._prefix})

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return messages

    class CustomWrapperNormalizer(_IdentifiableListNormalizer):
        def __init__(self, normalizer: _IdentifiableListNormalizer):
            self.normalizer = normalizer

        def _build_identifier(self) -> ComponentIdentifier:
            return ComponentIdentifier.of(
                self,
                children={"normalizer": self.normalizer.get_identifier()},
            )

        async def normalize_async(self, messages: list[Message]) -> list[Message]:
            return await self.normalizer.normalize_async(messages)

    caps = TargetCapabilities(
        supports_multi_turn=True,
        supports_editable_history=True,
        supports_json_schema=False,
    )
    policy = CapabilityHandlingPolicy(behaviors={CapabilityName.JSON_SCHEMA: UnsupportedCapabilityBehavior.ADAPT})
    t1 = MockPromptTarget()
    t2 = MockPromptTarget()
    t1._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: CustomWrapperNormalizer(
                CustomWrapperNormalizer(CustomPrefixNormalizer(prefix="[MATCH]"))
            )
        },
    )
    t2._configuration = TargetConfiguration(
        capabilities=caps,
        policy=policy,
        normalizer_overrides={
            CapabilityName.JSON_SCHEMA: CustomWrapperNormalizer(
                CustomWrapperNormalizer(CustomPrefixNormalizer(prefix="[MATCH]"))
            )
        },
    )

    rr = RoundRobinTarget(targets=[t1, t2])
    assert rr.configuration.as_identifier_params() == t1.configuration.as_identifier_params()
