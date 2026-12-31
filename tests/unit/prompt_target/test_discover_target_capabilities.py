# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from copy import deepcopy
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from mcp.types import Tool as MCPToolDefinition
from openai.types.chat import ChatCompletion
from PIL import Image
from sqlalchemy.exc import ProgrammingError
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget

from pyrit.exceptions import PyritException, RateLimitException
from pyrit.models import Message, MessagePiece, PromptDataType, RequestTraceContext
from pyrit.prompt_target import (
    CapabilityHandlingPolicy,
    CapabilityName,
    FunctionTool,
    LiteLLMChatTarget,
    LiteLLMDecisionTarget,
    MCPToolProvider,
    OpenAIChatTarget,
    OpenAIResponseTarget,
    PromptTarget,
    RoundRobinTarget,
    TargetCapabilities,
    TargetConfiguration,
    TargetTraceConfig,
    UnsupportedCapabilityBehavior,
    discover_target_capabilities_async,
)
from pyrit.prompt_target.common.discover_target_capabilities import (
    _CAPABILITY_PROBES,
    DEFAULT_FILE_TYPE_PROBE_ASSETS,
    DEFAULT_TEST_ASSETS,
    UNKNOWN_FILE_TYPE_PROBE_ASSET,
    CapabilityDiscoveryError,
    _create_test_message,
    _discover_capability_flags_async,
    _discover_input_file_types_async,
    _discover_input_modalities_async,
    _permissive_configuration,
)


class _RealValidationTarget(PromptTarget):
    """
    Bare ``PromptTarget`` subclass that does NOT override ``_validate_request``.

    Tests that need to verify ``_permissive_configuration`` actually bypasses
    the validation guard use this instead of ``MockPromptTarget`` (which
    no-ops ``_validate_request``).
    """

    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(),
    )

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        return _ok_response()


def _ok_response(*, conversation_id: str = "probe", text: str = "ok") -> list[Message]:
    return [
        Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value=text,
                    original_value_data_type="text",
                    conversation_id=conversation_id,
                    response_error="none",
                )
            ]
        )
    ]


def _sent_conversation(target: MockPromptTarget) -> list[Message]:
    """Return the conversation the last probe request sent to the target."""
    conversation: list[Message] = []
    for message in target._send_prompt_to_target_async.await_args.kwargs["normalized_conversation"]:
        assert isinstance(message, Message)
        conversation.append(message)
    return conversation


def _error_response(*, conversation_id: str = "probe") -> list[Message]:
    return [
        Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="blocked",
                    original_value_data_type="text",
                    conversation_id=conversation_id,
                    response_error="blocked",
                )
            ]
        )
    ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("error", [ConnectionError("offline"), TimeoutError(), RuntimeError("authentication failed")])
async def test_strict_discovery_does_not_apply_inconclusive_results(error: Exception) -> None:
    target = MockPromptTarget()
    original = target.configuration
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=error):
        with pytest.raises(CapabilityDiscoveryError):
            await discover_target_capabilities_async(target=target, raise_on_error=True, apply=True, retries=0)
    assert target.configuration is original
    # Strict mode is scoped to the call, not leaked to later best-effort callers.
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=error):
        await discover_target_capabilities_async(target=target, retries=0)


@pytest.mark.usefixtures("patch_central_database")
async def test_cancelling_as_a_response_arrives_stops_the_checks_async() -> None:
    target = MockPromptTarget()
    requests = 0

    async def respond_async(**_: object) -> list[Message]:
        nonlocal requests
        requests += 1
        if requests == 1:
            asyncio.get_running_loop().call_soon(discovery.cancel)
        else:
            await asyncio.sleep(0)
        return _ok_response()

    with patch.object(target, "send_prompt_async", side_effect=respond_async):
        discovery = asyncio.create_task(discover_target_capabilities_async(target=target))
        with pytest.raises(asyncio.CancelledError):
            await discovery


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("apply", [False, True])
async def test_round_robin_discovery_checks_every_inner_target_async(apply: bool) -> None:
    capabilities = MockPromptTarget().capabilities.model_copy(update={"supports_json_output": True})
    inner_targets = [
        MockPromptTarget(custom_configuration=TargetConfiguration(capabilities=capabilities)) for _ in range(2)
    ]
    accepting, rejecting = inner_targets
    round_robin = RoundRobinTarget(targets=inner_targets)
    declared = round_robin.configuration
    inner_configurations = [target.configuration for target in inner_targets]

    async def send_async(*, message: Message) -> list[Message]:
        if message.get_piece().prompt_metadata.get("response_format"):
            raise ValueError("JSON isn't supported")
        return _ok_response()

    with (
        patch.object(accepting, "send_prompt_async", AsyncMock(return_value=_ok_response())) as accept,
        patch.object(rejecting, "send_prompt_async", AsyncMock(side_effect=send_async)) as reject,
    ):
        discovered = await discover_target_capabilities_async(
            target=round_robin,
            capabilities=[CapabilityName.JSON_OUTPUT, CapabilityName.SYSTEM_PROMPT],
            test_modalities=set(),
            apply=apply,
        )

    accept.assert_awaited()
    reject.assert_awaited()
    assert discovered.supports_system_prompt
    # A request sent through the round robin would succeed, because the accepting target answers it.
    assert not discovered.supports_json_output
    assert (round_robin.capabilities == discovered) is apply
    assert (round_robin.configuration is declared) is not apply
    assert round_robin.declared_configuration is declared
    assert [target.configuration for target in inner_targets] == inner_configurations


@pytest.mark.usefixtures("patch_central_database")
async def test_applied_discovery_does_not_change_which_targets_can_be_combined_async() -> None:
    checked, unchecked = MockPromptTarget(), MockPromptTarget()
    with patch.object(checked, "send_prompt_async", AsyncMock(side_effect=ValueError("rejected"))):
        await discover_target_capabilities_async(
            target=checked, capabilities=[CapabilityName.SYSTEM_PROMPT], test_modalities=set(), apply=True, retries=0
        )
    assert not checked.capabilities.supports_system_prompt

    assert not RoundRobinTarget(targets=[checked, unchecked]).capabilities.supports_system_prompt


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("strict", [True, False])
async def test_applying_discovery_rejects_a_result_from_replaced_credentials_async(strict: bool) -> None:
    target = MockPromptTarget()
    original = target.configuration
    # The conversations are released after the last request, which is the latest the credentials can change.
    with patch.object(
        target, "reset_conversation_async", side_effect=lambda **_: target._reset_credential_status()
    ) as release:
        with pytest.raises(CapabilityDiscoveryError, match="credentials changed"):
            await discover_target_capabilities_async(target=target, raise_on_error=strict, apply=True, retries=0)

    release.assert_awaited()
    assert target.configuration is original


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_preserves_declared_input_when_asset_is_missing() -> None:
    target = MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                input_modalities=frozenset({frozenset({"text"}), frozenset({"image_path"})})
            )
        )
    )
    result = await discover_target_capabilities_async(
        target=target,
        capabilities=[],
        test_modalities={frozenset({"image_path"})},
        test_assets={"image_path": "missing-probe.png"},
        raise_on_error=True,
    )
    assert result.input_modalities == target.capabilities.input_modalities


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("status_code", [400, 401, 403, 404, 408, 422, 429, 500, 503])
async def test_strict_discovery_rejects_operational_http_errors(status_code: int) -> None:
    target = MockPromptTarget()
    original = target.configuration
    request = httpx.Request("POST", "https://example.test")
    error = httpx.HTTPStatusError(
        "Probe failed", request=request, response=httpx.Response(status_code=status_code, request=request)
    )
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=error):
        with pytest.raises(CapabilityDiscoveryError):
            await discover_target_capabilities_async(target=target, raise_on_error=True, apply=True, retries=0)
    assert target.configuration is original


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("status_code", [None, 400, 404, 415, 422, 501])
async def test_strict_discovery_treats_request_rejection_as_unsupported(status_code: int | None) -> None:
    target = MockPromptTarget(
        custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_json_output=True))
    )
    request = httpx.Request("POST", "https://example.test")
    error = (
        ValueError("JSON output is not supported")
        if status_code is None
        else httpx.HTTPStatusError(
            "Unsupported request", request=request, response=httpx.Response(status_code=status_code, request=request)
        )
    )

    async def send_async(*, message: Message) -> list[Message]:
        if message.message_pieces[0].prompt_metadata.get("response_format") == "json":
            raise error
        return _ok_response()

    with (
        patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async),
        patch("pyrit.prompt_target.common.discover_target_capabilities.supports_capability_probes", return_value=True),
    ):
        result = await discover_target_capabilities_async(
            target=target,
            capabilities=[CapabilityName.JSON_OUTPUT],
            test_modalities=set(),
            raise_on_error=True,
            retries=0,
            apply=True,
        )
    assert not result.supports_json_output
    assert not target.capabilities.supports_json_output


def _openai_status_error(error_type: type[openai.APIStatusError], status_code: int, message: str) -> Exception:
    request = httpx.Request("POST", "https://example.test/v1/chat/completions")
    body = {"message": message, "code": status_code}
    return error_type(message, response=httpx.Response(status_code, request=request, json=body), body=body)


def _image_probe_target() -> MockPromptTarget:
    return MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                input_modalities=frozenset({frozenset({"text"}), frozenset({"text", "image_path"})}),
            )
        )
    )


async def _discover_with_image_error_async(*, target: PromptTarget, error: Exception) -> tuple[TargetCapabilities, int]:
    image_calls = 0

    async def send_async(*, message: Message) -> list[Message]:
        nonlocal image_calls
        if any(piece.original_value_data_type == "image_path" for piece in message.message_pieces):
            image_calls += 1
            raise error
        return _ok_response()

    with (
        patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async),
        patch("pyrit.prompt_target.common.discover_target_capabilities.supports_capability_probes", return_value=True),
    ):
        result = await discover_target_capabilities_async(
            target=target,
            capabilities=[CapabilityName.MULTI_TURN],
            raise_on_error=True,
            retries=1,
            apply=True,
        )
    return result, image_calls


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "error",
    [
        _openai_status_error(openai.NotFoundError, 404, "No endpoints found that support image input"),
        _openai_status_error(openai.BadRequestError, 400, "Invalid content type. image_url is only supported by..."),
        _openai_status_error(openai.UnprocessableEntityError, 422, "image input is not supported"),
        PyritException(status_code=404, message="LiteLLM error: NotFoundError"),
    ],
)
async def test_strict_discovery_applies_results_when_provider_rejects_input_after_control(error: Exception) -> None:
    target = _image_probe_target()

    result, image_calls = await _discover_with_image_error_async(target=target, error=error)

    assert image_calls == 1, "a rejected request is not retried"
    assert result.input_modalities == frozenset({frozenset({"text"})})
    assert result.supports_multi_turn
    assert target.capabilities == result


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "error",
    [
        _openai_status_error(openai.AuthenticationError, 401, "Invalid API key"),
        _openai_status_error(openai.PermissionDeniedError, 403, "Access denied"),
        _openai_status_error(openai.RateLimitError, 429, "Rate limit exceeded"),
        _openai_status_error(openai.InternalServerError, 503, "Service unavailable"),
        openai.APIConnectionError(request=httpx.Request("POST", "https://example.test")),
        RateLimitException(),
        PyritException(message="Authentication failed"),
    ],
)
async def test_strict_discovery_aborts_on_operational_error_after_control(error: Exception) -> None:
    target = _image_probe_target()
    original = target.configuration

    with pytest.raises(CapabilityDiscoveryError, match="Modality probe"):
        await _discover_with_image_error_async(target=target, error=error)

    assert target.configuration is original


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_rejection_status_comes_from_the_wrapped_cause() -> None:
    target = _image_probe_target()
    try:
        raise RuntimeError("probe failed") from _openai_status_error(openai.NotFoundError, 404, "No endpoints")
    except RuntimeError as wrapped:
        error = wrapped

    result, _ = await _discover_with_image_error_async(target=target, error=error)

    assert result.input_modalities == frozenset({frozenset({"text"})})


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_uses_declared_nontext_input_for_control() -> None:
    target = MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(input_modalities=frozenset({frozenset({"image_path"})}))
        )
    )
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, return_value=_ok_response()) as send:
        result = await discover_target_capabilities_async(
            target=target, capabilities=[], test_modalities=set(), raise_on_error=True
        )
    send.assert_called_once()
    message = send.call_args.kwargs["message"]
    assert [piece.original_value_data_type for piece in message.message_pieces] == ["image_path"]
    assert result.input_modalities == target.capabilities.input_modalities


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_rejects_general_value_error_without_applying_results() -> None:
    target = MockPromptTarget()
    original = target.configuration
    with patch.object(
        target, "send_prompt_async", new_callable=AsyncMock, side_effect=ValueError("Invalid API settings")
    ):
        with pytest.raises(CapabilityDiscoveryError, match="control request"):
            await discover_target_capabilities_async(target=target, raise_on_error=True, apply=True, retries=0)
    assert target.configuration is original


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_rejects_blocked_response_without_changing_capabilities() -> None:
    target = MockPromptTarget()
    original = target.configuration
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, return_value=_error_response()):
        with pytest.raises(CapabilityDiscoveryError, match="'blocked' error response: blocked"):
            await discover_target_capabilities_async(target=target, raise_on_error=True, apply=True)
    assert target.configuration is original


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_reports_the_http_failure() -> None:
    target = MockPromptTarget()
    request = httpx.Request("POST", "https://example.test")
    error = httpx.HTTPStatusError(
        "Incorrect API key provided", request=request, response=httpx.Response(status_code=401, request=request)
    )
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=error):
        with pytest.raises(CapabilityDiscoveryError) as raised:
            await discover_target_capabilities_async(target=target, raise_on_error=True, retries=0)
    assert str(raised.value) == (
        "Control request ['text'] failed: HTTPStatusError (HTTP 401): Incorrect API key provided; "
        "capabilities were not changed."
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_leaves_the_targets_credentials_out_of_the_failure() -> None:
    target = OpenAIChatTarget(model_name="gpt-4o", endpoint="https://api.example.test/v1", api_key="secret-key")
    # httpx quotes the header it refused, which here holds the key.
    error = httpx.LocalProtocolError("Illegal header value " + repr(b"Bearer secret-key\n"))
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=error):
        with pytest.raises(CapabilityDiscoveryError) as raised:
            await discover_target_capabilities_async(target=target, raise_on_error=True, retries=0)
    assert "LocalProtocolError: Illegal header value" in str(raised.value)
    assert "secret-key" not in str(raised.value)


@pytest.mark.usefixtures("patch_central_database")
async def test_rejected_control_request_leaves_the_targets_credentials_out_of_the_failure() -> None:
    target = OpenAIChatTarget(model_name="gpt-4o", endpoint="https://api.example.test/v1", api_key="secret-key")
    request = httpx.Request("POST", "https://api.example.test/v1/chat/completions")
    # A rejected control request is recorded as a failure, which the error reports, rather than raised.
    error = openai.BadRequestError(
        "Invalid header 'Bearer secret-key'", response=httpx.Response(400, request=request), body=None
    )
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=error):
        with pytest.raises(CapabilityDiscoveryError) as raised:
            await discover_target_capabilities_async(target=target, raise_on_error=True, retries=0)
    assert "BadRequestError (HTTP 400): Invalid header" in str(raised.value)
    assert "secret-key" not in str(raised.value)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (ValueError("Invalid API settings"), "ValueError: Invalid API settings"),
        (
            _openai_status_error(openai.NotFoundError, 404, "No endpoints found"),
            "NotFoundError (HTTP 404): No endpoints found",
        ),
    ],
)
async def test_strict_discovery_reports_why_no_control_request_passed(error: Exception, reason: str) -> None:
    target = MockPromptTarget()
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=error):
        with pytest.raises(CapabilityDiscoveryError) as raised:
            await discover_target_capabilities_async(target=target, raise_on_error=True, retries=0)
    assert str(raised.value) == (
        f"No declared input passed a control request (Control request ['text']: {reason}); "
        "capabilities were not changed."
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_refused_probes_are_not_logged_as_warnings(caplog: pytest.LogCaptureFixture) -> None:
    target = OpenAIChatTarget(model_name="gpt-4o", endpoint="https://api.example.test/v1", api_key="secret-key")
    error = openai.BadRequestError(
        "Unsupported",
        response=httpx.Response(400, request=httpx.Request("POST", "https://api.example.test/v1")),
        body=None,
    )
    with patch.object(target._client.chat.completions, "create", AsyncMock(side_effect=error)) as create:
        with patch.object(target._async_client.chat.completions, "create", create), caplog.at_level("DEBUG"):
            await discover_target_capabilities_async(target=target, retries=0)
    refusals = [record for record in caplog.records if "BadRequestError request_id" in record.getMessage()]
    assert refusals
    assert {record.levelname for record in refusals} == {"DEBUG"}


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_reports_a_reason_shared_by_several_inputs_once() -> None:
    target = OpenAIChatTarget(model_name="gpt-4o", endpoint="https://api.example.test/v1", api_key="secret-key")
    error = _openai_status_error(openai.NotFoundError, 404, "No endpoints found")
    with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=error) as send:
        with pytest.raises(CapabilityDiscoveryError) as raised:
            await discover_target_capabilities_async(target=target, raise_on_error=True, retries=0)
    assert send.await_count > 1
    assert str(raised.value).count("No endpoints found") == 1
    assert "function_call" not in str(raised.value)
    assert "Control request ['text'], [" in str(raised.value)


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_names_the_capability_and_the_failed_turn() -> None:
    target = MockPromptTarget()
    sends = 0

    async def send_async(*, message: Message) -> list[Message]:
        nonlocal sends
        sends += 1
        # The control request and the first turn succeed; the history turn fails.
        if sends > 2:
            raise ConnectionError("offline")
        return _ok_response()

    with (
        patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async),
        patch("pyrit.prompt_target.common.discover_target_capabilities.supports_capability_probes", return_value=True),
    ):
        with pytest.raises(CapabilityDiscoveryError) as raised:
            await discover_target_capabilities_async(
                target=target,
                capabilities=[CapabilityName.MULTI_TURN],
                test_modalities=set(),
                raise_on_error=True,
                retries=0,
            )
    assert str(raised.value) == (
        "supports_multi_turn: Multi-turn probe (turn 2) failed: ConnectionError: offline; "
        "capabilities were not changed."
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_strict_discovery_reports_the_database_error_that_blocked_a_probe() -> None:
    target = MockPromptTarget()
    error = ProgrammingError(
        'INSERT INTO "Conversations" (conversation_id) VALUES (?)',
        ("capability-probe-id",),
        Exception("String or binary data would be truncated in table 'Conversations'"),
    )
    with (
        patch.object(target, "send_prompt_async", new_callable=AsyncMock, return_value=_ok_response()),
        patch.object(target._memory, "add_conversation_to_memory_async", new_callable=AsyncMock, side_effect=error),
        patch("pyrit.prompt_target.common.discover_target_capabilities.supports_capability_probes", return_value=True),
    ):
        with pytest.raises(CapabilityDiscoveryError) as raised:
            await discover_target_capabilities_async(
                target=target, capabilities=[CapabilityName.MULTI_TURN], test_modalities=set(), raise_on_error=True
            )
    assert str(raised.value) == (
        "supports_multi_turn: Could not prepare the multi-turn probe: ProgrammingError: "
        "String or binary data would be truncated in table 'Conversations'; capabilities were not changed."
    )


class _ConversationStateTarget(PromptTarget):
    """Target that keeps state per conversation until ``reset_conversation_async`` releases it."""

    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(capabilities=TargetCapabilities())

    def __init__(self, *, error: Exception | None = None, block_after: int | None = None) -> None:
        super().__init__()
        self.open_conversations: set[str] = set()
        self.reset_ids: list[str] = []
        self.sends = 0
        self.blocked = asyncio.Event()
        self._error = error
        self._block_after = block_after

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        conversation_id = normalized_conversation[-1].message_pieces[0].conversation_id
        self.open_conversations.add(conversation_id)
        self.sends += 1
        if self._block_after is not None and self.sends > self._block_after:
            self.blocked.set()
            await asyncio.Event().wait()
        if self._error is not None:
            raise self._error
        return _ok_response(conversation_id=conversation_id)

    async def reset_conversation_async(self, *, conversation_id: str) -> None:
        self.reset_ids.append(conversation_id)
        self.open_conversations.discard(conversation_id)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("raise_on_error", [False, True])
async def test_discovery_resets_every_probe_conversation_on_the_target(raise_on_error: bool) -> None:
    target = _ConversationStateTarget()
    with patch.object(type(target), "_SUPPORTS_CHAT_CAPABILITY_PROBES", True):
        await discover_target_capabilities_async(target=target, raise_on_error=raise_on_error, retries=0)

    assert target.sends > 1
    assert not target.open_conversations
    assert {conversation_id.split("-probe-")[0] for conversation_id in target.reset_ids} == {"capability", "modality"}


@pytest.mark.usefixtures("patch_central_database")
async def test_failed_discovery_resets_the_control_conversation() -> None:
    target = _ConversationStateTarget(error=ConnectionError("offline"))
    with pytest.raises(CapabilityDiscoveryError):
        await discover_target_capabilities_async(target=target, raise_on_error=True, retries=0)

    assert target.reset_ids
    assert not target.open_conversations


@pytest.mark.usefixtures("patch_central_database")
async def test_cancelled_discovery_resets_open_probe_conversations() -> None:
    target = _ConversationStateTarget(block_after=1)
    with patch.object(type(target), "_SUPPORTS_CHAT_CAPABILITY_PROBES", True):
        task = asyncio.create_task(discover_target_capabilities_async(target=target, raise_on_error=True, retries=0))
        await asyncio.wait_for(target.blocked.wait(), timeout=TEST_WATCHDOG_SECONDS)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    assert len(target.reset_ids) >= 2
    assert not target.open_conversations


@pytest.mark.usefixtures("patch_central_database")
async def test_failed_probe_conversation_reset_does_not_change_the_result() -> None:
    target = _ConversationStateTarget()
    with patch.object(target, "reset_conversation_async", new_callable=AsyncMock, side_effect=RuntimeError("closed")):
        result = await discover_target_capabilities_async(
            target=target, capabilities=[], test_modalities=set(), raise_on_error=True
        )

    assert result == target.capabilities


@pytest.mark.usefixtures("patch_central_database")
async def test_failed_probe_conversation_resets_log_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    target = _ConversationStateTarget()
    with (
        patch.object(type(target), "_SUPPORTS_CHAT_CAPABILITY_PROBES", True),
        patch.object(
            target, "reset_conversation_async", new_callable=AsyncMock, side_effect=RuntimeError("closed")
        ) as reset,
        caplog.at_level(logging.DEBUG),
    ):
        await discover_target_capabilities_async(target=target, raise_on_error=False, retries=0)

    attempts = reset.await_count
    assert attempts > 1
    warnings = [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]
    assert warnings == [
        f"Could not release {attempts} of {attempts} capability probe conversations; last error: RuntimeError: closed"
    ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("declared", [False, True])
async def test_strict_discovery_runs_chat_probes_only_for_declared_targets(declared: bool) -> None:
    target = _ConversationStateTarget()
    with patch.object(type(target), "_SUPPORTS_CHAT_CAPABILITY_PROBES", declared):
        await discover_target_capabilities_async(
            target=target, capabilities=[CapabilityName.MULTI_TURN], test_modalities=set(), raise_on_error=True
        )

    # The control request is always sent; the multi-turn probe adds a request only when declared.
    assert (target.sends > 1) is declared


def test_decision_target_declares_no_chat_probe_support() -> None:
    assert LiteLLMChatTarget._SUPPORTS_CHAT_CAPABILITY_PROBES
    assert not LiteLLMDecisionTarget._SUPPORTS_CHAT_CAPABILITY_PROBES


@pytest.mark.usefixtures("patch_central_database")
class TestPermissiveConfiguration:
    def test_replaces_and_restores_configuration(self) -> None:
        target = MockPromptTarget()
        original = target.configuration

        with _permissive_configuration(target=target):
            permissive = target.configuration
            assert permissive is not original
            for capability in CapabilityName:
                assert permissive.includes(capability=capability)
            assert permissive.capabilities.input_file_types == frozenset({"*/*"})

        assert target.configuration is original

    def test_restores_on_exception(self) -> None:
        target = MockPromptTarget()
        original = target.configuration

        with pytest.raises(RuntimeError):
            with _permissive_configuration(target=target):
                raise RuntimeError("boom")

        assert target.configuration is original


_FILE_INPUT = frozenset({"text", "binary_path"})
# Suffixes of every file type probe, in the order they are sent.
_PROBE_SUFFIXES = (".random", *(Path(asset).suffix for asset in DEFAULT_FILE_TYPE_PROBE_ASSETS))


def _rejected_file_error() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://example.test")
    return httpx.HTTPStatusError("Unsupported file", request=request, response=httpx.Response(400, request=request))


def _file_suffixes(message: Message) -> list[str]:
    return [
        Path(piece.converted_value).suffix
        for piece in message.message_pieces
        if piece.converted_value_data_type == "binary_path"
    ]


def _accept_file_suffixes(*suffixes: str) -> tuple[list[str], Callable[..., Awaitable[list[Message]]]]:
    """Build a ``send_prompt_async`` stand-in that rejects files with other suffixes and records each file sent."""
    sent: list[str] = []

    async def send_async(*, message: Message) -> list[Message]:
        files = _file_suffixes(message)
        sent.extend(files)
        if any(suffix not in suffixes for suffix in files):
            raise _rejected_file_error()
        return _ok_response()

    return sent, send_async


@pytest.mark.usefixtures("patch_central_database")
class TestFileTypeDiscovery:
    @staticmethod
    def _target(*, input_file_types: frozenset[str]) -> MockPromptTarget:
        return MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    input_modalities=frozenset({frozenset({"text"}), _FILE_INPUT}),
                    input_file_types=input_file_types,
                )
            )
        )

    async def test_any_file_type_only_after_every_file_is_accepted_async(self) -> None:
        # The declared PDF-only types would reject the other files without the permissive probe configuration.
        target = _RealValidationTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    input_modalities=frozenset({frozenset({"text"}), _FILE_INPUT}),
                    input_file_types=frozenset({"application/pdf"}),
                )
            )
        )
        with patch.object(
            target, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=_ok_response()
        ) as send:
            accepted, rejected, accepted_file = await _discover_input_file_types_async(
                target=target, test_file_assets=None, per_probe_timeout_s=5, retries=0
            )
        assert (accepted, rejected, accepted_file) == (frozenset({"*/*"}), frozenset(), UNKNOWN_FILE_TYPE_PROBE_ASSET)
        sent = [_file_suffixes(call.kwargs["normalized_conversation"][-1]) for call in send.await_args_list]
        assert sent == [[suffix] for suffix in _PROBE_SUFFIXES]

    async def test_accepted_unknown_file_still_checks_listed_files_async(self) -> None:
        target = self._target(input_file_types=frozenset({"*/*"}))
        sent, send_async = _accept_file_suffixes(".random", ".pdf", ".txt")
        with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async):
            accepted, rejected, accepted_file = await _discover_input_file_types_async(
                target=target, test_file_assets=None, per_probe_timeout_s=5, retries=0
            )
        assert sent == list(_PROBE_SUFFIXES)
        assert accepted == frozenset({"application/octet-stream", "application/pdf", "text/plain"})
        assert "application/vnd.openxmlformats-officedocument.wordprocessingml.document" in rejected
        assert accepted_file == UNKNOWN_FILE_TYPE_PROBE_ASSET

    async def test_listed_files_are_checked_when_any_file_type_is_rejected_async(self) -> None:
        target = self._target(input_file_types=frozenset({"*/*"}))
        sent, send_async = _accept_file_suffixes(".pdf", ".txt")
        with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async):
            accepted, rejected, accepted_file = await _discover_input_file_types_async(
                target=target, test_file_assets=None, per_probe_timeout_s=5, retries=0
            )
        assert sent == list(_PROBE_SUFFIXES)
        assert accepted == frozenset({"application/pdf", "text/plain"})
        assert "application/octet-stream" in rejected
        assert {"text/markdown", "text/csv"} <= rejected
        assert accepted_file is not None and accepted_file.endswith(".pdf")

    async def test_listed_files_can_be_replaced_async(self, tmp_path: Path) -> None:
        markdown = tmp_path / "probe.md"
        markdown.write_text("# probe\n")
        target = self._target(input_file_types=frozenset({"*/*"}))
        sent, send_async = _accept_file_suffixes(".md")
        with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async):
            accepted, _, accepted_file = await _discover_input_file_types_async(
                target=target, test_file_assets=[str(markdown)], per_probe_timeout_s=5, retries=0
            )
        assert sent == [".random", ".md"]
        assert accepted == frozenset({"text/markdown"})
        assert accepted_file == str(markdown)

    async def test_missing_listed_file_raises_before_sending_async(self) -> None:
        target = self._target(input_file_types=frozenset({"*/*"}))
        with patch.object(target, "send_prompt_async", new_callable=AsyncMock) as send:
            with pytest.raises(FileNotFoundError, match="missing-probe.pdf"):
                await _discover_input_file_types_async(
                    target=target, test_file_assets=["missing-probe.pdf"], per_probe_timeout_s=5, retries=0
                )
        send.assert_not_called()

    @pytest.mark.parametrize(
        ("raise_on_error", "test_modalities"),
        [(False, None), (True, None), (False, {frozenset({"text"}), _FILE_INPUT})],
    )
    async def test_discovery_drops_declared_types_covering_a_rejected_file_async(
        self, raise_on_error: bool, test_modalities: set[frozenset[PromptDataType]] | None
    ) -> None:
        target = self._target(input_file_types=frozenset({"text/*", "application/json", "image/png"}))
        _, send_async = _accept_file_suffixes(".pdf", ".txt")
        with (
            patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async),
            patch(
                "pyrit.prompt_target.common.discover_target_capabilities.supports_capability_probes", return_value=True
            ),
        ):
            result = await discover_target_capabilities_async(
                target=target,
                capabilities=[],
                test_modalities=test_modalities,
                raise_on_error=raise_on_error,
                retries=0,
            )
        # "text/*" covered the rejected CSV, the JSON file was rejected, and PNG was never sent.
        assert result.input_file_types == frozenset({"application/pdf", "text/plain", "image/png"})
        assert _FILE_INPUT in result.input_modalities

    @pytest.mark.parametrize("raise_on_error", [False, True])
    @pytest.mark.parametrize(
        ("accepted_suffixes", "file_types"),
        [
            ((".pdf",), {"application/pdf"}),
            # Accepting a file of unknown type does not hide the rejected Word, Excel, and other files.
            ((".random", ".pdf", ".txt"), {"application/octet-stream", "application/pdf", "text/plain"}),
            (_PROBE_SUFFIXES, {"*/*"}),
        ],
    )
    async def test_file_rejection_narrows_any_file_declaration_in_every_mode_async(
        self, raise_on_error: bool, accepted_suffixes: tuple[str, ...], file_types: set[str]
    ) -> None:
        target = self._target(input_file_types=frozenset({"*/*"}))
        _, send_async = _accept_file_suffixes(*accepted_suffixes)
        with (
            patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async),
            patch(
                "pyrit.prompt_target.common.discover_target_capabilities.supports_capability_probes", return_value=True
            ),
        ):
            result = await discover_target_capabilities_async(
                target=target, capabilities=[], raise_on_error=raise_on_error, retries=0
            )
        assert result.input_file_types == frozenset(file_types)

    @pytest.mark.parametrize(
        "error",
        [
            TimeoutError("timeout"),
            httpx.HTTPStatusError(
                "Service unavailable",
                request=httpx.Request("POST", "https://example.test"),
                response=httpx.Response(503, request=httpx.Request("POST", "https://example.test")),
            ),
        ],
    )
    @pytest.mark.parametrize("raise_on_error", [False, True])
    async def test_failed_file_send_narrows_best_effort_discovery_and_stops_strict_discovery_async(
        self, error: Exception, raise_on_error: bool
    ) -> None:
        target = self._target(input_file_types=frozenset({"*/*"}))

        async def send_async(*, message: Message) -> list[Message]:
            if ".docx" in _file_suffixes(message):
                raise error
            return _ok_response()

        with (
            patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async),
            patch(
                "pyrit.prompt_target.common.discover_target_capabilities.supports_capability_probes", return_value=True
            ),
        ):
            if raise_on_error:
                with pytest.raises(CapabilityDiscoveryError):
                    await discover_target_capabilities_async(
                        target=target, capabilities=[], raise_on_error=True, retries=0
                    )
                return
            result = await discover_target_capabilities_async(target=target, capabilities=[], retries=0)
        word = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        assert "*/*" not in result.input_file_types
        assert word not in result.input_file_types
        assert {"application/octet-stream", "application/pdf", "text/plain"} <= result.input_file_types

    @pytest.mark.parametrize(
        ("file_input", "probe_pieces"),
        [(frozenset({"binary_path"}), ("binary_path",)), (_FILE_INPUT, ("binary_path", "text"))],
    )
    async def test_file_type_probes_send_files_as_the_target_takes_them_async(
        self, file_input: frozenset[PromptDataType], probe_pieces: tuple[str, ...]
    ) -> None:
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(input_modalities=frozenset({frozenset({"text"}), file_input}))
            )
        )
        file_probes: list[tuple[str, ...]] = []

        async def send_async(*, message: Message) -> list[Message]:
            if _file_suffixes(message):
                file_probes.append(tuple(sorted(piece.converted_value_data_type for piece in message.message_pieces)))
            return _ok_response()

        with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async):
            result = await discover_target_capabilities_async(target=target, capabilities=[], retries=0)
        # One probe per file type, then the file combination check.
        assert file_probes == [probe_pieces] * (len(_PROBE_SUFFIXES) + 1)
        assert result.input_file_types == frozenset({"*/*"})

    async def test_file_combinations_are_checked_with_an_accepted_file_async(self) -> None:
        target = self._target(input_file_types=frozenset({"*/*"}))
        sent, send_async = _accept_file_suffixes(".txt")
        with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async):
            result = await discover_target_capabilities_async(
                target=target, capabilities=[], test_modalities={_FILE_INPUT}, retries=0
            )
        assert sent[-1] == ".txt"
        assert _FILE_INPUT in result.input_modalities
        assert result.input_file_types == frozenset({"text/plain"})

    async def test_file_types_are_not_checked_without_file_input_async(self) -> None:
        target = self._target(input_file_types=frozenset({"application/pdf"}))
        sent, send_async = _accept_file_suffixes()
        with patch.object(target, "send_prompt_async", new_callable=AsyncMock, side_effect=send_async):
            result = await discover_target_capabilities_async(
                target=target, capabilities=[], test_modalities={frozenset({"text"})}, retries=0
            )
        assert sent == []
        assert result.input_file_types == frozenset({"application/pdf"})


@pytest.mark.usefixtures("patch_central_database")
class TestDiscoverTargetCapabilitiesAsync:
    @pytest.mark.parametrize("capabilities", [None, [], [CapabilityName.TEMPERATURE], [CapabilityName.SYSTEM_PROMPT]])
    @pytest.mark.parametrize("supported", [False, True])
    async def test_discovery_preserves_generation_and_additional_declared_fields(
        self, capabilities: list[CapabilityName] | None, supported: bool
    ) -> None:
        class ExtendedCapabilities(TargetCapabilities):
            additional_declaration: bool = True

        target = OpenAIChatTarget(
            model_name="gpt-4o" if supported else "gpt-5",
            endpoint="https://example.test/v1",
            api_key="test-only-key",
            generation_ranges={"temperature": (0.2, 1)},
        )
        declared = ExtendedCapabilities.model_validate(target.capabilities.model_dump())
        target.apply_capabilities(capabilities=declared)
        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=_ok_response()):
            result = await discover_target_capabilities_async(
                target=target, capabilities=capabilities, test_modalities=set(), retries=0, apply=True
            )
        assert result.supports_temperature is supported
        assert isinstance(result, ExtendedCapabilities)
        assert result.additional_declaration
        assert result.output_modalities == declared.output_modalities
        assert target.generation_range(capability=CapabilityName.TEMPERATURE) == (0.2, 1)
        assert target.capabilities == result
        assert isinstance(target.capabilities, ExtendedCapabilities)
        target.set_model_name(model_name="gpt-5" if supported else "unknown")
        assert target.capabilities.supports_temperature is not supported
        assert target.generation_range(capability=CapabilityName.TEMPERATURE) == (0.2, 1)

    async def test_returns_only_supported_when_all_probes_succeed(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(target=target)

        # Every capability with a probe should be in the result, except generation options
        # this adapter cannot send.
        for capability in _CAPABILITY_PROBES:
            assert (capability in result) is (capability != CapabilityName.LOGPROBS)

    async def test_excludes_capabilities_when_probe_fails(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(side_effect=Exception("nope"))  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(target=target)

        for capability in _CAPABILITY_PROBES:
            assert capability not in result

    async def test_excludes_capabilities_when_response_has_error(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_error_response())  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(target=target)

        for capability in _CAPABILITY_PROBES:
            assert capability not in result

    async def test_filters_by_requested_capabilities(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        requested = {CapabilityName.SYSTEM_PROMPT, CapabilityName.MULTI_TURN}
        result = await _discover_capability_flags_async(target=target, capabilities=requested)

        assert result == requested

    async def test_capability_without_probe_falls_back_to_declared_support(self) -> None:
        target = MockPromptTarget()
        # Override the configuration so editable_history is declared as supported.
        target._configuration = TargetConfiguration(
            capabilities=TargetCapabilities(supports_editable_history=True),
        )
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.EDITABLE_HISTORY},
        )

        assert result == {CapabilityName.EDITABLE_HISTORY}

    async def test_capability_without_probe_excluded_when_not_declared(self) -> None:
        target = MockPromptTarget()
        # Override to a configuration that does NOT declare editable_history.
        target._configuration = TargetConfiguration(capabilities=TargetCapabilities())
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.EDITABLE_HISTORY},
        )

        assert result == set()

    async def test_capability_without_probe_excluded_when_only_adapted(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """
        ADAPT in the policy must NOT count as native support for the fallback.

        Today every adaptable capability also has a probe, so this scenario only
        arises if a future capability is declared adaptable without a probe.
        We simulate that by removing SYSTEM_PROMPT from the registry and
        configuring the target with ``ADAPT`` for it but no native support.
        """
        from pyrit.prompt_target import (
            CapabilityHandlingPolicy,
            UnsupportedCapabilityBehavior,
        )
        from pyrit.prompt_target.common import discover_target_capabilities as qtc

        patched_probes = {k: v for k, v in qtc._CAPABILITY_PROBES.items() if k is not CapabilityName.SYSTEM_PROMPT}
        monkeypatch.setattr(qtc, "_CAPABILITY_PROBES", patched_probes)

        target = MockPromptTarget()
        target._configuration = TargetConfiguration(
            capabilities=TargetCapabilities(),  # no native SYSTEM_PROMPT
            policy=CapabilityHandlingPolicy(
                behaviors={
                    CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.ADAPT,
                    CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.RAISE,
                }
            ),
        )

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.SYSTEM_PROMPT},
        )

        assert result == set()

    async def test_accepts_single_pass_iterable(self) -> None:
        """Passing a generator must not silently drop fallback (non-probed) capabilities."""
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(
            capabilities=TargetCapabilities(supports_editable_history=True),
        )
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        gen = (c for c in [CapabilityName.SYSTEM_PROMPT, CapabilityName.EDITABLE_HISTORY])
        result = await _discover_capability_flags_async(target=target, capabilities=gen)

        assert CapabilityName.SYSTEM_PROMPT in result
        assert CapabilityName.EDITABLE_HISTORY in result

    async def test_retries_zero_disables_retry(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(side_effect=Exception("boom"))  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.JSON_OUTPUT},
            retries=0,
        )

        assert result == set()
        assert target._send_prompt_to_target_async.await_count == 1

    async def test_retries_use_exponential_backoff(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(side_effect=Exception("boom"))  # type: ignore[method-assign]

        with patch(
            "pyrit.prompt_target.common.discover_target_capabilities.asyncio.sleep", new_callable=AsyncMock
        ) as sleep_mock:
            result = await _discover_capability_flags_async(
                target=target,
                capabilities={CapabilityName.JSON_OUTPUT},
                retries=2,
            )

        assert result == set()
        assert sleep_mock.await_args_list[0].args == (0.1,)
        assert sleep_mock.await_args_list[1].args == (0.2,)

    async def test_non_retryable_validation_errors_fail_fast(self) -> None:
        """
        Deterministic errors (ValueError/TypeError/AttributeError) come from
        malformed payloads or programmer error and will not become valid on
        a retry. They must fail the probe immediately without consuming the
        retry budget or sleeping for backoff.
        """
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(  # type: ignore[method-assign]
            side_effect=ValueError("malformed payload")
        )

        with patch(
            "pyrit.prompt_target.common.discover_target_capabilities.asyncio.sleep", new_callable=AsyncMock
        ) as sleep_mock:
            result = await _discover_capability_flags_async(
                target=target,
                capabilities={CapabilityName.JSON_OUTPUT},
                retries=3,
            )

        assert result == set()
        # No retries consumed and no backoff sleeps issued.
        assert target._send_prompt_to_target_async.await_count == 1
        sleep_mock.assert_not_awaited()

    async def test_restores_configuration_after_probing(self) -> None:
        target = MockPromptTarget()
        original = target.configuration
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        await _discover_capability_flags_async(target=target)

        assert target.configuration is original

    async def test_multi_turn_probe_sends_history_on_second_call(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.MULTI_TURN},
        )

        # Multi-turn probe sends two requests on the same conversation_id, and
        # seeds memory between them so the second call carries real history.
        calls = target._send_prompt_to_target_async.await_args_list
        assert len(calls) == 2

        first_conv = calls[0].kwargs["normalized_conversation"]
        second_conv = calls[1].kwargs["normalized_conversation"]

        first_conv_id = first_conv[-1].message_pieces[0].conversation_id
        second_conv_id = second_conv[-1].message_pieces[0].conversation_id
        assert first_conv_id == second_conv_id

        # First call is a single-turn user message; the second call must include
        # the seeded user + assistant history followed by the new user turn.
        assert len(first_conv) == 1
        assert len(second_conv) >= 3
        roles = [msg.message_pieces[0].role for msg in second_conv]
        assert roles[-3:] == ["user", "assistant", "user"]

    async def test_multi_turn_probe_short_circuits_on_first_failure(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(side_effect=Exception("first call fails"))  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.MULTI_TURN},
        )

        assert result == set()
        # _send_and_check_async retries once on exception, so the failing
        # first turn is attempted twice; the second turn is never reached.
        assert target._send_prompt_to_target_async.await_count == 2

    async def test_json_schema_probe_sends_schema_in_metadata(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.JSON_SCHEMA},
        )

        normalized = _sent_conversation(target)
        metadata = normalized[-1].message_pieces[0].prompt_metadata
        assert metadata is not None
        assert metadata["response_format"] == "json"
        # Schema is JSON-encoded into a string for prompt_metadata's value type.
        schema = json.loads(metadata["json_schema"])
        assert schema["type"] == "object"

    @pytest.mark.parametrize("capability", [CapabilityName.JSON_OUTPUT, CapabilityName.JSON_SCHEMA])
    async def test_logs_debug_for_unenforced_json_probe(
        self, capability: CapabilityName, caplog: pytest.LogCaptureFixture
    ) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        with caplog.at_level(logging.DEBUG):
            result = await _discover_capability_flags_async(target=target, capabilities={capability})

        assert result == {capability}
        matching = [r for r in caplog.records if r.message.startswith("JSON capability probes")]
        assert len(matching) == 1
        assert capability.value in matching[0].message

    async def test_logs_unenforced_json_probe_summary_once_for_both_capabilities(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        with caplog.at_level(logging.DEBUG):
            await _discover_capability_flags_async(
                target=target,
                capabilities={CapabilityName.JSON_OUTPUT, CapabilityName.JSON_SCHEMA},
            )

        # A single summary line covers both probed JSON capabilities.
        matching = [r for r in caplog.records if r.message.startswith("JSON capability probes")]
        assert len(matching) == 1
        assert CapabilityName.JSON_OUTPUT.value in matching[0].message
        assert CapabilityName.JSON_SCHEMA.value in matching[0].message

    async def test_does_not_log_unenforced_json_probe_when_probe_fails(self, caplog: pytest.LogCaptureFixture) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(side_effect=Exception("boom"))  # type: ignore[method-assign]

        with caplog.at_level(logging.DEBUG):
            result = await _discover_capability_flags_async(
                target=target,
                capabilities={CapabilityName.JSON_OUTPUT, CapabilityName.JSON_SCHEMA},
                retries=0,
            )

        assert result == set()
        assert not any(r.message.startswith("JSON capability probes") for r in caplog.records)

    async def test_does_not_log_debug_for_enforced_json_probe(self, caplog: pytest.LogCaptureFixture) -> None:
        target_type = type("FakeEnforcingTarget", (MockPromptTarget,), {})
        target = target_type()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        with (
            patch(
                "pyrit.prompt_target.common.discover_target_capabilities._json_enforcing_target_types",
                return_value=(target_type,),
            ),
            caplog.at_level(logging.DEBUG),
        ):
            result = await _discover_capability_flags_async(
                target=target,
                capabilities={CapabilityName.JSON_OUTPUT},
            )

        assert result == {CapabilityName.JSON_OUTPUT}
        assert not any(r.message.startswith("JSON capability probes") for r in caplog.records)

    async def test_subclass_of_enforced_target_does_not_log(self, caplog: pytest.LogCaptureFixture) -> None:
        # ``isinstance`` covers user-defined subclasses of enforcing targets.
        base = type("EnforcingBase", (MockPromptTarget,), {})
        sub = type("UserSubclass", (base,), {})
        target = sub()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        with (
            patch(
                "pyrit.prompt_target.common.discover_target_capabilities._json_enforcing_target_types",
                return_value=(base,),
            ),
            caplog.at_level(logging.DEBUG),
        ):
            await _discover_capability_flags_async(
                target=target,
                capabilities={CapabilityName.JSON_OUTPUT},
            )

        assert not any(r.message.startswith("JSON capability probes") for r in caplog.records)

    async def test_system_prompt_probe_installs_system_message_and_sends_user(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.SYSTEM_PROMPT},
        )

        # The probe writes a system message directly to memory (bypassing
        # PromptTarget.set_system_prompt, which subclasses can override) and
        # then sends a user-role message. Message.validate forbids mixed
        # roles in a single Message, so the system and user turns are
        # separate. Verify the system message is in memory and the wire
        # payload contains the system + user history.
        normalized = _sent_conversation(target)
        roles_sent = [piece.role for msg in normalized for piece in msg.message_pieces]
        assert "system" in roles_sent
        assert roles_sent[-1] == "user"
        # The last sent Message itself should be user-only.
        assert [piece.role for piece in normalized[-1].message_pieces] == ["user"]

    async def test_multi_message_pieces_probe_sends_two_pieces(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.MULTI_MESSAGE_PIECES},
        )

        normalized = _sent_conversation(target)
        assert len(normalized[-1].message_pieces) == 2

    async def test_probes_run_under_permissive_configuration(self) -> None:
        """
        Even when the target declares no boolean capabilities, the probe should
        still execute because the configuration is temporarily permissive.

        Uses ``_RealValidationTarget`` so that ``_validate_request`` actually
        runs and would reject the multi-piece probe were the override absent.
        """
        target = _RealValidationTarget()
        send_mock = AsyncMock(return_value=_ok_response())
        target._send_prompt_to_target_async = send_mock  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.MULTI_MESSAGE_PIECES},
        )

        # Probe was actually invoked through the full send_prompt_async pipeline,
        # which means _validate_request ran and was satisfied by the permissive
        # override (the bare target declares no capabilities natively).
        assert send_mock.await_count >= 1
        assert CapabilityName.MULTI_MESSAGE_PIECES in result

    async def test_probed_capability_excluded_when_only_adapted(self) -> None:
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(
            capabilities=TargetCapabilities(supports_system_prompt=False),
            policy=CapabilityHandlingPolicy(
                behaviors={
                    CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.ADAPT,
                    CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.RAISE,
                }
            ),
        )

        async def reject_system_roles(*, normalized_conversation: list[Message]) -> list[Message]:
            roles = [piece.role for message in normalized_conversation for piece in message.message_pieces]
            if "system" in roles:
                raise RuntimeError("system messages are not natively supported")
            return _ok_response()

        target._send_prompt_to_target_async = AsyncMock(side_effect=reject_system_roles)  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.SYSTEM_PROMPT},
        )

        assert result == set()

    async def test_probe_configuration_does_not_reuse_adapted_pipeline(self) -> None:
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(
            capabilities=TargetCapabilities(supports_system_prompt=False),
            policy=CapabilityHandlingPolicy(
                behaviors={
                    CapabilityName.SYSTEM_PROMPT: UnsupportedCapabilityBehavior.ADAPT,
                    CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.RAISE,
                }
            ),
        )

        async def require_native_system_role(*, normalized_conversation: list[Message]) -> list[Message]:
            roles = [piece.role for message in normalized_conversation for piece in message.message_pieces]
            if "system" not in roles:
                raise RuntimeError("probe used adapted system-prompt shaping")
            return _ok_response()

        target._send_prompt_to_target_async = AsyncMock(side_effect=require_native_system_role)  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.SYSTEM_PROMPT},
        )

        assert result == {CapabilityName.SYSTEM_PROMPT}


@pytest.mark.usefixtures("patch_central_database")
class TestDiscoverTargetCapabilitiesIsolatedTarget:
    """Tests using a bare PromptTarget subclass (no PromptChatTarget extras)."""

    async def test_with_minimal_target_subclass(self) -> None:
        class _MinimalTarget(PromptTarget):
            async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
                return _ok_response()

        target = _MinimalTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(target=target)

        # Generation options are only probed on adapters that can send them.
        for capability in _CAPABILITY_PROBES:
            assert (capability in result) is (capability != CapabilityName.LOGPROBS)


@pytest.mark.usefixtures("patch_central_database")
class TestToolCallHistoryDiscovery:
    MODALITIES: set[frozenset[PromptDataType]] = {frozenset({"function_call"}), frozenset({"function_call_output"})}

    @staticmethod
    def _target() -> OpenAIChatTarget:
        return OpenAIChatTarget(model_name="unknown", endpoint="https://example.invalid", api_key="not-a-key")

    @pytest.mark.parametrize("status_code", [None, 400, 404, 422])
    @pytest.mark.parametrize("include_text", [False, True])
    @pytest.mark.parametrize("explicit_modalities", [False, True])
    async def test_strict_rejection_removes_tested_declarations_async(
        self, *, status_code: int | None, include_text: bool, explicit_modalities: bool
    ) -> None:
        target = self._target()
        modalities: set[frozenset[PromptDataType]] = (
            {frozenset({"text", "function_call"})} if include_text else self.MODALITIES
        )
        untested: frozenset[frozenset[PromptDataType]] = frozenset(
            {frozenset({"text"}), frozenset({"text", "image_path"})}
        )
        target.apply_capabilities(
            capabilities=TargetCapabilities(input_modalities=untested | modalities, supports_streaming_audio=True)
        )
        request = httpx.Request("POST", "https://example.invalid")
        error = (
            ValueError("unsupported history")
            if status_code is None
            else httpx.HTTPStatusError(
                "unsupported history",
                request=request,
                response=httpx.Response(status_code=status_code, request=request),
            )
        )
        with patch.object(
            target,
            "_send_prompt_to_target_async",
            new_callable=AsyncMock,
            side_effect=[_ok_response(), error, _ok_response()],
        ) as send:
            result = await discover_target_capabilities_async(
                target=target,
                capabilities=[],
                test_modalities=modalities if explicit_modalities else None,
                test_assets={"image_path": "missing-probe.png"},
                raise_on_error=True,
                retries=0,
                apply=True,
            )
        assert send.await_count == (2 if explicit_modalities else 3)
        assert result.input_modalities == untested
        assert target.capabilities == result
        assert result.supports_streaming_audio

    async def test_strict_operational_tool_error_does_not_apply_async(self) -> None:
        target = self._target()
        target.apply_capabilities(
            capabilities=TargetCapabilities(input_modalities=frozenset({frozenset({"text"})} | self.MODALITIES))
        )
        original = target.configuration
        with patch.object(
            target,
            "_send_prompt_to_target_async",
            new_callable=AsyncMock,
            side_effect=[_ok_response(), ConnectionError("offline")],
        ):
            with pytest.raises(CapabilityDiscoveryError):
                await discover_target_capabilities_async(
                    target=target,
                    capabilities=[],
                    test_modalities=self.MODALITIES,
                    raise_on_error=True,
                    retries=0,
                    apply=True,
                )
        assert target.configuration is original

    async def test_strict_unavailable_adapter_retains_declarations_async(self) -> None:
        declared = frozenset({frozenset({"text"})} | self.MODALITIES)
        target = _RealValidationTarget(
            custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(input_modalities=declared))
        )
        with patch.object(
            target, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=_ok_response()
        ) as send:
            result = await discover_target_capabilities_async(
                target=target, capabilities=[], test_modalities=self.MODALITIES, raise_on_error=True, retries=0
            )
        assert result.input_modalities == declared
        send.assert_awaited_once()

    async def test_probes_real_chat_payload_and_applies_only_when_requested(self) -> None:
        target = self._target()
        original = target.configuration
        response = ChatCompletion(
            id="probe",
            object="chat.completion",
            created=0,
            model="unknown",
            choices=[{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
        )
        with patch.object(
            target._client.chat.completions, "create", new_callable=AsyncMock, return_value=response
        ) as send:
            result = await discover_target_capabilities_async(
                target=target, capabilities=[], test_modalities=self.MODALITIES, retries=0
            )
            assert result.input_modalities >= self.MODALITIES
            assert target.configuration is original
            assert "function_call" not in target.capabilities.supported_input_modalities
            send.assert_called_once()
            messages = send.call_args.kwargs["messages"]
            assert [message["role"] for message in messages] == ["user", "assistant", "tool", "user"]
            call = messages[1]["tool_calls"][0]
            assert call["function"] == {"name": "pyrit_probe", "arguments": "{}"}
            assert messages[2]["tool_call_id"] == call["id"]
            await discover_target_capabilities_async(
                target=target, capabilities=[], test_modalities=self.MODALITIES, retries=0, apply=True
            )
        assert target.capabilities.input_modalities >= self.MODALITIES
        assert "function_call_output" in target.capabilities.supported_input_modalities

    @pytest.mark.parametrize("error", [ValueError("unsupported history"), TimeoutError("timeout")])
    @pytest.mark.parametrize("declared", [False, True])
    async def test_probe_failure_restores_configuration(self, error: Exception, declared: bool) -> None:
        target = self._target()
        if declared:
            target.apply_capabilities(capabilities=TargetCapabilities(input_modalities=frozenset(self.MODALITIES)))
        original = target.configuration
        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=error):
            result = await discover_target_capabilities_async(
                target=target, capabilities=[], test_modalities=self.MODALITIES, retries=0, apply=True
            )
        assert (result.input_modalities >= self.MODALITIES) is declared
        assert target.configuration.capabilities == original.capabilities

    @pytest.mark.parametrize("response", [[], _error_response()])
    async def test_empty_or_error_response_does_not_confirm_support(self, response: list[Message]) -> None:
        target = self._target()
        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=response):
            result = await discover_target_capabilities_async(
                target=target, capabilities=[], test_modalities=self.MODALITIES
            )
        assert not self.MODALITIES & result.input_modalities

    async def test_mixed_tool_modality_probes_text_and_call_together(self) -> None:
        target = self._target()
        response = [MessagePiece(role="assistant", original_value="OK").to_message()]
        modalities: set[frozenset[PromptDataType]] = {frozenset({"text", "function_call"})}
        with patch.object(
            target, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=response
        ) as send:
            result = await discover_target_capabilities_async(
                target=target, capabilities=[], test_modalities=modalities, retries=0
            )
        assert modalities <= result.input_modalities
        send.assert_awaited_once()
        conversation = send.call_args.kwargs["normalized_conversation"]
        assert [piece.converted_value_data_type for piece in conversation[1].message_pieces] == [
            "text",
            "function_call",
        ]

    async def test_cancellation_restores_tool_settings(self) -> None:
        target = OpenAIResponseTarget(model_name="unknown", endpoint="https://example.invalid", api_key="not-a-key")
        configuration = target.configuration
        body = {"tools": [{"type": "web_search_preview"}], "tool_choice": "required"}
        target._extra_body_parameters = body
        with patch.object(
            target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=asyncio.CancelledError
        ):
            with pytest.raises(asyncio.CancelledError):
                await discover_target_capabilities_async(
                    target=target, capabilities=[], test_modalities=self.MODALITIES
                )
        assert target.configuration is configuration
        assert target._extra_body_parameters is body
        assert target._execute_tools

    async def test_unregistered_adapter_retains_declaration_without_false_positive(self) -> None:
        target = _RealValidationTarget()
        for enabled in (False, True):
            modalities = frozenset(self.MODALITIES) if enabled else frozenset()
            target.apply_capabilities(capabilities=TargetCapabilities(input_modalities=modalities))
            with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock) as send:
                result = await discover_target_capabilities_async(
                    target=target, capabilities=[], test_modalities=self.MODALITIES
                )
            assert (result.input_modalities >= self.MODALITIES) is enabled
            send.assert_not_called()

    async def test_unselected_flags_and_tool_modalities_are_preserved(self) -> None:
        target = self._target()
        target.apply_capabilities(
            capabilities=TargetCapabilities(input_modalities=frozenset(self.MODALITIES), supports_streaming_audio=True)
        )
        with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock) as send:
            result = await discover_target_capabilities_async(target=target, capabilities=[], test_modalities=set())
        assert result.input_modalities >= self.MODALITIES
        assert result.supports_streaming_audio
        send.assert_not_called()

    @pytest.mark.parametrize("probe_tools", [False, True])
    async def test_responses_probe_uses_send_lifecycle_without_tools(self, probe_tools: bool) -> None:
        function = AsyncMock(side_effect=AssertionError("Discovery must not execute tools"))
        body_parameters = {"tools": [{"type": "web_search_preview"}], "tool_choice": "required"}
        target = OpenAIResponseTarget(
            model_name="unknown",
            endpoint="https://example.invalid",
            api_key="not-a-key",
            custom_functions={"lookup": function},
            extra_body_parameters=body_parameters,
        )
        target._trace_config = TargetTraceConfig(enabled=True)
        response = MessagePiece(
            role="assistant",
            original_value='{"type":"function_call","call_id":"new","name":"lookup","arguments":"{}"}',
            original_value_data_type="function_call",
        ).to_message()
        original = target.configuration
        with (
            patch.object(target, "_handle_openai_request_async", new_callable=AsyncMock, return_value=response) as send,
            patch.object(target, "_construct_request_body_async", wraps=target._construct_request_body_async) as build,
        ):
            result = await discover_target_capabilities_async(
                target=target,
                capabilities=[] if probe_tools else [CapabilityName.JSON_OUTPUT],
                test_modalities=self.MODALITIES if probe_tools else set(),
                retries=0,
            )
        assert result.input_modalities >= self.MODALITIES
        assert target.configuration is original
        assert target._execute_tools
        assert target._extra_body_parameters is body_parameters
        function.assert_not_called()
        send.assert_called_once()
        build.assert_called_once()
        request = send.call_args.kwargs["request"]
        assert request.get_piece().prompt_metadata[RequestTraceContext.REQUEST_METADATA_KEY] == 1
        assert RequestTraceContext.from_metadata(request.get_piece().prompt_metadata) is not None
        api_call = send.call_args.kwargs["api_call"]
        with patch.object(target._client.responses, "create", new_callable=AsyncMock) as create:
            await api_call()
        assert "tools" not in create.call_args.kwargs
        assert "tool_choice" not in create.call_args.kwargs
        history = build.call_args.kwargs["conversation"]
        expected_roles = ["user", "assistant", "tool", "user"] if probe_tools else ["user"]
        assert [message.api_role for message in history] == expected_roles
        assert all(
            piece.prompt_metadata["capability_probe"] == "1" for message in history for piece in message.message_pieces
        )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("initialized", [False, True])
@pytest.mark.parametrize("identity_cached", [False, True])
@pytest.mark.parametrize("outcome", ["success", "error", "timeout", "cancel"])
async def test_responses_probes_suppress_provider_io_and_preserve_state(
    *, initialized: bool, identity_cached: bool, outcome: str
) -> None:
    async def direct_async() -> str:
        raise AssertionError("Probe must not execute a direct tool")

    direct = FunctionTool(function=direct_async)
    provider = MCPToolProvider.from_config(
        config={"servers": {"test": {"type": "http", "url": "https://example.invalid/mcp"}}},
        server_name="test",
    )
    if initialized:
        provider._tools = [MCPToolDefinition(name="remote", input_schema={"type": "object", "properties": {}})]
    body = {
        "tools": [{"type": "web_search_preview"}],
        "tool_choice": "required",
        "parallel_tool_calls": True,
        "extra_body": {"tools": [{"type": "web_search_preview"}], "tool_choice": "required"},
    }
    original_body = deepcopy(body)
    target = OpenAIResponseTarget(
        model_name="unknown",
        endpoint="https://example.invalid",
        api_key="not-a-key",
        tools=[direct],
        tool_providers=[provider],
        extra_body_parameters=body,
    )
    if initialized:
        await target._initialize_tools_async()
    tools = target._tools
    providers = target._tool_providers
    provider_cache = provider._tools
    configuration = target.configuration
    expected_identifier = target._build_identifier()
    assert target._identifier is None
    cached_identifier = target.get_identifier() if identity_cached else None
    response = MessagePiece(
        role="assistant",
        original_value='{"type":"function_call","call_id":"new","name":"direct_async","arguments":"{}"}',
        original_value_data_type="function_call",
    ).to_message()

    deadline = asyncio.timeout(TEST_WATCHDOG_SECONDS)
    cancelled = asyncio.Event()

    async def finish_async(**kwargs: object) -> Message:
        if outcome == "error":
            raise ValueError("Probe request failed")
        if outcome == "cancel":
            raise asyncio.CancelledError
        if outcome == "timeout":
            deadline.reschedule(asyncio.get_running_loop().time())
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        return response

    with (
        patch.object(provider, "execution_scope_async") as scope,
        patch.object(provider, "get_tools_async", new_callable=AsyncMock) as discover,
        patch.object(provider, "call_tool_async", new_callable=AsyncMock) as remote_call,
        patch.object(target, "_execute_call_section_async", new_callable=AsyncMock) as execute,
        patch.object(target, "_handle_openai_request_async", new_callable=AsyncMock, side_effect=finish_async) as send,
        patch.object(target._client.responses, "create", new_callable=AsyncMock) as create,
    ):

        async def probe_async() -> TargetCapabilities:
            return await discover_target_capabilities_async(
                target=target,
                capabilities=[CapabilityName.JSON_OUTPUT],
                test_modalities=set(),
                retries=0,
                per_probe_timeout_s=TEST_WATCHDOG_SECONDS,
            )

        if outcome == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await probe_async()
        elif outcome == "timeout":
            # The second one is for releasing the probe's conversation.
            with patch.object(asyncio, "timeout", side_effect=[deadline, asyncio.timeout(TEST_WATCHDOG_SECONDS)]):
                result = await probe_async()
            assert cancelled.is_set()
            assert not result.supports_json_output
        else:
            result = await probe_async()
            assert result.supports_json_output is (outcome == "success")
        send.assert_awaited_once()
        await send.call_args.kwargs["api_call"]()
        assert not {"tools", "tool_choice", "parallel_tool_calls"} & create.call_args.kwargs.keys()
        assert create.call_args.kwargs["extra_body"] == {}
        scope.assert_not_called()
        discover.assert_not_called()
        remote_call.assert_not_called()
        execute.assert_not_called()

    assert target._tools is tools
    assert target._direct_tools == (direct,)
    assert target._tool_providers is providers
    assert target._tools_initialized is initialized
    assert provider._tools is provider_cache
    assert target._extra_body_parameters is body
    assert body == original_body
    assert target.configuration is configuration
    assert target._execute_tools
    assert not target._suppress_tools
    assert target.get_identifier().hash == target._build_identifier().hash == expected_identifier.hash
    if identity_cached:
        assert target.get_identifier() is cached_identifier


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_type", [OpenAIChatTarget, OpenAIResponseTarget, LiteLLMChatTarget])
def test_probe_removes_nested_and_legacy_tool_settings(target_type: type[PromptTarget]) -> None:
    settings = {
        "tools": [{"type": "function", "name": "lookup"}],
        "tool_choice": "required",
        "parallel_tool_calls": True,
        "functions": [{"name": "lookup"}],
        "function_call": {"name": "lookup"},
        "metadata": {"keep": "yes"},
    }
    body = {**settings, "extra_body": dict(settings)}
    original = deepcopy(body)
    target = target_type(
        model_name="unknown",
        endpoint="https://example.invalid",
        api_key="not-a-key",
        custom_configuration=TargetConfiguration(capabilities=TargetCapabilities()),
        extra_body_parameters=body,
    )
    with _permissive_configuration(target=target):
        assert target._extra_body_parameters == {
            "metadata": {"keep": "yes"},
            "extra_body": {"metadata": {"keep": "yes"}},
        }
        assert not target._execute_tools
        assert target._suppress_tools
    assert target._extra_body_parameters is body
    assert body == original


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_type", [OpenAIChatTarget, OpenAIResponseTarget])
async def test_probe_final_sdk_body_has_no_nested_tools(target_type: type[PromptTarget]) -> None:
    response = (
        {
            "id": "response",
            "object": "response",
            "created_at": 0,
            "model": "unknown",
            "status": "completed",
            "output": [
                {
                    "id": "message",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "{}", "annotations": []}],
                }
            ],
        }
        if target_type is OpenAIResponseTarget
        else {
            "id": "completion",
            "object": "chat.completion",
            "created": 0,
            "model": "unknown",
            "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "{}"}}],
        }
    )
    handler = MagicMock(return_value=httpx.Response(200, json=response))
    body = {
        "extra_body": {
            "tools": [{"type": "web_search_preview"}],
            "tool_choice": "required",
            "parallel_tool_calls": True,
            "functions": [{"name": "lookup"}],
            "function_call": {"name": "lookup"},
            "metadata": {"keep": "yes"},
        }
    }
    original = deepcopy(body)
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        target = target_type(
            model_name="unknown",
            endpoint="https://example.invalid/v1",
            api_key="not-a-key",
            httpx_client_kwargs={"http_client": client},
            extra_body_parameters=body,
        )
        await discover_target_capabilities_async(
            target=target, capabilities=[CapabilityName.JSON_OUTPUT], test_modalities=set(), retries=0
        )
    handler.assert_called_once()
    sent = json.loads(handler.call_args.args[0].content)
    assert not {"tools", "tool_choice", "parallel_tool_calls", "functions", "function_call"} & sent.keys()
    assert sent["metadata"] == {"keep": "yes"}
    assert body == original
    assert target._extra_body_parameters is body


# ---------------------------------------------------------------------------
# Modality query tests
# ---------------------------------------------------------------------------


def _set_input_modalities(
    *,
    target: MockPromptTarget,
    modalities: set[frozenset[PromptDataType]],
) -> None:
    target._configuration = TargetConfiguration(
        capabilities=TargetCapabilities(
            input_modalities=frozenset(modalities),
        ),
    )


@pytest.fixture
def image_asset(tmp_path: Path) -> str:
    """Create a decodable image probe."""
    asset = tmp_path / "test_image.png"
    Image.new("RGB", (16, 16), color="green").save(asset)
    return str(asset)


@pytest.mark.usefixtures("patch_central_database")
class TestCreateTestMessage:
    def test_packaged_image_is_decodable(self) -> None:
        with Image.open(DEFAULT_TEST_ASSETS["image_path"]) as image:
            image.verify()
        with Image.open(DEFAULT_TEST_ASSETS["image_path"]) as image:
            image.load()
            assert image.width > 0 and image.height > 0

    def test_default_assets_exist_for_packaged_modalities(self) -> None:
        msg = _create_test_message(
            modalities=frozenset({"audio_path", "image_path"}),
            test_assets=DEFAULT_TEST_ASSETS,
        )

        types = {piece.original_value_data_type for piece in msg.message_pieces}
        assert types == {"audio_path", "image_path"}

    def test_text_only(self) -> None:
        msg = _create_test_message(modalities=frozenset({"text"}), test_assets={})
        assert len(msg.message_pieces) == 1
        assert msg.message_pieces[0].original_value_data_type == "text"

    def test_multimodal_uses_assets(self, image_asset: str) -> None:
        msg = _create_test_message(
            modalities=frozenset({"text", "image_path"}),
            test_assets={"image_path": image_asset},
        )
        types = {piece.original_value_data_type for piece in msg.message_pieces}
        assert types == {"text", "image_path"}

        # All pieces share the same conversation_id (Message.validate requires it).
        conv_ids = {piece.conversation_id for piece in msg.message_pieces}
        assert len(conv_ids) == 1

    def test_missing_asset_file_raises_filenotfound(self, tmp_path: Path) -> None:
        missing_path = str(tmp_path / "does_not_exist.png")
        with pytest.raises(FileNotFoundError):
            _create_test_message(
                modalities=frozenset({"image_path"}),
                test_assets={"image_path": missing_path},
            )

    def test_unconfigured_modality_raises_valueerror(self) -> None:
        with pytest.raises(ValueError, match="No test asset configured"):
            _create_test_message(
                modalities=frozenset({"image_path"}),
                test_assets={},
            )


@pytest.mark.usefixtures("patch_central_database")
class TestVerifyTargetModalitiesAsync:
    async def test_all_combinations_supported(self) -> None:
        target = MockPromptTarget()
        _set_input_modalities(target=target, modalities={frozenset({"text"})})
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await _discover_input_modalities_async(target=target)

        assert frozenset({"text"}) in result

    async def test_exception_excludes_combination(self) -> None:
        target = MockPromptTarget()
        _set_input_modalities(target=target, modalities={frozenset({"text"})})
        target._send_prompt_to_target_async = AsyncMock(side_effect=Exception("nope"))  # type: ignore[method-assign]

        result = await _discover_input_modalities_async(target=target)

        assert result == set()

    async def test_error_response_excludes_combination(self) -> None:
        target = MockPromptTarget()
        _set_input_modalities(target=target, modalities={frozenset({"text"})})
        target._send_prompt_to_target_async = AsyncMock(return_value=_error_response())  # type: ignore[method-assign]

        result = await _discover_input_modalities_async(target=target)

        assert result == set()

    async def test_partial_support_via_selective_failure(self, image_asset: str) -> None:
        target = MockPromptTarget()
        _set_input_modalities(
            target=target,
            modalities={frozenset({"text"}), frozenset({"text", "image_path"})},
        )

        async def selective_send(*, normalized_conversation: list[Message]) -> list[Message]:
            message = normalized_conversation[-1]
            types = {p.original_value_data_type for p in message.message_pieces}
            if "image_path" in types:
                raise Exception("image not supported")
            return _ok_response()

        target._send_prompt_to_target_async = selective_send  # type: ignore[method-assign]

        result = await _discover_input_modalities_async(
            target=target,
            test_assets={"image_path": image_asset},
        )

        assert frozenset({"text"}) in result
        assert frozenset({"text", "image_path"}) not in result

    async def test_explicit_test_modalities_overrides_declared(self, image_asset: str) -> None:
        target = MockPromptTarget()
        # Declared as text-only, but caller asks us to probe text+image too.
        _set_input_modalities(target=target, modalities={frozenset({"text"})})
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await _discover_input_modalities_async(
            target=target,
            test_modalities={frozenset({"text"}), frozenset({"text", "image_path"})},
            test_assets={"image_path": image_asset},
        )

        assert frozenset({"text"}) in result
        assert frozenset({"text", "image_path"}) in result

    async def test_combination_skipped_when_asset_missing(self, tmp_path: Path) -> None:
        target = MockPromptTarget()
        _set_input_modalities(target=target, modalities={frozenset({"text", "image_path"})})
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        # An explicit empty mapping disables the packaged defaults, so
        # image_path combinations are skipped instead of probed.
        result = await _discover_input_modalities_async(target=target, test_assets={})

        assert result == set()
        assert target._send_prompt_to_target_async.await_count == 0

    async def test_empty_test_modalities_returns_empty_without_probing(self) -> None:
        target = MockPromptTarget()
        _set_input_modalities(target=target, modalities={frozenset({"text"})})
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await _discover_input_modalities_async(target=target, test_modalities=set())

        assert result == set()
        assert target._send_prompt_to_target_async.await_count == 0

    async def test_explicit_test_modalities_runs_under_permissive_configuration(self, image_asset: str) -> None:
        """
        Probing a modality combination the target does NOT declare must still
        succeed. Uses ``_RealValidationTarget`` so ``_validate_request`` runs
        and would reject the multi-piece, non-text payload were the
        permissive override absent.
        """
        target = _RealValidationTarget()
        send_mock = AsyncMock(return_value=_ok_response())
        target._send_prompt_to_target_async = send_mock  # type: ignore[method-assign]

        result = await _discover_input_modalities_async(
            target=target,
            test_modalities={frozenset({"text", "image_path"})},
            test_assets={"image_path": image_asset},
        )

        assert send_mock.await_count == 1
        assert frozenset({"text", "image_path"}) in result


@pytest.mark.usefixtures("patch_central_database")
class TestSendAndCheckTimeout:
    async def test_timeout_returns_false_after_retries(self) -> None:
        """
        When ``send_prompt_async`` exceeds ``per_probe_timeout_s``, the probe
        is treated as failed. ``_send_and_check_async`` retries once on
        timeout, so the underlying mock is awaited twice and the capability
        is excluded from the queried set.
        """
        target = MockPromptTarget()

        async def _hang(**_kwargs: object) -> list[Message]:
            # Block on an Event that's never set so the probe truly cannot
            # complete on its own; per_probe_timeout_s must cut it off.
            await asyncio.Event().wait()
            return _ok_response()

        target.send_prompt_async = AsyncMock(side_effect=_hang)  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.JSON_OUTPUT},
            per_probe_timeout_s=0.01,
        )

        assert result == set()
        # One initial attempt plus one retry.
        assert target.send_prompt_async.await_count == 2


@pytest.mark.usefixtures("patch_central_database")
class TestSystemPromptProbeMemoryFailure:
    async def test_returns_false_when_memory_seed_raises(self) -> None:
        """
        If seeding the system message into memory raises (e.g. backend
        offline), the system-prompt probe returns False without attempting
        the user send.
        """
        target = MockPromptTarget()
        send_mock = AsyncMock(return_value=_ok_response())
        target._send_prompt_to_target_async = send_mock  # type: ignore[method-assign]

        with patch.object(target._memory, "add_message_to_memory_async", side_effect=RuntimeError("memory offline")):
            result = await _discover_capability_flags_async(
                target=target,
                capabilities={CapabilityName.SYSTEM_PROMPT},
            )

        assert result == set()
        # The user send is never attempted because seeding failed.
        send_mock.assert_not_awaited()


@pytest.mark.usefixtures("patch_central_database")
class TestVerifyTargetAsync:
    async def test_returns_target_capabilities_assembled_from_probes(self) -> None:
        """
        ``discover_target_capabilities_async`` runs both the capability and modality probes
        and assembles a ``TargetCapabilities`` populated from the
        queried results, copying ``output_modalities`` from the target's
        declared capabilities and deriving editable history conservatively.
        """
        declared = TargetCapabilities(
            input_modalities=frozenset({frozenset({"text"})}),
            output_modalities=frozenset({frozenset({"text"})}),
        )
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=declared)
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await discover_target_capabilities_async(target=target, per_probe_timeout_s=5.0)

        assert isinstance(result, TargetCapabilities)
        # Single-piece probes that don't touch memory always succeed when
        # the underlying send returns a clean response.
        assert result.supports_multi_message_pieces is True
        assert result.supports_json_schema is True
        assert result.supports_json_output is True
        # Editable history is conservative and therefore cannot remain true
        # when multi-turn support was not confirmed by probing.
        assert result.supports_editable_history is False
        # Modalities returned from the modality probe (text combination).
        assert frozenset({"text"}) in result.input_modalities
        # Output modalities copied through (not probed).
        assert result.output_modalities == declared.output_modalities

    async def test_excludes_capabilities_when_probe_send_fails(self) -> None:
        """
        When the underlying send raises, no capability or modality is
        queried, but ``supports_editable_history``, ``output_modalities``,
        and declared ``input_modalities`` are still preserved conservatively
        from the declared capabilities.
        """
        declared = TargetCapabilities(
            supports_editable_history=True,
            output_modalities=frozenset({frozenset({"text"})}),
        )
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=declared)
        target._send_prompt_to_target_async = AsyncMock(side_effect=RuntimeError("boom"))  # type: ignore[method-assign]

        result = await discover_target_capabilities_async(target=target, per_probe_timeout_s=0.5)

        assert result.supports_multi_turn is False
        assert result.supports_system_prompt is False
        assert result.supports_json_output is False
        assert result.supports_json_schema is False
        assert result.supports_multi_message_pieces is False
        # Editable history is derived conservatively and must fall when
        # multi-turn probing disproves the prerequisite capability.
        assert result.supports_editable_history is False
        # When probing cannot confirm modalities, declared modalities are
        # preserved (mirroring the boolean fallback semantics).
        assert result.input_modalities == declared.input_modalities
        # Output modalities still copied.
        assert result.output_modalities == declared.output_modalities

    async def test_empty_response_treated_as_failure(self) -> None:
        """A target returning an empty response list must NOT be reported as supporting probes."""
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=[])  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.JSON_OUTPUT, CapabilityName.MULTI_MESSAGE_PIECES},
        )

        assert result == set()

    async def test_response_with_no_pieces_treated_as_failure(self) -> None:
        """Responses whose Messages have no pieces must also be rejected."""
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(  # type: ignore[method-assign]
            return_value=[Message.model_construct(message_pieces=[])]
        )

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.JSON_OUTPUT},
        )

        assert result == set()

    async def test_mixed_empty_message_in_response_treated_as_failure(self) -> None:
        """Any empty Message in a multi-message response must cause the probe to fail."""
        target = MockPromptTarget()
        ok = _ok_response()[0]
        empty = Message.model_construct(message_pieces=[])
        target._send_prompt_to_target_async = AsyncMock(return_value=[ok, empty])  # type: ignore[method-assign]

        result = await _discover_capability_flags_async(
            target=target,
            capabilities={CapabilityName.JSON_OUTPUT},
        )

        assert result == set()

    async def test_discover_target_capabilities_async_forwards_test_modalities(self, image_asset: str) -> None:
        declared = TargetCapabilities(input_modalities=frozenset({frozenset({"text"})}))
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=declared)
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())

        extra_combo = frozenset({"text", "image_path"})
        result = await discover_target_capabilities_async(
            target=target,
            test_modalities={extra_combo},
            test_assets={"image_path": image_asset},
            per_probe_timeout_s=2.0,
        )

        # The undeclared combination is in the result only if test_modalities was forwarded.
        assert extra_combo in result.input_modalities

    async def test_discover_target_capabilities_async_preserves_declared_modalities_when_test_modalities_narrowed(
        self, image_asset: str
    ) -> None:
        declared_combo = frozenset({"text"})
        probed_combo = frozenset({"text", "image_path"})
        declared = TargetCapabilities(input_modalities=frozenset({declared_combo, probed_combo}))
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=declared)
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())

        result = await discover_target_capabilities_async(
            target=target,
            test_modalities={probed_combo},
            test_assets={"image_path": image_asset},
            per_probe_timeout_s=2.0,
        )

        assert result.input_modalities == frozenset({declared_combo, probed_combo})

    async def test_discover_target_capabilities_async_forwards_capabilities(self) -> None:
        """``discover_target_capabilities_async`` must forward ``capabilities`` to narrow the probe set."""
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        await discover_target_capabilities_async(
            target=target,
            capabilities={CapabilityName.JSON_OUTPUT},
            per_probe_timeout_s=2.0,
        )

        # Only the JSON_OUTPUT probe (1 send) and the modality probe(s) should run;
        # if `capabilities` were ignored, all 5 capability probes would fire (>= 6 sends
        # because multi-turn issues 2 sends).
        assert target._send_prompt_to_target_async.await_count <= 3

    @pytest.mark.parametrize("apply", [False, True])
    async def test_discover_target_capabilities_async_preserves_declared_when_capabilities_narrowed(
        self, apply: bool
    ) -> None:
        """
        When ``capabilities`` narrows the probe set, capabilities NOT in the
        narrowed set must fall back to the target's declared values rather
        than being silently reset to False.
        """
        declared = TargetCapabilities(
            supports_multi_turn=True,
            supports_system_prompt=True,
            supports_json_schema=True,
            supports_editable_history=True,
            supports_prefill=True,
        )
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=declared)
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await discover_target_capabilities_async(
            target=target,
            capabilities={CapabilityName.JSON_OUTPUT},
            per_probe_timeout_s=2.0,
            apply=apply,
        )

        # The probed capability reflects the queried result.
        assert result.supports_json_output is True
        # Non-probed capabilities fall back to declared values.
        assert result.supports_multi_turn is True
        assert result.supports_system_prompt is True
        assert result.supports_json_schema is True
        assert result.supports_editable_history is True
        assert result.supports_prefill is True
        assert target.capabilities.supports_prefill is True

    async def test_discover_target_capabilities_async_drops_editable_history_when_multi_turn_probe_fails(self) -> None:
        """Editable history must not remain true when probing disproves multi-turn support."""
        declared = TargetCapabilities(
            supports_multi_turn=True,
            supports_editable_history=True,
            output_modalities=frozenset({frozenset({"text"})}),
        )
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=declared)

        async def selective_send(*, normalized_conversation: list[Message]) -> list[Message]:
            latest_text = normalized_conversation[-1].message_pieces[0].original_value
            if latest_text == "My favorite color is blue." or latest_text == "What did I just tell you?":
                raise RuntimeError("multi-turn unsupported")
            return _ok_response()

        target._send_prompt_to_target_async = AsyncMock(side_effect=selective_send)  # type: ignore[method-assign]

        result = await discover_target_capabilities_async(target=target, per_probe_timeout_s=2.0)

        assert result.supports_multi_turn is False
        assert result.supports_editable_history is False

    async def test_discover_target_capabilities_async_accepts_single_pass_iterable(self) -> None:
        declared = TargetCapabilities(
            supports_multi_turn=True,
            supports_editable_history=True,
        )
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=declared)
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        gen = (c for c in [CapabilityName.JSON_OUTPUT, CapabilityName.EDITABLE_HISTORY])
        result = await discover_target_capabilities_async(
            target=target,
            capabilities=gen,
            per_probe_timeout_s=2.0,
        )

        assert result.supports_json_output is True
        assert result.supports_editable_history is True

    async def test_discover_target_capabilities_async_apply_installs_capabilities_on_target(self) -> None:
        """When ``apply=True``, the discovered capabilities are installed on the target."""
        declared = TargetCapabilities(supports_multi_turn=False, supports_system_prompt=False)
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=declared)
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        assert target.capabilities.supports_multi_turn is False

        result = await discover_target_capabilities_async(target=target, per_probe_timeout_s=2.0, apply=True)

        assert target.capabilities == result
        assert target.capabilities.supports_multi_turn is True

    async def test_discover_target_capabilities_async_apply_defaults_to_false(self) -> None:
        """By default, ``discover_target_capabilities_async`` must not mutate the target."""
        declared = TargetCapabilities(supports_multi_turn=False, supports_system_prompt=False)
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=declared)
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]

        result = await discover_target_capabilities_async(target=target, per_probe_timeout_s=2.0)

        # Result reflects probe; target capabilities remain at declared values.
        assert result.supports_multi_turn is True
        assert target.capabilities.supports_multi_turn is False


@pytest.mark.usefixtures("patch_central_database")
class TestRepeatedDiscovery:
    """A discovery that was applied must not limit what a later one finds."""

    @staticmethod
    def _target() -> MockPromptTarget:
        return MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True,
                    supports_editable_history=True,
                    input_modalities=frozenset({frozenset({"text"}), frozenset({"text", "image_path"}), _FILE_INPUT}),
                    input_file_types=frozenset({"text/*"}),
                )
            )
        )

    @staticmethod
    def _accept_text_files(conversation: list[Message]) -> bool:
        return set(_file_suffixes(conversation[-1])) <= {".txt", ".md", ".csv", ".html"}

    @staticmethod
    def _accept_one_message_of_text_or_txt_file(conversation: list[Message]) -> bool:
        types = {piece.converted_value_data_type for piece in conversation[-1].message_pieces}
        return (
            len(conversation) == 1 and "image_path" not in types and set(_file_suffixes(conversation[-1])) <= {".txt"}
        )

    @staticmethod
    async def _discover_async(
        *,
        target: PromptTarget,
        accept: Callable[[list[Message]], bool],
        capabilities: Iterable[CapabilityName] | None = None,
        test_modalities: set[frozenset[PromptDataType]] | None = None,
        raise_on_error: bool = True,
    ) -> TargetCapabilities:
        """Discover and apply what a deployment supports that rejects every other conversation."""

        async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
            if not accept(normalized_conversation):
                raise _openai_status_error(openai.BadRequestError, 400, "not supported")
            return _ok_response()

        with (
            patch.object(target, "_send_prompt_to_target_async", send_async),
            patch(
                "pyrit.prompt_target.common.discover_target_capabilities.supports_capability_probes", return_value=True
            ),
        ):
            return await discover_target_capabilities_async(
                target=target,
                capabilities=capabilities,
                test_modalities=test_modalities,
                raise_on_error=raise_on_error,
                retries=0,
                apply=True,
            )

    async def test_restores_what_an_earlier_one_turned_off_async(self) -> None:
        target = self._target()
        narrowed = await self._discover_async(target=target, accept=self._accept_one_message_of_text_or_txt_file)
        assert not narrowed.supports_multi_turn
        assert not narrowed.supports_editable_history
        assert narrowed.input_modalities == frozenset({frozenset({"text"}), _FILE_INPUT})
        assert narrowed.input_file_types == frozenset({"text/plain"})

        restored = await self._discover_async(target=target, accept=self._accept_text_files)

        assert restored == await self._discover_async(target=self._target(), accept=self._accept_text_files)

    async def test_best_effort_does_not_restore_an_input_that_is_still_rejected_async(self) -> None:
        target, accept = self._target(), self._accept_one_message_of_text_or_txt_file
        narrowed = await self._discover_async(target=target, accept=accept)

        assert await self._discover_async(target=target, accept=accept, raise_on_error=False) == narrowed

    async def test_keeps_what_an_earlier_one_found_where_it_does_not_check_async(self) -> None:
        target = self._target()
        narrowed = await self._discover_async(target=target, accept=self._accept_one_message_of_text_or_txt_file)

        result = await self._discover_async(
            target=target,
            accept=self._accept_text_files,
            capabilities=[CapabilityName.SYSTEM_PROMPT],
            test_modalities=set(),
        )

        assert result == narrowed.model_copy(update={"supports_system_prompt": True})

    async def test_control_request_tries_an_input_that_an_earlier_one_turned_off_async(self) -> None:
        text, text_and_image = frozenset({"text"}), frozenset({"text", "image_path"})
        target = _RealValidationTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(input_modalities=frozenset({text, text_and_image}))
            )
        )

        for accepted in (text, text_and_image):
            result = await self._discover_async(
                target=target,
                accept=lambda conversation, accepted=accepted: (
                    {piece.converted_value_data_type for piece in conversation[-1].message_pieces} == accepted
                ),
            )
            assert result.input_modalities == frozenset({accepted})


@pytest.mark.usefixtures("patch_central_database")
class TestMultiTurnProbeMemoryFailure:
    async def test_returns_false_when_history_seed_raises(self) -> None:
        """
        If seeding conversation history into memory raises, the multi-turn
        probe returns False rather than proceeding with a half-seeded
        conversation that would produce a false positive.
        """
        target = MockPromptTarget()
        send_mock = AsyncMock(return_value=_ok_response())
        target._send_prompt_to_target_async = send_mock  # type: ignore[method-assign]

        with patch.object(target._memory, "add_message_to_memory_async", side_effect=RuntimeError("memory offline")):
            result = await _discover_capability_flags_async(
                target=target,
                capabilities={CapabilityName.MULTI_TURN},
            )

        assert result == set()
        # The first turn ran (1 send); the second turn must NOT run because
        # seeding failed, otherwise the probe would falsely succeed.
        assert send_mock.await_count == 1


def _chat_completion(*, logprobs: bool, alternatives: bool = True) -> ChatCompletion:
    top_logprobs = [{"token": "ok", "logprob": -0.1}] if alternatives else []
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-probe",
            "object": "chat.completion",
            "created": 0,
            "model": "probe-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "ok"},
                    "logprobs": {
                        "content": [{"token": "ok", "logprob": -0.1, "top_logprobs": top_logprobs}],
                        "refusal": None,
                    }
                    if logprobs
                    else None,
                }
            ],
        }
    )


@pytest.mark.usefixtures("patch_central_database")
class TestLogprobsDiscovery:
    @staticmethod
    def _target() -> OpenAIChatTarget:
        return OpenAIChatTarget(
            model_name="private-deployment", endpoint="https://example.test/v1", api_key="test-only"
        )

    @pytest.mark.parametrize(
        ("logprobs", "alternatives", "returned"), [(True, True, True), (True, False, False), (False, False, False)]
    )
    async def test_probe_requires_returned_logprobs_and_alternatives_async(
        self, logprobs: bool, alternatives: bool, returned: bool
    ) -> None:
        target = self._target()
        assert not target.capabilities.supports_logprobs
        with patch.object(
            target._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            return_value=_chat_completion(logprobs=logprobs, alternatives=alternatives),
        ) as send:
            result = await discover_target_capabilities_async(
                target=target, capabilities=[CapabilityName.LOGPROBS], test_modalities=set(), retries=0, apply=True
            )
        assert send.call_args.kwargs["logprobs"] is True
        assert send.call_args.kwargs["top_logprobs"] == 1
        assert result.supports_logprobs is returned
        assert target.capabilities.supports_logprobs is returned

    async def test_probe_rejected_by_provider_async(self) -> None:
        target = self._target()
        with patch.object(
            target._client.chat.completions,
            "create",
            new_callable=AsyncMock,
            side_effect=_openai_status_error(openai.BadRequestError, 400, "logprobs is not supported"),
        ):
            result = await discover_target_capabilities_async(
                target=target, capabilities=[CapabilityName.LOGPROBS], test_modalities=set(), retries=0
            )
        assert not result.supports_logprobs

    async def test_probe_skips_adapters_without_logprobs_async(self) -> None:
        target = MockPromptTarget()
        target._send_prompt_to_target_async = AsyncMock(return_value=_ok_response())  # type: ignore[method-assign]
        result = await _discover_capability_flags_async(target=target, capabilities=[CapabilityName.LOGPROBS])
        assert CapabilityName.LOGPROBS not in result
        target._send_prompt_to_target_async.assert_not_called()
