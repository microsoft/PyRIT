# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Wire and persistence regressions using synthetic and recorded Chat Completions."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import httpx
import pytest
from openai import BadRequestError, ContentFilterFinishReasonError, RateLimitError
from openai._models import construct_type
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import ChoiceLogprobs

from pyrit.memory import SQLiteMemory
from pyrit.models import (
    CapabilityName,
    Message,
    RequestGenerationConfig,
    RequestGenerationInfo,
    TokenLogprobs,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import (
    CapabilityHandlingPolicy,
    OpenAIChatAudioConfig,
    OpenAIChatTarget,
    OpenAICompletionTarget,
    RoundRobinTarget,
    TargetCapabilities,
    TargetConfiguration,
    UnsupportedCapabilityBehavior,
)

# OpenAIChatTarget never infers logprob support, so these tests declare it.
LOGPROBS_CONFIGURATION = TargetConfiguration(
    capabilities=OpenAIChatTarget.get_default_configuration().capabilities.model_copy(
        update={"supports_logprobs": True}
    )
)


@pytest.fixture
def recorded_llama_completion() -> dict[str, Any]:
    """Real response captured on 2026-11-30 by test_logprobs_round_trip_integration.

    Server: llama.cpp build 12774 (171527522), CPU-only on macOS arm64.
    Model: bartowski/SmolLM2-135M-Instruct-GGUF, revision
    09816acd5d99df7be770d85ea30822623dab342c, SmolLM2-135M-Instruct-Q8_0.gguf.
    Model SHA256: 5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83.
    Request: user "Reply with the single word Hello.", max_completion_tokens=1,
    logprobs=True, top_logprobs=3; other sampling settings used server defaults.
    Only ID, model name, and timestamp were replaced; choices and usage are unchanged.
    The provider-specific token IDs intentionally remain to catch strict-parser regressions.
    """
    return {
        "id": "recorded-completion",
        "object": "chat.completion",
        "created": 0,
        "model": "recorded-model",
        "choices": [
            {
                "finish_reason": "length",
                "index": 0,
                "logprobs": {
                    "content": [
                        {
                            "token": "Hello",
                            "bytes": [72, 101, 108, 108, 111],
                            "logprob": -0.5236105918884277,
                            "top_logprobs": [
                                {
                                    "token": "Hello",
                                    "bytes": [72, 101, 108, 108, 111],
                                    "logprob": -0.5236105918884277,
                                    "id": 19556,
                                },
                                {"token": '"', "bytes": [34], "logprob": -2.8610873222351074, "id": 18},
                                {"token": "I", "bytes": [73], "logprob": -3.3450446128845215, "id": 57},
                            ],
                            "id": 19556,
                        }
                    ],
                    "refusal": None,
                },
                "message": {
                    "content": "Hello",
                    "refusal": None,
                    "role": "assistant",
                    "annotations": None,
                    "audio": None,
                    "function_call": None,
                    "tool_calls": None,
                },
            }
        ],
        "usage": {
            "completion_tokens": 1,
            "prompt_tokens": 38,
            "total_tokens": 39,
            "completion_tokens_details": None,
            "prompt_tokens_details": {
                "audio_tokens": None,
                "cache_write_tokens": None,
                "cached_tokens": 32,
                "image_tokens": None,
                "text_tokens": None,
            },
        },
    }


async def test_recorded_llama_response_round_trip(
    patch_central_database: None, sqlite_instance: SQLiteMemory, recorded_llama_completion: dict[str, Any]
) -> None:
    requests: list[dict[str, Any]] = []

    def replay(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=recorded_llama_completion)

    async with httpx.AsyncClient(transport=httpx.MockTransport(replay)) as client:
        target = OpenAIChatTarget(
            model_name="recorded-model",
            endpoint="https://example.test/v1",
            api_key="test-only",
            max_completion_tokens=1,
            httpx_client_kwargs={"http_client": client},
            custom_configuration=LOGPROBS_CONFIGURATION,
        )
        message = Message.from_prompt(prompt="Reply with the single word Hello.", role="user")
        message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=3).to_metadata())
        try:
            response = await PromptNormalizer().send_prompt_async(message=message, target=target)
            assert len(requests) == 1
            assert requests[0]["logprobs"] is True
            assert requests[0]["top_logprobs"] == 3
            assert requests[0]["max_completion_tokens"] == 1
            piece = response.get_piece()
            assert piece.converted_value == "Hello"
            probabilities = TokenLogprobs.from_metadata(metadata=piece.prompt_metadata)
            assert probabilities is not None and probabilities.content
            expected = recorded_llama_completion["choices"][0]["logprobs"]["content"][0]
            emitted = probabilities.content[0]
            assert emitted.token == expected["token"]
            assert emitted.logprob == expected["logprob"]
            assert emitted.bytes == expected["bytes"]
            assert [item.model_dump() for item in emitted.top_logprobs] == [
                {key: value for key, value in item.items() if key != "id"} for item in expected["top_logprobs"]
            ]
            assert "id" not in emitted.model_dump()
            assert probabilities.refusal is None
            saved = await sqlite_instance.get_message_pieces_async(prompt_ids=[str(piece.id)])
            assert TokenLogprobs.from_metadata(metadata=saved[0].prompt_metadata) == probabilities
        finally:
            await target.cleanup_target_async()


def completion(*, logprob: float = -0.2, missing: bool = False) -> ChatCompletion:
    return ChatCompletion.model_validate(
        {
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Sure"},
                    "logprobs": None
                    if missing
                    else {
                        "content": [
                            {
                                "token": "Sure",
                                "bytes": [83, 117, 114, 101],
                                "logprob": logprob,
                                "top_logprobs": [{"token": "No", "logprob": -2.0, "bytes": [78, 111]}],
                            }
                        ],
                        "refusal": None,
                    },
                }
            ],
        }
    )


@pytest.fixture
def target(patch_central_database: None) -> OpenAIChatTarget:
    return OpenAIChatTarget(
        model_name="test-model",
        endpoint="https://example.test/v1",
        api_key="test-only",
        custom_configuration=LOGPROBS_CONFIGURATION,
    )


def test_logprob_options_have_no_local_bounds(target: OpenAIChatTarget) -> None:
    assert target.generation_ranges == {"temperature": (0, 2)}
    assert target.generation_range(capability=CapabilityName.LOGPROBS) is None


async def test_option_bounds_preserve_existing_temperature_overrides(patch_central_database: None) -> None:
    class BoundedChatTarget(OpenAIChatTarget):
        def generation_range(self, *, capability: CapabilityName) -> tuple[float, float] | None:
            if capability == CapabilityName.TEMPERATURE:
                return (0, 0.5)
            return super().generation_range(capability=capability)

    target = BoundedChatTarget(model_name="test-model", endpoint="https://example.test/v1", api_key="test-only")
    try:
        assert target.generation_ranges == {"temperature": (0, 0.5)}
        message = Message.from_prompt(prompt="Hello", role="user")
        message.get_piece().prompt_metadata.update(RequestGenerationConfig(temperature=1).to_metadata())
        with pytest.raises(ValueError, match="temperature must be between 0 and 0.5"):
            target.validate_request_generation_config(message)
    finally:
        await target.cleanup_target_async()


@pytest.mark.parametrize("name", ["logprobs", "top_logprobs"])
def test_logprob_generation_ranges_rejected_before_client_creation(patch_central_database: None, name: str) -> None:
    with patch.object(OpenAIChatTarget, "_initialize_openai_client") as initialize:
        with pytest.raises(ValueError, match=f"{name} has no generation range"):
            OpenAIChatTarget(
                model_name="test-model",
                endpoint="https://example.test/v1",
                api_key="test-only",
                generation_ranges={name: (0, 1)},
            )
        initialize.assert_not_called()


async def test_round_robin_accepts_logprob_options_without_ranges(patch_central_database: None) -> None:
    children = [
        OpenAIChatTarget(
            model_name="test-model",
            endpoint="https://example.test/v1",
            api_key="test-only",
            custom_configuration=LOGPROBS_CONFIGURATION,
        )
        for _ in range(2)
    ]
    try:
        target = RoundRobinTarget(targets=children)
        assert target.capabilities.supports_logprobs
        assert target.generation_ranges == {"temperature": (0, 2)}
        message = Message.from_prompt(prompt="Hello", role="user")
        message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=5).to_metadata())
        assert target.validate_request_generation_config(message).top_logprobs == 5
    finally:
        for child in children:
            await child.cleanup_target_async()


@pytest.mark.parametrize("failure", ["processing", "blocked"])
async def test_history_squashed_failure_never_persists_stale_logprobs(
    patch_central_database: None, sqlite_instance: SQLiteMemory, failure: str
) -> None:
    target = OpenAIChatTarget(
        model_name="test-model",
        endpoint="https://example.test/v1",
        api_key="test-only",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=False,
                supports_system_prompt=True,
                supports_multi_message_pieces=True,
                input_modalities=frozenset({frozenset({"text"})}),
            ),
            policy=CapabilityHandlingPolicy(behaviors={CapabilityName.MULTI_TURN: UnsupportedCapabilityBehavior.ADAPT}),
        ),
    )
    try:
        conversation_id = str(uuid4())
        history = Message.from_prompt(prompt="Earlier question", role="user")
        history.get_piece().conversation_id = conversation_id
        probabilities = TokenLogprobs.model_validate({"content": [{"token": "STALE", "logprob": -0.1}]})
        history.get_piece().prompt_metadata.update(probabilities.to_metadata())
        await sqlite_instance.add_message_to_memory_async(request=history)
        message = Message.from_prompt(prompt="Follow-up", role="user")
        message.get_piece().prompt_metadata.update({**probabilities.to_metadata(), "user_note": "preserve"})
        error = (
            RuntimeError("simulated provider failure") if failure == "processing" else ContentFilterFinishReasonError()
        )
        with patch.object(target._client.chat.completions, "create", new_callable=AsyncMock, side_effect=error) as send:
            if failure == "processing":
                with pytest.raises(Exception, match="Error sending prompt"):
                    await PromptNormalizer().send_prompt_async(
                        message=message, target=target, conversation_id=conversation_id
                    )
            else:
                await PromptNormalizer().send_prompt_async(
                    message=message, target=target, conversation_id=conversation_id
                )
            send.assert_called_once()
            assert len(send.call_args.kwargs["messages"]) == 1
        saved = await sqlite_instance.get_conversation_messages_async(conversation_id=conversation_id)
        assert len(saved) == 3
        assert TokenLogprobs.from_metadata(metadata=saved[0].get_piece().prompt_metadata) == probabilities
        for turn in saved[1:]:
            assert TokenLogprobs.from_metadata(metadata=turn.get_piece().prompt_metadata) is None
            assert turn.get_piece().prompt_metadata["user_note"] == "preserve"
        assert saved[-1].get_piece().response_error == failure
    finally:
        await target.cleanup_target_async()


@pytest.mark.parametrize(
    "options",
    [
        {"logprobs": True},
        {"logprobs": False},
        {"logprobs": True, "top_logprobs": 0},
        {"logprobs": True, "top_logprobs": 100},
    ],
)
async def test_runtime_options_and_response_persist(
    target: OpenAIChatTarget, sqlite_instance: SQLiteMemory, options: dict
) -> None:
    message = Message.from_prompt(prompt="Say hello", role="user")
    config = RequestGenerationConfig(**options)
    message.get_piece().prompt_metadata.update(config.to_metadata())
    with patch.object(
        target._client.chat.completions, "create", new_callable=AsyncMock, return_value=completion()
    ) as send:
        response = await PromptNormalizer().send_prompt_async(message=message, target=target)
    assert response is not None
    assert {key: send.call_args.kwargs[key] for key in options} == options
    info = RequestGenerationInfo.from_metadata(metadata=response.get_piece().prompt_metadata)
    for name, value in options.items():
        assert getattr(info, name).resolved == value
        assert getattr(info, name).source == "request"
    saved = await sqlite_instance.get_message_pieces_async(prompt_ids=[str(response.get_piece().id)])
    probabilities = TokenLogprobs.from_metadata(metadata=saved[0].prompt_metadata)
    assert probabilities.content[0].logprob == -0.2
    assert probabilities.content[0].bytes == [83, 117, 114, 101]
    assert probabilities.content[0].top_logprobs[0].token == "No"
    assert TokenLogprobs.from_metadata(metadata=json.loads(json.dumps(probabilities.to_metadata()))) == probabilities


async def test_concurrent_overrides_do_not_mutate_defaults(target: OpenAIChatTarget) -> None:
    messages = [Message.from_prompt(prompt=f"request {index}", role="user") for index in range(3)]
    messages[0].get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=2).to_metadata())
    messages[1].get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=False).to_metadata())
    with patch.object(
        target._client.chat.completions, "create", new_callable=AsyncMock, return_value=completion()
    ) as send:
        await asyncio.gather(*(target.send_prompt_async(message=message) for message in messages))
    calls = {call.kwargs["messages"][-1]["content"]: call.kwargs for call in send.call_args_list}
    assert calls["request 0"]["top_logprobs"] == 2
    assert calls["request 1"]["logprobs"] is False
    assert "top_logprobs" not in calls["request 1"]
    assert "logprobs" not in calls["request 2"]


async def test_nested_passthrough_cannot_override_runtime_options(target: OpenAIChatTarget) -> None:
    target._extra_body_parameters = {"extra_body": {"logprobs": False, "top_logprobs": 20}}
    message = Message.from_prompt(prompt="hello", role="user")
    message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=3).to_metadata())
    with patch.object(
        target._client.chat.completions, "create", new_callable=AsyncMock, return_value=completion()
    ) as send:
        await target.send_prompt_async(message=message)
    assert send.call_args.kwargs["extra_body"] == {"logprobs": True, "top_logprobs": 3}
    assert target._extra_body_parameters["extra_body"] == {"logprobs": False, "top_logprobs": 20}


async def test_missing_logprobs_do_not_reuse_caller_metadata(target: OpenAIChatTarget) -> None:
    message = Message.from_prompt(prompt="hello", role="user")
    message.get_piece().prompt_metadata[TokenLogprobs.METADATA_KEY] = {"content": []}
    with patch.object(
        target._client.chat.completions, "create", new_callable=AsyncMock, return_value=completion(missing=True)
    ):
        response = await target.send_prompt_async(message=message)
    assert TokenLogprobs.from_metadata(metadata=response[0].get_piece().prompt_metadata) is None


@pytest.mark.parametrize("adapter_disabled", [False, True])
async def test_unsupported_logprobs_rejected_before_provider_io(
    target: OpenAIChatTarget, adapter_disabled: bool
) -> None:
    if adapter_disabled:
        target = OpenAICompletionTarget(model_name="test", endpoint="https://example.test/v1", api_key="test-only")
    else:
        target.apply_capabilities(capabilities=target.capabilities.model_copy(update={"supports_logprobs": False}))
    message = Message.from_prompt(prompt="hello", role="user")
    message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True).to_metadata())
    with pytest.raises(ValueError, match="logprobs"):
        await target.send_prompt_async(message=message)


def logprob_request() -> Message:
    message = Message.from_prompt(prompt="hello", role="user")
    message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=2).to_metadata())
    return message


@pytest.mark.parametrize("model", ["private-deployment", "gpt-4o", "gpt-5.1", "o3"])
async def test_logprobs_are_not_inferred_from_model_name(patch_central_database: None, model: str) -> None:
    target = OpenAIChatTarget(model_name="test-model", endpoint="https://example.test/v1", api_key="test-only")
    try:
        target.set_model_name(model_name=model)
        assert not target.capabilities.supports_logprobs
        with patch.object(target._client.chat.completions, "create", new_callable=AsyncMock) as send:
            with pytest.raises(ValueError, match="logprobs"):
                await target.send_prompt_async(message=logprob_request())
            send.assert_not_called()
    finally:
        await target.cleanup_target_async()


async def test_declared_logprob_support_survives_model_changes(target: OpenAIChatTarget) -> None:
    for model in ["o3", "gpt-5", "gpt-4o", "private-deployment"]:
        target.set_model_name(model_name=model)
        assert target.capabilities.supports_logprobs
    target._extra_body_parameters = {"reasoning_effort": "low"}
    target.set_model_name(model_name="o3")
    assert not target.capabilities.supports_logprobs
    with patch.object(target._client.chat.completions, "create", new_callable=AsyncMock) as send:
        with pytest.raises(ValueError, match="logprobs"):
            await target.send_prompt_async(message=logprob_request())
        send.assert_not_called()


@pytest.mark.parametrize(
    ("options", "supported"),
    [
        ({"model_name": "gpt-4o"}, False),
        ({"model_name": "deployment", "underlying_model": "gpt-4o"}, True),
        (
            {
                "model_name": "deployment",
                "underlying_model": "gpt-4o",
                "extra_body_parameters": {"reasoning_effort": "low"},
            },
            False,
        ),
        (
            {
                "model_name": "gpt-5.1",
                "extra_body_parameters": {"reasoning_effort": "none"},
                "custom_configuration": LOGPROBS_CONFIGURATION,
            },
            True,
        ),
        (
            {
                "model_name": "gpt-5.1",
                "extra_body_parameters": {"reasoning_effort": "medium"},
                "custom_configuration": LOGPROBS_CONFIGURATION,
            },
            False,
        ),
        (
            {
                "model_name": "deployment",
                "underlying_model": "gpt-4o",
                "custom_configuration": TargetConfiguration(capabilities=TargetCapabilities(supports_logprobs=False)),
            },
            False,
        ),
        (
            {
                "model_name": "o3",
                "custom_configuration": TargetConfiguration(capabilities=TargetCapabilities(supports_logprobs=True)),
            },
            True,
        ),
    ],
)
async def test_reasoning_effort_and_declarations_resolve_logprob_support(
    patch_central_database: None, options: dict[str, Any], supported: bool
) -> None:
    target = OpenAIChatTarget(endpoint="https://example.test/v1", api_key="test-only", **options)
    try:
        assert target.capabilities.supports_logprobs is supported
    finally:
        await target.cleanup_target_async()


@pytest.mark.parametrize(
    "options",
    [
        {"extra_body_parameters": {"stream": True}},
        {"extra_body_parameters": {"extra_body": {"stream": True}}},
        {"extra_body_parameters": {"modalities": ["text", "audio"]}},
        {"extra_body_parameters": {"extra_body": {"modalities": ["text", "audio"]}}},
        {"audio_response_config": OpenAIChatAudioConfig(voice="alloy")},
    ],
)
async def test_audio_and_streaming_modes_reject_logprobs_before_provider_io(
    patch_central_database: None, options: dict[str, Any]
) -> None:
    target = OpenAIChatTarget(
        model_name="test-model",
        endpoint="https://example.test/v1",
        api_key="test-only",
        custom_configuration=LOGPROBS_CONFIGURATION,
        **options,
    )
    try:
        assert not target.capabilities.supports_logprobs
        with patch.object(target._client.chat.completions, "create", new_callable=AsyncMock) as send:
            with pytest.raises(ValueError, match="logprobs"):
                await target.send_prompt_async(message=logprob_request())
            send.assert_not_called()
    finally:
        await target.cleanup_target_async()


@pytest.mark.parametrize(
    "options",
    [
        {"logprobs": "true"},
        {"logprobs": 1},
        {"logprobs": True, "top_logprobs": -1},
        {"logprobs": True, "top_logprobs": True},
        {"top_logprobs": 3},
        {"logprobs": False, "top_logprobs": 0},
    ],
)
def test_invalid_logprob_options(options: dict) -> None:
    with pytest.raises(ValueError):
        RequestGenerationConfig(**options)


def test_logprob_capability_mapping() -> None:
    assert RequestGenerationConfig(logprobs=True, top_logprobs=5).required_capabilities == {CapabilityName.LOGPROBS}


async def test_retry_preserves_request_options(target: OpenAIChatTarget) -> None:
    message = Message.from_prompt(prompt="hello", role="user")
    message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=2).to_metadata())
    error = RateLimitError(
        "retry",
        response=httpx.Response(429, request=httpx.Request("POST", "https://example.test/v1")),
        body=None,
    )
    with patch.object(
        target._client.chat.completions, "create", new_callable=AsyncMock, side_effect=[error, completion()]
    ) as send:
        await target.send_prompt_async(message=message)
    assert send.call_count == 2
    assert all(call.kwargs["logprobs"] is True and call.kwargs["top_logprobs"] == 2 for call in send.call_args_list)


async def test_disabling_logprobs_removes_default_alternatives(target: OpenAIChatTarget) -> None:
    target._extra_body_parameters = {"logprobs": True, "top_logprobs": 5, "extra_body": {"top_logprobs": 10}}
    message = Message.from_prompt(prompt="hello", role="user")
    message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=False).to_metadata())
    with patch.object(
        target._client.chat.completions, "create", new_callable=AsyncMock, return_value=completion(missing=True)
    ) as send:
        await target.send_prompt_async(message=message)
    assert send.call_args.kwargs["logprobs"] is False
    assert "top_logprobs" not in send.call_args.kwargs
    assert "top_logprobs" not in send.call_args.kwargs["extra_body"]


@pytest.mark.parametrize("value", [1.0, float("inf"), float("nan")])
def test_response_probabilities_reject_invalid_numbers(value: float) -> None:
    with pytest.raises(ValueError):
        TokenLogprobs.model_validate({"content": [{"token": "x", "logprob": value}]})


@pytest.mark.parametrize("filter_path", ["response", "sdk", "bad_request"])
async def test_blocked_responses_never_persist_caller_logprobs(
    target: OpenAIChatTarget, sqlite_instance: SQLiteMemory, filter_path: str
) -> None:
    message = Message.from_prompt(prompt="hello", role="user")
    message.get_piece().prompt_metadata.update(
        TokenLogprobs.model_validate({"content": [{"token": "STALE", "logprob": -0.1}]}).to_metadata()
    )
    filtered = completion(missing=True)
    filtered.choices[0].finish_reason = "content_filter"
    filtered.choices[0].message.content = None
    error = None
    if filter_path == "sdk":
        error = ContentFilterFinishReasonError()
    elif filter_path == "bad_request":
        error = BadRequestError(
            "content_filter",
            response=httpx.Response(400, request=httpx.Request("POST", "https://example.test/v1")),
            body={"error": {"code": "content_filter", "message": "blocked"}},
        )
    with patch.object(
        target._client.chat.completions, "create", new_callable=AsyncMock, return_value=filtered, side_effect=error
    ):
        response = await PromptNormalizer().send_prompt_async(message=message, target=target)
    assert response.get_piece().response_error == "blocked"
    saved = await sqlite_instance.get_message_pieces_async(prompt_ids=[str(response.get_piece().id)])
    assert TokenLogprobs.from_metadata(metadata=saved[0].prompt_metadata) is None


@pytest.mark.parametrize("requested", [None, True, False])
async def test_retry_retains_omitted_options_when_defaults_change(
    target: OpenAIChatTarget, requested: bool | None
) -> None:
    message = Message.from_prompt(prompt="hello", role="user")
    message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=requested).to_metadata())
    attempts = 0

    async def respond_async(**kwargs: object) -> ChatCompletion:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            target._extra_body_parameters = {
                "logprobs": True,
                "top_logprobs": 9,
                "extra_body": {"logprobs": True, "top_logprobs": 8},
            }
            raise RateLimitError(
                "retry",
                response=httpx.Response(429, request=httpx.Request("POST", "https://example.test/v1")),
                body=None,
            )
        return completion()

    with (
        patch.object(
            target._client.chat.completions, "create", new_callable=AsyncMock, side_effect=respond_async
        ) as send,
        patch.object(target._send_completion_async.retry, "sleep", new_callable=AsyncMock),
    ):
        await target.send_prompt_async(message=message)
    assert send.call_count == 2
    for call in send.call_args_list:
        body = call.kwargs
        nested = body.get("extra_body", {})
        assert "top_logprobs" not in body and "top_logprobs" not in nested
        assert body.get("logprobs") is requested
        assert nested.get("logprobs", requested) is requested
    info = RequestGenerationInfo.from_metadata(metadata=message.get_piece().prompt_metadata)
    assert info.top_logprobs is None
    assert (info.logprobs is None) is (requested is None)


@pytest.mark.parametrize("position", [{}, {"top_logprobs": None}])
async def test_omitted_or_null_alternatives_read_as_empty(target: OpenAIChatTarget, position: dict[str, Any]) -> None:
    # Ollama omits top_logprobs when a position has no alternatives.
    response = completion()
    content = {"token": "Sure", "logprob": -0.2, **position}
    response.choices[0].logprobs = construct_type(type_=ChoiceLogprobs, value={"content": [content]})
    target._extra_body_parameters = {"logprobs": True}
    with patch.object(target._client.chat.completions, "create", new_callable=AsyncMock, return_value=response):
        [reply] = await target.send_prompt_async(message=Message.from_prompt(prompt="hello", role="user"))
    probabilities = TokenLogprobs.from_metadata(metadata=reply.get_piece().prompt_metadata)
    assert probabilities.content[0].token == "Sure"
    assert probabilities.content[0].top_logprobs == []


@pytest.mark.parametrize("finish_reason", ["length", "content_filter"])
async def test_truncated_empty_and_filtered_responses_keep_logprobs(
    target: OpenAIChatTarget, sqlite_instance: SQLiteMemory, finish_reason: str
) -> None:
    response = completion()
    response.choices[0].finish_reason = finish_reason
    response.choices[0].message.content = ""
    message = Message.from_prompt(prompt="hello", role="user")
    message.get_piece().prompt_metadata.update(RequestGenerationConfig(logprobs=True, top_logprobs=1).to_metadata())
    with patch.object(target._client.chat.completions, "create", new_callable=AsyncMock, return_value=response):
        reply = await PromptNormalizer().send_prompt_async(message=message, target=target)
    assert reply.get_piece().response_error == ("empty" if finish_reason == "length" else "blocked")
    saved = await sqlite_instance.get_message_pieces_async(prompt_ids=[str(reply.get_piece().id)])
    probabilities = TokenLogprobs.from_metadata(metadata=saved[0].prompt_metadata)
    assert probabilities.content[0].top_logprobs[0].token == "No"


@pytest.mark.parametrize(
    ("defaults", "logprobs_source"),
    [({}, None), ({"logprobs": True}, "target_default"), ({"extra_body": {"logprobs": None}}, "provider_default")],
)
async def test_logprob_evidence_is_recorded_only_when_an_option_is_set(
    target: OpenAIChatTarget, defaults: dict[str, Any], logprobs_source: str | None
) -> None:
    target._extra_body_parameters = defaults
    message = Message.from_prompt(prompt="hello", role="user")
    with patch.object(
        target._client.chat.completions, "create", new_callable=AsyncMock, return_value=completion()
    ) as send:
        await target.send_prompt_async(message=message)
    info = RequestGenerationInfo.from_metadata(metadata=message.get_piece().prompt_metadata)
    assert info.top_logprobs is None
    assert (info.logprobs and info.logprobs.source) == logprobs_source
    # An explicit passthrough null is kept, as for temperature.
    assert send.call_args.kwargs.get("extra_body", {}) == defaults.get("extra_body", {})
