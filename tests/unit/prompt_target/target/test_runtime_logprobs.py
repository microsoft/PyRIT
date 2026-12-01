# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Wire and persistence regressions using synthetic, SDK-validated Chat Completions."""

import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from openai import BadRequestError, ContentFilterFinishReasonError, RateLimitError
from openai.types.chat import ChatCompletion

from pyrit.memory import SQLiteMemory
from pyrit.models import (
    CapabilityName,
    Message,
    RequestGenerationConfig,
    RequestGenerationInfo,
    TokenLogprobs,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import OpenAIChatTarget, OpenAICompletionTarget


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
    return OpenAIChatTarget(model_name="test-model", endpoint="https://example.test/v1", api_key="test-only")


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
    assert info.top_logprobs.resolved is None
    assert info.top_logprobs.source == "provider_default"
