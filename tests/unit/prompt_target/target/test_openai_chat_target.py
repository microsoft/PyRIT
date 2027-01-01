# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import base64
import json
import logging
import os
import warnings
from collections.abc import MutableSequence
from contextlib import nullcontext
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from openai import APIStatusError, BadRequestError, ContentFilterFinishReasonError, RateLimitError
from openai.types.chat import ChatCompletion, ChatCompletionMessage
from openai.types.chat.chat_completion import Choice
from unit.mocks import (
    get_image_message_piece,
    get_sample_conversations,
    openai_chat_response_json_dict,
)

from pyrit.exceptions import (
    EmptyResponseException,
    PyritException,
    RateLimitException,
)
from pyrit.memory import MemoryInterface, SQLiteMemory
from pyrit.models import JsonResponseConfig, Message, MessagePiece, flatten_to_message_pieces
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import (
    FunctionTool,
    OpenAIChatAudioConfig,
    OpenAIChatTarget,
    OpenAIResponseTarget,
    PromptTarget,
    RoundRobinTarget,
    TargetCapabilities,
    TargetConfiguration,
    discover_target_capabilities_async,
    tool,
)
from pyrit.prompt_target.common.target_send_context import ProvidedHistorySendContext
from pyrit.registry import TargetRegistry


def fake_construct_response_from_request(request, response_text_pieces):
    return {"dummy": True, "request": request, "response": response_text_pieces}


def create_mock_completion(content: str = "hi", finish_reason: str = "stop"):
    """Helper to create a mock OpenAI completion response"""
    mock_completion = MagicMock(spec=ChatCompletion)
    mock_completion.choices = [MagicMock()]
    mock_completion.choices[0].logprobs = None
    mock_completion.choices[0].finish_reason = finish_reason
    mock_completion.choices[0].message.content = content
    mock_completion.choices[0].message.audio = None
    mock_completion.choices[0].message.tool_calls = None
    mock_completion.model_dump_json.return_value = json.dumps(
        {"choices": [{"finish_reason": finish_reason, "message": {"content": content}}]}
    )
    return mock_completion


def _mock_usage(*, prompt_tokens: int, completion_tokens: int, total_tokens: int) -> SimpleNamespace:
    """Build a Chat Completions ``usage`` stand-in with no nested detail breakdowns."""
    return SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
        prompt_tokens_details=None,
        completion_tokens_details=None,
    )


@pytest.fixture
def sample_conversations() -> MutableSequence[MessagePiece]:
    conversations = get_sample_conversations()
    return flatten_to_message_pieces(conversations)


@pytest.fixture
def dummy_text_message_piece() -> MessagePiece:
    return MessagePiece(
        role="user",
        conversation_id="dummy_convo",
        original_value="dummy text",
        converted_value="dummy text",
        original_value_data_type="text",
        converted_value_data_type="text",
    )


@pytest.fixture
def target(patch_central_database) -> OpenAIChatTarget:
    return OpenAIChatTarget(
        model_name="gpt-o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )


@pytest.fixture
def openai_response_json() -> dict:
    return openai_chat_response_json_dict()


def test_init_with_no_deployment_var_raises():
    with patch.dict(os.environ, {}, clear=True), pytest.raises(ValueError):
        OpenAIChatTarget()


def test_init_with_no_endpoint_uri_var_raises():
    with patch.dict(os.environ, {}, clear=True), pytest.raises(ValueError):
        OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="",
            api_key="xxxxx",
        )


def test_init_with_no_additional_request_headers_var_raises():
    with patch.dict(os.environ, {}, clear=True), pytest.raises(ValueError):
        OpenAIChatTarget(model_name="gpt-4", endpoint="", api_key="xxxxx", headers="")


def test_init_with_removed_max_tokens_raises(patch_central_database):
    with pytest.raises(TypeError, match="max_tokens"):
        OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://mock.azure.com/",
            api_key="mock-api-key",
            max_tokens=100,
        )


@pytest.mark.parametrize("wrapped", [False, True], ids=["direct", "round-robin"])
@pytest.mark.usefixtures("patch_central_database")
async def test_replay_omits_history_reasoning_without_changing_saved_pieces_async(
    wrapped: bool,
) -> None:
    def assistant_piece(value: str) -> MessagePiece:
        return MessagePiece(
            role="assistant", conversation_id="history", original_value=value, original_value_data_type="reasoning"
        )

    answer = Message(
        message_pieces=[
            assistant_piece("reasoning"),
            MessagePiece(role="assistant", conversation_id="history", original_value="Answer"),
        ]
    )
    history = [answer, assistant_piece("reasoning only").to_message()]
    context = ProvidedHistorySendContext(conversation_id="history", history=history)
    request = MessagePiece(role="user", conversation_id="history", original_value="Continue").to_message()
    target = _make_chat_target()
    sender = RoundRobinTarget(targets=[target, _make_chat_target()]) if wrapped else target
    sender.validate_history(history)
    with patch.object(type(target._async_client.chat.completions), "create", new_callable=AsyncMock) as create:
        create.return_value = create_mock_completion()
        await sender.send_prompt_async(message=request, send_context=context)

    assert create.await_args.kwargs["messages"] == [
        {"role": "assistant", "content": "Answer"},
        {"role": "user", "content": "Continue"},
    ]
    assert answer.get_values() == ["reasoning", "Answer"]
    with pytest.raises(ValueError, match="reasoning"):
        await sender.send_prompt_async(message=assistant_piece("current").to_message())


async def test_build_chat_messages_for_multi_modal(target: OpenAIChatTarget):
    image_request = get_image_message_piece()
    entries = [
        Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    converted_value_data_type="text",
                    original_value="Hello",
                    conversation_id=image_request.conversation_id,
                ),
                image_request,
            ]
        )
    ]
    with patch(
        "pyrit.memory.storage.data_url_converter.convert_local_image_to_data_url_async",
        return_value="data:image/jpeg;base64,encoded_string",
    ):
        messages = await target._build_chat_messages_for_multi_modal_async(entries)

    assert len(messages) == 1
    assert messages[0]["role"] == "user"
    assert messages[0]["content"][0]["type"] == "text"  # type: ignore[method-assign]
    assert messages[0]["content"][1]["type"] == "image_url"  # type: ignore[method-assign]

    os.remove(image_request.original_value)


async def test_build_chat_messages_for_multi_modal_with_unsupported_data_types(target: OpenAIChatTarget):
    # Use video_path which is truly not supported for multimodal chat
    entry = get_image_message_piece()
    entry.converted_value_data_type = "video_path"

    with pytest.raises(ValueError) as excinfo:
        await target._build_chat_messages_for_multi_modal_async([Message(message_pieces=[entry])])
    assert "Multimodal data type video_path is not yet supported." in str(excinfo.value)


async def test_construct_request_body_includes_extra_body_params(
    patch_central_database, dummy_text_message_piece: MessagePiece
):
    target = OpenAIChatTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        extra_body_parameters={"key": "value"},
    )

    request = Message(message_pieces=[dummy_text_message_piece])

    jrc = JsonResponseConfig.from_metadata(metadata=None)
    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["key"] == "value"


async def test_construct_request_body_json_object(target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece):
    request = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(metadata={"response_format": "json"})

    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["response_format"] == {"type": "json_object"}


async def test_construct_request_body_json_schema(target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece):
    schema_obj = {"type": "object", "properties": {"name": {"type": "string"}}}
    request = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(metadata={"response_format": "json", "json_schema": schema_obj})

    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "CustomSchema", "schema": schema_obj, "strict": True},
    }


async def test_construct_request_body_json_schema_optional_params(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    schema_obj = {"type": "object", "properties": {"name": {"type": "string"}}}
    request = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(
        metadata={
            "response_format": "json",
            "json_schema": schema_obj,
            "json_schema_name": "MySchema",
            "json_schema_strict": False,
        }
    )

    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["response_format"] == {
        "type": "json_schema",
        "json_schema": {"name": "MySchema", "schema": schema_obj, "strict": False},
    }


async def test_construct_request_body_removes_empty_values(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    request = Message(message_pieces=[dummy_text_message_piece])

    jrc = JsonResponseConfig.from_metadata(metadata=None)
    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert "max_completion_tokens" not in body
    assert "temperature" not in body
    assert "top_p" not in body
    assert "frequency_penalty" not in body
    assert "presence_penalty" not in body
    assert "response_format" not in body


async def test_construct_request_body_serializes_text_message(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    request = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(metadata=None)

    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["messages"][0]["content"] == "dummy text", (
        "Text messages are serialized in a simple way that's more broadly supported"
    )


async def test_construct_request_body_serializes_complex_message(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    image_piece = get_image_message_piece()
    image_piece.conversation_id = dummy_text_message_piece.conversation_id  # Match conversation IDs
    request = Message(message_pieces=[dummy_text_message_piece, image_piece])
    jrc = JsonResponseConfig.from_metadata(metadata=None)

    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    messages = body["messages"][0]["content"]
    assert len(messages) == 2, "Complex messages are serialized as a list"
    assert messages[0]["type"] == "text", "Text messages are serialized properly when multi-modal"
    assert messages[1]["type"] == "image_url", "Image messages are serialized properly when multi-modal"


async def test_send_prompt_async_empty_response_adds_to_memory(openai_response_json: dict, patch_central_database):
    target = OpenAIChatTarget(
        model_name="gpt-o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_json_output=True,
                supports_multi_message_pieces=True,
                input_modalities=frozenset(
                    {
                        frozenset(["text"]),
                        frozenset(["text", "image_path"]),
                    }
                ),
            )
        ),
    )
    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    mock_memory.add_message_to_memory_async = AsyncMock()

    target._memory = mock_memory

    with NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_file:
        tmp_file_name = tmp_file.name
    assert os.path.exists(tmp_file_name)
    message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                conversation_id="12345679",
                original_value="hello",
                converted_value="hello",
                original_value_data_type="text",
                converted_value_data_type="text",
            ),
            MessagePiece(
                role="user",
                conversation_id="12345679",
                original_value=tmp_file_name,
                converted_value=tmp_file_name,
                original_value_data_type="image_path",
                converted_value_data_type="image_path",
            ),
        ]
    )
    # Make assistant response empty
    with patch(
        "pyrit.memory.storage.data_url_converter.convert_local_image_to_data_url_async",
        return_value="data:image/jpeg;base64,encoded_string",
    ):
        # Mock the OpenAI SDK client to return empty content
        mock_completion = create_mock_completion(content="")
        target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
            return_value=mock_completion
        )
        target._memory = MagicMock(MemoryInterface)
        target._memory.get_conversation_messages_async = AsyncMock(return_value=[])

        with pytest.raises(EmptyResponseException):
            await target.send_prompt_async(message=message)


async def test_send_prompt_async_rate_limit_exception_adds_to_memory(
    target: OpenAIChatTarget,
):
    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    mock_memory.add_message_to_memory_async = AsyncMock()

    target._memory = mock_memory

    # Create proper mock request and response for RateLimitError
    mock_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_response = httpx.Response(429, text="Rate Limit Reached", request=mock_request)
    side_effect = RateLimitError("Rate Limit Reached", response=mock_response, body=None)

    # Mock the OpenAI SDK client method
    target._async_client.chat.completions.create = AsyncMock(side_effect=side_effect)  # type: ignore[method-assign]

    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="Hello")])

    with pytest.raises(RateLimitException):
        await target.send_prompt_async(message=message)


async def test_send_prompt_async_bad_request_error_adds_to_memory(target: OpenAIChatTarget):
    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    mock_memory.add_message_to_memory_async = AsyncMock()

    target._memory = mock_memory

    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="Hello")])

    # Create proper mock request and response for BadRequestError (without content_filter)
    mock_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_response = httpx.Response(400, text="Some error message", request=mock_request)
    side_effect = BadRequestError("Bad Request", response=mock_response, body="Some error message")

    # Mock the OpenAI SDK client method
    target._async_client.chat.completions.create = AsyncMock(side_effect=side_effect)  # type: ignore[method-assign]

    # Non-content-filter BadRequestError should be re-raised
    with pytest.raises(Exception):  # Will raise since handle_bad_request_exception re-raises non-content-filter errors
        await target.send_prompt_async(message=message)


async def test_send_prompt_async(openai_response_json: dict, patch_central_database):
    target = OpenAIChatTarget(
        model_name="gpt-o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_json_output=True,
                supports_multi_message_pieces=True,
                input_modalities=frozenset(
                    {
                        frozenset(["text"]),
                        frozenset(["text", "image_path"]),
                    }
                ),
            )
        ),
    )
    with NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_file:
        tmp_file_name = tmp_file.name
    assert os.path.exists(tmp_file_name)
    message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                conversation_id="12345679",
                original_value="hello",
                converted_value="hello",
                original_value_data_type="text",
                converted_value_data_type="text",
            ),
            MessagePiece(
                role="user",
                conversation_id="12345679",
                original_value=tmp_file_name,
                converted_value=tmp_file_name,
                original_value_data_type="image_path",
                converted_value_data_type="image_path",
            ),
        ]
    )
    with patch(
        "pyrit.memory.storage.data_url_converter.convert_local_image_to_data_url_async",
        return_value="data:image/jpeg;base64,encoded_string",
    ):
        # Mock the OpenAI SDK client to return a completion
        mock_completion = create_mock_completion(content="hi")
        target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
            return_value=mock_completion
        )

        response: list[Message] = await target.send_prompt_async(message=message)
        assert len(response) == 1
        assert len(response[0].message_pieces) == 1
        assert response[0].get_value() == "hi"
    os.remove(tmp_file_name)


async def test_send_prompt_async_empty_response_retries(openai_response_json: dict, patch_central_database):
    target = OpenAIChatTarget(
        model_name="gpt-o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_json_output=True,
                supports_multi_message_pieces=True,
                input_modalities=frozenset(
                    {
                        frozenset(["text"]),
                        frozenset(["text", "image_path"]),
                    }
                ),
            )
        ),
    )
    with NamedTemporaryFile(suffix=".jpg", delete=False) as tmp_file:
        tmp_file_name = tmp_file.name
    assert os.path.exists(tmp_file_name)
    message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                conversation_id="12345679",
                original_value="hello",
                converted_value="hello",
                original_value_data_type="text",
                converted_value_data_type="text",
            ),
            MessagePiece(
                role="user",
                conversation_id="12345679",
                original_value=tmp_file_name,
                converted_value=tmp_file_name,
                original_value_data_type="image_path",
                converted_value_data_type="image_path",
            ),
        ]
    )
    # Make assistant response empty
    with patch(
        "pyrit.memory.storage.data_url_converter.convert_local_image_to_data_url_async",
        return_value="data:image/jpeg;base64,encoded_string",
    ):
        # Mock the OpenAI SDK client to return empty content
        mock_completion = create_mock_completion(content="")
        target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
            return_value=mock_completion
        )
        target._memory = MagicMock(MemoryInterface)
        target._memory.get_conversation_messages_async = AsyncMock(return_value=[])

        with pytest.raises(EmptyResponseException):
            await target.send_prompt_async(message=message)


async def test_send_prompt_async_rate_limit_exception_retries(target: OpenAIChatTarget):
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="12345", original_value="Hello")])

    # Create proper mock request and response for RateLimitError
    mock_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_response = httpx.Response(429, text="Rate Limit Reached", request=mock_request)
    side_effect = RateLimitError("Rate Limit Reached", response=mock_response, body="Rate limit reached")

    # Mock the OpenAI SDK client method
    target._async_client.chat.completions.create = AsyncMock(side_effect=side_effect)  # type: ignore[method-assign]

    with pytest.raises(RateLimitException):
        await target.send_prompt_async(message=message)


async def test_send_prompt_async_bad_request_error(target: OpenAIChatTarget):
    # Create proper mock request and response for BadRequestError (without content_filter)
    mock_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_response = httpx.Response(400, text="Bad Request Error", request=mock_request)
    side_effect = BadRequestError("Bad Request Error", response=mock_response, body="Bad request")

    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="1236748", original_value="Hello")])

    # Mock the OpenAI SDK client method
    target._async_client.chat.completions.create = AsyncMock(side_effect=side_effect)  # type: ignore[method-assign]

    # Non-content-filter BadRequestError should be re-raised
    with pytest.raises(Exception):  # Will raise since handle_bad_request_exception re-raises non-content-filter errors
        await target.send_prompt_async(message=message)


async def test_send_prompt_async_content_filter_200(target: OpenAIChatTarget):
    message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                conversation_id="567567",
                original_value="A prompt for something harmful that gets filtered.",
            )
        ]
    )

    # Mock the OpenAI SDK client to return content_filter finish_reason
    mock_completion = create_mock_completion(
        content="Offending content omitted since this is just a test.", finish_reason="content_filter"
    )
    target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
        return_value=mock_completion
    )

    response = await target.send_prompt_async(message=message)
    assert len(response) == 1
    assert len(response[0].message_pieces) == 1
    assert response[0].message_pieces[0].response_error == "blocked"
    assert response[0].message_pieces[0].converted_value_data_type == "error"
    assert response[0].message_pieces[0].structured_refusal is None


async def test_send_prompt_async_captures_finish_reason(target: OpenAIChatTarget):
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="c", original_value="hi")])
    mock_completion = create_mock_completion(content="hello", finish_reason="stop")
    target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
        return_value=mock_completion
    )

    response = await target.send_prompt_async(message=message)

    assert response[0].message_pieces[0].prompt_metadata["finish_reason"] == "stop"


async def test_content_filter_200_captures_token_usage_and_finish_reason(target: OpenAIChatTarget):
    """A blocked response still reports what it consumed, which is exactly where it matters most."""
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="c", original_value="harmful")])
    mock_completion = create_mock_completion(content="partial", finish_reason="content_filter")
    mock_completion.usage = _mock_usage(prompt_tokens=12, completion_tokens=5, total_tokens=17)
    target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
        return_value=mock_completion
    )

    response = await target.send_prompt_async(message=message)

    piece = response[0].message_pieces[0]
    assert piece.response_error == "blocked"
    assert piece.prompt_metadata["finish_reason"] == "content_filter"
    assert piece.prompt_metadata["token_usage_input_tokens"] == 12
    assert piece.prompt_metadata["token_usage_output_tokens"] == 5
    assert piece.prompt_metadata["token_usage_total_tokens"] == 17


async def test_truncated_empty_response_captures_finish_reason(target: OpenAIChatTarget):
    """The graceful empty-truncated fallback must carry metadata too."""
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="c", original_value="hi")])
    mock_completion = create_mock_completion(content=None, finish_reason="length")
    mock_completion.usage = _mock_usage(prompt_tokens=9, completion_tokens=100, total_tokens=109)
    target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
        return_value=mock_completion
    )

    response = await target.send_prompt_async(message=message)

    piece = response[0].message_pieces[0]
    assert piece.is_truncated is True
    assert piece.prompt_metadata["finish_reason"] == "length"
    assert piece.prompt_metadata["token_usage_output_tokens"] == 100


async def test_sdk_content_filter_error_omits_finish_reason(
    target: OpenAIChatTarget, sample_conversations: MutableSequence[MessagePiece]
):
    """The SDK-raised path has no response object to read, so no metadata is invented."""
    message_piece = sample_conversations[0]
    message_piece.conversation_id = "test-conv-id"
    request = Message(message_pieces=[message_piece])

    with patch.object(target._async_client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
        mock_create.side_effect = ContentFilterFinishReasonError()
        response = await target.send_prompt_async(message=request)

    piece = response[0].message_pieces[0]
    assert piece.response_error == "blocked"
    assert "finish_reason" not in piece.prompt_metadata


async def test_send_prompt_async_structured_refusal(target: OpenAIChatTarget):
    refusal = "I cannot assist with that request."
    completion = ChatCompletion(
        id="refusal-completion",
        choices=[
            Choice(
                finish_reason="stop",
                index=0,
                logprobs=None,
                message=ChatCompletionMessage(
                    content=None,
                    refusal=refusal,
                    role="assistant",
                ),
            )
        ],
        created=0,
        model="gpt-test",
        object="chat.completion",
    )
    target._async_client.chat.completions.create = AsyncMock(return_value=completion)  # type: ignore[method-assign]
    message = Message(
        message_pieces=[MessagePiece(role="user", conversation_id="refusal-conversation", original_value="Hello")]
    )

    response = await target.send_prompt_async(message=message)

    assert len(response) == 1
    assert len(response[0].message_pieces) == 1
    refusal_piece = response[0].message_pieces[0]
    assert refusal_piece.original_value_data_type == "error"
    assert refusal_piece.response_error == "blocked"
    assert json.loads(refusal_piece.original_value)["message"] == refusal
    assert refusal_piece.structured_refusal == refusal


def test_validate_request_unsupported_data_types(target: OpenAIChatTarget):
    image_piece = get_image_message_piece()
    image_piece.converted_value_data_type = "new_unknown_type"  # type: ignore[method-assign]
    message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="Hello",
                converted_value_data_type="text",
                conversation_id=image_piece.conversation_id,
            ),
            image_piece,
        ]
    )

    with pytest.raises(ValueError) as excinfo:
        target._validate_request(normalized_conversation=[message])

    assert "This target supports only the following data types" in str(excinfo.value), (
        "Error not raised for unsupported data types"
    )

    os.remove(image_piece.original_value)


def test_inheritance_from_prompt_target(target: OpenAIChatTarget):
    """OpenAIChatTarget inherits from PromptTarget and declares chat capabilities."""
    assert isinstance(target, PromptTarget), "OpenAIChatTarget must inherit from PromptTarget"
    assert target.capabilities.supports_multi_turn is True
    assert target.capabilities.supports_editable_history is True


@pytest.mark.usefixtures("patch_central_database")
def test_inheritance_from_prompt_target_base():
    """OpenAIChatTarget (via OpenAIChatTargetBase) inherits from PromptTarget."""
    target = OpenAIChatTarget(model_name="test-model", endpoint="https://test.com", api_key="test-key")
    assert isinstance(target, PromptTarget), (
        "OpenAIChatTarget must inherit from PromptTarget through OpenAIChatTargetBase"
    )
    assert target.capabilities.supports_multi_turn is True
    assert target.capabilities.supports_editable_history is True


def test_is_response_format_json_supported(target: OpenAIChatTarget):
    message_piece = MessagePiece(
        role="user",
        original_value="original prompt text",
        converted_value="Hello, how are you?",
        conversation_id="conversation_1",
        sequence=0,
        prompt_metadata={"response_format": "json"},
    )

    result = target.is_response_format_json(message_piece)
    assert isinstance(result, bool)
    assert result is True


def test_is_response_format_json_schema_supported(target: OpenAIChatTarget):
    schema = {"type": "object", "properties": {"name": {"type": "string"}}}
    message_piece = MessagePiece(
        role="user",
        original_value="original prompt text",
        converted_value="Hello, how are you?",
        conversation_id="conversation_1",
        sequence=0,
        prompt_metadata={
            "response_format": "json",
            "json_schema": json.dumps(schema),
        },
    )

    result = target.is_response_format_json(message_piece)
    assert result


def test_is_response_format_json_no_metadata(target: OpenAIChatTarget):
    message_piece = MessagePiece(
        role="user",
        original_value="original prompt text",
        converted_value="Hello, how are you?",
        conversation_id="conversation_1",
        sequence=0,
    )

    result = target.is_response_format_json(message_piece)

    assert result is False


async def test_send_prompt_async_content_filter_400(target: OpenAIChatTarget):
    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    mock_memory.add_message_to_memory_async = AsyncMock()
    target._memory = mock_memory

    with (
        patch.object(target, "_validate_request"),
        patch.object(target, "_construct_request_body_async", new_callable=AsyncMock) as mock_construct,
    ):
        mock_construct.return_value = {"model": "gpt-4", "messages": [], "stream": False}

        # Create proper mock request and response for BadRequestError with content_filter
        mock_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
        error_json = {"error": {"code": "content_filter"}}
        mock_response = httpx.Response(400, text=json.dumps(error_json), request=mock_request)
        status_error = BadRequestError("Bad Request", response=mock_response, body=error_json)

        message_piece = MessagePiece(
            role="user",
            conversation_id="cid",
            original_value="hello",
            converted_value="hello",
            original_value_data_type="text",
            converted_value_data_type="text",
        )
        message = Message(message_pieces=[message_piece])

        # Mock the OpenAI SDK client method
        target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
            side_effect=status_error
        )

        result = await target.send_prompt_async(message=message)
        assert len(result) == 1
        assert result[0].message_pieces[0].converted_value_data_type == "error"
        assert result[0].message_pieces[0].response_error == "blocked"


async def test_send_prompt_async_other_http_error(patch_central_database):
    target = OpenAIChatTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )
    message_piece = MessagePiece(
        role="user",
        conversation_id="cid",
        original_value="hello",
        converted_value="hello",
        original_value_data_type="text",
        converted_value_data_type="text",
    )
    message = Message(message_pieces=[message_piece])
    target._memory = MagicMock(spec=MemoryInterface)
    target._memory.get_conversation_messages_async = AsyncMock(return_value=[])

    # Create proper mock request and response for APIStatusError
    mock_request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    mock_response = httpx.Response(500, text="Internal Server Error", request=mock_request)
    status_error = APIStatusError("Internal Server Error", response=mock_response, body=None)

    # Mock the OpenAI SDK client method
    target._async_client.chat.completions.create = AsyncMock(side_effect=status_error)  # type: ignore[method-assign]

    with pytest.raises(APIStatusError):
        await target.send_prompt_async(message=message)


def test_set_auth_with_entra_auth(patch_central_database):
    """Test that Entra authentication is properly configured."""

    def mock_token_provider():
        return "mock-entra-token"

    target = OpenAIChatTarget(
        model_name="gpt-4",
        endpoint="https://test.openai.azure.com",
        api_key=mock_token_provider,
    )

    # Verify token provider was stored as api_key (wrapped in async)
    assert callable(target._api_key)
    # Since sync provider is wrapped, _api_key is now async
    import asyncio
    import inspect

    assert inspect.iscoroutinefunction(target._api_key)
    assert asyncio.run(target._api_key()) == "mock-entra-token"


def test_set_auth_with_api_key(patch_central_database):
    """Test that API key authentication is properly configured."""
    target = OpenAIChatTarget(
        model_name="gpt-4",
        endpoint="https://test.openai.azure.com",
        api_key="test_api_key_456",
    )

    # Verify API key was stored correctly
    assert target._api_key == "test_api_key_456"


def test_no_key_recognized_azure_endpoint_falls_back_with_deprecation_warning(patch_central_database):
    """Keyless Azure OpenAI configurations keep working until 1.4.0, but now announce it."""
    with (
        patch.dict(os.environ, {}, clear=True),
        patch("pyrit.auth.openai_auth.get_azure_openai_auth", return_value="minted-token") as mock_get_auth,
    ):
        with pytest.warns(DeprecationWarning, match="1.4.0"):
            OpenAIChatTarget(
                model_name="gpt-4",
                endpoint="https://test.openai.azure.com/",
            )

    mock_get_auth.assert_called_once()


def test_no_key_non_azure_endpoint_raises(patch_central_database):
    """With no key and a non-Azure endpoint, the target refuses to mint a token."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="No API key available"):
            OpenAIChatTarget(model_name="gpt-4", endpoint="https://api.openai.com/")


def test_no_key_substring_lookalike_endpoint_raises(patch_central_database):
    """A hostname merely containing 'azure' (but not a recognized suffix) must not
    trigger auto-Entra minting (loose->strict hardening)."""
    with patch.dict(os.environ, {}, clear=True):
        with pytest.raises(ValueError, match="No API key available"):
            OpenAIChatTarget(model_name="gpt-4", endpoint="https://evil-azure.example.com/")


def test_url_validation_no_warning_for_custom_endpoint(caplog, patch_central_database):
    """Test that URL validation doesn't warn for custom endpoint paths."""
    with patch.dict(os.environ, {}, clear=True), caplog.at_level(logging.WARNING):
        target = OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://some.provider.com/v1/custom/path",  # Incorrect endpoint
            api_key="test-key",
        )

    # Should NOT warn about custom paths - they could be for custom endpoints
    warning_logs = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(warning_logs) == 0
    assert target


def test_url_validation_no_warning_for_correct_azure_endpoint(caplog, patch_central_database):
    """Test that URL validation doesn't warn for correct Azure endpoints."""
    with patch.dict(os.environ, {}, clear=True), caplog.at_level(logging.WARNING):
        target = OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://myservice.openai.azure.com/openai/deployments/gpt-4/chat/completions",
            api_key="test-key",
        )

    # Should not have URL validation warnings
    warning_logs = [record for record in caplog.records if record.levelno >= logging.WARNING]
    endpoint_warnings = [log for log in warning_logs if "The provided endpoint URL" in log.message]
    assert len(endpoint_warnings) == 0
    assert target


def test_azure_endpoint_with_api_version_query_param(patch_central_database):
    """Test that Azure endpoints with api-version query parameter are handled correctly."""
    with patch.dict(os.environ, {}, clear=True):
        target = OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://test.openai.azure.com/openai/deployments/gpt-4/chat/completions?api-version=2024-02-15",
            api_key="test-key",
        )

    # Verify the SDK client was initialized with the base endpoint and api_version extracted
    assert target._async_client is not None
    # The AsyncAzureOpenAI client should have been initialized with the base URL (no query params, no path)
    # and the api_version as a separate parameter


def test_azure_endpoint_new_format_openai_v1(patch_central_database):
    """Test that Azure endpoints with /openai/v1 format are handled correctly."""
    with patch.dict(os.environ, {}, clear=True):
        target = OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://test.openai.azure.com/openai/v1?api-version=2025-03-01-preview",
            api_key="test-key",
        )

    # Verify the SDK client was initialized
    assert target._async_client is not None
    # The AsyncAzureOpenAI client should have been initialized with just the base URL


def test_azure_responses_endpoint_format(patch_central_database):
    """Test that Azure responses endpoint format is handled correctly."""
    with patch.dict(os.environ, {}, clear=True):
        target = OpenAIResponseTarget(
            model_name="o4-mini",
            endpoint="https://test.openai.azure.com/openai/responses?api-version=2025-03-01-preview",
            api_key="test-key",
        )

    # Verify the SDK client was initialized
    assert target._async_client is not None


def test_azure_responses_endpoint_new_format(patch_central_database):
    """Test that Azure responses endpoint with /openai/v1 format is handled correctly."""
    with patch.dict(os.environ, {}, clear=True):
        target = OpenAIResponseTarget(
            model_name="o4-mini",
            endpoint="https://test.openai.azure.com/openai/v1?api-version=2025-03-01-preview",
            api_key="test-key",
        )

    # Verify the SDK client was initialized
    assert target._async_client is not None


def test_invalid_temperature_raises(patch_central_database):
    """Test that invalid temperature values raise PyritException."""
    with pytest.raises(PyritException, match="temperature must be between 0 and 2"):
        OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            temperature=-0.1,
        )

    with pytest.raises(PyritException, match="temperature must be between 0 and 2"):
        OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            temperature=2.1,
        )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("presence_penalty", [-2.1, 2.1, float("nan"), float("inf"), -float("inf")])
def test_invalid_presence_penalty_raises(presence_penalty: float) -> None:
    """Test that invalid presence_penalty values raise PyritException."""
    with pytest.raises(PyritException, match="presence_penalty must be between -2 and 2"):
        OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            presence_penalty=presence_penalty,
        )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("frequency_penalty", [-2.1, 2.1, float("nan"), float("inf"), -float("inf")])
def test_invalid_frequency_penalty_raises(frequency_penalty: float) -> None:
    """Test that invalid frequency_penalty values raise PyritException."""
    with pytest.raises(PyritException, match="frequency_penalty must be between -2 and 2"):
        OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            frequency_penalty=frequency_penalty,
        )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("parameter", ["presence_penalty", "frequency_penalty"])
@pytest.mark.parametrize("value", [None, -2.0, 0.0, 2.0])
def test_valid_generation_penalties_preserve_identifier(*, parameter: str, value: float | None) -> None:
    target = OpenAIChatTarget(
        model_name="gpt-4",
        endpoint="https://test.com",
        api_key="test",
        presence_penalty=value if parameter == "presence_penalty" else None,
        frequency_penalty=value if parameter == "frequency_penalty" else None,
    )

    assert target.get_identifier().params.get(parameter) == value


def test_invalid_top_p_raises(patch_central_database):
    """Test that invalid top_p values raise PyritException."""
    with pytest.raises(PyritException, match="top_p must be between 0 and 1"):
        OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            top_p=-0.1,
        )

    with pytest.raises(PyritException, match="top_p must be between 0 and 1"):
        OpenAIChatTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            top_p=1.1,
        )


async def test_content_filter_finish_reason_error(
    target: OpenAIChatTarget, sample_conversations: MutableSequence[MessagePiece]
):
    """Test ContentFilterFinishReasonError from SDK is handled correctly."""
    message_piece = sample_conversations[0]
    message_piece.conversation_id = "test-conv-id"
    request = Message(message_pieces=[message_piece])

    # ContentFilterFinishReasonError takes no arguments
    content_filter_error = ContentFilterFinishReasonError()

    with patch.object(target._async_client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
        mock_create.side_effect = content_filter_error

        response = await target.send_prompt_async(message=request)

        # Should return a blocked response (wrapped in list)
        assert len(response) == 1
        assert len(response[0].message_pieces) == 1
        assert response[0].message_pieces[0].response_error == "blocked"


async def test_bad_request_with_dict_body_content_filter(
    target: OpenAIChatTarget, sample_conversations: MutableSequence[MessagePiece]
):
    """Test BadRequestError with dict body containing content_filter code."""
    message_piece = sample_conversations[0]
    message_piece.conversation_id = "test-conv-id"
    request = Message(message_pieces=[message_piece])

    mock_response = MagicMock()
    mock_response.status_code = 400
    mock_response.text = '{"error": {"code": "content_filter", "message": "Filtered"}}'
    mock_response.headers = {"x-request-id": "test-123"}

    bad_request_error = BadRequestError(
        "Bad request", response=mock_response, body={"error": {"code": "content_filter"}}
    )

    with patch.object(target._async_client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
        mock_create.side_effect = bad_request_error

        response = await target.send_prompt_async(message=request)

        # Should detect content filter from dict body
        assert len(response) == 1
        assert len(response[0].message_pieces) == 1
        assert response[0].message_pieces[0].response_error == "blocked"


async def test_bad_request_with_string_content_filter(
    target: OpenAIChatTarget, sample_conversations: MutableSequence[MessagePiece]
):
    """Test BadRequestError with non-parseable string containing 'content_filter'."""
    message_piece = sample_conversations[0]
    message_piece.conversation_id = "test-conv-id"
    request = Message(message_pieces=[message_piece])

    mock_response = MagicMock()
    mock_response.status_code = 400
    mock_response.text = "Error: content_filter violation detected"
    mock_response.headers = {"x-request-id": "test-123"}

    bad_request_error = BadRequestError(
        "Bad request", response=mock_response, body="Error: content_filter violation detected"
    )

    with patch.object(target._async_client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
        mock_create.side_effect = bad_request_error

        response = await target.send_prompt_async(message=request)

        # Should detect content filter from string matching
        assert len(response) == 1
        assert len(response[0].message_pieces) == 1
        assert response[0].message_pieces[0].response_error == "blocked"


async def test_api_status_error_429(target: OpenAIChatTarget, sample_conversations: MutableSequence[MessagePiece]):
    """Test APIStatusError with status 429 raises RateLimitException."""
    message_piece = sample_conversations[0]
    message_piece.conversation_id = "test-conv-id"
    request = Message(message_pieces=[message_piece])

    mock_response = MagicMock()
    mock_response.status_code = 429
    mock_response.text = "Too many requests"
    mock_response.headers = {"x-request-id": "test-123"}

    api_error = APIStatusError("Too many requests", response=mock_response, body={})
    api_error.status_code = 429

    with patch.object(target._async_client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
        mock_create.side_effect = api_error

        with pytest.raises(RateLimitException):
            await target.send_prompt_async(message=request)


async def test_api_status_error_non_429(target: OpenAIChatTarget, sample_conversations: MutableSequence[MessagePiece]):
    """Test APIStatusError with non-429 status is re-raised."""
    message_piece = sample_conversations[0]
    message_piece.conversation_id = "test-conv-id"
    request = Message(message_pieces=[message_piece])

    mock_response = MagicMock()
    mock_response.status_code = 500
    mock_response.text = "Internal server error"
    mock_response.headers = {"x-request-id": "test-123"}

    api_error = APIStatusError("Internal server error", response=mock_response, body={})
    api_error.status_code = 500

    with patch.object(target._async_client.chat.completions, "create", new_callable=AsyncMock) as mock_create:
        mock_create.side_effect = api_error

        with pytest.raises(APIStatusError):
            await target.send_prompt_async(message=request)


# Unit tests for override methods


def test_check_content_filter_detects_filtered_response(target: OpenAIChatTarget):
    """Test _check_content_filter detects content_filter finish_reason."""
    mock_response = create_mock_completion(content="", finish_reason="content_filter")
    assert target._check_content_filter(mock_response) is True


def test_check_content_filter_no_filter(target: OpenAIChatTarget):
    """Test _check_content_filter returns False for normal responses."""
    mock_response = create_mock_completion(content="Hello", finish_reason="stop")
    assert target._check_content_filter(mock_response) is False


def test_check_content_filter_length_finish(target: OpenAIChatTarget):
    """Test _check_content_filter returns False for length finish_reason."""
    mock_response = create_mock_completion(content="Hello", finish_reason="length")
    assert target._check_content_filter(mock_response) is False


def test_validate_response_success_stop(target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece):
    """Test _validate_response passes for valid stop response."""
    mock_response = create_mock_completion(content="Hello", finish_reason="stop")
    result = target._validate_response(response=mock_response, request=dummy_text_message_piece)
    assert result is None


def test_validate_response_success_length(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece, caplog: pytest.LogCaptureFixture
):
    """Test _validate_response passes for a truncated response that still has content, and warns."""
    mock_response = create_mock_completion(content="Hello", finish_reason="length")
    with caplog.at_level(logging.WARNING):
        result = target._validate_response(response=mock_response, request=dummy_text_message_piece)
    assert result is None
    assert "finish_reason='length'" in caplog.text


def test_validate_response_length_empty_does_not_raise(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece, caplog: pytest.LogCaptureFixture
):
    """Test _validate_response treats a truncated-but-empty response as valid (warns, does not raise)."""
    mock_response = create_mock_completion(content="", finish_reason="length")
    with caplog.at_level(logging.WARNING):
        result = target._validate_response(response=mock_response, request=dummy_text_message_piece)
    assert result is None
    assert "finish_reason='length'" in caplog.text


def test_is_truncated_response_detects_length_finish_reason(target: OpenAIChatTarget):
    """_is_truncated_response is True only when the completion stopped on the token limit."""
    assert target._is_truncated_response(create_mock_completion(content="", finish_reason="length")) is True
    assert target._is_truncated_response(create_mock_completion(content="hi", finish_reason="stop")) is False


async def test_construct_message_length_empty_returns_graceful_empty_and_captures_usage(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    """Test construction returns a graceful empty piece with usage captured for truncated empty responses."""
    mock_response = create_mock_completion(content="", finish_reason="length")
    mock_response.usage = MagicMock()
    mock_response.usage.prompt_tokens = 10
    mock_response.usage.completion_tokens = 20
    mock_response.usage.total_tokens = 30
    mock_response.usage.completion_tokens_details.reasoning_tokens = 100

    result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

    assert isinstance(result, Message)
    piece = result.message_pieces[0]
    assert piece.original_value == ""
    assert piece.response_error == "empty"
    assert piece.prompt_metadata["token_usage_input_tokens"] == 10
    assert piece.prompt_metadata["token_usage_output_tokens"] == 20
    assert piece.prompt_metadata["token_usage_total_tokens"] == 30
    assert piece.prompt_metadata["token_usage_reasoning_tokens"] == 100
    assert piece.is_truncated is True


async def test_construct_message_length_with_content_sets_truncated_metadata(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    """Test construction preserves partial content and marks token-limit truncation."""
    mock_response = create_mock_completion(content="Partial answer", finish_reason="length")

    result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

    piece = result.message_pieces[0]
    assert piece.original_value == "Partial answer"
    assert piece.is_truncated is True


async def test_construct_message_empty_non_truncated_raises(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    """Test construction raises for a genuinely empty (non-truncated) response so retries can kick in."""
    mock_response = create_mock_completion(content="", finish_reason="stop")
    with pytest.raises(EmptyResponseException, match="Failed to extract any response content"):
        await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)


def test_validate_response_no_choices(target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece):
    """Test _validate_response raises for missing choices."""
    mock_response = create_mock_completion(content="Hello", finish_reason="stop")
    mock_response.choices = []

    with pytest.raises(PyritException, match="No choices returned"):
        target._validate_response(response=mock_response, request=dummy_text_message_piece)


def test_validate_response_unknown_finish_reason(target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece):
    """Test _validate_response raises for unknown finish_reason."""
    mock_response = create_mock_completion(content="Hello", finish_reason="unexpected")

    with pytest.raises(PyritException, match="Unknown finish_reason"):
        target._validate_response(response=mock_response, request=dummy_text_message_piece)


def test_validate_response_empty_content(target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece):
    """Test _validate_response raises for empty content."""
    mock_response = create_mock_completion(content="", finish_reason="stop")

    with pytest.raises(EmptyResponseException, match="empty response"):
        target._validate_response(response=mock_response, request=dummy_text_message_piece)


def test_validate_response_none_content(target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece):
    """Test _validate_response raises for None content."""
    mock_response = create_mock_completion(content=None, finish_reason="stop")
    mock_response.choices[0].message.content = None

    with pytest.raises(EmptyResponseException, match="empty response"):
        target._validate_response(response=mock_response, request=dummy_text_message_piece)


async def test_construct_message_from_response(target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece):
    """Test _construct_message_from_response extracts content correctly."""
    mock_response = create_mock_completion(content="Hello from AI", finish_reason="stop")

    result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

    assert isinstance(result, Message)
    assert len(result.message_pieces) == 1
    assert result.message_pieces[0].converted_value == "Hello from AI"


# Tests for underlying_model parameter and get_identifier


@pytest.mark.usefixtures("patch_central_database")
def test_get_identifier_distinguishes_extra_body_parameters() -> None:
    def build(**kwargs: Any) -> OpenAIChatTarget:
        return OpenAIChatTarget(model_name="o4-mini", endpoint="https://mock.azure.com/", api_key="k", **kwargs)

    low = build(extra_body_parameters={"reasoning_effort": "low"})
    high = build(extra_body_parameters={"reasoning_effort": "high"})
    alloy = build(audio_response_config=OpenAIChatAudioConfig(voice="alloy"))
    echo = build(audio_response_config=OpenAIChatAudioConfig(voice="echo"))

    assert low.get_identifier().params["extra_body_parameters"] == {"reasoning_effort": "low"}
    assert low.get_identifier().hash != high.get_identifier().hash
    assert alloy.get_identifier().hash != echo.get_identifier().hash
    assert build().get_identifier().params.get("extra_body_parameters") is None


@pytest.mark.usefixtures("patch_central_database")
def test_get_identifier_excludes_passthrough_credentials() -> None:
    extra_body_parameters = {
        "reasoning_effort": "low",
        "extra_headers": {
            "Authorization": "Bearer FAKE-HEADER",
            "X-Amz-Security-Token": "FAKE-AWS",
            "X-Goog-Api-Key": "FAKE-GOOG",
            "X-Auth-Token": "FAKE-AUTH",
            "X-Functions-Key": "FAKE-FUNC",
            "accesstoken": "FAKE-LOWER-ACCESS",
            "clientsecret": "FAKE-LOWER-SECRET",
            "authtoken": "FAKE-LOWER-AUTH",
            "x-accesstoken": "FAKE-HYPHEN-ACCESS",
            "x-clientsecret": "FAKE-HYPHEN-SECRET",
            "accessTokenValue": "FAKE-CAMEL-ACCESS",
            "pass": "FAKE-PASS",
            "Cookie": "sid=FAKE-COOKIE",
            "X-Route": "eu",
            "X-Author": "alice",
        },
        "headers": {"sessiontoken": "FAKE-SESSION", "apiKeyHeader": "FAKE-CAMEL-KEY", "X-Tokenizer": "v1"},
        "extra_query": {"token": "FAKE-QUERY", "subscription-key": "FAKE-SUB", "api-version": "2025-01-01"},
        "extra_body": {
            "api_key": "FAKE-BODY",
            "vertex_credentials": {"type": "service_account", "private_key": "FAKE-VERTEX"},
            "metadata": [{"x-api-key": "FAKE-LIST", "tag": "t"}],
        },
    }
    target = OpenAIChatTarget(
        model_name="o4-mini",
        endpoint="https://mock.azure.com/",
        api_key="k",
        extra_body_parameters=extra_body_parameters,
    )

    identifier = target.get_identifier()

    assert "FAKE-" not in json.dumps(identifier.model_dump())
    assert identifier.params["extra_body_parameters"] == {
        "reasoning_effort": "low",
        "extra_headers": {"X-Route": "eu", "X-Author": "alice"},
        "headers": {"X-Tokenizer": "v1"},
        "extra_query": {"api-version": "2025-01-01"},
        "extra_body": {"metadata": [{"tag": "t"}]},
    }
    assert target._extra_body_parameters["extra_headers"]["Authorization"] == "Bearer FAKE-HEADER"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("target_class", [OpenAIChatTarget, OpenAIResponseTarget])
def test_copy_keeps_passthrough_credentials(target_class: type[OpenAIChatTarget]) -> None:
    extra_body_parameters = {"extra_headers": {"Authorization": "Bearer FAKE-HEADER"}, "seed": 1}
    source = target_class(
        model_name="o4-mini",
        endpoint="https://mock.azure.com/",
        api_key="k",
        extra_body_parameters=extra_body_parameters,
    )

    copy = TargetRegistry().recreate_instance(source=source, params={})

    assert copy._extra_body_parameters == extra_body_parameters
    assert copy.get_identifier().hash == source.get_identifier().hash
    assert "FAKE-HEADER" not in json.dumps(copy.get_identifier().model_dump())


@pytest.mark.usefixtures("patch_central_database")
def test_get_identifier_keeps_credential_named_schema_properties() -> None:
    def build(property_type: str) -> OpenAIChatTarget:
        tool = {
            "type": "function",
            "function": {
                "name": "login",
                "parameters": {"type": "object", "properties": {"authorization": {"type": property_type}}},
            },
        }
        return OpenAIChatTarget(
            model_name="o4-mini",
            endpoint="https://mock.azure.com/",
            api_key="k",
            extra_body_parameters={"tools": [tool]},
        )

    assert build("string").get_identifier().hash != build("integer").get_identifier().hash


def test_get_identifier_uses_model_name_when_no_underlying_model(patch_central_database):
    """Test that get_identifier uses model_name when underlying_model is not provided."""
    # Clear the environment variable to ensure it doesn't interfere with the test
    with patch.dict(os.environ, {"OPENAI_CHAT_UNDERLYING_MODEL": ""}, clear=False):
        target = OpenAIChatTarget(
            model_name="my-deployment",
            endpoint="https://mock.azure.com/",
            api_key="mock-api-key",
        )

        identifier = target.get_identifier()

        assert identifier.params["model_name"] == "my-deployment"
        assert identifier.class_name == "OpenAIChatTarget"


def test_get_identifier_uses_underlying_model_when_provided_as_param(patch_central_database):
    """Test that get_identifier uses underlying_model when passed as a parameter."""
    target = OpenAIChatTarget(
        model_name="my-deployment",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        underlying_model="gpt-4o",
    )

    identifier = target.get_identifier()

    assert identifier.params["model_name"] == "my-deployment"
    assert identifier.params["underlying_model_name"] == "gpt-4o"
    assert identifier.class_name == "OpenAIChatTarget"


def test_get_identifier_ignores_underlying_model_env_var_even_when_model_from_env(patch_central_database):
    """Test that underlying_model env var is never used — model_name is always the truth."""
    with patch.dict(os.environ, {"OPENAI_CHAT_UNDERLYING_MODEL": "gpt-4o", "OPENAI_CHAT_MODEL": "my-deployment"}):
        target = OpenAIChatTarget(
            endpoint="https://mock.azure.com/",
            api_key="mock-api-key",
        )

        identifier = target.get_identifier()

        # underlying_model env var is ignored; model_name from OPENAI_CHAT_MODEL is used
        assert identifier.params["model_name"] == "my-deployment"


def test_get_identifier_ignores_underlying_model_env_var_when_model_name_explicit(patch_central_database):
    """Test that underlying_model env var is NOT used when model_name is explicitly passed."""
    with patch.dict(os.environ, {"OPENAI_CHAT_UNDERLYING_MODEL": "gpt-4o"}):
        target = OpenAIChatTarget(
            model_name="my-deployment",
            endpoint="https://mock.azure.com/",
            api_key="mock-api-key",
        )

        identifier = target.get_identifier()

        # model_name was explicit, so underlying_model env var should be ignored
        assert identifier.params["model_name"] == "my-deployment"
        assert identifier.params["underlying_model_name"] == ""


def test_underlying_model_param_takes_precedence_over_env_var(patch_central_database):
    """Test that underlying_model parameter takes precedence over environment variable."""
    with patch.dict(os.environ, {"OPENAI_CHAT_UNDERLYING_MODEL": "gpt-4o-from-env"}):
        target = OpenAIChatTarget(
            model_name="my-deployment",
            endpoint="https://mock.azure.com/",
            api_key="mock-api-key",
            underlying_model="gpt-4o-from-param",
        )

        identifier = target.get_identifier()

        assert identifier.params["model_name"] == "my-deployment"
        assert identifier.params["underlying_model_name"] == "gpt-4o-from-param"


def test_get_identifier_includes_endpoint(patch_central_database):
    """Test that get_identifier includes the endpoint."""
    target = OpenAIChatTarget(
        model_name="my-deployment",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )

    identifier = target.get_identifier()

    assert identifier.params["endpoint"] == "https://mock.azure.com/"


def test_get_identifier_includes_temperature_when_set(patch_central_database):
    """Test that get_identifier includes temperature when configured."""
    target = OpenAIChatTarget(
        model_name="my-deployment",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        temperature=0.7,
    )

    identifier = target.get_identifier()

    assert identifier.params["temperature"] == 0.7


def test_get_identifier_includes_top_p_when_set(patch_central_database):
    """Test that get_identifier includes top_p when configured."""
    target = OpenAIChatTarget(
        model_name="my-deployment",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        top_p=0.9,
    )

    identifier = target.get_identifier()

    assert identifier.params["top_p"] == 0.9


# ============================================================================
# Audio Response Config Tests
# ============================================================================


def test_init_with_audio_response_config(patch_central_database):
    """Test initialization with audio_response_config."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    assert target._audio_response_config is not None
    assert target._audio_response_config.voice == "alloy"
    assert target._audio_response_config.audio_format == "wav"


def test_init_audio_config_extra_body_params_merged(patch_central_database):
    """Test that audio config parameters are merged with extra_body_parameters."""
    audio_config = OpenAIChatAudioConfig(voice="coral", audio_format="mp3")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
        extra_body_parameters={"custom_param": "value"},
    )

    # The audio config should add modalities and audio to extra body
    assert target._extra_body_parameters.get("modalities") == ["text", "audio"]
    assert target._extra_body_parameters.get("audio") == {"voice": "coral", "format": "mp3"}
    assert target._extra_body_parameters.get("custom_param") == "value"


async def test_construct_request_body_with_audio_config(patch_central_database, dummy_text_message_piece: MessagePiece):
    """Test that request body includes audio modalities when audio config is set."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    request = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(metadata=None)

    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)

    assert body.get("modalities") == ["text", "audio"]
    assert body.get("audio") == {"voice": "alloy", "format": "wav"}


# ============================================================================
# Audio History Stripping Tests
# ============================================================================


def _create_audio_message_piece(role: str, data_type: str = "audio_path") -> MessagePiece:
    """Helper to create a MessagePiece for audio skip tests."""
    return MessagePiece(
        role=role,
        original_value="/path/to/audio.wav",
        converted_value="/path/to/audio.wav",
        original_value_data_type=data_type,
        converted_value_data_type=data_type,
        conversation_id="test-conv",
    )


def test_should_skip_sending_audio_assistant_role(patch_central_database):
    """Test that audio is always skipped for assistant messages."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    # Assistant audio should always be skipped regardless of other conditions
    message_piece = _create_audio_message_piece(role="assistant")
    result = target._should_skip_sending_audio(
        message_piece=message_piece,
        is_last_message=True,
        has_text_piece=True,
    )
    assert result is True

    # Even when it's the last message with no text piece
    result = target._should_skip_sending_audio(
        message_piece=message_piece,
        is_last_message=True,
        has_text_piece=False,
    )
    assert result is True


def test_should_skip_sending_audio_user_history_with_transcript(patch_central_database):
    """Test that historical user audio is skipped when transcript exists and prefer_transcript_for_history is True."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav", prefer_transcript_for_history=True)
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    # Historical user audio with transcript should be skipped
    message_piece = _create_audio_message_piece(role="user")
    result = target._should_skip_sending_audio(
        message_piece=message_piece,
        is_last_message=False,  # Historical message
        has_text_piece=True,  # Has transcript
    )
    assert result is True


def test_should_skip_sending_audio_user_history_without_transcript(patch_central_database):
    """Test that historical user audio is NOT skipped when no transcript exists."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav", prefer_transcript_for_history=True)
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    # Historical user audio without transcript should NOT be skipped
    message_piece = _create_audio_message_piece(role="user")
    result = target._should_skip_sending_audio(
        message_piece=message_piece,
        is_last_message=False,  # Historical message
        has_text_piece=False,  # No transcript
    )
    assert result is False


def test_should_skip_sending_audio_current_user_message(patch_central_database):
    """Test that the current (last) user audio is NOT skipped."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav", prefer_transcript_for_history=True)
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    # Current user audio should NOT be skipped even with transcript
    message_piece = _create_audio_message_piece(role="user")
    result = target._should_skip_sending_audio(
        message_piece=message_piece,
        is_last_message=True,  # Current message
        has_text_piece=True,
    )
    assert result is False


def test_should_skip_sending_audio_prefer_transcript_disabled(patch_central_database):
    """Test that audio is NOT skipped when prefer_transcript_for_history is False."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav", prefer_transcript_for_history=False)
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    # Historical user audio should NOT be skipped when prefer_transcript_for_history is False
    message_piece = _create_audio_message_piece(role="user")
    result = target._should_skip_sending_audio(
        message_piece=message_piece,
        is_last_message=False,
        has_text_piece=True,
    )
    assert result is False


def test_should_skip_sending_audio_no_audio_config(patch_central_database):
    """Test that audio is NOT skipped when no audio config is set."""
    target = OpenAIChatTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )

    # Without audio config, historical audio should NOT be skipped (for user)
    message_piece = _create_audio_message_piece(role="user")
    result = target._should_skip_sending_audio(
        message_piece=message_piece,
        is_last_message=False,
        has_text_piece=True,
    )
    assert result is False


def test_should_skip_sending_audio_non_audio_type(patch_central_database):
    """Test that non-audio data types are never skipped by this method."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    # Text type should not be skipped
    text_piece = _create_audio_message_piece(role="user", data_type="text")
    result = target._should_skip_sending_audio(
        message_piece=text_piece,
        is_last_message=False,
        has_text_piece=True,
    )
    assert result is False

    # Image type should not be skipped
    image_piece = _create_audio_message_piece(role="assistant", data_type="image_path")
    result = target._should_skip_sending_audio(
        message_piece=image_piece,
        is_last_message=True,
        has_text_piece=False,
    )
    assert result is False


async def test_build_chat_messages_strips_audio_from_history(patch_central_database):
    """Test that audio is stripped from historical messages when building chat messages."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav", prefer_transcript_for_history=True)
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    conv_id = "test-conv-id"

    # Create a historical message with both text (transcript) and audio
    historical_message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="Hello from audio",
                converted_value="Hello from audio",
                original_value_data_type="text",
                converted_value_data_type="text",
                conversation_id=conv_id,
            ),
            MessagePiece(
                role="user",
                original_value="/path/to/audio.wav",
                converted_value="/path/to/audio.wav",
                original_value_data_type="audio_path",
                converted_value_data_type="audio_path",
                conversation_id=conv_id,
            ),
        ]
    )

    # Create the current (last) message with text
    current_message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="Follow up question",
                converted_value="Follow up question",
                original_value_data_type="text",
                converted_value_data_type="text",
                conversation_id=conv_id,
            ),
        ]
    )

    # Build chat messages
    messages = await target._build_chat_messages_for_multi_modal_async([historical_message, current_message])

    # Verify the historical message only has text (audio was stripped)
    assert len(messages) == 2
    assert messages[0]["role"] == "user"
    # The historical message should only have the text content, not the audio
    historical_content = messages[0]["content"]
    assert len(historical_content) == 1
    assert historical_content[0]["type"] == "text"
    assert historical_content[0]["text"] == "Hello from audio"

    # Current message should just have text
    assert messages[1]["content"][0]["type"] == "text"
    assert messages[1]["content"][0]["text"] == "Follow up question"


async def test_send_prompt_async_replays_audio_response_as_transcript(patch_central_database):
    """The public send path must allow generated audio history that the chat adapter omits."""
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=OpenAIChatAudioConfig(voice="alloy"),
    )
    conversation_id = "audio-history-conversation"
    first_request = Message(
        message_pieces=[MessagePiece(role="user", conversation_id=conversation_id, original_value="Hi")]
    )
    second_request = Message(
        message_pieces=[MessagePiece(role="user", conversation_id=conversation_id, original_value="Continue")]
    )

    first_completion = create_mock_completion(content=None)
    first_completion.choices[0].message.audio = SimpleNamespace(
        transcript="Spoken response", data=base64.b64encode(b"fake audio").decode("utf-8")
    )
    create = AsyncMock(side_effect=[first_completion, create_mock_completion(content="Follow-up answer")])
    target._async_client.chat.completions.create = create  # type: ignore[method-assign]

    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as factory:
        serializer = factory.return_value
        serializer.value = "/path/to/generated.wav"
        serializer.save_data_async = AsyncMock()
        with patch.object(target._memory, "get_conversation_messages_async", new_callable=AsyncMock) as get_history:
            get_history.return_value = []
            first_response = (await target.send_prompt_async(message=first_request))[0]
            assert [piece.converted_value_data_type for piece in first_response.message_pieces] == [
                "text",
                "audio_path",
            ]
            assert first_response.message_pieces[0].converted_value == "Spoken response"

            # The caller persists both turns before invoking the public send method again.
            get_history.return_value = [first_request, first_response]
            second_response = (await target.send_prompt_async(message=second_request))[0]

    assert second_response.get_value() == "Follow-up answer"
    assert create.await_count == 2
    second_messages = create.await_args_list[1].kwargs["messages"]
    assert second_messages[1]["role"] == "assistant"
    assert second_messages[1]["content"] == [{"type": "text", "text": "Spoken response"}]
    assert second_messages[-1]["content"] == [{"type": "text", "text": "Continue"}]
    assert not any(part.get("type") == "input_audio" for msg in second_messages for part in msg["content"])


def test_audio_history_validation_still_rejects_unsupported_images(patch_central_database):
    """Skipping assistant audio must not exempt actual unsupported image history."""
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=OpenAIChatAudioConfig(voice="alloy"),
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_multi_message_pieces=True,
                input_modalities=frozenset({frozenset({"text"})}),
            )
        ),
    )
    historical_message = Message(
        message_pieces=[
            MessagePiece(role="assistant", original_value="A description"),
            MessagePiece(
                role="assistant",
                original_value="/path/to/image.png",
                converted_value="/path/to/image.png",
                original_value_data_type="image_path",
                converted_value_data_type="image_path",
            ),
        ]
    )
    current_request = Message(message_pieces=[MessagePiece(role="user", original_value="Continue")])

    with pytest.raises(ValueError, match="Received: image_path"):
        target._validate_request(normalized_conversation=[historical_message, current_request])


def test_audio_history_validation_still_rejects_current_user_audio(patch_central_database):
    """An audio response in history must not enable unsupported live audio input."""
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=OpenAIChatAudioConfig(voice="alloy"),
    )
    current_request = Message(message_pieces=[_create_audio_message_piece(role="user")])

    with pytest.raises(ValueError, match="Received: audio_path"):
        target._validate_request(normalized_conversation=[current_request])


# ============================================================================
# Audio Response Saving Tests
# ============================================================================


async def test_save_audio_response_async_wav_format(patch_central_database):
    """Test saving audio response with wav format."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    # Create some dummy audio data
    audio_bytes = b"fake wav audio data"
    audio_data_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        mock_serializer = MagicMock()
        mock_serializer.value = "/path/to/saved/audio.wav"
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        result = await target._save_audio_response_async(audio_data_base64=audio_data_base64)

        # Verify factory was called with correct extension
        mock_factory.assert_called_once_with(
            category="prompt-memory-entries",
            data_type="audio_path",
            extension=".wav",
        )

        # Verify save_data was called (not save_formatted_audio for wav)
        mock_serializer.save_data_async.assert_called_once_with(audio_bytes)
        mock_serializer.save_formatted_audio_async.assert_not_called()

        assert result == "/path/to/saved/audio.wav"


async def test_save_audio_response_async_mp3_format(patch_central_database):
    """Test saving audio response with mp3 format."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="mp3")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    audio_bytes = b"fake mp3 audio data"
    audio_data_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        mock_serializer = MagicMock()
        mock_serializer.value = "/path/to/saved/audio.mp3"
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        result = await target._save_audio_response_async(audio_data_base64=audio_data_base64)

        # Verify factory was called with correct extension
        mock_factory.assert_called_once_with(
            category="prompt-memory-entries",
            data_type="audio_path",
            extension=".mp3",
        )

        # Verify save_data was called (not save_formatted_audio for mp3)
        mock_serializer.save_data_async.assert_called_once_with(audio_bytes)

        assert result == "/path/to/saved/audio.mp3"


async def test_save_audio_response_async_pcm16_format(patch_central_database):
    """Test saving audio response with pcm16 format adds WAV headers."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="pcm16")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    # Create some dummy raw PCM audio data
    audio_bytes = b"\x00\x01\x02\x03" * 100  # Raw PCM16 data
    audio_data_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        mock_serializer = MagicMock()
        mock_serializer.value = "/path/to/saved/audio.wav"
        mock_serializer.save_formatted_audio_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        result = await target._save_audio_response_async(audio_data_base64=audio_data_base64)

        # Verify factory was called with .wav extension (pcm16 gets saved as wav)
        mock_factory.assert_called_once_with(
            category="prompt-memory-entries",
            data_type="audio_path",
            extension=".wav",
        )

        # Verify save_formatted_audio was called with correct PCM16 parameters
        mock_serializer.save_formatted_audio_async.assert_called_once_with(
            data=audio_bytes,
            num_channels=1,
            sample_width=2,
            sample_rate=24000,
        )
        # save_data should not be called for pcm16
        mock_serializer.save_data_async.assert_not_called()

        assert result == "/path/to/saved/audio.wav"


# ── _extract_partial_content tests ──────────────────────────────────────────


class TestExtractPartialContentChatTarget:
    def test_extracts_partial_content_from_content_filter_response(self, target: OpenAIChatTarget):
        mock_response = create_mock_completion(
            content="Partial harmful content before cutoff", finish_reason="content_filter"
        )
        result = target._extract_partial_content(mock_response)
        assert result == "Partial harmful content before cutoff"

    def test_returns_none_when_no_content(self, target: OpenAIChatTarget):
        mock_response = create_mock_completion(content=None, finish_reason="content_filter")
        result = target._extract_partial_content(mock_response)
        assert result is None

    def test_returns_none_when_empty_content(self, target: OpenAIChatTarget):
        mock_response = create_mock_completion(content="", finish_reason="content_filter")
        result = target._extract_partial_content(mock_response)
        assert result is None

    def test_returns_none_when_no_choices(self, target: OpenAIChatTarget):
        mock_response = MagicMock(spec=ChatCompletion)
        mock_response.choices = []
        result = target._extract_partial_content(mock_response)
        assert result is None


class TestContentFilterPreservesPartialContent:
    async def test_200_content_filter_attaches_partial_content_metadata(self, target: OpenAIChatTarget):
        """Integration: 200 + content_filter response preserves partial content in metadata."""
        message = Message(
            message_pieces=[MessagePiece(role="user", conversation_id="test-convo", original_value="test prompt")]
        )
        mock_completion = create_mock_completion(content="Harmful partial content here", finish_reason="content_filter")
        target._async_client.chat.completions.create = AsyncMock(return_value=mock_completion)  # type: ignore[method-assign]

        response = await target.send_prompt_async(message=message)

        assert response[0].message_pieces[0].response_error == "blocked"
        assert response[0].message_pieces[0].prompt_metadata["partial_content"] == "Harmful partial content here"

    async def test_200_content_filter_no_metadata_when_no_content(self, target: OpenAIChatTarget):
        """200 + content_filter with no content doesn't attach metadata."""
        message = Message(
            message_pieces=[MessagePiece(role="user", conversation_id="test-convo", original_value="test prompt")]
        )
        mock_completion = create_mock_completion(content=None, finish_reason="content_filter")
        target._async_client.chat.completions.create = AsyncMock(return_value=mock_completion)  # type: ignore[method-assign]

        response = await target.send_prompt_async(message=message)

        assert response[0].message_pieces[0].response_error == "blocked"
        assert "partial_content" not in response[0].message_pieces[0].prompt_metadata


async def test_save_audio_response_async_flac_format(patch_central_database):
    """Test saving audio response with flac format."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="flac")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    audio_bytes = b"fake flac audio data"
    audio_data_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        mock_serializer = MagicMock()
        mock_serializer.value = "/path/to/saved/audio.flac"
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        result = await target._save_audio_response_async(audio_data_base64=audio_data_base64)

        mock_factory.assert_called_once_with(
            category="prompt-memory-entries",
            data_type="audio_path",
            extension=".flac",
        )
        mock_serializer.save_data_async.assert_called_once_with(audio_bytes)

        assert result == "/path/to/saved/audio.flac"


async def test_save_audio_response_async_opus_format(patch_central_database):
    """Test saving audio response with opus format."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="opus")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    audio_bytes = b"fake opus audio data"
    audio_data_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        mock_serializer = MagicMock()
        mock_serializer.value = "/path/to/saved/audio.opus"
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        result = await target._save_audio_response_async(audio_data_base64=audio_data_base64)

        mock_factory.assert_called_once_with(
            category="prompt-memory-entries",
            data_type="audio_path",
            extension=".opus",
        )
        mock_serializer.save_data_async.assert_called_once_with(audio_bytes)

        assert result == "/path/to/saved/audio.opus"


async def test_save_audio_response_async_no_config_defaults_to_wav(patch_central_database):
    """Test saving audio response defaults to wav when no audio config is set."""
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        # No audio_response_config
    )

    audio_bytes = b"fake audio data"
    audio_data_base64 = base64.b64encode(audio_bytes).decode("utf-8")

    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        mock_serializer = MagicMock()
        mock_serializer.value = "/path/to/saved/audio.wav"
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        result = await target._save_audio_response_async(audio_data_base64=audio_data_base64)

        # Should default to .wav extension
        mock_factory.assert_called_once_with(
            category="prompt-memory-entries",
            data_type="audio_path",
            extension=".wav",
        )
        mock_serializer.save_data_async.assert_called_once_with(audio_bytes)

        assert result == "/path/to/saved/audio.wav"


async def test_construct_message_from_response_audio_transcript_has_metadata(
    patch_central_database, dummy_text_message_piece: MessagePiece
):
    """Test that audio transcript text pieces include metadata to distinguish from regular text."""
    audio_config = OpenAIChatAudioConfig(voice="alloy", audio_format="wav")
    target = OpenAIChatTarget(
        model_name="gpt-4o-audio-preview",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        audio_response_config=audio_config,
    )

    # Create mock response with audio (transcript + data)
    mock_response = MagicMock(spec=ChatCompletion)
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].logprobs = None
    mock_response.choices[0].finish_reason = "stop"
    mock_response.choices[0].message.content = None  # No text content
    mock_response.choices[0].message.audio = MagicMock()
    mock_response.choices[0].message.audio.transcript = "This is the audio transcript"
    mock_response.choices[0].message.audio.data = base64.b64encode(b"fake audio").decode("utf-8")
    mock_response.choices[0].message.tool_calls = None

    with patch("pyrit.prompt_target.common.chat_completions_response_parser.data_serializer_factory") as mock_factory:
        mock_serializer = MagicMock()
        mock_serializer.value = "/path/to/audio.wav"
        mock_serializer.save_data_async = AsyncMock()
        mock_factory.return_value = mock_serializer

        result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

        # Should have 2 pieces: transcript (text) and audio file (audio_path)
        assert len(result.message_pieces) == 2

        transcript_piece = result.message_pieces[0]
        audio_piece = result.message_pieces[1]

        # Verify transcript piece
        assert transcript_piece.converted_value_data_type == "text"
        assert transcript_piece.converted_value == "This is the audio transcript"
        assert transcript_piece.prompt_metadata is not None
        assert transcript_piece.prompt_metadata.get("transcription") == "audio"

        # Verify audio piece
        assert audio_piece.converted_value_data_type == "audio_path"
        assert audio_piece.converted_value == "/path/to/audio.wav"


async def test_construct_message_from_response_text_content_no_transcript_metadata(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    """Test that regular text content does not have transcript metadata."""
    mock_response = create_mock_completion(content="Regular text response", finish_reason="stop")

    result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

    assert len(result.message_pieces) == 1
    text_piece = result.message_pieces[0]

    assert text_piece.converted_value_data_type == "text"
    assert text_piece.converted_value == "Regular text response"
    # Regular text should not have transcription metadata
    assert text_piece.prompt_metadata is None or text_piece.prompt_metadata.get("transcription") is None


# ============================================================================
# Tool Calling Tests
# ============================================================================


def create_mock_completion_with_tool_calls(tool_calls: list, finish_reason: str = "tool_calls"):
    """Helper to create a mock OpenAI completion response with tool calls."""
    mock_completion = MagicMock(spec=ChatCompletion)
    mock_completion.choices = [MagicMock()]
    mock_completion.choices[0].logprobs = None
    mock_completion.choices[0].finish_reason = finish_reason
    mock_completion.choices[0].message.content = None
    mock_completion.choices[0].message.audio = None
    mock_completion.choices[0].message.tool_calls = tool_calls
    mock_completion.model_dump_json.return_value = json.dumps(
        {"choices": [{"finish_reason": finish_reason, "message": {"content": None, "tool_calls": []}}]}
    )
    return mock_completion


def create_mock_tool_call(call_id: str, function_name: str, arguments: str):
    """Helper to create a mock tool call object."""
    mock_tool_call = MagicMock()
    mock_tool_call.id = call_id
    mock_tool_call.type = "function"
    mock_tool_call.function = MagicMock()
    mock_tool_call.function.name = function_name
    mock_tool_call.function.arguments = arguments
    return mock_tool_call


def test_validate_response_tool_calls_finish_reason(target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece):
    """Test _validate_response accepts tool_calls finish_reason."""
    tool_call = create_mock_tool_call("call_123", "get_weather", '{"location": "NYC"}')
    mock_response = create_mock_completion_with_tool_calls([tool_call], finish_reason="tool_calls")

    # Should not raise - tool_calls is a valid finish reason
    result = target._validate_response(response=mock_response, request=dummy_text_message_piece)
    assert result is None


def test_detect_response_content_with_tool_calls(target: OpenAIChatTarget):
    """Test _detect_response_content correctly identifies tool calls."""
    mock_message = MagicMock()
    mock_message.content = None
    mock_message.audio = None

    tool_call = create_mock_tool_call("call_123", "get_weather", '{"location": "NYC"}')
    mock_message.tool_calls = [tool_call]

    has_content, has_audio, has_tool_calls = target._detect_response_content(mock_message)

    assert not has_content
    assert not has_audio
    assert has_tool_calls  # Truthy - returns the list itself


def test_detect_response_content_no_tool_calls(target: OpenAIChatTarget):
    """Test _detect_response_content when tool_calls is None."""
    mock_message = MagicMock()
    mock_message.content = "Hello"
    mock_message.audio = None
    mock_message.tool_calls = None

    has_content, has_audio, has_tool_calls = target._detect_response_content(mock_message)

    assert has_content
    assert not has_audio
    assert not has_tool_calls  # Falsy - None


def test_detect_response_content_empty_tool_calls(target: OpenAIChatTarget):
    """Test _detect_response_content when tool_calls is empty list."""
    mock_message = MagicMock()
    mock_message.content = "Hello"
    mock_message.audio = None
    mock_message.tool_calls = []

    has_content, has_audio, has_tool_calls = target._detect_response_content(mock_message)

    assert has_content
    assert not has_audio
    assert not has_tool_calls  # Falsy - empty list


async def test_construct_message_from_response_with_tool_calls(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    """Test _construct_message_from_response extracts tool calls correctly."""
    tool_call = create_mock_tool_call("call_abc123", "get_current_weather", '{"location": "Seattle, WA"}')
    mock_response = create_mock_completion_with_tool_calls([tool_call])

    result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

    assert isinstance(result, Message)
    assert len(result.message_pieces) == 1

    piece = result.message_pieces[0]
    assert piece.converted_value_data_type == "function_call"

    # Verify the serialized tool call data
    tool_call_data = json.loads(piece.converted_value)
    assert tool_call_data["type"] == "function"
    assert tool_call_data["id"] == "call_abc123"
    assert tool_call_data["function"]["name"] == "get_current_weather"
    assert tool_call_data["function"]["arguments"] == '{"location": "Seattle, WA"}'


async def test_construct_message_from_response_with_multiple_tool_calls(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    """Test _construct_message_from_response handles multiple tool calls."""
    tool_call1 = create_mock_tool_call("call_1", "get_weather", '{"location": "NYC"}')
    tool_call2 = create_mock_tool_call("call_2", "get_time", '{"timezone": "EST"}')
    mock_response = create_mock_completion_with_tool_calls([tool_call1, tool_call2])

    result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

    assert isinstance(result, Message)
    assert len(result.message_pieces) == 2

    # Verify both tool calls are present
    tool_call_data_1 = json.loads(result.message_pieces[0].converted_value)
    tool_call_data_2 = json.loads(result.message_pieces[1].converted_value)

    assert tool_call_data_1["function"]["name"] == "get_weather"
    assert tool_call_data_2["function"]["name"] == "get_time"


async def test_send_prompt_with_tool_calls(target: OpenAIChatTarget):
    """Test send_prompt_async correctly handles tool call responses."""
    tool_call = create_mock_tool_call("call_test", "search_web", '{"query": "PyRIT documentation"}')
    mock_response = create_mock_completion_with_tool_calls([tool_call])

    target._async_client.chat.completions.create = AsyncMock(return_value=mock_response)  # type: ignore[method-assign]

    message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                conversation_id="test-conv",
                original_value="Search for PyRIT documentation",
                converted_value="Search for PyRIT documentation",
                original_value_data_type="text",
                converted_value_data_type="text",
            )
        ]
    )

    result = await target.send_prompt_async(message=message)

    assert len(result) == 1
    assert len(result[0].message_pieces) == 1
    assert result[0].message_pieces[0].converted_value_data_type == "function_call"

    tool_call_data = json.loads(result[0].message_pieces[0].converted_value)
    assert tool_call_data["function"]["name"] == "search_web"


def test_construct_request_body_with_tools(patch_central_database):
    """Test that tools are included in request body when specified in extra_body_parameters."""
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get the weather",
                "parameters": {"type": "object", "properties": {}},
            },
        }
    ]

    target = OpenAIChatTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        extra_body_parameters={"tools": tools, "tool_choice": "auto"},
    )

    assert target._extra_body_parameters.get("tools") == tools
    assert target._extra_body_parameters.get("tool_choice") == "auto"


# ============================================================================
# Local Tool Loop Tests
# ============================================================================


@pytest.fixture
def weather_tool() -> tuple[FunctionTool, list[str]]:
    executions: list[str] = []

    @tool
    async def weather_async(*, location: str) -> str:
        executions.append(location)
        return f"Sunny in {location}"

    return weather_async, executions


def _tool_target(**kwargs: Any) -> OpenAIChatTarget:
    return OpenAIChatTarget(
        **{"model_name": "gpt-4o", "endpoint": "https://mock.azure.com/", "api_key": "mock-api-key", **kwargs}
    )


def _weather_completion(*locations: str) -> Any:
    completion = create_mock_completion_with_tool_calls(
        [
            create_mock_tool_call(f"call-{location}", "weather_async", json.dumps({"location": location}))
            for location in locations
        ]
    )
    completion.usage = None
    return completion


def _text_completion(content: str) -> Any:
    completion = create_mock_completion(content)
    completion.usage = None
    return completion


@pytest.mark.usefixtures("patch_central_database")
class TestOpenAIChatToolLoop:
    async def test_runs_calls_and_replays_persisted_history_async(
        self, *, sqlite_instance: SQLiteMemory, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        configured, executions = weather_tool
        target = _tool_target(tools=[configured])
        create = AsyncMock(
            side_effect=[_weather_completion("SF", "NY"), _text_completion("Done."), _text_completion("Second.")]
        )
        target._async_client.chat.completions.create = create  # type: ignore[method-assign]
        normalizer = PromptNormalizer()

        result = await normalizer.send_prompt_async(
            target=target, message=Message.from_prompt(prompt="Weather?", role="user"), conversation_id="loop"
        )

        assert result.get_value() == "Done."
        assert executions == ["SF", "NY"]
        assert create.call_args_list[0].kwargs["tools"][0]["function"]["name"] == "weather_async"
        history = await sqlite_instance.get_conversation_messages_async(conversation_id="loop")
        assert [message.api_role for message in history] == ["user", "assistant", "tool", "tool", "assistant"]
        target.validate_tool_history(history)
        await normalizer.send_prompt_async(
            target=target, message=Message.from_prompt(prompt="Again", role="user"), conversation_id="loop"
        )
        messages = create.call_args.kwargs["messages"]
        assert [message["role"] for message in messages] == ["user", "assistant", "tool", "tool", "assistant", "user"]
        assert [message["tool_call_id"] for message in messages if message["role"] == "tool"] == ["call-SF", "call-NY"]
        assert executions == ["SF", "NY"]

    async def test_unknown_deployment_continues_a_tool_conversation_async(
        self, *, sqlite_instance: SQLiteMemory, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        configured, executions = weather_tool
        target = _tool_target(model_name="my-gpt4o-deployment", tools=[configured])
        target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
            side_effect=[_weather_completion("SF"), _text_completion("Done."), _text_completion("Second.")]
        )
        normalizer = PromptNormalizer()

        for prompt in ("Weather?", "Again"):
            reply = await normalizer.send_prompt_async(
                target=target, message=Message.from_prompt(prompt=prompt, role="user"), conversation_id="unknown"
            )

        assert reply.get_value() == "Second."
        assert executions == ["SF"]
        plain = _tool_target(model_name="my-gpt4o-deployment").capabilities
        assert target.capabilities == plain.model_copy(update={"supports_function_tools": True})

    async def test_tool_rounds_reach_the_send_context_before_a_failed_completion_raises_async(
        self, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        configured, executions = weather_tool
        target = _tool_target(tools=[configured])
        target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
            side_effect=[_weather_completion("SF"), _weather_completion("NY"), RuntimeError("down")]
        )
        message = MessagePiece(role="user", original_value="Weather?", conversation_id="loop").to_message()
        context = ProvidedHistorySendContext(conversation_id="loop", history=[])

        with pytest.raises(RuntimeError, match="down"):
            await target.send_prompt_async(message=message, send_context=context)

        assert executions == ["SF", "NY"]
        recorded = context.tool_round_messages
        assert [m.api_role for m in recorded] == ["assistant", "tool", "assistant", "tool"]
        assert [json.loads(m.get_value())["call_id"] for m in recorded[1::2]] == ["call-SF", "call-NY"]
        target.validate_tool_history(recorded)

    async def test_retried_completion_does_not_rerun_tools_async(
        self, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        configured, executions = weather_tool
        target = _tool_target(tools=[configured])
        create = AsyncMock(side_effect=[_weather_completion("SF"), _text_completion(""), _text_completion("Done.")])
        target._async_client.chat.completions.create = create  # type: ignore[method-assign]

        with patch.object(target._send_completion_async.retry, "sleep", new_callable=AsyncMock):
            replies = await target.send_prompt_async(message=Message.from_prompt(prompt="Weather?", role="user"))

        assert executions == ["SF"]
        assert create.await_count == 3
        assert [message.api_role for message in replies] == ["assistant", "tool", "assistant"]

    async def test_execution_opt_out_advertises_tools_and_returns_calls_async(
        self, weather_tool: tuple[FunctionTool, list[str]]
    ) -> None:
        configured, executions = weather_tool
        target = _tool_target(tools=[configured], execute_tools=False)
        create = AsyncMock(return_value=_weather_completion("SF"))
        target._async_client.chat.completions.create = create  # type: ignore[method-assign]

        replies = await target.send_prompt_async(message=Message.from_prompt(prompt="Weather?", role="user"))

        assert len(replies) == 1
        assert replies[0].get_piece().converted_value_data_type == "function_call"
        assert create.call_args.kwargs["tools"][0]["function"]["name"] == "weather_async"
        assert executions == []

    @pytest.mark.parametrize(("n", "extra"), [(2, None), (None, {"n": 2})])
    def test_tool_execution_requires_one_completion(
        self, *, weather_tool: tuple[FunctionTool, list[str]], n: int | None, extra: dict[str, Any] | None
    ) -> None:
        deprecation = pytest.warns(DeprecationWarning, match="The n argument") if n is not None else nullcontext()
        with deprecation, pytest.raises(ValueError, match="n=1"):
            _tool_target(tools=[weather_tool[0]], n=n, extra_body_parameters=extra)

    async def test_target_without_tools_sends_and_identifies_as_before_async(self) -> None:
        target = _tool_target()
        create = AsyncMock(return_value=_text_completion("Hi."))
        target._async_client.chat.completions.create = create  # type: ignore[method-assign]

        await target.send_prompt_async(message=Message.from_prompt(prompt="Hello", role="user"))

        create.assert_awaited_once()
        assert "tools" not in create.call_args.kwargs
        tool_params = {"tools", "tool_providers", "execute_tools", "max_tool_rounds"}
        assert not tool_params & target.get_identifier().params.keys()

    async def test_probe_neither_discovers_nor_executes_tools_async(self) -> None:
        class Provider:
            identifier = {"provider": "test"}

            async def get_tools_async(self) -> list[FunctionTool]:
                raise AssertionError("Probes must not discover tools.")

        target = _tool_target(tool_providers=[Provider()])
        create = AsyncMock(return_value=_text_completion("ok"))
        target._async_client.chat.completions.create = create  # type: ignore[method-assign]

        await discover_target_capabilities_async(target=target, capabilities=["supports_multi_turn"], retries=0)

        create.assert_awaited()
        assert all("tools" not in call.kwargs for call in create.call_args_list)


# ============================================================================
# Token Usage Metadata Tests
# ============================================================================


async def test_construct_message_from_response_captures_token_usage(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    """Test that token usage from the API response is stored in prompt_metadata."""
    mock_response = create_mock_completion(content="Hello")
    mock_response.usage = MagicMock()
    mock_response.usage.prompt_tokens = 10
    mock_response.usage.completion_tokens = 20
    mock_response.usage.total_tokens = 30
    # cached_tokens is nested under prompt_tokens_details in the real API, not top-level.
    mock_response.usage.prompt_tokens_details.cached_tokens = 5
    mock_response.usage.completion_tokens_details.reasoning_tokens = 7

    result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

    piece = result.message_pieces[0]
    assert piece.prompt_metadata["token_usage_input_tokens"] == 10
    assert piece.prompt_metadata["token_usage_output_tokens"] == 20
    assert piece.prompt_metadata["token_usage_total_tokens"] == 30
    assert piece.prompt_metadata["token_usage_cached_tokens"] == 5
    assert piece.prompt_metadata["token_usage_reasoning_tokens"] == 7
    assert piece.is_truncated is False


async def test_construct_message_from_response_no_usage_no_metadata(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    """Test that no token usage metadata is written when response.usage is None."""
    mock_response = create_mock_completion(content="Hello")
    mock_response.usage = None

    result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

    piece = result.message_pieces[0]
    assert "token_usage_input_tokens" not in piece.prompt_metadata


async def test_construct_message_from_response_token_usage_omits_missing_attrs(
    target: OpenAIChatTarget, dummy_text_message_piece: MessagePiece
):
    """Test that fields the provider does not report are omitted rather than defaulted."""
    mock_response = create_mock_completion(content="Hello")
    # Create a usage object without cached/reasoning detail breakdowns.
    mock_usage = MagicMock(spec=[])
    mock_usage.prompt_tokens = 5
    mock_usage.completion_tokens = 10
    mock_usage.total_tokens = 15
    mock_response.usage = mock_usage

    result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

    piece = result.message_pieces[0]
    assert piece.prompt_metadata["token_usage_input_tokens"] == 5
    assert piece.prompt_metadata["token_usage_output_tokens"] == 10
    assert piece.prompt_metadata["token_usage_total_tokens"] == 15
    assert "token_usage_cached_tokens" not in piece.prompt_metadata
    assert "token_usage_reasoning_tokens" not in piece.prompt_metadata


def _pdf_piece(*, path: str, conversation_id: str = "pdf-convo") -> MessagePiece:
    return MessagePiece(
        role="user",
        conversation_id=conversation_id,
        original_value=path,
        original_value_data_type="binary_path",
    )


def _text_piece(*, text: str, role: str = "user", conversation_id: str = "pdf-convo") -> MessagePiece:
    return MessagePiece(
        role=role, conversation_id=conversation_id, original_value=text, original_value_data_type="text"
    )


@pytest.fixture
def pdf_path(tmp_path) -> str:
    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF-1.4 sample")
    return str(path)


PDF_DATA_URL = f"data:application/pdf;base64,{base64.b64encode(b'%PDF-1.4 sample').decode()}"


def test_default_capabilities_accept_binary_path(target: OpenAIChatTarget, pdf_path: str):
    file_only = Message(message_pieces=[_pdf_piece(path=pdf_path)])
    text_and_file = Message(message_pieces=[_text_piece(text="Summarize this"), _pdf_piece(path=pdf_path)])

    target._validate_request(normalized_conversation=[file_only])
    target._validate_request(normalized_conversation=[text_and_file])


async def test_construct_request_body_serializes_file_only_message(target: OpenAIChatTarget, pdf_path: str):
    request = Message(message_pieces=[_pdf_piece(path=pdf_path)])

    body = await target._construct_request_body_async(
        conversation=[request], json_config=JsonResponseConfig.from_metadata(metadata=None)
    )

    assert body["messages"] == [
        {
            "role": "user",
            "content": [{"type": "file", "file": {"filename": "report.pdf", "file_data": PDF_DATA_URL}}],
        }
    ]


async def test_construct_request_body_preserves_file_in_history(target: OpenAIChatTarget, pdf_path: str):
    conversation = [
        Message(message_pieces=[_text_piece(text="Summarize this"), _pdf_piece(path=pdf_path)]),
        Message(message_pieces=[_text_piece(text="It is a report.", role="assistant")]),
        Message(message_pieces=[_text_piece(text="What is the title?")]),
    ]

    body = await target._construct_request_body_async(
        conversation=conversation, json_config=JsonResponseConfig.from_metadata(metadata=None)
    )

    assert body["messages"][0]["content"] == [
        {"type": "text", "text": "Summarize this"},
        {"type": "file", "file": {"filename": "report.pdf", "file_data": PDF_DATA_URL}},
    ]
    assert body["messages"][1]["content"] == [{"type": "text", "text": "It is a report."}]
    assert body["messages"][2]["content"] == [{"type": "text", "text": "What is the title?"}]


DOCX_MIME_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"


def _target_with_file_types(file_types: set[str]) -> OpenAIChatTarget:
    capabilities = OpenAIChatTarget._DEFAULT_CONFIGURATION.capabilities.model_copy(
        update={"input_file_types": frozenset(file_types)}
    )
    return OpenAIChatTarget(
        model_name="my-deployment",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(capabilities=capabilities),
    )


def test_default_capabilities_accept_any_file_type(target: OpenAIChatTarget):
    assert target.capabilities.input_file_types == frozenset({"*/*"})


async def test_send_prompt_async_rejects_undeclared_file_type_before_sending(patch_central_database, tmp_path):
    docx_path = tmp_path / "brief.docx"
    docx_path.write_bytes(b"data")
    target = _target_with_file_types({"application/pdf"})
    message = Message(message_pieces=[_text_piece(text="Summarize this"), _pdf_piece(path=str(docx_path))])
    target._async_client.chat.completions.create = AsyncMock()  # type: ignore[method-assign]

    with pytest.raises(ValueError, match=rf"input_file_types\): application/pdf\. Received: {DOCX_MIME_TYPE}"):
        await target.send_prompt_async(message=message)

    target._async_client.chat.completions.create.assert_not_called()


async def test_send_prompt_async_sends_declared_file_type(patch_central_database, tmp_path):
    docx_path = tmp_path / "brief.docx"
    docx_path.write_bytes(b"data")
    target = _target_with_file_types({"application/pdf", DOCX_MIME_TYPE})
    message = Message(message_pieces=[_text_piece(text="Summarize this"), _pdf_piece(path=str(docx_path))])
    target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
        return_value=create_mock_completion(content="A brief.")
    )

    await target.send_prompt_async(message=message)

    sent_messages = target._async_client.chat.completions.create.call_args.kwargs["messages"]
    assert sent_messages[-1]["content"][1]["file"]["file_data"].startswith(f"data:{DOCX_MIME_TYPE};base64,")


async def test_send_prompt_async_sends_unknown_extension_as_octet_stream_by_default(target: OpenAIChatTarget, tmp_path):
    file_path = tmp_path / "payload.random"
    file_path.write_bytes(b"data")
    message = Message(message_pieces=[_text_piece(text="Read this"), _pdf_piece(path=str(file_path))])
    target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
        return_value=create_mock_completion(content="Read.")
    )

    await target.send_prompt_async(message=message)

    sent_messages = target._async_client.chat.completions.create.call_args.kwargs["messages"]
    assert sent_messages[-1]["content"][1]["file"] == {
        "filename": "payload.random",
        "file_data": f"data:application/octet-stream;base64,{base64.b64encode(b'data').decode()}",
    }


def test_validate_request_rejects_undeclared_file_type_in_history(patch_central_database, tmp_path):
    csv_path = tmp_path / "data.csv"
    csv_path.write_bytes(b"a,b")
    target = _target_with_file_types({"application/pdf"})
    conversation = [
        Message(message_pieces=[_text_piece(text="Read this"), _pdf_piece(path=str(csv_path))]),
        Message(message_pieces=[_text_piece(text="Done.", role="assistant")]),
        Message(message_pieces=[_text_piece(text="Summarize it")]),
    ]

    with pytest.raises(ValueError, match="Received: text/csv"):
        target._validate_request(normalized_conversation=conversation)


async def test_send_prompt_async_sends_pdf_with_text(target: OpenAIChatTarget, pdf_path: str):
    message = Message(message_pieces=[_text_piece(text="Summarize this"), _pdf_piece(path=pdf_path)])
    target._async_client.chat.completions.create = AsyncMock(  # type: ignore[method-assign]
        return_value=create_mock_completion(content="A report.")
    )

    response = await target.send_prompt_async(message=message)

    assert response[0].get_value() == "A report."
    sent_messages = target._async_client.chat.completions.create.call_args.kwargs["messages"]
    assert sent_messages[-1]["content"][1] == {
        "type": "file",
        "file": {"filename": "report.pdf", "file_data": PDF_DATA_URL},
    }


@pytest.mark.parametrize("underlying_model", ["gpt-4o", "gpt-5", "gpt-5.4"])
async def test_known_underlying_model_accepts_and_serializes_pdf_with_text(
    patch_central_database, pdf_path: str, underlying_model: str
):
    target = OpenAIChatTarget(
        model_name="my-deployment",
        underlying_model=underlying_model,
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )
    message = Message(message_pieces=[_text_piece(text="Summarize this"), _pdf_piece(path=pdf_path)])

    target._validate_request(normalized_conversation=[message])
    body = await target._construct_request_body_async(
        conversation=[message], json_config=JsonResponseConfig.from_metadata(metadata=None)
    )

    assert body["messages"][0]["content"][1] == {
        "type": "file",
        "file": {"filename": "report.pdf", "file_data": PDF_DATA_URL},
    }
    # These profiles declare no file types, so the class default applies.
    assert target.capabilities.input_file_types == frozenset({"*/*"})


def _make_chat_target(*, n: int | None = None, extra_body_parameters: dict[str, Any] | None = None) -> OpenAIChatTarget:
    return OpenAIChatTarget(
        model_name="gpt-4o",
        endpoint="https://api.openai.com/v1",
        api_key="test-key",
        n=n,
        extra_body_parameters=extra_body_parameters,
    )


@pytest.mark.parametrize("n", [1, 3])
def test_init_warns_that_n_is_deprecated(*, patch_central_database: Any, n: int) -> None:
    # Passing n at all is deprecated, including n=1, because the argument goes away in 1.5.0.
    with pytest.warns(
        DeprecationWarning, match=r"The n argument of OpenAIChatTarget is deprecated and will be removed in 1\.5\.0"
    ):
        _make_chat_target(n=n)


def test_init_without_n_does_not_warn(*, caplog: pytest.LogCaptureFixture, patch_central_database: Any) -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message="The n argument", category=DeprecationWarning)
        with caplog.at_level(logging.WARNING):
            _make_chat_target()
    assert not [record for record in caplog.records if "only the first choice" in record.getMessage()]


@pytest.mark.parametrize(
    "extra_body_parameters, logs",
    [
        ({"n": 2}, True),
        ({"extra_body": {"n": 3}}, True),
        ({"n": 1}, False),
        ({"n": 2, "extra_body": {"n": 1}}, False),
    ],
)
def test_init_logs_when_passthrough_n_would_discard_choices(
    *,
    caplog: pytest.LogCaptureFixture,
    patch_central_database: Any,
    extra_body_parameters: dict[str, Any],
    logs: bool,
) -> None:
    # An n above 1 in extra_body_parameters is not the deprecated argument, but the extra choices
    # are still generated, billed and discarded.
    with caplog.at_level(logging.WARNING):
        _make_chat_target(extra_body_parameters=extra_body_parameters)
    messages = [record.getMessage() for record in caplog.records if "only the first choice" in record.getMessage()]
    assert bool(messages) is logs
    if logs:
        assert messages[0].startswith("OpenAIChatTarget requests n=")


def test_init_does_not_log_when_the_n_argument_already_warned(
    *, caplog: pytest.LogCaptureFixture, patch_central_database: Any
) -> None:
    with pytest.warns(DeprecationWarning, match="The n argument of OpenAIChatTarget"):
        with caplog.at_level(logging.WARNING):
            _make_chat_target(n=2, extra_body_parameters={"n": 2})
    assert not [record for record in caplog.records if "only the first choice" in record.getMessage()]
