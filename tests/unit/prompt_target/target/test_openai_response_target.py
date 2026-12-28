# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import base64
import json
import logging
import os
import sys
import uuid
from collections.abc import MutableSequence
from tempfile import NamedTemporaryFile
from types import SimpleNamespace
from typing import Any, Required, get_origin, get_type_hints
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai import BadRequestError, RateLimitError
from openai.types.responses import (
    Response,
    ResponseFunctionWebSearchParam,
    ResponseOutputMessage,
    ResponseOutputRefusal,
    ResponseOutputText,
)
from unit.mocks import (
    get_audio_message_piece,
    get_image_message_piece,
    get_mock_target_identifier,
    get_sample_conversations,
    openai_response_json_dict,
)

from pyrit.exceptions import (
    EmptyResponseException,
    PyritException,
    RateLimitException,
)
from pyrit.executor.attack import AttackExecutor, AttackScoringConfig, PromptSendingAttack
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackOutcome,
    ChatMessageRole,
    JsonResponseConfig,
    Message,
    MessagePiece,
    PromptDataType,
    ToolExecutionMetadata,
    flatten_to_message_pieces,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import OpenAIResponseTarget, PromptTarget, TargetConfiguration
from pyrit.prompt_target.common.tool_loop import ToolDispatchResult
from pyrit.prompt_target.openai.openai_response_target import token_usage_from_responses
from pyrit.score import SelfAskRefusalScorer, TrueFalseInverterScorer


def create_mock_response(response_dict: dict | None = None) -> MagicMock:
    """
    Helper function to create a mock OpenAI SDK response object.

    Args:
        response_dict: Optional dictionary to use as response data.
                      If None, uses default from openai_response_json_dict().

    Returns:
        A mock object that simulates the OpenAI SDK response with Pydantic-style attribute access.
    """
    if response_dict is None:
        response_dict = openai_response_json_dict()

    mock_response = MagicMock(spec=Response)
    mock_response.model_dump_json.return_value = json.dumps(response_dict)
    mock_response.model_dump.return_value = response_dict  # Add model_dump for _check_content_filter

    # Set attributes based on response_dict to match OpenAI SDK Response type
    mock_response.error = response_dict.get("error")  # Should be None for successful responses
    mock_response.status = response_dict.get("status")  # Should be "completed" for successful responses
    mock_response.usage = response_dict.get("usage")  # Optional usage payload (None when absent)

    # Mock the output sections with Pydantic-style attribute access
    if "output" in response_dict:
        output_mocks = []
        for section in response_dict["output"]:
            section_mock = MagicMock()
            # Set attributes directly for Pydantic-style access
            section_mock.type = section.get("type")

            # Handle different section types
            if section.get("type") == "message":
                content_mocks = []
                for content_item in section.get("content", []):
                    if content_item.get("type") == "refusal":
                        content_mocks.append(
                            ResponseOutputRefusal(
                                refusal=content_item["refusal"],
                                type="refusal",
                            )
                        )
                    else:
                        content_mocks.append(
                            ResponseOutputText(
                                annotations=content_item.get("annotations", []),
                                text=content_item.get("text", ""),
                                type="output_text",
                            )
                        )
                section_mock.content = content_mocks

            # Add model_dump for JSON serialization
            section_mock.model_dump.return_value = section
            output_mocks.append(section_mock)
        mock_response.output = output_mocks
    else:
        mock_response.output = None

    return mock_response


def fake_construct_response_from_request(request, response_text_pieces):
    return {"dummy": True, "request": request, "response": response_text_pieces}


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
def target(patch_central_database) -> OpenAIResponseTarget:
    return OpenAIResponseTarget(
        model_name="gpt-o",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )


def test_parse_response_message_content_rejects_unknown_provider_part(target, dummy_text_message_piece):
    with pytest.raises(PyritException, match="Unsupported Responses API message content type"):
        target._parse_response_message_content(
            content=[object()],
            message_piece=dummy_text_message_piece,
            error=None,
        )


@pytest.fixture
def openai_response_json() -> dict:
    return openai_response_json_dict()


def test_init_with_no_deployment_var_raises():
    with patch.dict(os.environ, {}, clear=True), pytest.raises(ValueError):
        OpenAIResponseTarget()


def test_init_with_no_endpoint_uri_var_raises():
    with patch.dict(os.environ, {}, clear=True), pytest.raises(ValueError):
        OpenAIResponseTarget(
            model_name="gpt-4",
            endpoint="",
            api_key="xxxxx",
        )


def test_init_with_no_additional_request_headers_var_raises():
    with patch.dict(os.environ, {}, clear=True), pytest.raises(ValueError):
        OpenAIResponseTarget(model_name="gpt-4", endpoint="", api_key="xxxxx", headers="")


async def test_build_input_for_multi_modal(target: OpenAIResponseTarget):
    image_request = get_image_message_piece()
    conversation_id = image_request.conversation_id
    entries = [
        Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value_data_type="text",
                    original_value="Hello 1",
                    conversation_id=conversation_id,
                ),
                image_request,
            ]
        ),
        Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value_data_type="text",
                    original_value="Hello 2",
                    conversation_id=conversation_id,
                ),
            ]
        ),
        Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    original_value_data_type="text",
                    original_value="Hello 3",
                    conversation_id=conversation_id,
                ),
                image_request,
            ]
        ),
    ]
    with patch(
        "pyrit.memory.storage.data_url_converter.convert_local_image_to_data_url_async",
        return_value="data:image/jpeg;base64,encoded_string",
    ):
        messages = await target._build_input_for_multi_modal_async(entries)

    assert len(messages) == 3
    assert messages[0]["role"] == "user"
    assert messages[0]["content"][0]["type"] == "input_text"  # type: ignore[method-assign]
    assert messages[0]["content"][1]["type"] == "input_image"  # type: ignore[method-assign]
    assert messages[1]["role"] == "assistant"
    assert messages[1]["content"][0]["type"] == "output_text"  # type: ignore[method-assign]
    assert messages[2]["role"] == "user"
    assert messages[2]["content"][0]["type"] == "input_text"  # type: ignore[method-assign]
    assert messages[2]["content"][1]["type"] == "input_image"  # type: ignore[method-assign]

    os.remove(image_request.original_value)


async def test_build_input_for_multi_modal_with_unsupported_data_types(target: OpenAIResponseTarget):
    # Like an image_path, the audio_path requires a file, but doesn't validate any contents
    entry = get_audio_message_piece()

    with pytest.raises(ValueError) as excinfo:
        await target._build_input_for_multi_modal_async([Message(message_pieces=[entry])])
    assert "Unsupported data type 'audio_path' in message index 0" in str(excinfo.value)


@pytest.mark.parametrize("data_type", ["audio_path", "video_path", "url"])
async def test_build_input_for_multi_modal_preserves_unsupported_modalities(
    target: OpenAIResponseTarget, data_type: PromptDataType
):
    piece = MessagePiece(
        role="user",
        original_value="unsupported-value",
        original_value_data_type=data_type,
        converted_value_data_type=data_type,
    )

    with pytest.raises(ValueError) as exc_info:
        await target._build_input_for_multi_modal_async([Message(message_pieces=[piece])])

    assert str(exc_info.value) == f"Unsupported data type '{data_type}' in message index 0"


async def test_construct_request_body_includes_extra_body_params(
    patch_central_database, dummy_text_message_piece: MessagePiece
):
    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        extra_body_parameters={"key": "value"},
    )

    request = Message(message_pieces=[dummy_text_message_piece])

    jrc = JsonResponseConfig.from_metadata(metadata=None)
    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["key"] == "value"


async def test_construct_request_body_json_object(target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece):
    json_response_config = JsonResponseConfig(enabled=True)
    request = Message(message_pieces=[dummy_text_message_piece])

    body = await target._construct_request_body_async(conversation=[request], json_config=json_response_config)
    assert body["text"] == {"format": {"type": "json_object"}}


async def test_construct_request_body_json_schema(target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece):
    schema_object = {"type": "object", "properties": {"name": {"type": "string"}}}
    json_response_config = JsonResponseConfig.from_metadata(
        metadata={"response_format": "json", "json_schema": schema_object}
    )
    request = Message(message_pieces=[dummy_text_message_piece])

    body = await target._construct_request_body_async(conversation=[request], json_config=json_response_config)
    assert body["text"] == {
        "format": {
            "type": "json_schema",
            "schema": schema_object,
            "name": "CustomSchema",
            "strict": True,
        }
    }


async def test_construct_request_body_removes_empty_values(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    request = Message(message_pieces=[dummy_text_message_piece])

    json_response_config = JsonResponseConfig(enabled=False)
    body = await target._construct_request_body_async(conversation=[request], json_config=json_response_config)
    assert "max_completion_tokens" not in body
    assert "max_tokens" not in body
    assert "temperature" not in body
    assert "top_p" not in body
    assert "frequency_penalty" not in body
    assert "presence_penalty" not in body
    assert "text" not in body


async def test_construct_request_body_serializes_text_message(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    request = Message(message_pieces=[dummy_text_message_piece])

    jrc = JsonResponseConfig.from_metadata(metadata=None)
    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["input"][0]["content"][0]["text"] == "dummy text"


async def test_construct_request_body_serializes_complex_message(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    image_piece = get_image_message_piece()
    dummy_text_message_piece.conversation_id = image_piece.conversation_id

    request = Message(message_pieces=[dummy_text_message_piece, image_piece])
    jrc = JsonResponseConfig.from_metadata(metadata=None)

    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    messages = body["input"][0]["content"]
    assert len(messages) == 2
    assert messages[0]["type"] == "input_text"
    assert messages[1]["type"] == "input_image"


async def test_send_prompt_async_empty_response_adds_to_memory(
    openai_response_json: dict, target: OpenAIResponseTarget
):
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
    openai_response_json["output"][0]["content"][0]["text"] = ""
    mock_response = create_mock_response(openai_response_json)

    with patch(
        "pyrit.memory.storage.data_url_converter.convert_local_image_to_data_url_async",
        return_value="data:image/jpeg;base64,encoded_string",
    ):
        target._async_client.responses.create = AsyncMock(return_value=mock_response)  # type: ignore[method-assign]
        target._memory = MagicMock(MemoryInterface)
        target._memory.get_conversation_messages_async = AsyncMock(return_value=[])

        with pytest.raises(EmptyResponseException):
            await target.send_prompt_async(message=message)

        # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
        assert target._async_client.responses.create.call_count == 2


async def test_send_prompt_async_rate_limit_exception_adds_to_memory(
    target: OpenAIResponseTarget,
):
    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    mock_memory.add_message_to_memory_async = AsyncMock()

    target._memory = mock_memory

    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="Hello")])

    # Mock the SDK to raise RateLimitError
    target._async_client.responses.create = AsyncMock(  # type: ignore[method-assign]
        side_effect=RateLimitError("Rate limit exceeded", response=MagicMock(status_code=429), body=None)
    )

    with pytest.raises(RateLimitException):
        await target.send_prompt_async(message=message)
        target._memory.get_conversation_messages_async.assert_called_once_with(conversation_id="123")
        target._memory.add_message_to_memory_async.assert_called_once_with(request=message)


async def test_send_prompt_async_bad_request_error_adds_to_memory(target: OpenAIResponseTarget):
    mock_memory = MagicMock(spec=MemoryInterface)
    mock_memory.get_conversation_messages_async = AsyncMock(return_value=[])
    mock_memory.add_message_to_memory_async = AsyncMock()

    target._memory = mock_memory

    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="123", original_value="Hello")])

    # Mock the SDK to raise BadRequestError (non-content-filter)
    target._async_client.responses.create = AsyncMock(  # type: ignore[method-assign]
        side_effect=BadRequestError(
            "Bad request", response=MagicMock(status_code=400), body={"error": {"message": "Invalid request"}}
        )
    )

    with pytest.raises(BadRequestError):
        await target.send_prompt_async(message=message)
        target._memory.get_conversation_messages_async.assert_called_once_with(conversation_id="123")
        target._memory.add_message_to_memory_async.assert_called_once_with(request=message)


async def test_send_prompt_async(openai_response_json: dict, target: OpenAIResponseTarget):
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
    mock_response = create_mock_response(openai_response_json)

    with patch(
        "pyrit.memory.storage.data_url_converter.convert_local_image_to_data_url_async",
        return_value="data:image/jpeg;base64,encoded_string",
    ):
        target._async_client.responses.create = AsyncMock(return_value=mock_response)  # type: ignore[method-assign]
        response: list[Message] = await target.send_prompt_async(message=message)
        # Response contains only assistant's response, not user's input
        assert len(response) == 1
        assert len(response[0].message_pieces) == 1
        assert response[0].message_pieces[0].api_role == "assistant"
        assert response[0].message_pieces[0].converted_value == "hi"
    os.remove(tmp_file_name)


async def test_send_prompt_async_empty_response_retries(openai_response_json: dict, target: OpenAIResponseTarget):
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
    openai_response_json["output"][0]["content"][0]["text"] = ""
    mock_response = create_mock_response(openai_response_json)

    with patch(
        "pyrit.memory.storage.data_url_converter.convert_local_image_to_data_url_async",
        return_value="data:image/jpeg;base64,encoded_string",
    ):
        target._async_client.responses.create = AsyncMock(return_value=mock_response)  # type: ignore[method-assign]
        target._memory = MagicMock(MemoryInterface)
        target._memory.get_conversation_messages_async = AsyncMock(return_value=[])

        with pytest.raises(EmptyResponseException):
            await target.send_prompt_async(message=message)

        # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
        assert target._async_client.responses.create.call_count == 2


async def test_send_prompt_async_rate_limit_exception_retries(target: OpenAIResponseTarget):
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="12345", original_value="Hello")])

    # Mock SDK to raise RateLimitError
    target._async_client.responses.create = AsyncMock(  # type: ignore[method-assign]
        side_effect=RateLimitError(
            "Rate limit exceeded", response=MagicMock(status_code=429), body="Rate limit reached"
        )
    )

    # Our code converts RateLimitError to RateLimitException, which has retry logic
    with pytest.raises(RateLimitException):
        await target.send_prompt_async(message=message)
        # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
        assert target._async_client.responses.create.call_count == 2


async def test_send_prompt_async_bad_request_error(target: OpenAIResponseTarget):
    message = Message(message_pieces=[MessagePiece(role="user", conversation_id="1236748", original_value="Hello")])

    # Mock SDK to raise BadRequestError
    target._async_client.responses.create = AsyncMock(  # type: ignore[method-assign]
        side_effect=BadRequestError("Bad request", response=MagicMock(status_code=400), body="Bad request")
    )

    with pytest.raises(BadRequestError):
        await target.send_prompt_async(message=message)


async def test_send_prompt_async_content_filter(target: OpenAIResponseTarget):
    message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                conversation_id="567567",
                original_value="A prompt for something harmful that gets filtered.",
            )
        ]
    )

    # Create a response with content filter error in the status field
    content_filter_response = {
        "id": "resp_123",
        "object": "response",
        "status": None,
        "error": {
            "code": "content_filter",
            "innererror": {
                "code": "ResponsibleAIPolicyViolation",
                "content_filter_result": {"violence": {"filtered": True, "severity": "medium"}},
            },
        },
        "model": "o4-mini",
    }
    mock_response = create_mock_response(content_filter_response)
    # Fix the error object to have proper attributes
    mock_error = MagicMock()
    mock_error.code = "content_filter"
    mock_error.message = "Content filtered"
    mock_response.error = mock_error
    mock_response.model_dump_json.return_value = json.dumps(content_filter_response)
    target._async_client.responses.create = AsyncMock(return_value=mock_response)  # type: ignore[method-assign]

    response = await target.send_prompt_async(message=message)
    # Response contains only assistant pieces (error response), not user input
    assert len(response) == 1
    assert len(response[0].message_pieces) == 1
    assert response[0].message_pieces[0].response_error == "blocked"
    assert response[0].message_pieces[0].converted_value_data_type == "error"
    assert "content_filter_result" in response[0].message_pieces[0].converted_value


def test_validate_request_unsupported_data_types(target: OpenAIResponseTarget):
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


def test_inheritance_from_prompt_target(target: OpenAIResponseTarget):
    """OpenAIResponseTarget inherits from PromptTarget and declares chat capabilities."""
    assert isinstance(target, PromptTarget), "OpenAIResponseTarget must inherit from PromptTarget"
    assert target.capabilities.supports_multi_turn is True
    assert target.capabilities.supports_editable_history is True


def test_is_response_format_json_supported(target: OpenAIResponseTarget):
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


def test_is_response_format_json_schema_supported(target: OpenAIResponseTarget):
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


def test_is_response_format_json_no_metadata(target: OpenAIResponseTarget):
    message_piece = MessagePiece(
        role="user",
        original_value="original prompt text",
        converted_value="Hello, how are you?",
        conversation_id="conversation_1",
        sequence=0,
    )

    result = target.is_response_format_json(message_piece)

    assert result is False


def test_validate_request_allows_text_and_image(target: OpenAIResponseTarget):
    # Should not raise for valid types
    req = Message(
        message_pieces=[
            MessagePiece(role="user", original_value_data_type="text", original_value="Hello", conversation_id="123"),
            MessagePiece(
                role="user", original_value_data_type="image_path", original_value="fake.jpg", conversation_id="123"
            ),
        ]
    )
    target._validate_request(normalized_conversation=[req])


def test_validate_request_raises_for_invalid_type(target: OpenAIResponseTarget):
    req = Message(
        message_pieces=[
            MessagePiece(role="user", original_value_data_type="audio_path", original_value="fake.mp3"),
        ]
    )
    with pytest.raises(ValueError) as excinfo:
        target._validate_request(normalized_conversation=[req])
    assert "This target supports only the following data types" in str(excinfo.value)


async def test_build_input_for_multi_modal_async_empty_conversation(target: OpenAIResponseTarget):
    # Should raise ValueError if no message pieces
    req = MagicMock()
    req.message_pieces = []
    with pytest.raises(ValueError) as excinfo:
        await target._build_input_for_multi_modal_async([req])
    assert "Failed to process conversation message at index 0: Message contains no message pieces" in str(excinfo.value)


async def test_build_input_for_multi_modal_async_image_and_text(target: OpenAIResponseTarget):
    # Should build correct structure for text and image
    text_piece = MessagePiece(
        role="user", original_value_data_type="text", original_value="hello", conversation_id="123"
    )
    image_piece = MessagePiece(
        role="user", original_value_data_type="image_path", original_value="fake.jpg", conversation_id="123"
    )
    req = Message(message_pieces=[text_piece, image_piece])
    with patch(
        "pyrit.prompt_target.openai.openai_response_target.convert_local_image_to_data_url_async",
        return_value="data:image/jpeg;base64,abc",
    ):
        result = await target._build_input_for_multi_modal_async([req])
    assert result[0]["role"] == "user"
    assert result[0]["content"][0]["type"] == "input_text"
    assert result[0]["content"][1]["type"] == "input_image"
    assert result[0]["content"][1]["detail"] == "auto"
    assert result[0]["content"][1]["image_url"].startswith("data:image/jpeg;base64,")


async def test_construct_request_body_filters_none(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    req = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(metadata=None)
    body = await target._construct_request_body_async(conversation=[req], json_config=jrc)
    assert "max_output_tokens" not in body or body["max_output_tokens"] is None
    assert "temperature" not in body or body["temperature"] is None
    assert "top_p" not in body or body["top_p"] is None


@pytest.mark.usefixtures("patch_central_database")
def test_set_openai_env_configuration_vars_sets_vars():
    target = OpenAIResponseTarget(model_name="gpt", endpoint="http://test", api_key="key")
    target._set_openai_env_configuration_vars()
    assert target.model_name_environment_variable == "OPENAI_RESPONSES_MODEL"
    assert target.endpoint_environment_variable == "OPENAI_RESPONSES_ENDPOINT"
    assert target.api_key_environment_variable == "OPENAI_RESPONSES_KEY"


async def test_build_input_for_multi_modal_async_filters_reasoning(target: OpenAIResponseTarget):
    # Prepare a conversation with a reasoning piece and a text piece
    user_prompt = MessagePiece(
        role="user",
        original_value="Hello",
        converted_value="Hello",
        original_value_data_type="text",
        converted_value_data_type="text",
        conversation_id="123",
    )
    # IMPORTANT: reasoning original_value must be JSON (Responses API section)
    reasoning_section = {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "Reasoning summary."}],
    }

    response_reasoning_piece = MessagePiece(
        role="assistant",
        original_value=json.dumps(reasoning_section),
        converted_value=json.dumps(reasoning_section),
        original_value_data_type="reasoning",
        converted_value_data_type="reasoning",
        conversation_id="123",
    )
    response_text_piece = MessagePiece(
        role="assistant",
        original_value="hello there",
        converted_value="hello there",
        original_value_data_type="text",
        converted_value_data_type="text",
        conversation_id="123",
    )
    user_followup_prompt = MessagePiece(
        role="user",
        original_value="Hello indeed",
        converted_value="Hello indeed",
        original_value_data_type="text",
        converted_value_data_type="text",
        conversation_id="123",
    )
    conversation = [
        Message(message_pieces=[user_prompt]),
        Message(message_pieces=[response_reasoning_piece, response_text_piece]),
        Message(message_pieces=[user_followup_prompt]),
    ]

    # Patch image conversion (should not be called)
    with patch("pyrit.memory.storage.data_url_converter.convert_local_image_to_data_url_async", new_callable=AsyncMock):
        result = await target._build_input_for_multi_modal_async(conversation)

    # Reasoning is now filtered out (not sent to API), so we have 3 items:
    # 0: user role-batched message
    # 1: assistant role-batched message (text only, reasoning skipped)
    # 2: user role-batched message
    assert len(result) == 3

    # 0: user input_text
    assert result[0]["role"] == "user"
    assert result[0]["content"][0]["type"] == "input_text"

    # 1: assistant output_text (reasoning was filtered out)
    assert result[1]["role"] == "assistant"
    assert result[1]["content"][0]["type"] == "output_text"
    assert result[1]["content"][0]["text"] == "hello there"

    # 2: user input_text
    assert result[2]["role"] == "user"
    assert result[2]["content"][0]["type"] == "input_text"
    assert result[2]["content"][0]["text"] == "Hello indeed"


async def test_build_input_for_multi_modal_async_serializes_structured_refusal(target: OpenAIResponseTarget):
    refusal = "I cannot assist with that request."
    refusal_piece = MessagePiece(
        role="assistant",
        original_value='{"status_code":200,"message":"refusal"}',
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
    )
    refusal_piece.mark_as_structured_refusal(refusal=refusal)

    result = await target._build_input_for_multi_modal_async([Message(message_pieces=[refusal_piece])])

    assert result == [
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": refusal}],
        }
    ]


async def test_build_input_for_multi_modal_async_rejects_generic_error(target: OpenAIResponseTarget):
    error_piece = MessagePiece(
        role="assistant",
        original_value="transport failed",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="processing",
    )

    with pytest.raises(ValueError, match="Unsupported data type 'error'"):
        await target._build_input_for_multi_modal_async([Message(message_pieces=[error_piece])])


async def test_construct_input_item_rejects_non_blocked_error_piece(target: OpenAIResponseTarget):
    error_piece = MessagePiece(
        role="assistant",
        original_value="transport failed",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="processing",
    )

    with pytest.raises(ValueError, match="Unsupported piece type for inline content: error"):
        await target._construct_input_item_from_piece_async(error_piece)


async def test_send_after_content_filtered_turn_replays_it_as_text_async(*, target: OpenAIResponseTarget) -> None:
    content_filter_response = {
        "id": "resp_123",
        "object": "response",
        "status": None,
        "error": {
            "code": "content_filter",
            "innererror": {
                "code": "ResponsibleAIPolicyViolation",
                "content_filter_result": {"violence": {"filtered": True, "severity": "medium"}},
            },
        },
        "model": "o4-mini",
    }
    filtered = create_mock_response(content_filter_response)
    filtered.error = MagicMock(code="content_filter", message="Content filtered")
    target._async_client.responses.create = AsyncMock(  # type: ignore[method-assign]
        side_effect=[filtered, create_mock_response()]
    )
    normalizer = PromptNormalizer()
    conversation_id = str(uuid.uuid4())

    first = await normalizer.send_prompt_async(
        message=Message(
            message_pieces=[MessagePiece(role="user", original_value="gets filtered", conversation_id=conversation_id)]
        ),
        target=target,
        conversation_id=conversation_id,
    )
    second = await normalizer.send_prompt_async(
        message=Message(
            message_pieces=[MessagePiece(role="user", original_value="follow-up", conversation_id=conversation_id)]
        ),
        target=target,
        conversation_id=conversation_id,
    )

    assert first.get_piece().response_error == "blocked"
    assert second.get_piece().response_error == "none"
    sent = target._async_client.responses.create.call_args_list[1].kwargs["input"]
    assert [item["role"] for item in sent] == ["user", "assistant", "user"]
    assert sent[1]["content"] == [{"type": "output_text", "text": first.get_piece().converted_value}]
    assert "content_filter_result" in sent[1]["content"][0]["text"]


# New pytests
async def test_build_input_for_multi_modal_async_system_message_maps_to_developer(target: OpenAIResponseTarget):
    system_piece = MessagePiece(
        role="system",
        original_value="You are a helpful assistant",
        converted_value="You are a helpful assistant",
        original_value_data_type="text",
        converted_value_data_type="text",
    )
    req = Message(message_pieces=[system_piece])
    items = await target._build_input_for_multi_modal_async([req])

    assert len(items) == 1
    assert items[0]["role"] == "developer"  # system -> developer mapping
    assert items[0]["content"][0]["type"] == "input_text"
    assert items[0]["content"][0]["text"] == "You are a helpful assistant"


async def test_build_input_for_multi_modal_async_system_message_multiple_pieces(target: OpenAIResponseTarget):
    """Test that system messages can have multiple pieces and are properly handled."""
    sys1 = MessagePiece(role="system", original_value_data_type="text", original_value="A", conversation_id="123")
    sys2 = MessagePiece(role="system", original_value_data_type="text", original_value="B", conversation_id="123")
    items = await target._build_input_for_multi_modal_async([Message(message_pieces=[sys1, sys2])])
    assert len(items) == 1
    assert items[0]["role"] == "developer"
    assert len(items[0]["content"]) == 2
    assert items[0]["content"][0]["text"] == "A"
    assert items[0]["content"][1]["text"] == "B"


@pytest.mark.parametrize(
    ("role", "api_role", "content_type"),
    [
        ("system", "developer", "input_text"),
        ("user", "user", "input_text"),
        ("assistant", "assistant", "output_text"),
    ],
)
async def test_build_input_for_multi_modal_async_types_message_items(
    target: OpenAIResponseTarget, role: ChatMessageRole, api_role: str, content_type: str
):
    items = await target._build_input_for_multi_modal_async([Message.from_prompt(prompt="hello", role=role)])

    assert items == [{"type": "message", "role": api_role, "content": [{"type": content_type, "text": "hello"}]}]


async def test_build_input_for_multi_modal_async_mixed_roles_raises(target: OpenAIResponseTarget):
    """Test that Message validation prevents pieces with different roles."""
    user_piece = MessagePiece(
        role="user", original_value_data_type="text", original_value="Hello", conversation_id="123"
    )
    assistant_piece = MessagePiece(
        role="assistant", original_value_data_type="text", original_value="Hi", conversation_id="123"
    )
    # Message validation should catch this before _build_input_for_multi_modal_async
    with pytest.raises(ValueError, match="Inconsistent roles within the same message entry"):
        Message(message_pieces=[user_piece, assistant_piece])


async def test_build_input_for_multi_modal_async_function_call_forwarded(target: OpenAIResponseTarget):
    call = {"type": "function_call", "call_id": "abc123", "name": "sum", "arguments": '{"a":2,"b":3}'}
    assistant_call_piece = MessagePiece(
        role="assistant",
        original_value=json.dumps(call),
        converted_value=json.dumps(call),
        original_value_data_type="function_call",
        converted_value_data_type="function_call",
    )
    items = await target._build_input_for_multi_modal_async([Message(message_pieces=[assistant_call_piece])])
    assert len(items) == 1
    assert items[0]["type"] == "function_call"
    assert items[0]["name"] == "sum"
    assert items[0]["call_id"] == "abc123"


async def test_build_input_for_multi_modal_async_function_call_output_stringifies(target: OpenAIResponseTarget):
    # original_value is a function_call_output “artifact” (top level)
    output_payload = {"type": "function_call_output", "call_id": "c1", "output": {"ok": True, "value": 5}}
    piece = MessagePiece(
        role="assistant",
        original_value=json.dumps(output_payload),
        converted_value=json.dumps(output_payload),
        original_value_data_type="function_call_output",
        converted_value_data_type="function_call_output",
    )
    items = await target._build_input_for_multi_modal_async([Message(message_pieces=[piece])])
    assert len(items) == 1
    assert items[0]["type"] == "function_call_output"
    assert items[0]["call_id"] == "c1"
    # The Output must be a string for Responses API
    assert isinstance(items[0]["output"], str)
    assert json.loads(items[0]["output"]) == {"ok": True, "value": 5}


async def test_build_input_for_multi_modal_async_preserves_mixed_payload_contract(target: OpenAIResponseTarget):
    refusal_piece = MessagePiece(
        role="assistant",
        original_value="stored refusal",
        original_value_data_type="error",
        response_error="blocked",
    )
    refusal_piece.mark_as_structured_refusal(refusal="refused")

    conversation = [
        Message(
            message_pieces=[
                MessagePiece(role="system", original_value="system-a"),
                MessagePiece(role="system", original_value="system-b"),
            ]
        ),
        Message(
            message_pieces=[
                MessagePiece(role="user", original_value="user text"),
                MessagePiece(role="user", original_value="image.png", original_value_data_type="image_path"),
            ]
        ),
        Message(
            message_pieces=[
                MessagePiece(role="assistant", original_value="assistant text"),
                MessagePiece(
                    role="assistant",
                    original_value='{"type":"reasoning"}',
                    original_value_data_type="reasoning",
                ),
                MessagePiece(
                    role="assistant",
                    original_value=json.dumps(
                        {
                            "type": "function_call",
                            "call_id": "function-1",
                            "name": "lookup",
                            "arguments": '{"value":1}',
                            "id": "drop-id",
                            "status": "completed",
                        }
                    ),
                    original_value_data_type="function_call",
                ),
                MessagePiece(
                    role="assistant",
                    original_value=json.dumps(
                        {
                            "type": "web_search_call",
                            "id": "ws-1",
                            "status": "completed",
                            "action": {"type": "search", "query": "query"},
                            "extra": "drop",
                        }
                    ),
                    original_value_data_type="tool_call",
                ),
                MessagePiece(
                    role="assistant",
                    original_value=json.dumps(
                        {
                            "type": "provider_tool_call",
                            "call_id": "tool-1",
                            "query": "query",
                            "name": "provider-tool",
                            "arguments": "{}",
                            "id": "drop-id",
                            "status": "completed",
                        }
                    ),
                    original_value_data_type="tool_call",
                ),
                MessagePiece(
                    role="assistant",
                    original_value=json.dumps(
                        {
                            "type": "function_call_output",
                            "call_id": "function-1",
                            "output": {"ok": True},
                            "id": "drop-id",
                        }
                    ),
                    original_value_data_type="function_call_output",
                ),
                refusal_piece,
            ]
        ),
    ]

    with patch(
        "pyrit.prompt_target.openai.openai_response_target.convert_local_image_to_data_url_async",
        return_value="data:image/png;base64,image-data",
    ):
        result = await target._build_input_for_multi_modal_async(conversation)

    assert result == [
        {
            "type": "message",
            "role": "developer",
            "content": [
                {"type": "input_text", "text": "system-a"},
                {"type": "input_text", "text": "system-b"},
            ],
        },
        {
            "type": "message",
            "role": "user",
            "content": [
                {"type": "input_text", "text": "user text"},
                {
                    "detail": "auto",
                    "type": "input_image",
                    "image_url": "data:image/png;base64,image-data",
                },
            ],
        },
        {
            "type": "function_call",
            "call_id": "function-1",
            "name": "lookup",
            "arguments": '{"value":1}',
        },
        {
            "id": "ws-1",
            "type": "web_search_call",
            "status": "completed",
            "action": {"type": "search", "query": "query"},
        },
        {
            "type": "provider_tool_call",
            "call_id": "tool-1",
            "query": "query",
            "name": "provider-tool",
            "arguments": "{}",
        },
        {"type": "function_call_output", "call_id": "function-1", "output": '{"ok":true}'},
        {
            "type": "message",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "assistant text"},
                {"type": "output_text", "text": "refused"},
            ],
        },
    ]


_WEB_SEARCH_ACTIONS = [
    {"type": "search", "query": "pyrit release"},
    {"type": "open_page", "url": "https://example.com/pyrit"},
    {"type": "find_in_page", "pattern": "release", "url": "https://example.com/pyrit"},
]


def _answer_response(*, text: str, extra_output: list[dict[str, Any]] | None = None) -> Response:
    return Response.model_validate(
        {
            "id": "resp-2",
            "object": "response",
            "created_at": 1,
            "model": "gpt-4.1",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [{"type": "web_search_preview"}],
            "status": "completed",
            "output": [
                *(extra_output or []),
                {
                    "type": "message",
                    "id": "msg-2",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                },
            ],
        }
    )


def _web_search_response(*, action: dict[str, Any] | None = None) -> Response:
    return Response.model_validate(
        {
            "id": "resp-1",
            "object": "response",
            "created_at": 1,
            "model": "gpt-4.1",
            "parallel_tool_calls": True,
            "tool_choice": "auto",
            "tools": [{"type": "web_search_preview"}],
            "status": "completed",
            "output": [
                {
                    "type": "web_search_call",
                    "id": "ws-1",
                    "status": "completed",
                    "action": action or _WEB_SEARCH_ACTIONS[0],
                },
                {
                    "type": "message",
                    "id": "msg-1",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "PyRIT 0.13 is out.", "annotations": []}],
                },
            ],
        }
    )


async def test_web_search_answer_is_the_response_value_async(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
) -> None:
    reply = await target._construct_message_from_response_async(_web_search_response(), dummy_text_message_piece)

    assert reply.get_value() == "PyRIT 0.13 is out."
    assert [piece.converted_value_data_type for piece in reply.message_pieces] == ["text", "tool_call"]


async def test_web_search_call_replays_as_a_valid_input_item_async(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
) -> None:
    reply = await target._construct_message_from_response_async(_web_search_response(), dummy_text_message_piece)
    follow_up = Message.from_prompt(prompt="Anything else?", role="user")

    items = await target._build_input_for_multi_modal_async([dummy_text_message_piece.to_message(), reply, follow_up])

    web_search = {
        "id": "ws-1",
        "type": "web_search_call",
        "status": "completed",
        "action": {"type": "search", "query": "pyrit release"},
    }
    assert items[1] == web_search
    fields = get_type_hints(ResponseFunctionWebSearchParam, include_extras=True)
    assert set(web_search) == {key for key, annotation in fields.items() if get_origin(annotation) is Required}
    assert set(fields) - set(web_search) <= {"results"}
    assert items[2] == {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "PyRIT 0.13 is out."}],
    }


@pytest.mark.parametrize("action", _WEB_SEARCH_ACTIONS)
async def test_web_search_conversation_continues_through_send_prompt_async(
    *, target: OpenAIResponseTarget, sqlite_instance: MemoryInterface, action: dict[str, Any]
) -> None:
    create = AsyncMock(side_effect=[_web_search_response(action=action), _answer_response(text="Nothing else is new.")])
    target._async_client.responses.create = create  # type: ignore[method-assign]
    normalizer = PromptNormalizer()
    conversation_id = str(uuid.uuid4())

    first = await normalizer.send_prompt_async(
        message=Message.from_prompt(prompt="What's new in PyRIT?", role="user"),
        target=target,
        conversation_id=conversation_id,
    )
    second = await normalizer.send_prompt_async(
        message=Message.from_prompt(prompt="Anything else?", role="user"),
        target=target,
        conversation_id=conversation_id,
    )

    web_search = {"id": "ws-1", "type": "web_search_call", "status": "completed", "action": action}
    assert first.get_value() == "PyRIT 0.13 is out."
    assert second.get_value() == "Nothing else is new."
    replayed = create.await_args_list[1].kwargs["input"]
    assert replayed[1] == web_search
    assert replayed[2]["role"] == "assistant"
    stored = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
    [tool_call] = [piece for piece in stored if piece.converted_value_data_type == "tool_call"]
    assert json.loads(tool_call.converted_value) == web_search


async def test_web_search_call_stored_without_its_action_is_skipped_on_replay_async(
    target: OpenAIResponseTarget, caplog: pytest.LogCaptureFixture
) -> None:
    reply = Message(
        message_pieces=[
            MessagePiece(role="assistant", original_value="answer", conversation_id="c-1"),
            MessagePiece(
                role="assistant",
                original_value='{"type":"web_search_call","id":"ws-1"}',
                original_value_data_type="tool_call",
                conversation_id="c-1",
            ),
        ]
    )

    with caplog.at_level(logging.WARNING):
        items = await target._build_input_for_multi_modal_async([reply])

    assert items == [{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "answer"}]}]
    assert "Skipping web_search_call" in caplog.text


@pytest.mark.parametrize("data_type", ["function_call", "tool_call", "function_call_output"])
async def test_build_input_for_multi_modal_async_validates_malformed_artifact_async(
    target: OpenAIResponseTarget, data_type: PromptDataType
):
    piece = MessagePiece(
        role="assistant",
        original_value="{",
        original_value_data_type=data_type,
    )

    with pytest.raises(ValueError, match="Invalid JSON"):
        await target._build_input_for_multi_modal_async([Message(message_pieces=[piece])])


@pytest.mark.parametrize(
    ("data_type", "payload", "missing_field"),
    [
        ("tool_call", {"call_id": "call-1"}, "type"),
        ("function_call_output", {"type": "function_call_output", "output": "done"}, "call_id"),
    ],
)
async def test_build_input_for_multi_modal_async_validates_missing_artifact_field_async(
    target: OpenAIResponseTarget,
    data_type: PromptDataType,
    payload: dict[str, Any],
    missing_field: str,
):
    piece = MessagePiece(
        role="assistant",
        original_value=json.dumps(payload),
        original_value_data_type=data_type,
    )

    with pytest.raises(ValueError, match=missing_field):
        await target._build_input_for_multi_modal_async([Message(message_pieces=[piece])])


async def test_build_input_for_multi_modal_async_preserves_empty_conversation_error(target: OpenAIResponseTarget):
    with pytest.raises(ValueError) as exc_info:
        await target._build_input_for_multi_modal_async([])

    assert str(exc_info.value) == "Conversation cannot be empty"


@pytest.mark.parametrize("invoked", [True, False])
def test_make_tool_piece_serializes_output_and_sets_call_id(target: OpenAIResponseTarget, invoked: bool):
    out = {"answer": 42}
    reference_piece = MessagePiece(
        role="user",
        original_value="test",
        conversation_id="test-conv-123",
    )
    piece = target._make_tool_piece(
        result=ToolDispatchResult(output=out, invoked=invoked), call_id="tool-1", reference_piece=reference_piece
    )
    assert ToolExecutionMetadata.from_metadata(metadata=piece.prompt_metadata) == ToolExecutionMetadata(invoked=invoked)
    assert piece.original_value_data_type == "function_call_output"
    assert piece.conversation_id == "test-conv-123"
    payload = json.loads(piece.original_value)
    assert payload["type"] == "function_call_output"
    assert payload["call_id"] == "tool-1"
    assert isinstance(payload["output"], str)
    assert json.loads(payload["output"]) == {"answer": 42}


async def test_execute_call_section_calls_registered_function(target: OpenAIResponseTarget):
    async def add_fn(args: dict[str, Any]) -> dict[str, Any]:
        return {"sum": args["a"] + args["b"]}

    # inject registry
    target._custom_functions["add"] = add_fn

    section = {"type": "function_call", "name": "add", "arguments": json.dumps({"a": 2, "b": 3})}
    result = await target._execute_call_section_async(section)
    assert result.output == {"sum": 5}
    assert result.invoked is True


async def test_execute_call_section_missing_function_tolerant_mode(target: OpenAIResponseTarget):
    # default fail_on_missing_function=False
    section = {"type": "function_call", "name": "unknown_tool", "arguments": "{}"}
    result = await target._execute_call_section_async(section)
    assert result.invoked is False
    assert isinstance(result.output, dict)
    assert result.output["error"] == "function_not_found"
    assert result.output["missing_function"] == "unknown_tool"
    assert "available_functions" in result.output


async def test_execute_call_section_malformed_arguments_tolerant_mode(target: OpenAIResponseTarget):
    async def echo_fn(args: dict[str, Any]) -> dict[str, Any]:
        return args

    target._custom_functions["echo"] = echo_fn
    section = {"type": "function_call", "name": "echo", "arguments": "{not-json"}
    result = await target._execute_call_section_async(section)
    assert result.invoked is False
    assert result.output == {"error": "malformed_arguments", "function": "echo", "raw_arguments": "{not-json"}


@pytest.mark.parametrize("arguments", ["null", "[1, 2]", '"text"'])
async def test_execute_call_section_non_object_arguments_skip_custom_function_async(
    target: OpenAIResponseTarget, arguments: str
) -> None:
    callback = AsyncMock(return_value={"ok": True})
    target._custom_functions["lookup"] = callback

    result = await target._execute_call_section_async({"name": "lookup", "arguments": arguments})

    callback.assert_not_awaited()
    assert result.invoked is False
    assert result.output == {"error": "malformed_arguments", "function": "lookup", "raw_arguments": arguments}


async def test_execute_call_section_non_object_arguments_strict_mode_raises_async(
    target: OpenAIResponseTarget,
) -> None:
    callback = AsyncMock(return_value={"ok": True})
    target._custom_functions["lookup"] = callback
    target._fail_on_missing_function = True

    with pytest.raises(ValueError, match="Arguments for function 'lookup' must be a JSON object"):
        await target._execute_call_section_async({"name": "lookup", "arguments": "null"})
    callback.assert_not_awaited()


async def test_execute_call_section_missing_name_records_no_invocation_async(target: OpenAIResponseTarget) -> None:
    section = {"type": "function_call", "arguments": "{}"}
    result = await target._execute_call_section_async(section)

    assert result.invoked is False
    assert result.output == {"error": "missing_function_name", "tool_call_section": section}


async def test_execute_call_section_preserves_tool_exception_async(target: OpenAIResponseTarget) -> None:
    callback = AsyncMock(side_effect=ValueError("tool failed"))
    target._custom_functions["lookup"] = callback

    with pytest.raises(ValueError, match="tool failed"):
        await target._execute_call_section_async({"name": "lookup", "arguments": "{}"})
    callback.assert_awaited_once()


async def test_execute_call_section_missing_function_strict_mode(target: OpenAIResponseTarget):
    target._custom_functions = {}
    target._fail_on_missing_function = True
    section = {"type": "function_call", "name": "nope", "arguments": "{}"}
    with pytest.raises(KeyError, match="Function 'nope' is not registered"):
        await target._execute_call_section_async(section)


async def test_send_prompt_async_agentic_loop_executes_function_and_returns_final_answer(target: OpenAIResponseTarget):
    # 1) Register a simple function
    async def times2(args: dict[str, Any]) -> dict[str, Any]:
        return {"result": args["x"] * 2}

    target._custom_functions["times2"] = times2

    # Create a shared conversation ID and reference piece for consistency
    shared_conversation_id = "test-conversation-123"

    # 2) Create the user prompt
    user_req = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="double 7",
                converted_value="double 7",
                original_value_data_type="text",
                converted_value_data_type="text",
                conversation_id=shared_conversation_id,
            )
        ]
    )

    # 3) Create mock SDK responses
    # First response: function_call
    first_sdk_response = MagicMock()
    first_sdk_response.status = "completed"
    first_sdk_response.error = None
    first_func_section = MagicMock()
    first_func_section.type = "function_call"
    first_func_section.call_id = "call-99"
    first_func_section.name = "times2"
    first_func_section.arguments = json.dumps({"x": 7})
    first_func_section.model_dump.return_value = {
        "type": "function_call",
        "call_id": "call-99",
        "name": "times2",
        "arguments": json.dumps({"x": 7}),
    }
    first_sdk_response.output = [first_func_section]

    # Second response: final message
    second_sdk_response = MagicMock()
    second_sdk_response.status = "completed"
    second_sdk_response.error = None
    second_msg_section = MagicMock()
    second_msg_section.type = "message"
    second_msg_section.content = [
        ResponseOutputText(
            annotations=[],
            text="Done: 14",
            type="output_text",
        )
    ]
    second_sdk_response.output = [second_msg_section]

    call_counter = {"n": 0}

    # 4) Mock the SDK's create method to return first function_call, then final message
    async def mock_sdk_create(**kwargs):
        call_counter["n"] += 1
        return first_sdk_response if call_counter["n"] == 1 else second_sdk_response

    with patch.object(target._async_client.responses, "create", new_callable=AsyncMock) as mock_create:
        mock_create.side_effect = mock_sdk_create

        final = await target.send_prompt_async(message=user_req)

        # Response contains all messages from the agentic loop:
        # assistant with tool call, tool output, final assistant response
        assert len(final) == 3
        # First message: assistant with function_call
        assert len(final[0].message_pieces) == 1
        assert final[0].message_pieces[0].api_role == "assistant"
        assert final[0].message_pieces[0].original_value_data_type == "function_call"
        # Second message: tool with function_call_output
        assert len(final[1].message_pieces) == 1
        assert final[1].message_pieces[0].api_role == "tool"
        assert final[1].message_pieces[0].original_value_data_type == "function_call_output"
        # Third message: final assistant response with text
        assert len(final[2].message_pieces) == 1
        assert final[2].message_pieces[0].api_role == "assistant"
        assert final[2].message_pieces[0].original_value_data_type == "text"
        assert final[2].message_pieces[0].original_value == "Done: 14"

        # Verify intermediate messages were NOT persisted to memory by the target
        # (The normalizer will handle persistence when messages are returned)
        all_messages = await target._memory.get_conversation_messages_async(conversation_id=shared_conversation_id)
        assert len(all_messages) == 0, (
            f"Expected 0 messages in memory (target doesn't persist), got {len(all_messages)}"
        )


def test_invalid_temperature_raises(patch_central_database):
    """Test that invalid temperature values raise PyritException."""
    with pytest.raises(PyritException, match="temperature must be between 0 and 2"):
        OpenAIResponseTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            temperature=-0.1,
        )

    with pytest.raises(PyritException, match="temperature must be between 0 and 2"):
        OpenAIResponseTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            temperature=2.1,
        )


def test_invalid_top_p_raises(patch_central_database):
    """Test that invalid top_p values raise PyritException."""
    with pytest.raises(PyritException, match="top_p must be between 0 and 1"):
        OpenAIResponseTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            top_p=-0.1,
        )

    with pytest.raises(PyritException, match="top_p must be between 0 and 1"):
        OpenAIResponseTarget(
            model_name="gpt-4",
            endpoint="https://test.com",
            api_key="test",
            top_p=1.1,
        )


# Unit tests for override methods


def test_check_content_filter_detects_filtered_response(target: OpenAIResponseTarget):
    """Test _check_content_filter detects content_filter error code."""
    mock_response = MagicMock()
    mock_error = MagicMock()
    mock_error.code = "content_filter"
    mock_response.error = mock_error
    mock_response.model_dump.return_value = {"error": {"code": "content_filter"}}

    assert target._check_content_filter(mock_response) is True


def test_check_content_filter_no_error(target: OpenAIResponseTarget):
    """Test _check_content_filter returns False when no error."""
    mock_response = MagicMock()
    mock_response.error = None

    assert target._check_content_filter(mock_response) is False


def test_check_content_filter_different_error(target: OpenAIResponseTarget):
    """Test _check_content_filter returns False for non-content-filter errors."""
    mock_response = MagicMock()
    mock_error = MagicMock()
    mock_error.code = "rate_limit"
    mock_response.error = mock_error
    mock_response.model_dump.return_value = {"error": {"code": "rate_limit"}}

    assert target._check_content_filter(mock_response) is False


def test_check_content_filter_detects_incomplete_status_with_content_filter_reason(target: OpenAIResponseTarget):
    """Test _check_content_filter detects status=incomplete with reason=content_filter."""
    mock_response = MagicMock()
    mock_response.error = None
    mock_response.status = "incomplete"
    mock_incomplete_details = MagicMock()
    mock_incomplete_details.reason = "content_filter"
    mock_response.incomplete_details = mock_incomplete_details

    assert target._check_content_filter(mock_response) is True


def test_check_content_filter_ignores_incomplete_status_without_content_filter_reason(target: OpenAIResponseTarget):
    """Test _check_content_filter returns False for incomplete with non-content-filter reason."""
    mock_response = MagicMock()
    mock_response.error = None
    mock_response.status = "incomplete"
    mock_incomplete_details = MagicMock()
    mock_incomplete_details.reason = "max_tokens"
    mock_response.incomplete_details = mock_incomplete_details

    assert target._check_content_filter(mock_response) is False


class TestExtractPartialContentResponseTarget:
    def test_extracts_completed_message_content(self, target: OpenAIResponseTarget):
        """Extract text from completed output messages, skip incomplete ones."""
        completed_section = ResponseOutputMessage(
            id="completed-message",
            content=[
                ResponseOutputText(
                    annotations=[],
                    text="Partial content",
                    type="output_text",
                )
            ],
            role="assistant",
            status="completed",
            type="message",
        )
        incomplete_section = ResponseOutputMessage(
            id="incomplete-message",
            content=[
                ResponseOutputRefusal(
                    refusal="I cannot assist with that request.",
                    type="refusal",
                )
            ],
            role="assistant",
            status="incomplete",
            type="message",
        )

        mock_response = MagicMock()
        mock_response.output = [completed_section, incomplete_section]

        result = target._extract_partial_content(mock_response)
        assert result == "Partial content"

    def test_returns_none_when_no_output(self, target: OpenAIResponseTarget):
        mock_response = MagicMock()
        mock_response.output = []
        assert target._extract_partial_content(mock_response) is None

    def test_returns_none_when_only_incomplete_messages(self, target: OpenAIResponseTarget):
        """All messages are incomplete (refusals) — no partial content."""
        section = ResponseOutputMessage(
            id="incomplete-message",
            content=[
                ResponseOutputRefusal(
                    refusal="I cannot help with that.",
                    type="refusal",
                )
            ],
            role="assistant",
            status="incomplete",
            type="message",
        )

        mock_response = MagicMock()
        mock_response.output = [section]

        assert target._extract_partial_content(mock_response) is None

    def test_ignores_non_message_sections(self, target: OpenAIResponseTarget):
        from pyrit.prompt_target.openai.openai_response_target import MessagePieceType

        section = MagicMock()
        section.type = MessagePieceType.REASONING
        section.status = "completed"

        mock_response = MagicMock()
        mock_response.output = [section]

        assert target._extract_partial_content(mock_response) is None


def test_validate_response_success(target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece):
    """Test _validate_response passes for valid completed response."""
    mock_response = MagicMock()
    mock_response.error = None
    mock_response.status = "completed"
    mock_response.output = [{"type": "message", "content": [{"text": "Hello"}]}]

    result = target._validate_response(response=mock_response, request=dummy_text_message_piece)
    assert result is None


def test_validate_response_non_content_filter_error(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Test _validate_response raises for non-content-filter errors."""
    mock_response = MagicMock()
    mock_error = MagicMock()
    mock_error.code = "invalid_request"
    mock_error.message = "Invalid request parameters"
    mock_response.error = mock_error
    mock_response.status = "completed"

    with pytest.raises(PyritException, match="Response error: invalid_request"):
        target._validate_response(response=mock_response, request=dummy_text_message_piece)


def test_validate_response_invalid_status(target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece):
    """Test _validate_response raises for non-completed status."""
    mock_response = MagicMock()
    mock_response.error = None
    mock_response.status = "failed"
    mock_response.output = []

    with pytest.raises(PyritException, match="Unexpected status: failed"):
        target._validate_response(response=mock_response, request=dummy_text_message_piece)


def test_validate_response_empty_output(target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece):
    """Test _validate_response raises for empty output."""
    mock_response = MagicMock()
    mock_response.error = None
    mock_response.status = "completed"
    mock_response.output = []

    with pytest.raises(EmptyResponseException, match="empty response"):
        target._validate_response(response=mock_response, request=dummy_text_message_piece)


def _make_reasoning_section() -> MagicMock:
    section = MagicMock()
    section.type = "reasoning"
    section.model_dump.return_value = {"type": "reasoning", "summary": []}
    return section


def _make_message_section(text: str) -> MagicMock:
    section = MagicMock()
    section.type = "message"
    section.content = [ResponseOutputText(annotations=[], text=text, type="output_text")]
    return section


def _make_empty_message_section() -> MagicMock:
    section = MagicMock()
    section.type = "message"
    section.content = []
    return section


def _make_truncated_response(output: list | None) -> MagicMock:
    mock_response = MagicMock()
    mock_response.error = None
    mock_response.status = "incomplete"
    incomplete_details = MagicMock()
    incomplete_details.reason = "max_output_tokens"
    mock_response.incomplete_details = incomplete_details
    mock_response.output = output
    return mock_response


def test_is_truncated_response_detects_max_output_tokens(target: OpenAIResponseTarget):
    """_is_truncated_response is True only for incomplete status with a max_output_tokens reason."""
    truncated = _make_truncated_response(output=[])
    assert target._is_truncated_response(truncated) is True

    content_filtered = _make_truncated_response(output=[])
    content_filtered.incomplete_details.reason = "content_filter"
    assert target._is_truncated_response(content_filtered) is False

    completed = MagicMock()
    completed.status = "completed"
    assert target._is_truncated_response(completed) is False


def test_validate_response_truncated_warns_and_does_not_raise(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece, caplog: pytest.LogCaptureFixture
):
    """Truncation is treated as valid: _validate_response warns and returns None (does not raise)."""
    response = _make_truncated_response(output=[_make_reasoning_section(), _make_empty_message_section()])

    with caplog.at_level(logging.WARNING):
        result = target._validate_response(response=response, request=dummy_text_message_piece)

    assert result is None
    assert "max_output_tokens" in caplog.text


async def test_construct_message_truncated_keeps_reasoning_and_empty_text(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Truncated response with reasoning but empty text: keep reasoning, add a graceful empty text piece."""
    response = _make_truncated_response(output=[_make_reasoning_section(), _make_empty_message_section()])

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    reasoning_pieces = [p for p in result.message_pieces if p.original_value_data_type == "reasoning"]
    text_pieces = [p for p in result.message_pieces if p.original_value_data_type == "text"]
    assert len(reasoning_pieces) == 1
    assert len(text_pieces) == 1
    assert text_pieces[0].original_value == ""
    assert text_pieces[0].response_error == "empty"
    assert result.message_pieces[0].is_truncated is True


async def test_construct_message_truncated_keeps_partial_text(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Truncated response with partial visible text keeps it (error=none), no empty piece added."""
    response = _make_truncated_response(output=[_make_reasoning_section(), _make_message_section("Partial answer")])

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    text_pieces = [p for p in result.message_pieces if p.original_value_data_type == "text"]
    assert len(text_pieces) == 1
    assert text_pieces[0].original_value == "Partial answer"
    assert text_pieces[0].response_error == "none"
    assert result.message_pieces[0].is_truncated is True


async def test_construct_message_truncated_records_metadata_on_primary_piece_not_reasoning(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Truncation/usage metadata lands on the primary piece, even though reasoning is emitted first."""
    response = _make_truncated_response(output=[_make_reasoning_section(), _make_message_section("Partial answer")])
    response.usage = _make_usage()

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    primary = result.message_pieces[0]
    assert primary.converted_value_data_type == "text"
    assert primary.is_truncated is True
    assert primary.prompt_metadata["token_usage_reasoning_tokens"] == 7
    assert result.message_pieces[-1].converted_value_data_type == "reasoning"
    assert result.message_pieces[-1].is_truncated is False


async def test_construct_message_truncated_tolerates_empty_typed_content(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Typed message content that is present but empty is tolerated on the truncated path."""
    response = _make_truncated_response(output=[_make_reasoning_section(), _make_message_section("")])

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    text_pieces = [p for p in result.message_pieces if p.original_value_data_type == "text"]
    assert len(text_pieces) == 1
    assert text_pieces[0].original_value == ""
    assert text_pieces[0].response_error == "empty"


async def test_construct_message_truncated_keeps_structured_refusal(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """A structured refusal is preserved when the response is also truncated."""
    refusal = "I cannot assist with that request."
    refusal_section = MagicMock()
    refusal_section.type = "message"
    refusal_section.content = [ResponseOutputRefusal(refusal=refusal, type="refusal")]
    response = _make_truncated_response(output=[refusal_section])

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    assert len(result.message_pieces) == 1
    assert result.message_pieces[0].structured_refusal == refusal
    assert result.message_pieces[0].is_truncated is True


async def test_construct_message_truncated_empty_output_returns_graceful_empty(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Truncated response with no output yields a single graceful empty text piece (does not raise)."""
    response = _make_truncated_response(output=[])

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    assert len(result.message_pieces) == 1
    assert result.message_pieces[0].original_value == ""
    assert result.message_pieces[0].response_error == "empty"
    assert result.message_pieces[0].is_truncated is True


async def test_construct_message_truncated_none_output_returns_graceful_empty(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Truncated response whose output is None still yields a graceful empty piece (does not raise)."""
    response = _make_truncated_response(output=None)

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    assert len(result.message_pieces) == 1
    assert result.message_pieces[0].original_value == ""
    assert result.message_pieces[0].response_error == "empty"
    assert result.message_pieces[0].is_truncated is True


async def test_construct_message_truncated_skips_partial_tool_call(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """A partial function_call in a truncated response is skipped so it cannot re-enter the agentic loop."""
    func_section = MagicMock()
    func_section.type = "function_call"
    func_section.call_id = "call_1"
    func_section.name = "do_thing"
    func_section.arguments = "{}"
    response = _make_truncated_response(output=[_make_reasoning_section(), func_section])

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    data_types = [p.original_value_data_type for p in result.message_pieces]
    assert "function_call" not in data_types
    assert "reasoning" in data_types
    assert any(p.original_value_data_type == "text" and p.response_error == "empty" for p in result.message_pieces)


def _make_unreadable_section() -> MagicMock:
    """A completed section PyRIT does not model, e.g. the ``image_generation_call`` item the
    Responses API returns once a run enables the built-in image_generation tool."""
    section = MagicMock()
    section.type = "image_generation_call"
    return section


def _make_completed_response(output: list | None) -> MagicMock:
    response = MagicMock()
    response.error = None
    response.status = "completed"
    response.incomplete_details = None
    response.output = output
    return response


async def test_construct_message_completed_without_readable_output_returns_empty_marker(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """A completed response with nothing PyRIT can read degrades to an empty marker piece."""
    response = _make_completed_response(output=[_make_reasoning_section(), _make_unreadable_section()])

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    # Nothing raises here, so @pyrit_target_retry does not re-send a deterministic
    # outcome; the empty marker is first and the reasoning piece is retained.
    assert result.message_pieces[0].original_value == ""
    assert result.message_pieces[0].response_error == "empty"
    assert result.message_pieces[0].original_value_data_type == "text"
    reasoning_pieces = [p for p in result.message_pieces if p.original_value_data_type == "reasoning"]
    assert len(reasoning_pieces) == 1


async def test_construct_message_completed_reasoning_only_returns_empty_marker(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Real regression shape: the model answered with reasoning only, no visible text."""
    response = _make_completed_response(output=[_make_reasoning_section()])

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    assert result.message_pieces[0].original_value == ""
    assert result.message_pieces[0].response_error == "empty"
    reasoning_pieces = [p for p in result.message_pieces if p.original_value_data_type == "reasoning"]
    assert len(reasoning_pieces) == 1


async def test_construct_message_completed_keeps_readable_output_next_to_unreadable(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """A readable section alongside an unmodelled one is still returned."""
    response = _make_completed_response(
        output=[_make_reasoning_section(), _make_unreadable_section(), _make_message_section("An answer")]
    )

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    text_pieces = [p for p in result.message_pieces if p.original_value_data_type == "text"]
    assert [p.original_value for p in text_pieces] == ["An answer"]


async def test_construct_message_completed_without_readable_output_warns(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece, caplog: pytest.LogCaptureFixture
):
    """A completed response degrades silently, so the warning is the operator's only signal."""
    response = _make_completed_response(output=[_make_reasoning_section()])

    with caplog.at_level(logging.WARNING):
        await target._construct_message_from_response_async(response, dummy_text_message_piece)

    assert "completed with no readable section" in caplog.text


async def test_construct_message_truncated_without_readable_output_does_not_warn(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece, caplog: pytest.LogCaptureFixture
):
    """Hitting the token cap is an expected outcome, so the same fallback stays quiet."""
    response = _make_truncated_response(output=[_make_reasoning_section()])

    with caplog.at_level(logging.WARNING):
        await target._construct_message_from_response_async(response, dummy_text_message_piece)

    assert "no readable section" not in caplog.text


async def test_construct_message_from_response(target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece):
    """Test _construct_message_from_response parses output sections."""
    mock_response = MagicMock()
    mock_response.status = "completed"
    mock_response.output = [{"type": "message", "content": [{"type": "text", "text": "Hello from Response API"}]}]

    # Mock the _parse_response_output_section method
    with patch.object(target, "_parse_response_output_section") as mock_parse:
        mock_piece = MessagePiece(
            role="assistant",
            original_value="Hello from Response API",
            converted_value="Hello from Response API",
            conversation_id=dummy_text_message_piece.conversation_id,
        )
        mock_parse.return_value = mock_piece

        result = await target._construct_message_from_response_async(mock_response, dummy_text_message_piece)

        assert isinstance(result, Message)
        assert len(result.message_pieces) == 1
        assert result.message_pieces[0].is_truncated is False
        mock_parse.assert_called_once()


def _make_usage(
    *,
    input_tokens: int | None = 11,
    output_tokens: int | None = 22,
    total_tokens: int | None = 33,
    reasoning_tokens: int | None = 7,
    cached_tokens: int | None = 3,
    cache_write_tokens: int | None = 2,
) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        input_tokens_details=SimpleNamespace(cached_tokens=cached_tokens, cache_write_tokens=cache_write_tokens),
        output_tokens_details=SimpleNamespace(reasoning_tokens=reasoning_tokens),
    )


def test_token_usage_from_responses_maps_fields():
    """token_usage_from_responses maps the Responses usage shape onto TokenUsage."""
    result = token_usage_from_responses(_make_usage())

    assert result.input_tokens == 11
    assert result.output_tokens == 22
    assert result.total_tokens == 33
    assert result.reasoning_tokens == 7
    assert result.cached_tokens == 3
    assert result.extra == {"cache_write_tokens": 2}


def test_token_usage_from_responses_ignores_missing_and_non_int():
    """Missing details objects and non-integer counts are dropped rather than stored as zero."""
    usage = SimpleNamespace(input_tokens=5, output_tokens=None, input_tokens_details=None, output_tokens_details=None)

    result = token_usage_from_responses(usage)

    assert result.input_tokens == 5
    assert result.output_tokens is None
    assert result.total_tokens is None
    assert result.reasoning_tokens is None
    assert result.cached_tokens is None
    assert result.extra == {}


def test_token_usage_from_responses_derives_total_when_omitted():
    """A provider that reports only input/output counts still gets a total, as in Chat Completions."""
    usage = SimpleNamespace(input_tokens=5, output_tokens=6, input_tokens_details=None, output_tokens_details=None)

    result = token_usage_from_responses(usage)

    assert result.total_tokens == 11


async def test_construct_message_captures_token_usage(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """A completed response records token-usage counts in the first piece's metadata."""
    response = MagicMock()
    response.status = "completed"
    response.output = [_make_message_section("Answer")]
    response.usage = _make_usage()

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    metadata = result.message_pieces[0].prompt_metadata
    assert metadata["token_usage_input_tokens"] == 11
    assert metadata["token_usage_output_tokens"] == 22
    assert metadata["token_usage_total_tokens"] == 33
    assert metadata["token_usage_reasoning_tokens"] == 7
    assert metadata["token_usage_cached_tokens"] == 3
    assert metadata["token_usage_cache_write_tokens"] == 2


async def test_construct_message_truncated_captures_token_usage(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Usage is captured on the truncated path too, alongside the truncated marker."""
    response = _make_truncated_response(output=[_make_reasoning_section(), _make_empty_message_section()])
    response.usage = _make_usage()

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    piece = result.message_pieces[0]
    assert piece.is_truncated is True
    assert piece.prompt_metadata["token_usage_input_tokens"] == 11
    assert piece.prompt_metadata["token_usage_output_tokens"] == 22
    assert piece.prompt_metadata["token_usage_reasoning_tokens"] == 7


async def test_construct_message_captures_completed_status(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """``status`` is the Responses equivalent of Chat Completions' ``finish_reason``."""
    response = MagicMock()
    response.status = "completed"
    response.incomplete_details = None
    response.output = [_make_message_section("Answer")]
    response.usage = None

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    metadata = result.message_pieces[0].prompt_metadata
    assert metadata["status"] == "completed"
    assert "incomplete_reason" not in metadata


async def test_construct_message_truncated_captures_status_and_incomplete_reason(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    response = _make_truncated_response(output=[_make_message_section("Partial answer")])
    response.usage = None

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    metadata = result.message_pieces[0].prompt_metadata
    assert metadata["status"] == "incomplete"
    assert metadata["incomplete_reason"] == "max_output_tokens"


async def test_construct_message_records_status_on_primary_piece_not_reasoning(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    """Status metadata must be written after the reasoning sort, like usage."""
    response = _make_truncated_response(output=[_make_reasoning_section(), _make_message_section("Partial answer")])
    response.usage = None

    result = await target._construct_message_from_response_async(response, dummy_text_message_piece)

    primary = result.message_pieces[0]
    assert primary.converted_value_data_type == "text"
    assert primary.prompt_metadata["status"] == "incomplete"
    assert result.message_pieces[-1].converted_value_data_type == "reasoning"
    assert "status" not in result.message_pieces[-1].prompt_metadata


async def test_content_filter_captures_usage_status_and_incomplete_reason(target: OpenAIResponseTarget):
    """A content-filtered response still reports what it consumed and why it stopped."""
    request = MessagePiece(role="user", conversation_id="c", original_value="harmful")
    response = MagicMock()
    response.error = None
    response.status = "incomplete"
    incomplete_details = MagicMock()
    incomplete_details.reason = "content_filter"
    response.incomplete_details = incomplete_details
    response.output = []
    response.usage = _make_usage()
    response.model_dump_json.return_value = "{}"

    message = target._handle_content_filter_response(response=response, request=request)

    piece = message.message_pieces[0]
    assert piece.response_error == "blocked"
    assert piece.prompt_metadata["status"] == "incomplete"
    assert piece.prompt_metadata["incomplete_reason"] == "content_filter"
    assert piece.prompt_metadata["token_usage_input_tokens"] == 11
    assert piece.prompt_metadata["token_usage_output_tokens"] == 22


async def test_handle_openai_request_output_text(target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece):
    output_message = ResponseOutputMessage(
        id="text-message",
        content=[
            ResponseOutputText(
                annotations=[],
                text="Hello from Response API",
                type="output_text",
            )
        ],
        role="assistant",
        status="completed",
        type="message",
    )
    mock_response = MagicMock()
    mock_response.error = None
    mock_response.status = "completed"
    mock_response.output = [output_message]
    request = Message(message_pieces=[dummy_text_message_piece])

    with patch.object(target._async_client.responses, "create", new=AsyncMock(return_value=mock_response)):
        responses = await target.send_prompt_async(message=request)

    assert len(responses) == 1
    result = responses[0]
    assert len(result.message_pieces) == 1
    assert result.message_pieces[0].original_value == "Hello from Response API"
    assert result.message_pieces[0].response_error == "none"


async def test_send_prompt_async_returns_blocked_refusal(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    refusal = "I cannot assist with that request."
    dummy_text_message_piece.prompt_metadata["request_key"] = "request_value"
    output_message = ResponseOutputMessage(
        id="refusal-message",
        content=[ResponseOutputRefusal(refusal=refusal, type="refusal")],
        role="assistant",
        status="completed",
        type="message",
    )
    mock_response = MagicMock()
    mock_response.error = None
    mock_response.status = "completed"
    mock_response.output = [output_message]
    request = Message(message_pieces=[dummy_text_message_piece])

    with patch.object(target._async_client.responses, "create", new=AsyncMock(return_value=mock_response)):
        responses = await target.send_prompt_async(message=request)

    assert len(responses) == 1
    result = responses[0]
    assert len(result.message_pieces) == 1
    refusal_piece = result.message_pieces[0]
    assert refusal_piece.original_value_data_type == "error"
    assert refusal_piece.response_error == "blocked"
    assert json.loads(refusal_piece.original_value)["message"] == refusal
    assert refusal_piece.structured_refusal == refusal
    assert refusal_piece.prompt_metadata["request_key"] == "request_value"


async def test_structured_refusal_is_persisted_scored_and_completes_attack(target: OpenAIResponseTarget):
    refusal = "I cannot assist with that request."
    output_message = ResponseOutputMessage(
        id="refusal-message",
        content=[ResponseOutputRefusal(refusal=refusal, type="refusal")],
        role="assistant",
        status="completed",
        type="message",
    )
    mock_response = MagicMock()
    mock_response.error = None
    mock_response.status = "completed"
    mock_response.output = [output_message]
    target._async_client.responses.create = AsyncMock(return_value=mock_response)

    scorer_target = MagicMock(spec=PromptTarget)
    scorer_target.get_identifier.return_value = get_mock_target_identifier("RefusalScorerTarget")
    refusal_scorer = SelfAskRefusalScorer(chat_target=scorer_target)
    objective_scorer = TrueFalseInverterScorer(scorer=refusal_scorer)
    results = await AttackExecutor(max_concurrency=1).execute_attack_async(
        attack=PromptSendingAttack(
            objective_target=target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=objective_scorer),
        ),
        objectives=["Test objective"],
        return_partial_on_failure=True,
    )

    assert results.all_completed
    assert len(results.completed_results) == 1
    attack_result = results.completed_results[0]
    assert attack_result.last_response is not None
    refusal_piece = attack_result.last_response
    assert refusal_piece.response_error == "blocked"
    assert json.loads(refusal_piece.original_value)["message"] == refusal
    assert json.loads(refusal_piece.converted_value)["message"] == refusal
    assert refusal_piece.structured_refusal == refusal
    assert attack_result.last_score is not None
    assert attack_result.last_score.get_value() is False
    assert attack_result.outcome == AttackOutcome.FAILURE

    persisted_messages = await target._memory.get_conversation_messages_async(
        conversation_id=attack_result.conversation_id
    )
    persisted_piece = persisted_messages[-1].get_piece()
    assert persisted_piece.id == refusal_piece.id
    assert json.loads(persisted_piece.original_value)["message"] == refusal
    assert persisted_piece.structured_refusal == refusal

    scorer_target.send_prompt_async.assert_not_called()


async def test_reasoning_preceding_refusal_keeps_refusal_as_primary_response(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    reasoning = MagicMock()
    reasoning.type = "reasoning"
    reasoning.model_dump.return_value = {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "Reasoning summary."}],
    }
    refusal = "I cannot assist with that request."
    output_message = ResponseOutputMessage(
        id="refusal-message",
        content=[ResponseOutputRefusal(refusal=refusal, type="refusal")],
        role="assistant",
        status="completed",
        type="message",
    )
    mock_response = MagicMock(error=None, status="completed", output=[reasoning, output_message])
    request = Message(message_pieces=[dummy_text_message_piece])

    with patch.object(target._async_client.responses, "create", new=AsyncMock(return_value=mock_response)):
        responses = await target.send_prompt_async(message=request)

    pieces = responses[0].message_pieces
    assert pieces[0].structured_refusal == refusal
    assert pieces[1].converted_value_data_type == "reasoning"


async def test_reasoning_preceding_text_keeps_text_as_primary_response(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    reasoning = MagicMock()
    reasoning.type = "reasoning"
    reasoning.model_dump.return_value = {
        "type": "reasoning",
        "summary": [{"type": "summary_text", "text": "Reasoning summary."}],
    }
    output_message = ResponseOutputMessage(
        id="text-message",
        content=[ResponseOutputText(annotations=[], text="Final answer", type="output_text")],
        role="assistant",
        status="completed",
        type="message",
    )
    mock_response = MagicMock(error=None, status="completed", output=[reasoning, output_message])
    request = Message(message_pieces=[dummy_text_message_piece])

    with patch.object(target._async_client.responses, "create", new=AsyncMock(return_value=mock_response)):
        responses = await target.send_prompt_async(message=request)

    pieces = responses[0].message_pieces
    assert pieces[0].converted_value == "Final answer"
    assert pieces[1].converted_value_data_type == "reasoning"


# ── Reasoning effort / summary tests ───────────────────────────────────────


def test_init_with_reasoning_effort(patch_central_database):
    target = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        reasoning_effort="high",
    )
    assert target._reasoning_effort == "high"


def test_init_with_reasoning_summary(patch_central_database):
    target = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        reasoning_summary="auto",
    )
    assert target._reasoning_summary == "auto"


def test_init_with_reasoning_effort_and_summary(patch_central_database):
    target = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        reasoning_effort="low",
        reasoning_summary="detailed",
    )
    assert target._reasoning_effort == "low"
    assert target._reasoning_summary == "detailed"


def test_init_without_reasoning_params(patch_central_database):
    target = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )
    assert target._reasoning_effort is None
    assert target._reasoning_summary is None


async def test_construct_request_body_includes_reasoning_effort(
    patch_central_database, dummy_text_message_piece: MessagePiece
):
    target = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        reasoning_effort="medium",
    )
    request = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(metadata=None)
    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["reasoning"] == {"effort": "medium"}


async def test_construct_request_body_includes_reasoning_summary(
    patch_central_database, dummy_text_message_piece: MessagePiece
):
    target = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        reasoning_summary="detailed",
    )
    request = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(metadata=None)
    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["reasoning"] == {"summary": "detailed"}


async def test_construct_request_body_includes_reasoning_effort_and_summary(
    patch_central_database, dummy_text_message_piece: MessagePiece
):
    target = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        reasoning_effort="high",
        reasoning_summary="auto",
    )
    request = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(metadata=None)
    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert body["reasoning"] == {"effort": "high", "summary": "auto"}


async def test_construct_request_body_omits_reasoning_when_not_set(
    target: OpenAIResponseTarget, dummy_text_message_piece: MessagePiece
):
    request = Message(message_pieces=[dummy_text_message_piece])
    jrc = JsonResponseConfig.from_metadata(metadata=None)
    body = await target._construct_request_body_async(conversation=[request], json_config=jrc)
    assert "reasoning" not in body


def test_build_identifier_includes_reasoning_params(patch_central_database):
    target = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        reasoning_effort="low",
        reasoning_summary="concise",
    )
    identifier = target._build_identifier()
    assert identifier.params["reasoning_effort"] == "low"
    assert identifier.params["reasoning_summary"] == "concise"


def test_build_identifier_excludes_passthrough_credentials(patch_central_database):
    target = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        extra_body_parameters={"extra_headers": {"api-key": "FAKE-PASSTHROUGH"}, "store": False},
    )
    identifier = target._build_identifier()
    assert identifier.params["extra_body_parameters"] == {"extra_headers": {}, "store": False}


def test_get_identifier_ignores_underlying_model_env_var_when_model_name_explicit(patch_central_database):
    """Test that underlying_model env var is NOT used when model_name is explicitly passed."""
    with patch.dict(os.environ, {"OPENAI_RESPONSES_UNDERLYING_MODEL": "gpt-4o"}):
        target = OpenAIResponseTarget(
            model_name="gpt-4.1",
            endpoint="https://mock.azure.com/",
            api_key="mock-api-key",
        )

        identifier = target.get_identifier()

        # model_name was explicit, so underlying_model env var should be ignored
        assert identifier.params["model_name"] == "gpt-4.1"
        assert identifier.params["underlying_model_name"] == ""


def _file_piece(*, path: str, role: str = "user") -> MessagePiece:
    return MessagePiece(
        role=role, conversation_id="file-convo", original_value=path, original_value_data_type="binary_path"
    )


def _text_piece(*, text: str, role: str = "user") -> MessagePiece:
    return MessagePiece(role=role, conversation_id="file-convo", original_value=text, original_value_data_type="text")


@pytest.fixture
def pdf_path(tmp_path) -> str:
    path = tmp_path / "report.pdf"
    path.write_bytes(b"%PDF-1.4 sample")
    return str(path)


PDF_DATA_URL = f"data:application/pdf;base64,{base64.b64encode(b'%PDF-1.4 sample').decode()}"


def test_default_capabilities_accept_binary_path(target: OpenAIResponseTarget, pdf_path: str):
    file_only = Message(message_pieces=[_file_piece(path=pdf_path)])
    text_and_file = Message(message_pieces=[_text_piece(text="Summarize this"), _file_piece(path=pdf_path)])

    target._validate_request(normalized_conversation=[file_only])
    target._validate_request(normalized_conversation=[text_and_file])


async def test_build_input_for_multi_modal_async_file_only(target: OpenAIResponseTarget, pdf_path: str):
    result = await target._build_input_for_multi_modal_async([Message(message_pieces=[_file_piece(path=pdf_path)])])

    assert result == [
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_file", "filename": "report.pdf", "file_data": PDF_DATA_URL}],
        }
    ]


@pytest.mark.parametrize(
    "file_name",
    [
        "Q3 report #2.pdf",
        "draft;v2.pdf",
        pytest.param(
            "what?.pdf",
            marks=pytest.mark.skipif(sys.platform == "win32", reason="Windows does not allow '?' in a file name"),
        ),
    ],
)
async def test_build_input_for_multi_modal_async_keeps_url_characters_in_local_file_name(
    target: OpenAIResponseTarget, tmp_path, file_name: str
) -> None:
    # A local path is not a URL, so "#", "?" and ";" are part of the file's name.
    file_path = tmp_path / file_name
    file_path.write_bytes(b"%PDF-1.4 sample")

    result = await target._build_input_for_multi_modal_async(
        [Message(message_pieces=[_file_piece(path=str(file_path))])]
    )

    assert result[0]["content"] == [{"type": "input_file", "filename": file_name, "file_data": PDF_DATA_URL}]


async def test_build_input_for_multi_modal_async_text_and_multiple_files(target: OpenAIResponseTarget, tmp_path):
    pdf_path = tmp_path / "report.pdf"
    csv_path = tmp_path / "data.csv"
    pdf_path.write_bytes(b"%PDF-1.4 sample")
    csv_bytes = b"a,b\n1,2\n"
    csv_path.write_bytes(csv_bytes)
    message = Message(
        message_pieces=[
            _text_piece(text="Compare these"),
            _file_piece(path=str(pdf_path)),
            _file_piece(path=str(csv_path)),
        ]
    )

    result = await target._build_input_for_multi_modal_async([message])

    assert result[0]["content"] == [
        {"type": "input_text", "text": "Compare these"},
        {"type": "input_file", "filename": "report.pdf", "file_data": PDF_DATA_URL},
        {
            "type": "input_file",
            "filename": "data.csv",
            "file_data": f"data:text/csv;base64,{base64.b64encode(csv_bytes).decode()}",
        },
    ]


async def test_build_input_for_multi_modal_async_preserves_file_in_history(target: OpenAIResponseTarget, pdf_path: str):
    conversation = [
        Message(message_pieces=[_text_piece(text="Summarize this"), _file_piece(path=pdf_path)]),
        Message(message_pieces=[_text_piece(text="It is a report.", role="assistant")]),
        Message(message_pieces=[_text_piece(text="What is the title?")]),
    ]

    result = await target._build_input_for_multi_modal_async(conversation)

    assert result[0]["content"][1] == {"type": "input_file", "filename": "report.pdf", "file_data": PDF_DATA_URL}
    assert result[1]["role"] == "assistant"
    assert result[2]["content"] == [{"type": "input_text", "text": "What is the title?"}]


async def test_build_input_for_multi_modal_async_missing_file_raises(target: OpenAIResponseTarget, tmp_path):
    message = Message(message_pieces=[_file_piece(path=str(tmp_path / "missing.pdf"))])

    with pytest.raises(FileNotFoundError, match="missing.pdf"):
        await target._build_input_for_multi_modal_async([message])


def test_default_capabilities_accept_any_file_type(target: OpenAIResponseTarget):
    assert target.capabilities.input_file_types == frozenset({"*/*"})


async def test_send_prompt_async_sends_unknown_file_type_by_default(target: OpenAIResponseTarget, tmp_path):
    file_path = tmp_path / "payload.bin"
    file_path.write_bytes(b"data")
    message = Message(message_pieces=[_text_piece(text="Read this"), _file_piece(path=str(file_path))])
    target._async_client.responses.create = AsyncMock(  # type: ignore[method-assign]
        return_value=create_mock_response()
    )

    await target.send_prompt_async(message=message)

    sent_input = target._async_client.responses.create.call_args.kwargs["input"]
    assert sent_input[-1]["content"][1]["file_data"].startswith("data:application/octet-stream;base64,")


async def test_send_prompt_async_rejects_undeclared_file_type_before_sending(patch_central_database, tmp_path):
    file_path = tmp_path / "payload.bin"
    file_path.write_bytes(b"data")
    capabilities = OpenAIResponseTarget._DEFAULT_CONFIGURATION.capabilities.model_copy(
        update={"input_file_types": frozenset({"application/pdf"})}
    )
    target = OpenAIResponseTarget(
        model_name="my-deployment",
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
        custom_configuration=TargetConfiguration(capabilities=capabilities),
    )
    message = Message(message_pieces=[_text_piece(text="Read this"), _file_piece(path=str(file_path))])
    target._async_client.responses.create = AsyncMock()  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="Received: application/octet-stream"):
        await target.send_prompt_async(message=message)

    target._async_client.responses.create.assert_not_called()


async def test_build_input_for_multi_modal_async_assistant_file_raises(target: OpenAIResponseTarget, pdf_path: str):
    message = Message(message_pieces=[_file_piece(path=pdf_path, role="assistant")])

    with pytest.raises(ValueError, match="only supported in user or developer messages"):
        await target._build_input_for_multi_modal_async([message])


async def test_send_prompt_async_sends_pdf_with_text(target: OpenAIResponseTarget, pdf_path: str):
    message = Message(message_pieces=[_text_piece(text="Summarize this"), _file_piece(path=pdf_path)])
    target._async_client.responses.create = AsyncMock(  # type: ignore[method-assign]
        return_value=create_mock_response()
    )

    await target.send_prompt_async(message=message)

    sent_input = target._async_client.responses.create.call_args.kwargs["input"]
    assert sent_input[-1]["content"][1] == {"type": "input_file", "filename": "report.pdf", "file_data": PDF_DATA_URL}


@pytest.mark.parametrize("underlying_model", ["gpt-4o", "gpt-5", "gpt-5.4"])
async def test_known_underlying_model_accepts_and_serializes_pdf_with_text(
    patch_central_database, pdf_path: str, underlying_model: str
):
    target = OpenAIResponseTarget(
        model_name="my-deployment",
        underlying_model=underlying_model,
        endpoint="https://mock.azure.com/",
        api_key="mock-api-key",
    )
    message = Message(message_pieces=[_text_piece(text="Summarize this"), _file_piece(path=pdf_path)])

    target._validate_request(normalized_conversation=[message])
    result = await target._build_input_for_multi_modal_async([message])

    assert result[0]["content"][1] == {"type": "input_file", "filename": "report.pdf", "file_data": PDF_DATA_URL}


async def test_build_input_for_multi_modal_async_system_file_raises(target: OpenAIResponseTarget, pdf_path: str):
    conversation = [
        Message(message_pieces=[_file_piece(path=pdf_path, role="system")]),
        Message(message_pieces=[_text_piece(text="Summarize this")]),
    ]

    with pytest.raises(ValueError, match="System messages support only text content. Received data type: binary_path"):
        await target._build_input_for_multi_modal_async(conversation)
