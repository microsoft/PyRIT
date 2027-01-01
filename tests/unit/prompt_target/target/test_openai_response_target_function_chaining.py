# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Unit tests specifically for function call chaining in OpenAIResponseTarget.
These tests verify that conversation history is correctly maintained across
multiple function calls, which is critical for the Responses API.
"""

import asyncio
import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from openai.types.responses import ResponseOutputText

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    Message,
    MessagePiece,
    RequestGenerationConfig,
    RequestGenerationInfo,
    RequestTraceContext,
    ToolExecutionMetadata,
    ToolLoopStop,
    ToolLoopStopReason,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import FunctionTool, OpenAIResponseTarget, ToolInfrastructureError, ToolInputError
from pyrit.prompt_target.common.target_history import filter_non_replayable_messages
from pyrit.prompt_target.common.target_send_context import ProvidedHistorySendContext


@pytest.fixture
def response_target(patch_central_database):
    """Create a test OpenAIResponseTarget."""
    return OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
    )


def create_mock_function_call_response(call_id: str, function_name: str, arguments: dict) -> MagicMock:
    """Helper to create a mock SDK response with a function_call."""
    mock_response = MagicMock()
    mock_response.status = "completed"
    mock_response.error = None

    mock_func_section = MagicMock()
    mock_func_section.type = "function_call"
    mock_func_section.call_id = call_id
    mock_func_section.name = function_name
    mock_func_section.arguments = json.dumps(arguments)
    mock_func_section.model_dump.return_value = {
        "type": "function_call",
        "call_id": call_id,
        "name": function_name,
        "arguments": json.dumps(arguments),
    }
    mock_response.output = [mock_func_section]
    return mock_response


def create_mock_text_response(text: str) -> MagicMock:
    """Helper to create a mock SDK response with a text message."""
    mock_response = MagicMock()
    mock_response.status = "completed"
    mock_response.error = None

    mock_msg_section = MagicMock()
    mock_msg_section.type = "message"
    mock_msg_section.content = [
        ResponseOutputText(
            annotations=[],
            text=text,
            type="output_text",
        )
    ]
    mock_response.output = [mock_msg_section]
    return mock_response


def _tool_turn_responses(*, prefix: str, answer: str, parallel: bool) -> list[MagicMock]:
    first = create_mock_function_call_response(f"{prefix}_1", "get_weather", {})
    second = create_mock_function_call_response(f"{prefix}_2", "get_weather", {})
    if parallel:
        first.output.extend(second.output)
        return [first, create_mock_text_response(answer)]
    return [first, second, create_mock_text_response(answer)]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("parallel", [False, True], ids=["chained-calls", "parallel-calls"])
@pytest.mark.parametrize("retain_prior_turn", [False, True], ids=["first-turn", "later-turn"])
async def test_normalizer_send_after_backtracking_tool_turn_async(
    *,
    response_target: OpenAIResponseTarget,
    sqlite_instance: MemoryInterface,
    parallel: bool,
    retain_prior_turn: bool,
) -> None:
    async def get_weather_async(arguments: dict[str, Any]) -> dict[str, str]:
        return {"weather": "sunny"}

    response_target._custom_functions["get_weather"] = get_weather_async
    normalizer = PromptNormalizer()
    conversation_id = str(uuid.uuid4())
    responses: list[MagicMock] = []
    questions: list[str] = []
    if retain_prior_turn:
        questions.append("Weather in Test Town?")
        responses.extend(_tool_turn_responses(prefix="kept", answer="It is sunny.", parallel=parallel))
    questions.append("Refused weather question.")
    responses.extend(
        _tool_turn_responses(prefix="removed", answer="Please rephrase the weather question.", parallel=parallel)
    )
    responses.append(create_mock_text_response("Retry weather: sunny."))

    try:
        await sqlite_instance.add_message_to_memory_async(
            request=MessagePiece(
                role="system", original_value="Discuss fictional weather.", conversation_id=conversation_id
            ).to_message()
        )
        with patch.object(
            response_target._client.responses, "create", new_callable=AsyncMock, side_effect=responses
        ) as create_response:
            for question in questions:
                await normalizer.send_prompt_async(
                    message=MessagePiece(role="user", original_value=question).to_message(),
                    target=response_target,
                    conversation_id=conversation_id,
                )
            source = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
            refused_index = next(
                index for index, piece in enumerate(source) if piece.original_value == "Refused weather question."
            )
            branch_id = await sqlite_instance.duplicate_conversation_excluding_last_turn_async(
                conversation_id=conversation_id
            )
            branch = await sqlite_instance.get_message_pieces_async(conversation_id=branch_id)
            assert [piece.original_value for piece in branch] == [
                piece.original_value for piece in source[:refused_index]
            ]

            response = await normalizer.send_prompt_async(
                message=MessagePiece(role="user", original_value="Try the weather summary again.").to_message(),
                target=response_target,
                conversation_id=branch_id,
            )

        assert response.get_value() == "Retry weather: sunny."
        assert create_response.call_count == len(responses)
        payload = create_response.call_args.kwargs["input"]
        expected_calls = ["kept_1", "kept_2"] if retain_prior_turn else []
        assert [item["call_id"] for item in payload if item.get("type") == "function_call"] == expected_calls
        assert [item["call_id"] for item in payload if item.get("type") == "function_call_output"] == expected_calls
        assert "Discuss fictional weather." in json.dumps(payload)
        assert "Refused weather question." not in json.dumps(payload)
        assert "Please rephrase the weather question." not in json.dumps(payload)
        assert payload[-1]["role"] == "user"
        assert [
            piece.model_dump()
            for piece in await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
        ] == [piece.model_dump() for piece in source]
    finally:
        await response_target._client.close()


async def test_single_function_call_preserves_history(response_target, patch_central_database):
    """Test that a single function call maintains proper conversation history."""
    conversation_id = str(uuid.uuid4())

    # Register function
    async def get_weather(args: dict) -> dict:
        return {"temperature": 72, "condition": "sunny"}

    response_target._custom_functions["get_weather"] = get_weather

    # User message
    user_message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="What's the weather?",
                conversation_id=conversation_id,
            )
        ]
    )

    # Mock responses: function_call, then final message
    responses = [
        create_mock_function_call_response("call_1", "get_weather", {"location": "NYC"}),
        create_mock_text_response("It's 72 and sunny!"),
    ]

    call_history = []

    async def mock_create(**kwargs):
        # Capture what's being sent to the API
        call_history.append(kwargs["input"])
        return responses[len(call_history) - 1]

    with patch.object(response_target._async_client.responses, "create", new_callable=AsyncMock) as mock_create_call:
        mock_create_call.side_effect = mock_create

        result = await response_target.send_prompt_async(message=user_message)

        # Verify we got the final message (plus intermediate ones)
        assert len(result) >= 1
        # The last message should be the final text response
        assert result[-1].message_pieces[0].original_value == "It's 72 and sunny!"

        # Verify call history structure
        assert len(call_history) == 2

        # First call: user message only
        first_call_input = call_history[0]
        assert len(first_call_input) == 1
        assert first_call_input[0]["role"] == "user"

        # Second call: user message + function_call + function_call_output
        second_call_input = call_history[1]
        assert len(second_call_input) == 3  # user, function_call, function_call_output

        # Verify the function_call is preserved
        function_call_item = second_call_input[1]
        assert function_call_item["type"] == "function_call"
        assert function_call_item["call_id"] == "call_1"
        assert function_call_item["name"] == "get_weather"

        # Verify the function_call_output references the correct call_id
        function_output_item = second_call_input[2]
        assert function_output_item["type"] == "function_call_output"
        assert function_output_item["call_id"] == "call_1"
        assert "temperature" in function_output_item["output"]


async def test_chained_function_calls_preserve_all_history(response_target, patch_central_database):
    """Test that multiple chained function calls maintain complete conversation history."""
    conversation_id = str(uuid.uuid4())

    # Register two functions
    async def get_location(args: dict) -> dict:
        return {"location": "New York"}

    async def get_weather(args: dict) -> dict:
        return {"temperature": 68, "condition": "cloudy"}

    response_target._custom_functions["get_location"] = get_location
    response_target._custom_functions["get_weather"] = get_weather

    # User message
    user_message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="What's my local weather?",
                conversation_id=conversation_id,
            )
        ]
    )

    # Mock responses: function_call 1 -> function_call 2 -> final message
    responses = [
        create_mock_function_call_response("call_1", "get_location", {}),
        create_mock_function_call_response("call_2", "get_weather", {"location": "New York"}),
        create_mock_text_response("Your local weather in New York is 68 and cloudy."),
    ]

    call_history = []

    async def mock_create(**kwargs):
        call_history.append(kwargs["input"])
        return responses[len(call_history) - 1]

    with patch.object(response_target._async_client.responses, "create", new_callable=AsyncMock) as mock_create_call:
        mock_create_call.side_effect = mock_create

        result = await response_target.send_prompt_async(message=user_message)

        # Verify the final message contains weather results
        assert len(result) >= 1
        # The last message should contain the result
        assert "68 and cloudy" in result[-1].message_pieces[0].original_value

        # Verify we made 3 API calls
        assert len(call_history) == 3

        # First call: user message only
        assert len(call_history[0]) == 1
        assert call_history[0][0]["role"] == "user"

        # Second call: user + function_call_1 + output_1
        assert len(call_history[1]) == 3
        assert call_history[1][1]["type"] == "function_call"
        assert call_history[1][1]["call_id"] == "call_1"
        assert call_history[1][2]["type"] == "function_call_output"
        assert call_history[1][2]["call_id"] == "call_1"

        # Third call: user + function_call_1 + output_1 + function_call_2 + output_2
        assert len(call_history[2]) == 5
        # Verify first function call and output
        assert call_history[2][1]["type"] == "function_call"
        assert call_history[2][1]["call_id"] == "call_1"
        assert call_history[2][2]["type"] == "function_call_output"
        assert call_history[2][2]["call_id"] == "call_1"
        # Verify second function call and output
        assert call_history[2][3]["type"] == "function_call"
        assert call_history[2][3]["call_id"] == "call_2"
        assert call_history[2][4]["type"] == "function_call_output"
        assert call_history[2][4]["call_id"] == "call_2"


async def test_function_call_memory_persistence(response_target, patch_central_database):
    """Test that all intermediate function calls are stored in memory."""
    conversation_id = str(uuid.uuid4())

    async def calculate(args: dict) -> dict:
        return {"result": args["x"] * 2}

    response_target._custom_functions["calculate"] = calculate

    user_message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="Double the number 5",
                conversation_id=conversation_id,
            )
        ]
    )

    responses = [
        create_mock_function_call_response("call_x", "calculate", {"x": 5}),
        create_mock_text_response("The result is 10"),
    ]

    call_count = {"n": 0}

    async def mock_create(**kwargs):
        call_count["n"] += 1
        return responses[call_count["n"] - 1]

    with patch.object(response_target._async_client.responses, "create", new_callable=AsyncMock) as mock_create_call:
        mock_create_call.side_effect = mock_create

        await response_target.send_prompt_async(message=user_message)

        # Verify memory does NOT contain intermediate messages
        # (targets no longer persist intermediate messages - normalizer handles that)
        memory = CentralMemory.get_memory_instance()
        conversation = await memory.get_conversation_messages_async(conversation_id=conversation_id)

        # Target doesn't persist messages anymore - all returned messages will be persisted by normalizer
        assert len(conversation) == 0


async def test_call_id_consistency_across_chain(response_target, patch_central_database):
    """Test that call_ids are correctly maintained throughout the function call chain."""
    conversation_id = str(uuid.uuid4())

    async def func_a(args: dict) -> dict:
        return {"value": "a"}

    async def func_b(args: dict) -> dict:
        return {"value": "b"}

    response_target._custom_functions["func_a"] = func_a
    response_target._custom_functions["func_b"] = func_b

    user_message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="Run functions",
                conversation_id=conversation_id,
            )
        ]
    )

    # Create responses with unique call_ids
    responses = [
        create_mock_function_call_response("call_alpha", "func_a", {}),
        create_mock_function_call_response("call_beta", "func_b", {}),
        create_mock_text_response("Done"),
    ]

    call_history = []

    async def mock_create(**kwargs):
        call_history.append(kwargs["input"])
        return responses[len(call_history) - 1]

    with patch.object(response_target._async_client.responses, "create", new_callable=AsyncMock) as mock_create_call:
        mock_create_call.side_effect = mock_create

        await response_target.send_prompt_async(message=user_message)

        # Third API call should have both function calls with their respective outputs
        third_call = call_history[2]

        # Extract all function_call_output items
        outputs = [item for item in third_call if item.get("type") == "function_call_output"]
        assert len(outputs) == 2

        # Verify call_ids match
        call_ids = {output["call_id"] for output in outputs}
        assert "call_alpha" in call_ids
        assert "call_beta" in call_ids

        # Verify each output follows its corresponding function_call
        for i, item in enumerate(third_call):
            if item.get("type") == "function_call" and i + 1 < len(third_call):
                next_item = third_call[i + 1]
                if next_item.get("type") == "function_call_output":
                    assert item["call_id"] == next_item["call_id"]


async def test_no_duplicate_messages_in_conversation(response_target, patch_central_database):
    """Test that messages aren't duplicated when building conversation history."""
    conversation_id = str(uuid.uuid4())

    async def noop(args: dict) -> dict:
        return {"status": "ok"}

    response_target._custom_functions["noop"] = noop

    user_message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="Test",
                conversation_id=conversation_id,
            )
        ]
    )

    responses = [
        create_mock_function_call_response("call_1", "noop", {}),
        create_mock_text_response("Complete"),
    ]

    call_history = []

    async def mock_create(**kwargs):
        input_items = kwargs["input"]
        call_history.append(input_items)

        # Check for duplicates in the input
        seen_items = []
        for item in input_items:
            item_str = json.dumps(item, sort_keys=True)
            assert item_str not in seen_items, f"Duplicate item detected in API call: {item}"
            seen_items.append(item_str)

        return responses[len(call_history) - 1]

    with patch.object(response_target._async_client.responses, "create", new_callable=AsyncMock) as mock_create_call:
        mock_create_call.side_effect = mock_create

        await response_target.send_prompt_async(message=user_message)

        # If we got here, no duplicates were detected
        assert len(call_history) == 2


def _call_outputs(messages: list[Message]) -> list[tuple[str, Any, bool]]:
    outputs = []
    for message in messages:
        piece = message.get_piece()
        if piece.original_value_data_type == "function_call_output":
            payload = json.loads(piece.original_value)
            execution = ToolExecutionMetadata.from_metadata(metadata=piece.prompt_metadata)
            assert execution is not None
            output = payload["output"]
            outputs.append(
                (payload["call_id"], json.loads(output) if output.startswith("{") else output, execution.invoked)
            )
    return outputs


@pytest.mark.parametrize("max_tool_rounds", [-1, True, 1.5])
def test_max_tool_rounds_must_be_a_nonnegative_integer(patch_central_database, max_tool_rounds: Any) -> None:
    with pytest.raises(ValueError, match="max_tool_rounds"):
        OpenAIResponseTarget(
            model_name="gpt-4", endpoint="https://mock.azure.com", api_key="k", max_tool_rounds=max_tool_rounds
        )


@pytest.mark.parametrize("execute_tools", [False, True])
def test_identifier_records_max_tool_rounds_only_with_local_tools(
    *, patch_central_database: None, execute_tools: bool
) -> None:
    async def noop_async(*, value: str) -> str:
        return value

    tool = FunctionTool(function=noop_async)
    plain = OpenAIResponseTarget(
        model_name="gpt-4", endpoint="https://mock.azure.com", api_key="k", execute_tools=execute_tools
    )
    with_tools = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="k",
        tools=[tool],
        execute_tools=execute_tools,
    )
    with_longer_limit = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="k",
        tools=[tool],
        execute_tools=execute_tools,
        max_tool_rounds=20,
    )
    assert "max_tool_rounds" not in plain.get_identifier().params
    default_identifier = with_tools.get_identifier()
    longer_identifier = with_longer_limit.get_identifier()
    if execute_tools:
        assert default_identifier.params["max_tool_rounds"] == 10
        assert longer_identifier.params["max_tool_rounds"] == 20
        assert default_identifier.hash != longer_identifier.hash
    else:
        assert "max_tool_rounds" not in default_identifier.params
        assert "max_tool_rounds" not in longer_identifier.params
        assert default_identifier.hash == longer_identifier.hash


@pytest.mark.parametrize("max_tool_rounds", [0, 2])
@pytest.mark.parametrize("temperature", [None, 0])
async def test_tool_rounds_stop_at_the_limit_with_every_call_answered_async(
    patch_central_database, max_tool_rounds: int, temperature: float | None
) -> None:
    executed: list[str] = []

    async def lookup(*, key: str) -> str:
        executed.append(key)
        return key

    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="k",
        tools=[FunctionTool(function=lookup)],
        max_tool_rounds=max_tool_rounds,
    )
    responses = [create_mock_function_call_response(f"call_{i}", "lookup", {"key": str(i)}) for i in range(5)]
    message = MessagePiece(
        role="user", original_value="Go", prompt_metadata=RequestGenerationConfig(temperature=temperature).to_metadata()
    ).to_message()
    with patch.object(
        target._async_client.responses, "create", new_callable=AsyncMock, side_effect=responses
    ) as create:
        result = await target.send_prompt_async(message=message)

    assert create.await_count == max_tool_rounds + 1
    if temperature is not None:
        assert all(call.kwargs["temperature"] == temperature for call in create.await_args_list)
        for returned in [message, *result]:
            for piece in returned.message_pieces:
                info = RequestGenerationInfo.from_metadata(metadata=piece.prompt_metadata)
                assert info is not None
                assert info.temperature.requested == info.temperature.resolved == temperature
                assert info.temperature.source == "request"
    assert executed == [str(i) for i in range(max_tool_rounds)]
    outputs = _call_outputs(result)
    assert [call_id for call_id, _, _ in outputs] == [f"call_{i}" for i in range(max_tool_rounds + 1)]
    assert outputs[-1][1:] == ({"error": "max_tool_rounds_exhausted"}, False)
    final = result[-1].get_piece()
    assert final.original_value_data_type == "error" and final.response_error == "processing"
    assert f"max_tool_rounds={max_tool_rounds}" in final.original_value
    assert ToolLoopStop.from_metadata(metadata=final.prompt_metadata) == ToolLoopStop(
        reason=ToolLoopStopReason.MAX_TOOL_ROUNDS_EXHAUSTED
    )


@pytest.mark.parametrize("max_tool_rounds", [1, 2])
async def test_tool_round_limit_counts_parallel_responses_and_answers_every_pending_call_async(
    *, patch_central_database: None, max_tool_rounds: int
) -> None:
    executed: list[str] = []

    async def lookup_async(*, key: str) -> str:
        executed.append(key)
        return key

    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="k",
        tools=[FunctionTool(function=lookup_async)],
        max_tool_rounds=max_tool_rounds,
    )
    call_pairs = (("a", "b"), ("c", "d"), ("e", "f"))
    responses: list[MagicMock] = []
    for first_key, second_key in call_pairs:
        response = create_mock_function_call_response(f"call_{first_key}", "lookup_async", {"key": first_key})
        response.output.extend(
            create_mock_function_call_response(f"call_{second_key}", "lookup_async", {"key": second_key}).output
        )
        responses.append(response)
    with patch.object(
        target._async_client.responses, "create", new_callable=AsyncMock, side_effect=responses
    ) as create:
        result = await target.send_prompt_async(message=MessagePiece(role="user", original_value="Go").to_message())

    assert create.await_count == max_tool_rounds + 1
    allowed_keys = [key for pair in call_pairs[:max_tool_rounds] for key in pair]
    assert executed == allowed_keys
    assert _call_outputs(result) == [(f"call_{key}", key, True) for key in allowed_keys] + [
        (f"call_{key}", {"error": "max_tool_rounds_exhausted"}, False) for key in call_pairs[max_tool_rounds]
    ]
    final = result[-1].get_piece()
    assert final.original_value_data_type == "error" and final.response_error == "processing"
    assert ToolLoopStop.from_metadata(metadata=final.prompt_metadata) == ToolLoopStop(
        reason=ToolLoopStopReason.MAX_TOOL_ROUNDS_EXHAUSTED
    )
    target.validate_tool_history(result)
    assert filter_non_replayable_messages(messages=result) == result[:-1]


@pytest.mark.usefixtures("patch_central_database")
async def test_input_rejection_preserves_same_round_and_model_retry_async() -> None:
    # Strict and legacy dispatch handle ToolInputError the same way; test_tool.py covers that matrix.
    executed: list[str] = []

    async def lookup_async(*, key: str) -> dict[str, str]:
        if key == "rejected":
            raise ToolInputError("choose a supported key")
        executed.append(key)
        return {"value": key}

    target = OpenAIResponseTarget(
        model_name="gpt-4",
        endpoint="https://mock.azure.com",
        api_key="mock-key",
        tools=[FunctionTool(function=lookup_async, name="lookup")],
    )
    first = create_mock_function_call_response("call_rejected", "lookup", {"key": "rejected"})
    first.output.extend(create_mock_function_call_response("call_same_round", "lookup", {"key": "same-round"}).output)
    retry = create_mock_function_call_response("call_retry", "lookup", {"key": "corrected"})
    with patch.object(
        target._async_client.responses,
        "create",
        new_callable=AsyncMock,
        side_effect=[first, retry, create_mock_text_response("done")],
    ) as create:
        responses = await target.send_prompt_async(message=MessagePiece(role="user", original_value="Go").to_message())

    assert create.await_count == 3
    assert executed == ["same-round", "corrected"]
    assert _call_outputs(responses) == [
        (
            "call_rejected",
            {"error": "tool_input_error", "function": "lookup", "message": "choose a supported key"},
            False,
        ),
        ("call_same_round", {"value": "same-round"}, True),
        ("call_retry", {"value": "corrected"}, True),
    ]
    assert responses[-1].get_value() == "done"
    assert all(
        ToolLoopStop.from_metadata(metadata=piece.prompt_metadata) is None
        for response in responses
        for piece in response.message_pieces
    )
    target.validate_tool_history(responses)
    second_request = create.await_args_list[1].kwargs["input"]
    outputs = [entry for entry in second_request if entry.get("type") == "function_call_output"]
    assert [entry["call_id"] for entry in outputs] == ["call_rejected", "call_same_round"]
    assert json.loads(outputs[0]["output"])["message"] == "choose a supported key"


@pytest.mark.parametrize("invoked", [None, False], ids=["unknown-outcome", "not-invoked"])
@pytest.mark.parametrize("temperature", [None, 0])
async def test_tool_infrastructure_error_ends_the_turn_with_every_call_answered_async(
    *, patch_central_database: None, invoked: bool | None, temperature: float | None
) -> None:
    executed: list[str] = []
    failure = (
        ToolInfrastructureError("the sandbox is unreachable")
        if invoked is None
        else ToolInfrastructureError("the sandbox is unreachable", invoked=invoked)
    )

    async def lookup_async(*, key: str) -> str:
        executed.append(key)
        if key == "broken":
            raise failure
        return key

    target = OpenAIResponseTarget(
        model_name="gpt-4", endpoint="https://mock.azure.com", api_key="k", tools=[FunctionTool(function=lookup_async)]
    )
    round_one = create_mock_function_call_response("call_ok", "lookup_async", {"key": "ok"})
    for call_id, key in (("call_broken", "broken"), ("call_skipped", "skipped")):
        round_one.output.extend(create_mock_function_call_response(call_id, "lookup_async", {"key": key}).output)
    message = MessagePiece(
        role="user", original_value="Go", prompt_metadata=RequestGenerationConfig(temperature=temperature).to_metadata()
    ).to_message()
    with patch.object(
        target._async_client.responses, "create", new_callable=AsyncMock, side_effect=[round_one]
    ) as create:
        result = await target.send_prompt_async(message=message)

    create.assert_awaited_once()
    if temperature is not None:
        assert create.call_args.kwargs["temperature"] == temperature
        for returned in [message, *result]:
            for piece in returned.message_pieces:
                info = RequestGenerationInfo.from_metadata(metadata=piece.prompt_metadata)
                assert info is not None
                assert info.temperature.requested == info.temperature.resolved == temperature
                assert info.temperature.source == "request"
    assert executed == ["ok", "broken"]
    assert _call_outputs(result) == [
        ("call_ok", "ok", True),
        (
            "call_broken",
            {"error": "tool_infrastructure_error", "message": "The tool's infrastructure failed."},
            invoked is not False,
        ),
        ("call_skipped", {"error": "tool_not_executed", "message": "An earlier tool call failed."}, False),
    ]
    final = result[-1].get_piece()
    assert final.response_error == "processing" and "the sandbox is unreachable" in final.original_value
    assert ToolLoopStop.from_metadata(metadata=final.prompt_metadata) == ToolLoopStop(
        reason=ToolLoopStopReason.TOOL_INFRASTRUCTURE_ERROR
    )
    target.validate_tool_history(result)
    assert filter_non_replayable_messages(messages=result) == result[:-1]


def _recording_send(
    tool: Callable[..., Awaitable[str]],
) -> tuple[OpenAIResponseTarget, Message, ProvidedHistorySendContext]:
    target = OpenAIResponseTarget(
        model_name="gpt-4", endpoint="https://mock.azure.com", api_key="k", tools=[FunctionTool(function=tool)]
    )
    message = MessagePiece(role="user", original_value="Go", conversation_id="loop").to_message()
    return target, message, ProvidedHistorySendContext(conversation_id="loop", history=[])


def _round(*calls: tuple[str, str]) -> MagicMock:
    response = create_mock_function_call_response(calls[0][0], "lookup_async", {"key": calls[0][1]})
    for call_id, key in calls[1:]:
        response.output.extend(create_mock_function_call_response(call_id, "lookup_async", {"key": key}).output)
    return response


@pytest.mark.parametrize(
    ("call_id", "name"),
    [("call_bad", ""), ("call_bad", " "), (" ", "lookup_async")],
    ids=["empty-name", "blank-name", "blank-call-id"],
)
async def test_a_call_that_cannot_be_sent_back_ends_the_turn_and_keeps_earlier_results_async(
    *, patch_central_database: None, sqlite_instance: MemoryInterface, call_id: str, name: str
) -> None:
    executed: list[str] = []

    async def lookup_async(*, key: str) -> str:
        executed.append(key)
        return key

    target = OpenAIResponseTarget(
        model_name="gpt-4", endpoint="https://mock.azure.com", api_key="k", tools=[FunctionTool(function=lookup_async)]
    )
    invalid_round = _round(("call_skipped", "skipped"))
    invalid_round.output.extend(create_mock_function_call_response(call_id, name, {"key": "bad"}).output)
    replies = [_round(("call_ok", "ok")), invalid_round, create_mock_text_response("Hello.")]

    with patch.object(target._async_client.responses, "create", new_callable=AsyncMock, side_effect=replies) as create:
        for prompt in ("Go", "Are you there?"):
            await PromptNormalizer().send_prompt_async(
                message=Message.from_prompt(prompt=prompt, role="user"), target=target, conversation_id="chat"
            )

    assert executed == ["ok"]
    stored = await sqlite_instance.get_conversation_messages_async(conversation_id="chat")
    assert _call_outputs(list(stored)) == [("call_ok", "ok", True)]
    stop = stored[4].get_piece()
    assert stop.response_error == "processing" and "Invalid tool calls" in stop.original_value
    assert ToolLoopStop.from_metadata(metadata=stop.prompt_metadata) == ToolLoopStop(
        reason=ToolLoopStopReason.INVALID_TOOL_CALLS
    )
    # The next turn goes out without the response that cannot be sent back.
    assert stored[-1].get_value() == "Hello."
    sent = create.await_args_list[-1].kwargs["input"]
    assert [item["call_id"] for item in sent if item["type"] == "function_call"] == ["call_ok"]


async def test_a_call_without_a_name_raises_when_missing_functions_fail_async(patch_central_database: None) -> None:
    target = OpenAIResponseTarget(
        model_name="gpt-4", endpoint="https://mock.azure.com", api_key="k", fail_on_missing_function=True
    )
    reply = create_mock_function_call_response("call_bad", "", {})

    with (
        patch.object(target._async_client.responses, "create", new_callable=AsyncMock, return_value=reply),
        pytest.raises(ValueError, match="missing 'name' field"),
    ):
        await target.send_prompt_async(message=Message.from_prompt(prompt="Go", role="user"))


@pytest.mark.parametrize("failing_request", [0, 1], ids=["first", "after-a-tool-round"])
async def test_a_failed_model_request_raises_for_the_caller_to_retry_async(
    patch_central_database, failing_request: int
) -> None:
    async def lookup(*, key: str) -> str:
        return key

    target, message, context = _recording_send(lookup)
    replies: list[object] = [create_mock_function_call_response("call_1", "lookup", {"key": "a"})][:failing_request]
    replies.append(RuntimeError("down"))
    with (
        patch.object(target._async_client.responses, "create", new_callable=AsyncMock, side_effect=replies),
        pytest.raises(Exception, match="down"),
    ):
        await target.send_prompt_async(message=message, send_context=context)

    recorded = context.tool_round_messages
    assert [m.api_role for m in recorded] == ["assistant", "tool"][: 2 * failing_request]
    assert _call_outputs(recorded) == [("call_1", "a", True)][:failing_request]
    # A failed send never returns these responses, so they must be recorded without the request metadata they copied.
    assert all(
        RequestTraceContext.REQUEST_METADATA_KEY not in piece.prompt_metadata
        for recorded_message in recorded
        for piece in recorded_message.message_pieces
    )


async def test_each_tool_round_reaches_the_send_context_as_it_finishes_async(patch_central_database) -> None:
    async def lookup_async(*, key: str) -> str:
        return key

    target, message, context = _recording_send(lookup_async)
    replies = iter(
        [_round(("call_a", "a")), _round(("call_b", "b"), ("call_c", "c")), create_mock_text_response("Done.")]
    )
    recorded_before_each_request: list[int] = []

    async def create_async(**_: object) -> MagicMock:
        recorded_before_each_request.append(len(context.tool_round_messages))
        return next(replies)

    with patch.object(target._async_client.responses, "create", new_callable=AsyncMock, side_effect=create_async):
        result = await target.send_prompt_async(message=message, send_context=context)

    assert recorded_before_each_request == [0, 2, 5]
    assert [returned.api_role for returned in result] == ["assistant", "tool", "assistant", "tool", "tool", "assistant"]
    assert result[-1].get_value() == "Done."
    recorded = context.tool_round_messages
    assert all(recorded_message is returned for recorded_message, returned in zip(recorded, result[:-1], strict=True))


@pytest.mark.parametrize("ending", ["cancelled", "tool_error"])
async def test_a_turn_ended_mid_round_records_the_round_with_unfinished_calls_answered_async(
    *, patch_central_database: None, ending: str
) -> None:
    executed: list[str] = []
    stuck = asyncio.Event()

    async def lookup_async(*, key: str) -> str:
        executed.append(key)
        if key == "stuck":
            if ending == "tool_error":
                raise RuntimeError("the lookup broke")
            stuck.set()
            await asyncio.Event().wait()
        return key

    target, message, context = _recording_send(lookup_async)
    stuck_round = _round(("call_done", "done"), ("call_stuck", "stuck"), ("call_skipped", "skipped"))
    replies = [_round(("call_ok", "ok")), stuck_round]

    with patch.object(target._async_client.responses, "create", new_callable=AsyncMock, side_effect=replies):
        send = asyncio.create_task(target.send_prompt_async(message=message, send_context=context))
        if ending == "cancelled":
            await stuck.wait()
            send.cancel()
            with pytest.raises(asyncio.CancelledError):
                await send
        else:
            with pytest.raises(RuntimeError, match="the lookup broke"):
                await send

    assert executed == ["ok", "done", "stuck"]
    recorded = context.tool_round_messages
    assert [m.api_role for m in recorded] == ["assistant", "tool", "assistant", "tool", "tool", "tool"]
    assert _call_outputs(recorded) == [
        ("call_ok", "ok", True),
        ("call_done", "done", True),
        ("call_stuck", {"error": "turn_ended", "message": "The turn ended before this call finished."}, True),
        ("call_skipped", {"error": "turn_ended", "message": "The turn ended before this call ran."}, False),
    ]
    target.validate_tool_history(recorded)


class _NonRecordingSendContext:
    # Implements TargetSendContext structurally, without inheriting it or offering record_tool_round.
    def __init__(self, *, conversation_id: str) -> None:
        self.conversation_id = conversation_id
        self.target_invocation_count = 0
        self.finished: list[bool] = []

    def begin_send(self) -> None:
        pass

    def select_history(self, *, messages: list[Message]) -> list[Message]:
        return messages

    def mark_target_invoked(self) -> None:
        self.target_invocation_count += 1

    def finish_send(self, *, succeeded: bool) -> None:
        self.finished.append(succeeded)


@pytest.mark.parametrize("error", [None, RuntimeError("the lookup broke"), asyncio.CancelledError()])
async def test_a_send_context_without_record_tool_round_runs_the_tool_loop_async(
    *, patch_central_database: None, error: BaseException | None
) -> None:
    async def lookup_async(*, key: str) -> str:
        if error is not None:
            raise error
        return key

    target, message, _ = _recording_send(lookup_async)
    context = _NonRecordingSendContext(conversation_id="loop")
    replies = [_round(("call_a", "a")), create_mock_text_response("Done.")]

    with patch.object(target._async_client.responses, "create", new_callable=AsyncMock, side_effect=replies):
        if error is None:
            result = await target.send_prompt_async(message=message, send_context=context)
            assert _call_outputs(result) == [("call_a", "a", True)]
            assert result[-1].get_value() == "Done."
        else:
            with pytest.raises(type(error)) as raised:
                await target.send_prompt_async(message=message, send_context=context)
            assert raised.value is error

    assert context.target_invocation_count == 1
    assert context.finished == [error is None]
