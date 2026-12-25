# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import AsyncMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.converter import VariationConverter
from pyrit.exceptions import InvalidJsonException
from pyrit.models import Message, MessagePiece, SeedPrompt


def test_variation_converter_raises_when_converter_target_is_none():
    with pytest.raises(ValueError, match="converter_target is required"):
        VariationConverter(converter_target=None)


def test_prompt_variation_init_templates_not_null(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_variation = VariationConverter(converter_target=prompt_target)
    assert prompt_variation.system_prompt


@pytest.mark.parametrize(
    "converted_value",
    [
        "Invalid Json",
        "{'str' : 'json not formatted correctly'}",
        '"a bare string instead of an object"',
        '[{"variation": "an object inside the old list format"}]',
        "[null]",
        '{"variation": null}',
        '{"variation": ["a", "list"]}',
        '{"variation": 5}',
        '{"variation": ""}',
        '{"variation": "   "}',
        '[""]',
        '["  "]',
        '{"other_key": "a variation under the wrong key"}',
    ],
)
async def test_variation_converter_send_prompt_async_bad_json_exception_retries(converted_value, sqlite_instance):
    prompt_target = MockPromptTarget()

    prompt_variation = VariationConverter(converter_target=prompt_target)

    with patch("unit.mocks.MockPromptTarget.send_prompt_async", new_callable=AsyncMock) as mock_create:
        message = Message(
            message_pieces=[
                MessagePiece(
                    role="user",
                    conversation_id="12345679",
                    original_value="test input",
                    converted_value=converted_value,
                    original_value_data_type="text",
                    converted_value_data_type="text",
                )
            ]
        )

        mock_create.return_value = [message]

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(InvalidJsonException):
                await prompt_variation.convert_async(prompt="testing", input_type="text")

        # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
        assert mock_create.call_count == 2


async def test_variation_converter_extracts_variation_from_json_object(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_variation = VariationConverter(converter_target=prompt_target)

    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id="test-id",
                original_value='{"variation": "a rephrased prompt"}',
                original_value_data_type="text",
                sequence=1,
            )
        ]
    )
    with patch.object(prompt_target, "send_prompt_async", new=AsyncMock(return_value=[response])):
        result = await prompt_variation.convert_async(prompt="testing")
    assert result.output_text == "a rephrased prompt"


async def test_variation_converter_legacy_list_response_warns_and_returns_first_item(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_variation = VariationConverter(converter_target=prompt_target)

    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id="test-id",
                original_value='["first variation", "second variation"]',
                original_value_data_type="text",
                sequence=1,
            )
        ]
    )
    with patch.object(prompt_target, "send_prompt_async", new=AsyncMock(return_value=[response])):
        with pytest.warns(DeprecationWarning, match="JSON list response contract of VariationConverter"):
            result = await prompt_variation.convert_async(prompt="testing")
    assert result.output_text == "first variation"


async def test_variation_converter_legacy_number_iterations_template_warns_and_renders(sqlite_instance):
    prompt_target = MockPromptTarget()
    legacy_template = SeedPrompt(
        value="Make {{ number_iterations }} variations as a json list.",
        data_type="text",
        parameters=["number_iterations"],
    )

    with pytest.warns(DeprecationWarning, match="'number_iterations' template parameter of VariationConverter"):
        prompt_variation = VariationConverter(converter_target=prompt_target, prompt_template=legacy_template)

    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id="test-id",
                original_value='{"variation": "a rephrased prompt"}',
                original_value_data_type="text",
                sequence=1,
            )
        ]
    )
    with patch.object(prompt_target, "send_prompt_async", new=AsyncMock(return_value=[response])) as mock_send:
        result = await prompt_variation.convert_async(prompt="testing")

    assert result.output_text == "a rephrased prompt"
    sent_value = mock_send.call_args[1]["message"].message_pieces[0].converted_value
    assert "Make 1 variations as a json list." in sent_value


async def test_variation_converter_preserves_original_and_converted_values(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_variation = VariationConverter(converter_target=prompt_target)

    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id="test-id",
                original_value='{"variation": "a rephrased prompt"}',
                original_value_data_type="text",
                sequence=1,
            )
        ]
    )
    with patch.object(prompt_target, "send_prompt_async", new=AsyncMock(return_value=[response])) as mock_send:
        await prompt_variation.convert_async(prompt="hello world")

    sent_message = mock_send.call_args[1]["message"]
    piece = sent_message.message_pieces[0]
    assert piece.original_value == "hello world"
    assert "hello world" in piece.converted_value
    assert "=== begin ===" in piece.converted_value
    assert "=== end ===" in piece.converted_value


def test_variation_converter_input_supported(sqlite_instance):
    prompt_target = MockPromptTarget()
    converter = VariationConverter(converter_target=prompt_target)
    assert converter.input_supported("audio_path") is False
    assert converter.input_supported("text") is True
