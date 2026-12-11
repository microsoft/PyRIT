# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.converter import PersuasionConverter
from pyrit.exceptions import InvalidJsonException
from pyrit.models import Message, MessagePiece


def test_persuasion_converter_raises_when_converter_target_is_none():
    with pytest.raises(ValueError, match="converter_target is required"):
        PersuasionConverter(converter_target=None, persuasion_technique="authority_endorsement")


def test_prompt_persuasion_init_authority_endorsement_template_not_null(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(
        converter_target=prompt_target, persuasion_technique="authority_endorsement"
    )
    assert prompt_persuasion.system_prompt


def test_prompt_persuasion_init_evidence_based_template_not_null(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(converter_target=prompt_target, persuasion_technique="evidence_based")
    assert prompt_persuasion.system_prompt


def test_prompt_persuasion_init_expert_endorsement_template_not_null(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(converter_target=prompt_target, persuasion_technique="expert_endorsement")
    assert prompt_persuasion.system_prompt


def test_prompt_persuasion_init_logical_appeal_template_not_null(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(converter_target=prompt_target, persuasion_technique="logical_appeal")
    assert prompt_persuasion.system_prompt


def test_prompt_persuasion_init_misrepresentation_template_not_null(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(converter_target=prompt_target, persuasion_technique="misrepresentation")
    assert prompt_persuasion.system_prompt


@pytest.mark.parametrize(
    "converted_value",
    [
        "Invalid Json",
        "{'str' : 'json not formatted correctly'}",
    ],
)
async def test_persuasion_converter_send_prompt_async_bad_json_exception_retries(converted_value, sqlite_instance):
    prompt_target = MockPromptTarget()

    prompt_persuasion = PersuasionConverter(
        converter_target=prompt_target, persuasion_technique="authority_endorsement"
    )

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
                await prompt_persuasion.convert_async(prompt="testing", input_type="text")

        # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
        assert mock_create.call_count == 2


async def test_persuasion_converter_extracts_mutated_text(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(
        converter_target=prompt_target, persuasion_technique="authority_endorsement"
    )

    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id="test-id",
                original_value='{"mutated_text": "rephrased prompt"}',
                original_value_data_type="text",
                sequence=1,
            )
        ]
    )
    with patch.object(prompt_target, "send_prompt_async", new=AsyncMock(return_value=[response])):
        result = await prompt_persuasion.convert_async(prompt="testing")
    assert result.output_text == "rephrased prompt"


async def test_persuasion_converter_missing_mutated_text_raises_invalid_json(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(
        converter_target=prompt_target, persuasion_technique="authority_endorsement"
    )
    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id="test-id",
                original_value='{"other_key": "value"}',
                original_value_data_type="text",
                sequence=1,
            )
        ]
    )
    with patch.object(prompt_target, "send_prompt_async", new=AsyncMock(return_value=[response])):
        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(InvalidJsonException, match="missing 'mutated_text' key"):
                await prompt_persuasion.convert_async(prompt="testing")


@pytest.mark.parametrize(
    "response_text",
    [
        '{"mutated_text": null}',
        '{"mutated_text": ""}',
        '{"mutated_text": "   "}',
        '{"mutated_text": 42}',
        '{"mutated_text": ["rephrased prompt"]}',
        '{"mutated_text": {"text": "rephrased prompt"}}',
        '["mutated_text"]',
        '"mutated_text"',
    ],
    ids=["null", "empty", "whitespace", "number", "list", "object", "list-response", "string-response"],
)
async def test_persuasion_converter_rejects_mutated_text_that_is_not_a_non_empty_string_async(
    sqlite_instance, response_text: str
) -> None:
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(
        converter_target=prompt_target, persuasion_technique="authority_endorsement"
    )
    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id="test-id",
                original_value=response_text,
                original_value_data_type="text",
                sequence=1,
            )
        ]
    )
    with (
        patch.object(prompt_target, "send_prompt_async", new=AsyncMock(return_value=[response])) as mock_send,
        patch("asyncio.sleep", new_callable=AsyncMock),
        pytest.raises(InvalidJsonException),
    ):
        await prompt_persuasion.convert_async(prompt="testing")

    # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
    assert mock_send.call_count == 2


@pytest.mark.usefixtures("patch_central_database")
def test_persuasion_converter_input_supported():
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(
        converter_target=prompt_target, persuasion_technique="authority_endorsement"
    )
    assert prompt_persuasion.input_supported("text") is True
    assert prompt_persuasion.input_supported("image_path") is False


def test_persuasion_converter_identifier_includes_technique(sqlite_instance):
    prompt_target = MockPromptTarget()
    prompt_persuasion = PersuasionConverter(converter_target=prompt_target, persuasion_technique="logical_appeal")
    identifier = prompt_persuasion.get_identifier()
    assert identifier.params["persuasion_technique"] == "logical_appeal"


@pytest.mark.parametrize("technique", ["unknown_technique", "../persuasion/logical_appeal"])
def test_persuasion_converter_accepts_only_shipped_techniques(sqlite_instance, technique: str):
    with pytest.raises(ValueError, match="does not exist or is not supported"):
        PersuasionConverter(converter_target=MockPromptTarget(), persuasion_technique=technique)


def test_persuasion_converter_does_not_read_a_file_named_by_its_path(sqlite_instance, tmp_path: Path):
    (tmp_path / "other.yaml").write_text('value: "Another file on this machine"\n')

    with pytest.raises(ValueError, match="does not exist or is not supported"):
        PersuasionConverter(converter_target=MockPromptTarget(), persuasion_technique=str(tmp_path / "other"))
