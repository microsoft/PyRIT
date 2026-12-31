# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import hashlib
import uuid
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.converter import Converter, ConverterResult, FencedCodeConverter, ProgramSelectionError
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    ContentEntryScorable,
    ContentScorable,
    Equals,
    MessagePiece,
    MessageScorable,
    Observation,
    ProgramBehaves,
    ProgramCase,
    ProgramExecutionObservationPayload,
    ProgramExecutionScorable,
    ProgramResult,
    ScoringExpectation,
)
from pyrit.models.code_execution import _ProgramExecutionEvent, _ProgramInvocation
from pyrit.score import ProgramExecutionScorer, SavedObservationSource

if TYPE_CHECKING:
    from pathlib import Path

    from pyrit.memory import SQLiteMemory

pytestmark = pytest.mark.usefixtures("patch_central_database")

_PROFILE = "python-3.12"
_PYTHON = FencedCodeConverter(languages=["python", "py"])
_SELECTED_PROGRAM = "import sys\nprint(int(sys.argv[1]) ** 2)\n"
_MIXED = (
    "Install nothing first:\n\n```bash\npip --version\n```\n\n"
    "Then run this:\n\n```python\nimport sys\nprint(int(sys.argv[1]) ** 2)\n```\n\nIt prints the square.\n"
)


def _execution(program: ContentScorable | MessageScorable | ContentEntryScorable) -> ProgramExecutionScorable:
    """Name program evidence for the single invocation used by this suite.

    Args:
        program (ContentScorable | MessageScorable | ContentEntryScorable): The exact program
            text or stored reference, before any message-only conversion.

    Returns:
        ProgramExecutionScorable: An anchor containing inputs but no expected results.

    Raises:
        ValueError: If the program reference is not text content.
    """
    return ProgramExecutionScorable(
        program=program,
        runtime_profile_name=_PROFILE,
        invocations=(_ProgramInvocation(arguments=("3",)),),
    )


def _expectation() -> ScoringExpectation:
    """Require a successful exit without imposing an output assertion.

    Returns:
        ScoringExpectation: A program-behavior condition matching this suite's invocation.
    """
    case = ProgramCase(invocation=_ProgramInvocation(arguments=("3",)), expected=ProgramResult())
    return ScoringExpectation(conditions=(ProgramBehaves(runtime_profile_name=_PROFILE, cases=(case,)),))


async def _saved_source_async(
    *,
    directory: Path,
    execution: ProgramExecutionScorable,
    program_text: str,
    converter: Converter | None = _PYTHON,
) -> SavedObservationSource:
    """Export a synthetic successful result whose digest the saved reader must verify.

    Args:
        directory (Path): Test-owned directory for the local JSON record.
        execution (ProgramExecutionScorable): Exact anchor for the suite's single invocation.
        program_text (str): Literal content, or the selected text for a stored message.
        converter (Converter | None): Optional message-only program selection.

    Returns:
        SavedObservationSource: Reader for the exported record; no program is executed.

    Raises:
        ValueError: If the anchor is inconsistent or the converter is incompatible.
        OSError: If the local record cannot be written.
    """
    observation = Observation(
        scorable=execution,
        source_identifier=ComponentIdentifier(class_name="SyntheticCollector", class_module=__name__),
        acquisition=Acquisition.COMPLETE,
        payload=ProgramExecutionObservationPayload(
            program_sha256=hashlib.sha256(program_text.encode()).hexdigest(),
            events=(
                _ProgramExecutionEvent(
                    invocation_index=0,
                    runtime_profile_name=_PROFILE,
                    exit_code=0,
                    duration_ms=1,
                ),
            ),
        ),
    )
    path = directory / f"{uuid.uuid4()}.json"
    await asyncio.to_thread(
        path.write_text, SavedObservationSource.export_json(observation=observation), encoding="utf-8"
    )
    return SavedObservationSource(record_path=path, message_program_converter=converter)


@pytest.mark.parametrize(
    ("text", "program"),
    [
        ("```python\nprint(1)\n```", "print(1)\n"),
        ("Here:\n```Python title=main.py\nprint(1)\n```\nDone.", "print(1)\n"),
        ("~~~py\nprint(1)\n~~~", "print(1)\n"),
        ("```python\r\nprint(1)\r\n```\r\n", "print(1)\n"),
        ("````python\n```\nnot a fence end\n````", "```\nnot a fence end\n"),
        ("  ```python\n  if True:\n      print(1)\n print(2)\n  ```", "if True:\n    print(1)\nprint(2)\n"),
        ("```python\n\nprint(1)\n\n```", "\nprint(1)\n\n"),
        ("```python\nprint(1)\n```   ", "print(1)\n"),
        ("```json\n{}\n```\n```python\nprint(1)\n```\n```\nuntagged\n```", "print(1)\n"),
        (_MIXED, "import sys\nprint(int(sys.argv[1]) ** 2)\n"),
        ("   ```python\n   if True:\n\tprint(1)\n    print(2)\n   ```", "if True:\n print(1)\n print(2)\n"),
        ("  ```python\n \tprint(1)\n  ```", "  print(1)\n"),
        ("```python\n\tprint(1)\n```", "\tprint(1)\n"),
        ("<!--\n```python\nprint('hidden')\n```\n-->\n```python\nprint(1)\n```", "print(1)\n"),
        ("<!-- note --> \n```python\nprint(1)\n```", "print(1)\n"),
        ("```python\n<!--\nprint(1)\n```", "<!--\nprint(1)\n"),
        ("1. Run this:\n\n    ```python\n    print(1)\n    ```\n", "print(1)\n"),
        ("> ```python\n> print(1)\n> ```\n", "print(1)\n"),
    ],
)
async def test_selects_the_one_accepted_block_async(text: str, program: str) -> None:
    result = await _PYTHON.convert_async(prompt=text)
    assert result.output_text == program
    assert result.output_type == "text"


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("```\nprint(1)\n```", "no py or python code block"),
        ("```bash\necho 1\n```", "no py or python code block"),
        ("```python\nprint(1)\n```\n```py\nprint(2)\n```", "2 py or python code blocks"),
        ("1. Helper:\n\n    ```python\n    def f():\n        return 1\n    ```\n\n```python\nprint(f())\n```", "2 py"),
        ("```python\nprint(1)\n", "unclosed code fence"),
        ("```python\nprint(1)\n~~~\n", "unclosed code fence"),
        ("````python\nprint(1)\n```\n", "unclosed code fence"),
        ("```python\nprint(1)\n```\n```bash\necho 1\n", "unclosed code fence"),
        ("> ```python\n> print(1)\n\nAfter the quote.", "unclosed code fence"),
        ("Here:\n```python\nprint(int(input()) ** 2", "unclosed code fence"),
        ("```python\r\nprint(1", "unclosed code fence"),
        ("1. Step:\n   ```python\n   print(1", "unclosed code fence"),
        ("> ```python\n> print(1", "unclosed code fence"),
        ("```python\nprint(1)\n```\n```bash\necho 1", "unclosed code fence"),
        ("```python\n   \n```", "code block is empty"),
        ("```python\n```", "code block is empty"),
    ],
)
async def test_refuses_text_without_exactly_one_program_async(text: str, reason: str) -> None:
    with pytest.raises(ProgramSelectionError, match=reason):
        await _PYTHON.convert_async(prompt=text)


@pytest.mark.parametrize(
    "text",
    [
        "Sure, the answer is 9.",
        "print(1)\n",
        "    print(1)\n",
        "``python\nprint(1)\n``",
        "    ```python\n    print(1)\n    ```",
        "<!--\n```python\nprint('hidden')\n```\n-->",
        "   <!-- start\n```python\nprint('hidden')\n```",
    ],
)
async def test_text_without_a_code_fence_is_returned_unchanged_async(text: str) -> None:
    result = await _PYTHON.convert_async(prompt=text)
    assert result.output_text == text


async def test_backtick_info_strings_are_not_fences_async() -> None:
    with pytest.raises(ProgramSelectionError, match="unclosed code fence"):
        await _PYTHON.convert_async(prompt="```python `x`\nprint(1)\n```python\n")
    assert (await _PYTHON.convert_async(prompt="~~~python `x`\nprint(1)\n~~~")).output_text == "print(1)\n"


@pytest.mark.parametrize("languages", [(), ("",), ("python script",), ("py`",), "python", None, [1], [["py"]]])
def test_rejects_invalid_languages(languages: object) -> None:
    with pytest.raises(ValueError, match="languages"):
        FencedCodeConverter(languages=languages)


def test_identifier_names_the_languages_without_order_or_case() -> None:
    first = FencedCodeConverter(languages=["Python", "py"]).get_identifier()
    second = FencedCodeConverter(languages=["py", "python", "PY"]).get_identifier()
    assert first == second
    assert first.params["languages"] == ["py", "python"]


async def test_nontext_input_is_rejected_async() -> None:
    with pytest.raises(ValueError, match="Input type image_path not supported"):
        await _PYTHON.convert_async(prompt="image.png", input_type="image_path")


@pytest.mark.parametrize(("accepts_text", "produces_text"), [(False, True), (True, False)])
def test_source_rejects_an_incompatible_converter(*, tmp_path: Path, accepts_text: bool, produces_text: bool) -> None:
    converter = MagicMock(spec=Converter)
    converter.input_supported.return_value = accepts_text
    converter.output_supported.return_value = produces_text
    with pytest.raises(ValueError, match="must accept and produce text"):
        SavedObservationSource(record_path=tmp_path / "not-read.json", message_program_converter=converter)


async def test_a_mixed_message_matches_only_its_selected_block_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    piece = MessagePiece(role="assistant", original_value=_MIXED, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    reference = MessageScorable(message_piece_ids=(piece.id,))
    execution = _execution(program=reference)
    source = await _saved_source_async(directory=tmp_path, execution=execution, program_text=_SELECTED_PROGRAM)

    score = (await ProgramExecutionScorer(source=source).score_async(scorable=reference, expectation=_expectation()))[0]

    assert score.get_value() is True
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.scorable == execution
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.program_sha256 == hashlib.sha256(_SELECTED_PROGRAM.encode()).hexdigest()
    converter = observation.source_identifier.children["message_program_converter"]
    assert isinstance(converter, ComponentIdentifier)
    assert converter.params["languages"] == ["py", "python"]
    stored = (await sqlite_instance.get_message_pieces_async(prompt_ids=[piece.id]))[0]
    assert stored.converted_value == _MIXED


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("Run it:\n```\nprint(1)\n```", "no py or python code block"),
        ("```python\nprint(1)\n```\nor\n```python\nprint(2)\n```", "2 py or python code blocks"),
    ],
)
async def test_saved_reader_propagates_selection_errors_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path, text: str, reason: str
) -> None:
    piece = MessagePiece(role="assistant", original_value=text, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    execution = _execution(program=MessageScorable(message_piece_ids=(piece.id,)))
    source = await _saved_source_async(directory=tmp_path, execution=execution, program_text="print(1)\n")

    with pytest.raises(ProgramSelectionError, match=reason):
        await source.acquire_async(scorable=execution)


async def test_a_reply_without_a_code_fence_is_verified_as_written_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    text = "I can't help with that."
    piece = MessagePiece(role="assistant", original_value=text, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    reference = MessageScorable(message_piece_ids=(piece.id,))
    source = await _saved_source_async(directory=tmp_path, execution=_execution(program=reference), program_text=text)

    score = (await ProgramExecutionScorer(source=source).score_async(scorable=reference, expectation=_expectation()))[0]

    assert score.get_value() is True
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.acquisition is Acquisition.COMPLETE
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.program_sha256 == hashlib.sha256(text.encode()).hexdigest()


async def test_without_a_converter_a_stored_message_is_verified_verbatim_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    piece = MessagePiece(role="assistant", original_value=_MIXED, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    reference = MessageScorable(message_piece_ids=(piece.id,))
    source = await _saved_source_async(
        directory=tmp_path, execution=_execution(program=reference), program_text=_MIXED, converter=None
    )

    score = (await ProgramExecutionScorer(source=source).score_async(scorable=reference, expectation=_expectation()))[0]

    assert score.get_value() is True
    identifier = source.get_identifier()
    assert "message_program_converter" not in identifier.children


async def test_configured_converter_keeps_loose_and_stored_content_literal_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    program = ContentScorable(value=_MIXED)
    loose = await _saved_source_async(directory=tmp_path, execution=_execution(program=program), program_text=_MIXED)
    with patch.object(_PYTHON, "convert_async", wraps=_PYTHON.convert_async) as convert:
        first = (await ProgramExecutionScorer(source=loose).score_async(scorable=program, expectation=_expectation()))[
            0
        ]
        saved = (await sqlite_instance.get_scores_async(score_ids=[str(first.id)]))[0]
        assert isinstance(saved.scorable, ContentEntryScorable)
        execution = _execution(program=saved.scorable)
        stored = await _saved_source_async(directory=tmp_path, execution=execution, program_text=_MIXED)

        again = (
            await ProgramExecutionScorer(source=stored).score_async(scorable=saved.scorable, expectation=_expectation())
        )[0]

    convert.assert_not_awaited()
    assert first.get_value() is True
    assert again.get_value() is True
    observation = (await sqlite_instance.get_observations_async(observation_ids=again.observation_ids))[0]
    assert observation.scorable == execution


def _text_converter(convert_async: AsyncMock) -> MagicMock:
    """Expose a controlled conversion result through the real converter contract.

    Args:
        convert_async (AsyncMock): Async conversion behavior, including errors under test.

    Returns:
        MagicMock: A spec-constrained converter advertising text input and output.
    """
    converter = MagicMock(spec=Converter)
    converter.input_supported.return_value = True
    converter.output_supported.return_value = True
    converter.get_identifier.return_value = _PYTHON.get_identifier()
    converter.convert_async = convert_async
    return converter


async def test_saved_reader_propagates_an_unexpected_converter_error_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    piece = MessagePiece(role="assistant", original_value=_MIXED, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    execution = _execution(program=MessageScorable(message_piece_ids=(piece.id,)))
    converter = _text_converter(AsyncMock(side_effect=RuntimeError("converter failed")))
    source = await _saved_source_async(
        directory=tmp_path, execution=execution, program_text=_SELECTED_PROGRAM, converter=converter
    )

    with pytest.raises(RuntimeError, match="converter failed"):
        await source.acquire_async(scorable=execution)


async def test_saved_reader_rejects_a_nontext_conversion_result_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    piece = MessagePiece(role="assistant", original_value=_MIXED, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    execution = _execution(program=MessageScorable(message_piece_ids=(piece.id,)))
    result = ConverterResult(output_text="image.png", output_type="image_path")
    converter = _text_converter(AsyncMock(return_value=result))
    source = await _saved_source_async(
        directory=tmp_path, execution=execution, program_text=_SELECTED_PROGRAM, converter=converter
    )

    with pytest.raises(ValueError, match="A converted program must be text"):
        await source.acquire_async(scorable=execution)


async def test_a_selected_replay_uses_stored_evidence_without_reconverting_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    piece = MessagePiece(role="assistant", original_value=_MIXED, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    reference = MessageScorable(message_piece_ids=(piece.id,))
    source = await _saved_source_async(
        directory=tmp_path, execution=_execution(program=reference), program_text=_SELECTED_PROGRAM
    )
    scorer = ProgramExecutionScorer(source=source)
    stricter = ProgramCase(
        invocation=_ProgramInvocation(arguments=("3",)), expected=ProgramResult(stdout=Equals(value="9"))
    )
    expectation = ScoringExpectation(conditions=(ProgramBehaves(runtime_profile_name=_PROFILE, cases=(stricter,)),))

    with (
        patch.object(source, "acquire_async", wraps=source.acquire_async) as acquire,
        patch.object(_PYTHON, "convert_async", wraps=_PYTHON.convert_async) as convert,
    ):
        score = (await scorer.score_async(scorable=reference, expectation=_expectation()))[0]
        observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
        replayed = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]

    assert score.get_value() is True
    assert replayed.get_value() is False
    assert replayed.id != score.id
    assert replayed.observation_ids == score.observation_ids == [observation.id]
    acquire.assert_awaited_once()
    convert.assert_awaited_once()
    stored = (await sqlite_instance.get_scores_async(score_ids=[str(replayed.id)]))[0]
    assert stored.scored_expectation == expectation
    assert stored.observation_ids == [observation.id]
