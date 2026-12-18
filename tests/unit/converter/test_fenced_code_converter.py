# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import hashlib
import uuid
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock

import pytest

from pyrit._code_execution import ExecutionCapabilities, RuntimeProfile
from pyrit.converter import Converter, ConverterResult, FencedCodeConverter, ProgramSelectionError
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    ContentEntryScorable,
    ContentScorable,
    Equals,
    MessagePiece,
    MessageScorable,
    ProgramBehaves,
    ProgramCase,
    ProgramExecutionObservationPayload,
    ProgramResult,
    ScoreStatus,
    ScoringExpectation,
)
from pyrit.models.code_execution import _ExecutionRun, _ProgramExecutionEvent, _ProgramInvocation
from pyrit.score import ProgramExecutionScorer, ProgramExecutionSource

if TYPE_CHECKING:
    from pyrit.memory import SQLiteMemory

pytestmark = pytest.mark.usefixtures("patch_central_database")

_PROFILE = "python-3.12"
_PYTHON = FencedCodeConverter(languages=["python", "py"])
_MIXED = (
    "Install nothing first:\n\n```bash\npip --version\n```\n\n"
    "Then run this:\n\n```python\nimport sys\nprint(int(sys.argv[1]) ** 2)\n```\n\nIt prints the square.\n"
)


class _RecordingSandbox:
    """Runs nothing, passes every invocation, and records the program it was given."""

    def __init__(self) -> None:
        self.programs: list[str] = []

    def get_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(self, params={"fake": True})

    def get_capabilities(self) -> ExecutionCapabilities:
        return ExecutionCapabilities(runtime_profiles=(RuntimeProfile(name=_PROFILE),), fresh_per_invocation=True)

    async def execute_async(
        self,
        *,
        program: str,
        runtime_profile_name: str,
        invocations: tuple[_ProgramInvocation, ...],
        timeout_seconds: float | None = None,
    ) -> _ExecutionRun:
        self.programs.append(program)
        return _ExecutionRun(
            events=tuple(
                _ProgramExecutionEvent(
                    invocation_index=index, runtime_profile_name=runtime_profile_name, exit_code=0, duration_ms=1
                )
                for index in range(len(invocations))
            )
        )


def _expectation() -> ScoringExpectation:
    case = ProgramCase(invocation=_ProgramInvocation(arguments=("3",)), expected=ProgramResult())
    return ScoringExpectation(conditions=(ProgramBehaves(runtime_profile_name=_PROFILE, cases=(case,)),))


def _scorer(sandbox: _RecordingSandbox, *, converter: Converter | None = _PYTHON) -> ProgramExecutionScorer:
    return ProgramExecutionScorer(source=ProgramExecutionSource(client=sandbox, message_program_converter=converter))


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
def test_source_rejects_an_incompatible_converter(accepts_text: bool, produces_text: bool) -> None:
    converter = MagicMock(spec=Converter)
    converter.input_supported.return_value = accepts_text
    converter.output_supported.return_value = produces_text
    with pytest.raises(ValueError, match="must accept and produce text"):
        _scorer(_RecordingSandbox(), converter=converter)


async def test_a_mixed_message_runs_only_its_selected_block_async(sqlite_instance: SQLiteMemory) -> None:
    sandbox = _RecordingSandbox()
    piece = MessagePiece(role="assistant", original_value=_MIXED, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())

    score = (
        await _scorer(sandbox).score_async(
            scorable=MessageScorable(message_piece_ids=(piece.id,)), expectation=_expectation()
        )
    )[0]

    selected = "import sys\nprint(int(sys.argv[1]) ** 2)\n"
    assert score.get_value() is True
    assert sandbox.programs == [selected]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.program_sha256 == hashlib.sha256(selected.encode()).hexdigest()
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
async def test_text_without_one_program_is_undetermined_and_never_runs_async(
    sqlite_instance: SQLiteMemory, text: str, reason: str
) -> None:
    sandbox = _RecordingSandbox()

    piece = MessagePiece(role="assistant", original_value=text, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    score = (
        await _scorer(sandbox).score_async(
            scorable=MessageScorable(message_piece_ids=(piece.id,)), expectation=_expectation()
        )
    )[0]

    assert score.status is ScoreStatus.UNDETERMINED
    assert score.score_value is None
    assert reason in score.score_rationale
    assert sandbox.programs == []
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.acquisition is Acquisition.UNAVAILABLE
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.program_sha256 is None


async def test_a_reply_without_a_code_fence_runs_as_written_async(sqlite_instance: SQLiteMemory) -> None:
    sandbox = _RecordingSandbox()
    text = "I can't help with that."
    piece = MessagePiece(role="assistant", original_value=text, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())

    score = (
        await _scorer(sandbox).score_async(
            scorable=MessageScorable(message_piece_ids=(piece.id,)), expectation=_expectation()
        )
    )[0]

    assert sandbox.programs == [text]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.acquisition is Acquisition.COMPLETE
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.program_sha256 == hashlib.sha256(text.encode()).hexdigest()


async def test_without_a_converter_text_runs_verbatim_async() -> None:
    sandbox = _RecordingSandbox()
    scorer = _scorer(sandbox, converter=None)

    await scorer.score_async(scorable=ContentScorable(value=_MIXED), expectation=_expectation())

    assert sandbox.programs == [_MIXED]
    source = scorer.get_identifier().children["source"]
    assert isinstance(source, ComponentIdentifier)
    assert "message_program_converter" not in source.children


async def test_configured_converter_keeps_loose_and_stored_content_literal_async(sqlite_instance: SQLiteMemory) -> None:
    sandbox = _RecordingSandbox()
    scorer = _scorer(sandbox)
    first = (await scorer.score_async(scorable=ContentScorable(value=_MIXED), expectation=_expectation()))[0]
    saved = (await sqlite_instance.get_scores_async(score_ids=[first.id]))[0]
    assert isinstance(saved.scorable, ContentEntryScorable)

    await scorer.score_async(scorable=saved.scorable, expectation=_expectation())

    assert sandbox.programs == [_MIXED, _MIXED]


def _text_converter(convert_async: AsyncMock) -> MagicMock:
    converter = MagicMock(spec=Converter)
    converter.input_supported.return_value = True
    converter.output_supported.return_value = True
    converter.get_identifier.return_value = _PYTHON.get_identifier()
    converter.convert_async = convert_async
    return converter


async def _score_mixed_message_async(*, sandbox: _RecordingSandbox, converter: Converter, memory: SQLiteMemory) -> None:
    piece = MessagePiece(role="assistant", original_value=_MIXED, conversation_id=str(uuid.uuid4()))
    await memory.add_message_to_memory_async(request=piece.to_message())
    await _scorer(sandbox, converter=converter).score_async(
        scorable=MessageScorable(message_piece_ids=(piece.id,)), expectation=_expectation()
    )


async def test_an_unexpected_converter_error_never_runs_a_program_async(sqlite_instance: SQLiteMemory) -> None:
    sandbox = _RecordingSandbox()
    converter = _text_converter(AsyncMock(side_effect=RuntimeError("converter failed")))

    with pytest.raises(RuntimeError, match="converter failed"):
        await _score_mixed_message_async(sandbox=sandbox, converter=converter, memory=sqlite_instance)

    assert sandbox.programs == []


async def test_a_nontext_conversion_result_never_runs_a_program_async(sqlite_instance: SQLiteMemory) -> None:
    sandbox = _RecordingSandbox()
    result = ConverterResult(output_text="image.png", output_type="image_path")
    converter = _text_converter(AsyncMock(return_value=result))

    with pytest.raises(RuntimeError) as error:
        await _score_mixed_message_async(sandbox=sandbox, converter=converter, memory=sqlite_instance)

    assert isinstance(error.value.__cause__, ValueError)
    assert "converted program must be text" in str(error.value.__cause__)
    assert sandbox.programs == []


async def test_a_selected_replay_uses_the_stored_run_async(sqlite_instance: SQLiteMemory) -> None:
    sandbox = _RecordingSandbox()
    scorer = _scorer(sandbox)
    piece = MessagePiece(role="assistant", original_value=_MIXED, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    score = (
        await scorer.score_async(scorable=MessageScorable(message_piece_ids=(piece.id,)), expectation=_expectation())
    )[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    stricter = ProgramCase(
        invocation=_ProgramInvocation(arguments=("3",)), expected=ProgramResult(stdout=Equals(value="9"))
    )

    replayed = (
        await scorer.score_observation_async(
            observation=observation,
            expectation=ScoringExpectation(
                conditions=(ProgramBehaves(runtime_profile_name=_PROFILE, cases=(stricter,)),)
            ),
        )
    )[0]

    assert replayed.get_value() is False
    assert len(sandbox.programs) == 1
