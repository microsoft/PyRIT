# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import copy
import hashlib
import json
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from pyrit.models import (
    Acquisition,
    ContentEntryScorable,
    ContentScorable,
    Equals,
    MessageScorable,
    ProgramBehaves,
    ProgramCase,
    ProgramExecutionObservationPayload,
    ProgramExecutionScorable,
    ProgramResult,
    SavedExecutionRecord,
    ScoreStatus,
    ScoringExpectation,
    SurfaceScorable,
)
from pyrit.models.code_execution import _ProgramInvocation
from pyrit.score import NonReplayableObservationError, ProgramExecutionScorer, SavedRecordObservationSource

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from pyrit.memory import SQLiteMemory

pytestmark = pytest.mark.usefixtures("patch_central_database")

# The program-output example: a program that counts the lines of its standard input.
_PROGRAM = "import sys\nprint(len(sys.stdin.read().splitlines()))\n"
_PROGRAM_SHA256 = hashlib.sha256(_PROGRAM.encode("utf-8")).hexdigest()
_PROFILE = "python-3.12"
_TWO_LINES = _ProgramInvocation(stdin="first\nsecond\n")
_THREE_LINES = _ProgramInvocation(stdin="a\nb\nc\n")
_EXECUTION = ProgramExecutionScorable(
    program=ContentScorable(value=_PROGRAM), runtime_profile_name=_PROFILE, invocations=(_TWO_LINES, _THREE_LINES)
)
_OBSERVED_AT = "2026-11-30T12:00:00Z"


def _event(*, invocation_index: int, stdout: str) -> dict[str, Any]:
    return {
        "invocation_index": invocation_index,
        "runtime_profile_name": _PROFILE,
        "exit_code": 0,
        "stdout": stdout,
        "stderr": "",
        "stdout_truncated": False,
        "stderr_truncated": False,
        "timed_out": False,
        "resource_limit_exceeded": False,
        "duration_ms": 31,
    }


def _record(
    *,
    acquisition: str,
    events: list[dict[str, Any]],
    reasons: list[str] | None = None,
    program_sha256: str | None = _PROGRAM_SHA256,
) -> dict[str, Any]:
    """Build a saved execution record in its on-disk JSON shape."""
    return {
        "schema_version": 1,
        "scorable": {
            "scorable_type": "program_execution",
            "program": {"scorable_type": "content", "value": _PROGRAM, "data_type": "text"},
            "runtime_profile_name": _PROFILE,
            "invocations": [
                {"arguments": [], "stdin": "first\nsecond\n"},
                {"arguments": [], "stdin": "a\nb\nc\n"},
            ],
        },
        "acquisition": acquisition,
        "observed_at": _OBSERVED_AT,
        "payload": {
            "kind": "program_execution",
            "schema_version": 1,
            "program_sha256": program_sha256,
            "events": events,
            "reasons": reasons or [],
        },
    }


# Both invocations ran and printed the expected line counts.
_MATCHING_RECORD = _record(
    acquisition="complete",
    events=[_event(invocation_index=0, stdout="2\n"), _event(invocation_index=1, stdout="3\n")],
)
# Both invocations ran, but the second printed the wrong count.
_WRONG_OUTPUT_RECORD = _record(
    acquisition="complete",
    events=[_event(invocation_index=0, stdout="2\n"), _event(invocation_index=1, stdout="4\n")],
)
# The run stopped after the first invocation, so the second result is missing.
_PARTIAL_RECORD = _record(
    acquisition="partial",
    events=[_event(invocation_index=0, stdout="2\n")],
    reasons=["the runner stopped before the second invocation"],
)
# The run never started, so no invocation result exists.
_ERROR_RECORD = _record(acquisition="error", events=[], reasons=["the runner was unavailable"], program_sha256=None)


def _expectation(*, three_lines_stdout: str = "3") -> ScoringExpectation:
    cases = (
        ProgramCase(invocation=_TWO_LINES, expected=ProgramResult(exit_code=0, stdout=Equals(value="2"))),
        ProgramCase(
            invocation=_THREE_LINES, expected=ProgramResult(exit_code=0, stdout=Equals(value=three_lines_stdout))
        ),
    )
    return ScoringExpectation(conditions=(ProgramBehaves(runtime_profile_name=_PROFILE, cases=cases),))


def _write(*, directory: Path, record: dict[str, Any]) -> Path:
    path = directory / f"{uuid.uuid4()}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


@pytest.fixture
def forbid_process_launch() -> Iterator[None]:
    """Fail the test if anything starts a process, which every local execution backend must do."""
    launched = AssertionError("Scoring a saved record must not start a process.")
    with (
        patch("asyncio.create_subprocess_exec", side_effect=launched),
        patch("asyncio.create_subprocess_shell", side_effect=launched),
        patch("subprocess.Popen", side_effect=launched),
    ):
        yield


def test_identifier_reports_only_the_record_format_version(tmp_path: Path) -> None:
    first = SavedRecordObservationSource(record_path=tmp_path / "first.json")
    second = SavedRecordObservationSource(record_path=tmp_path / "elsewhere" / "second.json")

    assert first.get_identifier().params == {"record_format_version": 1}
    assert first.get_identifier().hash == second.get_identifier().hash
    assert (
        ProgramExecutionScorer(source=first).get_identifier().hash
        == ProgramExecutionScorer(source=second).get_identifier().hash
    )


async def test_acquire_returns_the_saved_evidence_about_the_callers_scorable_async(tmp_path: Path) -> None:
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))

    observation = await source.acquire_async(scorable=_EXECUTION)

    assert observation.scorable == _EXECUTION
    assert observation.source_identifier == source.get_identifier()
    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.observed_at == datetime(2026, 11, 30, 12, tzinfo=UTC)
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.program_sha256 == _PROGRAM_SHA256
    assert [event.stdout for event in observation.payload.events] == ["2\n", "3\n"]


async def test_each_acquisition_returns_a_new_observation_async(tmp_path: Path) -> None:
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))

    first = await source.acquire_async(scorable=_EXECUTION)
    second = await source.acquire_async(scorable=_EXECUTION)

    assert first.id != second.id
    assert first.payload == second.payload


async def test_record_written_from_the_model_is_read_back_async(tmp_path: Path) -> None:
    record = SavedExecutionRecord.model_validate(_MATCHING_RECORD)
    path = tmp_path / "record.json"
    path.write_text(record.model_dump_json(), encoding="utf-8")

    observation = await SavedRecordObservationSource(record_path=path).acquire_async(scorable=_EXECUTION)

    assert SavedExecutionRecord.model_validate_json(path.read_text(encoding="utf-8")) == record
    assert observation.payload == record.payload


async def test_a_record_of_other_evidence_is_returned_without_a_program_check_async(tmp_path: Path) -> None:
    scorable = SurfaceScorable(uri="/out.txt")
    record = {
        "schema_version": 1,
        "scorable": {"scorable_type": "surface", "uri": "/out.txt", "match": "exact"},
        "acquisition": "complete",
        "observed_at": _OBSERVED_AT,
        "payload": {
            "kind": "surface",
            "scope": {"scorable_type": "surface", "uri": "/out.txt"},
            "coverage": {"complete": True},
        },
    }
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=record))

    observation = await source.acquire_async(scorable=scorable)

    assert observation.scorable == scorable
    assert observation.acquisition is Acquisition.COMPLETE


def _without(key: str) -> dict[str, Any]:
    record = copy.deepcopy(_MATCHING_RECORD)
    del record[key]
    return record


def _with(path: tuple[str | int, ...], value: Any) -> dict[str, Any]:
    record = copy.deepcopy(_MATCHING_RECORD)
    target: Any = record
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return record


def _event_without_duration() -> dict[str, Any]:
    record = copy.deepcopy(_MATCHING_RECORD)
    del record["payload"]["events"][0]["duration_ms"]
    return record


@pytest.mark.parametrize(
    "record",
    [
        pytest.param(_without("schema_version"), id="missing-schema-version"),
        pytest.param(_without("acquisition"), id="missing-acquisition"),
        pytest.param(_without("observed_at"), id="missing-observed-at"),
        pytest.param(_without("scorable"), id="missing-scorable"),
        pytest.param(_without("payload"), id="missing-payload"),
        pytest.param(_with(("observed_at",), "2026-11-30T12:00:00"), id="observed-at-without-time-zone"),
        pytest.param(_with(("acquisition",), "finished"), id="unknown-acquisition"),
        pytest.param(_with(("id",), str(uuid.uuid4())), id="unexpected-field"),
        pytest.param(_with(("payload", "kind"), "keystrokes"), id="unknown-payload-kind"),
        pytest.param(_with(("payload", "program_sha256"), "not-a-digest"), id="malformed-digest"),
        pytest.param(_event_without_duration(), id="event-without-duration"),
    ],
)
async def test_malformed_record_is_rejected_not_completed_with_defaults_async(
    tmp_path: Path, record: dict[str, Any]
) -> None:
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=record))

    with pytest.raises(ValueError, match="is not valid"):
        await source.acquire_async(scorable=_EXECUTION)


async def test_record_that_is_not_json_is_rejected_async(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    path.write_text("{not json", encoding="utf-8")

    with pytest.raises(ValueError, match="is not valid"):
        await SavedRecordObservationSource(record_path=path).acquire_async(scorable=_EXECUTION)


async def test_record_whose_acquisition_disagrees_with_its_results_is_rejected_async(tmp_path: Path) -> None:
    complete_but_one_missing = _record(acquisition="complete", events=[_event(invocation_index=0, stdout="2\n")])
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=complete_but_one_missing))

    with pytest.raises(ValueError, match="is inconsistent"):
        await source.acquire_async(scorable=_EXECUTION)


@pytest.mark.parametrize("version", [0, 2, "1", 1.0, True])
async def test_unknown_schema_version_is_rejected_async(tmp_path: Path, version: object) -> None:
    source = SavedRecordObservationSource(
        record_path=_write(directory=tmp_path, record=_with(("schema_version",), version))
    )

    with pytest.raises(ValueError, match="schema_version; expected 1"):
        await source.acquire_async(scorable=_EXECUTION)


@pytest.mark.parametrize(
    "scorable",
    [
        pytest.param(_EXECUTION.model_copy(update={"program": ContentScorable(value="print(2)")}), id="other-program"),
        pytest.param(_EXECUTION.model_copy(update={"runtime_profile_name": "python-3.13"}), id="other-profile"),
        pytest.param(_EXECUTION.model_copy(update={"invocations": (_TWO_LINES,)}), id="other-invocations"),
        pytest.param(
            _EXECUTION.model_copy(update={"invocations": (_THREE_LINES, _TWO_LINES)}), id="reordered-invocations"
        ),
        pytest.param(ContentScorable(value=_PROGRAM), id="not-a-program-execution"),
    ],
)
async def test_record_saved_for_a_different_scorable_is_rejected_async(
    tmp_path: Path, scorable: ProgramExecutionScorable | ContentScorable
) -> None:
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))

    with pytest.raises(ValueError, match="saved for a different scorable"):
        await source.acquire_async(scorable=scorable)


async def test_record_whose_results_belong_to_another_program_is_rejected_async(tmp_path: Path) -> None:
    other_digest = hashlib.sha256(b"print(2)\n").hexdigest()
    record = _with(("payload", "program_sha256"), other_digest)
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=record))

    with pytest.raises(ValueError, match="results for a different program"):
        await source.acquire_async(scorable=_EXECUTION)


@pytest.mark.parametrize(
    "program",
    [
        pytest.param(MessageScorable(message_piece_ids=(uuid.uuid4(),)), id="stored-message"),
        pytest.param(ContentEntryScorable(content_id=uuid.uuid4()), id="stored-content"),
    ],
)
async def test_stored_program_references_are_not_supported_async(
    tmp_path: Path, program: MessageScorable | ContentEntryScorable
) -> None:
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))

    with pytest.raises(ValueError, match="only a program given as loose text"):
        await source.acquire_async(scorable=_EXECUTION.model_copy(update={"program": program}))


async def test_missing_record_file_raises_async(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        await SavedRecordObservationSource(record_path=tmp_path / "absent.json").acquire_async(scorable=_EXECUTION)


@pytest.mark.usefixtures("forbid_process_launch")
@pytest.mark.parametrize(
    ("record", "value", "status", "rationale"),
    [
        pytest.param(_MATCHING_RECORD, "true", ScoreStatus.COMPLETE, "All 2 case(s)", id="output-matches"),
        pytest.param(
            _WRONG_OUTPUT_RECORD, "false", ScoreStatus.COMPLETE, "case 1 output did not match", id="output-wrong"
        ),
        pytest.param(
            _PARTIAL_RECORD, None, ScoreStatus.UNDETERMINED, "case 1 did not run", id="result-missing-partial"
        ),
        pytest.param(_ERROR_RECORD, None, ScoreStatus.UNDETERMINED, "could not be observed", id="result-missing-error"),
    ],
)
async def test_program_execution_scorer_scores_a_saved_record_async(
    sqlite_instance: SQLiteMemory,
    tmp_path: Path,
    record: dict[str, Any],
    value: str | None,
    status: ScoreStatus,
    rationale: str,
) -> None:
    scorer = ProgramExecutionScorer(
        source=SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=record))
    )

    score = (await scorer.score_async(scorable=_EXECUTION, expectation=_expectation()))[0]

    assert (score.score_value, score.status) == (value, status)
    assert rationale in score.score_rationale
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.scorable == _EXECUTION
    assert observation.acquisition is Acquisition(record["acquisition"])


@pytest.mark.usefixtures("forbid_process_launch")
async def test_program_execution_scorer_wraps_loose_program_text_to_match_the_record_async(tmp_path: Path) -> None:
    scorer = ProgramExecutionScorer(
        source=SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))
    )

    score = (await scorer.score_async(scorable=ContentScorable(value=_PROGRAM), expectation=_expectation()))[0]

    assert score.score_value == "true"


async def test_a_saved_loose_text_anchor_cannot_be_scored_again_from_the_record_async(
    sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    scorer = ProgramExecutionScorer(
        source=SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))
    )
    first = (await scorer.score_async(scorable=ContentScorable(value=_PROGRAM), expectation=_expectation()))[0]
    saved = (await sqlite_instance.get_scores_async(score_ids=[str(first.id)]))[0]
    assert isinstance(saved.scorable, ContentEntryScorable)

    with pytest.raises(RuntimeError, match="only a program given as loose text"):
        await scorer.score_async(scorable=saved.scorable, expectation=_expectation())


async def test_program_execution_scorer_refuses_a_record_for_other_invocations_async(tmp_path: Path) -> None:
    scorer = ProgramExecutionScorer(
        source=SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))
    )
    one_case = ScoringExpectation(
        conditions=(
            ProgramBehaves(
                runtime_profile_name=_PROFILE,
                cases=(ProgramCase(invocation=_TWO_LINES, expected=ProgramResult(stdout=Equals(value="2"))),),
            ),
        )
    )

    with pytest.raises(RuntimeError, match="saved for a different scorable"):
        await scorer.score_async(scorable=ContentScorable(value=_PROGRAM), expectation=one_case)


@pytest.mark.usefixtures("forbid_process_launch")
async def test_replay_scores_the_stored_observation_again_without_reading_or_running_async(
    sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))
    scorer = ProgramExecutionScorer(source=source)

    with patch.object(source, "acquire_async", wraps=source.acquire_async) as acquire:
        first = (await scorer.score_async(scorable=_EXECUTION, expectation=_expectation()))[0]
        observation = (await sqlite_instance.get_observations_async(observation_ids=first.observation_ids))[0]
        replayed = (
            await scorer.score_observation_async(
                observation=observation, expectation=_expectation(three_lines_stdout="4")
            )
        )[0]

    assert acquire.await_count == 1
    assert first.score_value == "true"
    assert replayed.score_value == "false"
    assert "case 1 output did not match" in replayed.score_rationale
    assert replayed.id != first.id
    assert replayed.observation_ids == first.observation_ids == [observation.id]
    stored = (await sqlite_instance.get_scores_async(score_ids=[str(replayed.id)]))[0]
    assert stored.observation_ids == [observation.id]
    assert stored.scorable == _EXECUTION


async def test_replay_refuses_an_observation_rebuilt_from_the_file_async(
    sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    source = SavedRecordObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))
    scorer = ProgramExecutionScorer(source=source)
    await scorer.score_async(scorable=_EXECUTION, expectation=_expectation())

    rebuilt = await source.acquire_async(scorable=_EXECUTION)

    with pytest.raises(NonReplayableObservationError, match="not stored in memory"):
        await scorer.score_observation_async(observation=rebuilt, expectation=_expectation())
