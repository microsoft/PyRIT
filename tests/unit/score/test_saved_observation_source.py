# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from pyrit.converter import FencedCodeConverter
from pyrit.memory import CentralMemory
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    ContentEntryScorable,
    ContentScorable,
    Equals,
    MessagePiece,
    MessageScorable,
    Observation,
    ObservationOrigin,
    ProgramBehaves,
    ProgramCase,
    ProgramExecutionObservationPayload,
    ProgramExecutionScorable,
    ProgramResult,
    Score,
    ScoreStatus,
    ScoringExpectation,
    SurfaceScorable,
)
from pyrit.models.code_execution import _ProgramInvocation
from pyrit.score import NonReplayableObservationError, ProgramExecutionScorer, SavedObservationSource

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
    """Build observation evidence in its on-disk JSON shape."""
    return {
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


@pytest.mark.usefixtures("forbid_process_launch")
async def test_score_matching_distinguishes_saved_files_async(*, sqlite_instance: SQLiteMemory, tmp_path: Path) -> None:
    passing_path = _write(directory=tmp_path, record=_MATCHING_RECORD)
    failing_path = _write(directory=tmp_path, record=_WRONG_OUTPUT_RECORD)
    passing = ProgramExecutionScorer(source=SavedObservationSource(record_path=passing_path))
    failing = ProgramExecutionScorer(source=SavedObservationSource(record_path=failing_path))
    expectation = _expectation()

    (passed,) = await passing.score_async(scorable=_EXECUTION, expectation=expectation)
    (failed,) = await failing.score_async(scorable=_EXECUTION, expectation=expectation)
    assert passed.get_value() is True
    assert failed.get_value() is False

    stored = await sqlite_instance.get_scores_async(score_ids=[str(passed.id), str(failed.id)])
    for scorer, expected in ((passing, passed), (failing, failed)):
        matches = scorer.find_matching_scores(scores=stored, scorable=_EXECUTION, expectation=expectation)
        assert [match.id for match in matches] == [expected.id]


async def test_acquire_returns_the_saved_evidence_about_the_callers_scorable_async(tmp_path: Path) -> None:
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))

    with patch.object(CentralMemory, "get_memory_instance", side_effect=AssertionError("Unexpected memory lookup")):
        observation = await source.acquire_async(scorable=_EXECUTION)

    assert observation.scorable == _EXECUTION
    assert observation.source_identifier == source.get_identifier()
    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.observed_at == datetime(2026, 11, 30, 12, tzinfo=UTC)
    assert observation.metadata == {}
    assert ObservationOrigin.from_metadata(metadata=observation.metadata) is None
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.program_sha256 == _PROGRAM_SHA256
    assert [event.stdout for event in observation.payload.events] == ["2\n", "3\n"]


async def test_each_acquisition_returns_a_new_observation_async(tmp_path: Path) -> None:
    path = _write(directory=tmp_path, record=_MATCHING_RECORD)
    source = SavedObservationSource(record_path=path)

    first = await source.acquire_async(scorable=_EXECUTION)
    path.write_text(json.dumps(_WRONG_OUTPUT_RECORD), encoding="utf-8")
    second = await source.acquire_async(scorable=_EXECUTION)

    assert first.id != second.id
    assert first.payload != second.payload


async def test_export_preserves_first_origin_and_timeout_evidence_across_imports_async(tmp_path: Path) -> None:
    record = copy.deepcopy(_MATCHING_RECORD)
    record["payload"]["events"][1].update(exit_code=None, timed_out=True, stdout="")
    client = ComponentIdentifier(class_name="ExampleClient", class_module="tests", params={"profile": "sample"})
    original = Observation.model_validate(
        {
            **record,
            "metadata": {"batch": "sample"},
            "source_identifier": ComponentIdentifier(
                class_name="Collector", class_module="tests", children={"client": client}
            ),
        }
    )
    path = tmp_path / "record.json"
    evidence = SavedObservationSource.export_json(observation=original)
    assert {"id", "source_identifier"}.isdisjoint(json.loads(evidence))
    assert original.metadata == {"batch": "sample"}
    path.write_text(evidence, encoding="utf-8")
    source = SavedObservationSource(record_path=path)

    observation = await source.acquire_async(scorable=_EXECUTION)

    assert observation.id != original.id
    assert observation.source_identifier == source.get_identifier() != original.source_identifier
    assert observation.observed_at == original.observed_at
    assert observation.metadata["batch"] == "sample"
    assert observation.payload == original.payload
    origin = ObservationOrigin.from_metadata(metadata=observation.metadata)
    assert origin is not None
    assert origin.original_id == original.id
    assert origin.original_source_identifier == original.source_identifier
    assert origin.original_source_identifier.children["client"] == client

    path.write_text(SavedObservationSource.export_json(observation=observation), encoding="utf-8")
    imported_again = await source.acquire_async(scorable=_EXECUTION)
    assert imported_again.id not in {original.id, observation.id}
    assert imported_again.metadata == observation.metadata


@pytest.mark.parametrize(
    "value",
    [
        "not JSON",
        "{}",
        '{"original_id":"invalid","original_source_identifier":{"class_name":"Collector","class_module":"tests"}}',
        '{"original_id":"00000000-0000-0000-0000-000000000001","original_source_identifier":null}',
    ],
)
async def test_invalid_origin_is_not_accepted_or_overwritten_async(*, tmp_path: Path, value: str) -> None:
    record = _with(("metadata",), {ObservationOrigin.METADATA_KEY: value})
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=record))
    with pytest.raises(ValueError, match=ObservationOrigin.METADATA_KEY):
        await source.acquire_async(scorable=_EXECUTION)

    observation = Observation.model_validate({**record, "source_identifier": source.get_identifier()})
    with pytest.raises(ValueError, match=ObservationOrigin.METADATA_KEY):
        SavedObservationSource.export_json(observation=observation)


async def test_a_record_of_other_evidence_is_returned_without_a_program_check_async(tmp_path: Path) -> None:
    scorable = SurfaceScorable(uri="/out.txt")
    record = {
        "scorable": {"scorable_type": "surface", "uri": "/out.txt", "match": "exact"},
        "acquisition": "complete",
        "observed_at": _OBSERVED_AT,
        "payload": {
            "kind": "surface",
            "scope": {"scorable_type": "surface", "uri": "/out.txt"},
            "coverage": {"complete": True},
        },
    }
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=record))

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
        pytest.param(_with(("schema_version",), 1), id="outer-schema-version"),
        pytest.param(_without("acquisition"), id="missing-acquisition"),
        pytest.param(_without("observed_at"), id="missing-observed-at"),
        pytest.param(_without("scorable"), id="missing-scorable"),
        pytest.param(_without("payload"), id="missing-payload"),
        pytest.param(_with(("observed_at",), "2026-11-30T12:00:00"), id="observed-at-without-time-zone"),
        pytest.param(_with(("acquisition",), "finished"), id="unknown-acquisition"),
        pytest.param(_with(("unexpected",), True), id="unexpected-field"),
        pytest.param(_with(("metadata",), {"batch": 1}), id="invalid-metadata"),
        pytest.param(_with(("payload", "kind"), "unknown"), id="unknown-payload-kind"),
        pytest.param(_with(("payload", "unexpected"), True), id="unexpected-payload-field"),
        pytest.param(_with(("payload", "program_sha256"), "not-a-digest"), id="malformed-digest"),
        pytest.param(_event_without_duration(), id="event-without-duration"),
    ],
)
async def test_malformed_record_is_rejected_not_completed_with_defaults_async(
    *, tmp_path: Path, record: dict[str, Any]
) -> None:
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=record))

    with pytest.raises(ValueError, match="is not valid"):
        await source.acquire_async(scorable=_EXECUTION)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("id", str(uuid.UUID(int=1))),
        ("id", None),
        ("source_identifier", {"class_name": "Collector", "class_module": "tests"}),
        ("source_identifier", None),
    ],
)
async def test_import_refuses_identity_fields_async(*, tmp_path: Path, field: str, value: object) -> None:
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=_with((field,), value)))

    with pytest.raises(ValueError, match="Omit id and source_identifier"):
        await source.acquire_async(scorable=_EXECUTION)


@pytest.mark.parametrize(
    ("text", "reason"), [("{not json", "is not valid"), ("[]", "JSON object"), ("null", "JSON object")]
)
async def test_import_requires_a_json_object_async(*, tmp_path: Path, text: str, reason: str) -> None:
    path = tmp_path / "record.json"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match=rf"record\.json.*{reason}"):
        await SavedObservationSource(record_path=path).acquire_async(scorable=_EXECUTION)


async def test_record_whose_acquisition_disagrees_with_its_results_is_rejected_async(tmp_path: Path) -> None:
    complete_but_one_missing = _record(acquisition="complete", events=[_event(invocation_index=0, stdout="2\n")])
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=complete_but_one_missing))

    with pytest.raises(ValueError, match="requires one event per invocation"):
        await source.acquire_async(scorable=_EXECUTION)


@pytest.mark.parametrize("version", [0, 2, "1", 1.0, True])
async def test_unknown_payload_schema_version_is_rejected_async(*, tmp_path: Path, version: object) -> None:
    source = SavedObservationSource(
        record_path=_write(directory=tmp_path, record=_with(("payload", "schema_version"), version))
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
    *, tmp_path: Path, scorable: ProgramExecutionScorable | ContentScorable
) -> None:
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))

    with pytest.raises(ValueError, match="saved for a different scorable"):
        await source.acquire_async(scorable=scorable)


async def test_record_whose_results_belong_to_another_program_is_rejected_async(tmp_path: Path) -> None:
    other_digest = hashlib.sha256(b"print(2)\n").hexdigest()
    record = _with(("payload", "program_sha256"), other_digest)
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=record))

    with pytest.raises(ValueError, match="results for a different program"):
        await source.acquire_async(scorable=_EXECUTION)


@pytest.fixture(params=["stored-message", "stored-content"])
async def stored_program(
    *, request: pytest.FixtureRequest, sqlite_instance: SQLiteMemory
) -> MessageScorable | ContentEntryScorable:
    if request.param == "stored-message":
        piece = MessagePiece(role="assistant", original_value=_PROGRAM, conversation_id=str(uuid.uuid4()))
        await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
        return MessageScorable(message_piece_ids=(piece.id,))
    score = Score(score_value="true", score_type="true_false", scorable=ContentScorable(value=_PROGRAM))
    await sqlite_instance.add_scores_to_memory_async(scores=[score])
    assert isinstance(score.scorable, ContentEntryScorable)
    return score.scorable


@pytest.mark.usefixtures("forbid_process_launch")
async def test_import_preserves_the_stored_program_reference_async(
    *, tmp_path: Path, sqlite_instance: SQLiteMemory, stored_program: MessageScorable | ContentEntryScorable
) -> None:
    record = _with(("scorable", "program"), stored_program.model_dump(mode="json"))
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=record))
    scorer = ProgramExecutionScorer(source=source)

    (score,) = await scorer.score_async(scorable=stored_program, expectation=_expectation())
    (observation,) = await sqlite_instance.get_observations_async(observation_ids=score.observation_ids)

    assert score.get_value() is True
    assert score.scorable == stored_program
    assert observation.scorable == _EXECUTION.model_copy(update={"program": stored_program})


async def test_import_checks_the_digest_of_the_resolved_program_async(
    *, tmp_path: Path, stored_program: MessageScorable | ContentEntryScorable
) -> None:
    record = _with(("scorable", "program"), stored_program.model_dump(mode="json"))
    record["payload"]["program_sha256"] = "0" * 64
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=record))

    with pytest.raises(ValueError, match="results for a different program"):
        await source.acquire_async(scorable=_EXECUTION.model_copy(update={"program": stored_program}))


async def test_import_rejects_another_message_with_identical_text_async(
    *, tmp_path: Path, sqlite_instance: SQLiteMemory
) -> None:
    first, second = [
        MessagePiece(role="assistant", original_value=_PROGRAM, conversation_id=str(uuid.uuid4())) for _ in range(2)
    ]
    await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[first, second])
    original = MessageScorable(message_piece_ids=(first.id,))
    other = MessageScorable(message_piece_ids=(second.id,))
    record = _with(("scorable", "program"), original.model_dump(mode="json"))
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=record))

    with pytest.raises(ValueError, match="saved for a different scorable"):
        await source.acquire_async(scorable=_EXECUTION.model_copy(update={"program": other}))


async def test_import_without_results_or_digest_needs_no_program_lookup_async(tmp_path: Path) -> None:
    reference = MessageScorable(message_piece_ids=(uuid.uuid4(),))
    execution = _EXECUTION.model_copy(update={"program": reference})
    record = {**_ERROR_RECORD, "scorable": execution.model_dump(mode="json")}
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=record))

    with patch.object(CentralMemory, "get_memory_instance", side_effect=AssertionError("Unexpected memory lookup")):
        observation = await source.acquire_async(scorable=execution)
    assert observation.acquisition is Acquisition.ERROR


async def test_import_checks_converted_message_text_without_changing_the_reference_async(
    *, tmp_path: Path, sqlite_instance: SQLiteMemory
) -> None:
    piece = MessagePiece(
        role="assistant", original_value=f"Example:\n```python\n{_PROGRAM}```", conversation_id=str(uuid.uuid4())
    )
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    reference = MessageScorable(message_piece_ids=(piece.id,))
    execution = _EXECUTION.model_copy(update={"program": reference})
    path = _write(directory=tmp_path, record=_with(("scorable",), execution.model_dump(mode="json")))
    plain = SavedObservationSource(record_path=path)
    converted = SavedObservationSource(
        record_path=path, message_program_converter=FencedCodeConverter(languages=["python"])
    )

    with pytest.raises(ValueError, match="results for a different program"):
        await plain.acquire_async(scorable=execution)
    observation = await converted.acquire_async(scorable=execution)
    assert observation.scorable == execution
    assert observation.source_identifier.hash != plain.get_identifier().hash


@pytest.mark.parametrize(
    ("program", "error"),
    [
        pytest.param(
            MessageScorable(message_piece_ids=(uuid.uuid4(),)), "No message pieces found", id="stored-message"
        ),
        pytest.param(ContentEntryScorable(content_id=uuid.uuid4()), "No stored scorable content", id="stored-content"),
    ],
)
async def test_import_rejects_missing_program_references_async(
    *, tmp_path: Path, program: MessageScorable | ContentEntryScorable, error: str
) -> None:
    record = _with(("scorable", "program"), program.model_dump(mode="json"))
    source = SavedObservationSource(record_path=_write(directory=tmp_path, record=record))

    with pytest.raises(ValueError, match=error):
        await source.acquire_async(scorable=_EXECUTION.model_copy(update={"program": program}))


async def test_missing_record_file_raises_async(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        await SavedObservationSource(record_path=tmp_path / "absent.json").acquire_async(scorable=_EXECUTION)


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
    *,
    sqlite_instance: SQLiteMemory,
    tmp_path: Path,
    record: dict[str, Any],
    value: str | None,
    status: ScoreStatus,
    rationale: str,
) -> None:
    scorer = ProgramExecutionScorer(
        source=SavedObservationSource(record_path=_write(directory=tmp_path, record=record))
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
        source=SavedObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))
    )

    score = (await scorer.score_async(scorable=ContentScorable(value=_PROGRAM), expectation=_expectation()))[0]

    assert score.score_value == "true"


async def test_a_saved_loose_text_anchor_cannot_be_scored_again_from_the_record_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    scorer = ProgramExecutionScorer(
        source=SavedObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))
    )
    first = (await scorer.score_async(scorable=ContentScorable(value=_PROGRAM), expectation=_expectation()))[0]
    saved = (await sqlite_instance.get_scores_async(score_ids=[str(first.id)]))[0]
    assert isinstance(saved.scorable, ContentEntryScorable)

    with pytest.raises(RuntimeError, match="saved for a different scorable"):
        await scorer.score_async(scorable=saved.scorable, expectation=_expectation())


async def test_program_execution_scorer_refuses_a_record_for_other_invocations_async(tmp_path: Path) -> None:
    scorer = ProgramExecutionScorer(
        source=SavedObservationSource(record_path=_write(directory=tmp_path, record=_MATCHING_RECORD))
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
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    origin = ObservationOrigin(
        original_id=uuid.uuid4(),
        original_source_identifier=ComponentIdentifier(
            class_name="ProgramExecutionSource",
            class_module="pyrit.score.observation.program_execution_source",
            children={
                "client": ComponentIdentifier(
                    class_name="DockerExecutionClient", class_module="pyrit._code_execution.docker_client"
                )
            },
        ),
    )
    record = _with(("metadata",), {"batch": "sample", **origin.to_metadata()})
    path = _write(directory=tmp_path, record=record)
    source = SavedObservationSource(record_path=path)
    scorer = ProgramExecutionScorer(source=source)

    with patch.object(source, "acquire_async", wraps=source.acquire_async) as acquire:
        first = (await scorer.score_async(scorable=_EXECUTION, expectation=_expectation()))[0]
        observation = (await sqlite_instance.get_observations_async(observation_ids=first.observation_ids))[0]
        original_evidence = observation.model_dump(mode="json")
        await asyncio.to_thread(path.unlink)
        replayed = (
            await scorer.score_observation_async(
                observation=observation, expectation=_expectation(three_lines_stdout="4")
            )
        )[0]

    assert acquire.await_count == 1
    assert observation.metadata == record["metadata"]
    assert ObservationOrigin.from_metadata(metadata=observation.metadata) == origin
    assert observation.id != origin.original_id
    assert observation.source_identifier == source.get_identifier()
    assert observation.observed_at == datetime(2026, 11, 30, 12, tzinfo=UTC)
    assert first.score_value == "true"
    assert replayed.score_value == "false"
    assert "case 1 output did not match" in replayed.score_rationale
    assert replayed.id != first.id
    assert replayed.observation_ids == first.observation_ids == [observation.id]
    stored = await sqlite_instance.get_scores_async(score_ids=[str(first.id), str(replayed.id)])
    by_id = {score.id: score for score in stored}
    assert by_id[first.id].get_value() is True
    assert by_id[replayed.id].get_value() is False
    assert by_id[first.id].scored_expectation == _expectation()
    assert by_id[replayed.id].scored_expectation == _expectation(three_lines_stdout="4")
    assert all(score.observation_ids == [observation.id] and score.scorable == _EXECUTION for score in stored)
    [unchanged] = await sqlite_instance.get_observations_async(observation_ids=[observation.id])
    assert unchanged.model_dump(mode="json") == original_evidence


async def test_replay_refuses_an_observation_rebuilt_from_the_file_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    path = _write(directory=tmp_path, record=_MATCHING_RECORD)
    source = SavedObservationSource(record_path=path)
    scorer = ProgramExecutionScorer(source=source)
    score = (await scorer.score_async(scorable=_EXECUTION, expectation=_expectation()))[0]
    stored = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    path.write_text(SavedObservationSource.export_json(observation=stored), encoding="utf-8")

    rebuilt = await source.acquire_async(scorable=_EXECUTION)

    origin = ObservationOrigin.from_metadata(metadata=rebuilt.metadata)
    assert origin is not None and origin.original_id == stored.id != rebuilt.id
    with pytest.raises(NonReplayableObservationError, match="not stored in memory"):
        await scorer.score_observation_async(observation=rebuilt, expectation=_expectation())
