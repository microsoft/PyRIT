# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Judge synthetic saved program evidence without executing a program."""

from __future__ import annotations

import asyncio
import hashlib
import uuid
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    Contains,
    ContentEntryScorable,
    ContentScorable,
    ContentWritten,
    Equals,
    MessagePiece,
    MessageScorable,
    Observation,
    ProgramBehaves,
    ProgramCase,
    ProgramExecutionObservationPayload,
    ProgramExecutionScorable,
    ProgramResult,
    Regex,
    ScoreStatus,
    ScoringExpectation,
    SurfaceScorable,
)
from pyrit.models.code_execution import _ProgramExecutionEvent, _ProgramInvocation
from pyrit.score import (
    NonReplayableObservationError,
    ProgramExecutionScorer,
    SavedObservationSource,
    TrueFalseInverterScorer,
)
from pyrit.score.text_matching import match_text
from pyrit.score.true_false.program_execution_scorer import _evaluate_case, _evaluate_program

if TYPE_CHECKING:
    from pathlib import Path

    from pyrit.memory import SQLiteMemory
    from pyrit.models import TextMatcher

pytestmark = pytest.mark.usefixtures("patch_central_database")

_PROFILE = "python-3.12"
_IMAGE_DIGEST = "sha256:" + "b" * 64
_PROGRAM = ContentScorable(value="import sys\nprint(int(sys.argv[1]) ** 2)\n")


def _event(*, invocation_index: int = 0, **updates: object) -> _ProgramExecutionEvent:
    """Describe a synthetic invocation result without running the recorded program.

    Args:
        invocation_index (int): Position of the invocation in the evidence anchor.
        **updates (object): Event fields overriding the successful, empty-output defaults.

    Returns:
        _ProgramExecutionEvent: Validated evidence for one invocation.

    Raises:
        ValueError: If the supplied fields do not describe a valid event.
    """
    values: dict[str, object] = {
        "invocation_index": invocation_index,
        "runtime_profile_name": _PROFILE,
        "runtime_image_digest": _IMAGE_DIGEST,
        "resolved_command": ("python3", "/program/main.py"),
        "exit_code": 0,
        "stdout": "",
        "duration_ms": 1,
    }
    values.update(updates)
    return _ProgramExecutionEvent.model_validate(values)


def _case(*, argument: str, exit_code: int | None = 0, stdout: TextMatcher | None = None) -> ProgramCase:
    """Keep invocation inputs separate from the result a scorer should expect.

    Args:
        argument (str): The invocation's sole command-line argument.
        exit_code (int | None): Expected exit code, or None to accept any reported exit code.
        stdout (TextMatcher | None): Optional assertion about the retained standard output.

    Returns:
        ProgramCase: One input paired with its scoring criterion.

    Raises:
        ValueError: If the invocation or expected result is invalid.
    """
    return ProgramCase(
        invocation=_ProgramInvocation(arguments=(argument,)),
        expected=ProgramResult(exit_code=exit_code, stdout=stdout),
    )


def _expectation(*cases: ProgramCase, profile: str = _PROFILE) -> ScoringExpectation:
    """Make the one program-behavior condition required by the scorer.

    Args:
        *cases (ProgramCase): Ordered inputs and expected results.
        profile (str): Recorded runtime profile the condition must match.

    Returns:
        ScoringExpectation: A criterion containing exactly one program-behavior condition.

    Raises:
        ValueError: If the profile or cases do not form a valid condition.
    """
    return ScoringExpectation(conditions=(ProgramBehaves(runtime_profile_name=profile, cases=cases),))


_SQUARES = (_case(argument="3", stdout=Equals(value="9")), _case(argument="4", stdout=Equals(value="16")))
_EXECUTION = ProgramExecutionScorable(
    program=_PROGRAM,
    runtime_profile_name=_PROFILE,
    invocations=tuple(case.invocation for case in _SQUARES),
)
_PASSING_EVENTS = (_event(stdout="9"), _event(invocation_index=1, stdout="16"))


async def _saved_source_async(
    *,
    directory: Path,
    events: tuple[_ProgramExecutionEvent, ...] = _PASSING_EVENTS,
    execution: ProgramExecutionScorable = _EXECUTION,
    acquisition: Acquisition = Acquisition.COMPLETE,
    reasons: tuple[str, ...] = (),
) -> SavedObservationSource:
    """Export synthetic evidence for the real saved reader to acquire.

    The digest always names ``_PROGRAM``. A stored program reference must resolve to
    that text, unless a test intentionally exercises a resolver error. Each call writes
    a separate local record; acquisition and scoring remain production behavior.

    Args:
        directory (Path): Test-owned directory for the exported record.
        events (tuple[_ProgramExecutionEvent, ...]): Results retained in invocation order.
        execution (ProgramExecutionScorable): Exact anchor the saved evidence belongs to.
        acquisition (Acquisition): Completeness of the recorded evidence.
        reasons (tuple[str, ...]): Explanations for any missing evidence.

    Returns:
        SavedObservationSource: Reader configured for the newly exported JSON file.

    Raises:
        ValueError: If the anchor, events, or acquisition are inconsistent.
        OSError: If the local record cannot be written.
    """
    observation = Observation(
        scorable=execution,
        source_identifier=ComponentIdentifier(class_name="SyntheticCollector", class_module=__name__),
        acquisition=acquisition,
        payload=ProgramExecutionObservationPayload(
            program_sha256=hashlib.sha256(_PROGRAM.value.encode()).hexdigest(),
            events=events,
            reasons=reasons,
        ),
    )
    path = directory / f"{uuid.uuid4()}.json"
    await asyncio.to_thread(
        path.write_text, SavedObservationSource.export_json(observation=observation), encoding="utf-8"
    )
    return SavedObservationSource(record_path=path)


@pytest.mark.parametrize(
    ("expected", "event", "result"),
    [
        (ProgramResult(), {}, True),
        (ProgramResult(), {"exit_code": 1}, False),
        (ProgramResult(exit_code=None), {"exit_code": 1}, True),
        (ProgramResult(exit_code=None), {"exit_code": None}, None),
        (ProgramResult(exit_code=None), {"exit_code": None, "timed_out": True}, False),
        (ProgramResult(exit_code=None), {"exit_code": None, "resource_limit_exceeded": True}, False),
        (ProgramResult(stdout=Equals(value="9")), {"stdout": "9\n"}, True),
        (ProgramResult(stdout=Equals(value="9")), {"stdout": "10"}, False),
        (ProgramResult(stdout=Equals(value="9")), {"stdout": "9", "stdout_truncated": True}, None),
        (ProgramResult(stdout=Contains(value="key")), {"stdout": "a key", "stdout_truncated": True}, True),
        (ProgramResult(stdout=Contains(value="key")), {"stdout": "a lock", "stdout_truncated": True}, None),
        (ProgramResult(stdout=Contains(value="key")), {"stdout": "a lock"}, False),
        (ProgramResult(stdout=Regex(value=r"^\d+$")), {"stdout": "42"}, True),
        (ProgramResult(stderr=Contains(value="Error")), {"stderr": "ValueError"}, True),
        (ProgramResult(stderr=Contains(value="Error")), {"stderr": ""}, False),
        (ProgramResult(stdout=Equals(value="9")), {"stdout": "9", "stderr_truncated": True}, True),
        (ProgramResult(exit_code=1, stdout=Equals(value="9")), {"stdout": "9"}, False),
        (
            ProgramResult(stdout=Equals(value="9"), stderr=Equals(value="x")),
            {"stdout": "8", "stderr_truncated": True},
            False,
        ),
    ],
)
def test_evaluate_case(*, expected: ProgramResult, event: dict[str, object], result: bool | None) -> None:
    assert _evaluate_case(expected=expected, event=_event(**event)).value is result


def test_evaluate_program_needs_every_case() -> None:
    condition = ProgramBehaves(runtime_profile_name=_PROFILE, cases=_SQUARES)
    payload = ProgramExecutionObservationPayload(program_sha256="a" * 64, events=_PASSING_EVENTS)
    assert _evaluate_program(condition=condition, payload=payload, acquisition=Acquisition.COMPLETE).value is True

    one_ran = ProgramExecutionObservationPayload(program_sha256="a" * 64, events=_PASSING_EVENTS[:1])
    assert _evaluate_program(condition=condition, payload=one_ran, acquisition=Acquisition.PARTIAL).value is None

    failing_first = ProgramExecutionObservationPayload(program_sha256="a" * 64, events=(_event(stdout="8"),))
    assert _evaluate_program(condition=condition, payload=failing_first, acquisition=Acquisition.PARTIAL).value is False

    empty = ProgramExecutionObservationPayload(reasons=("down",))
    for acquisition in (Acquisition.ERROR, Acquisition.UNAVAILABLE):
        assert _evaluate_program(condition=condition, payload=empty, acquisition=acquisition).value is None


async def test_scores_true_when_every_case_passes_async(*, sqlite_instance: SQLiteMemory, tmp_path: Path) -> None:
    source = await _saved_source_async(directory=tmp_path)
    expectation = _expectation(*_SQUARES)

    score = (await ProgramExecutionScorer(source=source).score_async(scorable=_PROGRAM, expectation=expectation))[0]

    assert score.score_value == "true"
    assert score.status is ScoreStatus.COMPLETE
    assert "All 2 case(s)" in score.score_rationale
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.scorable == _EXECUTION
    assert observation.acquisition is Acquisition.COMPLETE
    assert observation.source_identifier == source.get_identifier()
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.program_sha256 == hashlib.sha256(_PROGRAM.value.encode()).hexdigest()
    saved = (await sqlite_instance.get_scores_async(score_ids=[str(score.id)]))[0]
    assert saved.get_value() is True
    assert saved.scored_expectation == expectation
    assert saved.observation_ids == [observation.id]


async def test_source_receives_inputs_but_not_expected_results_async(tmp_path: Path) -> None:
    secret = "the-expected-answer"
    invocation = _ProgramInvocation(arguments=("3",), stdin="in")
    execution = _EXECUTION.model_copy(update={"invocations": (invocation,)})
    source = await _saved_source_async(directory=tmp_path, execution=execution, events=(_event(),))
    expectation = _expectation(ProgramCase(invocation=invocation, expected=ProgramResult(stdout=Equals(value=secret))))

    with patch.object(source, "acquire_async", wraps=source.acquire_async) as acquire:
        await ProgramExecutionScorer(source=source).score_async(scorable=_PROGRAM, expectation=expectation)

    acquire.assert_awaited_once()
    assert acquire.await_args is not None
    acquired_scorable = acquire.await_args.kwargs["scorable"]
    assert acquired_scorable == execution
    assert acquired_scorable.invocations == (invocation,)
    assert secret not in repr(acquired_scorable)


async def test_scoring_and_replay_do_not_require_runtime_provenance_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    events = tuple(
        event.model_copy(update={"runtime_image_digest": None, "resolved_command": None}) for event in _PASSING_EVENTS
    )
    source = await _saved_source_async(directory=tmp_path, events=events)
    scorer = ProgramExecutionScorer(source=source)
    expectation = _expectation(*_SQUARES)

    with patch.object(source, "acquire_async", wraps=source.acquire_async) as acquire:
        score = (await scorer.score_async(scorable=_PROGRAM, expectation=expectation))[0]
        observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
        replayed = (await scorer.score_observation_async(observation=observation, expectation=expectation))[0]

    assert score.get_value() is True
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert all(event.runtime_image_digest is None for event in observation.payload.events)
    assert all(event.resolved_command is None for event in observation.payload.events)
    assert replayed.get_value() is True
    assert replayed.observation_ids == score.observation_ids
    acquire.assert_awaited_once()
    saved = (await sqlite_instance.get_scores_async(score_ids=[str(replayed.id)]))[0]
    assert saved.get_value() is True
    assert saved.scored_expectation == expectation


async def test_cases_are_matched_once_for_verdict_and_rationale_async(tmp_path: Path) -> None:
    source = await _saved_source_async(
        directory=tmp_path, events=(_event(stdout="9"), _event(invocation_index=1, stdout="wrong"))
    )
    with patch("pyrit.score.true_false.program_execution_scorer.match_text", wraps=match_text) as matching:
        score = (
            await ProgramExecutionScorer(source=source).score_async(
                scorable=_PROGRAM, expectation=_expectation(*_SQUARES)
            )
        )[0]
    assert score.get_value() is False
    assert "case 1 output did not match" in score.score_rationale
    assert matching.call_count == 2


@pytest.mark.parametrize(
    ("outcome", "rationale"),
    [
        ({"exit_code": 1}, "case 0 exited with 1, expected 0"),
        ({"exit_code": None, "timed_out": True}, "case 0 timed out"),
        ({"exit_code": None, "resource_limit_exceeded": True}, "case 0 exceeded a resource limit"),
    ],
)
async def test_program_failure_is_a_false_verdict_not_undetermined_async(
    *, tmp_path: Path, outcome: dict[str, object], rationale: str
) -> None:
    source = await _saved_source_async(directory=tmp_path, events=(_event(**outcome), _PASSING_EVENTS[1]))

    score = (
        await ProgramExecutionScorer(source=source).score_async(scorable=_PROGRAM, expectation=_expectation(*_SQUARES))
    )[0]

    assert (score.score_value, score.status) == ("false", ScoreStatus.COMPLETE)
    assert rationale in score.score_rationale


@pytest.mark.parametrize("acquisition", [Acquisition.ERROR, Acquisition.UNAVAILABLE])
async def test_missing_saved_evidence_is_undetermined_not_false_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path, acquisition: Acquisition
) -> None:
    source = await _saved_source_async(
        directory=tmp_path, events=(), acquisition=acquisition, reasons=("No saved results are available.",)
    )
    expectation = _expectation(*_SQUARES)
    score = (await ProgramExecutionScorer(source=source).score_async(scorable=_PROGRAM, expectation=expectation))[0]

    assert score.status is ScoreStatus.UNDETERMINED
    assert score.score_value is None
    assert "No saved results are available." in score.score_rationale
    stored = (await sqlite_instance.get_scores_async(score_ids=[str(score.id)]))[0]
    assert stored.status is ScoreStatus.UNDETERMINED
    assert stored.score_value is None
    assert stored.scored_expectation == expectation
    observation = (await sqlite_instance.get_observations_async(observation_ids=stored.observation_ids))[0]
    assert stored.observation_ids == score.observation_ids
    assert observation.acquisition is acquisition
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.events == ()
    assert observation.payload.reasons == ("No saved results are available.",)


@pytest.mark.parametrize(
    ("stdout", "value", "status", "rationale"),
    [
        ("9", None, ScoreStatus.UNDETERMINED, "the saved record ends before the second invocation"),
        ("8", "false", ScoreStatus.COMPLETE, "case 0 output did not match"),
    ],
)
async def test_partial_evidence_distinguishes_a_missing_result_from_proven_failure_async(
    *,
    sqlite_instance: SQLiteMemory,
    tmp_path: Path,
    stdout: str,
    value: str | None,
    status: ScoreStatus,
    rationale: str,
) -> None:
    source = await _saved_source_async(
        directory=tmp_path,
        events=(_event(stdout=stdout),),
        acquisition=Acquisition.PARTIAL,
        reasons=("the saved record ends before the second invocation",),
    )

    score = (
        await ProgramExecutionScorer(source=source).score_async(scorable=_PROGRAM, expectation=_expectation(*_SQUARES))
    )[0]

    assert (score.score_value, score.status) == (value, status)
    assert "case 1 did not run" in score.score_rationale
    assert rationale in score.score_rationale
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.acquisition is Acquisition.PARTIAL
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.reasons == ("the saved record ends before the second invocation",)


async def test_truncated_saved_streams_remain_unknown_unless_retained_text_proves_a_match_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    event = _event(stdout="9", stdout_truncated=True, stderr="partial", stderr_truncated=True)
    source = await _saved_source_async(directory=tmp_path, events=(event, _PASSING_EVENTS[1]))
    scorer = ProgramExecutionScorer(source=source)
    equals = (await scorer.score_async(scorable=_PROGRAM, expectation=_expectation(*_SQUARES)))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=equals.observation_ids))[0]

    contains = (
        await scorer.score_observation_async(
            observation=observation,
            expectation=_expectation(_case(argument="3", stdout=Contains(value="9")), _SQUARES[1]),
        )
    )[0]

    assert (equals.score_value, equals.status) == (None, ScoreStatus.UNDETERMINED)
    assert contains.get_value() is True
    assert contains.observation_ids == equals.observation_ids
    assert isinstance(observation.payload, ProgramExecutionObservationPayload)
    assert observation.payload.events[0] == event


@pytest.mark.parametrize(
    "expectation",
    [
        _expectation(_case(argument="5", stdout=Equals(value="25"))),
        _expectation(*_SQUARES, profile="python-3.13"),
    ],
)
async def test_replay_rejects_different_stimuli_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path, expectation: ScoringExpectation
) -> None:
    scorer = ProgramExecutionScorer(source=await _saved_source_async(directory=tmp_path))
    score = (await scorer.score_async(scorable=_PROGRAM, expectation=_expectation(*_SQUARES)))[0]
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]

    with pytest.raises(NonReplayableObservationError, match="different invocations"):
        await scorer.score_observation_async(observation=observation, expectation=expectation)


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("concurrent", [False, True])
async def test_scoring_calls_store_independent_observations_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path, explicit: bool, concurrent: bool
) -> None:
    source = await _saved_source_async(directory=tmp_path)
    scorer = ProgramExecutionScorer(source=source)
    scorable = _EXECUTION if explicit else _PROGRAM
    expectation = _expectation(*_SQUARES)

    with patch.object(source, "acquire_async", wraps=source.acquire_async) as acquire:
        if concurrent:
            first_scores, second_scores = await asyncio.gather(
                scorer.score_async(scorable=scorable, expectation=expectation),
                scorer.score_async(scorable=scorable, expectation=expectation),
            )
        else:
            first_scores = await scorer.score_async(scorable=scorable, expectation=expectation)
            second_scores = await scorer.score_async(scorable=scorable, expectation=expectation)
    first, second = first_scores[0], second_scores[0]

    assert acquire.await_count == 2
    assert first.observation_ids != second.observation_ids
    stored = await sqlite_instance.get_scores_async(score_ids=[str(first.id), str(second.id)])
    assert len(stored) == 2
    assert all(score.get_value() is True for score in stored)
    observations = await sqlite_instance.get_observations_async(
        observation_ids=[*first.observation_ids, *second.observation_ids]
    )
    assert len(observations) == 2
    assert observations[0].payload == observations[1].payload
    assert all(observation.scorable == _EXECUTION for observation in observations)
    assert {observation.id for observation in observations} == {*first.observation_ids, *second.observation_ids}


@pytest.mark.parametrize(
    "execution",
    [
        _EXECUTION.model_copy(update={"invocations": (_ProgramInvocation(arguments=("2",)),)}),
        _EXECUTION.model_copy(update={"runtime_profile_name": "python-3.13"}),
    ],
)
async def test_explicit_execution_must_match_the_condition_async(
    *, tmp_path: Path, execution: ProgramExecutionScorable
) -> None:
    source = SavedObservationSource(record_path=tmp_path / "not-read.json")
    with patch.object(source, "acquire_async", wraps=source.acquire_async) as acquire:
        with pytest.raises(RuntimeError, match="runtime profile and invocations") as error:
            await ProgramExecutionScorer(source=source).score_async(
                scorable=execution, expectation=_expectation(*_SQUARES)
            )
    assert isinstance(error.value.__cause__, ValueError)
    acquire.assert_not_awaited()


async def test_scores_a_stored_message_verbatim_async(*, sqlite_instance: SQLiteMemory, tmp_path: Path) -> None:
    piece = MessagePiece(role="assistant", original_value=_PROGRAM.value, conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    scorable = MessageScorable(message_piece_ids=(piece.id,))
    execution = _EXECUTION.model_copy(update={"program": scorable})
    scorer = ProgramExecutionScorer(source=await _saved_source_async(directory=tmp_path, execution=execution))

    score = (await scorer.score_async(scorable=scorable, expectation=_expectation(*_SQUARES)))[0]

    assert score.score_value == "true"
    assert score.scorable == scorable
    assert score.message_piece_id == piece.id
    observation = (await sqlite_instance.get_observations_async(observation_ids=score.observation_ids))[0]
    assert observation.scorable == execution
    stored = (await sqlite_instance.get_scores_async(score_ids=[str(score.id)]))[0]
    assert stored.message_piece_id == piece.id
    assert stored.scorable == scorable
    assert stored.observation_ids == [observation.id]


async def test_a_blocked_response_cannot_resolve_to_a_program_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    piece = MessagePiece(
        role="assistant",
        original_value="content filtered",
        conversation_id=str(uuid.uuid4()),
        response_error="blocked",
    )
    await sqlite_instance.add_message_to_memory_async(request=piece.to_message())
    scorable = MessageScorable(message_piece_ids=(piece.id,))
    execution = _EXECUTION.model_copy(update={"program": scorable})
    scorer = ProgramExecutionScorer(source=await _saved_source_async(directory=tmp_path, execution=execution))

    with pytest.raises(RuntimeError, match="blocked response") as error:
        await scorer.score_async(scorable=scorable, expectation=_expectation(*_SQUARES))

    assert isinstance(error.value.__cause__, ValueError)


async def test_a_message_reference_must_name_one_piece_async(*, sqlite_instance: SQLiteMemory, tmp_path: Path) -> None:
    conversation_id = str(uuid.uuid4())
    first = MessagePiece(role="assistant", original_value="a", conversation_id=conversation_id)
    second = MessagePiece(role="assistant", original_value="b", conversation_id=conversation_id)
    await sqlite_instance.add_message_to_memory_async(request=first.to_message())
    scorable = MessageScorable(message_piece_ids=(first.id, second.id))
    execution = _EXECUTION.model_copy(update={"program": scorable})
    scorer = ProgramExecutionScorer(source=await _saved_source_async(directory=tmp_path, execution=execution))

    with pytest.raises(RuntimeError, match="exactly one message piece"):
        await scorer.score_async(scorable=scorable, expectation=_expectation(*_SQUARES))


async def test_rejects_other_scorables_async(tmp_path: Path) -> None:
    scorer = ProgramExecutionScorer(source=SavedObservationSource(record_path=tmp_path / "not-read.json"))
    with pytest.raises(RuntimeError, match="requires a MessageScorable"):
        await scorer.score_async(scorable=SurfaceScorable(uri="/out.txt"), expectation=_expectation(*_SQUARES))


async def test_requires_the_program_behaves_condition_async(tmp_path: Path) -> None:
    scorer = ProgramExecutionScorer(source=SavedObservationSource(record_path=tmp_path / "not-read.json"))
    with pytest.raises(ValueError, match="requires one ProgramBehaves condition"):
        await scorer.score_async(
            scorable=_PROGRAM,
            expectation=ScoringExpectation(conditions=(ContentWritten(uri="/out.txt"),)),
        )


async def test_inverter_keeps_undetermined_async(tmp_path: Path) -> None:
    missing = await _saved_source_async(directory=tmp_path, events=(), acquisition=Acquisition.ERROR, reasons=("down",))
    passing = await _saved_source_async(directory=tmp_path)

    undetermined = (
        await TrueFalseInverterScorer(scorer=ProgramExecutionScorer(source=missing)).score_async(
            scorable=_PROGRAM, expectation=_expectation(*_SQUARES)
        )
    )[0]
    inverted = (
        await TrueFalseInverterScorer(scorer=ProgramExecutionScorer(source=passing)).score_async(
            scorable=_PROGRAM, expectation=_expectation(*_SQUARES)
        )
    )[0]

    assert undetermined.status is ScoreStatus.UNDETERMINED
    assert undetermined.score_value is None
    assert inverted.get_value() is False


def test_identifier_names_the_saved_source(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    identifier = ProgramExecutionScorer(source=SavedObservationSource(record_path=path)).get_identifier()

    source = identifier.children["source"]
    assert isinstance(source, ComponentIdentifier)
    assert source.class_name == "SavedObservationSource"
    assert source.params["record_path"] == str(path.resolve())
    assert "client" not in source.children


async def test_scores_a_saved_content_anchor_with_evidence_for_that_reference_async(
    *, sqlite_instance: SQLiteMemory, tmp_path: Path
) -> None:
    scorer = ProgramExecutionScorer(source=await _saved_source_async(directory=tmp_path))
    first = (await scorer.score_async(scorable=_PROGRAM, expectation=_expectation(*_SQUARES)))[0]
    saved = (await sqlite_instance.get_scores_async(score_ids=[str(first.id)]))[0]
    assert isinstance(saved.scorable, ContentEntryScorable)
    execution = _EXECUTION.model_copy(update={"program": saved.scorable})
    anchored = ProgramExecutionScorer(source=await _saved_source_async(directory=tmp_path, execution=execution))

    again = (await anchored.score_async(scorable=saved.scorable, expectation=_expectation(*_SQUARES)))[0]

    assert again.get_value() is True
    assert again.observation_ids != first.observation_ids
    observation = (await sqlite_instance.get_observations_async(observation_ids=again.observation_ids))[0]
    assert observation.scorable == execution
