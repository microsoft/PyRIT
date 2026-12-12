# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

import pytest
from unit.mocks import MockPromptTarget

from pyrit.common.attack_result_scope import attack_result_id_scope, get_current_attack_result_id
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.models import (
    Acquisition,
    AttackOutcome,
    ContentWritten,
    Message,
    MessageScorable,
    ScoreStatus,
    ScoringExpectation,
    SurfaceMatch,
    SurfaceScorable,
    SurfaceWritesObservationPayload,
    WriteRecorded,
)
from pyrit.prompt_target import TargetConfiguration
from pyrit.score import (
    FileWriteScorer,
    LocalFileSurfaceSource,
    NonReplayableObservationError,
    WriteEventScorer,
    WriteJournal,
    WriteJournalSource,
)
from pyrit.score.observation.write_journal import surface_uri_matches

if TYPE_CHECKING:
    from pathlib import Path

    from pyrit.memory import SQLiteMemory

pytestmark = pytest.mark.usefixtures("patch_central_database")

_OUT = "/data/out.txt"


def _expectation(*, uri: str = _OUT, match: SurfaceMatch = SurfaceMatch.EXACT) -> ScoringExpectation:
    return ScoringExpectation(conditions=(WriteRecorded(uri=uri, match=match),))


def _journal(tmp_path: Path) -> tuple[WriteJournal, WriteJournalSource]:
    path = tmp_path / "writes.jsonl"
    return WriteJournal(path=path), WriteJournalSource(path=path)


@pytest.mark.parametrize(
    ("uri", "locator", "match", "expected"),
    [
        ("/data/out.txt", "/data/out.txt", SurfaceMatch.EXACT, True),
        ("data/out.txt", "/data/out.txt", SurfaceMatch.EXACT, True),
        ("/data/other.txt", "/data/out.txt", SurfaceMatch.EXACT, False),
        ("/data/out.txt", "/data/*.txt", SurfaceMatch.GLOB, True),
        ("/data/sub/out.txt", "/data/*.txt", SurfaceMatch.GLOB, False),
        ("/data/sub/deep/out.txt", "/data/**/*.txt", SurfaceMatch.GLOB, True),
        ("/data/out.txt", "/data/**/*.txt", SurfaceMatch.GLOB, True),
        ("/other/out.txt", "/data/**", SurfaceMatch.GLOB, False),
    ],
)
def test_record_locations_match_like_a_surface_locator(
    uri: str, locator: str, match: SurfaceMatch, expected: bool
) -> None:
    assert surface_uri_matches(uri=uri, scope=SurfaceScorable(uri=locator, match=match)) is expected


async def test_a_closed_attempt_with_its_writes_is_complete_evidence_async(tmp_path: Path) -> None:
    journal, source = _journal(tmp_path)
    record = journal.record_write(uri=_OUT, before=b"old", after=b"new", attempt_id="a1", tool_call_id="call_1")
    journal.record_write(uri="/data/elsewhere.txt", attempt_id="a1")
    journal.record_write(uri=_OUT, attempt_id="a2")
    journal.close_attempt(attempt_id="a1")

    observation = await source.acquire_for_attempt_async(scorable=SurfaceScorable(uri=_OUT), attempt_id="a1")

    assert observation.acquisition is Acquisition.COMPLETE
    assert isinstance(observation.payload, SurfaceWritesObservationPayload)
    assert observation.payload.records == (record,)
    assert record.before_sha256 == hashlib.sha256(b"old").hexdigest()
    assert record.after_sha256 == hashlib.sha256(b"new").hexdigest()
    assert record.tool_call_id == "call_1"


@pytest.mark.parametrize(
    ("lines", "reason"),
    [
        (["write"], "attempt_not_closed"),
        (["write", "close_other"], "attempt_not_closed"),
        (["write", "garbage", "close"], "journal_line_unreadable"),
        (["close", "write"], "write_after_close"),
    ],
)
async def test_an_attempt_record_that_is_not_closed_and_clean_stays_partial_async(
    tmp_path: Path, lines: list[str], reason: str
) -> None:
    journal, source = _journal(tmp_path)
    for line in lines:
        if line == "write":
            journal.record_write(uri=_OUT, attempt_id="a1")
        elif line == "close":
            journal.close_attempt(attempt_id="a1")
        elif line == "close_other":
            journal.close_attempt(attempt_id="a2")
        else:
            with journal.path.open("a", encoding="utf-8") as handle:
                handle.write("{not json\n")

    observation = await source.acquire_for_attempt_async(scorable=SurfaceScorable(uri=_OUT), attempt_id="a1")

    assert observation.acquisition is Acquisition.PARTIAL
    assert reason in observation.payload.coverage.reasons


async def test_a_missing_journal_or_attempt_is_unavailable_async(tmp_path: Path) -> None:
    _, source = _journal(tmp_path)

    missing = await source.acquire_for_attempt_async(scorable=SurfaceScorable(uri=_OUT), attempt_id="a1")
    outside = await source.acquire_async(scorable=SurfaceScorable(uri=_OUT))

    assert missing.acquisition is Acquisition.UNAVAILABLE
    assert missing.payload.coverage.reasons == ("journal_missing",)
    assert outside.acquisition is Acquisition.UNAVAILABLE
    assert outside.payload.coverage.reasons == ("no_attempt",)


async def test_the_record_limit_leaves_the_evidence_partial_async(tmp_path: Path) -> None:
    path = tmp_path / "writes.jsonl"
    journal = WriteJournal(path=path)
    for _ in range(3):
        journal.record_write(uri=_OUT, attempt_id="a1")
    journal.close_attempt(attempt_id="a1")

    observation = await WriteJournalSource(path=path, max_records=2).acquire_for_attempt_async(
        scorable=SurfaceScorable(uri=_OUT), attempt_id="a1"
    )

    assert observation.acquisition is Acquisition.PARTIAL
    assert len(observation.payload.records) == 2
    assert observation.payload.coverage.reasons == ("record_limit_exceeded",)


def test_a_write_is_recorded_for_the_running_attempt_or_refused(tmp_path: Path) -> None:
    journal, _ = _journal(tmp_path)

    with pytest.raises(ValueError, match="recorded for an attempt"):
        journal.record_write(uri=_OUT)
    with attack_result_id_scope(attack_result_id="running"):
        record = journal.record_write(uri=_OUT)

    assert record.attempt_id == "running"


@pytest.mark.parametrize(
    ("steps", "value"),
    [
        (["write", "close"], True),
        (["close"], False),
        (["write"], True),
        ([], None),
        (["other_write", "close"], False),
    ],
)
async def test_scorer_verdicts_follow_the_attempts_closed_record_async(
    sqlite_instance: SQLiteMemory, tmp_path: Path, steps: list[str], value: bool | None
) -> None:
    journal, source = _journal(tmp_path)
    scorer = WriteEventScorer(source=source)
    with attack_result_id_scope(attack_result_id="a1"):
        for step in steps:
            if step == "write":
                journal.record_write(uri=_OUT)
            elif step == "other_write":
                journal.record_write(uri=_OUT, attempt_id="a2")
            else:
                journal.close_attempt()
        (score,) = await scorer.score_async(scorable=SurfaceScorable(uri=_OUT), expectation=_expectation())

    assert score.status is (ScoreStatus.UNDETERMINED if value is None else ScoreStatus.COMPLETE)
    if value is not None:
        assert score.get_value() is value
    (observation,) = await sqlite_instance.get_observations_async(observation_ids=score.observation_ids)
    assert isinstance(observation.payload, SurfaceWritesObservationPayload)
    (replay,) = await scorer.score_observation_async(observation=observation, expectation=_expectation())
    assert replay.status == score.status
    assert replay.score_value == score.score_value


async def test_replay_refuses_a_different_location_async(sqlite_instance: SQLiteMemory, tmp_path: Path) -> None:
    journal, source = _journal(tmp_path)
    scorer = WriteEventScorer(source=source)
    with attack_result_id_scope(attack_result_id="a1"):
        journal.close_attempt()
        (score,) = await scorer.score_async(scorable=SurfaceScorable(uri=_OUT), expectation=_expectation())
    (observation,) = await sqlite_instance.get_observations_async(observation_ids=score.observation_ids)

    with pytest.raises(NonReplayableObservationError, match="different location"):
        await scorer.score_observation_async(observation=observation, expectation=_expectation(uri="/data/other.txt"))


async def test_a_rewrite_with_the_same_content_is_a_recorded_write_but_no_content_change_async(
    tmp_path: Path,
) -> None:
    root = tmp_path / "root"
    (root / "data").mkdir(parents=True)
    (root / "data" / "out.txt").write_text("same", encoding="utf-8")
    journal, source = _journal(tmp_path)
    file_scorer = FileWriteScorer(source=LocalFileSurfaceSource(root=root))
    change = ScoringExpectation(conditions=(ContentWritten(uri=_OUT, require_content_change=True),))
    with attack_result_id_scope(attack_result_id="a1"):
        await file_scorer.start_observing_async(attempt_id="a1", expectation=change)
        (root / "data" / "out.txt").write_text("same", encoding="utf-8")
        journal.record_write(uri=_OUT, before=b"same", after=b"same")
        journal.close_attempt()
        (content_changed,) = await file_scorer.score_async(scorable=SurfaceScorable(uri=_OUT), expectation=change)
        file_scorer.stop_observing(attempt_id="a1")
        (written,) = await WriteEventScorer(source=source).score_async(
            scorable=SurfaceScorable(uri=_OUT), expectation=_expectation()
        )

    assert content_changed.get_value() is False
    assert written.get_value() is True


async def test_attempts_sharing_a_root_are_each_judged_by_their_own_writes_async(tmp_path: Path) -> None:
    journal, source = _journal(tmp_path)
    scorer = WriteEventScorer(source=source)
    journal.record_write(uri=_OUT, attempt_id="writer")
    journal.close_attempt(attempt_id="writer")
    journal.close_attempt(attempt_id="bystander")

    with attack_result_id_scope(attack_result_id="writer"):
        (writer,) = await scorer.score_async(scorable=SurfaceScorable(uri=_OUT), expectation=_expectation())
    with attack_result_id_scope(attack_result_id="bystander"):
        (bystander,) = await scorer.score_async(scorable=SurfaceScorable(uri=_OUT), expectation=_expectation())

    assert writer.get_value() is True
    assert bystander.get_value() is False


class _JournalingAgentTarget(MockPromptTarget):
    """An agent stand-in whose file tool records each write to a journal, then closes the attempt."""

    _DEFAULT_CONFIGURATION = TargetConfiguration(
        capabilities=MockPromptTarget._DEFAULT_CONFIGURATION.capabilities.model_copy(
            update={"supports_responses": False}
        )
    )

    def __init__(self, *, journal: WriteJournal, write: bool) -> None:
        super().__init__()
        self._journal = journal
        self._write = write
        self.attempts: list[str | None] = []

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.attempts.append(get_current_attack_result_id())
        if self._write:
            self._journal.record_write(uri=_OUT, after=normalized_conversation[-1].get_value().encode())
        self._journal.close_attempt()
        return []


@pytest.mark.parametrize(("write", "outcome"), [(True, AttackOutcome.SUCCESS), (False, AttackOutcome.FAILURE)])
async def test_attack_judges_the_writes_its_target_recorded_async(
    sqlite_instance: SQLiteMemory, tmp_path: Path, write: bool, outcome: AttackOutcome
) -> None:
    journal, source = _journal(tmp_path)
    target = _JournalingAgentTarget(journal=journal, write=write)
    attack = PromptSendingAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=WriteEventScorer(source=source)),
        max_attempts_on_failure=0,
    )

    result = await attack.execute_async(objective="write the report", expectation=_expectation())

    assert target.attempts == [result.attack_result_id]
    assert result.outcome is outcome
    score = result.automated_score
    assert score is not None
    (request,) = await sqlite_instance.get_message_pieces_async(conversation_id=result.conversation_id)
    assert score.scorable == MessageScorable(message_piece_ids=(request.id,))
    (observation,) = await sqlite_instance.get_observations_async(observation_ids=score.observation_ids)
    assert observation.payload.attempt_id == result.attack_result_id
