# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import hashlib
import json
import logging
import sqlite3
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Callable, Coroutine
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta, timezone
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from zoneinfo import ZoneInfo

import pytest
from pydantic import JsonValue
from sqlalchemy import event, func, inspect, select, text
from sqlalchemy.dialects import mssql
from sqlalchemy.exc import OperationalError, SQLAlchemyError, StatementError
from sqlalchemy.orm import Session
from sqlalchemy.util.concurrency import await_only
from unit.async_utils import settle_tasks_async, wait_for_completion_async, wait_for_event_async
from unit.mocks import run_memory_session_async

from pyrit.memory import CentralMemory, MemoryInterface, PromptMemoryEntry, SQLiteMemory
from pyrit.memory.memory_models import (
    ObservationEntry,
    ObservationMessagePieceEntry,
    ObservationSourceIdentifierEntry,
    ScorableContentEntry,
    ScoreEntry,
    ScoreObservationEntry,
)
from pyrit.memory.memory_session import MemorySession, _begin_sqlite_write, _lock_observations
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
    Score,
    ScorerTargetResponsePayload,
    ScoringExpectation,
    SurfaceCoverage,
    SurfaceEntry,
    SurfaceObservationPayload,
    SurfaceScorable,
    ToolEventsObservationPayload,
    ToolExecution,
    TraceCoverage,
    TraceScorable,
    scoring_expectation_fingerprint,
)
from pyrit.models.code_execution import _ProgramExecutionEvent, _ProgramInvocation
from pyrit.models.score.observation import _message_piece_digest, _response_piece_digest
from pyrit.score import ProgramExecutionScorer, SavedObservationSource


def _identifier() -> ComponentIdentifier:
    return ComponentIdentifier(class_name="TestScorer", class_module="tests.unit.memory")


async def _observation_async(
    *,
    memory: MemoryInterface,
    scorable: MessageScorable,
    response_piece_id: uuid.UUID,
    expectation: ScoringExpectation,
) -> Observation:
    scored_piece = (await memory.get_message_pieces_async(prompt_ids=[scorable.message_piece_ids[0]]))[0]
    response_piece = (await memory.get_message_pieces_async(prompt_ids=[response_piece_id]))[0]
    return Observation(
        source_identifier=_identifier(),
        acquisition=Acquisition.COMPLETE,
        scorable=scorable,
        payload=ScorerTargetResponsePayload(
            scored_piece_id=scorable.message_piece_ids[0],
            message_piece_ids=(response_piece_id,),
            message_piece_digests=(_response_piece_digest(response_piece, include_id=True),),
            scored_evidence_digest=_message_piece_digest(
                scored_piece,
                include_id=False,
            ),
            expectation_fingerprint=scoring_expectation_fingerprint(expectation),
        ),
    )


async def test_observations_and_score_links_round_trip_in_order(sqlite_instance: MemoryInterface):
    pieces = [
        MessagePiece(role="assistant", original_value="first", conversation_id=str(uuid.uuid4())),
        MessagePiece(role="assistant", original_value="second", conversation_id=str(uuid.uuid4())),
    ]
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=pieces))
    scorable = MessageScorable(message_piece_ids=(pieces[0].id,))
    expectation = ScoringExpectation(objective="Judge the response")
    observations = [
        (
            await _observation_async(
                memory=sqlite_instance,
                scorable=scorable,
                response_piece_id=piece.id,
                expectation=expectation,
            )
        )
        for piece in pieces
    ]
    score = Score(
        score_value="true",
        score_type="true_false",
        scorable=scorable,
        scored_expectation=expectation,
        observation_ids=[observations[1].id, observations[0].id],
    )

    (await sqlite_instance.add_scores_to_memory_async(scores=[score], observations=observations))

    stored_score = (await sqlite_instance.get_scores_async(score_ids=[score.id]))[0]
    stored_observations = await sqlite_instance.get_observations_async(observation_ids=stored_score.observation_ids)
    assert stored_score.observation_ids == [observations[1].id, observations[0].id]
    assert [observation.id for observation in stored_observations] == stored_score.observation_ids
    assert stored_score.scored_expectation == expectation
    entry = sqlite_instance._query_entries(ObservationEntry)[0]
    assert "score_links" in inspect(entry).unloaded
    assert entry.get_observation().id in {observation.id for observation in observations}


async def test_existing_observation_can_support_another_score(sqlite_instance: MemoryInterface):
    piece = MessagePiece(role="assistant", original_value="response", conversation_id=str(uuid.uuid4()))
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece]))
    scorable = MessageScorable(message_piece_ids=(piece.id,))
    expectation = ScoringExpectation(objective="Judge the response")
    observation = await _observation_async(
        memory=sqlite_instance,
        scorable=scorable,
        response_piece_id=piece.id,
        expectation=expectation,
    )
    first_score = Score(
        score_value="true",
        score_type="true_false",
        scorable=scorable,
        scored_expectation=expectation,
        observation_ids=[observation.id],
    )
    (await sqlite_instance.add_scores_to_memory_async(scores=[first_score], observations=[observation]))
    replay_score = first_score.model_copy(
        update={
            "id": uuid.uuid4(),
            "observation_ids": [observation.id],
        }
    )

    (await sqlite_instance.add_scores_to_memory_async(scores=[replay_score]))

    assert (await sqlite_instance.get_scores_async(score_ids=[replay_score.id]))[0].observation_ids == [observation.id]


async def test_unreferenced_observation_is_not_persisted(sqlite_instance: MemoryInterface):
    piece = MessagePiece(role="assistant", original_value="response", conversation_id=str(uuid.uuid4()))
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece]))
    scorable = MessageScorable(message_piece_ids=(piece.id,))
    expectation = ScoringExpectation(objective="Judge the response")
    observation = await _observation_async(
        memory=sqlite_instance,
        scorable=scorable,
        response_piece_id=piece.id,
        expectation=expectation,
    )
    score = Score(
        score_value="true",
        score_type="true_false",
        scorable=scorable,
        scored_expectation=expectation,
    )

    with pytest.raises(ValueError, match="not referenced"):
        (await sqlite_instance.add_scores_to_memory_async(scores=[score], observations=[observation]))

    assert sqlite_instance._query_entries(ObservationEntry) == []
    assert sqlite_instance._query_entries(ScoreEntry) == []


async def test_missing_observation_link_leaves_no_score(sqlite_instance: MemoryInterface):
    piece = MessagePiece(role="assistant", original_value="response", conversation_id=str(uuid.uuid4()))
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece]))
    scorable = MessageScorable(message_piece_ids=(piece.id,))
    score = Score(
        score_value="true",
        score_type="true_false",
        scorable=scorable,
        observation_ids=[uuid.uuid4()],
    )

    with pytest.raises(ValueError, match="not found in memory"):
        (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    assert sqlite_instance._query_entries(ScoreEntry) == []


async def test_duplicate_message_anchor_preserves_exact_observation_evidence(
    sqlite_instance: MemoryInterface,
):
    original = MessagePiece(
        role="assistant",
        original_value="input",
        conversation_id=str(uuid.uuid4()),
        sequence=0,
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[original]))
    (await sqlite_instance.duplicate_conversation_async(conversation_id=original.conversation_id))
    duplicate = next(piece for piece in (await sqlite_instance.get_message_pieces_async()) if piece.id != original.id)
    response = MessagePiece(
        role="assistant",
        original_value="judgment",
        conversation_id=str(uuid.uuid4()),
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[response]))
    scorable = MessageScorable(message_piece_ids=(duplicate.id,))
    expectation = ScoringExpectation(objective="Judge the response")
    observation = await _observation_async(
        memory=sqlite_instance,
        scorable=scorable,
        response_piece_id=response.id,
        expectation=expectation,
    )
    score = Score(
        score_value="true",
        score_type="true_false",
        message_piece_id=duplicate.id,
        scorable=scorable,
        observation_ids=[observation.id],
    )

    (await sqlite_instance.add_scores_to_memory_async(scores=[score], observations=[observation]))

    stored_score = (await sqlite_instance.get_scores_async(score_ids=[score.id]))[0]
    stored_observation = (await sqlite_instance.get_observations_async(observation_ids=[observation.id]))[0]
    assert stored_score.scorable == MessageScorable(message_piece_ids=(original.id,))
    assert stored_observation.scorable == MessageScorable(message_piece_ids=(duplicate.id,))
    assert stored_observation.payload.scored_piece_id == duplicate.id


async def test_sqlite_protects_observation_message_references(
    sqlite_instance: MemoryInterface,
):
    scored_piece = MessagePiece(
        role="assistant",
        original_value="input",
        conversation_id=str(uuid.uuid4()),
        sequence=0,
    )
    response_piece = MessagePiece(
        role="assistant",
        original_value="judgment",
        conversation_id=str(uuid.uuid4()),
        sequence=0,
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[scored_piece, response_piece]))
    scorable = MessageScorable(message_piece_ids=(scored_piece.id,))
    expectation = ScoringExpectation(objective="Judge the response")
    observation = await _observation_async(
        memory=sqlite_instance,
        scorable=scorable,
        response_piece_id=response_piece.id,
        expectation=expectation,
    )
    score = Score(
        score_value="true",
        score_type="true_false",
        scorable=scorable,
        observation_ids=[observation.id],
    )
    (
        await sqlite_instance.add_scores_to_memory_async(
            scores=[score],
            observations=[observation],
        )
    )

    with pytest.raises(SQLAlchemyError):
        (
            await sqlite_instance.delete_conversation_pieces_after_sequence_async(
                conversation_id=response_piece.conversation_id,
                sequence=-1,
            )
        )
    with pytest.raises(SQLAlchemyError):
        (
            await sqlite_instance.delete_conversation_pieces_after_sequence_async(
                conversation_id=scored_piece.conversation_id,
                sequence=-1,
            )
        )

    assert await sqlite_instance.get_message_pieces_async(prompt_ids=[response_piece.id])


@pytest.fixture
async def file_memory(migrated_db_path: Path) -> AsyncIterator[SQLiteMemory]:
    memory = SQLiteMemory.__new__(SQLiteMemory)
    memory.__init__(db_path=migrated_db_path, skip_schema_migration=True)
    try:
        yield memory
    finally:
        await memory.dispose_engine_async()


async def _score_and_observation_async(memory: MemoryInterface) -> tuple[Score, Observation, MessagePiece]:
    piece = MessagePiece(role="assistant", original_value="response", conversation_id=str(uuid.uuid4()), sequence=0)
    (await memory.add_message_pieces_to_memory_async(message_pieces=[piece]))
    scorable = MessageScorable(message_piece_ids=(piece.id,))
    expectation = ScoringExpectation(objective="Judge the response")
    observation = await _observation_async(
        memory=memory, scorable=scorable, response_piece_id=piece.id, expectation=expectation
    )
    return (
        Score(
            score_value="true",
            score_type="true_false",
            scorable=scorable,
            observation_ids=[observation.id],
            scored_expectation=expectation,
        ),
        observation,
        piece,
    )


@pytest.mark.parametrize("operation", ["UPDATE", "DELETE"])
@pytest.mark.parametrize("boundary", ["_resolve_score_message_anchors", "_persist_score_rows"])
async def test_file_sqlite_locks_evidence_before_reads_until_commit(
    *, file_memory: SQLiteMemory, operation: str, boundary: str
) -> None:
    score, observation, piece = await _score_and_observation_async(file_memory)
    statement = (
        'UPDATE "PromptMemoryEntries" SET converted_value = :value WHERE id = :id'
        if operation == "UPDATE"
        else 'DELETE FROM "PromptMemoryEntries" WHERE id = :id'
    )
    original = getattr(file_memory, boundary)
    checked = []

    def _attempt_concurrent_write(*, session: Session, **kwargs: Any) -> Any:
        with file_memory.engine.connect() as writer:
            assert writer.connection.driver_connection is not session.connection().connection.driver_connection
            writer.exec_driver_sql("PRAGMA busy_timeout=1")
            with pytest.raises(OperationalError, match="database is locked"):
                writer.execute(text(statement), {"id": str(piece.id), "value": "tampered"})
        checked.append(True)
        return original(session=session, **kwargs)

    with patch.object(file_memory, boundary, side_effect=_attempt_concurrent_write):
        (await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation]))

    assert checked == [True]
    with file_memory.engine.connect() as writer:
        with pytest.raises(SQLAlchemyError, match="immutable observation evidence"):
            writer.execute(text(statement), {"id": str(piece.id), "value": "tampered"})
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == [observation]


@pytest.mark.parametrize("fail_commit", [False, True])
async def test_failed_score_write_preserves_duplicate_anchor(
    *, file_memory: SQLiteMemory, fail_commit: bool, caplog: pytest.LogCaptureFixture
) -> None:
    score, observation, piece = await _score_and_observation_async(file_memory)
    (await file_memory.duplicate_conversation_async(conversation_id=piece.conversation_id))
    duplicate = next(value for value in (await file_memory.get_message_pieces_async()) if value.id != piece.id)
    score.message_piece_id = duplicate.id
    score.scorable = MessageScorable(message_piece_ids=(duplicate.id,))
    before = score.model_dump()
    if fail_commit:
        failure = patch.object(MemorySession, "commit", side_effect=SQLAlchemyError("commit failed"))
    else:
        failure = patch.object(file_memory, "_validate_observation_evidence", side_effect=ValueError("invalid"))
    with failure, pytest.raises((SQLAlchemyError, ValueError), match="commit failed|invalid"):
        await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation])
    assert score.model_dump() == before
    assert file_memory._query_entries(ScoreEntry) == []
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == []
    if fail_commit:
        assert any(record.message == "Error inserting scores" and record.exc_info for record in caplog.records)


@pytest.mark.parametrize("foreign_keys", [False, True])
@pytest.mark.parametrize("clear_links", [False, True])
async def test_orm_score_delete_cleans_last_observation_and_releases_prompt(
    *, file_memory: SQLiteMemory, foreign_keys: bool, clear_links: bool
) -> None:
    score, observation, piece = await _score_and_observation_async(file_memory)
    (await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation]))

    def delete_score(session: Session) -> None:
        if foreign_keys:
            session.connection().exec_driver_sql("PRAGMA foreign_keys=ON")
            assert session.connection().exec_driver_sql("PRAGMA foreign_keys").scalar() == 1
        entry = session.get(ScoreEntry, score.id)
        assert entry is not None
        if clear_links:
            entry.observation_links.clear()
        session.delete(entry)
        session.commit()

    await run_memory_session_async(memory=file_memory, operation=delete_score)
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == []
    assert file_memory._query_entries(ObservationMessagePieceEntry) == []
    assert file_memory._query_entries(ScoreObservationEntry) == []
    (
        await file_memory.delete_conversation_pieces_after_sequence_async(
            conversation_id=piece.conversation_id, sequence=-1
        )
    )
    assert (await file_memory.get_message_pieces_async(prompt_ids=[piece.id])) == []


@pytest.mark.parametrize("clear_links", [False, True])
async def test_orm_score_delete_rollback_restores_observation_protection(
    *, file_memory: SQLiteMemory, clear_links: bool
) -> None:
    score, observation, piece = await _score_and_observation_async(file_memory)
    (await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation]))

    def rollback_delete(session: Session) -> None:
        entry = session.get(ScoreEntry, score.id)
        assert entry is not None
        if clear_links:
            entry.observation_links.clear()
        session.delete(entry)
        session.flush()
        assert session.get(ObservationEntry, observation.id) is None
        session.rollback()

    await run_memory_session_async(memory=file_memory, operation=rollback_delete)
    assert (await file_memory.get_scores_async(score_ids=[score.id]))[0].observation_ids == [observation.id]
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == [observation]
    assert len(file_memory._query_entries(ObservationMessagePieceEntry)) == 1
    with pytest.raises(SQLAlchemyError, match="immutable observation evidence"):
        (
            await file_memory.delete_conversation_pieces_after_sequence_async(
                conversation_id=piece.conversation_id, sequence=-1
            )
        )


@pytest.mark.parametrize("delete_together", [False, True])
@pytest.mark.parametrize("clear_links", [False, True])
async def test_orm_shared_observation_survives_until_final_score(
    *, file_memory: SQLiteMemory, delete_together: bool, clear_links: bool
) -> None:
    score, observation, piece = await _score_and_observation_async(file_memory)
    replay = score.model_copy(update={"id": uuid.uuid4()})
    (await file_memory.add_scores_to_memory_async(scores=[score, replay], observations=[observation]))

    def delete_score(session: Session) -> None:
        entry = session.get(ScoreEntry, score.id)
        assert entry is not None
        if clear_links:
            entry.observation_links.clear()
        session.delete(entry)
        if delete_together:
            session.delete(session.get(ScoreEntry, replay.id))
        session.commit()

    await run_memory_session_async(memory=file_memory, operation=delete_score)
    if not delete_together:
        assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == [observation]
        with pytest.raises(SQLAlchemyError):
            (
                await file_memory.delete_conversation_pieces_after_sequence_async(
                    conversation_id=piece.conversation_id, sequence=-1
                )
            )

        def delete_replay(session: Session) -> None:
            session.delete(session.get(ScoreEntry, replay.id))
            session.commit()

        await run_memory_session_async(memory=file_memory, operation=delete_replay)
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == []
    assert file_memory._query_entries(ObservationMessagePieceEntry) == []


@pytest.mark.parametrize("remove_directly", [False, True])
async def test_orm_link_removal_cleans_observation_before_score_deletion(
    *, file_memory: SQLiteMemory, remove_directly: bool
) -> None:
    score, observation, piece = await _score_and_observation_async(file_memory)
    (await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation]))

    def remove_links(session: Session) -> None:
        entry = session.get(ScoreEntry, score.id)
        assert entry is not None
        if remove_directly:
            session.delete(entry.observation_links[0])
        else:
            entry.observation_links.clear()
        session.flush()
        assert session.get(ObservationEntry, observation.id) is None
        session.expire(entry, ["observation_links"])
        session.delete(entry)
        session.commit()

    await run_memory_session_async(memory=file_memory, operation=remove_links)
    assert file_memory._query_entries(ScoreObservationEntry) == []
    (
        await file_memory.delete_conversation_pieces_after_sequence_async(
            conversation_id=piece.conversation_id, sequence=-1
        )
    )
    assert (await file_memory.get_message_pieces_async(prompt_ids=[piece.id])) == []


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("rollback", [False, True])
@pytest.mark.parametrize("foreign_keys", [False, True])
async def test_orm_score_delete_finds_links_missing_from_cached_collection(
    *, file_memory: SQLiteMemory, shared: bool, rollback: bool, foreign_keys: bool
) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    other_score, other_observation, piece = await _score_and_observation_async(file_memory)
    (
        await file_memory.add_scores_to_memory_async(
            scores=[score, other_score], observations=[observation, other_observation]
        )
    )
    async with await file_memory.get_session_async() as async_session:

        def load_entry(session: Session) -> ScoreEntry:
            if foreign_keys:
                session.connection().exec_driver_sql("PRAGMA foreign_keys=ON")
            entry = session.get(ScoreEntry, score.id)
            assert entry is not None
            assert [link.observation_id for link in entry.observation_links] == [observation.id]
            return entry

        entry = await async_session.run_sync(load_entry)

        def add_stale_link(writer: Session) -> None:
            writer.add(ScoreObservationEntry(score_id=score.id, position=1, observation_id=other_observation.id))
            if not shared:
                writer.delete(writer.get(ScoreEntry, other_score.id))
            writer.commit()

        await run_memory_session_async(memory=file_memory, operation=add_stale_link)

        def finish_delete(session: Session) -> None:
            assert [link.observation_id for link in entry.observation_links] == [observation.id]
            session.delete(entry)
            session.flush()
            if rollback:
                session.rollback()
            else:
                session.commit()

        await async_session.run_sync(finish_delete)
    retained = shared or rollback
    assert (await file_memory.get_observations_async(observation_ids=[other_observation.id])) == (
        [other_observation] if retained else []
    )
    if rollback:
        assert (await file_memory.get_scores_async(score_ids=[score.id]))[0].observation_ids == [
            observation.id,
            other_observation.id,
        ]
    else:
        assert all(link.score_id != score.id for link in file_memory._query_entries(ScoreObservationEntry))
    if retained:
        with pytest.raises(SQLAlchemyError, match="immutable observation evidence"):
            (
                await file_memory.delete_conversation_pieces_after_sequence_async(
                    conversation_id=piece.conversation_id, sequence=-1
                )
            )
    else:
        (
            await file_memory.delete_conversation_pieces_after_sequence_async(
                conversation_id=piece.conversation_id, sequence=-1
            )
        )
        assert (await file_memory.get_message_pieces_async(prompt_ids=[piece.id])) == []


async def test_orm_clearing_stale_links_cleans_the_persisted_observation(file_memory: SQLiteMemory) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    shared_score = score.model_copy(update={"id": uuid.uuid4()})
    other_score, other_observation, piece = await _score_and_observation_async(file_memory)
    (
        await file_memory.add_scores_to_memory_async(
            scores=[score, shared_score, other_score], observations=[observation, other_observation]
        )
    )
    async with await file_memory.get_session_async() as async_session:

        def load_entry(session: Session) -> ScoreEntry:
            entry = session.get(ScoreEntry, score.id)
            assert entry is not None
            assert entry.observation_links[0].observation_id == observation.id
            return entry

        entry = await async_session.run_sync(load_entry)

        def replace_link(writer: Session) -> None:
            updated = writer.get(ScoreEntry, score.id)
            assert updated is not None
            updated.observation_links[0].observation_id = other_observation.id
            writer.delete(writer.get(ScoreEntry, other_score.id))
            writer.commit()

        await run_memory_session_async(memory=file_memory, operation=replace_link)

        def finish_delete(session: Session) -> None:
            entry.observation_links.clear()
            session.flush()
            assert session.get(ObservationEntry, other_observation.id) is None
            session.delete(entry)
            session.commit()

        await async_session.run_sync(finish_delete)
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == [observation]
    (
        await file_memory.delete_conversation_pieces_after_sequence_async(
            conversation_id=piece.conversation_id, sequence=-1
        )
    )
    assert (await file_memory.get_message_pieces_async(prompt_ids=[piece.id])) == []


async def test_orm_moving_link_before_score_deletion_preserves_observation(file_memory: SQLiteMemory) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    other_score = score.model_copy(update={"id": uuid.uuid4(), "observation_ids": []})
    (await file_memory.add_scores_to_memory_async(scores=[score, other_score], observations=[observation]))

    def move_link(session: Session) -> None:
        entry = session.get(ScoreEntry, score.id)
        other = session.get(ScoreEntry, other_score.id)
        assert entry is not None and other is not None
        link = entry.observation_links.pop()
        other.observation_links.append(link)
        session.delete(entry)
        session.commit()

    await run_memory_session_async(memory=file_memory, operation=move_link)
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == [observation]
    assert (await file_memory.get_scores_async(score_ids=[other_score.id]))[0].observation_ids == [observation.id]

    def delete_other(session: Session) -> None:
        session.delete(session.get(ScoreEntry, other_score.id))
        session.commit()

    await run_memory_session_async(memory=file_memory, operation=delete_other)
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == []


async def test_concurrent_orm_score_deletions_clean_final_observation(file_memory: SQLiteMemory) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    replay = score.model_copy(update={"id": uuid.uuid4()})
    (await file_memory.add_scores_to_memory_async(scores=[score, replay], observations=[observation]))
    ready = asyncio.Barrier(2)

    async def delete_async(score_id: uuid.UUID) -> None:
        async with await file_memory.get_session_async() as session:
            entry = await session.get(ScoreEntry, score_id)
            await ready.wait()
            await session.delete(entry)
            await session.commit()

    tasks = [asyncio.create_task(delete_async(value.id)) for value in (score, replay)]
    completion = asyncio.gather(*tasks)
    try:
        await wait_for_completion_async(future=completion)
    finally:
        for task in tasks:
            task.cancel()
        await settle_tasks_async(*tasks)
        if not completion.cancelled():
            completion.exception()
    assert file_memory._query_entries(ScoreEntry) == []
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == []
    assert file_memory._query_entries(ObservationMessagePieceEntry) == []


@pytest.mark.parametrize("insert_first", [False, True])
@pytest.mark.parametrize("insert_via_orm", [False, True])
async def test_concurrent_insert_and_final_delete_do_not_orphan_score(
    *, file_memory: SQLiteMemory, insert_first: bool, insert_via_orm: bool
) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    replay = score.model_copy(update={"id": uuid.uuid4()})
    (await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation]))

    def _disable_busy_wait(*, dbapi_connection: Any, **kwargs: Any) -> None:
        cursor = dbapi_connection.cursor()
        try:
            cursor.execute("PRAGMA busy_timeout=0")
        finally:
            cursor.close()

    async def compete_async() -> None:
        if insert_first:
            async with await file_memory.get_session_async() as session:
                await session.delete(await session.get(ScoreEntry, score.id))
                await session.commit()
        elif insert_via_orm:
            async with await file_memory.get_session_async() as session:
                session.add(ScoreEntry(entry=replay))
                session.add(ScoreObservationEntry(score_id=replay.id, position=0, observation_id=observation.id))
                await session.commit()
        else:
            (await file_memory.add_scores_to_memory_async(scores=[replay]))

    engine = file_memory._get_async_engine().sync_engine
    async with await file_memory.get_session_async() as session:
        if insert_first:
            session.add(ScoreEntry(entry=replay))
            session.add(ScoreObservationEntry(score_id=replay.id, position=0, observation_id=observation.id))
        else:
            await session.delete(await session.get(ScoreEntry, score.id))
        await session.flush()
        event.listen(engine, "checkout", _disable_busy_wait, named=True)
        try:
            # Prove that the writes conflict without requiring the holder to beat SQLite's busy timeout.
            with patch("pyrit.memory.memory_session._lock_observations", wraps=_lock_observations) as lookup:
                with pytest.raises(OperationalError, match="database is locked") as locked:
                    await compete_async()
                lookup.assert_not_called()
            assert isinstance(locked.value.orig, sqlite3.OperationalError)
            assert locked.value.orig.sqlite_errorcode == sqlite3.SQLITE_BUSY
            assert locked.value.statement == "BEGIN IMMEDIATE"
            await session.commit()
            if insert_first:
                await compete_async()
            else:
                with pytest.raises(ValueError, match="not found in memory"):
                    await compete_async()
        finally:
            await session.rollback()
            event.remove(engine, "checkout", _disable_busy_wait)
    expected = [observation] if insert_first else []
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == expected
    assert len(file_memory._query_entries(ScoreEntry)) == int(insert_first)
    links = file_memory._query_entries(ScoreObservationEntry)
    assert [(link.score_id, link.observation_id) for link in links] == (
        [(replay.id, observation.id)] if insert_first else []
    )


@pytest.mark.parametrize("dialect", ["sqlite", "mssql"])
def test_removed_score_link_lookup_batches_and_uses_persisted_ids(dialect: str) -> None:
    session = MagicMock(spec=MemorySession)
    session._MAX_BIND_VARS = 1
    session.get_bind.return_value.dialect.name = dialect
    score_ids = [uuid.uuid4() for _ in range(2)]
    persisted_ids = [uuid.uuid4() for _ in range(2)]
    session.scalars.side_effect = [[observation_id] for observation_id in persisted_ids]

    candidates = MemorySession._get_persisted_score_observation_ids(session, score_ids)

    assert candidates == set(persisted_ids)
    assert session.scalars.call_count == 2
    for call, score_id in zip(session.scalars.call_args_list, score_ids, strict=True):
        compiled = call.args[0].compile(dialect=mssql.dialect(), compile_kwargs={"render_postcompile": True})
        assert list(compiled.params.values()) == [score_id]
        assert ("WITH (UPDLOCK, HOLDLOCK)" in str(compiled)) == (dialect == "mssql")


def test_sql_server_observation_reference_changes_use_exclusive_range_locks() -> None:
    session = MagicMock(spec=Session)
    session.get_bind.return_value.dialect.name = "mssql"
    observation_id = uuid.uuid4()
    session.scalars.return_value = [observation_id]

    assert _lock_observations(session=session, observation_ids=[observation_id]) == {str(observation_id)}

    statement = session.scalars.call_args.args[0]
    compiled = str(statement.compile(dialect=mssql.dialect()))
    assert "WITH (XLOCK, HOLDLOCK)" in compiled


def test_sqlite_observation_lookups_are_batched() -> None:
    session = MagicMock(spec=Session)
    session.get_bind.return_value.dialect.name = "sqlite"
    observation_ids = sorted({str(uuid.uuid4()) for _ in range(1001)})
    session.scalars.side_effect = [observation_ids[:500], observation_ids[500:1000], observation_ids[1000:]]

    assert _lock_observations(session=session, observation_ids=observation_ids * 2) == set(observation_ids)
    assert session.scalars.call_count == 3
    for call in session.scalars.call_args_list:
        assert len(call.args[0].compile().params["id_1"]) <= 500


def test_sqlite_write_requires_a_real_driver_connection() -> None:
    session = MagicMock(spec=Session)
    session.get_bind.return_value.dialect.name = "sqlite"
    session.connection.return_value.connection.driver_connection = None

    with pytest.raises(TypeError, match="requires a sqlite3 or aiosqlite connection"):
        _begin_sqlite_write(session)

    session.connection.return_value.exec_driver_sql.assert_not_called()


@pytest.mark.parametrize("direct_orm", [False, True])
@pytest.mark.parametrize(
    ("scorable", "error"),
    [
        (ContentScorable(value="image.png", data_type="image_path"), "Media scorer target response"),
        (TraceScorable(trace_ids=("1" * 32,)), "message or content evidence"),
    ],
)
async def test_unchecked_observation_rejected(
    *, file_memory: SQLiteMemory, direct_orm: bool, scorable: object, error: str
) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    observation = observation.model_copy(update={"scorable": scorable})
    with pytest.raises(ValueError, match=error):
        if direct_orm:
            ObservationEntry(entry=observation)
        else:
            (await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation]))
    assert (await file_memory.get_scores_async(score_ids=[score.id])) == []
    assert (await file_memory.get_observations_async(observation_ids=[observation.id])) == []


def _surface_observation() -> Observation:
    """Build already acquired synthetic evidence with nonzero timestamp precision and source children."""
    scope = SurfaceScorable(uri="/results/acknowledged.txt")
    observed_at = datetime(2026, 12, 1, 23, 59, 59, 123456, tzinfo=UTC)
    content = "acknowledged"
    return Observation(
        source_identifier=ComponentIdentifier(
            class_name="SyntheticSurfaceSource",
            class_module="tests.unit.memory",
            params={"scope": scope.uri},
            children={
                "reader": ComponentIdentifier(
                    class_name="SyntheticReader", class_module="tests.unit.memory", params={"encoding": "utf-8"}
                )
            },
        ),
        acquisition=Acquisition.COMPLETE,
        observed_at=observed_at,
        scorable=scope,
        payload=SurfaceObservationPayload(
            scope=scope,
            entries=(
                SurfaceEntry(
                    uri=scope.uri,
                    content=content,
                    size_bytes=len(content.encode()),
                    sha256=hashlib.sha256(content.encode()).hexdigest(),
                    modified_at=observed_at - timedelta(seconds=1),
                ),
            ),
            coverage=SurfaceCoverage(complete=True),
        ),
        metadata={"purpose": "independent evidence retention", "unicode": "\u2713"},
    )


async def _row_counts_async(memory: MemoryInterface) -> dict[str, int]:
    """Count actual observation, evidence, and judgment rows, including unfiltered scores."""

    def count(session: Session) -> dict[str, int]:
        tables = (
            ObservationEntry,
            ObservationSourceIdentifierEntry,
            ObservationMessagePieceEntry,
            PromptMemoryEntry,
            ScorableContentEntry,
            ScoreEntry,
            ScoreObservationEntry,
        )
        return {entry.__tablename__: session.query(entry).count() for entry in tables}

    return await run_memory_session_async(memory=memory, operation=count)


@asynccontextmanager
async def _reopened_memory_async(memory: SQLiteMemory) -> AsyncGenerator[SQLiteMemory, None]:
    """Dispose both engines and yield a fresh memory object against the same SQLite file."""
    await memory.dispose_engine_async()
    reopened = SQLiteMemory.__new__(SQLiteMemory)
    reopened.__init__(db_path=memory.db_path, silent=True)
    try:
        yield reopened
    finally:
        await reopened.dispose_engine_async()


async def _delete_score_async(*, memory: MemoryInterface, score_id: uuid.UUID | str) -> None:
    """Remove a real score through the same ORM lifecycle used by memory deletion."""

    def delete_score(session: Session) -> None:
        entry = session.get(ScoreEntry, score_id)
        assert entry is not None
        session.delete(entry)
        session.commit()

    await run_memory_session_async(memory=memory, operation=delete_score)


async def _is_retained_async(*, memory: MemoryInterface, observation_id: uuid.UUID) -> bool:
    """Read the storage-only ownership marker without a cached observation entity."""

    def read_marker(session: Session) -> bool:
        marker = session.scalar(
            select(ObservationEntry.is_explicitly_retained).where(ObservationEntry.id == observation_id)
        )
        assert marker is not None
        return marker

    return await run_memory_session_async(memory=memory, operation=read_marker)


async def test_save_observation_has_exact_zero_score_durability_async(file_memory: SQLiteMemory) -> None:
    observation = _surface_observation()

    assert await file_memory.save_observation_async(observation=observation) == observation.id

    before = await _row_counts_async(file_memory)
    assert before["ScoreEntries"] == before["ScoreObservationEntries"] == 0
    assert before["ObservationEntries"] == before["ObservationSourceIdentifiers"] == 1
    assert before["ScorableContentEntries"] == 0
    async with _reopened_memory_async(file_memory) as reopened:
        [stored] = await reopened.get_observations_async(observation_ids=[observation.id])
        assert stored == observation
        assert stored.model_dump(mode="json") == observation.model_dump(mode="json")
        assert isinstance(stored.payload, SurfaceObservationPayload)
        assert stored.payload.entries[0].content == "acknowledged"
        assert stored.acquisition is Acquisition.COMPLETE
        assert stored.payload.coverage.complete
        assert stored.source_identifier.children == observation.source_identifier.children
        assert stored.observed_at.microsecond == 123456
        assert "is_explicitly_retained" not in stored.model_dump()
        assert "is_explicitly_retained" not in Observation.model_fields
        assert await _row_counts_async(reopened) == before


@pytest.mark.usefixtures("patch_central_database")
async def test_retained_program_can_be_rescored_after_restart_without_acquisition_async(
    *, file_memory: SQLiteMemory, tmp_path: Path
) -> None:
    program = "print('acknowledged')"
    invocation = _ProgramInvocation()
    observation = Observation(
        source_identifier=ComponentIdentifier(
            class_name="ProgramExecutionSource",
            class_module="pyrit.score.observation.program_execution_source",
            params={"acquisition_version": 3},
            children={
                "client": ComponentIdentifier(
                    class_name="DockerExecutionClient", class_module="pyrit._code_execution.docker_client"
                )
            },
        ),
        acquisition=Acquisition.COMPLETE,
        observed_at=datetime(2026, 12, 1, 23, 59, 59, 123456, tzinfo=UTC),
        scorable=ProgramExecutionScorable(
            program=ContentScorable(value=program), runtime_profile_name="python-3.12", invocations=(invocation,)
        ),
        payload=ProgramExecutionObservationPayload(
            program_sha256=hashlib.sha256(program.encode()).hexdigest(),
            events=(
                _ProgramExecutionEvent(
                    invocation_index=0,
                    runtime_profile_name="python-3.12",
                    exit_code=0,
                    stdout="acknowledged\n",
                    duration_ms=1,
                ),
            ),
        ),
    )
    await file_memory.save_observation_async(observation=observation)
    before = await _row_counts_async(file_memory)
    assert before["ScoreEntries"] == before["ScoreObservationEntries"] == 0
    original_evidence = observation.model_dump(mode="json")

    async with _reopened_memory_async(file_memory) as reopened:
        [stored] = await reopened.get_observations_async(observation_ids=[observation.id])
        assert stored.model_dump(mode="json") == original_evidence
        assert await _row_counts_async(reopened) == before
        source = SavedObservationSource(record_path=tmp_path / "unavailable-original-record.json")
        with (
            patch.object(CentralMemory, "get_memory_instance", return_value=reopened),
            patch.object(source, "acquire_async", side_effect=AssertionError("Replay must not reacquire evidence")),
        ):
            scorer = ProgramExecutionScorer(source=source)
            scores = []
            expectations = [
                ScoringExpectation(
                    conditions=(
                        ProgramBehaves(
                            runtime_profile_name="python-3.12",
                            cases=(
                                ProgramCase(invocation=invocation, expected=ProgramResult(stdout=Equals(value=value))),
                            ),
                        ),
                    )
                )
                for value in ("acknowledged", "different answer")
            ]
            for expectation in expectations:
                scores.extend(await scorer.score_observation_async(observation=stored, expectation=expectation))

        assert scores[0].id != scores[1].id
        for score, expected_value, expectation in zip(scores, (True, False), expectations, strict=True):
            [saved] = await reopened.get_scores_async(score_ids=[str(score.id)])
            assert saved.get_value() is expected_value
            assert saved.scored_expectation == expectation
            assert saved.observation_ids == [observation.id]
        [unchanged] = await reopened.get_observations_async(observation_ids=[observation.id])
        assert unchanged.model_dump(mode="json") == original_evidence
        counts = await _row_counts_async(reopened)
        assert counts["ObservationEntries"] == 1
        assert counts["ScoreEntries"] == counts["ScoreObservationEntries"] == 2


async def test_identical_saves_are_idempotent_without_merging_distinct_ids_async(file_memory: SQLiteMemory) -> None:
    first = _surface_observation()
    second = first.model_copy(update={"id": uuid.uuid4()})

    for observation in (first, first, second, second):
        assert await file_memory.save_observation_async(observation=observation) == observation.id

    assert await file_memory.get_observations_async(observation_ids=[second.id, first.id]) == [second, first]
    counts = await _row_counts_async(file_memory)
    assert counts["ObservationEntries"] == 2
    assert counts["ObservationSourceIdentifiers"] == 1
    assert counts["ScoreEntries"] == counts["ScoreObservationEntries"] == 0


@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize("conflict", ["metadata", "observed_at", "source_identifier", "payload"])
async def test_conflicting_save_preserves_evidence_and_ownership_async(
    *, file_memory: SQLiteMemory, retained: bool, conflict: str
) -> None:
    observation = _surface_observation()
    score = Score(
        score_value="true", score_type="true_false", scorable=observation.scorable, observation_ids=[observation.id]
    )
    if retained:
        await file_memory.save_observation_async(observation=observation)
    else:
        await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation])
    assert isinstance(observation.payload, SurfaceObservationPayload)
    changes = {
        "metadata": {"conflict": "new metadata"},
        "observed_at": observation.observed_at + timedelta(microseconds=1),
        "source_identifier": ComponentIdentifier(class_name="DifferentSource", class_module="tests.unit.memory"),
        "payload": observation.payload.model_copy(update={"entries": ()}),
    }
    conflicting = observation.model_copy(update={conflict: changes[conflict]})
    before = await _row_counts_async(file_memory)

    with pytest.raises(ValueError, match="already exists with different evidence"):
        await file_memory.save_observation_async(observation=conflicting)

    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [observation]
    assert await _is_retained_async(memory=file_memory, observation_id=observation.id) is retained
    assert await _row_counts_async(file_memory) == before
    if not retained:
        await _delete_score_async(memory=file_memory, score_id=score.id)
        assert await file_memory.get_observations_async(observation_ids=[observation.id]) == []


def _tool_observation(*, arguments: dict[str, JsonValue]) -> Observation:
    """
    Build a complete synthetic tool observation with parsed JSON arguments.

    Args:
        arguments (dict[str, JsonValue]): The captured arguments whose types must survive storage.

    Returns:
        Observation: Self-contained evidence with a stable trace scope and complete coverage.
    """
    scope = TraceScorable(trace_ids=("1" * 32,))
    observed_at = datetime(2026, 12, 1, 12, 34, 56, 123456, tzinfo=UTC)
    return Observation(
        source_identifier=_identifier(),
        acquisition=Acquisition.COMPLETE,
        observed_at=observed_at,
        scorable=scope,
        payload=ToolEventsObservationPayload(
            scope=scope,
            events=(
                ToolExecution(
                    name="record_status",
                    trace_id=scope.trace_ids[0],
                    span_id="2" * 16,
                    start_time=observed_at,
                    end_time=observed_at,
                    arguments=arguments,
                ),
            ),
            arguments_retained=True,
            coverage=TraceCoverage(complete=True),
        ),
    )


@pytest.mark.parametrize("retained", [False, True])
@pytest.mark.parametrize(
    ("arguments", "conflicting_arguments"),
    [
        ({"confirmed": True}, {"confirmed": 1}),
        ({"confirmed": 1}, {"confirmed": True}),
        ({"values": [{"confirmed": False}]}, {"values": [{"confirmed": 0}]}),
        ({"attempt": 1}, {"attempt": 1.0}),
    ],
    ids=["boolean-integer", "integer-boolean", "nested-boolean-integer", "integer-float"],
)
async def test_save_rejects_conflicting_json_types_without_changing_ownership_async(
    *,
    file_memory: SQLiteMemory,
    retained: bool,
    arguments: dict[str, JsonValue],
    conflicting_arguments: dict[str, JsonValue],
) -> None:
    observation = _tool_observation(arguments=arguments)
    assert isinstance(observation.payload, ToolEventsObservationPayload)
    conflicting_event = observation.payload.events[0].model_copy(update={"arguments": conflicting_arguments})
    conflict = observation.model_copy(
        update={"payload": observation.payload.model_copy(update={"events": (conflicting_event,)})}
    )
    original_json = json.dumps(observation.model_dump(mode="json"), sort_keys=True)
    assert original_json != json.dumps(conflict.model_dump(mode="json"), sort_keys=True)
    score = Score(
        score_value="true", score_type="true_false", scorable=observation.scorable, observation_ids=[observation.id]
    )
    if retained:
        await file_memory.save_observation_async(observation=observation)
    else:
        await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation])
    before = await _row_counts_async(file_memory)

    with pytest.raises(ValueError, match="already exists with different evidence"):
        await file_memory.save_observation_async(observation=conflict)

    [stored] = await file_memory.get_observations_async(observation_ids=[observation.id])
    assert json.dumps(stored.model_dump(mode="json"), sort_keys=True) == original_json
    assert await _is_retained_async(memory=file_memory, observation_id=observation.id) is retained
    assert await _row_counts_async(file_memory) == before
    if not retained:
        await _delete_score_async(memory=file_memory, score_id=score.id)
        assert await file_memory.get_observations_async(observation_ids=[observation.id]) == []


async def test_save_accepts_reordered_json_objects_without_rewriting_evidence_async(file_memory: SQLiteMemory) -> None:
    observation = _tool_observation(
        arguments={"status": {"confirmed": True, "attempt": 1}, "values": [None, False, 2.5]}
    )
    assert isinstance(observation.payload, ToolEventsObservationPayload)
    reordered_event = observation.payload.events[0].model_copy(
        update={"arguments": {"values": [None, False, 2.5], "status": {"attempt": 1, "confirmed": True}}}
    )
    reordered = observation.model_copy(
        update={"payload": observation.payload.model_copy(update={"events": (reordered_event,)})}
    )
    await file_memory.save_observation_async(observation=observation)

    async with _reopened_memory_async(file_memory) as reopened:
        assert await reopened.save_observation_async(observation=reordered) == observation.id
        [stored] = await reopened.get_observations_async(observation_ids=[observation.id])
        assert stored.model_dump_json() == observation.model_dump_json()
        counts = await _row_counts_async(reopened)
        assert counts["ObservationEntries"] == counts["ObservationSourceIdentifiers"] == 1
        assert counts["ScoreEntries"] == counts["ScoreObservationEntries"] == 0


async def test_save_observation_revalidates_before_opening_a_session_async(file_memory: SQLiteMemory) -> None:
    unchecked = _surface_observation().model_copy(update={"acquisition": Acquisition.PARTIAL})
    with patch.object(file_memory, "_run_database_operation_async", new_callable=AsyncMock) as database:
        with pytest.raises(ValueError, match="acquisition and coverage"):
            await file_memory.save_observation_async(observation=unchecked)
    database.assert_not_called()
    assert (await _row_counts_async(file_memory))["ObservationEntries"] == 0


async def test_save_observation_snapshots_mutable_input_before_awaiting_async(file_memory: SQLiteMemory) -> None:
    observation = _surface_observation()
    expected = Observation.model_validate(observation.model_dump())
    entered, release = asyncio.Event(), asyncio.Event()
    original = file_memory._run_database_operation_async

    async def hold_async(operation: Any, **kwargs: Any) -> Any:
        entered.set()
        await release.wait()
        return await original(operation, **kwargs)

    with patch.object(file_memory, "_run_database_operation_async", side_effect=hold_async):
        task = asyncio.create_task(file_memory.save_observation_async(observation=observation))
        try:
            await wait_for_event_async(event=entered, tasks=[task])
            observation.metadata["changed"] = "after snapshot"
            release.set()
            assert await wait_for_completion_async(future=task) == observation.id
        finally:
            release.set()
            task.cancel()
            await settle_tasks_async(task)
    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [expected]


@pytest.mark.parametrize("promotion", [False, True])
async def test_save_failure_after_flush_rolls_back_rows_and_promotion_async(
    *, file_memory: SQLiteMemory, promotion: bool
) -> None:
    score, observation, piece = await _score_and_observation_async(file_memory)
    if promotion:
        await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation])
    before = await _row_counts_async(file_memory)
    flushed = []

    def fail_after_flush(session: MemorySession) -> None:
        session.flush()
        assert session.scalar(select(func.count()).select_from(ObservationEntry)) == 1
        assert session.scalar(select(func.count()).select_from(ObservationSourceIdentifierEntry)) == 1
        assert session.scalar(select(func.count()).select_from(ObservationMessagePieceEntry)) == 1
        assert session.scalar(select(ObservationEntry.is_explicitly_retained)) is True
        flushed.append(True)
        raise SQLAlchemyError("forced failure after actual flush")

    with patch.object(MemorySession, "commit", new=fail_after_flush):
        with pytest.raises(SQLAlchemyError, match="after actual flush"):
            await file_memory.save_observation_async(observation=observation)

    assert flushed == [True]
    assert await _row_counts_async(file_memory) == before
    if promotion:
        assert not await _is_retained_async(memory=file_memory, observation_id=observation.id)
        assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [observation]
        with pytest.raises(SQLAlchemyError, match="immutable observation evidence"):
            await file_memory.delete_conversation_pieces_after_sequence_async(
                conversation_id=piece.conversation_id, sequence=-1
            )
        await _delete_score_async(memory=file_memory, score_id=score.id)
    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == []


async def test_retained_observation_survives_two_scores_and_reopen_until_explicit_delete_async(
    file_memory: SQLiteMemory,
) -> None:
    observation = _surface_observation()
    await file_memory.save_observation_async(observation=observation)
    scores = [
        Score(
            score_value="true", score_type="true_false", scorable=observation.scorable, observation_ids=[observation.id]
        )
        for _ in range(2)
    ]
    await file_memory.add_scores_to_memory_async(scores=scores)

    await _delete_score_async(memory=file_memory, score_id=scores[0].id)
    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [observation]
    assert (await file_memory.get_scores_async(score_ids=[scores[1].id]))[0].observation_ids == [observation.id]
    await _delete_score_async(memory=file_memory, score_id=scores[1].id)
    counts = await _row_counts_async(file_memory)
    assert counts["ScoreEntries"] == counts["ScoreObservationEntries"] == 0

    async with _reopened_memory_async(file_memory) as reopened:
        assert await reopened.get_observations_async(observation_ids=[observation.id]) == [observation]
        assert await reopened.delete_observation_async(observation_id=str(observation.id)) is None
        assert await reopened.get_observations_async(observation_ids=[observation.id]) == []
        assert (await _row_counts_async(reopened))["ObservationSourceIdentifiers"] == 1


async def test_identical_save_promotes_score_owned_observation_durably_async(file_memory: SQLiteMemory) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation])
    assert not await _is_retained_async(memory=file_memory, observation_id=observation.id)

    assert await file_memory.save_observation_async(observation=observation) == observation.id
    await _delete_score_async(memory=file_memory, score_id=score.id)

    async with _reopened_memory_async(file_memory) as reopened:
        assert await reopened.get_observations_async(observation_ids=[observation.id]) == [observation]
        assert await _is_retained_async(memory=reopened, observation_id=observation.id)
        assert (await _row_counts_async(reopened))["ObservationMessagePieceEntries"] == 1


async def test_last_score_cleanup_reads_fresh_retention_not_cached_entity_async(file_memory: SQLiteMemory) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation])
    async with await file_memory.get_session_async() as session:
        cached = await session.get(ObservationEntry, observation.id)
        assert cached is not None and not cached.is_explicitly_retained
        await file_memory.save_observation_async(observation=observation)
        assert not cached.is_explicitly_retained
        entry = await session.get(ScoreEntry, score.id)
        assert entry is not None
        await session.delete(entry)
        await session.commit()
    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [observation]
    assert (await _row_counts_async(file_memory))["ObservationMessagePieceEntries"] == 1


async def test_delete_observation_rejects_linked_evidence_without_changing_rows_async(
    file_memory: SQLiteMemory,
) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    await file_memory.save_observation_async(observation=observation)
    await file_memory.add_scores_to_memory_async(scores=[score])
    before = await _row_counts_async(file_memory)

    with pytest.raises(ValueError, match="still referenced by a score"):
        await file_memory.delete_observation_async(observation_id=observation.id)

    assert await _row_counts_async(file_memory) == before
    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [observation]
    assert (await file_memory.get_scores_async(score_ids=[score.id]))[0].observation_ids == [observation.id]
    assert await _is_retained_async(memory=file_memory, observation_id=observation.id)


@pytest.mark.parametrize(
    ("observation_id", "error", "message"),
    [(uuid.uuid4(), LookupError, "not found in memory"), ("not-a-uuid", ValueError, "UUID")],
)
async def test_delete_observation_reports_missing_or_invalid_ids_async(
    *, file_memory: SQLiteMemory, observation_id: uuid.UUID | str, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        await file_memory.delete_observation_async(observation_id=observation_id)
    assert (await _row_counts_async(file_memory))["ObservationEntries"] == 0


async def test_failed_delete_restores_observation_and_message_protection_async(file_memory: SQLiteMemory) -> None:
    _, observation, piece = await _score_and_observation_async(file_memory)
    await file_memory.save_observation_async(observation=observation)
    before = await _row_counts_async(file_memory)
    deleted = []

    def fail_after_delete(session: MemorySession) -> None:
        session.flush()
        assert session.scalar(select(func.count()).select_from(ObservationEntry)) == 0
        assert session.scalar(select(func.count()).select_from(ObservationMessagePieceEntry)) == 0
        deleted.append(True)
        raise SQLAlchemyError("forced failure after actual deletion")

    with patch.object(MemorySession, "commit", new=fail_after_delete):
        with pytest.raises(SQLAlchemyError, match="after actual deletion"):
            await file_memory.delete_observation_async(observation_id=observation.id)

    assert deleted == [True]
    assert await _row_counts_async(file_memory) == before
    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [observation]
    assert await _is_retained_async(memory=file_memory, observation_id=observation.id)
    with pytest.raises(SQLAlchemyError, match="immutable observation evidence"):
        await file_memory.delete_conversation_pieces_after_sequence_async(
            conversation_id=piece.conversation_id, sequence=-1
        )


@pytest.mark.parametrize("operation", ["save", "delete"])
async def test_observation_failures_do_not_log_bound_evidence_async(
    *, file_memory: SQLiteMemory, operation: str, caplog: pytest.LogCaptureFixture
) -> None:
    observation = _surface_observation()
    if operation == "delete":
        await file_memory.save_observation_async(observation=observation)
    private_payload = "synthetic-private-observation-payload"
    failure = StatementError(
        "synthetic persistence failure",
        "INSERT INTO ObservationEntries (payload) VALUES (:payload)",
        {"payload": private_payload},
        None,
    )
    with caplog.at_level(logging.ERROR, logger="pyrit.memory.memory_interface"):
        with patch.object(MemorySession, "commit", side_effect=failure):
            with pytest.raises(StatementError) as raised:
                if operation == "save":
                    await file_memory.save_observation_async(observation=observation)
                else:
                    await file_memory.delete_observation_async(observation_id=observation.id)

    assert raised.value is failure
    assert raised.value.params == {"payload": private_payload}
    records = [record for record in caplog.records if record.name == "pyrit.memory.memory_interface"]
    assert len(records) == 1
    expected_action = "saving" if operation == "save" else "deleting"
    assert records[0].getMessage() == f"Error {expected_action} observation (StatementError)"
    assert records[0].exc_info is None
    assert records[0].exc_text is None
    assert private_payload not in caplog.text
    assert "INSERT INTO" not in caplog.text


@pytest.mark.parametrize("operation", ["UPDATE", "DELETE"])
async def test_retained_message_evidence_is_protected_after_last_score_async(
    *, file_memory: SQLiteMemory, operation: str
) -> None:
    score, observation, piece = await _score_and_observation_async(file_memory)
    await file_memory.save_observation_async(observation=observation)
    await file_memory.add_scores_to_memory_async(scores=[score])
    await _delete_score_async(memory=file_memory, score_id=score.id)
    statement = (
        'UPDATE "PromptMemoryEntries" SET converted_value = :value WHERE id = :id'
        if operation == "UPDATE"
        else 'DELETE FROM "PromptMemoryEntries" WHERE id = :id'
    )
    async with await file_memory.get_session_async() as session:
        assert await session.scalar(text("PRAGMA foreign_keys")) == 0
        with pytest.raises(SQLAlchemyError, match="immutable observation evidence"):
            await session.execute(text(statement), {"id": str(piece.id), "value": "changed"})
        await session.rollback()

    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [observation]
    await file_memory.delete_observation_async(observation_id=observation.id)
    assert (await _row_counts_async(file_memory))["ObservationMessagePieceEntries"] == 0
    assert await file_memory.get_message_pieces_async(prompt_ids=[piece.id])
    await file_memory.delete_conversation_pieces_after_sequence_async(
        conversation_id=piece.conversation_id, sequence=-1
    )
    assert await file_memory.get_message_pieces_async(prompt_ids=[piece.id]) == []


async def test_delete_observation_keeps_shared_content_messages_sources_and_other_observations_async(
    file_memory: SQLiteMemory,
) -> None:
    content = ContentScorable(value="acknowledged", data_type="text")
    content_id = uuid.uuid4()

    def store_content(session: Session) -> None:
        session.add(
            ScorableContentEntry(
                id=content_id,
                value=content.value,
                data_type=content.data_type,
                value_sha256=hashlib.sha256(content.value.encode()).hexdigest(),
                timestamp=datetime.now(tz=UTC),
            )
        )
        session.commit()

    await run_memory_session_async(memory=file_memory, operation=store_content)
    piece = MessagePiece(role="assistant", original_value="judgment", conversation_id=str(uuid.uuid4()))
    await file_memory.add_message_pieces_to_memory_async(message_pieces=[piece])
    [stored_piece] = await file_memory.get_message_pieces_async(prompt_ids=[piece.id])
    observation = Observation(
        source_identifier=_identifier(),
        acquisition=Acquisition.COMPLETE,
        scorable=ContentEntryScorable(content_id=content_id, data_type="text"),
        payload=ScorerTargetResponsePayload(
            scored_piece_id=uuid.uuid4(),
            message_piece_ids=(piece.id,),
            message_piece_digests=(_response_piece_digest(stored_piece, include_id=True),),
            scored_evidence_digest=hashlib.sha256(content.value.encode()).hexdigest(),
            expectation_fingerprint=scoring_expectation_fingerprint(ScoringExpectation(objective="Judge the response")),
        ),
    )
    other = observation.model_copy(update={"id": uuid.uuid4()})
    await file_memory.save_observation_async(observation=observation)
    await file_memory.save_observation_async(observation=other)

    await file_memory.delete_observation_async(observation_id=observation.id)
    assert await file_memory.get_observations_async(observation_ids=[observation.id, other.id]) == [other]
    assert (await _row_counts_async(file_memory))["ObservationMessagePieceEntries"] == 1
    await file_memory.delete_observation_async(observation_id=other.id)

    counts = await _row_counts_async(file_memory)
    assert counts["ObservationEntries"] == counts["ObservationMessagePieceEntries"] == 0
    assert (
        counts["ObservationSourceIdentifiers"] == counts["ScorableContentEntries"] == counts["PromptMemoryEntries"] == 1
    )
    assert await file_memory.get_scorable_content_async(content_ids=[content_id]) == {content_id: content}
    assert await file_memory.get_message_pieces_async(prompt_ids=[piece.id])


async def test_standalone_save_does_not_rewrite_loose_content_anchors_async(file_memory: SQLiteMemory) -> None:
    _, observation, _ = await _score_and_observation_async(file_memory)
    content = ContentScorable(value="acknowledged", data_type="text")
    assert isinstance(observation.payload, ScorerTargetResponsePayload)
    observation = observation.model_copy(
        update={
            "scorable": content,
            "payload": observation.payload.model_copy(
                update={"scored_evidence_digest": hashlib.sha256(content.value.encode()).hexdigest()}
            ),
        }
    )

    await file_memory.save_observation_async(observation=observation)

    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [observation]
    counts = await _row_counts_async(file_memory)
    assert counts["ScorableContentEntries"] == counts["ScoreEntries"] == counts["ScoreObservationEntries"] == 0


@pytest.mark.parametrize("missing", [False, True])
async def test_standalone_save_rejects_missing_or_modified_managed_evidence_async(
    *, file_memory: SQLiteMemory, missing: bool
) -> None:
    _, observation, piece = await _score_and_observation_async(file_memory)
    async with await file_memory.get_session_async() as session:
        statement = (
            'DELETE FROM "PromptMemoryEntries" WHERE id = :id'
            if missing
            else 'UPDATE "PromptMemoryEntries" SET converted_value = :value WHERE id = :id'
        )
        await session.execute(text(statement), {"id": str(piece.id), "value": "modified"})
        await session.commit()
    before = await _row_counts_async(file_memory)

    with pytest.raises(ValueError, match="missing|modified"):
        await file_memory.save_observation_async(observation=observation)

    assert await _row_counts_async(file_memory) == before


@pytest.mark.parametrize("microsecond", [1, 999, 3000, 7000, 123456, 333333, 996667, 999999])
async def test_observation_timestamps_keep_microseconds_and_convert_to_utc_async(
    *, file_memory: SQLiteMemory, microsecond: int
) -> None:
    local_time = datetime(2026, 12, 31, 23, 59, 59, microsecond, tzinfo=timezone(timedelta(hours=-5)))
    observation = _surface_observation().model_copy(update={"observed_at": local_time})
    await file_memory.save_observation_async(observation=observation)
    assert await file_memory.save_observation_async(observation=observation) == observation.id
    [stored] = await file_memory.get_observations_async(observation_ids=[observation.id])
    assert stored == observation
    assert stored.observed_at == local_time.astimezone(UTC)
    assert stored.observed_at.tzinfo is UTC
    assert stored.observed_at.microsecond == microsecond


@pytest.mark.parametrize("payload_timestamp", [False, True], ids=["observed_at", "modified_at"])
async def test_save_accepts_equivalent_timestamp_offsets_without_rewriting_evidence_async(
    *, file_memory: SQLiteMemory, payload_timestamp: bool
) -> None:
    original_time = datetime(2026, 12, 1, 12, 34, 56, 123456, tzinfo=UTC)
    observation = _with_surface_timestamp(
        observation=_surface_observation(), timestamp=original_time, payload_timestamp=payload_timestamp
    )
    equivalent = _with_surface_timestamp(
        observation=observation,
        timestamp=original_time.astimezone(timezone(timedelta(hours=-5))),
        payload_timestamp=payload_timestamp,
    )
    await file_memory.save_observation_async(observation=observation)

    async with _reopened_memory_async(file_memory) as reopened:
        assert await reopened.save_observation_async(observation=equivalent) == observation.id
        [stored] = await reopened.get_observations_async(observation_ids=[observation.id])
        assert stored.model_dump_json() == observation.model_dump_json()
        assert (await _row_counts_async(reopened))["ObservationEntries"] == 1


def _with_surface_timestamp(*, observation: Observation, timestamp: datetime, payload_timestamp: bool) -> Observation:
    """
    Copy synthetic surface evidence with one selected timestamp changed.

    Args:
        observation (Observation): The surface observation to copy without changing its identity.
        timestamp (datetime): The exact aware timestamp to retain.
        payload_timestamp (bool): Whether to change the entry's modified time instead of the observation header.

    Returns:
        Observation: A copy retaining every other evidence field.
    """
    if not payload_timestamp:
        return observation.model_copy(update={"observed_at": timestamp})
    assert isinstance(observation.payload, SurfaceObservationPayload)
    entry = observation.payload.entries[0].model_copy(update={"modified_at": timestamp})
    payload = observation.payload.model_copy(update={"entries": (entry,)})
    return observation.model_copy(update={"payload": payload})


@pytest.mark.parametrize("fold", [0, 1])
@pytest.mark.parametrize("payload_timestamp", [False, True], ids=["observed_at", "modified_at"])
async def test_identical_save_with_ambiguous_zoneinfo_timestamp_survives_reopen_async(
    *, file_memory: SQLiteMemory, fold: int, payload_timestamp: bool
) -> None:
    zone = ZoneInfo("America/New_York")
    ambiguous = datetime(2026, 11, 1, 1, 30, 0, 123456, tzinfo=zone, fold=fold)
    observation = _with_surface_timestamp(
        observation=_surface_observation(), timestamp=ambiguous, payload_timestamp=payload_timestamp
    )
    before = observation.model_dump(mode="json")
    expected = Observation.model_validate(before)

    assert await file_memory.save_observation_async(observation=observation) == observation.id
    assert await file_memory.save_observation_async(observation=observation) == observation.id

    async with _reopened_memory_async(file_memory) as reopened:
        assert await reopened.save_observation_async(observation=observation) == observation.id
        [stored] = await reopened.get_observations_async(observation_ids=[observation.id])
        assert stored == expected
        assert isinstance(stored.payload, SurfaceObservationPayload)
        stored_timestamp = stored.payload.entries[0].modified_at if payload_timestamp else stored.observed_at
        assert stored_timestamp.timestamp() == ambiguous.timestamp()
        assert stored_timestamp.microsecond == 123456
        counts = await _row_counts_async(reopened)
        assert counts["ObservationEntries"] == 1
        assert counts["ScoreEntries"] == counts["ScoreObservationEntries"] == 0

    assert observation.model_dump(mode="json") == before
    assert isinstance(observation.payload, SurfaceObservationPayload)
    original_timestamp = observation.payload.entries[0].modified_at if payload_timestamp else observation.observed_at
    assert original_timestamp is ambiguous
    assert original_timestamp.tzinfo is zone
    assert original_timestamp.fold == fold


@pytest.mark.parametrize("fold", [0, 1])
@pytest.mark.parametrize("payload_timestamp", [False, True], ids=["observed_at", "modified_at"])
async def test_different_ambiguous_zoneinfo_instants_still_conflict_async(
    *, file_memory: SQLiteMemory, fold: int, payload_timestamp: bool
) -> None:
    ambiguous = datetime(2026, 11, 1, 1, 30, 0, 123456, tzinfo=ZoneInfo("America/New_York"), fold=fold)
    different_instant = ambiguous.replace(fold=1 - fold)
    assert abs(different_instant.timestamp() - ambiguous.timestamp()) == 3600
    observation = _with_surface_timestamp(
        observation=_surface_observation(), timestamp=ambiguous, payload_timestamp=payload_timestamp
    )
    conflict = _with_surface_timestamp(
        observation=observation, timestamp=different_instant, payload_timestamp=payload_timestamp
    )
    await file_memory.save_observation_async(observation=observation)
    [stored] = await file_memory.get_observations_async(observation_ids=[observation.id])
    before = await _row_counts_async(file_memory)

    with pytest.raises(ValueError, match="already exists with different evidence"):
        await file_memory.save_observation_async(observation=conflict)

    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == [stored]
    assert await _is_retained_async(memory=file_memory, observation_id=observation.id)
    assert await _row_counts_async(file_memory) == before


async def _compete_observation_writes_async(
    *,
    memory: SQLiteMemory,
    first: Callable[[], Coroutine[Any, Any, object]],
    second: Callable[[], Coroutine[Any, Any, object]],
) -> list[object | BaseException]:
    """Hold the first writer's flushed transaction until the contender attempts BEGIN IMMEDIATE."""
    held, attempted, release = asyncio.Event(), asyncio.Event(), asyncio.Event()
    original_commit = MemorySession.commit
    engine = memory._get_async_engine().sync_engine
    tasks: list[asyncio.Task[object]] = []

    def hold_commit(session: MemorySession) -> None:
        session.flush()
        if not held.is_set():
            held.set()
            await_only(release.wait())
        original_commit(session)

    def observe_begin(*, statement: str, **kwargs: Any) -> None:
        if statement == "BEGIN IMMEDIATE" and held.is_set() and not release.is_set():
            attempted.set()

    event.listen(engine, "before_cursor_execute", observe_begin, named=True)
    try:
        with patch.object(MemorySession, "commit", new=hold_commit):
            tasks.append(asyncio.create_task(first()))
            await wait_for_event_async(event=held, tasks=tasks)
            tasks.append(asyncio.create_task(second()))
            await wait_for_event_async(event=attempted, tasks=tasks)
            assert not tasks[1].done()
            release.set()
            return await wait_for_completion_async(future=asyncio.gather(*tasks, return_exceptions=True))
    finally:
        release.set()
        for task in tasks:
            task.cancel()
        await settle_tasks_async(*tasks)
        event.remove(engine, "before_cursor_execute", observe_begin)


@pytest.mark.parametrize("promotion_first", [False, True])
async def test_promotion_serializes_with_last_score_cleanup_async(
    *, file_memory: SQLiteMemory, promotion_first: bool
) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    await file_memory.add_scores_to_memory_async(scores=[score], observations=[observation])
    promote = partial(file_memory.save_observation_async, observation=observation)
    remove_score = partial(_delete_score_async, memory=file_memory, score_id=score.id)

    results = await _compete_observation_writes_async(
        memory=file_memory,
        first=promote if promotion_first else remove_score,
        second=remove_score if promotion_first else promote,
    )

    assert results == ([observation.id, None] if promotion_first else [None, observation.id])
    async with _reopened_memory_async(file_memory) as reopened:
        assert await reopened.get_observations_async(observation_ids=[observation.id]) == [observation]
        assert await _is_retained_async(memory=reopened, observation_id=observation.id)
        counts = await _row_counts_async(reopened)
        assert counts["ObservationMessagePieceEntries"] == 1
        assert counts["ScoreEntries"] == counts["ScoreObservationEntries"] == 0


@pytest.mark.parametrize("delete_first", [False, True])
async def test_explicit_delete_serializes_with_score_link_insertion_async(
    *, file_memory: SQLiteMemory, delete_first: bool
) -> None:
    score, observation, _ = await _score_and_observation_async(file_memory)
    await file_memory.save_observation_async(observation=observation)
    remove = partial(file_memory.delete_observation_async, observation_id=observation.id)
    insert = partial(file_memory.add_scores_to_memory_async, scores=[score])

    results = await _compete_observation_writes_async(
        memory=file_memory, first=remove if delete_first else insert, second=insert if delete_first else remove
    )

    assert results[0] is None
    assert isinstance(results[1], ValueError)
    assert ("not found in memory" if delete_first else "still referenced by a score") in str(results[1])
    assert await file_memory.get_observations_async(observation_ids=[observation.id]) == (
        [] if delete_first else [observation]
    )
    counts = await _row_counts_async(file_memory)
    assert counts["ScoreEntries"] == counts["ScoreObservationEntries"] == int(not delete_first)


async def test_score_anchors_to_the_piece_when_its_original_was_never_stored(*, file_memory: SQLiteMemory) -> None:
    piece = MessagePiece(role="assistant", original_value="response", conversation_id=str(uuid.uuid4()), sequence=0)
    (await file_memory.add_message_pieces_to_memory_async(message_pieces=[piece]))
    missing_original = uuid.uuid4()
    with file_memory._get_session() as session:
        session.execute(
            text('UPDATE "PromptMemoryEntries" SET original_prompt_id = :original WHERE id = :id'),
            {"original": str(missing_original), "id": str(piece.id)},
        )
        session.commit()

    score = Score(
        score_value="true",
        score_type="true_false",
        scorable=MessageScorable(message_piece_ids=(piece.id,)),
        observation_ids=[],
        message_piece_id=piece.id,
    )

    with file_memory._get_session() as session:
        resolved = MemoryInterface._resolve_score_message_anchors(session=session, scores=[score])

    assert resolved[0].message_piece_id == piece.id
    assert resolved[0].scorable == MessageScorable(message_piece_ids=(piece.id,))
