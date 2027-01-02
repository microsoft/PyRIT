# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for scoring pieces whose ``original_prompt_id`` names a message that was never stored."""

import uuid
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
from alembic import command
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Engine

from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.memory.migration import _make_config
from pyrit.models import Message, MessageScorable
from pyrit.score import SubStringScorer

_PREVIOUS_REVISION = "b4e7c1a9d2f6"


def _enable_foreign_keys(connection, _) -> None:
    cursor = connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


@pytest.fixture
def foreign_keys_enforced() -> Iterator[None]:
    event.listen(Engine, "connect", _enable_foreign_keys)
    try:
        yield
    finally:
        event.remove(Engine, "connect", _enable_foreign_keys)


async def _score_duplicated_piece_async(*, db_path: Path, stored_original: bool = False) -> uuid.UUID:
    """Store only a duplicate of a message, score it, and return the never-stored original's ID."""
    # ``SQLiteMemory`` is a singleton; build a separate instance for this test's database.
    memory = SQLiteMemory.__new__(SQLiteMemory)
    memory.__init__(db_path=db_path, skip_schema_migration=True)
    try:
        original = Message.from_prompt(prompt="attack content", role="user")
        original.message_pieces[0].conversation_id = str(uuid.uuid4())
        duplicate = original.duplicate()
        with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
            if stored_original:
                await memory.add_message_to_memory_async(request=original)
            await memory.add_message_to_memory_async(request=duplicate)
            await SubStringScorer(substring="attack").score_async(
                scorable=MessageScorable(message_piece_ids=(duplicate.message_pieces[0].id,))
            )
        original_id = original.message_pieces[0].id
        assert len(await memory.get_prompt_scores_async(prompt_ids=[duplicate.message_pieces[0].id])) == 1
        return original_id
    finally:
        await memory.dispose_engine_async()


def _score_foreign_key_columns(*, engine: Engine) -> list[list[str]]:
    return sorted(key["constrained_columns"] for key in inspect(engine).get_foreign_keys("ScoreEntries"))


@pytest.mark.usefixtures("foreign_keys_enforced")
async def test_score_duplicated_piece_with_foreign_keys_enforced_async(migrated_db_path: Path) -> None:
    await _score_duplicated_piece_async(db_path=migrated_db_path)


async def test_downgrade_refuses_to_orphan_scores_async(migrated_db_path: Path) -> None:
    original_id = await _score_duplicated_piece_async(db_path=migrated_db_path)
    engine = create_engine(f"sqlite:///{migrated_db_path}")
    try:
        with pytest.raises(RuntimeError, match="never stored"), engine.begin() as connection:
            command.downgrade(_make_config(connection=connection), _PREVIOUS_REVISION)
        with engine.connect() as connection:
            stored = connection.execute(text('SELECT prompt_request_response_id FROM "ScoreEntries"')).scalars().all()
        assert [uuid.UUID(value) for value in stored] == [original_id]
    finally:
        engine.dispose()


async def test_migration_round_trip_keeps_scores_index_and_other_keys_async(migrated_db_path: Path) -> None:
    engine = create_engine(f"sqlite:///{migrated_db_path}")
    try:
        head_keys = _score_foreign_key_columns(engine=engine)
        assert ["prompt_request_response_id"] not in head_keys
        with engine.begin() as connection:
            command.downgrade(_make_config(connection=connection), _PREVIOUS_REVISION)
        assert _score_foreign_key_columns(engine=engine) == sorted([*head_keys, ["prompt_request_response_id"]])
        with engine.begin() as connection:
            connection.execute(
                text(
                    'INSERT INTO "ScoreEntries" (id, score_value, status, score_type, score_metadata, '
                    "timestamp, is_intermediate) "
                    "VALUES (:id, 'True', 'complete', 'true_false', '{}', '2026-01-01', 0)"
                ),
                {"id": str(uuid.uuid4())},
            )
            command.upgrade(_make_config(connection=connection), "head")
        assert _score_foreign_key_columns(engine=engine) == head_keys
        indexes = {index["name"] for index in inspect(engine).get_indexes("ScoreEntries")}
        assert "ix_ScoreEntries_prompt_request_response_id" in indexes
        with engine.connect() as connection:
            assert connection.execute(text('SELECT COUNT(*) FROM "ScoreEntries"')).scalar() == 1
    finally:
        engine.dispose()


@pytest.mark.parametrize("direction", ["upgrade", "downgrade"])
async def test_migration_keeps_observation_links_with_foreign_keys_on_async(
    migrated_db_path: Path, direction: str
) -> None:
    await _score_duplicated_piece_async(db_path=migrated_db_path, stored_original=True)
    engine = create_engine(f"sqlite:///{migrated_db_path}")
    try:
        with engine.begin() as connection:
            if direction == "upgrade":
                command.downgrade(_make_config(connection=connection), _PREVIOUS_REVISION)
        with engine.begin() as connection:
            connection.execute(
                text(
                    'INSERT INTO "ScoreObservationEntries" (score_id, position, observation_id) '
                    'SELECT id, 0, :observation_id FROM "ScoreEntries"'
                ),
                {"observation_id": str(uuid.uuid4())},
            )
        links = text('SELECT COUNT(*) FROM "ScoreObservationEntries"')
        with engine.connect() as connection:
            before = connection.execute(links).scalar()
        assert before
        engine.dispose()
        event.listen(engine, "connect", _enable_foreign_keys)

        with pytest.raises(RuntimeError, match="foreign keys"), engine.begin() as connection:
            config = _make_config(connection=connection)
            if direction == "upgrade":
                command.upgrade(config, "head")
            else:
                command.downgrade(config, _PREVIOUS_REVISION)

        with engine.connect() as connection:
            assert connection.execute(links).scalar() == before
    finally:
        engine.dispose()
