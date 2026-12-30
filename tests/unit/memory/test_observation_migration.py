# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import importlib
import json
import os
import uuid
from collections.abc import AsyncGenerator, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations
from alembic.script import ScriptDirectory
from sqlalchemy import event
from sqlalchemy.dialects import mssql
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.orm import Session

from build_scripts.check_sqlserver_migrations import _temporary_database
from pyrit.memory import AzureSQLMemory, MemoryInterface, PromptMemoryEntry, SeedEntry, SQLiteMemory
from pyrit.memory.memory_models import (
    ObservationEntry,
    ObservationSourceIdentifierEntry,
    ScoreEntry,
)
from pyrit.memory.migration import _make_config, check_schema_migrations, run_schema_migrations
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    MessagePiece,
    MessageScorable,
    Observation,
    Score,
    ScorerTargetResponsePayload,
    ScoringExpectation,
    scoring_expectation_fingerprint,
)
from pyrit.models.score.observation import _message_piece_digest, _response_piece_digest

_RETENTION_REVISION = "7f79f84535f1"
_RETENTION_PARENT = "a3d5c7e9f1b2"


def _operations(connection: sa.Connection) -> Operations:
    return Operations(MigrationContext.configure(connection))


def test_observation_migration_creates_and_drops_tables():
    migration = importlib.import_module("pyrit.memory.alembic.versions.2c4e6a8b0d1f_add_observations")
    engine = sa.create_engine("sqlite:///:memory:")
    metadata = sa.MetaData()
    for table_name in (
        "ScorableContentEntries",
        "PromptMemoryEntries",
        "ScoreEntries",
    ):
        sa.Table(
            table_name,
            metadata,
            sa.Column("id", sa.Uuid().with_variant(sa.CHAR(36), "sqlite"), primary_key=True),
        )
    metadata.create_all(engine)

    with engine.begin() as connection:
        with patch.object(migration, "op", _operations(connection)):
            migration.upgrade()
        table_names = set(sa.inspect(connection).get_table_names())
        assert {
            "ObservationEntries",
            "ObservationMessagePieceEntries",
            "ScoreObservationEntries",
        } <= table_names
        index_names = {
            index["name"]
            for table_name in (
                "ObservationEntries",
                "ObservationMessagePieceEntries",
                "ScoreObservationEntries",
            )
            for index in sa.inspect(connection).get_indexes(table_name)
        }
        assert {
            "ix_ObservationEntries_scorable_content_id",
            "ix_ObservationEntries_scored_message_piece_id",
            "ix_ObservationMessagePieceEntries_message_piece_id",
            "ix_ScoreObservationEntries_observation_id",
        } <= index_names
        trigger_names = set(
            connection.execute(sa.text("SELECT name FROM sqlite_master WHERE type = 'trigger'")).scalars()
        )
        assert {
            "trg_observation_prompt_immutable_update",
            "trg_observation_prompt_immutable_delete",
            "trg_observation_content_immutable_update",
            "trg_observation_content_immutable_delete",
        } <= trigger_names

        with patch.object(migration, "op", _operations(connection)):
            migration.downgrade()
        table_names = set(sa.inspect(connection).get_table_names())
        assert "ObservationEntries" not in table_names
        assert "ObservationMessagePieceEntries" not in table_names
        assert "ScoreObservationEntries" not in table_names
        assert (
            connection.execute(
                sa.text("SELECT COUNT(*) FROM sqlite_master WHERE type = 'trigger' AND name LIKE 'trg_observation_%'")
            ).scalar_one()
            == 0
        )


@pytest.fixture(params=["sqlite", "sqlserver"])
def retention_database(*, request: pytest.FixtureRequest, tmp_path: Path) -> Iterator[sa.Engine]:
    """Provide an isolated file-backed SQLite or task-owned SQL Server database."""
    if request.param == "sqlserver":
        if not os.environ.get("PYRIT_TEST_SQLSERVER_URL"):
            pytest.skip("Requires a disposable SQL Server, not Azure production access")
        with _temporary_database() as engine:
            yield engine
        return
    engine = sa.create_engine(f"sqlite:///{tmp_path / 'observation-migration.db'}")
    try:
        yield engine
    finally:
        engine.dispose()


def _insert_observation(*, connection: sa.Connection, observation: Observation) -> None:
    """Insert canonical evidence with a native UTC datetime, exercising the database's ownership default."""
    connection.execute(
        sa.text(
            'INSERT INTO "ObservationEntries" '
            "(id, source_identifier_hash, acquisition, observed_at, scorable, payload, metadata, "
            "scored_message_piece_id, scorable_content_id, pyrit_version) "
            "VALUES (:id, :source, :acquisition, :observed_at, :scorable, :payload, :metadata, "
            ":piece, :content, :version)"
        ).bindparams(sa.bindparam("observed_at", type_=sa.DateTime())),
        {
            "id": str(observation.id),
            "source": observation.source_identifier.hash,
            "acquisition": observation.acquisition.value,
            "observed_at": observation.observed_at.astimezone(UTC).replace(tzinfo=None),
            "scorable": json.dumps(observation.scorable.model_dump(mode="json")),
            "payload": json.dumps(observation.payload.model_dump(mode="json")),
            "metadata": json.dumps(observation.metadata),
            "piece": str(observation.scored_message_piece_id) if observation.scored_message_piece_id else None,
            "content": str(observation.scorable_content_id) if observation.scorable_content_id else None,
            "version": observation.source_identifier.pyrit_version,
        },
    )
    for position, piece_id in enumerate(observation.evidence_message_piece_ids):
        connection.execute(
            sa.text(
                'INSERT INTO "ObservationMessagePieceEntries" (observation_id, position, message_piece_id) '
                "VALUES (:observation, :position, :piece)"
            ),
            {"observation": str(observation.id), "position": position, "piece": str(piece_id)},
        )


def _seed_parent_observation(engine: sa.Engine) -> tuple[Observation, Score, MessagePiece]:
    """Seed main with real observation evidence, ordered links, and a Unicode-named dataset."""
    observed_at = datetime(2026, 12, 1, 23, 59, 59, 333000, tzinfo=UTC)
    source = ComponentIdentifier(
        class_name="SyntheticObservationSource",
        class_module="tests.unit.memory",
        children={"reader": ComponentIdentifier(class_name="SyntheticReader", class_module="tests.unit.memory")},
    )
    piece = MessagePiece(
        role="assistant",
        original_value="acknowledged",
        conversation_id=str(uuid.uuid4()),
        sequence=0,
        timestamp=observed_at,
    )
    scorable = MessageScorable(message_piece_ids=(piece.id,))
    score = Score(score_value="true", score_type="true_false", scorable=scorable)
    with engine.begin() as connection:
        command.upgrade(_make_config(connection=connection), _RETENTION_PARENT)
        assert connection.scalar(sa.text("SELECT version_num FROM pyrit_memory_alembic_version")) == _RETENTION_PARENT
        with Session(bind=connection) as session:
            entry = PromptMemoryEntry(entry=piece)
            session.add(entry)
            session.add(ObservationSourceIdentifierEntry.from_domain_model(source))
            session.add(ScoreEntry(entry=score))
            session.flush()
            # Names its columns, because this revision doesn't have the ones that later revisions add.
            session.execute(
                sa.insert(SeedEntry).values(
                    id=uuid.uuid4(),
                    value="acknowledged",
                    data_type="text",
                    dataset_name="synthetic \u2713",
                    date_added=observed_at,
                    added_by="synthetic-migration",
                    seed_type="prompt",
                )
            )
            session.refresh(entry)
            canonical_piece = entry.get_message_piece()
            observation = Observation(
                source_identifier=source,
                acquisition=Acquisition.COMPLETE,
                observed_at=observed_at,
                scorable=scorable,
                payload=ScorerTargetResponsePayload(
                    scored_piece_id=piece.id,
                    message_piece_ids=(piece.id,),
                    message_piece_digests=(_response_piece_digest(canonical_piece, include_id=True),),
                    scored_evidence_digest=_message_piece_digest(canonical_piece, include_id=False),
                    expectation_fingerprint=scoring_expectation_fingerprint(
                        ScoringExpectation(objective="Judge the response")
                    ),
                ),
                metadata={"purpose": "seeded migration evidence", "unicode": "\u2713"},
            )
            _insert_observation(connection=connection, observation=observation)
            connection.execute(
                sa.text(
                    'INSERT INTO "ScoreObservationEntries" (score_id, position, observation_id) '
                    "VALUES (:score, 0, :observation)"
                ),
                {"score": str(score.id), "observation": str(observation.id)},
            )
            session.commit()
    return observation, score, canonical_piece


def _evidence_rows(engine: sa.Engine) -> dict[str, list[Any]]:
    """Read the exact preexisting evidence and links, excluding the new ownership column."""
    projections = {
        "ObservationEntries": (
            "id, source_identifier_hash, acquisition, observed_at, scorable, payload, metadata, "
            "scorable_content_id, scored_message_piece_id, pyrit_version"
        ),
        "ObservationSourceIdentifiers": "hash, identifier_json",
        "ObservationMessagePieceEntries": "observation_id, position, message_piece_id",
        "ScoreObservationEntries": "score_id, position, observation_id",
        "ScoreEntries": "id, scorable",
        "PromptMemoryEntries": "id, original_value, converted_value",
        "SeedPromptEntries": "id, value, dataset_name",
    }
    with engine.connect() as connection:
        return {
            table: list(connection.execute(sa.text(f'SELECT {columns} FROM "{table}"')).all())
            for table, columns in projections.items()
        }


@asynccontextmanager
async def _migrated_memory_async(engine: sa.Engine) -> AsyncGenerator[MemoryInterface, None]:
    """Use real native database drivers, replacing only Azure identity/blob setup for the disposable server."""
    if engine.dialect.name == "sqlite":
        memory = SQLiteMemory.__new__(SQLiteMemory)
        memory.__init__(db_path=engine.url.database, silent=True)
        try:
            yield memory
        finally:
            await memory.dispose_engine_async()
        return

    sql_memory = AzureSQLMemory.__new__(AzureSQLMemory)

    def create_native_engine() -> AsyncEngine:
        return create_async_engine(engine.url.set(drivername="mssql+aioodbc"), connect_args={"timeout": 5})

    with (
        patch.object(sql_memory, "_enable_azure_authorization"),
        patch.object(sql_memory, "_init_storage_io"),
        patch.object(sql_memory, "_create_engine", return_value=engine),
        patch.object(sql_memory, "_create_async_engine", side_effect=create_native_engine),
    ):
        sql_memory.__init__(
            connection_string=engine.url.render_as_string(hide_password=False),
            results_container_url="https://example.invalid/results",
            _defer_initialization=True,
        )
        try:
            yield sql_memory
        finally:
            await sql_memory.dispose_engine_async()


async def test_retention_upgrade_preserves_seeded_evidence_and_defaults_async(retention_database: sa.Engine) -> None:
    observation, score, piece = _seed_parent_observation(retention_database)
    before = _evidence_rows(retention_database)
    with retention_database.connect() as connection:
        scripts = ScriptDirectory.from_config(_make_config(connection=connection))
        [head] = scripts.get_heads()
        assert scripts.get_revision(_RETENTION_REVISION).down_revision == _RETENTION_PARENT

    run_schema_migrations(engine=retention_database, silent=True)

    assert _evidence_rows(retention_database) == before
    check_schema_migrations(engine=retention_database)
    default_created = observation.model_copy(update={"id": uuid.uuid4()})
    with retention_database.begin() as connection:
        _insert_observation(connection=connection, observation=default_created)
        markers = connection.execute(sa.text('SELECT is_explicitly_retained FROM "ObservationEntries"')).scalars().all()
        assert markers == [False, False]
        assert "ix_SeedPromptEntries_dataset_name" in {
            index["name"] for index in sa.inspect(connection).get_indexes("SeedPromptEntries")
        }
        dataset_column = next(
            column
            for column in sa.inspect(connection).get_columns("SeedPromptEntries")
            if column["name"] == "dataset_name"
        )
        assert dataset_column["type"].length == 256
    upgraded_rows = _evidence_rows(retention_database)
    run_schema_migrations(engine=retention_database, silent=True)
    assert _evidence_rows(retention_database) == upgraded_rows
    with retention_database.connect() as connection:
        assert connection.scalar(sa.text("SELECT version_num FROM pyrit_memory_alembic_version")) == head
        assert (
            connection.execute(sa.text('SELECT is_explicitly_retained FROM "ObservationEntries"')).scalars().all()
            == markers
        )
    async with _migrated_memory_async(retention_database) as memory:
        assert await memory.get_observations_async(observation_ids=[observation.id, default_created.id]) == [
            observation,
            default_created,
        ]
        assert (await memory.get_scores_async(score_ids=[score.id]))[0].observation_ids == [observation.id]
        assert (await memory.get_message_pieces_async(prompt_ids=[piece.id]))[0] == piece


async def test_retention_after_migration_survives_score_removal_and_reopen_async(retention_database: sa.Engine) -> None:
    observation, score, piece = _seed_parent_observation(retention_database)
    run_schema_migrations(engine=retention_database, silent=True)
    async with _migrated_memory_async(retention_database) as memory:
        assert await memory.save_observation_async(observation=observation) == observation.id
        async with await memory.get_session_async() as session:
            entry = await session.get(ScoreEntry, score.id)
            assert entry is not None
            await session.delete(entry)
            await session.commit()
    async with _migrated_memory_async(retention_database) as reopened:
        assert await reopened.get_observations_async(observation_ids=[observation.id]) == [observation]
        assert await reopened.get_scores_async(score_ids=[score.id]) == []
        await reopened.delete_observation_async(observation_id=observation.id)
        assert await reopened.get_observations_async(observation_ids=[observation.id]) == []
        assert (await reopened.get_message_pieces_async(prompt_ids=[piece.id]))[0] == piece
    with retention_database.connect() as connection:
        assert connection.scalar(sa.text('SELECT COUNT(*) FROM "ObservationSourceIdentifiers"')) == 1
        assert connection.scalar(sa.text('SELECT COUNT(*) FROM "ObservationMessagePieceEntries"')) == 0
        assert connection.scalar(sa.text('SELECT COUNT(*) FROM "ScoreObservationEntries"')) == 0


def test_retention_migration_safe_downgrade_and_reupgrade_preserves_evidence(retention_database: sa.Engine) -> None:
    _seed_parent_observation(retention_database)
    before = _evidence_rows(retention_database)
    run_schema_migrations(engine=retention_database, silent=True)

    with retention_database.begin() as connection:
        command.downgrade(_make_config(connection=connection), _RETENTION_PARENT)
        assert connection.scalar(sa.text("SELECT version_num FROM pyrit_memory_alembic_version")) == _RETENTION_PARENT
        assert "ix_SeedPromptEntries_dataset_name" in {
            index["name"] for index in sa.inspect(connection).get_indexes("SeedPromptEntries")
        }
        dataset_column = next(
            column
            for column in sa.inspect(connection).get_columns("SeedPromptEntries")
            if column["name"] == "dataset_name"
        )
        assert dataset_column["type"].length == 256
        columns = {column["name"]: column for column in sa.inspect(connection).get_columns("ObservationEntries")}
        assert "is_explicitly_retained" not in columns
        if connection.dialect.name == "mssql":
            assert isinstance(columns["observed_at"]["type"], mssql.DATETIME)
    assert _evidence_rows(retention_database) == before

    run_schema_migrations(engine=retention_database, silent=True)
    assert _evidence_rows(retention_database) == before
    check_schema_migrations(engine=retention_database)
    with retention_database.connect() as connection:
        assert connection.scalar(sa.text('SELECT is_explicitly_retained FROM "ObservationEntries"')) == 0


def _assert_retention_downgrade_refused(*, engine: sa.Engine, message: str) -> None:
    """Prove that the actual downgrade rejects data loss without issuing DDL or advancing its revision."""
    with engine.begin() as connection:
        command.downgrade(_make_config(connection=connection), _RETENTION_REVISION)
    ddl = []

    def record_ddl(*, statement: str, **kwargs: Any) -> None:
        if statement.lstrip().upper().startswith(("ALTER TABLE", "DROP TABLE")):
            ddl.append(statement)

    event.listen(engine, "before_cursor_execute", record_ddl, named=True)
    try:
        with pytest.raises(ValueError, match=message):
            with engine.begin() as connection:
                command.downgrade(_make_config(connection=connection), _RETENTION_PARENT)
    finally:
        event.remove(engine, "before_cursor_execute", record_ddl)
    assert ddl == []
    with engine.connect() as connection:
        assert connection.scalar(sa.text("SELECT version_num FROM pyrit_memory_alembic_version")) == _RETENTION_REVISION
        assert "is_explicitly_retained" in {
            column["name"] for column in sa.inspect(connection).get_columns("ObservationEntries")
        }


def test_retention_downgrade_rejects_retained_rows_before_ddl(retention_database: sa.Engine) -> None:
    observation, _, _ = _seed_parent_observation(retention_database)
    run_schema_migrations(engine=retention_database, silent=True)
    with retention_database.begin() as connection:
        connection.execute(
            sa.text('UPDATE "ObservationEntries" SET is_explicitly_retained = 1 WHERE id = :id'),
            {"id": str(observation.id)},
        )
    before = _evidence_rows(retention_database)

    _assert_retention_downgrade_refused(engine=retention_database, message="retained observations")

    assert _evidence_rows(retention_database) == before
    with retention_database.connect() as connection:
        assert connection.scalar(sa.text('SELECT is_explicitly_retained FROM "ObservationEntries"')) == 1


def test_observation_timestamp_precision_is_scoped_to_observations() -> None:
    assert str(ObservationEntry.__table__.c.observed_at.type.compile(dialect=mssql.dialect())) == "DATETIME2(6)"
    assert str(ScoreEntry.__table__.c.timestamp.type.compile(dialect=mssql.dialect())) == "DATETIME"
    assert str(PromptMemoryEntry.__table__.c.timestamp.type.compile(dialect=mssql.dialect())) == "DATETIME"


def _assert_sqlserver_observation_timestamp_type(*, connection: sa.Connection) -> None:
    """
    Verify DATETIME2(6) using the database catalog because SQLAlchemy reflection omits its precision.

    Args:
        connection (sa.Connection): The live SQL Server migration-test connection.
    """
    column = next(
        column for column in sa.inspect(connection).get_columns("ObservationEntries") if column["name"] == "observed_at"
    )
    assert isinstance(column["type"], mssql.DATETIME2)
    scale = connection.execute(
        sa.text(
            "SELECT scale FROM sys.columns WHERE object_id = OBJECT_ID('ObservationEntries') AND name = 'observed_at'"
        )
    ).scalar_one()
    assert scale == 6


def test_sqlserver_upgrade_preserves_actual_legacy_timestamp_values(retention_database: sa.Engine) -> None:
    if retention_database.dialect.name != "mssql":
        pytest.skip("SQL Server DATETIME conversion semantics")
    observation, _, _ = _seed_parent_observation(retention_database)
    with retention_database.begin() as connection:
        for microsecond in (0, 1000, 2000, 3000, 7000, 123000, 123456, 333000, 997000, 999000):
            legacy = datetime(2026, 12, 31, 23, 59, 59, microsecond, tzinfo=UTC)
            _insert_observation(
                connection=connection,
                observation=observation.model_copy(update={"id": uuid.uuid4(), "observed_at": legacy}),
            )
        before = dict(connection.execute(sa.text('SELECT id, observed_at FROM "ObservationEntries"')).all())
    assert {value.microsecond for value in before.values()} >= {0, 3000, 7000, 123000, 333000, 997000}
    assert 123456 not in {value.microsecond for value in before.values()}

    run_schema_migrations(engine=retention_database, silent=True)

    with retention_database.connect() as connection:
        after = dict(connection.execute(sa.text('SELECT id, observed_at FROM "ObservationEntries"')).all())
        assert after == before
        _assert_sqlserver_observation_timestamp_type(connection=connection)
    check_schema_migrations(engine=retention_database)


async def test_sqlserver_observation_saves_keep_microseconds_repeat_equality_and_utc_async(
    retention_database: sa.Engine,
) -> None:
    if retention_database.dialect.name != "mssql":
        pytest.skip("Requires SQL Server's native datetime2 driver round trip")
    seeded, _, _ = _seed_parent_observation(retention_database)
    run_schema_migrations(engine=retention_database, silent=True)
    observations = [
        seeded.model_copy(
            update={
                "id": uuid.uuid4(),
                "observed_at": datetime(2026, 12, 31, 23, 59, 59, microsecond, tzinfo=timezone(timedelta(hours=-5))),
            }
        )
        for microsecond in (1, 999, 3000, 7000, 123456, 333333, 996667, 999999)
    ]
    async with _migrated_memory_async(retention_database) as memory:
        for observation in observations:
            assert await memory.save_observation_async(observation=observation) == observation.id
            assert await memory.save_observation_async(observation=observation) == observation.id
    run_schema_migrations(engine=retention_database, silent=True)
    async with _migrated_memory_async(retention_database) as reopened:
        stored = await reopened.get_observations_async(observation_ids=[observation.id for observation in observations])
        assert stored == observations
        assert [observation.observed_at.microsecond for observation in stored] == [
            observation.observed_at.microsecond for observation in observations
        ]
        assert all(observation.observed_at.tzinfo is UTC for observation in stored)
        for observation in stored:
            await reopened.delete_observation_async(observation_id=observation.id)


def test_sqlserver_downgrade_refuses_timestamp_loss_before_ddl(retention_database: sa.Engine) -> None:
    if retention_database.dialect.name != "mssql":
        pytest.skip("SQL Server legacy timestamp representation")
    observation, _, _ = _seed_parent_observation(retention_database)
    run_schema_migrations(engine=retention_database, silent=True)
    timestamps = (
        datetime(1752, 12, 31, 23, 59, 59, tzinfo=UTC),
        datetime(2026, 12, 1, 0, 0, 0, 1, tzinfo=UTC),
        datetime(2026, 12, 1, 0, 0, 0, 3333, tzinfo=UTC),
        datetime(2026, 12, 1, 0, 0, 0, 123456, tzinfo=UTC),
        datetime(9999, 12, 31, 23, 59, 59, 999999, tzinfo=UTC),
    )
    for timestamp in timestamps:
        with retention_database.begin() as connection:
            connection.execute(
                sa.text('UPDATE "ObservationEntries" SET observed_at = :timestamp WHERE id = :id'),
                {
                    "timestamp": timestamp.replace(tzinfo=None).isoformat(timespec="microseconds"),
                    "id": str(observation.id),
                },
            )
        before = _evidence_rows(retention_database)

        _assert_retention_downgrade_refused(engine=retention_database, message="timestamp")

        assert _evidence_rows(retention_database) == before
        with retention_database.connect() as connection:
            _assert_sqlserver_observation_timestamp_type(connection=connection)
