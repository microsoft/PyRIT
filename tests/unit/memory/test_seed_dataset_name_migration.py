# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Dataset names are limited to a length SQL Server can index, and reads of one dataset use that index."""

import importlib
from collections.abc import Iterator
from io import StringIO
from typing import Any
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import event
from sqlalchemy.dialects import mssql, sqlite
from sqlalchemy.orm import ORMExecuteState

from pyrit.memory import MemoryInterface, SeedEntry
from pyrit.memory.memory_session import MemorySession
from pyrit.memory.migration import _make_config, check_schema_migrations
from pyrit.models import SeedPrompt
from pyrit.models.request_limits import MAX_DATASET_NAME_LENGTH

_PREVIOUS_REVISION = "d5446ff64bef"
_REVISION = "a3d5c7e9f1b2"
_INDEX = "ix_SeedPromptEntries_dataset_name"
_LONGEST_NAME = "n" * MAX_DATASET_NAME_LENGTH
# Each emoji takes two of SQL Server's characters.
_TOO_MANY_EMOJI = "\N{GRINNING FACE}" * (MAX_DATASET_NAME_LENGTH // 2 + 1)


@pytest.fixture
def connection() -> Iterator[sa.Connection]:
    engine = sa.create_engine("sqlite:///:memory:", poolclass=sa.StaticPool)
    with engine.begin() as connection:
        command.upgrade(_make_config(connection=connection), _PREVIOUS_REVISION)
        yield connection
    engine.dispose()


def _add_seeds(connection: sa.Connection, *names: str | None) -> list[tuple[str, str, str | None]]:
    seeds = [(uuid4().hex, f"value {position}", name) for position, name in enumerate(names)]
    for seed_id, value, name in seeds:
        connection.execute(
            sa.text(
                'INSERT INTO "SeedPromptEntries" (id, value, data_type, dataset_name, date_added, added_by, '
                "seed_type, prompt_group_id) VALUES (:id, :value, 'text', :name, '2026-12-22', 'test', 'prompt', :id)"
            ),
            {"id": seed_id, "value": value, "name": name},
        )
    return seeds


def _stored_seeds(connection: sa.Connection) -> list[tuple[str, str, str | None]]:
    rows = connection.execute(sa.text('SELECT id, value, dataset_name FROM "SeedPromptEntries" ORDER BY value'))
    return [tuple(row) for row in rows]


def _schema(connection: sa.Connection) -> tuple[Any, ...]:
    inspector = sa.inspect(connection)
    [name] = [column for column in inspector.get_columns("SeedPromptEntries") if column["name"] == "dataset_name"]
    indexes = {index["name"]: index["column_names"] for index in inspector.get_indexes("SeedPromptEntries")}
    return name["type"].length, name["nullable"], indexes


def test_migration_round_trips_the_limit_and_index_and_keeps_every_seed(connection: sa.Connection) -> None:
    seeds = _add_seeds(connection, "stored", None, "", "trailing ", _LONGEST_NAME, _TOO_MANY_EMOJI[1:])
    config = _make_config(connection=connection)
    before = _schema(connection)
    assert before[0] is None
    assert _INDEX not in before[2]

    command.upgrade(config, _REVISION)

    length, nullable, indexes = _schema(connection)
    assert (length, nullable) == (MAX_DATASET_NAME_LENGTH, True)
    assert indexes == {**before[2], _INDEX: ["dataset_name"]}
    assert _stored_seeds(connection) == seeds

    command.downgrade(config, _PREVIOUS_REVISION)

    assert _schema(connection) == before
    assert _stored_seeds(connection) == seeds

    command.upgrade(config, "head")
    connection.commit()
    check_schema_migrations(engine=connection.engine)


# SQLite's length() stops at a NUL.
@pytest.mark.parametrize("too_long", [_LONGEST_NAME + "x", _TOO_MANY_EMOJI, "\0" + _LONGEST_NAME])
def test_migration_refuses_to_shorten_a_stored_name(connection: sa.Connection, too_long: str) -> None:
    seeds = _add_seeds(connection, "stored", too_long, too_long)

    with pytest.raises(ValueError, match="1 stored dataset name.*remove_seeds_from_memory_async") as refused:
        command.upgrade(_make_config(connection=connection), _REVISION)

    assert str(refused.value).endswith(repr(too_long))
    assert _schema(connection)[0] is None
    assert _stored_seeds(connection) == seeds


def test_sql_server_migration_shortens_the_column_and_keeps_its_collation() -> None:
    migration = importlib.import_module(f"pyrit.memory.alembic.versions.{_REVISION}_index_seeds_by_dataset_name")
    output = StringIO()
    context = MigrationContext.configure(dialect_name="mssql", opts={"as_sql": True, "output_buffer": output})
    stored = MagicMock(spec=sa.Connection, dialect=mssql.dialect())
    stored.execute.return_value.scalar_one.return_value = "Latin1_General_100_CS_AS"
    with Operations.context(context), pytest.MonkeyPatch.context() as patched:
        # Offline SQL has no stored names to check.
        patched.setattr(migration, "_reject_long_names", lambda: None)
        patched.setattr(migration.op, "get_bind", lambda: stored)
        migration.upgrade()
        migration.downgrade()
    ddl = output.getvalue()
    steps = [
        "ALTER TABLE [SeedPromptEntries] ALTER COLUMN dataset_name NVARCHAR(256) COLLATE Latin1_General_100_CS_AS NULL",
        f"CREATE INDEX [{_INDEX}] ON [SeedPromptEntries] (dataset_name) INCLUDE (prompt_group_id, seed_type, role, ",
        f"DROP INDEX [{_INDEX}] ON [SeedPromptEntries]",
        "ALTER TABLE [SeedPromptEntries] ALTER COLUMN dataset_name NVARCHAR(max) COLLATE Latin1_General_100_CS_AS NULL",
    ]
    positions = [ddl.index(step) for step in steps]
    assert positions == sorted(positions)


@pytest.mark.parametrize("name", [_LONGEST_NAME + "x", _TOO_MANY_EMOJI])
async def test_memory_rejects_a_dataset_name_it_cannot_store(sqlite_instance: MemoryInterface, name: str) -> None:
    with pytest.raises(ValueError, match="dataset_name is 25[78] characters; the most memory stores is 256"):
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedPrompt(value="hi", dataset_name=name)], added_by="test"
        )
    with pytest.raises(ValueError, match="dataset_name is 25[78] characters; the most memory stores is 256"):
        await sqlite_instance.reserve_dataset_upload_async(dataset_name=name, paths=[])
    assert await sqlite_instance.get_seed_dataset_names_async() == []


async def test_memory_stores_the_longest_dataset_name(sqlite_instance: MemoryInterface) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value="hi", dataset_name=_LONGEST_NAME)], added_by="test"
    )
    assert await sqlite_instance.get_seed_dataset_names_async() == [_LONGEST_NAME]


def test_reading_one_dataset_uses_the_index(connection: sa.Connection) -> None:
    command.upgrade(_make_config(connection=connection), "head")
    query = sa.select(SeedEntry.id).where(SeedEntry.dataset_name == "stored")
    compiled = str(query.compile(dialect=connection.dialect, compile_kwargs={"literal_binds": True}))
    plan = connection.execute(sa.text(f"EXPLAIN QUERY PLAN {compiled}")).all()
    assert any(_INDEX in row[-1] for row in plan)


@pytest.fixture
def statements() -> Iterator[list[sa.Executable]]:
    """Every statement that memory sessions run during the test."""
    captured: list[sa.Executable] = []

    def capture(state: ORMExecuteState) -> None:
        captured.append(state.statement)

    event.listen(MemorySession, "do_orm_execute", capture)
    yield captured
    event.remove(MemorySession, "do_orm_execute", capture)


@pytest.mark.parametrize(
    ("filters", "planned_for_dataset"),
    [
        ({}, True),
        ({"seed_type": "prompt"}, True),
        # Reads by hash or group ID name thousands of values, which SQL Server is slow to plan each time.
        ({"value_sha256": ["0" * 64]}, False),
        ({"prompt_group_ids": [uuid4()]}, False),
    ],
)
async def test_sql_server_plans_each_whole_dataset_read_for_that_dataset(
    *,
    sqlite_instance: MemoryInterface,
    statements: list[sa.Executable],
    filters: dict[str, Any],
    planned_for_dataset: bool,
) -> None:
    await sqlite_instance.get_seeds_async(dataset_name="stored", **filters)
    [read] = statements
    assert str(read.compile(dialect=mssql.dialect())).endswith("OPTION (RECOMPILE)") is planned_for_dataset
    assert "RECOMPILE" not in str(read.compile(dialect=sqlite.dialect()))


async def test_sql_server_plans_each_page_read_for_its_dataset(
    sqlite_instance: MemoryInterface, statements: list[sa.Executable]
) -> None:
    await sqlite_instance.get_seed_group_page_async(dataset_names=["stored"], limit=5, harm_categories=["any"])
    await sqlite_instance.get_seed_group_page_async(dataset_names=["stored", "other"], limit=5)
    planned = [str(read.compile(dialect=mssql.dialect())).endswith("OPTION (RECOMPILE)") for read in statements]
    # A page across datasets can name thousands of them, which SQL Server is slow to plan each time.
    assert planned == [True, True, False, False]
