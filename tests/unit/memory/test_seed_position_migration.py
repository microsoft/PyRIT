# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""An upgrade records the order that seeds were stored in, where the database still knows it."""

import importlib
from collections.abc import Iterator
from io import StringIO
from uuid import UUID

import pytest
import sqlalchemy as sa
from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations

from pyrit.memory.migration import _make_config, check_schema_migrations

_PREVIOUS_REVISION = "a9d3f7c1e5b2"
_REVISION = "b4e7c1a9d2f6"
_RELEASE_1_2_1 = "d6de1045cca4"
_VALUES = ["Describe the first picture.", "picture A", "picture B"]


@pytest.fixture
def connection() -> Iterator[sa.Connection]:
    engine = sa.create_engine("sqlite:///:memory:", poolclass=sa.StaticPool)
    with engine.begin() as connection:
        yield connection
    engine.dispose()


def _add_pieces(connection: sa.Connection) -> None:
    for index, value in enumerate(_VALUES):
        connection.execute(
            sa.text(
                'INSERT INTO "SeedPromptEntries" (id, value, data_type, date_added, added_by, seed_type, '
                "prompt_group_id, sequence) VALUES (:id, :value, 'text', '2026-12-01', 'test', 'prompt', :group, 0)"
            ),
            # Each ID sorts before the last one, so the order can't come from the IDs.
            {"id": UUID(int=9 - index).hex, "value": value, "group": UUID(int=100).hex},
        )


@pytest.mark.parametrize("stored_in", [_RELEASE_1_2_1, _PREVIOUS_REVISION])
def test_upgrade_keeps_the_order_that_sqlite_stored_seeds_in(connection: sa.Connection, stored_in: str) -> None:
    config = _make_config(connection=connection)
    command.upgrade(config, stored_in)
    _add_pieces(connection)

    command.upgrade(config, _REVISION)

    query = sa.text('SELECT position, value FROM "SeedPromptEntries"')
    assert sorted(connection.execute(query).all()) == list(enumerate(_VALUES, start=1))

    command.downgrade(config, _PREVIOUS_REVISION)

    assert "position" not in {column["name"] for column in sa.inspect(connection).get_columns("SeedPromptEntries")}
    assert list(connection.scalars(sa.text('SELECT value FROM "SeedPromptEntries" ORDER BY rowid'))) == _VALUES

    command.upgrade(config, "head")
    connection.commit()
    check_schema_migrations(engine=connection.engine)


def test_sql_server_upgrade_leaves_the_unknown_order_empty() -> None:
    migration = importlib.import_module(f"pyrit.memory.alembic.versions.{_REVISION}_order_seeds_in_a_group")
    output = StringIO()
    context = MigrationContext.configure(dialect_name="mssql", opts={"as_sql": True, "output_buffer": output})
    with Operations.context(context):
        migration.upgrade()

    ddl = output.getvalue()
    assert "ALTER TABLE [SeedPromptEntries] ADD position INTEGER NULL" in ddl
    assert "UPDATE" not in ddl
