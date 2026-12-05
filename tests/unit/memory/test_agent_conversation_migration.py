# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import importlib
import io

import sqlalchemy as sa
from alembic.migration import MigrationContext
from alembic.operations import Operations

MIGRATION = importlib.import_module("pyrit.memory.alembic.versions.ffd3cf3adbd9_add_agent_conversations")


def test_migration_creates_and_drops_agent_tables() -> None:
    engine = sa.create_engine("sqlite:///:memory:")
    try:
        with engine.begin() as connection, Operations.context(MigrationContext.configure(connection)):
            MIGRATION.upgrade()
            assert set(sa.inspect(connection).get_table_names()) == {"AgentConversationEntries", "AgentMessageEntries"}
            MIGRATION.downgrade()
            assert sa.inspect(connection).get_table_names() == []
    finally:
        engine.dispose()


def test_migration_compiles_bounded_keys_for_sql_server() -> None:
    output = io.StringIO()
    context = MigrationContext.configure(dialect_name="mssql", opts={"as_sql": True, "output_buffer": output})
    with Operations.context(context):
        MIGRATION.upgrade()
    assert "operator NVARCHAR(128) NULL" in output.getvalue()
