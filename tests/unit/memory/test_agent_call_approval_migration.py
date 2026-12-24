# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import importlib
import io
from pathlib import Path

from alembic import command
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import create_engine, inspect

from pyrit.memory.migration import _make_config

MIGRATION = importlib.import_module("pyrit.memory.alembic.versions.3d5d59bf1fe0_add_agent_call_approvals")


def test_migration_compiles_bounded_keys_for_sql_server() -> None:
    output = io.StringIO()
    context = MigrationContext.configure(dialect_name="mssql", opts={"as_sql": True, "output_buffer": output})
    with Operations.context(context):
        MIGRATION.upgrade()
    sql = output.getvalue()
    assert "ADD lease_holder_id UNIQUEIDENTIFIER NULL" in sql
    assert "conversation_id UNIQUEIDENTIFIER NOT NULL" in sql
    assert "decided_by NVARCHAR(128) NULL" in sql
    assert "CONSTRAINT fk_agent_calls_conversation FOREIGN KEY(conversation_id)" in sql
    assert "ON [AgentCallEntries] (conversation_id, sequence)" in sql


def test_migration_upgrades_and_downgrades_on_sqlite(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'approvals.db'}")
    try:
        with engine.begin() as connection:
            config = _make_config(connection=connection)
            command.upgrade(config, MIGRATION.revision)
            assert "AgentCallEntries" in inspect(connection).get_table_names()
            columns = {column["name"] for column in inspect(connection).get_columns("AgentConversationEntries")}
            assert {"lease_holder_id", "lease_expires_at"} <= columns

            command.downgrade(config, MIGRATION.down_revision)

            assert "AgentCallEntries" not in inspect(connection).get_table_names()
            columns = {column["name"] for column in inspect(connection).get_columns("AgentConversationEntries")}
            assert columns.isdisjoint({"lease_holder_id", "lease_expires_at"})
    finally:
        engine.dispose()
