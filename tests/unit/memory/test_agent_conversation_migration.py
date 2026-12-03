# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import importlib
import io
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.operations import Operations

PREVIOUS_REVISION = "5c6cb7e7554e"
REVISION = "ffd3cf3adbd9"
TABLES = {"AgentConversationEntries", "AgentMessageEntries"}


def _config_for(connection: sa.Connection) -> Config:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).resolve().parents[3] / "pyrit" / "memory" / "alembic"))
    config.attributes["connection"] = connection
    config.attributes["version_table"] = "pyrit_memory_alembic_version"
    return config


def test_migration_creates_and_drops_agent_tables() -> None:
    engine = sa.create_engine("sqlite:///:memory:")
    try:
        with engine.begin() as connection:
            config = _config_for(connection)
            command.upgrade(config, REVISION)
            assert set(sa.inspect(connection).get_table_names()) >= TABLES
            command.downgrade(config, PREVIOUS_REVISION)
            assert TABLES.isdisjoint(sa.inspect(connection).get_table_names())
    finally:
        engine.dispose()


def test_migration_compiles_bounded_keys_for_sql_server() -> None:
    output = io.StringIO()
    context = MigrationContext.configure(dialect_name="mssql", opts={"as_sql": True, "output_buffer": output})
    migration = importlib.import_module(f"pyrit.memory.alembic.versions.{REVISION}_add_agent_conversations")
    with Operations.context(context):
        migration.upgrade()
    assert "operator NVARCHAR(128) NULL" in output.getvalue()
