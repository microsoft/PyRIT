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

MIGRATION = importlib.import_module("pyrit.memory.alembic.versions.7c41e9a2b6d3_add_scenario_start_requests")


def test_migration_compiles_for_sql_server() -> None:
    output = io.StringIO()
    context = MigrationContext.configure(dialect_name="mssql", opts={"as_sql": True, "output_buffer": output})
    with Operations.context(context):
        MIGRATION.upgrade()
    sql = output.getvalue()
    assert "id UNIQUEIDENTIFIER NOT NULL" in sql
    assert "caller_principal NVARCHAR(128) NULL" in sql
    assert "request_sha256 VARCHAR(64) NOT NULL" in sql


def test_migration_upgrades_and_downgrades_on_sqlite(tmp_path: Path) -> None:
    engine = create_engine(f"sqlite:///{tmp_path / 'starts.db'}")
    try:
        with engine.begin() as connection:
            config = _make_config(connection=connection)
            command.upgrade(config, MIGRATION.revision)
            assert "ScenarioStartRequestEntries" in inspect(connection).get_table_names()

            command.downgrade(config, MIGRATION.down_revision)

            tables = inspect(connection).get_table_names()
            assert "ScenarioStartRequestEntries" not in tables
            assert "AgentCallEntries" in tables
    finally:
        engine.dispose()
