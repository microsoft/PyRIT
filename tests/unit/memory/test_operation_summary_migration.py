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

from pyrit.memory.migration import check_schema_migrations

_REVISION_MODULE = "pyrit.memory.alembic.versions.b6e1f4a8c302_add_operation_summary"
_READ_OPERATION = sa.text('SELECT * FROM "OperationEntries"')


def test_operation_summary_upgrade_preserves_existing_rows_and_downgrades() -> None:
    engine = sa.create_engine("sqlite:///:memory:")
    try:
        with engine.begin() as connection:
            config = Config()
            config.set_main_option(
                "script_location", str(Path(__file__).resolve().parents[3] / "pyrit" / "memory" / "alembic")
            )
            config.attributes["connection"] = connection
            config.attributes["version_table"] = "pyrit_memory_alembic_version"
            command.upgrade(config, "a3d5c7e9f1b2")
            connection.execute(
                sa.text(
                    "INSERT INTO OperationEntries (id, name, name_key, created_at, description) "
                    "VALUES ('operation', 'Case', 'case', '2026-12-28', 'Scope')"
                )
            )
            before = connection.execute(_READ_OPERATION).mappings().one()
            command.upgrade(config, "head")
            assert dict(connection.execute(_READ_OPERATION).mappings().one()) == {**before, "summary": ""}
        check_schema_migrations(engine=engine)
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            command.downgrade(config, "a3d5c7e9f1b2")
            assert dict(connection.execute(_READ_OPERATION).mappings().one()) == before
    finally:
        engine.dispose()


def test_operation_summary_sql_server_migration_fills_existing_rows_and_drops_its_default() -> None:
    migration = importlib.import_module(_REVISION_MODULE)
    scripts = []
    for run in (migration.upgrade, migration.downgrade):
        output = io.StringIO()
        context = MigrationContext.configure(dialect_name="mssql", opts={"as_sql": True, "output_buffer": output})
        with Operations.context(context):
            run()
        scripts.append(output.getvalue())
    upgrade, downgrade = scripts
    assert "ADD summary NVARCHAR(max) NOT NULL DEFAULT ''" in upgrade
    assert "col_name(parent_object_id, parent_column_id) = 'summary'" in downgrade
    assert downgrade.lower().index("drop constraint") < downgrade.lower().index("drop column summary")
