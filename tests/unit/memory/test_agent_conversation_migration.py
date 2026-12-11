# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import importlib
import io

from alembic.migration import MigrationContext
from alembic.operations import Operations

MIGRATION = importlib.import_module("pyrit.memory.alembic.versions.ffd3cf3adbd9_add_agent_conversations")


def test_migration_compiles_bounded_keys_for_sql_server() -> None:
    output = io.StringIO()
    context = MigrationContext.configure(dialect_name="mssql", opts={"as_sql": True, "output_buffer": output})
    with Operations.context(context):
        MIGRATION.upgrade()
    assert "operator NVARCHAR(128) NULL" in output.getvalue()
