# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from pyrit.memory.migration import check_schema_migrations

REVISION = "c2e4a6b8d0f3"
PARENT_REVISION = "7f79f84535f1"


def _columns(connection: sa.Connection) -> set[str]:
    return {column["name"] for column in sa.inspect(connection).get_columns("TargetIdentifiers")}


def _insert_target(connection: sa.Connection, *, target_hash: str, identifier_json: str) -> None:
    connection.execute(
        sa.text(
            'INSERT INTO "TargetIdentifiers" (hash, class_name, class_module, identifier_json, pyrit_version) '
            "VALUES (:hash, 'OpenAIResponseTarget', 'pyrit.prompt_target', :json, '1.0.0')"
        ),
        {"hash": target_hash, "json": identifier_json},
    )


def test_reasoning_effort_column_is_filled_from_stored_targets_and_downgrades() -> None:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).resolve().parents[3] / "pyrit" / "memory" / "alembic"))
    scripts = ScriptDirectory.from_config(config)
    assert len(scripts.get_heads()) == 1
    assert scripts.get_revision(REVISION).down_revision == PARENT_REVISION
    engine = sa.create_engine("sqlite:///:memory:")
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            config.attributes["version_table"] = "pyrit_memory_alembic_version"
            command.upgrade(config, PARENT_REVISION)
            assert "reasoning_effort" not in _columns(connection)
            _insert_target(connection, target_hash="a" * 64, identifier_json=json.dumps({"reasoning_effort": "high"}))
            _insert_target(connection, target_hash="b" * 64, identifier_json="{}")
            _insert_target(connection, target_hash="c" * 64, identifier_json='{"reasoning_effort": "low"')

            command.upgrade(config, REVISION)
            stored = connection.execute(sa.text('SELECT hash, reasoning_effort FROM "TargetIdentifiers"')).all()
            assert dict(tuple(row) for row in stored) == {"a" * 64: "high", "b" * 64: None, "c" * 64: None}

            command.downgrade(config, PARENT_REVISION)
            assert "reasoning_effort" not in _columns(connection)
            command.upgrade(config, "head")
        check_schema_migrations(engine=engine)
    finally:
        engine.dispose()
