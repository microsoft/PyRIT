# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from pyrit.memory.migration import check_schema_migrations
from pyrit.models import ScorerIdentifier

REVISION = "9eb25f4dd8ef"
PARENT_REVISION = "c7d9e1f3a5b2"


def _scorer_identifier_columns(connection: sa.Connection) -> set[str]:
    return {column["name"] for column in sa.inspect(connection).get_columns("ScorerIdentifiers")}


def test_require_refuses_condition_column_upgrades_and_downgrades() -> None:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).resolve().parents[3] / "pyrit" / "memory" / "alembic"))
    scripts = ScriptDirectory.from_config(config)
    assert len(scripts.get_heads()) == 1
    assert scripts.get_revision(REVISION).down_revision == PARENT_REVISION
    flagged = ScorerIdentifier(
        class_name="SelfAskRefusalScorer",
        class_module="pyrit.score.true_false.self_ask_refusal_scorer",
        scorer_type="true_false",
        require_refuses_condition=True,
    )
    engine = sa.create_engine("sqlite:///:memory:")
    try:
        with engine.begin() as connection:
            config.attributes["connection"] = connection
            config.attributes["version_table"] = "pyrit_memory_alembic_version"
            command.upgrade(config, PARENT_REVISION)
            assert "require_refuses_condition" not in _scorer_identifier_columns(connection)
            command.upgrade(config, REVISION)
            assert "require_refuses_condition" in _scorer_identifier_columns(connection)
            connection.execute(
                sa.text(
                    'INSERT INTO "ScorerIdentifiers" (hash, class_name, require_refuses_condition, identifier_json) '
                    "VALUES (:hash, :class_name, :require_refuses_condition, :identifier_json)"
                ),
                {
                    "hash": flagged.hash,
                    "class_name": flagged.class_name,
                    "require_refuses_condition": True,
                    "identifier_json": json.dumps(flagged.model_dump()),
                },
            )
            command.downgrade(config, PARENT_REVISION)
            assert "require_refuses_condition" not in _scorer_identifier_columns(connection)
            command.upgrade(config, "head")
            stored = connection.execute(sa.text('SELECT hash, identifier_json FROM "ScorerIdentifiers"')).one()
        check_schema_migrations(engine=engine)
    finally:
        engine.dispose()

    # identifier_json is the source of truth on reload, so the row keeps the flag across the round trip.
    assert stored[0] == flagged.hash
    assert ScorerIdentifier.model_validate(json.loads(stored[1])).require_refuses_condition is True
