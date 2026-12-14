# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path

import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory

from build_scripts.check_sqlserver_migrations import _round_trip_targets

_ENV = """
from alembic import context

context.configure(connection=context.config.attributes["connection"], target_metadata=None)
with context.begin_transaction():
    context.run_migrations()
"""


def _config(tmp_path: Path, revisions: dict[str, str | tuple[str, ...] | None]) -> Config:
    (tmp_path / "versions").mkdir()
    (tmp_path / "env.py").write_text(_ENV, encoding="utf-8")
    for revision, down_revision in revisions.items():
        (tmp_path / "versions" / f"{revision}.py").write_text(
            f"revision = {revision!r}\ndown_revision = {down_revision!r}\n"
            "def upgrade():\n    pass\ndef downgrade():\n    pass\n",
            encoding="utf-8",
        )
    config = Config()
    config.set_main_option("script_location", str(tmp_path))
    return config


def test_round_trip_targets_follow_nested_merges(tmp_path: Path) -> None:
    config = _config(
        tmp_path,
        {
            "root": None,
            "left": "root",
            "right": "root",
            "inner_merge": ("left", "right"),
            "feature": "left",
            "outer_merge": ("inner_merge", "feature"),
        },
    )

    targets = _round_trip_targets(ScriptDirectory.from_config(config))

    assert targets == ["feature-1", "left-1", "right-1"]
    engine = sa.create_engine("sqlite://")
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
        for target in targets:
            command.downgrade(config, target)
            command.upgrade(config, "head")
        assert connection.execute(sa.text("SELECT version_num FROM alembic_version")).scalars().all() == ["outer_merge"]
