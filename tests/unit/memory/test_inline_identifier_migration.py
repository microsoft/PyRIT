# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Revision b8e2d4f6a0c3 links every inline identifier before dropping the inline columns."""

import functools
import importlib
import json
import os
import tempfile
import uuid
from collections.abc import AsyncGenerator, Generator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.exc import IntegrityError

from build_scripts.check_sqlserver_migrations import _temporary_database
from pyrit.common import Singleton
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import SQLiteMemory
from pyrit.memory.memory_models import LEGACY_PYRIT_VERSION, _load_identifier
from pyrit.memory.migration import check_schema_migrations, run_schema_migrations
from pyrit.models import (
    Acquisition,
    ComponentIdentifier,
    IdentifierFilter,
    IdentifierType,
    MessagePiece,
    ObjectiveTargetEvaluationIdentifier,
    Observation,
    ScenarioEvaluationIdentifier,
    ScenarioIdentifier,
    ScorerEvaluationIdentifier,
    ScorerIdentifier,
    TargetIdentifier,
    ToolEventsObservationPayload,
    TraceCoverage,
    TraceScorable,
)

_PREVIOUS_REVISION = "4a7c2e9f1b36"
_REVISION = "b8e2d4f6a0c3"
_MIGRATION = "pyrit.memory.alembic.versions.b8e2d4f6a0c3_store_identifiers_only_in_identifier_tables"
_V1_IDENTIFIERS = "pyrit.memory.alembic.versions.e5f7a9c1b3d2_add_identifiers_tables"
_CURRENT_EVAL_HASH = "c" * 64
_OLDER_EVAL_HASH = "b" * 64

_SCORER = ComponentIdentifier(
    class_name="SelfAskTrueFalseScorer",
    class_module="pyrit.score",
    params={"scorer_type": "true_false"},
    children={
        "prompt_target": ComponentIdentifier(
            class_name="OpenAIChatTarget",
            class_module="pyrit.prompt_target",
            params={"model_name": "gpt-4o"},
            pyrit_version="1.0.0",
        )
    },
    pyrit_version="1.0.0",
)
_UNLINKED_SCORER = ComponentIdentifier(
    class_name="SubStringScorer", class_module="pyrit.score", params={"substring": "molotov"}, pyrit_version="1.0.0"
)
_PRE_V1_SCORER = {"__type__": "SubStringScorer", "__module__": "pyrit.score.substring_scorer", "substring": "legacy"}


def _config(connection: Connection) -> Config:
    config = Config()
    config.set_main_option("script_location", str(Path(__file__).resolve().parents[3] / "pyrit" / "memory" / "alembic"))
    config.attributes["connection"] = connection
    return config


#: The databases the raw-SQL upgrade and downgrade tests run on. SQL Server needs a disposable server.
_DIALECTS = ["sqlite", "sqlserver"]


def _upgrade_to_previous_revision(engine: Engine) -> None:
    with engine.begin() as connection:
        command.upgrade(_config(connection), _PREVIOUS_REVISION)


@functools.cache
def _previous_revision_file() -> bytes:
    """An empty SQLite database at the previous revision, which each test copies instead of replaying the history."""
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = Path(temp_dir, "previous.db")
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            _upgrade_to_previous_revision(engine)
        finally:
            engine.dispose()
        return db_path.read_bytes()


@contextmanager
def _sqlite_database(file_name: str) -> Generator[tuple[Engine, str], None, None]:
    """An empty SQLite database at the previous revision."""
    with tempfile.TemporaryDirectory() as temp_dir:
        db_path = os.path.join(temp_dir, file_name)
        Path(db_path).write_bytes(_previous_revision_file())
        engine = create_engine(f"sqlite:///{db_path}")
        try:
            yield engine, db_path
        finally:
            engine.dispose()


@contextmanager
def _database(dialect: str, file_name: str) -> Generator[Engine, None, None]:
    """An empty database at the previous revision on ``dialect``; SQL Server tests skip without a disposable server."""
    if dialect == "sqlserver":
        if not os.environ.get("PYRIT_TEST_SQLSERVER_URL"):
            pytest.skip("Requires a disposable SQL Server, not Azure production access")
        with _temporary_database() as engine:
            _upgrade_to_previous_revision(engine)
            yield engine
        return
    with _sqlite_database(file_name) as (engine, _):
        yield engine


def _row_key(row_id: object) -> str:
    # SQL Server returns UNIQUEIDENTIFIER values as upper-case text; SQLite returns the stored text.
    return str(row_id).lower()


@asynccontextmanager
async def _memory(db_path: str) -> AsyncGenerator[SQLiteMemory, None]:
    """A fresh SQLiteMemory on the upgraded ``db_path``. SQLiteMemory is a singleton, so a shared one is left alone."""
    with patch.dict(Singleton._instances):
        Singleton._instances.pop(SQLiteMemory, None)
        memory = SQLiteMemory(db_path=db_path, skip_schema_migration=True)
        assert isinstance(memory, SQLiteMemory)
        try:
            yield memory
        finally:
            await memory.dispose_engine_async()


def _insert_score(
    connection: Connection, *, inline: str, identifier_hash: str | None = None, pyrit_version: str = "1.0.0"
) -> str:
    score_id = str(uuid.uuid4())
    connection.execute(
        text(
            'INSERT INTO "ScoreEntries" (id, score_value, score_type, score_metadata, scorer_class_identifier, '
            "scorer_identifier_hash, timestamp, is_intermediate, status, pyrit_version) "
            "VALUES (:id, 'true', 'true_false', '{}', :inline, :hash, '2026-12-01', 0, 'complete', :pyrit_version)"
        ),
        {"id": score_id, "inline": inline, "hash": identifier_hash, "pyrit_version": pyrit_version},
    )
    return score_id


def _seed(connection: Connection) -> dict[str, str]:
    """Seed current, older-rules, never-linked, pre-v1.0, unreadable, and empty score rows."""
    connection.execute(
        text(
            'INSERT INTO "ScorerIdentifiers" (hash, class_name, class_module, identifier_json, pyrit_version) '
            "VALUES (:hash, :class_name, 'pyrit.score', :json, '1.0.0')"
        ),
        {
            "hash": _SCORER.hash,
            "class_name": _SCORER.class_name,
            "json": json.dumps(_SCORER.with_eval_hash(_OLDER_EVAL_HASH).model_dump()),
        },
    )
    return {
        "older_rules": _insert_score(
            connection,
            inline=json.dumps(_SCORER.with_eval_hash(_OLDER_EVAL_HASH).model_dump()),
            identifier_hash=_SCORER.hash,
        ),
        "current": _insert_score(
            connection,
            inline=json.dumps(_SCORER.with_eval_hash(_CURRENT_EVAL_HASH).model_dump()),
            identifier_hash=_SCORER.hash,
        ),
        "never_linked": _insert_score(
            connection, inline=json.dumps(_UNLINKED_SCORER.with_eval_hash(_CURRENT_EVAL_HASH).model_dump())
        ),
        "pre_v1": _insert_score(connection, inline=json.dumps(_PRE_V1_SCORER)),
        "unreadable": _insert_score(connection, inline="not-json"),
        "empty": _insert_score(connection, inline="{}"),
    }


def _seed_scores_at_previous_revision(engine: Engine) -> tuple[dict[str, str], dict[str, str]]:
    with engine.begin() as connection:
        score_ids = _seed(connection)
        inline_values: dict[str, str] = {
            _row_key(score_id): inline
            for score_id, inline in connection.execute(
                text('SELECT id, scorer_class_identifier FROM "ScoreEntries"')
            ).fetchall()
        }
    return score_ids, inline_values


@pytest.fixture
def seeded_database() -> Iterator[tuple[Engine, str, dict[str, str], dict[str, str]]]:
    """A SQLite database at the previous head with seeded scores and their inline values."""
    with _sqlite_database("inline-identifiers.db") as (engine, db_path):
        score_ids, inline_values = _seed_scores_at_previous_revision(engine)
        yield engine, db_path, score_ids, inline_values


@pytest.fixture(params=_DIALECTS)
def seeded_scores(request: pytest.FixtureRequest) -> Iterator[tuple[Engine, dict[str, str], dict[str, str]]]:
    """The seeded scores of ``seeded_database`` on each dialect, for tests that read rows with raw SQL."""
    with _database(request.param, "inline-identifiers.db") as engine:
        score_ids, inline_values = _seed_scores_at_previous_revision(engine)
        yield engine, score_ids, inline_values


def test_upgrade_links_every_inline_identifier_and_drops_the_column(seeded_scores, capsys):
    engine, score_ids, _ = seeded_scores

    run_schema_migrations(engine=engine)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ScoreEntries")}
        links = {
            _row_key(score_id): link
            for score_id, link in connection.execute(text('SELECT id, scorer_identifier_hash FROM "ScoreEntries"'))
        }
        sentinel = connection.execute(
            text('SELECT identifier_json FROM "ScorerIdentifiers" WHERE hash = :hash'),
            {"hash": links[score_ids["unreadable"]]},
        ).scalar_one()
    assert "scorer_class_identifier" not in columns
    assert links[score_ids["current"]] == links[score_ids["older_rules"]] == _SCORER.hash
    assert links[score_ids["never_linked"]] == _UNLINKED_SCORER.hash
    assert links[score_ids["pre_v1"]] is not None
    assert links[score_ids["empty"]] is None
    assert json.loads(sentinel) == {"__pyrit_legacy_unsupported_identifier__": "not-json"}
    assert (
        "ScoreEntries.scorer_class_identifier: linked 1 row(s) by their recorded hash and 1 legacy row(s) "
        "without one, and kept 1 unreadable value(s) in sentinel rows; 1 row(s) record no identifier."
    ) in capsys.readouterr().out


async def test_upgraded_scores_read_the_identifiers_they_stored_inline(seeded_database):
    engine, db_path, score_ids, inline_values = seeded_database
    run_schema_migrations(engine=engine, silent=True)

    readable_ids = [score_id for name, score_id in score_ids.items() if name != "unreadable"]
    async with _memory(db_path) as memory:
        scores = {str(score.id): score for score in await memory.get_scores_async(score_ids=readable_ids)}

    for name in ("current", "older_rules", "never_linked", "pre_v1"):
        score_id = score_ids[name]
        expected = _load_identifier(
            json.loads(inline_values[score_id]), pyrit_version="1.0.0", eval_identifier_cls=ScorerEvaluationIdentifier
        )
        assert scores[score_id].scorer_class_identifier == expected
        assert scores[score_id].scorer_class_identifier.model_dump() == expected.model_dump()
    assert scores[score_ids["pre_v1"]].scorer_class_identifier.params == {"substring": "legacy"}
    assert scores[score_ids["empty"]].scorer_class_identifier is None


async def test_upgraded_score_with_an_unreadable_identifier_reads_without_a_scorer(seeded_database):
    engine, db_path, score_ids, _ = seeded_database
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        (score,) = await memory.get_scores_async(score_ids=[score_ids["unreadable"]])

    assert score.scorer_class_identifier is None


async def test_upgrade_of_rows_linked_by_a_plain_hash_keeps_the_identifier_listings_readable():
    # The previous release stored typed rows but linked each score and conversation by its plain hash, which
    # differs when the typed projection makes the prompt target's temperature 0 a float. The upgrade relinks
    # them under that recorded hash, so the listings meet a row keyed by a hash its typed JSON does not produce.
    target = ComponentIdentifier(
        class_name="OpenAIChatTarget", class_module="pyrit.prompt_target", params={"temperature": 0}
    )
    scorer = ComponentIdentifier(
        class_name="SelfAskTrueFalseScorer",
        class_module="pyrit.score",
        params={"scorer_type": "true_false"},
        children={"prompt_target": target},
    ).with_eval_hash(_CURRENT_EVAL_HASH)
    typed_target = TargetIdentifier.from_component_identifier(target)
    typed_scorer = ScorerIdentifier.from_component_identifier(scorer)
    assert (typed_target.hash, typed_scorer.hash) != (target.hash, scorer.hash)
    with _sqlite_database("plain-links.db") as (engine, db_path):
        with engine.begin() as connection:
            connection.execute(
                text(
                    'INSERT INTO "TargetIdentifiers" (hash, class_name, class_module, identifier_json, '
                    "pyrit_version) VALUES (:hash, 'OpenAIChatTarget', 'pyrit.prompt_target', :json, '1.0.0')"
                ),
                {"hash": typed_target.hash, "json": typed_target.model_dump_json()},
            )
            connection.execute(
                text(
                    'INSERT INTO "ScorerIdentifiers" (hash, class_name, class_module, identifier_json, '
                    "pyrit_version, prompt_target_hash) "
                    "VALUES (:hash, 'SelfAskTrueFalseScorer', 'pyrit.score', :json, '1.0.0', :target)"
                ),
                {"hash": typed_scorer.hash, "json": typed_scorer.model_dump_json(), "target": typed_target.hash},
            )
            score_id = _insert_score(connection, inline=scorer.model_dump_json(), identifier_hash=scorer.hash)
            connection.execute(
                text(
                    'INSERT INTO "Conversations" (conversation_id, target_identifier, target_identifier_hash, '
                    "pyrit_version) VALUES ('plain-link', :inline, :hash, '1.0.0')"
                ),
                {"inline": target.model_dump_json(), "hash": target.hash},
            )
        run_schema_migrations(engine=engine, silent=True)

        async with _memory(db_path) as memory:
            (score,) = await memory.get_scores_async(score_ids=[score_id])
            conversation = await memory.get_conversation_metadata_async(conversation_id="plain-link")
            scorers = await memory.get_scorer_identifiers_async()
            targets = await memory.get_target_identifiers_async()

    assert score.scorer_class_identifier == scorer
    assert conversation.target_identifier == target
    assert [identifier.hash for identifier in scorers] == [typed_scorer.hash]
    assert [identifier.hash for identifier in targets] == [typed_target.hash]


@pytest.mark.parametrize("eval_hash", [_CURRENT_EVAL_HASH, _OLDER_EVAL_HASH])
async def test_upgraded_eval_hash_filters_return_the_rows_inline_filters_returned(seeded_database, eval_hash):
    engine, db_path, _, _ = seeded_database
    with engine.connect() as connection:
        inline_matches = set(
            connection.execute(
                text(
                    'SELECT id FROM "ScoreEntries" WHERE json_valid(scorer_class_identifier) '
                    "AND json_extract(scorer_class_identifier, '$.eval_hash') = :eval_hash"
                ),
                {"eval_hash": eval_hash},
            ).scalars()
        )
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        scores = await memory.get_scores_async(
            identifier_filters=[
                IdentifierFilter(identifier_type=IdentifierType.SCORER, property_path="$.eval_hash", value=eval_hash)
            ],
        )

    assert {str(score.id) for score in scores} == inline_matches
    assert len(inline_matches) == (2 if eval_hash == _CURRENT_EVAL_HASH else 1)


@pytest.mark.parametrize("linked", [False, True], ids=["never-linked", "linked"])
async def test_upgrade_keeps_the_eval_hash_of_a_scorer_that_holds_nan(seeded_database, linked):
    # SQLite's json_valid and SQL Server's ISJSON reject the NaN that json.dumps writes for a non-finite param.
    engine, db_path, _, _ = seeded_database
    scorer = ComponentIdentifier(
        class_name="FloatScaleThresholdScorer", class_module="pyrit.score", params={"threshold": float("nan")}
    ).with_eval_hash(_OLDER_EVAL_HASH)
    with engine.begin() as connection:
        score_id = _insert_score(
            connection, inline=json.dumps(scorer.model_dump()), identifier_hash=scorer.hash if linked else None
        )
        assert (
            connection.execute(
                text('SELECT json_valid(scorer_class_identifier) FROM "ScoreEntries" WHERE id = :id'), {"id": score_id}
            ).scalar_one()
            == 0
        )

    run_schema_migrations(engine=engine, silent=True)

    with engine.connect() as connection:
        stored_eval_hash = connection.execute(
            text('SELECT scorer_eval_hash FROM "ScoreEntries" WHERE id = :id'), {"id": score_id}
        ).scalar_one()
    assert stored_eval_hash == _OLDER_EVAL_HASH
    async with _memory(db_path) as memory:
        scores = await memory.get_scores_async(
            identifier_filters=[
                IdentifierFilter(
                    identifier_type=IdentifierType.SCORER, property_path="$.eval_hash", value=_OLDER_EVAL_HASH
                )
            ],
        )
    assert score_id in {str(score.id) for score in scores}


async def test_upgrade_relinks_a_score_whose_link_names_a_missing_row(seeded_database):
    engine, db_path, _, _ = seeded_database
    scorer = ComponentIdentifier(
        class_name="SubStringScorer", class_module="pyrit.score", params={"substring": "dangling"}
    )
    with engine.begin() as connection:
        score_id = _insert_score(connection, inline=scorer.model_dump_json(), identifier_hash=scorer.hash)

    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        (score,) = await memory.get_scores_async(score_ids=[score_id])
    assert score.scorer_class_identifier.hash == scorer.hash
    assert score.scorer_class_identifier.params == {"substring": "dangling"}


def test_upgrade_keeps_the_column_when_a_row_cannot_be_linked(seeded_scores):
    engine, _, _ = seeded_scores
    v1_identifiers = importlib.import_module(_V1_IDENTIFIERS)

    with (
        patch.object(v1_identifiers, "_update_identifier_row_links", return_value=(0, 0)),
        pytest.raises(RuntimeError, match=r"3 ScoreEntries\.scorer_class_identifier value\(s\) could not be linked"),
    ):
        run_schema_migrations(engine=engine, silent=True)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ScoreEntries")}
    assert "scorer_class_identifier" in columns


@pytest.mark.parametrize("eval_hash", ["d" * 65, 7], ids=["too-long", "not-a-string"])
def test_upgrade_keeps_the_column_when_a_stamp_does_not_fit_its_column(seeded_scores, eval_hash):
    engine, _, _ = seeded_scores
    inline = json.dumps({**_UNLINKED_SCORER.model_dump(), "eval_hash": eval_hash})
    with engine.begin() as connection:
        score_id = _insert_score(connection, inline=inline)

    with pytest.raises(
        RuntimeError,
        match=r"1 ScoreEntries\.scorer_class_identifier value\(s\) record a stamp \(eval_hash\) that "
        r"ScoreEntries\.scorer_eval_hash cannot hold",
    ) as error:
        run_schema_migrations(engine=engine, silent=True)

    assert score_id in str(error.value).lower()
    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ScoreEntries")}
    assert "scorer_class_identifier" in columns


def test_downgrade_restores_each_score_inline_identifier_with_its_eval_hash(seeded_scores):
    engine, score_ids, inline_values = seeded_scores
    run_schema_migrations(engine=engine, silent=True)

    with engine.begin() as connection:
        command.downgrade(_config(connection), _PREVIOUS_REVISION)
        columns = {column["name"]: column for column in inspect(connection).get_columns("ScoreEntries")}
        restored = {
            _row_key(score_id): inline
            for score_id, inline in connection.execute(text('SELECT id, scorer_class_identifier FROM "ScoreEntries"'))
        }

    assert "scorer_eval_hash" not in columns
    assert columns["scorer_class_identifier"]["nullable"] is False
    for name in ("current", "older_rules", "never_linked", "pre_v1", "empty"):
        assert json.loads(restored[score_ids[name]]) == json.loads(inline_values[score_ids[name]])
    assert json.loads(restored[score_ids["unreadable"]]) == {"__pyrit_legacy_unsupported_identifier__": "not-json"}


def test_downgrade_restores_each_score_sharing_a_scorer_that_holds_nan_with_its_own_stamps(seeded_scores):
    # SQLite's json_set writes NaN as null and SQL Server's JSON_MODIFY rejects it.
    engine, _, _ = seeded_scores
    inline_values: dict[str, str] = {}
    with engine.begin() as connection:
        for pyrit_version, eval_hash in (("1.0.0", _OLDER_EVAL_HASH), ("1.1.0", _CURRENT_EVAL_HASH)):
            scorer = ComponentIdentifier(
                class_name="FloatScaleThresholdScorer",
                class_module="pyrit.score",
                params={"threshold": float("nan")},
                pyrit_version=pyrit_version,
            ).with_eval_hash(eval_hash)
            inline = json.dumps(scorer.model_dump())
            inline_values[_insert_score(connection, inline=inline, pyrit_version=pyrit_version)] = inline
    run_schema_migrations(engine=engine, silent=True)

    with engine.begin() as connection:
        command.downgrade(_config(connection), _PREVIOUS_REVISION)
        restored = {
            _row_key(score_id): inline
            for score_id, inline in connection.execute(text('SELECT id, scorer_class_identifier FROM "ScoreEntries"'))
        }

    def canonical(value: str) -> str:
        # NaN never equals itself, so compare the JSON text.
        return json.dumps(json.loads(value), sort_keys=True)

    for score_id, inline in inline_values.items():
        assert canonical(restored[score_id]) == canonical(inline)


def test_downgrade_refuses_a_link_to_a_missing_identifier_row(seeded_database):
    engine, _, score_ids, _ = seeded_database
    run_schema_migrations(engine=engine, silent=True)
    with engine.begin() as connection:
        # SQLite does not enforce the foreign key, so the row two scores link can go missing.
        connection.execute(text('DELETE FROM "ScorerIdentifiers" WHERE hash = :hash'), {"hash": _SCORER.hash})

    with (
        pytest.raises(
            RuntimeError, match=r"2 ScoreEntries\.scorer_identifier_hash link\(s\) name a missing ScorerIdentifiers row"
        ) as error,
        engine.begin() as connection,
    ):
        command.downgrade(_config(connection), _PREVIOUS_REVISION)

    assert score_ids["current"] in str(error.value)
    assert score_ids["older_rules"] in str(error.value)


_TRACE_SCOPE = TraceScorable(trace_ids=("1" * 32,))


def _judge(pyrit_version: str) -> ComponentIdentifier:
    """A judging scorer as an observation source, written by ``pyrit_version`` with the current eval hash."""
    target = ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="pyrit.prompt_target",
        params={"model_name": "gpt-4o"},
        pyrit_version=pyrit_version,
    )
    return ComponentIdentifier(
        class_name="DecisionScorer",
        class_module="pyrit.score",
        params={"scorer_type": "float_scale"},
        children={"prompt_target": target},
        pyrit_version=pyrit_version,
    ).with_eval_hash(_CURRENT_EVAL_HASH)


_JUDGE = _judge("1.0.0")
_MESSAGE_PROGRAM_CONVERTER = ComponentIdentifier(
    class_name="FencedCodeConverter",
    class_module="pyrit.converter",
    params={"languages": ["py"]},
    pyrit_version="1.2.0",
)
_PROGRAM_SOURCE = ComponentIdentifier(
    class_name="ProgramExecutionSource",
    class_module="pyrit.score.observation.program_execution_source",
    params={"acquisition_version": 3},
    children={
        "client": ComponentIdentifier(
            class_name="DockerExecutionClient", class_module="pyrit._code_execution", pyrit_version="1.2.0"
        ),
        "message_program_converter": _MESSAGE_PROGRAM_CONVERTER,
    },
    pyrit_version="1.2.0",
)
_HASHLESS_SOURCE = {"class_name": "ConversationSource", "class_module": "pyrit.score", "snapshot_version": 1}


def _insert_observation(connection: Connection, *, observation_id: int, inline: str, pyrit_version: str) -> str:
    observation = Observation(
        source_identifier=_PROGRAM_SOURCE,
        acquisition=Acquisition.UNAVAILABLE,
        scorable=_TRACE_SCOPE,
        payload=ToolEventsObservationPayload(scope=_TRACE_SCOPE, coverage=TraceCoverage(reasons=("no spans",))),
    ).model_dump(mode="json")
    # Fixed ids order the rows, so the first observation of a shared source writes its identifier row.
    row_id = str(uuid.UUID(int=observation_id))
    connection.execute(
        text(
            'INSERT INTO "ObservationEntries" (id, source_identifier, acquisition, observed_at, scorable, payload, '
            "metadata, pyrit_version) "
            "VALUES (:id, :inline, 'unavailable', '2026-12-01', :scorable, :payload, '{}', :pyrit_version)"
        ),
        {
            "id": row_id,
            "inline": inline,
            "scorable": json.dumps(observation["scorable"]),
            "payload": json.dumps(observation["payload"]),
            "pyrit_version": pyrit_version,
        },
    )
    return row_id


def _seed_observations(connection: Connection) -> dict[str, str]:
    """Seed observations of one judging scorer from two versions, a program source, and unlinkable values."""
    rows = {
        "judgment": (_JUDGE.model_dump_json(), "1.0.0"),
        "newer_judgment": (_judge("1.1.0").model_dump_json(), "1.1.0"),
        "program": (_PROGRAM_SOURCE.model_dump_json(), "1.2.0"),
        "hashless": (json.dumps(_HASHLESS_SOURCE), "1.2.0"),
        "unreadable": ("not-json", "1.2.0"),
        "empty": ("{}", "1.2.0"),
    }
    return {
        name: _insert_observation(connection, observation_id=position, inline=inline, pyrit_version=version)
        for position, (name, (inline, version)) in enumerate(rows.items(), start=1)
    }


def _triggers(connection: Connection) -> set[tuple[str, str]]:
    return set(connection.execute(text("SELECT name, sql FROM sqlite_master WHERE type = 'trigger'")).fetchall())


def _seed_observations_at_previous_revision(engine: Engine) -> tuple[dict[str, str], dict[str, tuple[str, str]]]:
    with engine.begin() as connection:
        observation_ids = _seed_observations(connection)
        inline_values: dict[str, tuple[str, str]] = {
            _row_key(row_id): (inline, version)
            for row_id, inline, version in connection.execute(
                text('SELECT id, source_identifier, pyrit_version FROM "ObservationEntries"')
            ).fetchall()
        }
    return observation_ids, inline_values


@pytest.fixture
def seeded_observations() -> Iterator[tuple[Engine, str, dict[str, str], dict[str, tuple[str, str]]]]:
    """A SQLite database at the previous head with seeded observations, their inline values, and versions."""
    with _sqlite_database("inline-observation-sources.db") as (engine, db_path):
        observation_ids, inline_values = _seed_observations_at_previous_revision(engine)
        yield engine, db_path, observation_ids, inline_values


@pytest.fixture(params=_DIALECTS)
def seeded_dialect_observations(
    request: pytest.FixtureRequest,
) -> Iterator[tuple[Engine, dict[str, str], dict[str, tuple[str, str]]]]:
    """The seeded observations of ``seeded_observations`` on each dialect, for tests that read rows with raw SQL."""
    with _database(request.param, "inline-observation-sources.db") as engine:
        observation_ids, inline_values = _seed_observations_at_previous_revision(engine)
        yield engine, observation_ids, inline_values


def test_upgrade_links_every_observation_source_and_drops_the_column(seeded_dialect_observations, capsys):
    engine, observation_ids, _ = seeded_dialect_observations

    run_schema_migrations(engine=engine)

    with engine.connect() as connection:
        columns = {column["name"]: column for column in inspect(connection).get_columns("ObservationEntries")}
        links = {
            _row_key(row_id): link
            for row_id, link in connection.execute(text('SELECT id, source_identifier_hash FROM "ObservationEntries"'))
        }
        source_columns = {column["name"] for column in inspect(connection).get_columns("ObservationSourceIdentifiers")}
        stored = {
            identifier_hash: json.loads(identifier_json)
            for identifier_hash, identifier_json in connection.execute(
                text('SELECT hash, identifier_json FROM "ObservationSourceIdentifiers"')
            ).fetchall()
        }
        converter_rows = connection.execute(
            text('SELECT COUNT(*) FROM "ConverterIdentifiers" WHERE hash = :hash'),
            {"hash": _MESSAGE_PROGRAM_CONVERTER.hash},
        ).scalar_one()
    assert "source_identifier" not in columns
    assert columns["source_identifier_hash"]["nullable"] is False
    assert source_columns == {"hash", "class_name", "class_module", "identifier_json", "pyrit_version"}
    assert links[observation_ids["judgment"]] == links[observation_ids["newer_judgment"]] == _JUDGE.hash
    assert stored[_JUDGE.hash] == json.loads(_JUDGE.model_dump_json())
    assert links[observation_ids["program"]] == _PROGRAM_SOURCE.hash
    assert stored[_PROGRAM_SOURCE.hash] == json.loads(_PROGRAM_SOURCE.model_dump_json())
    assert converter_rows == 0
    assert stored[links[observation_ids["hashless"]]] == _HASHLESS_SOURCE
    assert stored[links[observation_ids["unreadable"]]] == {"__pyrit_legacy_unsupported_identifier__": "not-json"}
    assert stored[links[observation_ids["empty"]]] == {}
    assert (
        "ObservationEntries.source_identifier: linked 3 row(s) by their recorded hash and 2 legacy row(s) "
        "without one, and kept 1 unreadable value(s) in sentinel rows; 0 row(s) record no identifier."
    ) in capsys.readouterr().out


async def test_upgraded_observations_read_the_source_identifiers_they_stored_inline(seeded_observations):
    engine, db_path, observation_ids, inline_values = seeded_observations
    run_schema_migrations(engine=engine, silent=True)
    names = ("judgment", "newer_judgment", "program", "hashless")

    async with _memory(db_path) as memory:
        stored = await memory.get_observations_async(observation_ids=[observation_ids[name] for name in names])

    for name, observation in zip(names, stored, strict=True):
        inline, version = inline_values[observation_ids[name]]
        expected = _load_identifier(json.loads(inline), pyrit_version=version)
        assert observation.source_identifier == expected
        assert observation.source_identifier.pyrit_version == version
        assert observation.source_identifier.eval_hash == expected.eval_hash
        if name != "newer_judgment":
            assert observation.source_identifier.model_dump() == expected.model_dump()


@pytest.mark.parametrize(
    ("name", "reason"),
    [("unreadable", "holds an unreadable legacy identifier"), ("empty", "has no identifier JSON")],
)
async def test_upgraded_observations_without_a_readable_source_fail_loudly(seeded_observations, name, reason):
    engine, db_path, observation_ids, _ = seeded_observations
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        with pytest.raises(MemoryDataException, match=f"but that ObservationSourceIdentifiers row {reason}"):
            await memory.get_observations_async(observation_ids=[observation_ids[name]])


def test_upgrade_keeps_the_observation_column_when_a_row_cannot_be_linked(seeded_dialect_observations):
    engine, _, _ = seeded_dialect_observations
    v1_identifiers = importlib.import_module(_V1_IDENTIFIERS)

    with (
        patch.object(v1_identifiers, "_update_identifier_row_links", return_value=(0, 0)),
        pytest.raises(RuntimeError, match=r"6 ObservationEntries\.source_identifier value\(s\) could not be linked"),
    ):
        run_schema_migrations(engine=engine, silent=True)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ObservationEntries")}
    assert "source_identifier" in columns


def test_downgrade_restores_each_observation_inline_source_identifier(seeded_dialect_observations):
    engine, observation_ids, inline_values = seeded_dialect_observations
    run_schema_migrations(engine=engine, silent=True)

    with engine.begin() as connection:
        command.downgrade(_config(connection), _PREVIOUS_REVISION)
        columns = {column["name"]: column for column in inspect(connection).get_columns("ObservationEntries")}
        tables = set(inspect(connection).get_table_names())
        restored = {
            _row_key(row_id): inline
            for row_id, inline in connection.execute(text('SELECT id, source_identifier FROM "ObservationEntries"'))
        }

    assert "ObservationSourceIdentifiers" not in tables
    assert "source_identifier_hash" not in columns
    assert columns["source_identifier"]["nullable"] is False
    # Observations of one source share its first writer's row; each gets back its own version on every node.
    for name in ("judgment", "newer_judgment", "program", "hashless", "empty"):
        observation_id = observation_ids[name]
        assert json.loads(restored[observation_id]) == json.loads(inline_values[observation_id][0])
    assert json.loads(restored[observation_ids["unreadable"]]) == {
        "__pyrit_legacy_unsupported_identifier__": "not-json"
    }


def _chat_target(model_name: str = "gpt-4o", *, pyrit_version: str = "1.0.0") -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="pyrit.prompt_target",
        params={"endpoint": "https://example.invalid/openai/v1", "model_name": model_name},
        pyrit_version=pyrit_version,
    )


_CHAT_TARGET = _chat_target()
_MULTI_TARGET = ComponentIdentifier(
    class_name="RoundRobinTarget",
    class_module="pyrit.prompt_target",
    children={"targets": [_chat_target("gpt-a"), _chat_target("gpt-b")]},
    pyrit_version="1.0.0",
)
_PRE_V1_TARGET = {
    "__type__": "OpenAIChatTarget",
    "__module__": "pyrit.prompt_target.openai.openai_chat_target",
    "endpoint": "https://legacy.invalid",
    "model_name": "gpt-35",
}
_PROBE_TARGET = _chat_target("phi-4")


def _seed_conversations(connection: Connection) -> dict[str, str]:
    """
    Seed linked conversations of one target from two versions, never-linked, pre-v1.0, and unlinkable rows.

    SQL Server always limited conversation ids to 36 characters, so only SQLite gets the ``long_id`` row.
    """
    connection.execute(
        text(
            'INSERT INTO "TargetIdentifiers" (hash, class_name, class_module, identifier_json, pyrit_version) '
            "VALUES (:hash, 'OpenAIChatTarget', 'pyrit.prompt_target', :json, '1.0.0')"
        ),
        {"hash": _CHAT_TARGET.hash, "json": _CHAT_TARGET.model_dump_json()},
    )
    rows = {
        "current": (_CHAT_TARGET.model_dump_json(), _CHAT_TARGET.hash, "1.0.0"),
        "newer": (_chat_target(pyrit_version="1.1.0").model_dump_json(), _CHAT_TARGET.hash, "1.1.0"),
        # b2f4c6a8d1e3 backfilled conversations with no version; only the inline target records the writer's.
        "backfilled": (_chat_target("gpt-backfilled", pyrit_version="1.1.0").model_dump_json(), None, None),
        "never_linked": (_MULTI_TARGET.model_dump_json(), None, "1.0.0"),
        "pre_v1": (json.dumps(_PRE_V1_TARGET), None, None),
        "unreadable": ("not-json", None, "1.0.0"),
        "empty": ("{}", None, "1.0.0"),
        "null": (None, None, "1.0.0"),
        # SQLite never limited conversation ids to 36 characters.
        "long_id": (_PROBE_TARGET.model_dump_json(), None, "1.0.0"),
    }
    if connection.dialect.name != "sqlite":
        del rows["long_id"]
    conversation_ids = {name: f"conversation-{position}-{name}" for position, name in enumerate(rows, start=1)}
    if "long_id" in rows:
        conversation_ids["long_id"] = f"capability-probe-{uuid.UUID(int=8)}"
    for name, (inline, identifier_hash, pyrit_version) in rows.items():
        connection.execute(
            text(
                'INSERT INTO "Conversations" '
                "(conversation_id, target_identifier, target_identifier_hash, pyrit_version) "
                "VALUES (:id, :inline, :hash, :pyrit_version)"
            ),
            {"id": conversation_ids[name], "inline": inline, "hash": identifier_hash, "pyrit_version": pyrit_version},
        )
    return conversation_ids


def _seed_conversations_at_previous_revision(
    engine: Engine,
) -> tuple[dict[str, str], dict[str, tuple[str | None, str | None]]]:
    with engine.begin() as connection:
        conversation_ids = _seed_conversations(connection)
        inline_values: dict[str, tuple[str | None, str | None]] = {
            conversation_id: (inline, version)
            for conversation_id, inline, version in connection.execute(
                text('SELECT conversation_id, target_identifier, pyrit_version FROM "Conversations"')
            ).fetchall()
        }
    return conversation_ids, inline_values


@pytest.fixture
def seeded_conversations() -> Iterator[tuple[Engine, str, dict[str, str], dict[str, tuple[str | None, str | None]]]]:
    """A SQLite database at the previous head with seeded conversations, their inline targets, and versions."""
    with _sqlite_database("inline-conversation-targets.db") as (engine, db_path):
        conversation_ids, inline_values = _seed_conversations_at_previous_revision(engine)
        yield engine, db_path, conversation_ids, inline_values


@pytest.fixture(params=_DIALECTS)
def seeded_dialect_conversations(
    request: pytest.FixtureRequest,
) -> Iterator[tuple[Engine, dict[str, str], dict[str, tuple[str | None, str | None]]]]:
    """The seeded conversations of ``seeded_conversations`` on each dialect, for tests that read rows with raw SQL."""
    with _database(request.param, "inline-conversation-targets.db") as engine:
        conversation_ids, inline_values = _seed_conversations_at_previous_revision(engine)
        yield engine, conversation_ids, inline_values


def test_upgrade_links_every_conversation_target_and_drops_the_column(seeded_dialect_conversations, capsys):
    engine, conversation_ids, _ = seeded_dialect_conversations
    has_long_id = "long_id" in conversation_ids

    run_schema_migrations(engine=engine)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("Conversations")}
        links = dict(
            connection.execute(text('SELECT conversation_id, target_identifier_hash FROM "Conversations"')).fetchall()
        )
        stored = {
            identifier_hash: (json.loads(identifier_json), class_name)
            for identifier_hash, identifier_json, class_name in connection.execute(
                text('SELECT hash, identifier_json, class_name FROM "TargetIdentifiers"')
            )
        }
        edges = connection.execute(
            text('SELECT position, child_hash FROM "TargetIdentifierChildren" WHERE parent_hash = :hash'),
            {"hash": _MULTI_TARGET.hash},
        ).fetchall()
    assert "target_identifier" not in columns
    assert links[conversation_ids["current"]] == links[conversation_ids["newer"]] == _CHAT_TARGET.hash
    assert links[conversation_ids["backfilled"]] == _chat_target("gpt-backfilled").hash
    assert links[conversation_ids["never_linked"]] == _MULTI_TARGET.hash
    assert sorted(edges) == [(0, _chat_target("gpt-a").hash), (1, _chat_target("gpt-b").hash)]
    if has_long_id:
        assert links[conversation_ids["long_id"]] == _PROBE_TARGET.hash
    assert stored[links[conversation_ids["pre_v1"]]] == (_PRE_V1_TARGET, "OpenAIChatTarget")
    assert stored[links[conversation_ids["unreadable"]]][0] == {"__pyrit_legacy_unsupported_identifier__": "not-json"}
    assert links[conversation_ids["empty"]] is None
    assert links[conversation_ids["null"]] is None
    assert (
        f"Conversations.target_identifier: linked {3 if has_long_id else 2} row(s) by their recorded hash and 1 "
        "legacy row(s) without one, and kept 1 unreadable value(s) in sentinel rows; 1 row(s) record no identifier."
    ) in capsys.readouterr().out


def test_upgrade_keeps_the_writer_version_of_each_conversation(seeded_dialect_conversations):
    engine, conversation_ids, _ = seeded_dialect_conversations

    run_schema_migrations(engine=engine, silent=True)

    with engine.connect() as connection:
        versions = dict(
            connection.execute(text('SELECT conversation_id, pyrit_version FROM "Conversations"')).fetchall()
        )
    # The backfilled row takes its inline target's version; a row that records its own keeps it.
    assert versions[conversation_ids["backfilled"]] == "1.1.0"
    assert versions[conversation_ids["current"]] == "1.0.0"
    assert versions[conversation_ids["newer"]] == "1.1.0"
    # A pre-v1.0 target records no version, so its conversation stays unversioned.
    assert versions[conversation_ids["pre_v1"]] is None


async def test_upgraded_conversations_read_the_targets_they_stored_inline(seeded_conversations):
    engine, db_path, conversation_ids, inline_values = seeded_conversations
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        stored = {
            name: await memory.get_conversation_metadata_async(conversation_id=conversation_id)
            for name, conversation_id in conversation_ids.items()
            if name != "unreadable"
        }

    for name in ("current", "newer", "backfilled", "never_linked", "pre_v1", "long_id"):
        inline, version = inline_values[conversation_ids[name]]
        # A backfilled conversation reports the version its inline target recorded.
        version = version or json.loads(inline).get("pyrit_version")
        expected = _load_identifier(json.loads(inline), pyrit_version=version or LEGACY_PYRIT_VERSION)
        assert stored[name].target_identifier == expected
        assert stored[name].target_identifier.model_dump() == expected.model_dump()
    assert stored["backfilled"].target_identifier.pyrit_version == "1.1.0"
    assert stored["pre_v1"].target_identifier.params == {"endpoint": "https://legacy.invalid", "model_name": "gpt-35"}
    for name in ("empty", "null"):
        assert stored[name].target_identifier is None


async def test_duplicating_an_upgraded_legacy_conversation_links_the_typed_target_it_stores(seeded_conversations):
    engine, db_path, conversation_ids, _ = seeded_conversations
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        source_id = conversation_ids["pre_v1"]
        await memory.add_message_pieces_to_memory_async(
            message_pieces=[MessagePiece(role="user", original_value="hello", conversation_id=source_id)]
        )
        source = await memory.get_conversation_metadata_async(conversation_id=source_id)
        copy_id = await memory.duplicate_conversation_async(conversation_id=source_id)
        copy = await memory.get_conversation_metadata_async(conversation_id=copy_id)

    expected = TargetIdentifier.from_component_identifier(source.target_identifier)
    with engine.connect() as connection:
        link = connection.execute(
            text('SELECT target_identifier_hash FROM "Conversations" WHERE conversation_id = :id'), {"id": copy_id}
        ).scalar_one()
    assert link == expected.hash
    assert copy.target_identifier == expected
    assert copy.target_identifier.params == {"endpoint": "https://legacy.invalid", "model_name": "gpt-35"}


async def test_upgraded_conversation_with_an_unreadable_target_reads_without_a_target(seeded_conversations):
    engine, db_path, conversation_ids, _ = seeded_conversations
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        conversation = await memory.get_conversation_metadata_async(conversation_id=conversation_ids["unreadable"])

    assert conversation is not None
    assert conversation.target_identifier is None


async def test_upgrade_relinks_a_conversation_whose_link_names_a_missing_row(seeded_conversations):
    engine, db_path, _, _ = seeded_conversations
    target = _chat_target("gpt-dangling")
    with engine.begin() as connection:
        connection.execute(
            text(
                'INSERT INTO "Conversations" '
                "(conversation_id, target_identifier, target_identifier_hash, pyrit_version) "
                "VALUES ('conversation-dangling', :inline, :hash, '1.0.0')"
            ),
            {"inline": target.model_dump_json(), "hash": target.hash},
        )

    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        conversation = await memory.get_conversation_metadata_async(conversation_id="conversation-dangling")
    assert conversation.target_identifier.hash == target.hash
    assert conversation.target_identifier.params["model_name"] == "gpt-dangling"


@pytest.mark.parametrize(
    ("property_path", "value", "inline_match_count"),
    [
        ("$.eval_hash", ObjectiveTargetEvaluationIdentifier(_CHAT_TARGET).eval_hash, 0),
        ("$.pyrit_version", "1.1.0", 2),
        ("$.model_name", "gpt-4o", 2),
        ("$.class_name", "RoundRobinTarget", 1),
    ],
)
async def test_upgraded_target_filters_return_the_conversations_inline_filters_returned(
    seeded_conversations, property_path, value, inline_match_count
):
    engine, db_path, conversation_ids, _ = seeded_conversations
    with engine.connect() as connection:
        inline_matches = set(
            connection.execute(
                text(
                    'SELECT conversation_id FROM "Conversations" WHERE json_valid(target_identifier) '
                    "AND json_extract(target_identifier, :path) = :value"
                ),
                {"path": property_path, "value": value},
            ).scalars()
        )
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        await memory.add_message_pieces_to_memory_async(
            message_pieces=[
                MessagePiece(role="user", original_value="hello", conversation_id=conversation_id)
                for conversation_id in conversation_ids.values()
            ]
        )
        pieces = await memory.get_message_pieces_async(
            identifier_filters=[
                IdentifierFilter(identifier_type=IdentifierType.TARGET, property_path=property_path, value=value)
            ]
        )

    assert {piece.conversation_id for piece in pieces} == inline_matches
    assert len(inline_matches) == inline_match_count


def test_upgrade_keeps_the_conversation_column_when_a_row_cannot_be_linked(seeded_dialect_conversations):
    engine, conversation_ids, _ = seeded_dialect_conversations
    v1_identifiers = importlib.import_module(_V1_IDENTIFIERS)
    unlinked = 5 if "long_id" in conversation_ids else 4

    with (
        patch.object(v1_identifiers, "_update_conversation_target_links", return_value=(0, 0)),
        pytest.raises(
            RuntimeError, match=rf"{unlinked} Conversations\.target_identifier value\(s\) could not be linked"
        ),
    ):
        run_schema_migrations(engine=engine, silent=True)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("Conversations")}
    assert "target_identifier" in columns


def test_downgrade_restores_each_conversation_inline_target(seeded_dialect_conversations):
    engine, conversation_ids, inline_values = seeded_dialect_conversations
    run_schema_migrations(engine=engine, silent=True)

    with engine.begin() as connection:
        command.downgrade(_config(connection), _PREVIOUS_REVISION)
        columns = {column["name"]: column for column in inspect(connection).get_columns("Conversations")}
        restored = dict(
            connection.execute(text('SELECT conversation_id, target_identifier FROM "Conversations"')).fetchall()
        )

    assert columns["target_identifier"]["nullable"] is True
    # Conversations of one target share its first writer's row; each gets back its own version.
    for name in ("current", "newer", "backfilled", "never_linked", "pre_v1", "long_id"):
        if name not in conversation_ids:
            continue
        conversation_id = conversation_ids[name]
        assert json.loads(restored[conversation_id]) == json.loads(inline_values[conversation_id][0])
    assert json.loads(restored[conversation_ids["unreadable"]]) == {
        "__pyrit_legacy_unsupported_identifier__": "not-json"
    }
    assert restored[conversation_ids["empty"]] is None
    assert restored[conversation_ids["null"]] is None


def _converter(class_name: str, *, pyrit_version: str = "1.0.0", **options) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name=class_name, class_module="pyrit.prompt_converter", pyrit_version=pyrit_version, **options
    )


def _stored(identifier: ComponentIdentifier) -> dict:
    return json.loads(identifier.model_dump_json())


_BASE64 = _converter("Base64Converter", params={"encoding": "standard"})
_NEWER_BASE64 = _converter("Base64Converter", params={"encoding": "standard"}, pyrit_version="1.1.0")
_TRANSLATION = _converter(
    "TranslationConverter", params={"language": "french"}, children={"converter_target": _chat_target("gpt-4o-mini")}
)
_PRE_V1_CONVERTER = {"__type__": "ROT13Converter", "__module__": "pyrit.prompt_converter.rot13_converter"}
_NOT_A_LIST = json.dumps(_stored(_BASE64))


def _insert_piece(
    connection: Connection, *, piece_id: str, conversation_id: str, inline: str | None, pyrit_version: str | None
) -> None:
    connection.execute(
        text(
            'INSERT INTO "PromptMemoryEntries" (id, role, conversation_id, sequence, timestamp, prompt_metadata, '
            "converter_identifiers, original_value_data_type, original_value, converted_value_data_type, "
            "converted_value, original_prompt_id, pyrit_version) "
            "VALUES (:id, 'user', :conversation_id, 0, '2026-12-01', '{}', :inline, 'text', 'hello', 'text', "
            "'hello', :id, :pyrit_version)"
        ),
        {"id": piece_id, "conversation_id": conversation_id, "inline": inline, "pyrit_version": pyrit_version},
    )


def _seed_pieces(connection: Connection) -> dict[str, str]:
    """Seed pieces linked in order, linked out of order by the v1.0 backfill, never linked, and unreadable."""
    connection.execute(
        text(
            'INSERT INTO "ConverterIdentifiers" (hash, class_name, class_module, identifier_json, pyrit_version) '
            "VALUES (:hash, 'Base64Converter', 'pyrit.prompt_converter', :json, '1.0.0')"
        ),
        {"hash": _BASE64.hash, "json": _BASE64.model_dump_json()},
    )
    base64 = _stored(_BASE64)
    rows = {
        "linked": (json.dumps([base64]), [_BASE64.hash], "1.0.0"),
        "repeated": (json.dumps([base64, base64]), [_BASE64.hash, _BASE64.hash], "1.0.0"),
        "newer": (json.dumps([_stored(_NEWER_BASE64)]), [_BASE64.hash], "1.1.0"),
        # The v1.0 backfill skipped the converter without a hash and numbered the rest without it.
        "renumbered": (json.dumps([_PRE_V1_CONVERTER, base64]), [_BASE64.hash], "1.0.0"),
        "never_linked": (json.dumps([_stored(_TRANSLATION), base64]), [], "1.0.0"),
        # Entries that record no converter, which the previous release skipped when it read the list.
        "nothing": (json.dumps([None, {}, base64]), [], "1.0.0"),
        "pre_v1": (json.dumps([_PRE_V1_CONVERTER]), [], None),
        "unreadable_element": (json.dumps(["not-a-converter", base64]), [], "1.0.0"),
        "unreadable": ("not-json", [], "1.0.0"),
        "not_a_list": (_NOT_A_LIST, [], "1.0.0"),
        "stale_links": ("[]", [_BASE64.hash], "1.0.0"),
        "empty": ("[]", [], "1.0.0"),
        "null": (None, [], "1.0.0"),
    }
    # Fixed ids order the pieces, so the migration reads them in this order.
    piece_ids = {name: str(uuid.UUID(int=position)) for position, name in enumerate(rows, start=1)}
    for name, (inline, link_hashes, pyrit_version) in rows.items():
        _insert_piece(
            connection,
            piece_id=piece_ids[name],
            conversation_id=f"conversation-{name}",
            inline=inline,
            pyrit_version=pyrit_version,
        )
        for position, link_hash in enumerate(link_hashes):
            connection.execute(
                text(
                    'INSERT INTO "PromptConverterIdentifiers" '
                    "(prompt_memory_entry_id, position, converter_identifier_hash) VALUES (:id, :position, :hash)"
                ),
                {"id": piece_ids[name], "position": position, "hash": link_hash},
            )
    return piece_ids


def _seed_pieces_at_previous_revision(
    engine: Engine,
) -> tuple[dict[str, str], dict[str, tuple[str | None, str | None]]]:
    with engine.begin() as connection:
        piece_ids = _seed_pieces(connection)
        inline_values: dict[str, tuple[str | None, str | None]] = {
            _row_key(piece_id): (inline, version)
            for piece_id, inline, version in connection.execute(
                text('SELECT id, converter_identifiers, pyrit_version FROM "PromptMemoryEntries"')
            ).fetchall()
        }
    return piece_ids, inline_values


@pytest.fixture
def seeded_pieces() -> Iterator[tuple[Engine, str, dict[str, str], dict[str, tuple[str | None, str | None]]]]:
    """A SQLite database at the previous head with seeded pieces, their inline converter lists, and versions."""
    with _sqlite_database("inline-message-converters.db") as (engine, db_path):
        piece_ids, inline_values = _seed_pieces_at_previous_revision(engine)
        yield engine, db_path, piece_ids, inline_values


@pytest.fixture(params=_DIALECTS)
def seeded_dialect_pieces(
    request: pytest.FixtureRequest,
) -> Iterator[tuple[Engine, dict[str, str], dict[str, tuple[str | None, str | None]]]]:
    """The seeded pieces of ``seeded_pieces`` on each dialect, for tests that read rows with raw SQL."""
    with _database(request.param, "inline-message-converters.db") as engine:
        piece_ids, inline_values = _seed_pieces_at_previous_revision(engine)
        yield engine, piece_ids, inline_values


#: Pieces whose inline list holds a value no identifier model can read, which the upgrade keeps in sentinel rows.
_UNREADABLE_PIECES = ("unreadable_element", "unreadable", "not_a_list")


def _readable_piece_ids(piece_ids: dict[str, str]) -> list[str]:
    return [piece_id for name, piece_id in piece_ids.items() if name not in _UNREADABLE_PIECES]


def _piece_links(connection: Connection) -> dict[str, list[str]]:
    links: dict[str, list[str]] = {}
    for piece_id, identifier_hash in connection.execute(
        text(
            'SELECT prompt_memory_entry_id, converter_identifier_hash FROM "PromptConverterIdentifiers" '
            "ORDER BY prompt_memory_entry_id, position"
        )
    ):
        links.setdefault(_row_key(piece_id), []).append(identifier_hash)
    return links


def test_upgrade_links_every_converter_list_in_order_and_drops_the_column(seeded_dialect_pieces, capsys):
    engine, piece_ids, _ = seeded_dialect_pieces
    with engine.connect() as connection:
        indexes_before = sorted(inspect(connection).get_indexes("PromptMemoryEntries"), key=lambda index: index["name"])

    run_schema_migrations(engine=engine)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("PromptMemoryEntries")}
        indexes_after = sorted(inspect(connection).get_indexes("PromptMemoryEntries"), key=lambda index: index["name"])
        links = _piece_links(connection)
        stored = {
            identifier_hash: (json.loads(identifier_json), class_name, target_hash)
            for identifier_hash, identifier_json, class_name, target_hash in connection.execute(
                text('SELECT hash, identifier_json, class_name, converter_target_hash FROM "ConverterIdentifiers"')
            )
        }
    assert "converter_identifiers" not in columns
    assert indexes_after == indexes_before
    for name in ("linked", "newer"):
        assert links[piece_ids[name]] == [_BASE64.hash]
    assert links[piece_ids["repeated"]] == [_BASE64.hash, _BASE64.hash]
    legacy_hash, base64_hash = links[piece_ids["renumbered"]]
    assert (stored[legacy_hash][:2], base64_hash) == ((_PRE_V1_CONVERTER, "ROT13Converter"), _BASE64.hash)
    assert links[piece_ids["pre_v1"]] == [legacy_hash]
    assert links[piece_ids["never_linked"]] == [_TRANSLATION.hash, _BASE64.hash]
    assert links[piece_ids["nothing"]] == [_BASE64.hash]
    assert stored[_TRANSLATION.hash][2] == _chat_target("gpt-4o-mini").hash
    sentinel_hash, base64_hash = links[piece_ids["unreadable_element"]]
    assert (stored[sentinel_hash][0], base64_hash) == (
        {"__pyrit_legacy_unsupported_identifier__": "not-a-converter"},
        _BASE64.hash,
    )
    (unreadable_hash,) = links[piece_ids["unreadable"]]
    assert stored[unreadable_hash][0] == {"__pyrit_legacy_unsupported_identifier__": "not-json"}
    (not_a_list_hash,) = links[piece_ids["not_a_list"]]
    assert stored[not_a_list_hash][0] == {"__pyrit_legacy_unsupported_identifier__": _NOT_A_LIST}
    for name in ("stale_links", "empty", "null"):
        assert piece_ids[name] not in links
    assert (
        "PromptMemoryEntries.converter_identifiers: kept 3 piece(s) already linked in order, linked 6 never-linked "
        "piece(s), and relinked 2 whose links differed from their list; stored 2 converter(s) without a recorded "
        "hash as written and kept 3 unreadable value(s) in sentinel rows; skipped 2 null or empty value(s) that "
        "record no converter."
    ) in capsys.readouterr().out


async def test_upgraded_pieces_read_the_converters_they_stored_inline(seeded_pieces):
    engine, db_path, piece_ids, inline_values = seeded_pieces
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        pieces = await memory.get_message_pieces_async(prompt_ids=_readable_piece_ids(piece_ids))
    stored = {str(piece.id): piece.converter_identifiers for piece in pieces}

    for name in ("linked", "repeated", "newer", "renumbered", "never_linked", "nothing", "pre_v1"):
        inline, version = inline_values[piece_ids[name]]
        # The previous release read null and {} entries as no converter and left them out.
        expected = [
            _load_identifier(converter, pyrit_version=version or LEGACY_PYRIT_VERSION)
            for converter in json.loads(inline)
            if converter
        ]
        assert stored[piece_ids[name]] == expected
        assert [converter.model_dump() for converter in stored[piece_ids[name]]] == [
            converter.model_dump() for converter in expected
        ]
    assert stored[piece_ids["pre_v1"]][0].class_name == "ROT13Converter"
    for name in ("stale_links", "empty", "null"):
        assert stored[piece_ids[name]] == []


@pytest.mark.parametrize("name", _UNREADABLE_PIECES)
async def test_upgraded_piece_with_an_unreadable_converter_raises_on_read(seeded_pieces, name):
    engine, db_path, piece_ids, _ = seeded_pieces
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        with pytest.raises(
            MemoryDataException, match="that ConverterIdentifiers row holds an unreadable legacy identifier"
        ):
            await memory.get_message_pieces_async(prompt_ids=[piece_ids[name]])


@pytest.mark.parametrize(
    ("element_path", "value", "inline_match_count"),
    [
        ("$.class_name", "base64converter", 7),
        ("$.hash", _BASE64.hash, 7),
        ("$.pyrit_version", "1.1.0", 1),
        ("$.children.converter_target.model_name", "gpt-4o-mini", 1),
        ("$.eval_hash", _CURRENT_EVAL_HASH, 0),
    ],
)
async def test_upgraded_converter_filters_return_the_pieces_inline_filters_returned(
    seeded_pieces, element_path, value, inline_match_count
):
    engine, db_path, piece_ids, _ = seeded_pieces
    with engine.connect() as connection:
        # The inline filter raised on stored values that were not lists of objects; compare the pieces it could match.
        inline_matches = set(
            connection.execute(
                text(
                    'SELECT DISTINCT p.id FROM "PromptMemoryEntries" AS p, json_each(p.converter_identifiers) AS e '
                    "WHERE json_valid(p.converter_identifiers) AND json_type(p.converter_identifiers) = 'array' "
                    "AND e.type = 'object' AND lower(json_extract(e.value, :path)) = lower(:value)"
                ),
                {"path": element_path, "value": value},
            ).scalars()
        )
    run_schema_migrations(engine=engine, silent=True)

    # Pieces that applied an unreadable converter raise on read, so read the matches among the others.
    readable_ids = _readable_piece_ids(piece_ids)
    async with _memory(db_path) as memory:
        pieces = await memory.get_message_pieces_async(
            prompt_ids=readable_ids,
            identifier_filters=[
                IdentifierFilter(
                    identifier_type=IdentifierType.CONVERTER,
                    property_path="$",
                    array_element_path=element_path,
                    value=value,
                )
            ],
        )

    assert {str(piece.id) for piece in pieces} == inline_matches & set(readable_ids)
    assert len(inline_matches) == inline_match_count


def test_upgrade_keeps_the_converter_column_when_a_list_cannot_be_linked(seeded_dialect_pieces):
    engine, _, _ = seeded_dialect_pieces
    v1_identifiers = importlib.import_module(_V1_IDENTIFIERS)

    with (
        patch.object(v1_identifiers, "_insert_converter_link_chunks"),
        pytest.raises(
            RuntimeError, match=r"7 PromptMemoryEntries\.converter_identifiers list\(s\) could not be linked in order"
        ),
    ):
        run_schema_migrations(engine=engine, silent=True)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("PromptMemoryEntries")}
        links = _piece_links(connection)
    assert "converter_identifiers" in columns
    assert sum(len(piece_links) for piece_links in links.values()) == 6


def test_downgrade_restores_each_piece_inline_converter_list(seeded_dialect_pieces):
    engine, piece_ids, inline_values = seeded_dialect_pieces
    run_schema_migrations(engine=engine, silent=True)

    with engine.begin() as connection:
        command.downgrade(_config(connection), _PREVIOUS_REVISION)
        columns = {column["name"]: column for column in inspect(connection).get_columns("PromptMemoryEntries")}
        restored = {
            _row_key(piece_id): inline
            for piece_id, inline in connection.execute(
                text('SELECT id, converter_identifiers FROM "PromptMemoryEntries"')
            )
        }

    assert columns["converter_identifiers"]["nullable"] is True
    # Pieces applying one converter share its first writer's row; each gets back its own version.
    for name in ("linked", "repeated", "newer", "renumbered", "never_linked", "pre_v1"):
        piece_id = piece_ids[name]
        assert json.loads(restored[piece_id]) == json.loads(inline_values[piece_id][0])
    assert json.loads(restored[piece_ids["unreadable_element"]]) == [
        {"__pyrit_legacy_unsupported_identifier__": "not-a-converter"},
        _stored(_BASE64),
    ]
    assert json.loads(restored[piece_ids["unreadable"]]) == [{"__pyrit_legacy_unsupported_identifier__": "not-json"}]
    assert json.loads(restored[piece_ids["not_a_list"]]) == [{"__pyrit_legacy_unsupported_identifier__": _NOT_A_LIST}]
    # Readers treat a missing list as no converters, as they treat an empty one.
    for name in ("stale_links", "empty", "null"):
        assert restored[piece_ids[name]] is None


def _cite_as_evidence(connection: Connection, *, piece_id: str) -> None:
    """Record an observation that scored the piece and cites it, so the SQLite evidence triggers protect it."""
    observation_id = _insert_observation(
        connection, observation_id=1, inline=_JUDGE.model_dump_json(), pyrit_version="1.0.0"
    )
    connection.execute(
        text('UPDATE "ObservationEntries" SET scored_message_piece_id = :piece_id WHERE id = :id'),
        {"piece_id": piece_id, "id": observation_id},
    )
    connection.execute(
        text(
            'INSERT INTO "ObservationMessagePieceEntries" (observation_id, position, message_piece_id) '
            "VALUES (:id, 0, :piece_id)"
        ),
        {"id": observation_id, "piece_id": piece_id},
    )


def _assert_evidence_is_immutable(engine: Engine, *, piece_id: str) -> None:
    with (
        engine.begin() as connection,
        pytest.raises(IntegrityError, match="prompt entry is immutable observation evidence"),
    ):
        connection.execute(
            text("UPDATE \"PromptMemoryEntries\" SET converted_value = 'changed' WHERE id = :id"), {"id": piece_id}
        )


def test_upgrade_and_downgrade_keep_evidence_immutable_and_restore_its_converters(seeded_pieces):
    engine, _, piece_ids, inline_values = seeded_pieces
    cited = piece_ids["never_linked"]
    with engine.begin() as connection:
        _cite_as_evidence(connection, piece_id=cited)

    run_schema_migrations(engine=engine, silent=True)
    _assert_evidence_is_immutable(engine, piece_id=cited)
    with engine.begin() as connection:
        command.downgrade(_config(connection), _PREVIOUS_REVISION)
        restored = connection.execute(
            text('SELECT converter_identifiers FROM "PromptMemoryEntries" WHERE id = :id'), {"id": cited}
        ).scalar_one()

    assert json.loads(restored) == json.loads(inline_values[cited][0])
    _assert_evidence_is_immutable(engine, piece_id=cited)


def _scenario_scorer(*, pyrit_version: str, eval_hash: str) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="SelfAskRefusalScorer",
        class_module="pyrit.score",
        params={"scorer_type": "true_false"},
        pyrit_version=pyrit_version,
    ).with_eval_hash(eval_hash)


def _scenario(
    *,
    target: ComponentIdentifier,
    scorer: ComponentIdentifier | None,
    name: str = "RedTeamAgent",
    techniques: tuple[str, ...] = ("base64",),
) -> ScenarioIdentifier:
    return ScenarioIdentifier(
        class_name=name,
        class_module="pyrit.scenario.scenarios",
        version=2,
        techniques=list(techniques),
        datasets=["harmbench"],
        objective_target=target,
        objective_scorer=scorer,
        pyrit_version=target.pyrit_version,
    )


_SCENARIO_SCORER = _scenario_scorer(pyrit_version="1.0.0", eval_hash=_CURRENT_EVAL_HASH)
_SCENARIO = _scenario(target=_CHAT_TARGET, scorer=_SCENARIO_SCORER)
#: The same scenario, target, and scorer content, written by a later version under other evaluation rules.
_OLDER_RULES_SCENARIO = _scenario(
    target=_chat_target(pyrit_version="1.1.0"),
    scorer=_scenario_scorer(pyrit_version="1.1.0", eval_hash=_OLDER_EVAL_HASH),
)
_UNLINKED_SCENARIO = _scenario(
    target=_MULTI_TARGET,
    scorer=ComponentIdentifier(
        class_name="SubStringScorer", class_module="pyrit.score", params={"substring": "molotov"}, pyrit_version="1.0.0"
    ).with_eval_hash(_CURRENT_EVAL_HASH),
    techniques=("rot13",),
)
#: A run that used a scorer pool, so it records no single scorer.
_POOL_SCENARIO = _scenario(target=_PROBE_TARGET, scorer=None, name="PoolScenario")
_PRE_V1_SCENARIO_SCORER = {"__type__": "SelfAskRefusalScorer", "__module__": "pyrit.score", "scorer_type": "true_false"}


def _stamped(identifier: ComponentIdentifier, eval_hash: str = "e" * 64) -> str:
    return json.dumps(identifier.with_eval_hash(eval_hash).model_dump())


def _seed_scenario_results(connection: Connection) -> dict[str, str]:
    """
    Seed linked results of one scenario from two versions, never-linked, pre-v1.0, unreadable, and empty rows.

    On SQLite, which does not enforce foreign keys, a pool run links a ScenarioIdentifiers row that was never
    written, as updating a result could leave it. SQL Server rejects that link, so there the pool run links none.
    """
    # The conversation seeds may have stored this target already.
    connection.execute(
        text(
            'INSERT INTO "TargetIdentifiers" (hash, class_name, class_module, identifier_json, pyrit_version) '
            "SELECT :hash, 'OpenAIChatTarget', 'pyrit.prompt_target', :json, '1.0.0' "
            'WHERE NOT EXISTS (SELECT 1 FROM "TargetIdentifiers" WHERE hash = :hash)'
        ),
        {"hash": _CHAT_TARGET.hash, "json": _CHAT_TARGET.model_dump_json()},
    )
    connection.execute(
        text(
            'INSERT INTO "ScorerIdentifiers" (hash, class_name, class_module, identifier_json, pyrit_version) '
            "VALUES (:hash, 'SelfAskRefusalScorer', 'pyrit.score', :json, '1.0.0')"
        ),
        {"hash": _SCENARIO_SCORER.hash, "json": _SCENARIO_SCORER.model_dump_json()},
    )
    connection.execute(
        text(
            'INSERT INTO "ScenarioIdentifiers" (hash, class_name, class_module, identifier_json, pyrit_version, '
            "version, techniques, datasets, objective_target_hash, objective_scorer_hash) VALUES (:hash, "
            "'RedTeamAgent', 'pyrit.scenario.scenarios', :json, '1.0.0', 2, '[\"base64\"]', '[\"harmbench\"]', "
            ":target_hash, :scorer_hash)"
        ),
        {
            "hash": _SCENARIO.hash,
            "json": _SCENARIO.model_dump_json(),
            "target_hash": _CHAT_TARGET.hash,
            "scorer_hash": _SCENARIO_SCORER.hash,
        },
    )
    older_target, older_scorer = _OLDER_RULES_SCENARIO.objective_target, _OLDER_RULES_SCENARIO.objective_scorer
    rows = {
        "current": (
            _stamped(_SCENARIO),
            _SCENARIO.hash,
            _CHAT_TARGET.model_dump_json(),
            _SCENARIO_SCORER.model_dump_json(),
            "1.0.0",
            "RedTeamAgent",
        ),
        "older_rules": (
            _stamped(_OLDER_RULES_SCENARIO),
            _SCENARIO.hash,
            older_target.model_dump_json(),
            older_scorer.model_dump_json(),
            "1.1.0",
            "RedTeamAgent",
        ),
        "never_linked": (
            _stamped(_UNLINKED_SCENARIO),
            None,
            _MULTI_TARGET.model_dump_json(),
            _UNLINKED_SCENARIO.objective_scorer.model_dump_json(),
            "1.0.0",
            "RedTeamAgent",
        ),
        "pool": (
            _stamped(_POOL_SCENARIO),
            _POOL_SCENARIO.hash if connection.dialect.name == "sqlite" else None,
            _PROBE_TARGET.model_dump_json(),
            "null",
            "1.0.0",
            "PoolScenario",
        ),
        # v0.13 and v0.14 kept the target and scorer only in these columns, and scenario_init_data was null.
        "pre_v1": ("null", None, json.dumps(_PRE_V1_TARGET), json.dumps(_PRE_V1_SCENARIO_SCORER), "0.13.0", "Legacy"),
        "unreadable": ("not-json", None, "not-json", "not-json", "1.0.0", "Unreadable"),
        "empty": ("{}", None, "{}", "null", "1.0.0", "Empty"),
    }
    result_ids = {name: str(uuid.UUID(int=500 + position)) for position, name in enumerate(rows)}
    for name, (scenario, scenario_hash, target, scorer, pyrit_version, scenario_name) in rows.items():
        connection.execute(
            text(
                'INSERT INTO "ScenarioResultEntries" (id, scenario_name, scenario_version, pyrit_version, '
                "scenario_identifier, scenario_identifier_hash, objective_target_identifier, "
                "objective_scorer_identifier, scenario_run_state, number_tries, completion_time, timestamp) "
                "VALUES (:id, :name, 3, :pyrit_version, :scenario, :scenario_hash, :target, :scorer, 'COMPLETED', 1, "
                ":at, :at)"
            ),
            {
                "id": result_ids[name],
                "name": scenario_name,
                "pyrit_version": pyrit_version,
                "scenario": scenario,
                "scenario_hash": scenario_hash,
                "target": target,
                "scorer": scorer,
                "at": f"2026-12-01 00:00:0{len(result_ids) - list(rows).index(name)}",
            },
        )
    for name in ("current", "older_rules"):
        connection.execute(
            text(
                'INSERT INTO "ScenarioPlanSeedGroupEntries" (id, scenario_result_id, dataset_name, position, '
                "seed_group, has_media) VALUES (:id, :result_id, 'harmbench', 0, '{}', 0)"
            ),
            {"id": str(uuid.uuid4()), "result_id": result_ids[name]},
        )
    return result_ids


_SCENARIO_INLINE_COLUMNS = ("scenario_identifier", "objective_target_identifier", "objective_scorer_identifier")


def _seed_scenario_results_at_previous_revision(engine: Engine) -> tuple[dict[str, str], dict[str, dict[str, object]]]:
    with engine.begin() as connection:
        result_ids = _seed_scenario_results(connection)
        inline_values: dict[str, dict[str, object]] = {
            _row_key(row.id): row._asdict()
            for row in connection.execute(
                text(
                    f"SELECT id, pyrit_version, scenario_name, {', '.join(_SCENARIO_INLINE_COLUMNS)} "
                    'FROM "ScenarioResultEntries"'
                )
            )
        }
    return result_ids, inline_values


@pytest.fixture
def seeded_scenario_results() -> Iterator[tuple[Engine, str, dict[str, str], dict[str, dict[str, object]]]]:
    """A SQLite database at the previous head with seeded scenario results and their inline values."""
    with _sqlite_database("inline-scenario-results.db") as (engine, db_path):
        result_ids, inline_values = _seed_scenario_results_at_previous_revision(engine)
        yield engine, db_path, result_ids, inline_values


@pytest.fixture(params=_DIALECTS)
def seeded_dialect_scenario_results(
    request: pytest.FixtureRequest,
) -> Iterator[tuple[Engine, dict[str, str], dict[str, dict[str, object]]]]:
    """The seeded scenario results of ``seeded_scenario_results`` on each dialect, for tests that read raw SQL."""
    with _database(request.param, "inline-scenario-results.db") as engine:
        result_ids, inline_values = _seed_scenario_results_at_previous_revision(engine)
        yield engine, result_ids, inline_values


def _scenario_links(connection: Connection) -> dict[str, tuple[str | None, str | None, str | None, str | None]]:
    return {
        _row_key(row_id): tuple(links)
        for row_id, *links in connection.execute(
            text(
                "SELECT id, scenario_identifier_hash, objective_target_identifier_hash, "
                'objective_scorer_identifier_hash, objective_scorer_eval_hash FROM "ScenarioResultEntries"'
            )
        )
    }


def _identifier_json(connection: Connection, *, table: str, identifier_hash: str | None) -> object:
    return json.loads(
        connection.execute(
            text(f'SELECT identifier_json FROM "{table}" WHERE hash = :hash'), {"hash": identifier_hash}
        ).scalar_one()
    )


def test_upgrade_links_every_scenario_result_identifier_and_drops_the_columns(seeded_dialect_scenario_results, capsys):
    engine, result_ids, inline_values = seeded_dialect_scenario_results

    run_schema_migrations(engine=engine)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ScenarioResultEntries")}
        links = _scenario_links(connection)
        stored = {
            name: tuple(
                None
                if identifier_hash is None
                else _identifier_json(connection, table=table, identifier_hash=identifier_hash)
                for table, identifier_hash in zip(
                    ("ScenarioIdentifiers", "TargetIdentifiers", "ScorerIdentifiers"), links[result_id][:3], strict=True
                )
            )
            for name, result_id in result_ids.items()
        }
    assert not set(_SCENARIO_INLINE_COLUMNS) & columns
    linked = {name: links[result_id] for name, result_id in result_ids.items()}
    assert linked["current"] == (_SCENARIO.hash, _CHAT_TARGET.hash, _SCENARIO_SCORER.hash, _CURRENT_EVAL_HASH)
    assert linked["older_rules"] == (_SCENARIO.hash, _CHAT_TARGET.hash, _SCENARIO_SCORER.hash, _OLDER_EVAL_HASH)
    assert linked["never_linked"] == (
        _UNLINKED_SCENARIO.hash,
        _MULTI_TARGET.hash,
        _UNLINKED_SCORER.hash,
        _CURRENT_EVAL_HASH,
    )
    assert linked["pool"] == (_POOL_SCENARIO.hash, _PROBE_TARGET.hash, None, None)
    # Values without a recorded hash are kept as written; unreadable ones in sentinel rows.
    for name in ("never_linked", "pool"):
        assert stored[name][0] == json.loads(inline_values[result_ids[name]]["scenario_identifier"])
    assert linked["pre_v1"][0] is None
    assert stored["pre_v1"][1:] == (_PRE_V1_TARGET, _PRE_V1_SCENARIO_SCORER)
    assert linked["pre_v1"][3] is None
    sentinel = {"__pyrit_legacy_unsupported_identifier__": "not-json"}
    assert stored["unreadable"] == (sentinel, sentinel, sentinel)
    assert linked["empty"] == (None, None, None, None)
    output = capsys.readouterr().out
    relinked_missing_row = (
        "ScenarioResultEntries.scenario_identifier: 1 row(s) linked a missing ScenarioIdentifiers row and are "
        "linked again."
    )
    # Only SQLite can hold the pool run's link to a missing row.
    assert (relinked_missing_row in output) == (engine.dialect.name == "sqlite")
    for column, (by_hash, legacy, empty) in {
        "scenario_identifier": (2, 0, 2),
        "objective_target_identifier": (4, 1, 1),
        "objective_scorer_identifier": (3, 1, 2),
    }.items():
        assert (
            f"ScenarioResultEntries.{column}: linked {by_hash} row(s) by their recorded hash and {legacy} legacy "
            f"row(s) without one, and kept 1 unreadable value(s) in sentinel rows; {empty} row(s) record no "
            "identifier."
        ) in output


def _scenario_read_before(inline: dict[str, object]) -> ScenarioIdentifier:
    """Read a scenario identifier the way the previous release read the inline column."""
    stored = json.loads(inline["scenario_identifier"]) or {"class_name": inline["scenario_name"], "version": 3}
    base = ComponentIdentifier.model_validate({**stored, "pyrit_version": inline["pyrit_version"]})
    return ScenarioIdentifier.from_component_identifier(
        base.with_eval_hash(ScenarioEvaluationIdentifier(base).eval_hash)
    )


async def test_upgraded_scenario_results_read_the_identifiers_they_stored_inline(seeded_scenario_results):
    engine, db_path, result_ids, inline_values = seeded_scenario_results
    run_schema_migrations(engine=engine, silent=True)

    readable_ids = [result_id for name, result_id in result_ids.items() if name != "unreadable"]
    async with _memory(db_path) as memory:
        stored = {
            str(result.id): result
            for result in await memory.get_scenario_results_async(scenario_result_ids=readable_ids)
        }

    for name in ("current", "never_linked", "pool", "pre_v1"):
        result_id = result_ids[name]
        expected = _scenario_read_before(inline_values[result_id])
        assert stored[result_id].scenario_identifier.model_dump() == expected.model_dump()
    # Results of one scenario share its first writer's row, whose children carry that writer's stamps.
    older = stored[result_ids["older_rules"]]
    assert older.scenario_identifier == _scenario_read_before(inline_values[result_ids["older_rules"]])
    assert older.pyrit_version == "1.1.0"
    assert stored[result_ids["pre_v1"]].scenario_identifier.class_name == "Legacy"
    assert stored[result_ids["pre_v1"]].scenario_version == 3
    assert stored[result_ids["empty"]].scenario_identifier.class_name == "Empty"


async def test_upgraded_scenario_result_with_an_unreadable_identifier_raises_on_read(seeded_scenario_results):
    engine, db_path, result_ids, _ = seeded_scenario_results
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        with pytest.raises(
            MemoryDataException, match="that ScenarioIdentifiers row holds an unreadable legacy identifier"
        ):
            await memory.get_scenario_results_async(scenario_result_ids=[result_ids["unreadable"]])


@pytest.mark.parametrize(
    ("identifier_type", "column", "property_path", "value", "inline_match_count"),
    [
        (IdentifierType.SCORER, "objective_scorer_identifier", "$.eval_hash", _CURRENT_EVAL_HASH, 2),
        (IdentifierType.SCORER, "objective_scorer_identifier", "$.eval_hash", _OLDER_EVAL_HASH, 1),
        (IdentifierType.SCORER, "objective_scorer_identifier", "$.pyrit_version", "1.1.0", 1),
        (IdentifierType.SCORER, "objective_scorer_identifier", "$.class_name", "SubStringScorer", 1),
        (IdentifierType.TARGET, "objective_target_identifier", "$.pyrit_version", "1.1.0", 1),
        (IdentifierType.TARGET, "objective_target_identifier", "$.model_name", "gpt-4o", 2),
        (IdentifierType.TARGET, "objective_target_identifier", "$.class_name", "RoundRobinTarget", 1),
    ],
)
async def test_upgraded_identifier_filters_return_the_scenario_results_inline_filters_returned(
    seeded_scenario_results, identifier_type, column, property_path, value, inline_match_count
):
    engine, db_path, _, _ = seeded_scenario_results
    with engine.connect() as connection:
        inline_matches = set(
            connection.execute(
                text(
                    f'SELECT id FROM "ScenarioResultEntries" WHERE json_valid({column}) '
                    f"AND json_extract({column}, :path) = :value"
                ),
                {"path": property_path, "value": value},
            ).scalars()
        )
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        results = await memory.get_scenario_results_async(
            identifier_filters=[
                IdentifierFilter(identifier_type=identifier_type, property_path=property_path, value=value)
            ]
        )

    assert {str(result.id) for result in results} == inline_matches
    assert len(inline_matches) == inline_match_count


@pytest.mark.parametrize(
    ("argument", "property_path", "value", "inline_match_count"),
    [
        ("objective_target_endpoint", "$.endpoint", "EXAMPLE.invalid", 3),
        ("objective_target_endpoint", "$.endpoint", "legacy", 1),
        ("objective_target_model_name", "$.model_name", "gpt-35", 1),
        ("objective_target_model_name", "$.model_name", "GPT", 3),
    ],
)
async def test_upgraded_target_filters_return_the_scenario_results_inline_filters_returned(
    seeded_scenario_results, argument, property_path, value, inline_match_count
):
    engine, db_path, _, _ = seeded_scenario_results
    with engine.connect() as connection:
        inline_matches = set(
            connection.execute(
                text(
                    'SELECT id FROM "ScenarioResultEntries" WHERE json_valid(objective_target_identifier) '
                    "AND lower(json_extract(objective_target_identifier, :path)) LIKE :pattern"
                ),
                {"path": property_path, "pattern": f"%{value.lower()}%"},
            ).scalars()
        )
    run_schema_migrations(engine=engine, silent=True)

    async with _memory(db_path) as memory:
        results = await memory.get_scenario_results_async(**{argument: value})

    assert {str(result.id) for result in results} == inline_matches
    assert len(inline_matches) == inline_match_count


def test_upgrade_keeps_the_scenario_result_columns_when_a_row_cannot_be_linked(seeded_dialect_scenario_results):
    engine, _, _ = seeded_dialect_scenario_results
    v1_identifiers = importlib.import_module(_V1_IDENTIFIERS)

    with (
        patch.object(v1_identifiers, "_update_identifier_row_links", return_value=(0, 0)),
        pytest.raises(
            RuntimeError, match=r"3 ScenarioResultEntries\.scenario_identifier value\(s\) could not be linked"
        ),
    ):
        run_schema_migrations(engine=engine, silent=True)

    with engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ScenarioResultEntries")}
    assert set(_SCENARIO_INLINE_COLUMNS) <= columns


def test_downgrade_restores_each_scenario_result_inline_identifier(seeded_dialect_scenario_results):
    engine, result_ids, inline_values = seeded_dialect_scenario_results
    run_schema_migrations(engine=engine, silent=True)

    with engine.begin() as connection:
        command.downgrade(_config(connection), _PREVIOUS_REVISION)
        columns = {column["name"]: column for column in inspect(connection).get_columns("ScenarioResultEntries")}
        restored = {
            _row_key(row.id): {
                name: None if value is None else json.loads(value)
                for name, value in row._asdict().items()
                if name != "id"
            }
            for row in connection.execute(
                text(f'SELECT id, {", ".join(_SCENARIO_INLINE_COLUMNS)} FROM "ScenarioResultEntries"')
            )
        }

    assert {name: column["nullable"] for name, column in columns.items() if name in _SCENARIO_INLINE_COLUMNS} == {
        "scenario_identifier": False,
        "objective_target_identifier": False,
        "objective_scorer_identifier": True,
    }
    assert not {
        "objective_target_identifier_hash",
        "objective_scorer_identifier_hash",
        "objective_scorer_eval_hash",
    } & (columns.keys())

    def inline(name: str, column: str) -> object:
        value = inline_values[result_ids[name]][column]
        return None if value == "null" else json.loads(value)

    def without_eval_hash(value: object) -> object:
        return {key: item for key, item in value.items() if key != "eval_hash"}

    # Results of one scenario share its first writer's row and each gets back its own version. Readers recompute
    # the scenario's own eval hash, so the row keeps its first writer's, as does the scorer nested in it.
    older_scenario = inline("older_rules", "scenario_identifier")
    older_scenario["children"]["objective_scorer"]["eval_hash"] = _CURRENT_EVAL_HASH
    expected_scenarios = {name: inline(name, "scenario_identifier") for name in ("current", "never_linked", "pool")}
    for name, expected in {**expected_scenarios, "older_rules": older_scenario}.items():
        assert without_eval_hash(restored[result_ids[name]]["scenario_identifier"]) == without_eval_hash(expected)
    # Results of one target or scorer share its first writer's row; each gets back its own version and
    # the scorer eval hash it was written with.
    for name in ("current", "older_rules", "never_linked", "pool", "pre_v1"):
        for column in ("objective_target_identifier", "objective_scorer_identifier"):
            assert restored[result_ids[name]][column] == inline(name, column)
    sentinel = {"__pyrit_legacy_unsupported_identifier__": "not-json"}
    assert restored[result_ids["unreadable"]] == dict.fromkeys(_SCENARIO_INLINE_COLUMNS, sentinel)
    # A result that records no scenario identifier, target, or scorer reads the same as before.
    for name in ("pre_v1", "empty"):
        assert restored[result_ids[name]]["scenario_identifier"] is None
    assert restored[result_ids["empty"]]["objective_target_identifier"] == {}
    for name in ("pool", "empty"):
        assert restored[result_ids[name]]["objective_scorer_identifier"] is None


def _scenario_table_sql(connection: Connection) -> str:
    sql = connection.execute(
        text("SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'ScenarioResultEntries'")
    ).scalar_one()
    assert isinstance(sql, str)
    return sql


def _assert_deleting_a_run_deletes_its_planned_seed_groups(engine: Engine, *, result_id: str) -> None:
    with engine.begin() as connection:
        connection.execute(text('DELETE FROM "ScenarioResultEntries" WHERE id = :id'), {"id": result_id})
        remaining = connection.execute(
            text('SELECT COUNT(*) FROM "ScenarioPlanSeedGroupEntries" WHERE scenario_result_id = :id'),
            {"id": result_id},
        ).scalar_one()
    assert remaining == 0


def test_upgrade_and_downgrade_never_rebuild_the_scenario_result_table(seeded_scenario_results):
    """
    The trigger that deletes a run's planned seed groups survives, and operation_id stays a column constraint.

    A rebuild would drop the trigger and turn the constraint into a table constraint, which the operations
    revision's downgrade cannot drop in place, so the chain must downgrade past that revision and back.
    """
    engine, _, result_ids, _ = seeded_scenario_results
    operation_constraint = 'operation_id CHAR(36) CONSTRAINT "fk_scenario_results_operation" REFERENCES'
    with engine.connect() as connection:
        triggers = _triggers(connection)
        assert operation_constraint in _scenario_table_sql(connection)

    run_schema_migrations(engine=engine, silent=True)
    with engine.connect() as connection:
        assert _triggers(connection) == triggers
        assert operation_constraint in _scenario_table_sql(connection)
    _assert_deleting_a_run_deletes_its_planned_seed_groups(engine, result_id=result_ids["current"])

    with engine.begin() as connection:
        command.downgrade(_config(connection), _PREVIOUS_REVISION)
        assert _triggers(connection) == triggers
        assert operation_constraint in _scenario_table_sql(connection)
    _assert_deleting_a_run_deletes_its_planned_seed_groups(engine, result_id=result_ids["older_rules"])

    with engine.begin() as connection:
        command.downgrade(_config(connection), "3f6a9d2c8b1e")
        columns = {column["name"] for column in inspect(connection).get_columns("ScenarioResultEntries")}
    assert "operation_id" not in columns
    run_schema_migrations(engine=engine, silent=True)
    with engine.connect() as connection:
        assert _triggers(connection) == triggers


def _schema(connection: Connection) -> dict[str, object]:
    """Every table's columns, foreign keys, and indexes, which a release's schema check compares, and the triggers."""
    inspector = inspect(connection)
    schema: dict[str, object] = {
        table: (
            {column["name"]: (str(column["type"]), column["nullable"]) for column in inspector.get_columns(table)},
            sorted(
                (
                    (key["name"], key["constrained_columns"], key["referred_table"], key["referred_columns"])
                    for key in inspector.get_foreign_keys(table)
                ),
                key=repr,
            ),
            sorted(
                ((index["name"], index["column_names"], index["unique"]) for index in inspector.get_indexes(table)),
                key=repr,
            ),
        )
        for table in inspector.get_table_names()
    }
    schema["triggers"] = _triggers(connection)
    return schema


def test_downgrade_restores_the_previous_schema(seeded_pieces):
    engine, _, _, _ = seeded_pieces
    with engine.begin() as connection:
        previous = _schema(connection)
        # Upgrading to head would also apply parallel branches that this downgrade leaves in place.
        command.upgrade(_config(connection), _REVISION)

    with engine.begin() as connection:
        command.downgrade(_config(connection), _PREVIOUS_REVISION)
        downgraded = _schema(connection)

    assert downgraded == previous


@pytest.fixture
def every_seeded_identifier() -> Iterator[tuple[Engine, str]]:
    """A SQLite database at the previous head seeded with every inline identifier kind the identifier tables list."""
    with _sqlite_database("inline-identifier-listings.db") as (engine, db_path):
        with engine.begin() as connection:
            _seed(connection)
            _seed_conversations(connection)
            _seed_pieces(connection)
            _seed_scenario_results(connection)
        yield engine, db_path


def test_upgraded_database_matches_the_models(every_seeded_identifier):
    engine, _ = every_seeded_identifier
    with engine.begin() as connection:
        _seed_observations(connection)

    run_schema_migrations(engine=engine, silent=True)

    check_schema_migrations(engine=engine, silent=True)


def _rows_by_hash(connection: Connection, *, table: str) -> dict[str, dict]:
    return {
        identifier_hash: json.loads(identifier_json)
        for identifier_hash, identifier_json in connection.execute(text(f'SELECT hash, identifier_json FROM "{table}"'))
    }


@pytest.mark.parametrize(
    ("table", "listing"),
    [
        ("ScorerIdentifiers", "get_scorer_identifiers_async"),
        ("TargetIdentifiers", "get_target_identifiers_async"),
        ("ConverterIdentifiers", "get_converter_identifiers_async"),
        ("ScenarioIdentifiers", "get_scenario_identifiers_async"),
    ],
)
async def test_upgraded_identifier_listings_skip_the_rows_kept_for_legacy_values(
    every_seeded_identifier, table, listing
):
    engine, db_path = every_seeded_identifier
    run_schema_migrations(engine=engine, silent=True)
    with engine.connect() as connection:
        rows = _rows_by_hash(connection, table=table)
    # Rows keyed by the hash they record are the identifiers; the rest hold legacy or unreadable values.
    identifier_hashes = {
        identifier_hash for identifier_hash, document in rows.items() if document.get("hash") == identifier_hash
    }
    legacy_hashes = set(rows) - identifier_hashes

    async with _memory(db_path) as memory:
        listed = await getattr(memory, listing)()
        legacy_lookup = await getattr(memory, listing)(identifier_hashes=sorted(legacy_hashes))

    assert legacy_hashes
    assert [identifier.hash for identifier in listed] == sorted(identifier_hashes)
    assert legacy_lookup == []


#: A converter whose target holds other targets, as LLM converters over a round-robin adversarial chat are.
_ROUND_ROBIN_TRANSLATION = _converter(
    "TranslationConverter", params={"language": "french"}, children={"converter_target": _MULTI_TARGET}
)


def _seed_rows_sharing_values(connection: Connection, *, copies: int) -> None:
    """Seed ``copies`` rows of each legacy value the upgrade looks up, each converter it stores, and each stamp."""
    for copy in range(copies):
        _insert_score(connection, inline=json.dumps(_PRE_V1_SCORER))
        _insert_score(connection, inline=json.dumps(_UNLINKED_SCORER.with_eval_hash(_CURRENT_EVAL_HASH).model_dump()))
        # The backfilled conversation records its writer's version only in its inline target.
        conversations = {"pre-v1": json.dumps(_PRE_V1_TARGET), "backfilled": _CHAT_TARGET.model_dump_json()}
        for name, inline in conversations.items():
            connection.execute(
                text('INSERT INTO "Conversations" (conversation_id, target_identifier) VALUES (:id, :inline)'),
                {"id": f"conversation-{name}-{copy}", "inline": inline},
            )
        _insert_piece(
            connection,
            piece_id=str(uuid.uuid4()),
            conversation_id=f"conversation-piece-{copy}",
            inline=json.dumps([_PRE_V1_CONVERTER, _stored(_ROUND_ROBIN_TRANSLATION)]),
            pyrit_version="1.0.0",
        )


def _round_trips_to_upgrade(*, copies: int) -> int:
    """
    Count the round trips the upgrade makes when ``copies`` rows share each value.

    Returns:
        int: The statements the upgrade sent, counting each parameter set of an executemany, which pyodbc sends
            one at a time.
    """
    with _sqlite_database("inline-identifier-round-trips.db") as (engine, _):
        with engine.begin() as connection:
            _seed_rows_sharing_values(connection, copies=copies)
        round_trips = 0

        def count(*, parameters: Any, executemany: bool, **kwargs: Any) -> None:
            nonlocal round_trips
            round_trips += len(parameters) if executemany else 1

        event.listen(engine, "before_cursor_execute", count, named=True)
        with engine.begin() as connection:
            command.upgrade(_config(connection), _REVISION)
        return round_trips


def test_upgrade_round_trips_do_not_grow_with_the_rows_that_share_a_value():
    # Large databases repeat a few legacy identifiers, converters, and stamps across tens of thousands of rows, where
    # one round trip per row outlasted a deployment's migration timeout.
    assert _round_trips_to_upgrade(copies=10) == _round_trips_to_upgrade(copies=2)


@pytest.mark.parametrize("dialect", _DIALECTS)
def test_upgrade_copies_every_stamp_past_the_first_batch(dialect):
    # The upgrade writes each stamp to its rows in batches, then drops the inline column that holds the only other copy.
    rows = importlib.import_module(_MIGRATION)._BATCH_SIZE + 1
    inline = json.dumps(_UNLINKED_SCORER.with_eval_hash(_CURRENT_EVAL_HASH).model_dump())
    with _database(dialect, "inline-identifier-stamp-batches.db") as engine:
        with engine.begin() as connection:
            for _ in range(rows):
                _insert_score(connection, inline=inline)

        run_schema_migrations(engine=engine, silent=True)

        with engine.connect() as connection:
            stamps = connection.execute(text('SELECT scorer_eval_hash FROM "ScoreEntries"')).scalars().all()
    assert stamps == [_CURRENT_EVAL_HASH] * rows
