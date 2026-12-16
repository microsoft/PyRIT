# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Scores keep their scorer identifier only in ScorerIdentifiers."""

from unittest.mock import PropertyMock, patch

import pytest
from sqlalchemy import event, inspect, text
from sqlalchemy.engine import Engine

import pyrit
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import MemoryInterface
from pyrit.models import (
    ComponentIdentifier,
    IdentifierFilter,
    IdentifierType,
    MessagePiece,
    Score,
    ScorerEvaluationIdentifier,
    ScorerIdentifier,
)

_OLDER_RULES_EVAL_HASH = "a" * 64


def _scorer(substring: str = "molotov") -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="SubStringScorer", class_module="pyrit.score", params={"substring": substring}
    )


@pytest.fixture
async def make_score(sqlite_instance: MemoryInterface):
    piece = MessagePiece(role="assistant", original_value="response", conversation_id="conversation")
    await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece])

    def make(scorer: ComponentIdentifier | None) -> Score:
        return Score(
            score_value="True", score_type="true_false", scorer_class_identifier=scorer, message_piece_id=piece.id
        )

    return make


def _eval_hash_filter(value: str | None = None, **options) -> IdentifierFilter:
    return IdentifierFilter(identifier_type=IdentifierType.SCORER, property_path="$.eval_hash", value=value, **options)


async def test_score_rows_store_the_link_instead_of_the_identifier(sqlite_instance: MemoryInterface, make_score):
    scorer = _scorer()
    score = make_score(scorer)

    await sqlite_instance.add_scores_to_memory_async(scores=[score])

    with sqlite_instance.engine.connect() as connection:
        columns = {column["name"] for column in inspect(connection).get_columns("ScoreEntries")}
        row = connection.execute(text('SELECT scorer_identifier_hash, scorer_eval_hash FROM "ScoreEntries"')).one()
    assert "scorer_class_identifier" not in columns
    assert tuple(row) == (scorer.hash, ScorerEvaluationIdentifier(scorer).eval_hash)
    (stored,) = await sqlite_instance.get_scores_async(score_ids=[str(score.id)])
    assert stored.scorer_class_identifier == scorer
    assert stored.scorer_class_identifier.params == {"substring": "molotov"}


async def test_score_links_the_typed_scorer_row_it_stores(sqlite_instance: MemoryInterface, make_score):
    # The typed projection coerces the prompt target's temperature 0 to 0.0, so it hashes differently.
    scorer = ComponentIdentifier(
        class_name="SelfAskTrueFalseScorer",
        class_module="pyrit.score",
        params={"scorer_type": "true_false"},
        children={
            "prompt_target": ComponentIdentifier(
                class_name="OpenAIChatTarget", class_module="pyrit.prompt_target", params={"temperature": 0}
            )
        },
    )
    stored_scorer = ScorerIdentifier.from_component_identifier(scorer)
    assert stored_scorer.hash != scorer.hash
    score = make_score(scorer)

    await sqlite_instance.add_scores_to_memory_async(scores=[score])

    with sqlite_instance.engine.connect() as connection:
        link = connection.execute(text('SELECT scorer_identifier_hash FROM "ScoreEntries"')).scalar_one()
    assert link == stored_scorer.hash
    (stored,) = await sqlite_instance.get_scores_async(score_ids=[str(score.id)])
    assert stored.scorer_class_identifier == stored_scorer


async def test_score_without_scorer_reads_back_without_identifier(sqlite_instance: MemoryInterface, make_score):
    score = make_score(None)

    await sqlite_instance.add_scores_to_memory_async(scores=[score])

    (stored,) = await sqlite_instance.get_scores_async(score_ids=[str(score.id)])
    assert stored.scorer_class_identifier is None


async def test_get_scores_loads_identifiers_in_one_query(sqlite_instance: MemoryInterface, make_score):
    scores = [make_score(_scorer(substring)) for substring in ("a", "b", "c") for _ in range(4)]
    await sqlite_instance.add_scores_to_memory_async(scores=scores)
    identifier_queries: list[str] = []

    def record(conn, cursor, statement, parameters, context, executemany):
        if 'FROM "ScorerIdentifiers"' in statement:
            identifier_queries.append(statement)

    event.listen(Engine, "before_cursor_execute", record)
    try:
        stored = await sqlite_instance.get_scores_async(score_ids=[str(score.id) for score in scores])
    finally:
        event.remove(Engine, "before_cursor_execute", record)

    assert len(stored) == 12
    assert {score.scorer_class_identifier.params["substring"] for score in stored} == {"a", "b", "c"}
    assert len(identifier_queries) == 1


async def test_get_scores_fails_when_linked_identifier_row_is_missing(sqlite_instance: MemoryInterface, make_score):
    score = make_score(_scorer())
    await sqlite_instance.add_scores_to_memory_async(scores=[score])
    with sqlite_instance.engine.begin() as connection:
        connection.execute(text('DELETE FROM "ScorerIdentifiers"'))

    with pytest.raises(MemoryDataException, match="ScorerIdentifiers row is missing"):
        await sqlite_instance.get_scores_async(score_ids=[str(score.id)])


async def test_get_scores_filters_identifier_params_through_identifier_rows(
    sqlite_instance: MemoryInterface, make_score
):
    molotov = make_score(_scorer("molotov"))
    launder = make_score(_scorer("launder"))
    await sqlite_instance.add_scores_to_memory_async(scores=[molotov, launder])

    stored = await sqlite_instance.get_scores_async(
        identifier_filters=[
            IdentifierFilter(identifier_type=IdentifierType.SCORER, property_path="$.substring", value="LAUNDER"),
            IdentifierFilter(
                identifier_type=IdentifierType.SCORER, property_path="$.class_name", value="String", partial_match=True
            ),
        ]
    )

    assert [score.id for score in stored] == [launder.id]


@pytest.mark.parametrize(
    ("eval_hash_filter", "expected"),
    [
        (_eval_hash_filter(_OLDER_RULES_EVAL_HASH), "older"),
        (_eval_hash_filter(_OLDER_RULES_EVAL_HASH.upper()), "older"),
        (_eval_hash_filter(_OLDER_RULES_EVAL_HASH.upper(), case_sensitive=True), None),
        (_eval_hash_filter("AAAAAAAA", partial_match=True), "older"),
        (_eval_hash_filter(value_pattern="aaaa%"), "older"),
        (_eval_hash_filter(ScorerEvaluationIdentifier(_scorer()).eval_hash), "current"),
    ],
)
async def test_eval_hash_filter_matches_the_hash_each_score_was_written_with(
    sqlite_instance: MemoryInterface, make_score, eval_hash_filter: IdentifierFilter, expected: str | None
):
    # Both scores share one identifier row, which the older writer created with its own stamp.
    scorer = _scorer()
    older = make_score(scorer)
    with patch.object(
        ScorerEvaluationIdentifier, "eval_hash", new_callable=PropertyMock, return_value=_OLDER_RULES_EVAL_HASH
    ):
        await sqlite_instance.add_scores_to_memory_async(scores=[older])
    current = make_score(scorer)
    await sqlite_instance.add_scores_to_memory_async(scores=[current])

    stored = await sqlite_instance.get_scores_async(identifier_filters=[eval_hash_filter])

    expected_ids = {"older": [older.id], "current": [current.id], None: []}[expected]
    assert [score.id for score in stored] == expected_ids


async def test_eval_hash_filter_rejects_array_element_path(sqlite_instance: MemoryInterface):
    with pytest.raises(ValueError, match="not an array"):
        await sqlite_instance.get_scores_async(
            identifier_filters=[_eval_hash_filter("x", array_element_path="$.value")]
        )


async def test_pyrit_version_filter_matches_the_version_that_wrote_each_score(
    sqlite_instance: MemoryInterface, make_score
):
    scorer = _scorer()
    older = make_score(scorer)
    with patch.object(pyrit, "__version__", "1.0.0"):
        await sqlite_instance.add_scores_to_memory_async(scores=[older, make_score(None)])
    await sqlite_instance.add_scores_to_memory_async(scores=[make_score(scorer)])

    stored = await sqlite_instance.get_scores_async(
        identifier_filters=[
            IdentifierFilter(identifier_type=IdentifierType.SCORER, property_path="$.pyrit_version", value="1.0.0")
        ]
    )

    assert [score.id for score in stored] == [older.id]
