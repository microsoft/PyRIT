# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import logging
from collections.abc import Sequence
from typing import Literal
from uuid import uuid4

import pytest

from pyrit.memory import MemoryInterface, PromptMemoryEntry
from pyrit.models import (
    AttackResult,
    ComponentIdentifier,
    IdentifierFilter,
    IdentifierType,
    MessagePiece,
    MessageScorable,
    Score,
    SeedPrompt,
)


def _test_scorer_id(name: str = "TestScorer") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="tests.unit.memory",
    )


async def test_get_scores_by_label(sqlite_instance: MemoryInterface, sample_conversations: Sequence[MessagePiece]):
    # create list of scores that are associated with sample conversation entries
    # assert that that list of scores is the same as expected :-)

    prompt_id = sample_conversations[0].id
    assert prompt_id is not None, "Prompt ID should not be None"

    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=sample_conversations))

    score = Score(
        score_value=str(0.8),
        score_value_description="High score",
        score_type="float_scale",
        score_category=["test"],
        score_rationale="Test score",
        score_metadata={"test": "metadata"},
        scorer_class_identifier=_test_scorer_id("TestScorer"),
        message_piece_id=prompt_id,
    )

    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    # Fetch the score we just added by label
    labels = {"sample": "label"}
    conversation_id = sample_conversations[0].conversation_id
    assert conversation_id is not None
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[AttackResult(conversation_id=conversation_id, objective="Test objective", labels=labels)]
        )
    )
    with pytest.warns(DeprecationWarning, match=r"get_prompt_scores_async\(labels=\.\.\.\)"):
        db_score = await sqlite_instance.get_prompt_scores_async(labels=labels)

    assert len(db_score) == 1
    assert db_score[0].score_value == score.score_value
    assert db_score[0].score_value_description == score.score_value_description
    assert db_score[0].score_type == score.score_type
    assert db_score[0].score_category == score.score_category
    assert db_score[0].score_rationale == score.score_rationale
    assert db_score[0].score_metadata == score.score_metadata
    assert db_score[0].scorer_class_identifier == score.scorer_class_identifier
    assert db_score[0].message_piece_id == score.message_piece_id

    db_score = await sqlite_instance.get_scores_async(score_ids=[str(score.id)])
    assert len(db_score) == 1
    assert db_score[0].score_value == score.score_value

    with pytest.warns(DeprecationWarning, match=r"get_prompt_scores_async\(labels=\.\.\.\)"):
        db_score = await sqlite_instance.get_prompt_scores_async(labels={"x": "y"})
    assert len(db_score) == 0

    db_score = await sqlite_instance.get_scores_async()
    assert len(db_score) == 0


@pytest.mark.parametrize("score_type", ["float_scale", "true_false"])
async def test_add_score_get_score(
    sqlite_instance: MemoryInterface,
    sample_conversation_entries: Sequence[PromptMemoryEntry],
    score_type: Literal["float_scale"] | Literal["true_false"],
):
    prompt_id = sample_conversation_entries[0].id
    assert prompt_id is not None, "Prompt ID should not be None"

    sqlite_instance._insert_entries(entries=sample_conversation_entries)

    score_value = str(True) if score_type == "true_false" else "0.8"

    score = Score(
        score_value=score_value,
        score_value_description="High score",
        score_type=score_type,
        score_category=["test"],
        score_rationale="Test score",
        score_metadata={"test": "metadata"},
        scorer_class_identifier=_test_scorer_id("TestScorer"),
        message_piece_id=prompt_id,
    )

    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    # Fetch the score we just added
    db_score = await sqlite_instance.get_prompt_scores_async(prompt_ids=[prompt_id])
    assert db_score
    assert len(db_score) == 1
    assert db_score[0].score_value == score_value
    assert db_score[0].score_value_description == "High score"
    assert db_score[0].score_type == score_type
    assert db_score[0].score_category == ["test"]
    assert db_score[0].score_rationale == "Test score"
    assert db_score[0].score_metadata == {"test": "metadata"}
    # scorer_class_identifier is now a ComponentIdentifier object, check the class_name
    assert db_score[0].scorer_class_identifier.class_name == "TestScorer"
    assert db_score[0].message_piece_id == prompt_id


async def test_scorer_identifier_persists_graph_and_dedupes(
    sqlite_instance: MemoryInterface,
    sample_conversation_entries: Sequence[PromptMemoryEntry],
):
    from pyrit.memory.memory_models import (
        ScoreEntry,
        ScorerIdentifierChildEntry,
        ScorerIdentifierEntry,
        TargetIdentifierEntry,
    )

    prompt_id = sample_conversation_entries[0].id
    sqlite_instance._insert_entries(entries=sample_conversation_entries)
    prompt_target = ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="pyrit.prompt_target",
        params={"endpoint": "https://example.test", "model_name": "gpt-test"},
    )
    sub_scorer = ComponentIdentifier(
        class_name="SelfAskScorer",
        class_module="pyrit.score",
        params={"scorer_type": "float_scale"},
        children={"prompt_target": prompt_target},
    )
    composite = ComponentIdentifier(
        class_name="CompositeScorer",
        class_module="pyrit.score",
        params={"scorer_type": "true_false", "score_aggregator": "AND_"},
        children={"sub_scorers": [sub_scorer]},
    )
    scores = [
        Score(
            score_value="True",
            score_type="true_false",
            scorer_class_identifier=composite,
            message_piece_id=prompt_id,
        ),
        Score(
            score_value="True",
            score_type="true_false",
            scorer_class_identifier=composite,
            message_piece_id=prompt_id,
        ),
    ]

    (await sqlite_instance.add_scores_to_memory_async(scores=scores))

    scorer_rows = sqlite_instance._query_entries(ScorerIdentifierEntry)
    scorers_by_hash = {row.hash: row for row in scorer_rows}
    assert set(scorers_by_hash) == {composite.hash, sub_scorer.hash}
    assert scorers_by_hash[composite.hash].scorer_type == "true_false"
    assert scorers_by_hash[composite.hash].score_aggregator == "AND_"
    assert scorers_by_hash[composite.hash].prompt_target_hash is None
    assert scorers_by_hash[sub_scorer.hash].prompt_target_hash == prompt_target.hash
    assert ComponentIdentifier.model_validate(scorers_by_hash[composite.hash].identifier_json) == composite

    score_rows = sqlite_instance._query_entries(ScoreEntry)
    assert {row.scorer_identifier_hash for row in score_rows} == {composite.hash}

    target_rows = sqlite_instance._query_entries(TargetIdentifierEntry)
    assert [row.hash for row in target_rows] == [prompt_target.hash]
    scorer_edges = sqlite_instance._query_entries(ScorerIdentifierChildEntry)
    assert [(edge.parent_hash, edge.position, edge.child_hash) for edge in scorer_edges] == [
        (composite.hash, 0, sub_scorer.hash)
    ]


async def test_get_prompt_scores_empty_prompt_ids_returns_empty(sqlite_instance: MemoryInterface):
    prompt_id = uuid4()
    piece = MessagePiece(
        id=prompt_id,
        role="user",
        original_value="original prompt text",
        converted_value="Hello, how are you?",
        conversation_id=str(uuid4()),
    )
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=[piece]))

    score = Score(
        score_value=str(0.8),
        score_value_description="High score",
        score_type="float_scale",
        score_category=["test"],
        score_rationale="Test score",
        score_metadata={"test": "metadata"},
        scorer_class_identifier=_test_scorer_id("TestScorer"),
        message_piece_id=prompt_id,
    )
    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    assert (await sqlite_instance.get_prompt_scores_async(prompt_ids=[])) == []


async def test_add_score_duplicate_prompt(sqlite_instance: MemoryInterface):
    # Ensure that scores of duplicate prompts are linked back to the original
    original_id = uuid4()
    conversation_id = str(uuid4())
    pieces = [
        MessagePiece(
            id=original_id,
            role="assistant",
            original_value="original prompt text",
            converted_value="Hello, how are you?",
            conversation_id=conversation_id,
            sequence=0,
        )
    ]
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=pieces))
    (await sqlite_instance.duplicate_conversation_async(conversation_id=conversation_id))
    # Get the duplicated piece (it will have a different conversation_id)
    all_pieces = await sqlite_instance.get_message_pieces_async()
    dupe_piece = [p for p in all_pieces if p.id != original_id][0]
    dupe_id = dupe_piece.id
    assert dupe_id is not None, "Dupe ID should not be None"

    score_id = uuid4()
    # score with message_piece_id as dupe_id
    score = Score(
        id=score_id,
        score_value=str(0.8),
        score_value_description="High score",
        score_type="float_scale",
        score_category=["test"],
        score_rationale="Test score",
        score_metadata={"test": "metadata"},
        scorer_class_identifier=_test_scorer_id("TestScorer"),
        message_piece_id=dupe_id,
        scorable=MessageScorable(message_piece_ids=(dupe_id,)),
    )
    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    assert score.message_piece_id == original_id
    assert score.scorable == MessageScorable(message_piece_ids=(original_id,))
    assert (await sqlite_instance.get_scores_async(score_ids=[str(score_id)]))[0].scorable == score.scorable
    assert (await sqlite_instance.get_prompt_scores_async(prompt_ids=[str(dupe_id)]))[0].id == score_id
    assert (await sqlite_instance.get_prompt_scores_async(prompt_ids=[str(original_id)]))[0].id == score_id


async def test_get_prompt_scores_finds_secondary_message_anchor(sqlite_instance: MemoryInterface):
    first_id = uuid4()
    second_id = uuid4()
    conversation_id = str(uuid4())
    (
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[
                MessagePiece(
                    id=first_id,
                    role="assistant",
                    original_value="first piece",
                    conversation_id=conversation_id,
                    sequence=0,
                ),
                MessagePiece(
                    id=second_id,
                    role="assistant",
                    original_value="second piece",
                    conversation_id=conversation_id,
                    sequence=0,
                ),
            ]
        )
    )
    score = Score(
        score_value="True",
        score_type="true_false",
        scorer_class_identifier=_test_scorer_id(),
        message_piece_id=first_id,
        scorable=MessageScorable(message_piece_ids=(first_id, second_id)),
    )
    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))

    scores = await sqlite_instance.get_prompt_scores_async(prompt_ids=[second_id])

    assert [stored_score.id for stored_score in scores] == [score.id]


async def test_get_scores_by_memory_labels(sqlite_instance: MemoryInterface):
    prompt_id = uuid4()
    conversation_id = str(uuid4())
    pieces = [
        MessagePiece(
            id=prompt_id,
            role="user",
            original_value="original prompt text",
            converted_value="Hello, how are you?",
            sequence=0,
            conversation_id=conversation_id,
        )
    ]
    (await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=pieces))

    score = Score(
        score_value=str(0.8),
        score_value_description="High score",
        score_type="float_scale",
        score_category=["test"],
        score_rationale="Test score",
        score_metadata={"test": "metadata"},
        scorer_class_identifier=_test_scorer_id("TestScorer"),
        message_piece_id=prompt_id,
    )
    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                AttackResult(conversation_id=conversation_id, objective="Test objective", labels={"sample": "label"})
            ]
        )
    )

    # Fetch the score we just added
    with pytest.warns(DeprecationWarning, match=r"get_prompt_scores_async\(labels=\.\.\.\)"):
        db_score = await sqlite_instance.get_prompt_scores_async(labels={"sample": "label"})

    assert len(db_score) == 1
    assert db_score[0].score_value == score.score_value
    assert db_score[0].score_value_description == score.score_value_description
    assert db_score[0].score_type == score.score_type
    assert db_score[0].score_category == score.score_category
    assert db_score[0].score_rationale == score.score_rationale
    assert db_score[0].score_metadata == score.score_metadata
    assert db_score[0].scorer_class_identifier == score.scorer_class_identifier
    assert db_score[0].message_piece_id == prompt_id


async def test_get_seeds_no_filters(sqlite_instance: MemoryInterface):
    seed_prompts = [
        SeedPrompt(value="prompt1", dataset_name="dataset1", data_type="text"),
        SeedPrompt(value="prompt2", dataset_name="dataset2", data_type="text"),
    ]
    await sqlite_instance.add_seeds_to_memory_async(seeds=seed_prompts, added_by="test")

    result = await sqlite_instance.get_seeds_async()
    assert len(result) == 2
    assert result[0].value == "prompt1"
    assert result[1].value == "prompt2"


async def test_get_scores_by_scorer_identifier_filter(
    sqlite_instance: MemoryInterface,
    sample_conversation_entries: Sequence[PromptMemoryEntry],
):
    prompt_id = sample_conversation_entries[0].id
    sqlite_instance._insert_entries(entries=sample_conversation_entries)

    score_a = Score(
        score_value="0.9",
        score_value_description="High",
        score_type="float_scale",
        score_category=["cat_a"],
        score_rationale="Rationale A",
        score_metadata={},
        scorer_class_identifier=_test_scorer_id("ScorerAlpha"),
        message_piece_id=prompt_id,
    )
    score_b = Score(
        score_value="0.1",
        score_value_description="Low",
        score_type="float_scale",
        score_category=["cat_b"],
        score_rationale="Rationale B",
        score_metadata={},
        scorer_class_identifier=_test_scorer_id("ScorerBeta"),
        message_piece_id=prompt_id,
    )

    (await sqlite_instance.add_scores_to_memory_async(scores=[score_a, score_b]))

    # Filter by exact class_name match
    results = await sqlite_instance.get_scores_async(
        identifier_filters=[
            IdentifierFilter(
                identifier_type=IdentifierType.SCORER,
                property_path="$.class_name",
                value="ScorerAlpha",
                partial_match=False,
            )
        ],
    )
    assert len(results) == 1
    assert results[0].score_value == "0.9"

    # Filter by partial class_name match
    results = await sqlite_instance.get_scores_async(
        identifier_filters=[
            IdentifierFilter(
                identifier_type=IdentifierType.SCORER,
                property_path="$.class_name",
                value="Scorer",
                partial_match=True,
            )
        ],
    )
    assert len(results) == 2

    # Filter by hash
    scorer_hash = score_a.scorer_class_identifier.hash
    results = await sqlite_instance.get_scores_async(
        identifier_filters=[
            IdentifierFilter(
                identifier_type=IdentifierType.SCORER,
                property_path="$.hash",
                value=scorer_hash,
                partial_match=False,
            )
        ],
    )
    assert len(results) == 1
    assert results[0].score_value == "0.9"

    # No match
    results = await sqlite_instance.get_scores_async(
        identifier_filters=[
            IdentifierFilter(
                identifier_type=IdentifierType.SCORER,
                property_path="$.class_name",
                value="NonExistent",
                partial_match=False,
            )
        ],
    )
    assert len(results) == 0


async def test_get_scores_by_score_category_matches_array_membership(
    sqlite_instance: MemoryInterface,
    sample_conversation_entries: Sequence[PromptMemoryEntry],
):
    prompt_id = sample_conversation_entries[0].id
    sqlite_instance._insert_entries(entries=sample_conversation_entries)

    def _make_score(*, value: str, categories: list[str]) -> Score:
        return Score(
            score_value=value,
            score_value_description="",
            score_type="float_scale",
            score_category=categories,
            score_rationale="",
            score_metadata={},
            scorer_class_identifier=_test_scorer_id(),
            message_piece_id=prompt_id,
        )

    await sqlite_instance.add_scores_to_memory_async(
        scores=[
            _make_score(value="0.1", categories=["harm"]),
            _make_score(value="0.2", categories=["bias", "harm"]),
            _make_score(value="0.3", categories=["harmful"]),
            _make_score(value="0.4", categories=[]),
        ]
    )

    results = await sqlite_instance.get_scores_async(score_category="harm")
    assert sorted(score.score_value for score in results) == ["0.1", "0.2"]

    results = await sqlite_instance.get_scores_async(score_category="bias")
    assert [score.score_value for score in results] == ["0.2"]

    results = await sqlite_instance.get_scores_async(score_category="har")
    assert results == []


async def test_get_scores_by_score_category(
    sqlite_instance: MemoryInterface,
    sample_conversation_entries: Sequence[PromptMemoryEntry],
):
    prompt_id = sample_conversation_entries[0].id
    sqlite_instance._insert_entries(entries=sample_conversation_entries)

    def make_score(value: str, categories: list[str] | None, score_type: str = "float_scale") -> Score:
        return Score(
            score_value=value,
            score_value_description="",
            score_type=score_type,
            score_category=categories,
            score_rationale="",
            score_metadata={},
            scorer_class_identifier=_test_scorer_id(),
            message_piece_id=prompt_id,
        )

    await sqlite_instance.add_scores_to_memory_async(
        scores=[
            make_score("0.1", ["hate"]),
            make_score("0.2", ["violence", "hate"]),
            make_score("0.3", ["hate_speech"]),
            make_score("0.4", ["HaTe"]),
            make_score("0.5", None),
            make_score("0.6", []),
            make_score("true", ["hate"], score_type="true_false"),
        ]
    )

    async def values_for(category: str | list[str], score_type: str | None = None):
        scores = await sqlite_instance.get_scores_async(score_category=category, score_type=score_type)
        return sorted(score.score_value for score in scores)

    assert await values_for("hate") == ["0.1", "0.2", "0.4", "true"]
    assert await values_for("HATE", score_type="float_scale") == ["0.1", "0.2", "0.4"]
    assert await values_for("violence") == ["0.2"]
    assert await values_for("hate_speech") == ["0.3"]
    assert await values_for("speech") == []
    assert await values_for(["hate", "violence"]) == ["0.2"]
    assert await values_for(["hate"], score_type="float_scale") == ["0.1", "0.2", "0.4"]


async def test_get_scores_without_filters_returns_nothing_and_warns(
    sqlite_instance: MemoryInterface,
    sample_conversation_entries: Sequence[PromptMemoryEntry],
    caplog: pytest.LogCaptureFixture,
):
    prompt_id = sample_conversation_entries[0].id
    sqlite_instance._insert_entries(entries=sample_conversation_entries)
    await sqlite_instance.add_scores_to_memory_async(
        scores=[
            Score(
                score_value="0.5",
                score_value_description="",
                score_type="float_scale",
                score_category=["test"],
                score_rationale="",
                score_metadata={},
                scorer_class_identifier=_test_scorer_id(),
                message_piece_id=prompt_id,
            )
        ]
    )

    with caplog.at_level(logging.WARNING, logger="pyrit.memory.memory_interface"):
        scores = await sqlite_instance.get_scores_async()

    assert scores == []
    assert any("get_scores was called without filters" in record.message for record in caplog.records)


async def test_get_scores_with_a_filter_does_not_warn(
    sqlite_instance: MemoryInterface,
    sample_conversation_entries: Sequence[PromptMemoryEntry],
    caplog: pytest.LogCaptureFixture,
):
    prompt_id = sample_conversation_entries[0].id
    sqlite_instance._insert_entries(entries=sample_conversation_entries)
    await sqlite_instance.add_scores_to_memory_async(
        scores=[
            Score(
                score_value="0.5",
                score_value_description="",
                score_type="float_scale",
                score_category=["test"],
                score_rationale="",
                score_metadata={},
                scorer_class_identifier=_test_scorer_id(),
                message_piece_id=prompt_id,
            )
        ]
    )

    with caplog.at_level(logging.WARNING, logger="pyrit.memory.memory_interface"):
        scores = await sqlite_instance.get_scores_async(score_type="float_scale")

    assert len(scores) == 1
    assert not any("get_scores was called without filters" in record.message for record in caplog.records)
