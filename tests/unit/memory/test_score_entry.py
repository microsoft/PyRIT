# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from pyrit.memory import CentralMemory
from pyrit.memory.memory_models import ScoreEntry
from pyrit.models import ComponentIdentifier, MatchesObjective, Score, ScoringExpectation


async def _stored_entry(score: Score) -> ScoreEntry:
    """Persist a score and load its entry back, with the linked scorer identifier row."""
    memory = CentralMemory.get_memory_instance()
    await memory.add_scores_to_memory_async(scores=[score])
    (entry,) = await memory._run_database_operation_async(
        memory._query_entries, ScoreEntry, conditions=ScoreEntry.id == score.id
    )
    return entry


@pytest.mark.usefixtures("patch_central_database")
class TestScoreEntryRoundtrip:
    """Tests for ScoreEntry roundtrip with nested scorer identifiers."""

    def test_score_entry_revalidates_mutated_score(self):
        score = Score(score_value="True", score_type="true_false")
        with pytest.warns(DeprecationWarning, match="Score.set_value"):
            score.score_value = None

        with pytest.raises(ValueError, match="complete score requires a score_value"):
            ScoreEntry(entry=score)

    async def test_score_entry_roundtrip_simple_identifier(self):
        """Test that a Score with a simple ComponentIdentifier can be stored and retrieved."""
        scorer_identifier = ComponentIdentifier(
            class_name="SelfAskScorer",
            class_module="pyrit.score",
        )

        message_piece_id = uuid.uuid4()
        original_score = Score(
            score_value="0.85",
            score_value_description="High confidence",
            score_type="float_scale",
            score_category=["test"],
            score_rationale="Test rationale",
            score_metadata={"key": "value"},
            scorer_class_identifier=scorer_identifier,
            message_piece_id=message_piece_id,
            objective="test objective",
        )

        score_entry = await _stored_entry(original_score)

        # Get score back
        retrieved_score = score_entry.get_score()

        # Verify the identifier is preserved as ComponentIdentifier
        assert isinstance(retrieved_score.scorer_class_identifier, ComponentIdentifier)
        assert retrieved_score.scorer_class_identifier.class_name == "SelfAskScorer"
        assert retrieved_score.scorer_class_identifier.class_module == "pyrit.score"

    async def test_score_entry_roundtrip_with_nested_children(self):
        """Test roundtrip with nested ComponentIdentifier (composite scorer with children)."""
        inner_scorer = ComponentIdentifier(
            class_name="SelfAskScorer",
            class_module="pyrit.score",
        )

        outer_scorer = ComponentIdentifier(
            class_name="FloatScaleThresholdScorer",
            class_module="pyrit.score",
            children={"sub_scorers": [inner_scorer]},
        )

        message_piece_id = uuid.uuid4()
        original_score = Score(
            score_value="0.85",
            score_value_description="High confidence",
            score_type="float_scale",
            score_category=["test"],
            score_rationale="Test rationale",
            score_metadata={"key": "value"},
            scorer_class_identifier=outer_scorer,
            message_piece_id=message_piece_id,
            objective="test objective",
        )

        score_entry = await _stored_entry(original_score)

        # The entry links the identifier row instead of storing the identifier
        assert score_entry.scorer_identifier_hash == outer_scorer.hash

        # Get score back
        retrieved_score = score_entry.get_score()

        # Verify the ComponentIdentifier is reconstructed with nested children
        assert isinstance(retrieved_score.scorer_class_identifier, ComponentIdentifier)
        assert retrieved_score.scorer_class_identifier.class_name == "FloatScaleThresholdScorer"
        assert "sub_scorers" in retrieved_score.scorer_class_identifier.children
        sub_scorers = retrieved_score.scorer_class_identifier.children["sub_scorers"]
        assert isinstance(sub_scorers, list)
        assert len(sub_scorers) == 1
        assert sub_scorers[0].class_name == "SelfAskScorer"

    async def test_score_entry_roundtrip_with_multiple_children(self):
        """Test roundtrip with multiple children (composite scorer with multiple scorers)."""
        scorer_a = ComponentIdentifier(
            class_name="ScorerA",
            class_module="pyrit.score",
        )

        scorer_b = ComponentIdentifier(
            class_name="ScorerB",
            class_module="pyrit.score",
        )

        composite_scorer = ComponentIdentifier(
            class_name="TrueFalseCompositeScorer",
            class_module="pyrit.score",
            children={"sub_scorers": [scorer_a, scorer_b]},
        )

        message_piece_id = uuid.uuid4()
        original_score = Score(
            score_value="True",
            score_value_description="Composite result",
            score_type="true_false",
            score_category=["test"],
            score_rationale="Test rationale",
            score_metadata={"key": "value"},
            scorer_class_identifier=composite_scorer,
            message_piece_id=message_piece_id,
            objective="test objective",
        )

        score_entry = await _stored_entry(original_score)

        # Get score back
        retrieved_score = score_entry.get_score()

        # Verify the list structure is preserved
        assert isinstance(retrieved_score.scorer_class_identifier, ComponentIdentifier)
        assert "sub_scorers" in retrieved_score.scorer_class_identifier.children
        sub_scorers = retrieved_score.scorer_class_identifier.children["sub_scorers"]
        assert isinstance(sub_scorers, list)
        assert len(sub_scorers) == 2
        assert sub_scorers[0].class_name == "ScorerA"
        assert sub_scorers[1].class_name == "ScorerB"

    async def test_score_entry_to_dict(self):
        """Test that to_dict includes all fields correctly."""
        scorer_identifier = ComponentIdentifier(
            class_name="TestScorer",
            class_module="pyrit.score",
        )

        message_piece_id = uuid.uuid4()
        score = Score(
            score_value="0.5",
            score_value_description="Medium",
            score_type="float_scale",
            score_category=["cat1"],
            score_rationale="Rationale",
            score_metadata={"meta": "data"},
            scorer_class_identifier=scorer_identifier,
            message_piece_id=message_piece_id,
            objective="objective",
        )

        result = (await _stored_entry(score)).to_dict()

        assert result["score_value"] == "0.5"
        assert result["score_type"] == "float_scale"
        # to_dict returns the dict representation
        assert result["scorer_class_identifier"][ComponentIdentifier.KEY_CLASS_NAME] == "TestScorer"
        assert result["objective"] == "objective"

    async def test_score_entry_to_dict_exports_each_score_own_stamps(self):
        """Scores that share one scorer identifier row each export their own eval hash and PyRIT version."""
        scorer = ComponentIdentifier(class_name="TestScorer", class_module="pyrit.score")
        first, second = (
            Score(score_value="true", score_type="true_false", scorer_class_identifier=scorer, message_piece_id=uid)
            for uid in (uuid.uuid4(), uuid.uuid4())
        )
        memory = CentralMemory.get_memory_instance()
        await memory.add_scores_to_memory_async(scores=[first, second])
        with Session(memory.engine) as session:
            older = session.get(ScoreEntry, second.id)
            older.scorer_eval_hash = "b" * 64
            older.pyrit_version = "1.0.0"
            session.commit()

        entries = {
            entry.id: entry
            for entry in (
                await memory._run_database_operation_async(
                    memory._query_entries, ScoreEntry, conditions=ScoreEntry.id.in_([first.id, second.id])
                )
            )
        }
        shared_row = dict(entries[first.id].scorer_identifier_entry.identifier_json)
        exported = {score_id: entry.to_dict()["scorer_class_identifier"] for score_id, entry in entries.items()}

        assert exported[first.id]["hash"] == exported[second.id]["hash"] == scorer.hash
        assert (exported[first.id]["eval_hash"], exported[first.id]["pyrit_version"]) == (
            entries[first.id].scorer_eval_hash,
            entries[first.id].pyrit_version,
        )
        assert (exported[second.id]["eval_hash"], exported[second.id]["pyrit_version"]) == ("b" * 64, "1.0.0")
        assert entries[first.id].scorer_identifier_entry.identifier_json == shared_row

    async def test_score_entry_roundtrip_scored_expectation_with_conditions(self):
        """A ScoreEntry preserves the full versioned expectation, including typed conditions."""
        expectation = ScoringExpectation(objective="obj", conditions=(MatchesObjective(),))
        score = Score(
            score_value="true",
            score_type="true_false",
            scorer_class_identifier=ComponentIdentifier(class_name="X", class_module="pyrit.score"),
            message_piece_id=uuid.uuid4(),
            scored_expectation=expectation,
        )

        entry = ScoreEntry(entry=score)

        assert entry.scored_expectation == {
            "schema_version": 1,
            "objective": "obj",
            "conditions": [{"condition_type": "matches_objective"}],
        }
        retrieved = (await _stored_entry(score)).get_score()
        assert retrieved.scored_expectation == expectation
        assert retrieved.objective == "obj"

    async def test_score_entry_without_expectation_roundtrips_as_none(self):
        """A score with no expectation stores and restores a NULL scored_expectation."""
        score = Score(
            score_value="true",
            score_type="true_false",
            scorer_class_identifier=ComponentIdentifier(class_name="X", class_module="pyrit.score"),
            message_piece_id=uuid.uuid4(),
        )

        entry = ScoreEntry(entry=score)

        assert entry.scored_expectation is None
        stored = await _stored_entry(score)
        assert stored.get_score().scored_expectation is None
        assert stored.to_dict()["objective"] is None

    @pytest.mark.parametrize("stored_expectation", [{}, []])
    def test_score_entry_rejects_falsey_malformed_expectation(self, stored_expectation: Any):
        """Any non-NULL stored expectation must pass strict schema validation."""
        entry = ScoreEntry(entry=Score(score_value="true", score_type="true_false"))
        entry.scored_expectation = stored_expectation

        with pytest.raises(ValidationError, match="requires an explicit schema_version"):
            entry.get_score()

    async def test_score_entry_to_dict_derives_objective_from_expectation(self):
        """to_dict emits both the stored expectation and the derived objective view."""
        score = Score(
            score_value="true",
            score_type="true_false",
            scorer_class_identifier=ComponentIdentifier(class_name="X", class_module="pyrit.score"),
            message_piece_id=uuid.uuid4(),
            objective="derived-obj",
        )

        result = (await _stored_entry(score)).to_dict()

        assert result["objective"] == "derived-obj"
        assert result["scored_expectation"]["objective"] == "derived-obj"

    def test_score_to_dict_serializes_scorer_identifier(self):
        """Test that Score.model_dump() properly serializes the ComponentIdentifier."""
        scorer_identifier = ComponentIdentifier(
            class_name="TestScorer",
            class_module="pyrit.score",
        )

        message_piece_id = uuid.uuid4()
        score = Score(
            score_value="0.5",
            score_value_description="Medium",
            score_type="float_scale",
            score_category=["cat1"],
            score_rationale="Rationale",
            score_metadata={"meta": "data"},
            scorer_class_identifier=scorer_identifier,
            message_piece_id=message_piece_id,
            objective="objective",
        )

        result = score.model_dump(mode="json")

        # model_dump should serialize ComponentIdentifier to dict
        assert isinstance(result["scorer_class_identifier"], dict)
        assert result["scorer_class_identifier"][ComponentIdentifier.KEY_CLASS_NAME] == "TestScorer"
