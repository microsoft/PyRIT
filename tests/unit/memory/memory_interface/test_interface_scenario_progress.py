# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for lightweight scenario progress memory queries."""

import uuid
from datetime import UTC, datetime
from unittest.mock import patch

import pytest
from sqlalchemy import text
from unit.mocks import get_mock_target_identifier, make_scenario_result

import pyrit
from pyrit.exceptions.memory_exception import MemoryDataException
from pyrit.memory import AttackResultKeysetCursor, MemoryInterface
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    ComponentIdentifier,
    Score,
    SeedObjective,
)


def _make_delta_result(
    *,
    scenario_result_id: str,
    attack_result_id: uuid.UUID,
    timestamp: datetime,
    objective: str,
) -> AttackResult:
    seed_group = AttackSeedGroup(seeds=[SeedObjective(value=objective)])
    identifier = AtomicAttackIdentifier.build(
        attack_identifier=ComponentIdentifier(class_name="TestAttack", class_module="tests"),
        seed_group=seed_group,
    )
    return AttackResult(
        attack_result_id=str(attack_result_id),
        conversation_id=f"conversation-{attack_result_id}",
        objective=objective,
        atomic_attack_identifier=identifier,
        outcome=AttackOutcome.SUCCESS,
        execution_time_ms=12,
        timestamp=timestamp,
        attribution_parent_id=scenario_result_id,
        attribution_data={"parent_collection": "attack", "parent_eval_hash": "eval"},
    )


async def test_scenario_progress_deltas_page_equal_timestamps_by_id(
    sqlite_instance: MemoryInterface,
) -> None:
    scenario = make_scenario_result(
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    unrelated = make_scenario_result(
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario, unrelated]))
    timestamp = datetime(2026, 8, 6, tzinfo=UTC)
    first_id = uuid.UUID(int=1)
    second_id = uuid.UUID(int=2)
    rows = [
        _make_delta_result(
            scenario_result_id=str(scenario.id),
            attack_result_id=first_id,
            timestamp=timestamp,
            objective="first",
        ),
        _make_delta_result(
            scenario_result_id=str(scenario.id),
            attack_result_id=second_id,
            timestamp=timestamp,
            objective="second",
        ),
        _make_delta_result(
            scenario_result_id=str(unrelated.id),
            attack_result_id=uuid.UUID(int=3),
            timestamp=timestamp,
            objective="unrelated",
        ),
    ]
    score = Score(
        score_value="true",
        score_type="true_false",
        score_category=["jailbreak"],
        score_rationale="The objective was achieved.",
        scorer_class_identifier=ComponentIdentifier(
            class_name="TestScorer",
            class_module="tests",
        ),
        timestamp=timestamp,
    )
    rows[0].automated_score = score
    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=rows))

    first_page, has_more = await sqlite_instance.get_scenario_attack_result_deltas_async(
        scenario_result_id=str(scenario.id),
        limit=1,
    )
    second_page, second_has_more = await sqlite_instance.get_scenario_attack_result_deltas_async(
        scenario_result_id=str(scenario.id),
        cursor=AttackResultKeysetCursor(
            timestamp=first_page[0].timestamp,
            attack_result_id=first_page[0].attack_result_id,
        ),
        limit=1,
    )

    assert [row.attack_result_id for row in first_page] == [str(first_id)]
    assert first_page[0].conversation_id == f"conversation-{first_id}"
    assert first_page[0].score is not None
    assert first_page[0].score.scorer_name == "TestScorer"
    assert first_page[0].score.score_rationale == "The objective was achieved."
    assert first_page[0].score.score_category == ["jailbreak"]
    assert has_more is True
    assert [row.attack_result_id for row in second_page] == [str(second_id)]
    assert second_has_more is False
    assert second_page[0].atomic_attack_identifier is not None
    source_identifier = AtomicAttackIdentifier.from_component_identifier(rows[1].atomic_attack_identifier)
    assert second_page[0].atomic_attack_identifier.logical_seed_group_id == source_identifier.logical_seed_group_id


async def test_scenario_progress_delta_uses_unknown_for_empty_scorer_identifier(
    sqlite_instance: MemoryInterface,
) -> None:
    scenario = make_scenario_result(
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))
    attack_result = _make_delta_result(
        scenario_result_id=str(scenario.id),
        attack_result_id=uuid.UUID(int=5),
        timestamp=datetime(2026, 8, 6, tzinfo=UTC),
        objective="objective",
    )
    score = Score(
        score_value="true",
        score_type="true_false",
        scorer_class_identifier=None,
    )
    attack_result.automated_score = score
    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))

    deltas, has_more = await sqlite_instance.get_scenario_attack_result_deltas_async(
        scenario_result_id=str(scenario.id),
        limit=1,
    )

    assert has_more is False
    assert deltas[0].score is not None
    assert deltas[0].score.scorer_name == "Unknown"
    assert deltas[0].score.score_category == []


async def _add_scored_delta_async(
    sqlite_instance: MemoryInterface, *, scorer: ComponentIdentifier, attack_result_id: uuid.UUID
) -> str:
    """Store a scenario with one attack result scored by ``scorer``, and return the scenario result id."""
    scenario = make_scenario_result(
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))
    attack_result = _make_delta_result(
        scenario_result_id=str(scenario.id),
        attack_result_id=attack_result_id,
        timestamp=datetime(2026, 8, 6, tzinfo=UTC),
        objective="objective",
    )
    score = Score(score_value="true", score_type="true_false", scorer_class_identifier=scorer)
    attack_result.automated_score = score
    (await sqlite_instance.add_scores_to_memory_async(scores=[score]))
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack_result]))
    return str(scenario.id)


async def test_scenario_progress_delta_rejects_an_unreadable_legacy_scorer_row(
    sqlite_instance: MemoryInterface,
) -> None:
    scorer = ComponentIdentifier(class_name="TestScorer", class_module="tests")
    scenario_result_id = await _add_scored_delta_async(
        sqlite_instance, scorer=scorer, attack_result_id=uuid.UUID(int=7)
    )
    # The b8e2d4f6a0c3 upgrade keeps an unreadable legacy scorer in a row holding only the sentinel key.
    with sqlite_instance.engine.begin() as connection:
        connection.execute(
            text(
                'UPDATE "ScorerIdentifiers" SET identifier_json = :document, class_name = NULL, class_module = NULL '
                "WHERE hash = :hash"
            ),
            {"document": '{"__pyrit_legacy_unsupported_identifier__": "not-json"}', "hash": scorer.hash},
        )

    with pytest.raises(
        MemoryDataException, match=f"links scorer identifier {scorer.hash}, but that ScorerIdentifiers row holds"
    ):
        await sqlite_instance.get_scenario_attack_result_deltas_async(scenario_result_id=scenario_result_id, limit=1)


async def test_scenario_progress_delta_rejects_a_missing_scorer_identifier_row(
    sqlite_instance: MemoryInterface,
) -> None:
    scorer = ComponentIdentifier(class_name="TestScorer", class_module="tests")
    scenario_result_id = await _add_scored_delta_async(
        sqlite_instance, scorer=scorer, attack_result_id=uuid.UUID(int=6)
    )
    with sqlite_instance.engine.begin() as connection:
        connection.execute(text('DELETE FROM "ScorerIdentifiers" WHERE hash = :hash'), {"hash": scorer.hash})

    with pytest.raises(
        MemoryDataException, match=f"links scorer identifier {scorer.hash}, but that ScorerIdentifiers row is"
    ):
        await sqlite_instance.get_scenario_attack_result_deltas_async(scenario_result_id=scenario_result_id, limit=1)


async def test_scenario_result_header_does_not_hydrate_attack_results(
    sqlite_instance: MemoryInterface,
) -> None:
    scenario = make_scenario_result(
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                _make_delta_result(
                    scenario_result_id=str(scenario.id),
                    attack_result_id=uuid.UUID(int=4),
                    timestamp=datetime(2026, 8, 6, tzinfo=UTC),
                    objective="objective",
                )
            ]
        )
    )

    header = await sqlite_instance.get_scenario_result_header_async(scenario_result_id=str(scenario.id))

    assert header is not None
    assert header.attack_results == {}


async def test_scenario_progress_projections_carry_the_version_that_wrote_each_result(
    sqlite_instance: MemoryInterface,
) -> None:
    scenario = make_scenario_result(
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))
    older, newer = (
        _make_delta_result(
            scenario_result_id=str(scenario.id),
            attack_result_id=uuid.UUID(int=index),
            timestamp=datetime(2026, 8, 6, index, tzinfo=UTC),
            objective="objective",
        )
        for index in (1, 2)
    )
    # Identifier rows exclude the version from their hash, so an older release stores the row both results link.
    assert older.atomic_attack_identifier is not None
    older.atomic_attack_identifier = older.atomic_attack_identifier.model_copy(update={"pyrit_version": "1.0.0"})
    with patch("pyrit.__version__", "1.0.0"):
        (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[older]))
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[newer]))

    deltas, _ = await sqlite_instance.get_scenario_attack_result_deltas_async(scenario_result_id=str(scenario.id))
    summaries, _ = await sqlite_instance.get_scenario_recount_summaries_async(scenario_result_id=str(scenario.id))
    results = await sqlite_instance.get_attack_results_async(
        attack_result_ids=[older.attack_result_id, newer.attack_result_id]
    )

    loaded_versions = {
        result.attack_result_id: result.atomic_attack_identifier.pyrit_version
        for result in results
        if result.atomic_attack_identifier is not None
    }
    assert loaded_versions == {older.attack_result_id: "1.0.0", newer.attack_result_id: pyrit.__version__}
    for projections in (deltas, summaries):
        assert {
            projection.attack_result_id: projection.atomic_attack_identifier.pyrit_version
            for projection in projections
            if projection.atomic_attack_identifier is not None
        } == loaded_versions
