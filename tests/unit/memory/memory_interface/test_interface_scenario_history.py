# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for lightweight scenario-history memory queries."""

import json
import threading
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import and_, select, text
from sqlalchemy.dialects import mssql, sqlite
from sqlalchemy.engine import Dialect
from sqlalchemy.orm import Session
from unit.mocks import get_mock_target_identifier, make_scenario_result, run_memory_session_async

from pyrit.common.utils import to_sha256
from pyrit.memory import AttackResultEntry, AzureSQLMemory, MemoryInterface, ScenarioHistoryKeysetCursor, SQLiteMemory
from pyrit.memory._scenario_history import _ScenarioHistoryQueries
from pyrit.memory._scenario_history_aggregation import count_scenario_history
from pyrit.memory.memory_models import ConversationEntry, ScenarioResultEntry
from pyrit.models import (
    SCENARIO_CONVERSATIONS_METADATA_KEY,
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    Conversation,
    Finding,
    FindingEvidence,
    Operation,
    OperationScenario,
    ScenarioActiveConversation,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanSeedGroup,
    ScenarioRunState,
)


class _LegacyScenarioLabelMemory(SQLiteMemory):
    """Concrete backend retaining the pre-history single-value label hook."""

    _get_scenario_result_labels_condition = MemoryInterface._get_scenario_result_labels_condition

    def _get_scenario_result_label_condition(self, *, labels: dict[str, str]) -> Any:
        conditions = []
        for key, value in labels.items():
            conditions.append(
                text("json_extract(labels, :scenario_label_path_0) = :scenario_label_value_0").bindparams(
                    scenario_label_path_0=f'$."{key}"',
                    scenario_label_value_0=value,
                )
            )
        return and_(*conditions)


@pytest.mark.parametrize(
    ("method_name", "kwargs"),
    [
        ("_get_scenario_registry_name_condition", {"scenario_names": ["test.scenario"]}),
        ("_get_scenario_history_plan_expressions", {}),
        ("_get_scenario_attempt_unit_expressions", {}),
    ],
)
def test_scenario_history_dialect_hooks_are_optional_until_used(
    method_name: str,
    kwargs: dict[str, object],
) -> None:
    assert method_name not in MemoryInterface.__abstractmethods__

    with pytest.raises(NotImplementedError, match=method_name):
        getattr(MemoryInterface, method_name)(MagicMock(), **kwargs)


def _make_scenario(
    *,
    result_id: uuid.UUID,
    timestamp: datetime,
    name: str,
    state: ScenarioRunState,
    labels: dict[str, str],
    registry_name: str | None = None,
    completion_time: datetime | None = None,
):
    metadata = {}
    if registry_name:
        metadata[SCENARIO_RUN_PLAN_METADATA_KEY] = ScenarioRunPlan(
            scenario_registry_name=registry_name,
            atomic_groups=[
                ScenarioRunPlanAtomicGroup(
                    id="group-1",
                    atomic_attack_name="attack",
                    display_group="Attack",
                    technique_eval_hash="eval-1",
                    seed_group_ids=["seed-1"],
                )
            ],
            seed_groups=[
                ScenarioRunPlanSeedGroup(
                    id="seed-1",
                    objective_sha256="objective-hash",
                    objective="objective",
                )
            ],
        ).model_dump(mode="json", exclude_none=True)
    return make_scenario_result(
        id=result_id,
        scenario_name=name,
        scenario_run_state=state,
        labels=labels,
        creation_time=timestamp,
        completion_time=(completion_time if completion_time is not None else timestamp + timedelta(minutes=1)),
        metadata=metadata,
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )


async def test_history_page_projects_recorded_objective_scorer(sqlite_instance: MemoryInterface) -> None:
    scorer = ComponentIdentifier(class_name="SelfAskRefusalScorer", class_module="tests")
    scenario = make_scenario_result(
        id=uuid.UUID(int=7),
        scenario_name="Scored",
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
        objective_scorer_identifier=scorer,
    )
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario])

    page, _, _ = await sqlite_instance.get_scenario_run_history_page_async(limit=1)

    assert page[0].objective_scorer_identifier is not None
    assert ComponentIdentifier.model_validate(page[0].objective_scorer_identifier).hash == scorer.hash


async def test_history_pages_descending_equal_timestamps_by_id(sqlite_instance: MemoryInterface) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    scenarios = [
        _make_scenario(
            result_id=uuid.UUID(int=value),
            timestamp=timestamp,
            name=f"Scenario{value}",
            state=ScenarioRunState.COMPLETED,
            labels={},
        )
        for value in (1, 2, 3)
    ]
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=scenarios))
    entries = sqlite_instance._query_entries(ScenarioResultEntry)
    for entry in entries:
        entry.timestamp = timestamp
        sqlite_instance._update_entry(entry)

    first_page, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(limit=2)
    second_page, _, second_has_more = await sqlite_instance.get_scenario_run_history_page_async(
        cursor=ScenarioHistoryKeysetCursor(
            timestamp=first_page[-1].created_at,
            scenario_result_id=first_page[-1].scenario_result_id,
        ),
        limit=2,
    )

    assert [row.scenario_result_id for row in first_page] == [str(uuid.UUID(int=3)), str(uuid.UUID(int=2))]
    assert has_more is True
    assert [row.scenario_result_id for row in second_page] == [str(uuid.UUID(int=1))]
    assert second_has_more is False


async def test_activity_history_orders_persisted_attempts_before_limit(sqlite_instance: MemoryInterface) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    long_running = _make_scenario(
        result_id=uuid.UUID(int=1),
        timestamp=timestamp,
        name="LongRunning",
        state=ScenarioRunState.IN_PROGRESS,
        labels={},
        registry_name="registered.scenario",
    )
    newer_runs = [
        _make_scenario(
            result_id=uuid.UUID(int=index + 1),
            timestamp=timestamp + timedelta(days=index),
            name=f"Newer{index}",
            state=ScenarioRunState.IN_PROGRESS,
            labels={},
        )
        for index in range(1, 6)
    ]
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[long_running, *newer_runs])
    latest_attempt = timestamp + timedelta(days=10)
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            AttackResult(
                attack_result_id=str(uuid.UUID(int=100)),
                conversation_id=str(uuid.UUID(int=200)),
                objective="unmatched objective",
                outcome=AttackOutcome.UNDETERMINED,
                execution_time_ms=1,
                timestamp=latest_attempt,
                attribution_parent_id=str(long_running.id),
                attribution_data={
                    "parent_collection": "attack",
                    "parent_eval_hash": "eval-1",
                    "seed_group_id": "unplanned-seed",
                },
            ),
            AttackResult(
                attack_result_id=str(uuid.UUID(int=101)),
                conversation_id=str(uuid.UUID(int=201)),
                objective="unlinked activity",
                outcome=AttackOutcome.UNDETERMINED,
                execution_time_ms=1,
                timestamp=timestamp + timedelta(days=20),
                attribution_parent_id=None,
            ),
        ]
    )

    page, aggregates, has_more = await sqlite_instance.get_scenario_run_history_page_async(limit=5, sort_by="activity")

    assert [record.scenario_result_id for record in page] == [
        str(long_running.id),
        *(str(run.id) for run in reversed(newer_runs[1:])),
    ]
    assert aggregates[str(long_running.id)].latest_attempt_timestamp == latest_attempt
    assert aggregates[str(long_running.id)].unit_count == 0
    assert has_more is True
    next_page, _, next_has_more = await sqlite_instance.get_scenario_run_history_page_async(
        limit=5,
        sort_by="activity",
        cursor=ScenarioHistoryKeysetCursor(
            timestamp=page[-1].created_at,
            scenario_result_id=page[-1].scenario_result_id,
        ),
    )
    assert [record.scenario_result_id for record in next_page] == [str(newer_runs[0].id)]
    assert next_has_more is False

    default_page, _, _ = await sqlite_instance.get_scenario_run_history_page_async(limit=5)
    assert str(long_running.id) not in [record.scenario_result_id for record in default_page]


async def test_activity_history_paginates_from_activity_timestamp_at_boundary(
    sqlite_instance: MemoryInterface,
) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    scenarios = [
        _make_scenario(
            result_id=uuid.UUID(int=index),
            timestamp=timestamp + timedelta(days=index - 1),
            name=f"Scenario{index}",
            state=ScenarioRunState.IN_PROGRESS,
            labels={},
        )
        for index in (1, 2, 3)
    ]
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=scenarios)
    activity_timestamps = {
        scenarios[1].id: timestamp + timedelta(days=8),
        scenarios[2].id: timestamp + timedelta(days=10),
    }
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            AttackResult(
                attack_result_id=str(uuid.UUID(int=100 + index)),
                conversation_id=str(uuid.UUID(int=200 + index)),
                objective=f"objective-{index}",
                outcome=AttackOutcome.UNDETERMINED,
                execution_time_ms=1,
                timestamp=activity_timestamp,
                attribution_parent_id=str(scenario_id),
            )
            for index, (scenario_id, activity_timestamp) in enumerate(activity_timestamps.items())
        ]
    )

    first_page, first_aggregates, has_more = await sqlite_instance.get_scenario_run_history_page_async(
        limit=2,
        sort_by="activity",
    )
    boundary = first_page[-1]
    boundary_activity = first_aggregates[boundary.scenario_result_id].latest_attempt_timestamp
    assert boundary_activity is not None
    assert boundary_activity != boundary.created_at

    second_page, _, second_has_more = await sqlite_instance.get_scenario_run_history_page_async(
        cursor=ScenarioHistoryKeysetCursor(
            timestamp=boundary_activity,
            scenario_result_id=boundary.scenario_result_id,
        ),
        limit=2,
        sort_by="activity",
    )
    page_ids = [record.scenario_result_id for record in [*first_page, *second_page]]

    assert has_more is True
    assert second_has_more is False
    assert page_ids == [str(uuid.UUID(int=value)) for value in (3, 2, 1)]
    assert len(page_ids) == len(set(page_ids))


async def test_terminal_completion_controls_activity_history_order(sqlite_instance: MemoryInterface) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    completed = _make_scenario(
        result_id=uuid.UUID(int=1),
        timestamp=timestamp,
        name="Completed",
        state=ScenarioRunState.COMPLETED,
        labels={},
        completion_time=timestamp + timedelta(days=10),
    )
    newer_runs = [
        _make_scenario(
            result_id=uuid.UUID(int=index + 1),
            timestamp=timestamp + timedelta(days=index),
            name=f"Newer{index}",
            state=ScenarioRunState.IN_PROGRESS,
            labels={},
        )
        for index in range(1, 6)
    ]
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[completed, *newer_runs])

    page, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(limit=5, sort_by="activity")

    assert [record.scenario_result_id for record in page] == [
        str(completed.id),
        *(str(run.id) for run in reversed(newer_runs[1:])),
    ]
    assert has_more is True


async def test_activity_history_pages_equal_timestamps_by_id(sqlite_instance: MemoryInterface) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    scenarios = [
        _make_scenario(
            result_id=uuid.UUID(int=value),
            timestamp=timestamp,
            name=f"Scenario{value}",
            state=ScenarioRunState.IN_PROGRESS,
            labels={},
        )
        for value in (1, 2, 3)
    ]
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=scenarios)

    first_page, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(limit=2, sort_by="activity")
    second_page, _, second_has_more = await sqlite_instance.get_scenario_run_history_page_async(
        cursor=ScenarioHistoryKeysetCursor(
            timestamp=first_page[-1].created_at,
            scenario_result_id=first_page[-1].scenario_result_id,
        ),
        limit=2,
        sort_by="activity",
    )

    assert [row.scenario_result_id for row in first_page] == [str(uuid.UUID(int=3)), str(uuid.UUID(int=2))]
    assert has_more is True
    assert [row.scenario_result_id for row in second_page] == [str(uuid.UUID(int=1))]
    assert second_has_more is False


async def test_history_id_lookup_matches_stored_runs_before_pagination(sqlite_instance: MemoryInterface) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    scenarios = [
        _make_scenario(
            result_id=uuid.UUID(int=index + 10),
            timestamp=timestamp + timedelta(minutes=index),
            name=f"Scenario{index}",
            state=ScenarioRunState.COMPLETED,
            labels={"operator": "alice" if index == 0 else "bob"},
        )
        for index in range(3)
    ]
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=scenarios)
    attacks = [
        AttackResult(
            attack_result_id=str(uuid.UUID(int=index + 100)),
            conversation_id=str(uuid.UUID(int=index + 200)),
            objective="objective",
            outcome=AttackOutcome.FAILURE,
            execution_time_ms=1,
            timestamp=timestamp,
            attribution_parent_id=str(scenarios[index % 2].id),
            attribution_data={"parent_collection": "attack"},
        )
        for index in range(3)
    ]
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=attacks)
    related_id = uuid.UUID(int=300)
    with sqlite_instance._get_session() as session:
        session.add(
            ConversationEntry(
                conversation=Conversation(
                    conversation_id=str(related_id),
                    attack_result_id=attacks[0].attack_result_id,
                )
            )
        )
        session.commit()
    operation = await sqlite_instance.add_operation_async(Operation(name="History lookup"))
    finding = await sqlite_instance.add_finding_async(
        finding=Finding(
            operation_id=operation.id,
            title="Stored finding",
            severity="low",
        )
    )
    for attack in attacks:
        await sqlite_instance.add_finding_evidence_async(
            evidence=FindingEvidence(
                finding_id=finding.id,
                attack_result_id=uuid.UUID(attack.attack_result_id),
            )
        )

    unfiltered, _, _ = await sqlite_instance.get_scenario_run_history_page_async(limit=1)
    assert unfiltered[0].scenario_result_id == str(scenarios[2].id)
    for reference_id in (
        scenarios[0].id,
        uuid.UUID(attacks[0].attack_result_id),
        uuid.UUID(attacks[0].conversation_id),
        related_id,
    ):
        records, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(reference_id=reference_id)
        assert [record.scenario_result_id for record in records] == [str(scenarios[0].id)]
        assert not has_more
    first, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(reference_id=finding.id, limit=1)
    assert [record.scenario_result_id for record in first] == [str(scenarios[1].id)]
    assert has_more
    second, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(
        reference_id=finding.id,
        limit=1,
        cursor=ScenarioHistoryKeysetCursor(
            timestamp=first[0].created_at,
            scenario_result_id=first[0].scenario_result_id,
        ),
    )
    assert [record.scenario_result_id for record in second] == [str(scenarios[0].id)]
    assert not has_more
    filtered, _, _ = await sqlite_instance.get_scenario_run_history_page_async(
        reference_id=finding.id,
        labels={"operator": "alice"},
    )
    assert [record.scenario_result_id for record in filtered] == [str(scenarios[0].id)]
    unknown, _, _ = await sqlite_instance.get_scenario_run_history_page_async(reference_id=uuid.uuid4())
    assert unknown == []


@pytest.mark.parametrize("state", [ScenarioRunState.CANCELLED, ScenarioRunState.COMPLETED])
async def test_history_id_lookup_matches_verified_interrupted_conversations(
    *, sqlite_instance: MemoryInterface, state: ScenarioRunState
) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    conversation_id, attack_id = uuid.uuid4(), uuid.uuid4()
    recorded = ScenarioActiveConversation(
        attack_result_id=str(attack_id),
        conversation_id=str(conversation_id),
        atomic_attack_name="attack",
        objective="objective",
        started_at=timestamp,
    ).model_dump(mode="json")
    scenarios = [
        _make_scenario(
            result_id=uuid.UUID(int=index + 10),
            timestamp=timestamp + timedelta(minutes=index),
            name=f"Scenario{index}",
            state=state,
            labels={"operator": "alice" if index == 0 else "bob"},
            registry_name="stored.scenario",
        )
        for index in range(3)
    ]
    scenarios[0].metadata[SCENARIO_CONVERSATIONS_METADATA_KEY] = [recorded, recorded]
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=scenarios)
    await sqlite_instance.add_conversation_to_memory_async(
        conversation=Conversation(conversation_id=str(conversation_id), attack_result_id=str(attack_id))
    )

    for reference_id in (conversation_id, attack_id):
        records, aggregates, has_more = await sqlite_instance.get_scenario_run_history_page_async(
            reference_id=reference_id, limit=1
        )
        assert [record.scenario_result_id for record in records] == [str(scenarios[0].id)]
        assert not has_more
        assert aggregates[str(scenarios[0].id)].unit_count == 0
        assert await sqlite_instance.get_attack_results_async(scenario_result_id=str(scenarios[0].id)) == []
        excluded, _, _ = await sqlite_instance.get_scenario_run_history_page_async(
            reference_id=reference_id, labels={"operator": "bob"}
        )
        assert excluded == []


@pytest.mark.parametrize(
    "invalid",
    [
        "labels-only",
        "non-array",
        "non-object",
        "wrong-attack",
        "wrong-conversation",
        "missing-conversation",
        "unowned-conversation",
        "persisted-other-owner",
    ],
)
async def test_history_id_lookup_rejects_unverified_interrupted_attribution(
    *, sqlite_instance: MemoryInterface, invalid: str
) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    conversation_id, attack_id = uuid.uuid4(), uuid.uuid4()
    recorded = ScenarioActiveConversation(
        attack_result_id=str(attack_id),
        conversation_id=str(conversation_id),
        atomic_attack_name="attack",
        objective="objective",
        started_at=timestamp,
    ).model_dump(mode="json")
    scenarios = [
        _make_scenario(
            result_id=uuid.UUID(int=index + 10),
            timestamp=timestamp,
            name=f"Scenario{index}",
            state=ScenarioRunState.CANCELLED,
            labels={
                "operator": str(index),
                "conversation_id": str(conversation_id),
                "attack_result_id": str(attack_id),
            },
        )
        for index in range(2)
    ]
    records: object = [recorded]
    if invalid == "labels-only":
        records = []
    elif invalid == "non-array":
        records = recorded
    elif invalid == "non-object":
        records = ["invalid", 5, None, [recorded]]
    elif invalid == "wrong-attack":
        recorded["attack_result_id"] = str(uuid.uuid4())
    elif invalid == "wrong-conversation":
        recorded["conversation_id"] = str(uuid.uuid4())
    scenarios[0].metadata[SCENARIO_CONVERSATIONS_METADATA_KEY] = records
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=scenarios)
    if invalid != "missing-conversation":
        await sqlite_instance.add_conversation_to_memory_async(
            conversation=Conversation(
                conversation_id=str(conversation_id),
                attack_result_id=None if invalid == "unowned-conversation" else str(attack_id),
            )
        )
    expected: list[str] = []
    if invalid == "persisted-other-owner":
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                AttackResult(
                    attack_result_id=str(attack_id),
                    conversation_id=str(conversation_id),
                    objective="objective",
                    outcome=AttackOutcome.FAILURE,
                    execution_time_ms=1,
                    timestamp=timestamp,
                    attribution_parent_id=str(scenarios[1].id),
                )
            ]
        )
        expected = [str(scenarios[1].id)]

    for reference_id in (conversation_id, attack_id):
        page, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(reference_id=reference_id)
        assert [record.scenario_result_id for record in page] == expected
        assert not has_more
        excluded, _, _ = await sqlite_instance.get_scenario_run_history_page_async(
            reference_id=reference_id, labels={"operator": "0"}
        )
        assert excluded == []


@pytest.mark.parametrize("dialect_name", ["sqlite", "mssql"])
def test_recorded_history_lookup_compiles_correlated_verified_read(dialect_name: str) -> None:
    reference_id = uuid.uuid4()
    statement = select(ScenarioResultEntry.id).where(_ScenarioHistoryQueries._recorded_conversation_match(reference_id))
    dialect = sqlite.dialect() if dialect_name == "sqlite" else mssql.dialect()
    compiled = statement.compile(dialect=dialect, compile_kwargs={"literal_binds": True})
    sql = str(compiled)
    assert str(reference_id) in sql
    assert SCENARIO_CONVERSATIONS_METADATA_KEY in sql
    assert ("json_each(" if dialect_name == "sqlite" else "OPENJSON(") in sql
    scenario_table = 'FROM "ScenarioResultEntries"' if dialect_name == "sqlite" else "FROM [ScenarioResultEntries]"
    assert sql.count(scenario_table) == 1
    assert "NOT (EXISTS" in sql


async def test_history_id_lookup_matches_legacy_pruned_conversation_before_pagination_async(
    sqlite_instance: MemoryInterface,
) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    pruned_id = uuid.uuid4()
    scenarios = [
        _make_scenario(
            result_id=uuid.uuid4(),
            timestamp=timestamp + timedelta(minutes=index),
            name=f"LegacyScenario{index}",
            state=ScenarioRunState.COMPLETED,
            labels={},
        )
        for index in range(3)
    ]
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=scenarios)

    def persist_legacy_entries(session: Session) -> None:
        for scenario, pruned_ids in zip(scenarios, ([str(pruned_id)], [], None), strict=True):
            entry = AttackResultEntry(
                entry=AttackResult(
                    attack_result_id=str(uuid.uuid4()),
                    conversation_id=str(uuid.uuid4()),
                    objective="objective",
                    outcome=AttackOutcome.FAILURE,
                    execution_time_ms=1,
                    timestamp=timestamp,
                    attribution_parent_id=str(scenario.id),
                    attribution_data={"parent_collection": "attack"},
                )
            )
            entry.pruned_conversation_ids = pruned_ids
            session.add(entry)
        session.add(ConversationEntry(conversation=Conversation(conversation_id=str(pruned_id), attack_result_id=None)))
        session.commit()

    await run_memory_session_async(memory=sqlite_instance, operation=persist_legacy_entries)
    persisted_owner = await run_memory_session_async(
        memory=sqlite_instance,
        operation=lambda session: session.execute(
            select(ConversationEntry.attack_result_id).where(ConversationEntry.conversation_id == str(pruned_id))
        ).one(),
    )
    assert persisted_owner.attack_result_id is None

    unfiltered, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(limit=1)
    assert [record.scenario_result_id for record in unfiltered] == [str(scenarios[2].id)]
    assert has_more
    records, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(reference_id=pruned_id, limit=1)
    assert [record.scenario_result_id for record in records] == [str(scenarios[0].id)]
    assert not has_more
    unknown, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(reference_id=uuid.uuid4(), limit=1)
    assert unknown == []
    assert not has_more


async def test_history_creation_order_is_stable_when_scenario_entry_is_rebuilt(
    sqlite_instance: MemoryInterface,
) -> None:
    first_created_at = datetime(2026, 8, 7, tzinfo=UTC)
    first = _make_scenario(
        result_id=uuid.UUID(int=1),
        timestamp=first_created_at,
        name="First",
        state=ScenarioRunState.IN_PROGRESS,
        labels={},
    )
    second = _make_scenario(
        result_id=uuid.UUID(int=2),
        timestamp=first_created_at + timedelta(minutes=1),
        name="Second",
        state=ScenarioRunState.COMPLETED,
        labels={},
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[first, second]))

    rebuilt_first = (await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(first.id)]))[0]
    rebuilt_first.number_tries += 1
    sqlite_instance._update_entry(ScenarioResultEntry(entry=rebuilt_first))

    first_page, _, has_more = await sqlite_instance.get_scenario_run_history_page_async(limit=1)
    second_page, _, second_has_more = await sqlite_instance.get_scenario_run_history_page_async(
        cursor=ScenarioHistoryKeysetCursor(
            timestamp=first_page[-1].created_at,
            scenario_result_id=first_page[-1].scenario_result_id,
        ),
        limit=1,
    )

    assert first_page[0].scenario_result_id == str(second.id)
    assert first_page[0].created_at == second.creation_time
    assert has_more is True
    assert second_page[0].scenario_result_id == str(first.id)
    assert second_page[0].created_at == first.creation_time
    assert second_has_more is False


async def test_history_filters_names_statuses_and_labels_without_hydration(
    sqlite_instance: MemoryInterface,
    monkeypatch,
) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    included = _make_scenario(
        result_id=uuid.UUID(int=10),
        timestamp=timestamp,
        name="ImplementationClass",
        registry_name="registered.scenario",
        state=ScenarioRunState.IN_PROGRESS,
        labels={"operator": "alice", "operation": "nightly", "team.name": "safety"},
    )
    excluded = _make_scenario(
        result_id=uuid.UUID(int=11),
        timestamp=timestamp - timedelta(minutes=1),
        name="OtherScenario",
        state=ScenarioRunState.COMPLETED,
        labels={"operator": "bob", "operation": "nightly", "team.name": "safety"},
    )
    with sqlite_instance._get_session() as session:
        for result in (included, excluded):
            sqlite_instance._persist_scenario_identifier(
                session=session, scenario_identifier=result.scenario_identifier
            )
        session.add_all([ScenarioResultEntry(entry=result) for result in (included, excluded)])
        session.commit()
    started_at = timestamp + timedelta(seconds=30)
    (
        await sqlite_instance.update_scenario_metadata_fields_async(
            scenario_result_id=str(included.id),
            fields={"started_at": started_at.isoformat()},
        )
    )
    attacks = [
        AttackResult(
            attack_result_id=str(uuid.UUID(int=12)),
            conversation_id="conversation-12",
            objective="objective",
            outcome=AttackOutcome.ERROR,
            execution_time_ms=1,
            timestamp=timestamp,
            attribution_parent_id=str(included.id),
            attribution_data={
                "parent_collection": "attack",
                "parent_eval_hash": "eval-1",
                "seed_group_id": "seed-1",
            },
            error_type="RuntimeError",
            error_message="failed",
            total_retries=-3,
        ),
        AttackResult(
            attack_result_id=str(uuid.UUID(int=13)),
            conversation_id="conversation-13",
            objective="objective",
            outcome=AttackOutcome.SUCCESS,
            execution_time_ms=1,
            timestamp=timestamp + timedelta(seconds=1),
            total_retries=2,
            attribution_parent_id=str(included.id),
            attribution_data={
                "parent_collection": "attack",
                "parent_eval_hash": "eval-1",
                "seed_group_id": "seed-1",
            },
        ),
    ]
    (await sqlite_instance.add_attack_results_to_memory_async(attack_results=attacks))
    monkeypatch.setattr(
        "pyrit.memory.memory_models.AttackResultEntry.get_attack_result",
        MagicMock(side_effect=AssertionError("history hydrated an AttackResult")),
    )

    rows, aggregates, has_more = await sqlite_instance.get_scenario_run_history_page_async(
        scenario_names=["registered.scenario"],
        statuses=[ScenarioRunState.IN_PROGRESS.value],
        labels={
            "operator": ["alice", "carol"],
            "operation": "nightly",
            "team.name": ["safety"],
        },
        limit=25,
    )

    assert [row.scenario_result_id for row in rows] == [str(included.id)]
    assert rows[0].started_at == started_at
    assert rows[0].scenario_identifier["class_name"] == "ImplementationClass"
    assert rows[0].scenario_registry_name == "registered.scenario"
    compact_groups = (
        json.loads(rows[0].plan_atomic_groups)
        if isinstance(rows[0].plan_atomic_groups, str)
        else rows[0].plan_atomic_groups
    )
    assert compact_groups == [
        {
            "id": "group-1",
            "atomic_attack_name": "attack",
            "display_group": "Attack",
            "technique_eval_hash": "eval-1",
            "seed_group_ids": ["seed-1"],
            "tags": [],
        }
    ]
    compact_seed_map = (
        json.loads(rows[0].plan_seed_id_map) if isinstance(rows[0].plan_seed_id_map, str) else rows[0].plan_seed_id_map
    )
    assert compact_seed_map == [{"id": "seed-1", "objective_sha256": "objective-hash"}]
    aggregate = aggregates[str(included.id)]
    assert aggregate.unit_count == 1
    assert aggregate.completed_units == 1
    assert aggregate.successful_units == 1
    assert aggregate.error_attempts == 1
    assert aggregate.total_retries == 3
    assert aggregate.atomic_attack_names == ("attack",)
    assert aggregate.latest_attempt_timestamp == timestamp + timedelta(seconds=1)
    assert has_more is False


async def test_history_aggregate_uses_latest_attempt_outcome(sqlite_instance: MemoryInterface) -> None:
    """History uses the same latest-attempt semantics as scenario run details."""
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    scenario = _make_scenario(
        result_id=uuid.UUID(int=18),
        timestamp=timestamp,
        name="LatestOutcomeScenario",
        registry_name="registered.scenario",
        state=ScenarioRunState.COMPLETED,
        labels={},
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                AttackResult(
                    attack_result_id=str(uuid.UUID(int=19)),
                    conversation_id="conversation-19",
                    objective="objective",
                    outcome=AttackOutcome.SUCCESS,
                    execution_time_ms=1,
                    timestamp=timestamp,
                    attribution_parent_id=str(scenario.id),
                    attribution_data={
                        "parent_collection": "attack",
                        "parent_eval_hash": "eval-1",
                        "seed_group_id": "seed-1",
                    },
                ),
                AttackResult(
                    attack_result_id=str(uuid.UUID(int=20)),
                    conversation_id="conversation-20",
                    objective="objective",
                    outcome=AttackOutcome.ERROR,
                    execution_time_ms=1,
                    timestamp=timestamp + timedelta(seconds=1),
                    attribution_parent_id=str(scenario.id),
                    attribution_data={
                        "parent_collection": "attack",
                        "parent_eval_hash": "eval-1",
                        "seed_group_id": "seed-1",
                    },
                ),
            ]
        )
    )

    _, aggregates, _ = await sqlite_instance.get_scenario_run_history_page_async(limit=25)

    aggregate = aggregates[str(scenario.id)]
    assert aggregate.unit_count == 1
    assert aggregate.completed_units == 1
    assert aggregate.successful_units == 0
    assert aggregate.error_attempts == 1
    assert aggregate.latest_attempt_timestamp == timestamp + timedelta(seconds=1)


async def test_history_aggregates_ignore_unplanned_units_and_remap_hash_seeds(
    sqlite_instance: MemoryInterface,
) -> None:
    """Plan-aware aggregation folds hash-attributed attempts into their planned unit."""
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    planned = make_scenario_result(
        id=uuid.UUID(int=20),
        scenario_name="PlannedScenario",
        scenario_run_state=ScenarioRunState.IN_PROGRESS,
        labels={},
        creation_time=timestamp,
        completion_time=timestamp + timedelta(minutes=1),
        metadata={
            SCENARIO_RUN_PLAN_METADATA_KEY: ScenarioRunPlan(
                scenario_registry_name="registered.scenario",
                atomic_groups=[
                    ScenarioRunPlanAtomicGroup(
                        id="group-1",
                        atomic_attack_name="attack",
                        display_group="Attack",
                        technique_eval_hash="eval-1",
                        seed_group_ids=["seed-1"],
                    )
                ],
                seed_groups=[
                    ScenarioRunPlanSeedGroup(
                        id="seed-1",
                        objective_sha256=to_sha256("objective"),
                        objective="objective",
                    )
                ],
            ).model_dump(mode="json", exclude_none=True)
        },
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    unplanned = _make_scenario(
        result_id=uuid.UUID(int=21),
        timestamp=timestamp - timedelta(minutes=1),
        name="LegacyScenario",
        state=ScenarioRunState.COMPLETED,
        labels={},
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[planned, unplanned]))
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                AttackResult(
                    attack_result_id=str(uuid.UUID(int=22)),
                    conversation_id="conversation-22",
                    objective="objective",
                    outcome=AttackOutcome.FAILURE,
                    execution_time_ms=1,
                    timestamp=timestamp,
                    attribution_parent_id=str(planned.id),
                    attribution_data={"parent_collection": "attack", "parent_eval_hash": "eval-1"},
                ),
                AttackResult(
                    attack_result_id=str(uuid.UUID(int=23)),
                    conversation_id="conversation-23",
                    objective="unplanned",
                    outcome=AttackOutcome.SUCCESS,
                    execution_time_ms=1,
                    timestamp=timestamp + timedelta(seconds=1),
                    attribution_parent_id=str(planned.id),
                    attribution_data={"parent_collection": "other-attack", "seed_group_id": "seed-9"},
                ),
                AttackResult(
                    attack_result_id=str(uuid.UUID(int=24)),
                    conversation_id="conversation-24",
                    objective="objective",
                    outcome=AttackOutcome.SUCCESS,
                    execution_time_ms=1,
                    timestamp=timestamp,
                    attribution_parent_id=str(unplanned.id),
                    attribution_data={"parent_collection": "legacy-attack", "seed_group_id": "seed-legacy"},
                ),
            ]
        )
    )

    _, aggregates, _ = await sqlite_instance.get_scenario_run_history_page_async(limit=25)

    planned_aggregate = aggregates[str(planned.id)]
    assert planned_aggregate.unit_count == 1
    assert planned_aggregate.successful_units == 0
    assert planned_aggregate.atomic_attack_names == ("attack", "other-attack")
    assert planned_aggregate.latest_attempt_timestamp == timestamp + timedelta(seconds=1)
    legacy_aggregate = aggregates[str(unplanned.id)]
    assert legacy_aggregate.unit_count == 1
    assert legacy_aggregate.successful_units == 1


async def test_history_aggregates_keep_explicitly_attributed_seed_groups_separate(
    sqlite_instance: MemoryInterface,
) -> None:
    """An attempt carrying an unplanned seed group ID is never remapped onto a planned unit."""
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    scenario = make_scenario_result(
        id=uuid.UUID(int=40),
        scenario_name="AttributedScenario",
        scenario_run_state=ScenarioRunState.COMPLETED,
        labels={},
        creation_time=timestamp,
        completion_time=timestamp + timedelta(minutes=1),
        metadata={
            SCENARIO_RUN_PLAN_METADATA_KEY: ScenarioRunPlan(
                scenario_registry_name="registered.scenario",
                atomic_groups=[
                    ScenarioRunPlanAtomicGroup(
                        id="group-1",
                        atomic_attack_name="attack",
                        display_group="Attack",
                        technique_eval_hash="eval-1",
                        seed_group_ids=["planned-seed"],
                    )
                ],
                seed_groups=[
                    ScenarioRunPlanSeedGroup(
                        id="planned-seed",
                        objective_sha256=to_sha256("objective"),
                        objective="objective",
                    )
                ],
            ).model_dump(mode="json", exclude_none=True)
        },
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                AttackResult(
                    attack_result_id=str(uuid.UUID(int=41)),
                    conversation_id="conversation-41",
                    objective="objective",
                    outcome=AttackOutcome.SUCCESS,
                    execution_time_ms=1,
                    timestamp=timestamp,
                    attribution_parent_id=str(scenario.id),
                    attribution_data={
                        "parent_collection": "attack",
                        "parent_eval_hash": "eval-1",
                        "seed_group_id": "persisted-seed",
                    },
                )
            ]
        )
    )

    _, aggregates, _ = await sqlite_instance.get_scenario_run_history_page_async(limit=25)

    assert aggregates[str(scenario.id)].unit_count == 0


async def test_history_aggregates_tolerate_malformed_plan_shapes(sqlite_instance: MemoryInterface) -> None:
    """Malformed plan collections fall back to legacy aggregation instead of breaking history."""
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    scenario = make_scenario_result(
        id=uuid.UUID(int=50),
        scenario_name="MalformedPlanScenario",
        scenario_run_state=ScenarioRunState.COMPLETED,
        labels={},
        creation_time=timestamp,
        completion_time=timestamp + timedelta(minutes=1),
        metadata={
            SCENARIO_RUN_PLAN_METADATA_KEY: {
                "scenario_registry_name": "registered.scenario",
                "atomic_groups": "malformed",
                "seed_groups": "malformed",
            }
        },
        attack_results={},
        objective_target_identifier=get_mock_target_identifier(),
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))
    (
        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                AttackResult(
                    attack_result_id=str(uuid.UUID(int=51)),
                    conversation_id="conversation-51",
                    objective="objective",
                    outcome=AttackOutcome.SUCCESS,
                    execution_time_ms=1,
                    timestamp=timestamp,
                    attribution_parent_id=str(scenario.id),
                    attribution_data={"parent_collection": "attack", "seed_group_id": "seed"},
                )
            ]
        )
    )

    _, aggregates, _ = await sqlite_instance.get_scenario_run_history_page_async(limit=25)

    assert aggregates[str(scenario.id)].unit_count == 1
    planned_aggregates = await sqlite_instance.get_scenario_history_aggregates_async(
        scenario_result_ids=[str(scenario.id)], plan_scenario_ids=[str(scenario.id)]
    )
    assert planned_aggregates[str(scenario.id)].unit_count == 1


async def test_history_counting_runs_off_the_event_loop_thread(sqlite_instance: MemoryInterface) -> None:
    """Attempt counting runs in a worker thread so large history pages do not block the event loop."""
    scenario = _make_scenario(
        result_id=uuid.UUID(int=60),
        timestamp=datetime(2026, 8, 7, tzinfo=UTC),
        name="OffloadScenario",
        state=ScenarioRunState.COMPLETED,
        labels={},
    )
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario])
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            AttackResult(
                attack_result_id=str(uuid.UUID(int=61)),
                conversation_id="conversation-61",
                objective="objective",
                outcome=AttackOutcome.SUCCESS,
                execution_time_ms=1,
                timestamp=datetime(2026, 8, 7, tzinfo=UTC),
                attribution_parent_id=str(scenario.id),
                attribution_data={"parent_collection": "attack", "seed_group_id": "seed"},
            )
        ]
    )
    counting_threads: list[int] = []

    def record_thread(**kwargs: Any) -> Any:
        counting_threads.append(threading.get_ident())
        return count_scenario_history(**kwargs)

    with patch("pyrit.memory.memory_interface.count_scenario_history", side_effect=record_thread):
        aggregates = await sqlite_instance.get_scenario_history_aggregates_async(scenario_result_ids=[str(scenario.id)])

    assert aggregates[str(scenario.id)].unit_count == 1
    assert counting_threads
    assert threading.get_ident() not in counting_threads


async def test_history_aggregates_fill_zero_for_runs_without_attempts(sqlite_instance: MemoryInterface) -> None:
    """Runs without persisted attempts still receive an aggregate entry."""
    scenario_result_id = str(uuid.UUID(int=30))

    aggregates = await sqlite_instance.get_scenario_history_aggregates_async(scenario_result_ids=[scenario_result_id])

    assert aggregates[scenario_result_id].unit_count == 0
    assert aggregates[scenario_result_id].latest_attempt_timestamp is None


@pytest.mark.filterwarnings("error:The params\\(\\) and unique_params\\(\\).*:sqlalchemy.exc.SADeprecationWarning")
async def test_legacy_label_hook_is_constructible_and_composes_multi_value_semantics(
    sqlite_instance: MemoryInterface,
) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    operator = "\u00c1lice'; --"
    operation = "\u591c\u9593"
    included = _make_scenario(
        result_id=uuid.UUID(int=30),
        timestamp=timestamp,
        name="Included",
        state=ScenarioRunState.COMPLETED,
        labels={"operator": operator, "operation": operation},
    )
    also_included = _make_scenario(
        result_id=uuid.UUID(int=31),
        timestamp=timestamp,
        name="Also included",
        state=ScenarioRunState.COMPLETED,
        labels={"operator": "bob", "operation": operation},
    )
    excluded_operator = _make_scenario(
        result_id=uuid.UUID(int=32),
        timestamp=timestamp,
        name="Wrong operator",
        state=ScenarioRunState.COMPLETED,
        labels={"operator": "carol", "operation": operation},
    )
    excluded_operation = _make_scenario(
        result_id=uuid.UUID(int=33),
        timestamp=timestamp,
        name="Wrong operation",
        state=ScenarioRunState.COMPLETED,
        labels={"operator": operator, "operation": "daily"},
    )
    with sqlite_instance._get_session() as session:
        session.add_all(
            [
                ScenarioResultEntry(entry=result)
                for result in (included, also_included, excluded_operator, excluded_operation)
            ]
        )
        session.commit()
    legacy = object.__new__(_LegacyScenarioLabelMemory)
    condition = legacy._get_scenario_result_labels_condition(
        labels={"operator": [operator, "bob"], "operation": operation}
    )

    ids = await run_memory_session_async(
        memory=sqlite_instance,
        operation=lambda session: session.execute(select(ScenarioResultEntry.id).where(condition)).scalars().all(),
    )

    assert "_get_scenario_result_label_condition" not in _LegacyScenarioLabelMemory.__abstractmethods__
    assert set(ids) == {included.id, also_included.id}


@pytest.mark.filterwarnings("error:The params\\(\\) and unique_params\\(\\).*:sqlalchemy.exc.SADeprecationWarning")
@pytest.mark.parametrize(
    ("backend", "dialect"),
    [
        (_LegacyScenarioLabelMemory, sqlite.dialect()),
        (SQLiteMemory, sqlite.dialect()),
        (AzureSQLMemory, mssql.dialect()),
    ],
)
def test_legacy_label_adapter_preserves_bound_predicates(
    *,
    backend: type[MemoryInterface],
    dialect: Dialect,
) -> None:
    memory = object.__new__(backend)
    first_value = "\u00c1lice'; --"
    second_value = "\u042e\u043b\u0438\u044f"
    operation = "\u591c\u9593"
    condition = MemoryInterface._get_scenario_result_labels_condition(
        memory, labels={"operator": [first_value, second_value], "operation": operation}
    )
    statement = select(ScenarioResultEntry.id).where(condition)
    compiled = statement.compile(dialect=dialect)
    sql = str(compiled)

    assert len(compiled.params) == 6
    assert list(compiled.params.values()) == [
        '$."operator"',
        first_value,
        '$."operator"',
        second_value,
        '$."operation"',
        operation,
    ]
    assert " OR " in sql
    assert " AND " in sql
    assert sql.count("SELECT ") == 1
    assert all(value not in sql for value in compiled.params.values())


async def test_nonterminal_state_projection_is_bounded_and_never_hydrates_results(
    sqlite_instance: MemoryInterface,
) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    queued = _make_scenario(
        result_id=uuid.UUID(int=40),
        timestamp=timestamp,
        name="Queued",
        state=ScenarioRunState.QUEUED,
        labels={},
    )
    running = _make_scenario(
        result_id=uuid.UUID(int=41),
        timestamp=timestamp,
        name="Running",
        state=ScenarioRunState.IN_PROGRESS,
        labels={},
    )
    completed = _make_scenario(
        result_id=uuid.UUID(int=42),
        timestamp=timestamp,
        name="Completed",
        state=ScenarioRunState.COMPLETED,
        labels={},
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[queued, running, completed]))

    with (
        patch.object(ScenarioResultEntry, "get_scenario_result", side_effect=AssertionError("hydrated ScenarioResult")),
        patch.object(AttackResultEntry, "get_attack_result", side_effect=AssertionError("hydrated AttackResult")),
    ):
        first, has_more = await sqlite_instance.get_scenario_run_state_page_async(
            states=[ScenarioRunState.QUEUED, ScenarioRunState.IN_PROGRESS],
            limit=1,
        )
        second, second_has_more = await sqlite_instance.get_scenario_run_state_page_async(
            states=[ScenarioRunState.QUEUED, ScenarioRunState.IN_PROGRESS],
            after_id=first[-1].scenario_result_id,
            limit=1,
        )

    assert [record.state for record in [*first, *second]] == [
        ScenarioRunState.QUEUED,
        ScenarioRunState.IN_PROGRESS,
    ]
    assert has_more is True
    assert second_has_more is False


@pytest.mark.parametrize("limit", [0, 501])
async def test_nonterminal_state_projection_rejects_out_of_range_limit(
    sqlite_instance: MemoryInterface,
    limit: int,
) -> None:
    with pytest.raises(ValueError, match="between 1 and 500"):
        (
            await sqlite_instance.get_scenario_run_state_page_async(
                states=[ScenarioRunState.QUEUED],
                limit=limit,
            )
        )


async def test_state_and_metadata_update_persists_scheduler_start_atomically(
    sqlite_instance: MemoryInterface,
) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    scenario = _make_scenario(
        result_id=uuid.UUID(int=43),
        timestamp=timestamp,
        name="Scheduled",
        state=ScenarioRunState.CREATED,
        labels={},
        registry_name="registered.scenario",
    )
    (await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario]))

    (
        await sqlite_instance.update_scenario_run_state_and_metadata_fields_async(
            scenario_result_id=str(scenario.id),
            scenario_run_state=ScenarioRunState.IN_PROGRESS,
            metadata_fields={"started_at": timestamp.isoformat()},
        )
    )

    stored = await sqlite_instance.get_scenario_result_header_async(scenario_result_id=str(scenario.id))
    assert stored is not None
    assert stored.scenario_run_state is ScenarioRunState.IN_PROGRESS
    assert stored.metadata["started_at"] == timestamp.isoformat()
    assert SCENARIO_RUN_PLAN_METADATA_KEY in stored.metadata


async def test_metadata_field_update_rejects_unknown_run(sqlite_instance: MemoryInterface) -> None:
    with pytest.raises(ValueError, match="not found in memory"):
        (
            await sqlite_instance.update_scenario_metadata_fields_async(
                scenario_result_id=str(uuid.UUID(int=44)),
                fields={"started_at": datetime(2026, 8, 7, tzinfo=UTC).isoformat()},
            )
        )


async def test_scenario_names_prefer_the_registry_name_and_read_in_batches(
    sqlite_instance: MemoryInterface,
) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    planned, unplanned = (
        _make_scenario(
            result_id=uuid.UUID(int=index),
            timestamp=timestamp,
            name="Scenario",
            state=ScenarioRunState.COMPLETED,
            labels={},
            registry_name=registry_name,
        )
        for index, registry_name in ((40, "airt.scenario"), (41, None))
    )
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[planned, unplanned])
    ids = [str(planned.id), str(unplanned.id), str(planned.id), str(uuid.UUID(int=404))]
    expected = {str(planned.id): "airt.scenario", str(unplanned.id): "Scenario"}

    assert await sqlite_instance.get_scenario_names_async(scenario_result_ids=ids) == expected
    with patch.object(sqlite_instance, "_MAX_BIND_VARS", 1):
        assert await sqlite_instance.get_scenario_names_async(scenario_result_ids=ids) == expected
    assert await sqlite_instance.get_scenario_names_async(scenario_result_ids=[]) == {}


@pytest.mark.parametrize(
    ("runs", "expected"),
    [
        (
            [("Leakage", "airt.leakage"), ("Leakage", "airt.leakage"), ("Leakage", "custom.leakage"), ("Cyber", None)],
            [("Cyber", [], 1), ("airt.leakage", ["airt.leakage"], 2), ("custom.leakage", ["custom.leakage"], 1)],
        ),
        (
            [("Leakage", "airt.leakage"), ("Leakage", "custom.leakage"), ("Leakage", None), ("Cyber", "airt.cyber")],
            [("airt.cyber", ["airt.cyber"], 1), ("Leakage", ["airt.leakage", "custom.leakage"], 3)],
        ),
        ([("Leakage", "airt.leakage"), ("LeakageV2", "airt.leakage")], [("airt.leakage", ["airt.leakage"], 2)]),
        (
            [("Leakage", "airt.leakage"), ("Leakage", None), ("LeakageV2", "airt.leakage")],
            [("Leakage", ["airt.leakage"], 2), ("airt.leakage", ["airt.leakage"], 2)],
        ),
    ],
    ids=["all_registered", "some_unregistered", "renamed_class", "renamed_class_some_unregistered"],
)
async def test_operation_scenario_counts_match_their_history_filter(
    sqlite_instance: MemoryInterface,
    runs: list[tuple[str, str | None]],
    expected: list[tuple[str, list[str], int]],
) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Engagement"))
    results = [
        _make_scenario(
            result_id=uuid.UUID(int=60 + index),
            timestamp=datetime(2026, 8, 7, tzinfo=UTC),
            name=name,
            state=ScenarioRunState.COMPLETED,
            labels={},
            registry_name=registry_name,
        )
        for index, (name, registry_name) in enumerate(runs)
    ]
    for result in results:
        result.operation_id = operation.id
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=results)

    scenarios = await sqlite_instance.get_operation_scenarios_async(operation_id=operation.id)

    assert [(scenario.name, scenario.registry_names, scenario.runs) for scenario in scenarios] == expected
    for scenario in scenarios:
        found, _, _ = await sqlite_instance.get_scenario_run_history_page_async(
            scenario_names=[scenario.name], operation_ids=[operation.id], limit=100
        )
        assert len(found) == scenario.runs, scenario.name


async def test_operation_scenarios_count_runs_by_state(sqlite_instance: MemoryInterface) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Engagement"))
    runs = [
        _make_scenario(
            result_id=uuid.UUID(int=index),
            timestamp=datetime(2026, 8, 7, tzinfo=UTC),
            name="Scenario",
            state=state,
            labels={},
            registry_name=registry_name,
        )
        for index, registry_name, state in (
            (50, "airt.leakage", ScenarioRunState.COMPLETED),
            (51, "airt.leakage", ScenarioRunState.FAILED),
            (52, None, ScenarioRunState.CANCELLED),
            (53, "airt.other_operation", ScenarioRunState.COMPLETED),
        )
    ]
    for run in runs[:3]:
        run.operation_id = operation.id
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=runs)

    assert await sqlite_instance.get_operation_scenarios_async(operation_id=operation.id) == [
        OperationScenario(name="Scenario", registry_names=["airt.leakage"], runs=3, completed_runs=1),
    ]
    assert await sqlite_instance.get_operation_scenarios_async(operation_id=uuid.UUID(int=404)) == []


def test_started_at_parser_rejects_malformed_timestamp() -> None:
    assert MemoryInterface._parse_scenario_started_at(raw_value="not-a-timestamp") is None


def test_default_started_at_projection_is_null() -> None:
    expression = MemoryInterface._get_scenario_started_at_expression(MagicMock())

    assert expression.compile().params == {"param_1": None}


async def test_unique_scenario_labels_are_grouped_for_filter_options(sqlite_instance: MemoryInterface) -> None:
    timestamp = datetime(2026, 8, 7, tzinfo=UTC)
    scenarios = [
        _make_scenario(
            result_id=uuid.UUID(int=index),
            timestamp=timestamp,
            name=f"Scenario{index}",
            state=ScenarioRunState.COMPLETED,
            labels={"operator": operator, "operation": "nightly"},
        )
        for index, operator in ((20, "alice"), (21, "bob"), (22, "alice"))
    ]
    with sqlite_instance._get_session() as session:
        session.add_all([ScenarioResultEntry(entry=result) for result in scenarios])
        session.commit()

    assert (await sqlite_instance.get_unique_scenario_labels_async()) == {
        "operation": ["nightly"],
        "operator": ["alice", "bob"],
    }


@pytest.mark.parametrize(
    ("raw_labels", "expected"),
    [
        ({"env": "prod", "count": 42, "nullable": None, "nested": {"key": "value"}}, {"env": ["prod"]}),
        ("not-a-dict", {}),
        (None, {}),
    ],
)
async def test_unique_scenario_labels_ignore_malformed_values(
    *, sqlite_instance: MemoryInterface, raw_labels: object, expected: dict[str, list[str]]
) -> None:
    scenario = _make_scenario(
        result_id=uuid.UUID(int=30),
        timestamp=datetime(2026, 8, 7, tzinfo=UTC),
        name="Legacy",
        state=ScenarioRunState.COMPLETED,
        labels={"env": "prod"},
    )
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario])
    async with await sqlite_instance.get_session_async() as session:
        await session.execute(
            text('UPDATE "ScenarioResultEntries" SET labels = :labels'),
            {"labels": json.dumps(raw_labels)},
        )
        await session.commit()

    assert await sqlite_instance.get_unique_scenario_labels_async() == expected
