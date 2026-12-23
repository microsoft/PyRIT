# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime
from unittest.mock import patch
from uuid import UUID

import pytest

from pyrit.memory import MemoryInterface
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackIdentifier,
    AttackResult,
    AttackTechniqueIdentifier,
    ComponentIdentifier,
    Operation,
    OperationActivity,
    ScenarioResult,
    TargetIdentifier,
)
from unit.mocks import make_scenario_result


def _target(**params: str) -> TargetIdentifier:
    return TargetIdentifier(class_name="OpenAIChatTarget", class_module="test", **params)


def _attack(
    *,
    operation_id: UUID | None,
    name: str = "attack",
    target: ComponentIdentifier | None = None,
    operator: str | None = None,
    day: int = 12,
    created_day: int | None = None,
) -> AttackResult:
    identifier = AtomicAttackIdentifier.build(
        technique_identifier=AttackTechniqueIdentifier(
            class_name="AttackTechnique",
            class_module="test",
            attack=AttackIdentifier(class_name="Attack", class_module="test", objective_target=target),
        )
    )
    return AttackResult(
        conversation_id=name,
        objective="objective",
        operation_id=operation_id,
        operator=operator,
        timestamp=datetime(2026, 12, day, tzinfo=UTC),
        atomic_attack_identifier=identifier if target else None,
        metadata={"created_at": datetime(2026, 12, created_day, tzinfo=UTC).isoformat()} if created_day else {},
    )


def _scenario(*, operation_id: UUID, target: ComponentIdentifier, operator: str, day: int) -> ScenarioResult:
    scenario = make_scenario_result(
        scenario_name="Activity", objective_target_identifier=target, attack_results={}, labels={"operator": operator}
    )
    scenario.operation_id = operation_id
    scenario.creation_time = datetime(2026, 12, day, tzinfo=UTC)
    return scenario


async def _activity_async(memory: MemoryInterface, *attacks: AttackResult) -> dict[UUID, OperationActivity]:
    await memory.add_attack_results_to_memory_async(attack_results=list(attacks))
    return await memory.get_operation_activity_async()


async def test_operation_activity_combines_attacks_and_scenario_runs(sqlite_instance: MemoryInterface) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Engagement"))
    other = await sqlite_instance.add_operation_async(Operation(name="Other"))
    await sqlite_instance.add_operation_async(Operation(name="Unused"))
    scenario = _scenario(
        operation_id=operation.id, target=_target(underlying_model_name="gpt-4o"), operator="bob", day=11
    )
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[scenario])

    activity = await _activity_async(
        sqlite_instance,
        _attack(operation_id=operation.id, name="1", target=_target(underlying_model_name="o3"), operator="Alice"),
        _attack(operation_id=operation.id, name="2", target=_target(underlying_model_name="gpt-4o"), operator="bob"),
        _attack(operation_id=other.id, name="3", operator="carol", day=20),
        _attack(operation_id=None, name="4", operator="dave", day=30),
    )

    assert activity.keys() == {operation.id, other.id}
    assert activity[operation.id] == OperationActivity(
        attacks=2,
        scenario_runs=1,
        target_models=["gpt-4o", "o3"],
        operators=["Alice", "bob"],
        first_activity_at=datetime(2026, 12, 11, tzinfo=UTC),
        last_activity_at=datetime(2026, 12, 12, tzinfo=UTC),
    )
    assert activity[other.id].target_models == []
    usage = await sqlite_instance.get_operation_usage_async(operation_id=operation.id)
    assert (usage.attacks, usage.scenario_runs) == (2, 1)


async def test_operation_activity_starts_when_an_edited_attack_was_created(sqlite_instance: MemoryInterface) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Chat"))

    activity = await _activity_async(
        sqlite_instance,
        _attack(operation_id=operation.id, name="scripted", day=14),
        _attack(operation_id=operation.id, name="chat", day=16, created_day=12),
    )

    assert activity[operation.id].first_activity_at == datetime(2026, 12, 12, tzinfo=UTC)
    assert activity[operation.id].last_activity_at == datetime(2026, 12, 16, tzinfo=UTC)


async def test_operation_activity_reads_targets_in_batches(sqlite_instance: MemoryInterface) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Many targets"))
    models = ["a", "b", "c"]
    attacks = [_attack(operation_id=operation.id, name=m, target=_target(underlying_model_name=m)) for m in models]
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=attacks)

    with patch.object(type(sqlite_instance), "_MAX_BIND_VARS", 2):
        activity = await sqlite_instance.get_operation_activity_async()

    assert activity[operation.id].target_models == models


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        (_target(underlying_model_name="gpt-4o", model_name="my-deployment"), ["gpt-4o"]),
        (_target(model_name="my-deployment"), ["my-deployment"]),
        (_target(), ["OpenAIChatTarget"]),
        (
            TargetIdentifier(
                class_name="RoundRobinTarget",
                class_module="test",
                targets=[_target(underlying_model_name="gpt-4o"), _target(underlying_model_name="gpt-4o")],
            ),
            ["gpt-4o"],
        ),
    ],
)
def test_target_identifier_names_its_underlying_models(target: TargetIdentifier, expected: list[str]) -> None:
    assert target.get_underlying_model_names() == expected
