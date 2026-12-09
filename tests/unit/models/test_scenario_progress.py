# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for scenario progress plan validation."""

import pytest
from pydantic import ValidationError

from pyrit.models import (
    Refuses,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunPlanSeedGroup,
    ScenarioRunPlanSeedSnapshot,
    SeedObjective,
)


def _seed(*, seed_id: str = "seed-1") -> ScenarioRunPlanSeedGroup:
    return ScenarioRunPlanSeedGroup(id=seed_id, objective_sha256=f"sha-{seed_id}", objective=seed_id)


def _group(*, group_id: str = "group-1", seed_group_ids: list[str] | None = None) -> ScenarioRunPlanAtomicGroup:
    return ScenarioRunPlanAtomicGroup(
        id=group_id,
        atomic_attack_name=group_id,
        display_group=group_id,
        technique_eval_hash=f"eval-{group_id}",
        seed_group_ids=seed_group_ids or ["seed-1"],
    )


@pytest.mark.parametrize(
    ("atomic_groups", "seed_groups", "match"),
    [
        ([_group(), _group()], [_seed()], "duplicate atomic group IDs"),
        ([_group()], [_seed(), _seed()], "duplicate seed group IDs"),
        ([_group(seed_group_ids=["seed-1", "seed-1"])], [_seed()], "duplicate seed group IDs"),
        ([_group(seed_group_ids=["missing"])], [_seed()], "unknown seed group IDs"),
    ],
)
def test_run_plan_rejects_ambiguous_or_invalid_normalized_ids(
    atomic_groups: list[ScenarioRunPlanAtomicGroup],
    seed_groups: list[ScenarioRunPlanSeedGroup],
    match: str,
) -> None:
    with pytest.raises(ValidationError, match=match):
        ScenarioRunPlan(atomic_groups=atomic_groups, seed_groups=seed_groups)


def test_run_plan_preserves_ordered_adaptive_choices() -> None:
    group = _group().model_copy(
        update={
            "kind": ScenarioRunPlanGroupKind.ADAPTIVE,
            "selected_technique_eval_hashes": ["second", "first"],
        }
    )
    plan = ScenarioRunPlan(atomic_groups=[group], seed_groups=[_seed()])

    restored = ScenarioRunPlan.model_validate_json(plan.model_dump_json(exclude_none=True))

    assert restored.atomic_groups[0].selected_technique_eval_hashes == ["second", "first"]


def test_run_plan_without_adaptive_choices_round_trips_unchanged() -> None:
    plan = ScenarioRunPlan(atomic_groups=[_group()], seed_groups=[_seed()])
    payload = plan.model_dump(mode="json", exclude_none=True)

    assert "selected_technique_eval_hashes" not in payload["atomic_groups"][0]
    assert "is_compound" not in payload["atomic_groups"][0]
    restored = ScenarioRunPlan.model_validate(payload)
    assert restored.model_dump(mode="json", exclude_none=True) == payload


@pytest.mark.parametrize("is_compound", [False, True])
def test_run_plan_preserves_known_compound_capability(is_compound: bool) -> None:
    group = _group().model_copy(update={"is_compound": is_compound})
    plan = ScenarioRunPlan(atomic_groups=[group], seed_groups=[_seed()])
    restored = ScenarioRunPlan.model_validate_json(plan.model_dump_json(exclude_none=True))
    assert restored.atomic_groups[0].is_compound is is_compound


@pytest.mark.parametrize(
    ("kind", "technique_name", "expected"),
    [
        (ScenarioRunPlanGroupKind.BASELINE, None, "baseline"),
        (ScenarioRunPlanGroupKind.ATTACK, "red_teaming", "red_teaming"),
        (None, None, "category"),
    ],
    ids=["baseline-under-a-category", "technique", "plan-without-technique"],
)
def test_technique_label_counts_baselines_as_baseline(
    kind: ScenarioRunPlanGroupKind | None, technique_name: str | None, expected: str
) -> None:
    group = _group().model_copy(update={"kind": kind, "technique_name": technique_name, "display_group": "category"})
    assert group.technique_label == expected


def test_seed_snapshot_keeps_conditions_and_reads_plans_saved_with_every_seed_field() -> None:
    objective = SeedObjective(value="objective", dataset_name="test", metadata={"tier": "RB"}, conditions=[Refuses()])
    snapshot = ScenarioRunPlanSeedSnapshot.model_validate(objective.model_dump(mode="json"))
    assert snapshot.conditions == (Refuses(),)
    assert snapshot.metadata == {"tier": "RB"}
    assert "value" not in snapshot.model_dump(exclude_none=True)

    # Plans saved before the snapshot model stored every seed field as plain JSON.
    legacy = {
        "dataset_name": "test",
        "value_sha256": "abc",
        "is_jinja_template": False,
        "metadata": {"expected": "ALLOW"},
    }
    seed = {**_seed().model_dump(mode="json"), "seed_metadata": [legacy]}
    restored = ScenarioRunPlan.model_validate({"atomic_groups": [_group().model_dump()], "seed_groups": [seed]})
    assert restored.seed_groups[0].seed_metadata == [
        ScenarioRunPlanSeedSnapshot(dataset_name="test", metadata={"expected": "ALLOW"})
    ]


@pytest.mark.parametrize("trial_index", [0, -1])
def test_trial_index_counts_from_one(trial_index: int) -> None:
    with pytest.raises(ValidationError, match="trial_index"):
        ScenarioRunPlanAtomicGroup.model_validate({**_group().model_dump(), "trial_index": trial_index})


def test_run_plan_rejects_empty_adaptive_choices() -> None:
    payload = _group().model_dump()
    payload["selected_technique_eval_hashes"] = []

    with pytest.raises(ValidationError, match="selected_technique_eval_hashes"):
        ScenarioRunPlanAtomicGroup.model_validate(payload)
