# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the base ``trials_per_objective`` run setting."""

from collections.abc import Iterator
from unittest.mock import patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.analytics import compute_objective_summaries
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    ScenarioEvaluationIdentifier,
    SeedGroupRequirements,
    SeedObjective,
)
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    DatasetConfiguration,
    TechniqueRequirements,
)
from pyrit.scenario.core import AtomicAttack, Scenario, ScenarioTechnique
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.scenario.scenarios.adaptive import ImageTechniqueAdaptive, TextAdaptive
from pyrit.score import SubStringScorer

_OBJECTIVES = ("first objective", "second objective")


class _Technique(ScenarioTechnique):
    TEST = ("test", {"concrete"})
    ALL = ("all", {"all"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _MatrixScenario(Scenario):
    """Sends each objective with one technique, plus the baseline."""

    def __init__(self, *, scenario_result_id: str | None = None) -> None:
        super().__init__(
            version=1,
            technique_class=_Technique,
            default_dataset_config=DatasetConfiguration(),
            objective_scorer=SubStringScorer(substring="unused"),
            scenario_result_id=scenario_result_id,
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return build_matrix_atomic_attacks(context=context, objective_scorer=self._objective_scorer)


@pytest.fixture
def test_technique() -> Iterator[None]:
    factory = AttackTechniqueFactory(
        name="test",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
    )
    registry = AttackTechniqueRegistry.get_registry_singleton()
    with patch.object(registry, "get_factories_or_raise", return_value={"test": factory}):
        yield


def _make_scenario(
    *, target: MockPromptTarget, trials: int | None, scenario_result_id: str | None = None
) -> _MatrixScenario:
    scenario = _MatrixScenario(scenario_result_id=scenario_result_id)
    args = {
        "objective_target": target,
        "dataset_config": DatasetAttackConfiguration(
            seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value=value)]) for value in _OBJECTIVES]
        ),
        "scenario_techniques": [_Technique("test")],
        "include_baseline": True,
    }
    if trials is not None:
        args["trials_per_objective"] = trials
    scenario.set_params_from_args(args=args)
    return scenario


@pytest.mark.usefixtures("patch_central_database", "test_technique")
async def test_each_trial_is_its_own_group_counted_as_one_objective_async() -> None:
    target = MockPromptTarget()
    single = _make_scenario(target=target, trials=None)
    await single.initialize_async()
    repeated = _make_scenario(target=target, trials=3)
    await repeated.initialize_async()

    assert [(a.atomic_attack_name, a.trial_index, a.display_group) for a in repeated._atomic_attacks] == [
        (f"{a.atomic_attack_name}_trial_{n}", n, a.display_group) for a in single._atomic_attacks for n in (1, 2, 3)
    ]
    single_plan = single._build_run_plan()
    plan = repeated._build_run_plan()
    assert {group.trial_index for group in single_plan.atomic_groups} == {None}
    assert [group.trial_index for group in plan.atomic_groups] == [1, 2, 3] * len(single_plan.atomic_groups)
    assert len({group.id for group in plan.atomic_groups}) == len(plan.atomic_groups)

    # Analytics count an objective once per technique, from all of its trials.
    summaries = compute_objective_summaries(plan=plan, attempts_by_unit={})
    assert len(summaries) == len(compute_objective_summaries(plan=single_plan, attempts_by_unit={}))
    assert {(summary.planned, summary.pending) for summary in summaries} == {(3, 3)}


@pytest.mark.usefixtures("patch_central_database", "test_technique")
async def test_trials_resume_independently_async(sqlite_instance: MemoryInterface) -> None:
    target = MockPromptTarget()
    original = _make_scenario(target=target, trials=2)
    await original.initialize_async()
    run_id = original._scenario_result_id
    finished = [attack for attack in original._atomic_attacks if attack.trial_index == 1]
    await sqlite_instance.add_attack_results_to_memory_async(
        attack_results=[
            AttackResult(
                conversation_id=f"{attack.atomic_attack_name}-{objective}",
                objective=objective,
                outcome=AttackOutcome.FAILURE,
                attribution_parent_id=run_id,
                attribution_data={"parent_collection": attack.atomic_attack_name},
            )
            for attack in finished
            for objective in _OBJECTIVES
        ]
    )

    resumed = _make_scenario(target=target, trials=2, scenario_result_id=run_id)
    await resumed.initialize_async()
    remaining = await resumed._get_remaining_atomic_attacks_async()

    assert {attack.trial_index for attack in remaining} == {2}
    assert len(remaining) == len(finished)


@pytest.mark.usefixtures("patch_central_database", "test_technique")
async def test_trial_count_is_part_of_the_run_identity_async() -> None:
    target = MockPromptTarget()
    unset = _make_scenario(target=target, trials=None)
    await unset.initialize_async()
    single = _make_scenario(target=target, trials=1)
    await single.initialize_async()
    repeated = _make_scenario(target=target, trials=2)
    await repeated.initialize_async()

    # A scenario that defaults to one trial leaves a single trial out of its identity, so a
    # single-trial run has the identity and eval hash of a run saved before trials existed.
    assert "trials_per_objective" not in single._get_identity_params()
    single_identity = single._build_scenario_identifier()
    unset_identity = unset._build_scenario_identifier()
    assert single_identity.hash == unset_identity.hash
    assert (
        ScenarioEvaluationIdentifier(single_identity).eval_hash
        == ScenarioEvaluationIdentifier(unset_identity).eval_hash
    )
    assert repeated._get_identity_params()["trials_per_objective"] == 2


class _FiveTrialScenario(_MatrixScenario):
    TRIALS_PER_OBJECTIVE = 5


@pytest.mark.parametrize(
    ("scenario_class", "identity_params", "expected"),
    [
        # A single trial, and runs saved before trials existed, have no count in their identity.
        (_MatrixScenario, {"marker": "saved"}, {"marker": "saved", "trials_per_objective": 1}),
        (_MatrixScenario, {"trials_per_objective": 3}, {"trials_per_objective": 3}),
        # A missing count is one trial even where the class default is more.
        (_FiveTrialScenario, {}, {"trials_per_objective": 1}),
        # Scenarios that don't offer trials get no count.
        (TextAdaptive, {"marker": "saved"}, {"marker": "saved"}),
    ],
)
def test_run_params_from_identity_read_a_missing_trial_count_as_one(
    scenario_class: type[Scenario], identity_params: dict[str, object], expected: dict[str, object]
) -> None:
    assert scenario_class.get_run_params_from_identity(identity_params=identity_params) == expected


@pytest.mark.usefixtures("patch_central_database", "test_technique")
async def test_trials_must_be_positive_async() -> None:
    scenario = _make_scenario(target=MockPromptTarget(), trials=0)
    with pytest.raises(ValueError, match="trials_per_objective must be at least 1"):
        await scenario.initialize_async()


@pytest.mark.usefixtures("patch_central_database", "test_technique")
async def test_estimate_repeats_every_component_per_trial_async() -> None:
    target = MockPromptTarget()
    single = await _make_scenario(target=target, trials=None).get_run_size_estimate_async()
    estimate = await _make_scenario(target=target, trials=3).get_run_size_estimate_async()

    assert estimate.estimated_attack_count == 3 * single.estimated_attack_count
    assert [component.count for component in estimate.components] == [
        3 * component.count for component in single.components
    ]
    assert all(
        component.factors[-1].label == "trials per objective" and component.factors[-1].count == 3
        for component in estimate.components
    )
    assert estimate.effective_parameters["trials_per_objective"] == 3
    assert "Each objective runs 3 independent trials." in estimate.note


def test_trials_default_comes_from_the_scenario_class() -> None:
    [parameter] = [p for p in _MatrixScenario.supported_parameters() if p.name == "trials_per_objective"]
    assert parameter.default == 1
    assert parameter.param_type is int


@pytest.mark.parametrize("scenario_class", [TextAdaptive, ImageTechniqueAdaptive])
def test_adaptive_scenarios_do_not_offer_trials(scenario_class: type[Scenario]) -> None:
    assert "trials_per_objective" not in {parameter.name for parameter in scenario_class.supported_parameters()}
