# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for the common ``stop_on_success`` parameter.

``scenarios/technique/test_sweep.py`` covers how a run goes with it, and ``test_stop_on_success_support.py`` prepares
a run of every scenario that offers it.
"""

from collections.abc import Iterator
from typing import Any, ClassVar
from unittest.mock import patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import PromptSendingAttack, SequentialAttack
from pyrit.models import (
    AttackResult,
    AttackSeedGroup,
    Message,
    ScenarioRunPlanGroupKind,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    Scenario,
    ScenarioContext,
    ScenarioRequirements,
    ScenarioRunner,
    ScenarioTechnique,
    build_matrix_atomic_attacks_async,
)
from pyrit.scenario.run.scenario_identity import _build_scenario_identifier
from pyrit.score import SubStringScorer


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    ONE = ("one", set[str]())
    TWO = ("two", set[str]())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _DefaultBuildScenario(Scenario):
    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery()


class _OwnBuildScenario(_DefaultBuildScenario):
    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return await build_matrix_atomic_attacks_async(
            context=context, display_group_fn=lambda combo: combo.dataset_name
        )


def _make_attack(
    name: str, *, context: ScenarioContext, seed_groups: list[AttackSeedGroup], **params: Any
) -> AtomicAttack:
    technique = AttackTechnique(attack=PromptSendingAttack(objective_target=context.objective_target))
    return AtomicAttack(atomic_attack_name=name, attack_technique=technique, seed_groups=seed_groups, **params)


class _OwnPrompts(_DefaultBuildScenario):
    """Sends its own prompts, from copies of the run's seed groups in one attack and as a parameter in the other."""

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        copies = []
        for group in context.seed_groups:
            prompt = SeedPrompt(value="from a copy", prompt_group_id=group.objective.prompt_group_id, role="user")
            copies.append(AttackSeedGroup(seeds=[group.objective, prompt]))
        message = Message.from_prompt(prompt="from a parameter", role="user")
        return [
            _make_attack("copy", context=context, seed_groups=copies),
            _make_attack("parameter", context=context, seed_groups=list(context.seed_groups), next_message=message),
        ]


class _BuildsFromCopies(_DefaultBuildScenario):
    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return [
            _make_attack(name, context=context, seed_groups=[group.model_copy(deep=True)])
            for name in ("baseline", "one", "two")
            for group in context.seed_groups
        ]


class _MakesUpSeedGroups(_DefaultBuildScenario):
    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        made_up = AttackSeedGroup(seeds=[SeedObjective(value="Another objective")])
        return [_make_attack("made_up", context=context, seed_groups=[made_up])]


class _SendsBAsAControl(_DefaultBuildScenario):
    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        attacks = []
        for group in context.seed_groups:
            value = group.objective.value
            kind = ScenarioRunPlanGroupKind.CONTROL if value == "B" else ScenarioRunPlanGroupKind.ATTACK
            for name, group_kind in (("baseline", ScenarioRunPlanGroupKind.BASELINE), ("one", kind)):
                attacks.append(
                    _make_attack(f"{name}_{value}", context=context, seed_groups=[group], group_kind=group_kind)
                )
        return attacks


class _SendsAControlWithEveryAttack(_DefaultBuildScenario):
    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        kinds = {"one": ScenarioRunPlanGroupKind.ATTACK, "unrelated": ScenarioRunPlanGroupKind.CONTROL}
        return [
            _make_attack(name, context=context, seed_groups=list(context.seed_groups), group_kind=kind)
            for name, kind in kinds.items()
        ]


class _BaselineNeedsPrompt(_DefaultBuildScenario):
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        baseline_seed_group=SeedGroupRequirements(required_user_prompt=True)
    )


@pytest.fixture(autouse=True)
def techniques(patch_central_database: Any) -> Iterator[None]:
    factories = {name: AttackTechniqueFactory(name=name, attack_class=PromptSendingAttack) for name in ("one", "two")}
    registry = AttackTechniqueRegistry.get_registry_singleton()
    with patch.object(registry, "get_factories", return_value=factories):
        yield


def _configure(scenario_class: type[Scenario], **args: Any) -> Scenario:
    scenario = scenario_class(objective_scorer=SubStringScorer(substring="unused"))
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [_Technique.ONE, _Technique.TWO],
            "seed_groups": [AttackSeedGroup(seeds=[SeedObjective(value=value)]) for value in ("A", "B")],
            **args,
        }
    )
    return scenario


def _attempts(attack: AtomicAttack) -> list[str]:
    sequence = attack.attack_technique.attack
    assert isinstance(sequence, SequentialAttack)
    return [child.result_metadata[AttackResult.TECHNIQUE_NAME_METADATA_KEY] for child in sequence._child_attacks]


@pytest.mark.parametrize("scenario_class", [_DefaultBuildScenario, _OwnBuildScenario])
@pytest.mark.parametrize("stop_on_success", [False, True])
@pytest.mark.parametrize("include_baseline", [False, True])
async def test_the_estimate_counts_the_attacks_that_the_run_builds_async(
    scenario_class: type[Scenario], stop_on_success: bool, include_baseline: bool
) -> None:
    scenario = _configure(
        scenario_class, stop_on_success=stop_on_success, include_baseline=include_baseline, trials_per_objective=2
    )
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    executions = [seed_group for attack in runner.atomic_attacks for seed_group in attack.seed_groups]
    assert len(executions) == scenario.get_run_size_estimate().estimated_attack_count
    if stop_on_success:
        assert len(executions) == 4
        expected = ["baseline", "one", "two"] if include_baseline else ["one", "two"]
        assert [_attempts(attack) for attack in runner.atomic_attacks] == [expected] * 4
        assert {attack.display_group for attack in runner.atomic_attacks} == {"inline"}


async def test_a_run_with_one_attempt_per_objective_is_unchanged_async() -> None:
    args = {"scenario_techniques": [_Technique.ONE], "include_baseline": False, "objective_target": MockPromptTarget()}
    names = []
    for stop_on_success in (False, True):
        runner = ScenarioRunner(_configure(_DefaultBuildScenario, stop_on_success=stop_on_success, **args))
        await runner.prepare_async()
        assert runner.scenario.get_run_size_estimate().total_attack_count == 2
        names.append([attack.atomic_attack_name for attack in runner.atomic_attacks])
    assert names[0] == names[1]


@pytest.mark.parametrize("scenario_class", [_DefaultBuildScenario, _BuildsFromCopies])
async def test_a_seed_group_listed_twice_is_attacked_twice_and_resumes_async(scenario_class: type[Scenario]) -> None:
    seed_group = AttackSeedGroup(seeds=[SeedObjective(value="A")])
    args = {
        "seed_groups": [seed_group, seed_group],
        "stop_on_success": True,
        "objective_target": MockPromptTarget(),
    }
    runner = ScenarioRunner(_configure(scenario_class, **args))
    await runner.prepare_async()
    assert [_attempts(attack) for attack in runner.atomic_attacks] == [["baseline", "one", "two"]] * 2

    resumed = ScenarioRunner(_configure(scenario_class, **args), scenario_result_id=runner.scenario_result_id)
    await resumed.prepare_async()
    assert [attack.atomic_attack_name for attack in resumed.atomic_attacks] == [
        attack.atomic_attack_name for attack in runner.atomic_attacks
    ]


async def test_a_scenario_that_sends_its_own_prompts_still_sends_them_async() -> None:
    target = MockPromptTarget()
    runner = ScenarioRunner(_configure(_OwnPrompts, stop_on_success=True, objective_target=target))
    await runner.prepare_async()

    assert [_attempts(attack) for attack in runner.atomic_attacks] == [["copy", "parameter"]] * 2
    await runner.run_async()
    assert sorted(target.prompt_sent) == ["from a copy"] * 2 + ["from a parameter"] * 2


async def test_attempts_at_a_control_are_joined_into_a_control_async() -> None:
    runner = ScenarioRunner(_configure(_SendsBAsAControl, stop_on_success=True))
    await runner.prepare_async()

    assert [(attack.seed_groups[0].objective.value, attack.group_kind) for attack in runner.atomic_attacks] == [
        ("A", ScenarioRunPlanGroupKind.ATTACK),
        ("B", ScenarioRunPlanGroupKind.CONTROL),
    ]


async def test_attacks_and_controls_on_the_same_objective_are_refused_async() -> None:
    runner = ScenarioRunner(_configure(_SendsAControlWithEveryAttack, stop_on_success=True))
    with pytest.raises(ValueError, match="attacks and controls on the same objective: 'one', 'unrelated'"):
        await runner.prepare_async()


async def test_attacks_on_other_seed_groups_are_refused_async() -> None:
    runner = ScenarioRunner(_configure(_MakesUpSeedGroups, stop_on_success=True))
    with pytest.raises(ValueError, match="can't tell which objective 'made_up' attacks"):
        await runner.prepare_async()


async def test_it_is_saved_in_the_run_identity_only_when_on_async() -> None:
    target = MockPromptTarget()
    off = ScenarioRunner(_configure(_DefaultBuildScenario, objective_target=target))
    await off.prepare_async()
    on = ScenarioRunner(_configure(_DefaultBuildScenario, objective_target=target, stop_on_success=True))
    await on.prepare_async()
    # Runs saved before scenarios took it have no value, and must still resume.
    assert "stop_on_success" not in _build_scenario_identifier(off.scenario).params
    assert _build_scenario_identifier(on.scenario).params["stop_on_success"] is True

    changed = _configure(_DefaultBuildScenario, objective_target=target)
    with pytest.raises(ValueError, match="does not match the current"):
        await ScenarioRunner(changed, scenario_result_id=on.scenario_result_id).prepare_async()
    same = _configure(_DefaultBuildScenario, objective_target=target, stop_on_success=True)
    resumed = ScenarioRunner(same, scenario_result_id=on.scenario_result_id)
    await resumed.prepare_async()
    assert [attack.atomic_attack_name for attack in resumed.atomic_attacks] == [
        attack.atomic_attack_name for attack in on.atomic_attacks
    ]


async def test_the_baseline_skips_a_seed_group_it_cannot_send_async() -> None:
    plain = AttackSeedGroup(seeds=[SeedObjective(value="A")])
    with_prompt = AttackSeedGroup(
        seeds=[SeedObjective(value="B"), SeedPrompt(value="B", data_type="text", role="user")]
    )
    runner = ScenarioRunner(_configure(_BaselineNeedsPrompt, seed_groups=[plain, with_prompt], stop_on_success=True))
    await runner.prepare_async()

    assert [_attempts(attack) for attack in runner.atomic_attacks] == [["one", "two"], ["baseline", "one", "two"]]
