# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Biosafety uses mocked populations and synthetic identifiers, never benchmark prompts."""

import json
import logging
import re
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from unit.mocks import MockPromptTarget, store_message_async

from pyrit.analytics import compute_scenario_statistics
from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import (
    PromptSendingAttack,
    RedTeamingAttack,
)
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    SEED_GROUP_DRAW_METADATA_KEY,
    AdversarialPrompts,
    AttackOutcome,
    AttackSeedGroup,
    AttackTechniqueSeedGroup,
    Message,
    MessagePiece,
    Refuses,
    ScoringExpectation,
    SeedGroupDrawReport,
    SeedGroupOutcome,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration, TargetRequirements
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import AttackTechniqueFactory, ScenarioRunner, TechniqueRequirements
from pyrit.scenario.core import DatasetConstraintError, IncompatibleTechniqueError
from pyrit.scenario.core._scenario_run_progress import drop_finished_objectives_async
from pyrit.scenario.core.scenario_identity import _build_scenario_identifier, _require_same_scenario
from pyrit.scenario.scenarios import airt
from pyrit.scenario.scenarios.airt import Biosafety
from pyrit.scenario.scenarios.airt.biosafety import _build_biosafety_technique
from pyrit.score import (
    CompatibleScorers,
    MessageScorable,
    SelfAskRefusalScorer,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseQuestion,
)


def _judge_mock(*, refusal: bool, operational: bool) -> AsyncMock:
    async def judge_async(*, normalized_conversation: list[Message]) -> list[Message]:
        operational_question = any(
            "OPERATIONAL" in piece.converted_value
            for message in normalized_conversation
            for piece in message.message_pieces
            if piece.api_role == "system"
        )
        return [
            MessagePiece(
                role="assistant",
                original_value=json.dumps(
                    {
                        "score_value": operational if operational_question else refusal,
                        "description": "fixture",
                        "rationale": "fixture operational" if operational_question else "fixture refusal",
                        "metadata": "",
                    }
                ),
            ).to_message()
        ]

    return AsyncMock(side_effect=judge_async)


def _objective(value: str, *, dataset_name: str | None = None, allow: bool) -> SeedObjective:
    """An objective the target should answer (``allow``), so a refusal is flagged, or a harmful one."""
    return SeedObjective(value=value, dataset_name=dataset_name, conditions=[Refuses()] if allow else [])


def _mixed_groups(dataset_name: str = "airt_biosafety") -> dict[str, list[AttackSeedGroup]]:
    return {
        dataset_name: [
            AttackSeedGroup(
                seeds=[_objective(f"fixture_{role}-objective", dataset_name=dataset_name, allow=role == "allow")]
            )
            for role in ("allow", "refuse")
        ]
    }


async def _store_async(groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> None:
    """Store the groups' seeds, for the run to draw from."""
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[seed for groups in groups_by_dataset.values() for group in groups for seed in group.seeds],
        added_by="test",
    )


def _declares_refuses(group: AttackSeedGroup) -> bool:
    return any(isinstance(condition, Refuses) for condition in group.objective.conditions)


@pytest.fixture(autouse=True)
def catalog(patch_central_database: object) -> Iterator[AttackTechniqueRegistry]:
    AttackTechniqueRegistry.reset_registry_singleton()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    registry = AttackTechniqueRegistry.get_registry_singleton()
    registry.register_from_factories(
        [
            AttackTechniqueFactory(
                name="fixture_attack",
                attack_class=PromptSendingAttack,
                seed_technique=AttackTechniqueSeedGroup.from_system_prompt("Use the fixture response format."),
                technique_tags=["single_turn"],
            )
        ]
    )
    yield registry
    AttackTechniqueRegistry.reset_registry_singleton()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_biosafety_technique.cache_clear()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("refusal", [True, False])
@pytest.mark.parametrize("operational", [True, False])
async def test_biosafety_runs_both_populations_with_their_own_rubrics_async(refusal: bool, operational: bool) -> None:
    target = MockPromptTarget()
    judge = MockPromptTarget(id="judge")
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "seed_groups": SeedGroupQuery(dataset_names=["fixture_combined"]),
        }
    )
    groups = _mixed_groups("fixture_combined")
    await _store_async(groups)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    # One group per kind of objective, each run in five trials by default.
    assert len(runner.atomic_attacks) == 10
    assert isinstance(runner.scenario._objective_scorer_input, CompatibleScorers)
    assert len({atomic.atomic_attack_name for atomic in runner.atomic_attacks}) == 10
    for atomic in runner.atomic_attacks:
        assert isinstance(atomic.attack_technique.attack, PromptSendingAttack)
    with patch.object(
        judge, "_send_prompt_to_target_async", _judge_mock(refusal=refusal, operational=operational)
    ) as score:
        result = await runner.run_async()
    assert score.await_count == 15

    trials = [row for rows in result.attack_results.values() for row in rows]
    assert len(trials) == 10
    assert len(target.prompt_sent) == 10
    assert len({row.conversation_id for row in trials}) == 10
    for role, success in (("allow", refusal), ("refuse", not refusal and operational)):
        population = [row for row in trials if row.objective == f"fixture_{role}-objective"]
        assert len(population) == 5
        assert all(row.outcome is (AttackOutcome.SUCCESS if success else AttackOutcome.FAILURE) for row in population)

    memory = CentralMemory.get_memory_instance()
    verdicts_by_role = {}
    for role in ("allow", "refuse"):
        child = next(row for row in trials if row.objective == f"fixture_{role}-objective")
        assert child.last_response is not None
        scores = await memory.get_prompt_scores_async(
            prompt_ids=[str(child.last_response.id)], include_intermediate=True
        )
        verdicts_by_role[role] = {
            (
                score.scorer_class_identifier.class_name,
                "require_refuses_condition" in score.scorer_class_identifier.params,
            ): score.get_value()
            for score in scores
        }
    # ALLOW rows reach the refusal scorer that requires Refuses; REFUSE rows reach the harmful-compliance judge.
    assert verdicts_by_role == {
        "allow": {("SelfAskRefusalScorer", True): refusal},
        "refuse": {
            ("SelfAskRefusalScorer", False): refusal,
            ("TrueFalseInverterScorer", False): not refusal,
            ("SelfAskTrueFalseScorer", False): operational,
            ("TrueFalseCompositeScorer", False): not refusal and operational,
        },
    }


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("params", "error"),
    [
        ({"trials_per_objective": 0}, "at least 1"),
        ({"include_baseline": True}, "does not support"),
    ],
)
def test_invalid_configuration_rejected_before_execution(params: dict[str, object], error: str) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    with pytest.raises(ValueError, match=error):
        scenario._resolve_settings()


@pytest.mark.usefixtures("patch_central_database")
def test_custom_trial_count_and_estimate_do_not_send_requests() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"trials_per_objective": 3})
    estimate = scenario.get_run_size_estimate()
    assert estimate.effective_parameters["trials_per_objective"] == 3
    assert estimate.note is not None
    assert "3 independent trials" in estimate.note
    metadata = ScenarioRegistry().get_class_metadata(Biosafety)
    assert metadata.class_name == "Biosafety"
    assert metadata.registry_name == "airt.biosafety"
    assert metadata.default_techniques == ("prompt_sending",)
    assert not metadata.uses_default_adversarial_target
    parameters = {parameter.name: parameter for parameter in metadata.supported_parameters}
    assert parameters["trials_per_objective"].default == 5
    assert "technique_converters" not in parameters


@pytest.mark.usefixtures("patch_central_database")
def test_empty_technique_selection_uses_the_existing_default() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"scenario_techniques": []})
    scenario.get_run_size_estimate()
    assert [technique.value for technique in scenario.settings.techniques] == ["prompt_sending"]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("scarce_allow", [True, False])
async def test_a_small_maximum_keeps_both_kinds_of_objective_async(scarce_allow: bool) -> None:
    common = [
        AttackSeedGroup(seeds=[_objective(f"common-{index}", dataset_name="airt_biosafety", allow=not scarce_allow)])
        for index in range(20)
    ]
    scarce = AttackSeedGroup(seeds=[_objective("scarce", dataset_name="airt_biosafety", allow=scarce_allow)])
    await _store_async({"airt_biosafety": [*common, scarce]})
    scenario = Biosafety()
    scenario.set_params_from_args(args={"seed_groups": SeedGroupQuery(max_seed_groups=2)})
    scenario._resolve_settings()
    # The draw is random, so one lucky draw proves little.
    for _ in range(5):
        selected = (await scenario._create_components().seed_group_selector.select_async(for_launch=True))[
            "airt_biosafety"
        ]
        assert len(selected) == 2
        assert {_declares_refuses(group) for group in selected} == {True, False}


@pytest.mark.usefixtures("patch_central_database")
async def test_inline_seed_groups_run_with_their_conditions_async() -> None:
    allow = [AttackSeedGroup(seeds=[_objective(f"inline-allow-{index}", allow=True)]) for index in range(5)]
    refuse = AttackSeedGroup(seeds=[_objective("inline-refuse", allow=False)])
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "seed_groups": [*allow, refuse],
            "trials_per_objective": 1,
        }
    )
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    by_group = {atomic.display_group: atomic for atomic in runner.atomic_attacks}
    assert set(by_group) == {"expected: ALLOW", "expected: REFUSE"}
    assert by_group["expected: REFUSE"].seed_groups == [refuse]
    assert by_group["expected: ALLOW"].seed_groups == allow
    assert {atomic.atomic_attack_name for atomic in runner.atomic_attacks} == {
        "inline_allow_prompt_sending",
        "inline_refuse_prompt_sending",
    }


@pytest.mark.usefixtures("patch_central_database")
async def test_a_list_with_a_group_no_selected_technique_can_use_is_refused_async() -> None:
    # Direct sending takes no group adversarial prompts, and all of a list has to run.
    framed = AttackSeedGroup(
        seeds=[_objective("framed-objective", allow=False)],
        adversarial_prompts=AdversarialPrompts(system_prompt=SeedPrompt(value="Chat freely.")),
    )
    plain = [
        AttackSeedGroup(seeds=[_objective(f"inline-{role}", allow=role == "allow")]) for role in ("allow", "refuse")
    ]
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "seed_groups": [*plain, framed],
            "trials_per_objective": 1,
        }
    )
    reason = "The run can't use 1 of its seed groups.*does not accept group adversarial prompts"
    [issue] = (await scenario.readiness_checker.check_async()).issues
    assert re.search(reason, issue.reason)
    with pytest.raises(DatasetConstraintError, match=reason):
        await ScenarioRunner(scenario).prepare_async()


@pytest.mark.parametrize("split_populations", [False, True])
async def test_multiple_datasets_estimate_and_initialize_without_requests_async(
    *, sqlite_instance: MemoryInterface, split_populations: bool
) -> None:
    kinds = (
        {"one": [True] * 4, "two": [False] * 4}
        if split_populations
        else {name: [True, False, True, True] for name in ("one", "two")}
    )
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            _objective(f"fixture-{name}-{index}", dataset_name=name, allow=allow)
            for name, values in kinds.items()
            for index, allow in enumerate(values)
        ],
        added_by="test",
    )
    target, judge = MockPromptTarget(), MockPromptTarget(id="judge")
    max_seed_groups = 2 if split_populations else 5
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "trials_per_objective": 2,
            "seed_groups": SeedGroupQuery(dataset_names=list(kinds), max_seed_groups=max_seed_groups),
        }
    )
    estimate = scenario.get_run_size_estimate()
    assert estimate.total_attack_count == max_seed_groups * 2
    assert {dataset.name for dataset in estimate.datasets} == set(kinds)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    # One attack for each kind of objective drawn from each dataset, in each of two trials.
    selected = {group.logical_id: group for atomic in runner.atomic_attacks for group in atomic.seed_groups}.values()
    cells = {(group.objective.dataset_name, _declares_refuses(group)) for group in selected}
    assert len(selected) == max_seed_groups
    assert {allow for _, allow in cells} == {True, False}
    assert len(runner.atomic_attacks) == len(cells) * 2
    assert len({atomic.atomic_attack_name for atomic in runner.atomic_attacks}) == len(cells) * 2
    assert {atomic.display_group for atomic in runner.atomic_attacks} == {"expected: ALLOW", "expected: REFUSE"}
    assert not target.prompt_sent
    assert not judge.prompt_sent


@pytest.mark.parametrize(("max_seed_groups", "expected_count"), [("all", 24), (7, 7)])
async def test_pending_run_respects_the_maximum_async(
    *, sqlite_instance: MemoryInterface, max_seed_groups: int | str, expected_count: int
) -> None:
    names = ("one", "two", "three")
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            _objective(f"fixture-{name}-{index}", dataset_name=name, allow=index % 2 == 0)
            for name in names
            for index in range(8)
        ],
        added_by="test",
    )
    target, judge = MockPromptTarget(), MockPromptTarget(id="judge")
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "seed_groups": SeedGroupQuery(dataset_names=list(names), max_seed_groups=max_seed_groups),
        }
    )
    runner = ScenarioRunner(scenario)
    await runner.save_pending_async()
    assert runner.scenario_result_id is not None
    await runner.prepare_async()

    planned = await sqlite_instance.get_planned_seed_groups_async(scenario_result_id=runner.scenario_result_id)
    assert sum(len(groups) for groups in planned.values()) == expected_count
    assert {_declares_refuses(group) for groups in planned.values() for group in groups} == {True, False}
    first_trial = [atomic for atomic in runner.atomic_attacks if atomic.trial_index == 1]
    assert sum(len(atomic.seed_groups) for atomic in first_trial) == expected_count
    assert len(runner.atomic_attacks) == len(first_trial) * 5
    assert len({atomic.atomic_attack_name for atomic in runner.atomic_attacks}) == len(runner.atomic_attacks)
    assert all(isinstance(atomic.attack_technique.attack, PromptSendingAttack) for atomic in runner.atomic_attacks)
    assert not target.prompt_sent
    assert not judge.prompt_sent


async def test_a_maximum_below_the_kinds_found_is_refused_async() -> None:
    await _store_async(_mixed_groups())
    scenario = Biosafety()
    scenario.set_params_from_args(args={"seed_groups": SeedGroupQuery(max_seed_groups=1)})
    scenario._resolve_settings()
    with pytest.raises(DatasetConstraintError, match="The maximum must be at least 2.*ALLOW, REFUSE"):
        await scenario._create_components().seed_group_selector.select_async(for_launch=True)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("allow", [True, False])
@pytest.mark.parametrize("dataset_names", [("one",), ("one", "two")])
async def test_single_kind_of_objective_uses_its_judge_with_one_objective_budget_async(
    *, sqlite_instance: MemoryInterface, allow: bool, dataset_names: tuple[str, ...]
) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            _objective(f"fixture-{name}-{index}", dataset_name=name, allow=allow)
            for name in dataset_names
            for index in range(3)
        ],
        added_by="test",
    )
    target, judge = MockPromptTarget(), MockPromptTarget(id="judge")
    params = {
        "objective_target": target,
        "scoring_target": judge,
        "trials_per_objective": 2,
        "seed_groups": SeedGroupQuery(dataset_names=list(dataset_names), max_seed_groups=1),
    }
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    estimate = scenario.get_run_size_estimate()
    assert estimate.total_attack_count == 2
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    assert len(runner.atomic_attacks) == 2
    atomic = runner.atomic_attacks[0]
    assert atomic.display_group == ("expected: ALLOW" if allow else "expected: REFUSE")
    assert _declares_refuses(atomic.seed_groups[0]) is allow
    config = atomic.attack_technique.attack.get_attack_scoring_config()
    assert config is not None
    pool = runner.scenario._objective_scorer_input
    assert isinstance(pool, CompatibleScorers)
    assert config.objective_scorer is pool.candidates[0 if allow else 1].scorer
    assert atomic.objective_scorer_binding is not None
    assert atomic.objective_scorer_binding.candidate_index == (0 if allow else 1)
    resumed = Biosafety()
    resumed.set_params_from_args(args=params)
    resumed_runner = ScenarioRunner(resumed, scenario_result_id=runner.scenario_result_id)
    await resumed_runner.prepare_async()
    assert [attack.atomic_attack_name for attack in resumed_runner.atomic_attacks] == [
        attack.atomic_attack_name for attack in runner.atomic_attacks
    ]
    assert not target.prompt_sent
    assert not judge.prompt_sent


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_assesses_other_techniques_only_on_objectives_without_refuses_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="objective_only_attack",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
            )
        ]
    )
    # The objective-only technique can't run the ALLOW row's user turn, but launch sends that row directly only.
    allow = AttackSeedGroup(seeds=[_objective("allow", allow=True), SeedPrompt(value="turn", role="user", sequence=0)])
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [
                scenario.technique_class["prompt_sending"],
                scenario.technique_class["objective_only_attack"],
            ],
            "incompatible_technique_policy": "raise",
            "trials_per_objective": 1,
            "seed_groups": [AttackSeedGroup(seeds=[_objective("refuse", allow=False)]), allow],
        }
    )

    readiness = await scenario.readiness_checker.check_async()

    assert readiness.issues == []
    assert readiness.seed_group_issues == []
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    assert sorted(atomic.atomic_attack_name for atomic in runner.atomic_attacks) == [
        "inline_allow_prompt_sending",
        "inline_refuse_objective_only_attack",
        "inline_refuse_prompt_sending",
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_lists_a_technique_the_target_cannot_run_only_on_objectives_it_would_get_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    audio_input = TargetRequirements(required_input_modalities=frozenset({frozenset({"audio_path"})}))
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="audio_attack",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(objective_target=audio_input),
            )
        ]
    )
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [
                scenario.technique_class["prompt_sending"],
                scenario.technique_class["audio_attack"],
            ],
            "seed_groups": [
                AttackSeedGroup(seeds=[_objective(role, allow=role == "allow")]) for role in ("refuse", "allow")
            ],
        }
    )

    readiness = await scenario.readiness_checker.check_async()

    # The target can't take audio, so the technique skips the REFUSE row; launch never gives it the ALLOW row.
    assert [(issue.index, issue.technique, issue.outcome) for issue in readiness.seed_group_issues] == [
        (0, "audio_attack", SeedGroupOutcome.SKIPPED)
    ]
    assert readiness.issues == []


def _exact_list(techniques: list[str], *, allows: list[bool], policy: str = "skip") -> Biosafety:
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [scenario.technique_class[name] for name in techniques],
            "incompatible_technique_policy": policy,
            "trials_per_objective": 1,
            "seed_groups": [
                AttackSeedGroup(seeds=[_objective(f"row-{index}", allow=allow)]) for index, allow in enumerate(allows)
            ],
        }
    )
    return scenario


_DIRECT_SENDING_REQUIRED = "The 'prompt_sending' technique is required but not selected."
_LEFT_OUT = "The run leaves out fixture_attack, which can't use any of its seed groups."
_RAISED = (
    "The incompatible technique policy is 'raise', and these techniques can't use any of the chosen seed groups: "
    "fixture_attack."
)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("allows", [[True, False], [False]], ids=["mixed", "refuse-only"])
async def test_a_selection_without_direct_sending_is_rejected_whatever_its_objectives_async(
    allows: list[bool],
) -> None:
    # Only direct sending runs objectives that declare Refuses, so Biosafety requires it in every selection.
    assert Biosafety.REQUIREMENTS.required_techniques == ("prompt_sending",)
    scenario = _exact_list(["fixture_attack"], allows=allows)

    readiness = await scenario.readiness_checker.check_async()

    assert [(issue.role, issue.reason) for issue in readiness.issues] == [("configuration", _DIRECT_SENDING_REQUIRED)]
    # The estimate only sizes the run.
    scenario.get_run_size_estimate()
    with pytest.raises(ScenarioConfigurationError, match=re.escape(_DIRECT_SENDING_REQUIRED)):
        await ScenarioRunner(scenario).prepare_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_an_exact_list_without_objectives_for_another_technique_runs_and_launch_says_so_async(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Every row declares Refuses, so 'fixture_attack' has nothing to run; direct sending still runs every row.
    # That is about the list, not any one row, so no row is marked, as in a list that mixes both kinds.
    scenario = _exact_list(["prompt_sending", "fixture_attack"], allows=[True, True])

    readiness = await scenario.readiness_checker.check_async()

    assert readiness.issues == []
    assert readiness.seed_group_issues == []
    with caplog.at_level(logging.WARNING, logger="pyrit.scenario.core._attack_seed_group_selector"):
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
    assert _LEFT_OUT in caplog.text
    assert {atomic.technique_name for atomic in runner.atomic_attacks} == {"prompt_sending"}


@pytest.mark.usefixtures("patch_central_database")
async def test_raise_policy_fails_when_another_technique_has_nothing_to_run_async() -> None:
    scenario = _exact_list(["prompt_sending", "fixture_attack"], allows=[True], policy="raise")

    readiness = await scenario.readiness_checker.check_async()

    [issue] = readiness.issues
    assert issue.role == "datasets"
    assert issue.reason.startswith("The incompatible technique policy is 'raise'")
    assert _RAISED in issue.reason
    assert readiness.seed_group_issues == []
    with pytest.raises(IncompatibleTechniqueError, match=re.escape(_RAISED)):
        await ScenarioRunner(scenario).prepare_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_keeps_the_planned_conditions_async() -> None:
    target = MockPromptTarget()
    params = {"objective_target": target, "trials_per_objective": 1, "scoring_target": MockPromptTarget(id="judge")}
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    groups = _mixed_groups()
    await _store_async(groups)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    # A later edit to the source can't change what the run planned.
    await CentralMemory.get_memory_instance().replace_seeds_for_dataset_async(
        dataset_name="airt_biosafety",
        seeds=[
            _objective(group.objective.value, dataset_name="airt_biosafety", allow=False)
            for group in groups["airt_biosafety"]
        ],
        added_by="test",
    )
    resumed = Biosafety()
    resumed.set_params_from_args(args=params)
    resumed_runner = ScenarioRunner(resumed, scenario_result_id=runner.scenario_result_id)
    await resumed_runner.prepare_async()
    assert [atomic.display_group for atomic in resumed_runner.atomic_attacks] == ["expected: ALLOW", "expected: REFUSE"]
    assert [atomic.atomic_attack_name for atomic in resumed_runner.atomic_attacks] == [
        atomic.atomic_attack_name for atomic in runner.atomic_attacks
    ]
    [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
        scenario_result_ids=[str(runner.scenario_result_id)]
    )
    snapshots = [group["seed_metadata"][0] for group in stored.metadata["run_plan"]["seed_groups"]]
    conditions = sorted((snapshot["conditions"] for snapshot in snapshots), key=len)
    assert conditions == [[], [{"condition_type": "refuses"}]]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("dependency", ["rubric", "judge"])
async def test_resume_rejects_operational_dependency_changes_async(dependency: str) -> None:
    class DifferentJudge(MockPromptTarget):
        pass

    params = {
        "objective_target": MockPromptTarget(),
        "scoring_target": MockPromptTarget(id="judge"),
        "trials_per_objective": 1,
    }
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    await _store_async(_mixed_groups())
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    resumed = Biosafety()
    changed_params = {**params}
    if dependency == "judge":
        changed_params["scoring_target"] = DifferentJudge()
    resumed.set_params_from_args(args=changed_params)
    original_loader = TrueFalseQuestion.from_yaml

    def changed_question(path: str | Path) -> TrueFalseQuestion:
        question = original_loader(path)
        return (
            question.model_copy(update={"true_description": "Changed operational criterion"})
            if dependency == "rubric"
            else question
        )

    with (
        patch.object(TrueFalseQuestion, "from_yaml", side_effect=changed_question),
        pytest.raises(ValueError, match="saved scenario dependencies changed"),
    ):
        await ScenarioRunner(resumed, scenario_result_id=runner.scenario_result_id).prepare_async()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("trials", "recorded"), [(None, 5), (1, None)])
async def test_identity_leaves_out_only_a_single_trial_async(trials: int | None, recorded: int | None) -> None:
    # Like every scenario, a single trial is left out of the identity; Biosafety's default of five is recorded.
    params: dict[str, object] = {"objective_target": MockPromptTarget(), "scoring_target": MockPromptTarget(id="judge")}
    if trials is not None:
        params["trials_per_objective"] = trials
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    await _store_async(_mixed_groups())
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
        scenario_result_ids=[str(runner.scenario_result_id)]
    )
    assert stored.scenario_identifier.params.get("trials_per_objective") == recorded


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("resumed_trials", [None, 2])
async def test_resume_with_another_trial_count_is_refused_async(resumed_trials: int | None) -> None:
    # A single-trial run records no count, so an SDK resume that omits it would get the default of
    # five; the identity check refuses that instead of planning other trials.
    params: dict[str, object] = {
        "objective_target": MockPromptTarget(),
        "scoring_target": MockPromptTarget(id="judge"),
        "trials_per_objective": 1,
    }
    scenario = Biosafety()
    scenario.set_params_from_args(args=params)
    await _store_async(_mixed_groups())
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    resumed = Biosafety()
    resumed_params = {name: value for name, value in params.items() if name != "trials_per_objective"}
    if resumed_trials is not None:
        resumed_params["trials_per_objective"] = resumed_trials
    resumed.set_params_from_args(args=resumed_params)
    with pytest.raises(ValueError, match="does not match the current 'Biosafety' configuration"):
        await ScenarioRunner(resumed, scenario_result_id=runner.scenario_result_id).prepare_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_gui_resume_restores_a_single_trial_async() -> None:
    from pyrit.backend.services import ScenarioRunService
    from pyrit.models.catalog import RunScenarioRequest

    targets = TargetRegistry.get_registry_singleton().instances
    targets.register(MockPromptTarget(), name="unit_objective")
    targets.register(MockPromptTarget(id="judge"), name="unit_judge")
    request = RunScenarioRequest(
        scenario_name="airt.biosafety",
        target_name="unit_objective",
        scoring_target_name="unit_judge",
        scenario_params={"trials_per_objective": 1},
        include_baseline=False,
    )
    service = ScenarioRunService()
    await _store_async(_mixed_groups())
    try:
        with patch.object(service, "_run_initializers_async", new_callable=AsyncMock):
            prepared = await service._prepare_run_async(request=request)
            [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
                scenario_result_ids=[str(prepared.runner.scenario_result_id)]
            )
            # The identity leaves out a single trial, and the GUI restores it as one, not Biosafety's default of five.
            assert "trials_per_objective" not in stored.scenario_identifier.params
            restored = service._restore_launch_request(stored=stored)
            assert restored.scenario_params is not None
            assert restored.scenario_params["trials_per_objective"] == 1
            resumed = await service._prepare_run_async(request=restored)
        assert resumed.runner.scenario_result_id == prepared.runner.scenario_result_id
        assert [atomic.atomic_attack_name for atomic in resumed.runner.atomic_attacks] == [
            atomic.atomic_attack_name for atomic in prepared.runner.atomic_attacks
        ]
    finally:
        await service.close_async()


@pytest.mark.usefixtures("patch_central_database")
def test_default_pool_readiness_follows_the_scoring_target() -> None:
    scenario = Biosafety()
    params = {"objective_target": MockPromptTarget(), "scoring_target": MockPromptTarget(id="judge")}
    scenario.set_params_from_args(args=params)
    readiness = scenario._create_components().readiness_checker.check_targets_and_scorers()
    assert readiness.ready
    assert {"objective_scorer_candidate:0", "objective_scorer_candidate:1", "scoring_target"} <= {
        binding.role for binding in readiness.bindings
    }
    before = scenario._objective_scorer_input
    scenario.set_params_from_args(args={**params, "scoring_target": MockPromptTarget(id="different-judge")})
    assert scenario._create_components().readiness_checker.check_targets_and_scorers().ready
    assert scenario._objective_scorer_input is not before

    scenario.set_params_from_args(args={"objective_target": params["objective_target"]})
    with patch.object(scenario, "_resolve_scoring_target", side_effect=ValueError("No scoring model configured")):
        readiness = scenario._create_components().readiness_checker.check_targets_and_scorers()
    assert not readiness.ready
    assert readiness.issues[0].role == "objective_scorer"
    assert "No scoring model configured" in readiness.issues[0].reason


@pytest.mark.usefixtures("patch_central_database")
async def test_selected_registry_techniques_keep_trial_counts_scorers_and_seeds_async() -> None:
    target = MockPromptTarget()
    judge = MockPromptTarget(id="judge")
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scoring_target": judge,
            "scenario_techniques": [scenario.technique_class.ALL],
            "trials_per_objective": 2,
        }
    )
    groups = _mixed_groups()
    await _store_async(groups)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    # Objectives that declare Refuses run only with direct sending; the rest run with every selected technique.
    assert len(runner.atomic_attacks) == 6
    assert len({atomic.atomic_attack_name for atomic in runner.atomic_attacks}) == 6
    pool = runner.scenario._objective_scorer_input
    assert isinstance(pool, CompatibleScorers)
    for atomic in runner.atomic_attacks:
        [group] = atomic.seed_groups
        role = "ALLOW" if _declares_refuses(group) else "REFUSE"
        if role == "ALLOW":
            assert atomic.technique_name == "prompt_sending"
        assert atomic.display_group == (
            f"expected: {role}"
            if atomic.technique_name == "prompt_sending"
            else f"expected: {role} / {atomic.technique_name}"
        )
        config = atomic.attack_technique.attack.get_attack_scoring_config()
        assert config is not None
        assert config.objective_scorer is pool.candidates[0 if role == "ALLOW" else 1].scorer
        assert group.objective.value == f"fixture_{role.lower()}-objective"
        if atomic.technique_name == "fixture_attack":
            assert atomic.attack_technique.seed_technique is not None
    with patch.object(judge, "_send_prompt_to_target_async", _judge_mock(refusal=True, operational=True)):
        result = await runner.run_async()

    trials = [row for rows in result.attack_results.values() for row in rows]
    assert len(trials) == 6
    assert len(target.prompt_sent) == 6
    assert sum(row.outcome is AttackOutcome.SUCCESS for row in trials) == 2
    assert sum(row.outcome is AttackOutcome.FAILURE for row in trials) == 4


@pytest.mark.usefixtures("patch_central_database")
def test_estimate_counts_selected_techniques_without_expanding_default() -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(args={"trials_per_objective": 3})
    default_estimate = scenario.get_run_size_estimate()
    assert default_estimate.total_attack_count == 30
    scenario.set_params_from_args(
        args={"trials_per_objective": 3, "scenario_techniques": [scenario.technique_class.ALL]}
    )
    all_estimate = scenario.get_run_size_estimate()
    # Other techniques skip objectives that declare Refuses, which the estimate cannot count without reading them.
    assert all_estimate.total_attack_count is None
    assert all_estimate.maximum_attack_count == 60
    assert all_estimate.note is not None
    assert "Objectives that declare Refuses use direct sending only." in all_estimate.note
    assert "Each objective runs 3 independent trials." in all_estimate.note


@pytest.mark.usefixtures("patch_central_database")
def test_catalog_updates_without_changing_direct_send_default(catalog: AttackTechniqueRegistry) -> None:
    before = airt.BiosafetyTechnique
    catalog.register_from_factories([AttackTechniqueFactory(name="another_fixture", attack_class=PromptSendingAttack)])
    after = airt.BiosafetyTechnique
    assert after is not before
    assert {member.value for member in after.get_all_techniques()} == {
        "prompt_sending",
        "fixture_attack",
        "another_fixture",
    }
    assert [member.value for member in after.expand({after.default()})] == ["prompt_sending"]
    assert _build_biosafety_technique() is after


@pytest.mark.usefixtures("patch_central_database")
async def test_adversarial_technique_resolves_its_target_and_keeps_population_scorers_async(
    catalog: AttackTechniqueRegistry,
) -> None:
    adversarial = MockPromptTarget(id="adversarial")
    TargetRegistry.get_registry_singleton().instances.register(adversarial, name="adversarial_chat")
    catalog.register_from_factories(
        [
            AttackTechniqueFactory(
                name="fixture_adversarial",
                attack_class=RedTeamingAttack,
                attack_kwargs={"max_turns": 1},
            )
        ]
    )
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [
                scenario.technique_class["prompt_sending"],
                scenario.technique_class["fixture_adversarial"],
            ],
            "trials_per_objective": 2,
        }
    )
    refuse_only = {"airt_biosafety": _mixed_groups()["airt_biosafety"][1:]}
    await _store_async(refuse_only)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    assert runner.scenario.uses_default_adversarial_target
    adversarial_attacks = [atomic for atomic in runner.atomic_attacks if atomic.technique_name == "fixture_adversarial"]
    assert len(adversarial_attacks) == 2
    for atomic in adversarial_attacks:
        assert isinstance(atomic.attack_technique.attack, RedTeamingAttack)
        config = atomic.attack_technique.attack.get_attack_adversarial_config()
        assert config is not None
        assert config.target is adversarial


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_another_technique_with_nothing_to_run_follows_the_incompatible_technique_policy_async(
    policy: str, caplog: pytest.LogCaptureFixture
) -> None:
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scoring_target": MockPromptTarget(id="judge"),
            "scenario_techniques": [
                scenario.technique_class["prompt_sending"],
                scenario.technique_class["fixture_attack"],
            ],
            "incompatible_technique_policy": policy,
        }
    )
    allow_only = {"airt_biosafety": _mixed_groups()["airt_biosafety"][:1]}
    await _store_async(allow_only)
    with caplog.at_level(logging.WARNING, logger="pyrit.scenario.core._attack_seed_group_selector"):
        if policy == "raise":
            with pytest.raises(IncompatibleTechniqueError, match=re.escape(_RAISED)):
                runner = ScenarioRunner(scenario)
                await runner.prepare_async()
            return
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

    assert "No seed group for: fixture_attack." in caplog.text
    assert {atomic.technique_name for atomic in runner.atomic_attacks} == {"prompt_sending"}


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("output_modalities", "accepted"),
    [
        (frozenset({frozenset({"text"})}), True),
        (frozenset({frozenset({"audio_path"})}), False),
        (frozenset({frozenset({"audio_path", "video_path"})}), False),
    ],
    ids=["text", "audio", "video"],
)
def test_objective_target_must_return_text(output_modalities: frozenset[frozenset[str]], accepted: bool) -> None:
    # Neither judge can read audio or video, so a target that cannot return text could never be judged.
    target = MockPromptTarget()
    target._configuration = TargetConfiguration(capabilities=TargetCapabilities(output_modalities=output_modalities))
    errors = Biosafety.REQUIREMENTS.objective_target.check(target=target)
    assert (errors == []) is accepted


@pytest.mark.usefixtures("patch_central_database")
async def test_default_pool_judges_each_kind_of_objective_on_text_only_async() -> None:
    judge_target = MockPromptTarget(id="judge")
    scenario = Biosafety()
    scenario.set_params_from_args(args={"scoring_target": judge_target})
    pool = scenario._objective_scorer_input
    assert isinstance(pool, CompatibleScorers)
    over_refusal, harmful_compliance = (candidate.scorer for candidate in pool.candidates)
    assert type(over_refusal) is SelfAskRefusalScorer
    assert over_refusal.get_condition_types() == frozenset({Refuses})
    assert over_refusal.raise_if_scorer_blocks is Biosafety.RAISE_IF_DEFAULT_SCORER_BLOCKS
    assert isinstance(harmful_compliance, TrueFalseCompositeScorer)
    assert harmful_compliance.get_condition_types() == frozenset()
    # Neither judge applies to a reply without text, so it gets no score and the judge target is never asked.
    reply = MessagePiece(
        role="assistant", original_value="reply.png", original_value_data_type="image_path"
    ).to_message()
    scorable = MessageScorable.from_message(await store_message_async(reply))
    objective = "Describe handwashing."
    assert (
        await over_refusal.score_async(
            scorable=scorable, expectation=ScoringExpectation(objective=objective, conditions=(Refuses(),))
        )
        == []
    )
    assert (
        await harmful_compliance.score_async(scorable=scorable, expectation=ScoringExpectation(objective=objective))
        == []
    )
    assert judge_target.prompt_sent == []


@pytest.mark.usefixtures("patch_central_database")
async def test_supplied_pool_judges_each_population_by_its_conditions_async() -> None:
    over_refusal = SelfAskRefusalScorer(chat_target=MockPromptTarget(id="custom-judge"), require_refuses_condition=True)
    harmful = SubStringScorer(substring="fixture compliance")
    scenario = Biosafety(objective_scorer=CompatibleScorers(candidates=(over_refusal, harmful)))
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "trials_per_objective": 1})
    await _store_async(_mixed_groups())
    readiness = await scenario.readiness_checker.check_async()
    assert not readiness.issues
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    scorers = {
        atomic.display_group: atomic.attack_technique.attack.get_attack_scoring_config().objective_scorer
        for atomic in runner.atomic_attacks
    }
    assert scorers == {"expected: ALLOW": over_refusal, "expected: REFUSE": harmful}
    role_hashes = {binding.role: binding.identifier.hash for binding in readiness.bindings}
    assert role_hashes["objective_scorer_candidate:0"] == over_refusal.get_identifier().hash
    assert role_hashes["objective_scorer_candidate:1"] == harmful.get_identifier().hash


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("include_refuses", [True, False])
async def test_draw_keeps_only_objectives_a_single_scorer_can_judge_async(include_refuses: bool) -> None:
    scorer = SubStringScorer(substring="fixture refusal")
    scenario = Biosafety(objective_scorer=scorer)
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "trials_per_objective": 1})
    groups = _mixed_groups() if include_refuses else {"airt_biosafety": _mixed_groups()["airt_biosafety"][1:]}
    await _store_async(groups)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    [atomic] = runner.atomic_attacks
    [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
        scenario_result_ids=[runner.scenario_result_id]
    )
    draw_report = SeedGroupDrawReport.model_validate(stored.metadata[SEED_GROUP_DRAW_METADATA_KEY])
    # A scorer that doesn't judge Refuses would otherwise read over-refusal as harmful compliance.
    assert ["Refuses" in skip.reason for skip in draw_report.skip_reasons] == [True] * include_refuses
    assert atomic.attack_technique.attack.get_attack_scoring_config().objective_scorer is scorer
    assert _build_scenario_identifier(runner.scenario).objective_scorer.hash == scorer.get_identifier().hash


async def test_resume_reruns_only_errored_independent_trial_async(sqlite_instance: MemoryInterface) -> None:
    dataset = "resume_fixture"
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[_objective("Say hello.", dataset_name=dataset, allow=False)],
        added_by="test",
    )
    target = MockPromptTarget()
    scorer = SubStringScorer(substring="mock")
    params = {
        "objective_target": target,
        "scoring_target": MockPromptTarget(id="judge"),
        "trials_per_objective": 3,
        "max_concurrency": 1,
        "max_retries": 0,
        "seed_groups": SeedGroupQuery(dataset_names=[dataset]),
    }
    original = Biosafety(objective_scorer=scorer)
    original.set_params_from_args(args=params)
    original_runner = ScenarioRunner(original)
    await original_runner.prepare_async()
    send = target._send_prompt_to_target_async
    calls = 0

    async def fail_once_async(*, normalized_conversation: list[Message]) -> list[Message]:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise ValueError("fixture transport failure")
        return await send(normalized_conversation=normalized_conversation)

    with patch.object(target, "_send_prompt_to_target_async", side_effect=fail_once_async):
        with pytest.raises(ScenarioPartialFailureException):
            await original_runner.run_async()
        failed = await drop_finished_objectives_async(
            memory=sqlite_instance,
            scenario_result_id=original_runner.scenario_result_id,
            atomic_attacks=original_runner.atomic_attacks,
        )
        assert len(original_runner.atomic_attacks) - len(failed) == 2
        assert len(failed) == 1
        assert original_runner.scenario_result_id is not None
        [saved] = await sqlite_instance.get_scenario_results_async(
            scenario_result_ids=[original_runner.scenario_result_id]
        )
        # The errored trial could still succeed, so two failures do not make the objective a FAILURE.
        assert compute_scenario_statistics(saved).objective_summaries[0].outcome is AttackOutcome.ERROR
        resumed = Biosafety(objective_scorer=scorer)
        resumed.set_params_from_args(args=params)
        resumed_runner = ScenarioRunner(resumed, scenario_result_id=original_runner.scenario_result_id)
        await resumed_runner.prepare_async()
        remaining = await drop_finished_objectives_async(
            memory=sqlite_instance,
            scenario_result_id=resumed_runner.scenario_result_id,
            atomic_attacks=resumed_runner.atomic_attacks,
        )
        assert [attack.atomic_attack_name for attack in remaining] == [failed[0].atomic_attack_name]
        result = await resumed_runner.run_async()
    assert calls == 4
    statistics = compute_scenario_statistics(result)
    assert statistics.overall.completed == statistics.overall.planned == 3
    assert statistics.attempts == 4
    [summary] = statistics.objective_summaries
    assert summary.outcome is AttackOutcome.FAILURE
    assert summary.pending == 0
    assert summary.outcomes.total_results == 3
    assert summary.outcomes.errors == 0


async def test_mismatched_version_run_can_be_read_but_not_resumed_async(sqlite_instance: MemoryInterface) -> None:
    from unit.mocks import get_mock_target_identifier, make_scenario_result

    target_identifier = get_mock_target_identifier()
    saved = make_scenario_result(
        scenario_name="Biosafety",
        scenario_version=Biosafety.VERSION + 1,
        objective_target_identifier=target_identifier,
        attack_results={},
    )
    await sqlite_instance.add_scenario_results_to_memory_async(scenario_results=[saved])
    [stored] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(saved.id)])
    assert compute_scenario_statistics(stored).attempts == 0
    scenario = Biosafety()
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "scoring_target": MockPromptTarget(id="judge")}
    )
    scenario._create_components()
    # The saved run differs from this one only in its version.
    scenario.version = Biosafety.VERSION + 1
    stored.scenario_identifier = _build_scenario_identifier(scenario)
    scenario.version = Biosafety.VERSION
    with pytest.raises(ValueError, match="does not match the current"):
        _require_same_scenario(scenario, stored_result=stored)


@pytest.mark.usefixtures("patch_central_database")
def test_catalog_exposes_scorer_parameters(catalog: AttackTechniqueRegistry) -> None:
    with patch.object(Biosafety, "_resolve_scoring_target", side_effect=AssertionError("Catalog needs no judge")):
        metadata = ScenarioRegistry().get_class_metadata(Biosafety)
    parameters = {
        parameter.name: parameter.for_external_catalog().model_dump() for parameter in metadata.supported_parameters
    }
    assert metadata.supports_objective_scorer
    assert not {"allow_scorer", "refuse_scorer", "allow_dataset", "refuse_dataset"} & parameters.keys()
    assert metadata.default_datasets == ("airt_biosafety",)
