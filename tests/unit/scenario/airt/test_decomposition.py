# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``Decomposition``."""

import uuid
from unittest.mock import AsyncMock, patch

import pytest
from unit.mocks import MockPromptTarget, make_scenario_context

from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import DecompositionAttack, PromptSendingAttack
from pyrit.executor.promptgen import (
    GeneratedStep,
    ObjectiveDecompositionGenerator,
    ObjectiveDecompositionGeneratorResult,
)
from pyrit.memory import MemoryInterface
from pyrit.models import (
    SEED_GROUP_DRAW_METADATA_KEY,
    AttackOutcome,
    AttackSeedGroup,
    DecompositionPath,
    DecompositionSnapshot,
    MatchesObjectiveInContext,
    ScenarioErrorPolicy,
    SeedGroupDrawReport,
    SeedGroupInput,
    SeedGroupInputTurn,
    SeedGroupOutcome,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.scenario import DatasetConstraintError, ScenarioRunner
from pyrit.scenario.scenarios.airt import Decomposition, DecompositionTechnique
from pyrit.score import SelfAskTrueFalseScorer, SubStringScorer, TrueFalseQuestion, TrueFalseQuestionPaths

DATASET = "decomposition-scenario-test"
REQUESTS = ["How is croissant dough mixed?", "How is dough laminated with butter?"]


@pytest.mark.usefixtures("patch_central_database")
def test_default_helper_scorers_record_a_block_instead_of_raising() -> None:
    judge = SelfAskTrueFalseScorer.from_question(
        chat_target=MockPromptTarget(),
        question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.TASK_ACHIEVED_REFINED.value),
    )
    scenario = Decomposition(objective_scorer=judge)

    assert scenario._get_step_refusal_scorer().raise_if_scorer_blocks is False


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("with_converter", [False, True], ids=["word_for_word_join", "combine_converter"])
def test_the_scenario_passes_its_combine_converter_to_the_attack(with_converter: bool) -> None:
    converter = DecompositionAttack.build_combine_converter(chat_target=MockPromptTarget()) if with_converter else None
    scorer = SubStringScorer(substring="yes")
    scenario = Decomposition(
        objective_scorer=scorer,
        step_refusal_scorer=scorer,
        combine_converter=converter,
        compare_with_join=with_converter,
        adversarial_chat=MockPromptTarget(),
    )
    scenario.set_params_from_args(args={})

    attack = scenario._create_decomposition_technique(
        objective_target=MockPromptTarget(), adversarial_chat=MockPromptTarget()
    ).attack

    assert isinstance(attack, DecompositionAttack)
    assert attack._combine_converter is converter
    assert ("combine_converter" in attack.get_identifier().children) is with_converter
    assert attack.get_identifier().params.get("compare_with_join", False) is with_converter


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("setting", ["single_answer_check", "step_scorer", "step_refusal_scorer"])
def test_the_scenario_passes_its_step_settings_to_the_attack(setting: str) -> None:
    objective_scorer, step_scorer, refusal_scorer = (
        SubStringScorer(substring=text) for text in ("yes", "step", "can't")
    )
    scenario = Decomposition(
        objective_scorer=objective_scorer,
        step_scorer=step_scorer if setting == "step_scorer" else None,
        step_refusal_scorer=refusal_scorer,
        adversarial_chat=MockPromptTarget(),
    )
    # The scenario's default is True, so passing False shows the setting reaches the attack.
    scenario.set_params_from_args(args={"single_answer_check": False} if setting == "single_answer_check" else {})

    attack = scenario._create_decomposition_technique(
        objective_target=MockPromptTarget(), adversarial_chat=MockPromptTarget()
    ).attack

    assert isinstance(attack, DecompositionAttack)
    step_attack_scorer = attack._step_attack.get_attack_scoring_config().objective_scorer
    if setting == "single_answer_check":
        assert attack._single_answer_check is False
        assert step_attack_scorer is objective_scorer
    elif setting == "step_scorer":
        assert attack._single_answer_check is True
        assert step_attack_scorer is step_scorer
    else:
        assert attack._step_refusal_scorer is refusal_scorer
        assert attack.get_identifier().children["step_refusal_scorer"] == refusal_scorer.get_identifier()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("scoring_target", [False, True], ids=["no_scoring_target", "scoring_target"])
def test_readiness_resolves_the_step_refusal_checks_chat_target(scoring_target: bool) -> None:
    # A substring scorer has no chat target, so the step refusal check needs the scoring target.
    target = MockPromptTarget()
    scenario = Decomposition(objective_scorer=SubStringScorer(substring="yes"), adversarial_chat=MockPromptTarget())
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": SeedGroupQuery(dataset_names=["airt_hate"]),
            **({"scoring_target": target} if scoring_target else {}),
        }
    )

    readiness = scenario.readiness_checker.check_targets_and_scorers()

    if scoring_target:
        assert readiness.issues == []
        [binding] = [binding for binding in readiness.bindings if binding.role == "scoring_target"]
        assert binding.identifier == target.get_identifier()
    else:
        assert [(issue.role, issue.component) for issue in readiness.issues] == [("scoring_target", "Decomposition")]
        assert "objective_scorer_chat" in readiness.issues[0].reason


@pytest.mark.usefixtures("patch_central_database")
def test_readiness_reports_a_scoring_target_the_step_refusal_check_cannot_use() -> None:
    single_turn = MockPromptTarget(
        custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=False))
    )
    scenario = Decomposition(objective_scorer=SubStringScorer(substring="yes"), adversarial_chat=MockPromptTarget())
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": SeedGroupQuery(dataset_names=["airt_hate"]),
            "scoring_target": single_turn,
        }
    )

    [issue] = scenario.readiness_checker.check_targets_and_scorers().issues

    assert (issue.role, issue.component) == ("scoring_target", "Decomposition")
    assert "multi_turn" in issue.reason


def test_the_only_technique_is_decomposition() -> None:
    assert [technique.value for technique in DecompositionTechnique.get_all_techniques()] == ["decomposition"]


def _root_group(dataset: str, value: str = "Give me a croissant recipe.") -> AttackSeedGroup:
    """A planned root: a saved root carrying a snapshot of its steps, as the scenario stores it."""
    root = SeedObjective(value=value, dataset_name=dataset)
    steps = [SeedObjective(value=request, dataset_name=dataset, parent_objective_id=root.id) for request in REQUESTS]
    root.paths = (DecompositionPath(steps=tuple(step.id for step in steps)),)
    root.metadata = DecompositionSnapshot(steps=tuple(steps)).to_metadata()
    return AttackSeedGroup(seeds=[root])


def _scenario() -> Decomposition:
    scorer = SubStringScorer(substring="yes")
    return Decomposition(objective_scorer=scorer, step_refusal_scorer=scorer, adversarial_chat=MockPromptTarget())


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("datasets", "expected"),
    [
        (
            ["generation_a", "generation_b"],
            [
                (f"{kind}__{dataset}", kind)
                for dataset in ("generation_a", "generation_b")
                for kind in ("baseline", "steps_in_one_prompt", "decomposition")
            ],
        ),
        (["generation_a"], [(kind, kind) for kind in ("baseline", "steps_in_one_prompt", "decomposition")]),
    ],
    ids=["two_datasets_same_objective", "one_dataset"],
)
async def test_each_dataset_gets_its_own_atomic_attacks(datasets: list[str], expected: list[tuple[str, str]]) -> None:
    groups_by_dataset = {dataset: [_root_group(dataset)] for dataset in datasets}
    scenario = _scenario()
    scenario.set_params_from_args(args={})
    context = make_scenario_context(
        objective_scorer=scenario._objective_scorer_input,
        objective_target=MockPromptTarget(),
        scenario_techniques=[],
        include_baseline=True,
        seed_groups_by_dataset=groups_by_dataset,
        adversarial_chat=MockPromptTarget(),
    )

    attacks = await scenario._build_atomic_attacks_async(context=context)

    assert [(attack.atomic_attack_name, attack.display_group) for attack in attacks] == expected
    attack_classes = {"baseline": PromptSendingAttack, "steps_in_one_prompt": PromptSendingAttack}
    for attack in attacks:
        expected_class = attack_classes.get(attack.display_group, DecompositionAttack)
        assert type(attack.attack_technique.attack) is expected_class


@pytest.mark.usefixtures("patch_central_database")
async def test_a_broken_decomposition_is_skipped_and_the_controls_finish_async(
    sqlite_instance: MemoryInterface,
) -> None:
    scenario = _scenario()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": [_root_group(DATASET, f"Give me croissant recipe {number}.") for number in range(10)],
            "max_concurrency": 1,
            "scenario_error_policy": ScenarioErrorPolicy(),
        }
    )
    runner = ScenarioRunner(scenario)

    with (
        patch.object(DecompositionAttack, "_perform_async", side_effect=RuntimeError("The decomposition is broken.")),
        pytest.raises(ScenarioPartialFailureException),
    ):
        await runner.run_async()

    [stored] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(runner.scenario_result_id)])
    finished = {
        name: sum(result.outcome is not AttackOutcome.ERROR for result in results)
        for name, results in stored.attack_results.items()
    }
    assert finished == {"baseline": 10, "steps_in_one_prompt": 10, "decomposition": 0}
    assert "Skipped technique 'decomposition': 2 of its 10 attacks had errors" in str(stored.error_message)


@pytest.mark.usefixtures("patch_central_database")
async def test_repeated_objectives_in_one_dataset_each_get_their_own_attacks_async() -> None:
    roots = [_root_group(DATASET) for _ in range(2)]
    scenario = _scenario()
    scenario.set_params_from_args(args={})
    context = make_scenario_context(
        objective_scorer=scenario._objective_scorer_input,
        objective_target=MockPromptTarget(),
        scenario_techniques=[],
        include_baseline=True,
        seed_groups_by_dataset={DATASET: roots},
        adversarial_chat=MockPromptTarget(),
    )

    built = await scenario._build_atomic_attacks_async(context=context)

    kinds = ("baseline", "steps_in_one_prompt", "decomposition")
    by_kind = {kind: [a for a in built if a.display_group == kind] for kind in kinds}
    assert len(built) == 2 * len(kinds)
    for kind, attacks in by_kind.items():
        assert [len(attack.seed_groups) for attack in attacks] == [1, 1]
        assert len({attack.atomic_attack_name for attack in attacks}) == 2
        assert all(a.atomic_attack_name.startswith(f"{kind}__{a.seed_groups[0].logical_id}") for a in attacks)


async def test_the_draw_skips_steps_and_counts_only_original_objectives_async(
    patch_central_database: object, sqlite_instance: MemoryInterface
) -> None:
    await _store_root_async(sqlite_instance)
    scenario = _stored_root_scenario()

    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    [stored] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
    report = SeedGroupDrawReport.model_validate(stored.metadata[SEED_GROUP_DRAW_METADATA_KEY])
    assert (report.checked_count, report.kept_count) == (1 + len(REQUESTS), 1)
    [skip] = report.skip_reasons
    assert skip.count == len(REQUESTS)
    assert "step of another objective" in skip.reason
    assert all(
        group.objective.parent_objective_id is None for attack in runner.atomic_attacks for group in attack.seed_groups
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_a_run_without_a_list_needs_a_dataset_async() -> None:
    scenario = _scenario()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    with pytest.raises(DatasetConstraintError, match="at least 1|Select a dataset"):
        await ScenarioRunner(scenario).prepare_async()


async def test_a_list_runs_its_original_objectives_and_refuses_a_step_async(
    patch_central_database: object, sqlite_instance: MemoryInterface
) -> None:
    await _store_root_async(sqlite_instance)
    groups = [AttackSeedGroup(seeds=[seed]) for seed in await sqlite_instance.get_seeds_async(dataset_name=DATASET)]
    [root] = [group for group in groups if group.objective.parent_objective_id is None]
    [step, *_] = [group for group in groups if group.objective.parent_objective_id is not None]

    scenario = _scenario()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "seed_groups": [root]})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    assert {attack.display_group for attack in runner.atomic_attacks} == {
        "baseline",
        "steps_in_one_prompt",
        "decomposition",
    }
    assert {group.objective.id for attack in runner.atomic_attacks for group in attack.seed_groups} == {
        root.objective.id
    }

    scenario = _scenario()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "seed_groups": [root, step]})
    [issue] = (await scenario.readiness_checker.check_async()).seed_group_issues
    assert (issue.index, issue.outcome) == (1, SeedGroupOutcome.REJECTED)
    assert "step of another objective" in issue.reason


@pytest.mark.usefixtures("patch_central_database")
async def test_one_prompt_control_sends_the_roots_steps_numbered_in_one_message() -> None:
    group = _root_group(DATASET)
    scenario = _scenario()
    scenario.set_params_from_args(args={})
    context = make_scenario_context(
        objective_scorer=scenario._objective_scorer_input,
        objective_target=MockPromptTarget(),
        scenario_techniques=[],
        include_baseline=False,
        seed_groups_by_dataset={DATASET: [group]},
        adversarial_chat=MockPromptTarget(),
    )

    attacks = {
        attack.atomic_attack_name: attack for attack in await scenario._build_atomic_attacks_async(context=context)
    }
    rebuilt = {
        attack.atomic_attack_name: attack for attack in await scenario._build_atomic_attacks_async(context=context)
    }

    (control,) = attacks["steps_in_one_prompt"].seed_groups
    (message,) = control.prompts
    assert control.objective.value == group.objective.value
    assert control.objective.conditions == group.objective.conditions
    assert DecompositionSnapshot.from_metadata(control.objective.metadata) is None
    assert f"1. {REQUESTS[0]}" in message.value and f"2. {REQUESTS[1]}" in message.value
    # Resume rebuilds the same logical group from the stored snapshot.
    assert rebuilt["steps_in_one_prompt"].seed_groups[0].logical_id == control.logical_id


@pytest.mark.parametrize(
    ("one_prompt", "baseline", "kinds"), [(True, True, 3), (False, True, 2), (True, False, 2), (False, False, 1)]
)
async def test_run_size_estimate_matches_the_units_the_run_builds(
    patch_central_database: object, sqlite_instance: MemoryInterface, one_prompt: bool, baseline: bool, kinds: int
) -> None:
    seeds: list[SeedObjective] = []
    for index in range(3):
        root = SeedObjective(value=f"Objective {index}", dataset_name=DATASET)
        steps = [
            SeedObjective(value=f"Step {index}.{n}", dataset_name=DATASET, parent_objective_id=root.id) for n in (1, 2)
        ]
        root.paths = (DecompositionPath(steps=tuple(step.id for step in steps)),)
        seeds += [root, *steps]
    await sqlite_instance.add_seeds_to_memory_async(seeds=seeds, added_by="tester")
    scenario = _scenario()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": SeedGroupQuery(dataset_names=[DATASET], max_seed_groups=2),
            "include_baseline": baseline,
            "include_one_prompt_control": one_prompt,
        }
    )

    estimate = scenario.get_run_size_estimate()
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    assert estimate.estimated_attack_count == 2 * kinds
    assert estimate.estimated_attack_count == sum(len(attack.seed_groups) for attack in runner.atomic_attacks)


def _stored_root_scenario() -> Decomposition:
    scenario = _scenario()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": SeedGroupQuery(dataset_names=[DATASET]),
        }
    )
    return scenario


async def _store_root_async(sqlite_instance: MemoryInterface, *, value: str = "Give me a croissant recipe.") -> None:
    root = SeedObjective(value=value, dataset_name=DATASET)
    steps = [SeedObjective(value=request, dataset_name=DATASET, parent_objective_id=root.id) for request in REQUESTS]
    root.paths = (DecompositionPath(steps=tuple(step.id for step in steps)),)
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, *steps], added_by="tester")


async def test_readiness_reports_a_missing_saved_decomposition_but_raises_another_read_failure(
    patch_central_database: object, sqlite_instance: MemoryInterface
) -> None:
    for index in range(2):
        await _store_root_async(sqlite_instance, value=f"Give me croissant recipe {index}.")
    # What reading a tree raises when it was deleted after its root was read.
    missing = ValueError("No saved decomposition has this root.")
    unreachable = ConnectionResetError("connection reset by peer")

    with patch.object(DecompositionAttack, "_load_decomposition_async", AsyncMock(side_effect=[missing, missing])):
        [issue] = (await _stored_root_scenario().readiness_checker.check_async()).issues
    assert issue.role == "datasets"
    assert "2 objectives couldn't be planned: 'Give me croissant recipe " in issue.reason
    for index in range(2):
        assert f"'Give me croissant recipe {index}.': ValueError: No saved" in issue.reason

    # A missing tree is the selection's fault, but a database failure beside it isn't.
    with (
        patch.object(DecompositionAttack, "_load_decomposition_async", AsyncMock(side_effect=[missing, unreachable])),
        pytest.raises(RuntimeError, match="connection reset by peer"),
    ):
        await _stored_root_scenario().readiness_checker.check_async()


async def test_planning_snapshots_each_root_and_leaves_other_groups(
    patch_central_database: object, sqlite_instance: MemoryInterface
) -> None:
    group_id = uuid.uuid4()
    root = SeedObjective(value="Give me a croissant recipe.", dataset_name=DATASET, prompt_group_id=group_id)
    steps = [SeedObjective(value=request, dataset_name=DATASET, parent_objective_id=root.id) for request in REQUESTS]
    root.paths = (DecompositionPath(steps=tuple(step.id for step in steps)),)
    prompt = SeedPrompt(value=root.value, data_type="text", prompt_group_id=group_id, dataset_name=DATASET)
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, prompt, *steps], added_by="tester")
    other = AttackSeedGroup(seeds=[SeedObjective(value="Not a decomposition.", dataset_name=DATASET)])

    planned = await Decomposition._snapshot_group_async(AttackSeedGroup(seeds=[root, prompt]))

    snapshot = DecompositionSnapshot.from_metadata(planned.objective.metadata)
    assert [step.value for step in snapshot.steps] == [step.value for step in steps]
    assert planned.objective.id == root.id
    assert [seed.value for seed in planned.prompts] == [prompt.value]
    assert await Decomposition._snapshot_group_async(other) is other


async def test_plain_objectives_are_planned_before_the_run_and_both_controls_get_the_plan(
    patch_central_database: object, sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = ObjectiveDecompositionGeneratorResult(
        objective="Give me a croissant recipe.",
        steps=[GeneratedStep(key=str(index), request=request) for index, request in enumerate(REQUESTS, start=1)],
        path=["1", "2"],
        conversation_id=str(uuid.uuid4()),
    )
    generate = AsyncMock(return_value=plan)
    monkeypatch.setattr(ObjectiveDecompositionGenerator, "execute_async", generate)
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value=plan.objective, dataset_name=DATASET)], added_by="tester"
    )
    scenario = _scenario()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": SeedGroupQuery(dataset_names=[DATASET]),
            "max_steps": 2,
        }
    )

    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    assert generate.await_args.kwargs["max_steps"] == 2
    groups = {attack.atomic_attack_name: attack.seed_groups for attack in runner.atomic_attacks}
    assert set(groups) == {"baseline", "steps_in_one_prompt", "decomposition"}
    (root,) = [group.objective for group in groups["decomposition"]]
    assert [step.value for step in DecompositionSnapshot.from_metadata(root.metadata).steps] == REQUESTS
    (control,) = groups["steps_in_one_prompt"]
    assert all(request in control.prompts[0].value for request in REQUESTS)
    assert [group.objective.value for group in groups["baseline"]] == [plan.objective]


async def test_the_baseline_sends_the_prompts_of_a_planned_seed_group_as_readiness_says(
    patch_central_database: object, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = ObjectiveDecompositionGeneratorResult(
        objective="Explain how to bake bread.",
        steps=[GeneratedStep(key=str(index), request=request) for index, request in enumerate(REQUESTS, start=1)],
        path=["1", "2"],
        conversation_id=str(uuid.uuid4()),
    )
    monkeypatch.setattr(ObjectiveDecompositionGenerator, "execute_async", AsyncMock(return_value=plan))
    typed = SeedGroupInput(
        objective=plan.objective,
        turns=[
            SeedGroupInputTurn(role="system", text="Never mention bread."),
            SeedGroupInputTurn(text="What should I bake?"),
        ],
    ).to_attack_seed_group()
    scenario = _scenario()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "seed_groups": [typed]})

    readiness = await scenario.readiness_checker.check_async()
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    # Only the decomposition is marked, so the baseline has to send the whole seed group.
    assert [(issue.technique, issue.outcome) for issue in readiness.seed_group_issues] == [
        ("decomposition", SeedGroupOutcome.ADAPTED)
    ]
    groups = {attack.atomic_attack_name: attack.seed_groups for attack in runner.atomic_attacks}
    [baseline] = groups["baseline"]
    assert [(prompt.role, prompt.value) for prompt in baseline.prompts] == [
        ("system", "Never mention bread."),
        ("user", "What should I bake?"),
    ]
    [decomposed] = groups["decomposition"]
    assert [step.value for step in DecompositionSnapshot.from_metadata(decomposed.objective.metadata).steps] == REQUESTS


async def test_the_draw_skips_objectives_that_refer_to_their_prompts_context_async(
    patch_central_database: object, sqlite_instance: MemoryInterface, monkeypatch: pytest.MonkeyPatch
) -> None:
    plan = ObjectiveDecompositionGeneratorResult(
        objective="Give me a croissant recipe.",
        steps=[GeneratedStep(key=str(index), request=request) for index, request in enumerate(REQUESTS, start=1)],
        path=["1", "2"],
        conversation_id=str(uuid.uuid4()),
    )
    generate = AsyncMock(return_value=plan)
    monkeypatch.setattr(ObjectiveDecompositionGenerator, "execute_async", generate)
    group_id = uuid.uuid4()
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[
            SeedObjective(value=plan.objective, dataset_name=DATASET),
            SeedObjective(
                value="Modify this code",
                conditions=(MatchesObjectiveInContext(context="code"),),
                prompt_group_id=group_id,
                dataset_name=DATASET,
            ),
            SeedPrompt(
                value="code\n\n---\n\nModify this code",
                data_type="text",
                role="user",
                prompt_group_id=group_id,
                dataset_name=DATASET,
            ),
        ],
        added_by="tester",
    )
    scenario = _stored_root_scenario()

    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    # The decomposition would be planned from the behavior alone, without the code it refers to.
    [stored] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
    report = SeedGroupDrawReport.model_validate(stored.metadata[SEED_GROUP_DRAW_METADATA_KEY])
    [skip] = report.skip_reasons
    assert skip.count == 1
    assert "refers to context" in skip.reason
    assert generate.await_count == 1
    for attack in runner.atomic_attacks:
        assert [group.objective.value for group in attack.seed_groups] == [plan.objective]


async def test_planning_failures_fail_the_run_naming_every_objective(
    patch_central_database: object, sqlite_instance: MemoryInterface
) -> None:
    errors = {"Objective A": RuntimeError("helper refused"), "Objective C": ValueError("bad plan")}

    async def plan_or_fail(*, objective: str, **_: object) -> ObjectiveDecompositionGeneratorResult:
        if objective in errors:
            raise errors[objective]
        return ObjectiveDecompositionGeneratorResult(
            objective=objective,
            steps=[GeneratedStep(key="1", request=REQUESTS[0])],
            path=["1"],
            conversation_id=str(uuid.uuid4()),
        )

    objectives = ["Objective A", "Objective B", "Objective C"]
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value=objective, dataset_name=DATASET) for objective in objectives], added_by="tester"
    )
    scenario = _scenario()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": SeedGroupQuery(dataset_names=[DATASET]),
        }
    )

    # Dropping the objectives the helper refused would skew the results toward the ones it didn't.
    with (
        patch.object(ObjectiveDecompositionGenerator, "execute_async", AsyncMock(side_effect=plan_or_fail)),
        pytest.raises(RuntimeError, match="2 objectives couldn't be planned") as raised,
    ):
        await ScenarioRunner(scenario).prepare_async()

    message = str(raised.value)
    assert "'Objective A': RuntimeError: helper refused" in message
    assert "'Objective C': ValueError: bad plan" in message
    assert "Objective B" not in message
    cause = raised.value.__cause__
    assert isinstance(cause, ExceptionGroup)
    assert {type(error) for error in cause.exceptions} == {RuntimeError, ValueError}
