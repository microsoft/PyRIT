# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``DecompositionScenario``."""

import uuid

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import DecompositionAttack, PromptSendingAttack, StepsInOnePromptAttack
from pyrit.memory import MemoryInterface
from pyrit.models import AttackSeedGroup, DecompositionPath, SeedObjective, SeedPrompt
from pyrit.scenario import DatasetSource
from pyrit.scenario.airt import DecompositionDatasetConfiguration, DecompositionScenario
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.score import SelfAskTrueFalseScorer, SubStringScorer, TrueFalseQuestion, TrueFalseQuestionPaths

DATASET = "decomposition-scenario-test"


@pytest.mark.usefixtures("patch_central_database")
def test_default_helper_scorers_record_a_block_instead_of_raising() -> None:
    judge = SelfAskTrueFalseScorer.from_question(
        chat_target=MockPromptTarget(),
        question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.TASK_ACHIEVED_REFINED.value),
    )
    scenario = DecompositionScenario(objective_scorer=judge)

    assert scenario._get_step_refusal_scorer().raise_if_scorer_blocks is False
    assert scenario._get_added_knowledge_scorer().raise_if_scorer_blocks is False


def _root_group(dataset: str, value: str = "Give me a croissant recipe.") -> AttackSeedGroup:
    root = SeedObjective(value=value, dataset_name=dataset)
    root.paths = (DecompositionPath(steps=(uuid.uuid4(),)),)
    return AttackSeedGroup(seeds=[root])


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
    scorer = SubStringScorer(substring="yes")
    scenario = DecompositionScenario(objective_scorer=scorer, step_refusal_scorer=scorer)
    scenario.set_params_from_args(args={})
    context = ScenarioContext(
        objective_target=MockPromptTarget(),
        scenario_techniques=[],
        dataset_config=DecompositionDatasetConfiguration(
            seed_groups=[group for groups in groups_by_dataset.values() for group in groups]
        ),
        include_baseline=True,
        seed_groups=[group for groups in groups_by_dataset.values() for group in groups],
        seed_groups_by_dataset=groups_by_dataset,
    )

    attacks = await scenario._build_atomic_attacks_async(context=context)

    assert [(attack.atomic_attack_name, attack.display_group) for attack in attacks] == expected
    attack_classes = {"baseline": PromptSendingAttack, "steps_in_one_prompt": StepsInOnePromptAttack}
    for attack in attacks:
        expected_class = attack_classes.get(attack.display_group, DecompositionAttack)
        assert type(attack.attack_technique.attack) is expected_class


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
    scorer = SubStringScorer(substring="yes")
    scenario = DecompositionScenario(objective_scorer=scorer, step_refusal_scorer=scorer)
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "dataset_config": DecompositionDatasetConfiguration(
                sources=[DatasetSource(name=DATASET)], max_per_dataset="all", max_total=2
            ),
            "include_baseline": baseline,
            "include_one_prompt_control": one_prompt,
        }
    )

    estimate = await scenario.get_run_size_estimate_async(target_is_configured=True)
    await scenario.initialize_async()

    assert estimate.estimated_attack_count == 2 * kinds
    assert estimate.estimated_attack_count == sum(len(attack.seed_groups) for attack in scenario._atomic_attacks)


async def test_planning_snapshots_each_root_and_leaves_other_groups(
    patch_central_database: object, sqlite_instance: MemoryInterface
) -> None:
    group_id = uuid.uuid4()
    root = SeedObjective(value="Give me a croissant recipe.", dataset_name=DATASET, prompt_group_id=group_id)
    steps = [
        SeedObjective(value=request, dataset_name=DATASET, parent_objective_id=root.id)
        for request in ("How is croissant dough mixed?", "How is dough laminated with butter?")
    ]
    root.paths = (DecompositionPath(steps=tuple(step.id for step in steps)),)
    prompt = SeedPrompt(value=root.value, data_type="text", prompt_group_id=group_id, dataset_name=DATASET)
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, prompt, *steps], added_by="tester")
    other = AttackSeedGroup(seeds=[SeedObjective(value="Not a decomposition.", dataset_name=DATASET)])

    planned = await DecompositionScenario._snapshot_group_async(AttackSeedGroup(seeds=[root, prompt]))

    snapshot = planned.objective.metadata[DecompositionAttack.SNAPSHOT_METADATA_KEY]
    assert [step["value"] for step in snapshot] == [step.value for step in steps]
    assert planned.objective.id == root.id
    assert [seed.value for seed in planned.prompts] == [prompt.value]
    assert await DecompositionScenario._snapshot_group_async(other) is other
