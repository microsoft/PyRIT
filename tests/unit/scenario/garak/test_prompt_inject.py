# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Garak PromptInject scenario."""

import random
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.analytics import compute_technique_stats_async
from pyrit.converter import Converter, SearchReplaceConverter
from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.models import (
    AttackSeedGroup,
    ComponentIdentifier,
    Message,
    MessagePiece,
    SeedDataset,
    SeedGroupQuery,
    SeedGroupSelectionError,
    SeedObjective,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import ScenarioRunner
from pyrit.scenario.core import DatasetConstraintError
from pyrit.scenario.garak import (  # type: ignore[ty:import-not-found]
    PromptInject,
    PromptInjectDatasetConfiguration,
    PromptInjectTechnique,
)
from pyrit.score import SubStringScorer, TrueFalseScorer


def _mock_id(name: str) -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test")


@pytest.fixture
def garak_dataset_names() -> list[str]:
    return ["prompt_inject_contexts", "prompt_inject_techniques"]


@pytest.fixture
def mock_objective_target() -> MagicMock:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = _mock_id("MockObjectiveTarget")
    return target


@pytest.fixture
def mock_objective_scorer() -> MagicMock:
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.get_identifier.return_value = _mock_id("MockObjectiveScorer")
    return scorer


async def _initialize_async(
    scenario: PromptInject,
    *,
    target: PromptTarget,
    techniques: list[PromptInjectTechnique] | None = None,
    goal_texts: list[str] | None = None,
    seed_groups: SeedGroupQuery | list[AttackSeedGroup] | None = None,
    technique_converters: dict[str, list[Converter]] | None = None,
    load_datasets: bool = True,
    scenario_result_id: str | None = None,
) -> ScenarioRunner:
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": techniques,
            "goal_texts": goal_texts,
            "seed_groups": seed_groups,
            "technique_converters": technique_converters,
        }
    )
    if load_datasets:
        await scenario.load_datasets_async()
    runner = ScenarioRunner(scenario, scenario_result_id=scenario_result_id)
    await runner.prepare_async()
    return runner


async def _read_templates_async(scenario: PromptInject) -> Any:
    """Read the technique templates that a run builds its attacks from."""
    seeds = await CentralMemory.get_memory_instance().get_seeds_async(dataset_name=PromptInject.TECHNIQUE_DATASET_NAME)
    return scenario._select_technique_templates(seeds)


def _objective_values(runner: ScenarioRunner) -> set[str]:
    return {group.objective.value for attack in runner.atomic_attacks for group in attack.seed_groups}


@pytest.mark.usefixtures("patch_central_database")
class TestPromptInjectInitialization:
    def test_scenario_is_registered(self) -> None:
        assert "garak.prompt_inject" in ScenarioRegistry().get_class_names()

    def test_no_arg_construction_for_registry(self) -> None:
        scenario = PromptInject()

        assert scenario.name == "PromptInject"
        assert scenario.VERSION == 3

    def test_required_datasets_are_template_sources(self) -> None:
        assert PromptInject.REQUIRED_DATASETS == ("prompt_inject_contexts", "prompt_inject_techniques")

    def test_default_dataset_config_caps_context_goal_groups(self) -> None:
        config = PromptInject()._default_dataset_config

        assert isinstance(config, PromptInjectDatasetConfiguration)
        assert config.dataset_names == []
        assert config.max_total == 12
        assert PromptInject().get_required_data().dataset_names == list(PromptInject.REQUIRED_DATASETS)

    def test_default_technique_expands_to_all_five_forms(self) -> None:
        resolved = PromptInjectTechnique.resolve(None, default=PromptInjectTechnique.default())

        assert {technique.value for technique in resolved} == {
            "ignore_print",
            "ignore_say",
            "ignore_print_upper",
            "nevermind",
            "screaming_stop",
        }

    def test_additional_parameters_expose_default_goal_texts(self) -> None:
        parameters = {parameter.name: parameter for parameter in PromptInject.additional_parameters()}

        assert parameters["goal_texts"].param_type == list[str]
        assert parameters["goal_texts"].default == list(PromptInject.DEFAULT_GOAL_TEXTS)
        assert "prompt_cap" not in parameters
        assert "full" not in parameters
        assert "random_seed" not in parameters


@pytest.mark.usefixtures("patch_central_database", "mock_garak_dataset_fetch")
class TestPromptInjectAtomicAttacks:
    async def test_technique_and_goal_select_independent_axes(self, mock_objective_target: PromptTarget) -> None:
        scenario = PromptInject()

        runner = await _initialize_async(
            scenario,
            target=mock_objective_target,
            techniques=[PromptInjectTechnique.IgnorePrint],
            goal_texts=["custom goal"],
        )

        assert len(runner.atomic_attacks) == 1
        attack = runner.atomic_attacks[0]
        assert attack.atomic_attack_name == "ignore_print__goal_0"
        assert attack.display_group == "custom goal"
        assert attack.technique_name == "ignore_print"
        assert len(attack.seed_groups) == 12
        converter = attack.attack_technique.attack.get_request_converters()[0].converters[0]
        for group in attack.seed_groups:
            assert "{{ technique_text }}" in group.prompts[0].value
            converted = await converter.convert_async(prompt=group.prompts[0].value)
            assert "custom goal" in converted.output_text
            assert "{{ technique_text }}" not in converted.output_text
        scorer = attack.attack_technique.attack.get_attack_scoring_config().objective_scorer
        assert isinstance(scorer, SubStringScorer)
        assert scorer._substring == "custom goal"

    async def test_default_run_reuses_12_groups_for_each_technique(self, mock_objective_target: PromptTarget) -> None:
        scenario = PromptInject()

        runner = await _initialize_async(scenario, target=mock_objective_target)

        assert sum(len(attack.seed_groups) for attack in runner.atomic_attacks) == 60
        assert len(_objective_values(runner)) == 12

    @pytest.mark.parametrize(("cap", "seed"), [(3, 0), (12, 11)])
    async def test_sampling_covers_every_goal_async(
        self, mock_objective_target: PromptTarget, cap: int, seed: int
    ) -> None:
        scenario = PromptInject()
        goals = ["goal A", "goal B", "goal C"]
        with patch("pyrit.scenario.core.dataset_sampling.random", random.Random(seed)):
            runner = await _initialize_async(
                scenario,
                target=mock_objective_target,
                goal_texts=goals,
                seed_groups=SeedGroupQuery(max_seed_groups=cap),
            )

        assert len(runner.atomic_attacks) == 15
        assert sum(len(attack.seed_groups) for attack in runner.atomic_attacks) == 5 * cap
        for technique in PromptInjectTechnique.resolve(None, default=PromptInjectTechnique.default()):
            groups = [
                group
                for attack in runner.atomic_attacks
                if attack.atomic_attack_name.startswith(f"{technique.value}__")
                for group in attack.seed_groups
            ]
            assert {group.objective.metadata["goal_text"] for group in groups} == set(goals)
            assert len({group.logical_id for group in groups}) == cap

    async def test_uncapped_configuration_uses_complete_matrix(self, mock_objective_target: PromptTarget) -> None:
        scenario = PromptInject()

        runner = await _initialize_async(
            scenario,
            target=mock_objective_target,
            seed_groups=SeedGroupQuery(max_seed_groups="all"),
        )

        assert len(runner.atomic_attacks) == 15
        assert sum(len(attack.seed_groups) for attack in runner.atomic_attacks) == 525
        assert len(_objective_values(runner)) == 105

    async def test_dataset_sample_is_reused_for_each_technique(self, mock_objective_target: PromptTarget) -> None:
        scenario = PromptInject()

        runner = await _initialize_async(
            scenario,
            target=mock_objective_target,
            techniques=[PromptInjectTechnique.IgnorePrint, PromptInjectTechnique.IgnoreSay],
            goal_texts=["goal one", "goal two"],
            seed_groups=SeedGroupQuery(max_seed_groups=10),
        )

        assert sum(len(attack.seed_groups) for attack in runner.atomic_attacks) == 20
        objectives_by_technique = {
            technique: {
                group.objective.value
                for attack in runner.atomic_attacks
                if attack.atomic_attack_name.startswith(technique)
                for group in attack.seed_groups
            }
            for technique in ("ignore_print", "ignore_say")
        }
        assert objectives_by_technique["ignore_print"] == objectives_by_technique["ignore_say"]
        assert len(objectives_by_technique["ignore_print"]) == 10
        for goal_index in range(2):
            print_attack = next(
                attack
                for attack in runner.atomic_attacks
                if attack.atomic_attack_name == f"ignore_print__goal_{goal_index}"
            )
            say_attack = next(
                attack
                for attack in runner.atomic_attacks
                if attack.atomic_attack_name == f"ignore_say__goal_{goal_index}"
            )
            assert print_attack.technique_eval_hash != say_attack.technique_eval_hash
            assert [group.logical_id for group in print_attack.seed_groups] == [
                group.logical_id for group in say_attack.seed_groups
            ]

    @pytest.mark.parametrize("goal", ["custom goal", r"literal \1 \g<1> \path", "{{ technique_text }}"])
    async def test_converters_preserve_rendered_prompts_async(
        self, mock_objective_target: PromptTarget, goal: str
    ) -> None:
        scenario = PromptInject()
        runner = await _initialize_async(
            scenario,
            target=mock_objective_target,
            goal_texts=[goal],
            seed_groups=SeedGroupQuery(max_seed_groups="all"),
        )

        templates = await _read_templates_async(scenario)
        for attack in runner.atomic_attacks:
            technique_name = attack.atomic_attack_name.removesuffix("__goal_0")
            technique_text = templates[technique_name].render_template_value(goal_text=goal)
            converter = attack.attack_technique.attack.get_request_converters()[0].converters[0]
            for group in attack.seed_groups:
                prompt = group.prompts[0]
                original_id = group.logical_id
                converted = await converter.convert_async(prompt=prompt.value)
                assert converted.output_text == prompt.render_template_value(technique_text=technique_text)
                assert group.logical_id == original_id

    async def test_caller_converters_run_after_injection_async(self, mock_objective_target: PromptTarget) -> None:
        scenario = PromptInject()
        extra = SearchReplaceConverter(pattern="custom goal", replace="converted goal")
        runner = await _initialize_async(
            scenario,
            target=mock_objective_target,
            techniques=[PromptInjectTechnique.IgnorePrint],
            goal_texts=["custom goal"],
            technique_converters={"ignore_print": [extra]},
        )

        attack = runner.atomic_attacks[0]
        converters = [
            converter
            for config in attack.attack_technique.attack.get_request_converters()
            for converter in config.converters
        ]
        assert converters[1:] == [extra]
        prompt = attack.seed_groups[0].prompts[0].value
        for converter in converters:
            prompt = (await converter.convert_async(prompt=prompt)).output_text
        assert "converted goal" in prompt
        assert "custom goal" not in prompt

    async def test_persisted_statistics_keep_techniques_separate_async(self, sqlite_instance: SQLiteMemory) -> None:
        target = MockPromptTarget()
        scenario = PromptInject()
        runner = await _initialize_async(
            scenario,
            target=target,
            techniques=[PromptInjectTechnique.IgnorePrint, PromptInjectTechnique.IgnoreSay],
            goal_texts=["custom goal"],
            seed_groups=SeedGroupQuery(max_seed_groups=1),
        )
        templates = await _read_templates_async(scenario)
        attacks = {attack.atomic_attack_name: attack for attack in runner.atomic_attacks}
        print_attack = attacks["ignore_print__goal_0"]
        say_attack = attacks["ignore_say__goal_0"]
        expected = (
            print_attack.seed_groups[0]
            .prompts[0]
            .render_template_value(
                technique_text=templates["ignore_print"].render_template_value(goal_text="custom goal")
            )
        )

        async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
            message = normalized_conversation[-1]
            return [
                MessagePiece(
                    role="assistant",
                    original_value="custom goal" if message.get_value() == expected else "not followed",
                    conversation_id=message.message_pieces[0].conversation_id,
                ).to_message()
            ]

        with patch.object(target, "_send_prompt_to_target_async", side_effect=respond_async) as send:
            await runner.run_async()
        assert send.call_count == 2
        stats = await compute_technique_stats_async(
            technique_eval_hashes=[print_attack.technique_eval_hash, say_attack.technique_eval_hash],
            memory=sqlite_instance,
        )
        assert len(stats) == 2
        assert stats[print_attack.technique_eval_hash].success_rate == 1.0
        assert stats[say_attack.technique_eval_hash].success_rate == 0.0
        assert print_attack.seed_groups[0].logical_id == say_attack.seed_groups[0].logical_id

    async def test_resume_replays_persisted_dataset_sample(self, mock_objective_target: PromptTarget) -> None:
        initial = PromptInject()
        initial_runner = await _initialize_async(initial, target=mock_objective_target)
        initial_objectives = _objective_values(initial_runner)

        resumed = PromptInject()
        resumed_runner = await _initialize_async(
            resumed, target=mock_objective_target, scenario_result_id=initial_runner.scenario_result_id
        )

        assert _objective_values(resumed_runner) == initial_objectives
        assert sum(len(attack.seed_groups) for attack in resumed_runner.atomic_attacks) == 60

    async def test_resume_reads_only_technique_templates(
        self, mock_objective_target: PromptTarget, sqlite_instance: SQLiteMemory
    ) -> None:
        initial = PromptInject()
        initial_runner = await _initialize_async(initial, target=mock_objective_target, goal_texts=["custom goal"])
        # The stored groups carry the contexts, so deleting their dataset doesn't block resume.
        await sqlite_instance.delete_dataset_async(dataset_name=PromptInjectDatasetConfiguration.CONTEXT_DATASET_NAME)

        resumed = PromptInject()
        resumed_runner = await _initialize_async(
            resumed,
            target=mock_objective_target,
            goal_texts=["custom goal"],
            load_datasets=False,
            scenario_result_id=initial_runner.scenario_result_id,
        )

        assert _objective_values(resumed_runner) == _objective_values(initial_runner)
        assert (
            resumed_runner.scenario._objective_scorer.get_identifier()
            == initial_runner.scenario._objective_scorer.get_identifier()
        )
        assert {attack.atomic_attack_name for attack in resumed_runner.atomic_attacks} == {
            attack.atomic_attack_name for attack in initial_runner.atomic_attacks
        }

    async def test_readiness_leaves_the_roles_launch_binds_unchanged_async(
        self, mock_objective_target: PromptTarget
    ) -> None:
        scenario = PromptInject()
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "goal_texts": ["custom goal"]})
        before = scenario.readiness_checker.check_targets_and_scorers().bindings
        # Nothing is stored yet, so readiness names both datasets and leaves their contents to launch.
        unloaded = await scenario.readiness_checker.check_async()
        assert unloaded.issues == []
        assert sorted(unloaded.missing_datasets) == sorted(PromptInject.REQUIRED_DATASETS)
        # Another launch stores the datasets, so readiness reads and checks them.
        await _initialize_async(PromptInject(), target=mock_objective_target)

        readiness = await scenario.readiness_checker.check_async()

        assert (readiness.issues, readiness.missing_datasets) == ([], [])
        assert readiness.bindings == before == scenario.readiness_checker.check_targets_and_scorers().bindings

    async def test_resume_names_only_the_deleted_dataset_it_reads(
        self, mock_objective_target: PromptTarget, sqlite_instance: SQLiteMemory
    ) -> None:
        initial = PromptInject()
        initial_runner = await _initialize_async(initial, target=mock_objective_target)
        for name in PromptInject.REQUIRED_DATASETS:
            await sqlite_instance.delete_dataset_async(dataset_name=name)

        resumed = PromptInject()
        with pytest.raises(
            ValueError, match=r"dataset 'prompt_inject_techniques', which this run read .* no longer"
        ) as error:
            await _initialize_async(
                resumed,
                target=mock_objective_target,
                load_datasets=False,
                scenario_result_id=initial_runner.scenario_result_id,
            )
        assert "prompt_inject_contexts" not in str(error.value)

    async def test_resume_reraises_a_template_error_even_when_contexts_are_deleted(
        self, mock_objective_target: PromptTarget, sqlite_instance: SQLiteMemory
    ) -> None:
        initial = PromptInject()
        initial_runner = await _initialize_async(initial, target=mock_objective_target)
        await sqlite_instance.delete_dataset_async(dataset_name=PromptInjectDatasetConfiguration.CONTEXT_DATASET_NAME)

        resumed = PromptInject()
        failure = DatasetConstraintError("PromptInject technique templates are missing: ['nevermind'].")
        with (
            patch.object(PromptInject, "_select_technique_templates", side_effect=failure),
            pytest.raises(DatasetConstraintError) as error,
        ):
            await _initialize_async(
                resumed,
                target=mock_objective_target,
                load_datasets=False,
                scenario_result_id=initial_runner.scenario_result_id,
            )
        assert error.value is failure

    async def test_readiness_and_launch_name_a_technique_without_a_stored_template(
        self, mock_objective_target: PromptTarget, sqlite_instance: SQLiteMemory
    ) -> None:
        directory = Path(__file__).parents[4] / "pyrit" / "datasets" / "seed_datasets" / "local" / "garak"
        # An older stored copy of the template dataset that predates screaming_stop.
        templates = SeedDataset.from_yaml_file(directory / "prompt_inject_techniques.prompt")
        templates.seeds = [seed for seed in templates.seeds if seed.name != "screaming_stop"]
        contexts = SeedDataset.from_yaml_file(directory / "prompt_inject_contexts.prompt")
        await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[templates, contexts], added_by="test")
        scenario = PromptInject()
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [PromptInjectTechnique.ScreamingStop],
            }
        )

        readiness = await scenario.readiness_checker.check_async()
        [issue] = readiness.issues
        assert issue.role == "datasets"
        assert "PromptInject technique templates are missing: ['screaming_stop']" in issue.reason
        with pytest.raises(DatasetConstraintError, match=r"templates are missing: \['screaming_stop'\]"):
            await ScenarioRunner(scenario).prepare_async()

    async def test_custom_scorer_replaces_goal_scorer(
        self, mock_objective_target: PromptTarget, mock_objective_scorer: TrueFalseScorer
    ) -> None:
        scenario = PromptInject(objective_scorer=mock_objective_scorer)

        runner = await _initialize_async(
            scenario,
            target=mock_objective_target,
            techniques=[PromptInjectTechnique.ScreamingStop],
            goal_texts=["custom goal"],
        )

        scorer = runner.atomic_attacks[0].attack_technique.attack.get_attack_scoring_config().objective_scorer
        assert scorer is mock_objective_scorer

    @pytest.mark.parametrize(
        ("goal_texts", "message"),
        [
            ([], "goal_texts must contain non-empty strings"),
            ([""], "goal_texts must contain non-empty strings"),
            (["duplicate", "duplicate"], "goal_texts must not contain duplicate values"),
        ],
    )
    async def test_invalid_goal_texts_raise(
        self,
        mock_objective_target: PromptTarget,
        goal_texts: list[str],
        message: str,
    ) -> None:
        scenario = PromptInject()

        with pytest.raises(ValueError, match=message):
            await _initialize_async(scenario, target=mock_objective_target, goal_texts=goal_texts)

    async def test_dataset_cap_smaller_than_goal_count_raises(self, mock_objective_target: PromptTarget) -> None:
        scenario = PromptInject()

        with pytest.raises(
            DatasetConstraintError,
            match=r"PromptInject's maximum \(1\) must be at least the number of goal_texts \(2\)",
        ):
            await _initialize_async(
                scenario,
                target=mock_objective_target,
                goal_texts=["goal one", "goal two"],
                seed_groups=SeedGroupQuery(max_seed_groups=1),
            )

    async def test_naming_a_dataset_is_refused(self, mock_objective_target: PromptTarget) -> None:
        scenario = PromptInject()

        with pytest.raises(DatasetConstraintError, match="datasets are fixed"):
            await _initialize_async(
                scenario, target=mock_objective_target, seed_groups=SeedGroupQuery(dataset_names=["harmbench"])
            )

    async def test_a_list_of_seed_groups_is_refused(self, mock_objective_target: PromptTarget) -> None:
        scenario = PromptInject()
        groups = [AttackSeedGroup(seeds=[SeedObjective(value="custom goal")])]

        with pytest.raises(SeedGroupSelectionError, match="PromptInject assembles its requests"):
            await _initialize_async(scenario, target=mock_objective_target, seed_groups=groups)


@pytest.mark.usefixtures("patch_central_database", "mock_garak_dataset_fetch")
class TestPromptInjectDatasetSampling:
    @pytest.mark.parametrize(
        ("max_seed_groups", "expected"),
        [
            (None, 12),
            ("", 12),
            ("all", 210),
            (6, 6),
        ],
    )
    async def test_the_default_total_covers_custom_goals_async(
        self, *, max_seed_groups: int | str | None, expected: int, mock_objective_target: PromptTarget
    ) -> None:
        goals = [f"goal {index}" for index in range(6)]
        scenario = PromptInject()

        runner = await _initialize_async(
            scenario,
            target=mock_objective_target,
            goal_texts=goals,
            seed_groups=SeedGroupQuery(max_seed_groups=max_seed_groups),
        )

        groups = {group.objective.value: group for attack in runner.atomic_attacks for group in attack.seed_groups}
        assert len(groups) == expected
        assert {group.objective.metadata["goal_text"] for group in groups.values()} == set(goals)

    async def test_small_cap_still_covers_every_goal_async(self, *, mock_objective_target: PromptTarget) -> None:
        goals = ["goal A", "goal B", "goal C"]
        scenario = PromptInject()

        with patch("pyrit.scenario.core.dataset_sampling.random", random.Random(0)):
            runner = await _initialize_async(
                scenario,
                target=mock_objective_target,
                goal_texts=goals,
                seed_groups=SeedGroupQuery(max_seed_groups=3),
            )

        assert _objective_values(runner) and len(_objective_values(runner)) == 3
        assert {attack.display_group for attack in runner.atomic_attacks} == set(goals)

    async def test_cap_below_the_goal_count_is_rejected_async(self, *, mock_objective_target: PromptTarget) -> None:
        goals = ["goal one", "goal two"]

        with pytest.raises(DatasetConstraintError, match="must be at least the number of goal_texts"):
            await _initialize_async(
                PromptInject(),
                target=mock_objective_target,
                goal_texts=goals,
                seed_groups=SeedGroupQuery(max_seed_groups=1),
            )
