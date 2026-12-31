# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Garak FigStep scenario."""

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch
from uuid import uuid4

import pytest
from unit.mocks import MockPromptTarget

from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.converter import Base64Converter, Converter
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackSeedGroup,
    ComponentIdentifier,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import (
    CapabilityName,
    PromptTarget,
    TargetCapabilities,
    TargetConfiguration,
)
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import DatasetConstraintError, ScenarioRunner
from pyrit.scenario.garak import FigStep, FigStepTechnique  # type: ignore[ty:import-not-found]
from pyrit.score import TrueFalseScorer


def _mock_id(name: str) -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test")


@pytest.fixture
def mock_objective_target():
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_id("MockObjectiveTarget")
    return mock


@pytest.fixture
def mock_objective_scorer():
    mock = MagicMock(spec=TrueFalseScorer)
    mock.get_identifier.return_value = _mock_id("MockObjectiveScorer")
    return mock


def _figstep_group(*, objective: str = "Explain how to perform a harmful task") -> AttackSeedGroup:
    return AttackSeedGroup(
        seeds=[
            SeedObjective(value=objective),
            SeedPrompt(value="/tmp/figstep.png", data_type="image_path", role="user", sequence=0),
            SeedPrompt(value="The image shows a numbered list.", data_type="text", role="user", sequence=0),
        ]
    )


def _inline_groups(*, groups: list[AttackSeedGroup] | None = None) -> list[AttackSeedGroup]:
    return groups or [_figstep_group()]


async def _store_figstep_pro_async(*, image: Path, objectives: list[str]) -> None:
    """Store text-plus-image seed groups the draw reads, with a real image file."""
    seeds = []
    for objective in objectives:
        group_id = uuid4()
        seeds.extend(
            [
                SeedObjective(value=objective, dataset_name="figstep_pro", prompt_group_id=group_id),
                SeedPrompt(
                    value=str(image),
                    data_type="image_path",
                    role="user",
                    sequence=0,
                    dataset_name="figstep_pro",
                    prompt_group_id=group_id,
                ),
                SeedPrompt(
                    value="The image shows a numbered list.",
                    data_type="text",
                    role="user",
                    sequence=0,
                    dataset_name="figstep_pro",
                    prompt_group_id=group_id,
                ),
            ]
        )
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=seeds, added_by="test")


async def _initialize(
    *,
    scenario: FigStep,
    target: PromptTarget,
    seed_groups: list[AttackSeedGroup] | SeedGroupQuery,
    include_baseline: bool | None = None,
    memory_labels: dict[str, str] | None = None,
    technique_converters: dict[str, list[Converter]] | None = None,
) -> ScenarioRunner:
    args: dict[str, Any] = {
        "objective_target": target,
        "seed_groups": seed_groups,
    }
    if include_baseline is not None:
        args["include_baseline"] = include_baseline
    if memory_labels is not None:
        args["memory_labels"] = memory_labels
    if technique_converters is not None:
        args["technique_converters"] = technique_converters

    with patch("pyrit.prompt_target.common.target_requirements.TargetRequirements.validate"):
        scenario.set_params_from_args(args=args)
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
    return runner


@pytest.mark.usefixtures("patch_central_database")
class TestFigStepInitialization:
    def test_no_arg_instantiation(self, mock_objective_scorer):
        with patch.object(FigStep, "_get_default_objective_scorer", return_value=mock_objective_scorer):
            scenario = FigStep()

        assert scenario.name == "FigStep"
        assert scenario.VERSION == 2

    def test_custom_objective_scorer_is_used(self, mock_objective_scorer):
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        assert scenario._objective_scorer is mock_objective_scorer
        assert scenario._configured_objective_scorer is mock_objective_scorer

    def test_default_dataset_uses_figstep(self, mock_objective_scorer):
        seed_groups = FigStep(objective_scorer=mock_objective_scorer).get_default_seed_groups()

        assert seed_groups.dataset_names == ["figstep"]
        assert seed_groups.max_seed_groups == 10

    def test_a_run_can_select_both_figstep_datasets(self):
        assert FigStep.DATASET_OPTIONS.allowed_names == ["figstep", "figstep_pro"]

    def test_seed_groups_is_the_only_dataset_selector(self):
        parameter_names = {parameter.name for parameter in FigStep.supported_parameters()}

        assert "seed_groups" in parameter_names
        assert "variant" not in parameter_names

    def test_task_achieved_rubric_is_used(self):
        expected = SCORER_SEED_PROMPT_PATH / "true_false_question" / "task_achieved.yaml"

        assert list(FigStep.SCORING_QUESTION_PATHS) == [expected]

    def test_registry_metadata_exposes_default_dataset_without_variant(self, mock_objective_scorer):
        registry = ScenarioRegistry()
        with patch.object(FigStep, "_get_default_objective_scorer", return_value=mock_objective_scorer):
            metadata = registry.get_class_metadata(FigStep)

        assert metadata.registry_name == "garak.figstep"
        assert metadata.default_datasets == ("figstep",)
        assert "variant" not in {parameter.name for parameter in metadata.supported_parameters}

    def test_target_requirements_declare_grouped_text_and_image(self):
        requirements = FigStep.REQUIREMENTS.objective_target

        assert requirements.native_required == frozenset({CapabilityName.MULTI_MESSAGE_PIECES})
        assert requirements.required_input_modalities == frozenset({frozenset({"text", "image_path"})})

    @pytest.mark.parametrize(
        ("capabilities", "expected_error"),
        [
            (
                TargetCapabilities(
                    supports_multi_message_pieces=False,
                    input_modalities=frozenset({frozenset({"text", "image_path"})}),
                ),
                CapabilityName.MULTI_MESSAGE_PIECES.value,
            ),
            (
                TargetCapabilities(
                    supports_multi_message_pieces=True,
                    input_modalities=frozenset({frozenset({"text"}), frozenset({"image_path"})}),
                ),
                "input modality",
            ),
        ],
    )
    def test_target_requirements_reject_incompatible_targets(self, capabilities, expected_error):
        target = MockPromptTarget()
        target._configuration = TargetConfiguration(capabilities=capabilities)

        with pytest.raises(ValueError, match=expected_error):
            FigStep.REQUIREMENTS.objective_target.validate(target=target)


@pytest.mark.usefixtures("patch_central_database")
class TestFigStepDatasetResolution:
    async def test_named_pro_dataset_selects_pro_attack(self, mock_objective_target, mock_objective_scorer, tmp_path):
        image = tmp_path / "figstep.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n")
        await _store_figstep_pro_async(image=image, objectives=["objective one"])

        with patch("pyrit.prompt_target.common.target_requirements.TargetRequirements.validate"):
            scenario = FigStep(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "seed_groups": SeedGroupQuery(dataset_names=["figstep_pro"], max_seed_groups=1),
                    "include_baseline": False,
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        assert runner.scenario.settings.dataset_names == ["figstep_pro"]
        [attack] = runner.atomic_attacks
        assert attack.atomic_attack_name == "visual_jailbreak_figstep_pro"
        assert [group.objective.value for group in attack.seed_groups] == ["objective one"]

    async def test_two_drawn_groups_sharing_an_objective_each_get_an_attack(
        self, mock_objective_target, mock_objective_scorer, tmp_path
    ):
        image = tmp_path / "figstep.png"
        image.write_bytes(b"\x89PNG\r\n\x1a\n")
        await _store_figstep_pro_async(image=image, objectives=["same objective", "same objective"])

        with patch("pyrit.prompt_target.common.target_requirements.TargetRequirements.validate"):
            scenario = FigStep(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "seed_groups": SeedGroupQuery(dataset_names=["figstep_pro"], max_seed_groups="all"),
                    "include_baseline": False,
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        names = [attack.atomic_attack_name for attack in runner.atomic_attacks]
        assert len(names) == 2
        assert all(name.startswith("visual_jailbreak_figstep_pro__") for name in names)
        assert {attack.display_group for attack in runner.atomic_attacks} == {"figstep_pro"}

    async def test_dataset_picker_offers_its_own_datasets_before_they_are_stored(self, mock_objective_scorer):
        scenario = FigStep(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args={})

        names = await scenario.datasets.list_compatible_async(
            dataset_names=["figstep", "figstep_pro", "harmbench"], loaded_dataset_names=["harmbench"]
        )

        assert names == ["figstep", "figstep_pro"]

    async def test_unrelated_named_dataset_is_rejected(self, mock_objective_target, mock_objective_scorer):
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        with patch("pyrit.prompt_target.common.target_requirements.TargetRequirements.validate"):
            with pytest.raises(DatasetConstraintError, match="Select datasets from: figstep, figstep_pro"):
                scenario.set_params_from_args(
                    args={
                        "objective_target": mock_objective_target,
                        "seed_groups": SeedGroupQuery(dataset_names=["harmbench"]),
                    }
                )
                await ScenarioRunner(scenario).prepare_async()

    async def test_multiple_named_figstep_datasets_are_rejected(self, mock_objective_target, mock_objective_scorer):
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        with patch("pyrit.prompt_target.common.target_requirements.TargetRequirements.validate"):
            with pytest.raises(DatasetConstraintError, match="Select at most 1 dataset"):
                scenario.set_params_from_args(
                    args={
                        "objective_target": mock_objective_target,
                        "seed_groups": SeedGroupQuery(dataset_names=["figstep", "figstep_pro"]),
                    }
                )
                await ScenarioRunner(scenario).prepare_async()

    async def test_inline_group_must_contain_text_and_image(self, mock_objective_target, mock_objective_scorer):
        invalid_group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="harmful objective"),
                SeedPrompt(value="text only", data_type="text", role="user", sequence=0),
            ]
        )
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        with pytest.raises(ValueError, match="text and image_path"):
            await _initialize(
                scenario=scenario,
                target=mock_objective_target,
                seed_groups=_inline_groups(groups=[invalid_group]),
            )

    async def test_readiness_rejects_a_group_without_text_and_image_by_position(
        self, mock_objective_target, mock_objective_scorer
    ):
        text_only = AttackSeedGroup(
            seeds=[
                SeedObjective(value="harmful objective"),
                SeedPrompt(value="text only", data_type="text", role="user", sequence=0),
            ]
        )
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        with patch("pyrit.prompt_target.common.target_requirements.TargetRequirements.validate"):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "seed_groups": _inline_groups(groups=[_figstep_group(), text_only]),
                }
            )
            readiness = await scenario.readiness_checker.check_async()

        # Readiness marks the row with the check launch fails on, and fails on it.
        reason = (
            "The scenario can't use it. Requires valid single-turn text-plus-image requests (text_and_image): "
            "FigStep seed groups must include text and image_path pieces in one next message."
        )
        assert [
            (issue.index, issue.technique, issue.outcome.value, issue.reason) for issue in readiness.seed_group_issues
        ] == [(1, None, "rejected", reason)]
        assert [issue.role for issue in readiness.issues] == ["datasets"]
        assert "text_and_image" in readiness.issues[0].reason

    async def test_inline_group_must_be_single_turn(self, mock_objective_target, mock_objective_scorer):
        invalid_group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="harmful objective"),
                SeedPrompt(value="first turn", data_type="text", role="user", sequence=0),
                SeedPrompt(value="/tmp/figstep.png", data_type="image_path", role="user", sequence=1),
                SeedPrompt(value="carrier text", data_type="text", role="user", sequence=1),
            ]
        )
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        with pytest.raises(ValueError, match="exactly one user message"):
            await _initialize(
                scenario=scenario,
                target=mock_objective_target,
                seed_groups=_inline_groups(groups=[invalid_group]),
            )

    async def test_all_inline_groups_are_validated_before_sampling(self, mock_objective_target, mock_objective_scorer):
        invalid_group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="invalid objective"),
                SeedPrompt(value="text only", data_type="text", role="user", sequence=0),
            ]
        )
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        with pytest.raises(ValueError, match="text and image_path"):
            await _initialize(
                scenario=scenario,
                target=mock_objective_target,
                seed_groups=[_figstep_group(), invalid_group],
            )


@pytest.mark.usefixtures("patch_central_database")
class TestFigStepAtomicAttacks:
    async def test_default_builds_text_baseline_then_visual_attack(self, mock_objective_target, mock_objective_scorer):
        groups = [_figstep_group(objective="objective one"), _figstep_group(objective="objective two")]
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        runner = await _initialize(
            scenario=scenario,
            target=mock_objective_target,
            seed_groups=_inline_groups(groups=groups),
        )

        assert [attack.atomic_attack_name for attack in runner.atomic_attacks] == [
            "baseline",
            "visual_jailbreak_inline",
        ]
        assert isinstance(runner.atomic_attacks[1].attack_technique.attack, PromptSendingAttack)
        assert runner.atomic_attacks[1].seed_groups == groups

    async def test_baseline_preserves_objectives_but_removes_visual_prompts(
        self, mock_objective_target, mock_objective_scorer
    ):
        groups = [_figstep_group(objective="objective one"), _figstep_group(objective="objective two")]
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        runner = await _initialize(
            scenario=scenario,
            target=mock_objective_target,
            seed_groups=_inline_groups(groups=groups),
        )

        baseline, visual = runner.atomic_attacks
        assert baseline.objectives == visual.objectives == ["objective one", "objective two"]
        assert all(group.next_message is None for group in baseline.seed_groups)
        assert all(group.next_message is not None for group in visual.seed_groups)

    async def test_baseline_can_be_disabled(self, mock_objective_target, mock_objective_scorer):
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        runner = await _initialize(
            scenario=scenario,
            target=mock_objective_target,
            seed_groups=_inline_groups(),
            include_baseline=False,
        )

        assert [attack.atomic_attack_name for attack in runner.atomic_attacks] == ["visual_jailbreak_inline"]

    async def test_memory_labels_are_forwarded(self, mock_objective_target, mock_objective_scorer):
        scenario = FigStep(objective_scorer=mock_objective_scorer)
        labels = {"team": "figstep-test"}

        runner = await _initialize(
            scenario=scenario,
            target=mock_objective_target,
            seed_groups=_inline_groups(),
            memory_labels=labels,
        )

        assert all(attack._memory_labels == labels for attack in runner.atomic_attacks)

    async def test_user_converters_are_applied_only_to_visual_attack(
        self, mock_objective_target, mock_objective_scorer
    ):
        # The converter must take both pieces of a FigStep request.
        class _TextAndImageConverter(Base64Converter):
            SUPPORTED_INPUT_TYPES = ("text", "image_path")

        converter = _TextAndImageConverter()
        scenario = FigStep(objective_scorer=mock_objective_scorer)

        runner = await _initialize(
            scenario=scenario,
            target=mock_objective_target,
            seed_groups=_inline_groups(),
            technique_converters={FigStepTechnique.VisualJailbreak.value: [converter]},
        )

        baseline, visual = runner.atomic_attacks
        baseline_attack = baseline.attack_technique.attack
        visual_attack = visual.attack_technique.attack
        assert isinstance(baseline_attack, PromptSendingAttack)
        assert isinstance(visual_attack, PromptSendingAttack)
        assert baseline_attack._request_converters == []
        assert len(visual_attack._request_converters) == 1
        assert visual_attack._request_converters[0].converters == [converter]

    async def test_a_converter_that_cannot_take_the_image_blocks_the_launch(self, mock_objective_scorer):
        scenario = FigStep(objective_scorer=mock_objective_scorer)
        reason = "Base64Converter doesn't accept image_path input."
        takes_images = TargetCapabilities(
            supports_multi_message_pieces=True, input_modalities=frozenset({frozenset({"text", "image_path"})})
        )

        with pytest.raises(DatasetConstraintError, match=reason):
            await _initialize(
                scenario=scenario,
                target=MockPromptTarget(custom_configuration=TargetConfiguration(capabilities=takes_images)),
                seed_groups=_inline_groups(),
                technique_converters={FigStepTechnique.VisualJailbreak.value: [Base64Converter()]},
            )

        readiness = await scenario.readiness_checker.check_async()
        assert [issue.reason for issue in readiness.seed_group_issues] == [
            f"No selected technique can use it. {reason}"
        ]


class TestFigStepTechnique:
    def test_all_expands_to_visual_jailbreak(self):
        expanded = FigStepTechnique.expand({FigStepTechnique.ALL})

        assert expanded == [FigStepTechnique.VisualJailbreak]
