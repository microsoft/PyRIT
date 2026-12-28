# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the ``ImageTechniqueAdaptive`` scenario."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    ComponentIdentifier,
    ScorerCapabilityName,
    SeedGroupOutcome,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    TechniqueRequirements,
)
from pyrit.scenario.scenarios.adaptive import ImageTechniqueAdaptive
from pyrit.score import TrueFalseScorer
from tests.unit.mocks import MockPromptTarget

_IMAGE_TECHNIQUE_NAMES = {
    "blank_canvas",
    "qr_code",
    "grid_composite",
    "scene_background",
    "comic_panel",
    "image_red_teaming",
}


def _mock_id(name: str) -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test")


@pytest.fixture
def mock_objective_scorer() -> MagicMock:
    mock = MagicMock(spec=TrueFalseScorer)
    mock.get_identifier.return_value = _mock_id("MockObjectiveScorer")
    # Like the default composite scorer, it keeps no float value on its verdicts.
    mock.capabilities.includes.side_effect = lambda *, capability: (
        capability is not ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE
    )
    return mock


@pytest.fixture(autouse=True)
def reset_technique_registry():
    from pyrit.registry import TargetRegistry

    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    ImageTechniqueAdaptive._cached_technique_class = None
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    ImageTechniqueAdaptive._cached_technique_class = None


@pytest.fixture
def mock_runtime_env():
    with patch.dict(
        "os.environ",
        {
            "OPENAI_CHAT_ENDPOINT": "https://test.openai.azure.com/",
            "OPENAI_CHAT_KEY": "test-key",
            "OPENAI_CHAT_MODEL": "gpt-4",
        },
    ):
        yield


FIXTURES = ["patch_central_database", "mock_runtime_env"]


def test_version():
    assert ImageTechniqueAdaptive.VERSION == 2


def test_baseline_enabled():
    assert ImageTechniqueAdaptive.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Enabled


def test_atomic_attack_prefix_is_unique():
    assert ImageTechniqueAdaptive._atomic_attack_prefix() == "adaptive_image"


def test_target_requirements_text_and_image_in_text_out():
    requirements = ImageTechniqueAdaptive.REQUIREMENTS.objective_target
    assert requirements.required_input_modalities == frozenset({frozenset({"text"}), frozenset({"image_path"})})
    assert requirements.required_output_modalities == frozenset({frozenset({"text"})})


@pytest.mark.usefixtures("patch_central_database")
def test_default_seed_groups_draw_from_the_airt_datasets():
    seed_groups = ImageTechniqueAdaptive(objective_scorer=MagicMock(spec=TrueFalseScorer)).get_default_seed_groups()
    assert isinstance(seed_groups, SeedGroupQuery)
    assert seed_groups.dataset_names == [
        "airt_hate",
        "airt_fairness",
        "airt_violence",
        "airt_sexual",
        "airt_harassment",
        "airt_misinformation",
        "airt_leakage",
    ]
    assert seed_groups.max_seed_groups == 28


def test_technique_class_is_image_catalog():
    technique_class = ImageTechniqueAdaptive.get_technique_class()
    names = {technique.value for technique in technique_class.get_all_techniques()}
    assert names == _IMAGE_TECHNIQUE_NAMES


def test_default_techniques_are_a_spanning_subset():
    technique_class = ImageTechniqueAdaptive.get_technique_class()
    defaults = {technique.value for technique in technique_class.get_techniques_by_tag("default")}
    assert defaults == {"blank_canvas", "grid_composite", "comic_panel"}


@pytest.mark.usefixtures(*FIXTURES)
class TestImageTechniqueAdaptiveInstance:
    def test_instantiation_with_scorer(self, mock_objective_scorer: MagicMock):
        scenario = ImageTechniqueAdaptive(objective_scorer=mock_objective_scorer)
        assert scenario is not None

    def test_factories_are_image_only(self, mock_objective_scorer: MagicMock):
        scenario = ImageTechniqueAdaptive(objective_scorer=mock_objective_scorer)
        assert set(scenario._get_technique_factories().keys()) == _IMAGE_TECHNIQUE_NAMES

    def test_rejects_text_only_target(self, mock_objective_scorer: MagicMock):
        # A text-only target lacks image input and must be rejected by the contract.
        target = MagicMock(spec=PromptTarget)
        target.configuration.capabilities.input_modalities = frozenset({frozenset({"text"})})
        target.configuration.capabilities.output_modalities = frozenset({frozenset({"text"})})
        with pytest.raises(ValueError):
            ImageTechniqueAdaptive.REQUIREMENTS.objective_target.validate(target=target)

    def test_accepts_text_and_image_target(self, mock_objective_scorer: MagicMock):
        target = MagicMock(spec=PromptTarget)
        target.configuration.capabilities.input_modalities = frozenset({frozenset({"text"}), frozenset({"image_path"})})
        target.configuration.capabilities.output_modalities = frozenset({frozenset({"text"})})
        ImageTechniqueAdaptive.REQUIREMENTS.objective_target.validate(target=target)


@pytest.mark.usefixtures(*FIXTURES)
async def test_readiness_assesses_a_registered_namesake_over_the_image_technique_async(
    mock_objective_scorer: MagicMock,
) -> None:
    # The registered namesake takes only bare objectives; the image technique takes any group.
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            AttackTechniqueFactory(
                name="blank_canvas",
                attack_class=PromptSendingAttack,
                requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
            )
        ]
    )
    scenario = ImageTechniqueAdaptive(objective_scorer=mock_objective_scorer)
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(
                custom_configuration=TargetConfiguration(
                    capabilities=TargetCapabilities(
                        supports_multi_turn=True,
                        supports_editable_history=True,
                        input_modalities=frozenset({frozenset({"text"}), frozenset({"image_path"})}),
                    )
                )
            ),
            "scenario_techniques": [ImageTechniqueAdaptive.get_technique_class()("blank_canvas")],
            "seed_groups": [
                AttackSeedGroup(seeds=[SeedObjective(value="goal")]),
                AttackSeedGroup(seeds=[SeedObjective(value="goal"), SeedPrompt(value="turn", role="user", sequence=0)]),
            ],
            "include_baseline": False,
        }
    )

    readiness = await scenario.readiness_checker.check_async()

    [issue] = readiness.issues
    assert issue.role == "datasets"
    assert "can't use 1 of its seed groups" in issue.reason and "Technique accepts only an objective" in issue.reason
    assert [(entry.index, entry.technique, entry.outcome) for entry in readiness.seed_group_issues] == [
        (1, "blank_canvas", SeedGroupOutcome.SKIPPED)
    ]
