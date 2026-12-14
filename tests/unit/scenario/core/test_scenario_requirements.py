# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The scenario's one requirements declaration, its run-dependent reader, and the deprecated target attribute."""

from collections.abc import Iterator
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.models import SeedGroupRequirements
from pyrit.prompt_target import (
    CHAT_TARGET_REQUIREMENTS,
    CapabilityName,
    TargetCapabilities,
    TargetConfiguration,
    TargetRequirements,
)
from pyrit.scenario import Scenario, ScenarioRequirements
from pyrit.scenario.core import override_default_adversarial_target
from pyrit.scenario.scenarios.airt import Scam
from pyrit.scenario.scenarios.foundry import AssertPolicy
from pyrit.score import ScorerRequirements, SubStringScorer

_SYSTEM_PROMPT = TargetRequirements(native_required=frozenset({CapabilityName.SYSTEM_PROMPT}))


def test_requirements_default_to_requiring_nothing() -> None:
    requirements = ScenarioRequirements()
    assert requirements.objective_target == TargetRequirements()
    assert requirements.seed_group == SeedGroupRequirements()
    assert requirements.baseline_seed_group == SeedGroupRequirements()
    assert requirements.objective_scorer == ScorerRequirements()
    assert requirements.adversarial_chat == TargetRequirements()


@pytest.mark.parametrize(
    "fields",
    [
        {"objective_target": SeedGroupRequirements()},
        {"seed_group": TargetRequirements()},
        {"baseline_seed_group": None},
        {"objective_scorer": TargetRequirements()},
        {"adversarial_chat": ScorerRequirements()},
    ],
)
def test_requirements_reject_the_wrong_type_for_a_field(fields: dict[str, Any]) -> None:
    with pytest.raises(TypeError, match=next(iter(fields))):
        ScenarioRequirements(**fields)


@pytest.mark.parametrize(
    "seed_group",
    [SeedGroupRequirements(objective_only=True), SeedGroupRequirements(objective_only=True, try_adapt=True)],
)
def test_scenario_seed_groups_reject_technique_only_adaptation(seed_group: SeedGroupRequirements) -> None:
    with pytest.raises(ValueError, match="TechniqueRequirements"):
        ScenarioRequirements(seed_group=seed_group)
    # The baseline filters groups like a technique does, so it may ask for objective-only input.
    assert ScenarioRequirements(baseline_seed_group=seed_group).baseline_seed_group == seed_group


@pytest.fixture
def scam_roles() -> Iterator[None]:
    with (
        patch.object(Scenario, "_get_default_objective_scorer", return_value=SubStringScorer(substring="test")),
        override_default_adversarial_target(MockPromptTarget()),
    ):
        yield


def _without_system_prompt() -> MockPromptTarget:
    return MockPromptTarget(custom_configuration=TargetConfiguration(capabilities=TargetCapabilities()))


class _SystemPromptForOneDataset(Scam):
    """Requires a system prompt only for runs that select the ``private_prompts`` dataset."""

    def get_requirements(self) -> ScenarioRequirements:
        requirements = super().get_requirements()
        if "private_prompts" not in self._dataset_config.dataset_names:
            return requirements
        return replace(requirements, objective_target=_SYSTEM_PROMPT)


@pytest.mark.usefixtures("patch_central_database", "scam_roles")
@pytest.mark.parametrize("dataset", ["private_prompts", "airt_scams"])
def test_a_run_dependent_target_requirement_reads_the_resolved_datasets(dataset: str) -> None:
    scenario = _SystemPromptForOneDataset()
    # Chosen by an override, which resolves after the scenario's dataset configuration.
    scenario.set_params_from_args(
        args={"objective_target": _without_system_prompt(), "dataset_overrides": {"sources": [{"name": dataset}]}}
    )
    issues = [issue.role for issue in scenario.get_readiness().issues]
    if dataset == "private_prompts":
        assert issues == ["objective_target"]
        with pytest.raises(ValueError, match="system_prompt"):
            scenario._resolve_runtime_configuration(require_objective_target=True)
    else:
        assert issues == []
        scenario._resolve_runtime_configuration(require_objective_target=True)


def test_deprecated_target_requirements_move_into_requirements() -> None:
    with pytest.warns(DeprecationWarning, match=r"_Legacy\.TARGET_REQUIREMENTS"):

        class _Legacy(Scam):
            TARGET_REQUIREMENTS = _SYSTEM_PROMPT

    assert ScenarioRequirements(objective_target=_SYSTEM_PROMPT) == _Legacy.REQUIREMENTS
    assert ScenarioRequirements() == Scam.REQUIREMENTS


def test_deprecated_target_requirements_join_a_requirements_declaration_without_a_target() -> None:
    seed_group = SeedGroupRequirements(required_user_prompt=True)
    with pytest.warns(DeprecationWarning):

        class _Mixed(Scam):
            REQUIREMENTS = ScenarioRequirements(seed_group=seed_group, adversarial_chat=CHAT_TARGET_REQUIREMENTS)
            TARGET_REQUIREMENTS = _SYSTEM_PROMPT

    assert (
        ScenarioRequirements(
            objective_target=_SYSTEM_PROMPT, seed_group=seed_group, adversarial_chat=CHAT_TARGET_REQUIREMENTS
        )
        == _Mixed.REQUIREMENTS
    )


def test_a_target_requirement_declared_twice_is_rejected() -> None:
    with pytest.warns(DeprecationWarning), pytest.raises(TypeError, match="twice"):

        class _Twice(Scam):
            REQUIREMENTS = ScenarioRequirements(objective_target=_SYSTEM_PROMPT)
            TARGET_REQUIREMENTS = _SYSTEM_PROMPT


def test_a_built_in_subclass_replaces_only_the_target_requirement() -> None:
    with pytest.warns(DeprecationWarning):

        class _PolicyWithSystemPrompt(AssertPolicy):
            TARGET_REQUIREMENTS = _SYSTEM_PROMPT

    assert replace(AssertPolicy.REQUIREMENTS, objective_target=_SYSTEM_PROMPT) == _PolicyWithSystemPrompt.REQUIREMENTS
    assert AssertPolicy.REQUIREMENTS.objective_target == TargetRequirements()
