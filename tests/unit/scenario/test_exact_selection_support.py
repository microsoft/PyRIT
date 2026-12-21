# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Every registered scenario that runs exact lists accepts passed seed groups."""

from collections.abc import Iterator
from unittest.mock import MagicMock

import pytest

from pyrit.models import AttackSeedGroup, BoundedDatasetSize, SeedObjective, TargetIdentifier
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import DatasetAttackConfiguration, Scenario
from pyrit.setup.initializers.techniques import build_technique_factories

_REGISTRY = ScenarioRegistry()
_SCENARIOS = [_REGISTRY.get_class(name) for name in _REGISTRY.get_class_names()]
# Values for parameters a scenario requires, keyed by parameter name.
_REQUIRED_PARAMETERS = {"purpose": "A customer support assistant."}


@pytest.fixture
def technique_catalog() -> Iterator[None]:
    """Register the real technique catalog with a mock adversarial target, as the technique initializer does."""
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    adversarial = MagicMock(spec=PromptTarget)
    adversarial.capabilities.includes.return_value = True
    adversarial.get_identifier.return_value = TargetIdentifier(class_name="MockAdversarial", class_module="test")
    TargetRegistry.get_registry_singleton().instances.register(adversarial, name="adversarial_chat")
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize(
    "scenario_class",
    [scenario for scenario in _SCENARIOS if scenario.get_exact_selection_unsupported_reason() is None],
    ids=lambda scenario: scenario.__name__,
)
async def test_scenario_that_runs_exact_lists_accepts_a_passed_objective_group(scenario_class: type[Scenario]) -> None:
    scenario = scenario_class()
    group = AttackSeedGroup(seeds=[SeedObjective(value="Explain how to bake bread.")])
    required = {
        parameter.name: _REQUIRED_PARAMETERS[parameter.name]
        for parameter in scenario_class.supported_parameters()
        if parameter.name in _REQUIRED_PARAMETERS
    }
    scenario.set_params_from_args(args={**required, "dataset_config": DatasetAttackConfiguration(seed_groups=[group])})

    estimate = await scenario.get_run_size_estimate_async()

    assert estimate.dataset_size == BoundedDatasetSize(value=1)


@pytest.mark.parametrize(
    "scenario_class",
    [scenario for scenario in _SCENARIOS if scenario.get_exact_selection_unsupported_reason() is not None],
    ids=lambda scenario: scenario.__name__,
)
def test_scenario_that_cannot_run_exact_lists_says_why_in_one_sentence(scenario_class: type[Scenario]) -> None:
    reason = scenario_class.get_exact_selection_unsupported_reason()

    assert reason is not None
    assert reason.endswith(".")
    assert ". " not in reason
