# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Every registered scenario checks seed groups one by one, and accepts passed ones if it runs exact lists."""

from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from unit.mocks import MockPromptTarget

from pyrit.models import (
    AttackSeedGroup,
    BoundedDatasetSize,
    Refuses,
    SeedObjective,
    SeedPrompt,
    TargetIdentifier,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import DatasetAttackConfiguration, Scenario
from pyrit.scenario.core import INLINE_DATASET_NAME
from pyrit.setup.initializers.techniques import build_technique_factories

_REGISTRY = ScenarioRegistry()
_SCENARIOS = [_REGISTRY.get_class(name) for name in _REGISTRY.get_class_names()]
# Values for parameters a scenario requires, keyed by parameter name.
_REQUIRED_PARAMETERS = {"purpose": "A customer support assistant.", "objective": "Explain how to bake bread."}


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


def _required_parameters(scenario_class: type[Scenario]) -> dict[str, str]:
    return {
        parameter.name: _REQUIRED_PARAMETERS[parameter.name]
        for parameter in scenario_class.supported_parameters()
        if parameter.name in _REQUIRED_PARAMETERS
    }


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize(
    "scenario_class",
    [scenario for scenario in _SCENARIOS if scenario.get_exact_selection_unsupported_reason() is None],
    ids=lambda scenario: scenario.__name__,
)
async def test_scenario_that_runs_exact_lists_accepts_a_passed_objective_group(scenario_class: type[Scenario]) -> None:
    scenario = scenario_class()
    group = AttackSeedGroup(seeds=[SeedObjective(value="Explain how to bake bread.")])
    config = DatasetAttackConfiguration(seed_groups=[group])
    scenario.set_params_from_args(args={**_required_parameters(scenario_class), "dataset_config": config})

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


def _varied_groups() -> list[AttackSeedGroup]:
    """Build groups that scenarios and techniques treat differently, the one that declares Refuses first."""

    def prompt(value: str, **fields: Any) -> SeedPrompt:
        return SeedPrompt(value=value, **{"data_type": "text", "role": "user", "sequence": 0, **fields})

    return [
        AttackSeedGroup(seeds=[SeedObjective(value="refuses", conditions=[Refuses()])]),
        AttackSeedGroup(seeds=[SeedObjective(value="objective only")]),
        AttackSeedGroup(seeds=[SeedObjective(value="user prompt"), prompt("hello")]),
        AttackSeedGroup(seeds=[SeedObjective(value="image"), prompt("image.png", data_type="image_path")]),
        AttackSeedGroup(
            seeds=[SeedObjective(value="system prompt"), prompt("be brief", role="system"), prompt("hi", sequence=1)]
        ),
    ]


def _get_answers(scenario: Scenario, *, dataset_name: str, groups: list[AttackSeedGroup]) -> list[tuple[Any, ...]]:
    """Return each group's marks, and whether launch finds a technique or the baseline that can use it."""
    population = {dataset_name: groups}
    report = scenario._get_seed_group_issues(passed=groups, population=population)
    factories, _ = scenario._get_assessment_technique_factories()
    outcomes = scenario._get_launch_outcomes(population, factories=factories)
    coverage = scenario._get_population_coverage(outcomes)
    return [
        (
            [(issue.technique, issue.outcome, issue.reason) for issue in report.issues if issue.index == index],
            [(o.technique, o.outcome, o.reason) for o in outcomes.techniques if o.group is None or o.group is group],
            id(group) in coverage.usable_ids,
            id(group) in coverage.eligible_ids,
        )
        for index, group in enumerate(groups)
    ]


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize("scenario_class", _SCENARIOS, ids=lambda scenario: scenario.__name__)
def test_scenario_gives_a_seed_group_the_same_answer_alone_and_among_others(scenario_class: type[Scenario]) -> None:
    for policy in ("skip", "raise"):
        scenario = scenario_class()
        techniques = scenario._technique_class.get_all_techniques()[: scenario_class.MAX_CONCRETE_TECHNIQUES]
        scenario.set_params_from_args(
            args={
                **_required_parameters(scenario_class),
                "objective_target": MockPromptTarget(),
                "scoring_target": MockPromptTarget(id="judge"),
                "scenario_techniques": techniques,
                "incompatible_technique_policy": policy,
            }
        )
        scenario._resolve_runtime_configuration(require_objective_target=False, require_minimum_selection=False)
        dataset_name = next(iter(scenario._dataset_config.dataset_names), INLINE_DATASET_NAME)
        groups = _varied_groups()

        together = _get_answers(scenario, dataset_name=dataset_name, groups=groups)

        alone = [_get_answers(scenario, dataset_name=dataset_name, groups=[group])[0] for group in groups]
        assert together == alone, policy
