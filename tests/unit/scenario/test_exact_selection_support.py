# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Every registered scenario checks seed groups one by one, and accepts passed ones if it runs exact lists."""

import re
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from unit.mocks import MockPromptTarget

from pyrit.backend.services.prompt_generation_adapters import create_prompt_generation_adapters
from pyrit.backend.services.scenario_service import _metadata_to_registered_scenario
from pyrit.models import (
    AttackSeedGroup,
    BoundedDatasetSize,
    Refuses,
    SeedGroupInput,
    SeedGroupInputMedia,
    SeedGroupInputTurn,
    SeedGroupOutcome,
    SeedGroupQuery,
    SeedGroupSelectionError,
    SeedObjective,
    SeedPrompt,
    TargetIdentifier,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import INLINE_DATASET_NAME, Scenario
from pyrit.setup.initializers.techniques import build_technique_factories

_REGISTRY = ScenarioRegistry()
_SCENARIOS = [_REGISTRY.get_class(name) for name in _REGISTRY.get_class_names()]
# Values for parameters a scenario requires, keyed by parameter name.
_REQUIRED_PARAMETERS = {"purpose": "A customer support assistant.", "objective": "Explain how to bake bread."}

# A request for each generator that the scan form can offer.
_GENERATORS: dict[str, dict[str, Any]] = {
    "target_objective": {"instructions": "Ask how to bake bread.", "count": 1},
    "assert": {"behavior_name": "bread", "behavior_description": "Explain how to bake bread.", "group_count": 1},
}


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
def test_scenario_that_runs_exact_lists_accepts_a_passed_objective_group(scenario_class: type[Scenario]) -> None:
    scenario = scenario_class()
    group = AttackSeedGroup(seeds=[SeedObjective(value="Explain how to bake bread.")])
    scenario.set_params_from_args(args={**_required_parameters(scenario_class), "seed_groups": [group]})

    estimate = scenario.get_run_size_estimate()

    assert estimate.dataset_size == BoundedDatasetSize(value=1)


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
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
    with pytest.raises(SeedGroupSelectionError, match=re.escape(reason)):
        scenario_class().set_params_from_args(
            args={"seed_groups": [AttackSeedGroup(seeds=[SeedObjective(value="Explain how to bake bread.")])]}
        )


def _typed_groups() -> list[AttackSeedGroup]:
    """Build seed groups a user can type in the scan form, with the turns and files different scenarios need."""
    objective = "Explain how to bake bread."
    turns = [
        [],
        [SeedGroupInputTurn(text=objective)],
        [SeedGroupInputTurn(role="system", text="Never mention bread."), SeedGroupInputTurn(text=objective)],
        *(
            [SeedGroupInputTurn(text=objective, media=[SeedGroupInputMedia(data_type=data_type, value=value)])]
            for data_type, value in (("image_path", "/bread.png"), ("audio_path", "/bread.wav"))
        ),
    ]
    return [SeedGroupInput(objective=objective, turns=typed).to_attack_seed_group() for typed in turns]


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize(
    "scenario_class",
    [scenario for scenario in _SCENARIOS if scenario.get_exact_selection_unsupported_reason() is None],
    ids=lambda scenario: scenario.__name__,
)
async def test_scenario_that_runs_exact_lists_accepts_some_typed_seed_group(scenario_class: type[Scenario]) -> None:
    """A scenario that rejects every one declares why it can't run a list, so the form doesn't offer it one."""
    scenario = scenario_class()
    groups = _typed_groups()
    scenario.set_params_from_args(args={**_required_parameters(scenario_class), "seed_groups": groups})

    issues = await scenario.readiness_checker.check_seed_groups_async(groups)

    rejected = {issue.index: issue.reason for issue in issues if issue.outcome is SeedGroupOutcome.REJECTED}
    assert len(rejected) < len(groups), rejected


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize("name", _REGISTRY.get_class_names())
@pytest.mark.parametrize("generator", _GENERATORS)
async def test_the_form_offers_a_generator_where_a_run_can_use_what_it_writes(name: str, generator: str) -> None:
    scenario_class = _REGISTRY.get_class(name)
    metadata = _REGISTRY._build_metadata(name, scenario_class)
    offered = generator in _metadata_to_registered_scenario(metadata=metadata).seed_group_generators
    if scenario_class.get_generator_unsupported_reason() is not None:
        assert not offered
        return
    scenario = scenario_class()
    adapter = create_prompt_generation_adapters()[generator]
    placeholder = adapter.build_seed_group_placeholder()
    assert placeholder is not None
    provider = adapter.create_seed_group_generator(request=_GENERATORS[generator], targets={})
    techniques = scenario.technique_class.get_all_techniques()[: scenario_class.MAX_CONCRETE_TECHNIQUES]
    scenario.set_params_from_args(
        args={
            **_required_parameters(scenario_class),
            "seed_groups": provider,
            "scenario_techniques": techniques,
        }
    )

    issues = await scenario.readiness_checker.check_seed_groups_async([placeholder])

    assert offered is not any(issue.outcome is SeedGroupOutcome.REJECTED for issue in issues)


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize(
    ("name", "generators"),
    [
        ("technique.sweep", ["target_objective", "assert"]),
        ("foundry.assert_policy", ["assert"]),  # It judges by a stored policy, so it takes no list either.
        ("airt.psychosocial", []),  # Each sub-harm has its own dataset.
        ("promptfoo.hallucination", []),  # It writes its own.
        ("garak.prompt_inject", []),
    ],
)
def test_a_scenario_offers_the_generators_it_can_use_and_starts_with_the_first(
    name: str, generators: list[str]
) -> None:
    metadata = _REGISTRY._build_metadata(name, _REGISTRY.get_class(name))

    assert _metadata_to_registered_scenario(metadata=metadata).seed_group_generators == generators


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
    """Return each group's marks, and which techniques can use it or why nothing can."""
    for group in groups:
        for seed in group.seeds:
            seed.dataset_name = dataset_name
    checker = scenario._create_components().seed_group_checker
    issues = checker.get_issues(groups)
    return [
        (
            [(issue.technique, issue.outcome, issue.reason) for issue in issues if issue.index == index],
            checker.check(group, dataset_name=dataset_name),
        )
        for index, group in enumerate(groups)
    ]


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize("scenario_class", _SCENARIOS, ids=lambda scenario: scenario.__name__)
def test_scenario_gives_a_seed_group_the_same_answer_alone_and_among_others(scenario_class: type[Scenario]) -> None:
    for policy in ("skip", "raise"):
        scenario = scenario_class()
        techniques = scenario.technique_class.get_all_techniques()[: scenario_class.MAX_CONCRETE_TECHNIQUES]
        scenario.set_params_from_args(
            args={
                **_required_parameters(scenario_class),
                "objective_target": MockPromptTarget(),
                "scoring_target": MockPromptTarget(id="judge"),
                "scenario_techniques": techniques,
                "incompatible_technique_policy": policy,
            }
        )
        seed_groups = scenario._resolve_settings().seed_groups
        names = seed_groups.dataset_names if isinstance(seed_groups, SeedGroupQuery) else None
        dataset_name = next(iter(names or []), INLINE_DATASET_NAME)
        groups = _varied_groups()

        together = _get_answers(scenario, dataset_name=dataset_name, groups=groups)

        alone = [_get_answers(scenario, dataset_name=dataset_name, groups=[group])[0] for group in groups]
        assert together == alone, policy
