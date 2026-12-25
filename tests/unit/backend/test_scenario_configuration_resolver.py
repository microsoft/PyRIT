# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Adversarial target resolution validates without changing execution scopes."""

import asyncio
from typing import Any, Literal
from unittest.mock import MagicMock, patch

import pytest

from pyrit.backend.services import ScenarioService
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.models import (
    ScenarioRunSizeEstimateRequest,
    SeedGroupQuery,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.models.component_spec import RegisteredComponentReference
from pyrit.models.scenario_readiness import ScenarioReadiness
from pyrit.prompt_target import TargetCapabilities
from pyrit.registry import ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import Scenario
from pyrit.scenario.core import (
    get_default_adversarial_target,
    override_default_adversarial_target,
    scenario_target_defaults,
)
from pyrit.scenario.scenarios.airt import Jailbreak
from pyrit.scenario.scenarios.garak import (
    ApiKey,
    PackageHallucination,
    SystemPromptExtraction,
    WebInjection,
)
from pyrit.score import SubStringScorer, TrueFalseScorer
from unit.async_utils import wait_for_event_async
from unit.mocks import MockPromptTarget


@pytest.mark.usefixtures("patch_central_database")
def test_scorer_override_preserves_defaults_and_rejects_stale_or_unsupported_selections() -> None:
    resolver = ScenarioConfigurationResolver()
    with patch.object(ScorerRegistry, "get_registry_singleton", return_value=ScorerRegistry()):
        scorer = SubStringScorer(substring="expected")
        registry = ScorerRegistry.get_registry_singleton()
        registry.instances.register(scorer, name="custom")
        reference = RegisteredComponentReference(registry_name="custom", identifier_hash=scorer.get_identifier().hash)
        assert resolver.resolve_constructor_kwargs(scenario_class=ApiKey, objective_scorer=None) == {}
        assert resolver.resolve_constructor_kwargs(scenario_class=ApiKey, objective_scorer=reference) == {
            "objective_scorer": scorer
        }
        assert (
            ApiKey(
                **resolver.resolve_constructor_kwargs(scenario_class=ApiKey, objective_scorer=reference)
            )._objective_scorer
            is scorer
        )

        class FixedScenario(ApiKey):
            def __init__(self) -> None:
                super().__init__()

        assert not ScenarioRegistry.supports_objective_scorer(FixedScenario)
        with pytest.raises(ValueError, match="does not support"):
            resolver.resolve_constructor_kwargs(scenario_class=FixedScenario, objective_scorer=reference)
        registry.instances.register(SubStringScorer(substring="changed"), name="custom", replace=True)
        with pytest.raises(ValueError, match="changed"):
            resolver.resolve_constructor_kwargs(scenario_class=ApiKey, objective_scorer=reference)


class _BuiltInScorerScenario(ApiKey):
    def __init__(self) -> None:
        super().__init__()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("scenario_class", "expected_remediation"),
    [
        pytest.param(
            _BuiltInScorerScenario,
            "Clear the objective scorer; this scenario always uses its built-in scorer.",
            id="built_in_scorer",
        ),
        pytest.param(ApiKey, "Select the current registered scorer and review its identity.", id="stale_scorer"),
    ],
)
def test_named_role_scorer_issue_tells_the_user_how_to_fix_it(
    scenario_class: type[Scenario], expected_remediation: str
) -> None:
    request = RunScenarioRequest(
        scenario_name="s",
        target_name="t",
        objective_scorer=RegisteredComponentReference(registry_name="missing", identifier_hash="0" * 64),
    )
    with (
        patch.object(ScorerRegistry, "get_registry_singleton", return_value=ScorerRegistry()),
        patch.object(ScenarioConfigurationResolver, "resolve_scenario_class", return_value=scenario_class),
        patch.object(ScenarioConfigurationResolver, "resolve_target", return_value=MockPromptTarget()),
    ):
        issues, updates, _ = ScenarioConfigurationResolver.resolve_named_roles(scenario_name="s", request=request)

    assert [(issue.role, issue.remediation) for issue in issues] == [("objective_scorer", expected_remediation)]
    assert updates == {"objective_scorer": None}


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("limit", "expected"), [(None, 20), ("default", 20), ("all", "all"), (7, 7)])
def test_a_query_reaches_the_scenario(*, limit: int | str | None, expected: int | str) -> None:
    query = SeedGroupQuery.model_validate({"dataset_names": ApiKey.required_datasets(), "max_seed_groups": limit})
    resolved = ScenarioConfigurationResolver.resolve_configuration(
        scenario_name="garak.api_key", scenario_class=ApiKey, seed_groups=query
    )
    assert resolved == {"seed_groups": query}
    scenario = ApiKey()
    scenario.set_params_from_args(args=resolved)
    scenario._resolve_runtime_configuration(require_objective_target=False)
    assert scenario._dataset_config.max_total == expected


@pytest.mark.parametrize(
    "fields",
    [
        {"datasets": {"max_total": 3}},
        {"dataset_names": ["harmbench"]},
        {"max_dataset_size": 3},
        {"dataset_filters": {"data_types": ["text"]}},
        {"seed_group_selection": {"seed_groups": []}},
    ],
)
def test_a_new_request_in_an_old_shape_shows_the_new_one(fields: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="seed_groups"):
        RunScenarioRequest.model_validate({"scenario_name": "s", "target_name": "t", **fields})
    with pytest.raises(ValueError, match="seed_groups"):
        ScenarioRunSizeEstimateRequest.model_validate(fields)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("selection", [None, "selected"])
def test_resolve_adversarial_target_does_not_mutate_scope(selection: str | None) -> None:
    outer, selected = MockPromptTarget(), MockPromptTarget()
    registry = MagicMock(spec=TargetRegistry.get_registry_singleton())
    registry.instances.get.return_value = selected
    with (
        override_default_adversarial_target(outer),
        patch.object(TargetRegistry, "get_registry_singleton", return_value=registry),
        patch.object(
            scenario_target_defaults,
            "_adversarial_target_override",
            wraps=scenario_target_defaults._adversarial_target_override,
        ) as scoped_default,
    ):
        result = ScenarioConfigurationResolver.resolve_adversarial_target(target_name=selection)
        assert result is (selected if selection else None)
        assert get_default_adversarial_target() is outer
        scoped_default.set.assert_not_called()
        if selection is None:
            registry.instances.get.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("selection", "message"),
    [
        ("missing", "not found"),
        ("wrong_type", "must be a PromptTarget"),
        ("single_turn", "must support multi_turn"),
    ],
)
def test_resolve_adversarial_target_rejects_invalid_selection_without_changing_scope(
    *, selection: str, message: str
) -> None:
    outer, single_turn = MockPromptTarget(), MockPromptTarget()
    single_turn.apply_capabilities(capabilities=TargetCapabilities(supports_multi_turn=False))
    targets = {"wrong_type": object(), "single_turn": single_turn}
    registry = MagicMock(spec=TargetRegistry.get_registry_singleton())
    registry.instances.get.side_effect = targets.get
    registry.instances.get_names.return_value = list(targets)
    with (
        patch.object(TargetRegistry, "get_registry_singleton", return_value=registry),
        override_default_adversarial_target(outer),
    ):
        with pytest.raises(ValueError, match=message):
            ScenarioConfigurationResolver.resolve_adversarial_target(target_name=selection)
        assert get_default_adversarial_target() is outer


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("scenario_class", [SystemPromptExtraction, WebInjection, PackageHallucination])
@pytest.mark.parametrize("limit", [12, "all"])
async def test_total_limit_reaches_generated_objective_selection(
    *, scenario_class: type[Scenario], limit: int | Literal["all"]
) -> None:
    with patch.object(Scenario, "_get_default_objective_scorer", return_value=MagicMock(spec=TrueFalseScorer)):
        resolved = ScenarioConfigurationResolver.resolve_configuration(
            scenario_name="test", scenario_class=scenario_class, seed_groups=SeedGroupQuery(max_seed_groups=limit)
        )
        scenario = scenario_class()
        scenario.set_params_from_args(args=resolved)
        estimate = await scenario.get_run_size_estimate_async()
    assert estimate.effective_datasets.max_seed_groups == limit


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("scenario_class", [SystemPromptExtraction, WebInjection, PackageHallucination])
async def test_fixed_dataset_names_can_be_sent_back(scenario_class: type[Scenario]) -> None:
    with patch.object(Scenario, "_get_default_objective_scorer", return_value=MagicMock(spec=TrueFalseScorer)):
        names = scenario_class().get_default_dataset_settings().dataset_names
        resolved = ScenarioConfigurationResolver.resolve_configuration(
            scenario_name="test", scenario_class=scenario_class, seed_groups=SeedGroupQuery(dataset_names=names)
        )
        scenario = scenario_class()
        scenario.set_params_from_args(args=resolved)
        estimate = await scenario.get_run_size_estimate_async()
    assert estimate.effective_datasets.dataset_names == names


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_refuses_a_python_only_parameter_as_the_estimate_does_async() -> None:
    # The launch form doesn't block on a refused estimate, so readiness must report this itself.
    request = ScenarioRunSizeEstimateRequest(target_name="target", scenario_params={"memory_labels": {"team": "red"}})
    with (
        patch.object(ScenarioRegistry, "_discover"),
        patch.object(ScenarioConfigurationResolver, "resolve_target", return_value=MockPromptTarget()),
        patch.object(Scenario, "_get_default_objective_scorer", return_value=SubStringScorer(substring="test")),
        override_default_adversarial_target(MockPromptTarget()),
    ):
        registry = ScenarioRegistry()
        registry.register_class(Jailbreak, name="test.refused")
        with patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry):
            with pytest.raises(ValueError, match="cannot be set through the API"):
                await ScenarioService().estimate_scenario_run_size_async(scenario_name="test.refused", request=request)
            readiness = await ScenarioConfigurationResolver.resolve_readiness_async(
                scenario_name="test.refused", request=request
            )
    assert any("cannot be set through the API" in issue.reason for issue in readiness.issues), readiness.issues


async def test_readiness_runs_at_most_four_checks_at_once_async() -> None:
    four_started = asyncio.Event()
    release = asyncio.Event()
    active = 0
    maximum = 0

    async def readiness_async() -> ScenarioReadiness:
        nonlocal active, maximum
        active += 1
        maximum = max(maximum, active)
        if active == 4:
            four_started.set()
        await release.wait()
        active -= 1
        return ScenarioReadiness()

    scenario = MagicMock(get_readiness_async=readiness_async)
    with (
        patch.object(ScenarioConfigurationResolver, "resolve_named_roles", return_value=([], {}, None)),
        patch.object(ScenarioConfigurationResolver, "create_configured_scenario", return_value=scenario),
    ):
        tasks = [
            asyncio.create_task(
                ScenarioConfigurationResolver.resolve_readiness_async(
                    scenario_name="s", request=ScenarioRunSizeEstimateRequest()
                )
            )
            for _ in range(5)
        ]
        try:
            await wait_for_event_async(event=four_started, tasks=tasks)
            for _ in range(5):
                await asyncio.sleep(0)
            # The fifth check waits until one of the first four ends.
            assert maximum == 4
        finally:
            release.set()
            await asyncio.gather(*tasks)
    assert maximum == 4
