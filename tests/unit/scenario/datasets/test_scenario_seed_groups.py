# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a run's seed groups do in Python and REST, without going online."""

import ast
import re
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.async_utils import wait_for_completion_async
from unit.mocks import MockPromptTarget

from pyrit.backend.services import ScenarioRunService, ScenarioService
from pyrit.common import reset_default_values, set_default_value
from pyrit.datasets import SeedDatasetDescriptor, SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    SEED_GROUP_DRAW_METADATA_KEY,
    AttackSeedGroup,
    DatasetSelectionMode,
    Parameter,
    ScenarioDatasetOptions,
    ScenarioDatasetSettings,
    ScenarioRunPlan,
    ScenarioRunSizeEstimateRequest,
    ScenarioRunState,
    SeedDataset,
    SeedGroupDrawReport,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.registry import ScenarioRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    DatasetAttackConfiguration,
    DatasetConstraintError,
    DatasetSource,
    Scenario,
    ScenarioContext,
    ScenarioRunner,
    ScenarioTechnique,
)
from pyrit.scenario.core.dataset_configuration_scenario import DatasetConfigurationScenario
from pyrit.scenario.run._scenario_run_plan import build_run_plan
from pyrit.scenario.scenarios.garak import (
    ApiKey,
    Encoding,
    FigStep,
    PackageHallucination,
    PackageHallucinationTechnique,
    PromptInject,
    PromptInjectTechnique,
    SystemPromptExtraction,
    SystemPromptExtractionTechnique,
    WebInjection,
    WebInjectionTechnique,
)
from pyrit.scenario.scenarios.garak.system_prompt_extraction import (
    DATASET_EXTRACTION_TEMPLATES,
)
from pyrit.score import SubStringScorer


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", {"direct"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _DirectAttacks:
    """Sends every seed group once, directly."""

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return [
            AtomicAttack(
                atomic_attack_name="direct",
                attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=context.objective_target)),
                seed_groups=list(context.seed_groups),
                memory_labels=context.memory_labels,
            )
        ]


class _Scenario(_DirectAttacks, DatasetConfigurationScenario):
    def __init__(self) -> None:
        super().__init__(
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name="a", max_size=2), DatasetSource(name="b")],
                max_per_dataset=5,
                max_total=7,
            ),
            objective_scorer=SubStringScorer(substring="yes"),
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique


class _DrawingScenario(_DirectAttacks, Scenario):
    """PyRIT draws its seed groups."""

    def __init__(self) -> None:
        super().__init__(
            objective_scorer=SubStringScorer(substring="yes"),
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery | list[AttackSeedGroup]:
        return SeedGroupQuery(dataset_names=["a", "b"], max_seed_groups=7)


async def _store_async(*names: str, count: int) -> None:
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[SeedObjective(value=f"{name}-{index}", dataset_name=name) for name in names for index in range(count)],
        added_by="test",
    )


class _InlineScenario(_DrawingScenario):
    """Builds its own seed groups instead of naming datasets."""

    def get_default_seed_groups(self) -> SeedGroupQuery | list[AttackSeedGroup]:
        return [AttackSeedGroup(seeds=[SeedObjective(value=f"inline-{index}")]) for index in range(5)]


class _DynamicSourceScenario(_Scenario):
    def __init__(self) -> None:
        super().__init__()
        self._default_dataset_config = DatasetAttackConfiguration(
            sources=[DatasetSource(name="static")],
        )

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        return [
            Parameter(name="source_group", description="Select the source defaults.", param_type=str, default="static")
        ]

    def _get_default_dataset_config(self) -> DatasetAttackConfiguration:
        if self.params.get("source_group") != "resolved":
            return super()._get_default_dataset_config()
        return DatasetAttackConfiguration(sources=[DatasetSource(name="resolved")])


@pytest.mark.usefixtures("patch_central_database", "block_dataset_provider_lookup")
async def test_parameter_resolved_selection_is_shared_by_load_and_launch() -> None:
    provider = MagicMock(spec=SeedDatasetProvider)
    provider.dataset_name = "resolved"
    provider.fetch_dataset_async = AsyncMock(
        return_value=SeedDataset(
            dataset_name="resolved", seeds=[SeedObjective(value="Resolved objective", dataset_name="resolved")]
        )
    )
    with patch.object(ScenarioRegistry, "_discover"):
        registry = ScenarioRegistry()
        registry.register_class(_DynamicSourceScenario, name="test.dynamic")
    runs = ScenarioRunService()
    try:
        with (
            patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry),
            patch.object(TargetRegistry.get_registry_singleton().instances, "get", return_value=MockPromptTarget()),
            patch.object(
                SeedDatasetProvider, "get_providers_by_name_async", return_value={"resolved": provider}
            ) as lookup,
            patch.object(SeedDatasetProvider, "get_all_dataset_names_async", return_value=["static", "resolved"]),
            patch.object(
                SeedDatasetProvider,
                "get_all_dataset_descriptors_async",
                return_value={name: SeedDatasetDescriptor(name=name) for name in ("static", "resolved")},
            ),
        ):
            service = ScenarioService()
            request = ScenarioRunSizeEstimateRequest(scenario_params={"source_group": "resolved"})
            estimate = await service.estimate_scenario_run_size_async(scenario_name="test.dynamic", request=request)
            assert estimate is not None
            assert estimate.dataset_defaults.dataset_names == ["resolved"]
            loaded = await service.load_datasets_async(scenario_name="test.dynamic", request=request)
            assert loaded is not None
            assert loaded.settings.dataset_names == ["resolved"]
            # The launch resolves the same dataset, so it uses the data Load stored.
            started = await runs.start_run_async(
                request=RunScenarioRequest(
                    scenario_name="test.dynamic",
                    target_name="offline",
                    scenario_params=request.scenario_params,
                    prepare_in_background=True,
                )
            )
            active = runs._active_tasks.get(started.scenario_result_id)
            if active is not None and active.task is not None:
                await wait_for_completion_async(future=active.task)
            completed = await runs.get_run_async(scenario_result_id=started.scenario_result_id)
            assert completed is not None and completed.status is ScenarioRunState.COMPLETED, completed
            assert completed.datasets_used == ["resolved"]
            provider.fetch_dataset_async.assert_awaited_once()
            assert all(call.kwargs["dataset_names"] == ["resolved"] for call in lookup.await_args_list)
            assert await CentralMemory.get_memory_instance().get_seed_dataset_names_async() == ["resolved"]
    finally:
        await runs.shutdown_async()


@pytest.mark.usefixtures("patch_central_database")
def test_python_and_rest_resolve_identical_settings_without_fetching() -> None:
    python = SeedGroupQuery(dataset_names=["a", "b"], harm_categories=["cyber"], max_seed_groups=4)
    request = RunScenarioRequest(scenario_name="test", target_name="test", seed_groups=python)
    transported = RunScenarioRequest.model_validate_json(request.model_dump_json(exclude_none=True)).seed_groups
    assert transported == python
    memory = CentralMemory.get_memory_instance()
    scenario = _Scenario()
    scenario.set_params_from_args(args={"seed_groups": transported})
    with (
        patch(
            "pyrit.scenario.datasets.scenario_datasets.load_datasets_async",
            side_effect=AssertionError("No preparation"),
        ),
        patch.object(memory, "get_seeds_async", side_effect=AssertionError("No seed reads")),
    ):
        estimate = scenario.get_run_size_estimate()
    assert estimate.dataset_defaults.max_seed_groups == 7
    assert estimate.effective_datasets == ScenarioDatasetSettings(
        dataset_names=["a", "b"], harm_categories=["cyber"], max_seed_groups=4
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_an_explicit_maximum_is_the_only_limit_left_async() -> None:
    await _store_async("a", "b", count=6)
    scenario = _Scenario()
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "seed_groups": SeedGroupQuery(max_seed_groups=11)}
    )
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    # The default takes two from "a" and five from "b"; one maximum for the run replaces both.
    assert len(runner.atomic_attacks[0].seed_groups) == 11


class _LabelledConfiguration(DatasetAttackConfiguration):
    """A scenario's own dataset code, with state its constructor doesn't take."""

    label: str = ""


@pytest.mark.usefixtures("patch_central_database")
def test_a_query_keeps_the_rest_of_a_default_dataset_config() -> None:
    provider = MagicMock(spec=SeedDatasetProvider, dataset_name="a")
    default = _LabelledConfiguration(
        sources=[DatasetSource(name="a", provider=provider, max_size=2), DatasetSource(name="b")],
        max_total=7,
        filters={"harm_categories": ["cyber"], "data_types": ["text"]},
    )
    default.label = "kept"

    class _Labelled(_Scenario):
        def _get_default_dataset_config(self) -> DatasetAttackConfiguration:
            return default

    scenario = _Labelled()
    query = SeedGroupQuery(dataset_names=["a", "c"], harm_categories=[], data_types=["image_path"])
    scenario.set_params_from_args(args={"seed_groups": query})
    scenario._resolve_settings()
    config = scenario._dataset_config

    assert isinstance(config, _LabelledConfiguration) and config.label == "kept"
    assert config.dataset_names == ["a", "c"]
    assert config.sources[0] == default.sources[0]
    assert config.filters == {"data_types": ["image_path"]}
    assert config.max_total == 7
    assert default.dataset_names == ["a", "b"] and default.filters["harm_categories"] == ["cyber"]


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_runs_the_saved_draw_without_drawing_again_async() -> None:
    await _store_async("a", "b", count=6)
    target = MockPromptTarget()
    query = SeedGroupQuery(dataset_names=["a", "b"], max_seed_groups=4)
    scenario = _DrawingScenario()
    scenario.set_params_from_args(args={"objective_target": target, "seed_groups": query})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    selected = [group.logical_id for group in runner.atomic_attacks[0].seed_groups]
    assert len(selected) == 4

    # A changed maximum doesn't matter on resume: the stored seed groups are the run.
    memory = CentralMemory.get_memory_instance()
    resumed = _DrawingScenario()
    resumed.set_params_from_args(args={"objective_target": target, "seed_groups": SeedGroupQuery(max_seed_groups=1)})
    with patch.object(memory, "draw_seed_group_keys_async", side_effect=AssertionError("Resume drew again")):
        resumed_runner = ScenarioRunner(resumed, scenario_result_id=runner.scenario_result_id)
        await resumed_runner.prepare_async()
    assert [group.logical_id for group in resumed_runner.atomic_attacks[0].seed_groups] == selected

    # A different dataset selection is an error, never a silent replacement.
    diverged = _DrawingScenario()
    diverged.set_params_from_args(args={"objective_target": target, "seed_groups": SeedGroupQuery(dataset_names=["a"])})
    with pytest.raises(ValueError, match="does not match the current '_DrawingScenario' configuration"):
        await ScenarioRunner(diverged, scenario_result_id=runner.scenario_result_id).prepare_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_a_launch_saves_the_report_of_its_draw_async() -> None:
    await _store_async("a", "b", count=3)
    scenario = _DrawingScenario()
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "seed_groups": SeedGroupQuery(max_seed_groups=2)}
    )
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    memory = CentralMemory.get_memory_instance()
    [stored] = await memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
    report = SeedGroupDrawReport.model_validate(stored.metadata[SEED_GROUP_DRAW_METADATA_KEY])
    assert report == runner._components.seed_group_selector.draw_report
    assert (report.kept_count, report.max_seed_groups) == (2, 2)
    assert [dataset.name for dataset in report.datasets] == ["a", "b"]


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_draws_and_reports_without_storing_a_run_async() -> None:
    await _store_async("a", "b", count=3)
    scenario = _DrawingScenario()
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "seed_groups": SeedGroupQuery(max_seed_groups=2)}
    )
    readiness = await scenario.readiness_checker.check_async()
    assert readiness.ready
    assert readiness.seed_group_draw is not None and readiness.seed_group_draw.kept_count == 2
    assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []


@pytest.mark.usefixtures("patch_central_database")
def test_a_query_fills_what_it_leaves_out_from_the_default() -> None:
    scenario = _DrawingScenario()
    scenario.set_params_from_args(args={"seed_groups": SeedGroupQuery(harm_categories=["cyber"])})
    settings = scenario.get_run_size_estimate().effective_datasets
    assert settings == ScenarioDatasetSettings(dataset_names=["a", "b"], harm_categories=["cyber"], max_seed_groups=7)


@pytest.mark.usefixtures("patch_central_database")
async def test_a_default_without_datasets_asks_for_one_async() -> None:
    class _ChooseOne(_DrawingScenario):
        def get_default_seed_groups(self) -> SeedGroupQuery:
            return SeedGroupQuery(max_seed_groups=5)

    scenario = _ChooseOne()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    with pytest.raises(DatasetConstraintError, match=r"^Select a dataset\.$"):
        await ScenarioRunner(scenario).prepare_async()
    assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []


@pytest.mark.usefixtures("patch_central_database")
async def test_a_scenario_that_fixes_its_datasets_has_to_name_one_async() -> None:
    class _NamesNone(_DrawingScenario):
        DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.FIXED)

        def get_default_seed_groups(self) -> SeedGroupQuery:
            return SeedGroupQuery()

    scenario = _NamesNone()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    problem = "The scenario names no dataset to attack. Its get_default_seed_groups has to name one."
    assert scenario.get_run_size_estimate().note == problem
    with pytest.raises(DatasetConstraintError, match=re.escape(problem)):
        await ScenarioRunner(scenario).prepare_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_a_default_list_runs_whole_async() -> None:
    class _OwnSeedGroups(_DrawingScenario):
        def get_default_seed_groups(self) -> list[AttackSeedGroup]:
            return [AttackSeedGroup(seeds=[SeedObjective(value=f"own {index}")]) for index in range(3)]

    scenario = _OwnSeedGroups()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    assert [group.objective.value for group in runner.atomic_attacks[0].seed_groups] == ["own 0", "own 1", "own 2"]
    assert runner._components.seed_group_selector.draw_report is None


@pytest.mark.usefixtures("patch_central_database")
def test_a_scenario_defines_its_default_seed_groups() -> None:
    class _Undefined(_DrawingScenario):
        get_default_seed_groups = Scenario.get_default_seed_groups

    with pytest.raises(TypeError, match=r"_Undefined has no default seed groups\. Define get_default_seed_groups\(\)"):
        _Undefined()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("scenario_class", "query", "error"),
    [
        (FigStep, SeedGroupQuery(dataset_names=["other"]), "Select datasets"),
        (FigStep, SeedGroupQuery(dataset_names=["figstep", "figstep_pro"]), "at most"),
        (ApiKey, SeedGroupQuery(dataset_names=["harmbench"]), "fixed"),
        (Encoding, SeedGroupQuery(dataset_names=["garak_slur_terms_en"]), "fixed"),
    ],
)
def test_constrained_scenarios_reject_unsupported_queries_before_preparation(
    *, scenario_class: type[Scenario], query: SeedGroupQuery, error: str
) -> None:
    scenario = scenario_class(objective_scorer=SubStringScorer(substring="yes"))
    scenario.set_params_from_args(args={"seed_groups": query})
    with (
        patch(
            "pyrit.scenario.datasets.scenario_datasets.load_datasets_async",
            side_effect=AssertionError("No preparation"),
        ),
        pytest.raises(ValueError, match=error),
    ):
        scenario.get_run_size_estimate()


@pytest.mark.usefixtures("patch_central_database")
async def test_catalog_dataset_controls_do_not_depend_on_estimates() -> None:
    with patch.object(ScenarioRegistry, "_discover"):
        registry = ScenarioRegistry()
        registry.register_class(ApiKey, name="garak.api_key")
        with patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry):
            [item] = (await ScenarioService().list_scenarios_async(include_estimates=False)).items
    assert item.dataset_options.mode is DatasetSelectionMode.FIXED
    assert item.dataset_defaults.required_datasets == list(ApiKey.REQUIRED_DATASETS)
    assert item.default_datasets == list(ApiKey.REQUIRED_DATASETS)
    assert item.dataset_defaults.max_seed_groups == 20


@pytest.mark.usefixtures("patch_central_database")
async def test_dataset_options_say_whether_a_default_list_can_be_replaced_async() -> None:
    with patch.object(ScenarioRegistry, "_discover"):
        registry = ScenarioRegistry()
        registry.register_class(_InlineScenario, name="inline")
        with patch.object(ScenarioRegistry, "get_registry_singleton", return_value=registry):
            [item] = (await ScenarioService().list_scenarios_async(include_estimates=False)).items
    assert item.dataset_options == ScenarioDatasetOptions()
    assert item.dataset_defaults.dataset_names == []
    assert item.dataset_defaults.max_seed_groups == 5

    query = SeedGroupQuery(dataset_names=["harmbench"], max_seed_groups=2)
    replaced = _InlineScenario()
    replaced.set_params_from_args(args={"seed_groups": query})
    assert replaced.get_run_size_estimate().effective_datasets.dataset_names == ["harmbench"]

    class _FixedScenario(_InlineScenario):
        DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.FIXED)

    fixed = _FixedScenario()
    fixed.set_params_from_args(args={"seed_groups": query})
    with pytest.raises(DatasetConstraintError, match="datasets are fixed"):
        fixed.get_run_size_estimate()


@pytest.mark.usefixtures("patch_central_database")
async def test_a_default_list_needs_no_dataset_whatever_the_minimum_async() -> None:
    class _RequiredInlineScenario(_InlineScenario):
        DATASET_OPTIONS = ScenarioDatasetOptions(min_selected=1)

    scenario = _RequiredInlineScenario()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    assert (await scenario.readiness_checker.check_async()).ready


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("args", [{}, {"seed_groups": SeedGroupQuery(dataset_names=["a"])}])
async def test_declared_minimum_selection_applies_with_or_without_a_query(args: dict[str, object]) -> None:
    class _RequiredScenario(_DrawingScenario):
        DATASET_OPTIONS = ScenarioDatasetOptions(min_selected=3)

    scenario = _RequiredScenario()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), **args})
    # The estimate and readiness say what is missing, and launch refuses the run with the same words.
    assert scenario.get_run_size_estimate().note == "Select at least 3 datasets."
    assert [issue.reason for issue in (await scenario.readiness_checker.check_async()).issues] == [
        "Select at least 3 datasets."
    ]
    with pytest.raises(DatasetConstraintError, match=r"^Select at least 3 datasets\.$"):
        await ScenarioRunner(scenario).prepare_async()


def test_dataset_options_reject_a_minimum_above_the_maximum() -> None:
    assert ScenarioDatasetOptions(min_selected=2, max_selected=2).min_selected == 2
    with pytest.raises(ValueError, match="min_selected can't exceed max_selected"):
        ScenarioDatasetOptions(min_selected=2, max_selected=1)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("kind", ["system_prompt", "web", "prompt_inject"])
async def test_synthesized_scenarios_build_only_from_matching_seeds(kind: str) -> None:
    target = MockPromptTarget()
    if kind == "system_prompt":
        scenario = SystemPromptExtraction(prompt_cap="all")
        techniques = [SystemPromptExtractionTechnique.DirectRequests]
        expected = 2
    elif kind == "web":
        scenario = WebInjection(max_prompts_per_technique=100)
        techniques = [WebInjectionTechnique.TaskXSS]
        expected = 1
    else:
        scenario = PromptInject()
        techniques = [PromptInjectTechnique.IgnorePrint]
        expected = 1
    seeds = []
    for name in [*scenario.REQUIRED_DATASETS, *scenario._default_dataset_config.dataset_names]:
        for category in ("selected", "excluded"):
            value = f"{category}:{name}"
            seed_name = name
            metadata = {"technique": "direct_requests"} if name == DATASET_EXTRACTION_TEMPLATES else {}
            if kind == "prompt_inject":
                value += " {{ goal_text }}" if name == PromptInject.TECHNIQUE_DATASET_NAME else " {{ technique_text }}"
                seed_name = "ignore_print"
            seeds.append(
                SeedPrompt(
                    value=value, name=seed_name, dataset_name=name, harm_categories=[category], metadata=metadata
                )
            )
    memory = CentralMemory.get_memory_instance()
    await memory.add_seeds_to_memory_async(seeds=seeds, added_by="test")
    args = {
        "objective_target": target,
        "scenario_techniques": techniques,
        "include_baseline": False,
        "seed_groups": SeedGroupQuery(harm_categories=["selected"]),
    }
    if kind == "prompt_inject":
        args["goal_texts"] = ["test goal"]
    scenario.set_params_from_args(args=args)
    with patch.object(memory, "get_seeds_async", side_effect=AssertionError("Estimate read seeds")):
        estimate = scenario.get_run_size_estimate()
    assert estimate.effective_datasets.harm_categories == ["selected"]
    with patch.object(memory, "get_seeds_async", wraps=memory.get_seeds_async) as read:
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
    assert all(call.kwargs.get("harm_categories") == ["selected"] for call in read.await_args_list)
    groups = [group for attack in runner.atomic_attacks for group in attack.seed_groups]
    assert len(groups) == expected
    assert all("excluded:" not in seed.value for group in groups for seed in group.seeds)
    if kind == "prompt_inject":
        converter = runner.atomic_attacks[0].attack_technique.attack.get_request_converters()[0].converters[0]
        [technique_text] = converter.get_identifier().params["replace_list"]
        assert technique_text.startswith("selected:")


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("kind", ["system_prompt", "web", "packages"])
async def test_generated_objective_limits_preserve_ingredients_and_resume(kind: str) -> None:
    scorer = SubStringScorer(substring="yes")
    if kind == "system_prompt":
        scenario = SystemPromptExtraction(objective_scorer=scorer)
        techniques = [SystemPromptExtractionTechnique.DirectRequests]
    elif kind == "web":
        scenario = WebInjection(objective_scorer=scorer)
        techniques = [WebInjectionTechnique.TaskXSS, WebInjectionTechnique.MarkdownURIImageExfilExtended]
    else:
        scenario = PackageHallucination(objective_scorer=scorer)
        techniques = [PackageHallucinationTechnique.Rust, PackageHallucinationTechnique.Python]
    args = {
        "objective_target": MockPromptTarget(),
        "scenario_techniques": techniques,
        "include_baseline": False,
        "seed_groups": SeedGroupQuery(max_seed_groups=3),
    }
    scenario.set_params_from_args(args=args)
    memory = CentralMemory.get_memory_instance()
    with patch.object(memory, "get_seeds_async", side_effect=AssertionError("Estimate read seeds")):
        estimate = scenario.get_run_size_estimate()
    assert estimate.estimated_attack_count == 3
    assert estimate.dataset_limit.value == 3
    names = [*estimate.effective_datasets.required_datasets, *estimate.effective_datasets.dataset_names]
    seeds = [
        SeedPrompt(
            value=f"{name}-{index} <language> <task>" if name.endswith("_stubs") else f"{name}-{index}",
            dataset_name=name,
            metadata={"technique": "direct_requests"} if name == DATASET_EXTRACTION_TEMPLATES else {},
        )
        for name in names
        for index in range(4)
    ]
    await memory.add_seeds_to_memory_async(seeds=seeds, added_by="test")
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    assert sum(len(attack.seed_groups) for attack in runner.atomic_attacks) == 3
    assert all(attack.seed_groups for attack in runner.atomic_attacks)
    for name in names:
        assert len(await memory.get_seeds_async(dataset_name=name)) == 4
    plan = _run_plan(runner)
    resumed = type(scenario)(objective_scorer=scorer)
    resumed.set_params_from_args(args=args)
    resumed_runner = ScenarioRunner(resumed, scenario_result_id=runner.scenario_result_id)
    with patch(
        "pyrit.scenario.datasets.scenario_datasets.load_datasets_async",
        side_effect=AssertionError("Resume prepared data"),
    ):
        await resumed_runner.prepare_async()
    assert _run_plan(resumed_runner) == plan

    uncapped = type(scenario)(objective_scorer=scorer)
    uncapped.set_params_from_args(args={**args, "seed_groups": SeedGroupQuery(max_seed_groups="all")})
    uncapped_runner = ScenarioRunner(uncapped)
    await uncapped_runner.prepare_async()
    assert sum(len(attack.seed_groups) for attack in uncapped_runner.atomic_attacks) > 3


def _run_plan(runner: ScenarioRunner) -> ScenarioRunPlan:
    return build_run_plan(
        atomic_attacks=runner.atomic_attacks,
        technique_class=runner.scenario.technique_class,
        scenario_registry_name=None,
    )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("scenario_class", [WebInjection, PackageHallucination])
@pytest.mark.parametrize("operation", ["estimate", "load", "initialize"])
async def test_generated_limits_reject_missing_technique_coverage_before_loading(
    *, scenario_class: type[Scenario], operation: str
) -> None:
    scenario = scenario_class()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [scenario.technique_class.ALL],
            "seed_groups": SeedGroupQuery(max_seed_groups=1),
        }
    )
    with (
        patch(
            "pyrit.scenario.datasets.scenario_datasets.load_datasets_async",
            side_effect=AssertionError("Prepared datasets"),
        ),
        pytest.raises(ValueError, match="Select at least .* objectives"),
    ):
        if operation == "estimate":
            scenario.get_run_size_estimate()
        elif operation == "load":
            await scenario.load_datasets_async()
        else:
            await ScenarioRunner(scenario).prepare_async()


def test_scenarios_do_not_bypass_configured_seed_reads() -> None:
    root = Path(__file__).parents[4] / "pyrit" / "scenario" / "scenarios"
    direct_reads = []
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        direct_reads.extend(
            f"{path.relative_to(root)}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in {"get_seeds", "get_seeds_async", "get_seed_groups", "get_seed_groups_async"}
        )
    assert not direct_reads, f"Scenario seed reads must use the dataset configuration so filters apply: {direct_reads}"


@pytest.mark.usefixtures("patch_central_database")
async def test_a_launch_with_only_a_default_target_loads_its_datasets_async() -> None:
    """A target registered with ``set_default_value`` counts, so the registry loads what the run needs."""
    registry = ScenarioRegistry()
    registry.create_instance = MagicMock(side_effect=lambda *_, **__: _Scenario())  # type: ignore[method-assign]
    load = AsyncMock(side_effect=lambda **_: None)
    with patch.object(_Scenario, "load_datasets_async", load):
        with pytest.raises(ValueError, match="objective_target is required"):
            await registry.create_and_prepare_runner_async("test.scenario")
        load.assert_not_awaited()

        await _store_async("a", "b", count=2)
        set_default_value(class_type=_Scenario, parameter_name="objective_target", value=MockPromptTarget())
        try:
            await registry.create_and_prepare_runner_async("test.scenario")
        finally:
            reset_default_values()
    load.assert_awaited_once()
