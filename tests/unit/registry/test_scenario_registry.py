# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ScenarioRegistry._build_metadata and create_and_prepare_runner_async."""

import asyncio
import pkgutil
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import pyrit.scenario.scenarios as scenarios_package
import pyrit.scenario.scenarios.garak as garak_package
from pyrit.datasets import DatasetFetchError
from pyrit.executor.attack import RedTeamingAttack
from pyrit.models import (
    ComponentIdentifier,
    DatasetSelectionMode,
    Parameter,
    ScenarioDatasetOptions,
    ScenarioDatasetSettings,
    ScenarioRequirementsSummary,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    Scenario,
    ScenarioContext,
    ScenarioRequirements,
    ScenarioRunner,
    ScenarioTechnique,
    get_default_adversarial_target,
    override_default_adversarial_target,
)
from pyrit.score import Scorer
from unit.async_utils import (
    TEST_WATCHDOG_SECONDS,
    drain_tasks_async,
    wait_for_completion_async,
    wait_for_event_async,
)
from unit.mocks import MockPromptTarget


class _NotNoArgScenario:
    """A scenario-like stub whose constructor requires arguments."""

    @classmethod
    def supported_parameters(cls):
        return []

    def __init__(self, *, required_arg) -> None:
        self.required_arg = required_arg


class _MetadataTechnique(ScenarioTechnique):
    """Technique catalog for metadata expansion."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    ONE = ("one", {"default"}, "Runs the first attack.")
    TWO = ("two", {"default"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        """Return aggregate tags."""
        return {"all", "default"}

    @classmethod
    def default(cls) -> "_MetadataTechnique":
        """Return the default aggregate."""
        return cls.DEFAULT


class _MetadataScenario:
    """Minimal scenario-shaped metadata source."""

    BASELINE_ATTACK_POLICY = BaselineAttackPolicy.Enabled
    MAX_CONCRETE_TECHNIQUES = None
    uses_default_adversarial_target = False

    @classmethod
    def supported_parameters(cls):
        """Return no custom parameters."""
        return []

    @classmethod
    def get_exact_selection_unsupported_reason(cls) -> str | None:
        """Accept exact selections."""
        return None

    @classmethod
    def get_generator_unsupported_reason(cls) -> str | None:
        """Accept generators."""
        return None

    def __init__(self) -> None:
        self.version = 1
        self.technique_class = _MetadataTechnique
        self._supplied_objective_scorer = MagicMock(spec=Scorer)
        self._supplied_objective_scorer.get_identifier.return_value = ComponentIdentifier(
            class_name="MetadataScorer", class_module=__name__
        )

    def _with_default_params(self) -> "_MetadataScenario":
        return self

    def get_dataset_options(self) -> ScenarioDatasetOptions:
        """Return fixed dataset options."""
        return ScenarioDatasetOptions(mode=DatasetSelectionMode.FIXED)

    def get_default_dataset_settings(self) -> ScenarioDatasetSettings:
        """Return default dataset settings."""
        return ScenarioDatasetSettings(dataset_names=["sample"], max_seed_groups=4)

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=["sample"], max_seed_groups=4)

    def get_required_datasets(self) -> list[str]:
        return []

    def get_technique_unavailable_reason(self, technique: ScenarioTechnique) -> str | None:
        return None

    def get_requirements(self) -> ScenarioRequirements:
        return ScenarioRequirements()


class _MarkdownMetadataScenario(_MetadataScenario):
    """
    First paragraph with ``literal`` text.

    - Item one
    - [Split link](
      https://example.com)

    <script>alert("untrusted")</script>
    """


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("estimate", [False, True])
async def test_construction_offload_retains_context_and_ownership_async(
    *, patch_central_database: object, cancelled: bool, estimate: bool
) -> None:
    registry = ScenarioRegistry()
    scenario = MagicMock(spec=Scenario)
    prepare = AsyncMock()
    selected = MockPromptTarget()
    loop = asyncio.get_running_loop()
    backend_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    configured: list[object] = []

    def construct(name: str, *, params: dict, constructor_kwargs: dict | None = None) -> MagicMock:
        assert threading.get_ident() != backend_thread
        assert get_default_adversarial_target() is selected
        configured.append(params["objective_target"])
        loop.call_soon_threadsafe(entered.set)
        if not release.wait(TEST_WATCHDOG_SECONDS):
            raise TimeoutError("Construction was not released.")
        return scenario

    def get_estimate() -> MagicMock:
        assert threading.get_ident() != backend_thread
        assert get_default_adversarial_target() is selected
        return scenario

    async def prepare_async(**kwargs: object) -> None:
        assert asyncio.get_running_loop() is loop
        assert get_default_adversarial_target() is selected

    scenario.get_run_size_estimate.side_effect = get_estimate
    prepare.side_effect = prepare_async
    with (
        patch.object(registry, "_create_and_configure", side_effect=construct),
        patch.object(ScenarioRunner, "prepare_async", prepare),
    ):
        with override_default_adversarial_target(selected):
            operation = (
                registry.create_and_estimate_async(name="test", objective_target=selected)
                if estimate
                else registry.create_and_prepare_runner_async("test", objective_target=selected)
            )
            task = asyncio.create_task(operation)
        try:
            await wait_for_event_async(event=entered, tasks=[task])
            if cancelled:
                task.cancel()
                barrier = asyncio.Event()
                loop.call_soon(barrier.set)
                await asyncio.wait_for(barrier.wait(), TEST_WATCHDOG_SECONDS)
                assert not task.done()
                release.set()
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=task)
                prepare.assert_not_awaited()
            else:
                assert not task.done()
                release.set()
                outcome = await wait_for_completion_async(future=task)
                assert (outcome if estimate else outcome.scenario) is scenario
                (scenario.get_run_size_estimate.assert_called_once if estimate else prepare.assert_awaited_once)()
            if estimate:
                prepare.assert_not_awaited()
            else:
                scenario.get_run_size_estimate.assert_not_called()
            assert configured == [selected]
        finally:
            release.set()
            await drain_tasks_async(task)


def test_build_metadata_raises_when_scenario_requires_constructor_args() -> None:
    """Scenarios that cannot be instantiated with no args must surface a clear error."""
    registry = ScenarioRegistry()

    with pytest.raises(TypeError, match="must be instantiable with no arguments"):
        registry._build_metadata(name="not_no_arg", cls=_NotNoArgScenario)


def test_build_metadata_expands_ordered_default_techniques() -> None:
    """Catalog metadata exposes concrete defaults rather than only the aggregate name."""
    metadata = ScenarioRegistry()._build_metadata(name="sample", cls=_MetadataScenario)

    assert metadata.default_technique == "default"
    assert metadata.max_concrete_techniques is None
    assert metadata.uses_default_adversarial_target is False
    assert metadata.default_techniques == ("one", "two")
    assert metadata.technique_summaries[0].model_dump() == {
        "name": "one",
        "description": "Runs the first attack.",
        "tags": ["default"],
        "identifier": None,
    }
    assert metadata.technique_summaries[1].model_dump() == {
        "name": "two",
        "description": None,
        "tags": ["default"],
        "identifier": None,
    }
    assert dict(metadata.aggregate_technique_expansions) == {
        "all": ("one", "two"),
        "default": ("one", "two"),
    }
    assert metadata.dataset_options.mode is DatasetSelectionMode.FIXED
    assert metadata.dataset_defaults.max_seed_groups == 4
    assert metadata.default_objective_scorer_identifier == (
        _MetadataScenario()._supplied_objective_scorer.get_identifier()
    )


def test_build_metadata_reports_scenario_owned_adversarial_usage() -> None:
    """The catalog keeps a scenario's declared use of the shared target."""

    class AdversarialScenario(_MetadataScenario):
        uses_default_adversarial_target = True

    metadata = ScenarioRegistry()._build_metadata(name="adversarial", cls=AdversarialScenario)
    assert metadata.uses_default_adversarial_target is True


@pytest.mark.usefixtures("patch_central_database")
def test_build_metadata_gives_overrides_the_default_parameters() -> None:
    class PersonaScenario(Scenario):
        def __init__(self) -> None:
            super().__init__(objective_scorer=None)

        @classmethod
        def get_technique_class(cls) -> type[ScenarioTechnique]:
            return _MetadataTechnique

        @classmethod
        def additional_parameters(cls) -> list[Parameter]:
            return [Parameter(name="persona", description="Who asks.", param_type=str, default="pirate")]

        def get_default_seed_groups(self) -> SeedGroupQuery:
            return SeedGroupQuery(dataset_names=[f"{self.params['persona']}_questions"])

        def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
            factory = AttackTechniqueFactory(
                name="one", attack_class=RedTeamingAttack, attack_kwargs={"max_turns": len(self.params["persona"])}
            )
            return {factory.name: factory}

        async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
            raise NotImplementedError

    metadata = ScenarioRegistry()._build_metadata(name="persona", cls=PersonaScenario)

    assert metadata.uses_default_adversarial_target is True
    assert metadata.default_datasets == ("pirate_questions",)


def test_build_metadata_reports_why_a_scenario_refuses_exact_selection() -> None:
    """The catalog keeps the scenario's own reason for refusing an exact selection."""

    class OwnDataScenario(_MetadataScenario):
        @classmethod
        def get_exact_selection_unsupported_reason(cls) -> str | None:
            return "Own Data builds its requests from its own datasets."

    assert (
        ScenarioRegistry()._build_metadata(name="sample", cls=_MetadataScenario).exact_selection_unsupported_reason
        is None
    )
    metadata = ScenarioRegistry()._build_metadata(name="own_data", cls=OwnDataScenario)
    assert metadata.exact_selection_unsupported_reason == "Own Data builds its requests from its own datasets."


def test_build_metadata_describes_what_the_unconfigured_scenario_requires() -> None:
    """The catalog reads the scenario's requirements before any run configures it."""
    requirements = ScenarioRequirements(
        seed_group=SeedGroupRequirements(required_user_prompt=True), required_techniques=("one",)
    )

    class DemandingScenario(_MetadataScenario):
        def get_requirements(self) -> ScenarioRequirements:
            return requirements

    assert ScenarioRegistry()._build_metadata(name="sample", cls=_MetadataScenario).requirements == (
        ScenarioRequirementsSummary()
    )
    assert (
        ScenarioRegistry()._build_metadata(name="demanding", cls=DemandingScenario).requirements
        == requirements.describe()
    )


def test_build_metadata_preserves_structured_markdown_separately() -> None:
    """Scenario metadata keeps plain compatibility text and Markdown source."""
    metadata = ScenarioRegistry()._build_metadata(name="markdown", cls=_MarkdownMetadataScenario)

    assert "\n" not in metadata.class_description
    assert metadata.description_markdown == (
        "First paragraph with ``literal`` text.\n\n"
        "- Item one\n"
        "- [Split link](\n"
        "  https://example.com)\n\n"
        '<script>alert("untrusted")</script>'
    )


class _GarakMetadataScenario(_MetadataScenario):
    """A scenario defined inside a built-in package."""


_GarakMetadataScenario.__module__ = "pyrit.scenario.scenarios.garak.sample"


def _registry_with_modules(*modules: str | None) -> ScenarioRegistry:
    """Build a registry whose metadata names the given scenario packages."""
    registry = ScenarioRegistry()
    registry.get_all_registered_class_metadata = MagicMock(  # type: ignore[method-assign]
        return_value=[SimpleNamespace(module=module) for module in modules]
    )
    return registry


@pytest.mark.parametrize(
    ("scenario_class", "module"),
    [(_GarakMetadataScenario, "garak"), (_MetadataScenario, None)],
)
def test_build_metadata_names_the_built_in_package(scenario_class: type, module: str | None) -> None:
    """Built-in scenarios name their package; scenarios defined elsewhere name none."""
    assert ScenarioRegistry()._build_metadata(name="sample", cls=scenario_class).module == module


def test_list_modules_describes_each_built_in_package_sorted_by_display_name() -> None:
    """Every built-in package has a display name and a one-line description, listed once in display order."""
    registry = _registry_with_modules("technique", "garak", None, "foundry", "garak", "benchmark", "airt", "adaptive")

    modules = registry.list_modules()

    assert [(module.name, module.display_name) for module in modules] == [
        ("adaptive", "Adaptive"),
        ("airt", "AI Red Team"),
        ("benchmark", "Benchmark"),
        ("foundry", "Foundry"),
        ("garak", "Garak"),
        ("technique", "Technique"),
    ]
    assert modules[4].description == (
        "Ports of garak probes: encodings, prompt and latent injection, leak replay, package hallucination, "
        "and other known LLM weaknesses."
    )
    assert all(module.description and "\n" not in module.description for module in modules)


def test_list_modules_omits_packages_without_registered_scenarios() -> None:
    """Only packages that hold a registered scenario are listed."""
    assert _registry_with_modules(None).list_modules() == []
    assert [module.name for module in _registry_with_modules("garak").list_modules()] == ["garak"]


@pytest.mark.parametrize(
    "package_name",
    sorted(info.name for info in pkgutil.iter_modules(scenarios_package.__path__) if info.ispkg),
)
def test_every_built_in_scenario_package_has_a_display_name_and_description(package_name: str) -> None:
    """Every package under pyrit.scenario.scenarios names itself and describes its scenarios for the Launch tab."""
    [module] = _registry_with_modules(package_name).list_modules()

    assert module.name == package_name
    assert module.display_name.strip()
    assert module.description.strip()


def test_list_modules_requires_a_display_name(monkeypatch: pytest.MonkeyPatch) -> None:
    """A built-in package without a DISPLAY_NAME is a packaging defect, not an invalid argument."""
    monkeypatch.delattr(garak_package, "DISPLAY_NAME")

    with pytest.raises(TypeError, match="pyrit.scenario.scenarios.garak' must declare a DISPLAY_NAME"):
        _registry_with_modules("garak").list_modules()


@pytest.mark.usefixtures("patch_central_database")
async def test_create_runner_async_creates_sets_params_and_initializes() -> None:
    """The registry owns build + set-params + prepare and returns the scenario's runner."""
    registry = ScenarioRegistry()

    scenario = MagicMock()
    target = MagicMock()

    registry.create_instance = MagicMock(return_value=scenario)  # type: ignore[method-assign]

    with patch.object(ScenarioRunner, "prepare_async", new_callable=AsyncMock) as prepare:
        result = await registry.create_and_prepare_runner_async(
            "my.scenario",
            scenario_params={"foo": "bar"},
            scenario_result_id="sr-1",
            initial_metadata={"scheduler_managed_by": "test"},
            objective_target=target,
            max_concurrency=2,
        )

    assert result.scenario is scenario
    scenario.load_datasets_async.assert_not_called()
    registry.create_instance.assert_called_once_with("my.scenario")
    assert result.scenario_result_id == "sr-1"
    assert result.registry_name == "my.scenario"
    assert result.metadata == {"scheduler_managed_by": "test"}
    scenario.set_params_from_args.assert_called_once_with(
        args={"foo": "bar", "objective_target": target, "max_concurrency": 2}
    )
    prepare.assert_awaited_once_with()


async def test_create_and_estimate_async_configures_without_initializing() -> None:
    """Configured estimation uses the registry parameter lifecycle without creating a run."""
    registry = ScenarioRegistry()
    scenario = MagicMock()
    estimate = MagicMock()
    scenario.get_run_size_estimate = MagicMock(return_value=estimate)
    registry.create_instance = MagicMock(return_value=scenario)  # type: ignore[method-assign]

    with patch.object(ScenarioRunner, "prepare_async", new_callable=AsyncMock) as prepare:
        result = await registry.create_and_estimate_async(
            name="my.scenario",
            scenario_params={"num_jailbreaks": 2},
            scenario_techniques=["prompt_sending"],
            include_baseline=False,
        )

    assert result is estimate
    registry.create_instance.assert_called_once_with("my.scenario")
    scenario.set_params_from_args.assert_called_once_with(
        args={
            "num_jailbreaks": 2,
            "scenario_techniques": ["prompt_sending"],
            "include_baseline": False,
        }
    )
    scenario.get_run_size_estimate.assert_called_once_with()
    prepare.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_create_runner_async_omits_result_id_when_none() -> None:
    """When no scenario_result_id is supplied, the runner starts a new run."""
    registry = ScenarioRegistry()

    scenario = MagicMock()
    scenario.load_datasets_async = AsyncMock()
    registry.create_instance = MagicMock(return_value=scenario)  # type: ignore[method-assign]

    target = MagicMock()
    with patch.object(ScenarioRunner, "prepare_async", new_callable=AsyncMock) as prepare:
        result = await registry.create_and_prepare_runner_async("my.scenario", objective_target=target)

    registry.create_instance.assert_called_once_with("my.scenario")
    assert result.scenario_result_id is None
    assert result.registry_name == "my.scenario"
    scenario.set_params_from_args.assert_called_once_with(args={"objective_target": target})
    prepare.assert_awaited_once_with()


@pytest.mark.usefixtures("patch_central_database")
async def test_create_runner_async_loads_missing_datasets_before_initializing() -> None:
    """A new run loads what memory doesn't store, since preparation only reads memory."""
    registry = ScenarioRegistry()
    calls = MagicMock()
    calls.load_datasets_async = AsyncMock()
    registry.create_instance = MagicMock(return_value=calls)  # type: ignore[method-assign]

    with patch.object(ScenarioRunner, "prepare_async", new_callable=AsyncMock) as prepare:
        calls.attach_mock(prepare, "prepare_async")
        await registry.create_and_prepare_runner_async("my.scenario", objective_target=MagicMock())

    names = [call[0] for call in calls.mock_calls]
    assert names.index("load_datasets_async") < names.index("prepare_async")


@pytest.mark.usefixtures("patch_central_database")
async def test_create_runner_async_loads_nothing_without_a_target() -> None:
    """The target and scorer check refuses a run without a target, so nothing is downloaded for it."""
    registry = ScenarioRegistry()
    scenario = MagicMock()
    scenario.load_datasets_async = AsyncMock()
    scenario.readiness_checker.require_targets_and_scorers.side_effect = ValueError("objective_target")
    registry.create_instance = MagicMock(return_value=scenario)  # type: ignore[method-assign]

    with pytest.raises(ValueError, match="objective_target"):
        await registry.create_and_prepare_runner_async("my.scenario")
    scenario.load_datasets_async.assert_not_awaited()


@pytest.mark.usefixtures("patch_central_database")
async def test_create_runner_async_says_how_to_load_a_dataset_that_failed() -> None:
    """A failed load stops the run and names the dataset and the ways to load it."""
    registry = ScenarioRegistry()
    scenario = MagicMock()
    scenario.load_datasets_async = AsyncMock(side_effect=DatasetFetchError("no route", dataset_name="harmbench"))
    registry.create_instance = MagicMock(return_value=scenario)  # type: ignore[method-assign]

    with patch.object(ScenarioRunner, "prepare_async", new_callable=AsyncMock) as prepare:
        with pytest.raises(
            DatasetFetchError, match="no route The run needs this dataset. Load it from the Datasets page"
        ):
            await registry.create_and_prepare_runner_async("my.scenario", objective_target=MagicMock())
    prepare.assert_not_awaited()
