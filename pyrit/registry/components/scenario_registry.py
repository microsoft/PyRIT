# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Scenario registry for discovering and managing PyRIT scenarios.

A ``Registry`` for ``Scenario`` classes that discovers all available subclasses
from the ``pyrit.scenario.scenarios`` package and from user-defined initialization
scripts. Like the other component registries it is a unified ``Registry``: it owns
a validated class catalog and builds instances via ``create_instance``. Its
buildable classes are keyed by **dotted registry name** (e.g. ``garak.encoding``)
rather than by class name, so ``_discover``/``_get_registry_name`` are overridden.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

from pyrit.common import print_deprecation_message
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.datasets import SeedGroupGenerator
from pyrit.models import (
    ScenarioDatasetOptions,
    ScenarioDatasetSettings,
    ScenarioIdentifier,
    ScenarioModuleSummary,
    ScenarioRequirementsSummary,
    ScenarioRunSizeEstimate,
    ScenarioTechniqueSummary,
    SeedGroupRequirements,
    class_name_to_snake_case,
)
from pyrit.registry.components.attack_technique_registry import AttackTechniqueRegistry
from pyrit.registry.registry import ParamBagRegistry
from pyrit.registry.registry_metadata import RegistryMetadata

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from types import ModuleType

    from pyrit.models import ComponentIdentifier, Parameter
    from pyrit.scenario import Scenario, ScenarioRunner, ScenarioTechnique


@dataclass(frozen=True)
class ScenarioMetadata(RegistryMetadata):
    """
    Metadata describing a registered Scenario class.

    Use get_class() to get the actual class.
    """

    scenario_version: int = field(kw_only=True, default=1)
    supports_objective_scorer: bool = field(kw_only=True, default=False)

    # The built-in package that groups this scenario (e.g., "garak"); None outside pyrit.scenario.scenarios.
    module: str | None = field(kw_only=True, default=None)

    # The default technique name (e.g., "single_turn")
    default_technique: str = field(kw_only=True)

    # Ordered concrete techniques selected by the default technique policy.
    default_techniques: tuple[str, ...] = field(kw_only=True, default=())

    # Dedented class docstring with Markdown structure preserved.
    description_markdown: str = field(kw_only=True, default="")

    # All available technique names for this scenario.
    all_techniques: tuple[str, ...] = field(kw_only=True)

    # The scenario's technique catalog itself, so a caller can resolve a technique token
    # without instantiating the scenario. The name tuples above are a projection of it
    # and cannot expand an aggregate selector or produce the member a run needs.
    technique_class: type[ScenarioTechnique] = field(kw_only=True)

    # Descriptions and tags for each available concrete technique.
    technique_summaries: tuple[ScenarioTechniqueSummary, ...] = field(kw_only=True, default=())
    default_objective_scorer_identifier: ComponentIdentifier | None = field(kw_only=True, default=None)

    # Aggregate techniques that combine multiple attack approaches.
    aggregate_techniques: tuple[str, ...] = field(kw_only=True)

    # Ordered aggregate selector -> concrete technique expansions.
    aggregate_technique_expansions: tuple[tuple[str, tuple[str, ...]], ...] = field(kw_only=True, default=())

    # Default dataset names used by this scenario.
    default_datasets: tuple[str, ...] = field(kw_only=True)

    # Dataset changes the scenario accepts, and its default dataset settings. Both are static:
    # they never depend on memory contents or on a run-size estimate succeeding.
    dataset_options: ScenarioDatasetOptions = field(kw_only=True, default_factory=ScenarioDatasetOptions)
    dataset_defaults: ScenarioDatasetSettings = field(kw_only=True, default_factory=ScenarioDatasetSettings)

    # Scenario-declared custom parameters.
    supported_parameters: tuple[Parameter, ...] = field(kw_only=True, default=())

    baseline_policy: Literal["enabled", "disabled", "forbidden"] = field(kw_only=True, default="enabled")

    include_baseline_by_default: bool = field(kw_only=True, default=True)
    uses_default_adversarial_target: bool = field(kw_only=True, default=False)
    max_concrete_techniques: int | None = field(kw_only=True, default=None)

    # Why the scenario can't run an exact list of seed groups, or None when it can.
    exact_selection_unsupported_reason: str | None = field(kw_only=True, default=None)
    # Why the scenario can't have a generator write its seed groups, or None when it can.
    generator_unsupported_reason: str | None = field(kw_only=True, default=None)

    # What every seed group of a run needs, which says whether the scenario can use what a generator writes.
    seed_group_requirements: SeedGroupRequirements = field(kw_only=True, default_factory=SeedGroupRequirements)

    # Whether a run that doesn't choose any seed groups writes new ones.
    generates_default_seed_groups: bool = field(kw_only=True, default=False)

    # What the scenario requires from each role of a run, read from an unconfigured instance.
    requirements: ScenarioRequirementsSummary = field(kw_only=True, default_factory=ScenarioRequirementsSummary)


class ScenarioRegistry(ParamBagRegistry["Scenario", ScenarioMetadata]):
    """
    Registry for discovering and managing available scenario classes.

    Discovers every concrete ``Scenario`` subclass under ``pyrit.scenario.scenarios``
    via the unified ``Registry`` base (recursive subclass enumeration). Unlike the
    component registries, scenarios are keyed by their **dotted module path** (e.g.
    ``"garak.encoding"``, ``"foundry.red_team_agent"``) rather than class name, so
    only ``_get_registry_name`` and ``_build_metadata`` are customized.
    """

    _DISCOVERY_PACKAGE = "pyrit.scenario.scenarios"

    def _ensure_metadata(self) -> dict[str, ScenarioMetadata]:
        """
        Refresh the bounded metadata snapshot when the factory pool changes.

        Returns:
            dict[str, ScenarioMetadata]: The current metadata snapshot.
        """
        with self._metadata_build_lock:
            while True:
                revision = AttackTechniqueRegistry.get_registry_singleton().catalog_revision
                with self._catalog_lock:
                    if getattr(self, "_technique_revision", None) != revision:
                        self._metadata_cache = None
                        self._catalog_version += 1
                        self._technique_revision = revision
                metadata = super()._ensure_metadata()
                if revision == AttackTechniqueRegistry.get_registry_singleton().catalog_revision:
                    return metadata

    def _discover(self) -> None:
        """Materialize every built-in scenario before subclass discovery."""
        from pyrit.scenario.scenarios import _materialize_scenarios

        _materialize_scenarios()
        super()._discover()

    def _identifier_type(self) -> type[ComponentIdentifier] | None:
        """Return ``ScenarioIdentifier`` so ``Param.*`` markers drive derivation."""
        return ScenarioIdentifier

    def _metadata_class(self) -> type[ScenarioMetadata]:
        """Return the concrete metadata dataclass this registry builds."""
        return ScenarioMetadata

    def _base_type(self) -> type[Scenario]:
        """Return the ``Scenario`` base class, imported lazily."""
        from pyrit.scenario import Scenario

        return Scenario

    def _discovery_package(self) -> ModuleType:
        """Return the ``pyrit.scenario.scenarios`` package scanned for scenario classes."""
        import pyrit.scenario.scenarios as scenarios_package

        return scenarios_package

    def _get_registry_name(self, cls: type[Scenario]) -> str:
        """
        Key scenarios by their dotted module path (e.g. ``"airt.rapid_response"``).

        The path is the scenario module's location relative to
        ``pyrit.scenario.scenarios``. Scenarios discovered outside that package
        (e.g. user-defined ones) fall back to a suffix-stripped snake_case class name.

        Args:
            cls (type[Scenario]): The scenario class.

        Returns:
            str: The dotted registry name.
        """
        module = cls.__module__ or ""
        prefix = f"{self._DISCOVERY_PACKAGE}."
        if module.startswith(prefix):
            relative = module[len(prefix) :]
            if relative:
                return relative
        return class_name_to_snake_case(cls.__name__, suffix="Scenario")

    def _get_module_name(self, cls: type[Scenario]) -> str | None:
        """
        Name the built-in package that holds a scenario class.

        Args:
            cls (type[Scenario]): The scenario class.

        Returns:
            str | None: The package under ``pyrit.scenario.scenarios`` (e.g. ``"garak"``), or None
                for a scenario defined anywhere else.
        """
        prefix = f"{self._DISCOVERY_PACKAGE}."
        module = cls.__module__ or ""
        if not module.startswith(prefix):
            return None
        package, separator, _ = module[len(prefix) :].partition(".")
        return package if separator else None

    def list_modules(self) -> list[ScenarioModuleSummary]:
        """
        List the built-in scenario packages that hold at least one registered scenario.

        Each package names itself in a ``DISPLAY_NAME`` constant and describes its scenarios in the
        first paragraph of its docstring.

        Returns:
            list[ScenarioModuleSummary]: The packages, sorted by display name.
        """
        names = {metadata.module for metadata in self.get_all_registered_class_metadata() if metadata.module}
        summaries = [self._build_module_summary(name) for name in names]
        return sorted(summaries, key=lambda summary: summary.display_name.casefold())

    def _build_module_summary(self, name: str) -> ScenarioModuleSummary:
        """
        Describe one built-in scenario package from its ``DISPLAY_NAME`` and docstring.

        Args:
            name (str): The package name under ``pyrit.scenario.scenarios``.

        Returns:
            ScenarioModuleSummary: The package's name, display name, and description.

        Raises:
            TypeError: If the package does not declare a ``DISPLAY_NAME`` string. This is a packaging
                defect, not an invalid argument, so the API reports it as a server error.
        """
        package = importlib.import_module(f"{self._DISCOVERY_PACKAGE}.{name}")
        display_name = getattr(package, "DISPLAY_NAME", None)
        if not isinstance(display_name, str) or not display_name:
            raise TypeError(f"Scenario package '{package.__name__}' must declare a DISPLAY_NAME string.")
        return ScenarioModuleSummary(
            name=name,
            display_name=display_name,
            description=RegistryMetadata.summary_from_docstring(package),
        )

    def _build_metadata(  # pyrit-keyword-only-exempt Registry subclass extension hook (name, cls)
        self, name: str, cls: type[Scenario]
    ) -> ScenarioMetadata:
        """
        Build metadata for a Scenario class.

        Instantiates the scenario with no arguments and reads the technique/dataset
        configuration off the instance. Every registered scenario MUST be no-arg
        instantiable (defer required-input validation to ``ScenarioRunner.prepare_async``
        or ``_build_atomic_attacks_async``); otherwise this raises ``TypeError``.

        Args:
            name: The registry name of the scenario.
            cls: The scenario class to describe.

        Returns:
            ScenarioMetadata describing the scenario class.

        Raises:
            TypeError: If ``cls()`` cannot be called with no arguments.
        """
        description = RegistryMetadata.description_from_docstring(cls, fallback="No description available")
        description_markdown = RegistryMetadata.markdown_from_docstring(cls, fallback=description)

        supported_parameters = tuple(cls.supported_parameters())

        try:
            instance = cls()  # type: ignore[ty:missing-argument]
        except TypeError as exc:
            raise TypeError(
                f"Scenario {cls.__module__}.{cls.__name__} (registered as "
                f"{name!r}) must be instantiable with no arguments so the registry can introspect "
                f"its techniques and default dataset config. Make all constructor parameters "
                f"optional (defaulting to None) and defer required-input validation to "
                f"ScenarioRunner.prepare_async() or _build_atomic_attacks_async(). Original error: {exc}"
            ) from exc
        # Overrides read ``self.params``, so the catalog asks with the default ones.
        instance = instance._with_default_params()

        technique_class = instance.technique_class
        default_techniques = tuple(
            technique.value for technique in technique_class.resolve(None, default=technique_class.default())
        )
        all_techniques = tuple(s.value for s in technique_class.get_all_techniques())
        technique_summaries = tuple(
            ScenarioTechniqueSummary(
                name=technique.value,
                description=technique.description,
                tags=sorted(technique.tags),
                identifier=technique.identifier,
            )
            for technique in technique_class.get_all_techniques()
        )
        aggregate_techniques = tuple(s.value for s in technique_class.get_aggregate_techniques())
        aggregate_technique_expansions = tuple(
            (
                aggregate.value,
                tuple(technique.value for technique in technique_class.expand({aggregate})),
            )
            for aggregate in technique_class.get_aggregate_techniques()
        )
        dataset_defaults = instance.get_default_dataset_settings()
        requirements = instance.get_requirements()
        exact_selection_unsupported_reason = cls.get_exact_selection_unsupported_reason()
        # Imported here to avoid a cycle at package import.
        from pyrit.score import Scorer

        scorer = instance._supplied_objective_scorer

        return ScenarioMetadata(
            class_name=cls.__name__,
            class_module=cls.__module__,
            class_description=description,
            registry_name=name,
            module=self._get_module_name(cls),
            scenario_version=instance.version,
            supports_objective_scorer=self.supports_objective_scorer(cls),
            default_technique=technique_class.default().value,
            default_techniques=default_techniques,
            description_markdown=description_markdown,
            all_techniques=all_techniques,
            technique_class=technique_class,
            technique_summaries=technique_summaries,
            default_objective_scorer_identifier=scorer.get_identifier() if isinstance(scorer, Scorer) else None,
            aggregate_techniques=aggregate_techniques,
            aggregate_technique_expansions=aggregate_technique_expansions,
            default_datasets=(*instance.get_required_datasets(), *dataset_defaults.dataset_names),
            dataset_options=instance.get_dataset_options(),
            dataset_defaults=dataset_defaults,
            supported_parameters=supported_parameters,
            baseline_policy=instance.BASELINE_ATTACK_POLICY.value,
            include_baseline_by_default=instance.BASELINE_ATTACK_POLICY.value == "enabled",
            uses_default_adversarial_target=instance.uses_default_adversarial_target,
            max_concrete_techniques=instance.MAX_CONCRETE_TECHNIQUES,
            exact_selection_unsupported_reason=exact_selection_unsupported_reason,
            generator_unsupported_reason=cls.get_generator_unsupported_reason(),
            seed_group_requirements=requirements.seed_group,
            generates_default_seed_groups=isinstance(instance.get_default_seed_groups(), SeedGroupGenerator),
            requirements=requirements.describe(),
        )

    async def create_and_estimate_async(
        self,
        *,
        name: str,
        scenario_params: dict[str, Any] | None = None,
        constructor_kwargs: dict[str, Any] | None = None,
        **estimate_kwargs: Any,
    ) -> ScenarioRunSizeEstimate:
        """
        Build, parameterize, and estimate a scenario without initializing a run.

        Args:
            name: Registered scenario name.
            scenario_params: Scenario-declared parameter values.
            constructor_kwargs: Explicit constructor inputs, such as a custom objective scorer.
            **estimate_kwargs: Common resolved values such as techniques, seed groups, baseline choice, and an
                optional objective target.

        Returns:
            ScenarioRunSizeEstimate: Structured configured-run estimate.
        """

        def estimate() -> ScenarioRunSizeEstimate:
            params = {**(scenario_params or {}), **estimate_kwargs}
            scenario = self._create_and_configure(name, params=params, constructor_kwargs=constructor_kwargs)
            return scenario.get_run_size_estimate()

        return await run_legacy_sync_async(estimate)

    async def create_and_initialize_async(self, name: str, **kwargs: Any) -> Scenario:
        """
        Prepare a scenario's run, but return the scenario. Use ``create_and_prepare_runner_async`` instead.

        Args:
            name (str): The registry name of the scenario.
            **kwargs (Any): The other arguments of ``create_and_prepare_runner_async``.

        Returns:
            Scenario: The scenario, whose deprecated ``run_async`` runs what was prepared.
        """
        print_deprecation_message(
            old_item="ScenarioRegistry.create_and_initialize_async",
            new_item="ScenarioRegistry.create_and_prepare_runner_async",
            removed_in="1.5.0",
        )
        runner = await self.create_and_prepare_runner_async(name, **kwargs)
        runner.scenario._keep_deprecated_runner(runner)
        return runner.scenario

    async def create_and_prepare_runner_async(
        self,
        name: str,
        *,
        scenario_params: dict[str, Any] | None = None,
        scenario_result_id: str | None = None,
        initial_metadata: Mapping[str, Any] | None = None,
        constructor_kwargs: dict[str, Any] | None = None,
        configuration_metadata: Callable[[Scenario], Mapping[str, Any]] | None = None,
        defer_dataset_preparation: bool = False,
        **initialize_kwargs: Any,
    ) -> ScenarioRunner:
        """
        Build, parameterize, and prepare a scenario's run in one call.

        This is the canonical entry point for producing a run-ready ``ScenarioRunner``:
        the registry — not the caller — owns the full lifecycle.

        1. **create** the scenario via ``create_instance`` (seeding
           ``scenario_result_id`` when resuming an existing run),
        2. **set parameters** — the scenario-specific declared parameters
           (``scenario_params``) and the common run-resolved parameters
           (``initialize_kwargs`` — ``objective_target``, ``scenario_techniques``,
           ``seed_groups``, ``max_concurrency``, ``scenario_error_policy``,
           ``memory_labels``, ``include_baseline``) are merged into a single
           ``Scenario.set_params_from_args`` call, so every value flows through the
           one coerce/validate/inject-defaults path,
        3. **prepare** — ``ScenarioRunner.prepare_async()`` builds the run's attacks and
           saves it. A new run's missing datasets are loaded first, with
           ``Scenario.load_datasets_async()``.

        Prefer this over manually chaining ``create_instance`` +
        ``set_params_from_args`` + ``ScenarioRunner.prepare_async``.
        Synchronous construction and configuration run off-loop; async
        initialization runs on the caller's event loop.

        Args:
            name (str): The registry name of the scenario (e.g. ``"foundry.red_team_agent"``).
            scenario_params (dict[str, Any] | None): Scenario-specific declared
                parameters to set before initialization. Defaults to an empty mapping.
            scenario_result_id (str | None): Existing scenario-result id to resume,
                or ``None`` to start a fresh run.
            initial_metadata (Mapping[str, Any] | None): Caller-owned metadata to
                persist atomically when a fresh scenario result is created.
            constructor_kwargs (dict[str, Any] | None): Explicit constructor inputs for this run.
            configuration_metadata: Validate resolved configuration and capture identities before initialization.
            defer_dataset_preparation: Persist a validated pending run without fetching its datasets.
                Its owner must call ``load_missing_datasets_async(scenario)``, then
                ``ScenarioRunner.prepare_async()``, before execution.
            **initialize_kwargs (Any): Common run-resolved parameters merged into the
                param bag (notably ``objective_target``).

        Returns:
            ScenarioRunner: The prepared run, or one whose run is still pending when preparation was deferred.
        """
        merged_args = {**(scenario_params or {}), **initialize_kwargs}
        scenario = await run_legacy_sync_async(
            self._create_and_configure, name, params=merged_args, constructor_kwargs=constructor_kwargs
        )
        from pyrit.scenario import ScenarioRunner

        runner = ScenarioRunner(
            scenario, scenario_result_id=scenario_result_id, registry_name=name, metadata=initial_metadata
        )
        if configuration_metadata is not None:
            runner.metadata.update(await run_legacy_sync_async(configuration_metadata, scenario))
        if defer_dataset_preparation:
            await runner.save_pending_async()
        else:
            if not scenario_result_id:
                # A run that can't start shouldn't wait for its datasets first.
                await run_legacy_sync_async(lambda: scenario.readiness_checker.require_targets_and_scorers())
                await self.load_missing_datasets_async(scenario)
            await runner.prepare_async()
        return runner

    @staticmethod
    async def load_missing_datasets_async(scenario: Scenario) -> None:
        """
        Load the datasets a new run needs that memory doesn't store, before the run is prepared.

        Args:
            scenario (Scenario): The configured scenario.

        Raises:
            DatasetFetchError: If a dataset can't be fetched, naming it and how to load it.
        """
        from pyrit.datasets import DatasetFetchError

        try:
            await scenario.load_datasets_async()
        except DatasetFetchError as error:
            raise DatasetFetchError(
                f"{error} The run needs this dataset. Load it from the Datasets page or with the load_datasets "
                "initializer, then start the run again.",
                dataset_name=error.dataset_name,
            ) from error

    def get_dataset_defaults(
        self, name: str, *, scenario_params: dict[str, Any] | None = None
    ) -> ScenarioDatasetSettings:
        """
        Get the dataset settings a scenario uses when a request leaves them out.

        Args:
            name (str): The registry name of the scenario.
            scenario_params (dict[str, Any] | None): Scenario parameters, since a default can depend on them.

        Returns:
            ScenarioDatasetSettings: The scenario's default settings.

        Raises:
            KeyError: If the scenario isn't registered.
            ValueError: If the parameters are invalid.
        """
        return self._create_and_configure(name, params=scenario_params or {}).get_default_dataset_settings()

    @staticmethod
    def supports_objective_scorer(scenario_class: type[Scenario]) -> bool:
        """
        Check whether the constructor explicitly accepts an objective scorer.

        Returns:
            bool: Whether a scorer override can be passed to the constructor.
        """
        import inspect

        return "objective_scorer" in inspect.signature(scenario_class.__init__).parameters
