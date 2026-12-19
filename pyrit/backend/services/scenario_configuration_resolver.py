# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared scenario launch and estimate configuration resolution."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from pyrit.backend.services.dataset_example_selection import (
    resolve_dataset_example_selection_async,
    scenario_accepts_dataset_config,
    selected_examples_dataset_configuration,
    selection_conflicts_with_datasets,
)
from pyrit.models import DatasetExampleSelectionError
from pyrit.models.scenario_readiness import ScenarioConfigurationIssue, ScenarioReadiness
from pyrit.registry import ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.registry.resolution import reject_non_external_params
from pyrit.scenario.core import override_default_adversarial_target, resolve_technique_tokens
from pyrit.scenario.core.scenario import ObjectiveScorerRequirementError
from pyrit.scenario.core.scenario_target_defaults import validate_default_adversarial_target
from pyrit.score import TrueFalseScorer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.converter import Converter
    from pyrit.memory import MemoryInterface
    from pyrit.models import DatasetExampleSelection, ScenarioDatasetRequest, ScenarioRunSizeEstimateRequest
    from pyrit.models.catalog import RunScenarioRequest
    from pyrit.models.component_spec import RegisteredComponentReference
    from pyrit.models.technique_edit import TechniqueOverride
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario import DatasetAttackConfiguration, Scenario


class ScenarioConfigurationResolver:
    """Resolve registry-backed scenario inputs for launch and estimation."""

    @classmethod
    def create_configured_scenario(
        cls,
        *,
        scenario_name: str,
        request: RunScenarioRequest | ScenarioRunSizeEstimateRequest,
        dataset_config: DatasetAttackConfiguration | None = None,
    ) -> Scenario:
        """
        Build configuration only, sharing the launch parameter and reference rules.

        Args:
            scenario_name: Registry name of the scenario.
            request: Launch or estimate inputs.
            dataset_config: Population an exact example selection resolved to, built by
                ``resolve_exact_dataset_configuration_async`` from stored inspection data.
                Readiness must read the same population the run receives: its size,
                per-dataset scorer requirements, and pool scorer binding all come from the
                dataset configuration.

        Returns:
            Scenario: Configured, uninitialized scenario.
        """
        scenario_class = cls.resolve_scenario_class(scenario_name=scenario_name)
        params = cls.resolve_configuration(
            scenario_name=scenario_name,
            scenario_class=scenario_class,
            objective_target=cls.resolve_target(target_name=request.target_name) if request.target_name else None,
            scoring_target_name=request.scoring_target_name,
            techniques=request.techniques,
            technique_override=request.technique_override,
            datasets=request.dataset_request if dataset_config is None else None,
            dataset_config=dataset_config,
            include_baseline=request.include_baseline,
            scenario_params=request.scenario_params,
        )
        return ScenarioRegistry.get_registry_singleton()._create_and_configure(
            scenario_name,
            params={**(request.scenario_params or {}), **params},
            constructor_kwargs=cls.resolve_constructor_kwargs(
                scenario_class=scenario_class,
                objective_scorer=request.objective_scorer,
            ),
        )

    @classmethod
    def _reject_non_external_scenario_params(
        cls, *, scenario_name: str, request: RunScenarioRequest | ScenarioRunSizeEstimateRequest
    ) -> None:
        if not request.scenario_params:
            return
        try:
            scenario_class = cls.resolve_scenario_class(scenario_name=scenario_name)
        except ValueError:
            # Unknown scenarios are reported below as a readiness configuration issue.
            return
        reject_non_external_params(
            params=request.scenario_params,
            declared=scenario_class.supported_parameters(),
            owner=scenario_name,
        )

    @classmethod
    def resolve_readiness(
        cls,
        *,
        scenario_name: str,
        request: RunScenarioRequest | ScenarioRunSizeEstimateRequest,
        dataset_config: DatasetAttackConfiguration | None = None,
    ) -> ScenarioReadiness:
        """
        Preview exactly the roles a configured run requires, without executing work.

        A request with an exact example selection must supply ``dataset_config`` from
        ``resolve_exact_dataset_configuration_async``; use ``resolve_readiness_async``
        to resolve both in one call.

        Returns:
            ScenarioReadiness: Effective bindings and actionable issues.
        """
        cls._reject_non_external_scenario_params(scenario_name=scenario_name, request=request)
        issues, updates, target = cls.resolve_named_roles(scenario_name=scenario_name, request=request)
        configured = request.model_copy(update=updates)
        with override_default_adversarial_target(target):
            try:
                scenario = cls.create_configured_scenario(
                    scenario_name=scenario_name, request=configured, dataset_config=dataset_config
                )
                readiness = scenario.get_readiness()
            except ValueError as exc:
                selected = configured.objective_scorer
                if isinstance(exc, ObjectiveScorerRequirementError) and selected is not None:
                    # The selected scorer, not the scenario configuration, is what the operator must change.
                    issue = ScenarioConfigurationIssue(
                        role="objective_scorer",
                        component=selected.registry_name,
                        reason=str(exc),
                        remediation="Select a scorer that serves the required evaluations, or use the scenario "
                        "default scorer.",
                    )
                else:
                    issue = ScenarioConfigurationIssue(
                        role="configuration",
                        component=scenario_name,
                        reason=str(exc),
                        remediation="Correct the selected scenario parameters, datasets, or techniques.",
                    )
                readiness = ScenarioReadiness(issues=[issue])
        invalid_roles = {issue.role for issue in issues}
        readiness.bindings = [binding for binding in readiness.bindings if binding.role not in invalid_roles]
        readiness.issues = issues + [issue for issue in readiness.issues if issue.role not in invalid_roles]
        return readiness

    @classmethod
    async def resolve_readiness_async(
        cls,
        *,
        scenario_name: str,
        request: RunScenarioRequest | ScenarioRunSizeEstimateRequest,
        memory: MemoryInterface | None = None,
    ) -> ScenarioReadiness:
        """
        Preview roles with the dataset population the run would use.

        An exact example selection replaces the population, so it is resolved first and
        readiness runs on the same dataset configuration a launch receives. Without a
        selection this matches ``resolve_readiness``.

        Returns:
            ScenarioReadiness: Effective bindings and actionable issues.

        Raises:
            DatasetExampleSelectionError: If the exact selection is stale, missing,
                conflicting, or unsupported.
        """
        cls._reject_non_external_scenario_params(scenario_name=scenario_name, request=request)
        dataset_config = None
        if request.example_selection is not None:
            try:
                scenario_class = cls.resolve_scenario_class(scenario_name=scenario_name)
            except ValueError:
                # The sync path reports the unknown scenario as a configuration issue.
                scenario_class = None
            if scenario_class is not None:
                dataset_config = await cls.resolve_exact_dataset_configuration_async(
                    scenario_class=scenario_class,
                    datasets=request.dataset_request,
                    example_selection=request.example_selection,
                    memory=memory,
                    inspect_only=True,
                )
        return await asyncio.to_thread(
            cls.resolve_readiness, scenario_name=scenario_name, request=request, dataset_config=dataset_config
        )

    @classmethod
    def resolve_named_roles(
        cls, *, scenario_name: str, request: RunScenarioRequest | ScenarioRunSizeEstimateRequest
    ) -> tuple[list[ScenarioConfigurationIssue], dict[str, Any], PromptTarget | None]:
        """
        Validate all explicit references before resolving any scenario defaults.

        Returns:
            tuple: Issues, invalid request-field replacements, and explicit generation target.
        """
        issues: list[ScenarioConfigurationIssue] = []
        updates: dict[str, Any] = {}
        target = None
        for field, role in (
            ("target_name", "objective_target"),
            ("scoring_target_name", "scoring_target"),
            ("adversarial_target_name", "adversarial_target"),
        ):
            name = getattr(request, field)
            if name is None:
                continue
            try:
                resolved = cls.resolve_target(target_name=name)
                if role == "adversarial_target":
                    validate_default_adversarial_target(resolved)
                    target = resolved
            except ValueError as exc:
                issues.append(
                    ScenarioConfigurationIssue(
                        role=role,
                        component=name,
                        reason=str(exc),
                        remediation="Select an available compatible target.",
                    )
                )
                updates[field] = None
        if request.objective_scorer is not None:
            remediation = "Select the current registered scorer and review its identity."
            try:
                scenario_class = cls.resolve_scenario_class(scenario_name=scenario_name)
                if not ScenarioRegistry.supports_objective_scorer(scenario_class):
                    remediation = "Clear the objective scorer; this scenario always uses its built-in scorer."
                cls.resolve_constructor_kwargs(
                    scenario_class=scenario_class,
                    objective_scorer=request.objective_scorer,
                )
            except ValueError as exc:
                issues.append(
                    ScenarioConfigurationIssue(
                        role="objective_scorer",
                        component=request.objective_scorer.registry_name,
                        reason=str(exc),
                        remediation=remediation,
                    )
                )
                updates["objective_scorer"] = None
        return issues, updates, target

    @staticmethod
    def resolve_constructor_kwargs(
        *, scenario_class: type[Scenario], objective_scorer: RegisteredComponentReference | None
    ) -> dict[str, Any]:
        """
        Resolve a source-pinned scorer for a scenario constructor.

        Returns:
            dict[str, Any]: Constructor arguments, or an empty mapping for scenario defaults.
        """
        if objective_scorer is None:
            return {}
        if not ScenarioRegistry.supports_objective_scorer(scenario_class):
            raise ValueError("This scenario does not support a custom objective scorer")
        scorer = ScorerRegistry.get_registry_singleton().resolve_source(
            name=objective_scorer.registry_name, identifier_hash=objective_scorer.identifier_hash
        )
        if not isinstance(scorer, TrueFalseScorer):
            raise ValueError("The objective scorer must be a true/false scorer")
        return {"objective_scorer": scorer}

    @classmethod
    def resolve_adversarial_target(cls, *, target_name: str | None) -> PromptTarget | None:
        """
        Resolve and validate an optional request-scoped adversarial default.

        Returns:
            PromptTarget | None: The selected registered instance, or no override.

        Raises:
            ValueError: If the explicit selection is missing or lacks required capabilities.
        """
        if target_name is None:
            return None
        target = cls.resolve_target(target_name=target_name)
        validate_default_adversarial_target(target)
        return target

    @staticmethod
    def resolve_scenario_class(*, scenario_name: str) -> type[Scenario]:
        """
        Resolve a registered scenario class.

        Returns:
            type[Scenario]: The registered scenario class.

        Raises:
            ValueError: If the scenario name is not registered.
        """
        try:
            return ScenarioRegistry.get_registry_singleton().get_class(scenario_name)
        except KeyError as exc:
            raise ValueError(str(exc)) from None

    @staticmethod
    def resolve_target(*, target_name: str) -> PromptTarget:
        """
        Resolve a registered target instance.

        Returns:
            PromptTarget: The registered target.

        Raises:
            ValueError: If the target name is not registered.
        """
        instances = TargetRegistry.get_registry_singleton().instances
        objective_target = instances.get(target_name)
        if objective_target is not None:
            return objective_target

        available_names = instances.get_names()
        if not available_names:
            raise ValueError(
                f"Target '{target_name}' not found. The target registry is empty. "
                "Make sure to include an initializer that registers targets "
                "(e.g., initializers: ['target'])."
            )
        raise ValueError(
            f"Target '{target_name}' not found in registry. Available targets: {', '.join(available_names)}"
        )

    @classmethod
    def resolve_configuration(
        cls,
        *,
        scenario_name: str,
        scenario_class: type[Scenario],
        objective_target: Any | None = None,
        scoring_target_name: str | None = None,
        techniques: list[str] | None = None,
        technique_override: TechniqueOverride | None = None,
        datasets: ScenarioDatasetRequest | None = None,
        dataset_config: DatasetAttackConfiguration | None = None,
        include_baseline: bool | None = None,
        max_concurrency: int | None = None,
        max_retries: int | None = None,
        memory_labels: dict[str, str] | None = None,
        scenario_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Resolve shared launch and estimate fields into scenario parameters.

        Dataset edits pass through unchanged; the scenario applies and validates them.
        An exact selection is supplied as ``dataset_config`` by ``resolve_configuration_async``.

        Returns:
            dict[str, Any]: Values accepted by ``Scenario.set_params_from_args``.

        Raises:
            ValueError: If techniques or dataset overrides are invalid.
        """
        resolved: dict[str, Any] = {}
        if scoring_target_name is not None:
            resolved["scoring_target"] = cls.resolve_target(target_name=scoring_target_name)
        if objective_target is not None:
            resolved["objective_target"] = objective_target
        if max_concurrency is not None:
            resolved["max_concurrency"] = max_concurrency
        if max_retries is not None:
            resolved["max_retries"] = max_retries
        if include_baseline is not None:
            resolved["include_baseline"] = include_baseline
        if memory_labels:
            resolved["memory_labels"] = memory_labels

        if dataset_config is not None:
            resolved["dataset_config"] = dataset_config
        elif datasets is not None:
            resolved["dataset_overrides"] = datasets
        if not techniques and technique_override is None:
            return resolved

        try:
            introspection_instance = scenario_class()  # type: ignore[ty:missing-argument]
        except Exception as exc:
            raise ValueError(
                f"Cannot resolve runtime configuration for scenario '{scenario_name}': "
                f"scenario class is not instantiable without arguments ({exc})."
            ) from exc

        if techniques:
            technique_enums, technique_converters = cls.resolve_techniques_and_converters(
                tokens=techniques,
                technique_class=introspection_instance._technique_class,
                scenario_name=scenario_name,
            )
            resolved["scenario_techniques"] = technique_enums
            if technique_converters:
                resolved["technique_converters"] = technique_converters

        if technique_override is not None:
            from pyrit.backend.services.technique_edit_service import TechniqueEditService

            if scenario_class.MAX_CONCRETE_TECHNIQUES != 1 or "local_technique_factory" not in {
                parameter.name for parameter in scenario_class.supported_parameters()
            }:
                raise ValueError("This scenario does not support run-local technique editing")
            selected = introspection_instance._technique_class.resolve(
                resolved.get("scenario_techniques"), default=introspection_instance._technique_class.default()
            )
            if len(selected) != 1 or selected[0].value != technique_override.source_name:
                raise ValueError("A technique edit requires exactly its one selected concrete source technique")
            resolved["local_technique_factory"] = TechniqueEditService.resolve(technique_override)
        return resolved

    @classmethod
    def resolve_techniques_and_converters(
        cls,
        *,
        tokens: list[str],
        technique_class: type[Any],
        scenario_name: str,
    ) -> tuple[list[Any], dict[str, list[Converter]]]:
        """
        Resolve technique tokens and their additive converter modifiers.

        Resolution itself lives with the technique catalog in ``pyrit.scenario.core``, so
        the launch path and the preset check cannot disagree about what a token means.
        This adapter supplies the launch path's contract: stop at the first bad token
        rather than reporting every problem.

        Returns:
            tuple[list[Any], dict[str, list[Converter]]]: Selected enum members and
                converters keyed by concrete technique name.

        Raises:
            ValueError: If a technique or converter modifier is invalid.
        """
        resolution = resolve_technique_tokens(
            tokens=tokens,
            technique_class=technique_class,
            scenario_name=scenario_name,
        )
        if resolution.issues:
            raise ValueError(resolution.issues[0].message)
        return resolution.techniques, resolution.technique_converters

    @classmethod
    async def resolve_exact_dataset_configuration_async(
        cls,
        *,
        scenario_class: type[Scenario],
        datasets: ScenarioDatasetRequest | None = None,
        example_selection: DatasetExampleSelection | None = None,
        memory: MemoryInterface | None = None,
        reject_exact_selection: bool = False,
        resume: bool = False,
        inspect_only: bool = False,
    ) -> DatasetAttackConfiguration | None:
        """
        Resolve an exact example selection into the dataset configuration a run receives.

        Launch, estimates, the readiness preview, and rerun-reference validation all
        resolve the selection through here, so they agree on what a selection means and
        on which population dataset-dependent checks read. The configuration passes the
        selected examples as inline seed groups, and all of them run: a technique that
        can't run one skips or adapts it under the scenario's incompatible-technique policy.

        A resumed run passes ``resume``. It runs the seed groups stored with it, so the
        selection is not resolved again and an edited or deleted row doesn't stop it. Its
        configuration holds no seed groups; an inline configuration has the identity the
        run was planned with.

        Args:
            scenario_class: The scenario the selection runs in.
            datasets: Named-dataset fields of the same request, which a selection replaces.
            example_selection: The selected examples and the fingerprints they were shown.
            memory: Memory to read. Defaults to the central memory instance.
            reject_exact_selection: Reject any selection, for the explicit dataset load route.
            resume: Pass the configuration of a resumed run.
            inspect_only: Build simulated conversations from stored inspection data, so no
                prompt template is loaded. Estimates and readiness previews set it.

        Returns:
            DatasetAttackConfiguration | None: The selected seed groups, or None without a selection.

        Raises:
            DatasetExampleSelectionError: If the selection is rejected here, combined
                with dataset sources, unsupported by the scenario, stale, missing, or
                can't be built into seed groups.
        """
        if example_selection is None:
            return None
        if reject_exact_selection:
            raise DatasetExampleSelectionError(
                code="conflicting_mode",
                detail="Exact example selection has nothing to fetch.",
            )
        if selection_conflicts_with_datasets(datasets):
            raise DatasetExampleSelectionError(
                code="conflicting_mode",
                detail=("Exact example selection cannot be combined with dataset sources, filters, limits, or fetch."),
            )
        if not scenario_class.SUPPORTS_EXACT_EXAMPLE_SELECTION:
            raise DatasetExampleSelectionError(
                code="unsupported",
                detail="This scenario does not support an exact example selection.",
            )
        if not scenario_accepts_dataset_config(scenario_class):
            raise DatasetExampleSelectionError(
                code="unsupported",
                detail="This scenario does not accept a dataset configuration.",
            )
        if resume:
            return selected_examples_dataset_configuration(())
        resolved_examples = await resolve_dataset_example_selection_async(selection=example_selection, memory=memory)
        return await asyncio.to_thread(
            selected_examples_dataset_configuration, resolved_examples, inspect_only=inspect_only
        )

    @classmethod
    async def resolve_configuration_async(
        cls,
        *,
        scenario_name: str,
        scenario_class: type[Scenario],
        objective_target: Any | None = None,
        scoring_target_name: str | None = None,
        techniques: list[str] | None = None,
        technique_override: TechniqueOverride | None = None,
        datasets: ScenarioDatasetRequest | None = None,
        example_selection: DatasetExampleSelection | None = None,
        include_baseline: bool | None = None,
        max_concurrency: int | None = None,
        max_retries: int | None = None,
        memory_labels: dict[str, str] | None = None,
        memory: MemoryInterface | None = None,
        reject_exact_selection: bool = False,
        scenario_params: Mapping[str, Any] | None = None,
        inspect_exact_selection: bool = False,
        resume: bool = False,
    ) -> dict[str, Any]:
        """
        Resolve launch and estimate fields, including an exact example selection.

        Named-dataset requests keep today's override behavior. An exact selection replaces
        the population and is rejected by the explicit dataset load route. Estimates pass
        ``inspect_exact_selection`` so its seed groups are built from stored inspection data
        and no prompt template is loaded; launch leaves it off and builds the executable seeds.

        Estimates and launch resolve the selection against memory and reject an
        example whose fingerprint changed. A resumed run passes ``resume``: the scenario
        rebuilds its population from the seed groups stored with the run, so the selection
        is not resolved again and an edited or deleted row doesn't stop the run.

        Returns:
            dict[str, Any]: Values accepted by ``Scenario.set_params_from_args``.

        Raises:
            DatasetExampleSelectionError: If the exact selection is stale, missing, or unsupported.
            ValueError: If techniques or dataset overrides are invalid.
        """
        dataset_config = await cls.resolve_exact_dataset_configuration_async(
            scenario_class=scenario_class,
            datasets=datasets,
            example_selection=example_selection,
            memory=memory,
            reject_exact_selection=reject_exact_selection,
            resume=resume,
            inspect_only=inspect_exact_selection,
        )
        datasets_for_named_mode = datasets if dataset_config is None else None
        return await asyncio.to_thread(
            cls.resolve_configuration,
            scenario_name=scenario_name,
            scenario_class=scenario_class,
            objective_target=objective_target,
            scoring_target_name=scoring_target_name,
            techniques=techniques,
            technique_override=technique_override,
            datasets=datasets_for_named_mode,
            dataset_config=dataset_config,
            include_baseline=include_baseline,
            max_concurrency=max_concurrency,
            max_retries=max_retries,
            memory_labels=memory_labels,
            scenario_params=scenario_params,
        )
