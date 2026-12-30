# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared scenario launch and estimate configuration resolution."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from pyrit.backend.services.prompt_generation_adapters import (
    create_prompt_generation_adapters,
    describe_request_error,
)
from pyrit.backend.services.seed_group_selection import build_listed_seed_groups, resolve_seed_group_list_async
from pyrit.memory import CentralMemory
from pyrit.models import SeedGroupGenerationRequest, SeedGroupQuery, SeedGroupSelectionError
from pyrit.models.scenario_readiness import ScenarioConfigurationIssue, ScenarioReadiness, ScenarioRoleBinding
from pyrit.registry import ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.registry.resolution import reject_non_external_params
from pyrit.scenario import (
    override_default_adversarial_target,
    resolve_technique_tokens,
)
from pyrit.scenario.core.scenario_target_defaults import (
    find_default_adversarial_target,
    validate_default_adversarial_target,
)
from pyrit.score import TrueFalseScorer

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.converter import Converter
    from pyrit.datasets import SeedGroupGenerator
    from pyrit.memory import MemoryInterface
    from pyrit.models import (
        AttackSeedGroup,
        ScenarioErrorPolicy,
        ScenarioRunSizeEstimateRequest,
        ScenarioSeedGroupsInput,
    )
    from pyrit.models.catalog import RunScenarioRequest
    from pyrit.models.component_spec import RegisteredComponentReference
    from pyrit.models.technique_edit import TechniqueOverride
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario import Scenario

    #: A list is resolved from memory first. A generator's target is only looked up with the rest of the scan's.
    _ResolvedSeedGroups = SeedGroupQuery | SeedGroupGenerationRequest | list[AttackSeedGroup]


#: Readiness reads whole dataset selections, so a server runs only this many checks at once.
_READINESS_CAPACITY = asyncio.Semaphore(4)


class ScenarioConfigurationResolver:
    """Resolve registry-backed scenario inputs for launch and estimation."""

    @classmethod
    def create_configured_scenario(
        cls,
        *,
        scenario_name: str,
        request: RunScenarioRequest | ScenarioRunSizeEstimateRequest,
        seed_groups: _ResolvedSeedGroups | None,
    ) -> Scenario:
        """
        Build configuration only, sharing the launch parameter and reference rules.

        Args:
            scenario_name: Registry name of the scenario.
            request: Launch or estimate inputs.
            seed_groups: The request's seed groups, resolved by ``resolve_seed_groups_async``.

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
            seed_groups=seed_groups,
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
    def resolve_role_bindings(
        cls,
        *,
        scenario_name: str,
        request: RunScenarioRequest | ScenarioRunSizeEstimateRequest,
        seed_groups: _ResolvedSeedGroups | None,
    ) -> list[ScenarioRoleBinding]:
        """
        Resolve the roles a configured run binds, for identity checks, without the readiness verdict.

        Reads no datasets. A named reference that doesn't resolve has no binding.

        Args:
            scenario_name: Registry name of the scenario.
            request: Launch or estimate inputs.
            seed_groups: The request's seed groups, resolved by ``resolve_seed_groups_async``.

        Returns:
            list[ScenarioRoleBinding]: The effective bindings.

        Raises:
            ValueError: If the scenario can't be configured.
        """
        issues, updates, target = cls.resolve_named_roles(scenario_name=scenario_name, request=request)
        configured = request.model_copy(update=updates)
        with override_default_adversarial_target(target):
            scenario = cls.create_configured_scenario(
                scenario_name=scenario_name, request=configured, seed_groups=seed_groups
            )
            bindings = scenario.readiness_checker.check_targets_and_scorers().bindings
        invalid_roles = {issue.role for issue in issues}
        return [binding for binding in bindings if binding.role not in invalid_roles]

    @classmethod
    async def resolve_readiness_async(
        cls,
        *,
        scenario_name: str,
        request: RunScenarioRequest | ScenarioRunSizeEstimateRequest,
        memory: MemoryInterface | None = None,
    ) -> ScenarioReadiness:
        """
        Check whether a configured run can start, with the seed groups the run would receive.

        Returns:
            ScenarioReadiness: Effective bindings and actionable issues.

        Raises:
            SeedGroupSelectionError: If a listed seed group is stale, missing, or repeated, or the
                scenario doesn't run a list.
        """
        async with _READINESS_CAPACITY:
            try:
                scenario_class = cls.resolve_scenario_class(scenario_name=scenario_name)
            except ValueError:
                # Configuring the scenario below reports the unknown scenario as a configuration issue.
                seed_groups = None
            else:
                seed_groups = await cls.resolve_seed_groups_async(
                    scenario_class=scenario_class, seed_groups=request.seed_groups, memory=memory, inspect_only=True
                )
            issues, updates, target = await asyncio.to_thread(
                cls.resolve_named_roles, scenario_name=scenario_name, request=request
            )
            configured = request.model_copy(update=updates)
            seed_groups = updates.get("seed_groups", seed_groups)
            with override_default_adversarial_target(target):
                try:
                    if request.scenario_params:
                        reject_non_external_params(
                            params=request.scenario_params,
                            declared=cls.resolve_scenario_class(scenario_name=scenario_name).supported_parameters(),
                            owner=scenario_name,
                        )
                    scenario = await asyncio.to_thread(
                        cls.create_configured_scenario,
                        scenario_name=scenario_name,
                        request=configured,
                        seed_groups=seed_groups,
                    )
                    readiness = await scenario.readiness_checker.check_async()
                except ValueError as exc:
                    readiness = ScenarioReadiness(
                        issues=[
                            ScenarioConfigurationIssue(
                                role="configuration",
                                component=scenario_name,
                                reason=str(exc),
                                remediation="Correct the selected scenario parameters, datasets, or techniques.",
                            )
                        ]
                    )
        invalid_roles = {issue.role for issue in issues}
        if "adversarial_target" in invalid_roles:
            invalid_roles.add("generation_target")  # Without a target of its own, the generator uses that one.
        readiness.bindings = [binding for binding in readiness.bindings if binding.role not in invalid_roles]
        readiness.issues = issues + [issue for issue in readiness.issues if issue.role not in invalid_roles]
        return readiness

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
        # A resumed run has its seed groups already, so nothing looks up the target that wrote them.
        generation = None
        if isinstance(request.seed_groups, SeedGroupGenerationRequest) and not getattr(
            request, "scenario_result_id", None
        ):
            generation = request.seed_groups
        writers = generation.targets if generation is not None else {}
        for field, role, name in (
            ("target_name", "objective_target", request.target_name),
            ("scoring_target_name", "scoring_target", request.scoring_target_name),
            ("adversarial_target_name", "adversarial_target", request.adversarial_target_name),
            *(("seed_groups", "generation_target", writer) for writer in dict.fromkeys(writers.values())),
        ):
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
                if generation is not None and role == "generation_target":
                    writers = {key: writer for key, writer in writers.items() if writer != name}
                    updates[field] = generation.model_copy(update={"targets": writers})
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
        seed_groups: _ResolvedSeedGroups | None = None,
        include_baseline: bool | None = None,
        max_concurrency: int | None = None,
        scenario_error_policy: ScenarioErrorPolicy | None = None,
        max_retries: int | None = None,
        memory_labels: dict[str, str] | None = None,
        scenario_params: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Resolve shared launch and estimate fields into scenario parameters.

        A query or a list passes through unchanged; the scenario validates it. A generator without a target uses the
        scan's adversarial one.

        Returns:
            dict[str, Any]: Values accepted by ``Scenario.set_params_from_args``.

        Raises:
            ValueError: If techniques are invalid, or the generator's target isn't registered.
        """
        resolved: dict[str, Any] = {}
        if scoring_target_name is not None:
            resolved["scoring_target"] = cls.resolve_target(target_name=scoring_target_name)
        if objective_target is not None:
            resolved["objective_target"] = objective_target
        if max_concurrency is not None:
            resolved["max_concurrency"] = max_concurrency
        if scenario_error_policy is not None:
            resolved["scenario_error_policy"] = scenario_error_policy
        if max_retries is not None:
            resolved["max_retries"] = max_retries
        if include_baseline is not None:
            resolved["include_baseline"] = include_baseline
        if memory_labels:
            resolved["memory_labels"] = memory_labels

        if seed_groups is not None:
            is_request = isinstance(seed_groups, SeedGroupGenerationRequest)
            resolved["seed_groups"] = cls._create_generator(seed_groups) if is_request else seed_groups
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
                technique_class=introspection_instance.technique_class,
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
            selected = introspection_instance.technique_class.resolve(
                resolved.get("scenario_techniques"), default=introspection_instance.technique_class.default()
            )
            if len(selected) != 1 or selected[0].value != technique_override.source_name:
                raise ValueError("A technique edit requires exactly its one selected concrete source technique")
            resolved["local_technique_factory"] = TechniqueEditService.resolve(technique_override)
        return resolved

    @staticmethod
    def _check_scenario_can_use(*, scenario_class: type[Scenario], generator: str) -> None:
        """
        Refuse a generator whose seed groups no run of the scenario can use, before a run is saved.

        Raises:
            SeedGroupSelectionError: If the scenario takes no generator, or not this one.
        """
        reason = scenario_class.get_generator_unsupported_reason()
        adapter = create_prompt_generation_adapters().get(generator)
        if reason is None and adapter is not None:
            reason = adapter.find_unsupported_reason(scenario_class.REQUIREMENTS.seed_group)
            # Why a scenario runs no list says it more plainly, when it has such a reason.
            reason = reason and (scenario_class.get_exact_selection_unsupported_reason() or reason)
        if reason is not None:
            raise SeedGroupSelectionError(code="unsupported", detail=reason)

    @classmethod
    def _create_generator(cls, generation: SeedGroupGenerationRequest) -> SeedGroupGenerator:
        adapter = create_prompt_generation_adapters().get(generation.generator)
        if adapter is None:
            raise ValueError(f"Unknown generator '{generation.generator}'.")
        roles = adapter.descriptor.target_roles
        if unknown := sorted(generation.targets.keys() - {role.role for role in roles}):
            raise ValueError(f"The {adapter.descriptor.name} generator has no target roles {unknown}.")
        targets = {role: cls.resolve_target(target_name=name) for role, name in generation.targets.items()}
        # Readiness reports a missing one, unless whoever launches the scan selects one.
        default = find_default_adversarial_target()
        if default is not None:
            targets = {**{role.role: default for role in roles if role.required}, **targets}
        try:
            return adapter.create_seed_group_generator(request=generation.request, targets=targets)
        except ValueError as error:
            raise ValueError(describe_request_error(error)) from error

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

        Resolution itself lives with the technique catalog in ``pyrit.scenario``, so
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
    async def resolve_seed_groups_async(
        cls,
        *,
        scenario_class: type[Scenario],
        seed_groups: ScenarioSeedGroupsInput | None,
        memory: MemoryInterface | None = None,
        scenario_result_id: str | None = None,
        inspect_only: bool = False,
    ) -> _ResolvedSeedGroups | None:
        """
        Resolve a request's ``seed_groups``: a query or a generator as given, or a list's seed groups.

        Launch, estimates, readiness, and rerun validation all resolve a list here, so they agree on what
        it means.

        Args:
            scenario_class: The scenario that runs them.
            seed_groups: The request's query, generator, or list.
            memory: Memory to read. Defaults to the central memory instance.
            scenario_result_id: The run to resume or rerun. Its planned seed groups replace a list, so an edited or
                deleted row doesn't stop it. Its generator comes back without targets, because it doesn't write again.
            inspect_only: Build simulated conversations from stored inspection data, so no
                prompt template is loaded. Estimates and readiness set it.

        Returns:
            SeedGroupQuery | SeedGroupGenerationRequest | list[AttackSeedGroup] | None: The query, the generator,
                the list's or the run's seed groups, or None for the scenario's default.

        Raises:
            SeedGroupSelectionError: If the scenario doesn't run a list or a generator, or a listed seed group is stale,
                missing, repeated, or can't be built.
        """
        if seed_groups is None or isinstance(seed_groups, SeedGroupQuery):
            return seed_groups
        if isinstance(seed_groups, SeedGroupGenerationRequest):
            cls._check_scenario_can_use(scenario_class=scenario_class, generator=seed_groups.generator)
            # A saved run has what its generator wrote, so the target that wrote it needn't exist any more.
            return seed_groups if scenario_result_id is None else seed_groups.model_copy(update={"targets": {}})
        unsupported_reason = scenario_class.get_exact_selection_unsupported_reason()
        if unsupported_reason is not None:
            raise SeedGroupSelectionError(code="unsupported", detail=unsupported_reason)
        if scenario_result_id is not None:
            memory = memory or CentralMemory.get_memory_instance()
            stored = await memory.get_planned_seed_groups_async(scenario_result_id=scenario_result_id)
            return [seed_group for groups in stored.values() for seed_group in groups]
        entries = await resolve_seed_group_list_async(entries=seed_groups, memory=memory)
        return await asyncio.to_thread(build_listed_seed_groups, entries, inspect_only=inspect_only)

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
        seed_groups: ScenarioSeedGroupsInput | None = None,
        include_baseline: bool | None = None,
        max_concurrency: int | None = None,
        scenario_error_policy: ScenarioErrorPolicy | None = None,
        max_retries: int | None = None,
        memory_labels: dict[str, str] | None = None,
        memory: MemoryInterface | None = None,
        scenario_params: Mapping[str, Any] | None = None,
        inspect_only: bool = False,
        scenario_result_id: str | None = None,
    ) -> dict[str, Any]:
        """
        Resolve launch and estimate fields, including a list of seed groups.

        ``memory``, ``inspect_only``, and ``scenario_result_id`` apply to a list, as
        ``resolve_seed_groups_async`` describes.

        Returns:
            dict[str, Any]: Values accepted by ``Scenario.set_params_from_args``.

        Raises:
            SeedGroupSelectionError: If a listed seed group can't be used.
            ValueError: If techniques are invalid.
        """
        resolved_seed_groups = await cls.resolve_seed_groups_async(
            scenario_class=scenario_class,
            seed_groups=seed_groups,
            memory=memory,
            scenario_result_id=scenario_result_id,
            inspect_only=inspect_only,
        )
        return await asyncio.to_thread(
            cls.resolve_configuration,
            scenario_name=scenario_name,
            scenario_class=scenario_class,
            objective_target=objective_target,
            scoring_target_name=scoring_target_name,
            techniques=techniques,
            technique_override=technique_override,
            seed_groups=resolved_seed_groups,
            include_baseline=include_baseline,
            max_concurrency=max_concurrency,
            scenario_error_policy=scenario_error_policy,
            max_retries=max_retries,
            memory_labels=memory_labels,
            scenario_params=scenario_params,
        )
