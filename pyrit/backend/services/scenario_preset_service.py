# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Scenario preset service for CRUD and launch resolution.
"""

import asyncio
import logging
from functools import lru_cache
from typing import Literal

from pyrit.backend.models import (
    ScenarioPresetListResponse,
    ScenarioPresetResponse,
)
from pyrit.backend.services.prompt_generation_adapters import (
    create_prompt_generation_adapters,
    describe_request_error,
)
from pyrit.backend.services.scenario_service import find_seed_group_generators, get_scenario_service
from pyrit.models import (
    PresetIssue,
    PresetTechnique,
    ResolveScenarioPresetRequest,
    ScenarioPreset,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateRequest,
    SeedGroupGenerationRequest,
)
from pyrit.models.catalog import (
    RunScenarioRequest,
)
from pyrit.registry import (
    ScenarioPresetRegistry,
    ScenarioRegistry,
    bind_preset_objective_scorer,
    resolve_scenario_preset_run_request,
)
from pyrit.scenario import resolve_preset_techniques

logger = logging.getLogger(__name__)


class ScenarioPresetService:
    """
    Wire adapter over ``ScenarioPresetRegistry``.

    The registry owns preset storage, validation, and version-checked resolution, so this
    service adds only what the HTTP layer needs on top of it: it runs the registry's
    synchronous file and blob I/O on a worker thread so a directory listing cannot block
    the event loop, and it attaches what the library resolves each preset to: its advisory
    issues, the techniques a run executes, its bound objective scorer, and, on request,
    run-size estimates.
    """

    async def list_presets_async(self, *, include_estimates: bool = False) -> ScenarioPresetListResponse:
        """
        Read every stored preset, newest advisory issues included.

        Args:
            include_estimates (bool): Whether to size each preset's own configuration. Sizing
                constructs every scenario and is opt-in. Callers can estimate the returned
                configurations through the scenario estimate endpoint without re-reading storage.

        Returns:
            ScenarioPresetListResponse: The configured source and every readable preset.
        """
        registry = ScenarioPresetRegistry.get_registry_singleton()
        items = await asyncio.to_thread(self._read_responses, registry)
        if include_estimates:
            estimates = await asyncio.gather(*(self._estimate_run_size_async(preset=item.preset) for item in items))
            items = [
                item.model_copy(update={"run_size": estimate}) for item, estimate in zip(items, estimates, strict=True)
            ]
        return ScenarioPresetListResponse(source=registry.source, items=items)

    async def get_preset_async(self, *, name: str) -> ScenarioPresetResponse | None:
        """
        Read one stored preset.

        Args:
            name (str): The preset name.

        Returns:
            ScenarioPresetResponse | None: The preset, or None if nothing is stored under *name*.
        """
        entry = await asyncio.to_thread(ScenarioPresetRegistry.get_registry_singleton().get_preset, name=name)
        if entry is None:
            return None
        return await self._to_response_async(preset=entry.preset, version=entry.version, origin=entry.origin)

    async def save_preset_async(
        self,
        *,
        preset: ScenarioPreset,
        expected_version: str | None,
    ) -> ScenarioPresetResponse:
        """
        Persist one preset.

        Unresolvable references are reported on the response rather than rejected, so a
        preset authored against one deployment can be saved on another.

        Args:
            preset (ScenarioPreset): The preset to persist.
            expected_version (str | None): None to create a preset that must not already exist,
                or the version returned when the edited preset was read.

        Returns:
            ScenarioPresetResponse: The persisted preset, its new version, and its advisory issues.

        Raises:
            ScenarioPresetConflictError: If the stored version does not match *expected_version*.
        """
        stored = await asyncio.to_thread(
            ScenarioPresetRegistry.get_registry_singleton().save_preset,
            preset=preset,
            expected_version=expected_version,
        )
        return await self._to_response_async(preset=stored.preset, version=stored.version, origin="stored")

    async def delete_preset_async(self, *, name: str, expected_version: str | None = None) -> bool:
        """
        Delete one stored preset.

        Args:
            name (str): The preset name.
            expected_version (str | None): The version the caller read, or ``None`` to
                delete whatever is stored. Defaults to ``None``.

        Returns:
            bool: True if a preset was stored under *name*, False if nothing was.

        Raises:
            ScenarioPresetConflictError: If the stored version does not match *expected_version*.
            ScenarioPresetInUseError: If a scenario suite references the stored preset.
        """
        return await asyncio.to_thread(
            ScenarioPresetRegistry.get_registry_singleton().delete_preset,
            name=name,
            expected_version=expected_version,
        )

    async def resolve_run_request_async(
        self, *, name: str, launch: ResolveScenarioPresetRequest
    ) -> RunScenarioRequest | None:
        """
        Read one preset for launch and combine it with the launch-owned fields.

        The version check belongs to the read, so it is performed by the registry against
        a fresh read rather than by the caller against a response it already holds. A
        caller that re-implemented it would be comparing a version to itself.

        Args:
            name (str): The preset name.
            launch (ResolveScenarioPresetRequest): The target and execution fields for this launch.

        Returns:
            RunScenarioRequest | None: The resolved run request, or None if nothing usable
            is stored under *name*.

        Raises:
            ScenarioPresetConflictError: If the stored version no longer matches the version
                the caller supplied.
            ValueError: If the launch does not override a preset scorer that the scenario
                cannot use or this deployment does not register. The launch's initializers
                do not run here, so a scorer only they would register is rejected.
        """
        return await asyncio.to_thread(ScenarioPresetService._read_and_resolve, name=name, launch=launch)

    @staticmethod
    def _read_and_resolve(*, name: str, launch: ResolveScenarioPresetRequest) -> RunScenarioRequest | None:
        """
        Read one preset and resolve its run request in one worker-thread hop.

        Resolution reads the scenario and scorer registries, which take locks and can
        rebuild their catalogs, so it runs off the event loop together with the read.

        Args:
            name (str): The preset name.
            launch (ResolveScenarioPresetRequest): The target and execution fields for this launch.

        Returns:
            RunScenarioRequest | None: The resolved run request, or None if nothing usable
            is stored under *name*.
        """
        stored = ScenarioPresetRegistry.get_registry_singleton().resolve_preset(
            name=name,
            expected_version=launch.expected_version,
        )
        return None if stored is None else resolve_scenario_preset_run_request(preset=stored.preset, launch=launch)

    @staticmethod
    def _read_responses(registry: ScenarioPresetRegistry) -> list[ScenarioPresetResponse]:
        """
        Read and check every stored preset in one worker-thread hop.

        Listing and checking are both synchronous, so they share a hop rather than taking
        one per preset.

        Args:
            registry (ScenarioPresetRegistry): The registry to read through.

        Returns:
            list[ScenarioPresetResponse]: Every readable preset, sorted by name.
        """
        return [
            ScenarioPresetService._describe(
                registry=registry, preset=entry.preset, version=entry.version, origin=entry.origin
            )
            for entry in registry.list_presets()
        ]

    @staticmethod
    async def _to_response_async(
        *, preset: ScenarioPreset, version: str | None, origin: Literal["stored", "registered"]
    ) -> ScenarioPresetResponse:
        """
        Describe one preset on a worker thread.

        Args:
            preset (ScenarioPreset): The preset to describe.
            version (str | None): The version of the document it was read from, or None
                for a preset registered in code.
            origin (Literal["stored", "registered"]): Which layer contributed the preset.

        Returns:
            ScenarioPresetResponse: The wire representation of the preset.
        """
        return await asyncio.to_thread(
            ScenarioPresetService._describe,
            registry=ScenarioPresetRegistry.get_registry_singleton(),
            preset=preset,
            version=version,
            origin=origin,
        )

    @staticmethod
    def _describe(
        *,
        registry: ScenarioPresetRegistry,
        preset: ScenarioPreset,
        version: str | None,
        origin: Literal["stored", "registered"],
    ) -> ScenarioPresetResponse:
        """
        Attach advisory issues, the techniques a run executes, and the bound objective scorer to a preset.

        All three resolve the preset against the live registries, so callers run this off the event loop.

        Args:
            registry (ScenarioPresetRegistry): The registry that checks the preset.
            preset (ScenarioPreset): The preset to describe.
            version (str | None): The version of the document it was read from, or None
                for a preset registered in code.
            origin (Literal["stored", "registered"]): Which layer contributed the preset.

        Returns:
            ScenarioPresetResponse: The wire representation of the preset.
        """
        return ScenarioPresetResponse(
            preset=preset,
            origin=origin,
            version=version,
            issues=[*registry.check_preset(preset=preset), *_seed_group_generation_issues(preset=preset)],
            resolved_techniques=_resolve_techniques(preset=preset),
            objective_scorer=bind_preset_objective_scorer(preset=preset),
        )

    async def _estimate_run_size_async(self, *, preset: ScenarioPreset) -> ScenarioRunSizeEstimate | None:
        """
        Size one preset against its own techniques, datasets, and limits.

        A preset is allowed to name things this deployment has not registered, so a
        preset that cannot be sized reports no size rather than failing the listing
        that every other preset shares.

        Args:
            preset (ScenarioPreset): The preset to size.

        Returns:
            ScenarioRunSizeEstimate | None: The estimate, or None when it cannot be computed here.
        """
        request = ScenarioRunSizeEstimateRequest(
            techniques=preset.techniques,
            seed_groups=preset.seed_groups,
            include_baseline=preset.include_baseline,
            scenario_params=preset.scenario_params,
        )
        try:
            return await get_scenario_service().estimate_scenario_run_size_async(
                scenario_name=preset.scenario_name, request=request
            )
        except Exception:
            logger.debug("Could not size scenario preset '%s'", preset.name, exc_info=True)
            return None


def _seed_group_generation_issues(*, preset: ScenarioPreset) -> list[PresetIssue]:
    """
    Report a generator that can't write the seed groups a preset's scan runs.

    The registry checks everything else about a preset, but it doesn't know the generators, which are the
    backend's. A generator has to be one this deployment runs, one the scenario can use, and one that takes
    the saved request. Like every other check here, this one is advisory.

    Args:
        preset (ScenarioPreset): The preset to check.

    Returns:
        list[PresetIssue]: One issue, or none when the preset writes no seed groups or the generator can run.
    """
    generation = preset.seed_groups
    if not isinstance(generation, SeedGroupGenerationRequest):
        return []
    adapter = create_prompt_generation_adapters().get(generation.generator)
    if adapter is None:
        return [
            PresetIssue(
                field="seed_groups.generator",
                message=f"Generator '{generation.generator}' is not registered in this deployment.",
            )
        ]
    # An unregistered scenario is already reported, and says nothing about which generators it could use.
    metadata = ScenarioRegistry.get_registry_singleton().get_registered_class_metadata(preset.scenario_name)
    if metadata is not None and generation.generator not in find_seed_group_generators(metadata):
        return [
            PresetIssue(
                field="seed_groups.generator",
                message=(
                    f"Scenario '{preset.scenario_name}' can't run the seed groups that generator "
                    f"'{generation.generator}' writes."
                ),
            )
        ]
    try:
        adapter.normalize_request(generation.request)
    except ValueError as error:
        return [PresetIssue(field="seed_groups.request", message=describe_request_error(error))]
    return []


def _resolve_techniques(*, preset: ScenarioPreset) -> list[PresetTechnique] | None:
    """
    Resolve the techniques a run of *preset* executes against its registered scenario.

    Args:
        preset (ScenarioPreset): The preset to resolve.

    Returns:
        list[PresetTechnique] | None: The techniques with their converters, or None when the
        scenario or a technique does not resolve here, which the preset's issues report.
    """
    metadata = ScenarioRegistry.get_registry_singleton().get_registered_class_metadata(preset.scenario_name)
    if metadata is None:
        return None
    return resolve_preset_techniques(
        tokens=preset.techniques,
        technique_class=metadata.technique_class,
        scenario_name=metadata.registry_name,
    )


@lru_cache(maxsize=1)
def get_scenario_preset_service() -> ScenarioPresetService:
    """
    Get the global scenario preset service instance.

    Returns:
        ScenarioPresetService: The singleton scenario preset service instance.
    """
    return ScenarioPresetService()
