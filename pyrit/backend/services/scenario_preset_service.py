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
from pyrit.backend.services.scenario_service import get_scenario_service
from pyrit.models import (
    ResolveScenarioPresetRequest,
    ScenarioPreset,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateRequest,
)
from pyrit.models.catalog import (
    RunScenarioRequest,
)
from pyrit.registry import ScenarioPresetRegistry, ScenarioSuiteRegistry, resolve_scenario_preset_run_request

logger = logging.getLogger(__name__)


class ScenarioPresetInUseError(Exception):
    """A stored preset cannot be deleted while a scenario suite still references it."""

    def __init__(self, *, name: str, suite_names: list[str]) -> None:
        """
        Initialize the error with the suites that reference the preset.

        Args:
            name (str): The preset that was not deleted.
            suite_names (list[str]): The suites whose entries reference it, sorted by name.
        """
        self.name = name
        self.suite_names = suite_names
        super().__init__(
            f"Scenario preset '{name}' is used by scenario suite(s) {', '.join(suite_names)}; "
            f"remove it from them before deleting it"
        )


class ScenarioPresetService:
    """
    Wire adapter over ``ScenarioPresetRegistry``.

    The registry owns preset storage, validation, and version-checked resolution, so this
    service adds only what the HTTP layer needs on top of it: it runs the registry's
    synchronous file and blob I/O on a worker thread so a directory listing cannot block
    the event loop, and it attaches run-size estimates, which are the one part of a preset
    response that has to be computed by the backend rather than read from storage.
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
        Delete one stored preset that no scenario suite references.

        A suite entry that names a deleted preset leaves the suite unable to launch, so the
        delete is refused while a suite references it, unless code registers a preset of
        the same name that the entry falls back to. Suites and presets are separate
        documents, so a suite saved between this check and the delete is not caught.

        Args:
            name (str): The preset name.
            expected_version (str | None): The version the caller read, or ``None`` to
                delete whatever is stored. Defaults to ``None``.

        Returns:
            bool: True if a preset was stored under *name*, False if nothing was.

        Raises:
            ScenarioPresetConflictError: If the stored version does not match *expected_version*.
            ScenarioPresetInUseError: If a suite references the stored preset.
        """
        return await asyncio.to_thread(self._delete_unreferenced, name=name, expected_version=expected_version)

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
        """
        stored = await asyncio.to_thread(
            ScenarioPresetRegistry.get_registry_singleton().resolve_preset,
            name=name,
            expected_version=launch.expected_version,
        )
        return None if stored is None else resolve_scenario_preset_run_request(preset=stored.preset, launch=launch)

    @staticmethod
    def _delete_unreferenced(*, name: str, expected_version: str | None) -> bool:
        """
        Refuse to delete a stored preset a suite references, then delete it.

        Args:
            name (str): The preset name.
            expected_version (str | None): The version the caller read, or ``None``.

        Returns:
            bool: True if a preset was stored under *name*, False if nothing was.

        Raises:
            ScenarioPresetInUseError: If a suite references the stored preset.
        """
        registry = ScenarioPresetRegistry.get_registry_singleton()
        suite_names = [
            entry.suite.name
            for entry in ScenarioSuiteRegistry.get_registry_singleton().list_suites()
            if any(item.preset_name == name for item in entry.suite.entries)
        ]
        if suite_names and registry.get_preset_version(name=name) is not None and registry.instances.get(name) is None:
            raise ScenarioPresetInUseError(name=name, suite_names=suite_names)
        return registry.delete_preset(name=name, expected_version=expected_version)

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
            ScenarioPresetResponse(
                preset=entry.preset,
                origin=entry.origin,
                version=entry.version,
                issues=registry.check_preset(preset=entry.preset),
            )
            for entry in registry.list_presets()
        ]

    @staticmethod
    async def _to_response_async(
        *, preset: ScenarioPreset, version: str | None, origin: Literal["stored", "registered"]
    ) -> ScenarioPresetResponse:
        """
        Attach advisory issues to a preset.

        Args:
            preset (ScenarioPreset): The preset to describe.
            version (str | None): The version of the document it was read from, or None
                for a preset registered in code.
            origin (Literal["stored", "registered"]): Which layer contributed the preset.

        Returns:
            ScenarioPresetResponse: The wire representation of the preset.
        """
        issues = await asyncio.to_thread(ScenarioPresetRegistry.get_registry_singleton().check_preset, preset=preset)
        return ScenarioPresetResponse(preset=preset, origin=origin, version=version, issues=issues)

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
            datasets=preset.datasets,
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


@lru_cache(maxsize=1)
def get_scenario_preset_service() -> ScenarioPresetService:
    """
    Get the global scenario preset service instance.

    Returns:
        ScenarioPresetService: The singleton scenario preset service instance.
    """
    return ScenarioPresetService()
