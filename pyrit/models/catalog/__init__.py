# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Catalog sub-package - registry/wire-format types for scenarios, initializers,
and targets that the PyRIT REST API exposes to external clients.

These models describe canonical PyRIT entities (a registered scenario, a
registered initializer, a runtime target instance, a scenario run summary)
and are imported by both the backend (as response/request payloads) and the
CLI (and any future external REST client). REST framing types (pagination
envelopes, RFC 7807 problem details, GUI-only request bodies) stay in
``pyrit.backend.models``
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.models.catalog.initializer import RegisteredInitializer
    from pyrit.models.catalog.registry_recipe import (
        ComponentRecipe,
        IgnoredRecipeFile,
        RegistryEntryOrigin,
        RegistryRecipeKind,
        RegistryRestoreReport,
        RestoreFailure,
        RestoreFailureReason,
        SavedEntryOwner,
        SavedEntryRef,
        StoredRecipe,
        TechniqueRecipe,
    )
    from pyrit.models.catalog.scenario import (
        AttackErrorSummary,
        AttackRetrySummary,
        RegisteredScenario,
        RunScenarioRequest,
        ScenarioDatasetSizeCap,
        ScenarioDatasetSummary,
        ScenarioDefaultRunSizeEstimate,
        ScenarioExactSelection,
        ScenarioLaunchConfiguration,
        ScenarioModuleSummary,
        ScenarioProducerCategoryCounts,
        ScenarioProducerCounts,
        ScenarioRunListItem,
        ScenarioRunSizeComponent,
        ScenarioRunSizeEstimate,
        ScenarioRunSizeEstimateCondition,
        ScenarioRunSizeEstimateRequest,
        ScenarioRunSizeEstimateStatus,
        ScenarioRunSizeFactor,
        ScenarioRunSummary,
        ScenarioSeedGroupSearchRequest,
        ScenarioTechniqueSummary,
        SeedGroupIssue,
        SeedGroupOutcome,
    )
    from pyrit.models.catalog.scenario_preset import (
        PresetEntry,
        PresetIssue,
        PresetTechnique,
        ResolveScenarioPresetRequest,
        ScenarioPreset,
        ScenarioPresetLaunchDefaults,
        StoredPreset,
    )
    from pyrit.models.catalog.scenario_suite import (
        ScenarioSuite,
        ScenarioSuiteEntry,
        ScenarioSuiteRegistryEntry,
        StoredScenarioSuite,
    )
    from pyrit.models.catalog.scorer import ScorerInstance
    from pyrit.models.catalog.server_credential import ServerCredential, normalized_endpoint
    from pyrit.models.catalog.target import TargetInstance

_LAZY_EXPORTS: dict[str, str] = {
    "AttackErrorSummary": "pyrit.models.catalog.scenario",
    "AttackRetrySummary": "pyrit.models.catalog.scenario",
    "ComponentRecipe": "pyrit.models.catalog.registry_recipe",
    "IgnoredRecipeFile": "pyrit.models.catalog.registry_recipe",
    "PresetEntry": "pyrit.models.catalog.scenario_preset",
    "PresetIssue": "pyrit.models.catalog.scenario_preset",
    "PresetTechnique": "pyrit.models.catalog.scenario_preset",
    "RegisteredInitializer": "pyrit.models.catalog.initializer",
    "RegistryRecipeKind": "pyrit.models.catalog.registry_recipe",
    "RegistryEntryOrigin": "pyrit.models.catalog.registry_recipe",
    "RegistryRestoreReport": "pyrit.models.catalog.registry_recipe",
    "RestoreFailure": "pyrit.models.catalog.registry_recipe",
    "RestoreFailureReason": "pyrit.models.catalog.registry_recipe",
    "SavedEntryOwner": "pyrit.models.catalog.registry_recipe",
    "SavedEntryRef": "pyrit.models.catalog.registry_recipe",
    "ScorerInstance": "pyrit.models.catalog.scorer",
    "ServerCredential": "pyrit.models.catalog.server_credential",
    "normalized_endpoint": "pyrit.models.catalog.server_credential",
    "RegisteredScenario": "pyrit.models.catalog.scenario",
    "RunScenarioRequest": "pyrit.models.catalog.scenario",
    "ScenarioLaunchConfiguration": "pyrit.models.catalog.scenario",
    "ScenarioModuleSummary": "pyrit.models.catalog.scenario",
    "ScenarioDatasetSizeCap": "pyrit.models.catalog.scenario",
    "ScenarioDatasetSummary": "pyrit.models.catalog.scenario",
    "ScenarioDefaultRunSizeEstimate": "pyrit.models.catalog.scenario",
    "ScenarioExactSelection": "pyrit.models.catalog.scenario",
    "ScenarioPreset": "pyrit.models.catalog.scenario_preset",
    "ScenarioPresetLaunchDefaults": "pyrit.models.catalog.scenario_preset",
    "ResolveScenarioPresetRequest": "pyrit.models.catalog.scenario_preset",
    "ScenarioSuite": "pyrit.models.catalog.scenario_suite",
    "ScenarioSuiteEntry": "pyrit.models.catalog.scenario_suite",
    "ScenarioSuiteRegistryEntry": "pyrit.models.catalog.scenario_suite",
    "ScenarioProducerCategoryCounts": "pyrit.models.catalog.scenario",
    "ScenarioProducerCounts": "pyrit.models.catalog.scenario",
    "ScenarioRunListItem": "pyrit.models.catalog.scenario",
    "ScenarioRunSizeComponent": "pyrit.models.catalog.scenario",
    "ScenarioRunSizeEstimate": "pyrit.models.catalog.scenario",
    "ScenarioRunSizeEstimateCondition": "pyrit.models.catalog.scenario",
    "ScenarioRunSizeEstimateRequest": "pyrit.models.catalog.scenario",
    "ScenarioSeedGroupSearchRequest": "pyrit.models.catalog.scenario",
    "ScenarioRunSizeEstimateStatus": "pyrit.models.catalog.scenario",
    "ScenarioRunSizeFactor": "pyrit.models.catalog.scenario",
    "ScenarioRunSummary": "pyrit.models.catalog.scenario",
    "ScenarioTechniqueSummary": "pyrit.models.catalog.scenario",
    "SeedGroupIssue": "pyrit.models.catalog.scenario",
    "SeedGroupOutcome": "pyrit.models.catalog.scenario",
    "StoredPreset": "pyrit.models.catalog.scenario_preset",
    "StoredRecipe": "pyrit.models.catalog.registry_recipe",
    "StoredScenarioSuite": "pyrit.models.catalog.scenario_suite",
    "TargetInstance": "pyrit.models.catalog.target",
    "TechniqueRecipe": "pyrit.models.catalog.registry_recipe",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    """
    Resolve a public catalog export on first access.

    Args:
        name (str): The requested public name.

    Returns:
        object: The resolved export.
    """
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    """Return package attributes, including unresolved exports."""
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
