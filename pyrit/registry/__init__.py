# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""Registry module for PyRIT class and object registries."""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.registry.components import (
        AttackRegistry,
        AttackTechniqueMetadata,
        AttackTechniqueRegistry,
        ConverterMetadata,
        ConverterRegistry,
        InitializerMetadata,
        InitializerRegistry,
        ScenarioMetadata,
        ScenarioPresetInUseError,
        ScenarioPresetMetadata,
        ScenarioPresetNameRegisteredError,
        ScenarioPresetRegistry,
        ScenarioRegistry,
        ScenarioSuiteMetadata,
        ScenarioSuiteNameRegisteredError,
        ScenarioSuiteRegistry,
        ScorerMetadata,
        ScorerRegistry,
        SourceMetadata,
        SourceRegistry,
        TargetMetadata,
        TargetRegistry,
        WorkItemPublisherMetadata,
        WorkItemPublisherRegistry,
    )
    from pyrit.registry.discovery import discover_in_directory
    from pyrit.registry.instance_registry import (
        DefaultInstanceRegistry,
        InstanceRegistry,
        RegistryEntry,
        SupportsInstances,
        allows_credential_updates,
        creator_metadata,
        credential_update_metadata,
        get_entry_owner,
        is_private_entry,
        is_visible_to_caller,
        owner_metadata,
        record_private_references,
    )
    from pyrit.registry.registry import InstanceHoldingRegistry, ParamBagRegistry, Registry
    from pyrit.registry.registry_metadata import RegistryMetadata
    from pyrit.registry.registry_recipe_delete import (
        RegistryEntryInUseError,
        delete_registry_entry_async,
        delete_saved_recipe_async,
    )
    from pyrit.registry.registry_recipe_save import (
        NotSaveableError,
        RegistryEntryChangedError,
        SavedEntryBuilder,
        SavedEntryConflictError,
        SavedEntryEditError,
        SavedEntryStorageError,
        SavedEntryUnusableError,
        SavedEntryWrite,
        check_saved_entry_changeable_async,
        check_saved_name_available,
        check_saved_technique_async,
        copied_entry_name,
        get_class_saveability,
        hold_saved_entry_lock_async,
        prepare_saved_copy_params_async,
        prepare_saved_params_async,
        read_saved_recipe_async,
        register_saved_entry,
        running_saved_entry,
        save_then_register_async,
    )
    from pyrit.registry.scenario_preset_storage import ScenarioPresetConflictError, ScenarioPresetStorage
    from pyrit.registry.scenario_suite_resolver import (
        ResolvedScenarioSuiteEntry,
        ResolvedScenarioSuiteLaunch,
        ScenarioSuiteExecutionNotFoundError,
        ScenarioSuiteLaunchConflictError,
        ScenarioSuiteLaunchResolver,
        ScenarioSuiteNotRunnableError,
        bind_preset_objective_scorer,
        resolve_scenario_preset_run_request,
    )
    from pyrit.registry.scenario_suite_storage import ScenarioSuiteConflictError, ScenarioSuiteStorage
    from pyrit.registry.tag_query import TagQuery

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "AttackRegistry": "pyrit.registry.components",
    "AttackTechniqueRegistry": "pyrit.registry.components",
    "AttackTechniqueMetadata": "pyrit.registry.components",
    "ConverterRegistry": "pyrit.registry.components",
    "ConverterMetadata": "pyrit.registry.components",
    "DefaultInstanceRegistry": "pyrit.registry.instance_registry",
    "InstanceRegistry": "pyrit.registry.instance_registry",
    "InstanceHoldingRegistry": "pyrit.registry.registry",
    "ParamBagRegistry": "pyrit.registry.registry",
    "Registry": "pyrit.registry.registry",
    "RegistryMetadata": "pyrit.registry.registry_metadata",
    "NotSaveableError": "pyrit.registry.registry_recipe_save",
    "SavedEntryConflictError": "pyrit.registry.registry_recipe_save",
    "SavedEntryWrite": "pyrit.registry.registry_recipe_save",
    "SavedEntryBuilder": "pyrit.registry.registry_recipe_save",
    "SavedEntryUnusableError": "pyrit.registry.registry_recipe_save",
    "running_saved_entry": "pyrit.registry.registry_recipe_save",
    "SavedEntryEditError": "pyrit.registry.registry_recipe_save",
    "check_saved_name_available": "pyrit.registry.registry_recipe_save",
    "register_saved_entry": "pyrit.registry.registry_recipe_save",
    "SavedEntryStorageError": "pyrit.registry.registry_recipe_save",
    "copied_entry_name": "pyrit.registry.registry_recipe_save",
    "get_class_saveability": "pyrit.registry.registry_recipe_save",
    "check_saved_technique_async": "pyrit.registry.registry_recipe_save",
    "prepare_saved_copy_params_async": "pyrit.registry.registry_recipe_save",
    "prepare_saved_params_async": "pyrit.registry.registry_recipe_save",
    "save_then_register_async": "pyrit.registry.registry_recipe_save",
    "hold_saved_entry_lock_async": "pyrit.registry.registry_recipe_save",
    "RegistryEntryChangedError": "pyrit.registry.registry_recipe_save",
    "RegistryEntryInUseError": "pyrit.registry.registry_recipe_delete",
    "delete_registry_entry_async": "pyrit.registry.registry_recipe_delete",
    "delete_saved_recipe_async": "pyrit.registry.registry_recipe_delete",
    "check_saved_entry_changeable_async": "pyrit.registry.registry_recipe_save",
    "read_saved_recipe_async": "pyrit.registry.registry_recipe_save",
    "SupportsInstances": "pyrit.registry.instance_registry",
    "discover_in_directory": "pyrit.registry.discovery",
    "InitializerMetadata": "pyrit.registry.components",
    "InitializerRegistry": "pyrit.registry.components",
    "RegistryEntry": "pyrit.registry.instance_registry",
    "ScenarioMetadata": "pyrit.registry.components",
    "ScenarioPresetConflictError": "pyrit.registry.scenario_preset_storage",
    "ScenarioPresetInUseError": "pyrit.registry.components",
    "ScenarioPresetMetadata": "pyrit.registry.components",
    "ScenarioPresetNameRegisteredError": "pyrit.registry.components",
    "ScenarioPresetRegistry": "pyrit.registry.components",
    "ScenarioPresetStorage": "pyrit.registry.scenario_preset_storage",
    "ScenarioSuiteConflictError": "pyrit.registry.scenario_suite_storage",
    "ResolvedScenarioSuiteEntry": "pyrit.registry.scenario_suite_resolver",
    "ResolvedScenarioSuiteLaunch": "pyrit.registry.scenario_suite_resolver",
    "ScenarioSuiteExecutionNotFoundError": "pyrit.registry.scenario_suite_resolver",
    "ScenarioSuiteLaunchConflictError": "pyrit.registry.scenario_suite_resolver",
    "ScenarioSuiteLaunchResolver": "pyrit.registry.scenario_suite_resolver",
    "ScenarioSuiteNotRunnableError": "pyrit.registry.scenario_suite_resolver",
    "bind_preset_objective_scorer": "pyrit.registry.scenario_suite_resolver",
    "resolve_scenario_preset_run_request": "pyrit.registry.scenario_suite_resolver",
    "ScenarioSuiteMetadata": "pyrit.registry.components",
    "ScenarioSuiteNameRegisteredError": "pyrit.registry.components",
    "ScenarioSuiteRegistry": "pyrit.registry.components",
    "ScenarioSuiteStorage": "pyrit.registry.scenario_suite_storage",
    "ScenarioRegistry": "pyrit.registry.components",
    "ScorerRegistry": "pyrit.registry.components",
    "ScorerMetadata": "pyrit.registry.components",
    "SourceRegistry": "pyrit.registry.components",
    "SourceMetadata": "pyrit.registry.components",
    "TargetRegistry": "pyrit.registry.components",
    "TargetMetadata": "pyrit.registry.components",
    "WorkItemPublisherRegistry": "pyrit.registry.components",
    "WorkItemPublisherMetadata": "pyrit.registry.components",
    "TagQuery": "pyrit.registry.tag_query",
    "allows_credential_updates": "pyrit.registry.instance_registry",
    "creator_metadata": "pyrit.registry.instance_registry",
    "credential_update_metadata": "pyrit.registry.instance_registry",
    "get_entry_owner": "pyrit.registry.instance_registry",
    "is_private_entry": "pyrit.registry.instance_registry",
    "is_visible_to_caller": "pyrit.registry.instance_registry",
    "owner_metadata": "pyrit.registry.instance_registry",
    "record_private_references": "pyrit.registry.instance_registry",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
