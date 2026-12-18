# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Component registries package.

This package contains registries for PyRIT components (objects identified by a
``ComponentIdentifier``, such as converters, scorers, sources, and targets). A component
registry is a ``Registry`` class catalog that can build instances from
classes and, when it retains pre-configured instances, also exposes them via an
``.instances`` property.

Shared capabilities and base classes (``Registry``, ``InstanceRegistry``,
``DefaultInstanceRegistry``) live at the top level of ``pyrit.registry``.
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.registry.components.attack_registry import AttackRegistry
    from pyrit.registry.components.attack_technique_registry import AttackTechniqueMetadata, AttackTechniqueRegistry
    from pyrit.registry.components.converter_registry import ConverterMetadata, ConverterRegistry
    from pyrit.registry.components.initializer_registry import InitializerMetadata, InitializerRegistry
    from pyrit.registry.components.scenario_preset_registry import (
        ScenarioPresetInUseError,
        ScenarioPresetMetadata,
        ScenarioPresetNameRegisteredError,
        ScenarioPresetRegistry,
    )
    from pyrit.registry.components.scenario_registry import ScenarioMetadata, ScenarioRegistry
    from pyrit.registry.components.scenario_suite_registry import (
        ScenarioSuiteMetadata,
        ScenarioSuiteNameRegisteredError,
        ScenarioSuiteRegistry,
    )
    from pyrit.registry.components.scorer_registry import ScorerMetadata, ScorerRegistry
    from pyrit.registry.components.source_registry import SourceMetadata, SourceRegistry
    from pyrit.registry.components.target_registry import TargetMetadata, TargetRegistry
    from pyrit.registry.components.work_item_publisher_registry import (
        WorkItemPublisherMetadata,
        WorkItemPublisherRegistry,
    )

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "AttackRegistry": "pyrit.registry.components.attack_registry",
    "AttackTechniqueRegistry": "pyrit.registry.components.attack_technique_registry",
    "AttackTechniqueMetadata": "pyrit.registry.components.attack_technique_registry",
    "ConverterRegistry": "pyrit.registry.components.converter_registry",
    "ConverterMetadata": "pyrit.registry.components.converter_registry",
    "InitializerRegistry": "pyrit.registry.components.initializer_registry",
    "InitializerMetadata": "pyrit.registry.components.initializer_registry",
    "ScorerRegistry": "pyrit.registry.components.scorer_registry",
    "ScorerMetadata": "pyrit.registry.components.scorer_registry",
    "ScenarioRegistry": "pyrit.registry.components.scenario_registry",
    "ScenarioMetadata": "pyrit.registry.components.scenario_registry",
    "ScenarioPresetRegistry": "pyrit.registry.components.scenario_preset_registry",
    "ScenarioPresetMetadata": "pyrit.registry.components.scenario_preset_registry",
    "ScenarioPresetNameRegisteredError": "pyrit.registry.components.scenario_preset_registry",
    "ScenarioPresetInUseError": "pyrit.registry.components.scenario_preset_registry",
    "ScenarioSuiteRegistry": "pyrit.registry.components.scenario_suite_registry",
    "ScenarioSuiteMetadata": "pyrit.registry.components.scenario_suite_registry",
    "ScenarioSuiteNameRegisteredError": "pyrit.registry.components.scenario_suite_registry",
    "SourceRegistry": "pyrit.registry.components.source_registry",
    "SourceMetadata": "pyrit.registry.components.source_registry",
    "TargetRegistry": "pyrit.registry.components.target_registry",
    "TargetMetadata": "pyrit.registry.components.target_registry",
    "WorkItemPublisherRegistry": "pyrit.registry.components.work_item_publisher_registry",
    "WorkItemPublisherMetadata": "pyrit.registry.components.work_item_publisher_registry",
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
