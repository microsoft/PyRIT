# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""Core scenario classes for running attack configurations."""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.datasets.dataset_loading import DatasetFetchError
    from pyrit.models.parameter import Parameter
    from pyrit.scenario.core._technique_resolution import (
        TechniqueResolutionError,
        merge_technique_factories,
        resolve_technique_factories,
    )
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.attack_technique import AttackTechnique
    from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory, ScorerOverridePolicy
    from pyrit.scenario.core.dataset_configuration import (
        INLINE_DATASET_NAME,
        CompoundDatasetAttackConfiguration,
        DatasetAttackConfiguration,
        DatasetConfiguration,
        DatasetConstraintError,
        DatasetSource,
        DatasetSourceKind,
        ResolvedDataset,
        require_nonempty,
    )
    from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks_async
    from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
    from pyrit.scenario.core.required_data import ScenarioRequiredData
    from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
    from pyrit.scenario.core.scenario_runner import ScenarioRunner
    from pyrit.scenario.core.scenario_target_defaults import (
        get_default_adversarial_target,
        get_default_scorer_target,
        override_default_adversarial_target,
    )
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.scenario.core.technique_requirements import (
        IncompatibleTechniqueError,
        IncompatibleTechniquePolicy,
        TechniqueRequirements,
    )
    from pyrit.scenario.core.technique_selector import ResolvedTechnique
    from pyrit.scenario.core.technique_tokens import (
        CONVERTER_MODIFIER_PREFIX,
        TechniqueToken,
        TechniqueTokenIssue,
        TechniqueTokenResolution,
        converter_name_from_modifier,
        parse_technique_token,
        resolve_preset_techniques,
        resolve_technique_tokens,
    )

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "AtomicAttack": "pyrit.scenario.core.atomic_attack",
    "AttackTechnique": "pyrit.scenario.core.attack_technique",
    "AttackTechniqueFactory": "pyrit.scenario.core.attack_technique_factory",
    "BaselineAttackPolicy": "pyrit.scenario.core.scenario",
    "CONVERTER_MODIFIER_PREFIX": "pyrit.scenario.core.technique_tokens",
    "CompoundDatasetAttackConfiguration": "pyrit.scenario.core.dataset_configuration",
    "DatasetAttackConfiguration": "pyrit.scenario.core.dataset_configuration",
    "DatasetConfiguration": "pyrit.scenario.core.dataset_configuration",
    "DatasetConstraintError": "pyrit.scenario.core.dataset_configuration",
    "DatasetFetchError": "pyrit.datasets.dataset_loading",
    "DatasetSource": "pyrit.scenario.core.dataset_configuration",
    "DatasetSourceKind": "pyrit.scenario.core.dataset_configuration",
    "INLINE_DATASET_NAME": "pyrit.scenario.core.dataset_configuration",
    "ObjectiveScorerSelector": "pyrit.scenario.core.objective_scorer_selector",
    "Parameter": "pyrit.models.parameter",
    "ResolvedDataset": "pyrit.scenario.core.dataset_configuration",
    "require_nonempty": "pyrit.scenario.core.dataset_configuration",
    "ResolvedTechnique": "pyrit.scenario.core.technique_selector",
    "Scenario": "pyrit.scenario.core.scenario",
    "ScenarioContext": "pyrit.scenario.core.scenario_context",
    "ScenarioRequiredData": "pyrit.scenario.core.required_data",
    "ScenarioRequirements": "pyrit.scenario.core.scenario_requirements",
    "ScenarioRunner": "pyrit.scenario.core.scenario_runner",
    "ScenarioTechnique": "pyrit.scenario.core.scenario_technique",
    "TechniqueRequirements": "pyrit.scenario.core.technique_requirements",
    "IncompatibleTechniqueError": "pyrit.scenario.core.technique_requirements",
    "IncompatibleTechniquePolicy": "pyrit.scenario.core.technique_requirements",
    "ScorerOverridePolicy": "pyrit.scenario.core.attack_technique_factory",
    "TechniqueResolutionError": "pyrit.scenario.core._technique_resolution",
    "TechniqueToken": "pyrit.scenario.core.technique_tokens",
    "TechniqueTokenIssue": "pyrit.scenario.core.technique_tokens",
    "TechniqueTokenResolution": "pyrit.scenario.core.technique_tokens",
    "build_matrix_atomic_attacks_async": "pyrit.scenario.core.matrix_atomic_attack_builder",
    "converter_name_from_modifier": "pyrit.scenario.core.technique_tokens",
    "get_default_scorer_target": "pyrit.scenario.core.scenario_target_defaults",
    "get_default_adversarial_target": "pyrit.scenario.core.scenario_target_defaults",
    "override_default_adversarial_target": "pyrit.scenario.core.scenario_target_defaults",
    "parse_technique_token": "pyrit.scenario.core.technique_tokens",
    "merge_technique_factories": "pyrit.scenario.core._technique_resolution",
    "resolve_technique_factories": "pyrit.scenario.core._technique_resolution",
    "resolve_preset_techniques": "pyrit.scenario.core.technique_tokens",
    "resolve_technique_tokens": "pyrit.scenario.core.technique_tokens",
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
