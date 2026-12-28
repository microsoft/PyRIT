# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""High-level scenario classes for running attack configurations."""

import importlib.abc
import importlib.machinery
import importlib.util
import sys
from types import ModuleType
from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.models import ScenarioIdentifier, ScenarioResult
    from pyrit.models.parameter import Parameter
    from pyrit.models.scenario_dataset import SeedGroupQuery
    from pyrit.models.scenario_readiness import ScenarioConfigurationError
    from pyrit.scenario.attack_techniques.atomic_attack import (
        AtomicAttack,
    )
    from pyrit.scenario.attack_techniques.attack_technique import (
        AttackTechnique,
    )
    from pyrit.scenario.attack_techniques.attack_technique_factory import (
        AttackTechniqueFactory,
        ScorerOverridePolicy,
    )
    from pyrit.scenario.attack_techniques.first_success_atomic_attack_builder import (
        build_first_success_atomic_attacks_async,
        estimate_first_success_atomic_attacks,
    )
    from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import (
        MatrixAtomicAttackBuilder,
        MatrixCombo,
        build_baseline_atomic_attack,
        build_baseline_atomic_attacks,
        build_matrix_atomic_attacks_async,
        filter_technique_seed_groups,
        split_seed_groups,
    )
    from pyrit.scenario.attack_techniques.scenario_technique import (
        ScenarioTechnique,
    )
    from pyrit.scenario.attack_techniques.technique_checker import (
        ResolvedTechnique,
    )
    from pyrit.scenario.attack_techniques.technique_requirements import (
        IncompatibleTechniqueError,
        IncompatibleTechniquePolicy,
        TechniqueRequirements,
    )
    from pyrit.scenario.attack_techniques.technique_resolution import (
        TechniqueResolutionError,
        merge_technique_factories,
        resolve_technique_factories,
    )
    from pyrit.scenario.attack_techniques.technique_tokens import (
        CONVERTER_MODIFIER_PREFIX,
        TechniqueToken,
        TechniqueTokenIssue,
        TechniqueTokenResolution,
        converter_name_from_modifier,
        parse_technique_token,
        resolve_preset_techniques,
        resolve_technique_tokens,
    )
    from pyrit.scenario.core.objective_scorer_selector import (
        ObjectiveScorerSelector,
    )
    from pyrit.scenario.core.scenario import (
        BaselineAttackPolicy,
        Scenario,
    )
    from pyrit.scenario.core.scenario_context import (
        ScenarioContext,
    )
    from pyrit.scenario.core.scenario_requirements import (
        ScenarioRequirements,
    )
    from pyrit.scenario.core.scenario_target_defaults import (
        get_default_adversarial_target,
        get_default_scorer_target,
        override_default_adversarial_target,
    )
    from pyrit.scenario.datasets.dataset_configuration import (
        INLINE_DATASET_NAME,
        CompoundDatasetAttackConfiguration,
        DatasetAttackConfiguration,
        DatasetConfiguration,
        DatasetConstraintError,
        DatasetSource,
        DatasetSourceKind,
        MissingDatasetError,
        ResolvedDataset,
        require_nonempty,
    )
    from pyrit.scenario.run.scenario_runner import (
        ScenarioRunner,
    )
    from pyrit.scenario.scenarios import adaptive, airt, benchmark, foundry, garak, owasp, promptfoo, technique

_SCENARIO_ALIASES = {
    "pyrit.scenario.adaptive": "pyrit.scenario.scenarios.adaptive",
    "pyrit.scenario.airt": "pyrit.scenario.scenarios.airt",
    "pyrit.scenario.benchmark": "pyrit.scenario.scenarios.benchmark",
    "pyrit.scenario.foundry": "pyrit.scenario.scenarios.foundry",
    "pyrit.scenario.garak": "pyrit.scenario.scenarios.garak",
    "pyrit.scenario.owasp": "pyrit.scenario.scenarios.owasp",
    "pyrit.scenario.promptfoo": "pyrit.scenario.scenarios.promptfoo",
    "pyrit.scenario.technique": "pyrit.scenario.scenarios.technique",
}


class _ScenarioAliasLoader(importlib.abc.Loader):
    """Load a short scenario path through its canonical module."""

    def __init__(self, *, canonical_name: str) -> None:
        self._canonical_name = canonical_name

    def exec_module(self, module: ModuleType) -> None:
        canonical_module = importlib.import_module(self._canonical_name)
        sys.modules[module.__name__] = canonical_module


class _ScenarioAliasFinder(importlib.abc.MetaPathFinder):
    """Resolve short scenario package paths without importing scenario catalogs."""

    _pyrit_scenario_alias_finder = True

    def find_spec(
        self,
        fullname: str,
        path: object = None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        for alias_name, canonical_name in _SCENARIO_ALIASES.items():
            if fullname != alias_name and not fullname.startswith(f"{alias_name}."):
                continue

            canonical_fullname = canonical_name + fullname[len(alias_name) :]
            canonical_spec = importlib.util.find_spec(canonical_fullname)
            if canonical_spec is None:
                return None
            return importlib.util.spec_from_loader(
                fullname,
                _ScenarioAliasLoader(canonical_name=canonical_fullname),
                is_package=canonical_spec.submodule_search_locations is not None,
            )
        return None


if not any(getattr(finder, "_pyrit_scenario_alias_finder", False) for finder in sys.meta_path):
    sys.meta_path.insert(0, _ScenarioAliasFinder())

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "AtomicAttack": "pyrit.scenario.attack_techniques.atomic_attack",
    "AttackTechnique": "pyrit.scenario.attack_techniques.attack_technique",
    "AttackTechniqueFactory": "pyrit.scenario.attack_techniques.attack_technique_factory",
    "BaselineAttackPolicy": "pyrit.scenario.core.scenario",
    "CompoundDatasetAttackConfiguration": "pyrit.scenario.datasets.dataset_configuration",
    "DatasetAttackConfiguration": "pyrit.scenario.datasets.dataset_configuration",
    "DatasetConfiguration": "pyrit.scenario.datasets.dataset_configuration",
    "DatasetSource": "pyrit.scenario.datasets.dataset_configuration",
    "DatasetSourceKind": "pyrit.scenario.datasets.dataset_configuration",
    "ObjectiveScorerSelector": "pyrit.scenario.core.objective_scorer_selector",
    "Parameter": "pyrit.models.parameter",
    "ResolvedDataset": "pyrit.scenario.datasets.dataset_configuration",
    "ResolvedTechnique": "pyrit.scenario.attack_techniques.technique_checker",
    "Scenario": "pyrit.scenario.core.scenario",
    "ScenarioContext": "pyrit.scenario.core.scenario_context",
    "ScenarioRequirements": "pyrit.scenario.core.scenario_requirements",
    "ScenarioRunner": "pyrit.scenario.run.scenario_runner",
    "ScenarioTechnique": "pyrit.scenario.attack_techniques.scenario_technique",
    "SeedGroupQuery": "pyrit.models.scenario_dataset",
    "TechniqueRequirements": "pyrit.scenario.attack_techniques.technique_requirements",
    "IncompatibleTechniqueError": "pyrit.scenario.attack_techniques.technique_requirements",
    "IncompatibleTechniquePolicy": "pyrit.scenario.attack_techniques.technique_requirements",
    "ScenarioIdentifier": "pyrit.models.identifiers.scenario_identifier",
    "ScenarioResult": "pyrit.models.results.scenario_result",
    "adaptive": ("pyrit.scenario.scenarios.adaptive", None),
    "airt": ("pyrit.scenario.scenarios.airt", None),
    "benchmark": ("pyrit.scenario.scenarios.benchmark", None),
    "garak": ("pyrit.scenario.scenarios.garak", None),
    "foundry": ("pyrit.scenario.scenarios.foundry", None),
    "owasp": ("pyrit.scenario.scenarios.owasp", None),
    "promptfoo": ("pyrit.scenario.scenarios.promptfoo", None),
    "technique": ("pyrit.scenario.scenarios.technique", None),
    "build_first_success_atomic_attacks_async": "pyrit.scenario.attack_techniques.first_success_atomic_attack_builder",
    "estimate_first_success_atomic_attacks": "pyrit.scenario.attack_techniques.first_success_atomic_attack_builder",
    "build_matrix_atomic_attacks_async": "pyrit.scenario.attack_techniques.matrix_atomic_attack_builder",
    "CONVERTER_MODIFIER_PREFIX": "pyrit.scenario.attack_techniques.technique_tokens",
    "DatasetConstraintError": "pyrit.scenario.datasets.dataset_configuration",
    "MissingDatasetError": "pyrit.scenario.datasets.dataset_configuration",
    "ScenarioConfigurationError": "pyrit.models.scenario_readiness",
    "INLINE_DATASET_NAME": "pyrit.scenario.datasets.dataset_configuration",
    "MatrixAtomicAttackBuilder": "pyrit.scenario.attack_techniques.matrix_atomic_attack_builder",
    "MatrixCombo": "pyrit.scenario.attack_techniques.matrix_atomic_attack_builder",
    "ScorerOverridePolicy": "pyrit.scenario.attack_techniques.attack_technique_factory",
    "TechniqueResolutionError": "pyrit.scenario.attack_techniques.technique_resolution",
    "TechniqueToken": "pyrit.scenario.attack_techniques.technique_tokens",
    "TechniqueTokenIssue": "pyrit.scenario.attack_techniques.technique_tokens",
    "TechniqueTokenResolution": "pyrit.scenario.attack_techniques.technique_tokens",
    "build_baseline_atomic_attack": "pyrit.scenario.attack_techniques.matrix_atomic_attack_builder",
    "build_baseline_atomic_attacks": "pyrit.scenario.attack_techniques.matrix_atomic_attack_builder",
    "converter_name_from_modifier": "pyrit.scenario.attack_techniques.technique_tokens",
    "filter_technique_seed_groups": "pyrit.scenario.attack_techniques.matrix_atomic_attack_builder",
    "get_default_adversarial_target": "pyrit.scenario.core.scenario_target_defaults",
    "get_default_scorer_target": "pyrit.scenario.core.scenario_target_defaults",
    "merge_technique_factories": "pyrit.scenario.attack_techniques.technique_resolution",
    "override_default_adversarial_target": "pyrit.scenario.core.scenario_target_defaults",
    "parse_technique_token": "pyrit.scenario.attack_techniques.technique_tokens",
    "require_nonempty": "pyrit.scenario.datasets.dataset_configuration",
    "resolve_preset_techniques": "pyrit.scenario.attack_techniques.technique_tokens",
    "resolve_technique_factories": "pyrit.scenario.attack_techniques.technique_resolution",
    "resolve_technique_tokens": "pyrit.scenario.attack_techniques.technique_tokens",
    "split_seed_groups": "pyrit.scenario.attack_techniques.matrix_atomic_attack_builder",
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
