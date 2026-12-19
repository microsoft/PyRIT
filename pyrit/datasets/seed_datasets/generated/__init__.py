# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""Explicit generation providers, excluded from automatic dataset discovery."""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.datasets.seed_datasets.generated.assert_provider import AssertProvider
    from pyrit.datasets.seed_datasets.generated.objective_decomposition_provider import (
        ObjectiveDecompositionProvider,
    )
    from pyrit.datasets.seed_datasets.generated.promptfoo_plugin_provider import (
        PromptfooPlugin,
        PromptfooPluginProvider,
    )
    from pyrit.datasets.seed_datasets.generated.recorded_generation import get_recorded_generation_providers_async
    from pyrit.datasets.seed_datasets.generated.target_objective_provider import TargetObjectiveProvider

_LAZY_EXPORTS: dict[str, str] = {
    "AssertProvider": "pyrit.datasets.seed_datasets.generated.assert_provider",
    "ObjectiveDecompositionProvider": "pyrit.datasets.seed_datasets.generated.objective_decomposition_provider",
    "PromptfooPlugin": "pyrit.datasets.seed_datasets.generated.promptfoo_plugin_provider",
    "PromptfooPluginProvider": "pyrit.datasets.seed_datasets.generated.promptfoo_plugin_provider",
    "TargetObjectiveProvider": "pyrit.datasets.seed_datasets.generated.target_objective_provider",
    "get_recorded_generation_providers_async": "pyrit.datasets.seed_datasets.generated.recorded_generation",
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
