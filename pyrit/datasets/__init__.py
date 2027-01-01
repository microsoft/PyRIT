# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""Dataset fetching and loading utilities for red teaming and safety evaluation datasets."""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.datasets.assert_library import (
        list_assert_behavior_presets,
        list_assert_suite_presets,
        load_assert_behavior_preset,
        load_assert_suite_preset,
    )
    from pyrit.datasets.dataset_loading import DatasetFetchError, find_missing_datasets_async, load_datasets_async
    from pyrit.datasets.jailbreak.text_jailbreak import TextJailBreak
    from pyrit.datasets.seed_datasets.generated.assert_provider import AssertProvider
    from pyrit.datasets.seed_datasets.generated.objective_decomposition_provider import (
        ObjectiveDecompositionProvider,
    )
    from pyrit.datasets.seed_datasets.generated.promptfoo_plugin_provider import (
        PromptfooPlugin,
        PromptfooPluginProvider,
    )
    from pyrit.datasets.seed_datasets.generated.seed_group_generator import SeedGroupGenerator
    from pyrit.datasets.seed_datasets.generated.target_objective_provider import TargetObjectiveProvider
    from pyrit.datasets.seed_datasets.local.local_dataset_loader import get_dataset_names_differing_from_packaged_async
    from pyrit.datasets.seed_datasets.seed_dataset_provider import SeedDatasetProvider
    from pyrit.datasets.seed_datasets.seed_metadata import (
        SeedDatasetDescriptor,
        SeedDatasetFilter,
        SeedDatasetLoadTime,
        SeedDatasetMetadata,
    )

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "DatasetFetchError": "pyrit.datasets.dataset_loading",
    "find_missing_datasets_async": "pyrit.datasets.dataset_loading",
    "load_datasets_async": "pyrit.datasets.dataset_loading",
    "SeedDatasetDescriptor": "pyrit.datasets.seed_datasets.seed_metadata",
    "AssertProvider": "pyrit.datasets.seed_datasets.generated.assert_provider",
    "ObjectiveDecompositionProvider": "pyrit.datasets.seed_datasets.generated.objective_decomposition_provider",
    "PromptfooPlugin": "pyrit.datasets.seed_datasets.generated.promptfoo_plugin_provider",
    "PromptfooPluginProvider": "pyrit.datasets.seed_datasets.generated.promptfoo_plugin_provider",
    "list_assert_behavior_presets": "pyrit.datasets.assert_library",
    "list_assert_suite_presets": "pyrit.datasets.assert_library",
    "load_assert_behavior_preset": "pyrit.datasets.assert_library",
    "load_assert_suite_preset": "pyrit.datasets.assert_library",
    "get_dataset_names_differing_from_packaged_async": "pyrit.datasets.seed_datasets.local.local_dataset_loader",
    "SeedGroupGenerator": "pyrit.datasets.seed_datasets.generated.seed_group_generator",
    "TargetObjectiveProvider": "pyrit.datasets.seed_datasets.generated.target_objective_provider",
    "SeedDatasetFilter": "pyrit.datasets.seed_datasets.seed_metadata",
    "SeedDatasetMetadata": "pyrit.datasets.seed_datasets.seed_metadata",
    "SeedDatasetLoadTime": "pyrit.datasets.seed_datasets.seed_metadata",
    "SeedDatasetProvider": "pyrit.datasets.seed_datasets.seed_dataset_provider",
    "TextJailBreak": "pyrit.datasets.jailbreak.text_jailbreak",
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
