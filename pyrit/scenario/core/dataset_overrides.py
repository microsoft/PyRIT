# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""How a scenario applies the ``seed_groups`` a run asks for, and how it describes its dataset settings."""

from dataclasses import replace
from typing import Any

from pyrit.models import (
    BoundedDatasetSize,
    DatasetSelectionMode,
    ScenarioDatasetOptions,
    ScenarioDatasetSettings,
    SeedGroupQuery,
)
from pyrit.scenario.core.dataset_configuration import (
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    DatasetConstraintError,
    DatasetSource,
    DatasetSourceKind,
)
from pyrit.scenario.core.required_data import ScenarioRequiredData


def apply_seed_group_query(
    *,
    config: DatasetAttackConfiguration,
    query: SeedGroupQuery,
    options: ScenarioDatasetOptions,
) -> DatasetAttackConfiguration:
    """
    Copy a configuration with the names, filters, and maximum a query sets.

    A maximum replaces the configuration's limits for each dataset too, so it is the only limit left.

    Returns:
        DatasetAttackConfiguration: The copy, which keeps the configuration's class and providers.

    Raises:
        DatasetConstraintError: If the scenario doesn't support what the query sets.
    """
    filters = {
        key: list(values)
        for key, values in (("harm_categories", query.harm_categories), ("data_types", query.data_types))
        if values is not None
    }
    if not options.supports_overrides and query != SeedGroupQuery():
        raise DatasetConstraintError("This scenario doesn't let you choose its datasets.")
    if not options.total_limit and query.max_seed_groups is not None:
        raise DatasetConstraintError("This scenario doesn't take a maximum.")
    if not options.filters and any(filters.values()):
        raise DatasetConstraintError("This scenario doesn't support dataset filters.")
    if isinstance(config, CompoundDatasetAttackConfiguration) and query.dataset_names is not None:
        raise DatasetConstraintError("This scenario's datasets are fixed.")
    limits: dict[str, Any] = {}
    sources = list(config.sources)
    if query.max_seed_groups is not None:
        limits = {"max_total": query.max_seed_groups, "max_per_dataset": "all"}
        sources = [replace(source, max_size="default") for source in sources]
    if query.dataset_names is not None:
        existing = {source.name: source for source in sources}
        sources = [existing.get(name, DatasetSource(name=name)) for name in query.dataset_names]
    if sources != list(config.sources):
        limits["sources"] = sources
    effective = config.with_overrides(**limits, filters=filters)
    validate_dataset_selection(config=effective, defaults=config, options=options)
    return effective


def validate_dataset_selection(
    *,
    config: DatasetAttackConfiguration,
    defaults: DatasetAttackConfiguration,
    options: ScenarioDatasetOptions,
) -> None:
    """
    Validate names before preparation while preserving inline Python inputs.

    Raises:
        DatasetConstraintError: If the source selection violates scenario capabilities.
    """
    if config.source_kind is DatasetSourceKind.INLINE:
        return
    names = config.dataset_names
    if options.mode is DatasetSelectionMode.FIXED and names != defaults.dataset_names:
        fixed = f": {', '.join(defaults.dataset_names)}" if defaults.dataset_names else ""
        raise DatasetConstraintError(f"This scenario's datasets are fixed{fixed}.")
    # A configuration passed from Python may name other datasets; an override can keep those or select allowed ones.
    selectable = {*options.allowed_names, *defaults.dataset_names}
    if options.mode is DatasetSelectionMode.SUBSET and (not names or set(names) - selectable):
        raise DatasetConstraintError(f"Select datasets from: {', '.join(options.allowed_names)}.")
    validate_minimum_selection(config=config, options=options)
    if options.max_selected is not None and len(names) > options.max_selected:
        raise DatasetConstraintError(f"Select at most {options.max_selected} dataset(s).")


def validate_minimum_selection(*, config: DatasetAttackConfiguration, options: ScenarioDatasetOptions) -> None:
    """
    Require the declared minimum of named datasets, with or without overrides. Inline seeds need none.

    Raises:
        DatasetConstraintError: If fewer datasets are selected than the scenario requires.
    """
    minimum = options.min_selected
    if minimum is None or config.source_kind is DatasetSourceKind.INLINE or len(config.dataset_names) >= minimum:
        return
    raise DatasetConstraintError("Select a dataset." if minimum == 1 else f"Select at least {minimum} datasets.")


def project_dataset_settings(
    config: DatasetAttackConfiguration, *, required_data: ScenarioRequiredData | None = None
) -> ScenarioDatasetSettings:
    """
    Describe a configuration's settings without reading memory.

    Returns:
        ScenarioDatasetSettings: The settings, with the most seed groups its limits allow together.
    """
    budget = config.get_size_budget()
    filters = config.filters
    return ScenarioDatasetSettings(
        required_datasets=required_data.dataset_names if required_data is not None else [],
        dataset_names=config.dataset_names,
        harm_categories=filters.get("harm_categories", []),
        data_types=filters.get("data_types", []),
        max_seed_groups=budget.value if isinstance(budget, BoundedDatasetSize) and budget.value else config.max_total,
    )
