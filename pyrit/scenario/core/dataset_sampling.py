# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Coverage-preserving sampling for scenario populations."""

import random
from collections.abc import Callable, Hashable, Sequence
from typing import TYPE_CHECKING, TypeVar

from pyrit.models import AttackSeedGroup
from pyrit.models.dataset_limit import ResolvedDatasetLimit
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetConstraintError

if TYPE_CHECKING:
    from pyrit.scenario.core.dataset_compatibility import PopulationCoverage
    from pyrit.scenario.core.dataset_configuration import _ResolvedAttackGroups

_Key = TypeVar("_Key", bound=Hashable)


def sample_with_coverage(
    *,
    groups_by_dataset: dict[str, list[AttackSeedGroup]],
    cap: ResolvedDatasetLimit,
    required_keys: Sequence[_Key],
    key: Callable[[str, AttackSeedGroup], _Key],
) -> dict[str, list[AttackSeedGroup]]:
    """
    Reserve one group per key, then sample the remaining budget without replacement.

    Returns:
        dict[str, list[AttackSeedGroup]]: Selected original groups in population order.

    Raises:
        DatasetConstraintError: If a coverage key is missing or the budget is too small.
    """
    if cap != "all" and cap < max(1, len(required_keys)):
        raise DatasetConstraintError(
            f"The maximum ({cap}) must be at least the number of coverage groups ({len(required_keys)})."
        )
    pairs = [(name, group) for name, groups in groups_by_dataset.items() for group in groups]
    indices_by_key: dict[_Key, list[int]] = {value: [] for value in required_keys}
    for index, (name, group) in enumerate(pairs):
        group_key = key(name, group)
        if group_key in indices_by_key:
            indices_by_key[group_key].append(index)
    missing = [value for value, indices in indices_by_key.items() if not indices]
    if missing:
        raise DatasetConstraintError(f"No attack groups for required coverage keys: {missing}.")
    if cap == "all" or len(pairs) <= cap:
        return groups_by_dataset
    selected = {random.choice(indices) for indices in indices_by_key.values()}
    remaining = [index for index in range(len(pairs)) if index not in selected]
    selected.update(random.sample(remaining, cap - len(selected)))
    result: dict[str, list[AttackSeedGroup]] = {name: [] for name in groups_by_dataset}
    for index in sorted(selected):
        name, group = pairs[index]
        result[name].append(group)
    return result


def sample_checked_selection(
    selection: "_ResolvedAttackGroups", *, coverage: "PopulationCoverage"
) -> dict[str, list[AttackSeedGroup]]:
    """
    Sample a ``default_dataset_config`` selection to its limits, from the seed groups the run can use.

    Each limit keeps at least one seed group that a selected technique can use, if there is one.

    Returns:
        dict[str, list[AttackSeedGroup]]: The sampled seed groups, by dataset.
    """
    if all(
        id(group) in coverage.technique_usable_ids
        for groups in selection.select(apply_sampling=False).values()
        for group in groups
    ):
        return selection.select(apply_sampling=True)

    def select(
        *, groups: dict[str, list[AttackSeedGroup]], cap: ResolvedDatasetLimit
    ) -> dict[str, list[AttackSeedGroup]]:
        return sample_with_coverage(
            groups_by_dataset=groups,
            cap=cap,
            required_keys=[True]
            if any(id(group) in coverage.technique_usable_ids for values in groups.values() for group in values)
            else [],
            key=lambda _, group: id(group) in coverage.technique_usable_ids,
        )

    def sample(
        *, configuration: DatasetAttackConfiguration, groups: dict[str, list[AttackSeedGroup]]
    ) -> dict[str, list[AttackSeedGroup]]:
        groups = coverage.keep_usable(groups)
        source_limits = {source.name: configuration.source_limit(source.name) for source in configuration.sources}
        limited = {
            name: select(groups={name: values}, cap=source_limits.get(name, "all"))[name]
            for name, values in groups.items()
        }
        return select(groups=limited, cap=configuration.max_total)

    return selection.select(apply_sampling=True, sampler=sample)
