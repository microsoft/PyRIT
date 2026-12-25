# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Draw a random sample of the stored seed groups a run can use, up to one maximum."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from pyrit.models import AttackSeedGroup, SeedGroupDrawDatasetReport, SeedGroupDrawReport, SeedGroupDrawSkipReason
from pyrit.models.seeds.seed_record import _build_seed
from pyrit.scenario.core.dataset_configuration import DatasetConstraintError

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Collection, Mapping, Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.models import SeedGroupQuery, SeedRecord

_SEED_GROUPS_READ_AT_ONCE = 1_000
_SEED_GROUPS_CHECKED_AT_ONCE = 50
_MINIMUM_CHECK_LIMIT = 1_000
_CHECK_LIMIT_PER_REQUESTED_SEED_GROUP = 20
_MAX_REPORTED_SKIP_REASONS = 5


@dataclass(frozen=True)
class AttackSeedGroupCompatibility:
    """The selected techniques known to be able to use a seed group, or why the draw skips it."""

    compatible_techniques: frozenset[str] = frozenset()
    skip_reason: str | None = None


@dataclass(frozen=True)
class AttackSeedGroupDrawResult:
    """
    The seed groups a draw kept, with an entry for every chosen dataset, and its report.

    ``any_technique_can_run`` says whether a selected technique can use one of them.
    """

    seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]
    report: SeedGroupDrawReport
    any_technique_can_run: bool


@dataclass(frozen=True)
class _EligibleSeedGroup:
    """A checked seed group the run can use. The draw keeps some or all of these."""

    dataset_name: str
    seed_group: AttackSeedGroup
    seed_group_type: str
    compatible_techniques: frozenset[str]


class _AttackSeedGroupCheck(Protocol):
    """The scenario's check of which ``AttackSeedGroup`` objects its run can use."""

    def __call__(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, uncovered_techniques: Collection[str]
    ) -> Mapping[int, AttackSeedGroupCompatibility]:
        """
        Check seed groups.

        Args:
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): The seed groups, by dataset.
            uncovered_techniques (Collection[str]): The techniques without a seed group so far. Each must be
                checked on every seed group. For the others, one that can use a seed group is enough.

        Returns:
            Mapping[int, AttackSeedGroupCompatibility]: Each seed group's compatibility, by object ID.
        """
        ...


class AttackSeedGroupDrawer:
    """
    One draw: random seed groups with an objective from the chosen datasets, checked until there are enough.

    Some scenarios need several types of seed group for their results to mean anything. Biosafety needs
    objectives the target should refuse and ones it should answer, and Psychosocial needs one for each sub-harm.
    The scenario names the types it needs and says which type each seed group is.

    A draw first keeps one seed group of each required type, then one for each selected technique, and fills the
    rest of the maximum in random order. While a type or technique has none, it checks the rest of the seed groups
    it has read, but it never reads more only for that. So a type or technique can end up without one.
    """

    def __init__(
        self,
        *,
        query: SeedGroupQuery,
        techniques: Collection[str],
        required_types: Sequence[str],
        get_seed_group_type: Callable[[str, AttackSeedGroup], str],
        check_seed_groups: _AttackSeedGroupCheck,
    ) -> None:
        """
        Prepare a draw.

        Args:
            query (SeedGroupQuery): The datasets, filters, and maximum, with nothing left unset but filters.
            techniques (Collection[str]): The selected techniques to keep a seed group for.
            required_types (Sequence[str]): The types of seed group the scenario needs at least one of.
            get_seed_group_type (Callable[[str, AttackSeedGroup], str]): Returns the type of a seed group, given
                its dataset's name.
            check_seed_groups (_AttackSeedGroupCheck): Checks which seed groups the run can use.
        """
        self._query = query
        self._names = list(query.dataset_names or [])
        self._maximum = query.max_seed_groups if isinstance(query.max_seed_groups, int) else None
        self._techniques = list(techniques)
        self._required_types = list(required_types)
        self._get_seed_group_type = get_seed_group_type
        self._check_seed_groups = check_seed_groups
        self._eligible: list[_EligibleSeedGroup] = []
        self._covered_techniques: set[str] = set()
        self._covered_types: set[str] = set()
        self._checked_count_by_dataset: Counter[str] = Counter()
        self._count_by_skip_reason: Counter[str] = Counter()

    async def draw_async(self, *, memory: MemoryInterface) -> AttackSeedGroupDrawResult:
        """
        Draw the seed groups.

        Returns:
            AttackSeedGroupDrawResult: The kept seed groups and the report. Nothing is kept when the run can use none.

        Raises:
            DatasetConstraintError: If the maximum is too small to keep one seed group of each required type found.
            MemoryDataException: If a stored seed is damaged.
        """
        limit = (
            max(_MINIMUM_CHECK_LIMIT, _CHECK_LIMIT_PER_REQUESTED_SEED_GROUP * self._maximum)
            if self._maximum is not None
            else None
        )
        keys = await memory.draw_seed_group_keys_async(
            dataset_names=self._names,
            data_types=self._query.data_types or None,
            harm_categories=self._query.harm_categories or None,
            limit=limit + 1 if limit is not None else None,
        )
        has_unchecked = limit is not None and len(keys) > limit
        keys = keys[:limit]
        for start in range(0, len(keys), _SEED_GROUPS_READ_AT_ONCE):
            members = await memory.get_seed_group_members_by_keys_async(
                keys=keys[start : start + _SEED_GROUPS_READ_AT_ONCE]
            )
            # Building and checking seed groups takes a while; keep it off the event loop.
            await asyncio.to_thread(self._check_batch, members)
            if self._has_enough_seed_groups():
                break
        datasets_with_objectives = {_normalize_dataset_name(name) for name, _ in keys}
        return await asyncio.to_thread(
            self._build_result, has_unchecked=has_unchecked, datasets_with_objectives=datasets_with_objectives
        )

    def _has_enough_seed_groups(self) -> bool:
        return self._maximum is not None and len(self._eligible) >= self._maximum

    def _get_uncovered_techniques(self) -> list[str]:
        return [technique for technique in self._techniques if technique not in self._covered_techniques]

    def _covers_types_and_techniques(self) -> bool:
        return self._covered_types.issuperset(self._required_types) and not self._get_uncovered_techniques()

    def _check_batch(self, members: Mapping[tuple[str | None, uuid.UUID], list[SeedRecord]]) -> None:
        names = {_normalize_dataset_name(name): name for name in self._names} | {name: name for name in self._names}
        rows = list(members.items())
        for start in range(0, len(rows), _SEED_GROUPS_CHECKED_AT_ONCE):
            if self._has_enough_seed_groups() and self._covers_types_and_techniques():
                return
            built: list[tuple[str, AttackSeedGroup]] = []
            for (stored_name, _), records in rows[start : start + _SEED_GROUPS_CHECKED_AT_ONCE]:
                name = names.get(stored_name or "") or names[_normalize_dataset_name(stored_name)]
                self._checked_count_by_dataset[name] += 1
                try:
                    built.append((name, AttackSeedGroup(seeds=[_build_seed(record) for record in records])))
                except (OSError, ValueError) as error:
                    self._count_by_skip_reason[_describe_build_error(error)] += 1
            built_by_dataset: dict[str, list[AttackSeedGroup]] = {}
            for name, group in built:
                built_by_dataset.setdefault(name, []).append(group)
            compatibility_by_id = self._check_seed_groups(
                built_by_dataset, uncovered_techniques=self._get_uncovered_techniques()
            )
            for name, group in built:
                compatibility = compatibility_by_id[id(group)]
                if compatibility.skip_reason is not None:
                    self._count_by_skip_reason[compatibility.skip_reason] += 1
                    continue
                seed_group = _EligibleSeedGroup(
                    dataset_name=name,
                    seed_group=group,
                    seed_group_type=self._get_seed_group_type(name, group),
                    compatible_techniques=compatibility.compatible_techniques,
                )
                self._eligible.append(seed_group)
                self._covered_techniques |= seed_group.compatible_techniques
                # Look on for one of this type that a technique can use, not only the baseline.
                if seed_group.compatible_techniques or not self._techniques:
                    self._covered_types.add(seed_group.seed_group_type)

    def _choose_seed_groups_to_keep(self) -> list[_EligibleSeedGroup]:
        """
        Keep one seed group of each required type, one for each technique, then the rest in the order drawn.

        Returns:
            list[_EligibleSeedGroup]: The seed groups to keep.

        Raises:
            DatasetConstraintError: If the maximum is too small to keep one seed group of each required type found.
        """
        if self._maximum is None or len(self._eligible) <= self._maximum:
            return self._eligible
        first_by_type: dict[str, _EligibleSeedGroup] = {}
        for eligible in self._eligible:
            if eligible.seed_group_type not in self._required_types:
                continue
            first = first_by_type.get(eligible.seed_group_type)
            if first is None or (eligible.compatible_techniques and not first.compatible_techniques):
                first_by_type[eligible.seed_group_type] = eligible
        if len(first_by_type) > self._maximum:
            raise DatasetConstraintError(
                f"The maximum must be at least {len(first_by_type)}: this scenario needs a seed group of each type: "
                f"{', '.join(name for name in self._required_types if name in first_by_type)}."
            )
        kept = list(first_by_type.values())
        for technique in self._techniques:
            if len(kept) < self._maximum and not any(technique in group.compatible_techniques for group in kept):
                kept.extend([group for group in self._eligible if technique in group.compatible_techniques][:1])
        kept_ids = {id(group) for group in kept}
        rest = [group for group in self._eligible if id(group) not in kept_ids]
        return kept + rest[: self._maximum - len(kept)]

    def _build_result(
        self, *, has_unchecked: bool, datasets_with_objectives: Collection[str]
    ) -> AttackSeedGroupDrawResult:
        """
        Choose the seed groups to keep and report on the draw.

        Args:
            has_unchecked (bool): Whether the datasets hold more matching seed groups than the check limit.
            datasets_with_objectives (Collection[str]): The normalized names of the datasets the keys came from.

        Returns:
            AttackSeedGroupDrawResult: The kept seed groups and the report.
        """
        kept = self._choose_seed_groups_to_keep()
        kept_by_dataset: dict[str, list[AttackSeedGroup]] = {name: [] for name in self._names}
        for group in kept:
            kept_by_dataset[group.dataset_name].append(group.seed_group)
        unused = set(self._techniques).difference(*(group.compatible_techniques for group in kept))
        if unused and len(kept) < len(self._eligible):
            # Once a technique had a seed group, later ones may not have been checked for it.
            compatibility_by_id = self._check_seed_groups(
                {name: groups for name, groups in kept_by_dataset.items() if groups}, uncovered_techniques=unused
            )
            unused.difference_update(*(found.compatible_techniques for found in compatibility_by_id.values()))
        # These can use a seed group that the run can use too, which only the maximum left out.
        left_out = {name for name in unused if any(name in group.compatible_techniques for group in self._eligible)}
        checked_count = self._checked_count_by_dataset.total()

        def get_nothing_checked_reason(name: str) -> str | None:
            if self._checked_count_by_dataset[name]:
                return None
            if has_unchecked or _normalize_dataset_name(name) in datasets_with_objectives:
                return f"has no seed groups among the {checked_count:,} checked"
            filtered = self._query.harm_categories or self._query.data_types
            return "has no objectives that match the filters" if filtered else "has no objectives"

        reasons = self._count_by_skip_reason.most_common()
        shown = reasons if len(reasons) <= _MAX_REPORTED_SKIP_REASONS else reasons[: _MAX_REPORTED_SKIP_REASONS - 1]
        others = sum(count for _, count in reasons[len(shown) :])
        return AttackSeedGroupDrawResult(
            seed_groups_by_dataset=kept_by_dataset,
            any_technique_can_run=any(group.compatible_techniques for group in kept),
            report=SeedGroupDrawReport(
                checked_count=checked_count,
                kept_count=len(kept),
                max_seed_groups=self._maximum if self._maximum is not None else "all",
                reached_check_limit=has_unchecked and self._maximum is not None and len(kept) < self._maximum,
                datasets=[
                    SeedGroupDrawDatasetReport(
                        name=name,
                        checked_count=self._checked_count_by_dataset[name],
                        kept_count=len(kept_by_dataset[name]),
                        nothing_checked_reason=get_nothing_checked_reason(name),
                    )
                    for name in self._names
                ],
                skip_reasons=[
                    *(SeedGroupDrawSkipReason(reason=reason, count=count) for reason, count in shown),
                    *([SeedGroupDrawSkipReason(reason="Other reasons.", count=others)] if others else []),
                ],
                techniques_without_compatible_seed_groups=[
                    name for name in self._techniques if name in unused - left_out
                ],
                techniques_left_out_by_maximum=[name for name in self._techniques if name in left_out],
            ),
        )


def _normalize_dataset_name(name: str | None) -> str:
    """
    Normalize a dataset name the way a SQL Server lookup does, which ignores case and trailing spaces.

    Returns:
        str: The normalized name.
    """
    return (name or "").rstrip().casefold()


def _describe_build_error(error: OSError | ValueError) -> str:
    if isinstance(error, OSError):
        return "It names a prompt file this machine can't read."
    errors = getattr(error, "errors", None)
    detail = errors()[0]["msg"].removeprefix("Value error, ") if callable(errors) else str(error)
    return f"It can't form a seed group: {detail}"
