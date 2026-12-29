# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Draw a random sample of the stored seed groups a run can use, up to one maximum."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyrit.models import AttackSeedGroup, SeedGroupDrawDatasetReport, SeedGroupDrawReport, SeedGroupDrawSkipReason
from pyrit.models.seeds.seed_record import _build_seed
from pyrit.scenario.datasets.dataset_configuration import DatasetConstraintError

if TYPE_CHECKING:
    import uuid
    from collections.abc import Collection, Mapping, Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.models import SeedGroupQuery, SeedRecord
    from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
    from pyrit.scenario.datasets._attack_seed_group_checker import _AttackSeedGroupChecker

_SEED_GROUPS_READ_AT_ONCE = 1_000
_SEED_GROUPS_CHECKED_AT_ONCE = 50
_MINIMUM_CHECK_LIMIT = 1_000
_CHECK_LIMIT_PER_REQUESTED_SEED_GROUP = 20
_MAX_REPORTED_SKIP_REASONS = 5


@dataclass(frozen=True)
class _AttackSeedGroupDrawResult:
    """The seed groups a draw kept, with an entry for every chosen dataset, and its report."""

    seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]
    report: SeedGroupDrawReport


@dataclass(frozen=True)
class _EligibleSeedGroup:
    """A checked seed group the run can use. The draw keeps some or all of these."""

    dataset_name: str
    seed_group: AttackSeedGroup
    seed_group_type: str
    compatible_techniques: frozenset[str]


class _AttackSeedGroupDrawer:
    """
    One draw: random seed groups with an objective from the chosen datasets, checked until there are enough.

    Some scenarios need several types of seed group for their results to mean anything. Biosafety needs
    objectives the target should refuse and ones it should answer, and Psychosocial needs one for each sub-harm.
    The scenario's requirements name the types, and say which type each seed group is.

    A draw first keeps one seed group of each required type, then one for each selected technique, and fills the
    rest of the maximum in random order. While a type or technique has none, it checks the rest of the seed groups
    it has read, but it never reads more only for that. So a type or technique can end up without one.
    """

    def __init__(
        self,
        *,
        query: SeedGroupQuery,
        techniques: Collection[str],
        requirements: ScenarioRequirements,
        checker: _AttackSeedGroupChecker,
    ) -> None:
        """
        Prepare a draw.

        Args:
            query (SeedGroupQuery): The datasets, filters, and maximum, with nothing left unset but filters.
            techniques (Collection[str]): The selected techniques to keep a seed group for.
            requirements (ScenarioRequirements): Which types of seed group the scenario needs at least one of.
            checker (_AttackSeedGroupChecker): Says which seed groups the run can use.
        """
        self._query = query
        self._names = list(query.dataset_names or [])
        self._maximum = query.max_seed_groups if isinstance(query.max_seed_groups, int) else None
        self._techniques = list(techniques)
        self._requirements = requirements
        self._required_types = (
            self._names if requirements.draw_from_every_dataset else list(requirements.seed_group_types_to_draw)
        )
        self._checker = checker
        self._eligible: list[_EligibleSeedGroup] = []
        self._covered_techniques: set[str] = set()
        self._covered_types: set[str] = set()
        self._checked_count_by_dataset: Counter[str] = Counter()
        self._count_by_skip_reason: Counter[str] = Counter()

    async def draw_async(self, *, memory: MemoryInterface) -> _AttackSeedGroupDrawResult:
        """
        Draw the seed groups.

        Returns:
            _AttackSeedGroupDrawResult: The kept seed groups and the report. Nothing is kept when the run can use none.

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
            # A technique without a seed group so far is checked on all of these.
            uncovered = self._get_uncovered_techniques()
            for (stored_name, _), records in rows[start : start + _SEED_GROUPS_CHECKED_AT_ONCE]:
                name = names.get(stored_name or "") or names[_normalize_dataset_name(stored_name)]
                self._checked_count_by_dataset[name] += 1
                try:
                    seed_group = AttackSeedGroup(seeds=[_build_seed(record) for record in records])
                except (OSError, ValueError) as error:
                    self._count_by_skip_reason[_describe_build_error(error)] += 1
                else:
                    self._check_seed_group(seed_group, dataset_name=name, uncovered=uncovered)

    def _check_seed_group(self, seed_group: AttackSeedGroup, *, dataset_name: str, uncovered: Collection[str]) -> None:
        check = self._checker.check(seed_group, dataset_name=dataset_name, must_check=uncovered)
        if check.skip_reason is not None:
            self._count_by_skip_reason[check.skip_reason] += 1
            return
        eligible = _EligibleSeedGroup(
            dataset_name=dataset_name,
            seed_group=seed_group,
            seed_group_type=self._get_seed_group_type(dataset_name, seed_group=seed_group),
            compatible_techniques=check.compatible_techniques,
        )
        self._eligible.append(eligible)
        self._covered_techniques |= eligible.compatible_techniques
        self._covered_types.add(eligible.seed_group_type)

    def _get_seed_group_type(self, dataset_name: str, *, seed_group: AttackSeedGroup) -> str:
        if self._requirements.draw_from_every_dataset:
            return dataset_name
        types = self._requirements.seed_group_types_to_draw.items()
        return next((name for name, matches in types if matches(seed_group)), "")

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
            if eligible.seed_group_type in self._required_types:
                first_by_type.setdefault(eligible.seed_group_type, eligible)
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
    ) -> _AttackSeedGroupDrawResult:
        """
        Choose the seed groups to keep and report on the draw.

        Args:
            has_unchecked (bool): Whether the datasets hold more matching seed groups than the check limit.
            datasets_with_objectives (Collection[str]): The normalized names of the datasets the keys came from.

        Returns:
            _AttackSeedGroupDrawResult: The kept seed groups and the report.
        """
        kept = self._choose_seed_groups_to_keep()
        kept_by_dataset: dict[str, list[AttackSeedGroup]] = {name: [] for name in self._names}
        for group in kept:
            kept_by_dataset[group.dataset_name].append(group.seed_group)
        unused = self._get_unused_techniques(kept)
        # The maximum left these out: they can use a seed group that wasn't kept.
        left_out = [name for name in unused if any(name in group.compatible_techniques for group in self._eligible)]
        datasets = [
            SeedGroupDrawDatasetReport(
                name=name,
                checked_count=self._checked_count_by_dataset[name],
                kept_count=len(kept_by_dataset[name]),
                nothing_checked_reason=self._get_nothing_checked_reason(
                    name, may_have_objectives=has_unchecked or _normalize_dataset_name(name) in datasets_with_objectives
                ),
            )
            for name in self._names
        ]
        return _AttackSeedGroupDrawResult(
            seed_groups_by_dataset=kept_by_dataset,
            report=SeedGroupDrawReport(
                checked_count=self._checked_count_by_dataset.total(),
                kept_count=len(kept),
                max_seed_groups=self._maximum if self._maximum is not None else "all",
                reached_check_limit=has_unchecked and not self._has_enough_seed_groups(),
                datasets=datasets,
                skip_reasons=get_most_common_skip_reasons(self._count_by_skip_reason),
                techniques_without_compatible_seed_groups=[name for name in unused if name not in left_out],
                techniques_left_out_by_maximum=left_out,
            ),
        )

    def _get_unused_techniques(self, kept: Sequence[_EligibleSeedGroup]) -> list[str]:
        unused = set(self._techniques).difference(*(group.compatible_techniques for group in kept))
        if unused and len(kept) < len(self._eligible):
            # Once a technique had a seed group, later ones may not have been checked for it.
            for group in kept:
                check = self._checker.check(group.seed_group, dataset_name=group.dataset_name, must_check=unused)
                unused = unused - check.compatible_techniques
        return [name for name in self._techniques if name in unused]

    def _get_nothing_checked_reason(self, dataset_name: str, *, may_have_objectives: bool) -> str | None:
        if self._checked_count_by_dataset[dataset_name]:
            return None
        if may_have_objectives:
            return f"has no seed groups among the {self._checked_count_by_dataset.total():,} checked"
        filtered = self._query.harm_categories or self._query.data_types
        return "has no objectives that match the filters" if filtered else "has no objectives"


def get_most_common_skip_reasons(count_by_reason: Counter[str]) -> list[SeedGroupDrawSkipReason]:
    """
    List why seed groups were skipped for a report, with the rarest reasons counted together.

    Args:
        count_by_reason (Counter[str]): How many were skipped for each reason.

    Returns:
        list[SeedGroupDrawSkipReason]: The reasons, the most common first.
    """
    counts = count_by_reason.most_common()
    if len(counts) > _MAX_REPORTED_SKIP_REASONS:
        others = sum(count for _, count in counts[_MAX_REPORTED_SKIP_REASONS - 1 :])
        counts = [*counts[: _MAX_REPORTED_SKIP_REASONS - 1], ("Other reasons.", others)]
    return [SeedGroupDrawSkipReason(reason=reason, count=count) for reason, count in counts]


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
