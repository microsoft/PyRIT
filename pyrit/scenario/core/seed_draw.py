# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Draw a random sample of the stored seed groups a run can use, up to one maximum."""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from pyrit.models import AttackSeedGroup, SeedDrawDataset, SeedDrawReport, SeedDrawSkip
from pyrit.models.seeds.seed_record import _build_seed
from pyrit.scenario.core.dataset_configuration import DatasetConstraintError

if TYPE_CHECKING:
    import uuid
    from collections.abc import Callable, Collection, Mapping, Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.models import SeedQuery, SeedRecord

_BATCH_SIZE = 1_000
_CHECKED_TOGETHER = 50
_MINIMUM_CHECK_LIMIT = 1_000
_CHECKED_PER_SEED_GROUP = 20
_MAX_REPORTED_REASONS = 5


@dataclass(frozen=True)
class SeedGroupFit:
    """The selected techniques known to be able to use a seed group, or why the run can't use it."""

    techniques: frozenset[str] = frozenset()
    reason: str | None = None


@dataclass(frozen=True)
class SeedDraw:
    """
    The seed groups a draw kept, with an entry for every chosen dataset, and its report.

    ``technique_can_run`` says whether a selected technique can use one of them.
    """

    seed_groups_by_dataset: dict[str, list[AttackSeedGroup]]
    report: SeedDrawReport
    technique_can_run: bool


@dataclass(frozen=True)
class _Candidate:
    dataset_name: str
    group: AttackSeedGroup
    kind: str
    techniques: frozenset[str]


class CheckFit(Protocol):
    """Check seed groups, keyed by dataset, and return each one's fit by object ID."""

    def __call__(
        self, population: dict[str, list[AttackSeedGroup]], *, open_techniques: Collection[str]
    ) -> Mapping[int, SeedGroupFit]:
        """Check the seed groups."""
        ...


class SeedGroupDrawer:
    """
    One draw: random seed groups with an objective from the chosen datasets, checked until there are enough.

    A draw keeps a seat for each kind of seed group the scenario needs, then for each selected technique, and
    fills what is left in random order. It reads on to the end of a batch to fill a seat, but never reads
    another batch only for that, so a seat can stay empty.
    """

    def __init__(
        self,
        *,
        query: SeedQuery,
        techniques: Collection[str],
        kinds: Sequence[str],
        get_kind: Callable[[str, AttackSeedGroup], str],
        check_fit: CheckFit,
    ) -> None:
        """
        Prepare a draw.

        Args:
            query (SeedQuery): The datasets, filters, and maximum, with nothing left unset but filters.
            techniques (Collection[str]): The selected techniques to keep a seat for.
            kinds (Sequence[str]): The kinds of seed group to keep a seat for.
            get_kind (Callable[[str, AttackSeedGroup], str]): Names the kind of a seed group from a dataset.
            check_fit (CheckFit): Checks seed groups, keyed by dataset. Returns each one's fit by object ID. It must
                check the techniques it is given on every seed group, and may stop at the first one that
                fits for the others.
        """
        self._query = query
        self._names = list(query.dataset_names or [])
        self._maximum = query.max_total if isinstance(query.max_total, int) else None
        self._techniques = list(techniques)
        self._kinds = list(kinds)
        self._get_kind = get_kind
        self._check_fit = check_fit
        self._candidates: list[_Candidate] = []
        self._seated_techniques: set[str] = set()
        self._seated_kinds: set[str] = set()
        self._checked: Counter[str] = Counter()
        self._skipped: Counter[str] = Counter()

    async def draw_async(self, *, memory: MemoryInterface) -> SeedDraw:
        """
        Draw the seed groups.

        Returns:
            SeedDraw: The kept seed groups and the report. Nothing is kept when nothing fits.

        Raises:
            DatasetConstraintError: If the maximum is smaller than the number of kinds found.
            MemoryDataException: If a stored seed is damaged.
        """
        limit = (
            max(_MINIMUM_CHECK_LIMIT, _CHECKED_PER_SEED_GROUP * self._maximum) if self._maximum is not None else None
        )
        keys = await memory.draw_seed_group_keys_async(
            dataset_names=self._names,
            data_types=self._query.data_types or None,
            harm_categories=self._query.harm_categories or None,
            limit=limit + 1 if limit is not None else None,
        )
        limited = limit is not None and len(keys) > limit
        keys = keys[:limit]
        for start in range(0, len(keys), _BATCH_SIZE):
            members = await memory.get_seed_group_members_by_keys_async(keys=keys[start : start + _BATCH_SIZE])
            # Building and checking seed groups takes a while; keep it off the event loop.
            await asyncio.to_thread(self._check_batch, members)
            if self._has_enough():
                break
        with_objectives = {_normalize_name(name) for name, _ in keys}
        return await asyncio.to_thread(self._finish, limited=limited, with_objectives=with_objectives)

    def _has_enough(self) -> bool:
        return self._maximum is not None and len(self._candidates) >= self._maximum

    def _get_open_techniques(self) -> list[str]:
        return [technique for technique in self._techniques if technique not in self._seated_techniques]

    def _has_open_seat(self) -> bool:
        return any(kind not in self._seated_kinds for kind in self._kinds) or bool(self._get_open_techniques())

    def _check_batch(self, members: Mapping[tuple[str | None, uuid.UUID], list[SeedRecord]]) -> None:
        names = {_normalize_name(name): name for name in self._names} | {name: name for name in self._names}
        rows = list(members.items())
        for start in range(0, len(rows), _CHECKED_TOGETHER):
            if self._has_enough() and not self._has_open_seat():
                return
            built: list[tuple[str, AttackSeedGroup]] = []
            for (stored_name, _), records in rows[start : start + _CHECKED_TOGETHER]:
                name = names.get(stored_name or "") or names[_normalize_name(stored_name)]
                self._checked[name] += 1
                try:
                    built.append((name, AttackSeedGroup(seeds=[_build_seed(record) for record in records])))
                except (OSError, ValueError) as error:
                    self._skipped[_describe_build_error(error)] += 1
            population: dict[str, list[AttackSeedGroup]] = {}
            for name, group in built:
                population.setdefault(name, []).append(group)
            fits = self._check_fit(population, open_techniques=self._get_open_techniques())
            for name, group in built:
                fit = fits[id(group)]
                if fit.reason is not None:
                    self._skipped[fit.reason] += 1
                    continue
                kind = self._get_kind(name, group)
                self._candidates.append(
                    _Candidate(dataset_name=name, group=group, kind=kind, techniques=fit.techniques)
                )
                self._seated_techniques |= fit.techniques
                # A kind's seat prefers a seed group a technique can use to one only the baseline can.
                if fit.techniques or not self._techniques:
                    self._seated_kinds.add(kind)

    def _choose(self) -> list[_Candidate]:
        """
        Fill the seats, then the rest of the maximum in the order drawn.

        Returns:
            list[_Candidate]: The seed groups to keep.

        Raises:
            DatasetConstraintError: If the maximum is smaller than the number of kinds found.
        """
        if self._maximum is None or len(self._candidates) <= self._maximum:
            return self._candidates
        by_kind: dict[str, _Candidate] = {}
        for candidate in self._candidates:
            seated = by_kind.get(candidate.kind)
            if candidate.kind in self._kinds and (seated is None or (candidate.techniques and not seated.techniques)):
                by_kind[candidate.kind] = candidate
        if len(by_kind) > self._maximum:
            raise DatasetConstraintError(
                f"max_total must be at least {len(by_kind)}: this scenario needs a seed group for each of "
                f"{', '.join(kind for kind in self._kinds if kind in by_kind)}."
            )
        chosen = list(by_kind.values())
        for technique in self._techniques:
            if len(chosen) < self._maximum and not any(technique in candidate.techniques for candidate in chosen):
                chosen.extend([c for c in self._candidates if technique in c.techniques][:1])
        chosen_ids = {id(candidate) for candidate in chosen}
        rest = [candidate for candidate in self._candidates if id(candidate) not in chosen_ids]
        return chosen + rest[: self._maximum - len(chosen)]

    def _finish(self, *, limited: bool, with_objectives: Collection[str]) -> SeedDraw:
        chosen = self._choose()
        kept: dict[str, list[AttackSeedGroup]] = {name: [] for name in self._names}
        for candidate in chosen:
            kept[candidate.dataset_name].append(candidate.group)
        unused = set(self._techniques).difference(*(candidate.techniques for candidate in chosen))
        if unused and len(chosen) < len(self._candidates):
            # Once a technique had a seat, later seed groups may not have been checked for it.
            fits = self._check_fit({name: groups for name, groups in kept.items() if groups}, open_techniques=unused)
            unused.difference_update(*(fit.techniques for fit in fits.values()))
        # These can use a seed group that fits the run, which only the maximum left out.
        left_out = {name for name in unused if any(name in candidate.techniques for candidate in self._candidates)}
        checked = self._checked.total()

        def describe(name: str) -> str | None:
            if self._checked[name]:
                return None
            if limited or _normalize_name(name) in with_objectives:
                return f"none among the {checked:,} checked"
            filtered = self._query.harm_categories or self._query.data_types
            return "has no objectives that match the filters" if filtered else "has no objectives"

        reasons = self._skipped.most_common()
        shown = reasons if len(reasons) <= _MAX_REPORTED_REASONS else reasons[: _MAX_REPORTED_REASONS - 1]
        others = sum(count for _, count in reasons[len(shown) :])
        return SeedDraw(
            seed_groups_by_dataset=kept,
            technique_can_run=any(candidate.techniques for candidate in chosen),
            report=SeedDrawReport(
                checked=checked,
                kept=len(chosen),
                max_total=self._maximum if self._maximum is not None else "all",
                stopped_early=limited and self._maximum is not None and len(chosen) < self._maximum,
                datasets=[
                    SeedDrawDataset(name=name, checked=self._checked[name], kept=len(kept[name]), note=describe(name))
                    for name in self._names
                ],
                skipped=[
                    *(SeedDrawSkip(reason=reason, count=count) for reason, count in shown),
                    *([SeedDrawSkip(reason="Other reasons.", count=others)] if others else []),
                ],
                techniques_without_seed_groups=[name for name in self._techniques if name in unused - left_out],
                techniques_left_out=[name for name in self._techniques if name in left_out],
            ),
        )


def _normalize_name(name: str | None) -> str:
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
