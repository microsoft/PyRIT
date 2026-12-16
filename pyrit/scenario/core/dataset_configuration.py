# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Dataset configuration for scenarios.

``DatasetConfiguration`` is the object a scenario uses to say "where do my seeds come
from." ``DatasetAttackConfiguration`` -- the configuration most scenarios use -- groups
the resolved seeds into ``AttackSeedGroup`` s (each carrying exactly one objective plus
optional prompts).

Constraints are expressed through a single mechanism: ``validators``. Each validator is a
``Callable[[ResolvedDataset], None]`` that raises ``DatasetConstraintError`` on violation.
Validators run against the fully resolved dataset (before source or total sampling),
so they describe the dataset itself, not the sampled subset. The ``ResolvedDataset`` they
receive also carries the ``DatasetSourceKind`` (inline vs from memory) and the contributing
``dataset_names``, which lets a scenario require or forbid inline seeds -- useful for CLI
flags such as ``--objectives`` -- restrict which datasets it will resolve from, or require a
particular seed type (e.g. ``require_seed_type(SeedObjective)``).

Memory is the source of truth. ``prepare_async`` checks all sources before loading missing
datasets or explicitly refreshing them from configured or registered providers, or from the
settings their prompt generation recorded. Read methods
never fetch or write. Selection applies each source's limit before the combined ``max_total``
limit. Inline configurations never touch memory.
"""

from __future__ import annotations

import asyncio
import copy
import logging
import random
import uuid
from collections import Counter
from contextlib import AbstractContextManager, AsyncExitStack, asynccontextmanager, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from functools import cached_property
from typing import TYPE_CHECKING, Any, Literal, Protocol, Self, TypeVar, cast

from pyrit.common import print_deprecation_message
from pyrit.memory import CentralMemory
from pyrit.models import (
    AllAvailableDatasetSize,
    AttackSeedGroup,
    BoundedDatasetSize,
    DatasetExampleReference,
    DatasetExampleSelectionError,
    DatasetFetchPolicy,
    IndeterminateDatasetSize,
    ScenarioDatasetSizeEstimate,
    Seed,
    SeedDataset,
    SeedGroup,
    SeedObjective,
    SeedPrompt,
    SeedRecord,
    SeedSimulatedConversation,
    group_seeds_into_attack_groups,
    scenario_dataset_size_from_limit,
)
from pyrit.models.dataset_limit import DatasetLimit, ResolvedDatasetLimit, normalize_dataset_limit
from pyrit.models.seeds.seed_record import _build_seed, _reject_objective_only_fields, _simulated_conversation_config

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Callable, Generator, Mapping, Sequence

    from pyrit.datasets import SeedDatasetProvider
    from pyrit.memory import MemoryInterface
    from pyrit.memory.memory_interface import PreparedSeedBatch
    from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.technique_requirements import _SelectedExample
    from pyrit.score import ScorerRequirements

logger = logging.getLogger(__name__)

# Dataset-name label that inline ``seeds`` / ``seed_groups`` carry in by-dataset views, since
# they have no real dataset name. Inline and named sources are mutually exclusive, so this
# never collides with a configured dataset name.
INLINE_DATASET_NAME = "inline"

# Internal helper TypeVar for size-capping any homogeneous list.
_ItemT = TypeVar("_ItemT")

_candidate_populations: ContextVar[dict[str, list[Seed[Any]]] | None] = ContextVar(
    "dataset_candidate_populations", default=None
)

# Set while PyRIT copies settings it didn't receive from the caller, such as an API request or a
# configuration the caller already built, so deprecated fetch settings warn only where they're passed.
_quiet_fetch_deprecation: ContextVar[bool] = ContextVar("quiet_fetch_deprecation", default=False)


@contextmanager
def _without_fetch_deprecation() -> Generator[None, None, None]:
    token = _quiet_fetch_deprecation.set(True)
    try:
        yield
    finally:
        _quiet_fetch_deprecation.reset(token)


def _warn_if_fetch_never(fetch: object) -> None:
    if fetch is DatasetFetchPolicy.NEVER and not _quiet_fetch_deprecation.get():
        print_deprecation_message(
            old_item="DatasetFetchPolicy.NEVER", new_item="DatasetFetchPolicy.IF_MISSING", removed_in="1.4.0"
        )


@dataclass
class _DatasetWriter:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    users: int = 0


# Writers keyed by event loop, memory instance and dataset name. An entry lives only while it has users,
# and its lock is only ever awaited on the loop in its key.
_dataset_writers: dict[tuple[int, int, str], _DatasetWriter] = {}


@dataclass(frozen=True)
class _PreparationPlan:
    """What preparing one configuration fetches, and which stored generated datasets it generates again or keeps."""

    policies: dict[str, DatasetFetchPolicy] = field(default_factory=dict)
    providers: dict[str, SeedDatasetProvider] = field(default_factory=dict)
    regenerated: frozenset[str] = frozenset()
    not_regenerated: dict[str, str] = field(default_factory=dict)

    @property
    def kept(self) -> list[str]:
        """The stored datasets that ``ALWAYS`` keeps, because nothing refreshes them."""
        # Planning rejects a missing dataset without a provider, so an unplanned ALWAYS dataset is a stored copy.
        return [
            name
            for name, policy in self.policies.items()
            if policy is DatasetFetchPolicy.ALWAYS and name not in self.providers
        ]


def _warn_about_kept_copies(*, plans: Sequence[_PreparationPlan]) -> None:
    not_regenerated = {name: reason for plan in plans for name, reason in plan.not_regenerated.items()}
    for name, reason in not_regenerated.items():
        logger.warning("Dataset '%s' can't be generated again, so it keeps its stored copy: %s", name, reason)
    kept = [name for plan in plans for name in plan.kept if name not in not_regenerated]
    if kept:
        logger.warning(
            "Datasets %s have no provider and can't be generated again, so they keep their stored copies.", kept
        )


def _describe_regeneration_failure(*, name: str, error: Exception) -> str:
    # The generator's own message rarely names the dataset or the failure that started it.
    root: BaseException = error
    while root.__cause__ is not None:
        root = root.__cause__
    cause = f" Cause: {type(root).__name__}: {root}" if root is not error else ""
    return f"Generating dataset '{name}' again failed: {str(error) or type(error).__name__}{cause}"


@asynccontextmanager
async def _dataset_writer_async(*, memory: MemoryInterface, name: str) -> AsyncGenerator[None, None]:
    """
    Hold the right to load or refresh one dataset in one memory, within this event loop.

    The key leaves out the provider, so two providers configured for the same name never write it
    at once. Holding a writer doesn't share data: each holder rechecks memory and fetches for itself.

    Args:
        memory (MemoryInterface): The memory the dataset is written to.
        name (str): The dataset name.

    Yields:
        None: While this caller is the only writer of the dataset.
    """
    key = (id(asyncio.get_running_loop()), id(memory), name)
    writer = _dataset_writers.setdefault(key, _DatasetWriter())
    writer.users += 1
    try:
        async with writer.lock:
            yield
    finally:
        writer.users -= 1
        if not writer.users:
            del _dataset_writers[key]


def _check_shared_names(configurations: Sequence[DatasetConfiguration]) -> None:
    # Candidates are keyed by name, so a shared name would validate one batch and commit both.
    counts = Counter(name for config in configurations for name in dict.fromkeys(config.dataset_names))
    shared = sorted(name for name, count in counts.items() if count > 1)
    if shared:
        raise DatasetConstraintError(
            f"Datasets {shared} are named by more than one configuration prepared together, such as "
            "required data and the population. List each dataset in one place."
        )


async def check_configurations_async(*, configurations: Sequence[DatasetConfiguration]) -> None:
    """
    Run the checks ``prepare_configurations_async`` makes before fetching, without fetching or writing.

    A run saved before its datasets are prepared uses this to reject sources that can never load, such as a
    missing dataset with fetch ``never`` or one without a provider, before the run is stored.

    Args:
        configurations (Sequence[DatasetConfiguration]): The configurations that will be prepared together.

    Raises:
        DatasetConstraintError: If a dataset is named by more than one configuration, or a source cannot
            be fetched.
    """
    _check_shared_names(configurations)
    for config in configurations:
        await config._plan_preparation_async(fetch=None)


async def prepare_configurations_async(
    *,
    configurations: Sequence[DatasetConfiguration],
    fetch: DatasetFetchPolicy | None = None,
    validate_assembly: Callable[[], Awaitable[object]] | None = None,
) -> None:
    """
    Load or refresh several configurations' datasets as one batch.

    Every source is checked and fetched before anything is written. When any dataset is refreshed,
    each configuration that fetched data and then ``validate_assembly`` run while all fetched
    candidates are visible to reads, so a rejected refresh leaves every stored dataset unchanged.

    Loads and refreshes of the same dataset in the same memory take turns. A caller that waited
    skips a missing dataset another caller stored meanwhile, and still refreshes one it fetches
    with ``always``.

    Args:
        configurations (Sequence[DatasetConfiguration]): The configurations to prepare together.
        fetch (DatasetFetchPolicy | None): Optional policy for this operation only. ``NEVER`` is deprecated.
        validate_assembly (Callable[[], Awaitable[object]] | None): A check over everything the
            configurations build together, such as a scenario's full assembly.

    Raises:
        DatasetConstraintError: If a dataset is named by more than one configuration, a source cannot
            be fetched, or the candidates fail validation.
        DatasetFetchError: If a provider fails to fetch a dataset.
    """
    _warn_if_fetch_never(fetch)
    _check_shared_names(configurations)
    plans = [(config, await config._plan_preparation_async(fetch=fetch)) for config in configurations]
    _warn_about_kept_copies(plans=[plan for _, plan in plans])
    writers = {(id(config._memory), name): config._memory for config, plan in plans for name in plan.providers}
    async with AsyncExitStack() as held:
        # One acquisition order keeps preparations that share datasets from waiting on each other.
        for key in sorted(writers):
            await held.enter_async_context(_dataset_writer_async(memory=writers[key], name=key[1]))
        fetches = [(config, await config._fetch_planned_async(plan=plan), plan.policies) for config, plan in plans]
        if not any(policies[name] is DatasetFetchPolicy.ALWAYS for _, fetched, policies in fetches for name in fetched):
            for config, fetched, _ in fetches:
                for dataset in fetched.values():
                    await config._memory.add_seed_datasets_to_memory_async(
                        datasets=[dataset], added_by="DatasetConfiguration"
                    )
            return
        prepared: list[tuple[DatasetConfiguration, dict[str, PreparedSeedBatch], dict[str, DatasetFetchPolicy]]] = []
        for config, fetched, policies in fetches:
            batches = {
                name: await config._memory.prepare_seed_batch_async(
                    seeds=dataset.seeds, added_by="DatasetConfiguration"
                )
                for name, dataset in fetched.items()
            }
            prepared.append((config, batches, policies))
        candidates = {name: batch.seeds for _, batches, _ in prepared for name, batch in batches.items()}
        token = _candidate_populations.set(candidates)
        try:
            for config, batches, _ in prepared:
                if batches:
                    await config.with_overrides()._validate_candidate_population_async()
            if validate_assembly is not None:
                await validate_assembly()
        finally:
            _candidate_populations.reset(token)
        for config, batches, policies in prepared:
            for name, batch in batches.items():
                if policies[name] is DatasetFetchPolicy.ALWAYS:
                    await config._memory.replace_prepared_seed_batch_async(dataset_name=name, batch=batch)
                else:
                    await config._memory.add_prepared_seed_batch_async(batch)


class _Unset(Enum):
    VALUE = "unset"


def _resolve_limit(*, name: str, value: DatasetLimit | _Unset, default: ResolvedDatasetLimit) -> ResolvedDatasetLimit:
    try:
        limit = normalize_dataset_limit(None if isinstance(value, _Unset) else value)
    except ValueError as exc:
        raise DatasetConstraintError(f"'{name}': {exc}") from exc
    return default if limit == "default" else limit


def _deprecated_argument(*, old: str, new: str) -> None:
    print_deprecation_message(
        old_item=f"DatasetConfiguration({old})",
        new_item=f"DatasetConfiguration({new})",
        removed_in="1.4.0",
    )


@dataclass(frozen=True, kw_only=True)
class DatasetSource:
    """
    A named dataset, with an optional provider, selection limit, fetch policy, and scorer needs.

    A configured provider must use the source name. Preparation keeps stored data unless
    the effective fetch policy explicitly requests a refresh. ``fetch`` is deprecated: set the
    policy on the configuration instead.
    Generation count and selection limits are independent. Use one writer per dataset
    name: concurrent runs can otherwise generate and store different batches.

    ``scorer_requirements`` states what this dataset needs judged, such as the evaluation
    its objectives promise. Scenarios that set ``SUPPORTS_OBJECTIVE_SCORER_POOL``, and
    Psychosocial, select or check an objective scorer that meets it; other scenarios reject a
    source that declares it.
    Overrides of the same source keep it.
    """

    name: str
    max_size: DatasetLimit = "default"
    fetch: DatasetFetchPolicy | None = None
    provider: SeedDatasetProvider | None = None
    scorer_requirements: ScorerRequirements | None = None

    def __post_init__(self) -> None:
        """
        Validate source options without reading memory or fetching data.

        Raises:
            DatasetConstraintError: If the name, limit, policy, or provider is invalid.
        """
        if not isinstance(self.name, str) or not self.name.strip():
            raise DatasetConstraintError("Dataset source names must be non-empty strings.")
        try:
            object.__setattr__(self, "max_size", normalize_dataset_limit(self.max_size))
        except ValueError as exc:
            raise DatasetConstraintError(f"'max_size': {exc}") from exc
        if self.fetch is not None and not isinstance(self.fetch, DatasetFetchPolicy):
            raise DatasetConstraintError("'fetch' must be a DatasetFetchPolicy.")
        if self.fetch is not None and not _quiet_fetch_deprecation.get():
            print_deprecation_message(
                old_item="DatasetSource(fetch=...)", new_item="DatasetConfiguration(fetch=...)", removed_in="1.4.0"
            )
            _warn_if_fetch_never(self.fetch)
        if self.scorer_requirements is not None:
            from pyrit.score import ScorerRequirements

            if not isinstance(self.scorer_requirements, ScorerRequirements):
                raise DatasetConstraintError("'scorer_requirements' must be ScorerRequirements.")
        self._validate_provider()

    def _validate_provider(self) -> None:
        if self.provider is None:
            return
        from pyrit.datasets import SeedDatasetProvider

        if not isinstance(self.provider, SeedDatasetProvider):
            raise DatasetConstraintError("'provider' must be a SeedDatasetProvider instance.")
        if self.provider.dataset_name != self.name:
            raise DatasetConstraintError(f"Provider dataset name must match source '{self.name}'.")


class DatasetSourceKind(Enum):
    """
    How a ``DatasetConfiguration``'s seeds were sourced.

    Only two cases matter to validators: seeds supplied inline by the caller, versus
    seeds loaded from memory by dataset name (prepared explicitly before reading).
    This lets a constraint require or forbid inline data -- e.g. a CLI
    ``--objectives`` flag that must be passed inline rather than via a named dataset.
    """

    INLINE = "inline"
    MEMORY = "memory"


@dataclass(frozen=True)
class ResolvedDataset:
    """
    The fully resolved seeds plus the source they came from.

    Passed to every validator so a constraint can inspect the seeds, how they were
    supplied (inline vs named dataset), and which dataset names contributed.

    Args:
        seeds (Sequence[Seed]): The resolved seeds before sampling.
        source_kind (DatasetSourceKind): How the configuration was sourced.
        dataset_names (tuple[str, ...]): The configured dataset names that contributed
            seeds, in configuration order. Empty for inline ``seeds`` / ``seed_groups``.
    """

    seeds: Sequence[Seed[Any]]
    source_kind: DatasetSourceKind
    dataset_names: tuple[str, ...] = ()

    @property
    def is_inline(self) -> bool:
        """
        Whether the seeds were supplied inline (not loaded from a named dataset).

        Returns:
            bool: True for inline ``seeds=`` / ``seed_groups=`` sources.
        """
        return self.source_kind is DatasetSourceKind.INLINE


class DatasetConstraintError(ValueError):
    """
    Raised when a resolved dataset does not satisfy a configuration's constraints.

    Subclasses ``ValueError`` so existing ``except ValueError`` handlers keep working,
    while letting the CLI/backend present a friendly "dataset X doesn't satisfy
    scenario Y's requirements" message.
    """


class MissingDatasetError(DatasetConstraintError):
    """Raised when a dataset read finds no seeds in memory, naming that dataset."""

    def __init__(self, message: str, *, dataset_name: str) -> None:
        """
        Initialize the error.

        Args:
            message (str): The error message.
            dataset_name (str): The dataset that has no seeds in memory.
        """
        super().__init__(message)
        self.dataset_name = dataset_name


class DatasetFetchError(RuntimeError):
    """Raised when a dataset's provider fails to fetch it, naming that dataset; the provider's error is the cause."""

    def __init__(self, message: str, *, dataset_name: str) -> None:
        """
        Initialize the error.

        Args:
            message (str): The error message.
            dataset_name (str): The dataset the provider failed to fetch.
        """
        super().__init__(message)
        self.dataset_name = dataset_name


def require_nonempty() -> Callable[[ResolvedDataset], None]:
    """
    Build a validator that raises when a resolved dataset is empty.

    Returns:
        Callable[[ResolvedDataset], None]: A validator usable in ``validators=[...]``.
    """

    def _validate(resolved: ResolvedDataset) -> None:
        if not resolved.seeds:
            raise DatasetConstraintError("Resolved dataset is empty.")

    return _validate


def require_min_size(minimum: int) -> Callable[[ResolvedDataset], None]:
    """
    Build a validator that raises when a resolved dataset has fewer than ``minimum`` items.

    Args:
        minimum (int): The minimum acceptable number of items.

    Returns:
        Callable[[ResolvedDataset], None]: A validator usable in ``validators=[...]``.
    """

    def _validate(resolved: ResolvedDataset) -> None:
        if len(resolved.seeds) < minimum:
            raise DatasetConstraintError(
                f"Resolved dataset has {len(resolved.seeds)} item(s); require at least {minimum}."
            )

    return _validate


def require_harm_categories(required: set[str]) -> Callable[[ResolvedDataset], None]:
    """
    Build a validator that requires every resolved item to carry all of ``required`` harm categories.

    Args:
        required (set[str]): Harm categories every item must include.

    Returns:
        Callable[[ResolvedDataset], None]: A validator usable in ``validators=[...]``.
    """

    def _validate(resolved: ResolvedDataset) -> None:
        for item in resolved.seeds:
            categories = set(getattr(item, "harm_categories", None) or [])
            missing = required - categories
            if missing:
                raise DatasetConstraintError(f"Resolved item is missing required harm categories: {sorted(missing)}.")

    return _validate


def require_seed_type(seed_type: type[Seed[Any]]) -> Callable[[ResolvedDataset], None]:
    """
    Build a validator that requires every resolved seed to be an instance of ``seed_type``.

    Args:
        seed_type (type[Seed]): The seed type every resolved seed must be.

    Returns:
        Callable[[ResolvedDataset], None]: A validator usable in ``validators=[...]``.
    """

    def _validate(resolved: ResolvedDataset) -> None:
        wrong = {type(seed).__name__ for seed in resolved.seeds if not isinstance(seed, seed_type)}
        if wrong:
            raise DatasetConstraintError(f"Expected all seeds to be {seed_type.__name__}; found {sorted(wrong)}.")

    return _validate


def require_inline_seeds() -> Callable[[ResolvedDataset], None]:
    """
    Build a validator that requires the dataset to be supplied inline.

    Use when a scenario must receive seeds directly (e.g. CLI ``--objectives``) rather
    than via a named dataset.

    Returns:
        Callable[[ResolvedDataset], None]: A validator usable in ``validators=[...]``.
    """

    def _validate(resolved: ResolvedDataset) -> None:
        if not resolved.is_inline:
            raise DatasetConstraintError(
                "This configuration requires inline seeds (pass 'seeds' or 'seed_groups'), not a named dataset."
            )

    return _validate


def forbid_inline_seeds() -> Callable[[ResolvedDataset], None]:
    """
    Build a validator that forbids inline seeds (the dataset must come from named datasets).

    Use when a scenario must resolve from memory/providers and inline seeds would bypass
    expected curation.

    Returns:
        Callable[[ResolvedDataset], None]: A validator usable in ``validators=[...]``.
    """

    def _validate(resolved: ResolvedDataset) -> None:
        if resolved.is_inline:
            raise DatasetConstraintError("This configuration does not allow inline seeds; use 'dataset_names' instead.")

    return _validate


def restrict_dataset_names(allowed: set[str]) -> Callable[[ResolvedDataset], None]:
    """
    Build a validator that requires every contributing dataset name to be in ``allowed``.

    Use when a scenario only knows how to handle a fixed set of datasets -- for example,
    one that pairs techniques with specific datasets -- so a caller-supplied
    ``--dataset-names`` outside that set is rejected loudly. Inline seeds carry no dataset
    name and therefore pass; compose with ``forbid_inline_seeds`` to also require named
    datasets.

    Args:
        allowed (set[str]): The dataset names the configuration may resolve from.

    Returns:
        Callable[[ResolvedDataset], None]: A validator usable in ``validators=[...]``.
    """

    def _validate(resolved: ResolvedDataset) -> None:
        disallowed = sorted(set(resolved.dataset_names) - allowed)
        if disallowed:
            raise DatasetConstraintError(
                f"Datasets {disallowed} are not allowed for this configuration; "
                f"permitted datasets are {sorted(allowed)}."
            )

    return _validate


class DatasetConfiguration:
    """
    Configuration describing where a scenario's seeds come from.

    This base class separates preparation from read-only resolution and validation.
    ``DatasetAttackConfiguration`` is the concrete subclass most scenarios use; it groups
    the resolved seeds into ``AttackSeedGroup`` s. A configuration draws from exactly one
    source:

    - ``seeds`` -- an explicit, inline list of seeds (never touches memory).
    - ``seed_groups`` -- explicit, inline seed groups (never touches memory).
    - ``sources`` -- named datasets read from memory after explicit preparation.

    Constraints are expressed through a single mechanism -- ``validators`` -- so there is
    one place to look. Customize behavior through small seams without re-implementing
    sampling/fetching:

    - ``_default_validators`` -- validators a subclass always applies (e.g. a seed-type
      check). The preferred way to enforce a constraint type-wide.
    - ``_collect_seeds_for_dataset_async`` -- the per-dataset memory query (override for
      richer filters).
    """

    def __init__(
        self,
        *,
        seeds: Sequence[Seed[Any]] | None = None,
        seed_groups: list[SeedGroup] | None = None,
        sources: Sequence[DatasetSource] | None = None,
        max_per_dataset: DatasetLimit = "default",
        max_total: DatasetLimit | _Unset = _Unset.VALUE,
        fetch: DatasetFetchPolicy | _Unset = _Unset.VALUE,
        dataset_names: list[str] | None = None,
        max_dataset_size: DatasetLimit | _Unset = _Unset.VALUE,
        filters: dict[str, list[str]] | None = None,
        validators: Sequence[Callable[[ResolvedDataset], None]] | None = None,
        auto_fetch: bool | _Unset = _Unset.VALUE,
    ) -> None:
        """
        Initialize a DatasetConfiguration.

        Args:
            seeds (Sequence[Seed] | None): Explicit, inline seeds (never touches memory).
            seed_groups (list[SeedGroup] | None): Explicit, inline seed groups (never
                touches memory). ``DatasetAttackConfiguration`` samples inline seeds and seed
                groups like any population (``max_total`` defaults to 5); to run exactly the
                seed groups you pass, use ``ExactExampleDatasetConfiguration``.
            sources (Sequence[DatasetSource] | None): Named datasets to prepare and read.
            max_per_dataset (DatasetLimit): Source cap. None, empty, and "default" use the default;
                "all" removes the cap.
            max_total (DatasetLimit | _Unset): Combined cap, with the same default/all semantics.
            fetch (DatasetFetchPolicy | _Unset): Preparation policy; defaults to IF_MISSING. ALWAYS refreshes
                every source that has a configured or registered provider and keeps the stored copy of one
                without. NEVER is deprecated.
            dataset_names (list[str] | None): Deprecated alias for sources.
            max_dataset_size (DatasetLimit | _Unset): Deprecated alias for max_total.
            filters (dict[str, list[str]] | None): Filters passed to ``MemoryInterface.get_seeds``
                when resolving named datasets (e.g. ``{"harm_categories": ["cyber"]}``).
                Applied before sampling; ignored for inline seeds.
            validators (Sequence[Callable[[ResolvedDataset], None]] | None): Constraint
                callbacks run against the resolved dataset; each raises on violation. These
                are appended to the subclass's ``_default_validators``.
            auto_fetch (bool | _Unset): Deprecated preparation-policy alias.

        Raises:
            ValueError: If source definitions or aliases conflict, or selection options are invalid.
        """
        if sum(src is not None for src in (seeds, seed_groups, sources, dataset_names)) > 1:
            raise ValueError("Only one of 'seeds', 'seed_groups', 'sources', or 'dataset_names' can be set.")
        if dataset_names is not None:
            _deprecated_argument(old="dataset_names=...", new="sources=...")
            sources = [DatasetSource(name=name) for name in dataset_names]
        if not isinstance(max_dataset_size, _Unset):
            if not isinstance(max_total, _Unset):
                raise ValueError("Use only one of 'max_dataset_size' and 'max_total'.")
            _deprecated_argument(old="max_dataset_size=...", new="max_total=...")
            max_total = max_dataset_size
        _warn_if_fetch_never(fetch)
        if not isinstance(auto_fetch, _Unset):
            if not isinstance(fetch, _Unset):
                raise ValueError("Use only one of 'auto_fetch' and 'fetch'.")
            if type(auto_fetch) is not bool:
                raise ValueError("'auto_fetch' must be a bool.")
            _deprecated_argument(old="auto_fetch=...", new="fetch=...")
            fetch = DatasetFetchPolicy.IF_MISSING if auto_fetch else DatasetFetchPolicy.NEVER
        self._seeds = list(seeds) if seeds is not None else None
        self._seed_groups = list(seed_groups) if seed_groups is not None else None
        self.sources = tuple(sources or ())
        self.max_per_dataset = max_per_dataset
        self.max_total = None if isinstance(max_total, _Unset) else max_total
        self.fetch = DatasetFetchPolicy.IF_MISSING if isinstance(fetch, _Unset) else fetch
        self._filters: dict[str, list[str]] = dict(filters or {})
        self._user_validators: list[Callable[[ResolvedDataset], None]] = list(validators) if validators else []
        self._validators: list[Callable[[ResolvedDataset], None]] = [
            *self._default_validators(),
            *self._user_validators,
        ]
        self._validate_selection_options()

    def _validate_selection_options(self) -> None:
        if not isinstance(self.fetch, DatasetFetchPolicy):
            raise DatasetConstraintError("'fetch' must be a DatasetFetchPolicy.")
        if (self._seeds is not None or self._seed_groups is not None) and self.max_per_dataset != "all":
            raise DatasetConstraintError("Inline seeds do not support per-dataset limits; use max_total.")
        names = [source.name for source in self.sources]
        if len(names) != len(set(names)):
            raise DatasetConstraintError("Duplicate dataset source names are not allowed.")
        for source in self.sources:
            source._validate_provider()

    @property
    def max_total(self) -> ResolvedDatasetLimit:
        """The resolved combined cap, or "all" for no total cap."""
        return self._max_total

    @max_total.setter
    def max_total(self, value: DatasetLimit) -> None:
        self._max_total = _resolve_limit(name="max_total", value=value, default=self._default_max_total())

    @property
    def max_per_dataset(self) -> ResolvedDatasetLimit:
        """The resolved inherited source cap, or "all" for no source cap."""
        return self._max_per_dataset

    @max_per_dataset.setter
    def max_per_dataset(self, value: DatasetLimit) -> None:
        self._max_per_dataset = _resolve_limit(
            name="max_per_dataset", value=value, default=self._default_max_per_dataset()
        )

    def _default_max_total(self) -> ResolvedDatasetLimit:
        return "all"

    def _default_max_per_dataset(self) -> ResolvedDatasetLimit:
        return "all"

    @property
    def max_dataset_size(self) -> ResolvedDatasetLimit:
        """The deprecated alias for the total selection limit."""
        _deprecated_argument(old="max_dataset_size", new="max_total")
        return self.max_total

    @max_dataset_size.setter
    def max_dataset_size(self, value: DatasetLimit) -> None:
        _deprecated_argument(old="max_dataset_size", new="max_total")
        self.max_total = value

    def with_overrides(
        self,
        *,
        sources: Sequence[DatasetSource] | _Unset = _Unset.VALUE,
        max_per_dataset: DatasetLimit | _Unset = _Unset.VALUE,
        max_total: DatasetLimit | _Unset = _Unset.VALUE,
        fetch: DatasetFetchPolicy | _Unset = _Unset.VALUE,
        filters: dict[str, list[str]] | None = None,
    ) -> Self:
        """
        Copy this configuration, preserving its concrete class and custom state.

        Default-valued limit overrides keep the current settings. "all" removes only that cap.

        Returns:
            Self: An independent selection configuration with shared live objects.

        Raises:
            DatasetConstraintError: If named sources replace inline seeds or options are invalid.
        """
        result = copy.copy(self)
        result._filters = {key: list(values) for key, values in self._filters.items()}
        result._validators = list(self._validators)
        result._user_validators = list(self._user_validators)
        if not isinstance(sources, _Unset):
            if self.source_kind is DatasetSourceKind.INLINE:
                raise DatasetConstraintError("Cannot replace inline seeds with named sources through overrides.")
            result.sources = tuple(sources)
        result.max_per_dataset = _resolve_limit(
            name="max_per_dataset", value=max_per_dataset, default=self.max_per_dataset
        )
        result.max_total = _resolve_limit(name="max_total", value=max_total, default=self.max_total)
        _warn_if_fetch_never(fetch)
        if not isinstance(fetch, _Unset):
            result.fetch = fetch
        if filters is not None:
            result.update_filters(filters=filters)
        result._validate_selection_options()
        return result

    def source_limit(self, name: str) -> ResolvedDatasetLimit:
        """Return the effective limit for a configured objective source."""
        source = next(source for source in self.sources if source.name == name)
        return _resolve_limit(name="max_size", value=source.max_size, default=self.max_per_dataset)

    @property
    def has_sampling_limits(self) -> bool:
        """Whether this configuration can select a subset of its groups."""
        return self.max_total != "all" or any(self.source_limit(source.name) != "all" for source in self.sources)

    @property
    def has_exact_population(self) -> bool:
        """
        Whether this configuration runs a fixed population that no technique may skip or adapt.

        An exact population reports its own size budget, which no dataset cap narrows.
        """
        return False

    def validate_technique_factories(
        self, factories: Mapping[str, AttackTechniqueFactory], *, inspect_only: bool = False
    ) -> None:
        """
        Check that the selected techniques can run this population.

        A sampled population accepts every technique; the scenario's skip policy decides which
        groups each technique runs. An exact population overrides this to reject a technique
        that would skip or adapt a selected example.

        Args:
            factories: The selected technique factories, keyed by technique name.
            inspect_only: Check stored inspection data instead of rebuilding executable seeds.
        """
        return

    def _preparation_sources(self) -> list[tuple[DatasetSource, DatasetFetchPolicy]]:
        return [(source, source.fetch or self.fetch) for source in self.sources]

    async def get_missing_dataset_names_async(self) -> list[str]:
        """
        Check source availability without reading seed bodies or fetching providers.

        Returns:
            list[str]: Selected names that are not stored in this configuration's memory.
        """
        names = self.dataset_names
        if not names:
            return []
        stored = set(await self._memory.get_seed_dataset_names_async())
        return [name for name in names if name not in stored]

    async def prepare_async(
        self,
        *,
        fetch: DatasetFetchPolicy | None = None,
        validate_assembly: Callable[[], Awaitable[object]] | None = None,
    ) -> None:
        """
        Check all sources, then load or refresh datasets from configured or registered providers.

        A refresh validates candidate and retained populations through the configuration's
        normal filters, grouping, and validators before any write. Validation does not sample
        or replace stored seeds. Under ``ALWAYS``, a stored dataset without a provider is
        generated again, with model calls, when its prompt generation recorded its settings and
        targets that are registered (``get_recorded_generation_providers_async``); any other one
        keeps its stored copy, and a warning names it and why.

        Args:
            fetch: Optional policy for this operation only. Source settings remain unchanged.
                ``NEVER`` is deprecated.
            validate_assembly (Callable[[], Awaitable[object]] | None): An additional unsampled
                assembly check against refresh candidates before any dataset write.

        Raises:
            DatasetConstraintError: If a source cannot be fetched or provider data is invalid.
            DatasetFetchError: If a provider fails to fetch a dataset.
        """
        await prepare_configurations_async(configurations=[self], fetch=fetch, validate_assembly=validate_assembly)

    async def check_preparation_async(self) -> None:
        """
        Run the checks ``prepare_async`` makes before fetching, without fetching or writing.

        Raises:
            DatasetConstraintError: If a source cannot be fetched.
        """
        await check_configurations_async(configurations=[self])

    async def _plan_preparation_async(self, *, fetch: DatasetFetchPolicy | None) -> _PreparationPlan:
        """
        Check all sources and resolve a provider for each dataset preparation would write, without fetching.

        Under ``ALWAYS``, a stored dataset with no configured or registered provider is generated again when
        its generation recorded how (``get_recorded_generation_providers_async``). Otherwise it keeps its
        stored copy: it's left out of the plan, and preparation logs a warning naming it. A missing dataset
        without a provider still fails.

        Returns:
            _PreparationPlan: Every source's effective policy, the provider for each dataset to fetch, which of
            them generate a stored dataset again, and why each other stored generated dataset can't be.

        Raises:
            DatasetConstraintError: If a source cannot be fetched.
        """
        self.validate_configuration()
        if fetch is not None and not isinstance(fetch, DatasetFetchPolicy):
            raise DatasetConstraintError("'fetch' must be a DatasetFetchPolicy.")
        if self.source_kind is DatasetSourceKind.INLINE:
            return _PreparationPlan()
        policies: dict[str, DatasetFetchPolicy] = {}
        configured_providers: dict[str, SeedDatasetProvider | None] = {}
        for source, policy in self._preparation_sources():
            policy = fetch if fetch is not None else policy
            name = source.name
            if name in policies and policies[name] is not policy:
                raise DatasetConstraintError(f"Dataset '{name}' has conflicting fetch policies.")
            if name in configured_providers and configured_providers[name] is not source.provider:
                raise DatasetConstraintError(f"Dataset '{name}' has conflicting providers.")
            policies[name] = policy
            configured_providers[name] = source.provider
        if not policies:
            return _PreparationPlan()
        stored_names = set(await self._memory.get_seed_dataset_names_async())
        to_fetch: list[str] = []
        for name, policy in policies.items():
            if name in stored_names and policy is not DatasetFetchPolicy.ALWAYS:
                continue
            if policy is DatasetFetchPolicy.NEVER:
                raise DatasetConstraintError(f"Dataset '{name}' is missing and fetch is 'never'. Import it first.")
            to_fetch.append(name)
        if not to_fetch:
            return _PreparationPlan(policies=policies)
        from pyrit.datasets import get_recorded_generation_providers_async

        providers = await self._find_providers_async(
            names=to_fetch, configured_providers=configured_providers, stored_names=stored_names
        )
        # Planning rejected every missing dataset without a provider, so the rest are stored.
        kept = [name for name in to_fetch if name not in providers]
        regenerated, not_regenerated = (
            await get_recorded_generation_providers_async(dataset_names=kept, memory=self._memory) if kept else ({}, {})
        )
        providers.update(regenerated)
        return _PreparationPlan(
            policies=policies,
            providers={name: providers[name] for name in to_fetch if name in providers},
            regenerated=frozenset(regenerated),
            not_regenerated=not_regenerated,
        )

    async def _find_providers_async(
        self,
        *,
        names: list[str],
        configured_providers: dict[str, SeedDatasetProvider | None],
        stored_names: set[str],
    ) -> dict[str, SeedDatasetProvider]:
        """
        Find each dataset's configured or registered provider.

        Returns:
            dict[str, SeedDatasetProvider]: The providers found, keyed by dataset name.

        Raises:
            DatasetConstraintError: If a missing dataset has no provider.
        """
        from pyrit.datasets import SeedDatasetProvider

        providers = {name: provider for name in names if (provider := configured_providers[name]) is not None}
        unresolved = [name for name in names if name not in providers]
        if unresolved:
            providers.update(await SeedDatasetProvider.get_providers_by_name_async(dataset_names=unresolved))
        unavailable = [name for name in names if name not in providers and name not in stored_names]
        if unavailable:
            raise DatasetConstraintError(f"Datasets {unavailable} are missing and have no provider. Import them first.")
        return providers

    async def _fetch_planned_async(self, *, plan: _PreparationPlan) -> dict[str, SeedDataset]:
        """
        Fetch the planned datasets, while holding their writers, without writing.

        A missing dataset that another writer stored after planning is skipped; ``always`` still refreshes.

        Returns:
            dict[str, SeedDataset]: The fetched datasets, keyed by dataset name.

        Raises:
            DatasetConstraintError: If provider data is invalid.
            DatasetFetchError: If a provider fails to fetch a dataset, or generating one again fails; it names
                the dataset and the provider's error is its cause.
        """
        if not plan.providers:
            return {}
        stored_names = set(await self._memory.get_seed_dataset_names_async())
        fetched: dict[str, SeedDataset] = {}
        for name, provider in plan.providers.items():
            refresh = plan.policies[name] is DatasetFetchPolicy.ALWAYS
            if name in stored_names and not refresh:
                continue
            try:
                dataset = (
                    await provider.fetch_dataset_async(cache=False) if refresh else await provider.fetch_dataset_async()
                )
            except Exception as error:
                message = (
                    _describe_regeneration_failure(name=name, error=error)
                    if name in plan.regenerated
                    else f"Couldn't fetch dataset '{name}' from its provider: {type(error).__name__}: {error}"
                )
                raise DatasetFetchError(message, dataset_name=name) from error
            if (
                not dataset.seeds
                or dataset.dataset_name != name
                or any(seed.dataset_name != name for seed in dataset.seeds)
            ):
                raise DatasetConstraintError(
                    f"Provider for '{name}' must return non-empty seeds with that dataset name."
                )
            SeedDataset.group_seed_prompts_by_prompt_group_id(dataset.seeds)
            fetched[name] = dataset
        return fetched

    async def _validate_candidate_population_async(self) -> None:
        """Validate raw configuration populations before replacement."""
        populations = await self._collect_named_seeds_async()
        self.validate(
            ResolvedDataset(
                seeds=[seed for population in populations.values() for seed in population],
                source_kind=self.source_kind,
                dataset_names=tuple(populations),
            )
        )

    def _default_validators(self) -> list[Callable[[ResolvedDataset], None]]:
        """
        Return validators a subclass always applies, prepended to user-supplied ``validators``.

        The base requires a non-empty resolved dataset. A subclass can extend this to enforce
        an additional constraint (e.g. ``require_seed_type(SeedObjective)``) by returning
        ``[*super()._default_validators(), ...]`` rather than overriding ``validate``.

        Returns:
            list[Callable[[ResolvedDataset], None]]: The default validators.
        """
        return [require_nonempty()]

    @cached_property
    def _memory(self) -> MemoryInterface:
        """
        The central memory instance, resolved lazily on first use and cached.

        Resolved lazily (rather than in ``__init__``) so a configuration can be
        constructed for introspection -- e.g. the scenario registry instantiating a
        scenario to read its default dataset names -- without a memory instance set.

        Returns:
            MemoryInterface: The central memory instance.
        """
        return CentralMemory.get_memory_instance()

    @property
    def dataset_names(self) -> list[str]:
        """
        The configured dataset names.

        Returns:
            list[str]: The dataset names, or an empty list when using inline seeds/groups.
        """
        return [source.name for source in self.sources]

    def get_scorer_requirements_by_dataset(self) -> dict[str, ScorerRequirements]:
        """
        Return the scorer requirements each configured dataset declares.

        Returns:
            dict[str, ScorerRequirements]: Requirements keyed by dataset name; datasets
                without requirements are omitted.
        """
        return {
            source.name: source.scorer_requirements for source in self.sources if source.scorer_requirements is not None
        }

    @property
    def source_kind(self) -> DatasetSourceKind:
        """
        Whether this configuration's seeds are supplied inline or loaded from memory.

        Inline ``seeds`` / ``seed_groups`` resolve to ``INLINE``; named datasets (and an
        unconfigured source) resolve to ``MEMORY``.

        Returns:
            DatasetSourceKind: The source kind.
        """
        if self._seeds is not None or self._seed_groups is not None:
            return DatasetSourceKind.INLINE
        return DatasetSourceKind.MEMORY

    @property
    def filters(self) -> dict[str, list[str]]:
        """
        The ``get_seeds`` filters applied when resolving named datasets.

        Returns:
            dict[str, list[str]]: A copy of the configured filters.
        """
        return dict(self._filters)

    def get_size_budget(self) -> ScenarioDatasetSizeEstimate:
        """Return the configured selection budget without reading or sampling seeds."""
        if not self.sources:
            return scenario_dataset_size_from_limit(self.max_total)
        limits = [self.source_limit(source.name) for source in self.sources]
        if any(limit == "all" for limit in limits):
            return scenario_dataset_size_from_limit(self.max_total)
        total = sum(limit for limit in limits if isinstance(limit, int))
        return BoundedDatasetSize(value=min(total, self.max_total) if self.max_total != "all" else total)

    def _attack_building_scope(
        self, *, planned_groups: Sequence[AttackSeedGroup] | None = None
    ) -> AbstractContextManager[None]:
        """
        Return the context ``Scenario.initialize_async`` builds atomic attacks in.

        Args:
            planned_groups: A resumed run's stored groups, or None for a new run.

        Returns:
            AbstractContextManager[None]: A context with no effect. An exact example selection overrides it.
        """
        return nullcontext()

    def validate_configuration(self) -> None:
        """
        Check parameter constraints without resolving dataset contents.

        Raises:
            DatasetConstraintError: If the selection cap is not positive.
        """
        self._validate_selection_options()

    def size_caps_by_dataset(self) -> dict[str, list[tuple[str, int, Literal["dataset", "configuration", "compound"]]]]:
        """
        Describe configured caps for each named dataset or inline source.

        Returns:
            dict[str, list[tuple[str, int, Literal]]]: Source name to ordered
            ``(cap label, count, provenance)`` entries.
        """
        caps: dict[str, list[tuple[str, int, Literal["dataset", "configuration", "compound"]]]] = {}
        for name in self.dataset_names or [INLINE_DATASET_NAME]:
            entries: list[tuple[str, int, Literal["dataset", "configuration", "compound"]]] = []
            limit = self.source_limit(name) if self.sources else "all"
            if limit != "all":
                entries.append(("per-dataset cap", limit, "dataset"))
            if self.max_total != "all":
                entries.append(("combined configuration cap", self.max_total, "configuration"))
            caps[name] = entries
        return caps

    @property
    def _get_seeds_filters(self) -> dict[str, Any]:
        """
        The configured filters widened to ``Any`` for ``get_seeds`` keyword unpacking.

        ``get_seeds`` has a heterogeneous signature, so the list-valued filters must be widened
        at this boundary before being unpacked as ``**kwargs``.

        Returns:
            dict[str, Any]: The filters typed for keyword unpacking.
        """
        return cast("dict[str, Any]", self._filters)

    def update_filters(self, *, filters: dict[str, list[str]]) -> None:
        """
        Merge additional ``get_seeds`` filters into this configuration (run-time override).

        Used when a run overrides dataset selection without rebuilding the configuration --
        the provided filters take precedence over any already configured with the same key.

        Args:
            filters (dict[str, list[str]]): Filters to merge, keyed by ``get_seeds`` kwarg name.
        """
        self._filters = {**self._filters, **{key: list(values) for key, values in filters.items()}}

    # =========================================================================
    # Resolution helpers
    # =========================================================================

    async def _collect_named_seeds_async(self) -> dict[str, list[Seed[Any]]]:
        """
        Collect seeds for each configured dataset name, keyed by name.

        Each name is read from memory. A missing dataset requires explicit preparation
        or import; a read never calls a provider.

        Returns:
            dict[str, list[Seed]]: Dataset name -> seeds, in configuration order (every value
                is non-empty).

        Raises:
            DatasetConstraintError: If any configured dataset yields no seeds.
        """
        result: dict[str, list[Seed[Any]]] = {}
        for name in self.dataset_names:
            result[name] = await self._collect_seeds_for_dataset_async(dataset_name=name)
        return result

    async def _collect_seeds_for_dataset_async(self, *, dataset_name: str) -> list[Seed[Any]]:
        """
        Read seeds for a single dataset name without fetching or writing.

        Args:
            dataset_name (str): The dataset name to load.

        Returns:
            list[Seed]: The seeds for ``dataset_name``.

        Raises:
            MissingDatasetError: If the dataset has no seeds in memory.
            DatasetConstraintError: If the configured filters match none of its seeds.
        """
        candidates = _candidate_populations.get()
        if candidates is not None and dataset_name in candidates:
            population = candidates[dataset_name]
            found = (
                await self._memory.filter_seed_candidates_async(seeds=population, filters=self._get_seeds_filters)
                if self._filters
                else list(population)
            )
            unfiltered = population
        else:
            found = list(await self._memory.get_seeds_async(dataset_name=dataset_name, **self._get_seeds_filters))
            unfiltered = (
                await self._memory.get_seeds_async(dataset_name=dataset_name) if not found and self._filters else []
            )
        if not found:
            if unfiltered:
                raise DatasetConstraintError(
                    f"Dataset '{dataset_name}' has seeds, but none match the configured filters {self._filters}."
                )
            raise MissingDatasetError(
                f"Dataset '{dataset_name}' could not be loaded: no seeds found in memory. "
                "Call prepare_async() before reading a new selection, or import the dataset.",
                dataset_name=dataset_name,
            )
        return found

    def validate(self, resolved: ResolvedDataset) -> None:
        """
        Validate the resolved dataset against every configured validator.

        Runs the defaults from ``_default_validators`` (non-emptiness, plus any seed-type
        constraint a subclass imposes) followed by any validators passed to ``validators=``.
        Prefer adding a validator over overriding this method.

        Args:
            resolved (ResolvedDataset): The resolved seeds and their source kind.

        Raises:
            DatasetConstraintError: If any constraint is violated.
        """
        for validator in self._validators:
            validator(resolved)

    def _apply_max_dataset_size(self, items: list[_ItemT]) -> list[_ItemT]:
        """
        Apply ``max_total`` sampling without replacement.

        Args:
            items (list[_ItemT]): The items to potentially sample from.

        Returns:
            list[_ItemT]: The original list, or a random sample of up to
                ``max_total`` unique items.
        """
        if self.max_total == "all" or len(items) <= self.max_total:
            return items
        return random.sample(items, self.max_total)


class _AttackGroupSampler(Protocol):
    def __call__(
        self, *, configuration: DatasetAttackConfiguration, groups: dict[str, list[AttackSeedGroup]]
    ) -> dict[str, list[AttackSeedGroup]]: ...


@dataclass(frozen=True)
class _ResolvedAttackGroups:
    """A per-read snapshot that validates compound populations before any sampling."""

    configuration: DatasetAttackConfiguration
    groups: dict[str, list[AttackSeedGroup]]
    children: tuple[_ResolvedAttackGroups, ...] = ()

    def select(
        self, *, apply_sampling: bool, sampler: _AttackGroupSampler | None = None
    ) -> dict[str, list[AttackSeedGroup]]:
        if not apply_sampling:
            return self.groups
        groups = self.groups
        if self.children:
            groups = {}
            for child in self.children:
                for name, population in child.select(apply_sampling=True, sampler=sampler).items():
                    groups.setdefault(name, []).extend(population)
        if sampler is not None:
            return sampler(configuration=self.configuration, groups=groups)
        return self.configuration._sample_groups_by_dataset(groups)


class DatasetAttackConfiguration(DatasetConfiguration):
    """
    A ``DatasetConfiguration`` that groups resolved seeds into attack groups.

    This is the default most scenarios use: scenarios run over ``AttackSeedGroup`` s
    (each carrying exactly one objective plus optional prompts). Both resolvers apply
    source limits followed by one ``max_total`` limit:

    - ``get_attack_seed_groups_async`` -- a flat ``list[AttackSeedGroup]``, sampled
      globally over all built groups.
    - ``get_attack_groups_by_dataset_async`` -- the same globally sampled groups, keyed by
      dataset name, used when a scenario fans atomic attacks out per (technique, dataset).

    Both run ``validators`` against the full resolved seed set before sampling.

    Inline ``seeds`` and ``seed_groups`` are sampled too: ``max_total`` defaults to 5 for them.
    To run exactly the seed groups you pass, use ``ExactExampleDatasetConfiguration``.

    Override ``_build_attack_groups`` to change how raw seeds become attack groups
    (e.g. synthesizing a per-prompt objective). The default regroups by
    ``prompt_group_id`` via ``group_seeds_into_attack_groups``.
    """

    async def _validate_candidate_population_async(self) -> None:
        """Reuse unsampled grouping, child shaping, and population validators."""
        await self.get_attack_groups_by_dataset_async(apply_sampling=False)

    def _default_max_total(self) -> ResolvedDatasetLimit:
        return 5 if self._seeds is not None or self._seed_groups is not None else "all"

    def _default_max_per_dataset(self) -> ResolvedDatasetLimit:
        inline = self._seeds is not None or self._seed_groups is not None
        return 5 if not inline else "all"

    def _build_attack_groups(self, seeds: list[Seed[Any]]) -> list[AttackSeedGroup]:
        """
        Shape raw seeds into attack groups (override seam).

        The default regroups by ``prompt_group_id`` (construction validates each group has
        exactly one objective). Override to build a custom shape.

        Args:
            seeds (list[Seed]): The raw seeds to group.

        Returns:
            list[AttackSeedGroup]: The built attack groups.
        """
        return group_seeds_into_attack_groups(seeds)

    def _inline_attack_groups(self) -> list[AttackSeedGroup] | None:
        """
        Return inline attack groups when built from explicit ``seeds``/``seed_groups``.

        Returns:
            list[AttackSeedGroup] | None: The inline attack groups, or None when the
                configuration draws from ``dataset_names``.
        """
        if self._seed_groups is not None:
            return [
                group if isinstance(group, AttackSeedGroup) else AttackSeedGroup(seeds=list(group.seeds))
                for group in self._seed_groups
            ]
        if self._seeds is not None:
            return self._build_attack_groups(list(self._seeds))
        return None

    async def _build_groups_by_dataset_async(self) -> tuple[dict[str, list[AttackSeedGroup]], ResolvedDataset]:
        """
        Build attack groups keyed by dataset, plus the resolved seed set for validation.

        Inline configs preserve their explicit grouping under the ``INLINE_DATASET_NAME`` label
        (they are not flattened and regrouped). Named datasets reuse ``_collect_named_seeds_async``
        (read-only collection) and run each dataset's seeds through
        ``_build_attack_groups``.

        Returns:
            tuple[dict[str, list[AttackSeedGroup]], ResolvedDataset]: Groups keyed by
                dataset name, and the flat resolved seeds with their source kind.

        Raises:
            DatasetConstraintError: If a configured dataset yields no seeds or its seeds can't form attack groups.
        """
        inline = self._inline_attack_groups()
        if inline is not None:
            flattened = [seed for group in inline for seed in group.seeds]
            resolved = ResolvedDataset(seeds=flattened, source_kind=self.source_kind, dataset_names=())
            return {INLINE_DATASET_NAME: inline}, resolved

        seeds_by_dataset = await self._collect_named_seeds_async()
        groups_by_dataset = {}
        for name, seeds in seeds_by_dataset.items():
            try:
                groups_by_dataset[name] = self._build_attack_groups(seeds)
            except ValueError as exc:
                raise DatasetConstraintError(
                    f"Dataset '{name}' has seeds that can't form attack groups: {exc}"
                ) from exc
        all_seeds = [seed for seeds in seeds_by_dataset.values() for seed in seeds]
        resolved = ResolvedDataset(
            seeds=all_seeds,
            source_kind=self.source_kind,
            dataset_names=tuple(seeds_by_dataset),
        )
        return groups_by_dataset, resolved

    async def get_attack_seed_groups_async(self, *, apply_sampling: bool = True) -> list[AttackSeedGroup]:
        """
        Resolve the configured dataset into a flat ``list[AttackSeedGroup]``.

        Builds attack groups from inline data or memory, validates the full resolved
        seed set, then samples each source and the combined population.

        Args:
            apply_sampling (bool): When True (default), apply source and total sampling.
                Pass False to resolve the full, deterministic dataset with no ``random.sample``
                draw, as dataset preparation and compatibility checks do.

        Returns:
            list[AttackSeedGroup]: The validated attack groups (sampled when ``apply_sampling``
                is True, otherwise the full resolved set).

        Raises:
            DatasetConstraintError: If a configured dataset yields no seeds, the resolved
                dataset fails validation, or no attack groups could be built.
        """
        grouped = await self.get_attack_groups_by_dataset_async(apply_sampling=apply_sampling)
        return [group for groups in grouped.values() for group in groups]

    async def get_attack_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Resolve attack groups keyed by dataset name, globally sampled.

        Inline configs resolve under the ``INLINE_DATASET_NAME`` label; an exact example
        selection keeps each example's source dataset name. Validate the full seed set,
        apply source limits, then apply ``max_total`` to the union.
        Survivors retain their source association. A source with no selected groups
        keeps its key with an empty list.

        Args:
            apply_sampling (bool): When True (default), apply source and total sampling.
                Pass False to resolve the full, deterministic dataset with no ``random.sample``
                draw, as dataset preparation and compatibility checks do.

        Returns:
            dict[str, list[AttackSeedGroup]]: Dataset name -> attack groups (sampled when
                ``apply_sampling`` is True, otherwise the full resolved set).

        Raises:
            DatasetConstraintError: If a configured dataset yields no seeds, the resolved
                dataset fails validation, or no attack groups could be built.
        """
        selection = await self._resolve_attack_groups_async()
        return self._require_selected_groups(selection.select(apply_sampling=apply_sampling))

    def select_assembled_groups(
        self, *, groups_by_population: dict[str, list[AttackSeedGroup]], apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Validate and limit attack groups a scenario assembled from its required data.

        The configuration has no sources of its own here: it validates the assembled
        population and applies ``max_total`` across it, keeping each population's key.

        Args:
            groups_by_population (dict[str, list[AttackSeedGroup]]): Assembled groups keyed by population.
            apply_sampling (bool): When True (default), apply ``max_total``.

        Returns:
            dict[str, list[AttackSeedGroup]]: The validated, limited groups.

        Raises:
            DatasetConstraintError: If the configuration has its own sources or inline seeds, the
                population fails validation, or no attack groups remain.
        """
        self.validate_configuration()
        if self.sources or self.source_kind is DatasetSourceKind.INLINE:
            raise DatasetConstraintError(
                "Assembled populations can't be combined with dataset sources or inline seeds."
            )
        self.validate(
            ResolvedDataset(
                seeds=[seed for groups in groups_by_population.values() for group in groups for seed in group.seeds],
                source_kind=self.source_kind,
                dataset_names=tuple(groups_by_population),
            )
        )
        selection = _ResolvedAttackGroups(configuration=self, groups=groups_by_population)
        return self._require_selected_groups(selection.select(apply_sampling=apply_sampling))

    def _require_selected_groups(self, selected: dict[str, list[AttackSeedGroup]]) -> dict[str, list[AttackSeedGroup]]:
        if not any(selected.values()):
            names = ", ".join(self.dataset_names) if self.dataset_names else "<inline>"
            raise DatasetConstraintError(f"Resolved attack-group dataset is empty (datasets: {names}).")
        return selected

    async def _resolve_attack_groups_async(self) -> _ResolvedAttackGroups:
        self.validate_configuration()
        groups, resolved = await self._build_groups_by_dataset_async()
        self.validate(resolved)
        return _ResolvedAttackGroups(configuration=self, groups=groups)

    def _sample_groups_by_dataset(
        self, groups_by_dataset: dict[str, list[AttackSeedGroup]]
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Apply source caps, then the total cap, preserving dataset keys.

        Flattens every ``(dataset_name, group)`` pair, samples up to ``max_total``
        across the union, then regroups the survivors under their originating dataset name.

        Args:
            groups_by_dataset (dict[str, list[AttackSeedGroup]]): Built groups keyed by dataset.

        Returns:
            dict[str, list[AttackSeedGroup]]: The globally sampled groups, still keyed by dataset.
        """
        limited = groups_by_dataset
        if any(self.source_limit(source.name) != "all" for source in self.sources):
            limited = {
                name: self._sample_source_groups(name=name, groups=groups) for name, groups in groups_by_dataset.items()
            }
        pairs = [(name, group) for name, groups in limited.items() for group in groups]
        result: dict[str, list[AttackSeedGroup]] = {name: [] for name in limited}
        for name, group in self._apply_max_dataset_size(pairs):
            result[name].append(group)
        return result

    def _sample_source_groups(self, *, name: str, groups: list[AttackSeedGroup]) -> list[AttackSeedGroup]:
        limit = self.source_limit(name)
        return random.sample(groups, limit) if limit != "all" and len(groups) > limit else groups


_INSPECTION_FIELDS = {
    "id",
    "origin",
    "value",
    "value_sha256",
    "name",
    "dataset_name",
    "harm_categories",
    "description",
    "authors",
    "groups",
    "source",
    "date_added",
    "added_by",
    "metadata",
    "prompt_group_id",
    "is_general_technique",
}


class ExactExampleDatasetConfiguration(DatasetAttackConfiguration):
    """
    Inline population that runs exactly the given stored examples and seed groups.

    Pass already resolved dataset examples, seed groups, or both. Each group is keyed by its
    first seed's dataset name, and a group without one, such as a typed seed group, by
    ``INLINE_DATASET_NAME``.

    Nothing is sampled, skipped, or adapted: the size budget is the number of examples and seed
    groups, and a selected technique that can't run one of them unchanged fails initialization
    with ``DatasetExampleSelectionError``, whose ``issues`` name every such conflict. The scenario
    estimate reads the budget and does not build seeds. ``SeedPrompt`` and ``SeedObjective``
    objects are built from the stored records when the selected techniques are checked and at
    launch. A simulated conversation stays stored JSON until that build, which is also when a
    legacy prompt file is opened.
    """

    def __init__(
        self,
        *,
        examples: Sequence[tuple[DatasetExampleReference, Sequence[SeedRecord]]] = (),
        seed_groups: Sequence[SeedGroup] | None = None,
    ) -> None:
        """
        Hold the examples and seed groups to run, without reading memory again.

        Args:
            examples (Sequence[tuple[DatasetExampleReference, Sequence[SeedRecord]]]): Stored examples'
                references and members, in request order.
            seed_groups (Sequence[SeedGroup] | None): Seed groups to run, keyed by dataset name like the
                stored examples. Errors identify each by its position, ``seed_group_index``. A group
                with a seed that has no id runs as a copy in which that seed has a new id.

        Raises:
            ValueError: If neither examples nor seed groups are given.
            DatasetExampleSelectionError: If a seed group doesn't have exactly one objective
                (``unsupported``), or shares a seed with another seed group or a stored example
                (``duplicate``).
        """
        if not examples and not seed_groups:
            raise ValueError(
                "Pass 'examples', 'seed_groups', or both. "
                "A resumed run uses ExactExampleDatasetConfiguration.for_resume()."
            )
        self._hold(examples=examples, seed_groups=seed_groups or ())

    @classmethod
    def for_resume(cls) -> ExactExampleDatasetConfiguration:
        """
        Return the exact-selection configuration a resumed run passes to its scenario.

        Resume rebuilds the population from the seed groups stored with the run, so the
        selected examples and seed groups are not read again and a later edit or delete of a
        selected row doesn't affect the run. The configuration keeps the exact-selection
        identity the run was planned with and holds no examples. Building groups from it raises.

        Returns:
            ExactExampleDatasetConfiguration: An exact-selection configuration for resume only.
        """
        # Construction rejects an empty population; only a resumed run holds none.
        configuration = cls.__new__(cls)
        configuration._hold(examples=(), seed_groups=())
        configuration._resume_only = True
        return configuration

    def _hold(
        self,
        *,
        examples: Sequence[tuple[DatasetExampleReference, Sequence[SeedRecord]]],
        seed_groups: Sequence[SeedGroup],
    ) -> None:
        # Exact selections never fetch; the caller didn't choose the deprecated policy.
        with _without_fetch_deprecation():
            super().__init__(max_per_dataset="all", max_total="all", fetch=DatasetFetchPolicy.NEVER)
        self._selected_examples = tuple((reference, tuple(members)) for reference, members in examples)
        inline_groups = [_inline_attack_group(index=index, group=group) for index, group in enumerate(seed_groups)]
        _reject_duplicate_seeds(examples=self._selected_examples, groups=inline_groups)
        self._inline_groups = tuple(_with_seed_ids(group) for group in inline_groups)
        self._resume_only = False

    @property
    def source_kind(self) -> DatasetSourceKind:
        """Exact examples and seed groups are inline, not a named dataset read."""
        return DatasetSourceKind.INLINE

    @property
    def has_exact_population(self) -> bool:
        """Selected examples and seed groups run unchanged, at their count."""
        return True

    def _default_max_total(self) -> ResolvedDatasetLimit:
        return "all"

    def _default_max_per_dataset(self) -> ResolvedDatasetLimit:
        return "all"

    def validate_configuration(self) -> None:
        """
        Reject settings that could change the resolved exact population.

        Raises:
            DatasetExampleSelectionError: If limits, filters, or fetch settings replace exact mode.
        """
        super().validate_configuration()
        if (
            self.sources
            or self.max_per_dataset != "all"
            or self.has_sampling_limits
            or self.filters
            or self.fetch is not DatasetFetchPolicy.NEVER
        ):
            raise DatasetExampleSelectionError(
                code="conflicting_mode",
                detail="Exact example selection cannot be combined with dataset sources, filters, limits, or fetch.",
            )

    def get_size_budget(self) -> BoundedDatasetSize:
        """
        Return the resolved example and seed group count.

        An inline configuration with ``max_total="all"`` would otherwise report that the
        count is unavailable. The examples and seed groups are already known, so the budget is N.

        Returns:
            BoundedDatasetSize: One unit per selected example and seed group.
        """
        return BoundedDatasetSize(value=len(self._selected_examples) + len(self._inline_groups))

    @contextmanager
    def _attack_building_scope(self, *, planned_groups: Sequence[AttackSeedGroup] | None = None) -> Generator[None]:
        """
        Keep this exact population unchanged while a scenario builds its attacks.

        Inside the scope, whatever the policy, ``filter_seed_groups`` records a conflict for each selected
        seed group a technique would skip or adapt, and leaves that group out so the build goes on to find
        every other conflict. An optional technique, such as a baseline, only leaves the group out. When the
        build ends, the scope raises one ``DatasetExampleSelectionError`` with code ``unsupported`` that
        names every conflict. If the build fails with conflicts pending, that error is raised from the failure.

        A new run identifies each stored example's seeds by its reference, and each inline seed group's
        seeds by its position. A resumed run identifies the seeds of its stored planned groups: the
        selection key comes from the seed's dataset name and the example id from a group of several
        seeds, which share it. A stored single-seed group doesn't record whether its example id was the
        seed id or a group id, so its error has no example id.

        Args:
            planned_groups: A resumed run's stored groups, or None for a new run.

        Yields:
            None: Control while the scenario builds its attacks.

        Raises:
            DatasetExampleSelectionError: If a selected technique can't run a selected seed group unchanged.
        """
        from pyrit.scenario.core.technique_requirements import _exact_selection_scope, _ExactSelectionScope

        scope = _ExactSelectionScope(examples=self._seed_identities(planned_groups=planned_groups))
        token = _exact_selection_scope.set(scope)
        try:
            yield
        except Exception as failure:
            if (conflicts := scope.conflicts()) is not None:
                # The conflicts are what the caller can fix; the failure they caused stays as the cause.
                raise conflicts from failure
            raise
        finally:
            _exact_selection_scope.reset(token)
        if (conflicts := scope.conflicts()) is not None:
            raise conflicts

    def _seed_identities(
        self, *, planned_groups: Sequence[AttackSeedGroup] | None = None
    ) -> dict[tuple[str | None, uuid.UUID], _SelectedExample]:
        """
        Identify every selected seed by its dataset name and id, so a conflict names its seed group.

        Each group also gets its position in the population: stored examples, then inline seed groups,
        then a resumed run's planned groups. Conflicts are reported in that order.

        Args:
            planned_groups: A resumed run's stored groups, identified only where no selected seed matches.

        Returns:
            dict[tuple[str | None, uuid.UUID], _SelectedExample]: Each seed's stored example or inline position.
        """
        from pyrit.scenario.core.technique_requirements import _SelectedExample

        examples = {
            (member.dataset_name or None, member.id): _SelectedExample(
                position=position, selection_key=reference.selection_key, example_id=reference.example_id
            )
            for position, (reference, members) in enumerate(self._selected_examples)
            for member in members
        }
        position = len(self._selected_examples)
        for index, group in enumerate(self._inline_groups):
            for seed in group.seeds:
                if seed.id is not None:
                    examples[(seed.dataset_name or None, seed.id)] = _SelectedExample(
                        position=position + index, seed_group_index=index
                    )
        position += len(self._inline_groups)
        for index, group in enumerate(planned_groups or ()):
            example_id = group.seeds[0].prompt_group_id if len(group.seeds) > 1 else None
            for seed in group.seeds:
                if seed.id is not None:
                    examples.setdefault(
                        (seed.dataset_name or None, seed.id),
                        _SelectedExample(
                            position=position + index,
                            selection_key=_dataset_selection_key(seed.dataset_name),
                            example_id=example_id,
                        ),
                    )
        return examples

    async def _build_groups_by_dataset_async(self) -> tuple[dict[str, list[AttackSeedGroup]], ResolvedDataset]:
        """
        Build exact groups at the shared resolution seam, without reading memory again.

        Each group is keyed by its first seed's dataset name. Datasets appear in the order of their
        first group, stored examples before inline seed groups, and each dataset keeps its groups in
        the order given. Scenarios that group or name attacks by dataset keep that identity. A group
        from an unnamed dataset, such as a typed seed group, is keyed by ``INLINE_DATASET_NAME``.

        Returns:
            tuple[dict[str, list[AttackSeedGroup]], ResolvedDataset]: Selected groups and their full seed population.

        Raises:
            DatasetExampleSelectionError: If a selected example cannot be built into one group.
        """
        if self._resume_only:
            raise DatasetExampleSelectionError(
                code="unsupported",
                detail="A resumed exact selection runs the seed groups stored with the run.",
            )
        groups = await asyncio.to_thread(self._build_selected_groups)
        flattened = [seed for group in groups for seed in group.seeds]
        resolved = ResolvedDataset(seeds=flattened, source_kind=self.source_kind, dataset_names=())
        grouped: dict[str, list[AttackSeedGroup]] = {}
        for group in groups:
            grouped.setdefault(group.seeds[0].dataset_name or INLINE_DATASET_NAME, []).append(group)
        return grouped, resolved

    def validate_technique_factories(
        self, factories: Mapping[str, AttackTechniqueFactory], *, inspect_only: bool = False
    ) -> None:
        """
        Reject techniques that would skip a selected example or seed group, or change its content.

        Uses the shared technique compatibility checks. The scenario's skip policy and
        objective-only adaptation would otherwise run fewer examples, or fewer prompts,
        than were selected. Every technique is checked against every example and seed group,
        and one error names every conflict. This builds the selected groups, so call it off
        the event loop.

        With ``inspect_only`` the groups are built from stored inspection data: seed types,
        roles, sequences, and a simulated conversation's stored ``num_turns`` and ``sequence``.
        No executable ``SeedSimulatedConversation`` is validated and no prompt template is
        loaded, so a configured estimate stays free of file reads. Launch passes ``False`` and
        checks the fully built groups it will run.

        Args:
            factories: The selected technique factories, keyed by technique name.
            inspect_only: Check stored inspection data instead of rebuilding executable seeds.

        Raises:
            DatasetExampleSelectionError: If a technique cannot run a selected example or seed group
                unchanged (``issues`` holds each conflict, in selection order, then technique order),
                or a stored example cannot be built into one group.
        """
        from pyrit.scenario.core.technique_requirements import _ExactSelectionScope

        if not factories:
            return
        groups = self._build_selected_groups(inspect_only=inspect_only)
        # The same check a scenario's build makes inside ``_attack_building_scope``, so both report the same
        # conflicts in the same order.
        scope = _ExactSelectionScope(examples=self._seed_identities())
        for name, factory in factories.items():
            scope.keep_unchanged(
                seed_groups=groups,
                requirements=factory.requirements.seed_group,
                seed_technique=factory.seed_technique,
                technique_name=name,
                validate_group=factory.validate_group_adversarial_prompts,
            )
        if (conflicts := scope.conflicts()) is not None:
            raise conflicts

    def _build_selected_groups(self, *, inspect_only: bool = False) -> list[AttackSeedGroup]:
        """
        Build every stored example's group off the event loop, then add the inline seed groups, in order.

        Args:
            inspect_only: Represent a simulated conversation by its stored inspection data
                instead of rebuilding it, so no prompt template is loaded.

        Returns:
            list[AttackSeedGroup]: One group per selected example, then the inline seed groups.

        Raises:
            DatasetExampleSelectionError: If a stored example cannot be built into one group.
        """
        stored = [
            self._build_attack_group(reference=reference, members=members, inspect_only=inspect_only)
            for reference, members in self._selected_examples
        ]
        return [*stored, *self._inline_groups]

    def _build_attack_group(
        self, *, reference: DatasetExampleReference, members: Sequence[SeedRecord], inspect_only: bool = False
    ) -> AttackSeedGroup:
        """
        Build one attack group for the technique check or for launch.

        Reference resolution and the scenario estimate do not call this. A group the scenario models cannot
        construct becomes ``unsupported`` here, with the example id and the reason,
        instead of an untyped constructor error.

        Returns:
            AttackSeedGroup: The group for this selected example.

        Raises:
            DatasetExampleSelectionError: If the stored members cannot be built into one group.
        """
        try:
            seeds = [
                _seed_from_record(record=member, reference=reference, inspect_only=inspect_only) for member in members
            ]
            return AttackSeedGroup(seeds=seeds)
        except DatasetExampleSelectionError:
            raise
        except (OSError, ValueError) as exc:
            raise DatasetExampleSelectionError(
                code="unsupported",
                selection_key=reference.selection_key,
                example_id=reference.example_id,
                detail=_public_group_build_reason(exc),
            ) from exc


def _public_group_build_reason(exc: BaseException) -> str:
    """
    Return a group-construction reason that does not repeat stored seed text.

    Returns:
        str: The constructor's reason, without seed values or the raw input payload.
    """
    messages: list[str] = []
    errors = getattr(exc, "errors", None)
    if callable(errors):
        for error in errors():
            message = error.get("msg") if isinstance(error, dict) else None
            if isinstance(message, str):
                messages.append(message)
    if not messages:
        messages.append(str(exc))
    cleaned: list[str] = []
    for message in messages:
        if message.startswith("Value error, "):
            message = message[len("Value error, ") :]
        message = message.split(" Seeds (", 1)[0].strip()
        if message and message not in cleaned:
            cleaned.append(message)
    return "; ".join(cleaned) or "The stored example cannot be built into one attack group."


def _dataset_selection_key(dataset_name: str | None) -> str:
    """
    Return the browse selection key of a dataset.

    Returns:
        str: ``dataset:named:<name>``, or ``dataset:unnamed`` for seeds without a dataset name.
    """
    return f"dataset:named:{dataset_name}" if dataset_name else "dataset:unnamed"


def _inline_attack_group(*, index: int, group: SeedGroup) -> AttackSeedGroup:
    """
    Build the attack group an exact selection runs for one inline seed group.

    Returns:
        AttackSeedGroup: The group itself when it already is one, otherwise an attack group of its seeds.

    Raises:
        DatasetExampleSelectionError: If the group doesn't have exactly one objective.
    """
    if isinstance(group, AttackSeedGroup):
        return group
    try:
        return AttackSeedGroup(seeds=list(group.seeds))
    except ValueError as exc:
        raise DatasetExampleSelectionError(
            code="unsupported",
            detail=f"Seed group {index} can't run as an attack group: {_public_group_build_reason(exc)}",
        ) from exc


def _reject_duplicate_seeds(
    *,
    examples: Sequence[tuple[DatasetExampleReference, Sequence[SeedRecord]]],
    groups: Sequence[AttackSeedGroup],
) -> None:
    """
    Reject an inline seed that another inline group or a stored example also holds, within one dataset name.

    Attack building and a run's stored plan identify seeds by id, so a shared seed would be ambiguous.
    A seed without an id is shared only when the same seed object is passed again, such as one group
    passed twice.

    Raises:
        DatasetExampleSelectionError: With code ``duplicate``, naming the seed groups that share a seed.
    """
    stored = {
        (member.dataset_name or None, member.id): reference for reference, members in examples for member in members
    }
    first_holder: dict[tuple[str | None, uuid.UUID] | int, int] = {}
    for index, group in enumerate(groups):
        for seed in group.seeds:
            key: tuple[str | None, uuid.UUID] | int = id(seed)
            if seed.id is not None:
                key = (seed.dataset_name or None, seed.id)
                if (reference := stored.get(key)) is not None:
                    raise DatasetExampleSelectionError(
                        code="duplicate",
                        selection_key=reference.selection_key,
                        example_id=reference.example_id,
                        detail=f"Seed group {index} also holds seed {seed.id} of this example.",
                    )
            if (holder := first_holder.setdefault(key, index)) != index:
                shared = f"seed {seed.id}" if seed.id is not None else "the same seed, which has no id"
                raise DatasetExampleSelectionError(
                    code="duplicate", detail=f"Seed groups {holder} and {index} both hold {shared}."
                )


def _with_seed_ids(group: AttackSeedGroup) -> AttackSeedGroup:
    """
    Give each seed without an id a new one, so conflicts and a run's stored plan can identify its group.

    Returns:
        AttackSeedGroup: The group itself when every seed has an id, otherwise a copy whose seeds all have one.
            The caller's seeds are not changed.
    """
    if all(seed.id is not None for seed in group.seeds):
        return group
    seeds = [seed if seed.id is not None else seed.model_copy(update={"id": uuid.uuid4()}) for seed in group.seeds]
    return group.model_copy(update={"seeds": seeds})


def _seed_from_record(
    *, record: SeedRecord, reference: DatasetExampleReference, inspect_only: bool = False
) -> SeedPrompt | SeedObjective | SeedSimulatedConversation:
    """
    Build an executable seed from stored fields with the builder ``SeedEntry.get_seed`` uses.

    Simulated conversations may open legacy prompt files. Other seed types are built in memory.
    With ``inspect_only`` a simulated conversation is represented by its stored inspection data
    and never opens a file.

    Returns:
        Seed: The seed model for one stored record.

    Raises:
        DatasetExampleSelectionError: If a non-objective seed has conditions or decomposition
            fields, or the stored record cannot be built.
    """
    is_simulated = record.seed_type == "simulated_conversation"
    try:
        _reject_objective_only_fields(record)
        if is_simulated:
            _simulated_conversation_config(record)
    except ValueError as exc:
        raise DatasetExampleSelectionError(
            code="unsupported",
            selection_key=reference.selection_key,
            example_id=reference.example_id,
            detail=str(exc),
        ) from exc
    try:
        if is_simulated and inspect_only:
            return _simulated_conversation_for_inspection(record)
        return _build_seed(record)
    except (OSError, ValueError) as exc:
        prefix = "The stored simulated conversation cannot be built: " if is_simulated else ""
        raise DatasetExampleSelectionError(
            code="unsupported",
            selection_key=reference.selection_key,
            example_id=reference.example_id,
            detail=f"{prefix}{_public_group_build_reason(exc)}",
        ) from exc


def _simulated_conversation_for_inspection(record: SeedRecord) -> SeedSimulatedConversation:
    """
    Represent a stored simulated conversation by its inspection data only.

    Compatibility checks read a simulated conversation's type, group, ``num_turns``, and
    ``sequence``, never its prompts. This builds an unvalidated placeholder from those stored
    fields with ``model_construct``: no validator runs, so neither a legacy ``*_path`` input
    nor the default simulated-target template is loaded. The placeholder is never executed;
    launch rebuilds the seed with the shared stored-seed builder.

    Returns:
        SeedSimulatedConversation: An inert placeholder carrying the stored inspection data.

    Raises:
        ValueError: If the stored configuration is not JSON or has invalid ``num_turns`` or
            ``sequence`` values.
    """
    config = _simulated_conversation_config(record)
    num_turns = config.get("num_turns", 3)
    sequence = config.get("sequence", 0)
    if (
        not isinstance(num_turns, int)
        or isinstance(num_turns, bool)
        or num_turns <= 0
        or not isinstance(sequence, int)
        or isinstance(sequence, bool)
        or sequence < 0
    ):
        raise ValueError("num_turns must be a positive integer and sequence a non-negative integer.")
    stored = record.model_dump(include=_INSPECTION_FIELDS, exclude_none=True)
    return SeedSimulatedConversation.model_construct(
        **stored,
        num_turns=num_turns,
        sequence=sequence,
        pyrit_version=config.get("pyrit_version"),
        adversarial_chat_system_prompt=None,
        simulated_target_system_prompt=None,
        next_message_system_prompt=None,
    )


class CompoundDatasetAttackConfiguration(DatasetAttackConfiguration):
    """
    A ``DatasetAttackConfiguration`` composed of child configurations.

    Each child resolves, validates, and samples itself (with its own ``max_dataset_size``);
    this compound concatenates the results. Use it to combine datasets that need independent
    budgets or shaping -- for example "up to 4 attack groups from *each* of several datasets"
    (see ``per_dataset``), or pairing one dataset's objectives with another dataset's prompts.

    Use a compound for independent shaping or validators. Simple per-dataset budgets
    use ``DatasetSource`` instead. ``max_total`` caps the combined child selections.
    """

    def __init__(
        self,
        *,
        configurations: Sequence[DatasetAttackConfiguration],
        max_total: DatasetLimit | _Unset = _Unset.VALUE,
        max_dataset_size: DatasetLimit | _Unset = _Unset.VALUE,
        validators: Sequence[Callable[[ResolvedDataset], None]] | None = None,
    ) -> None:
        """
        Initialize a compound configuration from child configurations.

        Args:
            configurations (Sequence[DatasetAttackConfiguration]): The child configurations to
                combine; each resolves and samples independently. Must be non-empty.
            max_total (DatasetLimit | _Unset): Optional cap on the combined child selections.
            max_dataset_size (DatasetLimit | _Unset): Deprecated alias for max_total.
            validators (Sequence[Callable[[ResolvedDataset], None]] | None): Validators run
                against the combined resolved seeds, in addition to each child's validators.

        Raises:
            ValueError: If ``configurations`` is empty.
            DatasetExampleSelectionError: If a child is an exact selection (``conflicting_mode``),
                which a compound would sample and filter like any other child.
        """
        if not configurations:
            raise ValueError("CompoundDatasetAttackConfiguration requires at least one child configuration.")
        if any(child.has_exact_population for child in configurations):
            raise DatasetExampleSelectionError(
                code="conflicting_mode",
                detail=(
                    "Exact example selection cannot be combined with other dataset configurations. "
                    "Pass the ExactExampleDatasetConfiguration as dataset_config."
                ),
            )
        super().__init__(
            max_total=max_total, max_dataset_size=max_dataset_size, max_per_dataset="all", validators=validators
        )
        self._configurations = list(configurations)

    @property
    def configurations(self) -> tuple[DatasetAttackConfiguration, ...]:
        """The child configurations, in order."""
        return tuple(self._configurations)

    @property
    def has_sampling_limits(self) -> bool:
        """Whether this compound or any child can select a subset."""
        return super().has_sampling_limits or any(child.has_sampling_limits for child in self._configurations)

    def _preparation_sources(self) -> list[tuple[DatasetSource, DatasetFetchPolicy]]:
        return [source for child in self._configurations for source in child._preparation_sources()]

    def with_overrides(
        self,
        *,
        sources: Sequence[DatasetSource] | _Unset = _Unset.VALUE,
        max_per_dataset: DatasetLimit | _Unset = _Unset.VALUE,
        max_total: DatasetLimit | _Unset = _Unset.VALUE,
        fetch: DatasetFetchPolicy | _Unset = _Unset.VALUE,
        filters: dict[str, list[str]] | None = None,
    ) -> Self:
        """
        Copy a compound and its children without rebuilding their custom classes.

        Returns:
            Self: The copied compound and child selection settings.

        Raises:
            DatasetConstraintError: If source replacement is requested on the compound.
        """
        if not isinstance(sources, _Unset):
            raise DatasetConstraintError("Replace named sources on individual compound children, not the compound.")
        result = super().with_overrides(max_total=max_total)
        _warn_if_fetch_never(fetch)
        with _without_fetch_deprecation():
            result._configurations = [
                child.with_overrides(max_per_dataset=max_per_dataset, fetch=fetch, filters=filters)
                for child in self._configurations
            ]
        if filters is not None:
            result._filters.update({key: list(values) for key, values in filters.items()})
        return result

    @classmethod
    def per_dataset(
        cls,
        *,
        dataset_names: Sequence[str],
        max_dataset_size: DatasetLimit = "default",
        auto_fetch: bool = True,
        filters: dict[str, list[str]] | None = None,
        validators: Sequence[Callable[[ResolvedDataset], None]] | None = None,
    ) -> Self:
        """
        Build a compound that draws up to ``max_dataset_size`` from *each* dataset name.

        Creates one single-dataset ``DatasetAttackConfiguration`` child per name, so the budget
        applies independently to each -- the explicit, composable form of "N per dataset".

        Args:
            dataset_names (Sequence[str]): The dataset names; one child is built per name.
            max_dataset_size (DatasetLimit): Per-dataset cap applied to each child.
                Defaults to 5; pass "all" for unlimited children.
            auto_fetch (bool): Passed to each child (fetch missing datasets into memory).
            filters (dict[str, list[str]] | None): ``get_seeds`` filters applied to each child.
            validators (Sequence[Callable[[ResolvedDataset], None]] | None): Applied to each child.

        Returns:
            CompoundDatasetAttackConfiguration: The composed configuration.

        Raises:
            ValueError: If ``dataset_names`` is empty.
        """
        if not dataset_names:
            raise ValueError("per_dataset requires at least one dataset name.")
        _deprecated_argument(old="CompoundDatasetAttackConfiguration.per_dataset(...)", new="sources=...")
        with _without_fetch_deprecation():
            return cls(
                configurations=[
                    DatasetAttackConfiguration(
                        sources=[DatasetSource(name=name)],
                        max_per_dataset=max_dataset_size,
                        fetch=DatasetFetchPolicy.IF_MISSING if auto_fetch else DatasetFetchPolicy.NEVER,
                        filters=filters,
                        validators=validators,
                    )
                    for name in dataset_names
                ]
            )

    def select_assembled_groups(
        self, *, groups_by_population: dict[str, list[AttackSeedGroup]], apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Reject assembled populations: a compound's validators and limits live on its children.

        Args:
            groups_by_population (dict[str, list[AttackSeedGroup]]): Assembled groups keyed by population.
            apply_sampling (bool): Unused; the selection is always rejected.

        Raises:
            DatasetConstraintError: Always, since the children's rules can't apply to assembled groups.
        """
        raise DatasetConstraintError(
            "Assembled populations can't be limited by a compound configuration, because its children's "
            "validators and limits would be skipped. Use a single DatasetAttackConfiguration without sources."
        )

    @property
    def dataset_names(self) -> list[str]:
        """
        The dataset names contributed by every child, in order (de-duplicated).

        Returns:
            list[str]: Aggregated child dataset names.
        """
        names: list[str] = []
        for child in self._configurations:
            for name in child.dataset_names:
                if name not in names:
                    names.append(name)
        return names

    def get_scorer_requirements_by_dataset(self) -> dict[str, ScorerRequirements]:
        """
        Return the scorer requirements every child dataset declares.

        Returns:
            dict[str, ScorerRequirements]: Requirements keyed by dataset name.

        Raises:
            DatasetConstraintError: If two children declare different requirements for one dataset.
        """
        merged: dict[str, ScorerRequirements] = {}
        for child in self._configurations:
            for name, requirements in child.get_scorer_requirements_by_dataset().items():
                if name in merged and merged[name] != requirements:
                    raise DatasetConstraintError(f"Dataset '{name}' declares different scorer requirements.")
                merged[name] = requirements
        return merged

    @property
    def source_kind(self) -> DatasetSourceKind:
        """
        Whether every child is inline; otherwise the compound is treated as memory-sourced.

        Returns:
            DatasetSourceKind: ``INLINE`` only when all children are inline, else ``MEMORY``.
        """
        if all(child.source_kind is DatasetSourceKind.INLINE for child in self._configurations):
            return DatasetSourceKind.INLINE
        return DatasetSourceKind.MEMORY

    def get_size_budget(self) -> ScenarioDatasetSizeEstimate:
        """
        Combine child budgets and apply the optional overall cap without reading seeds.

        Returns:
            ScenarioDatasetSizeEstimate: A combined upper limit, or all available finite data.
        """
        budgets = [child.get_size_budget() for child in self._configurations]
        for budget in budgets:
            if isinstance(budget, IndeterminateDatasetSize):
                return budget
        if not all(isinstance(budget, BoundedDatasetSize) for budget in budgets):
            if self.max_total != "all":
                return BoundedDatasetSize(value=self.max_total)
            return AllAvailableDatasetSize()
        total = sum(budget.value for budget in budgets if isinstance(budget, BoundedDatasetSize))
        return BoundedDatasetSize(value=min(total, self.max_total) if self.max_total != "all" else total)

    def validate_configuration(self) -> None:
        """Check the compound and every child without resolving dataset contents."""
        super().validate_configuration()
        for child in self._configurations:
            child.validate_configuration()

    def size_caps_by_dataset(self) -> dict[str, list[tuple[str, int, Literal["dataset", "configuration", "compound"]]]]:
        """
        Describe child and combined caps for every contributed dataset.

        Returns:
            dict[str, list[tuple[str, int, Literal]]]: Ordered cap labels, counts, and provenance by source.
        """
        caps: dict[str, list[tuple[str, int, Literal["dataset", "configuration", "compound"]]]] = {}
        for child in self._configurations:
            for name, child_caps in child.size_caps_by_dataset().items():
                caps.setdefault(name, []).extend(child_caps)
        if self.max_total != "all":
            for name in self.dataset_names or [INLINE_DATASET_NAME]:
                caps.setdefault(name, []).append(("combined compound cap", self.max_total, "compound"))
        return caps

    def update_filters(self, *, filters: dict[str, list[str]]) -> None:
        """
        Merge filters into the compound and propagate them to every child configuration.

        The children run the actual ``get_seeds`` queries, so run-time filter overrides must
        reach each child to take effect.

        Args:
            filters (dict[str, list[str]]): Filters to merge, keyed by ``get_seeds`` kwarg name.
        """
        super().update_filters(filters=filters)
        for child in self._configurations:
            child.update_filters(filters=filters)

    async def get_attack_seed_groups_async(self, *, apply_sampling: bool = True) -> list[AttackSeedGroup]:
        """
        Concatenate every child's flat result, then validate and apply the global cap.

        Each child validates and samples itself; the combined result is validated against this
        compound's validators and capped by an optional compound ``max_dataset_size``.

        Args:
            apply_sampling (bool): When True (default), sample both each child and the combined
                result under ``max_dataset_size``. Pass False to resolve the full, deterministic
                dataset with no sampling at any level (propagated to children).

        Returns:
            list[AttackSeedGroup]: The combined, validated attack groups (capped when
                ``apply_sampling`` is True).

        Raises:
            DatasetConstraintError: If a child yields nothing, or the combined result fails validation.
        """
        grouped = await self.get_attack_groups_by_dataset_async(apply_sampling=apply_sampling)
        return [group for groups in grouped.values() for group in groups]

    async def get_attack_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Merge each child's by-dataset result, validate, then apply the global cap across the union.

        Args:
            apply_sampling (bool): When True (default), sample both each child and the merged
                union under ``max_dataset_size``. Pass False to resolve the full, deterministic
                dataset with no sampling at any level (propagated to children).

        Returns:
            dict[str, list[AttackSeedGroup]]: Combined groups keyed by dataset name.

        Raises:
            DatasetConstraintError: If a child yields nothing, or the combined result fails validation.
        """
        return await super().get_attack_groups_by_dataset_async(apply_sampling=apply_sampling)

    async def _resolve_attack_groups_async(self) -> _ResolvedAttackGroups:
        self.validate_configuration()
        children = tuple([await child._resolve_attack_groups_async() for child in self._configurations])
        merged: dict[str, list[AttackSeedGroup]] = {}
        for child in children:
            for name, groups in child.groups.items():
                merged.setdefault(name, []).extend(groups)
        self.validate(self._resolved_from_groups([group for groups in merged.values() for group in groups]))
        return _ResolvedAttackGroups(configuration=self, groups=merged, children=children)

    def _resolved_from_groups(self, groups: list[AttackSeedGroup]) -> ResolvedDataset:
        """
        Build a ResolvedDataset over the combined groups for compound-level validation.

        Args:
            groups (list[AttackSeedGroup]): The combined attack groups.

        Returns:
            ResolvedDataset: Carries the flattened seeds, source kind, and aggregated names.
        """
        seeds = [seed for group in groups for seed in group.seeds]
        return ResolvedDataset(seeds=seeds, source_kind=self.source_kind, dataset_names=tuple(self.dataset_names))
