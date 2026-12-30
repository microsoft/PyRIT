# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Scenario catalog and run-size planning service."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from collections import OrderedDict
from functools import lru_cache
from time import monotonic
from typing import TYPE_CHECKING, cast

from pyrit.backend.models import (
    ListRegisteredScenariosResponse,
    ListScenarioModulesResponse,
    PaginationInfo,
)
from pyrit.backend.models.datasets import (
    CompatibleDatasetListResponse,
    ScenarioDatasetLoadResponse,
    ScenarioSeedGroupSearchResponse,
    SeedGroupSummary,
)
from pyrit.backend.services.dataset_service import get_dataset_service
from pyrit.backend.services.prompt_generation_adapters import create_prompt_generation_adapters
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.backend.services.seed_group_selection import (
    ResolvedStoredSeedGroup,
    build_selected_seed_groups,
)
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.models import (
    ScenarioExactSelection,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateRequest,
    ScenarioSeedGroupSearchRequest,
    SeedGroupGenerationRequest,
    SeedGroupIssue,
    SeedGroupOutcome,
    SeedGroupSelectionError,
    SeedRecord,
    StoredSeedGroupReference,
)
from pyrit.models.catalog import (
    RegisteredScenario,
)
from pyrit.registry import (
    AttackTechniqueRegistry,
    ConverterRegistry,
    ScenarioMetadata,
    ScenarioRegistry,
    ScorerRegistry,
    TargetRegistry,
)
from pyrit.registry.resolution import reject_non_external_params
from pyrit.scenario import Scenario, override_default_adversarial_target

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Sequence

    from pyrit.models import SeedGroupQuery
    from pyrit.scenario.run.scenario_readiness_checker import ScenarioReadinessChecker

logger = logging.getLogger(__name__)
_ESTIMATE_CACHE_SIZE = 128
_ESTIMATE_CONCURRENCY = 4
_CONFIGURED_ESTIMATE_CONCURRENCY = 4
_DEFAULT_ESTIMATE_TIMEOUT_SECONDS = 3.0
_ESTIMATE_INFLIGHT_SIZE = 256
_UNAVAILABLE_CACHE_TTL_SECONDS = 30.0
_RegistryView = tuple[str | None, ...]
_EstimateCacheKey = tuple[str, int, tuple[object, int, str | None], _RegistryView]
_EstimateCacheValue = tuple[ScenarioRunSizeEstimate, float | None]
_EstimateTask = asyncio.Task[ScenarioRunSizeEstimate]
_ConfiguredEstimateKey = tuple[str, type[Scenario], str, tuple[object, int, str | None], _RegistryView]


def _registry_view() -> _RegistryView:
    """
    Describe which private entries the caller in scope sees in the registries a scenario resolves.

    Callers who see the same entries get the same view, so they share estimates; callers who see
    different entries never do. Private techniques are part of the technique ``catalog_revision``.

    Returns:
        _RegistryView: The visibility key of the target, scorer, and converter registries.
    """
    return tuple(
        registry.get_registry_singleton().instances.visibility_key
        for registry in (TargetRegistry, ScorerRegistry, ConverterRegistry)
    )


def _metadata_to_registered_scenario(
    *,
    metadata: ScenarioMetadata,
    default_run_size: ScenarioRunSizeEstimate | None = None,
) -> RegisteredScenario:
    """
    Convert a ScenarioMetadata dataclass to a ScenarioSummary Pydantic model.

    Args:
        metadata: The registry metadata for a scenario.
        default_run_size: Scenario-owned default-run estimate.

    Returns:
        RegisteredScenario: Public catalog projection.
    """
    estimate = default_run_size or ScenarioRunSizeEstimate.unavailable()
    return RegisteredScenario(
        scenario_name=metadata.registry_name,
        module=metadata.module,
        scenario_type=metadata.class_name,
        scenario_version=metadata.scenario_version,
        supports_objective_scorer=metadata.supports_objective_scorer,
        description=metadata.class_description,
        description_markdown=metadata.description_markdown,
        default_technique=metadata.default_technique,
        default_techniques=list(metadata.default_techniques),
        aggregate_techniques=list(metadata.aggregate_techniques),
        aggregate_technique_expansions={
            aggregate: list(expansion) for aggregate, expansion in metadata.aggregate_technique_expansions
        },
        all_techniques=list(metadata.all_techniques),
        max_concrete_techniques=metadata.max_concrete_techniques,
        technique_summaries=list(metadata.technique_summaries),
        default_datasets=list(metadata.default_datasets),
        dataset_options=metadata.dataset_options,
        dataset_defaults=metadata.dataset_defaults,
        exact_selection=ScenarioExactSelection(unsupported_reason=metadata.exact_selection_unsupported_reason),
        seed_group_generators=find_seed_group_generators(metadata),
        generates_default_seed_groups=metadata.generates_default_seed_groups,
        supported_parameters=[
            parameter.for_external_catalog()
            for parameter in metadata.supported_parameters
            if parameter.is_external_input
        ],
        supported_parameter_names=[parameter.name for parameter in metadata.supported_parameters],
        baseline_policy=metadata.baseline_policy,
        include_baseline_by_default=metadata.include_baseline_by_default,
        uses_default_adversarial_target=metadata.uses_default_adversarial_target,
        default_run_size=estimate,
        requirements=metadata.requirements,
    )


def find_seed_group_generators(metadata: ScenarioMetadata) -> list[str]:
    """
    Name the generators that can write seed groups a scenario runs.

    Returns:
        list[str]: Every registered generator whose seed groups meet the scenario's requirements.
    """
    if metadata.exact_selection_unsupported_reason is not None:
        return []
    placeholders = {
        name: adapter.build_seed_group_placeholder() for name, adapter in create_prompt_generation_adapters().items()
    }
    return [
        name
        for name, placeholder in placeholders.items()
        if placeholder is not None and not metadata.seed_group_requirements.check(seed_group=placeholder)
    ]


class ScenarioService:
    """Expose Scenario metadata and scenario-owned run-size planning."""

    #: How many stored rows one search reads while it looks past the rows the scan rejects. A dataset
    #: whose rows this scan can't run returns a short page instead of reading the whole dataset.
    _MAX_SEARCH_ROWS = 200

    def __init__(self) -> None:
        """Initialize registry access and the per-scenario default-estimate cache."""
        self._registry = ScenarioRegistry.get_registry_singleton()
        self._estimate_cache: OrderedDict[_EstimateCacheKey, _EstimateCacheValue] = OrderedDict()
        self._estimate_tasks: OrderedDict[_EstimateCacheKey, _EstimateTask] = OrderedDict()
        self._estimate_task_lock = asyncio.Lock()
        self._estimate_semaphore = asyncio.Semaphore(_ESTIMATE_CONCURRENCY)
        self._timed_out_estimate_workers: set[_EstimateTask] = set()
        self._configured_estimate_tasks: dict[_ConfiguredEstimateKey, _EstimateTask] = {}
        self._configured_estimate_task_lock = asyncio.Lock()
        self._configured_estimate_semaphore = asyncio.Semaphore(_CONFIGURED_ESTIMATE_CONCURRENCY)

    def outstanding_estimates(self) -> int:
        """Return the number of owned background estimates still running."""
        tasks = {
            *self._estimate_tasks.values(),
            *self._configured_estimate_tasks.values(),
            *self._timed_out_estimate_workers,
        }
        return sum(not task.done() for task in tasks)

    async def close_async(self) -> None:
        """Drain shielded estimates before discarding the registry and cache."""
        tasks = {
            *self._estimate_tasks.values(),
            *self._configured_estimate_tasks.values(),
            *self._timed_out_estimate_workers,
        }
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._estimate_cache.clear()

    async def list_scenarios_async(
        self,
        *,
        limit: int = 50,
        cursor: str | None = None,
        include_estimates: bool = True,
    ) -> ListRegisteredScenariosResponse:
        """
        List scenarios with optional default estimates and cursor pagination.

        Args:
            limit: Maximum number of scenarios to return.
            cursor: Scenario name after which the page starts.
            include_estimates: Whether to wait for default run-size estimates.

        Returns:
            ListRegisteredScenariosResponse: The requested catalog page.
        """
        all_metadata = self._registry.get_all_registered_class_metadata()
        all_summaries = [_metadata_to_registered_scenario(metadata=metadata) for metadata in all_metadata]

        page, has_more = self._paginate(items=all_summaries, cursor=cursor, limit=limit)
        if include_estimates:
            metadata_by_name = {metadata.registry_name: metadata for metadata in all_metadata}
            estimates = await asyncio.gather(
                *(
                    self._get_default_run_size_estimate_async(metadata=metadata_by_name[item.scenario_name])
                    for item in page
                )
            )
            page = [
                item.model_copy(
                    update={
                        "default_run_size": estimate,
                    }
                )
                for item, estimate in zip(page, estimates, strict=True)
            ]
        next_cursor = page[-1].scenario_name if has_more and page else None
        return ListRegisteredScenariosResponse(
            items=page,
            pagination=PaginationInfo(
                limit=limit,
                has_more=has_more,
                next_cursor=next_cursor,
                prev_cursor=cursor,
            ),
        )

    def list_modules(self) -> ListScenarioModulesResponse:
        """
        List the built-in scenario packages for grouping the catalog.

        Returns:
            ListScenarioModulesResponse: Packages with at least one registered scenario.
        """
        return ListScenarioModulesResponse(items=self._registry.list_modules())

    async def get_scenario_async(self, *, scenario_name: str) -> RegisteredScenario | None:
        """
        Get one scenario and its cached default estimate.

        Returns:
            RegisteredScenario | None: The catalog entry, or None when it is not registered.
        """
        metadata = self._registry.get_registered_class_metadata(scenario_name)
        if metadata is not None:
            estimate = await self._get_default_run_size_estimate_async(metadata=metadata)
            return _metadata_to_registered_scenario(metadata=metadata, default_run_size=estimate)
        return None

    async def estimate_scenario_run_size_async(
        self,
        *,
        scenario_name: str,
        request: ScenarioRunSizeEstimateRequest,
    ) -> ScenarioRunSizeEstimate | None:
        """
        Estimate one configured scenario without creating a run.

        Args:
            scenario_name: Registered scenario name.
            request: Request-specific techniques, datasets, baseline, and parameters.

        Returns:
            ScenarioRunSizeEstimate | None: Estimate, or ``None`` when the scenario is unknown.
        """
        try:
            scenario_class = self._registry.get_class(scenario_name)
        except KeyError:
            return None
        if request.scenario_params:
            reject_non_external_params(
                params=request.scenario_params,
                declared=scenario_class.supported_parameters(),
                owner=scenario_name,
            )

        estimate_key = self._build_configured_estimate_key(
            scenario_name=scenario_name, scenario_class=scenario_class, request=request
        )
        task_lock = getattr(self, "_configured_estimate_task_lock", None)
        if task_lock is None:
            task_lock = asyncio.Lock()
            self._configured_estimate_task_lock = task_lock
        async with task_lock:
            tasks = getattr(self, "_configured_estimate_tasks", None)
            if tasks is None:
                tasks = {}
                self._configured_estimate_tasks = tasks
            task = tasks.get(estimate_key)
            if task is None:
                # The estimate runs as the requesting caller. Its key holds what that caller can see, so it is
                # shared only with callers who see the same entries.
                task = asyncio.create_task(
                    self._run_configured_estimate_with_capacity_async(
                        scenario_name=scenario_name,
                        request=request,
                    )
                )
                tasks[estimate_key] = task

                def clear_estimate_task(completed_task: _EstimateTask) -> None:
                    self._clear_configured_estimate_task(task=completed_task, estimate_key=estimate_key)

                task.add_done_callback(clear_estimate_task)

        await asyncio.wait({task})
        estimate = task.result()
        assert isinstance(estimate, ScenarioRunSizeEstimate)
        return estimate

    async def load_datasets_async(
        self, *, scenario_name: str, request: ScenarioRunSizeEstimateRequest
    ) -> ScenarioDatasetLoadResponse | None:
        """
        Load the datasets a launch of this request would load first: the ones that aren't stored.

        Returns:
            ScenarioDatasetLoadResponse | None: Selected metadata, or None for an unknown scenario.

        Raises:
            SeedGroupSelectionError: ``conflicting_mode`` if the request holds a list or a generator, which have
                nothing to load.
        """
        if isinstance(request.seed_groups, (list, SeedGroupGenerationRequest)):
            raise SeedGroupSelectionError(
                code="conflicting_mode",
                detail="Only a query has datasets to load. Send one in seed_groups, or omit it.",
            )
        try:
            scenario_class = self._registry.get_class(scenario_name)
        except KeyError:
            return None
        reject_non_external_params(
            params=request.scenario_params or {},
            declared=scenario_class.supported_parameters(),
            owner=scenario_name,
        )
        async with self._configured_scenario_async(
            scenario_name=scenario_name,
            request=request,
            seed_groups=request.seed_groups,
        ) as scenario:
            settings = await scenario.load_datasets_async()
        metadata = await get_dataset_service().list_datasets_async()
        names = {*settings.required_datasets, *settings.dataset_names}
        return ScenarioDatasetLoadResponse(
            settings=settings, items=[item for item in metadata.items if item.name in names]
        )

    async def list_compatible_datasets_async(self, *, scenario_name: str) -> CompatibleDatasetListResponse | None:
        """
        List the catalog datasets to offer for the scenario, independently of launch-form settings.

        The scenario decides compatibility from stored catalog facts without fetching providers.

        Returns:
            CompatibleDatasetListResponse | None: The offered catalog entries and the stored datasets left
                out, or None for an unknown scenario.
        """
        try:
            self._registry.get_class(scenario_name)
        except KeyError:
            return None
        scenario = await asyncio.to_thread(self._registry.create_instance, scenario_name)
        metadata = await get_dataset_service().list_datasets_async()
        named = [item for item in metadata.items if item.dataset_name is not None]
        async with self._configured_estimate_semaphore:
            compatible = set(
                await scenario.datasets.list_compatible_async(
                    dataset_names=[item.name for item in named],
                    loaded_dataset_names={item.name for item in named if item.loaded},
                )
            )
        items = [item for item in named if item.name in compatible]
        return CompatibleDatasetListResponse(
            items=items,
            searchable_dataset_names=scenario.datasets.list_searchable(
                seed_types_by_dataset={item.name: item.seed_types for item in items}
            ),
            incompatible_dataset_names=[item.name for item in named if item.loaded and item.name not in compatible],
        )

    async def search_seed_groups_async(
        self, *, scenario_name: str, request: ScenarioSeedGroupSearchRequest
    ) -> ScenarioSeedGroupSearchResponse | None:
        """
        Find stored seed groups for an exact list for the scenario, marked with their issues.

        The scenario is built once with the request's scan settings and resolves them before any row is
        read, so settings that don't resolve fail the search. Whether the settings can run, such as a
        missing required technique, is readiness's answer. The page is the dataset service's seed-group
        listing, and its rows are built into seed groups from the members the page read, so the search reads
        them once. The scenario's readiness checks those seed groups, so each row is marked with the issues an
        exact list of the page's rows reports. A row that can't form one seed group is marked ``rejected``.

        A rejected row is one this scan won't send at all, so the page leaves it out and reads on until it
        holds a full page, nothing is left, or it has read :attr:`_MAX_SEARCH_ROWS`. ``include_rejected``
        lists those rows instead, with their reasons. A row a technique skips or adapts always stays listed.
        ``total`` counts the matching rows before any is left out.

        Returns:
            ScenarioSeedGroupSearchResponse | None: The marked page, or None for an unknown scenario.

        Raises:
            SeedGroupSelectionError: ``unsupported`` if the scenario doesn't run exact seed-group lists.
            MemoryDataException: If a row's stored seeds are damaged.
            ValueError: If the scan settings don't resolve, a dataset isn't loaded, or the cursor is invalid.
        """
        try:
            scenario_class = self._registry.get_class(scenario_name)
        except KeyError:
            return None
        reject_non_external_params(
            params=request.scenario_params or {}, declared=scenario_class.supported_parameters(), owner=scenario_name
        )
        async with self._configured_scenario_async(scenario_name=scenario_name, request=request) as scenario:
            if (reason := scenario.get_exact_selection_unsupported_reason()) is not None:
                raise SeedGroupSelectionError(code="unsupported", detail=reason)
            readiness_checker = scenario.readiness_checker
            await self._require_loaded_async(request.dataset_names)
            items: list[SeedGroupSummary] = []
            issues: list[SeedGroupIssue] = []
            cursor, read, total = request.cursor, 0, 0
            # The next page starts after every row read, left out or not, so no row is read twice.
            pagination = PaginationInfo(limit=request.limit, has_more=False, prev_cursor=request.cursor)
            while True:
                page, members = await get_dataset_service().list_seed_groups_async(
                    dataset_names=request.dataset_names,
                    limit=request.limit - len(items),
                    cursor=cursor,
                    search=request.search,
                    data_types=request.data_types,
                    harm_categories=request.harm_categories,
                    seed_types=request.seed_types,
                )
                found = await self._mark_rows_async(
                    readiness_checker=readiness_checker, items=page.items, members=members
                )
                read += len(page.items)
                total, cursor = page.total, page.pagination.next_cursor
                pagination = page.pagination.model_copy(
                    update={"limit": request.limit, "prev_cursor": request.cursor}
                )
                if request.include_rejected:
                    items, issues = list(page.items), found
                    break
                self._keep_rows(found, page_items=page.items, items=items, issues=issues)
                if not page.items or len(items) >= request.limit or cursor is None or read >= self._MAX_SEARCH_ROWS:
                    break
        return ScenarioSeedGroupSearchResponse(
            items=items,
            pagination=pagination,
            total=total,
            seed_group_issues=issues,
        )

    @staticmethod
    def _keep_rows(
        found: Sequence[SeedGroupIssue],
        *,
        page_items: Sequence[SeedGroupSummary],
        items: list[SeedGroupSummary],
        issues: list[SeedGroupIssue],
    ) -> None:
        """Add the rows this scan can send, with their issues renumbered to their place in the page."""
        rejected = {issue.index for issue in found if issue.outcome is SeedGroupOutcome.REJECTED}
        for index, item in enumerate(page_items):
            if index in rejected:
                continue
            issues.extend(
                issue.model_copy(update={"index": len(items)}) for issue in found if issue.index == index
            )
            items.append(item)

    async def _mark_rows_async(
        self,
        *,
        readiness_checker: ScenarioReadinessChecker,
        items: Sequence[SeedGroupSummary],
        members: Sequence[Sequence[SeedRecord]],
    ) -> list[SeedGroupIssue]:
        """
        Build the found rows into seed groups and say what the scenario does with each, by row position.

        A row that can't form one seed group is marked ``rejected`` with its reason, as an exact list
        holding it is refused, and the other rows are checked without it.

        Returns:
            list[SeedGroupIssue]: The rows' issues, in row order.
        """
        rows = [
            ResolvedStoredSeedGroup(
                reference=StoredSeedGroupReference(
                    dataset_name=item.dataset_name or None, group_id=item.group_id, fingerprint=item.fingerprint
                ),
                members=tuple(seeds),
            )
            for item, seeds in zip(items, members, strict=True)
        ]
        groups, failures = await asyncio.to_thread(build_selected_seed_groups, rows, inspect_only=True)
        issues = [
            SeedGroupIssue(index=problem.index, outcome=SeedGroupOutcome.REJECTED, reason=problem.detail)
            for failure in failures
            for problem in failure.problems
        ]
        if not groups:
            return issues
        async with self._configured_estimate_semaphore:
            found = await readiness_checker.check_seed_groups_async(list(groups.values()))
        # These count positions among the rows that formed seed groups.
        rows_with_groups = list(groups)
        issues.extend(issue.model_copy(update={"index": rows_with_groups[issue.index]}) for issue in found)
        return sorted(issues, key=lambda issue: issue.index)

    @staticmethod
    async def _require_loaded_async(dataset_names: Sequence[str]) -> None:
        """
        Refuse to search a dataset that isn't loaded, rather than find nothing in it.

        Raises:
            ValueError: If a name isn't a loaded named dataset.
        """
        loaded = await get_dataset_service().list_loaded_dataset_names_async()
        unloaded = [name for name in dataset_names if name not in loaded]
        if unloaded:
            raise ValueError(f"These datasets aren't loaded: {', '.join(unloaded)}.")

    @contextlib.asynccontextmanager
    async def _configured_scenario_async(
        self,
        *,
        scenario_name: str,
        request: ScenarioRunSizeEstimateRequest | ScenarioSeedGroupSearchRequest,
        seed_groups: SeedGroupQuery | None = None,
    ) -> AsyncGenerator[Scenario, None]:
        """
        Build a scenario configured with the request's scan settings, inside its adversarial-target scope.

        Args:
            scenario_name: Registered scenario name.
            request: Targets, techniques, baseline, objective scorer, and parameters.
            seed_groups: The query to configure it with.

        Yields:
            Scenario: The configured, uninitialized scenario, while the request's adversarial target is the default.
        """
        scenario_class = self._registry.get_class(scenario_name)
        resolver = ScenarioConfigurationResolver()
        objective_target = resolver.resolve_target(target_name=request.target_name) if request.target_name else None
        adversarial_target = resolver.resolve_adversarial_target(target_name=request.adversarial_target_name)
        with override_default_adversarial_target(adversarial_target):
            kwargs = await resolver.resolve_configuration_async(
                scenario_name=scenario_name,
                scenario_class=scenario_class,
                objective_target=objective_target,
                scoring_target_name=request.scoring_target_name,
                techniques=request.techniques,
                technique_override=request.technique_override,
                seed_groups=seed_groups,
                include_baseline=request.include_baseline,
                scenario_params=request.scenario_params,
            )
            constructor_kwargs = resolver.resolve_constructor_kwargs(
                scenario_class=scenario_class, objective_scorer=request.objective_scorer
            )
            scenario = await asyncio.to_thread(self._registry.create_instance, scenario_name, **constructor_kwargs)
            scenario.set_params_from_args(args={**(request.scenario_params or {}), **kwargs})
            yield scenario

    async def _get_default_run_size_estimate_async(self, *, metadata: ScenarioMetadata) -> ScenarioRunSizeEstimate:
        """Return a cached, cancellation-safe scenario-owned estimate for the requesting caller."""
        cache_key = (
            metadata.registry_name,
            metadata.scenario_version,
            AttackTechniqueRegistry.get_registry_singleton().catalog_revision,
            _registry_view(),
        )
        cache = getattr(self, "_estimate_cache", None)
        if cache is None:
            cache = OrderedDict()
            self._estimate_cache = cache
        while True:
            cached = self._read_estimate_cache(cache_key=cache_key)
            if cached is not None:
                return cached

            task_lock = getattr(self, "_estimate_task_lock", None)
            if task_lock is None:
                task_lock = asyncio.Lock()
                self._estimate_task_lock = task_lock
            wait_for_capacity: _EstimateTask | None = None
            task: _EstimateTask | None = None
            async with task_lock:
                cached = self._read_estimate_cache(cache_key=cache_key)
                if cached is not None:
                    return cached

                # Only __init__ and the fallback below set this attribute, both with this type.
                tasks = cast(
                    "OrderedDict[_EstimateCacheKey, _EstimateTask] | None", getattr(self, "_estimate_tasks", None)
                )
                if tasks is None:
                    tasks = OrderedDict[_EstimateCacheKey, _EstimateTask]()
                    self._estimate_tasks = tasks
                for completed_key in [key for key, candidate in tasks.items() if candidate.done()]:
                    del tasks[completed_key]
                task = tasks.get(cache_key)
                if task is None:
                    if len(tasks) >= _ESTIMATE_INFLIGHT_SIZE:
                        wait_for_capacity = next(iter(tasks.values()))
                    else:
                        task = asyncio.create_task(
                            self._compute_default_run_size_estimate_async(
                                scenario_name=metadata.registry_name,
                                cache_key=cache_key,
                            )
                        )
                        tasks[cache_key] = task

                        def clear_estimate_task(completed_task: _EstimateTask) -> None:
                            self._clear_estimate_task(task=completed_task, cache_key=cache_key)

                        task.add_done_callback(clear_estimate_task)

            if task is not None:
                estimate = await asyncio.shield(task)
                assert isinstance(estimate, ScenarioRunSizeEstimate)
                return estimate
            if wait_for_capacity is not None:
                await asyncio.shield(wait_for_capacity)

    def _read_estimate_cache(self, *, cache_key: _EstimateCacheKey) -> ScenarioRunSizeEstimate | None:
        """Return a live cached estimate and discard expired unavailable entries."""
        cache = self._estimate_cache
        cached = cache.get(cache_key)
        if cached is None:
            return None
        estimate, expires_at = cached
        if expires_at is not None and monotonic() >= expires_at:
            del cache[cache_key]
            return None
        cache.move_to_end(cache_key)
        return estimate

    async def _compute_default_run_size_estimate_async(
        self,
        *,
        scenario_name: str,
        cache_key: _EstimateCacheKey,
    ) -> ScenarioRunSizeEstimate:
        """
        Construct and estimate one scenario in a worker thread, so a slow one doesn't block the server.

        Returns:
            ScenarioRunSizeEstimate: Scenario-owned estimate.
        """
        semaphore = getattr(self, "_estimate_semaphore", None)
        if semaphore is None:
            semaphore = asyncio.Semaphore(_ESTIMATE_CONCURRENCY)
            self._estimate_semaphore = semaphore
        await semaphore.acquire()
        construction_complete = asyncio.Event()
        execution_timed_out = asyncio.Event()
        try:
            worker_task = asyncio.create_task(
                self._run_default_estimate_with_capacity_async(
                    scenario_name=scenario_name,
                    semaphore=semaphore,
                    construction_complete=construction_complete,
                    execution_timed_out=execution_timed_out,
                )
            )
        except Exception:
            semaphore.release()
            raise
        try:
            completed, _ = await asyncio.wait(
                {worker_task},
                timeout=_DEFAULT_ESTIMATE_TIMEOUT_SECONDS,
            )
            if completed:
                estimate = worker_task.result()
            else:
                raise TimeoutError
        except TimeoutError:
            execution_timed_out.set()
            if construction_complete.is_set():
                worker_task.cancel()
            self._track_timed_out_estimate_worker(worker_task)
            logger.warning(
                "Default-run estimate timed out for scenario '%s' after %.1f seconds",
                scenario_name,
                _DEFAULT_ESTIMATE_TIMEOUT_SECONDS,
            )
            estimate = ScenarioRunSizeEstimate.unavailable(
                note="The default estimate timed out; open the scenario to calculate the configured run size."
            )
        except asyncio.CancelledError:
            execution_timed_out.set()
            if construction_complete.is_set():
                worker_task.cancel()
            self._track_timed_out_estimate_worker(worker_task)
            raise
        except Exception as exc:
            logger.warning("Default-run estimate failed for scenario '%s': %s", scenario_name, exc)
            estimate = ScenarioRunSizeEstimate.unavailable(
                note=f"The scenario could not resolve its default inputs for estimation ({type(exc).__name__})."
            )

        expires_at = monotonic() + _UNAVAILABLE_CACHE_TTL_SECONDS if estimate.estimated_attack_count is None else None
        cache = self._estimate_cache
        cache[cache_key] = (estimate, expires_at)
        cache.move_to_end(cache_key)
        while len(cache) > _ESTIMATE_CACHE_SIZE:
            cache.popitem(last=False)
        return estimate

    async def _run_default_estimate_with_capacity_async(
        self,
        *,
        scenario_name: str,
        semaphore: asyncio.Semaphore,
        construction_complete: asyncio.Event,
        execution_timed_out: asyncio.Event,
    ) -> ScenarioRunSizeEstimate:
        """
        Run one default estimate and release its capacity only after the worker exits.

        Returns:
            ScenarioRunSizeEstimate: The authoritative scenario estimate.
        """
        try:
            return await self._run_default_estimate_async(
                scenario_name=scenario_name,
                construction_complete=construction_complete,
                execution_timed_out=execution_timed_out,
            )
        finally:
            semaphore.release()

    async def _run_default_estimate_async(
        self,
        *,
        scenario_name: str,
        construction_complete: asyncio.Event,
        execution_timed_out: asyncio.Event,
    ) -> ScenarioRunSizeEstimate:
        """
        Run one default estimate.

        Returns:
            ScenarioRunSizeEstimate: The authoritative scenario estimate.
        """
        try:
            scenario = await asyncio.to_thread(self._registry.create_instance, scenario_name)
        finally:
            construction_complete.set()
        if execution_timed_out.is_set():
            raise asyncio.CancelledError
        return await run_legacy_sync_async(scenario.get_default_run_size_estimate)

    def _clear_estimate_task(self, *, task: _EstimateTask, cache_key: _EstimateCacheKey) -> None:
        """Remove a completed single-flight task without disturbing a replacement."""
        tasks = self._estimate_tasks
        if tasks.get(cache_key) is task:
            del tasks[cache_key]

    def _track_timed_out_estimate_worker(self, task: _EstimateTask) -> None:
        """Retain a timed-out worker until its non-cancellable blocking work exits."""
        workers = getattr(self, "_timed_out_estimate_workers", None)
        if workers is None:
            workers = set()
            self._timed_out_estimate_workers = workers
        workers.add(task)
        task.add_done_callback(self._clear_timed_out_estimate_worker)

    def _clear_timed_out_estimate_worker(self, task: _EstimateTask) -> None:
        """Release a completed timed-out worker reference and retrieve any exception."""
        self._timed_out_estimate_workers.discard(task)
        if not task.cancelled():
            task.exception()

    async def _run_configured_estimate_with_capacity_async(
        self,
        *,
        scenario_name: str,
        request: ScenarioRunSizeEstimateRequest,
    ) -> ScenarioRunSizeEstimate:
        """
        Run one configured estimate within its independent capacity bound.

        Returns:
            ScenarioRunSizeEstimate: The configured scenario estimate.
        """
        semaphore = getattr(self, "_configured_estimate_semaphore", None)
        if semaphore is None:
            semaphore = asyncio.Semaphore(_CONFIGURED_ESTIMATE_CONCURRENCY)
            self._configured_estimate_semaphore = semaphore
        async with semaphore:
            return await self._estimate_configured_run_size_async(
                scenario_name=scenario_name,
                request=request,
            )

    def _clear_configured_estimate_task(
        self,
        *,
        task: _EstimateTask,
        estimate_key: _ConfiguredEstimateKey,
    ) -> None:
        """Remove a completed configured estimate task without disturbing a replacement."""
        tasks = self._configured_estimate_tasks
        if tasks.get(estimate_key) is task:
            del tasks[estimate_key]
        if not task.cancelled():
            task.exception()

    async def _estimate_configured_run_size_async(
        self,
        *,
        scenario_name: str,
        request: ScenarioRunSizeEstimateRequest,
    ) -> ScenarioRunSizeEstimate:
        """
        Resolve one request on the owning event loop, and estimate it in a worker thread.

        Returns:
            ScenarioRunSizeEstimate: Request-specific scenario estimate.
        """
        scenario_class = self._registry.get_class(scenario_name)
        resolver = ScenarioConfigurationResolver()
        objective_target = resolver.resolve_target(target_name=request.target_name) if request.target_name else None
        adversarial_target = resolver.resolve_adversarial_target(target_name=request.adversarial_target_name)
        with override_default_adversarial_target(adversarial_target):
            estimate_kwargs = await resolver.resolve_configuration_async(
                scenario_name=scenario_name,
                scenario_class=scenario_class,
                objective_target=objective_target,
                scoring_target_name=request.scoring_target_name,
                techniques=request.techniques,
                technique_override=request.technique_override,
                seed_groups=request.seed_groups,
                include_baseline=request.include_baseline,
                scenario_params=request.scenario_params,
                inspect_only=True,
            )
            return await self._registry.create_and_estimate_async(
                name=scenario_name,
                scenario_params=request.scenario_params or {},
                constructor_kwargs=resolver.resolve_constructor_kwargs(
                    scenario_class=scenario_class, objective_scorer=request.objective_scorer
                ),
                **estimate_kwargs,
            )

    @staticmethod
    def _paginate(
        *,
        items: list[RegisteredScenario],
        cursor: str | None,
        limit: int,
    ) -> tuple[list[RegisteredScenario], bool]:
        """
        Apply scenario-name cursor pagination.

        Returns:
            tuple[list[RegisteredScenario], bool]: The page and whether another page exists.
        """
        start_idx = 0
        if cursor:
            for i, item in enumerate(items):
                if item.scenario_name == cursor:
                    start_idx = i + 1
                    break
            else:
                # A cursor naming no registered scenario must not silently
                # restart at the first page, which would serve duplicate rows.
                raise ValueError("The cursor is not valid for the scenario catalog")
        page = items[start_idx : start_idx + limit]
        has_more = len(items) > start_idx + limit
        return page, has_more

    @staticmethod
    def _build_configured_estimate_key(
        *,
        scenario_name: str,
        scenario_class: type[Scenario],
        request: ScenarioRunSizeEstimateRequest,
    ) -> _ConfiguredEstimateKey:
        """
        Build a stable key for semantically identical configured estimate requests.

        Returns:
            _ConfiguredEstimateKey: Scenario identity, canonical request JSON, and the caller's view of the registries.
        """
        request_json = json.dumps(
            request.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return (
            scenario_name,
            scenario_class,
            request_json,
            AttackTechniqueRegistry.get_registry_singleton().catalog_revision,
            _registry_view(),
        )


@lru_cache(maxsize=1)
def get_scenario_service() -> ScenarioService:
    """
    Get the process-wide Scenario service.

    Returns:
        ScenarioService: The cached service instance.
    """
    return ScenarioService()
