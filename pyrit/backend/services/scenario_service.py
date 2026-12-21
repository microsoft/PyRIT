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
from typing import TYPE_CHECKING, Protocol, cast

from pyrit.backend.models import (
    DatasetInfo,
    DatasetListResponse,
    ListRegisteredScenariosResponse,
    ListScenarioModulesResponse,
    PaginationInfo,
)
from pyrit.backend.models.datasets import ScenarioDatasetLoadResponse, ScenarioSeedGroupSearchResponse
from pyrit.backend.services.dataset_example_selection import (
    ResolvedDatasetExample,
    build_selected_seed_groups,
    selected_groups_dataset_configuration,
)
from pyrit.backend.services.dataset_service import get_dataset_service
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.models import (
    DatasetExampleReference,
    DatasetExampleSelection,
    DatasetExampleSelectionError,
    ScenarioDatasetRequest,
    ScenarioExactSelection,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateRequest,
    ScenarioSeedGroupSearchRequest,
    SeedGroupIssue,
    SeedGroupOutcome,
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
from pyrit.scenario.core import Scenario, override_default_adversarial_target

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Awaitable, Collection, Sequence

    from pyrit.scenario import DatasetAttackConfiguration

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


class _DatasetChooser(Protocol):
    """A scenario method that picks dataset names from the named catalog datasets and the loaded ones."""

    def __call__(
        self, *, dataset_names: Sequence[str], loaded_dataset_names: Collection[str]
    ) -> Awaitable[list[str]]: ...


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
    )


class ScenarioService:
    """Expose Scenario metadata and scenario-owned run-size planning."""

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
        Resolve the same source selection as launch and load only its missing datasets.

        Returns:
            ScenarioDatasetLoadResponse | None: Selected metadata, or None for an unknown scenario.
        """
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
            datasets=request.dataset_request,
            example_selection=request.example_selection,
            reject_exact_selection=True,
        ) as scenario:
            settings = await scenario.load_datasets_async()
        metadata = await get_dataset_service().list_datasets_async()
        names = {source.name for source in settings.sources}
        return ScenarioDatasetLoadResponse(
            settings=settings, items=[item for item in metadata.items if item.name in names]
        )

    async def list_compatible_datasets_async(self, *, scenario_name: str) -> DatasetListResponse | None:
        """
        List the catalog datasets the scenario can run, independently of launch-form settings.

        The scenario decides compatibility from stored catalog facts without fetching providers.

        Returns:
            DatasetListResponse | None: The runnable catalog entries, or None for an unknown scenario.
        """
        try:
            self._registry.get_class(scenario_name)
        except KeyError:
            return None
        async with self._configured_scenario_async(
            scenario_name=scenario_name, request=ScenarioRunSizeEstimateRequest()
        ) as scenario:
            items = await self._list_chosen_datasets_async(choose=scenario.get_compatible_dataset_names_async)
        return DatasetListResponse(items=items)

    async def search_seed_groups_async(
        self, *, scenario_name: str, request: ScenarioSeedGroupSearchRequest
    ) -> ScenarioSeedGroupSearchResponse | None:
        """
        Find stored seed groups for an exact list for the scenario, marked with their issues.

        The page is the dataset service's seed-group listing; only the default scope and the marks are the
        scenario's. By default the search reads the loaded datasets the scenario draws from under the
        request's scan settings; requested ``dataset_names`` may name any loaded named dataset instead. The
        response names the datasets in catalog order. Each row is marked with the issues the estimate of an
        exact list of the page's rows reports, under the same settings, and the note names the selected
        techniques the marks leave out. A row that can't be built into a seed group is marked
        ``rejected``. Rows are built from the members the page read, so the search reads them once. Rows
        with issues stay listed, so ``total`` and paging stay exact. Scan settings the scenario's
        requirements reject as a whole fail the search before any row is read, as they fail the estimate.

        Returns:
            ScenarioSeedGroupSearchResponse | None: The marked page, or None for an unknown scenario.

        Raises:
            DatasetExampleSelectionError: ``unsupported`` if the scenario doesn't run exact seed-group lists.
            ValueError: If the technique selection or objective target fails the scenario's requirements, a
                requested dataset isn't loaded, the search would read more datasets than one read covers, or
                the cursor is invalid.
        """
        try:
            scenario_class = self._registry.get_class(scenario_name)
        except KeyError:
            return None
        unsupported_reason = scenario_class.get_exact_selection_unsupported_reason()
        if unsupported_reason is not None:
            raise DatasetExampleSelectionError(code="unsupported", detail=unsupported_reason)
        reject_non_external_params(
            params=request.scenario_params or {}, declared=scenario_class.supported_parameters(), owner=scenario_name
        )
        dataset_names = await self._get_search_datasets_async(scenario_name=scenario_name, request=request)
        page, members = await get_dataset_service().list_seed_groups_async(
            dataset_names=dataset_names,
            cursor_scope=scenario_name,
            limit=request.limit,
            cursor=request.cursor,
            search=request.search,
            data_types=request.data_types,
            harm_categories=request.harm_categories,
            seed_types=request.seed_types,
        )
        found = ScenarioSeedGroupSearchResponse(
            items=page.items, pagination=page.pagination, total=page.total, dataset_names=dataset_names
        )
        if not page.items:
            return found
        rows = [
            ResolvedDatasetExample(
                # An exact-list reference still names its dataset by selection key.
                reference=DatasetExampleReference(
                    selection_key=f"dataset:named:{item.dataset_name}" if item.dataset_name else "dataset:unnamed",
                    example_id=item.example_id,
                    fingerprint=item.fingerprint,
                ),
                members=tuple(seeds),
            )
            for item, seeds in zip(page.items, members, strict=True)
        ]
        issues, note = await self._get_row_issues_async(scenario_name=scenario_name, request=request, rows=rows)
        return found.model_copy(update={"seed_group_issues": issues, "note": note})

    async def _get_row_issues_async(
        self,
        *,
        scenario_name: str,
        request: ScenarioSeedGroupSearchRequest,
        rows: list[ResolvedDatasetExample],
    ) -> tuple[list[SeedGroupIssue], str | None]:
        """
        Estimate an exact list of found rows and return its issues by row position, with what they leave out.

        Each row is built once from the members the page read. A row that can't be built into a
        seed group is marked ``rejected`` with its reason, as an exact list holding it is refused,
        and the other rows are estimated without it, so one malformed row doesn't fail the page.
        The note covers only the marks: the estimate's counts and launch verdicts are about a list
        nobody has picked yet.

        Returns:
            tuple[list[SeedGroupIssue], str | None]: The rows' issues, in row order, and a note naming
                the selected techniques the issues leave out, or None when they leave none out.
        """
        groups, failures = await asyncio.to_thread(build_selected_seed_groups, rows, inspect_only=True)
        rejected = [
            SeedGroupIssue(index=problem.index, outcome=SeedGroupOutcome.REJECTED, reason=problem.detail)
            for failure in failures
            for problem in failure.problems
        ]
        if not groups:
            return rejected, None
        positions = list(groups)
        estimate = await self._run_configured_estimate_with_capacity_async(
            scenario_name=scenario_name,
            request=request.to_estimate_request(),
            dataset_config=selected_groups_dataset_configuration(list(groups.values())),
        )
        estimated = [issue.model_copy(update={"index": positions[issue.index]}) for issue in estimate.seed_group_issues]
        left_out = estimate.unresolved_techniques
        note = (
            f"The marks leave out {', '.join(left_out)}, which can't be resolved before the run starts."
            if left_out
            else None
        )
        return sorted([*rejected, *estimated], key=lambda issue: issue.index), note

    async def _get_search_datasets_async(
        self, *, scenario_name: str, request: ScenarioSeedGroupSearchRequest
    ) -> list[str]:
        """
        Find the loaded datasets a search reads under the request's scan settings.

        The scenario checks the scan settings and picks the default scope. Requested names replace that
        scope and may name any loaded named dataset: an exact list takes rows from any of them, and its
        estimate marks the rows the scenario can't run.

        Returns:
            list[str]: The datasets' names, in catalog order.

        Raises:
            ValueError: If a requested name isn't a loaded named dataset.
        """
        requested = request.dataset_names
        async with self._configured_scenario_async(scenario_name=scenario_name, request=request) as scenario:

            async def choose_async(*, dataset_names: Sequence[str], loaded_dataset_names: Collection[str]) -> list[str]:
                # Picking the default scope also checks the scan settings, so it runs even when names replace it.
                default_scope = await scenario.get_exact_selection_dataset_names_async(
                    dataset_names=dataset_names, loaded_dataset_names=loaded_dataset_names
                )
                if requested is None:
                    return default_scope
                unloaded = [name for name in requested if name not in loaded_dataset_names]
                if unloaded:
                    raise ValueError(f"These datasets aren't loaded: {', '.join(unloaded)}.")
                return list(requested)

            items = await self._list_chosen_datasets_async(choose=choose_async)
        return [item.name for item in items]

    @contextlib.asynccontextmanager
    async def _configured_scenario_async(
        self,
        *,
        scenario_name: str,
        request: ScenarioRunSizeEstimateRequest | ScenarioSeedGroupSearchRequest,
        datasets: ScenarioDatasetRequest | None = None,
        example_selection: DatasetExampleSelection | None = None,
        reject_exact_selection: bool = False,
    ) -> AsyncGenerator[Scenario, None]:
        """
        Build a scenario configured with the request's scan settings, inside its adversarial-target scope.

        Args:
            scenario_name: Registered scenario name.
            request: Targets, techniques, baseline, objective scorer, and parameters.
            datasets: Named-dataset edits to apply.
            example_selection: An exact selection to resolve.
            reject_exact_selection: Reject any exact selection, for the dataset load route.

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
                datasets=datasets,
                example_selection=example_selection,
                include_baseline=request.include_baseline,
                reject_exact_selection=reject_exact_selection,
                scenario_params=request.scenario_params,
            )
            constructor_kwargs = resolver.resolve_constructor_kwargs(
                scenario_class=scenario_class, objective_scorer=request.objective_scorer
            )
            scenario = await asyncio.to_thread(self._registry.create_instance, scenario_name, **constructor_kwargs)
            scenario.set_params_from_args(args={**(request.scenario_params or {}), **kwargs})
            yield scenario

    async def _list_chosen_datasets_async(self, *, choose: _DatasetChooser) -> list[DatasetInfo]:
        """
        List the named catalog datasets a scenario chooses, in catalog order.

        Args:
            choose: The scenario's chooser, given every named dataset and the loaded ones.

        Returns:
            list[DatasetInfo]: The chosen catalog entries.
        """
        metadata = await get_dataset_service().list_datasets_async()
        named = [item for item in metadata.items if item.selection_key != "dataset:unnamed"]
        async with self._configured_estimate_semaphore:
            chosen = set(
                await choose(
                    dataset_names=[item.name for item in named],
                    loaded_dataset_names={item.name for item in named if item.loaded},
                )
            )
        return [item for item in named if item.name in chosen]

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
        Construct and estimate one scenario on the owning event loop.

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
        return await scenario.get_default_run_size_estimate_async()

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
        dataset_config: DatasetAttackConfiguration | None = None,
    ) -> ScenarioRunSizeEstimate:
        """
        Run one configured estimate within its independent capacity bound.

        Args:
            scenario_name: Registered scenario name.
            request: The scan settings and population to estimate.
            dataset_config: A population already built, such as a search page's rows, to estimate
                instead of the request's.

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
                dataset_config=dataset_config,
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
        dataset_config: DatasetAttackConfiguration | None = None,
    ) -> ScenarioRunSizeEstimate:
        """
        Resolve and estimate one request on the owning event loop.

        Args:
            scenario_name: Registered scenario name.
            request: The scan settings and population to estimate.
            dataset_config: A population already built to estimate instead of the request's.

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
                datasets=request.dataset_request,
                example_selection=request.example_selection,
                include_baseline=request.include_baseline,
                scenario_params=request.scenario_params,
                inspect_exact_selection=True,
            )
            if dataset_config is not None:
                estimate_kwargs["dataset_config"] = dataset_config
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
