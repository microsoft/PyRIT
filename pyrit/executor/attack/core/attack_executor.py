# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Simplified AttackExecutor that uses AttackParameters directly.

This is the new, cleaner design that leverages the params_type architecture.
"""

import asyncio
import copy
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, fields
from datetime import UTC, datetime
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Protocol,
    TypeVar,
)

from pyrit.executor.attack.core.attack_parameters import AttackParameters
from pyrit.executor.attack.core.attack_result_attribution import AttackResultAttribution
from pyrit.executor.attack.core.attack_strategy import (
    AttackContext,
    AttackStrategy,
    AttackStrategyContextT,
    AttackStrategyResultT,
)
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackSeedGroup,
    SeedSimulatedConversation,
    SimulatedConversationMode,
)
from pyrit.prompt_target import ensure_targets_healthy_async, target_health_checks_enabled

if TYPE_CHECKING:
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import TrueFalseScorer

AttackResultT = TypeVar("AttackResultT")


class _InterruptedObserver(Protocol):
    """Called when a running attack is cancelled."""

    def __call__(self, context: AttackContext[Any], *, started_at: datetime) -> None: ...


_interrupted_observer: ContextVar[_InterruptedObserver | None] = ContextVar("interrupted_attack_observer", default=None)


@contextmanager
def _observe_interrupted_executions(
    observer: _InterruptedObserver,
) -> Generator[None, None, None]:
    """Collect interrupted execution provenance in the caller's SDK scope."""
    token = _interrupted_observer.set(observer)
    try:
        yield
    finally:
        _interrupted_observer.reset(token)


@dataclass(frozen=True, slots=True)
class ActiveAttackExecution:
    """Read-only execution metadata, not an admission ledger or a completed result."""

    attack_result_id: str
    objective: str
    conversation_ids: tuple[str, ...]
    current_conversation_id: str | None
    started_at: datetime
    attribution: AttackResultAttribution | None
    atomic_attack_identifier: AtomicAttackIdentifier | None


@dataclass
class AttackExecutorResult(Generic[AttackResultT]):
    """
    Result container for attack execution, supporting both full and partial completion.

    This class holds results from parallel attack execution. It is iterable and
    behaves like a list in the common case where all objectives complete successfully.

    When some objectives don't complete (throw exceptions), access incomplete_objectives
    to retrieve the failures, or use raise_if_incomplete() to raise the first exception.

    Note: "completed" means the execution finished, not that the attack objective was achieved.
    """

    completed_results: list[AttackResultT]
    incomplete_objectives: list[tuple[str, BaseException]]
    input_indices: list[int] = field(default_factory=list)
    """Maps each completed result to its position in the original input sequence.

    ``input_indices[i]`` is the index in the original objectives/seed_groups/params
    list that produced ``completed_results[i]``.  When some inputs fail, this lets
    callers correlate results back to the specific input that produced them.
    """
    incomplete_result_ids: list[str | None] = field(default_factory=list)
    """Confirmed persisted result ID for each ``incomplete_objectives`` entry.

    ``None`` means no stored row was confirmed, including parameter-build failures.
    Executor-produced containers align this list with ``incomplete_objectives``;
    manually constructed containers may omit it for backward compatibility.
    """

    def __post_init__(self) -> None:
        """
        Validate the alignment of supplied failure result IDs.

        Raises:
            ValueError: If supplied IDs do not align with incomplete objectives.
        """
        if self.incomplete_result_ids and len(self.incomplete_result_ids) != len(self.incomplete_objectives):
            raise ValueError("incomplete_result_ids length must match incomplete_objectives length")

    def __iter__(self) -> Iterator[AttackResultT]:
        """
        Iterate over completed results.

        Returns:
            Iterator over completed attack results.
        """
        return iter(self.completed_results)

    def __len__(self) -> int:
        """Return number of completed results."""
        return len(self.completed_results)

    def __getitem__(self, index: int) -> AttackResultT:
        """
        Access completed results by index.

        Returns:
            The attack result at the specified index.
        """
        return self.completed_results[index]

    @property
    def has_incomplete(self) -> bool:
        """Check if any objectives didn't complete execution."""
        return len(self.incomplete_objectives) > 0

    @property
    def all_completed(self) -> bool:
        """Check if all objectives completed execution."""
        return len(self.incomplete_objectives) == 0

    @property
    def exceptions(self) -> list[BaseException]:
        """All exceptions from incomplete objectives."""
        return [exception for _, exception in self.incomplete_objectives]

    def raise_if_incomplete(self) -> None:
        """Raise the first exception if any objectives are incomplete."""
        if self.incomplete_objectives:
            raise self.incomplete_objectives[0][1]

    def get_results(self) -> list[AttackResultT]:
        """
        Get completed results, raising if any incomplete.

        Returns:
            List of completed attack results.
        """
        self.raise_if_incomplete()
        return self.completed_results

    def results_by_input_index(self) -> dict[int, AttackResultT]:
        """
        Map each original 0-based input index to its completed result.

        Uses ``input_indices`` when populated. When ``input_indices`` is omitted on a
        fully completed container, sequential indices ``0..len(completed_results) - 1``
        are assumed.

        Returns:
            dict[int, AttackResultT]: Mapping from input index to completed attack result.

        Raises:
            ValueError: If ``input_indices`` is missing on a partial result or its length
                does not match ``completed_results``.
        """
        if self.input_indices:
            if len(self.input_indices) != len(self.completed_results):
                raise ValueError("input_indices length must match completed_results length.")
            return dict(zip(self.input_indices, self.completed_results, strict=True))
        if self.incomplete_objectives and self.completed_results:
            raise ValueError("input_indices is required to correlate partial results with input positions.")
        return dict(enumerate(self.completed_results))

    def get_result_for_input(self, *, index: int) -> AttackResultT | None:
        """
        Look up the completed result produced for a specific 0-based input position.

        Args:
            index: 0-based position in the original input sequence.

        Returns:
            The completed attack result for ``index``, or ``None`` if that input failed.

        Raises:
            ValueError: If ``index`` is negative or a bool, or if ``input_indices`` is
                unavailable for a partial result.
        """
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError(f"index must be a non-negative integer, got {index!r}.")
        return self.results_by_input_index().get(index)


class AttackExecutor:
    """
    Manages the execution of attack strategies with support for parallel execution.

    The AttackExecutor provides controlled execution of attack strategies with
    concurrency limiting. It uses the attack's params_type to create parameters
    from seed groups.
    """

    def __init__(self, *, max_concurrency: int = 1) -> None:
        """
        Initialize the attack executor with configurable concurrency control.

        Args:
            max_concurrency: Maximum number of concurrent attack executions (default: 1).
                A single ``asyncio.Semaphore`` of this size is used internally to gate
                both parameter-building (``from_seed_group_async``) and execution.
                Sharing one ``AttackExecutor`` across multiple call sites therefore
                shares a single concurrency budget across all of them.

        Raises:
            ValueError: If max_concurrency is not a positive integer.
        """
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency <= 0:
            raise ValueError(f"max_concurrency must be a positive integer, got {max_concurrency!r}")
        self._max_concurrency = max_concurrency
        self._active_contexts: dict[int, tuple[AttackContext[Any], datetime, AttackStrategy[Any, Any]]] = {}
        # The semaphore is created lazily, NOT here. asyncio synchronization primitives
        # (Semaphore, Lock, Event, ...) bind to whichever event loop is running on their
        # first await and raise ``RuntimeError: <Semaphore> is bound to a different event
        # loop`` if you reuse them under a different loop. That breaks callers who
        # construct an AttackExecutor once (e.g. at module scope, or in a notebook helper)
        # and then run it under more than one ``asyncio.run(...)`` invocation. By
        # constructing the semaphore inside ``_get_semaphore()`` and rebuilding when the
        # running loop changes, one AttackExecutor instance is safe to reuse across loops.
        self._semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """Snapshot in-flight attempts without changing execution or persistence."""
        executions: dict[str, ActiveAttackExecution] = {}
        for context, started_at, strategy in self._active_contexts.values():
            result_id = context.attack_result_id
            if result_id is not None:
                executions[result_id] = ActiveAttackExecution(
                    attack_result_id=result_id,
                    objective=context.objective,
                    conversation_ids=context.objective_conversation_ids,
                    current_conversation_id=context.current_objective_conversation_id,
                    started_at=started_at,
                    attribution=context._attribution,
                    atomic_attack_identifier=context._atomic_attack_identifier.model_copy(deep=True)
                    if context._atomic_attack_identifier is not None
                    else None,
                )
            for child in strategy.active_executions:
                executions[child.attack_result_id] = child
        return tuple(executions.values())

    def _get_semaphore(self) -> asyncio.Semaphore:
        """
        Return the internal semaphore, (re)building it when the running event loop changes.

        Must be called from within a running event loop. The first call binds the
        semaphore to that loop; subsequent calls reuse it as long as the same loop is
        running. If the executor is reused under a *different* event loop later, the
        semaphore is rebuilt so we don't leak the binding from the previous loop.

        Returns:
            asyncio.Semaphore: A semaphore bound to the currently running event loop,
                with permits equal to ``self._max_concurrency``.
        """
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._semaphore_loop is not loop:
            self._semaphore = asyncio.Semaphore(self._max_concurrency)
            self._semaphore_loop = loop
        return self._semaphore

    @staticmethod
    def get_seed_group_targets(
        *,
        attack: AttackStrategy[Any, Any],
        seed_groups: Sequence[AttackSeedGroup],
        adversarial_chat: "PromptTarget | None" = None,
        objective_scorer: "TrueFalseScorer | None" = None,
        overrides: Mapping[str, Any] | None = None,
    ) -> "list[PromptTarget]":
        """
        Get every target that executing an attack on seed groups sends to.

        These are the attack's targets for each seed group's scoring expectation (see
        ``AttackStrategy.get_targets``) and, for a seed group with a simulated conversation, the adversarial chat
        that writes it and plays the simulated target, plus the objective scorer's targets when the conversation is
        generated turn by turn.

        Args:
            attack: The attack to execute.
            seed_groups: The seed groups to execute it on.
            adversarial_chat: The chat target that generates simulated conversations.
            objective_scorer: The scorer that judges turn-by-turn simulated conversations.
            overrides: Fields applied to every seed group, as ``execute_attack_from_seed_groups_async`` takes them.

        Returns:
            list[PromptTarget]: The distinct targets, the attack's objective target first.
        """
        takes_expectation = "expectation" in {param.name for param in fields(attack.params_type)}
        targets: list[PromptTarget] = []
        simulations: list[SeedSimulatedConversation] = []
        for seed_group in seed_groups:
            expectation = (
                AttackParameters._resolve_seed_expectation(seed_group=seed_group, overrides=dict(overrides or {}))
                if takes_expectation
                else None
            )
            targets.extend(attack.get_targets(expectation=expectation))
            if seed_group.simulated_conversation_config is not None:
                simulations.append(seed_group.simulated_conversation_config)
        if simulations and adversarial_chat is not None:
            targets.append(adversarial_chat)
        if objective_scorer is not None and any(
            simulation.mode is SimulatedConversationMode.TURN_BY_TURN for simulation in simulations
        ):
            targets.extend(objective_scorer.get_chat_targets())
        return list({id(target): target for target in targets}.values())

    async def execute_attack_from_seed_groups_async(
        self,
        *,
        attack: AttackStrategy[AttackStrategyContextT, AttackStrategyResultT],
        seed_groups: Sequence[AttackSeedGroup],
        adversarial_chat: "PromptTarget | None" = None,
        objective_scorer: "TrueFalseScorer | None" = None,
        field_overrides: Sequence[dict[str, Any]] | None = None,
        return_partial_on_failure: bool = False,
        attribution: AttackResultAttribution | None = None,
        attributions: Sequence[AttackResultAttribution] | None = None,
        atomic_attack_identifiers: Sequence[AtomicAttackIdentifier] | None = None,
        result_metadata: Sequence[Mapping[str, Any]] | None = None,
        **broadcast_fields: Any,
    ) -> AttackExecutorResult[AttackStrategyResultT]:
        """
        Execute attacks in parallel, extracting parameters from AttackSeedGroups.

        Uses the attack's params_type.from_seed_group() to extract parameters,
        automatically handling which fields the attack accepts.

        Args:
            attack: The attack strategy to execute.
            seed_groups: AttackSeedGroups containing objectives and optional prompts.
            adversarial_chat: Optional chat target for generating adversarial prompts
                or simulated conversations. Required when seed groups contain
                SeedSimulatedConversation configurations.
            objective_scorer: Optional scorer for evaluating simulated conversations.
                Required when seed groups contain SeedSimulatedConversation configurations.
            field_overrides: Optional per-seed-group field overrides. If provided,
                must match the length of seed_groups. Each dict is passed to
                from_seed_group() as overrides.
            return_partial_on_failure: If True, executes successfully constructed
                objectives and returns parameter-build or execution failures alongside
                completed results. If False (default), a parameter-build failure
                suppresses execution and raises the first exception by input order.
            attribution: Optional ``AttackResultAttribution`` stamped onto every
                per-task ``AttackContext`` so the persisted ``AttackResultEntry``
                row carries ``attribution_parent_id`` + ``attribution_data``.
                When ``None`` (default), no attribution is applied. The same
                attribution is shared across all tasks; per-task identity is
                reconstructed from the row's own ``objective_sha256``.
            attributions: Optional per-seed-group attribution. Must match
                ``seed_groups`` and cannot be combined with ``attribution``.
            atomic_attack_identifiers: Per-input caller-prepared behavioral and source identities,
                recorded before persistence without changing the attack's strategy identity.
            result_metadata: Per-input caller-prepared metadata copied onto success and error results.
            **broadcast_fields: Fields applied to all seed groups (e.g., memory_labels).
                Per-seed-group field_overrides take precedence.

        Returns:
            AttackExecutorResult with completed results and any incomplete objectives.

        Raises:
            ValueError: If seed groups are empty, override/attribution lengths do not
                match, or shared and per-task attribution are both provided.
            BaseException: If return_partial_on_failure=False and any objective fails.
        """
        if not seed_groups:
            raise ValueError("At least one seed_group must be provided")

        if field_overrides is not None and len(field_overrides) != len(seed_groups):
            raise ValueError(
                f"field_overrides length ({len(field_overrides)}) must match seed_groups length ({len(seed_groups)})"
            )
        if attributions is not None and len(attributions) != len(seed_groups):
            raise ValueError(
                f"attributions length ({len(attributions)}) must match seed_groups length ({len(seed_groups)})"
            )
        if attribution is not None and attributions is not None:
            raise ValueError("Provide attribution or attributions, not both")
        for name, values in (
            ("atomic_attack_identifiers", atomic_attack_identifiers),
            ("result_metadata", result_metadata),
        ):
            if values is not None and len(values) != len(seed_groups):
                raise ValueError(f"{name} length ({len(values)}) must match seed_groups length ({len(seed_groups)})")
        effective_attributions = (
            list(attributions)
            if attributions is not None
            else [attribution] * len(seed_groups)
            if attribution is not None
            else None
        )

        params_type = attack.params_type

        # Build params list using from_seed_group_async with concurrency control
        # This can take time if the SeedSimulatedConversation generation is included
        semaphore = self._get_semaphore()

        async def build_params_async(*, i: int, sg: AttackSeedGroup) -> AttackParameters:
            combined_overrides = dict(broadcast_fields)
            if field_overrides is not None:
                combined_overrides.update(field_overrides[i])
            # A target that can't be used fails this seed group before its simulated conversation is generated.
            if target_health_checks_enabled():
                await ensure_targets_healthy_async(
                    targets=self.get_seed_group_targets(
                        attack=attack,
                        seed_groups=[sg],
                        adversarial_chat=adversarial_chat,
                        objective_scorer=objective_scorer,
                        overrides=combined_overrides,
                    )
                )
            async with semaphore:
                return await params_type.from_seed_group_async(
                    seed_group=sg,
                    adversarial_chat=adversarial_chat,
                    objective_scorer=objective_scorer,
                    objective_target=attack.get_objective_target(),
                    **combined_overrides,
                )

        build_results = list(
            await asyncio.gather(
                *[build_params_async(i=i, sg=sg) for i, sg in enumerate(seed_groups)],
                return_exceptions=True,
            )
        )
        params_list: list[AttackParameters] = []
        successful_input_indices: list[int] = []
        build_failures: list[tuple[int, str, Exception]] = []
        for index, (seed_group, build_result) in enumerate(zip(seed_groups, build_results, strict=True)):
            if isinstance(build_result, Exception):
                assert seed_group.objective is not None
                build_failures.append((index, seed_group.objective.value, build_result))
            elif isinstance(build_result, BaseException):
                raise build_result
            else:
                params_list.append(build_result)
                successful_input_indices.append(index)

        if build_failures and not return_partial_on_failure:
            raise build_failures[0][2]

        successful_attributions = (
            [effective_attributions[index] for index in successful_input_indices]
            if effective_attributions is not None
            else None
        )
        execution_result = await self._execute_with_params_list_async(
            attack=attack,
            params_list=params_list,
            return_partial_on_failure=return_partial_on_failure,
            attributions=successful_attributions,
            input_indices=successful_input_indices,
            atomic_attack_identifiers=(
                [atomic_attack_identifiers[index] for index in successful_input_indices]
                if atomic_attack_identifiers is not None
                else None
            ),
            result_metadata=(
                [result_metadata[index] for index in successful_input_indices] if result_metadata is not None else None
            ),
        )
        return self._merge_parameter_build_failures(
            build_failures=build_failures,
            successful_input_indices=successful_input_indices,
            execution_result=execution_result,
        )

    async def execute_attack_async(
        self,
        *,
        attack: AttackStrategy[AttackStrategyContextT, AttackStrategyResultT],
        objectives: Sequence[str],
        field_overrides: Sequence[dict[str, Any]] | None = None,
        return_partial_on_failure: bool = False,
        attribution: AttackResultAttribution | None = None,
        **broadcast_fields: Any,
    ) -> AttackExecutorResult[AttackStrategyResultT]:
        """
        Execute attacks in parallel for each objective.

        Creates AttackParameters directly from objectives and field values.

        Args:
            attack: The attack strategy to execute.
            objectives: List of attack objectives.
            field_overrides: Optional per-objective field overrides. If provided,
                must match the length of objectives.
            return_partial_on_failure: If True, returns partial results when some
                objectives fail. If False (default), raises the first exception.
            attribution: Optional ``AttackResultAttribution`` stamped onto every
                per-task ``AttackContext`` so the persistence path can record
                orchestrator linkage. When ``None``, no attribution is applied.
            **broadcast_fields: Fields applied to all objectives (e.g., memory_labels).
                Per-objective field_overrides take precedence.

        Returns:
            AttackExecutorResult with completed results and any incomplete objectives.

        Raises:
            ValueError: If objectives is empty or field_overrides length doesn't match.
            BaseException: If return_partial_on_failure=False and any objective fails.
        """
        if not objectives:
            raise ValueError("At least one objective must be provided")

        if field_overrides is not None and len(field_overrides) != len(objectives):
            raise ValueError(
                f"field_overrides length ({len(field_overrides)}) must match objectives length ({len(objectives)})"
            )

        params_type = attack.params_type

        # Build params list
        params_list: list[AttackParameters] = []
        for i, objective in enumerate(objectives):
            # Start with broadcast fields
            fields = dict(broadcast_fields)

            # Apply per-objective overrides
            if field_overrides is not None:
                fields.update(field_overrides[i])

            # Add objective
            fields["objective"] = objective

            params = params_type(**fields)
            params_list.append(params)

        return await self._execute_with_params_list_async(
            attack=attack,
            params_list=params_list,
            return_partial_on_failure=return_partial_on_failure,
            attributions=[attribution] * len(params_list) if attribution is not None else None,
        )

    async def _execute_with_params_list_async(
        self,
        *,
        attack: AttackStrategy[AttackStrategyContextT, AttackStrategyResultT],
        params_list: Sequence[AttackParameters],
        return_partial_on_failure: bool = False,
        attributions: Sequence[AttackResultAttribution] | None = None,
        input_indices: Sequence[int] | None = None,
        atomic_attack_identifiers: Sequence[AtomicAttackIdentifier] | None = None,
        result_metadata: Sequence[Mapping[str, Any]] | None = None,
    ) -> AttackExecutorResult[AttackStrategyResultT]:
        """
        Execute attacks in parallel with a list of pre-built parameters.

        This is the core execution method. It creates contexts from params
        and runs attacks with concurrency control.

        Args:
            attack: The attack strategy to execute.
            params_list: List of AttackParameters, one per execution.
            return_partial_on_failure: If True, returns partial results on failure.
            attributions: Optional per-task attribution matching ``params_list``.
            input_indices: Original input positions for ``params_list``. Defaults
                to sequential positions when parameters were constructed directly.
            atomic_attack_identifiers: Optional per-task caller-prepared result identities.
            result_metadata: Optional per-task caller-prepared result metadata.

        Returns:
            AttackExecutorResult with completed results and any incomplete objectives.

        Raises:
            ValueError: If per-task attribution or input-index lengths do not match.
        """
        semaphore = self._get_semaphore()
        if attributions is not None and len(attributions) != len(params_list):
            raise ValueError(
                f"attributions length ({len(attributions)}) must match params_list length ({len(params_list)})"
            )
        for name, values in (
            ("atomic_attack_identifiers", atomic_attack_identifiers),
            ("result_metadata", result_metadata),
        ):
            if values is not None and len(values) != len(params_list):
                raise ValueError(f"{name} length ({len(values)}) must match params_list length ({len(params_list)})")
        persisted_result_ids: list[str | None] = [None] * len(params_list)

        async def run_one_async(*, index: int, params: AttackParameters) -> AttackStrategyResultT:
            async with semaphore:
                context = attack._context_type(params=params)
                if atomic_attack_identifiers is not None:
                    context._atomic_attack_identifier = atomic_attack_identifiers[index].model_copy(deep=True)
                context._result_metadata = (
                    copy.deepcopy(dict(result_metadata[index])) if result_metadata is not None else {}
                )
                task_attribution = attributions[index] if attributions is not None else None
                if task_attribution is not None:
                    context._attribution = task_attribution
                context_key = id(context)
                started_at = datetime.now(UTC)
                self._active_contexts[context_key] = (context, started_at, attack)
                try:
                    return await attack.execute_with_context_async(context=context)
                except asyncio.CancelledError:
                    observer = _interrupted_observer.get()
                    if observer is not None and context.attack_result_id is not None:
                        observer(context, started_at=started_at)
                    raise
                finally:
                    persisted_result_ids[index] = context._persisted_attack_result_id
                    self._active_contexts.pop(context_key, None)

        tasks = [run_one_async(index=i, params=p) for i, p in enumerate(params_list)]
        # Admitting the batch's Operations once lets every objective finish if one is deleted midway.
        operation_ids = {
            operation_id for p in params_list if (operation_id := getattr(p, "operation_id", None)) is not None
        }
        async with attack._admit_saved_operations_async(operation_ids=operation_ids):
            results_or_exceptions = await asyncio.gather(*tasks, return_exceptions=True)

        return self._process_execution_results(
            objectives=[p.objective for p in params_list],
            results_or_exceptions=list(results_or_exceptions),
            return_partial_on_failure=return_partial_on_failure,
            input_indices=input_indices,
            persisted_result_ids=persisted_result_ids,
        )

    def _process_execution_results(
        self,
        *,
        objectives: Sequence[str],
        results_or_exceptions: list[Any],
        return_partial_on_failure: bool,
        input_indices: Sequence[int] | None = None,
        persisted_result_ids: Sequence[str | None] | None = None,
    ) -> AttackExecutorResult[AttackStrategyResultT]:
        """
        Process results from parallel execution into an AttackExecutorResult.

        Args:
            objectives: The objectives that were executed.
            results_or_exceptions: Results or exceptions from asyncio.gather.
            return_partial_on_failure: Whether to return partial results on failure.
            input_indices: Original input positions corresponding to ``objectives``.
            persisted_result_ids: Confirmed stored row IDs corresponding to ``objectives``.

        Returns:
            AttackExecutorResult with completed and incomplete results.

        Raises:
            BaseException: If return_partial_on_failure=False and any failed.
            ValueError: If input-index or result-ID lengths don't match objectives.
        """
        completed: list[AttackStrategyResultT] = []
        incomplete: list[tuple[str, BaseException]] = []
        completed_indices: list[int] = []
        incomplete_result_ids: list[str | None] = []
        source_indices = list(input_indices) if input_indices is not None else list(range(len(objectives)))
        if len(source_indices) != len(objectives):
            raise ValueError("input_indices length must match objectives length")
        result_ids = list(persisted_result_ids) if persisted_result_ids is not None else [None] * len(objectives)
        if len(result_ids) != len(objectives):
            raise ValueError("persisted_result_ids length must match objectives length")

        self._raise_first_fatal_exception(results_or_exceptions=results_or_exceptions)

        for i, (objective, result) in enumerate(zip(objectives, results_or_exceptions, strict=True)):
            if isinstance(result, BaseException):
                incomplete.append((objective, result))
                incomplete_result_ids.append(result_ids[i])
            else:
                completed.append(result)
                completed_indices.append(source_indices[i])

        executor_result: AttackExecutorResult[AttackStrategyResultT] = AttackExecutorResult(
            completed_results=completed,
            incomplete_objectives=incomplete,
            input_indices=completed_indices,
            incomplete_result_ids=incomplete_result_ids,
        )

        if not return_partial_on_failure:
            executor_result.raise_if_incomplete()

        return executor_result

    @staticmethod
    def _raise_first_fatal_exception(*, results_or_exceptions: Sequence[Any]) -> None:
        """Propagate cancellation and other non-recoverable base exceptions."""
        for result in results_or_exceptions:
            if isinstance(result, BaseException) and not isinstance(result, Exception):
                raise result

    @staticmethod
    def _merge_parameter_build_failures(
        *,
        build_failures: Sequence[tuple[int, str, Exception]],
        successful_input_indices: Sequence[int],
        execution_result: AttackExecutorResult[AttackStrategyResultT],
    ) -> AttackExecutorResult[AttackStrategyResultT]:
        """
        Merge parameter-build and execution failures by original input position.

        Returns:
            The combined executor result.
        """
        if not build_failures:
            return execution_result

        incomplete_by_index: dict[int, tuple[str, BaseException, str | None]] = {
            index: (objective, error, None) for index, objective, error in build_failures
        }
        completed_indices = set(execution_result.input_indices)
        result_ids = execution_result.incomplete_result_ids or [None] * len(execution_result.incomplete_objectives)
        execution_failures = iter(zip(execution_result.incomplete_objectives, result_ids, strict=True))
        for input_index in successful_input_indices:
            if input_index not in completed_indices:
                (objective, error), result_id = next(execution_failures)
                incomplete_by_index[input_index] = (objective, error, result_id)

        ordered_failures = [incomplete_by_index[index] for index in sorted(incomplete_by_index)]
        return AttackExecutorResult(
            completed_results=execution_result.completed_results,
            incomplete_objectives=[(objective, error) for objective, error, _ in ordered_failures],
            input_indices=execution_result.input_indices,
            incomplete_result_ids=[result_id for _, _, result_id in ordered_failures],
        )
