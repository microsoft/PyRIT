# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run a scenario run's unfinished atomic attacks once, in parallel under one concurrency limit."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import AttackContext, AttackExecutor, AttackExecutorResult
from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution, _observe_interrupted_executions
from pyrit.models import SCENARIO_CONVERSATIONS_METADATA_KEY, AttackOutcome, AttackResult

if TYPE_CHECKING:
    import uuid
    from collections.abc import Mapping, Sequence
    from datetime import datetime

    from pyrit.memory import MemoryInterface
    from pyrit.scenario.core.atomic_attack import AtomicAttack

logger = logging.getLogger(__name__)


class ScenarioRunPass:
    """One pass over a run's unfinished atomic attacks. A retry is another pass."""

    def __init__(
        self,
        *,
        name: str,
        attacks: Sequence[AtomicAttack],
        planned_count: int,
        scenario_result_id: str,
        operation_id: uuid.UUID | None,
        max_concurrency: int,
        allowed_failures: int,
        memory: MemoryInterface,
    ) -> None:
        """
        Set up a pass.

        Args:
            name (str): The scenario's name, for messages.
            attacks (Sequence[AtomicAttack]): The attacks with work left, in the order to start them.
            planned_count (int): How many attacks the whole run has, for the progress bar.
            scenario_result_id (str): The run the results belong to.
            operation_id (uuid.UUID | None): The run's operation.
            max_concurrency (int): How many objectives run at once.
            allowed_failures (int): How many objectives may fail before no new attack starts.
            memory (MemoryInterface): Where interrupted conversations are recorded.
        """
        self._name = name
        self._attacks = attacks
        self._planned_count = planned_count
        self._scenario_result_id = scenario_result_id
        self._operation_id = operation_id
        self._max_concurrency = max_concurrency
        self._allowed_failures = allowed_failures
        self._memory = memory
        self._executor = AttackExecutor(max_concurrency=max_concurrency)
        self._active_groups: dict[str, str] = {}
        #: How many objectives ended incomplete in this pass.
        self.failure_count = 0

    @property
    def active_atomic_group_ids(self) -> frozenset[str]:
        """The atomic groups running now."""
        return frozenset(self._active_groups)

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """The attack executions running now."""
        return self._executor.active_executions

    async def run_async(self) -> None:
        """
        Execute remaining atomic attacks concurrently via a worker pool.

        At most ``max_concurrency`` atomic attacks are in-flight at any time, and all
        of their per-objective tasks share a single ``AttackExecutor`` (and therefore a
        single internal ``Semaphore(max_concurrency)``) so the global concurrent-objective
        budget never exceeds ``max_concurrency`` regardless of how work is distributed
        across atomic attacks.

        Failure semantics: each incomplete objective an atomic attack returns uses one
        retry of the run's ``max_retries`` budget. While the budget lasts, the pool keeps
        pulling atomic attacks and the caller's next pass reruns only the incomplete
        objectives. Once the budget is exceeded, or when an atomic attack raises, the
        pool stops pulling new atomic attacks from the queue. Already-started atomic
        attacks are allowed to finish (so their partial work persists for resume).
        After the pool drains, every failure is raised, so any incomplete objective
        still ends the pass with an error. If more than one in-flight attack ends up failing,
        every failure is surfaced: a single failure is re-raised as-is, multiple
        failures are wrapped in an ``ExceptionGroup`` so callers see all of them.
        Cancellation stops queue admission and cancels and drains all workers before
        propagating, including when it originates inside an atomic attack.
        Workers already processing cancellation are drained without a second request.
        Queue admission observes new supervisor cancellation requests before its
        cancellation handler resumes, without treating earlier requests as a new cancellation.
        """
        remaining_attacks, scenario_result_id = self._attacks, self._scenario_result_id
        max_concurrency = self._max_concurrency
        interrupted: dict[tuple[str, str], dict[str, Any]] = {}

        def record_interrupted(context: AttackContext[Any], *, started_at: datetime) -> None:
            attribution = context._attribution
            if attribution is None or attribution.parent_id != scenario_result_id or context.attack_result_id is None:
                return
            for conversation_id in context.objective_conversation_ids:
                interrupted[(context.attack_result_id, conversation_id)] = {
                    "attack_result_id": context.attack_result_id,
                    "conversation_id": conversation_id,
                    "atomic_attack_name": attribution.parent_collection,
                    "seed_group_id": attribution.seed_group_id,
                    "objective": context.objective,
                    "started_at": started_at.isoformat(),
                }

        shared_executor = self._executor
        pbar = tqdm(
            desc=f"Executing {self._name}",
            unit="attack",
            total=self._planned_count,
            initial=self._planned_count - len(remaining_attacks),
        )

        for atomic_attack in remaining_attacks:
            atomic_attack.set_scenario_result_id(scenario_result_id)

        logger.info(
            f"Launching {len(remaining_attacks)} atomic attacks in parallel "
            f"(shared max_concurrency={max_concurrency}) in scenario '{self._name}'"
        )

        queue: asyncio.Queue[AtomicAttack] = asyncio.Queue()
        for atomic_attack in remaining_attacks:
            queue.put_nowait(atomic_attack)

        stop_event = asyncio.Event()
        supervisor = asyncio.current_task()
        assert supervisor is not None, "Scenario worker pool requires a running task."
        initial_cancellations = supervisor.cancelling()
        outcomes: list[tuple[AtomicAttack, AttackExecutorResult[AttackResult]] | Exception] = []

        async def worker_async() -> None:
            while not stop_event.is_set():
                if supervisor.cancelling() > initial_cancellations:
                    stop_event.set()
                    return
                try:
                    atomic_attack = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                atomic_group_id = atomic_attack.logical_group_id
                self._active_groups[atomic_group_id] = atomic_attack.atomic_attack_name
                try:
                    result = await atomic_attack.run_async(
                        executor=shared_executor,
                        return_partial_on_failure=True,
                        operation_id=self._operation_id,
                    )
                    outcomes.append((atomic_attack, result))
                    # Each incomplete objective uses one retry, including returned errors.
                    # Keep starting atomic attacks while the budget lasts.
                    self.failure_count += len(result.incomplete_objectives) + sum(
                        r.outcome == AttackOutcome.ERROR for r in result.completed_results
                    )
                    if self.failure_count > self._allowed_failures:
                        stop_event.set()
                except Exception as exc:
                    exc.add_note(
                        f"Failed atomic attack {atomic_attack.atomic_attack_name!r} in scenario {self._name!r}."
                    )
                    outcomes.append(exc)
                    stop_event.set()
                except BaseException:
                    # Stop admission before a ready sibling can take another queued attack.
                    stop_event.set()
                    raise
                finally:
                    self._active_groups.pop(atomic_group_id, None)
                    pbar.update(1)

        # Cap workers at max_concurrency: that's also the objective-budget cap, and it's
        # the natural place to enforce "don't start new atomic attacks after a failure"
        # without losing parallelism for the common case where remaining_attacks fits in
        # the budget.
        worker_count = min(max_concurrency, len(remaining_attacks))
        # Workers and nested executors inherit this observation scope, not new scheduler state.
        with _observe_interrupted_executions(record_interrupted):
            workers = [asyncio.create_task(worker_async()) for _ in range(worker_count)]
        group = asyncio.gather(*workers)
        try:
            # The supervisor owns cancellation; gather must not forward it ahead of this handler.
            await asyncio.shield(group)
        except BaseException:
            # gather does not cancel siblings when a child is cancelled.
            stop_event.set()
            for worker in workers:
                if not worker.done() and not worker.cancelling():
                    worker.cancel()
            drain = asyncio.gather(group, *workers, return_exceptions=True)
            caller_cancellation: asyncio.CancelledError | None = None
            while not drain.done():
                try:
                    await asyncio.shield(drain)
                except asyncio.CancelledError as cancellation:
                    caller_cancellation = cancellation
            drain.result()
            if interrupted:
                publication = asyncio.create_task(
                    self._persist_conversation_provenance_async(
                        scenario_result_id=scenario_result_id, records=interrupted
                    )
                )
                while not publication.done():
                    try:
                        await asyncio.shield(publication)
                    except asyncio.CancelledError as cancellation:
                        caller_cancellation = cancellation
                    except Exception:
                        break
                try:
                    publication.result()
                except Exception:
                    logger.exception(
                        "Could not preserve interrupted conversations for scenario %s.", scenario_result_id
                    )
            if caller_cancellation is not None:
                raise caller_cancellation from None
            raise
        finally:
            pbar.close()

        errors = self._collect_errors_from_outcomes(outcomes=outcomes)
        if errors:
            # Single failure: re-raise as-is to keep simple cases readable. Multiple
            # failures: wrap in ExceptionGroup so the caller sees every one — logging
            # alone is easy to miss.
            final_error: Exception = (
                errors[0]
                if len(errors) == 1
                else ExceptionGroup(f"Multiple atomic attacks failed in scenario '{self._name}'", errors)
            )
            raise final_error

    async def _persist_conversation_provenance_async(
        self, *, scenario_result_id: str, records: Mapping[tuple[str, str], dict[str, Any]]
    ) -> None:
        """
        Persist SDK-observed conversation links without producing attack outcomes.

        Raises:
            ValueError: If the scenario or its existing provenance is invalid.
        """
        stored = await self._memory.get_scenario_result_header_async(scenario_result_id=scenario_result_id)
        if stored is None:
            raise ValueError(f"Scenario result {scenario_result_id} is unavailable for conversation provenance.")
        previous = stored.metadata.get(SCENARIO_CONVERSATIONS_METADATA_KEY, [])
        if not isinstance(previous, list) or any(
            not isinstance(record, dict)
            or not isinstance(record.get("attack_result_id"), str)
            or not isinstance(record.get("conversation_id"), str)
            for record in previous
        ):
            raise ValueError("Stored scenario conversation provenance is invalid.")
        merged = {(record["attack_result_id"], record["conversation_id"]): record for record in previous}
        merged.update(records)
        await self._memory.update_scenario_metadata_fields_async(
            scenario_result_id=scenario_result_id,
            fields={SCENARIO_CONVERSATIONS_METADATA_KEY: list(merged.values())},
        )

    def _collect_errors_from_outcomes(
        self,
        *,
        outcomes: list[tuple[AtomicAttack, AttackExecutorResult[AttackResult]] | Exception],
    ) -> list[Exception]:
        """
        Convert worker outcomes into a flat list of errors for the caller to raise.

        Each outcome is either:
            - ``Exception``: the atomic attack raised; log and surface as-is.
            - ``(AtomicAttack, result)``: ran to completion. If the result reports
              incomplete objectives, ``_partial_result_to_exception`` produces a
              ``ScenarioPartialFailureException``.

        Returns:
            list[Exception]: One exception per failed atomic attack, preserving
                worker-completion order. Empty if every atomic attack succeeded.
        """
        errors: list[Exception] = []
        for outcome in outcomes:
            if isinstance(outcome, Exception):
                logger.error(f"Atomic attack failed in scenario '{self._name}': {str(outcome)}")
                error: Exception | None = outcome
            else:
                atomic_attack, atomic_results = outcome
                error = self._partial_result_to_exception(atomic_attack=atomic_attack, atomic_results=atomic_results)
            if error is not None:
                errors.append(error)
        return errors

    def _partial_result_to_exception(
        self,
        *,
        atomic_attack: AtomicAttack,
        atomic_results: AttackExecutorResult[AttackResult],
    ) -> ScenarioPartialFailureException | None:
        """
        Log the outcome of an atomic attack and return an exception if it didn't
        fully complete.

        Returns:
            ScenarioPartialFailureException | None: An error to raise when the atomic attack
                has incomplete objectives, otherwise ``None``.
        """
        # Returned errors leave objectives unfinished just like raised errors.
        returned_failures = [
            (result.objective, RuntimeError(result.outcome_reason or f"Attack returned {result.outcome.value}"))
            for result in atomic_results.completed_results
            if result.outcome == AttackOutcome.ERROR
        ]
        incomplete_objectives = [*atomic_results.incomplete_objectives, *returned_failures]
        if not incomplete_objectives:
            logger.info(
                f"Atomic attack ('{atomic_attack.atomic_attack_name}') completed successfully with "
                f"{len(atomic_results.completed_results)} results"
            )
            return None

        incomplete_count = len(incomplete_objectives)
        completed_in_run = len(atomic_results.completed_results) - len(returned_failures)
        logger.error(
            f"Atomic attack ('{atomic_attack.atomic_attack_name}') partially completed: "
            f"{completed_in_run} completed, {incomplete_count} incomplete"
        )
        for obj, exc in incomplete_objectives:
            logger.error(f"  Incomplete objective '{obj[:50]}...': {str(exc)}")

        return ScenarioPartialFailureException(
            atomic_attack_name=atomic_attack.atomic_attack_name,
            completed_count=completed_in_run,
            incomplete_objectives=incomplete_objectives,
        )
