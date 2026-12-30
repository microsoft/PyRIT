# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run a scenario run's unfinished atomic attacks once, in parallel."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import AttackContext, AttackExecutor
from pyrit.executor.attack.core.attack_executor import (
    ActiveAttackExecution,
    _gate_objectives,
    _ObjectiveNotStarted,
    _observe_interrupted_executions,
)
from pyrit.executor.attack.core.attack_preparation import is_measured_result
from pyrit.memory import CentralMemory
from pyrit.models import SCENARIO_CONVERSATIONS_METADATA_KEY, AttackOutcome
from pyrit.scenario.run._error_limits import _AttackErrorCounter

if TYPE_CHECKING:
    import uuid
    from collections.abc import Coroutine, Sequence
    from datetime import datetime

    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.run._error_limits import _ErrorLimits

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _AttackFailure:
    """An atomic attack that left objectives unfinished, and why."""

    attack: AtomicAttack
    error: Exception


class _ScenarioRunPass:
    """
    One pass over a run's unfinished atomic attacks. A retry is another pass.

    Up to ``max_concurrency`` attacks run at once, and their objectives share one executor with the same limit.
    """

    def __init__(
        self,
        *,
        name: str,
        attacks: Sequence[AtomicAttack],
        planned_count: int,
        scenario_result_id: str,
        operation_id: uuid.UUID | None,
        max_concurrency: int,
        limits: _ErrorLimits | None = None,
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
            limits (_ErrorLimits | None): Counts the errors, and says what not to start anymore. None starts
                everything.
        """
        self._name = name
        self._waiting = deque(attacks)
        self._scenario_result_id = scenario_result_id
        self._operation_id = operation_id
        self._max_concurrency = max_concurrency
        self._limits = limits
        self._executor = AttackExecutor(max_concurrency=max_concurrency)
        self._progress_bar = tqdm(
            desc=f"Executing {name}", unit="attack", total=planned_count, initial=planned_count - len(attacks)
        )
        self._active_groups: set[str] = set()
        self._cancelled = False
        self._failures: list[_AttackFailure] = []
        #: The conversations cancelled part-way, by attack result and conversation.
        self._interrupted: dict[tuple[str, str], dict[str, Any]] = {}

    @property
    def active_atomic_group_ids(self) -> frozenset[str]:
        """The atomic groups running now."""
        return frozenset(self._active_groups)

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """The attack executions running now."""
        return self._executor.active_executions

    async def run_async(self) -> list[_AttackFailure]:
        """
        Run the attacks, then return what went wrong.

        No new objective starts once the limits stop the run, or skip the objective's technique. The objectives
        already started finish, so their results are saved.

        Returns:
            list[_AttackFailure]: The attacks that left objectives unfinished because of an error.

        Raises:
            CancelledError: If the pass is cancelled, after its attacks have stopped.
        """
        logger.info(
            f"Launching {len(self._waiting)} atomic attacks in parallel "
            f"(shared max_concurrency={self._max_concurrency}) in scenario '{self._name}'"
        )
        with self._progress_bar:
            await self._run_workers_async()
        return self._failures

    async def _run_workers_async(self) -> None:
        # Each worker inherits this observer when it starts.
        with _observe_interrupted_executions(self._record_interrupted):
            worker_count = min(self._max_concurrency, len(self._waiting))
            workers = [asyncio.create_task(self._work_async()) for _ in range(worker_count)]
        group = asyncio.gather(*workers)
        try:
            # Shielded, so only the handler below cancels the workers when the caller is cancelled.
            await asyncio.shield(group)
        except BaseException:
            self._cancelled = True
            await _finish_async(self._cancel_workers_async(workers, group=group))
            raise

    async def _work_async(self) -> None:
        """Run attacks until none is left or the pass stops."""
        while self._waiting and not self._is_stopped():
            attack = self._waiting.popleft()
            if self._limits is not None and self._limits.is_skipped(attack):
                self._progress_bar.update(1)
                continue
            self._active_groups.add(attack.logical_group_id)
            try:
                await self._run_attack_async(attack)
            except BaseException:
                self._cancelled = True
                raise
            finally:
                self._active_groups.discard(attack.logical_group_id)
                self._progress_bar.update(1)

    def _is_stopped(self) -> bool:
        return self._cancelled or (self._limits is not None and self._limits.stop_reason is not None)

    async def _run_attack_async(self, attack: AtomicAttack) -> None:
        attack.set_scenario_result_id(self._scenario_result_id)
        name = attack.atomic_attack_name
        counter = _AttackErrorCounter(limits=self._limits, attack=attack) if self._limits is not None else None
        try:
            with _gate_objectives(counter) if counter is not None else nullcontext():
                result = await attack.run_async(
                    executor=self._executor, return_partial_on_failure=True, operation_id=self._operation_id
                )
        except Exception as error:
            error.add_note(f"Failed atomic attack {name!r} in scenario {self._name!r}.")
            logger.error(f"Atomic attack failed in scenario '{self._name}': {str(error)}")
            self._failures.append(_AttackFailure(attack=attack, error=error))
            if counter is not None:
                counter.record_raised()
            return
        # An error the attack returned leaves its objective unfinished, like one it raised.
        returned_errors = [
            (one.objective, RuntimeError(one.outcome_reason or f"Attack returned {one.outcome.value}"))
            for one in result.completed_results
            if one.outcome == AttackOutcome.ERROR
        ]
        raised_errors = [
            (objective, error)
            for objective, error in result.incomplete_objectives
            if not isinstance(error, _ObjectiveNotStarted)
        ]
        incomplete = [*raised_errors, *returned_errors]
        if counter is not None:
            finished = sum(is_measured_result(result=one) for one in result.completed_results)
            counter.record_unreported(errors=len(incomplete), finished=finished)
        completed_count = len(result.completed_results) - len(returned_errors)
        if not incomplete and counter is not None and counter.not_started:
            logger.info(f"Atomic attack ('{name}') left {counter.not_started} objectives unstarted")
            return
        if not incomplete:
            logger.info(f"Atomic attack ('{name}') completed successfully with {completed_count} results")
            return
        logger.error(
            f"Atomic attack ('{name}') partially completed: {completed_count} completed, {len(incomplete)} incomplete"
        )
        for objective, error in incomplete:
            logger.error(f"  Incomplete objective '{objective[:50]}...': {str(error)}")
        partial_failure = ScenarioPartialFailureException(
            atomic_attack_name=name, completed_count=completed_count, incomplete_objectives=incomplete
        )
        self._failures.append(_AttackFailure(attack=attack, error=partial_failure))

    async def _cancel_workers_async(
        self, workers: Sequence[asyncio.Task[None]], *, group: asyncio.Future[list[None]]
    ) -> None:
        """Stop every worker, then save the conversations that were cut off."""
        for worker in workers:
            if not worker.cancelling():
                worker.cancel()
        # With the group, whose error asyncio would log as never read.
        await asyncio.gather(group, *workers, return_exceptions=True)
        if not self._interrupted:
            return
        try:
            await self._save_interrupted_async()
        except Exception:
            logger.exception(f"Could not preserve interrupted conversations for scenario {self._scenario_result_id}.")

    def _record_interrupted(self, context: AttackContext[Any], *, started_at: datetime) -> None:
        attribution = context._attribution
        if attribution is None or context.attack_result_id is None:
            return
        for conversation_id in context.objective_conversation_ids:
            self._interrupted[(context.attack_result_id, conversation_id)] = {
                "attack_result_id": context.attack_result_id,
                "conversation_id": conversation_id,
                "atomic_attack_name": attribution.parent_collection,
                "seed_group_id": attribution.seed_group_id,
                "objective": context.objective,
                "started_at": started_at.isoformat(),
            }

    async def _save_interrupted_async(self) -> None:
        """Add the conversations to the run's metadata, since they have no attack result."""
        memory = CentralMemory.get_memory_instance()
        header = await memory.get_scenario_result_header_async(scenario_result_id=self._scenario_result_id)
        earlier = header.metadata.get(SCENARIO_CONVERSATIONS_METADATA_KEY, []) if header is not None else []
        await memory.update_scenario_metadata_fields_async(
            scenario_result_id=self._scenario_result_id,
            fields={SCENARIO_CONVERSATIONS_METADATA_KEY: [*earlier, *self._interrupted.values()]},
        )


async def _finish_async(work: Coroutine[Any, Any, None]) -> None:
    """Wait for ``work`` to finish, even when the waiting task is cancelled. That cancellation is raised afterwards."""
    task = asyncio.create_task(work)
    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait([task])
        except asyncio.CancelledError as error:
            cancellation = error
    task.result()
    if cancellation is not None:
        raise cancellation
