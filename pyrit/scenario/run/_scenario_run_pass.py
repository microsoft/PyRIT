# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run a scenario run's unfinished atomic attacks once, in parallel."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from typing import TYPE_CHECKING, Any

from tqdm.auto import tqdm

from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import AttackContext, AttackExecutor
from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution, _observe_interrupted_executions
from pyrit.memory import CentralMemory
from pyrit.models import SCENARIO_CONVERSATIONS_METADATA_KEY, AttackOutcome
from pyrit.scenario.run._failure_window import _FailureWindow

if TYPE_CHECKING:
    import uuid
    from collections.abc import Coroutine, Sequence
    from datetime import datetime

    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack

logger = logging.getLogger(__name__)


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
        allowed_failures: int | None,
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
            allowed_failures (int | None): How many objectives may fail before no new attack starts. None keeps
                starting them until the failures look like a broken target.
        """
        self._name = name
        self._waiting = deque(attacks)
        self._scenario_result_id = scenario_result_id
        self._operation_id = operation_id
        self._max_concurrency = max_concurrency
        self._allowed_failures = allowed_failures
        self._window = _FailureWindow(attacks) if allowed_failures is None else None
        self._attack_count = len(attacks)
        #: Why the pass stopped before its last attacks, if the target looks broken.
        self._stop_reason: str | None = None
        #: Set when the next attack finishes.
        self._next_finish = asyncio.Event()
        self._executor = AttackExecutor(max_concurrency=max_concurrency)
        self._progress_bar = tqdm(
            desc=f"Executing {name}", unit="attack", total=planned_count, initial=planned_count - len(attacks)
        )
        self._active_groups: set[str] = set()
        self._stopped = False
        self._incomplete_count = 0
        self._attack_raised = False
        self._errors: list[Exception] = []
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

    @property
    def failure_count(self) -> int:
        """How many retries this pass used: one for each incomplete objective, and one if an attack raised."""
        return self._incomplete_count + self._attack_raised

    def get_early_end_reason(self, *, is_retry: bool, can_retry: bool) -> str | None:
        """
        Say why the run should end now, when this failed pass shows that more attacks would most likely fail too.

        Args:
            is_retry (bool): Whether an earlier pass ran attacks too.
            can_retry (bool): Whether the failure budget allows another pass.

        Returns:
            str | None: The reason, or None to go by the failure budget. Always None with ``allowed_failures``.
        """
        if self._window is None:
            return None
        # One attack that keeps failing says too little about the others, so it can use the whole budget.
        failed_count = self._window.failed_count
        if is_retry and failed_count > 1 and not self._window.has_verdict:
            return f"A retry of {failed_count} attacks got no result, so another one would most likely get none."
        return None if can_retry else self._stop_reason

    async def run_async(self) -> None:
        """
        Run the attacks, then raise what went wrong.

        No new attack starts once more than ``allowed_failures`` objectives are incomplete, or an attack raises.
        Without that limit, none starts once the failures look like a broken target. The attacks already started
        finish, so their results are saved for the next pass.

        Raises:
            ExceptionGroup: If more than one attack failed. A single error is raised as it is.
            CancelledError: If the pass is cancelled, after its attacks have stopped.
        """
        logger.info(
            f"Launching {len(self._waiting)} atomic attacks in parallel "
            f"(shared max_concurrency={self._max_concurrency}) in scenario '{self._name}'"
        )
        with self._progress_bar:
            await self._run_workers_async()
        if len(self._errors) == 1:
            raise self._errors[0]
        if self._errors:
            raise ExceptionGroup(f"Multiple atomic attacks failed in scenario '{self._name}'", self._errors)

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
            self._stopped = True
            await _finish_async(self._cancel_workers_async(workers, group=group))
            raise

    async def _work_async(self) -> None:
        """Run attacks until none is left or the pass stops."""
        while self._waiting and not self._stopped:
            if self._window is not None and self._window.target_looks_broken:
                if self._window.has_running_attacks:
                    # Failures come back sooner than verdicts, so the next attack to finish can still show otherwise.
                    await self._next_finish.wait()
                else:
                    self._stop_for_broken_target(self._window)
                continue
            attack = self._waiting[0] if self._window is None else self._window.pick_next(self._waiting)
            self._waiting.remove(attack)
            self._active_groups.add(attack.logical_group_id)
            try:
                await self._run_attack_async(attack)
            except Exception as error:
                error.add_note(f"Failed atomic attack {attack.atomic_attack_name!r} in scenario {self._name!r}.")
                logger.error(f"Atomic attack failed in scenario '{self._name}': {str(error)}")
                self._errors.append(error)
                self._attack_raised = self._stopped = True
            except BaseException:
                self._stopped = True
                raise
            finally:
                self._active_groups.discard(attack.logical_group_id)
                self._progress_bar.update(1)
                self._next_finish.set()
                self._next_finish = asyncio.Event()

    async def _run_attack_async(self, attack: AtomicAttack) -> None:
        attack.set_scenario_result_id(self._scenario_result_id)
        name = attack.atomic_attack_name
        result = await attack.run_async(
            executor=self._executor, return_partial_on_failure=True, operation_id=self._operation_id
        )
        # An error the attack returned leaves its objective unfinished, like one it raised.
        returned_errors = [
            (one.objective, RuntimeError(one.outcome_reason or f"Attack returned {one.outcome.value}"))
            for one in result.completed_results
            if one.outcome == AttackOutcome.ERROR
        ]
        incomplete = [*result.incomplete_objectives, *returned_errors]
        if self._window is not None:
            self._window.record(attack, result=result)
        completed_count = len(result.completed_results) - len(returned_errors)
        if not incomplete:
            logger.info(f"Atomic attack ('{name}') completed successfully with {completed_count} results")
            return
        logger.error(
            f"Atomic attack ('{name}') partially completed: {completed_count} completed, {len(incomplete)} incomplete"
        )
        for objective, error in incomplete:
            logger.error(f"  Incomplete objective '{objective[:50]}...': {str(error)}")
        self._errors.append(
            ScenarioPartialFailureException(
                atomic_attack_name=name, completed_count=completed_count, incomplete_objectives=incomplete
            )
        )
        self._incomplete_count += len(incomplete)
        if self._allowed_failures is not None and self._incomplete_count > self._allowed_failures:
            self._stopped = True

    def _stop_for_broken_target(self, window: _FailureWindow) -> None:
        self._stopped = True
        self._stop_reason = (
            f"{window.failed_count} attacks in a row failed, so the rest would most likely fail too. "
            f"This pass didn't start {len(self._waiting)} of its {self._attack_count} attacks."
        )
        logger.warning(f"Scenario '{self._name}' starts no more atomic attacks. {self._stop_reason}")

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
