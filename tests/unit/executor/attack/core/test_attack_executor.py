# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for the simplified AttackExecutor.

These tests verify the new API that uses AttackParameters and params_type.
"""

import asyncio
import dataclasses
import uuid
from datetime import datetime
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.async_utils import wait_for_completion_async, wait_for_event_async
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import (
    AttackContext,
    AttackExecutor,
    AttackExecutorResult,
    AttackParameters,
    AttackStrategy,
    PromptSendingAttack,
    SingleTurnAttackContext,
)
from pyrit.executor.attack.core.attack_executor import _observe_interrupted_executions
from pyrit.memory import CentralMemory
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    ComponentIdentifier,
    Message,
    SeedObjective,
    SeedPrompt,
)


# Helper to create a properly configured mock attack
def create_mock_attack(params_type=AttackParameters, context_type=SingleTurnAttackContext):
    """Create a mock attack with required attributes for the new executor."""
    attack = MagicMock(spec=AttackStrategy)
    attack.params_type = params_type
    attack._context_type = context_type
    attack.execute_with_context_async = AsyncMock()
    return attack


def create_attack_result(objective: str) -> AttackResult:
    """Create a sample attack result."""
    return AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective=objective,
        outcome=AttackOutcome.SUCCESS,
        executed_turns=1,
    )


def create_seed_group(objective: str) -> AttackSeedGroup:
    """Create a seed attack group with an objective."""
    return AttackSeedGroup(
        seeds=[
            SeedObjective(value=objective),
            SeedPrompt(value=objective, data_type="text"),
        ]
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_active_execution_snapshot_is_read_only_and_removed_on_cancellation() -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    target = MockPromptTarget()
    attack = PromptSendingAttack(objective_target=target)
    executor = AttackExecutor()
    original_send = target._send_prompt_to_target_async

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        started.set()
        await release.wait()
        return await original_send(normalized_conversation=normalized_conversation)

    with patch.object(target, "_send_prompt_to_target_async", side_effect=send_async):
        task = asyncio.create_task(executor.execute_attack_async(attack=attack, objectives=["Observe the attempt"]))
        try:
            await wait_for_event_async(event=started, tasks=[task])
            snapshot = executor.active_executions
            assert len(snapshot) == 1
            observed = snapshot[0]
            assert observed.conversation_ids == (observed.current_conversation_id,)
            metadata = await CentralMemory.get_memory_instance().get_conversation_metadata_async(
                conversation_id=observed.current_conversation_id
            )
            assert metadata is not None and metadata.attack_result_id == observed.attack_result_id
            assert executor.active_executions == snapshot
        finally:
            task.cancel()
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    assert executor.active_executions == ()


class _ParameterBuildAbort(BaseException):
    """Controlled fatal parameter-build failure."""


class _ParameterBuildSchedule:
    """Event-controlled parameter-build schedule with out-of-order failures."""

    def __init__(self) -> None:
        self.all_started = asyncio.Event()
        self.a_materialized = asyncio.Event()
        self.b_failed = asyncio.Event()
        self.started_count = 0
        self.failure_completion_order: list[str] = []
        self.generated_conversation_ids: list[str] = []
        self.successful_params: dict[str, AttackParameters] = {}
        self.b_error = RuntimeError("build B failed")
        self.c_error = ValueError("build C failed")

    async def build_async(self, *, seed_group: AttackSeedGroup, **_: Any) -> AttackParameters:
        objective = seed_group.objective.value
        self.started_count += 1
        if self.started_count == 3:
            self.all_started.set()
        await self.all_started.wait()

        if objective == "A":
            return await self._build_a_async()
        if objective == "B":
            await self.a_materialized.wait()
            self.failure_completion_order.append("B")
            self.b_failed.set()
            raise self.b_error
        if objective == "C":
            await self.b_failed.wait()
            self.failure_completion_order.append("C")
            raise self.c_error
        return await self._build_other_async(objective=objective)

    async def _build_a_async(self) -> AttackParameters:
        params = self._record_materialization(objective="A")
        self.a_materialized.set()
        await self.b_failed.wait()
        return params

    async def _build_other_async(self, *, objective: str) -> AttackParameters:
        await self.b_failed.wait()
        return self._record_materialization(objective=objective)

    def _record_materialization(self, *, objective: str) -> AttackParameters:
        conversation_id = f"conv-{objective}-1"
        self.generated_conversation_ids.append(conversation_id)
        params = AttackParameters(
            objective=objective,
            prepended_conversation=[Message.from_prompt(role="user", prompt=conversation_id)],
        )
        self.successful_params[objective] = params
        return params


@pytest.mark.usefixtures("patch_central_database")
class TestAttackExecutorInitialization:
    """Tests for AttackExecutor initialization."""

    def test_init_with_default_max_concurrency(self):
        executor = AttackExecutor()
        assert executor._max_concurrency == 1

    def test_init_with_custom_max_concurrency(self):
        executor = AttackExecutor(max_concurrency=10)
        assert executor._max_concurrency == 10

    @pytest.mark.parametrize("invalid_concurrency", [0, -1, -10])
    def test_init_raises_error_for_invalid_concurrency(self, invalid_concurrency):
        with pytest.raises(ValueError, match="max_concurrency must be a positive integer"):
            AttackExecutor(max_concurrency=invalid_concurrency)


@pytest.mark.usefixtures("patch_central_database")
class TestAttackExecutorSemaphoreLifecycle:
    """Tests for the lazy, loop-aware semaphore in ``AttackExecutor._get_semaphore``.

    The semaphore is constructed lazily (not in ``__init__``) and rebuilt whenever the
    running event loop changes. This guards against the ``RuntimeError: <Semaphore> is
    bound to a different event loop`` failure mode that bites callers who construct an
    ``AttackExecutor`` once and reuse it across ``asyncio.run(...)`` invocations.
    """

    def test_semaphore_is_none_immediately_after_init(self):
        """Constructor must NOT touch the running loop; semaphore stays unbound until used."""
        executor = AttackExecutor(max_concurrency=3)
        assert executor._semaphore is None
        assert executor._semaphore_loop is None

    async def test_first_get_semaphore_call_binds_to_running_loop(self):
        """First call inside a loop returns a Semaphore bound to that loop with correct permits."""
        executor = AttackExecutor(max_concurrency=3)

        sem = executor._get_semaphore()

        assert isinstance(sem, asyncio.Semaphore)
        # ``_value`` is CPython's internal permit counter — fine for a unit test sanity check.
        assert sem._value == 3  # type: ignore[attr-defined]
        assert executor._semaphore is sem
        assert executor._semaphore_loop is asyncio.get_running_loop()

    async def test_repeated_calls_in_same_loop_return_same_instance(self):
        """Within a single loop the semaphore must be reused (not rebuilt) so permits are shared."""
        executor = AttackExecutor(max_concurrency=2)

        sem1 = executor._get_semaphore()
        sem2 = executor._get_semaphore()
        sem3 = executor._get_semaphore()

        assert sem1 is sem2 is sem3

    def test_semaphore_is_rebuilt_when_event_loop_changes(self):
        """Reusing one AttackExecutor across asyncio.run() calls must NOT raise.

        This is the regression test for the loop-binding bug: an ``asyncio.Semaphore``
        bound to loop A raises ``RuntimeError`` if acquired under loop B. ``_get_semaphore``
        detects the loop change and rebuilds, so the same executor is safe to reuse.
        """
        executor = AttackExecutor(max_concurrency=2)

        captured: dict[str, object] = {}

        async def take_semaphore(label: str) -> None:
            sem = executor._get_semaphore()
            captured[f"{label}_sem"] = sem
            captured[f"{label}_loop"] = asyncio.get_running_loop()
            # Actually acquire so we'd see the "bound to different loop" RuntimeError if
            # the rebuild logic is broken.
            async with sem:
                pass

        asyncio.run(take_semaphore("first"))
        asyncio.run(take_semaphore("second"))

        # Two separate asyncio.run() calls create two separate loops.
        assert captured["first_loop"] is not captured["second_loop"]
        # And the semaphore must have been rebuilt for the second loop.
        assert captured["first_sem"] is not captured["second_sem"]


@pytest.mark.usefixtures("patch_central_database")
class TestExecuteAttackAsync:
    """Tests for execute_attack_async method."""

    async def test_execute_single_objective(self):
        """Test executing with a single objective."""
        attack = create_mock_attack()
        attack.execute_with_context_async.return_value = create_attack_result("Test")

        executor = AttackExecutor()
        results = await executor.execute_attack_async(
            attack=attack,
            objectives=["Test objective"],
        )

        assert len(results) == 1
        attack.execute_with_context_async.assert_called_once()

    async def test_execute_multiple_objectives(self):
        """Test executing with multiple objectives."""
        attack = create_mock_attack()
        attack.execute_with_context_async.side_effect = [create_attack_result(f"Obj{i}") for i in range(3)]

        executor = AttackExecutor(max_concurrency=5)
        results = await executor.execute_attack_async(
            attack=attack,
            objectives=["Obj1", "Obj2", "Obj3"],
        )

        assert len(results) == 3
        assert attack.execute_with_context_async.call_count == 3

    async def test_execute_with_broadcast_memory_labels(self):
        """Test memory_labels broadcast to all objectives."""
        attack = create_mock_attack()
        attack.execute_with_context_async.return_value = create_attack_result("Test")

        executor = AttackExecutor()
        await executor.execute_attack_async(
            attack=attack,
            objectives=["Obj1", "Obj2"],
            memory_labels={"test": "value"},
        )

        # Check that contexts were created with memory_labels
        calls = attack.execute_with_context_async.call_args_list
        for call in calls:
            context = call.kwargs["context"]
            assert context.params.memory_labels == {"test": "value"}

    async def test_execute_with_field_overrides(self):
        """Test field_overrides provides per-objective values."""
        attack = create_mock_attack()
        attack.execute_with_context_async.return_value = create_attack_result("Test")

        executor = AttackExecutor()
        await executor.execute_attack_async(
            attack=attack,
            objectives=["Obj1", "Obj2"],
            field_overrides=[
                {"memory_labels": {"id": "1"}},
                {"memory_labels": {"id": "2"}},
            ],
        )

        calls = attack.execute_with_context_async.call_args_list
        assert calls[0].kwargs["context"].params.memory_labels == {"id": "1"}
        assert calls[1].kwargs["context"].params.memory_labels == {"id": "2"}

    async def test_validates_empty_objectives(self):
        """Test that empty objectives raises ValueError."""
        attack = create_mock_attack()
        executor = AttackExecutor()

        with pytest.raises(ValueError, match="At least one objective must be provided"):
            await executor.execute_attack_async(attack=attack, objectives=[])

    async def test_validates_field_overrides_length(self):
        """Test validation of field_overrides length."""
        attack = create_mock_attack()
        executor = AttackExecutor()

        with pytest.raises(ValueError, match="field_overrides length .* must match"):
            await executor.execute_attack_async(
                attack=attack,
                objectives=["Obj1", "Obj2"],
                field_overrides=[{}],  # Wrong length
            )

    async def test_validates_explicit_empty_field_overrides(self):
        """Test that explicit empty field_overrides still validate length."""
        attack = create_mock_attack()
        executor = AttackExecutor()

        with pytest.raises(ValueError, match="field_overrides length .* must match"):
            await executor.execute_attack_async(
                attack=attack,
                objectives=["Obj1", "Obj2"],
                field_overrides=[],
            )

    async def test_concurrency_control(self):
        """Test that concurrency is properly limited."""
        attack = create_mock_attack()
        max_concurrency = 2
        executor = AttackExecutor(max_concurrency=max_concurrency)

        concurrent_count = 0
        max_concurrent = 0

        async def mock_execute(*, context):
            nonlocal concurrent_count, max_concurrent
            concurrent_count += 1
            max_concurrent = max(max_concurrent, concurrent_count)
            # Yield so other tasks bounded by the semaphore can also enter.
            await asyncio.sleep(0)
            concurrent_count -= 1
            return create_attack_result(context.params.objective)

        attack.execute_with_context_async.side_effect = mock_execute

        await executor.execute_attack_async(
            attack=attack,
            objectives=[f"Obj{i}" for i in range(10)],
        )

        assert max_concurrent <= max_concurrency

    async def test_single_concurrency_serializes_execution(self):
        """Test that max_concurrency=1 truly serializes execution."""
        attack = create_mock_attack()
        executor = AttackExecutor(max_concurrency=1)

        execution_order = []

        async def mock_execute(*, context):
            objective = context.params.objective
            execution_order.append(f"start_{objective}")
            # Yield once so another task could interleave if max_concurrency > 1.
            await asyncio.sleep(0)
            execution_order.append(f"end_{objective}")
            return create_attack_result(objective)

        attack.execute_with_context_async.side_effect = mock_execute

        await executor.execute_attack_async(
            attack=attack,
            objectives=["A", "B", "C"],
        )

        # With max_concurrency=1, executions should not overlap
        expected_order = ["start_A", "end_A", "start_B", "end_B", "start_C", "end_C"]
        assert execution_order == expected_order

    async def test_outer_cancellation_cleans_execution_tasks_and_executor_is_reusable(self) -> None:
        attack = create_mock_attack()
        executor = AttackExecutor(max_concurrency=2)
        all_slots_started = asyncio.Event()
        release = asyncio.Event()
        started: list[str] = []
        cancelled: list[str] = []
        finalized: list[str] = []
        completed_writes: list[str] = []

        async def block_execution_async(*, context: SingleTurnAttackContext) -> AttackResult:
            objective = context.params.objective
            started.append(objective)
            if len(started) == 2:
                all_slots_started.set()
            try:
                await release.wait()
                completed_writes.append(objective)
                return create_attack_result(objective)
            except asyncio.CancelledError:
                cancelled.append(objective)
                raise
            finally:
                finalized.append(objective)

        attack.execute_with_context_async.side_effect = block_execution_async
        tasks_before_execution = asyncio.all_tasks()
        execution_task = asyncio.create_task(
            executor.execute_attack_async(
                attack=attack,
                objectives=["A", "B", "C"],
            )
        )
        execution_tasks: set[asyncio.Task[Any]] = set()
        try:
            await wait_for_event_async(event=all_slots_started, tasks=[execution_task])
            execution_tasks = asyncio.all_tasks() - tasks_before_execution - {execution_task}

            assert len(execution_tasks) == 3
            assert started == ["A", "B"]
            assert attack.execute_with_context_async.await_count == 2

            execution_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=execution_task)

            assert cancelled == ["A", "B"]
            assert finalized == ["A", "B"]
            assert completed_writes == []
            assert all(task.done() and task.cancelled() for task in execution_tasks)
            assert executor._get_semaphore()._value == 2  # type: ignore[attr-defined]

            release.set()
            loop_turn_completed = asyncio.Event()
            asyncio.get_running_loop().call_soon(loop_turn_completed.set)
            await loop_turn_completed.wait()

            assert started == ["A", "B"]
            assert completed_writes == []
        finally:
            release.set()
            for task in (execution_task, *execution_tasks):
                if not task.done():
                    task.cancel()
            await wait_for_completion_async(
                future=asyncio.gather(execution_task, *execution_tasks, return_exceptions=True)
            )

        attack.execute_with_context_async.reset_mock()
        attack.execute_with_context_async.side_effect = lambda *, context: create_attack_result(
            context.params.objective
        )
        result = await executor.execute_attack_async(
            attack=attack,
            objectives=["D", "E", "F"],
        )

        assert [item.objective for item in result.completed_results] == ["D", "E", "F"]
        assert result.incomplete_objectives == []
        assert result.input_indices == [0, 1, 2]
        assert attack.execute_with_context_async.await_count == 3


@pytest.mark.usefixtures("patch_central_database")
class TestExecuteAttackFromSeedGroupsAsync:
    """Tests for execute_attack_from_seed_groups_async method."""

    @pytest.mark.parametrize("field", ["atomic_attack_identifiers", "result_metadata"])
    async def test_validates_per_input_recording_data_length_async(self, *, field: str) -> None:
        attack = create_mock_attack()

        with pytest.raises(ValueError, match=rf"{field} length .* must match seed_groups"):
            await AttackExecutor().execute_attack_from_seed_groups_async(
                attack=attack, seed_groups=[create_seed_group("objective")], **{field: []}
            )

        attack.execute_with_context_async.assert_not_awaited()

    async def test_recording_data_stays_aligned_and_isolated_after_parameter_build_failures_async(self) -> None:
        attack = create_mock_attack()
        schedule = _ParameterBuildSchedule()
        groups = [create_seed_group(objective) for objective in ["C", "A", "D", "B"]]
        identifiers = [
            AtomicAttackIdentifier.build(
                attack_identifier=ComponentIdentifier(class_name="TestAttack", class_module="tests"),
                seed_group=group,
            )
            for group in groups
        ]
        shared_nested: dict[str, list[str]] = {"executed": []}
        metadata = [{"source": group.objective.value, "nested": shared_nested} for group in groups]
        executed_contexts: list[SingleTurnAttackContext] = []

        async def execute_async(*, context: SingleTurnAttackContext) -> AttackResult:
            assert context._result_metadata["source"] == context.params.objective
            assert context._result_metadata["nested"]["executed"] == []
            context._result_metadata["nested"]["executed"].append(context.params.objective)
            executed_contexts.append(context)
            return create_attack_result(context.params.objective)

        attack.execute_with_context_async.side_effect = execute_async
        with patch.object(AttackParameters, "from_seed_group_async", new=AsyncMock(side_effect=schedule.build_async)):
            result = await AttackExecutor(max_concurrency=4).execute_attack_from_seed_groups_async(
                attack=attack,
                seed_groups=groups,
                atomic_attack_identifiers=identifiers,
                result_metadata=metadata,
                return_partial_on_failure=True,
            )

        assert result.input_indices == [1, 2]
        assert [context.params.objective for context in executed_contexts] == ["A", "D"]
        assert [context._atomic_attack_identifier for context in executed_contexts] == [identifiers[1], identifiers[2]]
        assert all(
            context._atomic_attack_identifier is not identifier
            for context, identifier in zip(executed_contexts, [identifiers[1], identifiers[2]], strict=True)
        )
        assert shared_nested == {"executed": []}

    async def test_extracts_objectives_from_seed_groups(self):
        """Test that objectives are extracted from seed groups."""
        attack = create_mock_attack()
        attack.execute_with_context_async.return_value = create_attack_result("Test")

        executor = AttackExecutor()
        sg1 = create_seed_group("Objective 1")
        sg2 = create_seed_group("Objective 2")

        await executor.execute_attack_from_seed_groups_async(
            attack=attack,
            seed_groups=[sg1, sg2],
        )

        calls = attack.execute_with_context_async.call_args_list
        assert calls[0].kwargs["context"].params.objective == "Objective 1"
        assert calls[1].kwargs["context"].params.objective == "Objective 2"

    async def test_validates_empty_seed_groups(self):
        """Test that empty seed_groups raises ValueError."""
        attack = create_mock_attack()
        executor = AttackExecutor()

        with pytest.raises(ValueError, match="At least one seed_group must be provided"):
            await executor.execute_attack_from_seed_groups_async(
                attack=attack,
                seed_groups=[],
            )

    async def test_validates_seed_group_has_objective(self):
        """Test that seed groups without objectives raise ValueError at construction."""
        # AttackSeedGroup now validates exactly one objective at construction
        with pytest.raises(ValueError, match="must have exactly one objective"):
            AttackSeedGroup(seeds=[SeedPrompt(value="test", data_type="text")])

    async def test_passes_broadcast_fields(self):
        """Test that broadcast fields are passed to all seed groups."""
        attack = create_mock_attack()
        attack.execute_with_context_async.return_value = create_attack_result("Test")

        executor = AttackExecutor()
        sg = create_seed_group("Test objective")

        await executor.execute_attack_from_seed_groups_async(
            attack=attack,
            seed_groups=[sg],
            memory_labels={"broadcast": "value"},
        )

        context = attack.execute_with_context_async.call_args.kwargs["context"]
        assert context.params.memory_labels == {"broadcast": "value"}

    async def test_passes_adversarial_chat_and_objective_scorer(self):
        """Test that adversarial_chat and objective_scorer are passed to from_seed_group_async."""
        attack = create_mock_attack()
        attack.execute_with_context_async.return_value = create_attack_result("Test")

        mock_adversarial_chat = MagicMock()
        mock_objective_scorer = MagicMock()
        captured_kwargs = {}

        original_from_seed_group_async = attack.params_type.from_seed_group_async

        async def capture_from_seed_group_async(*, seed_group, **kwargs):
            captured_kwargs.update(kwargs)
            return await original_from_seed_group_async(seed_group=seed_group, **kwargs)

        # patch.object restores the underlying classmethod descriptor; assigning the
        # attribute back by hand would leave a method bound to AttackParameters behind,
        # so subclasses would resolve cls to the base class.
        with patch.object(attack.params_type, "from_seed_group_async", capture_from_seed_group_async):
            executor = AttackExecutor()
            sg = create_seed_group("Test objective")

            await executor.execute_attack_from_seed_groups_async(
                attack=attack,
                seed_groups=[sg],
                adversarial_chat=mock_adversarial_chat,
                objective_scorer=mock_objective_scorer,
            )

            assert captured_kwargs.get("adversarial_chat") is mock_adversarial_chat
            assert captured_kwargs.get("objective_scorer") is mock_objective_scorer

    async def test_passes_objective_target_to_parameter_building(self):
        attack = create_mock_attack()
        attack.execute_with_context_async.return_value = create_attack_result("Test")
        attack.get_objective_target.return_value = objective_target = MagicMock()
        build_mock = AsyncMock(
            side_effect=lambda **kwargs: AttackParameters(objective=kwargs["seed_group"].objective.value)
        )

        with patch.object(AttackParameters, "from_seed_group_async", new=build_mock):
            await AttackExecutor().execute_attack_from_seed_groups_async(
                attack=attack, seed_groups=[create_seed_group("Objective")]
            )

        assert build_mock.call_args.kwargs["objective_target"] is objective_target

    async def test_validates_explicit_empty_field_overrides_for_seed_groups(self):
        """Test that explicit empty field_overrides still validate seed group length."""
        attack = create_mock_attack()
        executor = AttackExecutor()
        sg1 = create_seed_group("Objective 1")
        sg2 = create_seed_group("Objective 2")

        with pytest.raises(ValueError, match="field_overrides length .* must match"):
            await executor.execute_attack_from_seed_groups_async(
                attack=attack,
                seed_groups=[sg1, sg2],
                field_overrides=[],
            )

    async def test_parameter_build_failure_returns_partial_results_in_input_order(self) -> None:
        """Successful side-effectful builds execute while build failures retain input order."""
        attack = create_mock_attack()
        schedule = _ParameterBuildSchedule()
        build_mock = AsyncMock(side_effect=schedule.build_async)
        executed_params: list[AttackParameters] = []

        async def execute_async(*, context: SingleTurnAttackContext) -> AttackResult:
            executed_params.append(context.params)
            return create_attack_result(context.params.objective)

        attack.execute_with_context_async.side_effect = execute_async
        seed_groups = [create_seed_group(objective) for objective in ["C", "A", "B"]]

        with patch.object(AttackParameters, "from_seed_group_async", new=build_mock):
            result = await AttackExecutor(max_concurrency=3).execute_attack_from_seed_groups_async(
                attack=attack,
                seed_groups=seed_groups,
                return_partial_on_failure=True,
            )

        assert schedule.failure_completion_order == ["B", "C"]
        assert schedule.generated_conversation_ids == ["conv-A-1"]
        assert executed_params == [schedule.successful_params["A"]]
        assert [completed.objective for completed in result.completed_results] == ["A"]
        assert result.input_indices == [1]
        assert [objective for objective, _ in result.incomplete_objectives] == ["C", "B"]
        assert result.incomplete_objectives[0][1] is schedule.c_error
        assert result.incomplete_objectives[1][1] is schedule.b_error
        assert result.incomplete_result_ids == [None, None]

    async def test_parameter_build_failure_strict_mode_suppresses_execution(self) -> None:
        """Strict mode settles all builds and raises the first input-ordered failure."""
        attack = create_mock_attack()
        schedule = _ParameterBuildSchedule()
        build_mock = AsyncMock(side_effect=schedule.build_async)
        seed_groups = [create_seed_group(objective) for objective in ["C", "A", "B"]]

        with (
            patch.object(AttackParameters, "from_seed_group_async", new=build_mock),
            pytest.raises(ValueError, match="build C failed") as exc_info,
        ):
            await AttackExecutor(max_concurrency=3).execute_attack_from_seed_groups_async(
                attack=attack,
                seed_groups=seed_groups,
            )

        assert exc_info.value is schedule.c_error
        assert schedule.started_count == 3
        assert schedule.failure_completion_order == ["B", "C"]
        assert schedule.generated_conversation_ids == ["conv-A-1"]
        attack.execute_with_context_async.assert_not_awaited()

    async def test_build_and_execution_failures_preserve_original_input_order(self) -> None:
        """Build and execution failures merge by original seed-group position."""
        attack = create_mock_attack()
        schedule = _ParameterBuildSchedule()
        build_mock = AsyncMock(side_effect=schedule.build_async)
        a_execution_failed = asyncio.Event()
        a_error = LookupError("execute A failed")
        a_result_id = str(uuid.uuid4())

        async def execute_async(*, context: SingleTurnAttackContext) -> AttackResult:
            if context.params.objective == "A":
                context._persisted_attack_result_id = a_result_id
                a_execution_failed.set()
                raise a_error
            await a_execution_failed.wait()
            return create_attack_result(context.params.objective)

        attack.execute_with_context_async.side_effect = execute_async
        seed_groups = [create_seed_group(objective) for objective in ["C", "A", "D", "B"]]

        with patch.object(AttackParameters, "from_seed_group_async", new=build_mock):
            result = await AttackExecutor(max_concurrency=4).execute_attack_from_seed_groups_async(
                attack=attack,
                seed_groups=seed_groups,
                return_partial_on_failure=True,
            )

        assert schedule.failure_completion_order == ["B", "C"]
        assert schedule.generated_conversation_ids == ["conv-A-1", "conv-D-1"]
        assert [completed.objective for completed in result.completed_results] == ["D"]
        assert result.input_indices == [2]
        assert [objective for objective, _ in result.incomplete_objectives] == ["C", "A", "B"]
        assert result.incomplete_objectives[0][1] is schedule.c_error
        assert result.incomplete_objectives[1][1] is a_error
        assert result.incomplete_objectives[2][1] is schedule.b_error
        assert result.incomplete_result_ids == [None, a_result_id, None]

    @pytest.mark.parametrize("fatal_type", [asyncio.CancelledError, _ParameterBuildAbort])
    async def test_parameter_build_base_exception_propagates(
        self,
        fatal_type: type[BaseException],
    ) -> None:
        """Cancellation and other fatal base exceptions are never partial results."""
        attack = create_mock_attack()
        all_started = asyncio.Event()
        started_count = 0
        fatal_error = fatal_type("fatal build")

        async def build_async(*, seed_group: AttackSeedGroup, **_: Any) -> AttackParameters:
            nonlocal started_count
            started_count += 1
            if started_count == 2:
                all_started.set()
            await all_started.wait()
            if seed_group.objective.value == "B":
                raise fatal_error
            return AttackParameters(objective=seed_group.objective.value)

        build_mock = AsyncMock(side_effect=build_async)
        with (
            patch.object(AttackParameters, "from_seed_group_async", new=build_mock),
            pytest.raises(fatal_type) as exc_info,
        ):
            await AttackExecutor(max_concurrency=2).execute_attack_from_seed_groups_async(
                attack=attack,
                seed_groups=[create_seed_group("A"), create_seed_group("B")],
                return_partial_on_failure=True,
            )

        if fatal_type is not asyncio.CancelledError:
            assert exc_info.value is fatal_error
        assert build_mock.await_count == 2
        attack.execute_with_context_async.assert_not_awaited()


@pytest.mark.usefixtures("patch_central_database")
class TestAttributionPropagation:
    """Tests for AttackResultAttribution propagation through the AttackExecutor.

    The executor stamps the same ``AttackResultAttribution`` on every per-task
    context. Per-task identity is reconstructed from each row's own
    ``objective_sha256`` at hydration/resume time, so no positional state is
    threaded through the executor.
    """

    async def test_attribution_stamps_every_per_task_context(self):
        from pyrit.executor.attack.core.attack_result_attribution import AttackResultAttribution

        attack = create_mock_attack()
        seen_parent_ids: list[str] = []
        seen_collections: list[str] = []

        async def capture(context):
            attr = context._attribution
            assert attr is not None
            seen_parent_ids.append(attr.parent_id)
            seen_collections.append(attr.parent_collection)
            return create_attack_result(context.params.objective)

        attack.execute_with_context_async = AsyncMock(side_effect=capture)

        seed_groups = [create_seed_group(f"obj-{i}") for i in range(4)]
        attribution = AttackResultAttribution(parent_id="sid", parent_collection="atomic")

        executor = AttackExecutor(max_concurrency=1)
        result = await executor.execute_attack_from_seed_groups_async(
            attack=attack,
            seed_groups=seed_groups,
            attribution=attribution,
        )

        assert seen_parent_ids == ["sid"] * 4
        assert seen_collections == ["atomic"] * 4
        assert len(result.completed_results) == 4

    async def test_attribution_parallel_safe_with_high_concurrency(self):
        """At max_concurrency > 1, every task still sees the same attribution
        regardless of completion order — there is no per-task positional state.
        """
        from pyrit.executor.attack.core.attack_result_attribution import AttackResultAttribution

        attack = create_mock_attack()
        seen: dict[str, AttackResultAttribution] = {}

        async def out_of_order(context):
            attr = context._attribution
            assert attr is not None
            # Yield so all tasks run concurrently under the high-concurrency executor;
            # the assertion verifies attribution is per-task regardless of order.
            await asyncio.sleep(0)
            seen[context.params.objective] = attr
            return create_attack_result(context.params.objective)

        attack.execute_with_context_async = AsyncMock(side_effect=out_of_order)

        seed_groups = [create_seed_group(f"obj-{i}") for i in range(6)]
        attribution = AttackResultAttribution(parent_id="sid", parent_collection="atomic")

        executor = AttackExecutor(max_concurrency=6)
        await executor.execute_attack_from_seed_groups_async(
            attack=attack,
            seed_groups=seed_groups,
            attribution=attribution,
        )

        for i in range(6):
            attr = seen[f"obj-{i}"]
            assert attr.parent_id == "sid"
            assert attr.parent_collection == "atomic"

    async def test_no_attribution_leaves_context_attribution_none(self):
        attack = create_mock_attack()

        async def capture(context):
            attr = context._attribution
            assert attr is None
            return create_attack_result(context.params.objective)

        attack.execute_with_context_async = AsyncMock(side_effect=capture)

        seed_groups = [create_seed_group("obj-0"), create_seed_group("obj-1")]
        executor = AttackExecutor(max_concurrency=2)
        await executor.execute_attack_from_seed_groups_async(
            attack=attack,
            seed_groups=seed_groups,
        )


@pytest.mark.usefixtures("patch_central_database")
class TestPartialFailureHandling:
    """Tests for partial failure handling."""

    async def test_partial_failure_preserves_input_indices(self):
        """Test that input_indices correctly maps completed results when some fail."""
        attack = create_mock_attack()

        async def mock_execute(*, context):
            if "fail" in context.params.objective:
                raise RuntimeError("Execution failed")
            return create_attack_result(context.params.objective)

        attack.execute_with_context_async.side_effect = mock_execute

        executor = AttackExecutor()
        result = await executor.execute_attack_async(
            attack=attack,
            objectives=["success0", "fail1", "success2"],
            return_partial_on_failure=True,
        )

        # success0 is input index 0, fail1 is index 1 (excluded), success2 is index 2
        assert len(result.completed_results) == 2
        assert result.input_indices == [0, 2]

    async def test_all_succeed_input_indices_sequential(self):
        """Test that input_indices is [0, 1, 2, ...] when all succeed."""
        attack = create_mock_attack()
        attack.execute_with_context_async.side_effect = lambda *, context: create_attack_result(
            context.params.objective
        )

        executor = AttackExecutor()
        result = await executor.execute_attack_async(
            attack=attack,
            objectives=["obj0", "obj1", "obj2"],
        )

        assert result.input_indices == [0, 1, 2]

    async def test_partial_failure_with_return_partial(self):
        """Test return_partial_on_failure=True returns partial results."""
        attack = create_mock_attack()

        async def mock_execute(*, context):
            if "fail" in context.params.objective:
                raise RuntimeError("Execution failed")
            return create_attack_result(context.params.objective)

        attack.execute_with_context_async.side_effect = mock_execute

        executor = AttackExecutor()
        result = await executor.execute_attack_async(
            attack=attack,
            objectives=["success1", "fail", "success2"],
            return_partial_on_failure=True,
        )

        assert len(result.completed_results) == 2
        assert len(result.incomplete_objectives) == 1
        assert result.has_incomplete
        assert result.incomplete_result_ids == [None]

    async def test_failure_result_ids_follow_input_order_not_completion_order_async(self) -> None:
        attack = create_mock_attack()
        ids = {objective: str(uuid.uuid4()) for objective in ("first", "second")}
        second_failed = asyncio.Event()
        shared_error = RuntimeError("shared failure")

        async def fail_async(*, context: SingleTurnAttackContext) -> AttackResult:
            context._persisted_attack_result_id = ids[context.objective]
            if context.objective == "first":
                await second_failed.wait()
            else:
                second_failed.set()
            raise shared_error

        attack.execute_with_context_async.side_effect = fail_async
        result = await AttackExecutor(max_concurrency=2).execute_attack_async(
            attack=attack,
            objectives=["first", "second"],
            return_partial_on_failure=True,
        )

        assert result.incomplete_objectives == [("first", shared_error), ("second", shared_error)]
        assert result.incomplete_result_ids == [ids["first"], ids["second"]]

    def test_processing_rejects_misaligned_result_ids(self) -> None:
        with pytest.raises(ValueError, match="persisted_result_ids length"):
            AttackExecutor()._process_execution_results(
                objectives=["obj"],
                results_or_exceptions=[RuntimeError("failed")],
                return_partial_on_failure=True,
                persisted_result_ids=[],
            )

    async def test_partial_failure_raises_by_default(self):
        """Test that failures raise exception by default."""
        attack = create_mock_attack()

        async def mock_execute(*, context):
            raise RuntimeError("Execution failed")

        attack.execute_with_context_async.side_effect = mock_execute

        executor = AttackExecutor()
        with pytest.raises(RuntimeError, match="Execution failed"):
            await executor.execute_attack_async(
                attack=attack,
                objectives=["Test"],
            )

    @pytest.mark.parametrize("fatal_type", [asyncio.CancelledError, _ParameterBuildAbort])
    async def test_execution_base_exception_propagates(
        self,
        fatal_type: type[BaseException],
    ) -> None:
        """Cancellation and other fatal base exceptions are not incomplete objectives."""
        attack = create_mock_attack()
        fatal_error = fatal_type("fatal execution")
        attack.execute_with_context_async.side_effect = fatal_error

        with pytest.raises(fatal_type):
            await AttackExecutor().execute_attack_async(
                attack=attack,
                objectives=["Test"],
                return_partial_on_failure=True,
            )


@pytest.mark.usefixtures("patch_central_database")
class TestAttackExecutorResult:
    """Tests for AttackExecutorResult dataclass."""

    def test_iteration(self):
        """Test that result is iterable."""
        results = [create_attack_result(f"Obj{i}") for i in range(3)]
        executor_result = AttackExecutorResult(
            completed_results=results,
            incomplete_objectives=[],
        )

        assert list(executor_result) == results

    def test_len(self):
        """Test len() on result."""
        results = [create_attack_result(f"Obj{i}") for i in range(3)]
        executor_result = AttackExecutorResult(
            completed_results=results,
            incomplete_objectives=[],
        )

        assert len(executor_result) == 3

    def test_indexing(self):
        """Test indexing into result."""
        results = [create_attack_result(f"Obj{i}") for i in range(3)]
        executor_result = AttackExecutorResult(
            completed_results=results,
            incomplete_objectives=[],
        )

        assert executor_result[0] == results[0]
        assert executor_result[2] == results[2]

    def test_has_incomplete_true(self):
        """Test has_incomplete when there are incomplete objectives."""
        executor_result = AttackExecutorResult(
            completed_results=[],
            incomplete_objectives=[("Obj1", RuntimeError("Failed"))],
        )

        assert executor_result.has_incomplete is True

    def test_has_incomplete_false(self):
        """Test has_incomplete when all complete."""
        executor_result = AttackExecutorResult(
            completed_results=[create_attack_result("Test")],
            incomplete_objectives=[],
        )

        assert executor_result.has_incomplete is False

    def test_raise_if_incomplete(self):
        """Test raise_if_incomplete raises first exception."""
        error = RuntimeError("First error")
        executor_result = AttackExecutorResult(
            completed_results=[],
            incomplete_objectives=[("Obj1", error)],
        )

        with pytest.raises(RuntimeError, match="First error"):
            executor_result.raise_if_incomplete()

    def test_get_results_raises_when_incomplete(self):
        """Test get_results raises when incomplete."""
        executor_result = AttackExecutorResult(
            completed_results=[create_attack_result("Test")],
            incomplete_objectives=[("Obj1", RuntimeError("Failed"))],
        )

        with pytest.raises(RuntimeError):
            executor_result.get_results()

    def test_get_results_returns_when_complete(self):
        """Test get_results returns results when all complete."""
        results = [create_attack_result("Test")]
        executor_result = AttackExecutorResult(
            completed_results=results,
            incomplete_objectives=[],
        )

        assert executor_result.get_results() == results

    def test_input_indices_default_empty(self):
        """Test that input_indices defaults to empty list."""
        executor_result = AttackExecutorResult(
            completed_results=[create_attack_result("Test")],
            incomplete_objectives=[],
        )

        assert executor_result.input_indices == []

    def test_input_indices_preserved(self):
        """Test that input_indices are preserved when set."""
        executor_result = AttackExecutorResult(
            completed_results=[create_attack_result("Test")],
            incomplete_objectives=[],
            input_indices=[2],
        )

        assert executor_result.input_indices == [2]

    def test_failure_result_ids_can_be_omitted(self) -> None:
        result = AttackExecutorResult(completed_results=[], incomplete_objectives=[("obj", RuntimeError("failed"))])
        assert result.incomplete_result_ids == []

    def test_failure_result_ids_reject_misaligned_list(self) -> None:
        with pytest.raises(ValueError, match="incomplete_result_ids length"):
            AttackExecutorResult(
                completed_results=[],
                incomplete_objectives=[("obj", RuntimeError("failed"))],
                incomplete_result_ids=["first", "second"],
            )

    def test_results_by_input_index_and_lookup_with_partial_results(self) -> None:
        r0 = create_attack_result("Obj0")
        r2 = create_attack_result("Obj2")
        result = AttackExecutorResult(
            completed_results=[r0, r2],
            incomplete_objectives=[("Obj1", RuntimeError("failed"))],
            input_indices=[0, 2],
        )

        assert result.results_by_input_index() == {0: r0, 2: r2}
        assert result.get_result_for_input(index=0) is r0
        assert result.get_result_for_input(index=1) is None
        assert result.get_result_for_input(index=2) is r2

    def test_results_by_input_index_complete_fallback_and_validation(self) -> None:
        r0 = create_attack_result("Obj0")
        complete = AttackExecutorResult(completed_results=[r0], incomplete_objectives=[])
        assert complete.results_by_input_index() == {0: r0}
        assert complete.get_result_for_input(index=0) is r0

        partial_without_indices = AttackExecutorResult(
            completed_results=[r0],
            incomplete_objectives=[("Obj1", RuntimeError("failed"))],
        )
        with pytest.raises(ValueError, match="input_indices is required"):
            partial_without_indices.results_by_input_index()

        all_failed = AttackExecutorResult(
            completed_results=[],
            incomplete_objectives=[("Obj0", RuntimeError("failed"))],
            input_indices=[],
        )
        assert all_failed.results_by_input_index() == {}
        assert all_failed.get_result_for_input(index=0) is None

        with pytest.raises(ValueError, match="non-negative integer"):
            complete.get_result_for_input(index=-1)

        with pytest.raises(ValueError, match="non-negative integer"):
            complete.get_result_for_input(index=True)

    def test_attack_executor_rejects_bool_max_concurrency(self) -> None:
        with pytest.raises(ValueError, match="max_concurrency must be a positive integer"):
            AttackExecutor(max_concurrency=True)


@pytest.mark.usefixtures("patch_central_database")
class TestParamsTypeIntegration:
    """Tests for params_type integration with executor."""

    async def test_excluded_params_type_rejects_excluded_fields(self):
        """Test that params_type.excluding() properly rejects fields."""
        # Create a params type that excludes next_message
        LimitedParams = AttackParameters.excluding("next_message", "prepended_conversation")  # noqa: N806

        attack = create_mock_attack(params_type=LimitedParams)
        attack.execute_with_context_async.return_value = create_attack_result("Test")

        executor = AttackExecutor()

        # This should work - only passing valid fields
        await executor.execute_attack_async(
            attack=attack,
            objectives=["Test"],
            memory_labels={"test": "value"},
        )

        # Verify context was created with correct params type
        context = attack.execute_with_context_async.call_args.kwargs["context"]
        fields = {f.name for f in dataclasses.fields(context.params)}
        assert "next_message" not in fields
        assert "prepended_conversation" not in fields
        assert "objective" in fields
        assert "memory_labels" in fields


class TestInterruptedExecutionObserver:
    """Tests for reporting cancelled executions to the interrupted-execution observer."""

    async def test_cancellation_passes_started_at_to_observer_by_keyword_async(self) -> None:
        attack = create_mock_attack()
        executor = AttackExecutor()
        started = asyncio.Event()
        observed: list[tuple[AttackContext[Any], datetime]] = []

        def observer(context: AttackContext[Any], *, started_at: datetime) -> None:
            observed.append((context, started_at))

        async def block_execution_async(*, context: SingleTurnAttackContext) -> None:
            context._attack_result_id = "attack-result-1"
            started.set()
            await asyncio.Event().wait()

        attack.execute_with_context_async.side_effect = block_execution_async
        with _observe_interrupted_executions(observer):
            task = asyncio.create_task(executor.execute_attack_async(attack=attack, objectives=["A"]))
        await wait_for_event_async(event=started, tasks=[task])

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await wait_for_completion_async(future=task)

        assert len(observed) == 1
        context, started_at = observed[0]
        assert context.attack_result_id == "attack-result-1"
        assert context.params.objective == "A"
        assert isinstance(started_at, datetime)
