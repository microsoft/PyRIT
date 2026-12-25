# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Additional tests for Scenario retry with AttackExecutorResult functionality."""

import asyncio
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from unit.async_utils import (
    TEST_WATCHDOG_SECONDS,
    drain_tasks_async,
    get_defined_tasks,
    wait_for_completion_async,
    wait_for_event_async,
)
from unit.mocks import MockPromptTarget

from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import AttackExecutorResult, PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    ComponentIdentifier,
    ScenarioRunPlanGroupKind,
    ScenarioRunState,
    SeedObjective,
    config_hash,
)
from pyrit.prompt_target import PromptTarget
from pyrit.scenario import ScenarioResult, ScenarioRunner
from pyrit.scenario.core import AtomicAttack, AttackTechnique, BaselineAttackPolicy, Scenario, ScenarioTechnique
from pyrit.scenario.core.scenario_run_pass import _ScenarioRunPass
from pyrit.score import TrueFalseScorer


def _mock_scorer_id(name: str = "MockScorer") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="test",
    )


@pytest.fixture
def mock_objective_target():
    """Create a mock objective target for testing."""
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = ComponentIdentifier(
        class_name="MockTarget",
        class_module="test",
    )
    return target


async def save_attack_results_to_memory_async(attack_results, *, atomic_attack=None):
    """
    Helper function to save attack results to memory. When ``atomic_attack`` is
    provided, also stamps ``attribution_parent_id`` and ``attribution_data`` on
    each result the same way the real attack persistence path does — so
    foreign-key-based
    hydration in ``get_scenario_results`` finds them.
    """
    if atomic_attack is not None:
        sid = getattr(atomic_attack, "_scenario_result_id", None)
        name = getattr(atomic_attack, "atomic_attack_name", None)
        if sid and name:
            for r in attack_results:
                r.attribution_parent_id = sid
                r.attribution_data = {
                    "parent_collection": name,
                    "parent_eval_hash": atomic_attack.technique_eval_hash,
                }
    memory = CentralMemory.get_memory_instance()
    (await memory.add_attack_results_to_memory_async(attack_results=attack_results))


def create_mock_atomic_attack(name: str, objectives: list[str]) -> MagicMock:
    """Create a mock AtomicAttack with required attributes for baseline creation.

    The mock tracks its objectives and properly updates when
    drop_seed_groups_with_hashes is called.
    """
    from pyrit.common.utils import to_sha256

    mock_attack_strategy = MagicMock()
    mock_attack_strategy.get_objective_target.return_value = MagicMock()
    mock_attack_strategy.get_attack_scoring_config.return_value = MagicMock()

    attack = MagicMock(spec=AtomicAttack)
    attack.attack_technique.attack.IS_COMPOUND = False
    attack.group_kind = ScenarioRunPlanGroupKind.ATTACK
    attack.seed_group_adaptations = {}
    attack.cached_results = {}
    attack.cached_seed_groups = []
    attack.selected_technique_eval_hashes = None
    attack.technique_name = None
    attack.trial_index = None
    attack.objective_scorer_binding = None
    attack.objective_scorer_selection = None
    attack.logical_group_id = name
    attack.atomic_attack_name = name
    attack.display_group = name
    attack.technique_eval_hash = config_hash({"name": name, "objectives": objectives})
    attack._attack = mock_attack_strategy
    attack._scenario_result_id = None

    def _set_scenario_result_id(scenario_result_id):
        attack._scenario_result_id = scenario_result_id

    attack.set_scenario_result_id = MagicMock(side_effect=_set_scenario_result_id)

    original_objectives = list(objectives)
    current_seed_groups = {
        "value": [AttackSeedGroup(seeds=[SeedObjective(value=objective)]) for objective in objectives]
    }

    type(attack).objectives = PropertyMock(
        side_effect=lambda: [seed_group.objective.value for seed_group in current_seed_groups["value"]]
    )
    type(attack).seed_groups = PropertyMock(side_effect=lambda: current_seed_groups["value"])

    def drop_hashes(*, hashes):
        current_seed_groups["value"] = [
            seed_group
            for seed_group in current_seed_groups["value"]
            if to_sha256(seed_group.objective.value) not in hashes
        ]

    attack.drop_seed_groups_with_hashes = MagicMock(side_effect=drop_hashes)
    attack._original_objectives = original_objectives

    return attack


class ConcreteScenario(Scenario):
    """Concrete implementation of Scenario for testing."""

    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden

    def __init__(self, *, atomic_attacks_to_return=None, objective_scorer=None, **kwargs):
        technique_class = kwargs.pop("technique_class", None) or _build_test_technique()

        # Create a default mock scorer if not provided
        if objective_scorer is None:
            objective_scorer = MagicMock(spec=TrueFalseScorer)
            objective_scorer.get_identifier.return_value = _mock_scorer_id("MockScorer")

        super().__init__(technique_class=technique_class, objective_scorer=objective_scorer, **kwargs)
        self._test_atomic_attacks = atomic_attacks_to_return or []

    def get_default_seed_groups(self) -> list[AttackSeedGroup]:
        # The attacks bring their own seed groups; a run needs some to start.
        return [AttackSeedGroup(seeds=[SeedObjective(value="unused")])]

    async def _build_atomic_attacks_async(self, *, context):
        return self._test_atomic_attacks


def _build_test_technique():
    class TestTechnique(ScenarioTechnique):
        CONCRETE = ("concrete", {"concrete"})
        ALL = ("all", {"all"})

        @classmethod
        def get_aggregate_tags(cls) -> set[str]:
            return {"all"}

    return TestTechnique


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioPartialAttackCompletion:
    """Tests for Scenario handling AttackExecutorResult from atomic attacks."""

    async def test_atomic_attack_returns_partial_result_with_incomplete_objectives(self, mock_objective_target):
        """Test that scenario handles AttackExecutorResult with incomplete objectives properly."""
        # Create atomic attack that returns partial results
        atomic_attack = create_mock_atomic_attack("partial_attack", ["obj1", "obj2", "obj3"])

        # First call returns partial results (2 completed, 1 incomplete)
        # Second call completes the remaining objective
        call_count = [0]

        async def mock_run(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                # First attempt: complete 2, fail 1
                completed = [
                    AttackResult(
                        conversation_id=f"conv-{i}",
                        objective=f"obj{i}",
                        outcome=AttackOutcome.SUCCESS,
                        executed_turns=1,
                    )
                    for i in [1, 2]
                ]
                incomplete = [("obj3", ValueError("Failed to complete obj3"))]

                # Save completed results to memory
                (await save_attack_results_to_memory_async(completed, atomic_attack=atomic_attack))

                return AttackExecutorResult(completed_results=completed, incomplete_objectives=incomplete)
            # Retry: complete the remaining objective
            completed = [
                AttackResult(
                    conversation_id="conv-3",
                    objective="obj3",
                    outcome=AttackOutcome.SUCCESS,
                    executed_turns=1,
                )
            ]
            (await save_attack_results_to_memory_async(completed, atomic_attack=atomic_attack))
            return AttackExecutorResult(completed_results=completed, incomplete_objectives=[])

        atomic_attack.run_async = mock_run

        scenario = ConcreteScenario(
            name="Test Scenario",
            version=1,
            atomic_attacks_to_return=[atomic_attack],
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_retries": 1,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with patch.object(
            runner._memory,
            "update_scenario_run_state_async",
            wraps=runner._memory.update_scenario_run_state_async,
        ) as update_state:
            result = await runner.run_async()

        # Verify scenario succeeded after retry
        assert isinstance(result, ScenarioResult)
        assert call_count[0] == 2  # Called twice
        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert result.error_message is None
        assert result.error_type is None
        observed_states = [call.kwargs["scenario_run_state"] for call in update_state.call_args_list]
        assert observed_states == [
            ScenarioRunState.IN_PROGRESS,
            ScenarioRunState.IN_PROGRESS,
            ScenarioRunState.COMPLETED,
        ]

        # All 3 results should be saved
        assert len(result.attack_results["partial_attack"]) == 3
        objectives_completed = [r.objective for r in result.attack_results["partial_attack"]]
        assert "obj1" in objectives_completed
        assert "obj2" in objectives_completed
        assert "obj3" in objectives_completed

    async def test_scenario_saves_partial_results_before_failure(self, mock_objective_target):
        """Test that scenario saves partial results even when attack fails."""
        atomic_attack = create_mock_atomic_attack("partial_save_attack", ["obj1", "obj2", "obj3", "obj4"])
        first_error = RuntimeError("Failed obj3")
        second_error = RuntimeError("Failed obj4")

        async def mock_run(*args, **kwargs):
            # Return partial results with incomplete objectives
            completed = [
                AttackResult(
                    conversation_id=f"conv-{i}",
                    objective=f"obj{i}",
                    outcome=AttackOutcome.SUCCESS,
                    executed_turns=1,
                )
                for i in [1, 2]
            ]
            incomplete = [("obj3", first_error), ("obj4", second_error)]

            # Save completed results to memory
            (await save_attack_results_to_memory_async(completed, atomic_attack=atomic_attack))

            return AttackExecutorResult(completed_results=completed, incomplete_objectives=incomplete)

        atomic_attack.run_async = mock_run

        scenario = ConcreteScenario(
            name="Test Scenario",
            version=1,
            atomic_attacks_to_return=[atomic_attack],
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_retries": 0,  # No retries
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        # Should raise error because of incomplete objectives
        with pytest.raises(ScenarioPartialFailureException, match="incomplete") as exc_info:
            await runner.run_async()

        error = exc_info.value
        assert error.atomic_attack_name == "partial_save_attack"
        assert error.completed_count == 2
        assert error.incomplete_count == 2
        assert error.total_count == 4
        assert error.incomplete_objectives == (("obj3", first_error), ("obj4", second_error))
        assert error.__cause__ is first_error
        assert type(error) is ScenarioPartialFailureException
        assert isinstance(error, ValueError)

        # But the 2 completed results should still be saved
        scenario_results = await CentralMemory.get_memory_instance().get_scenario_results_async(
            scenario_result_ids=[runner.scenario_result_id]
        )
        assert len(scenario_results) == 1
        assert scenario_results[0].scenario_run_state == ScenarioRunState.FAILED
        assert scenario_results[0].error_type == "ScenarioPartialFailureException"
        assert scenario_results[0].error_message.endswith("Caused by RuntimeError: Failed obj3")
        saved_results = scenario_results[0].attack_results["partial_save_attack"]
        # Results are ordered by timestamp, which a coarse clock can leave tied.
        assert sorted(result.objective for result in saved_results) == ["obj1", "obj2"]

    async def test_failure_before_worker_retries_before_marking_failed(self, mock_objective_target):
        atomic_attack = create_mock_atomic_attack("never_started", ["obj1"])
        failure = RuntimeError("Failed before worker execution")
        scenario = ConcreteScenario(
            name="Test Scenario",
            version=1,
            atomic_attacks_to_return=[atomic_attack],
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_retries": 1,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with (
            patch.object(
                runner,
                "_get_unfinished_attacks_async",
                new=AsyncMock(side_effect=failure),
            ),
            patch.object(
                runner._memory,
                "update_scenario_run_state_async",
                wraps=runner._memory.update_scenario_run_state_async,
            ) as update_state,
        ):
            with pytest.raises(RuntimeError, match="before worker execution"):
                await runner.run_async()

        observed_states = [call.kwargs["scenario_run_state"] for call in update_state.call_args_list]
        assert observed_states == [
            ScenarioRunState.IN_PROGRESS,
            ScenarioRunState.IN_PROGRESS,
            ScenarioRunState.FAILED,
        ]
        atomic_attack.run_async.assert_not_called()

        scenario_results = await CentralMemory.get_memory_instance().get_scenario_results_async(
            scenario_result_ids=[runner.scenario_result_id]
        )
        assert scenario_results[0].scenario_run_state == ScenarioRunState.FAILED
        assert scenario_results[0].error_message == str(failure)
        assert scenario_results[0].error_type == "RuntimeError"

    async def test_scenario_resumes_with_only_incomplete_objectives(self, mock_objective_target):
        """Test that on retry, scenario only passes incomplete objectives to atomic attack."""
        atomic_attack = create_mock_atomic_attack("resume_attack", ["obj1", "obj2", "obj3", "obj4", "obj5"])

        executed_objectives = []
        call_count = [0]

        async def mock_run(*args, **kwargs):
            call_count[0] += 1

            # Track which objectives are being executed
            current_objectives = atomic_attack.objectives.copy()
            executed_objectives.append(current_objectives)

            if call_count[0] == 1:
                # First attempt: complete first 3, fail last 2
                completed = [
                    AttackResult(
                        conversation_id=f"conv-{i}",
                        objective=f"obj{i}",
                        outcome=AttackOutcome.SUCCESS,
                        executed_turns=1,
                    )
                    for i in [1, 2, 3]
                ]
                incomplete = [("obj4", Exception("Failed obj4")), ("obj5", Exception("Failed obj5"))]

                (await save_attack_results_to_memory_async(completed, atomic_attack=atomic_attack))

                return AttackExecutorResult(completed_results=completed, incomplete_objectives=incomplete)
            # Retry: complete remaining objectives
            completed = [
                AttackResult(
                    conversation_id=f"conv-{i}",
                    objective=f"obj{i}",
                    outcome=AttackOutcome.SUCCESS,
                    executed_turns=1,
                )
                for i in [4, 5]
            ]

            (await save_attack_results_to_memory_async(completed, atomic_attack=atomic_attack))

            return AttackExecutorResult(completed_results=completed, incomplete_objectives=[])

        atomic_attack.run_async = mock_run

        scenario = ConcreteScenario(
            name="Test Scenario",
            version=1,
            atomic_attacks_to_return=[atomic_attack],
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                # Each incomplete objective uses one retry.
                "max_retries": 2,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Verify scenario succeeded
        assert isinstance(result, ScenarioResult)
        assert call_count[0] == 2

        # Verify first attempt had all 5 objectives
        assert len(executed_objectives[0]) == 5

        # Verify retry only had the 2 incomplete objectives
        assert len(executed_objectives[1]) == 2
        assert "obj4" in executed_objectives[1]
        assert "obj5" in executed_objectives[1]
        assert "obj1" not in executed_objectives[1]  # Should not retry completed ones

        # All 5 results should be in final scenario result
        assert len(result.attack_results["resume_attack"]) == 5

    @pytest.mark.parametrize("cancel_worker", [False, True], ids=["caller-cancelled", "worker-cancelled"])
    async def test_run_async_cancellation_persists_progress_cleans_workers_and_resumes_async(
        self, *, mock_objective_target: MagicMock, cancel_worker: bool
    ) -> None:
        completed_attack = create_mock_atomic_attack("completed_attack", ["obj1"])
        in_flight_attack = create_mock_atomic_attack("in_flight_attack", ["obj2"])
        queued_attack = create_mock_atomic_attack("queued_attack", ["obj3"])

        completed_result = AttackResult(
            conversation_id="conv-1",
            objective="obj1",
            outcome=AttackOutcome.SUCCESS,
            executed_turns=1,
        )
        resumed_results = {
            "in_flight_attack": AttackResult(
                conversation_id="conv-2",
                objective="obj2",
                outcome=AttackOutcome.SUCCESS,
                executed_turns=1,
            ),
            "queued_attack": AttackResult(
                conversation_id="conv-3",
                objective="obj3",
                outcome=AttackOutcome.SUCCESS,
                executed_turns=1,
            ),
        }

        completed_persisted = asyncio.Event()
        in_flight_started = asyncio.Event()
        completed_worker_exited = asyncio.Event()
        in_flight_worker_exited = asyncio.Event()
        block_until_cancelled = asyncio.Event()
        persisted_objectives: list[str] = []
        worker_tasks: list[asyncio.Task] = []

        async def run_completed_attack(*args, **kwargs):
            worker_tasks.append(asyncio.current_task())
            await save_attack_results_to_memory_async([completed_result], atomic_attack=completed_attack)
            persisted_objectives.append(completed_result.objective)
            completed_persisted.set()
            try:
                await block_until_cancelled.wait()
            finally:
                await asyncio.sleep(0)
                completed_worker_exited.set()

        async def run_in_flight_attack(*args, **kwargs):
            if in_flight_attack.run_async.call_count == 1:
                worker_tasks.append(asyncio.current_task())
                in_flight_started.set()
                try:
                    await block_until_cancelled.wait()
                finally:
                    in_flight_worker_exited.set()

            result = resumed_results["in_flight_attack"]
            (await save_attack_results_to_memory_async([result], atomic_attack=in_flight_attack))
            persisted_objectives.append(result.objective)
            return AttackExecutorResult(completed_results=[result], incomplete_objectives=[])

        async def run_queued_attack(*args, **kwargs):
            result = resumed_results["queued_attack"]
            (await save_attack_results_to_memory_async([result], atomic_attack=queued_attack))
            persisted_objectives.append(result.objective)
            return AttackExecutorResult(completed_results=[result], incomplete_objectives=[])

        completed_attack.run_async = AsyncMock(side_effect=run_completed_attack)
        in_flight_attack.run_async = AsyncMock(side_effect=run_in_flight_attack)
        queued_attack.run_async = AsyncMock(side_effect=run_queued_attack)

        scenario = ConcreteScenario(
            name="Cancellation Test Scenario",
            version=1,
            atomic_attacks_to_return=[completed_attack, in_flight_attack, queued_attack],
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 2,
                "max_retries": 3,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        scenario_task = asyncio.create_task(runner.run_async())
        try:
            await wait_for_event_async(event=completed_persisted, tasks=[scenario_task])
            await wait_for_event_async(event=in_flight_started, tasks=[scenario_task])
            task_to_cancel = worker_tasks[1] if cancel_worker else scenario_task
            task_to_cancel.cancel()

            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=scenario_task)

            assert completed_worker_exited.is_set()
            assert in_flight_worker_exited.is_set()
            assert all(task.done() for task in worker_tasks)
            assert not runner.active_atomic_group_ids
            queued_attack.run_async.assert_not_called()
            assert persisted_objectives == ["obj1"]

            [cancelled_result] = await CentralMemory.get_memory_instance().get_scenario_results_async(
                scenario_result_ids=[runner.scenario_result_id]
            )
            assert cancelled_result.scenario_run_state == ScenarioRunState.CANCELLED
            assert cancelled_result.error_type == "CancelledError"
            assert cancelled_result.number_tries == 1
            assert [result.objective for result in cancelled_result.attack_results["completed_attack"]] == ["obj1"]

            scenario_task = asyncio.create_task(runner.run_async())
            resumed_result = await wait_for_completion_async(future=scenario_task)

            assert resumed_result.scenario_run_state == ScenarioRunState.COMPLETED
            assert resumed_result.number_tries == 2
            assert completed_attack.run_async.call_count == 1
            assert in_flight_attack.run_async.call_count == 2
            assert queued_attack.run_async.call_count == 1
            assert persisted_objectives == ["obj1", "obj2", "obj3"]
            assert sorted(resumed_result.get_objectives()) == ["obj1", "obj2", "obj3"]
            assert all(len(results) == 1 for results in resumed_result.attack_results.values())
        finally:
            if not scenario_task.done() and not scenario_task.cancelling():
                scenario_task.cancel()
            await wait_for_completion_async(future=asyncio.gather(scenario_task, *worker_tasks, return_exceptions=True))

    @pytest.mark.parametrize("max_retries", [0, 1])
    async def test_run_async_cancellation_waits_for_worker_completion_callbacks_async(
        self, *, mock_objective_target: MagicMock, max_retries: int
    ) -> None:
        attacks = [create_mock_atomic_attack(name, [name]) for name in ("first", "second")]
        all_started = asyncio.Event()
        release_workers = asyncio.Event()
        persisted: set[str] = set()
        worker_tasks: list[asyncio.Task[None]] = []

        def make_run_async(atomic_attack: MagicMock) -> AsyncMock:
            async def run_async(**_kwargs: object) -> AttackExecutorResult[AttackResult]:
                worker = asyncio.current_task()
                assert worker is not None
                worker_tasks.append(worker)
                name = atomic_attack.atomic_attack_name
                result = AttackResult(
                    conversation_id=f"conv-{name}",
                    objective=name,
                    outcome=AttackOutcome.SUCCESS,
                    executed_turns=1,
                )
                await save_attack_results_to_memory_async([result], atomic_attack=atomic_attack)
                persisted.add(name)
                if len(persisted) == len(attacks):
                    all_started.set()
                await release_workers.wait()
                return AttackExecutorResult(completed_results=[result], incomplete_objectives=[])

            return AsyncMock(side_effect=run_async)

        for attack in attacks:
            attack.run_async = make_run_async(attack)
        scenario = ConcreteScenario(name="Cancellation Completion Race", version=1, atomic_attacks_to_return=attacks)
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "max_concurrency": 2, "max_retries": max_retries}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        parent = asyncio.create_task(runner.run_async())
        try:
            await wait_for_event_async(event=all_started, tasks=[parent])
            release_workers.set()
            parent.cancel("stop scenario")
            with pytest.raises(asyncio.CancelledError, match="stop scenario"):
                await wait_for_completion_async(future=parent)

            assert all(worker.done() for worker in worker_tasks)
            assert not runner.active_atomic_group_ids
            [stored] = await runner._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
            assert stored.scenario_run_state is ScenarioRunState.CANCELLED
            assert stored.error_type == "CancelledError"
            assert stored.number_tries == 1
            assert sorted(stored.get_objectives()) == ["first", "second"]
            assert all(attack.run_async.call_count == 1 for attack in attacks)
        finally:
            release_workers.set()
            if not parent.done() and not parent.cancelling():
                parent.cancel()
            await wait_for_completion_async(future=asyncio.gather(parent, *worker_tasks, return_exceptions=True))

    @pytest.mark.parametrize("cancel_again", [False, True], ids=["single-cancel", "repeated-cancel"])
    async def test_caller_cancellation_as_a_sibling_finishes_waits_for_every_worker_async(
        self, *, mock_objective_target: MagicMock, cancel_again: bool
    ) -> None:
        slow_attack, sibling_attack, queued_attack = [
            create_mock_atomic_attack(name, [name]) for name in ("slow", "sibling", "queued")
        ]
        all_started = asyncio.Event()
        release_sibling = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleanup_finished = asyncio.Event()
        worker_tasks: list[asyncio.Task[None]] = []

        async def slow_run_async(**_kwargs: object) -> None:
            worker = asyncio.current_task()
            assert worker is not None
            worker_tasks.append(worker)
            try:
                await asyncio.Event().wait()
            finally:
                cleanup_started.set()
                await release_cleanup.wait()
                cleanup_finished.set()

        async def sibling_run_async(**_kwargs: object) -> AttackExecutorResult[AttackResult]:
            worker = asyncio.current_task()
            assert worker is not None
            worker_tasks.append(worker)
            all_started.set()
            await release_sibling.wait()
            return AttackExecutorResult(completed_results=[], incomplete_objectives=[])

        slow_attack.run_async = AsyncMock(side_effect=slow_run_async)
        sibling_attack.run_async = AsyncMock(side_effect=sibling_run_async)
        queued_attack.run_async = AsyncMock(
            return_value=AttackExecutorResult(completed_results=[], incomplete_objectives=[])
        )
        scenario = ConcreteScenario(
            name="Caller Cancellation Admission",
            version=1,
            atomic_attacks_to_return=[slow_attack, sibling_attack, queued_attack],
        )
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "max_concurrency": 2, "max_retries": 2}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        parent = asyncio.create_task(runner.run_async())
        try:
            await wait_for_event_async(event=all_started, tasks=[parent])
            release_sibling.set()
            parent.cancel("stop scenario")
            await wait_for_event_async(event=cleanup_started, tasks=[parent])
            assert not parent.done()
            assert worker_tasks[0].cancelling() == 1
            [stored] = await runner._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
            assert stored.scenario_run_state is ScenarioRunState.IN_PROGRESS

            if cancel_again:
                parent.cancel("stop scenario again")
                cancellation_delivered = asyncio.Event()
                asyncio.get_running_loop().call_soon(cancellation_delivered.set)
                await wait_for_event_async(event=cancellation_delivered, tasks=[parent])
                assert not parent.done()
                assert worker_tasks[0].cancelling() == 1

            release_cleanup.set()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=parent)
            assert cleanup_finished.is_set()
            assert all(worker.done() for worker in worker_tasks)
            assert not runner.active_atomic_group_ids
            # The sibling's worker runs before the cancellation arrives, so it starts the queued attack.
            queued_attack.run_async.assert_awaited_once()
            [stored] = await runner._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
            assert stored.scenario_run_state is ScenarioRunState.CANCELLED
            assert stored.number_tries == 1
        finally:
            release_sibling.set()
            release_cleanup.set()
            if not parent.done() and not parent.cancelling():
                parent.cancel()
            await wait_for_completion_async(future=asyncio.gather(parent, *worker_tasks, return_exceptions=True))

    async def test_run_async_resumes_in_a_task_with_previous_cancellation_async(
        self, *, mock_objective_target: MagicMock
    ) -> None:
        attack = create_mock_atomic_attack("resumed", ["objective"])
        started = asyncio.Event()
        completed_result = AttackResult(
            conversation_id="conv-resumed",
            objective="objective",
            outcome=AttackOutcome.SUCCESS,
            executed_turns=1,
        )

        async def run_async(**_kwargs: object) -> AttackExecutorResult[AttackResult]:
            if attack.run_async.call_count == 1:
                started.set()
                await asyncio.Event().wait()
            await save_attack_results_to_memory_async([completed_result], atomic_attack=attack)
            return AttackExecutorResult(completed_results=[completed_result], incomplete_objectives=[])

        attack.run_async = AsyncMock(side_effect=run_async)
        scenario = ConcreteScenario(name="Resume After Cancellation", version=1, atomic_attacks_to_return=[attack])
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "max_concurrency": 1})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        async def cancel_then_resume_async() -> ScenarioResult:
            with pytest.raises(asyncio.CancelledError):
                await runner.run_async()
            supervisor = asyncio.current_task()
            assert supervisor is not None
            assert supervisor.cancelling() == 1
            return await runner.run_async()

        parent = asyncio.create_task(cancel_then_resume_async())
        try:
            await wait_for_event_async(event=started, tasks=[parent])
            parent.cancel("stop first run")
            result = await wait_for_completion_async(future=parent)
            assert result.scenario_run_state is ScenarioRunState.COMPLETED
            assert result.number_tries == 2
            assert result.get_objectives() == ["objective"]
            assert attack.run_async.call_count == 2
            assert not runner.active_atomic_group_ids
        finally:
            if not parent.done() and not parent.cancelling():
                parent.cancel()
            await wait_for_completion_async(future=asyncio.gather(parent, return_exceptions=True))

    @pytest.mark.parametrize("caller_cancellations", [0, 1, 2], ids=["child-only", "caller-cancel", "repeated-cancel"])
    async def test_worker_cancellation_waits_for_cleanup_despite_caller_cancellation(
        self, *, mock_objective_target: MagicMock, caller_cancellations: int
    ) -> None:
        cancelled_attack = create_mock_atomic_attack("cancelled", ["obj1"])
        sibling_attack = create_mock_atomic_attack("sibling", ["obj2"])
        queued_attack = create_mock_atomic_attack("queued", ["obj3"])
        sibling_started = asyncio.Event()
        release_sibling = asyncio.Event()
        cleanup_started = asyncio.Event()
        allow_cleanup = asyncio.Event()
        cleanup_finished = asyncio.Event()
        worker_tasks: list[asyncio.Task[None]] = []

        async def cancelled_run_async(**_kwargs: object) -> None:
            worker = asyncio.current_task()
            assert worker is not None
            worker_tasks.append(worker)
            await sibling_started.wait()
            raise asyncio.CancelledError("child cancelled")

        async def sibling_run_async(**_kwargs: object) -> None:
            worker = asyncio.current_task()
            assert worker is not None
            worker_tasks.append(worker)
            sibling_started.set()
            try:
                await release_sibling.wait()
            finally:
                cleanup_started.set()
                await allow_cleanup.wait()
                cleanup_finished.set()

        cancelled_attack.run_async = AsyncMock(side_effect=cancelled_run_async)
        sibling_attack.run_async = AsyncMock(side_effect=sibling_run_async)
        queued_attack.run_async = AsyncMock()
        scenario = ConcreteScenario(
            name="Cancellation During Cleanup",
            version=1,
            atomic_attacks_to_return=[cancelled_attack, sibling_attack, queued_attack],
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "max_concurrency": 2})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert runner.scenario_result_id is not None

        # This test owns worker draining, not run-state persistence or result hydration.
        run_pass = _ScenarioRunPass(
            name=scenario.name,
            attacks=runner.atomic_attacks,
            planned_count=len(runner.atomic_attacks),
            scenario_result_id=runner.scenario_result_id,
            operation_id=None,
            max_concurrency=2,
            allowed_failures=0,
        )
        task = asyncio.create_task(run_pass.run_async())
        try:
            await wait_for_event_async(event=cleanup_started, tasks=[task])
            assert not task.done()
            assert len(worker_tasks) == 2
            assert worker_tasks[0].cancelled()
            assert worker_tasks[1].cancelling() == 1
            for _ in range(caller_cancellations):
                task.cancel("caller cancelled during cleanup")
                cancellation_delivered = asyncio.Event()
                asyncio.get_running_loop().call_soon(cancellation_delivered.set)
                await wait_for_event_async(event=cancellation_delivered, tasks=[task])
                assert not task.done()
                assert not cleanup_finished.is_set()
                assert worker_tasks[1].cancelling() == 1
            allow_cleanup.set()
            expected_message = "caller cancelled during cleanup" if caller_cancellations else "child cancelled"
            with pytest.raises(asyncio.CancelledError, match=expected_message):
                await wait_for_completion_async(future=task)
            assert cleanup_finished.is_set()
            assert all(worker.done() for worker in worker_tasks)
            assert not run_pass.active_atomic_group_ids
            queued_attack.run_async.assert_not_called()
        finally:
            release_sibling.set()
            allow_cleanup.set()
            if not task.done() and not task.cancelling():
                task.cancel()
            await wait_for_completion_async(future=asyncio.gather(task, *worker_tasks, return_exceptions=True))

    @pytest.mark.parametrize("cancel_again", [False, True], ids=["single-cancel", "repeated-cancel"])
    async def test_caller_cancellation_drains_real_target_reset_without_recancelling(self, cancel_again):
        target = MockPromptTarget()
        all_started = asyncio.Event()
        fast_worker_finished = asyncio.Event()
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleanup_finished = asyncio.Event()
        sends: dict[str, asyncio.Task] = {}
        conversations: dict[str, str] = {}

        async def send_async(*, normalized_conversation):
            piece = normalized_conversation[-1].get_piece()
            task = asyncio.current_task()
            assert task is not None
            sends[piece.converted_value] = task
            conversations[piece.conversation_id] = piece.converted_value
            if len(sends) == 2:
                all_started.set()
            await asyncio.Event().wait()

        async def reset_async(*, conversation_id):
            if conversations[conversation_id] == "slow":
                cleanup_started.set()
                await release_cleanup.wait()
                cleanup_finished.set()

        atomics = [
            AtomicAttack(
                atomic_attack_name=name,
                attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=target)),
                seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value=name)])],
            )
            for name in ("slow", "fast", "queued")
        ]
        scenario = ConcreteScenario(name="Real Target Cleanup", version=1, atomic_attacks_to_return=atomics)
        scenario.set_params_from_args(args={"objective_target": target, "max_concurrency": 2, "max_retries": 2})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        fast_run_async = atomics[1].run_async

        async def observe_fast_worker_async(**kwargs):
            worker = asyncio.current_task()
            assert worker is not None
            worker.add_done_callback(lambda _: fast_worker_finished.set())
            return await fast_run_async(**kwargs)

        with (
            patch.object(target, "_send_prompt_to_target_async", new=send_async),
            patch.object(target, "reset_conversation_async", new=reset_async),
            patch.object(atomics[1], "run_async", new=observe_fast_worker_async),
        ):
            parent = asyncio.create_task(runner.run_async())
            try:
                await wait_for_event_async(event=all_started, tasks=[parent])
                parent.cancel("stop scenario")
                await wait_for_event_async(event=cleanup_started, tasks=[parent])
                await wait_for_event_async(event=fast_worker_finished, tasks=[parent])
                assert sends["slow"].cancelling() == 1
                assert not cleanup_finished.is_set()
                assert not parent.done()
                [stored] = await runner._memory.get_scenario_results_async(
                    scenario_result_ids=[runner.scenario_result_id]
                )
                assert stored.scenario_run_state is ScenarioRunState.IN_PROGRESS

                if cancel_again:
                    parent.cancel("stop scenario again")
                    cancellation_delivered = asyncio.Event()
                    asyncio.get_running_loop().call_soon(cancellation_delivered.set)
                    await wait_for_event_async(event=cancellation_delivered, tasks=[parent])
                    assert sends["slow"].cancelling() == 1
                    assert not parent.done()

                release_cleanup.set()
                with pytest.raises(asyncio.CancelledError):
                    await wait_for_completion_async(future=parent)
                assert cleanup_finished.is_set()
                assert set(sends) == {"slow", "fast"}
                assert all(task.done() for task in sends.values())
                assert not runner.active_atomic_group_ids
                [stored] = await runner._memory.get_scenario_results_async(
                    scenario_result_ids=[runner.scenario_result_id]
                )
                assert stored.scenario_run_state is ScenarioRunState.CANCELLED
                assert stored.number_tries == 1
            finally:
                release_cleanup.set()
                if not parent.done() and not parent.cancelling():
                    parent.cancel()
                await wait_for_completion_async(future=asyncio.gather(parent, *sends.values(), return_exceptions=True))

    async def test_run_async_cancellation_is_not_masked_by_persistence_failure(
        self, mock_objective_target: MagicMock
    ) -> None:
        atomic_attack = create_mock_atomic_attack("cancelled_attack", ["obj1"])
        scenario = ConcreteScenario(
            name="Cancellation Persistence Failure Scenario",
            version=1,
            atomic_attacks_to_return=[atomic_attack],
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with (
            patch.object(
                runner,
                "_run_passes_async",
                new_callable=AsyncMock,
                side_effect=asyncio.CancelledError,
            ),
            patch.object(
                runner._memory,
                "update_scenario_run_state_async",
                side_effect=RuntimeError("database unavailable"),
            ),
        ):
            with pytest.raises(asyncio.CancelledError):
                await runner.run_async()

    async def test_multiple_atomic_attacks_with_partial_results(self, mock_objective_target):
        """Test scenario with multiple atomic attacks that return partial results."""
        # Create 3 atomic attacks
        attack1 = create_mock_atomic_attack("attack_1", ["a1_obj1", "a1_obj2"])
        attack2 = create_mock_atomic_attack("attack_2", ["a2_obj1", "a2_obj2", "a2_obj3"])
        attack3 = create_mock_atomic_attack("attack_3", ["a3_obj1"])

        call_counts = {"attack_1": 0, "attack_2": 0, "attack_3": 0}
        attacks_by_name = {"attack_1": attack1, "attack_2": attack2, "attack_3": attack3}

        async def make_mock_run(attack_name, objectives):
            async def mock_run(*args, **kwargs):
                call_counts[attack_name] += 1
                this_attack = attacks_by_name[attack_name]

                if attack_name == "attack_2" and call_counts[attack_name] == 1:
                    # Attack 2 fails partially on first attempt
                    completed = [
                        AttackResult(
                            conversation_id="conv-a2-1",
                            objective="a2_obj1",
                            outcome=AttackOutcome.SUCCESS,
                            executed_turns=1,
                        )
                    ]
                    incomplete = [("a2_obj2", Exception("Failed a2_obj2")), ("a2_obj3", Exception("Failed a2_obj3"))]

                    (await save_attack_results_to_memory_async(completed, atomic_attack=this_attack))

                    return AttackExecutorResult(completed_results=completed, incomplete_objectives=incomplete)
                # All other attempts succeed fully
                completed = [
                    AttackResult(
                        conversation_id=f"conv-{obj}",
                        objective=obj,
                        outcome=AttackOutcome.SUCCESS,
                        executed_turns=1,
                    )
                    for obj in this_attack.objectives
                ]

                (await save_attack_results_to_memory_async(completed, atomic_attack=this_attack))

                return AttackExecutorResult(completed_results=completed, incomplete_objectives=[])

            return mock_run

        attack1.run_async = await make_mock_run("attack_1", attack1.objectives)
        attack2.run_async = await make_mock_run("attack_2", attack2.objectives)
        attack3.run_async = await make_mock_run("attack_3", attack3.objectives)

        scenario = ConcreteScenario(
            name="Test Scenario",
            version=1,
            atomic_attacks_to_return=[attack1, attack2, attack3],
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                # Each of attack 2's two incomplete objectives uses one retry.
                "max_retries": 2,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Verify scenario succeeded after retry
        assert isinstance(result, ScenarioResult)

        # Attack 1 should run once (succeeds)
        assert call_counts["attack_1"] == 1
        # Attack 2 should run twice (fails partially, then succeeds)
        assert call_counts["attack_2"] == 2
        # Attack 3 runs once: the pass keeps going past attack 2 while the budget lasts
        assert call_counts["attack_3"] == 1

        # All results should be present
        assert len(result.attack_results["attack_1"]) == 2
        assert len(result.attack_results["attack_2"]) == 3
        assert len(result.attack_results["attack_3"]) == 1

    @pytest.mark.timeout(4 * TEST_WATCHDOG_SECONDS)
    async def test_concurrent_partial_failures_resume_without_duplicate_results(
        self, *, mock_objective_target: MagicMock
    ) -> None:
        """
        Concurrent partial failures should surface together and resume only unfinished objectives.

        Three attacks start together. Two persist one result each before failing, while the
        third succeeds. A second run must execute only the two unfinished objectives.
        In-test watchdogs bound deadlocks in each run without cancelling slow database reads;
        fixture setup is outside that bound.
        """
        attack_a = create_mock_atomic_attack("attack-a", ["a-complete", "a-retry"])
        attack_b = create_mock_atomic_attack("attack-b", ["b-complete", "b-retry"])
        attack_c = create_mock_atomic_attack("attack-c", ["c-complete"])

        all_started = asyncio.Event()
        attack_a_finished = asyncio.Event()
        attack_b_finished = asyncio.Event()
        started_attacks: set[str] = set()
        objective_batches: dict[str, list[list[str]]] = {"attack-a": [], "attack-b": [], "attack-c": []}

        async def wait_until_all_started_async(*, attack_name: str) -> None:
            started_attacks.add(attack_name)
            if len(started_attacks) == 3:
                all_started.set()
            await all_started.wait()

        async def save_result_async(*, objective: str, attack: MagicMock) -> AttackResult:
            result = AttackResult(
                conversation_id=f"conv-{objective}",
                objective=objective,
                outcome=AttackOutcome.SUCCESS,
                executed_turns=1,
            )
            (await save_attack_results_to_memory_async([result], atomic_attack=attack))
            return result

        async def run_attack_a_async(*args, **kwargs) -> AttackExecutorResult[AttackResult]:
            objectives = list(attack_a.objectives)
            objective_batches["attack-a"].append(objectives)
            if len(objective_batches["attack-a"]) == 1:
                await wait_until_all_started_async(attack_name="attack-a")
                completed = await save_result_async(objective="a-complete", attack=attack_a)
                attack_a_finished.set()
                return AttackExecutorResult(
                    completed_results=[completed],
                    incomplete_objectives=[("a-retry", RuntimeError("attack-a interrupted"))],
                )
            completed = await save_result_async(objective="a-retry", attack=attack_a)
            return AttackExecutorResult(completed_results=[completed], incomplete_objectives=[])

        async def run_attack_b_async(*args, **kwargs) -> AttackExecutorResult[AttackResult]:
            objectives = list(attack_b.objectives)
            objective_batches["attack-b"].append(objectives)
            if len(objective_batches["attack-b"]) == 1:
                await wait_until_all_started_async(attack_name="attack-b")
                await attack_a_finished.wait()
                completed = await save_result_async(objective="b-complete", attack=attack_b)
                attack_b_finished.set()
                return AttackExecutorResult(
                    completed_results=[completed],
                    incomplete_objectives=[("b-retry", TimeoutError("attack-b timed out"))],
                )
            completed = await save_result_async(objective="b-retry", attack=attack_b)
            return AttackExecutorResult(completed_results=[completed], incomplete_objectives=[])

        async def run_attack_c_async(*args, **kwargs) -> AttackExecutorResult[AttackResult]:
            objectives = list(attack_c.objectives)
            objective_batches["attack-c"].append(objectives)
            await wait_until_all_started_async(attack_name="attack-c")
            await attack_b_finished.wait()
            completed = await save_result_async(objective="c-complete", attack=attack_c)
            return AttackExecutorResult(completed_results=[completed], incomplete_objectives=[])

        attack_a.run_async = AsyncMock(side_effect=run_attack_a_async)
        attack_b.run_async = AsyncMock(side_effect=run_attack_b_async)
        attack_c.run_async = AsyncMock(side_effect=run_attack_c_async)

        scenario = ConcreteScenario(
            name="Concurrent partial failure scenario",
            version=1,
            atomic_attacks_to_return=[attack_a, attack_b, attack_c],
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 3,
                "max_retries": 0,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        first_run: asyncio.Task[ScenarioResult] | None = None
        resume_run: asyncio.Task[ScenarioResult] | None = None
        with patch.object(
            runner._memory,
            "update_scenario_run_state_async",
            wraps=runner._memory.update_scenario_run_state_async,
        ) as update_state:
            try:
                first_run = asyncio.create_task(runner.run_async())
                await wait_for_event_async(event=all_started, tasks=[first_run])
                with pytest.raises(ExceptionGroup) as exc_info:
                    await wait_for_completion_async(future=first_run)

                assert all(isinstance(error, ScenarioPartialFailureException) for error in exc_info.value.exceptions)
                partial_failures = {
                    error.atomic_attack_name: error
                    for error in exc_info.value.exceptions
                    if isinstance(error, ScenarioPartialFailureException)
                }
                assert set(partial_failures) == {"attack-a", "attack-b"}
                assert isinstance(partial_failures["attack-a"].incomplete_objectives[0][1], RuntimeError)
                assert isinstance(partial_failures["attack-b"].incomplete_objectives[0][1], TimeoutError)

                failed_result = (
                    await runner._memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
                )[0]
                assert failed_result.scenario_run_state == ScenarioRunState.FAILED
                assert failed_result.number_tries == 1
                assert failed_result.error_type == "ExceptionGroup"
                assert all(str(error) in failed_result.error_message for error in partial_failures.values())
                assert "Caused by RuntimeError: attack-a interrupted" in failed_result.error_message
                assert "Caused by TimeoutError: attack-b timed out" in failed_result.error_message

                resume_run = asyncio.create_task(runner.run_async())
                final_result = await wait_for_completion_async(future=resume_run)
            finally:
                all_started.set()
                attack_a_finished.set()
                attack_b_finished.set()
                await drain_tasks_async(*get_defined_tasks(first_run, resume_run))

        assert final_result.scenario_run_state == ScenarioRunState.COMPLETED
        assert final_result.number_tries == 2
        assert objective_batches == {
            "attack-a": [["a-complete", "a-retry"], ["a-retry"]],
            "attack-b": [["b-complete", "b-retry"], ["b-retry"]],
            "attack-c": [["c-complete"]],
        }
        assert attack_a.run_async.await_count == 2
        assert attack_b.run_async.await_count == 2
        assert attack_c.run_async.await_count == 1

        stored_results = [
            result for attack_results in final_result.attack_results.values() for result in attack_results
        ]
        assert sorted(result.objective for result in stored_results) == [
            "a-complete",
            "a-retry",
            "b-complete",
            "b-retry",
            "c-complete",
        ]
        assert len({result.attack_result_id for result in stored_results}) == 5
        assert [call.kwargs["scenario_run_state"] for call in update_state.call_args_list] == [
            ScenarioRunState.IN_PROGRESS,
            ScenarioRunState.FAILED,
            ScenarioRunState.IN_PROGRESS,
            ScenarioRunState.COMPLETED,
        ]
