# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for Scenario retry functionality."""

import asyncio
import uuid
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock, PropertyMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import (
    AttackContext,
    AttackExecutorResult,
    AttackParameters,
    AttackStrategy,
    SequentialAttack,
    SequentialChildAttack,
    SingleTurnAttackContext,
)
from pyrit.executor.attack.core.attack_preparation import (
    AttackPreparationFailure,
    AttackPreparationFailureKind,
)
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackResultSelection,
    AttackSeedGroup,
    ComponentIdentifier,
    Message,
    ScenarioRunPlanGroupKind,
    ScenarioRunState,
    SeedObjective,
    config_hash,
)
from pyrit.prompt_target import PromptTarget
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    BaselineAttackPolicy,
    Scenario,
    ScenarioResult,
    ScenarioRunner,
    ScenarioTechnique,
)
from pyrit.scenario.attack_techniques.atomic_attack import compute_atomic_group_id
from pyrit.scenario.run._scenario_run_progress import _read_progress_async, drop_finished_objectives_async
from pyrit.score import TrueFalseScorer

# Test constants
TEST_ATTACK_TYPE = "TestAttack"
TEST_MODULE = "test"
CONV_ID_PREFIX = "conv-"
OBJECTIVE_PREFIX = "objective"
ATTACK_NAME_PREFIX = "attack_"


def _mock_scorer_id(name: str = "MockScorer") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module=TEST_MODULE,
    )


@pytest.fixture
def mock_objective_scorer():
    """Create a mock objective scorer for testing."""
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.get_identifier.return_value = _mock_scorer_id("MockScorer")
    return scorer


# Helper functions
async def save_attack_results_to_memory_async(attack_results, *, atomic_attack=None):
    """Helper function to save attack results to memory.

    When ``atomic_attack`` is provided, stamps ``attribution_parent_id`` and
    ``attribution_data`` onto each result (mirrors the real attack persistence
    path so foreign-key-based hydration sees the rows).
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


def create_attack_result(
    index: int,
    objective: str | None = None,
    conversation_id: str | None = None,
    outcome: AttackOutcome = AttackOutcome.SUCCESS,
    executed_turns: int = 1,
) -> AttackResult:
    """Factory function to create AttackResult objects with consistent defaults.

    Args:
        index: Numeric identifier for the attack result
        objective: Objective text (defaults to "objectiveN")
        conversation_id: Conversation ID (defaults to "conv-N")
        outcome: Attack outcome (defaults to SUCCESS)
        executed_turns: Number of executed turns (defaults to 1)

    Returns:
        AttackResult instance
    """
    return AttackResult(
        conversation_id=conversation_id or f"{CONV_ID_PREFIX}{index}",
        objective=objective or f"{OBJECTIVE_PREFIX}{index}",
        outcome=outcome,
        executed_turns=executed_turns,
    )


def create_attack_results_list(count: int, start_index: int = 1) -> list[AttackResult]:
    """Create a list of AttackResult objects.

    Args:
        count: Number of results to create
        start_index: Starting index for numbering (defaults to 1)

    Returns:
        List of AttackResult instances
    """
    return [create_attack_result(i) for i in range(start_index, start_index + count)]


def create_mock_run_async(attack_results, *, atomic_attack=None):
    """Create a mock run_async that stamps + saves results to memory before returning.

    Args:
        attack_results: List of AttackResult objects to return
        atomic_attack: Optional AtomicAttack mock. When provided, results are
            stamped with attribution_parent_id and attribution_data so
            foreign-key-based hydration finds them.

    Returns:
        AsyncMock configured to return the results
    """

    async def mock_run_async(*args, **kwargs):
        (await save_attack_results_to_memory_async(attack_results, atomic_attack=atomic_attack))
        return AttackExecutorResult(completed_results=attack_results, incomplete_objectives=[])

    return AsyncMock(side_effect=mock_run_async)


def create_mock_atomic_attack(name: str, objectives: list[str], run_async_mock: AsyncMock | None = None) -> MagicMock:
    """Factory function to create mock AtomicAttack instances.

    Args:
        name: Name for the atomic attack
        objectives: List of objectives for the attack
        run_async_mock: Optional pre-configured run_async mock (if None, must be set separately)

    Returns:
        MagicMock configured as an AtomicAttack
    """
    # Create a mock attack technique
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
    attack.atomic_attack_name = name
    attack.display_group = name
    attack.technique_eval_hash = config_hash({"name": name, "objectives": objectives})
    attack.logical_group_id = compute_atomic_group_id(
        atomic_attack_name=name, technique_eval_hash=attack.technique_eval_hash, objective_scorer_binding=None
    )
    attack._attack = mock_attack_strategy
    attack._scenario_result_id = None

    def _set_scenario_result_id(scenario_result_id):
        attack._scenario_result_id = scenario_result_id

    attack.set_scenario_result_id = MagicMock(side_effect=_set_scenario_result_id)

    # Track objectives + objective-hash mapping so the hash-based filter
    # behaves correctly in resume tests.
    from pyrit.common.utils import to_sha256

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

    if run_async_mock:
        attack.run_async = run_async_mock
    return attack


class _RetryLinkageAttack(AttackStrategy[SingleTurnAttackContext, AttackResult]):
    """Minimal real strategy that exercises production result persistence."""

    def __init__(self, *, objective_target: PromptTarget) -> None:
        super().__init__(objective_target=objective_target, context_type=SingleTurnAttackContext)
        self.executed_materializations: list[str] = []

    def _validate_context(self, *, context: SingleTurnAttackContext) -> None:
        pass

    async def _setup_async(self, *, context: SingleTurnAttackContext) -> None:
        pass

    async def _perform_async(self, *, context: SingleTurnAttackContext) -> AttackResult:
        assert context.params.prepended_conversation is not None
        self.executed_materializations.append(context.params.prepended_conversation[0].get_value())
        return AttackResult(
            conversation_id=f"outer-{context.params.objective}",
            objective=context.params.objective,
            outcome=AttackOutcome.SUCCESS,
            executed_turns=1,
        )

    async def _teardown_async(self, *, context: SingleTurnAttackContext) -> None:
        pass


class ConcreteScenario(Scenario):
    """Concrete implementation of Scenario for testing."""

    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden

    def __init__(self, *, atomic_attacks_to_return=None, objective_scorer=None, **kwargs):
        # Create a default mock scorer if not provided
        if objective_scorer is None:
            objective_scorer = MagicMock(spec=TrueFalseScorer)
            objective_scorer.get_identifier.return_value = _mock_scorer_id("MockScorer")

        super().__init__(objective_scorer=objective_scorer, **kwargs)
        self._atomic_attacks_to_return = atomic_attacks_to_return or []

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _build_test_technique()

    def get_default_seed_groups(self) -> list[AttackSeedGroup]:
        # The attacks bring their own seed groups; a run needs some to start.
        return [AttackSeedGroup(seeds=[SeedObjective(value="unused")])]

    async def _build_atomic_attacks_async(self, *, context):
        return self._atomic_attacks_to_return


def _build_test_technique() -> type[ScenarioTechnique]:
    class TestTechnique(ScenarioTechnique):
        CONCRETE = ("concrete", {"concrete"})
        ALL = ("all", {"all"})

        @classmethod
        def get_aggregate_tags(cls) -> set[str]:
            return {"all"}

    return TestTechnique


@pytest.fixture
def mock_atomic_attacks():
    """Create mock AtomicAttack instances for testing."""
    return [
        create_mock_atomic_attack("attack_run_1", ["objective1"]),
        create_mock_atomic_attack("attack_run_2", ["objective2"]),
    ]


@pytest.fixture
def mock_objective_target():
    """Create a mock objective target for testing."""
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = ComponentIdentifier(
        class_name="MockTarget",
        class_module=TEST_MODULE,
    )
    return target


@pytest.fixture
def sample_attack_results():
    """Create sample attack results for testing."""
    return create_attack_results_list(count=3, start_index=0)


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioRetry:
    """Tests for Scenario retry functionality."""

    async def test_no_retry_on_success(self, mock_atomic_attacks, sample_attack_results, mock_objective_target):
        """Test that scenario doesn't retry when execution succeeds."""
        # Configure successful execution
        for i, run in enumerate(mock_atomic_attacks):
            run.run_async = create_mock_run_async([sample_attack_results[i]], atomic_attack=run)

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_retries": 3,  # Set retries but shouldn't use them on success
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Verify each atomic attack was called exactly once (no retries needed)
        for run in mock_atomic_attacks:
            run.run_async.assert_called_once()

        # Verify result is successful
        assert isinstance(result, ScenarioResult)
        assert len(result.attack_results) == 2

    async def test_retry_on_failure(self, mock_atomic_attacks, sample_attack_results, mock_objective_target):
        """Test that scenario retries on failure up to max_retries."""
        # Configure first run to fail, second to succeed
        call_count = [0]

        async def mock_run_with_retry(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise Exception("Test failure")
            # Retry succeeds
            results = [sample_attack_results[0]]
            (await save_attack_results_to_memory_async(results, atomic_attack=mock_atomic_attacks[0]))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        mock_atomic_attacks[0].run_async = mock_run_with_retry
        mock_atomic_attacks[1].run_async = create_mock_run_async(
            [sample_attack_results[1]], atomic_attack=mock_atomic_attacks[1]
        )

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 1,
                "max_retries": 2,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Verify scenario succeeded on retry
        assert isinstance(result, ScenarioResult)
        assert call_count[0] == 2  # Initial attempt + 1 retry

    async def test_retries_a_returned_error_without_repeating_completed_attacks_async(
        self,
        *,
        mock_atomic_attacks: list[AtomicAttack],
        sample_attack_results: list[AttackResult],
        mock_objective_target: MagicMock,
    ) -> None:
        """Returned errors use one retry while completed attacks are not repeated."""
        pending = create_attack_result(1, outcome=AttackOutcome.ERROR, conversation_id="conv-pending")
        call_count = [0]
        call_order: list[str] = []

        async def run_pending_then_success_async(*args: object, **kwargs: object) -> AttackExecutorResult[AttackResult]:
            call_count[0] += 1
            call_order.append("attack_run_1")
            results = [pending] if call_count[0] == 1 else [sample_attack_results[1]]
            await save_attack_results_to_memory_async(results, atomic_attack=mock_atomic_attacks[0])
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        async def run_second_async(*args: object, **kwargs: object) -> AttackExecutorResult[AttackResult]:
            call_order.append("attack_run_2")
            results = [sample_attack_results[2]]
            await save_attack_results_to_memory_async(results, atomic_attack=mock_atomic_attacks[1])
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        mock_atomic_attacks[0].run_async = run_pending_then_success_async
        mock_atomic_attacks[1].run_async = run_second_async
        scenario = ConcreteScenario(name="Test Scenario", atomic_attacks_to_return=mock_atomic_attacks)
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "max_concurrency": 1, "max_retries": 1}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        assert call_count[0] == 2
        assert call_order == ["attack_run_1", "attack_run_2", "attack_run_1"]
        assert result.number_tries == 2
        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        successes = {
            name: [r.objective for r in results if r.outcome == AttackOutcome.SUCCESS]
            for name, results in result.attack_results.items()
        }
        assert successes == {"attack_run_1": ["objective1"], "attack_run_2": ["objective2"]}

    @pytest.mark.parametrize("max_retries", [0, 2])
    async def test_persistent_returned_error_exhausts_budget_async(
        self, *, mock_objective_target: MagicMock, max_retries: int
    ) -> None:
        """Persistent returned errors fail the run without repeating completed objectives."""
        first = create_mock_atomic_attack("attack_run_1", ["objective1", "objective3"])
        second = create_mock_atomic_attack("attack_run_2", ["objective2"])
        sent_objectives: list[list[str]] = []

        async def return_error_async(*args: object, **kwargs: object) -> AttackExecutorResult[AttackResult]:
            sent_objectives.append(list(first.objectives))
            results = [
                create_attack_result(
                    index,
                    outcome=AttackOutcome.ERROR if index == 1 else AttackOutcome.SUCCESS,
                    conversation_id=f"attempt-{len(sent_objectives)}-objective{index}",
                )
                for index in (1, 3)
                if f"objective{index}" in first.objectives
            ]
            results[0].outcome_reason = "target unavailable"
            await save_attack_results_to_memory_async(results, atomic_attack=first)
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        first.run_async = AsyncMock(side_effect=return_error_async)
        second.run_async = create_mock_run_async([create_attack_result(2)], atomic_attack=second)
        scenario = ConcreteScenario(name="Persistent Error", atomic_attacks_to_return=[first, second])
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 1,
                "max_retries": max_retries,
                "error_policy": "fail_fast",
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(ScenarioPartialFailureException) as raised:
            await runner.run_async()

        assert sent_objectives == [["objective1", "objective3"], *([["objective1"]] * max_retries)]
        assert second.run_async.call_count == (1 if max_retries else 0)
        assert raised.value.completed_count == (0 if max_retries else 1)
        assert raised.value.incomplete_count == 1
        assert raised.value.incomplete_objectives[0][0] == "objective1"
        assert str(raised.value.incomplete_objectives[0][1]) == "target unavailable"
        [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
            scenario_result_ids=[runner.scenario_result_id]
        )
        assert stored.scenario_run_state == ScenarioRunState.FAILED
        assert stored.number_tries == max_retries + 1

    async def test_preparation_failure_does_not_consume_failure_budget_async(
        self, *, mock_atomic_attacks: list[MagicMock], mock_objective_target: MagicMock
    ) -> None:
        """Preparation-marked UNDETERMINED results retain main's no-budget policy."""
        pending = create_attack_result(1, outcome=AttackOutcome.UNDETERMINED)
        pending.metadata = AttackPreparationFailure(
            kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED,
            reason="blocked before any prompt was sent",
        ).to_metadata()
        for attack, result in zip(mock_atomic_attacks, (pending, create_attack_result(2)), strict=True):
            attack.run_async = create_mock_run_async([result], atomic_attack=attack)
        scenario = ConcreteScenario(name="Preparation Block", atomic_attacks_to_return=mock_atomic_attacks)
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "max_concurrency": 1, "max_retries": 0}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert result.number_tries == 1
        for attack in mock_atomic_attacks:
            attack.run_async.assert_called_once()
        assert result.attack_results["attack_run_1"][0].outcome == AttackOutcome.UNDETERMINED

    async def test_exhausts_retries_and_fails(self, mock_atomic_attacks, mock_objective_target):
        """Test that scenario fails after exhausting all retries."""
        # Configure all attempts to fail
        mock_atomic_attacks[0].run_async = AsyncMock(side_effect=Exception("Persistent failure"))
        mock_atomic_attacks[1].run_async = AsyncMock(side_effect=Exception("Should not be called"))

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_retries": 2,  # Allow 2 retries (3 total attempts)
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        # Verify that scenario raises exception after exhausting retries
        with pytest.raises(Exception, match="Persistent failure"):
            await runner.run_async()

        # Verify it attempted max_retries + 1 times (initial + retries)
        assert mock_atomic_attacks[0].run_async.call_count == 3

    async def test_no_retry_when_max_retries_zero(self, mock_atomic_attacks, mock_objective_target):
        """Test that scenario doesn't retry when max_retries is 0 (default)."""
        # Configure to fail
        mock_atomic_attacks[0].run_async = AsyncMock(side_effect=Exception("Test failure"))

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_retries": 0,  # No retries
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        # Verify that scenario raises exception immediately without retry
        with pytest.raises(Exception, match="Test failure"):
            await runner.run_async()

        # Verify it was only called once (no retries)
        mock_atomic_attacks[0].run_async.assert_called_once()

    async def test_number_tries_increments_on_retry(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target
    ):
        """Test that number_tries field increments with each retry attempt."""
        call_count = [0]

        async def mock_run_with_multiple_retries(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] <= 2:
                raise Exception("Test failure")
            # Third attempt succeeds
            results = [sample_attack_results[0]]
            (await save_attack_results_to_memory_async(results, atomic_attack=mock_atomic_attacks[0]))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        mock_atomic_attacks[0].run_async = mock_run_with_multiple_retries
        mock_atomic_attacks[1].run_async = create_mock_run_async(
            [sample_attack_results[1]], atomic_attack=mock_atomic_attacks[1]
        )

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 1,
                "max_retries": 3,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Verify scenario succeeded after retries
        assert isinstance(result, ScenarioResult)
        assert result.number_tries == 3  # Failed twice, succeeded on third

    async def test_retry_logs_error_with_exception(
        self, mock_atomic_attacks, sample_attack_results, mock_objective_target, caplog
    ):
        """Test that retry failures are logged with exception details."""
        call_count = [0]

        async def mock_run_with_logged_failure(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise ValueError("First failure")
            # Retry succeeds
            results = [sample_attack_results[0]]
            (await save_attack_results_to_memory_async(results, atomic_attack=mock_atomic_attacks[0]))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        mock_atomic_attacks[0].run_async = mock_run_with_logged_failure
        mock_atomic_attacks[1].run_async = create_mock_run_async(
            [sample_attack_results[1]], atomic_attack=mock_atomic_attacks[1]
        )

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=mock_atomic_attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 1,
                "max_retries": 1,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with caplog.at_level("ERROR"):
            result = await runner.run_async()

        # Verify error was logged
        assert "has unfinished work" in caplog.text.lower()
        assert "First failure" in caplog.text or "ValueError" in caplog.text
        assert "retrying" in caplog.text.lower()

        # Verify scenario eventually succeeded
        assert isinstance(result, ScenarioResult)


def _incomplete_then_complete_run_async(
    atomic_attack: MagicMock, *, objective: str, incomplete_calls: int, call_order: list[str]
) -> AsyncMock:
    """Return a run_async that leaves its objective incomplete for the first calls, then completes it."""
    calls = 0

    async def run_async(*args, **kwargs):
        nonlocal calls
        calls += 1
        call_order.append(atomic_attack.atomic_attack_name)
        if calls <= incomplete_calls:
            return AttackExecutorResult(
                completed_results=[], incomplete_objectives=[(objective, RuntimeError(f"{objective} failed"))]
            )
        results = [create_attack_result(calls, objective=objective)]
        await save_attack_results_to_memory_async(results, atomic_attack=atomic_attack)
        return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

    return AsyncMock(side_effect=run_async)


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioFailureBudget:
    """max_retries is the run's budget of unplanned failures: one per incomplete objective."""

    async def test_zero_budget_stops_new_atomic_attacks_at_the_first_failure(self, mock_objective_target):
        call_order: list[str] = []
        first = create_mock_atomic_attack("attack_1", ["objective1"])
        second = create_mock_atomic_attack("attack_2", ["objective2"])
        first.run_async = _incomplete_then_complete_run_async(
            first, objective="objective1", incomplete_calls=1, call_order=call_order
        )
        second.run_async = create_mock_run_async([create_attack_result(2)], atomic_attack=second)
        scenario = ConcreteScenario(name="Zero Budget", atomic_attacks_to_return=[first, second])
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 1,
                "max_retries": 0,
                "error_policy": "fail_fast",
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(ScenarioPartialFailureException):
            await runner.run_async()

        assert call_order == ["attack_1"]
        second.run_async.assert_not_called()
        [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
            scenario_result_ids=[runner.scenario_result_id]
        )
        assert stored.scenario_run_state == ScenarioRunState.FAILED

    async def test_budget_keeps_starting_atomic_attacks_and_reruns_only_unfinished_work(self, mock_objective_target):
        call_order: list[str] = []
        attacks = [create_mock_atomic_attack(f"attack_{i}", [f"objective{i}"]) for i in (1, 2, 3)]
        for attack, incomplete_calls in zip(attacks, (1, 0, 1), strict=True):
            attack.run_async = _incomplete_then_complete_run_async(
                attack,
                objective=attack.objectives[0],
                incomplete_calls=incomplete_calls,
                call_order=call_order,
            )
        scenario = ConcreteScenario(name="Keep Going", atomic_attacks_to_return=attacks)
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "max_concurrency": 1, "max_retries": 2}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # The first pass starts every atomic attack; the second reruns only the two incomplete objectives.
        assert call_order == ["attack_1", "attack_2", "attack_3", "attack_1", "attack_3"]
        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        assert result.number_tries == 2
        assert len(result.attack_results) == 3

    async def test_failures_beyond_the_budget_stop_new_work_and_fail(self, mock_objective_target):
        call_order: list[str] = []
        first = create_mock_atomic_attack("attack_1", ["objective1", "objective2"])

        async def two_incomplete_async(*args, **kwargs):
            call_order.append("attack_1")
            return AttackExecutorResult(
                completed_results=[],
                incomplete_objectives=[(o, RuntimeError(f"{o} failed")) for o in ("objective1", "objective2")],
            )

        first.run_async = AsyncMock(side_effect=two_incomplete_async)
        second = create_mock_atomic_attack("attack_2", ["objective3"])
        second.run_async = create_mock_run_async([create_attack_result(3)], atomic_attack=second)
        scenario = ConcreteScenario(name="Over Budget", atomic_attacks_to_return=[first, second])
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 1,
                "max_retries": 1,
                "error_policy": "fail_fast",
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(ScenarioPartialFailureException) as raised:
            await runner.run_async()

        # Two unplanned failures exceed max_retries=1: no new atomic attack starts and no pass is retried.
        assert call_order == ["attack_1"]
        second.run_async.assert_not_called()
        assert raised.value.incomplete_count == 2
        [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
            scenario_result_ids=[runner.scenario_result_id]
        )
        assert stored.scenario_run_state == ScenarioRunState.FAILED
        assert stored.number_tries == 1

    async def test_each_run_async_call_starts_with_a_fresh_budget(self, mock_objective_target):
        call_order: list[str] = []
        attack = create_mock_atomic_attack("attack_1", ["objective1"])
        # The first call's two passes and the second call's first pass leave the objective incomplete.
        attack.run_async = _incomplete_then_complete_run_async(
            attack, objective="objective1", incomplete_calls=3, call_order=call_order
        )
        scenario = ConcreteScenario(name="Fresh Budget", atomic_attacks_to_return=[attack])
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "max_retries": 1})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(ScenarioPartialFailureException):
            await runner.run_async()
        assert call_order == ["attack_1"] * 2

        # The second call gets the full budget again, so its one failure still leaves a retry.
        result = await runner.run_async()

        assert call_order == ["attack_1"] * 4
        assert result.scenario_run_state == ScenarioRunState.COMPLETED

    async def test_a_raising_atomic_attack_uses_a_retry_after_counted_incomplete_objectives(
        self, mock_objective_target
    ):
        call_order: list[str] = []
        first = create_mock_atomic_attack("attack_1", ["objective1"])
        first.run_async = _incomplete_then_complete_run_async(
            first, objective="objective1", incomplete_calls=1, call_order=call_order
        )
        second = create_mock_atomic_attack("attack_2", ["objective2"])
        second.run_async = AsyncMock(side_effect=RuntimeError("attack crashed"))
        third = create_mock_atomic_attack("attack_3", ["objective3"], run_async_mock=AsyncMock())
        scenario = ConcreteScenario(name="Mixed Failures", atomic_attacks_to_return=[first, second, third])
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "max_concurrency": 1, "max_retries": 1}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(ExceptionGroup) as raised:
            await runner.run_async()

        # One incomplete objective plus one raising atomic attack are two failures, over max_retries=1.
        assert raised.group_contains(ScenarioPartialFailureException)
        assert raised.group_contains(RuntimeError, match="attack crashed")
        assert call_order == ["attack_1"]
        second.run_async.assert_awaited_once()
        third.run_async.assert_not_called()
        [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
            scenario_result_ids=[runner.scenario_result_id]
        )
        assert stored.scenario_run_state == ScenarioRunState.FAILED


class _ChildAttempt(AttackStrategy[AttackContext[AttackParameters], AttackResult]):
    """Real child attack that raises once for chosen seed groups and otherwise fails its objective."""

    def __init__(self, *, objective_target: PromptTarget, raise_once_for: Sequence[str] = ()) -> None:
        super().__init__(objective_target=objective_target, context_type=AttackContext, params_type=AttackParameters)
        self._raise_once_for = set(raise_once_for)
        self.calls: list[str | None] = []

    def _validate_context(self, *, context: AttackContext[AttackParameters]) -> None:
        pass

    async def _setup_async(self, *, context: AttackContext[AttackParameters]) -> None:
        pass

    async def _teardown_async(self, *, context: AttackContext[AttackParameters]) -> None:
        pass

    async def _perform_async(self, *, context: AttackContext[AttackParameters]) -> AttackResult:
        seed_group_id = context._attribution.seed_group_id if context._attribution is not None else None
        self.calls.append(seed_group_id)
        if seed_group_id in self._raise_once_for:
            self._raise_once_for.discard(seed_group_id)
            raise RuntimeError("transient child failure")
        return AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective=context.objective,
            outcome=AttackOutcome.FAILURE,
            atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=self.get_identifier()),
        )


def _compound_atomic_attack(*, children: Sequence[_ChildAttempt], objectives: Sequence[str]) -> AtomicAttack:
    """Build one atomic attack whose objectives each run the children as a FIRST_SUCCESS sequence."""
    target = MockPromptTarget()
    child_seed_group = AttackSeedGroup(seeds=[SeedObjective(value=objectives[0])])
    sequence = SequentialAttack(
        objective_target=target,
        child_attacks=[SequentialChildAttack(strategy=child, seed_group=child_seed_group) for child in children],
    )
    return AtomicAttack(
        atomic_attack_name="compound",
        attack_technique=AttackTechnique(attack=sequence),
        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value=objective)]) for objective in objectives],
    )


def _completed_envelopes(result: ScenarioResult) -> list[AttackResult]:
    """Return the sequence results that completed their objective, leaving out attempts and errors."""
    return [
        row
        for row in result.attack_results["compound"]
        if row.attribution_data["result_role"] == "orchestration" and row.outcome is not AttackOutcome.ERROR
    ]


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioRetriesOnlyUnfinishedAttempts:
    """A retry reruns only incomplete objectives and, inside a compound attack, only its unfinished attempts."""

    @pytest.mark.parametrize("rerun", ["retry", "resume", "new_instance"])
    async def test_rerun_sends_only_the_errored_attempt(self, mock_objective_target, rerun: str):
        objective = "objective"
        seed_group_id = AttackSeedGroup(seeds=[SeedObjective(value=objective)]).logical_id
        a = _ChildAttempt(objective_target=MockPromptTarget(), raise_once_for=[seed_group_id])
        b = _ChildAttempt(objective_target=MockPromptTarget())
        c = _ChildAttempt(objective_target=MockPromptTarget())
        scenario = ConcreteScenario(
            name="Compound Retry",
            atomic_attacks_to_return=[_compound_atomic_attack(children=[a, b, c], objectives=[objective])],
        )
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "max_retries": 1 if rerun == "retry" else 0}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        if rerun == "retry":
            result = await runner.run_async()
        else:
            with pytest.raises(ScenarioPartialFailureException):
                await runner.run_async()
            if rerun == "resume":
                result = await runner.run_async()
            else:
                a = _ChildAttempt(objective_target=MockPromptTarget())
                fresh_b = _ChildAttempt(objective_target=MockPromptTarget())
                fresh_c = _ChildAttempt(objective_target=MockPromptTarget())
                resumed = ConcreteScenario(
                    name="Compound Retry",
                    atomic_attacks_to_return=[
                        _compound_atomic_attack(children=[a, fresh_b, fresh_c], objectives=[objective])
                    ],
                )
                resumed.set_params_from_args(args={"objective_target": mock_objective_target})
                resumed_runner = ScenarioRunner(resumed, scenario_result_id=runner.scenario_result_id)
                await resumed_runner.prepare_async()
                result = await resumed_runner.run_async()
                assert fresh_b.calls == fresh_c.calls == []

        # Attempt 1 runs again; attempts 2 and 3 ran once and their stored results are reused.
        assert a.calls[-1] == seed_group_id
        assert len(a.calls) == (1 if rerun == "new_instance" else 2)
        assert b.calls == c.calls == [seed_group_id]
        assert result.scenario_run_state == ScenarioRunState.COMPLETED
        [final] = _completed_envelopes(result)
        assert final.outcome is AttackOutcome.FAILURE
        rows = await CentralMemory.get_memory_instance().get_attack_results_async(
            scenario_result_id=runner.scenario_result_id, result_selection=AttackResultSelection.ALL_RESULTS
        )
        children = [row for row in rows if row.attribution_data["result_role"] == "target_facing"]
        assert sorted(row.outcome.value for row in children) == ["error", "failure", "failure", "failure"]
        assert len(final.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY]) == 3
        assert {row.attack_result_id for row in children} >= set(
            final.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY]
        )

    async def test_many_objectives_rerun_only_the_incomplete_one_and_its_unfinished_attempt(
        self, mock_objective_target
    ):
        objectives = ["objective1", "objective2", "objective3"]
        seed_group_ids = [AttackSeedGroup(seeds=[SeedObjective(value=o)]).logical_id for o in objectives]
        a = _ChildAttempt(objective_target=MockPromptTarget(), raise_once_for=[seed_group_ids[1]])
        b = _ChildAttempt(objective_target=MockPromptTarget())
        scenario = ConcreteScenario(
            name="Compound Objectives",
            atomic_attacks_to_return=[_compound_atomic_attack(children=[a, b], objectives=objectives)],
        )
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "max_concurrency": 1, "max_retries": 1}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Only objective2 was incomplete, and only its errored first attempt runs again.
        assert Counter(a.calls) == Counter([*seed_group_ids, seed_group_ids[1]])
        assert a.calls[-1] == seed_group_ids[1]
        assert Counter(b.calls) == Counter(seed_group_ids)
        assert result.number_tries == 2
        assert [r.outcome for r in _completed_envelopes(result)] == [AttackOutcome.FAILURE] * 3


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioResumption:
    """Tests for Scenario resumption after partial failure."""

    @pytest.mark.parametrize("persistent_failure", [False, True], ids=["transient-read", "persistent-read"])
    async def test_resume_read_failure_never_reexecutes_completed_objectives(
        self, mock_objective_target, persistent_failure
    ):
        completed = create_mock_atomic_attack("completed", ["objective1"])
        pending = create_mock_atomic_attack("pending", ["objective2"])
        completed.run_async = create_mock_run_async([create_attack_result(1)], atomic_attack=completed)
        pending.run_async = create_mock_run_async([create_attack_result(2)], atomic_attack=pending)
        scenario = ConcreteScenario(name="Resume Read Failure", atomic_attacks_to_return=[completed, pending])
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "max_retries": 1})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        completed.set_scenario_result_id(runner.scenario_result_id)
        (await save_attack_results_to_memory_async([create_attack_result(1)], atomic_attack=completed))

        memory = CentralMemory.get_memory_instance()
        original_get_results = memory.get_attack_results_async
        reads = 0

        async def read_results_async(**kwargs):
            nonlocal reads
            reads += 1
            if persistent_failure or reads == 1:
                raise RuntimeError("resume storage unavailable")
            return await original_get_results(**kwargs)

        with patch.object(memory, "get_attack_results_async", side_effect=read_results_async):
            if persistent_failure:
                with pytest.raises(RuntimeError, match="resume storage unavailable"):
                    await runner.run_async()
            else:
                await runner.run_async()

        completed.run_async.assert_not_called()
        assert pending.run_async.call_count == (0 if persistent_failure else 1)
        assert reads == 2
        [stored] = await memory.get_scenario_results_async(scenario_result_ids=[runner.scenario_result_id])
        assert stored.number_tries == 2
        assert stored.scenario_run_state == (
            ScenarioRunState.FAILED if persistent_failure else ScenarioRunState.COMPLETED
        )
        assert len(stored.attack_results["completed"]) == 1
        if persistent_failure:
            assert completed.objectives == ["objective1"]
            assert pending.objectives == ["objective2"]
            assert stored.error_message == "resume storage unavailable"

    async def test_resume_loads_one_result_snapshot_for_all_atomic_attacks(self, mock_objective_target):
        attacks = [create_mock_atomic_attack(f"attack_{i}", [f"objective{i}"]) for i in range(10)]
        scenario = ConcreteScenario(name="Resume Snapshot", atomic_attacks_to_return=attacks)
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        for i, attack in enumerate(attacks[:5]):
            attack.set_scenario_result_id(runner.scenario_result_id)
            (await save_attack_results_to_memory_async([create_attack_result(i)], atomic_attack=attack))

        memory = CentralMemory.get_memory_instance()
        with patch.object(memory, "get_attack_results_async", wraps=memory.get_attack_results_async) as read_results:
            remaining = await runner._drop_finished_objectives_async()

        assert remaining == attacks[5:]
        read_results.assert_called_once_with(
            scenario_result_id=runner.scenario_result_id, result_selection=AttackResultSelection.ALL_RESULTS
        )

    async def test_parameter_build_partial_result_persists_linkage_before_retry(
        self,
        mock_objective_target: MagicMock,
    ) -> None:
        """A successful build is executed, linked, and not materialized again on retry."""
        target = MagicMock(spec=PromptTarget)
        target.get_identifier.return_value = ComponentIdentifier(
            class_name="RetryLinkageTarget",
            class_module=TEST_MODULE,
        )
        attack = _RetryLinkageAttack(objective_target=target)
        atomic_attack = AtomicAttack(
            atomic_attack_name="retry_linkage",
            attack_technique=AttackTechnique(attack=attack),
            seed_groups=[
                AttackSeedGroup(seeds=[SeedObjective(value="A")]),
                AttackSeedGroup(seeds=[SeedObjective(value="B")]),
            ],
        )
        scenario = ConcreteScenario(
            name="Parameter Build Retry",
            atomic_attacks_to_return=[atomic_attack],
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 2,
                "max_retries": 1,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        a_built = asyncio.Event()
        build_counts = {"A": 0, "B": 0}
        generated_conversations: list[str] = []

        async def build_async(*, seed_group: AttackSeedGroup, **_: object) -> AttackParameters:
            objective = seed_group.objective.value
            build_counts[objective] += 1
            if objective == "A":
                a_built.set()
            elif build_counts[objective] == 1:
                await a_built.wait()
                raise RuntimeError("build B failed")

            conversation_id = f"conv-{objective}-{build_counts[objective]}"
            generated_conversations.append(conversation_id)
            return AttackParameters(
                objective=objective,
                prepended_conversation=[Message.from_prompt(role="user", prompt=conversation_id)],
            )

        with patch.object(AttackParameters, "from_seed_group_async", new=AsyncMock(side_effect=build_async)):
            result = await runner.run_async()

        assert build_counts == {"A": 1, "B": 2}
        assert generated_conversations == ["conv-A-1", "conv-B-2"]
        assert attack.executed_materializations == generated_conversations
        assert [item.objective for item in result.attack_results["retry_linkage"]] == ["A", "B"]

        persisted_results = await CentralMemory.get_memory_instance().get_attack_results_async(
            scenario_result_id=runner.scenario_result_id
        )
        assert [item.objective for item in persisted_results] == ["A", "B"]

    async def test_resumes_from_partial_completion_single_attack(self, mock_objective_target):
        """Test that scenario resumes from where it left off when an atomic attack partially completes."""
        objectives = ["obj1", "obj2", "obj3", "obj4"]
        atomic_attack = create_mock_atomic_attack("multi_objective_attack", objectives)

        # Track which objectives have been executed
        executed_objectives = []
        call_count = [0]

        async def mock_run_with_partial_completion(*args, **kwargs):
            call_count[0] += 1
            if call_count[0] == 1:
                # First attempt: complete 2 objectives, then fail
                executed_objectives.extend(["obj1", "obj2"])
                results = [create_attack_result(i, objective=f"obj{i}") for i in [1, 2]]
                (await save_attack_results_to_memory_async(results, atomic_attack=atomic_attack))
                raise Exception("Failed after 2 objectives")
            # Retry: should only execute remaining objectives (obj3, obj4)
            executed_objectives.extend(["obj3", "obj4"])
            results = [create_attack_result(i, objective=f"obj{i}") for i in [3, 4]]
            (await save_attack_results_to_memory_async(results, atomic_attack=atomic_attack))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        atomic_attack.run_async = mock_run_with_partial_completion

        scenario = ConcreteScenario(
            name="Test Scenario",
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

        result = await runner.run_async()

        # Verify scenario succeeded after retry
        assert isinstance(result, ScenarioResult)
        assert call_count[0] == 2  # Initial attempt + 1 retry
        # All objectives should be executed across both attempts
        assert "obj1" in executed_objectives or "obj3" in executed_objectives

    async def test_resumes_skipping_completed_atomic_attacks(self, mock_objective_target):
        """Test that scenario skips completed atomic attacks on retry."""
        # Create 3 atomic attacks
        attack1 = create_mock_atomic_attack("attack_1", ["objective1"])
        attack2 = create_mock_atomic_attack("attack_2", ["objective2"])
        attack3 = create_mock_atomic_attack("attack_3", ["objective3"])

        call_count = {"attack_1": 0, "attack_2": 0, "attack_3": 0}

        # Attack 1: Succeeds immediately
        async def mock_run_attack1(*args, **kwargs):
            call_count["attack_1"] += 1
            results = [create_attack_result(1, objective="objective1")]
            (await save_attack_results_to_memory_async(results, atomic_attack=attack1))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        # Attack 2: Succeeds on first attempt, should not be retried
        async def mock_run_attack2(*args, **kwargs):
            call_count["attack_2"] += 1
            if call_count["attack_2"] == 1:
                results = [create_attack_result(2, objective="objective2")]
                (await save_attack_results_to_memory_async(results, atomic_attack=attack2))
                return AttackExecutorResult(completed_results=results, incomplete_objectives=[])
            raise AssertionError("Attack 2 should not be retried after completion")

        # Attack 3: Fails on first attempt, succeeds on retry
        async def mock_run_attack3(*args, **kwargs):
            call_count["attack_3"] += 1
            if call_count["attack_3"] == 1:
                raise Exception("Attack 3 failed on first attempt")
            results = [create_attack_result(3, objective="objective3")]
            (await save_attack_results_to_memory_async(results, atomic_attack=attack3))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        attack1.run_async = mock_run_attack1
        attack2.run_async = mock_run_attack2
        attack3.run_async = mock_run_attack3

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=[attack1, attack2, attack3],
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_retries": 1,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Verify scenario succeeded
        assert isinstance(result, ScenarioResult)
        # Attack 1 and 2 should be called once each (completed on first attempt)
        assert call_count["attack_1"] == 1
        assert call_count["attack_2"] == 1
        # Attack 3 should be called twice (failed first, succeeded on retry)
        assert call_count["attack_3"] == 2
        # All three attacks should be in results
        assert len(result.attack_results) == 3
        assert "attack_1" in result.attack_results
        assert "attack_2" in result.attack_results
        assert "attack_3" in result.attack_results

    async def test_resumes_with_multiple_failures_across_attacks(self, mock_objective_target):
        """Test resumption when multiple atomic attacks fail at different stages."""
        # Create 4 atomic attacks
        attacks = [create_mock_atomic_attack(f"attack_{i}", [f"objective{i}"]) for i in range(1, 5)]

        call_count = {f"attack_{i}": 0 for i in range(1, 5)}

        # Attack 1: Succeeds immediately
        async def mock_run_attack1(*args, **kwargs):
            call_count["attack_1"] += 1
            results = [create_attack_result(1, objective="objective1")]
            (await save_attack_results_to_memory_async(results, atomic_attack=attacks[0]))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        # Attack 2: Fails on first attempt, succeeds on retry
        async def mock_run_attack2(*args, **kwargs):
            call_count["attack_2"] += 1
            if call_count["attack_2"] == 1:
                raise Exception("Attack 2 failed")
            results = [create_attack_result(2, objective="objective2")]
            (await save_attack_results_to_memory_async(results, atomic_attack=attacks[1]))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        # Attack 3: Only called on retry (after attack 2 succeeds)
        async def mock_run_attack3(*args, **kwargs):
            call_count["attack_3"] += 1
            results = [create_attack_result(3, objective="objective3")]
            (await save_attack_results_to_memory_async(results, atomic_attack=attacks[2]))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        # Attack 4: Only called on retry
        async def mock_run_attack4(*args, **kwargs):
            call_count["attack_4"] += 1
            results = [create_attack_result(4, objective="objective4")]
            (await save_attack_results_to_memory_async(results, atomic_attack=attacks[3]))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        attacks[0].run_async = mock_run_attack1
        attacks[1].run_async = mock_run_attack2
        attacks[2].run_async = mock_run_attack3
        attacks[3].run_async = mock_run_attack4

        scenario = ConcreteScenario(
            name="Test Scenario",
            atomic_attacks_to_return=attacks,
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_retries": 1,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        result = await runner.run_async()

        # Verify scenario succeeded
        assert isinstance(result, ScenarioResult)
        # Attack 1: Called once (succeeded before failure point)
        assert call_count["attack_1"] == 1
        # Attack 2: Called twice (failed first, succeeded on retry)
        assert call_count["attack_2"] == 2
        # Attack 3: Called once (only on retry, after attack 2 succeeded)
        assert call_count["attack_3"] == 1
        # Attack 4: Called once (only on retry)
        assert call_count["attack_4"] == 1
        # All four attacks should be in results
        assert len(result.attack_results) == 4


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioForeignKeyResumeRegression:
    """Regression tests for the foreign-key-based scenario linkage resume path.

    The bug being regression-tested: when a Scenario is interrupted mid-
    AtomicAttack (Ctrl-C, OOM, crash), AttackResults already persisted to the
    DB used to be invisible to the scenario because the scenario→attack-result
    link only lived in a JSON manifest written after the whole AtomicAttack
    returned. On resume, those objectives were re-executed (wasted compute).

    After the refactor, ``attribution_parent_id`` is stamped on each
    ``AttackResultEntry`` at write time, so resume reads them directly and
    skips the already-done work even when the manifest was never updated.
    """

    async def test_resume_skips_objectives_persisted_before_interruption(self, mock_objective_target):
        """Simulate Ctrl-C after some objectives in an atomic attack persisted
        results but before the manifest was bulk-written. On resume, only the
        missing objectives are re-executed."""
        atomic_attack = create_mock_atomic_attack("partial", ["o1", "o2", "o3", "o4"])

        async def first_run(*args, **kwargs):
            partials = [
                create_attack_result(0, conversation_id="c1", objective="o1"),
                create_attack_result(1, conversation_id="c2", objective="o2"),
            ]
            (await save_attack_results_to_memory_async(partials, atomic_attack=atomic_attack))
            raise Exception("simulated crash after partial persistence")

        atomic_attack.run_async = first_run

        scenario = ConcreteScenario(
            name="Interrupted Scenario",
            atomic_attacks_to_return=[atomic_attack],
        )
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "max_retries": 0})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        with pytest.raises(Exception, match="simulated crash"):
            await runner.run_async()

        scenario_result_id = runner.scenario_result_id
        assert scenario_result_id is not None

        # === Resume by scenario_result_id ===
        atomic_attack_resume = create_mock_atomic_attack("partial", ["o1", "o2", "o3", "o4"])
        executed: list[str] = []

        async def second_run(*args, **kwargs):
            executed.extend(atomic_attack_resume.objectives)
            results = [
                create_attack_result(i, conversation_id=f"c{i + 1}", objective=obj)
                for i, obj in enumerate(atomic_attack_resume.objectives, start=2)
            ]
            (await save_attack_results_to_memory_async(results, atomic_attack=atomic_attack_resume))
            return AttackExecutorResult(completed_results=results, incomplete_objectives=[])

        atomic_attack_resume.run_async = second_run

        scenario_resumed = ConcreteScenario(
            name="Interrupted Scenario",
            atomic_attacks_to_return=[atomic_attack_resume],
        )
        scenario_resumed.set_params_from_args(args={"objective_target": mock_objective_target, "max_retries": 0})
        resumed_runner = ScenarioRunner(scenario_resumed, scenario_result_id=scenario_result_id)
        await resumed_runner.prepare_async()
        await resumed_runner.run_async()

        # Resume executed only the missing objectives — the core fix.
        assert executed == ["o3", "o4"]

    async def test_duplicate_objective_text_in_atomic_attack_is_rejected(self, mock_objective_target):
        """Resume identity is the objective sha256 within an AtomicAttack, so
        the real ``AtomicAttack.__init__`` refuses to construct with duplicate
        objective text. We exercise the production constructor here to lock
        that contract in (the resume mocks bypass it intentionally)."""
        from pyrit.executor.attack import AttackStrategy
        from pyrit.models import AttackSeedGroup, SeedObjective
        from pyrit.scenario import AtomicAttack, AttackTechnique

        mock_attack = MagicMock(spec=AttackStrategy)
        mock_attack.IS_COMPOUND = False
        duplicate_groups = [
            AttackSeedGroup(seeds=[SeedObjective(value="dup-obj")]),
            AttackSeedGroup(seeds=[SeedObjective(value="dup-obj")]),
        ]
        with pytest.raises(ValueError, match="duplicate objective hash"):
            AtomicAttack(
                attack_technique=AttackTechnique(attack=mock_attack),
                seed_groups=duplicate_groups,
                atomic_attack_name="dup_attack",
            )

    async def test_duplicate_atomic_attack_name_does_not_warn(self, mock_objective_target, caplog):
        """Duplicate ``atomic_attack_name`` is supported: resume disambiguates
        rows by ``(parent_collection, parent_eval_hash)``, so two atomic
        attacks sharing a name with different techniques don't cross-pollinate
        their completed-hash sets. No warning is emitted."""
        dup1 = create_mock_atomic_attack("dup_name", ["objA"])
        dup2 = create_mock_atomic_attack("dup_name", ["objB"])

        async def noop_run(*args, **kwargs):
            return AttackExecutorResult(completed_results=[], incomplete_objectives=[])

        dup1.run_async = noop_run
        dup2.run_async = noop_run

        scenario = ConcreteScenario(
            name="Dup Name Scenario",
            atomic_attacks_to_return=[dup1, dup2],
        )

        with caplog.at_level("WARNING"):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await ScenarioRunner(scenario).prepare_async()

        assert not any("duplicate atomic_attack_name" in record.message for record in caplog.records), (
            "Duplicate atomic_attack_name should be supported without warning"
        )


@pytest.mark.usefixtures("patch_central_database")
class TestGetCompletedObjectiveHashesByAttack:
    """Direct tests for the completed-objective half of ``_read_progress_async``
    — the filter that excludes already-completed objectives on resume.

    Covers the row-filtering branches: outcome=ERROR rows, rows without
    attribution_data, and the technique-disambiguation branch where two
    atomic attacks share a name but differ in technique eval hash.
    """

    async def _read_completed_async(self, memory):
        completed, _ = await _read_progress_async(memory=memory, scenario_result_id="scn-1")
        return completed

    def _row(self, *, objective, outcome=AttackOutcome.SUCCESS, attribution_data=None, metadata=None):
        row = MagicMock()
        row.outcome = outcome
        row.attribution_data = attribution_data
        row.objective = objective
        row.metadata = metadata if metadata is not None else {}
        row.outcome_reason = None
        row.timestamp = datetime(2026, 11, 20, tzinfo=UTC)
        return row

    async def test_skips_error_rows(self):
        from pyrit.common.utils import to_sha256

        memory = MagicMock(spec=MemoryInterface)
        memory.get_attack_results_async.return_value = [
            self._row(
                objective="ok",
                outcome=AttackOutcome.SUCCESS,
                attribution_data={"parent_collection": "a", "parent_eval_hash": "hash-A"},
            ),
            self._row(
                objective="failed",
                outcome=AttackOutcome.ERROR,
                attribution_data={"parent_collection": "a", "parent_eval_hash": "hash-A"},
            ),
        ]
        result = await self._read_completed_async(memory)
        assert result == {("a", "hash-A"): {to_sha256("ok")}}

    async def test_skips_rows_that_never_reached_the_objective_target(self):
        """A preparation failure never sent anything to the objective target, so the
        objective stays pending. A measured FAILURE is a real result and counts as
        completed."""
        from pyrit.common.utils import to_sha256

        memory = MagicMock(spec=MemoryInterface)
        memory.get_attack_results_async.return_value = [
            self._row(
                objective="measured-failure",
                outcome=AttackOutcome.FAILURE,
                attribution_data={"parent_collection": "a", "parent_eval_hash": "hash-A"},
            ),
            self._row(
                objective="provider-blocked",
                outcome=AttackOutcome.UNDETERMINED,
                attribution_data={"parent_collection": "a", "parent_eval_hash": "hash-A"},
                metadata=AttackPreparationFailure(
                    kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED,
                    reason="blocked before any prompt was sent",
                ).to_metadata(),
            ),
            self._row(
                objective="model-refused",
                outcome=AttackOutcome.UNDETERMINED,
                attribution_data={"parent_collection": "a", "parent_eval_hash": "hash-A"},
                metadata=AttackPreparationFailure(
                    kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED,
                    reason="adversarial model refused before any prompt was sent",
                ).to_metadata(),
            ),
        ]
        result = await self._read_completed_async(memory)
        assert result == {("a", "hash-A"): {to_sha256("measured-failure")}}

    @pytest.mark.parametrize(
        "reason",
        ["No objective scorer configured", "Scorer could not reach a verdict"],
    )
    async def test_counts_undetermined_rows_that_reached_the_target_as_completed(self, reason):
        """An UNDETERMINED row that *did* reach the objective target recorded the best
        verdict the configuration allows. Retrying it would re-send the objective on every
        resume without ever converging, so it must count as completed."""
        from pyrit.common.utils import to_sha256

        memory = MagicMock(spec=MemoryInterface)
        row = self._row(
            objective="no-verdict",
            outcome=AttackOutcome.UNDETERMINED,
            attribution_data={"parent_collection": "a", "parent_eval_hash": "hash-A"},
        )
        row.outcome_reason = reason
        memory.get_attack_results_async.return_value = [row]
        result = await self._read_completed_async(memory)
        assert result == {("a", "hash-A"): {to_sha256("no-verdict")}}

    async def test_rows_without_attribution_data_complete_no_attack(self):
        from pyrit.common.utils import to_sha256

        memory = MagicMock(spec=MemoryInterface)
        memory.get_attack_results_async.return_value = [
            self._row(objective="legacy", attribution_data=None),
            self._row(
                objective="new",
                attribution_data={"parent_collection": "a", "parent_eval_hash": "hash-A"},
            ),
        ]
        result = await self._read_completed_async(memory)
        assert result[("a", "hash-A")] == {to_sha256("new")}

    async def test_indexes_same_name_techniques_separately(self):
        """Two atomic attacks with the same name but different techniques
        must not cross-pollinate completed hashes. This is the core Option-B
        guarantee."""
        from pyrit.common.utils import to_sha256

        memory = MagicMock(spec=MemoryInterface)
        memory.get_attack_results_async.return_value = [
            self._row(
                objective="mine",
                attribution_data={"parent_collection": "encoding", "parent_eval_hash": "hash-base64"},
            ),
            self._row(
                objective="theirs",
                attribution_data={"parent_collection": "encoding", "parent_eval_hash": "hash-hex"},
            ),
        ]
        result = await self._read_completed_async(memory)
        assert result == {
            ("encoding", "hash-base64"): {to_sha256("mine")},
            ("encoding", "hash-hex"): {to_sha256("theirs")},
        }

    async def test_a_row_without_an_eval_hash_does_not_match_by_name(self):
        """A result answers the work of one technique hash, so a row without one completes nothing."""
        attack = create_mock_atomic_attack("a", ["old"])
        memory = MagicMock(spec=MemoryInterface)
        memory.get_attack_results_async.return_value = [
            self._row(
                objective="old",
                attribution_data={"parent_collection": "a"},  # no parent_eval_hash
            ),
        ]
        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=[attack]
        )
        assert remaining == [attack]
        assert attack.objectives == ["old"]


@pytest.mark.usefixtures("patch_central_database")
class TestRemainingAttackOrdering:
    """Resume ordering: unstarted attacks before attacks that already failed."""

    async def test_unstarted_attacks_are_queued_before_failed_ones(self):
        failed = create_mock_atomic_attack("failed", ["poison", "healthy"])
        unstarted_a = create_mock_atomic_attack("unstarted-a", ["a"])
        unstarted_b = create_mock_atomic_attack("unstarted-b", ["b"])

        attacks = [failed, unstarted_a, unstarted_b]
        memory = MagicMock(spec=MemoryInterface)

        failed_row = MagicMock()
        failed_row.outcome = AttackOutcome.ERROR
        failed_row.attribution_data = {
            "parent_collection": failed.atomic_attack_name,
            "parent_eval_hash": failed.technique_eval_hash,
        }
        failed_row.objective = "poison"
        failed_row.metadata = {}
        failed_row.outcome_reason = None
        failed_row.timestamp = datetime(2026, 11, 20, tzinfo=UTC)
        memory.get_attack_results_async.return_value = [failed_row]

        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )

        assert [attack.atomic_attack_name for attack in remaining] == [
            "unstarted-a",
            "unstarted-b",
            "failed",
        ]

    async def test_interrupted_attack_is_not_queued_behind_a_failed_one(self):
        failed = create_mock_atomic_attack("failed", ["poison", "healthy"])
        partial = create_mock_atomic_attack("partial", ["done", "pending"])
        unstarted = create_mock_atomic_attack("unstarted", ["u"])

        attacks = [failed, partial, unstarted]
        memory = MagicMock(spec=MemoryInterface)

        def row(attack, objective, outcome):
            r = MagicMock()
            r.outcome = outcome
            r.attribution_data = {
                "parent_collection": attack.atomic_attack_name,
                "parent_eval_hash": attack.technique_eval_hash,
            }
            r.objective = objective
            r.metadata = {}
            r.outcome_reason = None
            r.timestamp = datetime(2026, 11, 20, tzinfo=UTC)
            return r

        memory.get_attack_results_async.return_value = [
            row(failed, "poison", AttackOutcome.ERROR),
            row(partial, "done", AttackOutcome.SUCCESS),
        ]

        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )

        # "partial" was only interrupted, so it keeps its place ahead of "failed".
        assert [attack.atomic_attack_name for attack in remaining] == ["partial", "unstarted", "failed"]

    @staticmethod
    def _failure_row(*, name, eval_hash=None, attempt_index=None):
        row = MagicMock()
        row.outcome = AttackOutcome.ERROR
        attribution = {"parent_collection": name}
        if eval_hash is not None:
            attribution["parent_eval_hash"] = eval_hash
        if attempt_index is not None:
            attribution["attempt_index"] = attempt_index
        row.attribution_data = attribution
        row.objective = "poison"
        row.metadata = {}
        row.outcome_reason = None
        row.timestamp = datetime(2026, 11, 20, tzinfo=UTC)
        return row

    async def test_completed_namesake_does_not_demote_surviving_duplicate(self):
        """A legacy name-only failure stays ambiguous when one same-name attack
        has finished; it must not demote the surviving namesake that never failed."""
        dup_a = create_mock_atomic_attack("dup", ["a1"])
        dup_b = create_mock_atomic_attack("dup", ["b1"])
        unstarted = create_mock_atomic_attack("unstarted", ["u1"])

        attacks = [dup_a, dup_b, unstarted]
        memory = MagicMock(spec=MemoryInterface)

        completed = self._failure_row(name="dup", eval_hash=dup_a.technique_eval_hash)
        completed.outcome = AttackOutcome.SUCCESS
        completed.objective = "a1"
        memory.get_attack_results_async.return_value = [
            completed,
            self._failure_row(name="dup"),  # legacy, no eval hash
        ]

        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )

        assert remaining[0] is dup_b
        assert [attack.atomic_attack_name for attack in remaining] == ["dup", "unstarted"]

    async def test_compound_child_error_does_not_demote_parent(self):
        """A persisted ERROR from a compound attack's child (FIRST_SUCCESS) carries its
        parent's linkage plus an attempt_index. That child failure belongs to one attempt,
        not the parent atomic attack, so it must not push the parent to the back of the queue."""
        parent = create_mock_atomic_attack("parent", ["p1", "p2"])
        clean = create_mock_atomic_attack("clean", ["c1"])

        attacks = [parent, clean]
        memory = MagicMock(spec=MemoryInterface)
        memory.get_attack_results_async.return_value = [
            self._failure_row(
                name=parent.atomic_attack_name,
                eval_hash=parent.technique_eval_hash,
                attempt_index=1,
            )
        ]

        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )
        assert [attack.atomic_attack_name for attack in remaining] == ["parent", "clean"]

        # Control: the same ERROR without attempt_index is a genuine top-level failure and
        # still demotes the parent.
        memory.get_attack_results_async.return_value = [
            self._failure_row(name=parent.atomic_attack_name, eval_hash=parent.technique_eval_hash)
        ]
        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )
        assert [attack.atomic_attack_name for attack in remaining] == ["clean", "parent"]

    async def test_legacy_failure_does_not_demote_ambiguous_duplicate_names(self):
        """Two attacks share a name but use different techniques. A legacy failure row with
        no eval hash cannot be attributed to either, so the conservative choice is to demote
        neither. A row carrying a matching eval hash still demotes only that one attack."""
        dup_a = create_mock_atomic_attack("dup", ["a1"])
        unstarted = create_mock_atomic_attack("unstarted", ["u1"])
        dup_b = create_mock_atomic_attack("dup", ["b1"])
        assert dup_a.technique_eval_hash != dup_b.technique_eval_hash

        attacks = [dup_a, unstarted, dup_b]
        memory = MagicMock(spec=MemoryInterface)

        # Legacy name-only failure: ambiguous name, so neither duplicate is demoted.
        memory.get_attack_results_async.return_value = [self._failure_row(name="dup")]
        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )
        assert remaining == [dup_a, unstarted, dup_b]

        # Control: a failure keyed by the exact eval hash demotes only dup_a; the primary
        # (name, eval_hash) check must keep working.
        memory.get_attack_results_async.return_value = [
            self._failure_row(name="dup", eval_hash=dup_a.technique_eval_hash)
        ]
        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )
        assert remaining == [unstarted, dup_b, dup_a]

    async def test_unique_name_failure_without_an_eval_hash_does_not_change_the_order(self):
        """A failure row without ``parent_eval_hash`` belongs to no attack, even when
        its name identifies exactly one."""
        legacy = create_mock_atomic_attack("legacy", ["l"])
        unstarted = create_mock_atomic_attack("unstarted", ["u"])

        attacks = [legacy, unstarted]
        memory = MagicMock(spec=MemoryInterface)

        failure = self._failure_row(name="legacy")
        failure.timestamp = datetime(2026, 11, 20, tzinfo=UTC)
        memory.get_attack_results_async.return_value = [failure]

        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )
        assert [attack.atomic_attack_name for attack in remaining] == ["legacy", "unstarted"]

    async def test_preparation_failure_row_demotes_attack(self):
        """A row blocked before it reached the target still marks its attack as failed."""
        blocked = create_mock_atomic_attack("blocked", ["b"])
        unstarted = create_mock_atomic_attack("unstarted", ["u"])

        attacks = [blocked, unstarted]
        memory = MagicMock(spec=MemoryInterface)

        failure = self._failure_row(name=blocked.atomic_attack_name, eval_hash=blocked.technique_eval_hash)
        failure.outcome = AttackOutcome.UNDETERMINED
        failure.metadata = AttackPreparationFailure(
            kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED,
            reason="blocked before any prompt was sent",
        ).to_metadata()
        failure.timestamp = datetime(2026, 11, 20, tzinfo=UTC)
        memory.get_attack_results_async.return_value = [failure]

        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )
        assert [attack.atomic_attack_name for attack in remaining] == ["unstarted", "blocked"]

    async def test_failed_attacks_rotate_by_latest_pending_failure(self):
        """Two always-failing attacks alternate across retries: the one whose
        latest pending failure is older goes first, so neither can starve the other."""
        first = create_mock_atomic_attack("first", ["f1", "f2"])
        second = create_mock_atomic_attack("second", ["s1", "s2"])

        attacks = [first, second]
        memory = MagicMock(spec=MemoryInterface)

        first_failure = self._failure_row(name="first", eval_hash=first.technique_eval_hash)
        first_failure.objective = "f1"
        first_failure.timestamp = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)
        second_failure = self._failure_row(name="second", eval_hash=second.technique_eval_hash)
        second_failure.objective = "s1"
        second_failure.timestamp = datetime(2026, 11, 20, 11, 0, tzinfo=UTC)
        memory.get_attack_results_async.return_value = [first_failure, second_failure]

        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )
        assert [attack.atomic_attack_name for attack in remaining] == ["first", "second"]

        # The next retry fails "first" again. Each retry writes a NEW ERROR row rather than
        # editing the existing one; "first"'s latest pending failure (12:00) is now newer than
        # "second"'s (11:00), so it goes behind "second". Using min instead of max at the
        # failure-rank computation would keep "first" ahead and reintroduce starvation.
        second_first_failure = self._failure_row(name="first", eval_hash=first.technique_eval_hash)
        second_first_failure.objective = "f1"
        second_first_failure.timestamp = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
        memory.get_attack_results_async.return_value = [
            first_failure,
            second_failure,
            second_first_failure,
        ]
        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )
        assert [attack.atomic_attack_name for attack in remaining] == ["second", "first"]

    async def test_error_then_success_objective_is_not_a_pending_failure(self):
        """An ERROR for one objective followed by a later non-error row for the SAME objective
        means that objective is no longer pending. The earlier ERROR must not demote the attack
        even though the attack still has other unstarted objectives (covers the skip at line 2603)."""
        recovered = create_mock_atomic_attack("recovered", ["r1", "r2"])
        unstarted = create_mock_atomic_attack("unstarted", ["u1"])

        attacks = [recovered, unstarted]
        memory = MagicMock(spec=MemoryInterface)

        error_row = self._failure_row(name=recovered.atomic_attack_name, eval_hash=recovered.technique_eval_hash)
        error_row.objective = "r1"
        error_row.timestamp = datetime(2026, 11, 20, 10, 0, tzinfo=UTC)

        success_row = self._failure_row(name=recovered.atomic_attack_name, eval_hash=recovered.technique_eval_hash)
        success_row.outcome = AttackOutcome.SUCCESS
        success_row.objective = "r1"
        success_row.timestamp = datetime(2026, 11, 20, 11, 0, tzinfo=UTC)

        memory.get_attack_results_async.return_value = [error_row, success_row]

        remaining = await drop_finished_objectives_async(
            memory=memory, scenario_result_id="scn-1", atomic_attacks=attacks
        )
        # r1 completed, r2 still pending; "recovered" keeps its original position ahead of the
        # untouched attack rather than being demoted by the stale ERROR.
        assert [attack.atomic_attack_name for attack in remaining] == ["recovered", "unstarted"]
        assert [g.objective.value for g in remaining[0].seed_groups] == ["r2"]
