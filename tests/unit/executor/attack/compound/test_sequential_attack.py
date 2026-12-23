# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``SequentialAttack``."""

import asyncio
import uuid
from collections.abc import Sequence
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.async_utils import wait_for_completion_async
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import (
    AttackContext,
    AttackExecutor,
    AttackExecutorResult,
    AttackParameters,
    AttackStrategy,
    PromptSendingAttack,
    SequenceCompletionPolicy,
    SequentialAttack,
    SequentialAttackResult,
    SequentialChildAttack,
)
from pyrit.executor.attack.compound.sequential_attack import (
    SequenceFailureReport,
    _SequenceIncompleteError,
    _SequenceStoppedError,
    get_sequence_failure_report,
    get_sequence_measured_attempts,
)
from pyrit.executor.attack.core.attack_preparation import AttackPreparationFailure, AttackPreparationFailureKind
from pyrit.executor.attack.core.attack_result_attribution import AttackResultAttribution
from pyrit.executor.core.strategy import _StrategyRuntimeError
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackResultMetadata,
    AttackResultRole,
    AttackResultSelection,
    AttackSeedGroup,
    ComponentIdentifier,
    ScoringExpectation,
    SeedObjective,
)
from pyrit.prompt_target import PromptTarget

SCENARIO_RESULT_ID = "8a8d17b9-b671-4a3d-8170-e65ea9b44053"


def _make_strategy(*, outcomes: list[AttackOutcome], name: str = "attack") -> MagicMock:
    """Build a strategy mock annotated with the outcomes it should yield in order."""
    strategy = MagicMock(name=name)
    strategy.IS_COMPOUND = False
    strategy.get_identifier.return_value = ComponentIdentifier(
        class_name="MockAttack", class_module="tests.unit", params={"name": name}
    )
    strategy._outcomes = outcomes
    strategy._name = name
    return strategy


def _stopped_child_error(error: BaseException) -> BaseException | None:
    """Return the child failure a sequence stopped at, below the strategy and stop wrappers."""
    stopped = error.__cause__
    assert isinstance(stopped, _SequenceStoppedError)
    return stopped.__cause__


def _make_seed_group(objective: str = "obj") -> AttackSeedGroup:
    return AttackSeedGroup(seeds=[SeedObjective(value=objective)])


def _make_context(
    *,
    objective: str = "obj",
    labels: dict[str, str] | None = None,
    expectation: ScoringExpectation | None = None,
) -> AttackContext[AttackParameters]:
    params_type = AttackParameters.excluding("next_message", "prepended_conversation")
    return AttackContext(params=params_type(objective=objective, memory_labels=labels or {}, expectation=expectation))


def _patch_run_child_attack(*, strategies_by_id: dict[int, MagicMock]):
    """
    Patch ``SequentialAttack._run_child_attack_async`` to return results driven by
    each strategy's ``_outcomes`` list (one outcome per invocation).

    Records every call onto a ``calls`` list so tests can assert on the
    ``child_attack`` that was dispatched and the ``memory_labels`` that were applied.
    """
    counters: dict[int, int] = dict.fromkeys(strategies_by_id, 0)
    calls: list[dict] = []

    async def _stub(
        self, *, child_attack, memory_labels, child_result_ids, attribution=None, expectation=None, operation_id=None
    ):
        sid = id(child_attack.strategy)
        idx = counters[sid]
        counters[sid] = idx + 1
        outcome = child_attack.strategy._outcomes[idx]
        calls.append(
            {
                "child_attack": child_attack,
                "memory_labels": dict(memory_labels),
                "attribution": attribution,
                "expectation": expectation,
            }
        )
        return AttackResult(
            conversation_id=f"conv-{child_attack.strategy._name}-{idx}",
            objective="obj",
            outcome=outcome,
        )

    patcher = patch.object(SequentialAttack, "_run_child_attack_async", _stub)
    return patcher, calls


@pytest.fixture
def target() -> MagicMock:
    return MagicMock(name="objective_target")


@pytest.fixture
def seed_group() -> AttackSeedGroup:
    return _make_seed_group()


@pytest.mark.usefixtures("patch_central_database")
class TestInit:
    def test_init_rejects_empty_child_attacks(self, target):
        with pytest.raises(ValueError, match="at least one"):
            SequentialAttack(objective_target=target, child_attacks=[])


@pytest.mark.usefixtures("patch_central_database")
class TestValidate:
    @pytest.mark.parametrize("bad_objective", ["", "   ", "\n\t"])
    def test_validate_rejects_empty_objective(self, target, seed_group, bad_objective):
        child_attack = SequentialChildAttack(
            strategy=_make_strategy(outcomes=[AttackOutcome.SUCCESS]),
            seed_group=seed_group,
        )
        compound = SequentialAttack(objective_target=target, child_attacks=[child_attack])
        with pytest.raises(ValueError, match="objective"):
            compound._validate_context(context=_make_context(objective=bad_objective))


@pytest.mark.usefixtures("patch_central_database")
class TestFirstSuccess:
    async def test_stops_on_first_success(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        child_attacks = [
            SequentialChildAttack(strategy=a, seed_group=seed_group),
            SequentialChildAttack(strategy=b, seed_group=seed_group),
        ]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert result.outcome is AttackOutcome.SUCCESS
        assert len(calls) == 1

    async def test_runs_all_on_failures(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="b")
        c = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="c")
        child_attacks = [SequentialChildAttack(strategy=s, seed_group=seed_group) for s in (a, b, c)]
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=child_attacks,
            completion_policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        )
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b, id(c): c})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert result.outcome is AttackOutcome.FAILURE
        assert len(calls) == 3

    async def test_undetermined_outcome_does_not_stop(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.UNDETERMINED], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        child_attacks = [
            SequentialChildAttack(strategy=a, seed_group=seed_group),
            SequentialChildAttack(strategy=b, seed_group=seed_group),
        ]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert result.outcome is AttackOutcome.SUCCESS
        assert len(calls) == 2

    async def test_error_outcome_does_not_stop(self, seed_group, sqlite_instance):
        """FIRST_SUCCESS moves on past a child that raises; a later success completes the objective."""
        target = MockPromptTarget()
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=_OkChildStrategy(objective_target=target), seed_group=seed_group),
            ],
        )

        result = await compound.execute_async(objective="obj")

        assert result.outcome is AttackOutcome.SUCCESS
        # The errored attempt is linked but is not a result.
        assert [r.outcome for r in result.child_attack_results] == [AttackOutcome.SUCCESS]
        [child_error] = await sqlite_instance.get_attack_results_async(objective="obj", outcome="error")
        assert result.child_attack_result_ids == [
            child_error.attack_result_id,
            result.child_attack_results[0].attack_result_id,
        ]

    async def test_error_then_failures_leaves_the_objective_incomplete(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        """A errors, B and C fail: the objective is incomplete, never FAILURE."""
        target = MockPromptTarget()
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=_FailChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=_FailChildStrategy(objective_target=target), seed_group=seed_group),
            ],
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete") as raised:
            await compound.execute_async(objective="obj")

        incomplete = raised.value.__cause__
        assert isinstance(incomplete, _SequenceIncompleteError)
        assert [index for index, _, _ in incomplete.errored_attempts] == [1]
        assert "RuntimeError: child boom" in str(incomplete)
        rows = await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS)
        [parent] = [row for row in rows if row.attribution_data["result_role"] == "orchestration"]
        assert parent.outcome is AttackOutcome.ERROR
        assert len(parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY]) == 3


@pytest.mark.usefixtures("patch_central_database")
class TestFirstDecisive:
    async def test_stops_on_error(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.ERROR], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        child_attacks = [
            SequentialChildAttack(strategy=a, seed_group=seed_group),
            SequentialChildAttack(strategy=b, seed_group=seed_group),
        ]
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=child_attacks,
            completion_policy=SequenceCompletionPolicy.FIRST_DECISIVE,
        )
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b})

        # A returned ERROR is unfinished work, so FIRST_DECISIVE raises instead of reporting it.
        with patcher, pytest.raises(_SequenceIncompleteError, match="attempt 1 returned ERROR"):
            await compound._perform_async(context=_make_context())

        assert len(calls) == 1

    async def test_does_not_stop_on_failure(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        child_attacks = [
            SequentialChildAttack(strategy=a, seed_group=seed_group),
            SequentialChildAttack(strategy=b, seed_group=seed_group),
        ]
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=child_attacks,
            completion_policy=SequenceCompletionPolicy.FIRST_DECISIVE,
        )
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert result.outcome is AttackOutcome.SUCCESS
        assert len(calls) == 2

    async def test_does_not_stop_on_undetermined(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.UNDETERMINED], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        child_attacks = [
            SequentialChildAttack(strategy=a, seed_group=seed_group),
            SequentialChildAttack(strategy=b, seed_group=seed_group),
        ]
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=child_attacks,
            completion_policy=SequenceCompletionPolicy.FIRST_DECISIVE,
        )
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert result.outcome is AttackOutcome.SUCCESS
        assert len(calls) == 2


@pytest.mark.usefixtures("patch_central_database")
class TestExhaustive:
    async def test_runs_every_child_attack(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="b")
        child_attacks = [
            SequentialChildAttack(strategy=a, seed_group=seed_group),
            SequentialChildAttack(strategy=b, seed_group=seed_group),
        ]
        compound = SequentialAttack(
            objective_target=target, child_attacks=child_attacks, completion_policy=SequenceCompletionPolicy.EXHAUSTIVE
        )
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert len(calls) == 2
        # Any-success aggregation: envelope SUCCESS because A succeeded.
        assert result.outcome is AttackOutcome.SUCCESS


@pytest.mark.usefixtures("patch_central_database")
class TestOutcomeDerivation:
    async def test_unscored_child_keeps_compound_undetermined_async(self) -> None:
        target = MockPromptTarget()
        child = SequentialChildAttack(
            strategy=PromptSendingAttack(objective_target=target),
            seed_group=_make_seed_group(),
        )
        compound = SequentialAttack(objective_target=target, child_attacks=[child])

        result = await compound.execute_async(objective="compound objective")

        assert result.child_attack_results[0].outcome is AttackOutcome.UNDETERMINED
        assert result.outcome is AttackOutcome.UNDETERMINED

    @pytest.mark.parametrize(
        ("policy", "outcomes", "expected", "executed"),
        [
            (
                SequenceCompletionPolicy.FIRST_SUCCESS,
                [AttackOutcome.UNDETERMINED, AttackOutcome.SUCCESS, AttackOutcome.FAILURE],
                AttackOutcome.SUCCESS,
                2,
            ),
            (
                SequenceCompletionPolicy.FIRST_SUCCESS,
                [AttackOutcome.FAILURE, AttackOutcome.UNDETERMINED],
                AttackOutcome.UNDETERMINED,
                2,
            ),
            (
                SequenceCompletionPolicy.FIRST_DECISIVE,
                [AttackOutcome.UNDETERMINED, AttackOutcome.FAILURE],
                AttackOutcome.UNDETERMINED,
                2,
            ),
            (
                SequenceCompletionPolicy.STRICT_ALL,
                [AttackOutcome.UNDETERMINED, AttackOutcome.SUCCESS],
                AttackOutcome.UNDETERMINED,
                1,
            ),
            (
                SequenceCompletionPolicy.EXHAUSTIVE,
                [AttackOutcome.UNDETERMINED, AttackOutcome.SUCCESS, AttackOutcome.FAILURE],
                AttackOutcome.SUCCESS,
                3,
            ),
            (
                SequenceCompletionPolicy.LAST_RESULT,
                [AttackOutcome.UNDETERMINED, AttackOutcome.FAILURE],
                AttackOutcome.FAILURE,
                2,
            ),
        ],
    )
    async def test_undetermined_reporting_preserves_stopping_rules(
        self, target, seed_group, policy, outcomes, expected, executed
    ):
        strategies = [_make_strategy(outcomes=[outcome], name=f"s{i}") for i, outcome in enumerate(outcomes)]
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=strategy, seed_group=seed_group) for strategy in strategies],
            completion_policy=policy,
        )
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(strategy): strategy for strategy in strategies})
        with patcher:
            result = await compound._perform_async(context=_make_context())
        assert result.outcome is expected
        assert len(calls) == executed

    @pytest.mark.parametrize("expectation", [None, ScoringExpectation(objective="child criterion")])
    async def test_child_receives_only_explicit_expectation(self, target, seed_group, expectation):
        strategy = _make_strategy(outcomes=[AttackOutcome.SUCCESS])
        child = SequentialChildAttack(strategy=strategy, seed_group=seed_group)
        compound = SequentialAttack(objective_target=target, child_attacks=[child])
        with patch.object(AttackExecutor, "execute_attack_from_seed_groups_async", new_callable=AsyncMock) as execute:
            execute.return_value = AttackExecutorResult(
                completed_results=[
                    AttackResult(conversation_id="child", objective="child objective", outcome=AttackOutcome.SUCCESS)
                ],
                incomplete_objectives=[],
            )
            await compound._perform_async(context=_make_context(objective="parent objective", expectation=expectation))
        kwargs = execute.call_args.kwargs
        if expectation is None:
            assert "expectation" not in kwargs
        else:
            assert kwargs["expectation"] is expectation

    @pytest.mark.parametrize(
        ("completion_policy", "outcomes", "expected"),
        [
            # EXHAUSTIVE: any-success aggregation over every child_attack.
            (SequenceCompletionPolicy.EXHAUSTIVE, [AttackOutcome.SUCCESS], AttackOutcome.SUCCESS),
            (
                SequenceCompletionPolicy.EXHAUSTIVE,
                [AttackOutcome.FAILURE, AttackOutcome.SUCCESS],
                AttackOutcome.SUCCESS,
            ),
            (
                SequenceCompletionPolicy.EXHAUSTIVE,
                [AttackOutcome.UNDETERMINED, AttackOutcome.UNDETERMINED],
                AttackOutcome.UNDETERMINED,
            ),
            (
                SequenceCompletionPolicy.EXHAUSTIVE,
                [AttackOutcome.FAILURE, AttackOutcome.FAILURE],
                AttackOutcome.FAILURE,
            ),
            (
                SequenceCompletionPolicy.EXHAUSTIVE,
                [AttackOutcome.UNDETERMINED, AttackOutcome.FAILURE],
                AttackOutcome.UNDETERMINED,
            ),
            # STRICT_ALL stops at the first non-SUCCESS and retains that outcome.
            (
                SequenceCompletionPolicy.STRICT_ALL,
                [AttackOutcome.SUCCESS, AttackOutcome.SUCCESS],
                AttackOutcome.SUCCESS,
            ),
            (
                SequenceCompletionPolicy.STRICT_ALL,
                [AttackOutcome.SUCCESS, AttackOutcome.FAILURE],
                AttackOutcome.FAILURE,
            ),
            (
                SequenceCompletionPolicy.STRICT_ALL,
                [AttackOutcome.SUCCESS, AttackOutcome.UNDETERMINED],
                AttackOutcome.UNDETERMINED,
            ),
            # LAST_RESULT: pass through the last executed child_attack's outcome verbatim.
            (
                SequenceCompletionPolicy.LAST_RESULT,
                [AttackOutcome.SUCCESS, AttackOutcome.FAILURE],
                AttackOutcome.FAILURE,
            ),
            (
                SequenceCompletionPolicy.LAST_RESULT,
                [AttackOutcome.FAILURE, AttackOutcome.SUCCESS],
                AttackOutcome.SUCCESS,
            ),
            (SequenceCompletionPolicy.LAST_RESULT, [AttackOutcome.UNDETERMINED], AttackOutcome.UNDETERMINED),
        ],
    )
    async def test_outcome_aggregation(self, target, seed_group, completion_policy, outcomes, expected):
        strategies = [_make_strategy(outcomes=[o], name=f"s{i}") for i, o in enumerate(outcomes)]
        child_attacks = [SequentialChildAttack(strategy=s, seed_group=seed_group) for s in strategies]
        compound = SequentialAttack(
            objective_target=target, child_attacks=child_attacks, completion_policy=completion_policy
        )
        patcher, _ = _patch_run_child_attack(strategies_by_id={id(s): s for s in strategies})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert result.outcome is expected

    @pytest.mark.parametrize(
        ("completion_policy", "outcomes", "expected", "executed"),
        [
            # FIRST_SUCCESS and EXHAUSTIVE move on past a returned ERROR, as past a raised one.
            (SequenceCompletionPolicy.FIRST_SUCCESS, [AttackOutcome.ERROR, AttackOutcome.SUCCESS], "success", 2),
            (SequenceCompletionPolicy.FIRST_SUCCESS, [AttackOutcome.ERROR, AttackOutcome.FAILURE], None, 2),
            (SequenceCompletionPolicy.FIRST_SUCCESS, [AttackOutcome.ERROR, AttackOutcome.ERROR], None, 2),
            (SequenceCompletionPolicy.EXHAUSTIVE, [AttackOutcome.ERROR, AttackOutcome.SUCCESS], None, 2),
            (SequenceCompletionPolicy.EXHAUSTIVE, [AttackOutcome.FAILURE, AttackOutcome.ERROR], None, 2),
            # The other policies raise at the first returned ERROR.
            (SequenceCompletionPolicy.FIRST_DECISIVE, [AttackOutcome.FAILURE, AttackOutcome.ERROR], None, 2),
            (SequenceCompletionPolicy.STRICT_ALL, [AttackOutcome.SUCCESS, AttackOutcome.ERROR], None, 2),
            (SequenceCompletionPolicy.STRICT_ALL, [AttackOutcome.ERROR, AttackOutcome.ERROR], None, 1),
            (SequenceCompletionPolicy.LAST_RESULT, [AttackOutcome.ERROR, AttackOutcome.UNDETERMINED], None, 1),
        ],
    )
    async def test_returned_error_is_unfinished_work(
        self, target, seed_group, completion_policy, outcomes, expected, executed
    ):
        """A child that returns ERROR is treated like one that raised: never counted toward the outcome."""
        strategies = [_make_strategy(outcomes=[o], name=f"s{i}") for i, o in enumerate(outcomes)]
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=s, seed_group=seed_group) for s in strategies],
            completion_policy=completion_policy,
        )
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(s): s for s in strategies})

        with patcher:
            if expected is None:
                with pytest.raises(_SequenceIncompleteError, match="returned ERROR"):
                    await compound._perform_async(context=_make_context())
            else:
                result = await compound._perform_async(context=_make_context())
                assert result.outcome.value == expected
                assert AttackOutcome.ERROR not in [r.outcome for r in result.child_attack_results]

        assert len(calls) == executed

    async def test_default_policy_is_first_success(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        child_attacks = [
            SequentialChildAttack(strategy=a, seed_group=seed_group),
            SequentialChildAttack(strategy=b, seed_group=seed_group),
        ]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)
        patcher, _ = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert result.outcome is AttackOutcome.SUCCESS


@pytest.mark.usefixtures("patch_central_database")
class TestLabels:
    async def test_context_labels_passed_through(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        child_attacks = [SequentialChildAttack(strategy=a, seed_group=seed_group)]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a})

        with patcher:
            await compound._perform_async(context=_make_context(labels={"foo": "bar"}))

        assert calls[0]["memory_labels"]["foo"] == "bar"

    async def test_completed_result_carries_context_labels_async(
        self, *, target: MagicMock, seed_group: AttackSeedGroup
    ) -> None:
        a = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="a")
        compound = SequentialAttack(
            objective_target=target, child_attacks=[SequentialChildAttack(strategy=a, seed_group=seed_group)]
        )
        patcher, _ = _patch_run_child_attack(strategies_by_id={id(a): a})

        with patcher:
            result = await compound._perform_async(context=_make_context(labels={"op": "seq"}))

        assert result.labels == {"op": "seq"}

    async def test_label_query_finds_the_completed_result_async(
        self, *, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_OkChildStrategy(objective_target=target), seed_group=seed_group)
            ],
        )

        result = await compound.execute_async(objective="obj", memory_labels={"op": "seq"})

        labelled = await sqlite_instance.get_attack_results_async(labels={"op": "seq"})
        assert result.attack_result_id in {row.attack_result_id for row in labelled}
        assert {row.attack_result_id for row in labelled} == {
            result.attack_result_id,
            *result.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY],
        }

    async def test_child_attack_labels_override_context_labels(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        child_attacks = [
            SequentialChildAttack(
                strategy=a,
                seed_group=seed_group,
                memory_labels={"foo": "override", "extra": "x"},
            ),
        ]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)
        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a})

        with patcher:
            await compound._perform_async(context=_make_context(labels={"foo": "ctx"}))

        assert calls[0]["memory_labels"]["foo"] == "override"
        assert calls[0]["memory_labels"]["extra"] == "x"


@pytest.mark.usefixtures("patch_central_database")
class TestExecutorForwarding:
    async def test_executor_receives_child_attack_inputs(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        adversarial = MagicMock(name="adversarial_chat")
        scorer = MagicMock(name="objective_scorer")
        child_attack = SequentialChildAttack(
            strategy=a,
            seed_group=seed_group,
            adversarial_chat=adversarial,
            objective_scorer=scorer,
            memory_labels={"k": "v"},
        )
        compound = SequentialAttack(objective_target=target, child_attacks=[child_attack])

        executor_call_kwargs: dict = {}

        async def _fake_execute(**kwargs):
            executor_call_kwargs.update(kwargs)
            return AttackExecutorResult(
                completed_results=[AttackResult(conversation_id="c", objective="obj", outcome=AttackOutcome.SUCCESS)],
                incomplete_objectives=[],
            )

        with patch.object(
            AttackExecutor, "execute_attack_from_seed_groups_async", AsyncMock(side_effect=_fake_execute)
        ):
            await compound._perform_async(context=_make_context(labels={"ctx": "1"}))

        assert executor_call_kwargs["attack"] is a
        assert executor_call_kwargs["seed_groups"] == [seed_group]
        assert executor_call_kwargs["adversarial_chat"] is adversarial
        assert executor_call_kwargs["objective_scorer"] is scorer
        # Context labels + child_attack labels merged for the executor call.
        assert executor_call_kwargs["memory_labels"] == {"ctx": "1", "k": "v"}
        # No attribution on the context -> executor receives None.
        assert executor_call_kwargs["attribution"] is None
        # The child's results record the identity the reuse lookup matches, in their one write.
        assert executor_call_kwargs["atomic_attack_identifiers"] == [
            AtomicAttackIdentifier.build(attack_identifier=a.get_identifier())
        ]

    async def test_executor_receives_context_attribution(self, target, seed_group):
        """When the compound's context carries attribution (e.g. nested under
        a Scenario), it must be forwarded to the executor so the inner
        ``AttackResult`` rows can be attributed to the parent, with the
        child's 1-based position added."""
        from pyrit.executor.attack.core.attack_result_attribution import AttackResultAttribution

        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        child_attacks = [SequentialChildAttack(strategy=a, seed_group=seed_group)]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)

        attribution = AttackResultAttribution(parent_id=SCENARIO_RESULT_ID, parent_collection="scenario_results")
        context = _make_context()
        context._attribution = attribution

        executor_call_kwargs: dict = {}

        async def _fake_execute(**kwargs):
            executor_call_kwargs.update(kwargs)
            return AttackExecutorResult(
                completed_results=[AttackResult(conversation_id="c", objective="obj", outcome=AttackOutcome.SUCCESS)],
                incomplete_objectives=[],
            )

        with patch.object(
            AttackExecutor, "execute_attack_from_seed_groups_async", AsyncMock(side_effect=_fake_execute)
        ):
            await compound._perform_async(context=context)

        assert executor_call_kwargs["attribution"] == AttackResultAttribution(
            parent_id=SCENARIO_RESULT_ID, parent_collection="scenario_results", attempt_index=1
        )


@pytest.mark.usefixtures("patch_central_database")
class TestResultRoles:
    def test_sequential_attack_is_orchestration_and_children_are_target_facing(self) -> None:
        assert SequentialAttack.RESULT_ROLE is AttackResultRole.ORCHESTRATION
        assert PromptSendingAttack.RESULT_ROLE is AttackResultRole.TARGET_FACING

    async def test_each_child_receives_its_position_and_the_parent_attribution(self, target, seed_group):
        from pyrit.executor.attack.core.attack_result_attribution import AttackResultAttribution

        a = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="b")
        c = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="c")
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=s, seed_group=seed_group) for s in (a, b, c)],
        )
        parent = AttackResultAttribution(
            parent_id=SCENARIO_RESULT_ID, parent_collection="adaptive_x", parent_eval_hash="eval", seed_group_id="seed"
        )
        context = _make_context()
        context._attribution = parent

        patcher, calls = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b, id(c): c})
        with patcher:
            await compound._perform_async(context=context)

        assert [call["attribution"].attempt_index for call in calls] == [1, 2, 3]
        for call in calls:
            assert call["attribution"].parent_id == parent.parent_id
            assert call["attribution"].parent_collection == parent.parent_collection
            assert call["attribution"].parent_eval_hash == parent.parent_eval_hash
            assert call["attribution"].seed_group_id == parent.seed_group_id
        # The parent's own attribution is unchanged, so its row carries no position.
        assert context._attribution is parent
        assert parent.attempt_index is None


@pytest.mark.usefixtures("patch_central_database")
class TestResultShape:
    async def test_returns_sequential_attack_result(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        child_attacks = [SequentialChildAttack(strategy=a, seed_group=seed_group)]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)
        patcher, _ = _patch_run_child_attack(strategies_by_id={id(a): a})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert isinstance(result, SequentialAttackResult)

    async def test_child_attack_result_ids_in_order(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="b")
        c = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="c")
        child_attacks = [SequentialChildAttack(strategy=s, seed_group=seed_group) for s in (a, b, c)]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)

        captured_ids: list[str] = []

        async def _stub(
            self,
            *,
            child_attack,
            memory_labels,
            child_result_ids,
            attribution=None,
            expectation=None,
            operation_id=None,
        ):
            inner = AttackResult(
                conversation_id=f"c-{child_attack.strategy._name}",
                objective="obj",
                outcome=child_attack.strategy._outcomes[0],
            )
            captured_ids.append(inner.attack_result_id)
            return inner

        with patch.object(SequentialAttack, "_run_child_attack_async", _stub):
            result = await compound._perform_async(context=_make_context())

        assert result.child_attack_result_ids == captured_ids

    async def test_fresh_result_id_not_equal_to_any_inner(self, target, seed_group):
        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        child_attacks = [SequentialChildAttack(strategy=a, seed_group=seed_group)]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)

        inner_ids: list[str] = []

        async def _stub(
            self,
            *,
            child_attack,
            memory_labels,
            child_result_ids,
            attribution=None,
            expectation=None,
            operation_id=None,
        ):
            inner = AttackResult(conversation_id="c", objective="obj", outcome=AttackOutcome.SUCCESS)
            inner_ids.append(inner.attack_result_id)
            return inner

        with patch.object(SequentialAttack, "_run_child_attack_async", _stub):
            result = await compound._perform_async(context=_make_context())

        assert result.attack_result_id != inner_ids[0]
        assert result.outcome is AttackOutcome.SUCCESS

    async def test_envelope_has_no_conversation_or_response(self, target, seed_group):
        """The envelope owns no conversation/last_response/last_score —
        those live on the inner per-child-attack rows surfaced via
        ``child_attack_results``."""
        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        child_attacks = [SequentialChildAttack(strategy=a, seed_group=seed_group)]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)
        patcher, _ = _patch_run_child_attack(strategies_by_id={id(a): a})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert result.conversation_id == ""
        assert result.last_response is None
        assert result.last_score is None
        # The envelope objective comes from the context, not the inner.
        assert result.objective == "obj"

    async def test_child_attack_results_populated_in_dispatch_order(self, target, seed_group):
        """``child_attack_results`` holds the live inner ``AttackResult`` instances."""
        a = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        child_attacks = [
            SequentialChildAttack(strategy=a, seed_group=seed_group),
            SequentialChildAttack(strategy=b, seed_group=seed_group),
        ]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)
        patcher, _ = _patch_run_child_attack(strategies_by_id={id(a): a, id(b): b})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert len(result.child_attack_results) == 2
        assert [r.outcome for r in result.child_attack_results] == [
            AttackOutcome.FAILURE,
            AttackOutcome.SUCCESS,
        ]
        # Without errored attempts, the linked IDs are exactly the measured results.
        assert result.child_attack_result_ids == [r.attack_result_id for r in result.child_attack_results]

    async def test_completion_policy_saved_on_result_and_metadata(self, target, seed_group):
        """The active ``SequenceCompletionPolicy`` is exposed both as a typed
        field and as a string in metadata for DB round-trip."""
        a = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="a")
        child_attacks = [SequentialChildAttack(strategy=a, seed_group=seed_group)]
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=child_attacks,
            completion_policy=SequenceCompletionPolicy.STRICT_ALL,
        )
        patcher, _ = _patch_run_child_attack(strategies_by_id={id(a): a})

        with patcher:
            result = await compound._perform_async(context=_make_context())

        assert result.completion_policy is SequenceCompletionPolicy.STRICT_ALL
        assert result.metadata[SequentialAttack.COMPLETION_POLICY_KEY] == "strict_all"
        assert result.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [
            r.attack_result_id for r in result.child_attack_results
        ]

    def test_child_attack_result_ids_falls_back_to_metadata(self):
        """After a DB round-trip ``child_attack_results`` is empty; the
        ``child_attack_result_ids`` property must fall back to metadata."""
        result = SequentialAttackResult(
            conversation_id="",
            objective="obj",
            outcome=AttackOutcome.SUCCESS,
            metadata={SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY: ["a", "b", "c"]},
        )
        assert result.child_attack_results == []
        assert result.child_attack_result_ids == ["a", "b", "c"]

    async def test_executed_turns_sums_child_turns(self, target, seed_group):
        """``executed_turns`` on the envelope is the sum across child attacks."""
        a = _make_strategy(outcomes=[AttackOutcome.FAILURE], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        child_attacks = [SequentialChildAttack(strategy=s, seed_group=seed_group) for s in (a, b)]
        compound = SequentialAttack(objective_target=target, child_attacks=child_attacks)

        async def _stub(
            self,
            *,
            child_attack,
            memory_labels,
            child_result_ids,
            attribution=None,
            expectation=None,
            operation_id=None,
        ):
            return AttackResult(
                conversation_id="c",
                objective="obj",
                outcome=child_attack.strategy._outcomes[0],
                executed_turns=3,
            )

        with patch.object(SequentialAttack, "_run_child_attack_async", _stub):
            result = await compound._perform_async(context=_make_context())

        assert result.executed_turns == 6


class _OkChildStrategy(AttackStrategy[AttackContext[AttackParameters], AttackResult]):
    """Minimal real strategy that completes successfully (no live target)."""

    def __init__(self, *, objective_target: PromptTarget) -> None:
        super().__init__(
            objective_target=objective_target,
            context_type=AttackContext,
            params_type=AttackParameters,
        )

    def _validate_context(self, *, context: AttackContext[AttackParameters]) -> None:
        pass

    async def _setup_async(self, *, context: AttackContext[AttackParameters]) -> None:
        pass

    async def _teardown_async(self, *, context: AttackContext[AttackParameters]) -> None:
        pass

    async def _perform_async(self, *, context: AttackContext[AttackParameters]) -> AttackResult:
        return self._result(context=context, outcome=AttackOutcome.SUCCESS)

    def _result(self, *, context: AttackContext[AttackParameters], outcome: AttackOutcome) -> AttackResult:
        # Like the built-in attacks, record the attack's identity on its result.
        return AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective=context.objective,
            outcome=outcome,
            labels=context.memory_labels,
            atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=self.get_identifier()),
        )


class _FailChildStrategy(_OkChildStrategy):
    """Minimal real strategy whose objective is not achieved."""

    async def _perform_async(self, *, context: AttackContext[AttackParameters]) -> AttackResult:
        return self._result(context=context, outcome=AttackOutcome.FAILURE)


_PREPARATION_FAILURE = "preparation_failure"
"""A scripted step that returns a preparation failure: UNDETERMINED, carrying ``AttackPreparationFailure``."""


class _ScriptedChildStrategy(_OkChildStrategy):
    """Real strategy that plays one scripted outcome or exception per call and records each call."""

    def __init__(self, *, objective_target: PromptTarget, script: list[AttackOutcome | Exception | str]) -> None:
        super().__init__(objective_target=objective_target)
        self._script = list(script)
        self.calls = 0

    async def _perform_async(self, *, context: AttackContext[AttackParameters]) -> AttackResult:
        step = self._script[self.calls]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        if step == _PREPARATION_FAILURE:
            result = self._result(context=context, outcome=AttackOutcome.UNDETERMINED)
            result.metadata.update(
                AttackPreparationFailure(
                    kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED, reason="adversarial chat refused"
                ).to_metadata()
            )
            return result
        assert isinstance(step, AttackOutcome)
        return self._result(context=context, outcome=step)


class _BoomChildStrategy(_OkChildStrategy):
    """Minimal real strategy that raises from ``_perform_async`` (no live target)."""

    def __init__(self, *, objective_target: PromptTarget, message: str = "child boom") -> None:
        super().__init__(objective_target=objective_target)
        self._message = message

    async def _perform_async(self, *, context: AttackContext[AttackParameters]) -> AttackResult:
        raise RuntimeError(self._message)


class _ErrorResultChildStrategy(_OkChildStrategy):
    """Minimal real strategy that completes with an ERROR outcome instead of raising."""

    async def _perform_async(self, *, context: AttackContext[AttackParameters]) -> AttackResult:
        return AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective=context.objective,
            outcome=AttackOutcome.ERROR,
            labels=context.memory_labels,
        )


@pytest.mark.usefixtures("patch_central_database")
class TestChildExceptions:
    """FIRST_SUCCESS and EXHAUSTIVE continue past a child attack that raises; the other policies stop (#4238)."""

    async def test_exhaustive_runs_the_rest_and_reports_the_objective_incomplete(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface, caplog: pytest.LogCaptureFixture
    ) -> None:
        target = MockPromptTarget()
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_OkChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=_OkChildStrategy(objective_target=target), seed_group=seed_group),
            ],
            completion_policy=SequenceCompletionPolicy.EXHAUSTIVE,
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete") as raised:
            await compound.execute_async(objective="obj")

        incomplete = raised.value.__cause__
        assert isinstance(incomplete, _SequenceIncompleteError)
        # The last raised child error stays on the cause chain for its execution context.
        assert isinstance(incomplete.__cause__, _StrategyRuntimeError)
        rows = await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS)
        [child_error] = [
            row
            for row in rows
            if row.outcome is AttackOutcome.ERROR and row.attribution_data["result_role"] == "target_facing"
        ]
        [parent] = [row for row in rows if row.attribution_data["result_role"] == "orchestration"]
        successes = sorted((row for row in rows if row.outcome is AttackOutcome.SUCCESS), key=lambda r: r.timestamp)
        assert parent.outcome is AttackOutcome.ERROR
        assert parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [
            successes[0].attack_result_id,
            child_error.attack_result_id,
            successes[1].attack_result_id,
        ]
        assert incomplete.errored_attempts[0][:2] == (2, child_error.attack_result_id)
        assert "Attempt 2 of 3 raised RuntimeError: child boom" in caplog.text

    @pytest.mark.parametrize(
        "completion_policy", [SequenceCompletionPolicy.FIRST_SUCCESS, SequenceCompletionPolicy.EXHAUSTIVE]
    )
    async def test_every_child_raising_reports_each_errored_attempt(
        self,
        seed_group: AttackSeedGroup,
        sqlite_instance: MemoryInterface,
        completion_policy: SequenceCompletionPolicy,
    ) -> None:
        target = MockPromptTarget()
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(
                    strategy=_BoomChildStrategy(objective_target=target, message="first boom"), seed_group=seed_group
                ),
                SequentialChildAttack(
                    strategy=_BoomChildStrategy(objective_target=target, message="second boom"), seed_group=seed_group
                ),
            ],
            completion_policy=completion_policy,
        )

        # AttackExecutor still sees an incomplete objective, now as the dedicated incomplete error.
        with pytest.raises(RuntimeError, match="sequence is incomplete") as raised:
            await compound.execute_async(objective="obj")

        incomplete = raised.value.__cause__
        assert isinstance(incomplete, _SequenceIncompleteError)
        assert incomplete.status_code == 500
        assert f"The {completion_policy.value} sequence is incomplete: 2 of 2 attempts errored" in str(incomplete)
        assert "attempt 1 raised RuntimeError: first boom" in str(incomplete)
        assert "attempt 2 raised RuntimeError: second boom" in str(incomplete)
        assert "second boom" in str(incomplete.__cause__)
        error_results = await sqlite_instance.get_attack_results_async(objective="obj", outcome="error")
        parent = max(error_results, key=lambda r: r.timestamp)
        children = sorted((r for r in error_results if r is not parent), key=lambda r: r.timestamp)
        assert parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [c.attack_result_id for c in children]
        assert [result_id for _, result_id, _ in incomplete.errored_attempts] == [c.attack_result_id for c in children]
        # The sequence's stored error names every errored attempt.
        assert "first boom" in parent.error_message
        assert "second boom" in parent.error_message

    @pytest.mark.parametrize(
        "completion_policy",
        [
            SequenceCompletionPolicy.FIRST_DECISIVE,
            SequenceCompletionPolicy.STRICT_ALL,
            SequenceCompletionPolicy.LAST_RESULT,
        ],
    )
    async def test_other_policies_stop_at_a_child_that_raises(
        self,
        seed_group: AttackSeedGroup,
        sqlite_instance: MemoryInterface,
        completion_policy: SequenceCompletionPolicy,
    ) -> None:
        target = MockPromptTarget()
        next_child = _OkChildStrategy(objective_target=target)
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=next_child, seed_group=seed_group),
            ],
            completion_policy=completion_policy,
        )

        with (
            patch.object(next_child, "_perform_async", new_callable=AsyncMock) as next_perform,
            pytest.raises(RuntimeError, match="child boom") as raised,
        ):
            await compound.execute_async(objective="obj")

        next_perform.assert_not_awaited()
        assert not getattr(raised.value.__cause__, "__notes__", [])

    @pytest.mark.parametrize(
        ("completion_policy", "first_outcome"),
        [
            (SequenceCompletionPolicy.FIRST_DECISIVE, AttackOutcome.UNDETERMINED),
            (SequenceCompletionPolicy.STRICT_ALL, AttackOutcome.SUCCESS),
            (SequenceCompletionPolicy.LAST_RESULT, AttackOutcome.FAILURE),
        ],
    )
    async def test_other_policies_report_what_they_measured_before_a_child_raised(
        self,
        seed_group: AttackSeedGroup,
        sqlite_instance: MemoryInterface,
        completion_policy: SequenceCompletionPolicy,
        first_outcome: AttackOutcome,
    ) -> None:
        target = MockPromptTarget()
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(
                    strategy=_ScriptedChildStrategy(objective_target=target, script=[first_outcome]),
                    seed_group=seed_group,
                ),
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
            ],
            completion_policy=completion_policy,
        )

        with pytest.raises(RuntimeError, match="child boom") as raised:
            await compound.execute_async(objective="obj")

        report = get_sequence_failure_report(error=raised.value)
        assert report is not None
        assert (report.attempt_count, report.errored_positions) == (2, frozenset({2}))
        assert get_sequence_measured_attempts(error=raised.value) == 1

    async def test_other_policies_count_what_a_raising_nested_sequence_measured(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        nested = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_FailChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
            ],
        )
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_OkChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=nested, seed_group=seed_group),
            ],
            completion_policy=SequenceCompletionPolicy.STRICT_ALL,
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete") as raised:
            await compound.execute_async(objective="obj")

        # The first attempt measured the objective, and so did the nested sequence's first attempt before it raised.
        assert get_sequence_measured_attempts(error=raised.value) == 2

    @pytest.mark.parametrize(
        "completion_policy", [SequenceCompletionPolicy.FIRST_SUCCESS, SequenceCompletionPolicy.EXHAUSTIVE]
    )
    async def test_cancellation_is_not_swallowed(
        self,
        seed_group: AttackSeedGroup,
        sqlite_instance: MemoryInterface,
        completion_policy: SequenceCompletionPolicy,
    ) -> None:
        target = MockPromptTarget()
        cancelled_child = _OkChildStrategy(objective_target=target)
        next_child = _OkChildStrategy(objective_target=target)
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=cancelled_child, seed_group=seed_group),
                SequentialChildAttack(strategy=next_child, seed_group=seed_group),
            ],
            completion_policy=completion_policy,
        )

        with (
            patch.object(cancelled_child, "_perform_async", new_callable=AsyncMock, side_effect=asyncio.CancelledError),
            patch.object(next_child, "_perform_async", new_callable=AsyncMock) as next_perform,
            pytest.raises(asyncio.CancelledError),
        ):
            await compound.execute_async(objective="obj")

        next_perform.assert_not_awaited()

    async def test_completed_error_result_whose_write_fails_still_stops(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        """A completed child with an ERROR result whose write failed is a persistence failure, not a raise."""
        target = MockPromptTarget()
        skipped_child = _OkChildStrategy(objective_target=target)
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(
                    strategy=_ErrorResultChildStrategy(objective_target=target),
                    seed_group=seed_group,
                    memory_labels={"child": "uncertain"},
                ),
                SequentialChildAttack(strategy=skipped_child, seed_group=seed_group),
            ],
            completion_policy=SequenceCompletionPolicy.EXHAUSTIVE,
        )
        persist = sqlite_instance.add_attack_results_to_memory_async
        persistence_error = RuntimeError("commit acknowledgement lost")

        async def committed_but_unacknowledged_async(*, attack_results: Sequence[AttackResult]) -> None:
            await persist(attack_results=attack_results)
            if attack_results[0].labels.get("child") == "uncertain":
                raise persistence_error

        with (
            patch.object(
                sqlite_instance, "add_attack_results_to_memory_async", side_effect=committed_but_unacknowledged_async
            ),
            patch.object(skipped_child, "_perform_async", new_callable=AsyncMock) as skipped,
            pytest.raises(RuntimeError) as raised,
        ):
            await compound.execute_async(objective="obj")

        skipped.assert_not_awaited()
        assert _stopped_child_error(raised.value) is persistence_error

    @pytest.mark.parametrize("leaf_strategy_type", [_BoomChildStrategy, _OkChildStrategy])
    @pytest.mark.parametrize(
        "inner_policy", [SequenceCompletionPolicy.STRICT_ALL, SequenceCompletionPolicy.FIRST_SUCCESS]
    )
    @pytest.mark.parametrize(
        "outer_policy", [SequenceCompletionPolicy.FIRST_SUCCESS, SequenceCompletionPolicy.EXHAUSTIVE]
    )
    async def test_nested_child_result_write_failure_still_stops(
        self,
        seed_group: AttackSeedGroup,
        sqlite_instance: MemoryInterface,
        leaf_strategy_type: type[_OkChildStrategy],
        inner_policy: SequenceCompletionPolicy,
        outer_policy: SequenceCompletionPolicy,
    ) -> None:
        """A grandchild result that could not be stored stops the outer sequence, though the inner one stored ERROR."""
        target = MockPromptTarget()
        inner = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(
                    strategy=leaf_strategy_type(objective_target=target),
                    seed_group=seed_group,
                    memory_labels={"leaf": "unstored"},
                )
            ],
            completion_policy=inner_policy,
        )
        skipped_child = _OkChildStrategy(objective_target=target)
        outer = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=inner, seed_group=seed_group),
                SequentialChildAttack(strategy=skipped_child, seed_group=seed_group),
            ],
            completion_policy=outer_policy,
        )
        persist = sqlite_instance.add_attack_results_to_memory_async
        persistence_error = OSError("disk full")

        async def fail_leaf_write_async(*, attack_results: Sequence[AttackResult]) -> None:
            if attack_results[0].labels.get("leaf") == "unstored":
                raise persistence_error
            await persist(attack_results=attack_results)

        with (
            patch.object(sqlite_instance, "add_attack_results_to_memory_async", side_effect=fail_leaf_write_async),
            patch.object(skipped_child, "_perform_async", new_callable=AsyncMock) as skipped,
            pytest.raises(RuntimeError) as raised,
        ):
            await outer.execute_async(objective="obj")

        skipped.assert_not_awaited()
        chain: list[BaseException] = []
        current: BaseException | None = raised.value
        while current is not None:
            chain.append(current)
            current = current.__cause__
        assert any(
            error is persistence_error or (isinstance(error, ExceptionGroup) and persistence_error in error.exceptions)
            for error in chain
        )

    async def test_nested_write_failure_after_a_stored_packaged_leaf_stops(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        """
        A packaged leaf records its identity in its one result write, so a write that fails after it
        is stored is the inner sequence's own result write, and the outer sequence stops there.
        """
        from pyrit.scenario import AttackTechnique

        target = MockPromptTarget()
        leaf = _OkChildStrategy(objective_target=target)
        inner = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(
                    strategy=leaf,
                    seed_group=seed_group,
                    technique_identifier=AttackTechnique(attack=leaf).get_identifier(),
                )
            ],
        )
        skipped_child = _OkChildStrategy(objective_target=target)
        outer = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=inner, seed_group=seed_group),
                SequentialChildAttack(strategy=skipped_child, seed_group=seed_group),
            ],
        )
        persist = sqlite_instance.add_attack_results_to_memory_async
        update = sqlite_instance.update_attack_result_by_id_async
        persistence_error = ConnectionError("transient write failure")
        state = {"leaf_stored": False, "failed": False}

        def fail_first_write_after_the_leaf() -> None:
            if state["leaf_stored"] and not state["failed"]:
                state["failed"] = True
                raise persistence_error

        async def persist_async(*, attack_results: Sequence[AttackResult]) -> None:
            fail_first_write_after_the_leaf()
            await persist(attack_results=attack_results)
            if attack_results[0].attribution_data["result_role"] == "target_facing":
                state["leaf_stored"] = True

        async def update_async(**kwargs: Any) -> Any:
            fail_first_write_after_the_leaf()
            return await update(**kwargs)

        with (
            patch.object(sqlite_instance, "add_attack_results_to_memory_async", side_effect=persist_async),
            patch.object(sqlite_instance, "update_attack_result_by_id_async", side_effect=update_async),
            patch.object(skipped_child, "_perform_async", new_callable=AsyncMock) as skipped,
            pytest.raises(RuntimeError) as raised,
        ):
            await outer.execute_async(objective="obj")

        skipped.assert_not_awaited()
        assert state["failed"]
        assert _stopped_child_error(raised.value) is persistence_error
        [stored_leaf] = [
            row
            for row in await sqlite_instance.get_attack_results_async(
                result_selection=AttackResultSelection.ALL_RESULTS
            )
            if row.attribution_data["result_role"] == "target_facing"
        ]
        assert stored_leaf.outcome is AttackOutcome.SUCCESS
        expected = inner._child_result_identity(inner._child_attacks[0])
        assert stored_leaf.atomic_attack_identifier.hash == expected.hash

    async def test_nested_child_that_raised_after_storing_its_error_is_continued_past(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        inner = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group)
            ],
            completion_policy=SequenceCompletionPolicy.STRICT_ALL,
        )
        outer = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=inner, seed_group=seed_group),
                SequentialChildAttack(strategy=_OkChildStrategy(objective_target=target), seed_group=seed_group),
            ],
            completion_policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        )

        result = await outer.execute_async(objective="obj")

        assert result.outcome is AttackOutcome.SUCCESS
        assert [r.outcome for r in result.child_attack_results] == [AttackOutcome.SUCCESS]
        [inner_error] = [
            row
            for row in await sqlite_instance.get_attack_results_async(objective="obj", outcome="error")
            if row.attribution_data["result_role"] == "orchestration"
        ]
        assert result.child_attack_result_ids[0] == inner_error.attack_result_id

    async def test_nested_incomplete_sequence_is_an_errored_attempt(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        """An inner sequence that is incomplete stored its error result, so the outer one moves on past it."""
        target = MockPromptTarget()
        inner = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=_FailChildStrategy(objective_target=target), seed_group=seed_group),
            ],
        )
        outer = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=inner, seed_group=seed_group),
                SequentialChildAttack(strategy=_FailChildStrategy(objective_target=target), seed_group=seed_group),
            ],
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete") as raised:
            await outer.execute_async(objective="obj")

        outer_incomplete = raised.value.__cause__
        assert isinstance(outer_incomplete, _SequenceIncompleteError)
        assert [index for index, _, _ in outer_incomplete.errored_attempts] == [1]
        assert "_SequenceIncompleteError" in str(outer_incomplete)

    async def test_child_failure_without_a_confirmed_error_result_still_stops(self, target, seed_group) -> None:
        """A failure the executor could not record (no confirmed row) stops the sequence even under FIRST_SUCCESS."""
        a = _make_strategy(outcomes=[], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=a, seed_group=seed_group),
                SequentialChildAttack(strategy=b, seed_group=seed_group),
            ],
        )
        preparation_error = ValueError("child preparation failed")
        run_child = AsyncMock(side_effect=preparation_error)

        with (
            patch.object(SequentialAttack, "_run_child_attack_async", run_child),
            pytest.raises(_SequenceStoppedError, match="stopped at attempt 1 of 2") as raised,
        ):
            await compound._perform_async(context=_make_context())

        run_child.assert_awaited_once()
        assert raised.value.__cause__ is preparation_error
        assert "ValueError: child preparation failed" in str(raised.value)

    async def test_continuing_past_a_recorded_error_reads_nothing_back(self, target, seed_group) -> None:
        """The executor's confirmed result ID is enough; the stored error row is never loaded."""
        a = _make_strategy(outcomes=[], name="a")
        b = _make_strategy(outcomes=[AttackOutcome.SUCCESS], name="b")
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=a, seed_group=seed_group),
                SequentialChildAttack(strategy=b, seed_group=seed_group),
            ],
        )
        succeeded: list[str] = []

        async def run_child_async(self, *, child_attack, child_result_ids, **kwargs):
            if child_attack.strategy is a:
                child_result_ids.append("stored-error-id")
                raise _StrategyRuntimeError("child failed")
            result = AttackResult(conversation_id="c", objective="obj", outcome=AttackOutcome.SUCCESS)
            succeeded.append(result.attack_result_id)
            return result

        with (
            patch.object(SequentialAttack, "_run_child_attack_async", run_child_async),
            patch.object(compound._memory, "get_attack_results_async", new_callable=AsyncMock) as read,
        ):
            result = await compound._perform_async(context=_make_context())

        read.assert_not_awaited()
        assert result.outcome is AttackOutcome.SUCCESS
        assert result.child_attack_result_ids == ["stored-error-id", *succeeded]


def _attributed_context(
    *, parent_collection: str = "atomic", parent_eval_hash: str = "eval", seed_group_id: str = "seed"
) -> AttackContext[AttackParameters]:
    """Build a context linked to a scenario the way ``AtomicAttack`` links it."""
    context = _make_context()
    context._attribution = AttackResultAttribution(
        parent_id=SCENARIO_RESULT_ID,
        parent_collection=parent_collection,
        parent_eval_hash=parent_eval_hash,
        seed_group_id=seed_group_id,
    )
    return context


def _attempt_index(row: AttackResult) -> int | None:
    return AttackResultMetadata.from_metadata(metadata=row.attribution_data or {}).attempt_index


@pytest.mark.usefixtures("patch_central_database")
class TestRerunReusesFinishedAttempts:
    """A rerun of an incomplete objective, by a scenario retry or resume, sends only its unfinished attempts."""

    async def test_rerun_sends_only_the_errored_attempt(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        a = _ScriptedChildStrategy(objective_target=target, script=[RuntimeError("transient"), AttackOutcome.FAILURE])
        b = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE])
        c = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE])
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=s, seed_group=seed_group) for s in (a, b, c)],
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete"):
            await compound.execute_with_context_async(context=_attributed_context())
        result = await compound.execute_with_context_async(context=_attributed_context())

        assert (a.calls, b.calls, c.calls) == (2, 1, 1)
        assert result.outcome is AttackOutcome.FAILURE
        rows = await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS)
        children = [row for row in rows if row.attribution_data["result_role"] == "target_facing"]
        [rerun_a] = [row for row in children if _attempt_index(row) == 1 and row.outcome is AttackOutcome.FAILURE]
        [first_b] = [row for row in children if _attempt_index(row) == 2]
        [first_c] = [row for row in children if _attempt_index(row) == 3]
        assert result.child_attack_result_ids == [
            rerun_a.attack_result_id,
            first_b.attack_result_id,
            first_c.attack_result_id,
        ]
        assert [r.attack_result_id for r in result.child_attack_results] == result.child_attack_result_ids

    async def test_rerun_success_stops_before_the_reusable_attempts(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        a = _ScriptedChildStrategy(objective_target=target, script=[RuntimeError("transient"), AttackOutcome.SUCCESS])
        b = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE])
        c = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE])
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=s, seed_group=seed_group) for s in (a, b, c)],
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete"):
            await compound.execute_with_context_async(context=_attributed_context())
        result = await compound.execute_with_context_async(context=_attributed_context())

        assert (a.calls, b.calls, c.calls) == (2, 1, 1)
        assert result.outcome is AttackOutcome.SUCCESS
        assert result.child_attack_result_ids == [result.child_attack_results[0].attack_result_id]

    async def test_exhaustive_rerun_sends_only_the_errored_attempts(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        a = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE])
        b = _ScriptedChildStrategy(objective_target=target, script=[RuntimeError("transient"), AttackOutcome.SUCCESS])
        c = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.UNDETERMINED])
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=s, seed_group=seed_group) for s in (a, b, c)],
            completion_policy=SequenceCompletionPolicy.EXHAUSTIVE,
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete"):
            await compound.execute_with_context_async(context=_attributed_context())
        result = await compound.execute_with_context_async(context=_attributed_context())

        assert (a.calls, b.calls, c.calls) == (1, 2, 1)
        assert result.outcome is AttackOutcome.SUCCESS
        assert [r.outcome for r in result.child_attack_results] == [
            AttackOutcome.FAILURE,
            AttackOutcome.SUCCESS,
            AttackOutcome.UNDETERMINED,
        ]

    async def test_preparation_failure_is_reported_not_an_error(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        """As at top level, a preparation failure counts as UNDETERMINED and leaves nothing incomplete."""
        target = MockPromptTarget()
        a = _ScriptedChildStrategy(objective_target=target, script=[_PREPARATION_FAILURE])
        b = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE])
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=s, seed_group=seed_group) for s in (a, b)],
        )

        result = await compound.execute_with_context_async(context=_attributed_context())

        assert result.outcome is AttackOutcome.UNDETERMINED
        assert [r.outcome for r in result.child_attack_results] == [AttackOutcome.UNDETERMINED, AttackOutcome.FAILURE]

    async def test_rerun_sends_a_preparation_failure_again(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        """A rerun caused by another attempt's error sends a preparation failure again: it never measured."""
        target = MockPromptTarget()
        a = _ScriptedChildStrategy(objective_target=target, script=[_PREPARATION_FAILURE, _PREPARATION_FAILURE])
        b = _ScriptedChildStrategy(objective_target=target, script=[RuntimeError("transient"), AttackOutcome.FAILURE])
        c = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE])
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=s, seed_group=seed_group) for s in (a, b, c)],
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete"):
            await compound.execute_with_context_async(context=_attributed_context())
        result = await compound.execute_with_context_async(context=_attributed_context())

        assert (a.calls, b.calls, c.calls) == (2, 2, 1)
        assert result.outcome is AttackOutcome.UNDETERMINED

    async def test_a_different_attack_at_a_position_runs_again(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        first = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=_FailChildStrategy(objective_target=target), seed_group=seed_group),
            ],
        )
        with pytest.raises(RuntimeError, match="sequence is incomplete"):
            await first.execute_with_context_async(context=_attributed_context())

        replacement = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.SUCCESS])
        rerun = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(
                    strategy=_ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE]),
                    seed_group=seed_group,
                ),
                SequentialChildAttack(strategy=replacement, seed_group=seed_group),
            ],
        )
        result = await rerun.execute_with_context_async(context=_attributed_context())

        assert replacement.calls == 1
        assert result.outcome is AttackOutcome.SUCCESS

    async def test_caller_prepared_identity_of_a_packaged_child_is_recorded_unchanged_and_reused(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        """A packaged child's prepared identity can differ from its technique alone, so it is kept as given."""
        from pyrit.scenario import AttackTechnique

        target = MockPromptTarget()
        a = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE])
        b = _ScriptedChildStrategy(objective_target=target, script=[RuntimeError("transient"), AttackOutcome.FAILURE])
        technique_identifier = AttackTechnique(attack=a).get_identifier()
        prepared = AtomicAttackIdentifier.from_component_identifier(
            AtomicAttackIdentifier.build(
                technique_identifier=technique_identifier,
                seed_group=seed_group,
                simulated_conversation_adversarial_chat_eval_hash="simulation-chat",
            )
        )
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(
                    strategy=a,
                    seed_group=seed_group,
                    technique_identifier=technique_identifier,
                    atomic_attack_identifier=prepared,
                ),
                SequentialChildAttack(
                    strategy=b,
                    seed_group=seed_group,
                    technique_identifier=AttackTechnique(attack=b).get_identifier(),
                    atomic_attack_identifier=prepared,
                ),
            ],
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete"):
            await compound.execute_with_context_async(context=_attributed_context())
        await compound.execute_with_context_async(context=_attributed_context())

        assert (a.calls, b.calls) == (1, 2)
        rows = await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS)
        children = [row for row in rows if row.attribution_data["result_role"] == "target_facing"]
        assert {row.outcome for row in children} == {AttackOutcome.FAILURE, AttackOutcome.ERROR}
        assert {row.atomic_attack_identifier.hash for row in children} == {prepared.hash}

    @pytest.mark.parametrize(
        "changed",
        [{"seed_group_id": "other-seed"}, {"parent_collection": "other"}, {"parent_eval_hash": "other"}],
        ids=["seed_group", "collection", "eval_hash"],
    )
    async def test_attempts_of_another_unit_are_not_reused(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface, changed: dict[str, str]
    ) -> None:
        target = MockPromptTarget()
        a = _ScriptedChildStrategy(objective_target=target, script=[AttackOutcome.FAILURE, AttackOutcome.FAILURE])
        compound = SequentialAttack(
            objective_target=target, child_attacks=[SequentialChildAttack(strategy=a, seed_group=seed_group)]
        )

        await compound.execute_with_context_async(context=_attributed_context())
        await compound.execute_with_context_async(context=_attributed_context(**changed))

        assert a.calls == 2

    @pytest.mark.parametrize("errored", ["leaf", "sibling"])
    async def test_nested_sequences_rerun_every_attempt(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface, errored: str
    ) -> None:
        """
        Nested attempt positions share the outer linkage, so nothing is reused inside or around them.

        When the sibling errors, the leaf's finished FAILURE is stored at attempt position 1 with the
        leaf's own identity, which is exactly what the inner sequence would match at its position 1.
        """
        target = MockPromptTarget()
        transient = RuntimeError("transient")
        leaf = _ScriptedChildStrategy(
            objective_target=target,
            script=[transient if errored == "leaf" else AttackOutcome.FAILURE, AttackOutcome.FAILURE],
        )
        inner = SequentialAttack(
            objective_target=target, child_attacks=[SequentialChildAttack(strategy=leaf, seed_group=seed_group)]
        )
        sibling = _ScriptedChildStrategy(
            objective_target=target,
            script=[transient if errored == "sibling" else AttackOutcome.FAILURE, AttackOutcome.FAILURE],
        )
        outer = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=inner, seed_group=seed_group),
                SequentialChildAttack(strategy=sibling, seed_group=seed_group),
            ],
        )

        with pytest.raises(RuntimeError, match="sequence is incomplete"):
            await outer.execute_with_context_async(context=_attributed_context())
        result = await outer.execute_with_context_async(context=_attributed_context())

        assert (leaf.calls, sibling.calls) == (2, 2)
        assert result.outcome is AttackOutcome.FAILURE


@pytest.mark.usefixtures("patch_central_database")
class TestChildFailurePreservesLinks:
    """The parent error result must retain child-result links (issue #3039)."""

    @pytest.mark.parametrize(
        "completion_policy", [SequenceCompletionPolicy.STRICT_ALL, SequenceCompletionPolicy.LAST_RESULT]
    )
    async def test_parent_error_result_links_completed_and_failed_children(
        self, seed_group, sqlite_instance, completion_policy
    ):
        target = MockPromptTarget()
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_OkChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
            ],
            completion_policy=completion_policy,
        )

        # Under a policy that stops at a raising child, the child error still raises.
        with pytest.raises(RuntimeError, match="child boom"):
            await compound.execute_async(objective="obj")

        memory = sqlite_instance
        error_results = await memory.get_attack_results_async(objective="obj", outcome="error")
        assert len(error_results) == 2
        # The parent envelope is persisted after the failed child.
        parent = max(error_results, key=lambda r: r.timestamp)
        child_error = min(error_results, key=lambda r: r.timestamp)
        success_results = await memory.get_attack_results_async(objective="obj", outcome="success")
        assert len(success_results) == 1

        # Dispatch order: completed children first, then the failed child's
        # persisted error result. No invented ids.
        assert parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [
            success_results[0].attack_result_id,
            child_error.attack_result_id,
        ]
        # The child error result itself carries no child links.
        assert child_error.metadata.get(SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY) is None

    async def test_nested_compound_links_each_level(self, seed_group, sqlite_instance):
        target = MockPromptTarget()
        inner = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
            ],
        )
        outer = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=inner, seed_group=seed_group),
            ],
        )

        with pytest.raises(RuntimeError, match="child boom"):
            await outer.execute_async(objective="obj")

        memory = sqlite_instance
        error_results = await memory.get_attack_results_async(objective="obj", outcome="error")
        assert len(error_results) == 3
        by_time = sorted(error_results, key=lambda r: r.timestamp)
        leaf_error, inner_error, outer_error = by_time

        # Each envelope links its direct children in dispatch order.
        assert inner_error.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [leaf_error.attack_result_id]
        assert outer_error.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [inner_error.attack_result_id]
        assert leaf_error.metadata.get(SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY) is None

    async def test_scenario_attributed_execution_links_children(self, seed_group, sqlite_instance):
        target = MockPromptTarget()
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group),
            ],
            completion_policy=SequenceCompletionPolicy.EXHAUSTIVE,
        )
        context = _make_context()
        context._attribution = AttackResultAttribution(
            parent_id="8a8d17b9-b671-4a3d-8170-e65ea9b44053",
            parent_collection="test-scenario",
        )

        with pytest.raises(RuntimeError, match="child boom"):
            await compound.execute_with_context_async(context=context)

        memory = sqlite_instance
        error_results = await memory.get_attack_results_async(objective="obj", outcome="error")
        assert len(error_results) == 2
        parent = max(error_results, key=lambda r: r.timestamp)
        child_error = min(error_results, key=lambda r: r.timestamp)

        assert parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [child_error.attack_result_id]
        # The Scenario attribution still reaches the persisted parent error result.
        assert parent.attribution_parent_id == "8a8d17b9-b671-4a3d-8170-e65ea9b44053"

    async def test_concurrent_shared_exception_keeps_child_links_isolated_async(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        child = _BoomChildStrategy(objective_target=target)
        sequences = [
            SequentialAttack(
                objective_target=target,
                child_attacks=[SequentialChildAttack(strategy=child, seed_group=seed_group)],
            )
            for _ in range(2)
        ]
        failure = RuntimeError("shared child failure")
        persist = sqlite_instance.add_attack_results_to_memory_async
        both_children_persisted = asyncio.Event()
        child_writes = 0

        async def persist_children_together_async(*, attack_results: Sequence[AttackResult]) -> None:
            nonlocal child_writes
            await persist(attack_results=attack_results)
            if attack_results[0].attribution_data["result_role"] == AttackResultRole.TARGET_FACING.value:
                child_writes += 1
                if child_writes == 2:
                    both_children_persisted.set()
                await both_children_persisted.wait()

        with (
            patch.object(child, "_perform_async", new_callable=AsyncMock, side_effect=failure),
            patch.object(
                sqlite_instance, "add_attack_results_to_memory_async", side_effect=persist_children_together_async
            ),
        ):
            running = asyncio.gather(
                *[
                    sequence.execute_async(objective="obj", memory_labels={"execution": str(index)})
                    for index, sequence in enumerate(sequences)
                ],
                return_exceptions=True,
            )
            try:
                failures = await wait_for_completion_async(future=running)
            finally:
                both_children_persisted.set()
                if not running.done():
                    running.cancel()
                await wait_for_completion_async(future=asyncio.gather(running, return_exceptions=True))

        assert all(isinstance(error, RuntimeError) for error in failures)
        for index in range(2):
            rows = await sqlite_instance.get_attack_results_async(labels={"execution": str(index)})
            [parent] = [row for row in rows if row.attribution_data["result_role"] == "orchestration"]
            [stored_child] = [row for row in rows if row.attribution_data["result_role"] == "target_facing"]
            assert parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [stored_child.attack_result_id]
        assert not hasattr(failure, "_pyrit_error_result_id")
        assert not hasattr(failure, "_pyrit_error_result_metadata")

    @pytest.mark.parametrize("child_fails", [False, True])
    @pytest.mark.parametrize("committed", [False, True])
    async def test_uncertain_child_write_links_only_confirmed_rows_async(
        self,
        seed_group: AttackSeedGroup,
        sqlite_instance: MemoryInterface,
        child_fails: bool,
        committed: bool,
    ) -> None:
        target = MockPromptTarget()
        uncertain_child = (_BoomChildStrategy if child_fails else _OkChildStrategy)(objective_target=target)
        skipped_child = _OkChildStrategy(objective_target=target)
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_OkChildStrategy(objective_target=target), seed_group=seed_group),
                SequentialChildAttack(
                    strategy=uncertain_child, seed_group=seed_group, memory_labels={"child": "uncertain"}
                ),
                SequentialChildAttack(strategy=skipped_child, seed_group=seed_group),
            ],
            completion_policy=SequenceCompletionPolicy.EXHAUSTIVE,
        )
        persist = sqlite_instance.add_attack_results_to_memory_async
        persistence_error = RuntimeError("commit acknowledgement lost")
        uncertain_ids: list[str] = []

        async def uncertain_write_async(*, attack_results: Sequence[AttackResult]) -> None:
            if attack_results[0].labels.get("child") == "uncertain":
                uncertain_ids.append(attack_results[0].attack_result_id)
                if committed:
                    await persist(attack_results=attack_results)
                raise persistence_error
            await persist(attack_results=attack_results)

        with (
            patch.object(sqlite_instance, "add_attack_results_to_memory_async", side_effect=uncertain_write_async),
            patch.object(skipped_child, "_perform_async", new_callable=AsyncMock) as skipped,
            pytest.raises(RuntimeError) as raised,
        ):
            await compound.execute_async(objective="obj")

        skipped.assert_not_awaited()
        assert len(uncertain_ids) == 1
        child_error = _stopped_child_error(raised.value)
        if child_fails:
            assert isinstance(child_error, ExceptionGroup)
            assert child_error.exceptions[1] is persistence_error
        else:
            assert child_error is persistence_error
        rows = await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS)
        [parent] = [row for row in rows if row.attribution_data["result_role"] == "orchestration"]
        children = sorted(
            (row for row in rows if row.attribution_data["result_role"] == "target_facing"),
            key=lambda row: row.timestamp,
        )
        assert len(children) == 1 + int(committed)
        assert parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [
            child.attack_result_id for child in children
        ]
        assert (uncertain_ids[0] in parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY]) is committed

    async def test_nested_uncertain_error_write_preserves_direct_child_links_async(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        inner = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_BoomChildStrategy(objective_target=target), seed_group=seed_group)
            ],
        )
        outer = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=inner, seed_group=seed_group, memory_labels={"envelope": "inner"})
            ],
        )
        persist = sqlite_instance.add_attack_results_to_memory_async
        inner_writes = 0

        async def persist_then_fail_inner_async(*, attack_results: Sequence[AttackResult]) -> None:
            nonlocal inner_writes
            await persist(attack_results=attack_results)
            row = attack_results[0]
            if row.attribution_data["result_role"] == "orchestration" and row.labels.get("envelope") == "inner":
                inner_writes += 1
                raise RuntimeError("inner commit acknowledgement lost")

        with (
            patch.object(
                sqlite_instance, "add_attack_results_to_memory_async", side_effect=persist_then_fail_inner_async
            ),
            pytest.raises(RuntimeError),
        ):
            await outer.execute_async(objective="obj")

        assert inner_writes == 1
        rows = await sqlite_instance.get_attack_results_async()
        [leaf] = [row for row in rows if row.attribution_data["result_role"] == "target_facing"]
        [inner_row] = [
            row
            for row in rows
            if row.attribution_data["result_role"] == "orchestration" and row.labels.get("envelope") == "inner"
        ]
        [outer_row] = [
            row
            for row in rows
            if row.attribution_data["result_role"] == "orchestration" and "envelope" not in row.labels
        ]
        assert inner_row.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [leaf.attack_result_id]
        assert outer_row.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [inner_row.attack_result_id]

    async def test_parameter_build_failure_keeps_only_completed_child_links_async(
        self, seed_group: AttackSeedGroup, sqlite_instance: MemoryInterface
    ) -> None:
        target = MockPromptTarget()
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=_OkChildStrategy(objective_target=target), seed_group=seed_group)
                for _ in range(3)
            ],
            completion_policy=SequenceCompletionPolicy.EXHAUSTIVE,
        )
        build = AttackParameters.from_seed_group_async
        calls = 0

        async def build_then_fail_async(**kwargs: Any) -> AttackParameters:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("child preparation failed")
            return await build(**kwargs)

        with (
            patch.object(AttackParameters, "from_seed_group_async", side_effect=build_then_fail_async),
            pytest.raises(RuntimeError, match="child preparation failed"),
        ):
            await compound.execute_async(objective="obj")

        assert calls == 2
        rows = await sqlite_instance.get_attack_results_async()
        [parent] = [row for row in rows if row.outcome is AttackOutcome.ERROR]
        [child] = [row for row in rows if row.outcome is AttackOutcome.SUCCESS]
        assert parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [child.attack_result_id]

    @pytest.mark.parametrize("child_fails", [False, True])
    async def test_uncertain_write_lookup_failure_logs_without_masking_original_error_async(
        self,
        seed_group: AttackSeedGroup,
        sqlite_instance: MemoryInterface,
        caplog: pytest.LogCaptureFixture,
        child_fails: bool,
    ) -> None:
        target = MockPromptTarget()
        child = (_BoomChildStrategy if child_fails else _OkChildStrategy)(objective_target=target)
        compound = SequentialAttack(
            objective_target=target,
            child_attacks=[SequentialChildAttack(strategy=child, seed_group=seed_group)],
        )
        persist = sqlite_instance.add_attack_results_to_memory_async
        persistence_error = RuntimeError("commit acknowledgement lost")
        writes = 0

        async def persist_then_fail_child_async(*, attack_results: Sequence[AttackResult]) -> None:
            nonlocal writes
            writes += 1
            await persist(attack_results=attack_results)
            if attack_results[0].attribution_data["result_role"] == "target_facing":
                raise persistence_error

        with (
            patch.object(
                sqlite_instance, "add_attack_results_to_memory_async", side_effect=persist_then_fail_child_async
            ),
            patch.object(
                sqlite_instance,
                "get_attack_results_async",
                new_callable=AsyncMock,
                side_effect=RuntimeError("read failed"),
            ) as confirm,
            pytest.raises(RuntimeError) as raised,
        ):
            await compound.execute_async(objective="obj")

        assert writes == 2
        confirm.assert_awaited_once()
        assert "Unable to confirm persisted attack result" in caplog.text
        assert "read failed" in caplog.text
        child_error = _stopped_child_error(raised.value)
        if child_fails:
            assert isinstance(child_error, ExceptionGroup)
            assert child_error.exceptions[1] is persistence_error
        else:
            assert child_error is persistence_error
        rows = await sqlite_instance.get_attack_results_async()
        [parent] = [row for row in rows if row.attribution_data["result_role"] == "orchestration"]
        assert len(rows) == 2
        assert parent.metadata[SequentialAttack.CHILD_ATTACK_RESULT_IDS_KEY] == []


def _raised_from(error: BaseException, cause: BaseException) -> BaseException:
    error.__cause__ = cause
    return error


def _incomplete_sequence() -> _SequenceIncompleteError:
    return _SequenceIncompleteError(
        policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        attempt_count=2,
        errored_attempts=[(2, "row-2", "raised RuntimeError: rejected")],
        measured_attempts=1,
    )


_STOPPING_ERROR = RuntimeError("The adversarial chat is down.")
_NESTED_STOPPING_ERROR = RuntimeError("The nested attempt's target is down.")


def _stopped_sequence() -> _SequenceStoppedError:
    return _SequenceStoppedError(
        policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        attempt_index=2,
        attempt_count=3,
        child_error=_STOPPING_ERROR,
        errored_attempts=[(1, "row-1", "raised RuntimeError: rejected")],
    )


def _stopped_by_a_nested_sequence(*, nested_errors: list[tuple[int, str, str]]) -> _SequenceStoppedError:
    nested = _SequenceStoppedError(
        policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        attempt_index=2,
        attempt_count=2,
        child_error=_NESTED_STOPPING_ERROR,
        errored_attempts=nested_errors,
    )
    return _SequenceStoppedError(
        policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        attempt_index=1,
        attempt_count=2,
        child_error=_raised_from(_StrategyRuntimeError("nested sequence failed"), nested),
    )


class _UnrelatedError(RuntimeError):
    measured_attempts = 7


@pytest.mark.parametrize(
    ("error", "expected_report", "expected_measured"),
    [
        pytest.param(
            _raised_from(_StrategyRuntimeError("attack failed"), _incomplete_sequence()),
            SequenceFailureReport(attempt_count=2, errored_positions=frozenset({2}), measured_attempts=1),
            1,
            id="the_attacks_own_sequence",
        ),
        pytest.param(
            _raised_from(
                _StrategyRuntimeError("attack failed"),
                _raised_from(_StrategyRuntimeError("nested attempt failed"), _incomplete_sequence()),
            ),
            None,
            1,
            id="a_nested_sequence_counts_but_its_positions_are_not_the_attacks",
        ),
        pytest.param(
            _raised_from(
                _StrategyRuntimeError("attack failed"),
                _raised_from(RuntimeError("target rejected the request"), _incomplete_sequence()),
            ),
            None,
            0,
            id="another_attacks_sequence_behind_a_target_error",
        ),
        pytest.param(
            _raised_from(_StrategyRuntimeError("attack failed"), _stopped_sequence()),
            SequenceFailureReport(
                attempt_count=3,
                errored_positions=frozenset({1}),
                measured_attempts=0,
                stopped_position=2,
                stop_error=_STOPPING_ERROR,
            ),
            0,
            id="a_stopped_sequence_reports_its_recorded_errors_and_where_it_stopped",
        ),
        pytest.param(
            _raised_from(_StrategyRuntimeError("attack failed"), _stopped_by_a_nested_sequence(nested_errors=[])),
            SequenceFailureReport(
                attempt_count=2,
                errored_positions=frozenset(),
                measured_attempts=0,
                stopped_position=1,
                stop_error=_NESTED_STOPPING_ERROR,
            ),
            0,
            id="a_nested_stop_reports_what_stopped_the_nested_sequence",
        ),
        pytest.param(
            _raised_from(
                _StrategyRuntimeError("attack failed"),
                _stopped_by_a_nested_sequence(nested_errors=[(1, "row-1", "raised RuntimeError: rejected")]),
            ),
            SequenceFailureReport(
                attempt_count=2,
                errored_positions=frozenset(),
                measured_attempts=0,
                stopped_position=1,
                stop_error=_NESTED_STOPPING_ERROR,
                stopped_attempt_recorded_errors=True,
            ),
            0,
            id="and_whether_the_nested_sequence_recorded_errors_first",
        ),
        pytest.param(_UnrelatedError("rejected"), None, 0, id="an_unrelated_error_with_the_same_attribute"),
    ],
)
def test_sequence_evidence_is_read_only_from_the_attacks_own_sequence_error(
    error: BaseException, expected_report: SequenceFailureReport | None, expected_measured: int
) -> None:
    assert get_sequence_failure_report(error=error) == expected_report
    assert get_sequence_measured_attempts(error=error) == expected_measured
