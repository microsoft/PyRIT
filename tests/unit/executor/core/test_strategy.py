# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
from dataclasses import dataclass
from typing import Generic, TypeVar, assert_type

import pytest

from pyrit.exceptions import (
    ComponentRole,
    clear_execution_context,
    execution_context,
)
from pyrit.executor.core import (
    Strategy,
    StrategyContext,
    StrategyEvent,
    StrategyEventData,
    StrategyEventHandler,
)
from pyrit.models import ComponentIdentifier


@dataclass
class MockContext(StrategyContext):
    """A mock context for testing."""

    value: str = "test"


_ValueT = TypeVar("_ValueT")


@dataclass
class GenericContext(StrategyContext, Generic[_ValueT]):
    value: _ValueT


def test_duplicate_preserves_context_subclass() -> None:
    context = MockContext(value="original")

    duplicate = context.duplicate()

    assert_type(duplicate, MockContext)
    assert type(duplicate) is MockContext
    assert duplicate == context
    assert duplicate is not context


def test_duplicate_preserves_generic_context_and_copies_nested_values() -> None:
    context = GenericContext[list[int]](value=[1, 2])

    duplicate = context.duplicate()

    assert_type(duplicate, GenericContext[list[int]])
    assert type(duplicate) is GenericContext
    assert duplicate == context
    assert duplicate is not context
    duplicate.value.append(3)
    assert context.value == [1, 2]
    assert duplicate.value == [1, 2, 3]


class RaisingEventHandler(StrategyEventHandler[MockContext, str]):
    """An event handler that fails on one configured lifecycle event."""

    def __init__(self, *, event: StrategyEvent) -> None:
        self._event = event

    async def on_event_async(self, event_data: StrategyEventData[MockContext, str]) -> None:
        if event_data.event is self._event:
            raise RuntimeError(f"{self._event.value} observer failed")


class MockStrategy(Strategy[MockContext, str]):
    """A mock strategy for testing."""

    def __init__(
        self,
        *,
        perform_result: str = "success",
        perform_exception: Exception | None = None,
        event_handler: StrategyEventHandler[MockContext, str] | None = None,
    ) -> None:
        # Initialize base class with the context type
        super().__init__(context_type=MockContext, event_handler=event_handler)
        self._perform_result = perform_result
        self._perform_exception = perform_exception
        self.teardown_calls = 0

    async def _setup_async(self, *, context: MockContext) -> None:
        pass

    async def _perform_async(self, *, context: MockContext) -> str:
        if self._perform_exception:
            raise self._perform_exception
        return self._perform_result

    async def _teardown_async(self, *, context: MockContext) -> None:
        self.teardown_calls += 1

    def _validate_context(self, *, context: MockContext) -> None:
        pass


@pytest.mark.usefixtures("patch_central_database")
class TestStrategyExecutionContext:
    """Tests for Strategy execution context handling."""

    def teardown_method(self):
        """Clear context after each test."""
        clear_execution_context()

    async def test_execute_with_context_success_clears_context(self):
        """Test that successful execution clears execution context."""
        strategy = MockStrategy(perform_result="success")
        context = MockContext()

        # Set a context before execution
        with execution_context(
            component_role=ComponentRole.OBJECTIVE_TARGET,
            attack_strategy_name="TestStrategy",
        ):
            result = await strategy.execute_with_context_async(context=context)

        assert result == "success"
        # Context should be cleared after successful execution
        # (cleared by the context manager on successful exit)

    async def test_execute_with_context_exception_includes_context(self):
        """Test that exceptions include execution context details."""
        strategy = MockStrategy(perform_exception=ValueError("Test error"))
        context = MockContext()

        # The strategy wraps the exception with context details
        with pytest.raises(RuntimeError) as exc_info:
            # First set an execution context (simulating what attacks do)
            with execution_context(
                component_role=ComponentRole.OBJECTIVE_TARGET,
                attack_strategy_name="MockStrategy",
                attack_identifier=ComponentIdentifier(
                    class_name="MockStrategy", class_module="test_module", params={"id": "test-123"}
                ),
            ):
                await strategy.execute_with_context_async(context=context)

        error_message = str(exc_info.value)
        # Should include component role
        assert "objective_target" in error_message
        # Should include strategy name
        assert "MockStrategy" in error_message

    async def test_execute_with_context_exception_without_context(self):
        """Test that exceptions work even without execution context."""
        strategy = MockStrategy(perform_exception=RuntimeError("Something went wrong"))
        context = MockContext()

        with pytest.raises(RuntimeError) as exc_info:
            await strategy.execute_with_context_async(context=context)

        error_message = str(exc_info.value)
        assert "MockStrategy" in error_message
        assert "Something went wrong" in error_message

    async def test_execute_with_context_preserves_root_cause(self):
        """Test that the original exception is preserved as __cause__."""
        original_error = ValueError("Original error")
        strategy = MockStrategy(perform_exception=original_error)
        context = MockContext()

        with pytest.raises(RuntimeError) as exc_info:
            await strategy.execute_with_context_async(context=context)

        # The __cause__ should be the original exception
        assert exc_info.value.__cause__ is original_error

    async def test_pre_teardown_observer_failure_does_not_skip_teardown(self):
        """Observer failures must not interrupt lifecycle cleanup."""
        strategy = MockStrategy(event_handler=RaisingEventHandler(event=StrategyEvent.ON_PRE_TEARDOWN))

        result = await strategy.execute_with_context_async(context=MockContext())

        assert result == "success"
        assert strategy.teardown_calls == 1

    async def test_error_observer_failure_does_not_mask_original_error(self):
        """Observer failures must not replace the strategy's root cause."""
        original_error = ValueError("perform failed")
        strategy = MockStrategy(
            perform_exception=original_error,
            event_handler=RaisingEventHandler(event=StrategyEvent.ON_ERROR),
        )

        with pytest.raises(RuntimeError) as exc_info:
            await strategy.execute_with_context_async(context=MockContext())

        assert exc_info.value.__cause__ is original_error

    async def test_teardown_observer_failure_is_logged(self, caplog: pytest.LogCaptureFixture):
        """Best-effort observer failures are logged instead of disappearing."""
        strategy = MockStrategy(event_handler=RaisingEventHandler(event=StrategyEvent.ON_POST_TEARDOWN))

        with caplog.at_level(logging.ERROR):
            result = await strategy.execute_with_context_async(context=MockContext())

        assert result == "success"
        assert "on_post_teardown observer failed" in caplog.text
        assert "RaisingEventHandler" in caplog.text
        assert f"[MockStrategy (ID: {str(strategy._id)[:8]})]" in caplog.text
        [record] = [record for record in caplog.records if record.exc_info]
        assert isinstance(record.exc_info[1], RuntimeError)

    @pytest.mark.parametrize("event", [StrategyEvent.ON_PRE_VALIDATE, StrategyEvent.ON_POST_VALIDATE])
    async def test_validation_observer_failure_fails_validation(self, event: StrategyEvent):
        """A validation observer failure surfaces as a validation error."""
        strategy = MockStrategy(event_handler=RaisingEventHandler(event=event))

        with pytest.raises(ValueError, match="Strategy context validation failed") as exc_info:
            await strategy.execute_with_context_async(context=MockContext())

        assert isinstance(exc_info.value.__cause__, RuntimeError)
        assert str(exc_info.value.__cause__) == f"{event.value} observer failed"
        assert strategy.teardown_calls == 0

    @pytest.mark.parametrize(
        "event",
        [
            StrategyEvent.ON_PRE_SETUP,
            StrategyEvent.ON_POST_SETUP,
            StrategyEvent.ON_PRE_EXECUTE,
            StrategyEvent.ON_POST_EXECUTE,
        ],
    )
    async def test_execution_observer_failure_fails_execution(self, event: StrategyEvent):
        """An execution observer failure fails the run, and teardown still happens."""
        strategy = MockStrategy(event_handler=RaisingEventHandler(event=event))

        with pytest.raises(RuntimeError, match=f"{event.value} observer failed") as exc_info:
            await strategy.execute_with_context_async(context=MockContext())

        assert str(exc_info.value.__cause__) == f"{event.value} observer failed"
        assert strategy.teardown_calls == 1

    async def test_every_observer_runs_and_all_failures_are_raised(self):
        """All observers run, and several failures are raised together."""
        calls: list[str] = []

        class FirstFailingHandler(StrategyEventHandler[MockContext, str]):
            async def on_event_async(self, event_data: StrategyEventData[MockContext, str]) -> None:
                if event_data.event is StrategyEvent.ON_PRE_VALIDATE:
                    calls.append("first")
                    raise RuntimeError("first failed")

        class SecondFailingHandler(StrategyEventHandler[MockContext, str]):
            async def on_event_async(self, event_data: StrategyEventData[MockContext, str]) -> None:
                if event_data.event is StrategyEvent.ON_PRE_VALIDATE:
                    calls.append("second")
                    raise KeyError("second failed")

        strategy = MockStrategy(event_handler=FirstFailingHandler())
        strategy._register_event_handler(SecondFailingHandler())

        with pytest.raises(ValueError, match="Strategy context validation failed") as exc_info:
            await strategy.execute_with_context_async(context=MockContext())

        group = exc_info.value.__cause__
        assert isinstance(group, ExceptionGroup)
        assert {type(error) for error in group.exceptions} == {RuntimeError, KeyError}
        assert sorted(calls) == ["first", "second"]

    async def test_pre_teardown_observer_cancellation_still_runs_teardown(self):
        """Cancellation from a pre-teardown observer propagates after teardown has run."""

        class CancellingHandler(StrategyEventHandler[MockContext, str]):
            async def on_event_async(self, event_data: StrategyEventData[MockContext, str]) -> None:
                if event_data.event is StrategyEvent.ON_PRE_TEARDOWN:
                    raise asyncio.CancelledError

        strategy = MockStrategy(event_handler=CancellingHandler())

        with pytest.raises(asyncio.CancelledError):
            await strategy.execute_with_context_async(context=MockContext())

        assert strategy.teardown_calls == 1

    async def test_cancellation_is_raised_after_later_failures_are_logged(self, caplog: pytest.LogCaptureFixture):
        """A cancelled observer does not hide a later observer's failure from the log."""

        class CancellingHandler(StrategyEventHandler[MockContext, str]):
            async def on_event_async(self, event_data: StrategyEventData[MockContext, str]) -> None:
                if event_data.event is StrategyEvent.ON_PRE_VALIDATE:
                    raise asyncio.CancelledError

        strategy = MockStrategy(event_handler=CancellingHandler())
        strategy._register_event_handler(RaisingEventHandler(event=StrategyEvent.ON_PRE_VALIDATE))

        with caplog.at_level(logging.ERROR), pytest.raises(asyncio.CancelledError):
            await strategy.execute_with_context_async(context=MockContext())

        assert "on_pre_validate observer failed" in caplog.text
        assert "RaisingEventHandler" in caplog.text

    async def test_handler_failure_is_logged_when_run_is_cancelled(self, caplog: pytest.LogCaptureFixture):
        """Cancelling the run while a handler is running does not hide another handler's failure from the log."""
        handler_waiting = asyncio.Event()

        class WaitingHandler(StrategyEventHandler[MockContext, str]):
            async def on_event_async(self, event_data: StrategyEventData[MockContext, str]) -> None:
                if event_data.event is StrategyEvent.ON_PRE_EXECUTE:
                    handler_waiting.set()
                    await asyncio.Event().wait()

        # The failing handler is registered first, so it has already failed when the waiting one starts.
        strategy = MockStrategy(event_handler=RaisingEventHandler(event=StrategyEvent.ON_PRE_EXECUTE))
        strategy._register_event_handler(WaitingHandler())

        with caplog.at_level(logging.ERROR):
            run = asyncio.create_task(strategy.execute_with_context_async(context=MockContext()))
            await handler_waiting.wait()
            run.cancel()
            with pytest.raises(asyncio.CancelledError):
                await run

        assert "on_pre_execute observer failed" in caplog.text
        assert strategy.teardown_calls == 1

    async def test_execute_with_context_extracts_root_cause(self):
        """Test that chained exceptions show root cause in error message."""
        # Create a chain of exceptions
        root_cause = ConnectionError("Connection refused")
        middle_error = RuntimeError("API call failed")
        middle_error.__cause__ = root_cause

        strategy = MockStrategy(perform_exception=middle_error)
        context = MockContext()

        with (
            execution_context(
                component_role=ComponentRole.OBJECTIVE_TARGET,
                attack_strategy_name="MockStrategy",
            ),
            pytest.raises(RuntimeError) as exc_info,
        ):
            await strategy.execute_with_context_async(context=context)

        error_message = str(exc_info.value)
        # Should include root cause information
        assert "Root cause" in error_message
        assert "ConnectionError" in error_message
        assert "Connection refused" in error_message


@pytest.mark.usefixtures("patch_central_database")
class TestStrategyExecutionContextDetails:
    """Tests for execution context detail extraction in strategy errors."""

    def teardown_method(self):
        """Clear context after each test."""
        clear_execution_context()

    async def test_error_includes_attack_identifier(self):
        """Test that error message includes attack identifier."""
        strategy = MockStrategy(perform_exception=ValueError("Error"))
        context = MockContext()

        with (
            pytest.raises(RuntimeError) as exc_info,
            execution_context(
                component_role=ComponentRole.ADVERSARIAL_CHAT,
                attack_strategy_name="TestAttack",
                attack_identifier=ComponentIdentifier(
                    class_name="TestAttack", class_module="test_module", params={"id": "abc-123"}
                ),
            ),
        ):
            await strategy.execute_with_context_async(context=context)

        error_message = str(exc_info.value)
        assert "Attack identifier:" in error_message
        assert "TestAttack" in error_message

    async def test_error_includes_conversation_id(self):
        """Test that error message includes objective target conversation ID."""
        strategy = MockStrategy(perform_exception=ValueError("Error"))
        context = MockContext()

        with (
            pytest.raises(RuntimeError) as exc_info,
            execution_context(
                component_role=ComponentRole.OBJECTIVE_TARGET,
                attack_strategy_name="TestAttack",
                objective_target_conversation_id="conv-xyz-789",
            ),
        ):
            await strategy.execute_with_context_async(context=context)

        error_message = str(exc_info.value)
        assert "Objective target conversation ID: conv-xyz-789" in error_message

    async def test_error_includes_component_identifier(self):
        """Test that error message includes component identifier."""
        strategy = MockStrategy(perform_exception=ValueError("Error"))
        context = MockContext()

        with (
            pytest.raises(RuntimeError) as exc_info,
            execution_context(
                component_role=ComponentRole.OBJECTIVE_SCORER,
                attack_strategy_name="TestAttack",
                component_identifier=ComponentIdentifier(
                    class_name="SelfAskTrueFalseScorer",
                    class_module="pyrit.score.true_false.self_ask_true_false_scorer",
                ),
            ),
        ):
            await strategy.execute_with_context_async(context=context)

        error_message = str(exc_info.value)
        assert "objective_scorer identifier:" in error_message
        assert "SelfAskTrueFalseScorer" in error_message
