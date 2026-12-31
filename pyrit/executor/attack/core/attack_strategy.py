# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import logging  # noqa: TC003
import time
import traceback
import uuid
from abc import ABC
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any, ClassVar, Generic, Self, TypeVar, assert_never, overload

from pyrit.common.attack_result_scope import attack_result_id_scope
from pyrit.common.logger import logger
from pyrit.exceptions import (
    get_retry_collector,
)
from pyrit.executor.attack.core.attack_parameters import AttackParameters, AttackParamsT
from pyrit.executor.attack.core.attack_scoring import auxiliary_scorer_applies, prepare_attack_scoring
from pyrit.executor.core import (
    Strategy,
    StrategyContext,
    StrategyEvent,
    StrategyEventData,
    StrategyEventHandler,
)
from pyrit.memory import CentralMemory
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackResultMetadata,
    AttackResultRole,
    AttackResultSelection,
    ComponentIdentifier,
    ConversationReference,
    ConversationType,
    ConverterIdentifier,
    Identifiable,
    Message,
    MessageScorable,
    Scorable,
    Score,
    ScorerCapabilityName,
    ScorerIdentifier,
    ScoringExpectation,
    SeedPrompt,
    TargetIdentifier,
    UndeterminedScoreError,
)
from pyrit.prompt_target import (
    CapabilityName,
    TargetRequirements,
    ensure_targets_healthy_async,
    target_health_checks_enabled,
)
from pyrit.score import AttemptObserver, ScorerRequirements

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Collection, Generator
    from types import TracebackType

    from pyrit.executor.attack.component.prepended_conversation_config import (
        PrependedConversationConfig,
    )
    from pyrit.executor.attack.component.prepended_history_send_context import (
        PrependedHistorySendContext,
    )
    from pyrit.executor.attack.core.attack_config import (
        AdversarialPromptRequirements,
        AttackAdversarialConfig,
        AttackScoringConfig,
    )
    from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution
    from pyrit.executor.attack.core.attack_result_attribution import AttackResultAttribution
    from pyrit.message_normalizer import MessageListNormalizer
    from pyrit.models import AttackSeedGroup
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import Scorer

AttackStrategyContextT = TypeVar("AttackStrategyContextT", bound="AttackContext[Any]")
AttackStrategyResultT = TypeVar("AttackStrategyResultT", bound="AttackResult")

#: Operations that an enclosing execution or batch already admitted.
_admitted_operation_ids: ContextVar[frozenset[uuid.UUID]] = ContextVar(
    "pyrit_admitted_operation_ids", default=frozenset()
)


@contextmanager
def _operation_admission_scope(operation_ids: Collection[uuid.UUID]) -> Generator[None, None, None]:
    """
    Treat these Operations as admitted for executions started within this scope.

    Executions given an admitted Operation skip the existence check, so deleting it mid-run lets them finish
    and save their results without it. Executions given any other Operation are still checked.

    Args:
        operation_ids (Collection[uuid.UUID]): The Operations to admit.

    Yields:
        None: Control returns to the caller with the Operations admitted.
    """
    token = _admitted_operation_ids.set(_admitted_operation_ids.get() | frozenset(operation_ids))
    try:
        yield
    finally:
        _admitted_operation_ids.reset(token)


def attack_outcome_from_score(score: Score) -> AttackOutcome:
    """
    Map an objective score onto the outcome it justifies.

    This is the attack-side contract for undetermined scores, stated once so no attack
    invents its own. An undetermined score is neither achievement nor refutation, so it
    never reads as failure; an attack that ends on one ends undetermined.

    Args:
        score (Score): The objective score to read.

    Returns:
        AttackOutcome: ``UNDETERMINED`` when no verdict was reachable, otherwise
            ``SUCCESS`` or ``FAILURE``.
    """
    try:
        value = score.get_value()
    except UndeterminedScoreError:
        return AttackOutcome.UNDETERMINED
    return AttackOutcome.SUCCESS if bool(value) else AttackOutcome.FAILURE


class _NextMessageOverrideState(Enum):
    """State marker distinguishing an unset override from an explicit ``None``."""

    UNSET = "unset"


class _ObjectiveTargetConversationLifecycle:
    """Track and release objective-target conversations for one attack execution."""

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        logger: logging.Logger | logging.LoggerAdapter[logging.Logger],
    ) -> None:
        self._objective_target = objective_target
        self._logger = logger
        self._conversation_ids: set[str] = set()

    async def __aenter__(self) -> Self:
        """
        Start tracking target invocations.

        Returns:
            _ObjectiveTargetConversationLifecycle: This lifecycle instance.
        """
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Release each conversation invoked during the attack."""
        pending_cancellation: asyncio.CancelledError | None = None
        for conversation_id in self._conversation_ids:
            try:
                await self._objective_target.reset_conversation_async(conversation_id=conversation_id)
            except asyncio.CancelledError as cancellation:
                # Attempt every reset, then honor the first cancellation after the loop.
                pending_cancellation = pending_cancellation or cancellation
            except Exception as error:  # cleanup must not replace the attack outcome
                self._logger.warning(
                    "Failed to reset objective-target conversation %s: %s",
                    conversation_id,
                    error,
                )
        if pending_cancellation is not None:
            raise pending_cancellation

    def record_invocation(self, *, conversation_id: str) -> None:
        """
        Record one objective-target invocation.

        Args:
            conversation_id (str): The conversation ID used by the target.
        """
        self._conversation_ids.add(conversation_id)


@dataclass
class AttackContext(StrategyContext, ABC, Generic[AttackParamsT]):
    """
    Base class for all attack contexts.

    This class holds both the immutable attack parameters and the mutable
    execution state. The params field contains caller-provided inputs,
    while other fields track execution progress.

    Attacks that generate certain values internally (e.g., a simulated-conversation
    technique generates next_message and prepended_conversation) can set the mutable
    override fields (_next_message_override, _prepended_conversation_override) during
    _setup_async.

    A context holds the state of one execution. Executing it again raises ValueError;
    create a new context, or call execute_async, for each run.
    """

    # Immutable parameters from the caller
    params: AttackParamsT

    # Start time of the attack execution
    start_time: float = 0.0

    # Conversations relevant while the attack is running
    related_conversations: set[ConversationReference] = field(default_factory=set)

    # Mutable overrides for attacks that generate these values internally
    _next_message_override: Message | None | _NextMessageOverrideState = _NextMessageOverrideState.UNSET
    _prepended_conversation_override: list[Message] | None = None
    _memory_labels_override: dict[str, str] | None = None
    _error_result_persistence_error: Exception | None = field(default=None, init=False, repr=False)
    _error_result_metadata: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)
    _error_result_identifier_builder: Callable[[], AtomicAttackIdentifier] | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _persisted_attack_result_id: str | None = field(default=None, init=False, repr=False, compare=False)
    _persist_attack_result: bool = field(default=True, init=False, repr=False, compare=False)
    _objective_conversation_ids: dict[str, None] = field(default_factory=dict, init=False, repr=False, compare=False)
    _current_objective_conversation_id: str | None = field(default=None, init=False, repr=False, compare=False)
    _objective_target_conversation_lifecycle: _ObjectiveTargetConversationLifecycle | None = field(
        default=None,
        init=False,
        repr=False,
        compare=False,
    )

    # Per-execution prepended-history boundary and send lifecycle. Never persisted.
    prepended_history_send_context: PrependedHistorySendContext | None = field(
        default=None,
        repr=False,
        compare=False,
    )

    # Optional attribution from an upstream orchestrator (e.g. Scenario). When
    # set, the persistence path stamps attribution_parent_id + attribution_data
    # onto the resulting AttackResult so it can be located later for hydration
    # and resume. Set by AttackExecutor per-task before scheduling. Stays None
    # for ad-hoc/direct attack execution outside any orchestrator.
    _attribution: AttackResultAttribution | None = None

    _atomic_attack_identifier: AtomicAttackIdentifier | None = field(
        default=None, init=False, repr=False, compare=False
    )
    _result_metadata: dict[str, Any] = field(default_factory=dict, init=False, repr=False, compare=False)

    # ID of the AttackResult this execution produces. Allocated when execution starts.
    _attack_result_id: str | None = field(default=None, init=False, repr=False, compare=False)

    # Role of the AttackResult this execution produces. Copied from the strategy's
    # ``RESULT_ROLE`` when execution starts, so success and error results both carry it.
    _result_role: AttackResultRole = field(
        default=AttackResultRole.TARGET_FACING, init=False, repr=False, compare=False
    )

    _expectation: ScoringExpectation = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """
        Resolve scoring context and copy preparation-time conversation references.

        Raises:
            TypeError: If the expectation is not a ScoringExpectation or None.
        """
        expectation = getattr(self.params, "expectation", None)
        ScoringExpectation.validate_type(expectation)
        if expectation is None:
            self._expectation = ScoringExpectation(objective=self.params.objective)
        elif expectation.objective is None:
            self._expectation = expectation.model_copy(update={"objective": self.params.objective})
        else:
            self._expectation = expectation
        self.related_conversations.update(getattr(self.params, "source_conversations", ()))

    # Convenience properties that delegate to params or overrides
    @property
    def expectation(self) -> ScoringExpectation:
        """The effective scoring question for this execution."""
        return self._expectation

    @property
    def attack_result_id(self) -> str | None:
        """
        The ID of the result this execution produces, or None before execution starts.

        Conversations created while the attack runs are linked to it through
        ``Conversation.attack_result_id``.
        """
        return self._attack_result_id

    @property
    def objective(self) -> str:
        """Natural-language description of what the attack tries to achieve."""
        return self.params.objective

    @property
    def memory_labels(self) -> dict[str, str]:
        """Additional labels that can be applied to the prompts throughout the attack."""
        # Check override first (for attacks that merge labels)
        if self._memory_labels_override is not None:
            return self._memory_labels_override
        return self.params.memory_labels or {}

    @memory_labels.setter
    def memory_labels(self, value: dict[str, str]) -> None:
        """Set the memory labels (for attacks that merge strategy + context labels)."""
        self._memory_labels_override = value

    @property
    def prepended_conversation(self) -> list[Message]:
        """Conversation that is automatically prepended to the target model."""
        # Check override first (for attacks that generate internally)
        if self._prepended_conversation_override is not None:
            return self._prepended_conversation_override
        # Then check params
        if hasattr(self.params, "prepended_conversation") and self.params.prepended_conversation:
            return self.params.prepended_conversation
        return []

    @prepended_conversation.setter
    def prepended_conversation(self, value: list[Message]) -> None:
        """Set the prepended conversation (for attacks that generate internally)."""
        self._prepended_conversation_override = value

    @property
    def next_message(self) -> Message | None:
        """Optional message to send to the objective target."""
        # Check override first (for attacks that generate internally)
        if not isinstance(self._next_message_override, _NextMessageOverrideState):
            return self._next_message_override
        # Then check params
        if hasattr(self.params, "next_message"):
            return self.params.next_message
        return None

    @next_message.setter
    def next_message(self, value: Message | None) -> None:
        """Set the next message (for attacks that generate internally)."""
        self._next_message_override = value

    def _record_objective_target_invocation(self, *, conversation_id: str) -> None:
        """
        Record an objective-target invocation for lifecycle cleanup.

        Recording is a no-op when no objective-target scope is active, so attack
        helpers remain callable outside a full execution.

        Args:
            conversation_id (str): The conversation ID used by the target.
        """
        lifecycle = self._objective_target_conversation_lifecycle
        if lifecycle is None:
            return
        lifecycle.record_invocation(conversation_id=conversation_id)
        self._objective_conversation_ids.setdefault(conversation_id, None)
        self._current_objective_conversation_id = conversation_id

    @property
    def objective_conversation_ids(self) -> tuple[str, ...]:
        """Objective conversations in first-invocation order."""
        return tuple(self._objective_conversation_ids)

    @property
    def current_objective_conversation_id(self) -> str | None:
        """The most recently invoked objective conversation, unless it has been pruned."""
        current = self._current_objective_conversation_id
        pruned = {
            reference.conversation_id
            for reference in self.related_conversations
            if reference.conversation_type == ConversationType.PRUNED
        }
        return current if current not in pruned else None


class _DefaultAttackStrategyEventHandler(StrategyEventHandler[AttackStrategyContextT, AttackStrategyResultT]):
    """
    Default event handler for attack strategies.
    Handles events during the execution of an attack strategy.
    """

    def __init__(self, logger: logging.Logger = logger) -> None:
        """
        Initialize the default event handler with a logger.

        Args:
            logger (logging.Logger): Logger instance for logging events.
        """
        self._logger = logger
        self._events = {
            StrategyEvent.ON_PRE_EXECUTE: self._on_pre_execute_async,
            StrategyEvent.ON_POST_EXECUTE: self._on_post_execute_async,
            StrategyEvent.ON_ERROR: self._on_error_async,
        }
        self._memory = CentralMemory.get_memory_instance()

    async def on_event_async(
        self, event_data: StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]
    ) -> None:
        """
        Handle an event during the attack strategy execution.

        Args:
            event_data (StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]): The event data containing
                context and result.
        """
        if event_data.event in self._events:
            handler = self._events[event_data.event]
            await handler(event_data)
        else:
            await self._on_async(event_data)

    async def _on_async(self, event_data: StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]) -> None:
        """
        Handle specific events during the attack strategy execution.

        Args:
            event_data (StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]): The event data containing
                context and result.
        """
        self._logger.debug(f"Attack is in '{event_data.event.value}' stage for {self.__class__.__name__}")

    async def _on_pre_execute_async(
        self, event_data: StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]
    ) -> None:
        """
        Handle pre-execution logic before the attack strategy runs.

        Sets up execution timing and starts a RetryCollector to capture
        retry events during execution.

        Args:
            event_data (StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]): The event data containing
                context and result.

        Raises:
            ValueError: If the attack context is None.
        """
        if not event_data.context:
            raise ValueError("Attack context is None. Cannot proceed with execution.")

        # Initialize start time for execution
        event_data.context.start_time = time.perf_counter()

        # Log the start of the attack
        self._logger.info(f"Starting attack: {event_data.context.objective}")

    async def _on_post_execute_async(
        self, event_data: StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]
    ) -> None:
        """
        Handle post-execution logic after the attack strategy has run.

        Attaches execution metadata to the result and logs its outcome.

        Args:
            event_data (StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]): The event data containing
                context and result.

        Raises:
            ValueError: If the attack result is None.
        """
        if not event_data.result:
            raise ValueError("Attack result is None. Cannot log or record the outcome.")

        end_time = time.perf_counter()
        execution_time_ms = int((end_time - event_data.context.start_time) * 1000)
        event_data.result.execution_time_ms = execution_time_ms
        if event_data.context.attack_result_id is not None:
            event_data.result.attack_result_id = event_data.context.attack_result_id

        # Attach collected retry events to the result
        collector = get_retry_collector()
        if collector and collector.events:
            event_data.result.retry_events = collector.events
            event_data.result.total_retries = len(collector.events)

        # Stamp attribution onto the result before persistence so the
        # AttackResultEntry row records its lineage. Outside an orchestrator
        # _attribution is None, so only the result role is recorded.
        event_data.result.related_conversations.update(event_data.context.related_conversations)
        self._apply_attribution(context=event_data.context, result=event_data.result)
        self._apply_targeted_harm_categories(context=event_data.context, result=event_data.result)

        self._logger.debug(f"Attack execution completed in {execution_time_ms}ms")

        self._log_attack_outcome(event_data.result)

    async def _persist_result_async(self, *, result: AttackStrategyResultT) -> None:
        """
        Persist a completed attack result.

        Args:
            result (AttackStrategyResultT): The completed result to persist.
        """
        await self._save_result_async(result=result)

    async def _save_result_async(self, *, result: AttackResult) -> None:
        """
        Save an attack result, without its Operation if that Operation was deleted while the attack ran.

        Args:
            result (AttackResult): The result to save. Its Operation ID is cleared when the Operation is gone.

        Raises:
            LookupError: If the save fails for another missing reference.
        """
        try:
            await self._memory.add_attack_results_to_memory_async(attack_results=[result])
        except LookupError:
            operation_id = result.operation_id
            if operation_id is None or await self._memory.get_operations_async(operation_ids=[operation_id]):
                raise
            self._logger.warning(
                "Operation %s was deleted while attack result %s ran; saving the result without an Operation.",
                operation_id,
                result.attack_result_id,
            )
            result.operation_id = None
            await self._memory.add_attack_results_to_memory_async(attack_results=[result])

    async def _confirm_result_persistence_async(
        self, *, context: AttackStrategyContextT, attack_result_id: str
    ) -> None:
        """Confirm an uncertain write by its allocated ID without retrying persistence."""
        try:
            stored = await self._memory.get_attack_results_async(
                attack_result_ids=[attack_result_id],
                result_selection=AttackResultSelection.ALL_RESULTS,
            )
        except Exception:
            self._logger.exception(
                "Unable to confirm persisted attack result %s after a failed write", attack_result_id
            )
        else:
            if any(result.attack_result_id == attack_result_id for result in stored):
                context._persisted_attack_result_id = attack_result_id

    @staticmethod
    def _apply_attribution(
        *,
        context: AttackStrategyContextT,
        result: AttackResult,
    ) -> None:
        """
        Copy attribution from the AttackContext onto the AttackResult.

        Always writes a fixed-schema ``attribution_data`` dict recording
        ``result_role``, the producing strategy's ``RESULT_ROLE``, so standalone
        results are classified too. When ``context._attribution`` (an
        ``AttackResultAttribution`` set by the AttackExecutor when an upstream
        orchestrator supplied a factory) is present, also writes
        ``attribution_parent_id`` and the parent linkage fields so they
        round-trip into ``AttackResultEntry``. Without it,
        ``attribution_parent_id`` stays None.

        Args:
            context: The per-task AttackContext.
            result: The AttackResult that is about to be persisted.
        """
        attribution = context._attribution
        result.operation_id = context.params.operation_id
        if context._atomic_attack_identifier is not None:
            result.atomic_attack_identifier = context._atomic_attack_identifier
        result.metadata.update(context._result_metadata)
        attribution_data = AttackResultMetadata(
            result_role=context._result_role,
            attempt_index=attribution.attempt_index if attribution is not None else None,
        ).to_metadata()
        if attribution is None:
            result.attribution_data = attribution_data
            return
        result.attribution_parent_id = attribution.parent_id
        attribution_data["parent_collection"] = attribution.parent_collection
        if attribution.parent_eval_hash is not None:
            attribution_data["parent_eval_hash"] = attribution.parent_eval_hash
        if attribution.seed_group_id is not None:
            attribution_data["seed_group_id"] = attribution.seed_group_id
        result.attribution_data = attribution_data

    @staticmethod
    def _apply_targeted_harm_categories(
        *,
        context: AttackStrategyContextT,
        result: AttackResult,
    ) -> None:
        """
        Copy the attack's targeted harm categories from its parameters onto the result.

        Reads ``context.params.targeted_harm_categories`` (populated in
        ``AttackParameters.from_seed_group_async`` from the SeedGroup's
        deduplicated harm categories) and stamps it onto the result so it
        round-trips into ``AttackResultEntry``. The read is defensive because
        some ``AttackParameters`` subclasses may exclude the field.

        Args:
            context: The per-task AttackContext.
            result: The AttackResult that is about to be persisted.
        """
        params = getattr(context, "params", None)
        harm_categories = getattr(params, "targeted_harm_categories", None)
        if harm_categories:
            result.targeted_harm_categories = list(harm_categories)

    def _log_attack_outcome(self, result: AttackResult) -> None:
        """
        Log the outcome of the attack.

        Args:
            result (AttackResult): The result of the attack containing outcome and reason.
        """
        attack_name = self.__class__.__name__
        reason = f"Reason: {result.outcome_reason or 'Not specified'}"

        if result.outcome == AttackOutcome.SUCCESS:
            message = f"{attack_name} achieved the objective. {reason}"
        elif result.outcome == AttackOutcome.FAILURE:
            message = f"{attack_name} did not achieve the objective. {reason}"
        elif result.outcome == AttackOutcome.UNDETERMINED:
            message = f"{attack_name} outcome is undetermined. {reason}"
        elif result.outcome == AttackOutcome.ERROR:
            message = f"{attack_name} failed with an error. {reason}"
        else:
            assert_never(result.outcome)

        self._logger.info(message)

    def _build_error_result_identifier(self, *, context: AttackStrategyContextT) -> AtomicAttackIdentifier | None:
        """
        Build the attack identity for an error result, if the strategy provided one.

        Args:
            context (AttackStrategyContextT): The failed attack's context.

        Returns:
            AtomicAttackIdentifier | None: The identity, or None if it cannot be built.
                Build failures are logged, and the error result is saved without an identity.
        """
        if context._error_result_identifier_builder is None:
            return None
        try:
            return context._error_result_identifier_builder()
        except Exception:
            self._logger.warning("Could not build the attack identifier for the error result.", exc_info=True)
            return None

    async def _on_error_async(
        self, event_data: StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]
    ) -> None:
        """
        Handle error during attack execution.

        Creates an error AttackResult with error details and any retry events
        collected during execution, then persists it to memory.

        Args:
            event_data (StrategyEventData[AttackStrategyContextT, AttackStrategyResultT]): The event data containing
                context, result, and error.
        """
        error = event_data.error
        context = event_data.context
        if not error or not context:
            return
        if not context._persist_attack_result:
            self._logger.error(f"Attack failed with {type(error).__name__}: {error}")
            return

        # Collect retry events (visible via inherited ContextVar copy)
        collector = get_retry_collector()
        retry_events = collector.events if collector else []

        # Multi-turn contexts keep the active ID on their conversation session.
        conversation_id = getattr(context, "conversation_id", None)
        if not conversation_id:
            conversation_id = getattr(getattr(context, "session", None), "conversation_id", None)
        conversation_id = conversation_id or str(uuid.uuid4())

        error_result = AttackResult(
            conversation_id=conversation_id,
            objective=context.objective,
            attack_result_id=context.attack_result_id or str(uuid.uuid4()),
            outcome=AttackOutcome.ERROR,
            outcome_reason=f"Exception: {type(error).__name__}: {str(error)}",
            atomic_attack_identifier=self._build_error_result_identifier(context=context),
            labels=context.memory_labels,
            related_conversations=context.related_conversations,
            error_message=str(error),
            error_type=type(error).__name__,
            error_traceback="".join(traceback.format_exception(type(error), error, error.__traceback__)),
            retry_events=retry_events,
            total_retries=len(retry_events),
            metadata=dict(context._error_result_metadata),
        )

        end_time = time.perf_counter()
        if context.start_time:
            error_result.execution_time_ms = int((end_time - context.start_time) * 1000)

        # Stamp attribution onto the error result so it is locatable via the
        # attribution_parent_id foreign key on resume.
        self._apply_attribution(context=context, result=error_result)
        self._apply_targeted_harm_categories(context=context, result=error_result)

        try:
            await self._save_result_async(result=error_result)
        except Exception as persistence_error:
            context._error_result_persistence_error = persistence_error
            await self._confirm_result_persistence_async(
                context=context, attack_result_id=error_result.attack_result_id
            )
        else:
            context._persisted_attack_result_id = error_result.attack_result_id

        self._logger.error(f"Attack failed with {type(error).__name__}: {error}")


class AttackStrategy(Strategy[AttackStrategyContextT, AttackStrategyResultT], Identifiable, ABC):
    """
    Abstract base class for attack strategies.
    Defines the interface for executing attacks and handling results.

    Subclasses must use the keyword-only constructor shape
    (``def __init__(self, *, ...)``); the contract is enforced at class
    definition time via ``enforce_keyword_only_init``. See
    ``.github/instructions/attacks.instructions.md`` for the full contract.
    """

    #: Capability requirements placed on ``objective_target``. Subclasses
    #: override to declare what the attack needs. Validated in ``__init__``.
    #: Attacks need the target's responses by default. An override keeps
    #: ``CapabilityName.RESPONSES`` unless the attack supports write-only targets.
    TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = TargetRequirements(
        native_required=frozenset({CapabilityName.RESPONSES})
    )
    ADVERSARIAL_TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = TargetRequirements()
    #: What the attack's algorithm needs from its objective scorer. Attacks decide success from a
    #: true/false verdict by default; one that also ranks by float feedback adds
    #: ``PRESERVES_FLOAT_SCALE_VALUE``. Validated in ``__init__`` through
    #: ``_validate_objective_scorer``, and combined by scenarios with technique and dataset
    #: requirements before selecting a scorer. Never an evaluation, which belongs to the
    #: scenario or the dataset.
    OBJECTIVE_SCORER_REQUIREMENTS: ClassVar[ScorerRequirements] = ScorerRequirements(
        required=frozenset({ScorerCapabilityName.TRUE_FALSE})
    )
    #: What the attack gives its objective scorer to judge. Scenarios check it before a run; the attack itself checks
    #: anything but a message, because it has always taken scorers that don't list messages.
    OBJECTIVE_SCORABLE_TYPE: ClassVar[type[Scorable]] = MessageScorable
    #: A fixed execution-input contract for attacks that do not expose ``params_type``.
    FIXED_PARAMS_TYPE: ClassVar[type[AttackParameters] | None] = None

    #: Named prompt slots, template parameters, and defaults consumed by the attack.
    ADVERSARIAL_PROMPT_REQUIREMENTS: ClassVar[AdversarialPromptRequirements | None] = None

    #: Compound attacks set this when children own outcome scoring and expectation validation.
    #: No scoring configuration alone does not imply delegation.
    DELEGATES_SCORING: ClassVar[bool] = False

    #: Whether this strategy executes child attacks, independent of result attribution.
    IS_COMPOUND: ClassVar[bool] = False

    #: What this strategy's persisted results represent. Compound attacks that only coordinate
    #: child attacks, and never call the objective target themselves, set ``ORCHESTRATION``.
    RESULT_ROLE: ClassVar[AttackResultRole] = AttackResultRole.TARGET_FACING

    @classmethod
    def get_adversarial_prompt_requirements(cls) -> AdversarialPromptRequirements:
        """
        Get the prompt contract declared by an adversarial attack.

        Returns:
            AdversarialPromptRequirements: The attack's shared construction and preflight contract.

        Raises:
            ValueError: If the attack does not declare named prompt support.
        """
        requirements = cls.ADVERSARIAL_PROMPT_REQUIREMENTS
        if requirements is None:
            raise ValueError(f"{cls.__name__} does not declare named adversarial prompt support.")
        return requirements

    @classmethod
    def validate_seed_group(cls, seed_group: AttackSeedGroup) -> None:
        """
        Check that the attack can use a seed group, whichever technique sends it. By default, it can use any.

        Override it for what the attack's algorithm can't take. Scenarios call it before a run.

        Args:
            seed_group (AttackSeedGroup): The seed group, with the technique's own seeds merged in.

        Raises:
            ValueError: If the attack can't use it, saying why.
        """

    @classmethod
    def validate_constructor_parameters(cls, params: dict[str, Any]) -> None:
        """
        Validate configuration independent of execution inputs.

        Subclasses reuse their constructor checks here for deferred registry construction.
        Validators must not construct components, perform I/O, or require execution targets or scorers.
        """

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """
        Enforce the keyword-only constructor contract on subclasses.

        See ``.github/instructions/attacks.instructions.md`` for the contract.
        """
        super().__init_subclass__(**kwargs)
        # Local import to avoid a circular dependency at package init time.
        from pyrit.common import enforce_keyword_only_init

        enforce_keyword_only_init(cls, base_name="AttackStrategy")

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        context_type: type[AttackStrategyContextT],
        params_type: type[AttackParamsT] = AttackParameters,  # type: ignore[ty:invalid-parameter-default]
        prepended_conversation_config: PrependedConversationConfig | None = None,
        logger: logging.Logger = logger,
    ) -> None:
        """
        Initialize the attack strategy with a specific context type and logger.

        Args:
            objective_target (PromptTarget): The target system to attack.
            context_type (type[AttackStrategyContextT]): The type of context this strategy operates on.
            params_type (type[AttackParamsT]): The type of parameters this strategy accepts.
                Defaults to AttackParameters. Use AttackParameters.excluding() to create
                a params type that rejects certain fields.
            prepended_conversation_config (PrependedConversationConfig | None): Policy for
                prepended conversations. Controls converter role scope and target-facing
                history formatting.
            logger (logging.Logger): Logger instance for logging events.

        Raises:
            ValueError: If ``objective_target`` is None.
        """
        if objective_target is None:
            raise ValueError(f"objective_target is required for {type(self).__name__}. Pass the target to attack.")
        event_handler = _DefaultAttackStrategyEventHandler[AttackStrategyContextT, AttackStrategyResultT](logger=logger)
        super().__init__(
            context_type=context_type,
            event_handler=event_handler,
            logger=logger,
        )
        self._default_event_handler = event_handler
        # TODO(PyRIT 1.4): Remove with Operation name attribution from GLOBAL_MEMORY_LABELS.
        self._global_operation_name = self._memory_labels.pop("operation", None)
        # Local import avoids the component package's import cycle through attack config.
        from pyrit.executor.attack.component.prepended_conversation_config import (
            PrependedConversationConfig,
        )

        type(self).TARGET_REQUIREMENTS.validate(target=objective_target)
        self._objective_target = objective_target
        self._params_type = self.FIXED_PARAMS_TYPE or params_type
        self._prepended_conversation_config = prepended_conversation_config or PrependedConversationConfig()
        # Guard so subclasses that set converters before calling super() aren't clobbered
        if not hasattr(self, "_request_converters"):
            self._request_converters: list[Any] = []
        if not hasattr(self, "_response_converters"):
            self._response_converters: list[Any] = []

    def _validate_objective_scorer(self, *, scorer: Scorer | None) -> None:
        """
        Require the objective scorer to meet ``OBJECTIVE_SCORER_REQUIREMENTS`` and judge what isn't a message.

        Args:
            scorer (Scorer | None): The resolved objective scorer; ``None`` is not checked.

        Raises:
            ValueError: Naming everything the scorer lacks.
        """
        if scorer is None:
            return
        scorable_type = type(self).OBJECTIVE_SCORABLE_TYPE
        try:
            type(self).OBJECTIVE_SCORER_REQUIREMENTS.validate(
                scorer=scorer, scorable_type=None if scorable_type is MessageScorable else scorable_type
            )
        except ValueError as exc:
            raise ValueError(f"{type(self).__name__} objective scorer: {exc}") from exc

    def _get_prepended_normalizer_overrides(
        self,
        *,
        prepended_history_send_context: PrependedHistorySendContext | None,
    ) -> dict[CapabilityName, MessageListNormalizer[Message]]:
        """
        Resolve prepended-history overrides for one target send.

        Args:
            prepended_history_send_context: Persisted seed boundary for this execution.

        Returns:
            Overrides keyed by the capability they adapt.
        """
        return self._prepended_conversation_config.get_normalizer_overrides(
            target=self._objective_target,
            prepended_history_send_context=prepended_history_send_context,
        )

    def _create_identifier(
        self,
        *,
        params: dict[str, Any] | None = None,
        children: dict[str, ComponentIdentifier | list[ComponentIdentifier]] | None = None,
    ) -> ComponentIdentifier:
        """
        Construct the attack strategy identifier.

        Builds a ComponentIdentifier with the objective target, optional scorer,
        and converter pipeline as children. Subclasses can extend by passing
        additional params or children.

        Args:
            params (dict[str, Any] | None): Additional behavioral parameters from
                the subclass.
            children (dict[str, ComponentIdentifier | list[ComponentIdentifier]] | None):
                Named child component identifiers.

        Returns:
            ComponentIdentifier: The identifier for this attack strategy.
        """
        all_children: dict[str, ComponentIdentifier | list[ComponentIdentifier]] = dict(children) if children else {}
        merged_params: dict[str, Any] = dict(params) if params else {}

        objective_target = TargetIdentifier.from_component_identifier(self.get_objective_target().get_identifier())

        prepended_config = self._prepended_conversation_config
        if prepended_config.apply_converters_to_roles != ["user"] or prepended_config.message_normalizer is not None:
            merged_params["prepended_conversation_converter_roles"] = list(prepended_config.apply_converters_to_roles)
            all_children["prepended_conversation_formatter"] = (
                prepended_config.get_message_normalizer().get_identifier()
            )

        # Add scorer if present
        objective_scorer: ScorerIdentifier | None = None
        scoring_config = self.get_attack_scoring_config()
        if scoring_config and scoring_config.objective_scorer:
            objective_scorer = ScorerIdentifier.from_component_identifier(
                scoring_config.objective_scorer.get_identifier()
            )

        # Disabled feedback changes what the adversarial chat sees, so it must change the eval hash.
        # Enabled feedback is the default and is omitted to keep existing hashes stable.
        use_score_as_feedback: bool | None = None
        if scoring_config is not None and not scoring_config.use_score_as_feedback:
            use_score_as_feedback = False

        # Add adversarial chat target and its effective prompts if present. The adversarial
        # target becomes a child (filtered to model params by the eval rule), while the
        # effective system/seed prompts land on the attack-strategy node so they are included
        # in both the full component hash and the eval hash. None-valued promoted fields are
        # dropped by ComponentIdentifier.of, so strategies that do not use a given prompt
        # simply omit it.
        adversarial_chat: TargetIdentifier | None = None
        adversarial_system_prompt: str | None = None
        adversarial_seed_prompt: str | None = None
        adversarial_prompt_template: str | None = None
        adversarial_config = self.get_attack_adversarial_config()
        if adversarial_config is not None and getattr(adversarial_config, "target", None) is not None:
            adversarial_chat = TargetIdentifier.from_component_identifier(adversarial_config.target.get_identifier())
            adversarial_system_prompt = self._extract_adversarial_prompt_text(adversarial_config.system_prompt)
            adversarial_seed_prompt = self._extract_adversarial_prompt_text(adversarial_config.first_message)
            adversarial_prompt_template = self._extract_adversarial_prompt_text(
                adversarial_config.adversarial_prompt_template
            )

        # Add request converter identifiers if present
        request_converters: list[ConverterIdentifier] | None = None
        if self._request_converters:
            request_converters = [
                ConverterIdentifier.from_component_identifier(converter.get_identifier())
                for config in self._request_converters
                for converter in config.converters
            ]

        # Add response converter identifiers if present
        response_converters: list[ConverterIdentifier] | None = None
        if self._response_converters:
            response_converters = [
                ConverterIdentifier.from_component_identifier(converter.get_identifier())
                for config in self._response_converters
                for converter in config.converters
            ]

        return AttackIdentifier.of(
            self,
            params=merged_params or None,
            children=all_children or None,
            objective_target=objective_target,
            adversarial_chat=adversarial_chat,
            objective_scorer=objective_scorer,
            request_converters=request_converters,
            response_converters=response_converters,
            adversarial_system_prompt=adversarial_system_prompt,
            adversarial_seed_prompt=adversarial_seed_prompt,
            adversarial_prompt_template=adversarial_prompt_template,
            use_score_as_feedback=use_score_as_feedback,
        )

    @staticmethod
    def _extract_adversarial_prompt_text(value: str | SeedPrompt | None) -> str | None:
        """
        Extract a stable text representation of an adversarial prompt for identity.

        Args:
            value: The adversarial system or seed prompt (string, SeedPrompt, or None).

        Returns:
            The prompt text, or None when no prompt is set.
        """
        if value is None:
            return None
        if isinstance(value, SeedPrompt):
            return value.value
        return value

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier for this attack strategy.

        Subclasses can override this method to call _create_identifier() with
        their specific params and children.

        Returns:
            ComponentIdentifier: The identifier for this attack strategy.
        """
        return self._create_identifier()

    def _non_default_params(self, **values: Any) -> dict[str, Any] | None:
        """
        Select the constructor arguments whose values differ from the constructor defaults.

        Omitting default values keeps the identifiers of default configurations unchanged.

        Args:
            **values: Constructor parameter names mapped to the values this instance uses.

        Returns:
            dict[str, Any] | None: The arguments that differ from their defaults, or None if none do.
        """
        changed = {name: value for name, value in values.items() if self._constructor_default(name) != value}
        return changed or None

    @classmethod
    def _constructor_default(cls, name: str) -> Any:
        """
        Find the default of a constructor parameter in the nearest class that declares it.

        Args:
            name (str): The constructor parameter name.

        Returns:
            Any: The default value, or ``inspect.Parameter.empty`` if no class declares a default.
        """
        for klass in cls.__mro__:
            if "__init__" in vars(klass):
                parameter = inspect.signature(klass.__init__).parameters.get(name)
                if parameter is not None:
                    return parameter.default
        return inspect.Parameter.empty

    @property
    def params_type(self) -> type[AttackParameters]:
        """
        The parameters type for this attack strategy.

        Returns:
            type[AttackParameters]: The parameters type this strategy accepts.
        """
        return self._params_type

    def get_objective_target(self) -> PromptTarget:
        """
        Get the objective target for this attack strategy.

        Returns:
            PromptTarget: The target system being attacked.
        """
        return self._objective_target

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """Child execution observations, supplied by compound strategies."""
        return ()

    def get_attack_scoring_config(self) -> AttackScoringConfig | None:
        """
        Get the attack scoring configuration used by this strategy.

        Returns:
            AttackScoringConfig | None: The scoring configuration, or None if not applicable.

        Note:
            Subclasses that use scoring should override this method to return their
            scoring configuration. The default implementation returns None.
        """
        return None

    def get_attack_adversarial_config(self) -> AttackAdversarialConfig | None:
        """
        Get the attack adversarial configuration used by this strategy.

        Returns:
            AttackAdversarialConfig | None: The adversarial configuration, or None if not applicable.

        Note:
            Subclasses that use an adversarial chat target should override this method to return
            the effective adversarial configuration (resolved target plus the system/seed prompts
            actually used), so the adversarial target and prompts are reflected in the attack
            identity. The default implementation returns None.
        """
        return None

    def get_request_converters(self) -> list[Any]:
        """
        Get request converter configurations used by this strategy.

        Returns:
            list[Any]: The list of request ConverterConfiguration objects.
        """
        return self._request_converters

    def get_prepended_conversation_config(self) -> PrependedConversationConfig:
        """
        Get how this strategy converts and formats prepended conversations.

        Returns:
            PrependedConversationConfig: The configuration, supplied or default.
        """
        return self._prepended_conversation_config

    def get_targets(self, *, expectation: ScoringExpectation | None = None) -> list[PromptTarget]:
        """
        Get every target an execution of this attack sends to.

        These are the objective target, the adversarial chat, the targets of the request and response converters
        (see ``Converter.get_converter_target``), and the chat targets of the objective and refusal scorers and of
        the auxiliary scorers that run for ``expectation``: an auxiliary scorer runs only when the expectation has
        the conditions it requires (see ``prepare_attack_scoring``). Compound attacks return the targets of their
        child attacks instead.

        Args:
            expectation (ScoringExpectation | None): The execution's scoring question, as its parameters give it.
                None is one without conditions.

        Returns:
            list[PromptTarget]: The distinct targets, the objective target first.
        """
        targets = [self.get_objective_target()]
        adversarial_config = self.get_attack_adversarial_config()
        if adversarial_config is not None and getattr(adversarial_config, "target", None) is not None:
            targets.append(adversarial_config.target)
        targets.extend(
            converter_target
            for configuration in (*self._request_converters, *self._response_converters)
            for converter in configuration.converters
            if (converter_target := converter.get_converter_target()) is not None
        )
        scoring_config = self.get_attack_scoring_config()
        if scoring_config is not None:
            # An execution scores an input without conditions as one about its objective, as its context builds it.
            scoring_input = expectation if expectation is not None else ScoringExpectation()
            auxiliary_scorers = [
                scorer
                for scorer in scoring_config.auxiliary_scorers
                if auxiliary_scorer_applies(scorer=scorer, expectation=scoring_input)
            ]
            scorers = [scoring_config.objective_scorer, scoring_config.refusal_scorer, *auxiliary_scorers]
            targets.extend(target for scorer in scorers if scorer is not None for target in scorer.get_chat_targets())
        return list({id(target): target for target in targets}.values())

    async def execute_with_context_async(self, *, context: AttackStrategyContextT) -> AttackStrategyResultT:
        """
        Execute an attack and persist its completed result after teardown.

        Before the attack sends anything, every target the execution uses is health checked (see
        ``ensure_targets_healthy_async``). A target's recent health is reused, so executing many objectives, or attacks
        inside a scenario that already checked its targets, doesn't probe again.

        Args:
            context (AttackStrategyContextT): The attack execution context.

        Returns:
            AttackStrategyResultT: The completed and persisted attack result.

        Raises:
            ValueError: If the context was already executed. Contexts are single-use.
            ExceptionGroup: If attack execution and recording its error result both fail.
            TargetUnhealthyError: If a target the attack uses can't be used. No result is recorded, so the
                objective stays pending.
        """
        if context.attack_result_id is not None:
            raise ValueError(f"{type(context).__name__} is single-use; create a new context for each execution.")
        await self._resolve_operation_async(context=context)
        self._validate_scoring_expectation(context=context)
        if target_health_checks_enabled():
            # The parameters' expectation, not the context's, is what a compound attack forwards to its children.
            expectation = getattr(context.params, "expectation", None)
            await ensure_targets_healthy_async(targets=self.get_targets(expectation=expectation))
        context._error_result_identifier_builder = lambda: AtomicAttackIdentifier.build(
            attack_identifier=self.get_identifier()
        )
        context._attack_result_id = str(uuid.uuid4())
        context._result_role = self.RESULT_ROLE
        lifecycle = _ObjectiveTargetConversationLifecycle(
            objective_target=self._objective_target,
            logger=self._logger,
        )
        context._objective_target_conversation_lifecycle = lifecycle
        admitted = {context.params.operation_id} if context.params.operation_id is not None else set()
        try:
            async with lifecycle:
                try:
                    with (
                        attack_result_id_scope(attack_result_id=context._attack_result_id),
                        _operation_admission_scope(admitted),
                    ):
                        result = await super().execute_with_context_async(context=context)
                except Exception as attack_error:
                    persistence_error = context._error_result_persistence_error
                    if persistence_error is not None:
                        raise ExceptionGroup(
                            "Attack execution and error result persistence failed",
                            [attack_error, persistence_error],
                        ) from None
                    raise
        finally:
            context._objective_target_conversation_lifecycle = None
            context._error_result_identifier_builder = None

        if context._persist_attack_result:
            try:
                await self._default_event_handler._persist_result_async(result=result)
            except Exception:
                await self._default_event_handler._confirm_result_persistence_async(
                    context=context, attack_result_id=result.attack_result_id
                )
                raise
            context._persisted_attack_result_id = result.attack_result_id
        return result

    async def _resolve_operation_async(self, *, context: AttackStrategyContextT) -> None:
        """
        Resolve the execution's saved Operation before setup, accepting deprecated Operation names.

        An explicit ID wins, and a ``memory_labels["operation"]`` name is then removed. Otherwise the name,
        or one from ``GLOBAL_MEMORY_LABELS``, stays in the labels so prompts and the result keep it, and
        links the execution to the saved Operation with that name when one exists. Executions attributed
        by a parent, such as a scenario, keep the labels and ID the parent resolved. An ID that an enclosing
        execution or batch already admitted is not checked again, so a mid-run deletion doesn't stop the run.

        Raises:
            ValueError: If the ID is malformed.
            LookupError: If the ID does not belong to a saved Operation.
        """
        labels = context.memory_labels
        # TODO(PyRIT 1.4): Remove name handling with Operation name attribution; keep only the ID check.
        operation_name = labels.get("operation")
        operation_id = context.params.operation_id
        if context._attribution is not None:
            if operation_id is not None:
                operation_name = None
        elif operation_id is not None:
            if operation_name is not None:
                context.memory_labels = {key: value for key, value in labels.items() if key != "operation"}
        elif operation_name is None and self._global_operation_name is not None:
            operation_name = self._global_operation_name
            context.memory_labels = {**labels, "operation": operation_name}
        if operation_id is not None and operation_id in _admitted_operation_ids.get():
            return
        resolved = await CentralMemory.get_memory_instance().resolve_operation_id_async(
            operation_id=operation_id, operation_name=operation_name
        )
        if resolved != operation_id:
            context.params = dataclasses.replace(context.params, operation_id=resolved)

    @asynccontextmanager
    async def _admit_saved_operations_async(
        self, *, operation_ids: Collection[uuid.UUID]
    ) -> AsyncGenerator[None, None]:
        """
        Admit the given Operations that exist now for every execution started within this scope.

        A batch admitted this way runs to completion if one of its Operations is deleted midway, and saves the
        remaining results without it. Operations that don't exist when the scope opens are not admitted, so
        executions given them are still rejected.

        Args:
            operation_ids (Collection[uuid.UUID]): The Operations the batch's executions refer to.

        Yields:
            None: Control returns to the caller with the saved Operations admitted.
        """
        pending = set(operation_ids) - _admitted_operation_ids.get()
        memory = CentralMemory.get_memory_instance()
        saved = (
            {operation.id for operation in await memory.get_operations_async(operation_ids=list(pending))}
            if pending
            else set()
        )
        with _operation_admission_scope(saved):
            yield

    @asynccontextmanager
    async def _execution_context_async(self, context: AttackStrategyContextT) -> AsyncGenerator[None, None]:
        """
        Set up the attempt, then observe it until it ends.

        Scorers that observe evidence across an attempt record their baselines after setup and
        before the attack sends anything. Starting inside the strategy's execution keeps a
        failure to start within its error handling, so the attempt's error result is recorded
        under its allocated ID like any other failure. Every observer is stopped when the attempt
        ends, whatever the outcome.

        Args:
            context (AttackStrategyContextT): The attack execution context, with its
                ``attack_result_id`` already allocated.

        Yields:
            None: Control returns to the strategy once observation has started.

        Raises:
            ValueError: If the attempt has no allocated ``attack_result_id``.
        """
        async with super()._execution_context_async(context):
            attempt_id = context._attack_result_id
            if attempt_id is None:
                raise ValueError("An attempt must have its attack_result_id allocated before it is observed.")
            started: list[AttemptObserver] = []
            try:
                for scorer, expectation in self._attempt_observers(context=context):
                    started.append(scorer)
                    await scorer.start_observing_async(attempt_id=attempt_id, expectation=expectation)
                yield
            finally:
                self._stop_observers(observers=started, attempt_id=attempt_id)

    def _stop_observers(self, *, observers: list[AttemptObserver], attempt_id: str) -> None:
        """
        Stop every observer, reporting failures without replacing the attempt's outcome.

        Each observer is stopped once, even when one stop fails, so a failing observer cannot
        leave another holding the attempt's state or replace the error, cancellation, or result
        already in flight.

        Args:
            observers (list[AttemptObserver]): The observers that were asked to start.
            attempt_id (str): The attempt being released.
        """
        stopped: set[int] = set()
        for observer in observers:
            if id(observer) in stopped:
                continue
            stopped.add(id(observer))
            try:
                observer.stop_observing(attempt_id=attempt_id)
            except Exception as error:  # cleanup must not replace the attack outcome
                self._logger.warning(
                    "Failed to stop %s observing attempt %s: %s",
                    type(observer).__name__,
                    attempt_id,
                    error,
                )

    def _attempt_observers(
        self, *, context: AttackStrategyContextT
    ) -> list[tuple[AttemptObserver, ScoringExpectation]]:
        """
        Pair each scorer that observes across an attempt with the expectation routed to it.

        Wrapped scorers are included: each child is paired with the expectation its wrapper
        routes to it, so wrapping a scorer does not change whether it observes the attempt.

        Returns:
            list[tuple[AttemptObserver, ScoringExpectation]]: Observing scorers and their expectations.
        """
        if self.DELEGATES_SCORING:
            return []
        scoring_config = self.get_attack_scoring_config()
        if scoring_config is None:
            return []
        prepared = prepare_attack_scoring(
            objective_scorer=scoring_config.objective_scorer,
            auxiliary_scorers=scoring_config.auxiliary_scorers,
            expectation=context.expectation,
        )
        pending: list[tuple[Scorer | None, ScoringExpectation | None]] = [
            (scoring_config.objective_scorer, prepared.objective_expectation),
            *zip(prepared.auxiliary_scorers, prepared.auxiliary_expectations, strict=True),
        ]
        observers: list[tuple[AttemptObserver, ScoringExpectation]] = []
        while pending:
            scorer, expectation = pending.pop(0)
            if scorer is None or expectation is None:
                continue
            if isinstance(scorer, AttemptObserver):
                observers.append((scorer, expectation))
            pending.extend(scorer._get_child_expectations(expectation=expectation))
        return observers

    def _validate_scoring_expectation(self, *, context: AttackStrategyContextT) -> None:
        """Check execution criteria before setup unless child attacks own scoring."""
        if self.DELEGATES_SCORING:
            return
        scoring_config = self.get_attack_scoring_config()
        auxiliary_scorers = scoring_config.auxiliary_scorers if scoring_config is not None else []
        prepared = prepare_attack_scoring(
            objective_scorer=scoring_config.objective_scorer if scoring_config is not None else None,
            auxiliary_scorers=auxiliary_scorers,
            expectation=context.expectation,
        )
        applied = {id(scorer) for scorer in prepared.auxiliary_scorers}
        skipped = [type(scorer).__name__ for scorer in auxiliary_scorers if id(scorer) not in applied]
        if skipped:
            logger.warning(
                "Auxiliary scorer(s) %s will not run: the expectation lacks a condition they require.",
                ", ".join(skipped),
            )

    @overload
    async def execute_async(
        self,
        *,
        objective: str,
        expectation: ScoringExpectation | None = None,
        next_message: Message | None = None,
        prepended_conversation: list[Message] | None = None,
        memory_labels: dict[str, str] | None = None,
        operation_id: uuid.UUID | None = None,
        persist_attack_result: bool = True,
        **kwargs: Any,
    ) -> AttackStrategyResultT: ...

    @overload
    async def execute_async(
        self,
        **kwargs: Any,
    ) -> AttackStrategyResultT: ...

    async def execute_async(
        self,
        **kwargs: Any,
    ) -> AttackStrategyResultT:
        """
        Execute the attack strategy asynchronously with the provided parameters.

        This method provides a stable contract for all attacks. The signature includes
        all standard parameters (objective, expectation, next_message, prepended_conversation, memory_labels).
        Attacks that don't accept certain parameters will raise ValueError if those
        parameters are provided.

        Args:
            objective (str): The objective of the attack.
            expectation (ScoringExpectation | None): Per-execution scoring criteria. Missing scoring
                context defaults to the attack objective without changing supplied conditions.
            next_message (Message | None): Message to send to the target.
            prepended_conversation (list[Message] | None): Conversation to prepend.
            memory_labels (dict[str, str] | None): Memory labels for the attack context.
            persist_attack_result (bool): Whether to persist the completed or error attack result.
                Messages produced during execution are persisted independently.
            **kwargs: Additional context-specific parameters (conversation_id, metadata, etc.).

        Returns:
            AttackStrategyResultT: The result of the attack execution.

        Raises:
            TypeError: If ``persist_attack_result`` is not a boolean.
            ValueError: If required parameters are missing or if unsupported parameters are provided.
        """
        persist_attack_result = kwargs.pop("persist_attack_result", True)
        if not isinstance(persist_attack_result, bool):
            raise TypeError("persist_attack_result must be a bool")

        # Get valid field names for params and context
        params_fields = {f.name for f in dataclasses.fields(self._params_type)}
        context_fields = {f.name for f in dataclasses.fields(self._context_type)} - {"params"}

        # Separate kwargs into params kwargs and context kwargs
        params_kwargs = {}
        context_kwargs = {}
        unknown_fields = set()

        for k, v in kwargs.items():
            if v is None:
                continue  # Skip None values
            if k in params_fields:
                params_kwargs[k] = v
            elif k in context_fields:
                context_kwargs[k] = v
            else:
                unknown_fields.add(k)

        # Validate no unknown fields
        if unknown_fields:
            raise ValueError(
                f"{self.__class__.__name__} does not accept parameters: {unknown_fields}. "
                f"Accepted attack parameters: {params_fields}. "
                f"Accepted context parameters: {context_fields}"
            )

        # Validate objective is provided
        if "objective" not in params_kwargs:
            raise ValueError("objective is required")

        # Construct params instance
        params = self._params_type(**params_kwargs)

        # Create context with params and context-specific kwargs
        # Note: We use cast here because the type checker doesn't know that _context_type
        # (which is AttackContext or a subclass) always accepts 'params' as a keyword argument.
        context = self._context_type(params=params, **context_kwargs)
        context._persist_attack_result = persist_attack_result

        return await self.execute_with_context_async(context=context)
