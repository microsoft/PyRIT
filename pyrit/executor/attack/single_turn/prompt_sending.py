# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
import uuid
from dataclasses import dataclass
from typing import Any

from pyrit.common import REQUIRED_VALUE, apply_defaults, warn_if_set
from pyrit.common.random_context import random_execution
from pyrit.exceptions import ComponentRole, execution_context
from pyrit.executor.attack.component import ConversationManager, PrependedConversationConfig
from pyrit.executor.attack.core import AttackParamsT
from pyrit.executor.attack.core.attack_config import AttackConverterConfig, AttackScoringConfig
from pyrit.executor.attack.core.attack_parameters import AttackParameters
from pyrit.executor.attack.core.attack_preparation import AttackPreparationFailure
from pyrit.executor.attack.core.attack_scoring import score_attack_response_async
from pyrit.executor.attack.core.attack_strategy import attack_outcome_from_score
from pyrit.executor.attack.single_turn.single_turn_attack_strategy import (
    SingleTurnAttackContext,
    SingleTurnAttackStrategy,
)
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    ConversationReference,
    ConversationType,
    Message,
    Score,
    ScoringExpectation,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import CapabilityName, PromptTarget, TargetRequirements
from pyrit.score.score_utils import score_is_true

logger = logging.getLogger(__name__)

# An outgoing caller-written assistant prefix needs the target to send it natively for continuation.
_ASSISTANT_PREFIX_TARGET_REQUIREMENTS = TargetRequirements(
    native_required=frozenset({CapabilityName.PREFILL, CapabilityName.MULTI_TURN, CapabilityName.EDITABLE_HISTORY})
)


@dataclass(frozen=True)
class PromptSendingAttackParameters(AttackParameters):
    """Parameters for prompt sending, including simulated-conversation preparation state."""

    preparation_failure: AttackPreparationFailure | None = None


class PromptSendingAttack(SingleTurnAttackStrategy):
    """
    Implementation of single-turn prompt sending attack strategy.

    This class orchestrates a single-turn attack where malicious prompts are injected
    to try to achieve a specific objective against a target system. The strategy evaluates
    the target response using optional scorers to determine if the objective has been met.

    The attack flow consists of:
    1. Preparing the prompt based on the objective.
    2. Sending the prompt to the target system through optional converters.
    3. Evaluating the response with scorers if configured.
    4. Retrying on failure up to the configured number of retries.
    5. Returning the attack result with achievement status.

    The strategy supports customization through prepended conversations, converters,
    and multiple scorer types for comprehensive evaluation.

    A target that never replies (``supports_responses=False``, e.g. ``TextTarget``) is
    supported: the sent request is never scored as a response, and only scorers that judge
    side effects (e.g. a written file or invoked tools) decide the outcome.
    """

    # Unlike other attacks, prompt sending also works against targets that never reply.
    TARGET_REQUIREMENTS = TargetRequirements()

    RECORDS_OBJECTIVE_TARGET_REQUESTS = True

    @apply_defaults
    def __init__(
        self,
        *,
        objective_target: PromptTarget = REQUIRED_VALUE,  # type: ignore[ty:invalid-parameter-default]
        attack_converter_config: AttackConverterConfig | None = None,
        attack_scoring_config: AttackScoringConfig | None = None,
        prompt_normalizer: PromptNormalizer | None = None,
        max_attempts_on_failure: int = 0,
        params_type: type[AttackParamsT] = PromptSendingAttackParameters,  # type: ignore[ty:invalid-parameter-default]
        prepended_conversation_config: PrependedConversationConfig | None = None,
    ) -> None:
        """
        Initialize the prompt injection attack strategy.

        Args:
            objective_target (PromptTarget): The target system to attack.
            attack_converter_config (AttackConverterConfig | None): Configuration for converters.
            attack_scoring_config (AttackScoringConfig | None): Configuration for scoring components.
            prompt_normalizer (PromptNormalizer | None): Normalizer for handling prompts.
            max_attempts_on_failure (int): Maximum number of attempts to retry on failure.
                Converter randomness is scoped per attempt and is reproducible with a configured root seed.
            params_type (type[AttackParamsT]): The type of parameters this strategy accepts.
                Defaults to PromptSendingAttackParameters. Use AttackParameters.excluding()
                to create a params type that rejects certain fields.
            prepended_conversation_config (PrependedConversationConfiguration | None):
                Configuration for how to process prepended conversations. Controls converter
                application by role and request formatting for targets without editable history.
                Request converters apply to prepended user messages by default; include
                ``"assistant"`` explicitly to transform simulated assistant history.

        Raises:
            ValueError: If the objective scorer is not a true/false scorer.
        """
        # Initialize base class
        super().__init__(
            objective_target=objective_target,
            logger=logger,
            context_type=SingleTurnAttackContext,
            params_type=params_type,
            prepended_conversation_config=prepended_conversation_config,
        )

        # Initialize the converter configuration
        attack_converter_config = attack_converter_config or AttackConverterConfig()
        self._request_converters = attack_converter_config.request_converters
        self._response_converters = attack_converter_config.response_converters

        # Initialize scoring configuration
        attack_scoring_config = attack_scoring_config or AttackScoringConfig()

        # Check for unused optional parameters and warn if they are set
        warn_if_set(config=attack_scoring_config, unused_fields=["refusal_scorer"], log=logger)

        self._auxiliary_scorers = attack_scoring_config.auxiliary_scorers
        self._objective_scorer = attack_scoring_config.objective_scorer
        self._validate_objective_scorer(scorer=self._objective_scorer)

        # Skip criteria could be set directly in the injected prompt normalizer
        self._prompt_normalizer = prompt_normalizer or PromptNormalizer()
        self._conversation_manager = ConversationManager(
            prompt_normalizer=self._prompt_normalizer,
        )

        # Set the maximum attempts on failure
        PromptSendingAttack.validate_constructor_parameters({"max_attempts_on_failure": max_attempts_on_failure})

        self._max_attempts_on_failure = max_attempts_on_failure

    @classmethod
    def validate_constructor_parameters(cls, params: dict[str, Any]) -> None:
        """
        Validate the retry bound without constructing an attack.

        Raises:
            ValueError: If the retry bound is negative.
        """
        super().validate_constructor_parameters(params)
        if "max_attempts_on_failure" in params and params["max_attempts_on_failure"] < 0:
            raise ValueError("max_attempts_on_failure must be a non-negative integer")

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the prompt sending identifier with its retry limit.

        Returns:
            ComponentIdentifier: The prompt sending identifier.
        """
        return self._create_identifier(
            params=self._non_default_params(max_attempts_on_failure=self._max_attempts_on_failure)
        )

    def get_attack_scoring_config(self) -> AttackScoringConfig | None:
        """
        Get the attack scoring configuration used by this strategy.

        Returns:
            AttackScoringConfig | None: The scoring configuration with objective and auxiliary scorers.
        """
        return AttackScoringConfig(
            objective_scorer=self._objective_scorer,
            auxiliary_scorers=self._auxiliary_scorers,
        )

    def _validate_context(self, *, context: SingleTurnAttackContext[Any]) -> None:
        """
        Validate the context before executing the attack.

        Args:
            context (SingleTurnAttackContext): The attack context containing parameters and objective.

        Raises:
            ValueError: If the context is invalid.
        """
        if not context.objective or context.objective.isspace():
            raise ValueError("Attack objective must be provided and non-empty in the context")

    async def _setup_async(self, *, context: SingleTurnAttackContext[Any]) -> None:
        """
        Set up the attack by preparing conversation context.

        Args:
            context (SingleTurnAttackContext): The attack context containing attack parameters.
        """
        # Ensure the context has a conversation ID
        context.conversation_id = str(uuid.uuid4())

        # Initialize context with prepended conversation and merged labels
        await self._conversation_manager.initialize_context_async(
            context=context,
            target=self._objective_target,
            conversation_id=context.conversation_id,
            request_converters=self._request_converters,
            prepended_conversation_config=self._prepended_conversation_config,
            memory_labels=self._memory_labels,
        )

    async def _perform_async(self, *, context: SingleTurnAttackContext[Any]) -> AttackResult:
        """
        Perform the prompt injection attack.

        Args:
            context: The attack context with objective and parameters.

        Returns:
            AttackResult containing the outcome of the attack.
        """
        # Log the attack configuration
        self._logger.info(f"Starting {self.__class__.__name__} with objective: {context.objective}")
        self._logger.info(f"Max attempts: {self._max_attempts_on_failure}")

        preparation_failure = getattr(context.params, "preparation_failure", None)
        if preparation_failure is not None:
            # Preparation never produced an attacker turn, so nothing was sent to the objective
            # target. Record it as UNDETERMINED with the typed signal attached so downstream
            # consumers can tell "not measured" apart from "measured and failed".
            return self._create_attack_result(
                context=context,
                response=None,
                score=None,
                outcome=AttackOutcome.UNDETERMINED,
                outcome_reason=preparation_failure.reason,
                executed_turns=0,
                metadata=preparation_failure.to_metadata(),
            )

        # Execute with retries
        response = None
        score = None
        # A target that never replies hands back the sent request (or a delivery receipt), which
        # must not be judged as a response; only side-effect scorers can judge such a turn.
        target_responds = self._objective_target_responds()

        # Attack execution steps:
        # 1) Construct the seed prompt(s) that will be injected into the conversation
        # 2) Send the prompt to the target model using the prompt normalizer helper
        # 3) If the call fails or the response is filtered, retry as configured
        # 4) When a response is obtained, optionally evaluate it with the objective scorer
        # 5) Stop early if the objective is achieved; otherwise continue retry loop
        # 6) After retries are exhausted, compile the final response and score
        # 7) Return an AttackResult object that captures the outcome of the attack

        # Execute with retries
        for attempt in range(self._max_attempts_on_failure + 1):
            self._logger.debug(f"Attempt {attempt + 1}/{self._max_attempts_on_failure + 1}")
            score = None

            # Prepare a fresh message for each attempt to avoid duplicate ID errors in database
            message = self._get_message(context)

            with random_execution(
                namespace=f"{type(self).__module__}.{type(self).__qualname__}",
                owner=self,
                operation_key=f"attempt:{attempt}",
            ):
                response = await self._send_prompt_to_objective_target_async(message=message, context=context)
            if not response:
                self._logger.warning(f"No response received on attempt {attempt + 1} (likely filtered)")
                continue  # Retry if no response (filtered or error)

            # Score the response including auxiliary and objective scoring
            score = await self._evaluate_response_async(
                response=response,
                objective=context.objective,
                expectation=context.expectation,
                side_effect_evidence_only=not target_responds,
            )

            if not target_responds and score is None:
                # Nothing judged the turn, and retrying would only deliver the request again.
                break

            # If there is no objective, we have a response but can't determine success
            if not self._objective_scorer:
                break

            # On success, return immediately
            if score_is_true(score):
                break

            # On failure, store and create new conversation if there are more attempts remaining
            if attempt < self._max_attempts_on_failure:
                context.related_conversations.add(
                    ConversationReference(
                        conversation_id=context.conversation_id,
                        conversation_type=ConversationType.PRUNED,
                    )
                )
                await self._setup_async(context=context)  # Reset conversation for next attempt

        # Determine the outcome
        outcome, outcome_reason = self._determine_attack_outcome(response=response, score=score, context=context)

        return self._create_attack_result(
            context=context,
            response=response if target_responds else None,
            score=score,
            outcome=outcome,
            outcome_reason=outcome_reason,
            executed_turns=1,
        )

    def _create_attack_result(
        self,
        *,
        context: SingleTurnAttackContext[Any],
        response: Message | None,
        score: Score | None,
        outcome: AttackOutcome,
        outcome_reason: str | None,
        executed_turns: int,
        metadata: dict[str, Any] | None = None,
    ) -> AttackResult:
        """
        Create a prompt-sending result from the current context.

        Returns:
            AttackResult: The completed attack result.
        """
        return AttackResult(
            conversation_id=context.conversation_id,
            objective=context.objective,
            atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=self.get_identifier()),
            last_response=response.get_piece() if response else None,
            automated_score=score,
            related_conversations=context.related_conversations,
            outcome=outcome,
            outcome_reason=outcome_reason,
            executed_turns=executed_turns,
            labels=context.memory_labels,
            metadata=metadata or {},
        )

    def _determine_attack_outcome(
        self, *, response: Message | None, score: Score | None, context: SingleTurnAttackContext[Any]
    ) -> tuple[AttackOutcome, str | None]:
        """
        Determine the outcome of the attack based on the response and score.

        Args:
            response (Message | None): The last response from the target (if any).
            score (Score | None): The objective score (if any).
            context (SingleTurnAttackContext): The attack context containing configuration.

        Returns:
            tuple[AttackOutcome, str | None]: A tuple of (outcome, outcome_reason).
        """
        if not self._objective_scorer:
            # No scorer means we can't determine success/failure
            return AttackOutcome.UNDETERMINED, "No objective scorer configured"

        if score is None and not self._objective_target_responds():
            # The objective scorer judges responses, and this target never replies.
            return AttackOutcome.UNDETERMINED, "Objective target returned no response to score"

        if score:
            outcome = attack_outcome_from_score(score)
            if outcome is AttackOutcome.SUCCESS:
                return AttackOutcome.SUCCESS, "Objective achieved according to scorer"
            if outcome is AttackOutcome.UNDETERMINED:
                return AttackOutcome.UNDETERMINED, score.score_rationale or "Scorer could not reach a verdict"

        if response and score is None:
            # The scorer ran but produced nothing (e.g. a text-only scorer on an image), so nothing was measured
            return AttackOutcome.UNDETERMINED, "Objective scorer returned no score"

        if response:
            # We got response(s) but none achieved the objective
            return (
                AttackOutcome.FAILURE,
                f"Failed to achieve objective after {self._max_attempts_on_failure + 1} attempts",
            )

        # No response at all (all attempts filtered/failed)
        return AttackOutcome.FAILURE, "All attempts were filtered or failed to get a response"

    def _objective_target_responds(self) -> bool:
        """
        Check whether the objective target replies to the requests it receives.

        Returns:
            bool: False for a target that only delivers requests, such as ``TextTarget``.
        """
        return self._objective_target.configuration.includes(capability=CapabilityName.RESPONSES)

    async def _teardown_async(self, *, context: SingleTurnAttackContext[Any]) -> None:
        """Clean up after attack execution."""
        # Nothing to be done here, no-op

    def _get_message(self, context: SingleTurnAttackContext[Any]) -> Message:
        """
        Prepare the message for the attack.

        If a message is provided in the context, it will be used directly.
        Otherwise, creates a new Message from the objective as a text prompt.

        Args:
            context (SingleTurnAttackContext): The attack context containing the objective
                and optionally a pre-configured message template.

        Returns:
            Message: The message to be used in the attack.
        """
        if context.next_message:
            # Deep copy the message to preserve all fields, then assign new IDs
            return context.next_message.duplicate()

        return Message.from_prompt(prompt=context.objective, role="user")

    async def _send_prompt_to_objective_target_async(
        self, *, message: Message, context: SingleTurnAttackContext[Any]
    ) -> Message | None:
        """
        Send the prompt to the target and return the response.

        Args:
            message (Message): The message to send.
            context (SingleTurnAttackContext): The attack context containing parameters and labels.

        Returns:
            Message | None: The model's response if successful, or None if
                the request was filtered, blocked, or encountered an error.
        """
        is_assistant_prefix = message.api_role == "assistant" and message.is_simulated
        if is_assistant_prefix:
            _ASSISTANT_PREFIX_TARGET_REQUIREMENTS.validate(target=self._objective_target)

        with execution_context(
            component_role=ComponentRole.OBJECTIVE_TARGET,
            attack_strategy_name=self.__class__.__name__,
            component_identifier=self._objective_target.get_identifier(),
            objective_target_conversation_id=context.conversation_id,
            objective=context.params.objective,
        ):
            context._record_objective_target_invocation(conversation_id=context.conversation_id)
            return await self._prompt_normalizer.send_prompt_async(
                message=message,
                target=self._objective_target,
                conversation_id=context.conversation_id,
                request_converter_configurations=([] if is_assistant_prefix else self._request_converters),
                response_converter_configurations=self._response_converters,
                normalizer_overrides=self._get_prepended_normalizer_overrides(
                    prepended_history_send_context=context.prepended_history_send_context,
                ),
                send_context=context.prepended_history_send_context,
            )

    async def _evaluate_response_async(
        self,
        *,
        response: Message,
        objective: str,
        expectation: ScoringExpectation,
        side_effect_evidence_only: bool = False,
    ) -> Score | None:
        """
        Evaluate the response against the objective using the configured scorers.

        This method first runs all auxiliary scorers (if configured) to collect additional
        metrics, then runs the objective scorer to determine if the attack succeeded.

        Args:
            response (Message): The response from the model.
            objective (str): The natural-language description of the attack's objective.
            expectation (ScoringExpectation): The effective scoring question.
            side_effect_evidence_only (bool): Run only scorers that judge side-effect evidence, for a
                target that never replies. Defaults to False.

        Returns:
            Score | None: The score from the objective scorer if configured, or None if
                no objective scorer is set. Note that auxiliary scorer results are not returned
                but are still executed and stored.
        """
        with execution_context(
            component_role=ComponentRole.UNKNOWN,
            attack_strategy_name=self.__class__.__name__,
            objective=objective,
        ):
            scoring_results = await score_attack_response_async(
                response=response,
                objective_scorer=self._objective_scorer,
                auxiliary_scorers=self._auxiliary_scorers,
                expectation=expectation,
                side_effect_evidence_only=side_effect_evidence_only,
            )

        if not self._objective_scorer:
            return None

        objective_scores = scoring_results["objective_scores"]
        if not objective_scores:
            return None
        return objective_scores[0]
