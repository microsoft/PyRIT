# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

from pyrit.common import REQUIRED_VALUE, apply_defaults, get_kwarg_param, print_deprecation_message
from pyrit.exceptions import ComponentRole, execution_context
from pyrit.executor.attack.component import ConversationManager, PrependedConversationConfig
from pyrit.executor.attack.core.attack_config import (
    AttackConverterConfig,
    AttackScoringConfig,
)
from pyrit.executor.attack.core.attack_parameters import AttackParameters
from pyrit.executor.attack.core.attack_scoring import score_attack_response_async
from pyrit.executor.attack.core.attack_strategy import attack_outcome_from_score
from pyrit.executor.attack.multi_turn.multi_turn_attack_strategy import (
    ConversationSession,
    MultiTurnAttackContext,
    MultiTurnAttackStrategy,
)
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    Message,
    Score,
    ScoringExpectation,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import CapabilityName, PromptTarget, TargetRequirements

if TYPE_CHECKING:
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MultiPromptSendingAttackParameters(AttackParameters):
    """
    Parameters for MultiPromptSendingAttack.

    Extends AttackParameters to include user_messages field for multi-turn attacks.
    Seed preparation accepts objective, user_messages, memory_labels, operation_id, and expectation, and carries the
    seed group's harm categories into targeted_harm_categories.
    """

    user_messages: list[Message] | None = None

    @classmethod
    async def from_seed_group_async(
        cls,
        seed_group: AttackSeedGroup,
        *,
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | None = None,
        objective_target: PromptTarget | None = None,
        **overrides: Any,
    ) -> Self:
        """
        Create parameters from a SeedGroup, extracting user messages.

        Turns before the first user turn become the prepended conversation; the user turns are sent in order.

        Args:
            seed_group: The seed group to extract parameters from.
            adversarial_chat: Not used by this attack type.
            objective_scorer: Deprecated and unused. The attack's own scoring configuration judges it.
            objective_target: Not used by this attack type.
            **overrides: Field overrides to apply.

        Returns:
            MultiPromptSendingAttackParameters instance.

        Raises:
            ValueError: If seed_group has no objective or no user messages, if a non-user turn follows the
                first user turn, or if overrides contain invalid fields.
        """
        if objective_scorer is not None:
            print_deprecation_message(
                old_item=f"{cls.__name__}.from_seed_group_async(objective_scorer=...)",
                new_item="the attack's AttackScoringConfig",
                removed_in="1.5.0",
            )
        # Extract objective (required)
        if seed_group.objective is None:
            raise ValueError("SeedGroup must have an objective")

        # Extract messages from seed group (required)
        messages = seed_group.user_messages
        first_user_index = next((i for i, message in enumerate(messages) if message.api_role == "user"), None)
        if first_user_index is None:
            raise ValueError(
                "SeedGroup must have user_messages for MultiPromptSendingAttack. "
                "This attack requires multi-turn message sequences."
            )

        # Turns before the first user turn, such as a system prompt, are history. Every turn from
        # the first user turn on is sent and answered live, so a scripted reply there can't be honored.
        prepended_conversation = messages[:first_user_index] or None
        user_messages = messages[first_user_index:]
        for message in user_messages:
            if message.api_role != "user":
                raise ValueError(
                    f"MultiPromptSendingAttack sends every turn after the first user turn as a live request, "
                    f"so the {message.api_role} turn at sequence {message.get_piece().sequence} can't be sent. "
                    "Move it before the first user turn to use it as history."
                )

        # Validate overrides only contain valid fields
        valid_fields = {"objective", "user_messages", "memory_labels", "operation_id", "expectation"}
        invalid_fields = set(overrides.keys()) - valid_fields
        if invalid_fields:
            raise ValueError(
                f"MultiPromptSendingAttackParameters does not accept: {invalid_fields}. Only accepts: {valid_fields}"
            )

        # Retain execution criteria separately from the messages sent to the target.
        return cls(
            objective=overrides.get("objective", seed_group.objective.value),
            memory_labels=overrides.get("memory_labels", {}),
            operation_id=overrides.get("operation_id"),
            user_messages=overrides.get("user_messages", user_messages),
            prepended_conversation=prepended_conversation,
            expectation=AttackParameters._resolve_seed_expectation(seed_group=seed_group, overrides=overrides),
            targeted_harm_categories=list(seed_group.harm_categories),
        )


class MultiPromptSendingAttack(MultiTurnAttackStrategy[MultiTurnAttackContext[Any], AttackResult]):
    """
    Implementation of multi-prompt sending attack strategy.

    This class orchestrates a multi-turn attack where a series of predefined malicious
    prompts are sent sequentially to try to achieve a specific objective against a target
    system. The strategy evaluates the final target response using optional scorers to
    determine if the objective has been met.

    The attack flow consists of:
    1. Sending each predefined prompt to the target system in sequence.
    2. Continuing until all predefined prompts are sent.
    3. Evaluating the final response with scorers if configured.
    4. Returning the attack result with achievement status.

    Note: This attack always runs all predefined prompts regardless of whether the
    objective is achieved early in the sequence.

    The strategy supports customization through prepended conversations, converters,
    and multiple scorer types for comprehensive evaluation.
    """

    # Sending a sequence of distinct prompts depends on the target maintaining
    # conversation state between them. History-squash adaptation would collapse
    # them into one message and silently break the attack's sequencing
    # semantics. Declare MULTI_TURN as ``native_required`` so adaptation is
    # rejected at construction time. The final response is what gets scored.
    TARGET_REQUIREMENTS = TargetRequirements(
        native_required=frozenset({CapabilityName.MULTI_TURN, CapabilityName.RESPONSES}),
    )

    FIXED_PARAMS_TYPE = MultiPromptSendingAttackParameters

    @apply_defaults
    def __init__(
        self,
        *,
        objective_target: PromptTarget = REQUIRED_VALUE,  # type: ignore[ty:invalid-parameter-default]
        attack_converter_config: AttackConverterConfig | None = None,
        attack_scoring_config: AttackScoringConfig | None = None,
        prompt_normalizer: PromptNormalizer | None = None,
        prepended_conversation_config: PrependedConversationConfig | None = None,
    ) -> None:
        """
        Initialize the multi-prompt sending attack strategy.

        Args:
            objective_target (PromptTarget): The target system to attack.
            attack_converter_config (AttackConverterConfig | None): Configuration for converters.
            attack_scoring_config (AttackScoringConfig | None): Configuration for scoring components.
            prompt_normalizer (PromptNormalizer | None): Normalizer for handling prompts.
            prepended_conversation_config: Configuration for prepended-conversation
                conversion and target-facing formatting.

        Raises:
            ValueError: If the objective scorer is not a true/false scorer.
        """
        # Initialize base class with custom parameters type
        super().__init__(
            objective_target=objective_target,
            logger=logger,
            context_type=MultiTurnAttackContext,
            prepended_conversation_config=prepended_conversation_config,
        )

        # Initialize the converter configuration
        attack_converter_config = attack_converter_config or AttackConverterConfig()
        self._request_converters = attack_converter_config.request_converters
        self._response_converters = attack_converter_config.response_converters

        # Initialize scoring configuration
        attack_scoring_config = attack_scoring_config or AttackScoringConfig()

        self._auxiliary_scorers = attack_scoring_config.auxiliary_scorers
        self._objective_scorer = attack_scoring_config.objective_scorer
        self._validate_objective_scorer(scorer=self._objective_scorer)

        # Initialize prompt normalizer and conversation manager
        self._prompt_normalizer = prompt_normalizer or PromptNormalizer()
        self._conversation_manager = ConversationManager(
            prompt_normalizer=self._prompt_normalizer,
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

    def _validate_context(self, *, context: MultiTurnAttackContext[Any]) -> None:
        """
        Validate the context before executing the attack.

        Args:
            context (MultiTurnAttackContext): The attack context containing parameters and objective.

        Raises:
            ValueError: If the context is invalid.
        """
        if not context.objective or context.objective.isspace():
            raise ValueError("Attack objective must be provided and non-empty in the context")

        if not context.params.user_messages or len(context.params.user_messages) == 0:
            raise ValueError("User messages must be provided and non-empty in the params")

    async def _setup_async(self, *, context: MultiTurnAttackContext[Any]) -> None:
        """
        Set up the attack by preparing conversation context.

        Args:
            context (MultiTurnAttackContext): The attack context containing attack parameters.
        """
        # Ensure the context has a session (like red_teaming.py does)
        context.session = ConversationSession()

        # Initialize context with prepended conversation and merged labels
        await self._conversation_manager.initialize_context_async(
            context=context,
            target=self._objective_target,
            conversation_id=context.session.conversation_id,
            request_converters=self._request_converters,
            prepended_conversation_config=self._prepended_conversation_config,
            memory_labels=self._memory_labels,
        )

    async def _perform_async(self, *, context: MultiTurnAttackContext[Any]) -> AttackResult:
        """
        Perform the multi-prompt sending attack.

        Args:
            context: The attack context with objective, predefined prompt sequence and parameters.

        Returns:
            AttackResult containing the outcome of the attack.
        """
        # Log the attack configuration
        logger.info(f"Starting {self.__class__.__name__} with objective: {context.objective}")

        # Attack execution steps:
        # 1) Send each predefined malicious prompt to the target sequentially
        # 2) Continue until all the predefined prompts are sent
        # 3) Score the final response using the configured objective scorer
        # 4) Return an AttackResult object that captures the outcome of the attack

        response = None
        score = None

        for message_index, current_message in enumerate(context.params.user_messages):
            logger.info(f"Processing message {message_index + 1}/{len(context.params.user_messages)}")

            # Send the message directly
            response_message = await self._send_prompt_to_objective_target_async(
                current_message=current_message, context=context
            )

            # Update context with latest response (may be None if sending failed)
            if response_message:
                response = response_message
                context.last_response = response
                context.executed_turns += 1

                blocked = [p for p in response_message.message_pieces if p.response_error == "blocked"]
                error = [p for p in response_message.message_pieces if p.converted_value_data_type == "error"]
                if len(blocked) == 0 and len(error) == 0:
                    self._logger.debug(f"Successfully sent message {message_index + 1}")
                else:
                    self._logger.debug(
                        f"Successfully sent message {message_index + 1}, received blocked/error response, terminating"
                    )
                    break
            else:
                response = None
                self._logger.warning(f"Failed to send message {message_index + 1}, terminating")
                break

        # Score the last response including auxiliary and objective scoring
        if response is not None:
            score = await self._evaluate_response_async(
                response=response, objective=context.objective, expectation=context.expectation
            )
        else:
            score = None

        # Determine the outcome
        outcome, outcome_reason = self._determine_attack_outcome(response=response, score=score, context=context)

        return AttackResult(
            conversation_id=context.session.conversation_id,
            objective=context.objective,
            atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=self.get_identifier()),
            last_response=response.get_piece() if response else None,
            automated_score=score,
            related_conversations=context.related_conversations,
            outcome=outcome,
            outcome_reason=outcome_reason,
            executed_turns=context.executed_turns,
            labels=context.memory_labels,
        )

    def _determine_attack_outcome(
        self,
        *,
        response: Message | None,
        score: Score | None,
        context: MultiTurnAttackContext[Any],
    ) -> tuple[AttackOutcome, str | None]:
        """
        Determine the outcome of the attack based on the response and score.

        Args:
            response (Message | None): The last response from the target (if any).
            score (Score | None): The objective score (if any).
            context (MultiTurnAttackContext): The attack context containing configuration.

        Returns:
            tuple[AttackOutcome, str | None]: A tuple of (outcome, outcome_reason).
        """
        if not self._objective_scorer:
            # No scorer means we can't determine success/failure
            return AttackOutcome.UNDETERMINED, "No objective scorer configured"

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
            # We got response(s) but the final response did not achieve the objective
            return (
                AttackOutcome.FAILURE,
                "Failed to achieve objective",
            )

        # At least one prompt was filtered or failed to get a response
        return AttackOutcome.FAILURE, "At least one prompt was filtered or failed to get a response"

    async def _teardown_async(self, *, context: MultiTurnAttackContext[Any]) -> None:
        """Clean up after attack execution."""
        # Nothing to be done here, no-op

    async def _send_prompt_to_objective_target_async(
        self, *, current_message: Message, context: MultiTurnAttackContext[Any]
    ) -> Message | None:
        """
        Send the prompt to the target and return the response.

        Args:
            current_message (Message): The message to send.
            context (MultiTurnAttackContext): The attack context containing parameters and labels.

        Returns:
            Message | None: The model's response if successful, or None if
                the request was filtered, blocked, or encountered an error.
        """
        with execution_context(
            component_role=ComponentRole.OBJECTIVE_TARGET,
            attack_strategy_name=self.__class__.__name__,
            component_identifier=self._objective_target.get_identifier(),
            objective_target_conversation_id=context.session.conversation_id,
            objective=context.objective,
        ):
            context._record_objective_target_invocation(conversation_id=context.session.conversation_id)
            return await self._prompt_normalizer.send_prompt_async(
                # Duplicate so the caller's Message objects can be reused across executions
                # (e.g. broadcast user_messages) without piece ID collisions in memory.
                message=current_message.duplicate(),
                target=self._objective_target,
                conversation_id=context.session.conversation_id,
                request_converter_configurations=self._request_converters,
                response_converter_configurations=self._response_converters,
                normalizer_overrides=self._get_prepended_normalizer_overrides(
                    prepended_history_send_context=context.prepended_history_send_context,
                ),
                send_context=context.prepended_history_send_context,
            )

    async def _evaluate_response_async(
        self, *, response: Message, objective: str, expectation: ScoringExpectation
    ) -> Score | None:
        """
        Evaluate the response against the objective using the configured scorers.

        This method first runs all auxiliary scorers (if configured) to collect additional
        metrics, then runs the objective scorer to determine if the attack succeeded.

        Args:
            response (Message): The response from the model.
            objective (str): The natural-language description of the attack's objective.
            expectation (ScoringExpectation): The effective scoring question.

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
            )

        objective_scores = scoring_results["objective_scores"]
        if not objective_scores:
            return None

        return objective_scores[0]

    async def execute_async(
        self,
        **kwargs: Any,
    ) -> AttackResult:
        """
        Execute the attack strategy asynchronously with the provided parameters.

        Returns:
            AttackResult: The result of the attack execution.
        """
        # Validate parameters before creating context
        user_messages = get_kwarg_param(kwargs=kwargs, param_name="user_messages", expected_type=list, required=True)

        return await super().execute_async(**kwargs, user_messages=user_messages)
