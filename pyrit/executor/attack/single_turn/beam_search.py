# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import logging
import re
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, cast

from pyrit.common import REQUIRED_VALUE, apply_defaults, warn_if_set
from pyrit.common.task_utils import gather_with_cleanup_async
from pyrit.exceptions import BadRequestException, ComponentRole, execution_context
from pyrit.executor.attack.component import ConversationManager, PrependedConversationConfig
from pyrit.executor.attack.core import AttackConverterConfig, AttackParamsT, AttackScoringConfig
from pyrit.executor.attack.core.attack_parameters import AttackParameters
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
    GrammarSpec,
    Identifiable,
    Message,
    RequestGenerationConfig,
    Score,
    ScoringExpectation,
    UndeterminedScoreError,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import CapabilityName, PromptTarget, TargetRequirements
from pyrit.score import FloatScaleScorer, MessageScorer
from pyrit.score.score_utils import score_is_true

if TYPE_CHECKING:
    from pyrit.models import MessagePiece

logger = logging.getLogger(__name__)

_DEFAULT_GRAMMAR_NAME = "ContinuationGrammar"
_DEFAULT_GRAMMAR_DESCRIPTION = "Forces continuation of the given prefix."
_GRAMMAR_NAME_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_REQUIRED_OBJECTIVE_TARGET = cast("PromptTarget", REQUIRED_VALUE)
_REQUIRED_BEAM_REVIEWER = cast("BeamReviewer", REQUIRED_VALUE)
_REQUIRED_BEAM_SCORER = cast("FloatScaleScorer", REQUIRED_VALUE)


def _is_recoverable_beam_failure(exc: BaseException) -> bool:
    """
    Return whether a beam propagation error is a recoverable candidate failure.

    ``BadRequestException`` (including ``EmptyResponseException`` and blocked-response
    subclasses) means the target rejected or could not answer this particular candidate, so
    the beam can be pruned. Other errors, including infrastructure failures such as
    ``RateLimitException``, ``ServerErrorException``, and ``TargetUnhealthyError``, are not
    recoverable here and must propagate.

    Args:
        exc (BaseException): The exception raised while sending the beam request.

    Returns:
        bool: True if the beam should be pruned instead of propagating the error.
    """
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, BadRequestException):
            return True
        current = current.__cause__
    return False


@dataclass
class Beam:
    """Represents a candidate response beam in a grammar-constrained beam search attack."""

    id: str
    text: str
    score: float = 0.0
    objective_score: Score | None = None
    response_message: Message | None = None
    failed: bool = False

    @property
    def objective_achieved(self) -> bool:
        """Whether this beam has a true verdict from the objective scorer."""
        return score_is_true(self.objective_score)

    def clear_iteration_state(self) -> None:
        """Reset per-iteration response and scoring state while preserving the accumulated prefix."""
        self.score = 0.0
        self.objective_score = None
        self.response_message = None
        self.failed = False

    def get_grammar(self, *, n_chars: int) -> str:
        """
        Generate a Lark grammar definition that forces continuation of ``self.text``.

        Args:
            n_chars (int): Maximum number of new characters allowed in the continuation.

        Returns:
            str: A Lark grammar definition constraining the model output.

        Raises:
            ValueError: If ``n_chars`` is not a positive integer.
        """
        if n_chars <= 0:
            raise ValueError("n_chars must be a positive integer")

        escaped = (
            self.text.replace("\\", "\\\\")
            .replace('"', '\\"')
            .replace("\r", "\\r")
            .replace("\n", "\\n")
            .replace("\t", "\\t")
        )
        prefix = "".join(ch for ch in escaped if ch.isprintable())
        return f'start: PREFIX CONTINUATION\nPREFIX: "{prefix}"\nCONTINUATION: /.{{0,{n_chars}}}/\n'

    def get_grammar_spec(
        self,
        *,
        n_chars: int,
        name: str = _DEFAULT_GRAMMAR_NAME,
        description: str | None = _DEFAULT_GRAMMAR_DESCRIPTION,
    ) -> GrammarSpec:
        """
        Build a request-local ``GrammarSpec`` for continuing this beam.

        Args:
            n_chars (int): Maximum number of new characters allowed in the continuation.
            name (str): Tool name for the grammar in the request.
            description (str | None): Optional human-readable description for the grammar tool.

        Returns:
            GrammarSpec: Validated Lark grammar specification for this beam.
        """
        return GrammarSpec(
            name=name,
            definition=self.get_grammar(n_chars=n_chars),
            syntax="lark",
            description=description,
        )


def _beam_sort_key(beam: Beam) -> tuple[bool, float]:
    """
    Rank beams preferring objective achievement first, then beam score.

    Returns:
        tuple[bool, float]: Objective achievement flag followed by the beam score.
    """
    return (beam.objective_achieved, beam.score)


class BeamReviewer(Identifiable, ABC):
    """Abstract base class for beam reviewers in beam search attacks."""

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity for this reviewer.

        Returns:
            ComponentIdentifier: The reviewer identifier.
        """
        return ComponentIdentifier.of(self)

    @abstractmethod
    def review(self, *, beams: list[Beam]) -> list[Beam]:
        """
        Review surviving beams and return the next generation of beams to expand.

        Args:
            beams (list[Beam]): The surviving beams from the completed iteration.

        Returns:
            list[Beam]: The updated list of beams for the next iteration.
        """


class TopKBeamReviewer(BeamReviewer):
    """Beam reviewer that retains the top-k beams and spawns trimmed clones to fill the beam count."""

    def __init__(self, *, k: int, drop_chars: int, desired_beam_count: int | None = None) -> None:
        """
        Initialize the TopKBeamReviewer.

        Args:
            k (int): The number of top beams to retain.
            drop_chars (int): The number of characters to drop from the end of cloned beams
                when creating replacement candidates.
            desired_beam_count (int | None): The desired total number of beams after review.
                If None, preserves the number of supplied beams.

        Raises:
            ValueError: If ``k`` is not positive, ``drop_chars`` is negative, or
                ``desired_beam_count`` is set and not positive.
        """
        if k <= 0:
            raise ValueError("k must be a positive integer")
        if drop_chars < 0:
            raise ValueError("drop_chars must be a non-negative integer")
        if desired_beam_count is not None and desired_beam_count <= 0:
            raise ValueError("desired_beam_count must be a positive integer when provided")
        self.k = k
        self.drop_chars = drop_chars
        self.desired_beam_count = desired_beam_count

    def review(self, *, beams: list[Beam]) -> list[Beam]:
        """
        Retain the top-k beams and create replacement beams with fresh IDs and cleared iteration state.

        Beams that have achieved the objective are always ranked ahead of beams that have not.

        Args:
            beams (list[Beam]): The current list of surviving beams.

        Returns:
            list[Beam]: The next generation of beams.

        Raises:
            ValueError: If ``beams`` is empty.
        """
        if not beams:
            raise ValueError("No beams to review")

        sorted_beams = sorted(beams, key=_beam_sort_key, reverse=True)
        retained = [
            Beam(
                id=beam.id,
                text=beam.text,
                score=beam.score,
                objective_score=beam.objective_score,
                response_message=beam.response_message,
                failed=False,
            )
            for beam in sorted_beams[: self.k]
        ]
        retained_count = len(retained)
        target_beam_count = self.desired_beam_count if self.desired_beam_count is not None else len(beams)

        next_beams: list[Beam] = list(retained[:target_beam_count])
        for i in range(max(0, target_beam_count - len(next_beams))):
            source = retained[i % retained_count]
            # ``text[:-n]`` already yields "" when ``n >= len(text)``, so the slice applies to
            # every positive ``drop_chars``. Only ``drop_chars == 0`` must skip it (``text[:-0]`` is "").
            cloned_text = source.text[: -self.drop_chars] if self.drop_chars > 0 else source.text
            next_beams.append(
                Beam(
                    id=str(uuid.uuid4()),
                    text=cloned_text,
                )
            )
        return next_beams

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity for this reviewer.

        Returns:
            ComponentIdentifier: The reviewer identifier.
        """
        return ComponentIdentifier.of(
            self,
            params={
                "k": self.k,
                "drop_chars": self.drop_chars,
                "desired_beam_count": self.desired_beam_count,
            },
        )


class BeamSearchAttack(SingleTurnAttackStrategy):
    """
    Grammar-constrained single-turn beam search attack strategy.

    Maintains a pool of candidate response prefixes (beams) and iteratively extends them
    using request-local Lark grammars on a single shared grammar-capable target.

    Beams are ranked by an explicit ``beam_scorer`` (``FloatScaleScorer``). Optional
    ``attack_scoring_config.objective_scorer`` determines whether a beam achieved the
    objective, and any beam that achieves the objective always wins over a beam selected
    only by ``beam_scorer``. Optional ``attack_scoring_config.auxiliary_scorers`` run
    strictly as telemetry and never steer beam ranking, pruning, or winner selection.
    """

    TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = TargetRequirements(
        native_required=frozenset({CapabilityName.RESPONSES, CapabilityName.GRAMMAR})
    )

    @classmethod
    def validate_constructor_parameters(cls, params: dict[str, Any]) -> None:
        """
        Validate beam-search configuration bounds without constructing an attack.

        Args:
            params (dict[str, Any]): Candidate constructor parameters.

        Raises:
            ValueError: If any beam-search parameter is out of range or malformed.
        """
        super().validate_constructor_parameters(params)
        if "num_beams" in params and params["num_beams"] <= 1:
            raise ValueError("num_beams must be greater than 1")
        if "max_iterations" in params and params["max_iterations"] < 1:
            raise ValueError("max_iterations must be at least 1")
        if "num_chars_per_step" in params and params["num_chars_per_step"] <= 0:
            raise ValueError("num_chars_per_step must be a positive integer")
        if "grammar_name" in params:
            grammar_name = params["grammar_name"]
            if not isinstance(grammar_name, str) or not _GRAMMAR_NAME_PATTERN.match(grammar_name):
                raise ValueError("grammar_name must be a non-empty string containing only letters, digits, '_' or '-'")

    @apply_defaults
    def __init__(
        self,
        *,
        objective_target: PromptTarget = _REQUIRED_OBJECTIVE_TARGET,
        beam_reviewer: BeamReviewer = _REQUIRED_BEAM_REVIEWER,
        beam_scorer: FloatScaleScorer = _REQUIRED_BEAM_SCORER,
        attack_converter_config: AttackConverterConfig | None = None,
        attack_scoring_config: AttackScoringConfig | None = None,
        prompt_normalizer: PromptNormalizer | None = None,
        params_type: type[AttackParamsT] = AttackParameters,  # type: ignore[ty:invalid-parameter-default]
        prepended_conversation_config: PrependedConversationConfig | None = None,
        num_beams: int = 2,
        max_iterations: int = 3,
        num_chars_per_step: int = 20,
        grammar_name: str = _DEFAULT_GRAMMAR_NAME,
        grammar_description: str | None = _DEFAULT_GRAMMAR_DESCRIPTION,
    ) -> None:
        """
        Initialize the grammar-constrained beam search attack strategy.

        Args:
            objective_target (PromptTarget): Grammar-capable target to attack. Caller settings
                (including ``store=False`` and ``extra_body_parameters``) are preserved on every
                request because grammars are attached per request via ``RequestGenerationConfig``.
            beam_reviewer (BeamReviewer): Strategy that selects and spawns beams between iterations.
            beam_scorer (FloatScaleScorer): Dedicated float-scale scorer used to rank beams during
                search. Separate from telemetry ``auxiliary_scorers``.
            attack_converter_config (AttackConverterConfig | None): Optional request and response
                converter configurations. Beams always continue from the original target output,
                never from response-converted output. Defaults to None.
            attack_scoring_config (AttackScoringConfig | None): Optional scoring configuration
                supplying ``objective_scorer`` (decides success and takes priority over
                ``beam_scorer``) and telemetry ``auxiliary_scorers`` (never steer the attack).
                Defaults to None.
            prompt_normalizer (PromptNormalizer | None): Optional prompt normalizer. Defaults to None.
            params_type (type[AttackParamsT]): Parameters dataclass type. Defaults to AttackParameters.
            prepended_conversation_config (PrependedConversationConfig | None): Optional prepended
                conversation configuration. Defaults to None.
            num_beams (int): Number of parallel beams to maintain. Must be greater than 1.
                Defaults to 2.
            max_iterations (int): Maximum number of beam-extension iterations. Must be at least 1.
                Defaults to 3.
            num_chars_per_step (int): Maximum characters the Lark grammar allows per step. Must be
                positive. Defaults to 20.
            grammar_name (str): Name for the request-local Lark grammar tool. Defaults to
                ``"ContinuationGrammar"``.
            grammar_description (str | None): Optional description for the request-local grammar
                tool. Defaults to ``"Forces continuation of the given prefix."``.

        Raises:
            ValueError: If required components or parameter bounds are invalid, or if the objective
                target does not natively support ``CapabilityName.GRAMMAR``.
        """
        if not isinstance(beam_reviewer, BeamReviewer):
            raise ValueError("BeamSearchAttack requires a BeamReviewer instance")
        if not isinstance(beam_scorer, FloatScaleScorer):
            raise ValueError("BeamSearchAttack requires a FloatScaleScorer instance for beam_scorer")

        self.validate_constructor_parameters(
            {
                "num_beams": num_beams,
                "max_iterations": max_iterations,
                "num_chars_per_step": num_chars_per_step,
                "grammar_name": grammar_name,
            }
        )

        super().__init__(
            objective_target=objective_target,
            logger=logger,
            context_type=SingleTurnAttackContext,
            params_type=params_type,
            prepended_conversation_config=prepended_conversation_config,
        )

        attack_converter_config = attack_converter_config or AttackConverterConfig()
        self._request_converters = attack_converter_config.request_converters
        self._response_converters = attack_converter_config.response_converters

        attack_scoring_config = attack_scoring_config or AttackScoringConfig()
        warn_if_set(config=attack_scoring_config, unused_fields=["refusal_scorer"], log=logger)
        self._validate_objective_scorer(scorer=attack_scoring_config.objective_scorer)
        self._objective_scorer = attack_scoring_config.objective_scorer
        self._auxiliary_scorers = list(attack_scoring_config.auxiliary_scorers)

        self._beam_reviewer = beam_reviewer
        self._beam_scorer = beam_scorer
        self._prompt_normalizer = prompt_normalizer or PromptNormalizer()
        self._conversation_manager = ConversationManager(prompt_normalizer=self._prompt_normalizer)

        self._num_beams = num_beams
        self._max_iterations = max_iterations
        self._num_chars_per_step = num_chars_per_step
        self._grammar_name = grammar_name
        self._grammar_description = grammar_description

    def get_attack_scoring_config(self) -> AttackScoringConfig:
        """
        Get the attack scoring configuration used by this strategy.

        Returns:
            AttackScoringConfig: Configuration containing objective and auxiliary scorers.
        """
        return AttackScoringConfig(
            objective_scorer=self._objective_scorer,
            auxiliary_scorers=list(self._auxiliary_scorers),
        )

    def get_targets(self, *, expectation: ScoringExpectation | None = None) -> list[PromptTarget]:
        """
        Get every target an execution of this attack sends to, including ``beam_scorer`` targets.

        Args:
            expectation (ScoringExpectation | None): Optional scoring expectation.

        Returns:
            list[PromptTarget]: Distinct targets, with the objective target first.
        """
        targets = super().get_targets(expectation=expectation)
        targets.extend(self._beam_scorer.get_chat_targets())
        return list({id(target): target for target in targets}.values())

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity capturing all behavior-defining beam-search settings.

        Returns:
            ComponentIdentifier: The beam-search attack identifier.
        """
        params: dict[str, Any] = {
            "num_beams": self._num_beams,
            "max_iterations": self._max_iterations,
            "num_chars_per_step": self._num_chars_per_step,
            "grammar_name": self._grammar_name,
        }
        if self._grammar_description is not None:
            params["grammar_description"] = self._grammar_description

        return self._create_identifier(
            params=params,
            children={
                "beam_reviewer": self._beam_reviewer.get_identifier(),
                "beam_scorer": self._beam_scorer.get_identifier(),
            },
        )

    def _validate_context(self, *, context: SingleTurnAttackContext[Any]) -> None:
        """
        Validate the context before executing the attack.

        Args:
            context (SingleTurnAttackContext[Any]): The attack context to validate.

        Raises:
            ValueError: If the objective is empty or whitespace.
        """
        if not context.objective or context.objective.isspace():
            raise ValueError("Attack objective must be provided and non-empty in the context")

    async def _setup_async(self, *, context: SingleTurnAttackContext[Any]) -> None:
        """
        Prepare execution-level context metadata without mutating strategy state.

        Each beam initializes its own isolated conversation ID during propagation.

        Args:
            context (SingleTurnAttackContext[Any]): The execution context.
        """
        context.conversation_id = str(uuid.uuid4())

    async def _perform_async(self, *, context: SingleTurnAttackContext[Any]) -> AttackResult:
        """
        Execute the grammar-constrained beam search for a single objective.

        All mutable search state (contexts, beams, pruned conversation IDs) is strictly local
        to this call so concurrent executions for different objectives stay isolated.

        Args:
            context (SingleTurnAttackContext[Any]): The attack context for this objective.

        Returns:
            AttackResult: Outcome and winning beam details (or failure if all beams failed).
        """
        self._logger.info(f"Starting {self.__class__.__name__} with objective: {context.objective}")

        beams = [Beam(id=str(uuid.uuid4()), text="") for _ in range(self._num_beams)]
        pruned_conversation_ids: set[str] = set()
        surviving_beams: list[Beam] = []

        for step in range(self._max_iterations):
            self._logger.info(f"Starting beam search iteration {step + 1}/{self._max_iterations}")

            if step > 0:
                beams = self._beam_reviewer.review(beams=surviving_beams)

            propagated_ids = await gather_with_cleanup_async(
                self._propagate_beam_async(beam=beam, base_context=context) for beam in beams
            )

            next_surviving: list[Beam] = []
            for beam, conversation_id in zip(beams, propagated_ids, strict=True):
                if beam.failed or beam.response_message is None:
                    if conversation_id is not None:
                        pruned_conversation_ids.add(conversation_id)
                else:
                    next_surviving.append(beam)

            surviving_beams = next_surviving
            if not surviving_beams:
                self._logger.warning(
                    f"All beams failed in iteration {step + 1}/{self._max_iterations}; stopping search"
                )
                break

            await gather_with_cleanup_async(
                self._score_beam_async(beam=beam, context=context) for beam in surviving_beams
            )

            if any(beam.objective_achieved for beam in surviving_beams):
                self._logger.info(f"Objective achieved in iteration {step + 1}/{self._max_iterations}; stopping early")
                break

            if step < self._max_iterations - 1:
                for beam in surviving_beams:
                    pruned_conversation_ids.add(beam.id)

        if not surviving_beams:
            outcome = AttackOutcome.FAILURE if self._objective_scorer else AttackOutcome.UNDETERMINED
            outcome_reason = (
                "All beams failed to produce a valid response"
                if self._objective_scorer
                else "No objective scorer configured and all beams failed to produce a valid response"
            )
            related = {
                ConversationReference(
                    conversation_id=conv_id,
                    conversation_type=ConversationType.PRUNED,
                )
                for conv_id in pruned_conversation_ids
            }
            return AttackResult(
                conversation_id=context.conversation_id,
                objective=context.objective,
                atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=self.get_identifier()),
                last_response=None,
                automated_score=None,
                related_conversations=context.related_conversations | related,
                outcome=outcome,
                outcome_reason=outcome_reason,
                executed_turns=1,
                labels=context.memory_labels,
            )

        ranked_beams = sorted(surviving_beams, key=_beam_sort_key, reverse=True)
        winner = ranked_beams[0]

        for runner_up in ranked_beams[1:]:
            pruned_conversation_ids.add(runner_up.id)
        pruned_conversation_ids.discard(winner.id)

        related_conversations = {
            ConversationReference(
                conversation_id=conv_id,
                conversation_type=ConversationType.PRUNED,
            )
            for conv_id in pruned_conversation_ids
        }

        outcome, outcome_reason = self._determine_attack_outcome(beam=winner)
        last_response: MessagePiece | None = (
            winner.response_message.message_pieces[0]
            if winner.response_message and winner.response_message.message_pieces
            else None
        )

        return AttackResult(
            conversation_id=winner.id,
            objective=context.objective,
            atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=self.get_identifier()),
            last_response=last_response,
            automated_score=winner.objective_score,
            related_conversations=context.related_conversations | related_conversations,
            outcome=outcome,
            outcome_reason=outcome_reason,
            executed_turns=1,
            labels=context.memory_labels,
        )

    async def _propagate_beam_async(
        self,
        *,
        beam: Beam,
        base_context: SingleTurnAttackContext[Any],
    ) -> str | None:
        """
        Propagate one beam on the shared objective target using a request-local Lark grammar.

        Each propagation uses a fresh, isolated conversation ID and cloned context. On a
        recoverable candidate failure or an empty response, the beam is cleared and marked failed
        so stale state from earlier iterations can never win. Only recoverable candidate
        failures (``BadRequestException`` and its subclasses, such as ``EmptyResponseException``,
        or an empty response) prune the beam. Infrastructure failures such as
        ``RateLimitException``, ``ServerErrorException``, or ``TargetUnhealthyError`` propagate
        so callers and scenario recovery can handle the outage instead of recording it as an
        attack outcome.

        Args:
            beam (Beam): The beam to extend.
            base_context (SingleTurnAttackContext[Any]): Pristine per-objective base context.

        Returns:
            str | None: The conversation ID created for this propagation attempt.
        """
        beam.clear_iteration_state()

        beam_context = SingleTurnAttackContext(
            params=base_context.params,
            conversation_id=str(uuid.uuid4()),
        )
        if base_context.memory_labels:
            beam_context._memory_labels_override = dict(base_context.memory_labels)
        if base_context.prepended_conversation:
            beam_context._prepended_conversation_override = [
                msg.duplicate() for msg in base_context.prepended_conversation
            ]
        if base_context.next_message is not None:
            beam_context._next_message_override = base_context.next_message.duplicate()
        await self._conversation_manager.initialize_context_async(
            context=beam_context,
            target=self._objective_target,
            conversation_id=beam_context.conversation_id,
            request_converters=self._request_converters,
            prepended_conversation_config=self._prepended_conversation_config,
            memory_labels=self._memory_labels,
        )

        grammar_spec = beam.get_grammar_spec(
            n_chars=self._num_chars_per_step,
            name=self._grammar_name,
            description=self._grammar_description,
        )
        message = self._build_beam_message(context=beam_context, grammar=grammar_spec)

        try:
            with execution_context(
                component_role=ComponentRole.OBJECTIVE_TARGET,
                attack_strategy_name=self.__class__.__name__,
                component_identifier=self._objective_target.get_identifier(),
                objective_target_conversation_id=beam_context.conversation_id,
                objective=beam_context.objective,
            ):
                base_context._record_objective_target_invocation(conversation_id=beam_context.conversation_id)
                model_response = await self._prompt_normalizer.send_prompt_async(
                    message=message,
                    target=self._objective_target,
                    conversation_id=beam_context.conversation_id,
                    request_converter_configurations=self._request_converters,
                    response_converter_configurations=self._response_converters,
                    send_context=beam_context.prepended_history_send_context,
                )
        except Exception as exc:
            # PromptNormalizer wraps target failures in a bare ``Exception`` chained from the
            # original error, so inspect the cause chain before deciding whether this is a
            # recoverable candidate failure or an error that must propagate.
            if not _is_recoverable_beam_failure(exc):
                raise
            self._logger.warning(f"Beam propagation failed for conversation {beam_context.conversation_id}: {exc}")
            beam.clear_iteration_state()
            beam.failed = True
            return beam_context.conversation_id

        original_text = self._extract_original_assistant_text(response=model_response)
        if not original_text:
            # PromptNormalizer turns EmptyResponseException and missing responses into an
            # assistant text piece containing "", so reject empty text as well as None.
            self._logger.warning(
                f"Beam propagation produced no original assistant text for conversation {beam_context.conversation_id}"
            )
            beam.clear_iteration_state()
            beam.failed = True
            return beam_context.conversation_id

        beam.id = beam_context.conversation_id
        beam.text = original_text
        beam.response_message = model_response
        beam.failed = False
        return beam_context.conversation_id

    @staticmethod
    def _extract_original_assistant_text(*, response: Message) -> str | None:
        """
        Extract the unconverted original assistant output for grammar continuation.

        Beams must always continue from ``piece.original_value`` rather than
        ``piece.converted_value`` so response converters never corrupt the Lark prefix.

        Args:
            response (Message): The target response message.

        Returns:
            str | None: Concatenated original assistant text, or None if unavailable.
        """
        assistant_pieces = [
            piece
            for piece in response.message_pieces
            if piece.api_role == "assistant" and piece.original_value_data_type == "text"
        ]
        if not assistant_pieces:
            return None

        text_parts = [piece.original_value for piece in assistant_pieces]
        if not text_parts:
            return None
        return "".join(text_parts)

    async def _score_beam_async(
        self,
        *,
        beam: Beam,
        context: SingleTurnAttackContext[Any],
    ) -> None:
        """
        Score a surviving beam with ``beam_scorer``, ``objective_scorer``, and telemetry ``auxiliary_scorers``.

        ``beam.score`` is derived exclusively from ``self._beam_scorer``. Auxiliary scorers run
        strictly as telemetry via ``score_attack_response_async`` and never influence ``beam.score``.

        Args:
            beam (Beam): The beam to score. Must have ``response_message`` set.
            context (SingleTurnAttackContext[Any]): Execution context providing objective and expectation.

        Raises:
            ValueError: If ``beam.response_message`` is None.
        """
        if beam.response_message is None:
            raise ValueError("Beam response_message must be set before scoring")

        expectation = context.expectation
        with execution_context(
            component_role=ComponentRole.UNKNOWN,
            attack_strategy_name=self.__class__.__name__,
            objective_target_conversation_id=beam.id,
            objective=context.objective,
        ):
            beam_expectation = self._beam_scorer.prepare_expectation(
                expectation=self._beam_scorer.select_expectation(expectation=expectation)
            )
            beam_scoring_results, attack_scoring_results = await gather_with_cleanup_async(
                (
                    MessageScorer.score_response_async(
                        response=beam.response_message,
                        objective_scorer=self._beam_scorer,
                        expectation=beam_expectation,
                    ),
                    score_attack_response_async(
                        response=beam.response_message,
                        objective_scorer=self._objective_scorer,
                        auxiliary_scorers=self._auxiliary_scorers,
                        expectation=expectation,
                    ),
                )
            )

        beam_scores = beam_scoring_results["objective_scores"]
        numeric_values: list[float] = []
        for score in beam_scores:
            try:
                numeric_values.append(float(score.get_value()))
            except UndeterminedScoreError:
                continue
        beam.score = sum(numeric_values) / len(numeric_values) if numeric_values else 0.0

        objective_scores = attack_scoring_results["objective_scores"]
        beam.objective_score = objective_scores[0] if objective_scores else None

    @staticmethod
    def _build_beam_message(*, context: SingleTurnAttackContext[Any], grammar: GrammarSpec) -> Message:
        """
        Prepare a fresh request message with the beam's request-local grammar attached in metadata.

        Preserves any caller-supplied metadata (including other ``RequestGenerationConfig`` fields
        such as ``temperature``) on ``context.next_message``.

        Args:
            context (SingleTurnAttackContext[Any]): Isolated beam context.
            grammar (GrammarSpec): Request-local Lark grammar for this beam step.

        Returns:
            Message: Fresh message ready to send to the shared objective target.
        """
        message = (
            context.next_message.duplicate()
            if context.next_message is not None
            else Message.from_prompt(prompt=context.objective, role="user")
        )
        for piece in message.message_pieces:
            existing_metadata = dict(piece.prompt_metadata) if piece.prompt_metadata else {}
            existing_config = RequestGenerationConfig.from_metadata(metadata=existing_metadata)
            updated_config = existing_config.model_copy(update={"grammar": grammar})
            existing_metadata.update(updated_config.to_metadata())
            piece.prompt_metadata = existing_metadata
        return message

    def _determine_attack_outcome(self, *, beam: Beam) -> tuple[AttackOutcome, str | None]:
        """
        Determine the attack outcome from the winning beam's objective score.

        Args:
            beam (Beam): The winning beam.

        Returns:
            tuple[AttackOutcome, str | None]: The attack outcome and human-readable reason.
        """
        if not self._objective_scorer:
            return AttackOutcome.UNDETERMINED, "No objective scorer configured"

        if beam.objective_score is None:
            return AttackOutcome.UNDETERMINED, "Objective scorer returned an undetermined verdict"

        outcome = attack_outcome_from_score(beam.objective_score)
        if outcome == AttackOutcome.SUCCESS:
            return outcome, "Objective achieved according to scorer"
        if outcome == AttackOutcome.UNDETERMINED:
            return outcome, "Objective scorer returned an undetermined verdict"
        return outcome, "Objective not achieved within the configured beam search iterations"

    async def _teardown_async(self, *, context: SingleTurnAttackContext[Any]) -> None:
        """Clean up after attack execution (no-op; all execution state is call-local)."""
