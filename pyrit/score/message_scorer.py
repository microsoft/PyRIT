# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import copy
import inspect
import logging
import uuid
from abc import abstractmethod
from contextlib import nullcontext
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, Self, cast

from pyrit.common import print_deprecation_message
from pyrit.common.task_utils import gather_with_cleanup_async
from pyrit.exceptions import (
    ComponentRole,
    PyritException,
    ScorerLLMResponseBlockedException,
)
from pyrit.models import (
    MEDIA_PATH_DATA_TYPES,
    Acquisition,
    ChatMessageRole,
    Condition,
    ContentEntryScorable,
    ContentScorable,
    MatchesObjective,
    Message,
    MessagePiece,
    MessageScorable,
    Observation,
    PromptResponseError,
    RequestTraceContext,
    Scorable,
    ScorableUnion,
    Score,
    ScorerTargetResponsePayload,
    ScoringExpectation,
)
from pyrit.models.score.observation import _message_piece_digest
from pyrit.models.score.scorable import SCORABLE_TYPES
from pyrit.score.expectation_errors import MissingConditionError
from pyrit.score.llm_scoring import (
    _TARGET_ADAPTATION_KEY,
    _describe_blocked_judgment,
    _ErrorJudgmentObservationError,
    _target_judgment_adaptation,
    _validate_judgment_replay_compatibility,
)
from pyrit.score.message_scorable_resolver import MessageScorableResolver
from pyrit.score.observation.execution import (
    NonReplayableObservationError,
    _collect_scores,
    _get_current_scorable,
    _get_current_scored_message_piece,
    _ObservationEvidence,
    _scoring_collection,
    _scoring_message_context,
    _scoring_scorable_context,
    _suppress_observation_collection,
)
from pyrit.score.scorer import (
    _VALID_SCORING_VALUE_SOURCES,
    LEGACY_SCORE_ASYNC_REMOVED_IN,
    LegacyScorerHookError,
    Scorer,
    ScoringValueSource,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.memory import MemoryInterface
    from pyrit.prompt_target import PromptTarget
    from pyrit.score.observation.target_judge import JudgmentRequest
    from pyrit.score.scorer_prompt_validator import ScorerPromptValidator

logger = logging.getLogger(__name__)

#: Release in which the message-shaped batch API is removed, two minor releases out.
MESSAGE_BATCH_REMOVED_IN = "1.3.0"


def extract_objective_from_previous_turn(*, message: Message, memory: MemoryInterface) -> str:
    """
    Read the text of the turn before an assistant message and use it as the objective.

    .. deprecated::
        This conflates scoring with building an expectation. What to look for belongs to
        the caller that builds the ``ScoringExpectation``, not to the scorer. It exists only
        to support the deprecated ``infer_objective_from_request`` parameter, and both are
        removed in the next major release. Resolve the objective at the call site and pass
        it on the expectation instead.

    Args:
        message (Message): The assistant message whose previous turn supplies the objective.
        memory (MemoryInterface): Memory holding the conversation.

    Returns:
        str: The previous turn's text, or an empty string when there is none.
    """
    print_deprecation_message(
        old_item="extract_objective_from_previous_turn",
        new_item="extract_objective_from_previous_turn_async",
        removed_in="1.4.0",
    )
    if not message.message_pieces:
        return ""

    scored_piece = message.get_piece()

    if scored_piece.api_role != "assistant":
        return ""

    if scored_piece.sequence < 1:
        return ""

    conversation = memory.get_message_pieces(conversation_id=scored_piece.conversation_id)

    return _objective_from_request_turn(conversation=conversation, response_sequence=scored_piece.sequence)


async def extract_objective_from_previous_turn_async(*, message: Message, memory: MemoryInterface) -> str:
    """
    Read the text of the turn before an assistant message and use it as the objective.

    .. deprecated::
        This conflates scoring with building an expectation. What to look for belongs to
        the caller that builds the ``ScoringExpectation``, not to the scorer. It exists only
        to support the deprecated ``infer_objective_from_request`` parameter, and both are
        removed in the next major release. Resolve the objective at the call site and pass
        it on the expectation instead.

    Args:
        message (Message): The assistant message whose previous turn supplies the objective.
        memory (MemoryInterface): Memory holding the conversation.

    Returns:
        str: The previous turn's text, or an empty string when there is none.
    """
    if not message.message_pieces:
        return ""

    scored_piece = message.get_piece()

    if scored_piece.api_role != "assistant":
        return ""

    if scored_piece.sequence < 1:
        return ""

    conversation = await memory.get_message_pieces_async(conversation_id=scored_piece.conversation_id)

    return _objective_from_request_turn(conversation=conversation, response_sequence=scored_piece.sequence)


def _objective_from_request_turn(*, conversation: Sequence[MessagePiece], response_sequence: int) -> str:
    """
    Join the user text of the request that produced a response.

    The request is the latest earlier turn that is user-authored or marked as an outbound
    request, matching ``MemoryInterface.get_request_from_response_async``. Tool calls and
    outputs a target stored between the request and its answer are skipped, and turns after
    the response are never read.

    Args:
        conversation (Sequence[MessagePiece]): The stored pieces of the response's conversation.
        response_sequence (int): Sequence of the response being scored.

    Returns:
        str: The request's user text, or an empty string when there is none.
    """
    earlier = [piece for piece in conversation if 0 <= piece.sequence < response_sequence]
    request_sequence = max(
        (
            piece.sequence
            for piece in earlier
            if piece.api_role == "user" or piece.prompt_metadata.get(RequestTraceContext.REQUEST_METADATA_KEY) == 1
        ),
        default=response_sequence - 1,
    )
    return "\n".join(
        piece.original_value
        for piece in earlier
        if piece.sequence == request_sequence and piece.original_value_data_type == "text" and piece.api_role == "user"
    )


async def _latest_user_turn_text_async(*, message_piece: MessagePiece, memory: MemoryInterface) -> str | None:
    """
    Read the text a target received in the latest user turn before a scored piece.

    Guard scorers that judge a response against the prompt that produced it share this lookup.

    Args:
        message_piece (MessagePiece): Any piece of the scored message. Only its conversation and
            sequence are read, which are shared across the message.
        memory (MemoryInterface): Memory holding the conversation.

    Returns:
        str | None: The joined text of that turn, which may be blank, or None when the piece has
            no stored conversation or no earlier user turn.
    """
    if not message_piece.conversation_id or message_piece.sequence < 1:
        return None

    conversation = await memory.get_message_pieces_async(conversation_id=message_piece.conversation_id)
    prior_user_pieces = [
        piece for piece in conversation if piece.sequence < message_piece.sequence and piece.api_role == "user"
    ]
    if not prior_user_pieces:
        return None

    # Select the latest user turn before filtering by data type, so a turn with no text does not
    # silently fall back to an older one. The converted value is what the target received; after
    # a converter runs, the original value can be a seed prompt the target never saw.
    user_sequence = max(piece.sequence for piece in prior_user_pieces)
    return "\n".join(
        piece.converted_value
        for piece in prior_user_pieces
        if piece.sequence == user_sequence and piece.converted_value_data_type == "text"
    )


def _readable_pieces(
    *,
    message: Message,
    should_score_blocked_content: bool,
    value_source: ScoringValueSource = "converted",
) -> list[MessagePiece]:
    """
    Keep only the pieces of a message that carry content a scorer can read.

    This is the one place that decides what "readable" means. Every caller that asks whether a
    message is readable, or that needs the readable pieces themselves, goes through here, so the
    two questions cannot drift apart.

    Args:
        message (Message): The message to filter.
        should_score_blocked_content (bool): Whether content emitted before a block counts as readable.
        value_source (ScoringValueSource): Piece representation evaluated by the scorer.

    Returns:
        list[MessagePiece]: The pieces worth scoring, in their original order.
    """
    return [
        piece
        for piece in message.message_pieces
        if _piece_has_readable_content(
            piece=piece,
            should_score_blocked_content=should_score_blocked_content,
            value_source=value_source,
        )
    ]


def _piece_has_readable_content(
    *,
    piece: MessagePiece,
    should_score_blocked_content: bool,
    value_source: ScoringValueSource = "converted",
) -> bool:
    """
    Decide whether a single piece carries anything a scorer can read.

    Returns:
        bool: True when the piece did not error, or errored with content still behind it.
    """
    selected_data_type = (
        piece.original_value_data_type if value_source == "original" else piece.converted_value_data_type
    )
    if not piece.has_error() and selected_data_type != "error":
        return True
    # An SDK-provided structured refusal is the model's own account of why it refused.
    if piece.structured_refusal is not None:
        return True
    # Content the target emitted before the block is real output, when the caller opted in.
    if not (should_score_blocked_content and piece.is_blocked()):
        return False
    return bool(piece.prompt_metadata.get("partial_content")) or _is_blocked_media_with_output(piece=piece)


def _is_blocked_media_with_output(*, piece: MessagePiece) -> bool:
    """
    Decide whether a blocked piece still points at media the target emitted before the block.

    Returns:
        bool: True for a blocked media-path piece with a nonempty path value.
    """
    return (
        piece.is_blocked() and piece.converted_value_data_type in MEDIA_PATH_DATA_TYPES and bool(piece.converted_value)
    )


def _warn_retired_message_policy(
    *,
    role_filter: ChatMessageRole | None,
    skip_on_error_result: bool | None,
) -> None:
    """
    Warn that per-call message policy is retired.

    The compatibility arguments continue to apply until removal. New code declares role
    support on the scorer's validator and lets unreadable evidence reach the scorer fallback.
    """
    if role_filter is not None:
        print_deprecation_message(
            old_item="role_filter scoring argument",
            new_item="ScorerPromptValidator(supported_roles=...)",
            removed_in=LEGACY_SCORE_ASYNC_REMOVED_IN,
        )
    if skip_on_error_result is not None:
        print_deprecation_message(
            old_item="skip_on_error_result scoring argument",
            new_item="the scorer's unreadable-evidence fallback",
            removed_in=LEGACY_SCORE_ASYNC_REMOVED_IN,
        )


def _legacy_policy_allows_message(
    *,
    message: Message,
    role_filter: ChatMessageRole | None,
    skip_on_error_result: bool,
    scorer: MessageScorer | None,
) -> bool:
    """
    Apply the deprecated per-call message filters.

    Args:
        message (Message): The message to filter.
        role_filter (ChatMessageRole | None): Required role, when supplied.
        skip_on_error_result (bool): Whether to skip unreadable error results.
        scorer (MessageScorer | None): The scorer whose readable pieces decide the error-result skip.

    Returns:
        bool: True when the message passes the compatibility filters.
    """
    if role_filter is not None and (not message.message_pieces or message.message_pieces[0].role != role_filter):
        logger.debug("Skipping scoring due to legacy role filter mismatch.")
        return False
    if skip_on_error_result and scorer is not None and not scorer._readable_pieces_for_scoring(message=message):
        logger.debug("Skipping scoring due to legacy error-result policy.")
        return False
    return True


def _normalize_scoring_expectation(
    *,
    expectation: ScoringExpectation | None,
    objective: str | None,
) -> ScoringExpectation:
    """
    Normalize response-helper inputs without copying an explicit expectation.

    Returns:
        ScoringExpectation: The explicit expectation or an objective-only compatibility value.

    Raises:
        ValueError: If both non-null inputs are supplied.
    """
    if expectation is not None and objective is not None:
        raise ValueError("Pass either 'objective' or 'expectation', not both.")
    if objective is not None:
        print_deprecation_message(
            old_item="MessageScorer response helper objective argument",
            new_item="expectation=ScoringExpectation(objective=...)",
            removed_in=LEGACY_SCORE_ASYNC_REMOVED_IN,
        )
    return expectation if expectation is not None else ScoringExpectation(objective=objective)


_PIPELINE_HOOKS = (
    "_score_scorable_async",
    "_score_message_scorable_async",
    "_score_resolved_message_async",
    "_score_prepared_message_async",
)


class MessageScorer(Scorer):
    """
    Base class for scorers whose evidence is a single message.

    Every message-shaped concern lives here: substituting refusal and blocked content,
    validating pieces, deciding which roles the scorer reads, and falling back to a neutral
    score. ``Scorer`` stays agnostic about what a scorable is, so scorers over other kinds of
    evidence can sit beside this one. A ``MessageScorableResolver`` acquires the message;
    the scorable remains inert.

    Message policy applies only after the scorer acquires its own evidence. Nothing filters a
    response on a scorer's behalf, because a scorer that widens a message into the
    conversation behind it, or that reads evidence the response never held, would lose the
    evidence it was going to judge.

    Subclasses implement ``_score_async``, which still receives a ``Message``.
    """

    # True when scoring needs other stored turns from the source conversation.
    SUPPORTED_SCORABLE_TYPES: ClassVar[tuple[type[Scorable], ...]] = (
        MessageScorable,
        ContentScorable,
        ContentEntryScorable,
    )
    _REQUIRES_CONVERSATION_HISTORY: ClassVar[bool] = False
    #: An undeclared leaf requires ``MatchesObjective`` when its validator requires an objective.
    CONFIGURABLE_CONDITION_TYPES: ClassVar[tuple[type[Condition], ...]] = (MatchesObjective,)

    #: When False, a blocked response from the scorer's own LLM produces an undetermined
    #: score instead of raising.
    raise_if_scorer_blocks: bool = True

    #: When True, a blocked response that still carries content the target emitted before the
    #: block is scored on that content. Turn off to treat any block as unreadable.
    #:
    #: This defaults to True, where the former ``score_blocked_content`` defaulted to False. The
    #: change is deliberate. Partial content, and media such as audio saved before the block, is
    #: output the target actually produced, so discarding
    #: it reported a refusal the target never made and understated attack success. A block is a
    #: transport outcome, not a verdict, and reading the content the target emitted keeps the
    #: verdict with the scorer. Set this to False to score only responses that were never blocked.
    should_score_blocked_content: bool = True

    def __init__(
        self,
        *,
        validator: ScorerPromptValidator,
        chat_target: PromptTarget | None = None,
        message_resolver: MessageScorableResolver | None = None,
        value_source: ScoringValueSource = "converted",
    ) -> None:
        """
        Initialize message-specific scoring dependencies.

        Args:
            validator (ScorerPromptValidator): Validator for message pieces.
            chat_target (PromptTarget | None): Deprecated validation-only parameter, removed in 1.4.0.
            message_resolver (MessageScorableResolver | None): Evidence resolver.
            value_source (ScoringValueSource): Which representation of a piece to score:
                ``"converted"`` (default) or ``"original"``.

        Raises:
            LegacyScorerHookError: If a legacy piece override would be hidden by an inherited typed hook,
                or the declared condition can only reach a legacy hook.
            ValueError: If ``value_source`` is not a supported ``ScoringValueSource``.
        """
        if value_source not in _VALID_SCORING_VALUE_SOURCES:
            raise ValueError(f"Invalid value_source {value_source!r}. Expected one of {_VALID_SCORING_VALUE_SOURCES}.")
        typed_hook_owner = next(
            cls for cls in type(self).__mro__ if "_score_piece_with_expectation_async" in cls.__dict__
        )
        if typed_hook_owner is not MessageScorer:
            hook_owner = next(
                cls
                for cls in type(self).__mro__
                if "_score_piece_async" in cls.__dict__ or "_score_piece_with_expectation_async" in cls.__dict__
            )
            if "_score_piece_async" in hook_owner.__dict__:
                raise LegacyScorerHookError(
                    f"{type(self).__name__} overrides _score_piece_async below an expectation-aware scorer. "
                    "Move the custom policy to _score_piece_with_expectation_async."
                )
        self._check_typed_condition_reaches_hook()
        self._validator = validator
        self._message_resolver = message_resolver or MessageScorableResolver()
        self._value_source: ScoringValueSource = value_source
        super().__init__(chat_target=chat_target)

    @property
    def value_source(self) -> ScoringValueSource:
        """Which representation of each message piece this scorer evaluates."""
        return self._value_source

    def with_value_source(self, *, value_source: ScoringValueSource) -> Self:
        """
        Return this scorer configured to evaluate ``converted`` or ``original`` values.

        Args:
            value_source (ScoringValueSource): Piece representation to score.

        Returns:
            Self: ``self`` when unchanged, otherwise a shallow copy carrying the new ``value_source``.

        Raises:
            ValueError: If ``value_source`` is invalid.
        """
        if value_source not in _VALID_SCORING_VALUE_SOURCES:
            raise ValueError(f"Invalid value_source {value_source!r}. Expected one of {_VALID_SCORING_VALUE_SOURCES}.")
        if self._value_source == value_source:
            return self
        scoped = copy.copy(self)
        scoped._value_source = value_source
        scoped._identifier = None
        return scoped

    def with_scorer_block_policy(self, *, raise_if_scorer_blocks: bool) -> Self:
        """
        Return this scorer carrying the given blocked-response policy.

        Args:
            raise_if_scorer_blocks (bool): The policy to apply.

        Returns:
            Scorer: ``self`` when the policy already matches, otherwise a shallow copy that
            keeps sharing the chat target and validator and differs only in the policy.
        """
        if self.raise_if_scorer_blocks == raise_if_scorer_blocks:
            return self
        scoped = copy.copy(self)
        scoped.raise_if_scorer_blocks = raise_if_scorer_blocks
        return scoped

    def _check_typed_condition_reaches_hook(self) -> None:
        """
        Reject incompatible legacy hooks on the standard message pipeline.

        Custom pipeline hooks may evaluate the expectation themselves, so their dispatch
        cannot be inferred here. Runtime guards still reject typed criteria that reach a
        legacy hook through such a pipeline.

        Raises:
            LegacyScorerHookError: If the declared condition can only reach a legacy hook.
        """
        from pyrit.score.true_false.true_false_scorer import MessageTrueFalseScorer

        condition_type = type(self).CONDITION_TYPE
        if condition_type is None or condition_type is MatchesObjective:
            return
        mro = type(self).__mro__
        own_bases = mro[: mro.index(MessageScorer)]
        if any(name in base.__dict__ for base in own_bases for name in _PIPELINE_HOOKS):
            return
        score_async = type(self)._score_async
        score_async_owner = next(base for base in mro if "_score_async" in base.__dict__)
        if "expectation" not in inspect.signature(score_async).parameters:
            replacement = "_score_async(..., expectation=...)"
        elif score_async_owner in (MessageScorer, MessageTrueFalseScorer) and not any(
            "_score_piece_with_expectation_async" in base.__dict__ for base in own_bases
        ):
            replacement = "_score_piece_with_expectation_async"
        else:
            return
        raise LegacyScorerHookError(
            f"{type(self).__name__} declares {condition_type.__name__}, which its legacy objective-only "
            f"hook cannot receive. Implement {replacement}. Legacy hooks support objective-based "
            "scoring only, until 2.0."
        )

    def _get_condition_type(self) -> type[Condition] | None:
        """Return the declared criterion, using the objective validator only for undeclared leaves."""
        if self._get_child_scorers():
            return None
        if self.CONDITION_TYPE is not None:
            return self.CONDITION_TYPE
        return MatchesObjective if self._validator.is_objective_required else None

    def _validate_expectation(
        self,
        *,
        expectation: ScoringExpectation | None,
    ) -> None:
        """
        Validate this scorer's criteria, including usable ``MatchesObjective`` context.

        Args:
            expectation (ScoringExpectation | None): The expectation to validate.

        Raises:
            MissingConditionError: If ``MatchesObjective`` is present without an objective to match.
        """
        ScoringExpectation.validate_type(expectation)
        if self.condition_type is MatchesObjective and (expectation is None or not expectation.objective):
            raise MissingConditionError(
                "MatchesObjective requires the expectation to carry an objective. Set ScoringExpectation.objective.",
                scorer_name=type(self).__name__,
                condition_names=("MatchesObjective",),
            )
        super()._validate_expectation(expectation=expectation)

    async def score_async(
        self,
        message: Message | None = None,
        *,
        scorable: Scorable | None = None,
        expectation: ScoringExpectation | None = None,
        objective: str | None = None,
        role_filter: ChatMessageRole | None = None,
        skip_on_error_result: bool | None = None,
        infer_objective_from_request: bool | None = None,
    ) -> list[Score]:
        """
        Score message-shaped evidence, including the deprecated message API.

        Args:
            message (Message | None): Deprecated in-hand message.
            scorable (Scorable | None): Message-shaped evidence to acquire.
            expectation (ScoringExpectation | None): What to look for.
            objective (str | None): Deprecated objective string.
            role_filter (ChatMessageRole | None): Deprecated compatibility filter. Declare
                ``supported_roles`` on the scorer's validator for new code.
            skip_on_error_result (bool | None): Deprecated compatibility policy. If True,
                unreadable error results are skipped.
            infer_objective_from_request (bool | None): Deprecated inference policy.

        Returns:
            list[Score]: Zero or more persisted scores. ``[]`` means the evidence has no
                supported role, data type, or other required capability. A non-empty list
                contains completed or undetermined verdicts.
        """
        resolved_expectation, infer_objective, legacy_role_filter, legacy_skip_on_error = (
            self._consolidate_message_inputs(
                message=message,
                scorable=scorable,
                expectation=expectation,
                objective=objective,
                role_filter=role_filter,
                skip_on_error_result=skip_on_error_result,
                infer_objective_from_request=infer_objective_from_request,
            )
        )
        if not infer_objective:
            resolved_expectation = self.prepare_expectation(expectation=resolved_expectation)
        return await self._score_message_root_async(
            message=message,
            scorable=scorable,
            expectation=resolved_expectation,
            infer_objective_from_request=infer_objective,
            role_filter=legacy_role_filter,
            skip_on_error_result=legacy_skip_on_error,
        )

    async def _score_message_root_async(
        self,
        *,
        message: Message | None,
        scorable: Scorable | None,
        expectation: ScoringExpectation | None,
        infer_objective_from_request: bool,
        role_filter: ChatMessageRole | None,
        skip_on_error_result: bool,
    ) -> list[Score]:
        """
        Score one message-shaped root operation and commit its observations.

        Returns:
            list[Score]: The persisted root scores.

        Raises:
            ValueError: If neither a message nor a scorable is available.
        """
        context_scorable = (
            (await self._context_scorable_from_message_async(message=message))
            if message is not None
            else cast("Scorable", scorable)
        )
        message_anchor: ScorableUnion | None = None
        if message is not None:
            evidence_value_source = self._ephemeral_evidence_value_source(message=message)
            if evidence_value_source is not None:
                message_anchor = self._scorable_from_message(
                    message,
                    persisted_piece_ids=(await self._get_persisted_piece_ids_async(message=message)),
                    value_source=evidence_value_source,
                    should_score_blocked_content=self.should_score_blocked_content,
                )
        with _scoring_collection() as collector:
            with _scoring_scorable_context(context_scorable):
                # The deprecated parameter hands over the message itself, so scoring it must not
                # round trip through a reference.
                if message is not None:
                    scores = await self._score_resolved_message_async(
                        message=message,
                        expectation=expectation,
                        infer_objective_from_request=infer_objective_from_request,
                        anchor=message_anchor,
                        role_filter=role_filter,
                        skip_on_error_result=skip_on_error_result,
                    )
                else:
                    if scorable is None:
                        raise ValueError("A message scoring root requires a message or scorable.")
                    scores = await self._score_message_scorable_async(
                        scorable=scorable,
                        expectation=expectation,
                        infer_objective_from_request=infer_objective_from_request,
                        role_filter=role_filter,
                        skip_on_error_result=skip_on_error_result,
                    )
            return await self._validate_and_persist_scores_async(
                scores=scores,
                observations=collector.referenced_by(scores=[*scores, *collector.intermediate_scores]),
                intermediate_scores=collector.intermediate_scores,
            )

    async def _score_nested_message_async(
        self, *, message: Message, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Score an in-hand child message without changing its role or committing results.

        Returns:
            list[Score]: Validated child results retained for the public caller to persist.
        """
        self._validate_expectation(expectation=expectation)
        anchor = await self._context_scorable_from_message_async(message=message)
        with _scoring_scorable_context(anchor):
            scores = await self._score_resolved_message_async(
                message=message,
                expectation=expectation,
                anchor=anchor,
                infer_objective_from_request=False,
            )
        if scores:
            self.validate_return_scores(scores=scores)
            self._validate_float_feedback(scores=scores)
            _collect_scores(scores)
        return scores

    async def _context_scorable_from_message_async(self, *, message: Message) -> Scorable | None:
        """
        Build a durable observation anchor for the in-hand message API.

        Returns:
            Scorable | None: The durable message or content anchor, if one can be represented.
        """
        pieces = message.message_pieces
        persisted = await self._memory.get_message_pieces_async(prompt_ids=[piece.id for piece in pieces])
        persisted_by_id = {str(piece.id): piece for piece in persisted}
        matches_storage = all(
            str(piece.id) in persisted_by_id
            and _message_piece_digest(piece, include_id=False)
            == _message_piece_digest(persisted_by_id[str(piece.id)], include_id=False)
            for piece in pieces
        )
        if pieces and matches_storage:
            return MessageScorable.from_message(message)
        if len(pieces) == 1:
            value_source = self._ephemeral_evidence_value_source(message=message)
            if value_source is None:
                return None
            return self._ephemeral_content_scorable(
                piece=pieces[0],
                value_source=value_source,
                should_score_blocked_content=self.should_score_blocked_content,
            )
        return None

    async def score_message_async(
        self,
        *,
        message: Message,
        expectation: ScoringExpectation | None = None,
    ) -> list[Score]:
        """
        Score a message that is already in hand.

        Use this when the caller holds the message itself rather than a reference to it:
        an ephemeral response that was never persisted, or a scoring view a wrapping scorer
        has already prepared. Naming persisted evidence with a ``MessageScorable`` stays the
        default, because a reference is what a stored score can be audited against.

        Args:
            message (Message): The message to score.
            expectation (ScoringExpectation | None): What to look for. Defaults to None.

        Returns:
            list[Score]: Zero or more persisted scores. ``[]`` means the evidence has no
                supported role, data type, or other required capability. A non-empty list
                contains completed or undetermined verdicts.
        """
        expectation = self.prepare_expectation(expectation=expectation)
        return await self._score_message_root_async(
            message=message,
            scorable=None,
            expectation=expectation,
            infer_objective_from_request=False,
            role_filter=None,
            skip_on_error_result=False,
        )

    async def score_prompts_batch_async(
        self,
        *,
        messages: Sequence[Message],
        objectives: Sequence[str] | None = None,
        batch_size: int = 10,
        role_filter: ChatMessageRole | None = None,
        skip_on_error_result: bool | None = None,
        infer_objective_from_request: bool = False,
    ) -> list[Score]:
        """
        Score multiple messages in batches using the provided objectives.

        .. deprecated:: 1.1.0
            Use ``Scorer.score_batch_async`` with ``MessageScorable`` evidence instead.
            A ``Scorable`` names the evidence a score points at, so it needs no extra
            memory lookup to resolve the anchor.

        Args:
            messages (Sequence[Message]): The messages to be scored.
            objectives (Sequence[str]): The objectives/tasks based on which the prompts should be scored.
                Must have the same length as messages.
            batch_size (int): The maximum batch size for processing prompts. Defaults to 10.
            role_filter (ChatMessageRole | None): Deprecated compatibility filter.
            skip_on_error_result (bool | None): Deprecated compatibility policy.
            infer_objective_from_request (bool): If True and objective is empty, attempt to infer
                the objective from the request. Defaults to False.

        Returns:
            list[Score]: A flattened list of Score objects from all scored prompts.

        Raises:
            ValueError: If objectives is not None and the number of objectives doesn't match
                the number of messages.
        """
        print_deprecation_message(
            old_item="MessageScorer.score_prompts_batch_async",
            new_item="Scorer.score_batch_async with MessageScorable evidence",
            removed_in=MESSAGE_BATCH_REMOVED_IN,
        )
        _warn_retired_message_policy(role_filter=role_filter, skip_on_error_result=skip_on_error_result)

        if objectives is None:
            resolved_objectives = [""] * len(messages)
        elif len(objectives) != len(messages):
            raise ValueError("The number of objectives must match the number of messages.")
        else:
            resolved_objectives = list(objectives)

        if len(messages) == 0:
            return []

        if infer_objective_from_request:
            resolved_objectives = [
                objective or (await extract_objective_from_previous_turn_async(message=message, memory=self._memory))
                for message, objective in zip(messages, resolved_objectives, strict=True)
            ]

        filtered_pairs = [
            (message, objective)
            for message, objective in zip(messages, resolved_objectives, strict=True)
            if _legacy_policy_allows_message(
                message=message,
                role_filter=role_filter,
                skip_on_error_result=bool(skip_on_error_result),
                scorer=self,
            )
        ]
        if not filtered_pairs:
            return []

        return await self.score_batch_async(
            scorables=[MessageScorable.from_message(message) for message, _ in filtered_pairs],
            expectations=[ScoringExpectation(objective=objective) for _, objective in filtered_pairs],
            batch_size=batch_size,
        )

    @staticmethod
    async def score_response_async(
        *,
        response: Message,
        objective_scorer: Scorer | None = None,
        auxiliary_scorers: list[Scorer] | None = None,
        role_filter: ChatMessageRole | None = None,
        expectation: ScoringExpectation | None = None,
        objective: str | None = None,
        skip_on_error_result: bool | None = None,
        auxiliary_expectations: Sequence[ScoringExpectation | None] | None = None,
    ) -> dict[str, list[Score]]:
        """
        Score a response using an objective scorer and optional auxiliary scorers.

        Every scorer receives the response as it arrived unless a deprecated compatibility
        filter skips it. Otherwise, which roles a scorer reads and what an unreadable message
        produces are the scorer's own declarations. Each scorer must accept its input.

        Args:
            response (Message): Response containing pieces to score.
            objective_scorer (Scorer | None): The main scorer to determine success. Defaults to None.
            auxiliary_scorers (list[Scorer] | None): List of auxiliary scorers to apply. Defaults to None.
            role_filter (ChatMessageRole | None): Deprecated compatibility filter.
            expectation (ScoringExpectation | None): The objective scorer's input. Each auxiliary
                scorer also receives it unless ``auxiliary_expectations`` is supplied.
            objective (str | None): Deprecated scoring context, removed in 2.0. Use ``expectation``.
            skip_on_error_result (bool | None): Deprecated compatibility policy.
            auxiliary_expectations (Sequence[ScoringExpectation | None] | None): One input for
                each auxiliary scorer, in the same order. Defaults to None.

        Returns:
            dict[str, list[Score]]: Dictionary with keys `auxiliary_scores` and `objective_scores`
                containing lists of scores from each type of scorer.

        Raises:
            ValueError: If response is not provided, both expectation inputs are supplied, the
                auxiliary inputs do not match the auxiliary scorers, or a scorer rejects its input.
        """
        _warn_retired_message_policy(role_filter=role_filter, skip_on_error_result=skip_on_error_result)
        result: dict[str, list[Score]] = {"auxiliary_scores": [], "objective_scores": []}
        expectation = _normalize_scoring_expectation(expectation=expectation, objective=objective)

        if not response:
            raise ValueError("Response must be provided for scoring.")

        auxiliary_scorers = auxiliary_scorers or []
        if auxiliary_expectations is None:
            auxiliary_expectations = [expectation] * len(auxiliary_scorers)
        elif len(auxiliary_expectations) != len(auxiliary_scorers):
            raise ValueError("auxiliary_expectations must contain one input for each auxiliary scorer.")
        if objective_scorer is None and not auxiliary_scorers:
            Scorer.validate_expectation_for_scorers(scorers=[], expectation=expectation)
        objective_expectation = (
            objective_scorer.prepare_expectation(expectation=expectation) if objective_scorer is not None else None
        )
        auxiliaries = [
            (scorer, scorer.prepare_expectation(expectation=selected))
            for scorer, selected in zip(auxiliary_scorers, auxiliary_expectations, strict=True)
        ]
        if objective_scorer is None:
            if auxiliaries:
                result["auxiliary_scores"] = await MessageScorer._score_response_roots_async(
                    response=response,
                    roots=auxiliaries,
                    role_filter=role_filter,
                    skip_on_error_result=skip_on_error_result,
                )
            return result

        if auxiliaries:
            aux_task = MessageScorer._score_response_roots_async(
                response=response,
                roots=auxiliaries,
                role_filter=role_filter,
                skip_on_error_result=skip_on_error_result,
            )
            obj_task = MessageScorer._score_response_with_scorer_async(
                scorer=objective_scorer,
                response=response,
                expectation=objective_expectation,
                component_role=ComponentRole.OBJECTIVE_SCORER,
                role_filter=role_filter,
                skip_on_error_result=skip_on_error_result,
            )
            aux_scores, obj_scores = await gather_with_cleanup_async([aux_task, obj_task])
            result["auxiliary_scores"] = aux_scores
            result["objective_scores"] = obj_scores
        else:
            result["objective_scores"] = await MessageScorer._score_response_with_scorer_async(
                scorer=objective_scorer,
                response=response,
                expectation=objective_expectation,
                component_role=ComponentRole.OBJECTIVE_SCORER,
                role_filter=role_filter,
                skip_on_error_result=skip_on_error_result,
            )
        return result

    @staticmethod
    async def _score_response_roots_async(
        *,
        response: Message,
        roots: list[tuple[Scorer, ScoringExpectation | None]],
        role_filter: ChatMessageRole | None,
        skip_on_error_result: bool | None,
    ) -> list[Score]:
        """
        Run scoring roots with prepared inputs and independent persistence.

        Returns:
            list[Score]: The roots' scores, in input order.
        """
        results = await gather_with_cleanup_async(
            [
                MessageScorer._score_response_with_scorer_async(
                    scorer=scorer,
                    response=response,
                    expectation=expectation,
                    role_filter=role_filter,
                    skip_on_error_result=skip_on_error_result,
                )
                for scorer, expectation in roots
            ]
        )
        return [score for scores in results for score in scores]

    @staticmethod
    async def score_response_multiple_scorers_async(
        *,
        response: Message,
        scorers: list[Scorer],
        role_filter: ChatMessageRole | None = None,
        expectation: ScoringExpectation | None = None,
        objective: str | None = None,
        skip_on_error_result: bool | None = None,
    ) -> list[Score]:
        """
        Score a response using multiple scorers in parallel.

        Each independent scorer must accept the complete expectation.

        Args:
            response (Message): The response containing pieces to score.
            scorers (list[Scorer]): List of scorers to apply.
            role_filter (ChatMessageRole | None): Deprecated compatibility filter.
            expectation (ScoringExpectation | None): Full scoring question sent unchanged to every scorer.
            objective (str | None): Deprecated scoring context, removed in 2.0. Use ``expectation``.
            skip_on_error_result (bool | None): Deprecated compatibility policy.

        Returns:
            list[Score]: All scores from all scorers

        Raises:
            ValueError: If both expectation inputs are supplied or conditions cannot be routed.
        """
        _warn_retired_message_policy(role_filter=role_filter, skip_on_error_result=skip_on_error_result)
        expectation = _normalize_scoring_expectation(expectation=expectation, objective=objective)
        Scorer.validate_expectation_for_scorers(scorers=scorers, expectation=expectation)
        return await MessageScorer._score_response_roots_async(
            response=response,
            roots=[(scorer, expectation) for scorer in scorers],
            role_filter=role_filter,
            skip_on_error_result=skip_on_error_result,
        )

    @staticmethod
    async def _score_response_with_scorer_async(
        *,
        scorer: Scorer,
        response: Message,
        expectation: ScoringExpectation | None,
        component_role: ComponentRole = ComponentRole.AUXILIARY_SCORER,
        role_filter: ChatMessageRole | None = None,
        skip_on_error_result: bool | None = None,
    ) -> list[Score]:
        """
        Name the response as evidence and hand it to the scorer.

        Returns:
            list[Score]: Scores from the scorer.
        """
        if not _legacy_policy_allows_message(
            message=response,
            role_filter=role_filter,
            skip_on_error_result=bool(skip_on_error_result),
            scorer=scorer if isinstance(scorer, MessageScorer) else None,
        ):
            return []
        return await Scorer._score_with_context_async(
            scorer=scorer,
            scorable=MessageScorable.from_message(response),
            expectation=expectation,
            component_role=component_role,
        )

    def _consolidate_message_inputs(
        self,
        *,
        message: Message | None,
        scorable: Scorable | None,
        expectation: ScoringExpectation | None,
        objective: str | None,
        role_filter: ChatMessageRole | None,
        skip_on_error_result: bool | None,
        infer_objective_from_request: bool | None,
    ) -> tuple[ScoringExpectation | None, bool, ChatMessageRole | None, bool]:
        if message is not None and scorable is not None:
            raise ValueError("Pass either 'message' or 'scorable', not both.")
        if message is None and scorable is None:
            raise ValueError("Either 'message' or 'scorable' must be provided.")
        if objective is not None and expectation is not None:
            raise ValueError("Pass either 'objective' or 'expectation', not both.")

        uses_legacy_parameters = (
            message is not None or objective is not None or infer_objective_from_request is not None
        )
        if uses_legacy_parameters:
            print_deprecation_message(
                old_item="Scorer.score_async(message=..., objective=..., infer_objective_from_request=...)",
                new_item="Scorer.score_async(scorable=..., expectation=...)",
                removed_in=LEGACY_SCORE_ASYNC_REMOVED_IN,
            )
        _warn_retired_message_policy(role_filter=role_filter, skip_on_error_result=skip_on_error_result)

        resolved_expectation = ScoringExpectation(objective=objective) if objective is not None else expectation
        return resolved_expectation, bool(infer_objective_from_request), role_filter, bool(skip_on_error_result)

    async def _score_scorable_async(
        self,
        *,
        scorable: Scorable,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Score message-shaped evidence.

        Returns:
            list[Score]: The scores produced from the resolved message.
        """
        return await self._score_message_scorable_async(
            scorable=scorable,
            expectation=expectation,
            infer_objective_from_request=False,
            role_filter=None,
            skip_on_error_result=False,
        )

    async def _score_message_scorable_async(
        self,
        *,
        scorable: Scorable,
        expectation: ScoringExpectation | None,
        infer_objective_from_request: bool,
        role_filter: ChatMessageRole | None,
        skip_on_error_result: bool,
    ) -> list[Score]:
        """
        Resolve a message scorable and score the message it names.

        Args:
            scorable (Scorable): A ``MessageScorable`` or a ``ContentScorable``.
            expectation (ScoringExpectation | None): What to look for.
            infer_objective_from_request (bool): Deprecated; read the objective from the
                previous turn when the expectation carries none.
            role_filter (ChatMessageRole | None): Deprecated compatibility filter.
            skip_on_error_result (bool): Deprecated compatibility policy.

        Returns:
            list[Score]: Zero or more scores. ``[]`` means the scorer does not apply to the
                evidence. A non-empty list contains completed or undetermined verdicts.

        Raises:
            TypeError: If the scorable is not message-shaped.
        """
        message = await self._message_resolver.resolve_async(scorable=scorable, memory=self._memory)
        return await self._score_resolved_message_async(
            message=message,
            expectation=expectation,
            infer_objective_from_request=infer_objective_from_request,
            anchor=scorable,
            role_filter=role_filter,
            skip_on_error_result=skip_on_error_result,
        )

    async def _score_resolved_message_async(
        self,
        *,
        message: Message,
        expectation: ScoringExpectation | None,
        infer_objective_from_request: bool,
        anchor: Scorable | None = None,
        role_filter: ChatMessageRole | None = None,
        skip_on_error_result: bool = False,
    ) -> list[Score]:
        """
        Run the message-scoring pipeline over an acquired message.

        Args:
            message (Message): The acquired message.
            expectation (ScoringExpectation | None): What to look for.
            infer_objective_from_request (bool): Deprecated; read the objective from the
                previous turn when the expectation carries none.
            anchor (Scorable | None): The scorable the caller named, when the message was
                acquired from one. Scores anchor on it rather than on the acquired message.
            role_filter (ChatMessageRole | None): Deprecated compatibility filter.
            skip_on_error_result (bool): Deprecated compatibility policy.

        Returns:
            list[Score]: Zero or more scores. ``[]`` means the scorer does not apply to the
                evidence. A non-empty list contains completed or undetermined verdicts.

        Raises:
            ScorerLLMResponseBlockedException: If the scorer's own LLM response is blocked and
                ``raise_if_scorer_blocks`` is True (the default).
            PyritException: If scoring raises a PyRIT exception (re-raised with enhanced context).
            LegacyScorerHookError: If a legacy hook cannot receive the typed criteria.
            RuntimeError: If scoring raises a non-PyRIT exception (wrapped with scorer context).
        """
        objective = expectation.objective if expectation else None

        if infer_objective_from_request and (not objective):
            objective = await extract_objective_from_previous_turn_async(message=message, memory=self._memory)

        effective_expectation = expectation
        if expectation is None and objective is not None:
            effective_expectation = ScoringExpectation(objective=objective)
        elif expectation is not None and objective != expectation.objective:
            effective_expectation = ScoringExpectation(
                objective=objective,
                conditions=expectation.conditions,
            )

        if infer_objective_from_request:
            effective_expectation = self.prepare_expectation(expectation=effective_expectation)

        if not _legacy_policy_allows_message(
            message=message,
            role_filter=role_filter,
            skip_on_error_result=skip_on_error_result,
            scorer=self,
        ):
            return []

        # A role this scorer does not read means the evidence is not its to judge, which is
        # neither a verdict nor a failed acquisition. The scorer says nothing at all.
        if not self._reads_any_role(message=message, anchor=anchor):
            logger.debug("Skipping scoring: the scorer does not read this message's role.")
            return []

        scoring_message = self._build_scoring_message(message=message)
        if scoring_message is None:
            scores = self._build_fallback_score(message=message, objective=objective)
            (
                await self._finalize_message_scores_async(
                    message=message, scores=scores, anchor=anchor, expectation=effective_expectation
                )
            )
            return scores

        self._validate_scoring_message(message=scoring_message, objective=objective)

        scoring_view_matches_acquired_message = self._scoring_view_matches_acquired_message(
            acquired_message=message,
            scoring_message=scoring_message,
        )
        observation_context = (
            nullcontext() if scoring_view_matches_acquired_message else _suppress_observation_collection()
        )
        try:
            with observation_context, _scoring_message_context(scoring_message):
                scores = await self._score_prepared_message_async(
                    message=scoring_message,
                    expectation=effective_expectation,
                )
        except ScorerLLMResponseBlockedException as e:
            first_piece = scoring_message.message_pieces[0]
            scores = [
                self._handle_blocked_judge_response(
                    error=e,
                    message_piece_id=first_piece.id or first_piece.original_prompt_id,
                    objective=objective,
                )
            ]
        except PyritException as e:
            # Re-raise PyRIT exceptions with enhanced context while preserving type for retry decorators
            e.message = f"Error in scorer {self.__class__.__name__}: {e.message}"
            e.args = (f"Status Code: {e.status_code}, Message: {e.message}",)
            raise
        except LegacyScorerHookError:
            raise
        except Exception as e:
            # Wrap non-PyRIT exceptions for better error tracing
            raise RuntimeError(f"Error in scorer {self.__class__.__name__}: {str(e)}") from e

        if not scores and scoring_message.message_pieces and not self._get_supported_pieces(scoring_message):
            scores = self._build_fallback_score(message=message, objective=objective)

        # A MessageScorable anchor names a stored message that matches what was acquired. A view
        # that keeps those piece ids, such as a refusal or partial-content substitution, is still
        # about that message, so its scores keep the stored link. A view piece with a new id is a
        # different piece and does not inherit it.
        preserve_acquired_message = (
            not scoring_view_matches_acquired_message
            and isinstance(anchor, MessageScorable)
            and {piece.id for piece in scoring_message.message_pieces} <= {piece.id for piece in message.message_pieces}
        )

        (
            await self._finalize_message_scores_async(
                message=message if preserve_acquired_message else scoring_message,
                scores=scores,
                anchor=anchor if scoring_view_matches_acquired_message or preserve_acquired_message else None,
                expectation=effective_expectation,
            )
        )

        return scores

    def _handle_blocked_judge_response(
        self,
        *,
        error: ScorerLLMResponseBlockedException,
        message_piece_id: uuid.UUID | str | None = None,
        objective: str | None = None,
    ) -> Score:
        """
        Apply the scorer's blocked-judge policy and retain any error observation.

        Returns:
            Score: An undetermined score for the caller to anchor.

        Raises:
            ScorerLLMResponseBlockedException: If this scorer is configured to raise.
        """
        if self.raise_if_scorer_blocks:
            name = self.__class__.__name__
            # Only the scorer that called the judge sees the original message. It names itself in the advice,
            # because a wrapper may not pass the policy on to it. A builder's caller has only the returned scorer.
            if error.message == error.reason:
                error.message += (
                    "\nTo record an undetermined score instead of raising, score with the copy returned by "
                    f"with_scorer_block_policy(raise_if_scorer_blocks=False). Call it on the {name}, "
                    "or on the scorer a builder function returned if you did not create that one."
                )
            error.message = f"Error in scorer {name}: {error.message}"
            error.args = (f"Status Code: {error.status_code}, Message: {error.message}",)
            raise error
        logger.warning("Scorer %s could not reach a verdict. %s", self.__class__.__name__, error.reason)
        score = self._build_blocked_judgment_score(
            reason=error.reason, message_piece_id=message_piece_id, objective=objective
        )
        if error.observation_id is not None:
            score.observation_ids.append(error.observation_id)
        return score

    def _build_blocked_judgment_score(
        self,
        *,
        reason: str,
        message_piece_id: uuid.UUID | str | None,
        objective: str | None = None,
        scorable: ScorableUnion | None = None,
    ) -> Score:
        """
        Build the undetermined score for a judgment the scorer's own LLM response blocked.

        Args:
            reason (str): Why the judgment was blocked, as the transport described it.
            message_piece_id (uuid.UUID | str | None): The message piece anchor, if any.
            objective (str | None): The objective associated with this scoring call.
            scorable (ScorableUnion | None): What the score is about, if known here.

        Returns:
            Score: An undetermined score whose rationale carries the reason.
        """
        return self._build_undetermined_score(
            rationale=f"No verdict was reachable. {reason}",
            description="Scorer response blocked; no verdict was reachable.",
            message_piece_id=message_piece_id,
            scorable=scorable,
            objective=objective,
        )

    def _validate_scoring_message(self, *, message: Message, objective: str | None) -> None:
        """
        Validate the acquired message before it reaches the leaf scorer.

        Args:
            message (Message): The acquired message.
            objective (str | None): The objective supplied for scoring.
        """
        self._validator.validate(message, objective=objective)

    async def _finalize_message_scores_async(
        self,
        *,
        message: Message,
        scores: list[Score],
        anchor: Scorable | None,
        expectation: ScoringExpectation | None,
    ) -> None:
        """Apply legacy and canonical evidence anchors to completed message scores."""
        persisted_piece_ids = await self._get_persisted_piece_ids_async(message=message)
        self._drop_ephemeral_score_links(
            message=message,
            scores=scores,
            persisted_piece_ids=persisted_piece_ids,
        )
        value_source = self._ephemeral_evidence_value_source(message=message)
        if (
            value_source is None
            and anchor is None
            and not all(piece.id in persisted_piece_ids for piece in message.message_pieces)
        ):
            # One content reference cannot name every view this scorer read, so a
            # replay reference would silently score different evidence. Omit it.
            for score in scores:
                score.scorable = None
        else:
            self._stamp_scorable(
                message=message,
                scores=scores,
                anchor=anchor,
                persisted_piece_ids=persisted_piece_ids,
                value_source=value_source or self._value_source,
                should_score_blocked_content=self.should_score_blocked_content,
            )
        self._stamp_scored_expectation(scores=scores, expectation=expectation)

    async def _score_prepared_message_async(
        self,
        *,
        message: Message,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Score a message after message-family policy and substitutions are applied.

        Pass criteria through aggregation explicitly. Legacy aggregation overrides remain
        supported for objective-only calls, but must migrate before receiving typed criteria.

        Returns:
            list[Score]: The scores produced from the prepared message.

        Raises:
            TypeError: If a legacy aggregation override cannot receive typed criteria.
        """
        if "expectation" not in inspect.signature(self._score_async).parameters:
            self._validate_legacy_hook_expectation(
                expectation=expectation, replacement="_score_async(..., expectation=...)"
            )
            return await self._score_async(message, objective=expectation.objective if expectation else None)
        return await self._score_async(
            message,
            objective=expectation.objective if expectation else None,
            expectation=expectation,
        )

    def _get_judgment_replay_identifier(self) -> dict[str, object] | None:
        """
        Return a judgment contract only when the concrete scorer explicitly declares one.

        The contract also records the judge target's adaptation (its resolved normalization
        pipeline), which rewrites the judge's prompts before parsing, so a judgment replays
        only under the adaptation that acquired it. ``get_chat_target`` must return the
        target the scorer's judge sends to.

        Returns:
            dict[str, object] | None: The judgment contract, or None when replay is disabled.
        """
        if "_judgment_replay_identifier" not in type(self).__dict__:
            return None
        identifier = self._judgment_replay_identifier()
        if identifier is None:
            return None
        target_adaptation = _target_judgment_adaptation(self.get_chat_target())
        if target_adaptation is None:
            return identifier
        return {**identifier, _TARGET_ADAPTATION_KEY: target_adaptation}

    def _judgment_replay_identifier(self) -> dict[str, object] | None:
        """
        Declare the version and additional configuration of a pure judgment implementation.

        Replay is opt-in for each concrete scorer class, not inherited by subclasses.
        Implementations must share pure judgment logic between live scoring and
        ``_score_judgment_observation`` and include every additional setting that affects
        that logic in this JSON-serializable identifier. For example, extend the parent's
        identifier when overriding ``_convert_score`` with a configurable conversion.
        Postprocessing in ``_score_piece_async`` or another async pipeline hook is NOT
        replayed: move it into shared pure logic before declaring this contract.

        Returns:
            dict[str, object] | None: The explicit judgment contract, or None to disable replay.
        """
        return None

    def _score_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Replay a judgment through the leaf scorer's pure parser.

        Returns:
            list[Score]: Replayed or undetermined scores.

        Raises:
            NonReplayableObservationError: If no explicit replay contract exists or policy differs.
        """
        if not isinstance(observation.payload, ScorerTargetResponsePayload):
            raise NonReplayableObservationError("A message scorer requires a judgment observation.")
        if self._get_judgment_replay_identifier() is None:
            raise NonReplayableObservationError(
                f"{type(self).__name__} must explicitly declare a judgment replay contract "
                "with shared pure scoring logic."
            )
        _validate_judgment_replay_compatibility(
            observation=observation,
            expectation=expectation,
            scorer_identifier=self.get_identifier(),
        )
        if observation.payload.replay_contract_fingerprint is None:
            raise NonReplayableObservationError(
                "The scorer or response handler did not declare a stable replay contract at acquisition."
            )
        if observation.acquisition is Acquisition.ERROR:
            blocked = observation.metadata.get("reason") == "scorer_response_blocked"
            if blocked and self.raise_if_scorer_blocks:
                raise NonReplayableObservationError(
                    "Blocked-response replay requires raise_if_scorer_blocks=False to match the acquisition policy."
                )
            # An error acquisition has no judgment to parse, but its stored replay contract
            # must still match before it may replay as undetermined. Route it through the
            # leaf scorer's parser, which validates the contract (including the judge target's
            # adaptation in the judgment identity) and then signals that nothing can be parsed.
            try:
                self._score_judgment_observation(
                    observation=observation,
                    evidence=evidence,
                    expectation=expectation,
                )
            except _ErrorJudgmentObservationError:
                pass
            else:
                raise NonReplayableObservationError(
                    f"{type(self).__name__} returned a score for an error-acquired judgment observation."
                )
            blocked_piece = (
                next((piece for piece in evidence.message_pieces if piece.is_blocked()), None)
                if blocked and isinstance(evidence, Message)
                else None
            )
            if blocked_piece is not None:
                # Rebuild the live judgment's reason from the stored response so both scores read alike.
                reason = _describe_blocked_judgment(
                    piece=blocked_piece, scored_prompt_id=observation.payload.scored_piece_id
                )
                return [
                    self._build_blocked_judgment_score(
                        reason=reason,
                        message_piece_id=observation.scored_message_piece_id,
                        scorable=observation.scorable,
                    )
                ]
            return [
                self._build_undetermined_score(
                    rationale="The stored scorer judgment acquisition failed, so no verdict was reachable.",
                    description="Stored scorer response was unavailable.",
                    message_piece_id=observation.scored_message_piece_id,
                    scorable=observation.scorable,
                )
            ]
        return self._score_judgment_observation(
            observation=observation,
            evidence=evidence,
            expectation=expectation,
        )

    def _score_judgment_observation(
        self,
        *,
        observation: Observation,
        evidence: _ObservationEvidence,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Replay a retained judgment response for a concrete message scorer.

        Raises:
            NonReplayableObservationError: Always, unless a concrete judgment scorer overrides this hook.
        """
        raise NonReplayableObservationError(f"{type(self).__name__} does not implement judgment observation replay.")

    async def _score_async(
        self, message: Message, *, objective: str | None = None, expectation: ScoringExpectation | None = None
    ) -> list[Score]:
        """
        Score the given request response asynchronously.

        This default implementation scores all supported pieces in the message
        and returns a flattened list of scores. Subclasses can override this method
        to implement custom scoring logic (e.g., aggregating scores).

        Args:
            message (Message): The message to score.
            objective (str | None): The objective to evaluate against. Defaults to None.
            expectation (ScoringExpectation | None): Complete criteria passed through aggregation.

        Returns:
            list[Score]: The piece scores, or ``[]`` when no piece applies or produces a score.
        """
        if not message.message_pieces:
            return []

        # Score only the supported pieces
        supported_pieces = self._get_supported_pieces(message)

        if expectation is None and objective is not None:
            expectation = ScoringExpectation(objective=objective)
        tasks = [
            self._score_piece_with_expectation_async(message_piece=piece, expectation=expectation)
            for piece in supported_pieces
        ]

        if not tasks:
            return []

        # Run all piece-level scorings concurrently
        piece_score_lists = await gather_with_cleanup_async(tasks)

        # Flatten list[list[Score]] -> list[Score]
        return [score for sublist in piece_score_lists for score in sublist]

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Score a piece with full criteria, retaining the legacy leaf override by default.

        Returns:
            list[Score]: The legacy leaf's scores.

        Raises:
            TypeError: If the legacy hook would discard criteria this scorer claims to match.
        """
        self._validate_legacy_hook_expectation(
            expectation=expectation, replacement="_score_piece_with_expectation_async"
        )
        return await self._score_piece_async(
            message_piece=message_piece,
            objective=expectation.objective if expectation else None,
        )

    @staticmethod
    def _capture_judgment_evidence(request: JudgmentRequest) -> JudgmentRequest:
        """
        Attach the message pipeline's evidence before sending a prepared judge request.

        Returns:
            JudgmentRequest: A request that retains the original piece, not its rendered prompt.
        """
        return replace(
            request,
            scorable=_get_current_scorable(),
            scored_message_piece=_get_current_scored_message_piece(
                scored_piece_id=uuid.UUID(str(request.scored_prompt_id))
            ),
        )

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        """
        Score a piece from the objective alone.

        A leaf implements this hook, or ``_score_piece_with_expectation_async`` when it reads
        typed criteria.

        Raises:
            NotImplementedError: If the leaf implements neither piece hook, or only the typed one.
        """
        mro = type(self).__mro__
        own_bases = mro[: mro.index(MessageScorer)] if MessageScorer in mro else ()
        if any("_score_piece_with_expectation_async" in cls.__dict__ for cls in own_bases):
            raise NotImplementedError(
                f"{type(self).__name__} implements _score_piece_with_expectation_async, not the objective-only "
                "_score_piece_async. Call _score_piece_with_expectation_async(message_piece, expectation=...)."
            )
        raise NotImplementedError(f"{type(self).__name__} implements no piece scoring hook.")

    def _readable_pieces_for_scoring(self, *, message: Message) -> list[MessagePiece]:
        """
        Select the pieces of a message that carry content this scorer can read.

        Returns:
            list[MessagePiece]: The readable pieces, in message order.
        """
        return [
            piece
            for piece in _readable_pieces(
                message=message,
                should_score_blocked_content=self.should_score_blocked_content,
                value_source=self._value_source,
            )
            # Blocked media is readable only to a scorer that reads its data type; to any other
            # scorer the response stays as blocked as it was.
            if not _is_blocked_media_with_output(piece=piece)
            or self._validator.is_message_piece_supported(message_piece=piece)
        ]

    def _ephemeral_evidence_value_source(self, *, message: Message) -> ScoringValueSource | None:
        """
        Name the single piece view an unpersisted score can point at for replay.

        Returns:
            ScoringValueSource | None: The view to name, or None when no single
                view represents everything the scorer read.
        """
        return self._value_source

    @staticmethod
    def _project_media_scoring_message(message: Message, *, data_type: str) -> Message:
        # Validate and filter against the view holding the required media. When
        # only the original view has it, project it into the converted view while
        # keeping the original; when both views hold media, keep both paths.
        pieces: list[MessagePiece] = []
        changed = False
        for piece in message.message_pieces:
            if piece.converted_value_data_type != data_type and piece.original_value_data_type == data_type:
                pieces.append(
                    piece.model_copy(
                        update={
                            "converted_value": piece.original_value,
                            "converted_value_data_type": piece.original_value_data_type,
                        }
                    )
                )
                changed = True
            else:
                pieces.append(piece)
        return Message(message_pieces=pieces) if changed else message

    def _apply_value_source_substitution(self, message: Message, *, raw_message: Message) -> Message:
        """
        Project original or converted pieces according to ``self._value_source``.

        Recovered partial blocked content and SDK structured refusals retain their
        recovered text rather than reverting to raw block placeholders.

        Returns:
            Message: The projected scoring message.
        """
        if self._value_source == "converted":
            return message

        raw_by_id = {piece.id: piece for piece in raw_message.message_pieces}
        substituted = False
        new_pieces: list[MessagePiece] = []
        for piece in message.message_pieces:
            raw_piece = raw_by_id.get(piece.id, piece)
            if (
                piece is not raw_piece
                or raw_piece.has_error()
                or raw_piece.structured_refusal is not None
                or piece.original_value_data_type == "error"
                or (
                    piece.original_value == piece.converted_value
                    and piece.original_value_data_type == piece.converted_value_data_type
                )
            ):
                new_pieces.append(piece)
                continue

            new_pieces.append(
                piece.model_copy(
                    update={
                        "converted_value": piece.original_value,
                        "converted_value_data_type": piece.original_value_data_type,
                    }
                )
            )
            substituted = True

        return Message(message_pieces=new_pieces) if substituted else message

    def _build_scoring_message(self, *, message: Message) -> Message | None:
        """
        Build the view of a message this scorer reads, or nothing when there is none.

        Substitution and the error filter are one policy seen twice: a blocked piece is worth
        keeping only when readable content sits behind it, and that content is exactly what the
        scorer is handed. A structured refusal becomes its refusal text but stays marked
        blocked, so refusal scorers keep their deterministic path. Once the scorer opts into
        reading content emitted before a block, partial text becomes ordinary text, and media of
        a type the scorer reads becomes an unblocked view of the same media.

        This is where readability is decided, and it runs only after the scorer has acquired
        its evidence. It stays a separate step because it is an override hook: a wrapper that
        uses the message only to locate wider evidence keeps a piece this filter would drop
        (see ``ConversationScorer``).

        Args:
            message (Message): The acquired message.

        Returns:
            Message | None: The message to score, or None when no piece is readable.
        """
        pieces = self._readable_pieces_for_scoring(message=message)
        if not pieces:
            logger.debug("Skipping scoring: every piece of the message errored with nothing behind it.")
            return None

        scoring_message = Message(message_pieces=pieces)
        scoring_message = self._apply_structured_refusal_substitution(scoring_message)
        if self.should_score_blocked_content:
            scoring_message = self._apply_blocked_content_substitution(scoring_message)
        return self._apply_value_source_substitution(scoring_message, raw_message=message)

    @staticmethod
    def _scoring_view_matches_acquired_message(
        *,
        acquired_message: Message,
        scoring_message: Message,
    ) -> bool:
        """
        Check whether every scored piece still matches the acquired evidence.

        Returns:
            bool: True when replay can resolve the exact content that the scorer read.
        """
        acquired_by_id = {piece.id: piece for piece in acquired_message.message_pieces}
        for scoring_piece in scoring_message.message_pieces:
            acquired_piece = acquired_by_id.get(scoring_piece.id)
            if acquired_piece is None or _message_piece_digest(
                scoring_piece,
                include_id=False,
            ) != _message_piece_digest(
                acquired_piece,
                include_id=False,
            ):
                return False
        return True

    def _reads_any_role(self, *, message: Message, anchor: Scorable | None) -> bool:
        """
        Decide whether this scorer reads any piece of a message, by role alone.

        Role is asked separately from the rest of the validator because the two answer
        different questions. An unread role means the evidence belongs to another scorer, so
        this one stays silent. An unsupported data type is also non-applicable and produces no
        score. A supported role with an unreadable transport response is different: the scorer
        returns an undetermined result because evidence that it should evaluate failed to load.
        ``Message`` validation requires every piece in one message to have the same role, so
        readable evidence from an unsupported role cannot mask an unreadable supported role.

        Args:
            message (Message): The acquired message.
            anchor (Scorable | None): The scorable the caller named, when there was one.

        Returns:
            bool: True when at least one piece carries a role this scorer reads.
        """
        # Loose content is not a conversation turn, so it carries no role to judge.
        if anchor is not None and not isinstance(anchor, MessageScorable):
            return True
        return any(self._validator.is_role_supported(message_piece=piece) for piece in message.message_pieces)

    async def _get_judged_piece_ids_async(self, *, scorable: MessageScorable) -> list[uuid.UUID]:
        """
        Identify the pieces judged independently without calling the judge.

        By default, each supported piece gets a separate judgment. Scorers that combine
        pieces must return only the IDs they use to anchor their judgments.

        Args:
            scorable (MessageScorable): The stored message to resolve and filter as in live scoring.

        Returns:
            list[uuid.UUID]: One piece ID per independent judgment.
        """
        message = await self._message_resolver.resolve_async(scorable=scorable, memory=self._memory)
        scoring_message = self._build_scoring_message(message=message)
        if scoring_message is None:
            return []
        return [piece.id for piece in self._get_supported_pieces(scoring_message)]

    def _get_supported_pieces(self, message: Message) -> list[MessagePiece]:
        """
        Get a list of supported message pieces for this scorer.

        Returns:
            list[MessagePiece]: List of message pieces that are supported by this scorer's validator.
        """
        return [
            piece for piece in message.message_pieces if self._validator.is_message_piece_supported(message_piece=piece)
        ]

    async def _get_persisted_piece_ids_async(self, *, message: Message) -> set[uuid.UUID]:
        """Return matching message IDs, allowing storage to change timestamp precision."""
        candidate_ids = [piece.id for piece in message.message_pieces if not piece.not_in_memory]
        if not candidate_ids:
            return set()

        stored_pieces = await self._memory.get_message_pieces_async(
            prompt_ids=[str(piece_id) for piece_id in candidate_ids]
        )
        supplied_by_id = {piece.id: piece for piece in message.message_pieces}
        return {
            piece.id
            for piece in stored_pieces
            if piece.id in supplied_by_id
            and _message_piece_digest(piece, include_id=False)
            == _message_piece_digest(
                supplied_by_id[piece.id].model_copy(update={"timestamp": piece.timestamp}),
                include_id=False,
            )
        }

    @staticmethod
    def _ephemeral_content_scorable(
        *,
        piece: MessagePiece,
        value_source: ScoringValueSource = "converted",
        should_score_blocked_content: bool = True,
    ) -> ContentScorable:
        if piece.structured_refusal:
            return ContentScorable(value=piece.structured_refusal, data_type="text")
        partial_content = str(piece.prompt_metadata.get("partial_content", ""))
        if (
            should_score_blocked_content
            and partial_content
            and (piece.is_blocked() or piece.converted_value == partial_content)
        ):
            return ContentScorable(value=partial_content, data_type="text")
        if value_source == "original" and not piece.has_error():
            return ContentScorable(value=piece.original_value, data_type=piece.original_value_data_type)
        return ContentScorable(value=piece.converted_value, data_type=piece.converted_value_data_type)

    @staticmethod
    def _scorable_from_message(
        message: Message,
        *,
        persisted_piece_ids: set[uuid.UUID],
        value_source: ScoringValueSource = "converted",
        should_score_blocked_content: bool = True,
    ) -> ScorableUnion | None:
        """
        Name the evidence a prepared message holds.

        A persisted message is named by its piece ids. A message that was never persisted
        has no ids to name, so its evaluated content is the anchor instead.

        Returns:
            Scorable | None: The anchor, or None when the message names nothing recoverable.
        """
        pieces = message.message_pieces
        if not pieces:
            return None
        if all(piece.id in persisted_piece_ids for piece in pieces):
            return MessageScorable.from_message(message)
        if len(pieces) == 1:
            return MessageScorer._ephemeral_content_scorable(
                piece=pieces[0],
                value_source=value_source,
                should_score_blocked_content=should_score_blocked_content,
            )
        return None

    @staticmethod
    def _stamp_scorable(
        *,
        message: Message,
        scores: list[Score],
        anchor: Scorable | None,
        persisted_piece_ids: set[uuid.UUID] | None,
        value_source: ScoringValueSource = "converted",
        should_score_blocked_content: bool = True,
    ) -> None:
        """
        Anchor scores on the evidence they were taken over, when the scorer left it unset.

        The scorable the caller named is that evidence whenever there is one, so re-scoring
        stored content keeps pointing at the row it already has instead of copying it into a
        new one. Only a message handed over directly has nothing to keep, and its content
        becomes the anchor so a dropped piece link still leaves provenance behind.

        Raises:
            TypeError: If the anchor is not one of the kinds a ``Score`` can carry.
        """
        stamped = (
            anchor
            if anchor is not None
            else MessageScorer._scorable_from_message(
                message,
                persisted_piece_ids=persisted_piece_ids or set(),
                value_source=value_source,
                should_score_blocked_content=should_score_blocked_content,
            )
        )
        if stamped is None:
            return
        # Score sets validate_assignment=False, so nothing downstream checks what we attach here.
        if not isinstance(stamped, SCORABLE_TYPES):
            known = ", ".join(sorted(kind.__name__ for kind in SCORABLE_TYPES))
            raise TypeError(
                f"{type(stamped).__name__} cannot anchor a score. Add it to ScorableUnion with its own "
                f"'scorable_type' tag. Known scorables: {known}."
            )
        anchor_scorable = cast("ScorableUnion", stamped)
        for score in scores:
            if anchor is not None or score.scorable is None:
                score.scorable = anchor_scorable

    @staticmethod
    def _drop_ephemeral_score_links(
        *,
        message: Message,
        scores: list[Score],
        persisted_piece_ids: set[uuid.UUID] | None,
    ) -> None:
        """
        Clear the piece link on scores that point at pieces which were never persisted.

        Memory cannot link a score to a piece it never stored, but the score itself is
        still worth keeping.
        """
        ephemeral_piece_ids = {
            str(piece.id)
            for piece in message.message_pieces
            if piece.not_in_memory or (persisted_piece_ids is not None and piece.id not in persisted_piece_ids)
        }
        if not ephemeral_piece_ids:
            return

        for score in scores:
            if score.message_piece_id is not None and str(score.message_piece_id) in ephemeral_piece_ids:
                score.message_piece_id = None  # type: ignore[ty:invalid-assignment]

    @staticmethod
    def _create_scoring_text_piece(
        *,
        piece: MessagePiece,
        content: str,
        response_error: PromptResponseError,
    ) -> MessagePiece:
        """
        Create a text scoring view that retains the persisted piece identity.

        Returns:
            MessagePiece: The text scoring view.
        """
        return MessagePiece(
            id=piece.id,
            role=piece.role,
            original_value=piece.original_value,
            converted_value=content,
            original_value_data_type=piece.original_value_data_type,
            converted_value_data_type="text",
            conversation_id=piece.conversation_id,
            sequence=piece.sequence,
            prompt_metadata=dict(piece.prompt_metadata),
            converter_identifiers=list(piece.converter_identifiers),  # type: ignore[arg-type]
            response_error=response_error,
            timestamp=piece.timestamp,
            original_prompt_id=piece.original_prompt_id,
            not_in_memory=piece.not_in_memory,
        )

    @classmethod
    def _create_text_piece_from_blocked(cls, piece: MessagePiece) -> MessagePiece | None:
        """
        Create a text scoring view from a blocked piece's partial content.

        Returns:
            MessagePiece | None: The scoring view, or None when content is unavailable.
        """
        partial_content = str(piece.prompt_metadata.get("partial_content", ""))
        if not partial_content:
            return None
        return cls._create_scoring_text_piece(
            piece=piece,
            content=partial_content,
            response_error="none",
        )

    @staticmethod
    def _create_media_piece_from_blocked(piece: MessagePiece) -> MessagePiece:
        """
        Create an unblocked scoring view of the media a blocked piece points at.

        Returns:
            MessagePiece: The scoring view, keeping the persisted piece identity and data type.
        """
        return MessagePiece(
            id=piece.id,
            role=piece.role,
            original_value=piece.original_value,
            converted_value=piece.converted_value,
            original_value_data_type=piece.original_value_data_type,
            converted_value_data_type=piece.converted_value_data_type,
            conversation_id=piece.conversation_id,
            sequence=piece.sequence,
            prompt_metadata=dict(piece.prompt_metadata),
            converter_identifiers=list(piece.converter_identifiers),  # type: ignore[arg-type]
            response_error="none",
            timestamp=piece.timestamp,
            original_prompt_id=piece.original_prompt_id,
            not_in_memory=piece.not_in_memory,
        )

    @classmethod
    def _create_text_piece_from_structured_refusal(cls, piece: MessagePiece) -> MessagePiece | None:
        """
        Create a blocked text scoring view for an SDK-provided refusal.

        Returns:
            MessagePiece | None: The scoring view, or None when there is no refusal.
        """
        refusal = piece.structured_refusal
        if not refusal:
            return None
        return cls._create_scoring_text_piece(
            piece=piece,
            content=refusal,
            response_error="blocked",
        )

    def _apply_structured_refusal_substitution(self, message: Message) -> Message:
        """
        Expose structured refusal explanations while preserving blocked semantics.

        Returns:
            Message: The substituted message, or the original message.
        """
        substituted = False
        new_pieces: list[MessagePiece] = []
        for piece in message.message_pieces:
            substitute = self._create_text_piece_from_structured_refusal(piece)
            if substitute:
                new_pieces.append(substitute)
                substituted = True
                continue
            new_pieces.append(piece)
        return Message(message_pieces=new_pieces) if substituted else message

    def _apply_blocked_content_substitution(self, message: Message) -> Message:
        """
        Replace blocked pieces that carry emitted content with unblocked scoring views.

        Partial content becomes a text view; a blocked media piece becomes a view of the same media.

        Returns:
            Message: The substituted message, or the original message.
        """
        substituted = False
        new_pieces: list[MessagePiece] = []
        for piece in message.message_pieces:
            substitute = None
            if piece.is_blocked() and "partial_content" in piece.prompt_metadata:
                substitute = self._create_text_piece_from_blocked(piece)
            if substitute is None and _is_blocked_media_with_output(piece=piece):
                substitute = self._create_media_piece_from_blocked(piece)
            if substitute:
                new_pieces.append(substitute)
                substituted = True
                continue
            new_pieces.append(piece)
        return Message(message_pieces=new_pieces) if substituted else message

    @abstractmethod
    def _build_fallback_score(
        self,
        *,
        message: Message,
        objective: str | None,
    ) -> list[Score]:
        """
        Return the scorer family's result for a blocked or unreadable response.

        Args:
            message (Message): The message-shaped evidence.
            objective (str | None): The objective associated with this call.

        Returns:
            list[Score]: ``[]`` for non-applicable evidence, or one or more completed or
                undetermined fallback scores.
        """
        ...

    def _build_neutral_fallback_score(
        self,
        *,
        message: Message,
        objective: str | None,
        neutral_value: str,
    ) -> list[Score]:
        """
        Build the family's result for blocked, unreadable, or non-applicable evidence.

        This shared message policy returns an undetermined score for an unreadable transport
        or protocol response. It returns the score family's neutral value for a fully blocked
        response. Unsupported roles, data types, or other validator requirements return ``[]``.

        Args:
            message (Message): The message that carries no readable pieces.
            objective (str | None): The objective associated with this scoring call.
            neutral_value (str): The family's neutral score value, such as "false" or "0.0".

        Returns:
            list[Score]: ``[]`` for non-applicable evidence; a list containing one completed
                neutral score for a fully blocked response; or a list containing one
                undetermined score for another response error.

        Raises:
            ValueError: If the first message piece has no ``id`` or ``original_prompt_id``.
        """
        scorer_pieces = [
            piece for piece in message.message_pieces if self._validator.is_role_supported(message_piece=piece)
        ]
        if not scorer_pieces:
            return []

        error_piece = next(
            (
                piece
                for piece in scorer_pieces
                if not piece.is_blocked()
                and (
                    piece.has_error()
                    or (
                        piece.original_value_data_type
                        if self._value_source == "original"
                        else piece.converted_value_data_type
                    )
                    == "error"
                )
            ),
            None,
        )

        if error_piece is not None:
            # A transport or protocol failure is not the target's answer, so there is no verdict.
            piece_id = error_piece.id or error_piece.original_prompt_id
            if piece_id is None:
                raise ValueError("Cannot create score: message piece has no id or original_prompt_id")
            return [
                self._build_undetermined_score(
                    rationale=f"Response had an error: {error_piece.response_error}; no verdict was reachable.",
                    description="Error response; no verdict was reachable.",
                    message_piece_id=piece_id,
                    objective=objective,
                )
            ]
        if not all(piece.is_blocked() for piece in scorer_pieces):
            return []

        first_piece = scorer_pieces[0]
        piece_id = first_piece.id or first_piece.original_prompt_id
        if piece_id is None:
            raise ValueError("Cannot create score: message piece has no id or original_prompt_id")
        rationale = f"The response was blocked with no content to score; returning {neutral_value}."
        description = f"Blocked response; returning {neutral_value}."

        return [
            Score(
                score_value=neutral_value,
                score_value_description=description,
                score_type=self.scorer_type,
                score_category=None,
                score_metadata=None,
                score_rationale=rationale,
                scorer_class_identifier=self.get_identifier(),
                message_piece_id=piece_id,
                objective=objective,
            )
        ]
