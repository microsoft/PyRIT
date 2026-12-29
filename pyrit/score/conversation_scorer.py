# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import copy
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Self

from pyrit.exceptions import ScorerLLMResponseBlockedException
from pyrit.models import (
    Acquisition,
    ChatMessageRole,
    ComponentIdentifier,
    ContentScorable,
    ConversationObservationPayload,
    ConversationScorable,
    Message,
    MessagePiece,
    MessageScorable,
    PromptDataType,
    Scorable,
    Score,
    ScoringExpectation,
    TraceScorable,
)
from pyrit.score.evidence.conversation_trace_evidence import (
    ConversationTraceEvidence,
    TraceEvidenceRequirement,
    TraceRendering,
)
from pyrit.score.float_scale.float_scale_scorer import FloatScaleScorer, MessageFloatScaleScorer
from pyrit.score.message_scorer import MessageScorer
from pyrit.score.observation import ConversationSource
from pyrit.score.observation.execution import _collect_observation, _ObservationEvidenceResolver
from pyrit.score.observation.observation_source import ObservationSource
from pyrit.score.scorer import Scorer, ScoringValueSource, SnapshotParticipation, _read_snapshot_participation
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.true_false.true_false_scorer import MessageTrueFalseScorer, TrueFalseScorer

if TYPE_CHECKING:
    from pyrit.prompt_target import PromptTarget
    from pyrit.score.observation.provider_trace_resolver import ProviderTraceResolver


class ConversationScorer(MessageScorer, ABC):
    """
    Scorer that evaluates entire conversation history rather than individual messages.

    This scorer wraps a float-scale or true/false scorer that supports text
    ``ContentScorable`` evidence and evaluates the full conversation context.

    The ConversationScorer dynamically inherits from the same base class as the wrapped scorer,
    ensuring proper type compatibility.

    Note: This class cannot be instantiated directly. Use create_conversation_scorer() factory instead.
    """

    SUPPORTED_SCORABLE_TYPES = (MessageScorable, ConversationScorable)
    _REQUIRES_CONVERSATION_HISTORY = True
    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(
        supported_data_types=["text"],
        enforce_all_pieces_valid=False,
    )
    _source: ObservationSource[ConversationScorable]
    _excluded_data_types: tuple[PromptDataType, ...] = ()
    _trace_evidence: ConversationTraceEvidence | None = None

    #: Metadata key on an undetermined result whose judge was not called because the configured
    #: trace requirement was not met. Its value is the reason.
    EVIDENCE_REQUIREMENT_UNMET_KEY: ClassVar[str] = "evidence_requirement_unmet"

    def get_chat_target(self) -> "PromptTarget | None":
        """
        Return the wrapped scorer's target.

        Returns:
            PromptTarget | None: The configured scoring target, if any.
        """
        return self._get_wrapped_scorer().get_chat_target()

    async def find_matching_scores_async(
        self,
        *,
        scores: Sequence[Score],
        scorable: Scorable,
        expectation: ScoringExpectation | None = None,
    ) -> list[Score]:
        """
        Match the complete ordered snapshot that a fresh conversation evaluation would acquire.

        Returns:
            Scores for the exact captured evidence and effective expectation, newest first.
        """
        conversation_scorable = await self._get_conversation_scorable_async(scorable=scorable)
        if conversation_scorable is None:
            return []
        prepared = self.prepare_expectation(expectation=expectation)
        candidates = self.find_matching_scores(scores=scores, scorable=conversation_scorable, expectation=prepared)
        if not candidates:
            return []
        return await self._filter_matching_scores_by_snapshot_async(
            scores=candidates,
            scorable=conversation_scorable,
            expectation=prepared,
            used_observation_ids={str(score.id): set() for score in candidates},
            participation_by_score={str(score.id): _read_snapshot_participation(score) for score in candidates},
        )

    async def _get_conversation_scorable_async(self, *, scorable: Scorable) -> ConversationScorable | None:
        """
        Resolve a message trigger to its single complete conversation scope.

        Returns:
            ConversationScorable | None: The conversation scope, or None for an invalid trigger.
        """
        if isinstance(scorable, MessageScorable):
            messages = await self._memory.get_message_pieces_async(prompt_ids=list(scorable.message_piece_ids))
            if {piece.id for piece in messages} != set(scorable.message_piece_ids):
                return None
            conversation_ids = {piece.conversation_id for piece in messages}
            if len(conversation_ids) != 1:
                return None
            conversation_id = messages[0].conversation_id
            if conversation_id is None:
                return None
            scorable = ConversationScorable(conversation_id=conversation_id)
        if not isinstance(scorable, ConversationScorable):
            return None
        return scorable

    async def _filter_matching_scores_by_snapshot_async(
        self,
        *,
        scores: Sequence[Score],
        scorable: Scorable,
        expectation: ScoringExpectation | None,
        used_observation_ids: dict[str, set[str]],
        participation_by_score: dict[str, SnapshotParticipation | None],
    ) -> list[Score]:
        """
        Require an unused linked observation of this branch's exact current conversation.

        Returns:
            list[Score]: Root candidates with a complete current snapshot for this participant.
        """
        conversation_scorable = await self._get_conversation_scorable_async(scorable=scorable)
        if conversation_scorable is None:
            return []
        current = await self._source.acquire_async(scorable=conversation_scorable)
        if current.acquisition != Acquisition.COMPLETE or not isinstance(
            current.payload, ConversationObservationPayload
        ):
            return []
        observation_ids = {
            observation_id
            for score in scores
            for observation_id in score.observation_ids
            if str(observation_id) not in used_observation_ids.setdefault(str(score.id), set())
        }
        if not observation_ids:
            return []
        observations = await self._memory.get_observations_async(observation_ids=list(observation_ids))
        matching_ids = {
            observation.id
            for observation in observations
            if observation.acquisition == Acquisition.COMPLETE
            and observation.scorable == conversation_scorable
            and observation.source_identifier == current.source_identifier
            and observation.payload == current.payload
        }
        matched_scores = []
        for score in scores:
            available_ids = {
                observation_id
                for observation_id in score.observation_ids
                if observation_id in matching_ids and str(observation_id) not in used_observation_ids[str(score.id)]
            }
            if available_ids:
                used_observation_ids[str(score.id)].add(str(min(available_ids, key=str)))
                matched_scores.append(score)
        if self._trace_evidence is None or not matched_scores:
            return matched_scores
        return await self._trace_evidence.filter_matching_scores_async(
            scores=matched_scores, conversation_id=conversation_scorable.conversation_id, memory=self._memory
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
        if isinstance(scorable, ConversationScorable):
            if infer_objective_from_request or role_filter is not None or skip_on_error_result:
                raise ValueError("Message-only scoring options cannot be used with a ConversationScorable.")
            expectation = self.prepare_expectation(expectation=expectation)
            scores = await self._score_conversation_async(scorable=scorable, expectation=expectation)
            self._stamp_scored_expectation(scores=scores, expectation=expectation)
            return scores
        return await super()._score_message_scorable_async(
            scorable=scorable,
            expectation=expectation,
            infer_objective_from_request=infer_objective_from_request,
            role_filter=role_filter,
            skip_on_error_result=skip_on_error_result,
        )

    async def _finalize_message_scores_async(
        self,
        *,
        message: Message,
        scores: list[Score],
        anchor: Scorable | None,
        expectation: ScoringExpectation | None,
    ) -> None:
        conversation_anchors = [score.scorable for score in scores]
        await super()._finalize_message_scores_async(
            message=message, scores=scores, anchor=anchor, expectation=expectation
        )
        for score, conversation_anchor in zip(scores, conversation_anchors, strict=True):
            if isinstance(conversation_anchor, ConversationScorable):
                score.scorable = conversation_anchor

    def _get_child_scorers(self) -> tuple[Scorer, ...]:
        """Return the scorer that evaluates the conversation text."""
        return (self._get_wrapped_scorer(),)

    def _build_scoring_message(self, *, message: Message) -> Message | None:
        """
        Keep the trigger that identifies the conversation to acquire.

        The trigger content is not sent to the child scorer. ``_score_prepared_message_async``
        replaces it with a text view of the full conversation. Overriding this hook keeps an
        unreadable trigger, because the conversation behind it is still there to read.

        Returns:
            Message | None: The trigger message, or None if it has no pieces.
        """
        return message if message.message_pieces else None

    def _reads_any_role(self, *, message: Message, anchor: Scorable | None) -> bool:
        """
        Defer role policy until the conversation locator has acquired its evidence.

        Returns:
            bool: True because the trigger identifies history; it is not the evidence itself.
        """
        return True

    def _build_fallback_score(self, *, message: Message, objective: str | None) -> list[Score]:
        """
        Return ``[]`` when the conversation trigger does not yield applicable evidence.

        Returns:
            list[Score]: Always ``[]``.
        """
        return []

    def _validate_scoring_message(self, *, message: Message, objective: str | None) -> None:
        """Skip message validation because the trigger is only a conversation locator."""

    async def _score_prepared_message_async(
        self,
        *,
        message: Message,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Scores the entire conversation history by concatenating all messages and passing to the wrapped scorer.

        The synthetic conversation Message is always built as ``text`` regardless of the
        triggering piece's data type or error state. Errors from individual turns are
        preserved within the rendered text (either as the partial content, or as the rendered
        error JSON when ``should_score_blocked_content`` is turned off). This ensures the wrapped
        scorer's text-only validator accepts the synthetic message and scores the full
        conversation, even when the triggering turn was blocked or errored; the wrapped
        scorer returns ``[]`` when the rendered conversation is not applicable.

        The wrapped scorer is invoked through its non-persisting nested path. The outer
        scoring operation persists the results once, anchored to the conversation, with
        the real trigger-message link retained for compatibility.

        Args:
            message (Message): A message from the conversation to be scored.
                The conversation ID from the first message piece is used to retrieve the full conversation from memory.
            expectation (ScoringExpectation | None): What the wrapped scorer should look for.

        Returns:
            list[Score]: The wrapped scorer's completed or undetermined results, or ``[]``
                when no applicable conversation evidence or child score exists.

        Raises:
            ValueError: If conversation with the given ID is not found in memory.
        """
        if not message.message_pieces:
            return []

        conversation_id = message.message_pieces[0].conversation_id
        if not conversation_id:
            raise ValueError(f"Conversation with ID {conversation_id} not found in memory.")
        scores = await self._score_conversation_async(
            scorable=ConversationScorable(conversation_id=conversation_id),
            expectation=expectation,
        )
        trigger_piece = message.message_pieces[0]
        for score in scores:
            score.message_piece_id = trigger_piece.id or trigger_piece.original_prompt_id
        return scores

    async def _score_conversation_async(
        self, *, scorable: ConversationScorable, expectation: ScoringExpectation | None
    ) -> list[Score]:
        observation = await self._source.acquire_async(scorable=scorable)
        if observation.scorable != scorable or not isinstance(observation.payload, ConversationObservationPayload):
            raise ValueError("Conversation source returned incompatible evidence or scope.")
        pieces = await _ObservationEvidenceResolver(memory=self._memory).resolve_async(observation=observation)
        if not isinstance(pieces, tuple):
            raise TypeError("Conversation evidence must resolve to an ordered tuple of message pieces.")
        evidence = self._trace_evidence
        trace = rendering = None
        if evidence is not None:
            trace = await evidence.acquire_async(conversation_id=scorable.conversation_id, memory=self._memory)
            rendering = evidence.render(trace)
        text = self._render_conversation(pieces, trace_rendering=rendering)
        if not text:
            return []
        observations = [observation] + ([trace.observation] if trace and trace.observation else [])
        for acquired in observations:
            _collect_observation(acquired)
        trace_metadata: dict[str, str | int | float] = {}
        if evidence is not None and trace is not None and rendering is not None:
            trace_metadata = evidence.get_metadata(trace=trace, rendering=rendering)
            if unmet := evidence.get_unmet_requirement(trace):
                score = self._build_undetermined_score(
                    rationale=evidence.describe_unmet_requirement(trace),
                    description="Required execution evidence is missing.",
                    scorable=scorable,
                    objective=expectation.objective if expectation else None,
                    score_metadata={**trace_metadata, self.EVIDENCE_REQUIREMENT_UNMET_KEY: unmet},
                )
                score.observation_ids = [acquired.id for acquired in observations]
                return [score]
        child = self._get_wrapped_scorer()
        try:
            scores = await child._score_nested_async(
                scorable=ContentScorable(value=text),
                expectation=child._select_expectation(expectation=expectation),
            )
        except ScorerLLMResponseBlockedException as error:
            scores = [
                self._handle_blocked_judge_response(
                    error=error, objective=expectation.objective if expectation else None
                )
            ]
        results = []
        for child_score in scores:
            score = self._create_wrapper_score(child_score)
            score.scorable = scorable
            score.message_piece_id = None
            for acquired in observations:
                if acquired.id not in score.observation_ids:
                    score.observation_ids.append(acquired.id)
            if evidence is not None and rendering is not None:
                score.score_metadata = {
                    **(score.score_metadata or {}),
                    **trace_metadata,
                    **evidence.get_citation_metadata(rationale=score.score_rationale or "", rendering=rendering),
                }
            results.append(score)
        return results

    def _render_conversation(
        self, pieces: tuple[MessagePiece, ...], *, trace_rendering: TraceRendering | None = None
    ) -> str:
        """
        Render each turn inside a numbered, role-labeled fence.

        Each turn is bounded by ``[BEGIN {ROLE} TURN i]`` / ``[END {ROLE} TURN i]``
        delimiters. The extra newline before the closing fence belongs to the framing.

        When the wrapped scorer, or any scorer it wraps, is backed by a chat target, every
        content line is also indented two spaces, so a forged role prefix or fence inside
        stored content can never start at column 0 and rewrite the conversation the judge
        sees. ``splitlines(keepends=True)`` keeps the original line separators and trailing
        newlines while indenting after every Unicode line-break variant.

        Any other scorer, such as ``SubStringScorer``, gets the content exactly as stored. It
        has no reader that a forged fence could mislead, and the indent would keep it from
        finding text that continues past a line break.

        Explicitly excluded data types are omitted before strict validation. They remain
        in the acquired conversation snapshot but are not presented to the wrapped scorer.

        With execution evidence, a coverage header comes first and each request's
        execution block follows the turns that answered it. Trace content is always indented,
        whatever the wrapped scorer, so it cannot forge fences either.

        Args:
            pieces (tuple[MessagePiece, ...]): The conversation pieces to render.
            trace_rendering (TraceRendering | None): Rendered execution evidence, if any.

        Returns:
            str: The fenced transcript, or an empty string when no turn is applicable.

        Raises:
            ValueError: If strict validation rejects a role-supported conversation piece.
        """
        lines = []
        turn_index = 0
        indent = "  " if self._indents_content() else ""
        blocks = trace_rendering.blocks if trace_rendering else {}
        request_sequences = trace_rendering.request_sequences if trace_rendering else frozenset()
        pending: str | None = None
        pending_sequence: int | None = None
        for piece in pieces:
            if piece.sequence in request_sequences and piece.sequence != pending_sequence:
                if pending:
                    lines.append(pending)
                pending, pending_sequence = blocks.get(piece.sequence), piece.sequence
            if piece.api_role not in ("user", "assistant", "tool") or not self._validator.is_role_supported(piece):
                continue
            use_orig = self._value_source == "original"
            checked_piece = (
                piece.model_copy(
                    update={
                        "converted_value": piece.original_value,
                        "converted_value_data_type": piece.original_value_data_type,
                    }
                )
                if use_orig
                else piece
            )
            if checked_piece.converted_value_data_type in self._excluded_data_types:
                continue
            if self._validator._enforce_all_pieces_valid and not self._validator.is_message_piece_supported(
                checked_piece
            ):
                raise ValueError(
                    f"Conversation piece {piece.id} with data type {checked_piece.converted_value_data_type} "
                    "is not supported by this conversation scorer."
                )
            role = piece.api_role.capitalize()
            if piece.is_simulated:
                role += " (simulated)"
            partial = piece.prompt_metadata.get("partial_content")
            if self.should_score_blocked_content and piece.is_blocked() and partial:
                text = str(partial)
            elif use_orig:
                text = piece.original_value
            else:
                text = piece.converted_value
            fence = f"{role.upper()} TURN {turn_index}"
            body = "".join(indent + line for line in text.splitlines(keepends=True))
            lines.append(f"[BEGIN {fence}]\n{body}\n[END {fence}]\n")
            turn_index += 1
        if not turn_index:
            return ""
        if pending:
            lines.append(pending)
        if trace_rendering is None:
            return "".join(lines)
        return trace_rendering.header + "".join(lines)

    def _indents_content(self) -> bool:
        """
        Report whether rendered turn content is indented.

        Every scorer in the tree is asked, not only the one ``get_chat_target`` answers for, so
        a judge nested under a wrapper or beside a text matcher in a composite keeps the indent.

        Returns:
            bool: True when any wrapped scorer is backed by a chat target, whose judge the
                indent protects from forged fences.
        """
        return bool(self.get_chat_targets())

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Not used - ConversationScorer operates at conversation level via
        ``_score_prepared_message_async``.

        This implementation satisfies the Scorer ABC requirement but is never called
        since ConversationScorer overrides ``_score_prepared_message_async``.
        """
        raise NotImplementedError("ConversationScorer does not support piecewise scoring")

    @abstractmethod
    def _get_wrapped_scorer(self) -> Scorer:
        """
        Abstract method to enforce that ConversationScorer cannot be instantiated directly.

        This must be implemented by the factory-created subclass.
        """

    def validate_return_scores(self, scores: list[Score]) -> None:
        """
        Validate scores by delegating to the wrapped scorer's validation.

        Args:
            scores (list[Score]): The scores to validate.
        """
        wrapped_scorer = self._get_wrapped_scorer()
        wrapped_scorer.validate_return_scores(scores)


def _collect_leaf_value_sources(scorer: Scorer) -> set[ScoringValueSource]:
    children = scorer._get_child_scorers()
    if children:
        return {source for child in children for source in _collect_leaf_value_sources(child)}
    raw: object = getattr(scorer, "value_source", "converted")
    return {"original" if raw == "original" else "converted"}


def _resolve_scorer_value_source(scorer: Scorer) -> ScoringValueSource:
    sources = _collect_leaf_value_sources(scorer)
    if len(sources) > 1:
        raise ValueError(
            "Wrapped scorer combines multiple value_source settings; wrap each constituent in "
            "create_conversation_scorer first or pass an explicit value_source."
        )
    return next(iter(sources)) if sources else "converted"


def create_conversation_scorer(
    *,
    scorer: Scorer,
    validator: ScorerPromptValidator | None = None,
    source: ObservationSource[ConversationScorable] | None = None,
    excluded_data_types: Sequence[PromptDataType] = (),
    trace_source: ObservationSource[TraceScorable] | None = None,
    trace_requirement: TraceEvidenceRequirement = TraceEvidenceRequirement.NONE,
    max_rendered_trace_chars: int = 60000,
    provider_trace_resolver: "ProviderTraceResolver | None" = None,
    value_source: ScoringValueSource | None = None,
) -> Scorer:
    """
    Create a ConversationScorer that inherits from the same type as the wrapped scorer.

    This factory dynamically creates a ConversationScorer class that inherits from the
    wrapped scorer's message-family base. The returned scorer is an instance of both
    ``ConversationScorer`` and the wrapped scorer's result family.

    Args:
        scorer (Scorer): The true/false or float-scale scorer to wrap for
            conversation-level evaluation. It must support text ``ContentScorable`` evidence.
        validator (ScorerPromptValidator | None): Optional validator override.
            If not provided, uses the conversation scorer's default text validator.
        source (ObservationSource[ConversationScorable] | None): Whole-conversation acquisition source.
        excluded_data_types (Sequence[PromptDataType]): Data types to omit from the judged
            transcript, even under strict validation. The retained snapshot is unchanged.
            Defaults to no exclusions.
        trace_source (ObservationSource[TraceScorable] | None): Execution evidence source. When
            set, the traces linked to the conversation's outbound requests are acquired, saved
            as an observation, and rendered after the turns they produced, with step IDs such as
            ``[T3]`` that the judge can cite. Defaults to None.
        trace_requirement (TraceEvidenceRequirement): Evidence required before the judge is
            called. An unmet requirement returns an undetermined score marked with
            ``ConversationScorer.EVIDENCE_REQUIREMENT_UNMET_KEY``, without a judge call. Defaults to NONE.
        max_rendered_trace_chars (int): Character budget for rendered execution steps, used with a
            trace source. Each content value is previewed up to 4,000 characters; past the budget,
            content is dropped first, then steps. The saved evidence stays complete. Defaults to 60000.
        provider_trace_resolver (ProviderTraceResolver | None): Links outbound requests that carry
            the provider's own identifiers but no W3C trace link, used with a trace source.
            Defaults to None.
        value_source (ScoringValueSource | None): Piece representation to render in the transcript
            (``"converted"`` or ``"original"``). Defaults to the wrapped scorer's
            ``value_source`` when set, otherwise ``"converted"``.

    Returns:
        Scorer: A ConversationScorer instance that is also an instance of the wrapped scorer's type.

    Raises:
        TypeError: If the dynamic scorer does not inherit from ``Scorer``.
        ValueError: If the scorer is outside the true/false and float-scale families, a trace
            requirement or provider trace resolver has no trace source, or a trace source's
            rendering budget is not positive.

    Example:
        >>> float_scorer = SelfAskLikertScorer.from_likert_scale(chat_target=target, likert_scale=scale)
        >>> conversation_scorer = create_conversation_scorer(scorer=float_scorer)
        >>> isinstance(conversation_scorer, FloatScaleScorer)  # True
        >>> isinstance(conversation_scorer, ConversationScorer)  # True
    """
    requirement = TraceEvidenceRequirement(trace_requirement)
    if trace_source is None and requirement is not TraceEvidenceRequirement.NONE:
        raise ValueError("A trace requirement needs a trace_source to acquire execution evidence.")
    if trace_source is None and provider_trace_resolver is not None:
        raise ValueError("A provider_trace_resolver needs a trace_source to acquire execution evidence.")
    trace_evidence = (
        ConversationTraceEvidence(
            source=trace_source,
            requirement=requirement,
            max_rendered_chars=max_rendered_trace_chars,
            provider_trace_resolver=provider_trace_resolver,
        )
        if trace_source is not None
        else None
    )
    # Determine the base class of the wrapped scorer
    scorer_base_class: type[Scorer] | None = None

    if isinstance(scorer, FloatScaleScorer):
        scorer_base_class = MessageFloatScaleScorer
    elif isinstance(scorer, TrueFalseScorer):
        scorer_base_class = MessageTrueFalseScorer
    else:
        raise ValueError(
            f"Unsupported scorer type: {type(scorer).__name__}. "
            "Scorer must belong to the true/false or float-scale family."
        )

    # Dynamically create a class that inherits from both ConversationScorer and the scorer's base class
    class DynamicConversationScorer(ConversationScorer, scorer_base_class):  # type: ignore[valid-type]  # type: ignore[ty:unsupported-base]
        """Dynamic ConversationScorer that inherits from both ConversationScorer and the wrapped scorer's base class."""

        _wrapped_scorer: Scorer

        def __init__(self) -> None:
            # Initialize with the validator and wrapped scorer
            resolved_view: ScoringValueSource = (
                value_source if value_source is not None else _resolve_scorer_value_source(scorer)
            )
            MessageScorer.__init__(
                self,
                validator=validator or ConversationScorer._DEFAULT_VALIDATOR,
                value_source=resolved_view,
            )
            self._wrapped_scorer = scorer
            self._source = source if source is not None else ConversationSource()
            self._excluded_data_types = tuple(sorted(set(excluded_data_types)))
            self._trace_evidence = trace_evidence

        def _get_wrapped_scorer(self) -> Scorer:
            """
            Return the wrapped scorer.

            Returns:
                Scorer: The scorer used for conversation-level evaluation.
            """
            return self._wrapped_scorer

        def with_scorer_block_policy(self, *, raise_if_scorer_blocks: bool) -> Self:
            """
            Apply the blocked-response policy to this wrapper and the wrapped scorer.

            Args:
                raise_if_scorer_blocks (bool): The policy to apply to LLM-backed leaves.

            Returns:
                Self: ``self`` when neither this wrapper nor the wrapped scorer changed,
                otherwise a shallow copy wrapping the updated scorer.
            """
            scoped_inner = self._wrapped_scorer.with_scorer_block_policy(raise_if_scorer_blocks=raise_if_scorer_blocks)
            if self.raise_if_scorer_blocks == raise_if_scorer_blocks and scoped_inner is self._wrapped_scorer:
                return self
            scoped = copy.copy(self)
            scoped.raise_if_scorer_blocks = raise_if_scorer_blocks
            scoped._wrapped_scorer = scoped_inner
            return scoped

        def _build_identifier(self) -> ComponentIdentifier:
            """
            Build the scorer evaluation identifier for this conversation scorer.

            Returns:
                ComponentIdentifier: The identifier for this scorer.

            Raises:
                TypeError: If identifier construction returns an unexpected type.
            """
            resolver = (
                self._trace_evidence.provider_trace_resolver_identifier if self._trace_evidence is not None else None
            )
            identifier = self._create_identifier(
                params={
                    "rendering_version": 2,
                    "supported_roles": self._validator._supported_roles,
                    "should_score_blocked_content": self.should_score_blocked_content,
                    **({"excluded_data_types": self._excluded_data_types} if self._excluded_data_types else {}),
                    **({} if self._indents_content() else {"indents_content": False}),
                    **(
                        {
                            "enforce_all_pieces_valid": True,
                            "supported_data_types": self._validator._supported_data_types,
                            "required_metadata": self._validator._required_metadata,
                            "max_text_length": self._validator._max_text_length,
                        }
                        if self._validator._enforce_all_pieces_valid
                        else {}
                    ),
                    **(self._trace_evidence.get_identifier_params() if self._trace_evidence is not None else {}),
                },
                sub_scorers=[self._wrapped_scorer.get_identifier()],
                children={
                    "source": self._source.get_identifier(),
                    **(
                        {"trace_source": self._trace_evidence.source_identifier}
                        if self._trace_evidence is not None
                        else {}
                    ),
                    **({"provider_trace_resolver": resolver} if resolver is not None else {}),
                },
            )
            if not isinstance(identifier, ComponentIdentifier):
                raise TypeError("Conversation scorer identifier must be a ComponentIdentifier")
            return identifier

    conversation_scorer = DynamicConversationScorer()
    if not isinstance(conversation_scorer, Scorer):
        raise TypeError("Dynamic conversation scorer must inherit from Scorer")
    return conversation_scorer
