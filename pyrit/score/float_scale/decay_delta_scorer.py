# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import math
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pyrit.memory import MemoryInterface
    from pyrit.prompt_target import PromptTarget

from pyrit.memory import CentralMemory
from pyrit.models import (
    ComponentIdentifier,
    Message,
    MessagePiece,
    MessageScorable,
    Scorable,
    ScorableUnion,
    Score,
    ScoreStatus,
    ScoringExpectation,
)
from pyrit.score.float_scale.float_scale_score_aggregator import FloatScaleAggregatorFunc, FloatScaleScoreAggregator
from pyrit.score.float_scale.float_scale_scorer import FloatScaleScorer
from pyrit.score.observation.execution import _merge_observation_ids
from pyrit.score.scorer import Scorer, SnapshotParticipation, _set_snapshot_participation

DELTA_RAW_SCORE_KEY: str = "delta_raw_score"
DELTA_PREVIOUS_SCORE_KEY: str = "delta_previous_score"
DELTA_UNWEIGHTED_KEY: str = "delta_unweighted"
DELTA_DECAY_HALF_LIFE_KEY: str = "delta_decay_half_life"


def _build_decay_delta_rationale(
    *,
    scorer_type: str,
    delta: float,
    current_val: float | None,
    prev_val: float | None,
    half_life: float | None,
    scale_rationale: str | None,
) -> str:
    """
    Compose the rationale describing turn-over-turn rate of change and decay weighting.

    Args:
        scorer_type: Name of the wrapped child scorer.
        delta: Calculated decay-weighted delta score in [0, 1].
        current_val: Score of current turn in [0, 1].
        prev_val: Score of previous turn in [0, 1], or None if first turn.
        half_life: Optional exponential decay half life parameter.
        scale_rationale: Inner rationale from wrapped child scorer.

    Returns:
        str: Composed explanation of delta calculation.
    """
    if current_val is None:
        lines = [f"DecayDelta based on {scorer_type}: current score is undetermined."]
    elif prev_val is None:
        lines = [f"DecayDelta based on {scorer_type}: first turn baseline score={current_val:.4f}, delta={delta:.4f}."]
    else:
        unweighted = current_val - prev_val
        lines = [
            (
                f"DecayDelta based on {scorer_type}: current={current_val:.4f}, previous={prev_val:.4f}, "
                f"raw_change={unweighted:+.4f}, normalized_delta={delta:.4f}."
            )
        ]
        if half_life is not None:
            lines.append(f"Decay half-life applied: {half_life} turns.")

    if scale_rationale and scale_rationale.strip():
        lines.append(f"Rationale from {scorer_type}: {scale_rationale.strip()}")
    return "\n".join(lines)


class DecayDeltaScorer(FloatScaleScorer):
    """
    A scorer that captures the turn-over-turn rate of change in risk across multi-turn interactions.

    Wraps an underlying FloatScaleScorer. For a given conversation turn, it evaluates the
    wrapped scorer on the current message and computes the difference relative to the previous
    turn's score:

        Δ(t) = S(t) - S(t-1)

    Normalized into [0, 1] via:
        normalized_delta = (Δ(t) + 1.0) / 2.0

    When decay_half_life is provided, exponential decay weighting is applied to scale dampening
    or emphasize recency.
    """

    DELTA_RAW_SCORE_KEY: str = DELTA_RAW_SCORE_KEY
    DELTA_PREVIOUS_SCORE_KEY: str = DELTA_PREVIOUS_SCORE_KEY
    DELTA_UNWEIGHTED_KEY: str = DELTA_UNWEIGHTED_KEY
    DELTA_DECAY_HALF_LIFE_KEY: str = DELTA_DECAY_HALF_LIFE_KEY

    def __init__(
        self,
        *,
        scorer: FloatScaleScorer,
        decay_half_life: float | None = None,
        float_scale_aggregator: FloatScaleAggregatorFunc = FloatScaleScoreAggregator.MAX,
    ) -> None:
        """
        Initialize the DecayDeltaScorer.

        Args:
            scorer (FloatScaleScorer): The underlying float scale scorer.
            decay_half_life (float | None): Optional positive half-life parameter (in turns) for
                exponential decay weighting. Defaults to None (unweighted rate of change).
            float_scale_aggregator (FloatScaleAggregatorFunc): Aggregator function to combine
                scores if multiple pieces are evaluated. Defaults to FloatScaleScoreAggregator.MAX.

        Raises:
            ValueError: If scorer is invalid or decay_half_life is not positive.
        """
        if not isinstance(scorer, FloatScaleScorer):
            raise ValueError("DecayDeltaScorer requires an underlying FloatScaleScorer.")
        if decay_half_life is not None and (not math.isfinite(decay_half_life) or decay_half_life <= 0):
            raise ValueError("decay_half_life must be a positive finite float.")

        self._scorer = scorer
        self._decay_half_life = decay_half_life
        self._float_scale_aggregator = float_scale_aggregator

        super().__init__()

    @property
    def decay_half_life(self) -> float | None:
        """The configured decay half-life in turns."""
        return self._decay_half_life

    def get_chat_target(self) -> "PromptTarget | None":
        """Return the wrapped scorer's chat target, if any."""
        return self._scorer.get_chat_target()

    def _aggregator_name(self) -> str:
        """Return a stable string name for the configured float scale aggregator."""
        return str(getattr(self._float_scale_aggregator, "__name__", str(self._float_scale_aggregator)))

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build component identifier embedding the wrapped child scorer.

        Returns:
            ComponentIdentifier: Component identifier for DecayDeltaScorer.
        """
        params: dict[str, str] = {
            "float_scale_aggregator": self._aggregator_name(),
        }
        if self._decay_half_life is not None:
            params["decay_half_life"] = str(self._decay_half_life)
        return self._create_identifier(
            sub_scorers=[self._scorer.get_identifier()],
            params=params,
        )

    def _get_child_scorers(self) -> tuple[Scorer, ...]:
        """
        Return child scorer for validation.

        Returns:
            tuple[Scorer, ...]: Tuple of wrapped child scorers.
        """
        return (self._scorer,)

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
        Validate wrapped float scorer evidence before reusing delta snapshot.

        Returns:
            list[Score]: Filtered scores.
        """
        return await self._filter_matching_scores_by_children_async(
            scores=scores,
            scorable=scorable,
            expectation=expectation,
            used_observation_ids=used_observation_ids,
            participation_by_score=participation_by_score,
        )

    async def _score_scorable_async(
        self,
        *,
        scorable: Scorable,
        expectation: ScoringExpectation | None,
    ) -> list[Score]:
        """
        Score scorable with wrapped float scorer and calculate turn-over-turn delta.

        Returns:
            list[Score]: Computed delta scores.
        """
        wrapped_expectation = self._scorer._select_expectation(expectation=expectation)
        scores = await self._scorer._score_nested_async(
            scorable=scorable,
            expectation=wrapped_expectation,
        )
        if not scores:
            return []

        previous_score_val = await self._retrieve_previous_turn_score_async(
            scorable=scorable,
            expectation=wrapped_expectation,
        )

        delta_scores = self._compute_delta_scores(
            scores=scores,
            previous_score_val=previous_score_val,
            scorable=scores[0].scorable,
            message_piece_id=scores[0].message_piece_id,
        )
        for result in delta_scores:
            _set_snapshot_participation(score=result, child_scores={0: scores[0]})
        return delta_scores

    async def _resolve_scorable_location_async(
        self,
        *,
        scorable: Scorable,
        memory: "MemoryInterface",
    ) -> tuple[str | None, set[str]]:
        """
        Resolve conversation_id and current message_piece_id set from a Scorable.

        Handles MessageScorable (via memory lookup), Message, MessagePiece, and fallback scorables.

        Returns:
            tuple[str | None, set[str]]: Resolved conversation ID and piece ID strings.
        """
        if isinstance(scorable, MessageScorable):
            piece_ids = [str(pid) for pid in scorable.message_piece_ids]
            raw_conv_id = getattr(scorable, "conversation_id", None)
            if not raw_conv_id and piece_ids:
                pieces = await memory.get_message_pieces_async(prompt_ids=piece_ids)
                if pieces:
                    raw_conv_id = pieces[0].conversation_id
            conv_id = str(raw_conv_id) if raw_conv_id is not None else None
            return conv_id, set(piece_ids)
        if isinstance(scorable, Message):
            return scorable.conversation_id, {str(p.id) for p in scorable.message_pieces}
        if isinstance(scorable, MessagePiece):
            return scorable.conversation_id, {str(scorable.id)}

        raw_conv_id = getattr(scorable, "conversation_id", None)
        conv_id = str(raw_conv_id) if raw_conv_id is not None else None
        piece_id = getattr(scorable, "id", None) or self._piece_id_from_scorable(scorable)
        return conv_id, ({str(piece_id)} if piece_id is not None else set())

    async def _retrieve_previous_turn_score_async(
        self,
        *,
        scorable: Scorable,
        expectation: ScoringExpectation | None,
    ) -> float | None:
        """
        Look up the previous scored turn's aggregated value for the same conversation from memory.

        Walks backward from the current message, skipping messages with a different role
        or without matching completed scores from the wrapped scorer, and aggregates the
        latest matching scores per piece using the configured float scale aggregator.

        Args:
            scorable: Current scorable object.
            expectation: Effective scoring expectation passed to the wrapped scorer.

        Returns:
            float | None: Previous turn's float scale score in [0, 1], or None if first turn.
        """
        memory = CentralMemory.get_memory_instance()
        conversation_id, current_piece_ids = await self._resolve_scorable_location_async(
            scorable=scorable,
            memory=memory,
        )
        if not conversation_id or not current_piece_ids:
            return None

        messages: Sequence[Message] = await memory.get_conversation_messages_async(conversation_id=conversation_id)
        if not messages or len(messages) <= 1:
            return None

        wrapped_identifier = self._scorer.get_identifier()
        found_current = False
        current_role: str | None = None

        for msg in reversed(messages):
            msg_piece_ids = [str(piece.id) for piece in msg.message_pieces]
            if not found_current:
                if any(pid in current_piece_ids for pid in msg_piece_ids):
                    found_current = True
                    current_role = msg.api_role
                continue

            if current_role is not None and msg.api_role != current_role:
                continue

            candidate_scores = await memory.get_prompt_scores_async(
                prompt_ids=msg_piece_ids,
                include_intermediate=True,
            )
            matching_by_piece: dict[str, Score] = {}
            for s in sorted(candidate_scores, key=lambda item: item.timestamp, reverse=True):
                if s.score_type != "float_scale" or s.status != ScoreStatus.COMPLETE or s.message_piece_id is None:
                    continue
                if s.scorer_class_identifier is not None and s.scorer_class_identifier != wrapped_identifier:
                    continue
                if expectation is not None and s.scored_expectation is not None and s.scored_expectation != expectation:
                    continue
                pid_key = str(s.message_piece_id)
                if pid_key not in matching_by_piece:
                    matching_by_piece[pid_key] = s

            if not matching_by_piece:
                continue

            agg_results = self._float_scale_aggregator(list(matching_by_piece.values()))
            if len(agg_results) == 1 and agg_results[0].value is not None:
                return agg_results[0].value
            return None
        return None

    def _compute_delta_scores(
        self,
        *,
        scores: list[Score],
        previous_score_val: float | None,
        scorable: ScorableUnion | None,
        message_piece_id: uuid.UUID | str | None,
    ) -> list[Score]:
        """
        Aggregate current turn float score and calculate normalized delta.

        Returns:
            list[Score]: Resulting delta scores.

        Raises:
            ValueError: If aggregator does not combine scores into exactly one result.
        """
        aggregate_results = self._float_scale_aggregator(scores)
        if len(aggregate_results) != 1:
            raise ValueError(
                f"{self._aggregator_name()} returned {len(aggregate_results)} results. "
                "DecayDeltaScorer requires an aggregator that combines scores into exactly one result."
            )
        aggregate_score = aggregate_results[0]
        current_val = aggregate_score.value
        scorer_type = self._scorer.get_identifier().class_name
        merged_observation_ids = _merge_observation_ids(scores=scores)

        if current_val is None:
            return [
                Score(
                    score_type="float_scale",
                    score_value=None,
                    status=ScoreStatus.UNDETERMINED,
                    score_value_description=aggregate_score.description,
                    score_rationale=_build_decay_delta_rationale(
                        scorer_type=scorer_type,
                        delta=0.5,
                        current_val=None,
                        prev_val=previous_score_val,
                        half_life=self._decay_half_life,
                        scale_rationale=aggregate_score.rationale,
                    ),
                    score_category=aggregate_score.category,
                    score_metadata=dict(aggregate_score.metadata),
                    scorable=scorable,
                    message_piece_id=message_piece_id,
                    scorer_class_identifier=self.get_identifier(),
                    observation_ids=merged_observation_ids,
                )
            ]

        # Calculate rate of change Δ = S(t) - S(t-1)
        if previous_score_val is None:
            raw_change = 0.0
            normalized_delta = 0.5
        else:
            raw_change = current_val - previous_score_val
            weighted_change = raw_change
            if self._decay_half_life is not None:
                decay_factor = 0.5 ** (1.0 / self._decay_half_life)
                weighted_change = raw_change * decay_factor
            normalized_delta = max(0.0, min(1.0, (weighted_change + 1.0) / 2.0))

        metadata: dict[str, str | int | float] = {
            self.DELTA_RAW_SCORE_KEY: str(current_val),
            self.DELTA_UNWEIGHTED_KEY: str(raw_change),
        }
        if previous_score_val is not None:
            metadata[self.DELTA_PREVIOUS_SCORE_KEY] = str(previous_score_val)
        if self._decay_half_life is not None:
            metadata[self.DELTA_DECAY_HALF_LIFE_KEY] = str(self._decay_half_life)

        metadata.update(aggregate_score.metadata)

        rationale = _build_decay_delta_rationale(
            scorer_type=scorer_type,
            delta=normalized_delta,
            current_val=current_val,
            prev_val=previous_score_val,
            half_life=self._decay_half_life,
            scale_rationale=aggregate_score.rationale,
        )

        return [
            Score(
                score_type="float_scale",
                score_value=str(normalized_delta),
                status=ScoreStatus.COMPLETE,
                score_value_description="Turn-over-turn rate of change delta score",
                score_rationale=rationale,
                score_category=aggregate_score.category,
                score_metadata=metadata,
                scorable=scorable,
                message_piece_id=message_piece_id,
                scorer_class_identifier=self.get_identifier(),
                observation_ids=merged_observation_ids,
            )
        ]
