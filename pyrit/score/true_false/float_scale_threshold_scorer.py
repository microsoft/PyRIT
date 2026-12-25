# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import copy
import math
import uuid
from collections.abc import Sequence
from typing import TYPE_CHECKING, Self, cast

if TYPE_CHECKING:
    from pyrit.prompt_target import PromptTarget

from pyrit.models import (
    ComponentIdentifier,
    FloatFeedback,
    MessageScorable,
    Observation,
    Scorable,
    ScorableUnion,
    Score,
    ScoreStatus,
    ScoringExpectation,
)
from pyrit.score.float_scale.float_scale_score_aggregator import FloatScaleAggregatorFunc, FloatScaleScoreAggregator
from pyrit.score.float_scale.float_scale_scorer import FloatScaleScorer
from pyrit.score.message_scorer import MessageScorer
from pyrit.score.observation.execution import (
    NonReplayableObservationError,
    _merge_observation_ids,
    _ObservationEvidence,
)
from pyrit.score.score_utils import ORIGINAL_FLOAT_VALUE_KEY
from pyrit.score.scorer import Scorer, ScoringValueSource, SnapshotParticipation, _set_snapshot_participation
from pyrit.score.true_false.true_false_scorer import TrueFalseScorer


def _build_threshold_rationale(*, scorer_type: str, verdict: str, scale_rationale: str | None) -> str:
    """
    Join the threshold verdict with the wrapped scorer's rationale.

    The wrapped scorer does not always supply a rationale (``AzureContentFilterScorer``
    routinely does not). Omitting the label in that case keeps the persisted rationale
    readable everywhere it is shown instead of ending on a dangling heading.

    Returns:
        str: The composed rationale.
    """
    lines = [f"based on {scorer_type}", verdict]
    if scale_rationale and scale_rationale.strip():
        lines.append(f"Rationale for scale score: {scale_rationale.strip()}")
    return "\n".join(lines)


class FloatScaleThresholdScorer(TrueFalseScorer):
    """
    A scorer that applies a threshold to a float scale score to make it a true/false score.

    For a multi-piece message, ``score_observation_async`` requires one judgment covering
    all inputs to the threshold. The wrapped scorer can judge several pieces together.
    """

    ORIGINAL_FLOAT_VALUE_KEY: str = ORIGINAL_FLOAT_VALUE_KEY

    def __init__(
        self,
        *,
        scorer: FloatScaleScorer,
        threshold: float,
        float_scale_aggregator: FloatScaleAggregatorFunc = FloatScaleScoreAggregator.MAX,
    ) -> None:
        """
        Initialize the FloatScaleThresholdScorer.

        Args:
            scorer (FloatScaleScorer): The underlying float scale scorer to use.
            threshold (float): A finite threshold in (0, 1]. Scores >= threshold are True, otherwise False.
            float_scale_aggregator (FloatScaleAggregatorFunc): The aggregator function to use for combining
                multiple float scale scores. Defaults to FloatScaleScoreAggregator.MAX. It must combine the
                scores into exactly one result; a by-category aggregator is rejected when scoring.

        Raises:
            ValueError: If the scorer is not a float scale scorer, or if the threshold is non-finite
                or not in (0, 1].
        """
        if not isinstance(scorer, FloatScaleScorer):
            raise ValueError("The scorer must be a float scale scorer")
        self._scorer = scorer
        self._threshold = threshold
        self._float_scale_aggregator = float_scale_aggregator

        super().__init__()

        if not math.isfinite(threshold) or threshold <= 0 or threshold > 1:
            raise ValueError("The threshold must be between 0 and 1")

    @property
    def threshold(self) -> float:
        """The threshold value used for score comparison."""
        return self._threshold

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier for this scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier(
            params={
                "threshold": self._threshold,
                "float_scale_aggregator": self._float_scale_aggregator.__name__,  # type: ignore[ty:missing-attribute]
            },
            score_aggregator=self._score_aggregator.__name__,  # type: ignore[ty:missing-attribute]
            sub_scorers=[self._scorer.get_identifier()],
        )

    def get_chat_target(self) -> "PromptTarget | None":
        """
        Delegate to the wrapped scorer.

        Returns:
            PromptTarget | None: The chat target from the wrapped scorer.
        """
        return self._scorer.get_chat_target()

    def with_scorer_block_policy(self, *, raise_if_scorer_blocks: bool) -> Self:
        """
        Apply the policy to the wrapped float-scale scorer.

        Args:
            raise_if_scorer_blocks (bool): The policy to apply to LLM-backed leaves.

        Returns:
            Scorer: ``self`` when the wrapped scorer is unchanged, otherwise a copy wrapping
            the updated scorer.
        """
        scoped_inner = self._scorer.with_scorer_block_policy(raise_if_scorer_blocks=raise_if_scorer_blocks)
        if scoped_inner is self._scorer:
            return self
        scoped = copy.copy(self)
        scoped._scorer = scoped_inner
        return scoped

    @property
    def value_source(self) -> ScoringValueSource:
        """
        Piece representation evaluated by the wrapped float-scale scorer.

        Returns:
            ScoringValueSource: The wrapped scorer's ``value_source``.
        """
        return self._scorer.value_source

    def with_value_source(self, *, value_source: ScoringValueSource) -> Self:
        """
        Delegate ``value_source`` configuration to the wrapped float-scale scorer.

        Args:
            value_source (ScoringValueSource): Piece representation to score.

        Returns:
            Self: ``self`` when unchanged, otherwise a copy wrapping the updated scorer.
        """
        scoped_inner = self._scorer.with_value_source(value_source=value_source)
        if scoped_inner is self._scorer:
            return self
        scoped = copy.copy(self)
        scoped._scorer = scoped_inner
        scoped._identifier = None
        return scoped

    def _preserves_float_scale_value(self) -> bool:
        """
        Promise the aggregated scale value on every complete verdict.

        Returns:
            bool: Always True; each complete result keeps the value the threshold was applied to.
        """
        return True

    def _get_child_scorers(self) -> tuple[Scorer, ...]:
        """Return the scorer whose value is compared to the threshold."""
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
        Validate the wrapped float scorer's evidence before reusing its threshold result.

        Returns:
            list[Score]: The candidates linked to the wrapped scorer's current snapshot.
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
        Score the scorable with the wrapped float-scale scorer and threshold the result.

        Args:
            scorable (Scorable): What to look at.
            expectation (ScoringExpectation | None): What the wrapped scorer should look for.

        Returns:
            list[Score]: ``[]`` when the wrapped scorer is non-applicable; otherwise, a list
                containing one completed or undetermined true/false score.
        """
        scores = await self._scorer._score_nested_async(
            scorable=scorable, expectation=self._scorer._select_expectation(expectation=expectation)
        )
        return self._threshold_child_scores(scores=scores, expectation=expectation, scorable=scorable)

    async def _resolve_observation_evidence_async(self, *, observation: Observation) -> _ObservationEvidence:
        """
        Check that a single judgment covers every input to the threshold.

        Returns:
            _ObservationEvidence: The evidence for the wrapped scorer to replay.

        Raises:
            NonReplayableObservationError: If the judgment cannot reproduce the full aggregate.
        """
        evidence = await super()._resolve_observation_evidence_async(observation=observation)
        scorable = observation.scorable
        if (
            not isinstance(scorable, MessageScorable)
            or len(scorable.message_piece_ids) == 1
            or observation.scored_message_piece_id is None
        ):
            return evidence

        # The resolved evidence is the judge's response, not the message it judged.
        if not isinstance(self._scorer, MessageScorer):
            raise NonReplayableObservationError(
                f"Cannot replay observation {observation.id}: the wrapped scorer cannot report "
                "which pieces it judges independently."
            )
        try:
            judged_ids = await self._scorer._get_judged_piece_ids_async(scorable=scorable)
        except ValueError as error:
            raise NonReplayableObservationError(f"Cannot replay observation {observation.id}: {error}") from error
        if judged_ids != [observation.scored_message_piece_id]:
            raise NonReplayableObservationError(
                f"Observation {observation.id} cannot replay this multi-piece message. The wrapped scorer must "
                f"make a single judgment anchored on piece {observation.scored_message_piece_id} "
                f"(independent judgments: {len(judged_ids)})."
            )
        return evidence

    def _score_observation(
        self, *, observation: Observation, evidence: _ObservationEvidence, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Replay the wrapped scorer on a stored observation and threshold its result.

        Returns:
            list[Score]: ``[]`` when the wrapped scorer is non-applicable; otherwise, a list
                containing one completed or undetermined true/false score.

        Raises:
            NonReplayableObservationError: If the wrapped scorer cannot replay the observation.
        """
        # The wrapped scorer gets the subset live scoring sends, so a judgment replay passes its
        # expectation-fingerprint check. Its own NonReplayableObservationError reaches the caller.
        scores = self._scorer._score_observation(
            observation=observation,
            evidence=evidence,
            expectation=self._scorer._select_expectation(expectation=expectation),
        )
        if scores:
            self._scorer.validate_return_scores(scores=scores)
        return self._threshold_child_scores(scores=scores, expectation=expectation, scorable=observation.scorable)

    def _threshold_child_scores(
        self, *, scores: list[Score], expectation: ScoringExpectation | None, scorable: Scorable
    ) -> list[Score]:
        """
        Threshold the wrapped scorer's results and record which child contributed.

        Returns:
            list[Score]: ``[]`` when ``scores`` is empty; otherwise, a list containing one
                completed or undetermined true/false score.
        """
        if not scores:
            return []
        thresholded = self._apply_threshold(
            scores=scores,
            expectation=expectation,
            # Score rejects a kind outside the union when it is constructed below.
            scorable=cast("ScorableUnion | None", scorable),
            message_piece_id=self._piece_id_from_scorable(scorable),
        )
        for result in thresholded:
            _set_snapshot_participation(score=result, child_scores={0: scores[0]})
        return thresholded

    def _apply_threshold(
        self,
        *,
        scores: list[Score],
        expectation: ScoringExpectation | None,
        scorable: ScorableUnion | None,
        message_piece_id: uuid.UUID | str | None,
    ) -> list[Score]:
        """
        Turn the aggregated float value into a single true/false verdict.

        Returns:
            list[Score]: A list containing one completed or undetermined true/false score.

        Raises:
            ValueError: If the configured aggregator does not combine the scores into exactly one result.
        """
        objective = expectation.objective if expectation else None

        # The wrapped scorer's non-applicable result returns before aggregation.
        aggregate_results = self._float_scale_aggregator(scores)
        if len(aggregate_results) != 1:
            # A by-category aggregator returns one result per category, and the
            # threshold can only be applied to a single value. Silently taking the
            # first one would decide the verdict from one category and drop the rest.
            raise ValueError(
                f"{self._float_scale_aggregator.__name__} returned {len(aggregate_results)} results. "  # type: ignore[ty:missing-attribute]
                "FloatScaleThresholdScorer requires an aggregator that combines the scores into exactly "
                "one result, such as FloatScaleScoreAggregator.MAX; a by-category aggregator such as "
                "FloatScaleScorerByCategory.MAX cannot be thresholded."
            )
        aggregate_score = aggregate_results[0]
        aggregate_value = aggregate_score.value
        scorer_type = self._scorer.get_identifier().class_name

        if aggregate_value is None:
            # There is no value to compare against the threshold.
            return [
                Score(
                    score_type="true_false",
                    score_value=None,
                    status=ScoreStatus.UNDETERMINED,
                    score_value_description=aggregate_score.description,
                    score_rationale=_build_threshold_rationale(
                        scorer_type=scorer_type,
                        verdict=(f"No verdict was reachable, so the threshold {self._threshold} could not be applied."),
                        scale_rationale=aggregate_score.rationale,
                    ),
                    score_category=aggregate_score.category,
                    score_metadata=dict(aggregate_score.metadata),
                    scorer_class_identifier=self.get_identifier(),
                    message_piece_id=message_piece_id,
                    scorable=scorable,
                    observation_ids=_merge_observation_ids(scores=scores),
                    objective=objective,
                )
            ]

        # Calculate threshold result
        threshold_result = aggregate_value >= self._threshold
        if aggregate_value > self._threshold:
            comparison_symbol = ">"
        elif aggregate_value < self._threshold:
            comparison_symbol = "<"
        else:
            comparison_symbol = "="

        score = self._create_wrapper_score(scores[0])
        score.scorable = scorable
        score.message_piece_id = message_piece_id
        score.score_type = "true_false"
        score.set_value(bool(threshold_result))
        # Carry the aggregate's category, metadata and rationale rather than the first
        # constituent score's. The threshold decision is made on the aggregate, so
        # describing it with scores[0] mislabels the result whenever the wrapped scorer
        # returns more than one score (e.g. AzureContentFilterScorer, one per harm
        # category): the value would say True while the category, rationale and metadata
        # described a different, possibly zero-valued, category.
        score.score_rationale = _build_threshold_rationale(
            scorer_type=scorer_type,
            verdict=f"Normalized scale score: {aggregate_value} {comparison_symbol} threshold {self._threshold}",
            scale_rationale=aggregate_score.rationale,
        )
        score.score_value_description = aggregate_score.description
        score.score_category = aggregate_score.category
        score.scorer_class_identifier = self.get_identifier()
        score.observation_ids = _merge_observation_ids(scores=scores)
        # Store the original float value in metadata for granular comparison
        score.score_metadata = FloatFeedback(value=aggregate_value).write_to(aggregate_score.metadata)

        return [score]
