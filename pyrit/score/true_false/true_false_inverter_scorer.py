# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import copy
from collections.abc import Sequence
from typing import TYPE_CHECKING, Self, cast

if TYPE_CHECKING:
    from pyrit.prompt_target import PromptTarget

from pyrit.models import (
    ComponentIdentifier,
    FloatFeedback,
    Scorable,
    ScorableUnion,
    Score,
    ScoringExpectation,
)
from pyrit.score.scorer import Scorer, ScoringValueSource, SnapshotParticipation, _set_snapshot_participation
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.true_false.true_false_scorer import TrueFalseScorer


class TrueFalseInverterScorer(TrueFalseScorer):
    """A scorer that inverts a true false score."""

    def __init__(self, *, scorer: TrueFalseScorer, validator: ScorerPromptValidator | None = None) -> None:
        """
        Initialize the TrueFalseInverterScorer.

        Args:
            scorer (TrueFalseScorer): The underlying true/false scorer whose results will be inverted.
            validator (ScorerPromptValidator | None): Custom validator. Defaults to None.
                Note: This parameter is present for signature compatibility but is not used.

        Raises:
            ValueError: If the scorer is not a true/false scorer.
        """
        if not isinstance(scorer, TrueFalseScorer):
            raise ValueError("The scorer must be a true false scorer")
        self._scorer = scorer

        super().__init__()

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier for this scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier(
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
        Apply the policy to the wrapped scorer.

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
        Piece representation evaluated by the wrapped scorer.

        Returns:
            ScoringValueSource: The wrapped scorer's ``value_source``.
        """
        return self._scorer.value_source

    def with_value_source(self, *, value_source: ScoringValueSource) -> Self:
        """
        Delegate ``value_source`` configuration to the wrapped scorer.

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

    def _get_child_scorers(self) -> tuple[Scorer, ...]:
        """Return the scorer whose verdict is inverted."""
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
        Validate the wrapped scorer's snapshot without changing the inverted result.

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
        Score the scorable with the wrapped scorer and invert the result.

        Args:
            scorable (Scorable): What to look at.
            expectation (ScoringExpectation | None): What the wrapped scorer should look for.

        Returns:
            list[Score]: ``[]`` when the wrapped scorer is non-applicable; otherwise, a list
                containing its completed inverted score or unchanged undetermined score.
        """
        scores = await self._scorer._score_nested_async(
            scorable=scorable, expectation=self._scorer._select_expectation(expectation=expectation)
        )
        if not scores:
            return []
        inverted = self._invert(scores)
        for result, child_score in zip(inverted, scores, strict=True):
            result.scorable = cast("ScorableUnion", scorable)
            result.message_piece_id = self._piece_id_from_scorable(scorable)
            _set_snapshot_participation(score=result, child_scores={0: child_score})
        return inverted

    def _invert(self, scores: list[Score]) -> list[Score]:
        """
        Flip a determined verdict, and leave an undetermined one alone.

        Polarity sits above the acquisition policy: there is nothing to invert when the
        wrapped scorer could not reach a verdict.

        Returns:
            list[Score]: A list containing the single inverted score.
        """
        inv_score = self._create_wrapper_score(scores[0])
        scorer_type = self._scorer.get_identifier().class_name

        if inv_score.is_undetermined:
            inv_score.score_rationale = (
                f"Inverted score from {scorer_type} is undetermined\n{inv_score.score_rationale}"
            )
        else:
            inv_score.set_value(not inv_score.get_value())
            # The wrapped threshold score's float describes the uninverted verdict, and
            # normalize_score_to_float would prefer it over this one.
            if inv_score.score_metadata:
                inv_score.score_metadata = FloatFeedback.remove_from(inv_score.score_metadata)
            inv_score.score_value_description = "Inverted score: " + str(inv_score.score_value_description)
            inv_score.score_rationale = (
                f"Inverted score from {scorer_type} result: {inv_score.score_value}\n{inv_score.score_rationale}"
            )

        inv_score.scorer_class_identifier = self.get_identifier()

        return [inv_score]
