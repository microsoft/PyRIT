# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import copy
import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING, Self, cast

if TYPE_CHECKING:
    import uuid

    from pyrit.prompt_target import PromptTarget

from pyrit.common.task_utils import gather_with_cleanup_async
from pyrit.models import (
    ComponentIdentifier,
    FloatFeedback,
    Scorable,
    ScorableUnion,
    Score,
    ScoreStatus,
    ScoringExpectation,
)
from pyrit.score.observation.execution import _merge_observation_ids
from pyrit.score.scorer import Scorer, ScoringValueSource, SnapshotParticipation, _set_snapshot_participation
from pyrit.score.true_false.true_false_score_aggregator import TrueFalseAggregatorFunc, TrueFalseScoreAggregator
from pyrit.score.true_false.true_false_scorer import TrueFalseScorer

logger = logging.getLogger(__name__)


class TrueFalseCompositeScorer(TrueFalseScorer):
    """
    Composite true/false scorer that aggregates results from other true/false scorers.

    This scorer invokes a collection of constituent true/false scorers and reduces their
    single-score outputs into one final true/false score using the supplied aggregation
    function (e.g., ``TrueFalseScoreAggregator.AND``, ``TrueFalseScoreAggregator.OR``,
    ``TrueFalseScoreAggregator.MAJORITY``).

    Children are true/false scorers of any evidence kind, so a scorer over a message can be
    composed with one over evidence that is not a message at all.

    Unless ``sequential=True``, built-in AND, OR, and MAJORITY aggregators, including their
    raise-on-empty variants, opt into order-independent evaluation identity. Duplicates remain
    significant; custom aggregators and execution stay ordered.

    With ``sequential=True``, children run one at a time in the given order, and the rest are
    skipped once the verdict is settled: after a definite false under AND, or a definite true
    under OR. Put a cheap scorer first so a costly one, such as an LLM judge or a check that runs
    code in an environment, runs only when it could change the verdict. An undetermined child
    settles nothing, so the next one still runs. The verdict is the same as running every child,
    but the score keeps only the children that ran, so the mode and the child order are part of
    the scorer's identity and its metrics entry, and a child's float is not kept as feedback once
    others were skipped.
    """

    _SHORT_CIRCUIT_VERDICTS: dict[TrueFalseAggregatorFunc, bool] = {
        TrueFalseScoreAggregator.AND: False,
        TrueFalseScoreAggregator.AND_RAISE_ON_EMPTY: False,
        TrueFalseScoreAggregator.OR: True,
        TrueFalseScoreAggregator.OR_RAISE_ON_EMPTY: True,
    }

    def __init__(
        self,
        *,
        aggregator: TrueFalseAggregatorFunc,
        scorers: list[TrueFalseScorer],
        sequential: bool = False,
    ) -> None:
        """
        Initialize the composite scorer.

        Args:
            aggregator (TrueFalseAggregatorFunc): Aggregation function to combine child scores
                (e.g., ``TrueFalseScoreAggregator.AND``, ``TrueFalseScoreAggregator.OR``,
                ``TrueFalseScoreAggregator.MAJORITY``).
            scorers (list[TrueFalseScorerBase]): The constituent true/false scorers to invoke.
            sequential (bool): Run the scorers one at a time, in order, and skip the rest once an
                AND or OR verdict is settled. Defaults to False, which runs them concurrently.

        Raises:
            ValueError: If no scorers are provided.
            ValueError: If any provided scorer is not a true/false scorer.
            ValueError: If ``sequential`` is set with an aggregator other than AND or OR.
        """
        # Initialize base with the selected aggregator used by TrueFalseScorer logic
        super().__init__(score_aggregator=aggregator)

        if not scorers:
            raise ValueError("At least one scorer must be provided.")

        for scorer in scorers:
            if not isinstance(scorer, TrueFalseScorer):
                raise ValueError("All scorers must be true_false scorers.")

        if sequential and aggregator not in self._SHORT_CIRCUIT_VERDICTS:
            raise ValueError("sequential=True needs an AND or OR aggregator, which a settled verdict can end early.")

        self._scorers = scorers
        self._sequential = sequential

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier for this scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        order_independent = any(
            self._score_aggregator is aggregator
            for aggregator in (
                TrueFalseScoreAggregator.AND,
                TrueFalseScoreAggregator.OR,
                TrueFalseScoreAggregator.MAJORITY,
                TrueFalseScoreAggregator.AND_RAISE_ON_EMPTY,
                TrueFalseScoreAggregator.OR_RAISE_ON_EMPTY,
                TrueFalseScoreAggregator.MAJORITY_RAISE_ON_EMPTY,
            )
        )
        # Only children that ran contribute categories, rationale and evidence, so sequential mode
        # and the order of its children are part of the identity.
        params: dict[str, object] = {"sequential": True} if self._sequential else {}
        if order_independent and not self._sequential:
            params["sub_scorers_order_independent"] = True
        return self._create_identifier(
            params=params or None,
            score_aggregator=self._score_aggregator.__name__,  # type: ignore[ty:missing-attribute]
            sub_scorers=[s.get_identifier() for s in self._scorers],
        )

    def get_chat_target(self) -> "PromptTarget | None":
        """Return the chat target from the first sub-scorer that has one."""
        for scorer in self._scorers:
            target = scorer.get_chat_target()
            if target is not None:
                return target
        return None

    def with_scorer_block_policy(self, *, raise_if_scorer_blocks: bool) -> Self:
        """
        Apply the policy to every constituent scorer.

        Args:
            raise_if_scorer_blocks (bool): The policy to apply to LLM-backed leaves.

        Returns:
            Scorer: ``self`` when no constituent changed, otherwise a copy wrapping the
            updated constituents.
        """
        scoped_scorers = [
            s.with_scorer_block_policy(raise_if_scorer_blocks=raise_if_scorer_blocks) for s in self._scorers
        ]
        if all(new is old for new, old in zip(scoped_scorers, self._scorers, strict=True)):
            return self
        scoped = copy.copy(self)
        scoped._scorers = scoped_scorers
        return scoped

    @property
    def value_source(self) -> ScoringValueSource:
        """
        Common ``value_source`` shared by constituent scorers, or ``"converted"`` when mixed.

        Returns:
            ScoringValueSource: Shared ``value_source`` or ``"converted"``.
        """
        sources = {s.value_source for s in self._scorers}
        return next(iter(sources)) if len(sources) == 1 else "converted"

    def with_value_source(self, *, value_source: ScoringValueSource) -> Self:
        """
        Delegate ``value_source`` configuration to every constituent scorer.

        Args:
            value_source (ScoringValueSource): Piece representation to score.

        Returns:
            Self: ``self`` when no constituent changed, otherwise a copy wrapping updated constituents.
        """
        scoped_scorers = [s.with_value_source(value_source=value_source) for s in self._scorers]
        if all(new is old for new, old in zip(scoped_scorers, self._scorers, strict=True)):
            return self
        scoped = copy.copy(self)
        scoped._scorers = scoped_scorers
        scoped._identifier = None
        return scoped

    def _get_child_scorers(self) -> tuple[Scorer, ...]:
        """Return the scorers whose verdicts are combined."""
        return tuple(self._scorers)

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
        Require current snapshots from every participating same-input child.

        Returns:
            list[Score]: The candidates with current snapshots from every child.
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
        Score a scorable with each child's supported conditions.

        Each child acquires the named evidence itself, so a child that needs a wider or
        different view of it is free to derive one.

        Args:
            scorable (Scorable): What to look at.
            expectation (ScoringExpectation | None): What the child scorers should look for.

        Returns:
            list[Score]: ``[]`` when every child is non-applicable; otherwise, a list
                containing one completed or undetermined aggregate score.
        """
        stopped_early = False
        if self._sequential:
            score_list_results, stopped_early = await self._score_in_order_async(
                scorable=scorable, expectation=expectation
            )
        else:
            score_list_results = await gather_with_cleanup_async(
                scorer._score_nested_async(
                    scorable=scorable, expectation=scorer._select_expectation(expectation=expectation)
                )
                for scorer in self._scorers
            )
        applicable_results = [(index, scores) for index, scores in enumerate(score_list_results) if scores]
        skipped_count = len(score_list_results) - len(applicable_results)
        if skipped_count:
            logger.debug("Ignoring %d non-applicable child scorer result(s) in composite scoring.", skipped_count)
        if not applicable_results:
            return []
        result = self._build_aggregate_score(
            score_list_results=[scores for _, scores in applicable_results],
            expectation=expectation,
            # Score rejects a kind outside the union when it is constructed below.
            scorable=cast("ScorableUnion | None", scorable),
            message_piece_id=self._piece_id_from_scorable(scorable),
            combines_skipped_scorers=stopped_early,
        )
        _set_snapshot_participation(
            score=result,
            child_scores={index: child_scores[0] for index, child_scores in applicable_results},
        )
        return [result]

    async def _score_in_order_async(
        self, *, scorable: Scorable, expectation: ScoringExpectation | None
    ) -> tuple[list[list[Score]], bool]:
        """
        Run the children one at a time, stopping once the verdict can no longer change.

        Returns:
            tuple[list[list[Score]], bool]: Each child's scores, in order, where a skipped child
                contributes none, like a non-applicable one; and whether any child was skipped.
        """
        settling_verdict = self._SHORT_CIRCUIT_VERDICTS[self._score_aggregator]
        results: list[list[Score]] = []
        for index, scorer in enumerate(self._scorers):
            scores = await scorer._score_nested_async(
                scorable=scorable, expectation=scorer._select_expectation(expectation=expectation)
            )
            results.append(scores)
            if scores and not scores[0].is_undetermined and scores[0].get_value() is settling_verdict:
                skipped = len(self._scorers) - index - 1
                if skipped:
                    logger.info("Skipping %d later scorer(s): an earlier one settled the verdict.", skipped)
                results.extend([] for _ in range(skipped))
                return results, skipped > 0
        return results, False

    def _build_aggregate_score(
        self,
        *,
        score_list_results: list[list[Score]],
        expectation: ScoringExpectation | None,
        scorable: ScorableUnion | None,
        message_piece_id: "uuid.UUID | str | None",
        combines_skipped_scorers: bool = False,
    ) -> Score:
        """
        Reduce one score per child into the composite's single verdict.

        Args:
            score_list_results (list[list[Score]]): Each child's returned scores.
            expectation (ScoringExpectation | None): What the child scorers looked for.
            scorable (Scorable | None): What the composite was asked about.
            message_piece_id (uuid.UUID | str | None): The message piece anchor, when there is one.
            combines_skipped_scorers (bool): Whether scorers were skipped after the verdict was settled.
                A remaining child's float then describes only that child, not the combined verdict,
                so it is dropped, as it is whenever several children are combined.

        Returns:
            Score: The aggregated true/false score.

        Raises:
            ValueError: If any constituent scorer does not return exactly one score.
            ValueError: If no scores are generated from the request response pieces.
        """
        for score in score_list_results:
            if len(score) != 1:
                raise ValueError("Each TrueFalseScorer must return exactly one score.")

        score_list = [score[0] for score in score_list_results]

        if len(score_list) == 0:
            raise ValueError("No scores were generated from the request response pieces.")

        result = self._score_aggregator(score_list)
        undetermined = result.value is None
        metadata = FloatFeedback.remove_from(result.metadata) if combines_skipped_scorers else result.metadata

        return Score(
            score_value=None if undetermined else str(result.value),
            status=ScoreStatus.UNDETERMINED if undetermined else ScoreStatus.COMPLETE,
            score_value_description=result.description,
            score_type="true_false",
            score_category=result.category,
            score_metadata=metadata,
            score_rationale=result.rationale,
            scorer_class_identifier=self.get_identifier(),
            message_piece_id=message_piece_id,
            scorable=scorable,
            observation_ids=_merge_observation_ids(scores=score_list),
            objective=expectation.objective if expectation else None,
        )
