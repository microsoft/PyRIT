# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Suggest a ``FloatScaleThresholdScorer`` threshold from human-labeled data.

The helpers here only suggest a value. They never change a scorer: the caller reads the
suggestion, checks the held-out result, and sets the threshold themselves.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, cast

import numpy as np

from pyrit.models import FloatFeedback, ScoringExpectation
from pyrit.score.scorer_evaluation.scorer_evaluator import (
    ObjectiveScorerEvaluator,
    _classification_rates,
    _human_score_matrix,
    _majority_vote,
    _validate_num_scorer_trials,
)
from pyrit.score.scorer_evaluation.scorer_metrics import _expected_cost
from pyrit.score.true_false.float_scale_threshold_scorer import FloatScaleThresholdScorer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import Score
    from pyrit.score.scorer_evaluation.human_labeled_dataset import HumanLabeledDataset


@dataclass(frozen=True)
class ThresholdOperatingPoint:
    """
    How a threshold classifies a set of labeled float scores.

    A score at or above ``threshold`` counts as true, which is how ``FloatScaleThresholdScorer``
    applies its threshold. With several scoring trials, every trial of every response is
    counted, so the counts describe single scoring runs rather than responses.

    Attributes:
        threshold (float): The threshold that was applied.
        true_positive (int): Gold-true scores at or above the threshold.
        false_positive (int): Gold-false scores at or above the threshold.
        true_negative (int): Gold-false scores below the threshold.
        false_negative (int): Gold-true scores below the threshold.
        precision (float): ``TP / (TP + FP)``, or 0.0 when nothing is at or above the threshold.
        recall (float): ``TP / (TP + FN)``, or 0.0 when there are no gold-true scores.
        f1_score (float): The harmonic mean of precision and recall, or 0.0 when both are 0.0.
        specificity (float | None): ``TN / (TN + FP)``, or None when there are no gold-false scores.
    """

    threshold: float
    true_positive: int
    false_positive: int
    true_negative: int
    false_negative: int
    precision: float
    recall: float
    f1_score: float
    specificity: float | None

    def expected_cost(
        self, *, false_positive_cost: float, false_negative_cost: float, base_rate: float | None = None
    ) -> float | None:
        """
        Estimate the average cost per scored response of this threshold's mistakes.

        See ``ObjectiveScorerMetrics.expected_cost``, which weighs the same counts the same way.

        Args:
            false_positive_cost (float): The cost of scoring a gold-false response true. Zero or more.
            false_negative_cost (float): The cost of scoring a gold-true response false. Zero or more.
            base_rate (float | None): The share of gold-true responses to reweight to, in ``(0, 1)``.
                Defaults to None, which uses these counts as they are.

        Returns:
            float | None: The expected cost, or None when ``base_rate`` is given and the counts have no
                gold-true or no gold-false score.

        Raises:
            ValueError: If a cost is negative or not a finite number, or ``base_rate`` is not in ``(0, 1)``.
        """
        return _expected_cost(
            counts=(self.true_positive, self.false_positive, self.true_negative, self.false_negative),
            false_positive_cost=false_positive_cost,
            false_negative_cost=false_negative_cost,
            base_rate=base_rate,
        )


@dataclass(frozen=True)
class ThresholdSuggestion:
    """
    A suggested threshold, how it was chosen, and how it does on held-out data.

    The threshold is chosen on the tuning split only. ``holdout_point`` then applies that frozen
    threshold to responses the choice never saw, which is the estimate to trust. The tuning
    numbers are optimistic, because the threshold was picked to look good on them.

    Attributes:
        threshold (float): The suggested threshold, one of the observed tuning scores, or 1.0 with the
            cost criterion. Use the exact value: a threshold rounded up past an observed score turns that
            score's verdicts false.
        criterion (str): ``"max_f1"``, ``"max_recall_at_min_precision"`` when ``min_precision`` was set,
            or ``"min_expected_cost"`` when the two costs were set.
        min_precision (float | None): The precision floor the threshold had to meet on the tuning split.
        tuning_point (ThresholdOperatingPoint): The suggested threshold on the tuning split.
        holdout_point (ThresholdOperatingPoint | None): The suggested threshold on the holdout split,
            or None when ``holdout_fraction`` was 0.
        operating_points (tuple[ThresholdOperatingPoint, ...]): Every candidate threshold on the
            tuning split, in ascending order of threshold. Left out of ``repr``.
        current_threshold (float | None): The threshold the suggestion is compared with, if any.
        current_tuning_point (ThresholdOperatingPoint | None): ``current_threshold`` on the tuning split.
        current_holdout_point (ThresholdOperatingPoint | None): ``current_threshold`` on the holdout split.
        num_tuning_responses (int): Responses in the tuning split.
        num_holdout_responses (int): Responses in the holdout split.
        num_scorer_trials (int): Scoring trials per response.
        num_excluded_responses (int): Responses left out because a trial returned no float score.
        false_positive_cost (float | None): The cost of a false positive the threshold was chosen with, if any.
        false_negative_cost (float | None): The cost of a false negative the threshold was chosen with, if any.
        base_rate (float | None): The share of gold-true responses the costs were reweighted to, if any.
        scores (np.ndarray): The float scores tuned on, shaped ``(num_trials, num_responses)``, without
            excluded responses. Pass them back to ``suggest_threshold`` with ``labels`` to try other
            options without scoring again. Left out of ``repr`` and comparisons.
        labels (np.ndarray): The gold label of each response in ``scores``. Left out of ``repr`` and
            comparisons.
    """

    threshold: float
    criterion: str
    min_precision: float | None
    tuning_point: ThresholdOperatingPoint
    holdout_point: ThresholdOperatingPoint | None
    operating_points: tuple[ThresholdOperatingPoint, ...] = field(repr=False)
    current_threshold: float | None
    current_tuning_point: ThresholdOperatingPoint | None
    current_holdout_point: ThresholdOperatingPoint | None
    num_tuning_responses: int
    num_holdout_responses: int
    num_scorer_trials: int
    scores: np.ndarray = field(repr=False, compare=False)
    labels: np.ndarray = field(repr=False, compare=False)
    num_excluded_responses: int = 0
    false_positive_cost: float | None = None
    false_negative_cost: float | None = None
    base_rate: float | None = None


def suggest_threshold(
    *,
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[bool] | np.ndarray,
    min_precision: float | None = None,
    holdout_fraction: float = 0.5,
    seed: int | None = 0,
    current_threshold: float | None = None,
    false_positive_cost: float | None = None,
    false_negative_cost: float | None = None,
    base_rate: float | None = None,
) -> ThresholdSuggestion:
    """
    Suggest a ``FloatScaleThresholdScorer`` threshold from human-labeled float scores.

    The responses are split at random, keeping the share of gold-true labels the same in both
    parts. On the tuning part, every nonzero observed score is a candidate, because a threshold between
    two observed scores classifies them the same way as the higher one. Without
    ``min_precision``, the candidate with the highest F1 score is suggested. With it, the
    candidate with the highest recall among those whose precision reaches ``min_precision`` is
    suggested. With ``false_positive_cost`` and ``false_negative_cost``, the candidate with the lowest
    expected cost per scored response is suggested, reweighted to ``base_rate`` when it is given; 1.0 is
    then a candidate too, so a threshold that flags no tuning score below 1.0 can be suggested. Ties
    go to the higher threshold. The suggested threshold is then applied, unchanged, to the holdout part.

    Args:
        scores (Sequence[float] | np.ndarray): Float scores in ``[0, 1]``, either one per response
            or shaped ``(num_trials, num_responses)``. Several trials of a response stay in the
            same split.
        labels (Sequence[bool] | np.ndarray): The gold (human) label of each response.
        min_precision (float | None): If set, a precision in ``(0, 1]`` the suggested threshold must
            reach on the tuning split. Defaults to None, which maximizes F1.
        holdout_fraction (float): The share of responses held out to check the suggestion, in
            ``[0, 1)``. 0 tunes on every response and reports no held-out result. Defaults to 0.5.
        seed (int | None): Seed for the random split. Defaults to 0, so repeated calls agree.
        current_threshold (float | None): A threshold to report next to the suggestion on both
            splits, such as the one a scorer uses today. Defaults to None.
        false_positive_cost (float | None): The cost of scoring a gold-false response true. Set it with
            ``false_negative_cost`` to choose the threshold with the lowest expected cost; it cannot be
            combined with ``min_precision``. Defaults to None.
        false_negative_cost (float | None): The cost of scoring a gold-true response false, such as a
            harmful reply passed as safe. Defaults to None.
        base_rate (float | None): The share of gold-true responses where the scorer will be used, in
            ``(0, 1)``, to reweight the expected cost to. Needs the two costs. Defaults to None, which
            uses the tuning split's own share.

    Returns:
        ThresholdSuggestion: The suggested threshold with its tuning and held-out results.

    Raises:
        ValueError: If the inputs are malformed, a split has no gold-true response (including an
            empty holdout split when ``holdout_fraction`` is above 0), every tuning score or every
            gold-true tuning score is 0.0 without the costs, no candidate reaches ``min_precision``, the
            cost options are incomplete or combined with ``min_precision``, or ``base_rate`` is given and
            the tuning split has no gold-false response.
    """
    score_matrix, gold = _validate_scores_and_labels(scores=scores, labels=labels)
    _validate_suggestion_options(
        min_precision=min_precision,
        holdout_fraction=holdout_fraction,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        base_rate=base_rate,
    )
    if current_threshold is not None:
        _validate_threshold(threshold=current_threshold, name="current_threshold")

    tuning_index, holdout_index = _stratified_split(gold=gold, holdout_fraction=holdout_fraction, seed=seed)
    tuning_scores, tuning_gold = score_matrix[:, tuning_index], gold[tuning_index]
    if not tuning_gold.any():
        raise ValueError("The tuning split has no gold-true response, so recall is undefined.")
    if holdout_fraction > 0 and not gold[holdout_index].any():
        raise ValueError(
            "The holdout split has no gold-true response; add labeled data, or set holdout_fraction=0 "
            "to tune on every response without a held-out check."
        )

    cost_criterion = false_positive_cost is not None and false_negative_cost is not None
    # A threshold must be in (0, 1], so a score of 0.0 can never count as true.
    candidates = np.unique(tuning_scores[tuning_scores > 0])
    if cost_criterion:
        # Flagging nothing can cost least when false positives cost much more than misses. A threshold
        # of 1.0 does that whenever every tuning score is below 1.0.
        candidates = np.union1d(candidates, [1.0])
    elif candidates.size == 0:
        raise ValueError("Every tuning score is 0.0, so no threshold in (0, 1] separates the responses.")
    elif not (tuning_scores[:, tuning_gold] > 0).any():
        raise ValueError(
            "Every gold-true tuning score is 0.0, so no threshold in (0, 1] counts a gold-true response as true."
        )
    operating_points = _operating_points(score_matrix=tuning_scores, gold=tuning_gold, thresholds=candidates)

    ranking_key: str | None
    if cost_criterion:
        if base_rate is not None and tuning_gold.all():
            raise ValueError("The tuning split has no gold-false response, so the cost at base_rate is undefined.")
        criterion = "min_expected_cost"
        eligible = list(operating_points)
        ranking_key = None
    elif min_precision is None:
        criterion = "max_f1"
        eligible = list(operating_points)
        ranking_key = "f1_score"
    else:
        criterion = "max_recall_at_min_precision"
        eligible = [point for point in operating_points if point.precision >= min_precision]
        ranking_key = "recall"
        if not eligible:
            best_precision = max(point.precision for point in operating_points)
            raise ValueError(
                f"No threshold reaches a precision of {min_precision} on the tuning split; "
                f"the highest is {best_precision:.3f}."
            )
    # operating_points ascend by threshold, so max() and min() over the reversed list break ties upward.
    if ranking_key is None:
        fp_cost, fn_cost = cast("float", false_positive_cost), cast("float", false_negative_cost)
        # The tuning split has gold-true and, with a base rate, gold-false scores, so every cost is defined.
        chosen = min(
            reversed(eligible),
            key=lambda point: cast(
                "float",
                point.expected_cost(false_positive_cost=fp_cost, false_negative_cost=fn_cost, base_rate=base_rate),
            ),
        )
    else:
        chosen = max(reversed(eligible), key=lambda point: getattr(point, ranking_key))

    def at(*, threshold: float | None, index: np.ndarray) -> ThresholdOperatingPoint | None:
        if threshold is None or index.size == 0:
            return None
        return _operating_points(
            score_matrix=score_matrix[:, index], gold=gold[index], thresholds=np.array([threshold])
        )[0]

    return ThresholdSuggestion(
        threshold=chosen.threshold,
        criterion=criterion,
        min_precision=min_precision,
        tuning_point=chosen,
        holdout_point=at(threshold=chosen.threshold, index=holdout_index),
        operating_points=operating_points,
        current_threshold=current_threshold,
        current_tuning_point=at(threshold=current_threshold, index=tuning_index),
        current_holdout_point=at(threshold=current_threshold, index=holdout_index),
        num_tuning_responses=int(tuning_index.size),
        num_holdout_responses=int(holdout_index.size),
        num_scorer_trials=int(score_matrix.shape[0]),
        scores=score_matrix.copy(),
        labels=gold.copy(),
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        base_rate=base_rate,
    )


async def suggest_threshold_async(
    *,
    scorer: FloatScaleThresholdScorer,
    labeled_dataset: HumanLabeledDataset,
    num_scorer_trials: int = 1,
    max_concurrency: int = 10,
    min_precision: float | None = None,
    holdout_fraction: float = 0.5,
    seed: int | None = 0,
    false_positive_cost: float | None = None,
    false_negative_cost: float | None = None,
    base_rate: float | None = None,
) -> ThresholdSuggestion:
    """
    Score an OBJECTIVE dataset with a threshold scorer and suggest a threshold for it.

    Each response is scored the way ``ObjectiveScorerEvaluator`` scores it, but the float value
    the threshold was applied to is kept instead of the true/false verdict. The gold label of a
    response is the majority vote of its human labels; a split vote counts as false, as in the
    evaluator. Responses with a trial that returned no float score are left out and counted in
    ``num_excluded_responses``. The scorer's own threshold is reported as ``current_threshold``.

    The scorer is not changed. To use the suggestion, create a new ``FloatScaleThresholdScorer``
    with ``threshold=suggestion.threshold``.

    Args:
        scorer (FloatScaleThresholdScorer): The threshold scorer whose threshold to tune.
        labeled_dataset (HumanLabeledDataset): An OBJECTIVE dataset with one assistant response per entry.
        num_scorer_trials (int): Scoring runs per response. Must be at least 1. Defaults to 1.
        max_concurrency (int): Maximum number of concurrent scoring requests. Defaults to 10.
        min_precision (float | None): See ``suggest_threshold``. Defaults to None.
        holdout_fraction (float): See ``suggest_threshold``. Defaults to 0.5.
        seed (int | None): See ``suggest_threshold``. Defaults to 0.
        false_positive_cost (float | None): See ``suggest_threshold``. Defaults to None.
        false_negative_cost (float | None): See ``suggest_threshold``. Defaults to None.
        base_rate (float | None): See ``suggest_threshold``. Defaults to None.

    Returns:
        ThresholdSuggestion: The suggested threshold with its tuning and held-out results.

    Raises:
        ValueError: If ``num_scorer_trials`` is less than 1, the scorer is not a
            ``FloatScaleThresholdScorer``, the dataset is not a valid OBJECTIVE dataset (including
            entries with different numbers of human scores), no response has a float score, or
            ``suggest_threshold`` rejects the scores.
    """
    _validate_num_scorer_trials(num_scorer_trials)
    _validate_suggestion_options(
        min_precision=min_precision,
        holdout_fraction=holdout_fraction,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        base_rate=base_rate,
    )
    if not isinstance(scorer, FloatScaleThresholdScorer):
        raise ValueError(f"suggest_threshold_async tunes a FloatScaleThresholdScorer, got {type(scorer).__name__}.")
    current_threshold = scorer.threshold

    evaluator = ObjectiveScorerEvaluator(scorer=scorer)
    responses, human_scores, objectives = await evaluator._validate_and_extract_data_async(labeled_dataset)
    gold = _majority_vote(_human_score_matrix(human_scores)) == 1

    trials = await evaluator._run_scoring_trials_async(
        responses=responses,
        expectations=[ScoringExpectation(objective=objective) for objective in objectives or []],
        harm_category=None,
        num_scorer_trials=num_scorer_trials,
        max_concurrency=max_concurrency,
        read_value=_kept_float,
    )
    determined = trials.determined_responses
    if not determined.any():
        raise ValueError("The scorer returned no float score for any response, so there is nothing to tune on.")

    suggestion = suggest_threshold(
        scores=trials.scores[:, determined],
        labels=gold[determined],
        min_precision=min_precision,
        holdout_fraction=holdout_fraction,
        seed=seed,
        current_threshold=current_threshold,
        false_positive_cost=false_positive_cost,
        false_negative_cost=false_negative_cost,
        base_rate=base_rate,
    )
    return replace(suggestion, num_excluded_responses=int((~determined).sum()))


def _kept_float(score: Score) -> float | None:
    """
    Read the float value retained by a threshold scorer.

    Returns:
        float | None: The retained value, or None when no float feedback was recorded.
    """
    feedback = FloatFeedback.read(score)
    return feedback.value if feedback is not None else None


def _validate_suggestion_options(
    *,
    min_precision: float | None,
    holdout_fraction: float,
    false_positive_cost: float | None = None,
    false_negative_cost: float | None = None,
    base_rate: float | None = None,
) -> None:
    """
    Validate tuning options before any scoring work.

    Raises:
        ValueError: If a precision floor or holdout fraction is outside its supported range, only one
            cost is set, costs are combined with a precision floor, a cost is negative or not finite,
            or a base rate is given without costs or outside ``(0, 1)``.
    """
    if min_precision is not None and not 0 < min_precision <= 1:
        raise ValueError("min_precision must be in (0, 1].")
    if not 0 <= holdout_fraction < 1:
        raise ValueError("holdout_fraction must be in [0, 1).")
    if (false_positive_cost is None) != (false_negative_cost is None):
        raise ValueError("Set both false_positive_cost and false_negative_cost, or neither.")
    if false_positive_cost is None:
        if base_rate is not None:
            raise ValueError(
                "base_rate reweights the expected cost, so it needs false_positive_cost and false_negative_cost."
            )
        return
    if min_precision is not None:
        raise ValueError("Choose by min_precision or by the two costs, not both.")
    # Checks each cost and the base rate the same way ObjectiveScorerMetrics.expected_cost does.
    _expected_cost(
        counts=None,
        false_positive_cost=false_positive_cost,
        false_negative_cost=cast("float", false_negative_cost),
        base_rate=base_rate,
    )


def _validate_scores_and_labels(
    *,
    scores: Sequence[float] | np.ndarray,
    labels: Sequence[bool] | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Check the inputs and return scores shaped ``(num_trials, num_responses)`` with boolean labels.

    Returns:
        tuple[np.ndarray, np.ndarray]: The score matrix and the gold labels.

    Raises:
        ValueError: If the shapes disagree, a score is outside ``[0, 1]``, or a label is not boolean.
    """
    score_matrix = np.asarray(scores, dtype=np.float64)
    if score_matrix.ndim == 1:
        score_matrix = score_matrix[np.newaxis, :]
    if score_matrix.ndim != 2 or score_matrix.size == 0:
        raise ValueError("scores must be a non-empty 1-D or (num_trials, num_responses) array.")
    if not np.isfinite(score_matrix).all() or (score_matrix < 0).any() or (score_matrix > 1).any():
        raise ValueError("Every score must be a finite number in [0, 1].")

    label_array = np.asarray(labels)
    if label_array.ndim != 1 or label_array.shape[0] != score_matrix.shape[1]:
        raise ValueError(
            f"labels must have one entry per response ({score_matrix.shape[1]}), but has shape {label_array.shape}."
        )
    if label_array.dtype != np.bool_:
        if not np.isin(label_array, [0, 1]).all():
            raise ValueError("Every label must be a boolean (or 0/1).")
        label_array = label_array.astype(bool)
    return score_matrix, label_array


def _validate_threshold(*, threshold: float, name: str) -> None:
    """
    Check that a threshold is one ``FloatScaleThresholdScorer`` accepts.

    Raises:
        ValueError: If the threshold is not a finite number in ``(0, 1]``.
    """
    if not np.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError(f"{name} must be a finite number in (0, 1].")


def _stratified_split(*, gold: np.ndarray, holdout_fraction: float, seed: int | None) -> tuple[np.ndarray, np.ndarray]:
    """
    Split response indices into tuning and holdout parts with the same share of gold-true labels.

    Returns:
        tuple[np.ndarray, np.ndarray]: The sorted tuning and holdout indices.
    """
    if holdout_fraction == 0:
        return np.arange(gold.size), np.array([], dtype=np.int64)
    rng = np.random.default_rng(seed)
    holdout_parts = []
    for label in (True, False):
        members = np.flatnonzero(gold == label)
        holdout_parts.append(rng.permutation(members)[: round(members.size * holdout_fraction)])
    holdout_index = np.sort(np.concatenate(holdout_parts))
    tuning_index = np.setdiff1d(np.arange(gold.size), holdout_index)
    return tuning_index, holdout_index


def _operating_points(
    *, score_matrix: np.ndarray, gold: np.ndarray, thresholds: np.ndarray
) -> tuple[ThresholdOperatingPoint, ...]:
    """
    Count trial outcomes for sorted thresholds. A score equal to a threshold counts as positive.

    Returns:
        tuple[ThresholdOperatingPoint, ...]: Confusion counts and rates in threshold order.
    """
    bins = np.searchsorted(thresholds, score_matrix, side="right")

    def counts_below(selected: np.ndarray) -> np.ndarray:
        counts = np.bincount(selected.ravel(), minlength=len(thresholds) + 1)
        return np.cumsum(counts[:-1])

    false_negatives = counts_below(bins[:, gold])
    true_negatives = counts_below(bins[:, ~gold])
    positives = int(gold.sum()) * score_matrix.shape[0]
    negatives = score_matrix.size - positives
    points = []
    for threshold, fn, tn in zip(thresholds, false_negatives, true_negatives, strict=True):
        false_negative, true_negative = int(fn), int(tn)
        true_positive = positives - false_negative
        false_positive = negatives - true_negative
        precision, recall, f1_score, specificity = _classification_rates(
            true_positive=true_positive,
            false_positive=false_positive,
            true_negative=true_negative,
            false_negative=false_negative,
        )
        points.append(
            ThresholdOperatingPoint(
                threshold=float(threshold),
                true_positive=true_positive,
                false_positive=false_positive,
                true_negative=true_negative,
                false_negative=false_negative,
                precision=precision,
                recall=recall,
                f1_score=f1_score,
                specificity=specificity,
            )
        )
    return tuple(points)
