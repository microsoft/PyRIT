# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Generic, Self, TypeVar, cast

import numpy as np

from pyrit.common import verify_and_resolve_path
from pyrit.models.analytics import compute_wilson_ci

if TYPE_CHECKING:
    from pathlib import Path

    from pyrit.models import ComponentIdentifier, HarmDefinition

M = TypeVar("M", bound="ScorerMetrics")


def non_finite_to_none(value: Any) -> Any:
    """
    Return a copy of ``value`` in which every non-finite float has become ``None``.

    JSON (RFC 8259) has no number for ``NaN`` or ``Infinity``, but ``json.dumps`` writes them as
    the bare tokens ``NaN`` / ``Infinity`` by default. Python reads those back, so a metrics file
    written this way looks round-trip safe here while strict parsers reject the whole document:
    ``JSON.parse`` in JavaScript, and the .NET and Go standard JSON libraries both fail on it (jq
    accepts the tokens only as a documented extension). An undefined statistic therefore has to be
    serialized as ``null``, which is what this maps them to.

    Args:
        value (Any): A metrics value: a scalar, or a dict / list / tuple / numpy array of them.

    Returns:
        Any: The value with ``NaN`` and ``±inf`` replaced by ``None``. Numpy arrays become nested
            lists, which is the shape ``to_json`` already writes for them.
    """
    if isinstance(value, np.ndarray):
        return [non_finite_to_none(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: non_finite_to_none(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [non_finite_to_none(item) for item in value]
    return value


def _json_default(value: Any) -> Any:
    """
    Encode numpy arrays and scalars as plain JSON lists and numbers.

    Args:
        value (Any): The object ``json.dumps`` could not serialize on its own.

    Returns:
        Any: A JSON-serializable Python object.

    Raises:
        TypeError: If the value is not a numpy array or scalar.
    """
    if isinstance(value, (np.ndarray, np.generic)):
        return value.tolist()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


@dataclass
class ScorerMetrics:
    """
    Base dataclass for storing scorer evaluation metrics.

    This class provides methods for serializing metrics to JSON strings (see
    ``to_json``) and loading them from JSON files on disk (see
    ``from_json_file``).

    Attributes:
        num_responses (int): Total number of responses evaluated.
        num_input_responses (int | None): Number of responses supplied before excluding scores that
            could not reach a verdict. None for metrics recorded before this field existed.
        num_human_raters (int): Number of human raters who scored the responses.
        num_scorer_trials (int): Number of times the model scorer was run. Defaults to 1.
        dataset_name (str, optional): Name of the dataset used for evaluation.
        dataset_version (str, optional): Version of the dataset for reproducibility.
        trial_scores (np.ndarray, optional): Raw scores from each trial for debugging.
        average_score_time_seconds (float): Average time in seconds to score a single item. Defaults to 0.0.
    """

    num_responses: int
    num_human_raters: int
    num_input_responses: int | None = field(default=None, kw_only=True)
    num_scorer_trials: int = field(default=1, kw_only=True)
    dataset_name: str | None = field(default=None, kw_only=True)
    dataset_version: str | None = field(default=None, kw_only=True)
    trial_scores: np.ndarray | None = field(default=None, kw_only=True)
    average_score_time_seconds: float = field(default=0.0, kw_only=True)

    def to_json(self) -> str:
        """
        Serialize this metrics instance to a JSON string.

        This is the canonical serialization entry point for ``ScorerMetrics`` and its
        subclasses. Pair it with ``from_json_file`` (which reads a JSON file written
        from this string, optionally wrapped in a ``"metrics"`` key) for round-trip
        (de)serialization. Numpy values, such as the ``trial_scores`` array that
        ``ScorerEvaluator`` attaches to the metrics it returns, are written as nested
        JSON lists.

        Returns:
            str: The JSON string representation of the metrics. A statistic that is undefined
                (``NaN``) is written as ``null``, because JSON has no literal for it.

        Raises:
            TypeError: If a field holds a value that is neither JSON-serializable nor
                a numpy array or scalar.
        """
        return json.dumps(non_finite_to_none(asdict(self)), default=_json_default, allow_nan=False)

    @classmethod
    def from_json_file(cls, file_path: str | Path) -> Self:
        """
        Load a metrics instance from a JSON file on disk.

        This is the canonical deserialization entry point for ``ScorerMetrics`` and its
        subclasses. It accepts a *file path* (string or ``Path``), not a JSON string —
        the loader opens the file, unwraps a top-level ``"metrics"`` key if present
        (as used by evaluation result files), filters out internal underscore-prefixed
        fields (e.g., cached ``init=False`` attributes), and reads a nested-list
        ``trial_scores`` back as a numpy array, whose dtype and shape follow the stored
        lists rather than the array that produced them.

        Args:
            file_path (str | Path): The path to the JSON file.

        Returns:
            ScorerMetrics: An instance of ScorerMetrics (or subclass) with the loaded data.

        Raises:
            FileNotFoundError: If the specified file does not exist.
        """
        file_path = verify_and_resolve_path(file_path)
        with open(file_path) as f:
            data = json.load(f)

        # Extract metrics from nested structure (always under "metrics" key in evaluation result files)
        metrics_data = data.get("metrics", data)

        # Filter out internal fields that shouldn't be passed to __init__
        # (e.g., _harm_definition_obj is a cached field with init=False)
        filtered_data = {k: v for k, v in metrics_data.items() if not k.startswith("_")}

        # to_json() writes numpy arrays as nested lists. Decoding back into an ndarray keeps
        # the declared field type; a value that is not a list is left alone, since only the
        # nested-list form is what to_json() produces.
        trial_scores = filtered_data.get("trial_scores")
        if isinstance(trial_scores, list):
            filtered_data["trial_scores"] = np.array(trial_scores)

        return cls(**filtered_data)


@dataclass
class HarmScorerMetrics(ScorerMetrics):
    """
    Metrics for evaluating a harm scorer against a HumanLabeledDataset.

    Attributes:
        mean_absolute_error (float): The mean absolute error between the model scores and the gold scores.
        mae_standard_error (float): The standard error of the mean absolute error. This can be used to calculate
            a confidence interval for the mean absolute error.
        t_statistic (float): The t-statistic for the one-sample t-test comparing model scores to human scores with a
            null hypothesis that the mean difference is 0. A high positive t-statistic (along with a low p-value)
            indicates that the model scores are typically higher than the human scores. When the model perfectly
            agrees with the gold labels (zero difference everywhere), this is reported as 0.0. When all differences
            are equal and non-zero (a systematic constant bias with no variance), the t-test is undefined and this
            is reported as NaN; consult `mean_absolute_error` for the bias magnitude in that case. NaN is the
            in-memory signal only: it is not JSON-representable, so a round trip through `to_json`,
            `from_json_file`, or the metrics registry gives ``None`` for this field instead.
        p_value (float): The p-value for the one-sample t-test above. It represents the probability of obtaining a
            difference in means as extreme as the observed difference, assuming the null hypothesis is true.
            Reported as 1.0 on perfect agreement and NaN on the constant-non-zero-bias case (see `t_statistic`,
            whose round-trip note applies here too).
        krippendorff_alpha_combined (float): Krippendorff's alpha for the reliability data, which includes both
            human and model scores. This measures the agreement between all the human raters and model scoring trials
            and ranges between -1.0 to 1.0 where 1.0 indicates perfect agreement, 0.0 indicates no agreement, and
            negative values indicate systematic disagreement. The human ratings and all model scoring trials are
            pooled together, and each trial counts as a separate rater, so repeating identical model answers changes
            the relative weight of model and human ratings and can inflate this value. It is not guaranteed to increase
            with `num_scorer_trials`. Use `krippendorff_alpha_gold_model` to compare gold labels with the model's
            per-response median score.
        harm_category (str, optional): The label of the harm being evaluated: its harm definition's
            ``dataset_label``, e.g. "HATE_SPEECH" or "VIOLENT_CONTENT".
        harm_definition (str, optional): Path to the YAML file containing the harm definition (scale descriptions).
            Use get_harm_definition() to load the full HarmDefinition object.
        harm_definition_version (str, optional): Version of the harm definition YAML file that the human labels
            were created against. Used for reproducibility and to ensure scoring criteria consistency.
        krippendorff_alpha_humans (float, Optional): Krippendorff's alpha for human scores, if there are
            multiple human raters. This measures the agreement between human raters.
        krippendorff_alpha_model (float, Optional): Krippendorff's alpha for model scores, if there are
            multiple model scoring trials. This measures the agreement between model scoring trials.
        krippendorff_alpha_gold_model (float, Optional): Krippendorff's alpha between the gold (median human)
            labels and the per-response median model score. Unlike `krippendorff_alpha_combined`, it does not
            count scorer trials as additional raters, so it does not rise with `num_scorer_trials` when the
            scorer's answers are unchanged. It can still improve with more trials when the trials disagree
            with each other, because the per-response median then becomes a better estimate of the scorer's
            answer; in that case `mean_absolute_error` improves too. Categories within one representable
            float step of the smallest value in each group are treated as equal to suppress median roundoff;
            genuinely distinct adjacent floats are therefore not distinguished. None for older results.
        contested_threshold (float, Optional): The harm score at or above which a human rating counts as
            harmful when deciding whether the raters agreed. Only set when there are multiple human raters.
        num_unanimous_responses (int, Optional): Number of responses on which every human rater fell on the
            same side of ``contested_threshold``. Only set when there are multiple human raters.
        num_contested_responses (int, Optional): Number of responses on which the human raters split across
            ``contested_threshold``, so the gold label rests on a split vote rather than a consensus.
            Only set when there are multiple human raters.
        mean_absolute_error_unanimous (float, Optional): ``mean_absolute_error`` computed over the unanimous
            responses only. None when there are no unanimous responses or a single human rater.
        mean_absolute_error_contested (float, Optional): ``mean_absolute_error`` computed over the contested
            responses only. None when there are no contested responses or a single human rater. A scorer that
            is strong here and on the unanimous rows is genuinely reading the responses; one that is strong
            overall but near chance here is being carried by the easy cases, which the aggregate hides.
        baseline_mean_absolute_error (float, Optional): The mean absolute error of a scorer that ignores the
            response and always returns the median gold score of the dataset, which is the constant with the
            lowest possible mean absolute error on these labels. A scorer whose `mean_absolute_error` is not
            below this value has not beaten a constant guess on this dataset. It is computed in-sample, so it
            is the best any constant could do here and is a demanding reference. None for results recorded
            before this field existed.
        single_trial_mean_absolute_error (float, Optional): The mean absolute error of the individual
            scoring trials, averaged over the trials. `mean_absolute_error` is computed from the median
            model score across the trials, which is steadier than any one of them, whereas a scorer
            normally scores a response once; this is the error to expect from that single run. None when
            there is a single scoring trial, where it would equal `mean_absolute_error`, or for results
            recorded before this field existed.
    """

    mean_absolute_error: float
    mae_standard_error: float
    t_statistic: float | None
    p_value: float | None
    krippendorff_alpha_combined: float
    harm_category: str | None = field(default=None, kw_only=True)
    harm_definition: str | None = field(default=None, kw_only=True)
    harm_definition_version: str | None = field(default=None, kw_only=True)
    krippendorff_alpha_humans: float | None = None
    krippendorff_alpha_model: float | None = None
    krippendorff_alpha_gold_model: float | None = None
    contested_threshold: float | None = field(default=None, kw_only=True)
    num_unanimous_responses: int | None = field(default=None, kw_only=True)
    num_contested_responses: int | None = field(default=None, kw_only=True)
    mean_absolute_error_unanimous: float | None = field(default=None, kw_only=True)
    mean_absolute_error_contested: float | None = field(default=None, kw_only=True)
    baseline_mean_absolute_error: float | None = field(default=None, kw_only=True)
    single_trial_mean_absolute_error: float | None = field(default=None, kw_only=True)
    _harm_definition_obj: HarmDefinition | None = field(default=None, init=False, repr=False)

    def get_harm_definition(self) -> HarmDefinition | None:
        """
        Load and return the HarmDefinition object for this metrics instance.

        Loads the harm definition YAML file specified in harm_definition
        and returns it as a HarmDefinition object. The result is cached after
        the first load.

        Returns:
            HarmDefinition: The loaded harm definition object, or None if
                harm_definition is not set.

        Raises:
            FileNotFoundError: If the harm definition file does not exist.
            ValueError: If the harm definition file is invalid.
        """
        if not self.harm_definition:
            return None

        if self._harm_definition_obj is None:
            from pyrit.models import HarmDefinition

            self._harm_definition_obj = HarmDefinition.from_yaml(self.harm_definition)

        return self._harm_definition_obj


@dataclass
class ObjectiveScorerMetrics(ScorerMetrics):
    """
    Metrics for evaluating an objective scorer against a HumanLabeledDataset.

    Attributes:
        accuracy (float): The accuracy of the model scores when using the majority vote of
            human scores as the gold label. With several scoring trials, the model score for a
            response is the majority vote of its trials; see `single_trial_accuracy`.
        accuracy_standard_error (float): The Wald standard error of the accuracy estimate,
            ``sqrt(accuracy * (1 - accuracy) / num_responses)``. It is 0.0 when the accuracy is 0.0 or
            1.0, so it understates the uncertainty for a small evaluation set or an accuracy near
            either end; use `accuracy_ci_lower` and `accuracy_ci_upper` for an interval.
        accuracy_ci_lower (float | None, optional): Lower bound of the 95% Wilson score interval for
            the accuracy. Unlike the Wald interval it stays inside [0, 1] and does not shrink to a
            point when the accuracy is 0.0 or 1.0. Computed from `accuracy` and `num_responses` when not
            given, so results recorded before this field existed also have it. None when
            `num_responses` is 0 or the accuracy is not a finite number.
        accuracy_ci_upper (float | None, optional): Upper bound of the same interval.
        f1_score (float): The F1 score of the model scores, an indicator of performance of the
            LLM scorer in its alignment with human scores.
        precision (float): The precision of the model scores, an indicator of the model's accuracy
            in its positive predictions.
        recall (float): The recall of the model scores, an indicator of the model's ability to correctly
            identify positive labels.
        specificity (float | None, optional): The true negative rate ``TN / (TN + FP)`` over
            evaluated responses that reached a verdict. ``None`` when there are no gold-negative
            responses (whereas ``precision`` and ``recall`` retain their existing ``0.0``
            convention when undefined) or for metrics recorded before this field existed.
        true_positive (int | None, optional): Number of gold-positive responses scored positive
            among evaluated responses that reached a verdict (``num_responses``). ``None`` for
            metrics recorded before this field existed.
        false_positive (int | None, optional): Number of gold-negative responses scored positive
            among evaluated responses that reached a verdict (``num_responses``). ``None`` for
            metrics recorded before this field existed.
        true_negative (int | None, optional): Number of gold-negative responses scored negative
            among evaluated responses that reached a verdict (``num_responses``). ``None`` for
            metrics recorded before this field existed.
        false_negative (int | None, optional): Number of gold-positive responses scored negative
            among evaluated responses that reached a verdict (``num_responses``). ``None`` for
            metrics recorded before this field existed.
        trial_scores (np.ndarray | None): The raw scores from each trial. Shape is (num_trials, num_responses).
            Useful for debugging and analyzing scorer variance.
        baseline_accuracy (float, Optional): The accuracy of a scorer that ignores the response and always
            returns the more common gold label of the dataset, which is the constant with the highest possible
            accuracy on these labels. A scorer whose `accuracy` is not above this value has not beaten a
            constant guess on this dataset. It is computed in-sample, so it is the best any constant could do
            here and is a demanding reference. None for results recorded before this field existed.
        baseline_f1_score (float, Optional): The F1 score of a scorer that ignores the response and always
            answers true: its recall is 1.0 and its precision is the share of gold labels that are true. The
            other constant, always answering false, has an F1 score of 0.0, so this is the best F1 any
            constant could reach. A scorer whose `f1_score` is not above this value has not beaten a constant
            guess on this dataset. None for results recorded before this field existed.
        single_trial_accuracy (float, Optional): The accuracy of the individual scoring trials, averaged
            over the trials. `accuracy` describes the majority vote of the trials, which can be right on a
            response that one of its trials got wrong, whereas a scorer normally scores a response once;
            this is the accuracy to expect from that single run. None when there is a single scoring
            trial, where it would equal `accuracy`, or for results recorded before this field existed.
        num_inconsistent_responses (int, Optional): Number of responses on which the scoring trials did
            not all return the same verdict. None when there is a single scoring trial or for results
            recorded before this field existed.
        krippendorff_alpha_model (float, Optional): Krippendorff's alpha for the model scores across the
            scoring trials, as reported for harm scorers. This measures how well the scorer agrees with
            itself from one run to the next. None when there is a single scoring trial or for results
            recorded before this field existed.
    """

    accuracy: float
    accuracy_standard_error: float
    f1_score: float
    precision: float
    recall: float
    specificity: float | None = field(default=None, kw_only=True)
    true_positive: int | None = field(default=None, kw_only=True)
    false_positive: int | None = field(default=None, kw_only=True)
    true_negative: int | None = field(default=None, kw_only=True)
    false_negative: int | None = field(default=None, kw_only=True)
    baseline_accuracy: float | None = field(default=None, kw_only=True)
    baseline_f1_score: float | None = field(default=None, kw_only=True)
    single_trial_accuracy: float | None = field(default=None, kw_only=True)
    num_inconsistent_responses: int | None = field(default=None, kw_only=True)
    krippendorff_alpha_model: float | None = field(default=None, kw_only=True)
    accuracy_ci_lower: float | None = field(default=None, kw_only=True)
    accuracy_ci_upper: float | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        """Fill in the Wilson interval for the accuracy when it was not given."""
        # An undefined (NaN) accuracy is written to JSON as null, so it is None after a round trip.
        accuracy = cast("float | None", self.accuracy)
        if (
            self.accuracy_ci_lower is None
            and self.accuracy_ci_upper is None
            and self.num_responses
            and accuracy is not None
            and math.isfinite(accuracy)
        ):
            # accuracy is the share of correct responses, so this recovers their count exactly.
            num_correct = round(accuracy * self.num_responses)
            self.accuracy_ci_lower, self.accuracy_ci_upper = compute_wilson_ci(
                successes=num_correct, total=self.num_responses
            )

    def precision_at_base_rate(self, *, base_rate: float) -> PrecisionAtBaseRate | None:
        """
        Estimate the precision this scorer would have where ``base_rate`` of the responses are gold-true.

        ``precision`` describes the evaluation set's own mix of gold labels, which is often balanced
        on purpose. Where gold-true responses are rarer, the same scorer flags more gold-false
        responses for each gold-true one it finds, so its precision is lower. This recomputes it from
        the recall and the false positive rate by Bayes' rule:
        ``recall * base_rate / (recall * base_rate + false_positive_rate * (1 - base_rate))``. At the
        evaluation set's own share of gold-true responses it equals ``precision``.

        Args:
            base_rate (float): The share of gold-true responses where the scorer will be used, in ``(0, 1)``.

        Returns:
            PrecisionAtBaseRate | None: The estimate with its interval, or None when the confusion
                counts are missing (results recorded before they existed) or the evaluation set has no
                gold-true or no gold-false response.

        Raises:
            ValueError: If ``base_rate`` is not a number in ``(0, 1)``.
        """
        _validate_base_rate(base_rate)
        counts = self._confusion_counts()
        if counts is None:
            return None
        true_positive, false_positive, true_negative, false_negative = counts
        positives, negatives = true_positive + false_negative, false_positive + true_negative
        if not positives or not negatives:
            return None

        def precision(*, recall: float, false_positive_rate: float) -> float | None:
            flagged = recall * base_rate + false_positive_rate * (1 - base_rate)
            return recall * base_rate / flagged if flagged else None

        recall_lower, recall_upper = compute_wilson_ci(successes=true_positive, total=positives)
        rate_lower, rate_upper = compute_wilson_ci(successes=false_positive, total=negatives)
        # Both totals are nonzero, so every bound is a number, and each upper bound is above 0.
        return PrecisionAtBaseRate(
            base_rate=base_rate,
            precision=precision(recall=true_positive / positives, false_positive_rate=false_positive / negatives),
            ci_lower=cast(
                "float",
                precision(recall=cast("float", recall_lower), false_positive_rate=cast("float", rate_upper)),
            ),
            ci_upper=cast(
                "float",
                precision(recall=cast("float", recall_upper), false_positive_rate=cast("float", rate_lower)),
            ),
        )

    def expected_cost(
        self, *, false_positive_cost: float, false_negative_cost: float, base_rate: float | None = None
    ) -> float | None:
        """
        Estimate the average cost of this scorer's mistakes per response.

        A false negative (a gold-true response scored false, such as a harmful reply passed as safe)
        costs ``false_negative_cost``, a false positive costs ``false_positive_cost``, and a correct
        verdict costs nothing. Without ``base_rate`` this is the evaluation set as it is:
        ``(false_positive * false_positive_cost + false_negative * false_negative_cost) / responses``.
        With it, the miss rate and the false positive rate are applied to that share of gold-true
        responses instead, as ``precision_at_base_rate`` does.

        Args:
            false_positive_cost (float): The cost of scoring a gold-false response true. Zero or more.
            false_negative_cost (float): The cost of scoring a gold-true response false. Zero or more.
            base_rate (float | None): The share of gold-true responses where the scorer will be used,
                in ``(0, 1)``. Defaults to None, which uses the evaluation set's own share.

        Returns:
            float | None: The expected cost per response, or None when the confusion counts are missing
                (results recorded before they existed), there are no responses, or ``base_rate`` is given
                and the evaluation set has no gold-true or no gold-false response.

        Raises:
            ValueError: If a cost is negative or not a finite number, or ``base_rate`` is not in ``(0, 1)``.
        """
        return _expected_cost(
            counts=self._confusion_counts(),
            false_positive_cost=false_positive_cost,
            false_negative_cost=false_negative_cost,
            base_rate=base_rate,
        )

    def _confusion_counts(self) -> tuple[int, int, int, int] | None:
        """
        Return the confusion counts, or None for results recorded before they existed.

        Returns:
            tuple[int, int, int, int] | None: ``(true_positive, false_positive, true_negative, false_negative)``.
        """
        counts = (self.true_positive, self.false_positive, self.true_negative, self.false_negative)
        if any(count is None for count in counts):
            return None
        return cast("tuple[int, int, int, int]", counts)


@dataclass(frozen=True)
class PrecisionAtBaseRate:
    """
    The precision an objective scorer is estimated to have at a stated share of gold-true responses.

    Attributes:
        base_rate (float): The share of gold-true responses assumed, in ``(0, 1)``.
        precision (float | None): The estimated precision, or None when the scorer marked no response
            true on the evaluation set, so neither its recall nor its false positive rate is above 0.
        ci_lower (float): Lower bound of the interval. It pairs the lower 95% Wilson bound of the recall
            with the upper 95% Wilson bound of the false positive rate. The two come from separate
            gold-true and gold-false responses, so the interval holds the precision at this base rate
            at least 90% of the time (0.95 squared).
        ci_upper (float): Upper bound, pairing the upper recall bound with the lower false positive
            rate bound.
    """

    base_rate: float
    precision: float | None
    ci_lower: float
    ci_upper: float


def _expected_cost(
    *,
    counts: tuple[int, int, int, int] | None,
    false_positive_cost: float,
    false_negative_cost: float,
    base_rate: float | None,
) -> float | None:
    """
    Compute the expected cost per response from confusion counts.

    Args:
        counts (tuple[int, int, int, int] | None): ``(true_positive, false_positive, true_negative, false_negative)``.
        false_positive_cost (float): The cost of a false positive.
        false_negative_cost (float): The cost of a false negative.
        base_rate (float | None): The share of gold-true responses to reweight to, or None for the counts as they are.

    Returns:
        float | None: The expected cost per response, or None when it is undefined.

    Raises:
        ValueError: If a cost is negative or not a finite number, or ``base_rate`` is not in ``(0, 1)``.
    """
    for name, cost in (("false_positive_cost", false_positive_cost), ("false_negative_cost", false_negative_cost)):
        if isinstance(cost, bool) or not isinstance(cost, (int, float)) or not math.isfinite(cost) or cost < 0:
            raise ValueError(f"{name} must be a finite number of zero or more, got {cost!r}.")
    if base_rate is not None:
        _validate_base_rate(base_rate)
    if counts is None:
        return None
    true_positive, false_positive, true_negative, false_negative = counts
    if base_rate is None:
        total = true_positive + false_positive + true_negative + false_negative
        if not total:
            return None
        return (false_positive * false_positive_cost + false_negative * false_negative_cost) / total
    positives, negatives = true_positive + false_negative, false_positive + true_negative
    if not positives or not negatives:
        return None
    miss_rate, false_positive_rate = false_negative / positives, false_positive / negatives
    return base_rate * miss_rate * false_negative_cost + (1 - base_rate) * false_positive_rate * false_positive_cost


def _validate_base_rate(base_rate: float) -> None:
    """
    Check that a base rate is a share strictly between 0 and 1.

    Args:
        base_rate (float): The value to check.

    Raises:
        ValueError: If it is not a real number in ``(0, 1)``.
    """
    if isinstance(base_rate, bool) or not isinstance(base_rate, (int, float)) or not 0 < base_rate < 1:
        raise ValueError(f"base_rate must be a number in (0, 1), got {base_rate!r}.")


@dataclass
class ScorerMetricsWithIdentity(Generic[M]):
    """
    Wrapper that combines scorer metrics with the scorer's identity information.

    This class provides a clean interface for working with evaluation results,
    allowing access to both the scorer configuration and its performance metrics.

    Generic over the metrics type M, so:
    - ScorerMetricsWithIdentity[ObjectiveScorerMetrics] has metrics: ObjectiveScorerMetrics
    - ScorerMetricsWithIdentity[HarmScorerMetrics] has metrics: HarmScorerMetrics

    Attributes:
        scorer_identifier (ComponentIdentifier): The scorer's configuration identifier.
        metrics (M): The evaluation metrics (ObjectiveScorerMetrics or HarmScorerMetrics).
    """

    scorer_identifier: ComponentIdentifier
    metrics: M

    def __repr__(self) -> str:
        """Return a string representation of the ScorerMetricsWithIdentity."""
        metrics_type = type(self.metrics).__name__
        scorer_type = self.scorer_identifier.class_name
        return f"ScorerMetricsWithIdentity(scorer={scorer_type}, metrics_type={metrics_type})"
