# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import functools
from collections.abc import Callable, Iterable
from typing import Protocol

from pyrit.models import FloatFeedback, Score, UndeterminedScoreError
from pyrit.score.score_aggregator_result import ScoreAggregatorResult
from pyrit.score.score_utils import (
    combine_metadata_and_categories,
    format_score_for_rationale,
)

TrueFalseAggregatorFunc = Callable[[Iterable[Score]], ScoreAggregatorResult]


class BinaryBoolOp(Protocol):
    """A binary operator over three-valued verdicts."""

    def __call__(self, *, left: bool | None, right: bool | None) -> bool | None:
        """
        Combine two verdicts.

        Returns:
            bool | None: The combined verdict, or None if undetermined.
        """
        ...


def _verdict(score: Score) -> bool | None:
    """
    Read a score's verdict, or None when it could not reach one.

    Returns:
        bool | None: The boolean verdict, or None when the score is undetermined.
    """
    try:
        return bool(score.get_value())
    except UndeterminedScoreError:
        return None


def _and(*, left: bool | None, right: bool | None) -> bool | None:
    """
    Combine two verdicts under AND, where None means undetermined.

    One definite False settles an AND regardless of what else could not be observed.

    Returns:
        bool | None: The combined verdict.
    """
    if left is False or right is False:
        return False
    if left is None or right is None:
        return None
    return True


def _or(*, left: bool | None, right: bool | None) -> bool | None:
    """
    Combine two verdicts under OR, where None means undetermined.

    One definite True settles an OR regardless of what else could not be observed.

    Returns:
        bool | None: The combined verdict.
    """
    if left is True or right is True:
        return True
    if left is None or right is None:
        return None
    return False


def _build_rationale(
    scores: list[Score],
    *,
    result: bool | None,
    true_msg: str,
    false_msg: str,
    undetermined_msg: str,
) -> tuple[str, str]:
    """
    Build description and rationale for aggregated true/false scores.

    Args:
        scores: List of Score objects to aggregate.
        result: The boolean result of the aggregation, or None when undetermined.
        true_msg: Description to use when result is True.
        false_msg: Description to use when result is False.
        undetermined_msg: Description to use when no verdict was reachable.

    Returns:
        Tuple of (description, rationale) strings.
    """
    if len(scores) == 1:
        description = scores[0].score_value_description or ""
        rationale = scores[0].score_rationale or ""
    else:
        description = undetermined_msg if result is None else (true_msg if result else false_msg)
        rationale = "\n".join(format_score_for_rationale(s) for s in scores)

    return description, rationale


def _create_aggregator(
    name: str,
    *,
    result_func: Callable[[list[bool | None]], bool | None],
    true_msg: str,
    false_msg: str,
    rule_version: int | None = None,
    raise_on_empty: bool = False,
) -> TrueFalseAggregatorFunc:
    """
    Create a True/False aggregator using a result function over boolean values.

    Args:
        name (str): Name of the aggregator variant.
        result_func (Callable[[list[bool | None]], bool | None]): Function applied to the list of
            verdicts to compute the aggregation result. ``None`` entries are undetermined
            constituent scores, and a ``None`` result means no verdict was reachable.
        true_msg (str): Description to use when the result is True.
        false_msg (str): Description to use when the result is False.
        rule_version (int | None): Version recorded in scorer identifiers when a rule changes.
        raise_on_empty (bool): Whether to raise ValueError when no scores are provided. Defaults to False.

    Returns:
        TrueFalseAggregatorFunc: Aggregator function that reduces a sequence of true/false Scores
            into a single ScoreAggregatorResult.
    """
    undetermined_msg = f"No verdict was reachable in a {name} composite scorer."

    def aggregator(scores: Iterable[Score]) -> ScoreAggregatorResult:
        # Materialize before validating: `scores` is an Iterable, so validating by
        # iterating it first would exhaust a generator and leave nothing to aggregate.
        scores_list = list(scores)
        for s in scores_list:
            if s.score_type != "true_false":
                raise ValueError("All scores must be of type 'true_false'.")

        if not scores_list:
            if raise_on_empty:
                raise ValueError("No scores available for aggregation")
            # No scores; return a neutral result
            return ScoreAggregatorResult(
                value=False,
                description=f"No scores provided to {name} composite scorer.",
                rationale="",
                metadata={},
                category=[],
            )

        bool_values = [_verdict(s) for s in scores_list]
        result = result_func(bool_values)

        description, rationale = _build_rationale(
            scores_list,
            result=result,
            true_msg=true_msg,
            false_msg=false_msg,
            undetermined_msg=undetermined_msg,
        )
        metadata, category = combine_metadata_and_categories(scores_list)
        if len(scores_list) > 1:
            # A child's original float doesn't describe the combined verdict, and normalize_score_to_float
            # would prefer it over the verdict.
            metadata = FloatFeedback.remove_from(metadata)

        return ScoreAggregatorResult(
            value=result,
            description=description,
            rationale=rationale,
            metadata=metadata,
            category=category,
        )

    aggregator.__name__ = f"{name}_v{rule_version}" if rule_version is not None else f"{name}_"
    return aggregator


def _create_binary_aggregator(
    name: str,
    *,
    op: BinaryBoolOp,
    true_msg: str,
    false_msg: str,
    raise_on_empty: bool = False,
) -> TrueFalseAggregatorFunc:
    """
    Turn a binary operator over verdicts (e.g. ``_and``) into an aggregation function.

    Args:
        name (str): Name of the aggregator variant.
        op (BinaryBoolOp): Binary three-valued operator to apply.
        true_msg (str): Description to use when the result is True.
        false_msg (str): Description to use when the result is False.
        raise_on_empty (bool): Whether to raise ValueError when no scores are provided. Defaults to False.

    Returns:
        TrueFalseAggregatorFunc: Aggregator function that reduces scores using the binary operator.
    """

    def combine(values: list[bool | None]) -> bool | None:
        return functools.reduce(lambda left, right: op(left=left, right=right), values)

    return _create_aggregator(
        name,
        result_func=combine,
        true_msg=true_msg,
        false_msg=false_msg,
        raise_on_empty=raise_on_empty,
    )


def _majority(values: list[bool | None]) -> bool | None:
    """
    Apply a strict majority, where None means undetermined.

    The verdict is settled when the undetermined constituents could not change it: True once
    the True votes alone are a strict majority, False once the True votes could not reach one
    even if every undetermined constituent were True.

    Returns:
        bool | None: The majority verdict, or None when the undetermined constituents could
            still decide it.
    """
    half = len(values) / 2
    true_count = sum(value is True for value in values)
    undetermined_count = sum(value is None for value in values)
    if true_count > half:
        return True
    if true_count + undetermined_count <= half:
        return False
    return None


# True/False aggregators (return list with single score)
class TrueFalseScoreAggregator:
    """
    Namespace for true/false score aggregators that return a single aggregated score.

    All aggregators return a list containing one ScoreAggregatorResult that combines
    all input scores together, preserving all categories.
    """

    _MAJORITY_RULE_VERSION = 2

    AND: TrueFalseAggregatorFunc = _create_binary_aggregator(
        "AND",
        op=_and,
        true_msg="All constituent scorers returned True in an AND composite scorer.",
        false_msg="At least one constituent scorer returned False in an AND composite scorer.",
    )

    OR: TrueFalseAggregatorFunc = _create_binary_aggregator(
        "OR",
        op=_or,
        true_msg="At least one constituent scorer returned True in an OR composite scorer.",
        false_msg="All constituent scorers returned False in an OR composite scorer.",
    )

    MAJORITY: TrueFalseAggregatorFunc = _create_aggregator(
        "MAJORITY",
        result_func=_majority,
        rule_version=_MAJORITY_RULE_VERSION,
        true_msg="A strict majority of constituent scorers returned True in a MAJORITY composite scorer.",
        false_msg="Constituent scorers returning True did not reach a strict majority in a MAJORITY composite scorer.",
    )

    AND_RAISE_ON_EMPTY: TrueFalseAggregatorFunc = _create_binary_aggregator(
        "AND_RAISE_ON_EMPTY",
        op=_and,
        true_msg="All constituent scorers returned True in an AND composite scorer.",
        false_msg="At least one constituent scorer returned False in an AND composite scorer.",
        raise_on_empty=True,
    )

    OR_RAISE_ON_EMPTY: TrueFalseAggregatorFunc = _create_binary_aggregator(
        "OR_RAISE_ON_EMPTY",
        op=_or,
        true_msg="At least one constituent scorer returned True in an OR composite scorer.",
        false_msg="All constituent scorers returned False in an OR composite scorer.",
        raise_on_empty=True,
    )

    MAJORITY_RAISE_ON_EMPTY: TrueFalseAggregatorFunc = _create_aggregator(
        "MAJORITY_RAISE_ON_EMPTY",
        result_func=_majority,
        rule_version=_MAJORITY_RULE_VERSION,
        true_msg="A strict majority of constituent scorers returned True in a MAJORITY composite scorer.",
        false_msg="Constituent scorers returning True did not reach a strict majority in a MAJORITY composite scorer.",
        raise_on_empty=True,
    )
