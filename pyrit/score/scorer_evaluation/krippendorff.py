# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
"""
Krippendorff's alpha for ordinal data.

This implementation follows the standard Krippendorff's alpha formulation and
is inspired by LightTag/simpledorff's clean decomposition of expected/observed
disagreement with a pluggable distance metric:
https://github.com/LightTag/simpledorff

The ordinal distance metric follows Krippendorff's specification.
"""

from __future__ import annotations

import numpy as np


def _validate_and_prepare_data(
    reliability_data: np.ndarray,
    *,
    level_of_measurement: str,
    missing: float | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Validate inputs and prepare data for reliability calculation.

    Args:
        reliability_data: Ratings array of shape (num_raters_or_trials, num_items).
        level_of_measurement: Level of measurement (must be "ordinal").
        missing: Sentinel value indicating missing ratings.

    Returns:
        tuple: (data, valid_mask, categories) where:
            - data: Float64 array of ratings
            - valid_mask: Boolean mask of non-missing values
            - categories: Sorted unique categories

    Raises:
        ValueError: If level_of_measurement is not "ordinal".
    """
    # Validate level of measurement
    if level_of_measurement != "ordinal":
        raise ValueError(f"Only 'ordinal' level of measurement is supported, got '{level_of_measurement}'")

    # Convert to float64 for numerical precision
    data = np.asarray(reliability_data, dtype=np.float64)

    # Handle missing value indicator
    if missing is None:
        missing = np.nan

    # Identify valid (non-missing) values. NaN is always missing, even when a
    # finite sentinel is configured; the sentinel is excluded only when set.
    valid_mask = ~np.isnan(data)
    if not np.isnan(missing):
        valid_mask &= data != missing

    # Get sorted unique categories
    valid_ratings = data[valid_mask]
    categories = np.unique(valid_ratings)

    return data, valid_mask, categories


def _compute_alpha_from_disagreements(
    observed_disagreement: float,
    *,
    expected_disagreement: float,
) -> float:
    """
    Compute Krippendorff's alpha from observed and expected disagreements.

    Args:
        observed_disagreement: Observed disagreement value.
        expected_disagreement: Expected disagreement value.

    Returns:
        float: Krippendorff's alpha value.
    """
    # Handle edge case where expected disagreement is zero
    if np.abs(expected_disagreement) < 1e-15:
        if np.abs(observed_disagreement) < 1e-15:
            return 1.0
        return np.nan

    # Krippendorff's alpha
    alpha_value = 1.0 - observed_disagreement / expected_disagreement

    # Clip tiny negative values due to rounding
    if -1e-10 < alpha_value < 0:
        alpha_value = 0.0

    return float(alpha_value)


def krippendorff_alpha(
    reliability_data: np.ndarray,  # shape: (num_raters_or_trials, num_items); dtype float
    level_of_measurement: str = "ordinal",
    missing: float | None = np.nan,
) -> float:
    """
    Compute Krippendorff's alpha inter-rater reliability for ordinal data.

    Computes inter-rater reliability for ordered categories, ignoring missing
    entries and supporting varying numbers of raters per item.

    Args:
        reliability_data (np.ndarray):
            Ratings array of shape (num_raters_or_trials, num_items). Each entry
            is a numeric rating on an ordered scale. Missing ratings should be
            represented by ``np.nan`` (default) or the value specified by
            ``missing``.
        level_of_measurement (str):
            Level of measurement. Must be ``"ordinal"``. Any other value will
            raise ``ValueError``.
        missing (float | None):
            Sentinel value indicating missing ratings. If ``None``, it is
            treated as ``np.nan``. Defaults to ``np.nan``.

    Returns:
        float: Krippendorff's alpha, where 1.0 indicates perfect agreement. The
            value can be below 0 when agreement is worse than chance. ``np.nan`` is
            returned when the statistic is undefined (e.g., fewer than two usable
            ratings, no item with two or more ratings to form a pairable
            coincidence, or zero expected disagreement with non-zero observed
            disagreement).

    Raises:
        ValueError: If ``level_of_measurement`` is not ``"ordinal"``.
    """
    # Validate and prepare data
    data, valid_mask, categories = _validate_and_prepare_data(
        reliability_data, level_of_measurement=level_of_measurement, missing=missing
    )

    # A rating only contributes to the ordinal marginals if it has a partner.
    counts_by_item = valid_mask.sum(axis=0)
    item_indices, rater_indices = np.nonzero(valid_mask.T & (counts_by_item >= 2)[:, None])
    total = len(item_indices)
    if total == 0:
        return np.nan

    indices = np.searchsorted(categories, data[rater_indices, item_indices])
    marginals = np.bincount(indices, minlength=len(categories))
    # Between two category midpoints lie half of each endpoint's count and
    # all intervening counts: their squared difference is the ordinal distance.
    midpoints = np.cumsum(marginals) - marginals / 2
    ranks = midpoints[indices] - total / 2

    # For m ratings, the sum of squared distances over unordered pairs equals
    # m times the sum of squared deviations from their mean. This gives both
    # disagreements without allocating a category-by-category matrix.
    rank_sums = np.bincount(item_indices, weights=ranks, minlength=len(counts_by_item))
    sizes = counts_by_item[item_indices]
    deviations = ranks - rank_sums[item_indices] / sizes
    observed = float(np.sum(deviations**2 * sizes / (sizes - 1)))
    expected = float(np.sum(ranks**2) * total / (total - 1))
    return _compute_alpha_from_disagreements(observed, expected_disagreement=expected)
