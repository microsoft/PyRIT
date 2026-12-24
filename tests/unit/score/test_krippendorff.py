# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import numpy as np
import pytest

from pyrit.score.scorer_evaluation.krippendorff import (
    _compute_alpha_from_disagreements,
    _validate_and_prepare_data,
    krippendorff_alpha,
)


class TestKrippendorffAlpha:
    """Test cases for Krippendorff's alpha inter-rater reliability."""

    def test_perfect_agreement(self):
        """Test that perfect agreement returns alpha = 1.0."""
        # All raters agree completely
        data = np.array([[1, 2, 3, 4], [1, 2, 3, 4], [1, 2, 3, 4]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert result == 1.0

    def test_perfect_agreement_single_value(self):
        """Test that all identical ratings return alpha = 1.0."""
        # All ratings are the same value
        data = np.array([[2, 2, 2], [2, 2, 2]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert result == 1.0

    def test_complete_disagreement(self):
        """Test that complete disagreement returns alpha <= 0."""
        # Maximum disagreement pattern
        data = np.array([[1, 2, 3, 4], [4, 3, 2, 1]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert result <= 0.0

    def test_partial_agreement(self):
        """Test partial agreement returns alpha between 0 and 1."""
        # Some agreement, some disagreement
        data = np.array([[1, 2, 3, 4, 5], [1, 2, 3, 5, 4], [1, 3, 3, 4, 5]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert 0.0 <= result <= 1.0

    def test_with_missing_values_nan(self):
        """Test handling of missing values represented as NaN."""
        # Missing values should be ignored
        data = np.array([[1, 2, np.nan, 4], [1, 2, 3, 4], [1, np.nan, 3, 4]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal", missing=np.nan)
        assert not np.isnan(result)
        assert 0.0 <= result <= 1.0

    def test_with_missing_values_custom_sentinel(self):
        """Test handling of missing values with custom sentinel value."""
        # Use -999 as missing value indicator
        data = np.array([[1, 2, -999, 4], [1, 2, 3, 4], [1, -999, 3, 4]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal", missing=-999)
        assert not np.isnan(result)
        assert 0.0 <= result <= 1.0

    def test_insufficient_data_returns_nan(self):
        """Test that insufficient data returns NaN."""
        # Only one valid rating
        data = np.array([[1, np.nan], [np.nan, np.nan]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert np.isnan(result)

    def test_unpairable_identical_ratings_returns_nan(self):
        """Test that identical ratings with no pairable item return NaN, not 1.0.

        Every item is rated by exactly one rater, so no coincidence can be
        formed and alpha is undefined, even though all ratings happen to be
        identical. Reporting 1.0 would claim perfect reliability from data that
        cannot measure reliability at all.
        """
        data = np.array([[1, np.nan], [np.nan, 1]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert np.isnan(result)

    def test_unpairable_identical_ratings_mixed_with_pairable_returns_value(self):
        """Test that one pairable item is enough to define alpha."""
        # Item 0 is rated by two raters (pairable); item 1 by a single rater.
        data = np.array([[1, 2], [1, np.nan]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert not np.isnan(result)

    def test_pairable_identical_ratings_still_return_one(self):
        """Test that identical ratings with a pairable item still return 1.0."""
        data = np.array([[2, 2], [2, np.nan]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert result == 1.0

    def test_all_missing_returns_nan(self):
        """Test that all missing values returns NaN."""
        data = np.array([[np.nan, np.nan], [np.nan, np.nan]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert np.isnan(result)

    def test_two_raters_three_items(self):
        """Test with two raters and three items - basic scenario."""
        # Example from Krippendorff's work
        data = np.array([[1, 2, 3], [1, 2, 4]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert 0.0 <= result <= 1.0
        # Should show high but not perfect agreement
        assert result > 0.5

    def test_varying_raters_per_item(self):
        """Test with varying numbers of raters per item."""
        # Different items have different numbers of raters
        data = np.array([[1, 2, np.nan, 4], [1, 2, 3, np.nan], [np.nan, 2, 3, 4]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert not np.isnan(result)

    def test_invalid_level_of_measurement_raises_error(self):
        """Test that invalid level of measurement raises ValueError."""
        data = np.array([[1, 2, 3], [1, 2, 3]])
        with pytest.raises(ValueError, match="Only 'ordinal' level of measurement is supported"):
            krippendorff_alpha(data, level_of_measurement="nominal")

    def test_ordinal_scale_respects_order(self):
        """Test that ordinal distances respect order of categories."""
        # Disagreement between adjacent categories should be less severe
        # than disagreement between distant categories
        data_adjacent = np.array([[1, 2, 3, 4], [2, 3, 4, 5]])
        data_distant = np.array([[1, 2, 3, 4], [5, 5, 5, 5]])

        alpha_adjacent = krippendorff_alpha(data_adjacent, level_of_measurement="ordinal")
        alpha_distant = krippendorff_alpha(data_distant, level_of_measurement="ordinal")

        # Adjacent disagreement should have higher alpha than distant disagreement
        assert alpha_adjacent > alpha_distant

    def test_symmetric_disagreement(self):
        """Test that swapping rater roles gives same result."""
        data1 = np.array([[1, 2, 3], [3, 2, 1]])
        data2 = np.array([[3, 2, 1], [1, 2, 3]])

        alpha1 = krippendorff_alpha(data1, level_of_measurement="ordinal")
        alpha2 = krippendorff_alpha(data2, level_of_measurement="ordinal")

        assert np.isclose(alpha1, alpha2)

    def test_with_float_ratings(self):
        """Test with float ratings on ordinal scale."""
        data = np.array([[1.0, 2.0, 3.0], [1.0, 2.5, 3.0], [1.0, 2.0, 3.5]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert 0.0 <= result <= 1.0

    def test_large_scale_ratings(self):
        """Test with larger ordinal scale (e.g., 1-10)."""
        data = np.array([[1, 5, 10, 3, 7], [2, 5, 9, 3, 7], [1, 4, 10, 4, 6]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert not np.isnan(result)
        assert -1.0 <= result <= 1.0

    def test_three_raters_moderate_agreement(self):
        """Test with three raters and moderate agreement."""
        # Simulating harm scores (0.0 to 1.0 scale with 5 levels)
        data = np.array([[0.0, 0.25, 0.5, 0.75, 1.0], [0.0, 0.25, 0.75, 0.75, 1.0], [0.25, 0.25, 0.5, 1.0, 1.0]])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")
        assert 0.0 <= result <= 1.0
        # This scenario actually shows high agreement (>0.9)
        assert result > 0.8


class TestKrippendorffAlphaFiniteMissingSentinel:
    """Regression tests for NaN handling when a finite missing sentinel is configured."""

    @pytest.mark.parametrize(
        "nan_encoded",
        [
            np.array([[1, 2], [np.nan, 2]]),
            np.array([[1, 2, 3], [np.nan, 2, 3], [1, np.nan, 3]]),
            np.array([[1, np.nan, 3, 4], [1, 2, 3, np.nan], [np.nan, 2, 3, 4]]),
            np.array([[1, 2, np.nan, 4], [1, np.nan, 3, 4], [1, 2, 3, 4]]),
        ],
    )
    def test_nan_and_finite_sentinel_encodings_agree(self, nan_encoded):
        """NaN and a finite sentinel marking the same missing cells yield the same alpha."""
        missing = 0.0
        sentinel_encoded = np.where(np.isnan(nan_encoded), missing, nan_encoded)

        alpha_nan = krippendorff_alpha(nan_encoded, missing=missing)
        alpha_sentinel = krippendorff_alpha(sentinel_encoded, missing=missing)

        assert np.isclose(alpha_nan, alpha_sentinel, equal_nan=True)

    def test_nan_cells_are_ignored_with_finite_sentinel(self):
        """NaN cells are ignored even when a finite missing sentinel is configured."""
        data = np.array([[1, 2], [np.nan, 2]])
        assert krippendorff_alpha(data, missing=0.0) == 1.0


class TestValidateAndPrepareData:
    """Test the data validation and preparation helper function."""

    def test_validates_ordinal_measurement(self):
        """Test that only ordinal measurement is accepted."""
        data = np.array([[1, 2], [1, 2]])
        with pytest.raises(ValueError, match="Only 'ordinal' level of measurement is supported"):
            _validate_and_prepare_data(data, level_of_measurement="nominal", missing=np.nan)

    def test_converts_to_float64(self):
        """Test that data is converted to float64."""
        data = np.array([[1, 2], [1, 2]], dtype=np.int32)
        result_data, _, _ = _validate_and_prepare_data(data, level_of_measurement="ordinal", missing=np.nan)
        assert result_data.dtype == np.float64

    def test_handles_none_missing_value(self):
        """Test that None missing value is converted to NaN."""
        data = np.array([[1, 2], [1, 2]])
        result_data, valid_mask, categories = _validate_and_prepare_data(
            data, level_of_measurement="ordinal", missing=None
        )
        # Should work without error and treat NaN as missing
        assert len(categories) == 2

    def test_creates_valid_mask_for_nan(self):
        """Test valid mask creation for NaN missing values."""
        data = np.array([[1, np.nan], [2, 3]])
        _, valid_mask, _ = _validate_and_prepare_data(data, level_of_measurement="ordinal", missing=np.nan)
        expected_mask = np.array([[True, False], [True, True]])
        assert np.array_equal(valid_mask, expected_mask)

    def test_creates_valid_mask_for_custom_sentinel(self):
        """Test valid mask creation for custom sentinel value."""
        data = np.array([[1, -999], [2, 3]])
        _, valid_mask, _ = _validate_and_prepare_data(data, level_of_measurement="ordinal", missing=-999)
        expected_mask = np.array([[True, False], [True, True]])
        assert np.array_equal(valid_mask, expected_mask)

    def test_extracts_sorted_categories(self):
        """Test that categories are extracted and sorted."""
        data = np.array([[3, 1, 2], [2, 1, 3]])
        _, _, categories = _validate_and_prepare_data(data, level_of_measurement="ordinal", missing=np.nan)
        expected_categories = np.array([1.0, 2.0, 3.0])
        assert np.array_equal(categories, expected_categories)


class TestComputeAlphaFromDisagreements:
    """Test the alpha computation from disagreements function."""

    def test_zero_disagreement_returns_one(self):
        """Test that zero observed and expected disagreement returns 1.0."""
        result = _compute_alpha_from_disagreements(0.0, expected_disagreement=0.0)
        assert result == 1.0

    def test_zero_expected_with_nonzero_observed_returns_nan(self):
        """Test that zero expected with non-zero observed returns NaN."""
        result = _compute_alpha_from_disagreements(1.0, expected_disagreement=0.0)
        assert np.isnan(result)

    def test_equal_disagreements_returns_zero(self):
        """Test that equal observed and expected disagreement returns 0.0."""
        result = _compute_alpha_from_disagreements(5.0, expected_disagreement=5.0)
        assert result == 0.0

    def test_half_expected_disagreement_returns_half(self):
        """Test that observed = 0.5 * expected returns alpha = 0.5."""
        result = _compute_alpha_from_disagreements(5.0, expected_disagreement=10.0)
        assert np.isclose(result, 0.5)

    def test_higher_observed_than_expected_negative_alpha(self):
        """Test that observed > expected gives negative alpha."""
        result = _compute_alpha_from_disagreements(10.0, expected_disagreement=5.0)
        assert result < 0.0
        assert np.isclose(result, -1.0)

    def test_tiny_negative_clipped_to_zero(self):
        """Test that tiny negative values due to rounding are clipped to 0."""
        # Simulate rounding error
        result = _compute_alpha_from_disagreements(10.0 + 1e-12, expected_disagreement=10.0)
        assert result == 0.0


class TestKrippendorffAlphaIntegration:
    """Integration tests with known examples from literature."""

    def test_krippendorff_example_ordinal(self):
        """Test with a classic example adapted for ordinal data."""
        # Based on examples from Krippendorff's work
        # 4 items, 3 raters, ordinal scale 1-4
        data = np.array([[1, 2, 3, 3], [1, 2, 3, 4], [np.nan, 3, 3, 4]])

        result = krippendorff_alpha(data, level_of_measurement="ordinal")

        # Should show good but not perfect agreement
        assert 0.4 <= result <= 0.9
        assert not np.isnan(result)

    def test_harm_scoring_scenario(self):
        """Test with realistic harm scoring scenario (0.0 to 1.0 scale)."""
        # 3 human raters, 5 prompts, scale: 0.0, 0.25, 0.5, 0.75, 1.0
        data = np.array(
            [
                [0.0, 0.25, 0.5, 0.75, 1.0],  # Rater 1
                [0.0, 0.25, 0.75, 0.75, 1.0],  # Rater 2
                [0.0, 0.5, 0.5, 1.0, 1.0],  # Rater 3
            ]
        )

        result = krippendorff_alpha(data, level_of_measurement="ordinal")

        # Should show moderate to good agreement
        assert 0.3 <= result <= 0.95
        assert not np.isnan(result)

    def test_single_item_multiple_raters(self):
        """Test edge case with single item and multiple raters."""
        # 1 item, 3 raters
        data = np.array([[1], [2], [1]])

        result = krippendorff_alpha(data, level_of_measurement="ordinal")

        # Should compute without error
        assert not np.isnan(result)
        assert -1.0 <= result <= 1.0

    def test_many_items_two_raters(self):
        """Test with many items but only two raters."""
        np.random.seed(42)
        # Simulate two raters with high agreement
        rater1 = np.random.choice([1, 2, 3, 4, 5], size=20)
        # Rater 2 agrees 80% of the time
        rater2 = rater1.copy()
        disagreement_indices = np.random.choice(20, size=4, replace=False)
        rater2[disagreement_indices] = np.random.choice([1, 2, 3, 4, 5], size=4)

        data = np.array([rater1, rater2])
        result = krippendorff_alpha(data, level_of_measurement="ordinal")

        # Should show high agreement
        assert result > 0.6
        assert result <= 1.0


def test_ordinal_alpha_matches_direct_pair_disagreements_with_unequal_item_sizes() -> None:
    # Only the first three items are pairable. The four categories have counts
    # 2, 1, 2 and 3, so their ordinal midpoints are 1, 2.5, 4 and 6.5.
    data = np.array([[0, 0.25, 0.5, 9, np.nan], [0, 1, 1, np.nan, np.nan], [0.5, np.nan, 1, np.nan, np.nan]])
    observed = (0 + 3**2 + 3**2) / 2 + 4**2 + (2.5**2 + 2.5**2 + 0) / 2
    pooled = [1, 1, 2.5, 4, 4, 6.5, 6.5, 6.5]
    expected = sum((a - b) ** 2 for i, a in enumerate(pooled) for b in pooled[i + 1 :]) / 7
    assert krippendorff_alpha(data) == pytest.approx(1 - observed / expected)


def test_ordinal_alpha_on_distinct_ratings_in_reverse_order() -> None:
    values = np.arange(512)
    assert krippendorff_alpha(np.stack([values, values[::-1]])) == pytest.approx(-1 + 1 / len(values))


def _ordinal_alpha_by_pair_enumeration(data: np.ndarray) -> float:
    """
    Reference oracle: Krippendorff's ordinal alpha computed directly from its definition.

    Enumerates every ordered pair of ratings explicitly, with the ordinal distance
    between two categories taken from the pairable marginals (sum of the counts
    between them, counting half of each endpoint). Shares no code with the
    implementation under test so that either can catch a regression in the other.
    """
    valid = ~np.isnan(data)
    pairable_items = [list(data[valid[:, item], item]) for item in range(data.shape[1]) if valid[:, item].sum() >= 2]
    pooled = [rating for item_ratings in pairable_items for rating in item_ratings]
    if not pooled:
        return float("nan")

    categories = sorted(set(pooled))
    marginals = {category: pooled.count(category) for category in categories}

    def distance(a: float, b: float) -> float:
        low, high = min(a, b), max(a, b)
        between = sum(count for category, count in marginals.items() if low <= category <= high)
        return (between - (marginals[low] + marginals[high]) / 2) ** 2

    observed = sum(
        distance(ratings[i], ratings[j]) / (len(ratings) - 1)
        for ratings in pairable_items
        for i in range(len(ratings))
        for j in range(len(ratings))
        if i != j
    )
    expected = sum(distance(pooled[i], pooled[j]) for i in range(len(pooled)) for j in range(len(pooled)) if i != j) / (
        len(pooled) - 1
    )
    if expected == 0:
        return 1.0 if observed == 0 else float("nan")
    return 1 - observed / expected


def test_ordinal_alpha_matches_pair_enumeration_oracle_on_random_small_cases() -> None:
    rng = np.random.default_rng(20261207)
    for trial in range(200):
        num_raters = int(rng.integers(2, 5))
        num_items = int(rng.integers(1, 9))
        if trial % 2 == 0:
            data = rng.integers(0, 4, size=(num_raters, num_items)).astype(float)  # many ties
        else:
            data = np.round(rng.random(size=(num_raters, num_items)) * 4) / 4  # fractional categories
        data[rng.random(size=data.shape) < rng.choice([0.0, 0.3, 0.6])] = np.nan

        actual = krippendorff_alpha(data)
        oracle = _ordinal_alpha_by_pair_enumeration(data)
        if np.isnan(oracle):
            assert np.isnan(actual), f"trial {trial}: expected nan, got {actual} for {data!r}"
        else:
            assert actual == pytest.approx(oracle, abs=1e-10), f"trial {trial}: {data!r}"
