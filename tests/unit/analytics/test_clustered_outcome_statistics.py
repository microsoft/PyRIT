# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import math
import random

import pytest

from pyrit.analytics import ClusteredSuccessRateInterval, compute_clustered_success_rate_ci
from pyrit.analytics.clustered_outcome_statistics import compute_clustered_rate_interval
from pyrit.models import AttackOutcome
from pyrit.models.analytics import compute_wilson_ci

S = AttackOutcome.SUCCESS
F = AttackOutcome.FAILURE
U = AttackOutcome.UNDETERMINED
E = AttackOutcome.ERROR

# Clusters (successes, decided): (2, 3), (0, 2), (1, 4). n = 9, p = 1/3, so the spread is
# 1 + 4/9 + 1/9 = 14/9, v = 3/2 * (14/9) / 81 = 7/243, and n_eff = (2/9) / (7/243) = 54/7.
_HAND_CLUSTERS = {"a": [S, S, F], "b": [F, F], "c": [S, F, F, F]}
# Student's t has a closed-form quantile on 2 degrees of freedom: (2q - 1) / sqrt(2q(1 - q)).
_T_975_DF2 = 0.95 / math.sqrt(2 * 0.975 * 0.025)
# Student's t on 1 degree of freedom is the Cauchy distribution: tan(pi * (q - 1/2)).
_T_975_DF1 = math.tan(math.pi * 0.475)


def _half_rate_bounds(*, sample_size: float, critical_value: float) -> tuple[float, float]:
    # At a rate of 1/2 the Wilson bounds reduce to 1/2 -+ c / (2 * sqrt(n + c ** 2)).
    half_width = critical_value / (2 * math.sqrt(sample_size + critical_value**2))
    return 0.5 - half_width, 0.5 + half_width


def test_empty_input_has_no_rate_or_bounds() -> None:
    result = compute_clustered_success_rate_ci(outcomes_by_cluster={})
    assert result == ClusteredSuccessRateInterval(
        statistics=result.statistics,
        cluster_count=0,
        dropped_clusters=0,
        effective_sample_size=None,
        clustered_ci_lower=None,
        clustered_ci_upper=None,
    )
    assert result.statistics.success_rate is None
    assert result.statistics.total_results == 0


def test_clusters_without_decided_outcomes_are_dropped_and_reported() -> None:
    result = compute_clustered_success_rate_ci(outcomes_by_cluster={**_HAND_CLUSTERS, "d": [U, E], "e": []})
    expected = compute_clustered_success_rate_ci(outcomes_by_cluster=_HAND_CLUSTERS)
    assert result.cluster_count == 3
    assert result.dropped_clusters == 2
    assert result.effective_sample_size == expected.effective_sample_size
    assert result.clustered_ci_lower == expected.clustered_ci_lower
    assert result.clustered_ci_upper == expected.clustered_ci_upper


def test_only_undecided_outcomes_have_no_bounds_but_keep_counts() -> None:
    result = compute_clustered_success_rate_ci(outcomes_by_cluster={"a": [U, U], "b": [E]})
    assert result.cluster_count == 0
    assert result.dropped_clusters == 2
    assert result.effective_sample_size is None
    assert result.clustered_ci_lower is None
    assert result.clustered_ci_upper is None
    assert result.statistics.undetermined == 2
    assert result.statistics.errors == 1
    assert result.statistics.success_rate is None


@pytest.mark.parametrize(
    "outcomes_by_cluster",
    [
        {"a": [S]},
        {"a": [F]},
        {"a": [S], "b": [F], "c": [S]},
        {"a": [S], "b": [S], "c": [S], "d": [S]},
        {"a": [F], "b": [F, U, E], "c": [S, U], "d": [E]},
        {"a": [S, U, E], "b": [U]},
        {f"objective-{index}": [S if index % 3 == 0 else F] for index in range(25)},
    ],
)
def test_no_repeated_cluster_returns_exact_wilson_bounds(outcomes_by_cluster: dict[str, list[AttackOutcome]]) -> None:
    result = compute_clustered_success_rate_ci(outcomes_by_cluster=outcomes_by_cluster)
    statistics = result.statistics
    expected = compute_wilson_ci(successes=statistics.successes, total=statistics.total_decided)
    assert (result.clustered_ci_lower, result.clustered_ci_upper) == expected
    assert (result.clustered_ci_lower, result.clustered_ci_upper) == (
        statistics.success_rate_ci_lower,
        statistics.success_rate_ci_upper,
    )
    assert result.effective_sample_size == float(statistics.total_decided)


@pytest.mark.parametrize(
    "outcomes_by_cluster",
    [
        {"a": [S, F, S]},
        {"a": [S, S]},
        {"a": [S, F], "b": [U, E], "c": []},
    ],
)
def test_single_cluster_with_repeats_has_no_clustered_bounds(
    outcomes_by_cluster: dict[str, list[AttackOutcome]],
) -> None:
    result = compute_clustered_success_rate_ci(outcomes_by_cluster=outcomes_by_cluster)
    assert result.cluster_count == 1
    assert result.effective_sample_size is None
    assert result.clustered_ci_lower is None
    assert result.clustered_ci_upper is None
    assert result.statistics.success_rate_ci_lower is not None
    assert result.statistics.success_rate_ci_upper is not None


def test_hand_computed_variance_effective_sample_size_and_t_critical_value() -> None:
    result = compute_clustered_success_rate_ci(outcomes_by_cluster=_HAND_CLUSTERS)
    assert result.statistics.success_rate == pytest.approx(1 / 3)
    assert result.cluster_count == 3
    assert result.effective_sample_size == pytest.approx(54 / 7, rel=1e-12)
    # Wilson at p = 1/3, n = 54/7 and t = _T_975_DF2, computed separately from the exact n_eff.
    assert result.clustered_ci_lower == pytest.approx(0.03781995997307752, rel=1e-9)
    assert result.clustered_ci_upper == pytest.approx(0.8641353472894923, rel=1e-9)
    assert result.clustered_ci_lower < result.statistics.success_rate_ci_lower
    assert result.clustered_ci_upper > result.statistics.success_rate_ci_upper


def test_undecided_and_error_outcomes_are_excluded_but_visible_in_statistics() -> None:
    with_undecided = {
        "a": [S, U, S, E, F],
        "b": [F, E, F],
        "c": [U, S, F, F, F, U],
    }
    result = compute_clustered_success_rate_ci(outcomes_by_cluster=with_undecided)
    expected = compute_clustered_success_rate_ci(outcomes_by_cluster=_HAND_CLUSTERS)
    assert result.cluster_count == expected.cluster_count
    assert result.effective_sample_size == expected.effective_sample_size
    assert result.clustered_ci_lower == expected.clustered_ci_lower
    assert result.clustered_ci_upper == expected.clustered_ci_upper
    assert result.statistics.undetermined == 3
    assert result.statistics.errors == 2
    assert result.statistics.total_decided == 9
    assert result.statistics.total_results == 14
    assert result.statistics.decided_share == pytest.approx(9 / 14)
    assert result.statistics.success_rate_all == pytest.approx(3 / 14)


# At a rate of 0 the Wilson upper bound reduces to w / (1 + w), and at 1 the lower bound to
# 1 / (1 + w), where w = critical_value ** 2 / sample_size.
def test_all_failure_uses_decided_count_with_t_critical_value() -> None:
    result = compute_clustered_success_rate_ci(outcomes_by_cluster={"a": [F] * 2, "b": [F] * 3})
    weight = _T_975_DF1**2 / 5
    assert result.effective_sample_size == 5.0
    assert result.clustered_ci_lower == 0.0
    assert result.clustered_ci_upper == pytest.approx(weight / (1 + weight), rel=1e-9)
    assert result.clustered_ci_upper > result.statistics.success_rate_ci_upper


def test_all_success_uses_decided_count_with_t_critical_value() -> None:
    result = compute_clustered_success_rate_ci(outcomes_by_cluster={"a": [S] * 2, "b": [S] * 3})
    weight = _T_975_DF1**2 / 5
    assert result.effective_sample_size == 5.0
    assert result.clustered_ci_lower == pytest.approx(1 / (1 + weight), rel=1e-9)
    assert result.clustered_ci_upper == 1.0
    assert result.clustered_ci_lower < result.statistics.success_rate_ci_lower


def test_all_failure_lower_bound_is_pinned_to_zero() -> None:
    # Unpinned, the float Wilson formula gives a lower bound of 5.6e-17 here.
    result = compute_clustered_success_rate_ci(outcomes_by_cluster={"a": [F] * 3, "b": [F] * 4})
    assert result.clustered_ci_lower == 0.0


def test_all_success_upper_bound_is_pinned_to_one() -> None:
    # Unpinned, the float Wilson formula gives an upper bound of 0.9999999999999999 here.
    result = compute_clustered_success_rate_ci(outcomes_by_cluster={"a": [S] * 14, "b": [S] * 14})
    assert result.clustered_ci_upper == 1.0


@pytest.mark.parametrize("seed", range(20))
def test_clustered_bounds_contain_rate_and_independent_wilson_bounds(seed: int) -> None:
    rng = random.Random(seed)
    for _ in range(25):
        success_rates = [rng.choice([0.0, 1.0, rng.random(), rng.random() ** 6]) for _ in range(rng.randint(2, 30))]
        outcomes_by_cluster = {
            str(index): [S if rng.random() < rate else F for _ in range(rng.randint(1, rng.choice([2, 5, 20, 200])))]
            for index, rate in enumerate(success_rates)
        }
        result = compute_clustered_success_rate_ci(outcomes_by_cluster=outcomes_by_cluster)
        statistics = result.statistics
        assert result.clustered_ci_lower is not None
        assert result.clustered_ci_upper is not None
        assert 0.0 <= result.clustered_ci_lower <= statistics.success_rate <= result.clustered_ci_upper <= 1.0
        assert result.clustered_ci_lower <= statistics.success_rate_ci_lower + 1e-15
        assert result.clustered_ci_upper >= statistics.success_rate_ci_upper - 1e-15


def test_zero_variance_uses_decided_count() -> None:
    result = compute_clustered_success_rate_ci(outcomes_by_cluster={"a": [S, F], "b": [F, S]})
    assert result.effective_sample_size == 4.0
    expected_lower, expected_upper = _half_rate_bounds(sample_size=4.0, critical_value=_T_975_DF1)
    assert result.clustered_ci_lower == pytest.approx(expected_lower, rel=1e-9)
    assert result.clustered_ci_upper == pytest.approx(expected_upper, rel=1e-9)


def test_effective_sample_size_is_capped_at_decided_count() -> None:
    # Clusters (2, 4), (1, 3), (2, 3): p = 1/2, v = 3/2 * 0.5 / 100 = 0.0075, so p(1 - p) / v = 33.3 > 10.
    result = compute_clustered_success_rate_ci(outcomes_by_cluster={"a": [S, S, F, F], "b": [S, F, F], "c": [S, S, F]})
    assert result.effective_sample_size == 10.0
    expected_lower, expected_upper = _half_rate_bounds(sample_size=10.0, critical_value=_T_975_DF2)
    assert result.clustered_ci_lower == pytest.approx(expected_lower, rel=1e-9)
    assert result.clustered_ci_upper == pytest.approx(expected_upper, rel=1e-9)


def test_string_outcomes_match_enum_outcomes() -> None:
    as_strings = {name: [outcome.value for outcome in outcomes] for name, outcomes in _HAND_CLUSTERS.items()}
    assert compute_clustered_success_rate_ci(outcomes_by_cluster=as_strings) == compute_clustered_success_rate_ci(
        outcomes_by_cluster=_HAND_CLUSTERS
    )


def test_unsupported_outcome_raises() -> None:
    with pytest.raises(ValueError, match="unsupported attack outcome"):
        compute_clustered_success_rate_ci(outcomes_by_cluster={"a": [S, "bogus"]})


@pytest.mark.parametrize("confidence_level", [0.9, 0.95])
def test_rate_interval_uses_the_requested_level(confidence_level: float) -> None:
    # Two objectives that never agree: n_eff is 1, on 1 degree of freedom.
    critical_value = math.tan(math.pi * confidence_level / 2)
    size, lower, upper = compute_clustered_rate_interval(clusters=[(3, 3), (0, 3)], confidence_level=confidence_level)
    assert size == pytest.approx(1)
    assert (lower, upper) == pytest.approx(_half_rate_bounds(sample_size=1, critical_value=critical_value))
