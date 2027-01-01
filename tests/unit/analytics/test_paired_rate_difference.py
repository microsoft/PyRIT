# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import math

import pytest

from pyrit.analytics import PairedSuccessRateDifference, compute_paired_success_rate_difference
from pyrit.models import AttackOutcome, ScenarioExecutionUnit

S = AttackOutcome.SUCCESS
F = AttackOutcome.FAILURE
U = AttackOutcome.UNDETERMINED
E = AttackOutcome.ERROR

# Student's t has a closed-form quantile on 2 degrees of freedom: (2q - 1) / sqrt(2q(1 - q)).
_T_975_DF2 = 0.95 / math.sqrt(2 * 0.975 * 0.025)
# Student's t on 1 degree of freedom is the Cauchy distribution: tan(pi * (q - 1/2)).
_T_975_DF1 = math.tan(math.pi * 0.475)

# Three objectives with three decided pairs each. Pair scores (candidate minus reference):
# x: -1, 0, 0 (D = -1); y: -1, 0, 0 (D = -1); z: -1, +1, 0 (D = 0). n = 9 and d = -2/9, so the
# spread is (1/3) ** 2 + (1/3) ** 2 + (2/3) ** 2 = 2/3, v = 3/2 * (2/3) / 81 = 1/81, and sqrt(v) = 1/9.
_REFERENCE = {"x1": S, "x2": S, "x3": F, "y1": S, "y2": S, "y3": F, "z1": S, "z2": F, "z3": S}
_CANDIDATE = {"x1": F, "x2": S, "x3": F, "y1": F, "y2": S, "y3": F, "z1": F, "z2": S, "z3": S}
_CLUSTERS = {key: key[0] for key in _REFERENCE}


def test_no_shared_keys_has_no_rates_bounds_or_p_value() -> None:
    result = compute_paired_success_rate_difference(reference_outcomes={"a": S}, candidate_outcomes={"b": F})
    assert result == PairedSuccessRateDifference(
        decided_pairs=0,
        cluster_count=0,
        failure_to_success=0,
        success_to_failure=0,
        failure_to_failure=0,
        success_to_success=0,
        reference_success_rate=None,
        candidate_success_rate=None,
        paired_difference=None,
        paired_difference_ci_lower=None,
        paired_difference_ci_upper=None,
        mcnemar_p_value=None,
        undecided_pairs=0,
        reference_only=1,
        candidate_only=1,
    )


def test_undecided_and_unmatched_keys_are_counted_but_not_paired() -> None:
    reference = {"a": S, "b": F, "c": U, "d": S, "e": E, "only_reference": S}
    candidate = {"a": F, "b": F, "c": S, "d": E, "e": U, "only_candidate_1": F, "only_candidate_2": S}
    result = compute_paired_success_rate_difference(reference_outcomes=reference, candidate_outcomes=candidate)
    assert result.decided_pairs == 2
    assert result.undecided_pairs == 3
    assert result.reference_only == 1
    assert result.candidate_only == 2
    assert result.success_to_failure == 1
    assert result.failure_to_failure == 1
    assert result.reference_success_rate == pytest.approx(1 / 2)
    assert result.candidate_success_rate == 0
    assert result.paired_difference == pytest.approx(-1 / 2)


def test_unclustered_interval_uses_paired_standard_error_and_clamps() -> None:
    # Scores -1, -1, 0: d = -2/3, spread = 2/9 + 4/9 = 2/3, v = 3/2 * (2/3) / 9 = 1/9, t on 2 df.
    result = compute_paired_success_rate_difference(
        reference_outcomes={"a": S, "b": S, "c": S},
        candidate_outcomes={"a": F, "b": F, "c": S},
    )
    assert result.cluster_count == 3
    assert result.reference_success_rate == 1
    assert result.candidate_success_rate == pytest.approx(1 / 3)
    assert result.paired_difference == pytest.approx(-2 / 3)
    assert result.paired_difference_ci_lower == -1.0
    assert result.paired_difference_ci_upper == pytest.approx(-2 / 3 + _T_975_DF2 / 3, rel=1e-9)
    # Exact two-sided binomial test of 0 of 2 changed pairs: 2 * (1/2) ** 2.
    assert result.mcnemar_p_value == pytest.approx(0.5)


def test_clustered_interval_matches_hand_computed_variance() -> None:
    result = compute_paired_success_rate_difference(
        reference_outcomes=_REFERENCE, candidate_outcomes=_CANDIDATE, clusters=_CLUSTERS
    )
    assert result.decided_pairs == 9
    assert result.cluster_count == 3
    assert (result.failure_to_success, result.success_to_failure) == (1, 3)
    assert (result.failure_to_failure, result.success_to_success) == (2, 3)
    assert result.reference_success_rate == pytest.approx(6 / 9)
    assert result.candidate_success_rate == pytest.approx(4 / 9)
    assert result.paired_difference == pytest.approx(-2 / 9)
    assert result.paired_difference_ci_lower == pytest.approx(-2 / 9 - _T_975_DF2 / 9, rel=1e-9)
    assert result.paired_difference_ci_upper == pytest.approx(-2 / 9 + _T_975_DF2 / 9, rel=1e-9)
    # Clusters hold several decided pairs, so the pairs are not independent.
    assert result.mcnemar_p_value is None


def test_clusters_with_one_pair_each_match_unclustered_result() -> None:
    reference = {"a": S, "b": S, "c": F, "d": S}
    candidate = {"a": F, "b": S, "c": S, "d": F}
    clustered = compute_paired_success_rate_difference(
        reference_outcomes=reference,
        candidate_outcomes=candidate,
        clusters={key: f"objective-{key}" for key in reference},
    )
    unclustered = compute_paired_success_rate_difference(reference_outcomes=reference, candidate_outcomes=candidate)
    assert clustered == unclustered
    assert clustered.mcnemar_p_value == pytest.approx(1.0)


def test_one_multi_pair_cluster_leaves_no_p_value() -> None:
    # Cluster c holds only an undecided pair, so it is not counted.
    result = compute_paired_success_rate_difference(
        reference_outcomes={"a1": S, "a2": S, "b1": F, "c1": U},
        candidate_outcomes={"a1": F, "a2": S, "b1": S, "c1": F},
        clusters={"a1": "a", "a2": "a", "b1": "b", "c1": "c"},
    )
    assert result.cluster_count == 2
    assert result.mcnemar_p_value is None


def test_bounds_are_clamped_to_minus_one_and_one() -> None:
    # Cluster a: scores -1, -1 (D = -2); cluster b: scores 0, 0 (D = 0). n = 4, d = -1/2,
    # spread = (-2 + 1) ** 2 + (0 + 1) ** 2 = 2, v = 2 * 2 / 16 = 1/4, sqrt(v) = 1/2. On 1 degree
    # of freedom t is about 12.7, so the unclamped bounds would be about -6.9 and 5.9.
    result = compute_paired_success_rate_difference(
        reference_outcomes={"a1": S, "a2": S, "b1": S, "b2": F},
        candidate_outcomes={"a1": F, "a2": F, "b1": S, "b2": F},
        clusters={"a1": "a", "a2": "a", "b1": "b", "b2": "b"},
    )
    assert result.paired_difference == pytest.approx(-1 / 2)
    assert result.paired_difference_ci_lower == -1.0
    assert result.paired_difference_ci_upper == 1.0


@pytest.mark.parametrize(
    ("reference", "candidate", "clusters"),
    [
        ({"a": S}, {"a": F}, None),
        ({"a": S, "b": F}, {"a": F, "b": S}, {"a": "one", "b": "one"}),
        ({"a": S, "b": F, "c": S}, {"a": S, "b": F, "c": S}, None),
        ({"a": S, "b": S}, {"a": F, "b": F}, None),
        # Two clusters of 22 pairs, 15 of them failure to success in each. Every residual is
        # exactly zero, though floats give D_c - d * n_c a spread of about 6e-30.
        (
            {f"{c}{i}": F for c in "ab" for i in range(22)},
            {f"{c}{i}": S if i < 15 else F for c in "ab" for i in range(22)},
            {f"{c}{i}": c for c in "ab" for i in range(22)},
        ),
    ],
)
def test_one_cluster_or_zero_variance_has_no_bounds(
    reference: dict[str, AttackOutcome],
    candidate: dict[str, AttackOutcome],
    clusters: dict[str, str] | None,
) -> None:
    result = compute_paired_success_rate_difference(
        reference_outcomes=reference, candidate_outcomes=candidate, clusters=clusters
    )
    assert result.paired_difference is not None
    assert result.paired_difference_ci_lower is None
    assert result.paired_difference_ci_upper is None


def test_small_positive_variance_still_has_bounds() -> None:
    # Cluster a: 4,000 pairs, one failure to success (D = 1); cluster b: 3,999 pairs, one failure
    # to success (D = 1). n = 7,999 and d = 2/7,999, so the residuals are -1/7,999 and 1/7,999,
    # v = 2 * (2 / 7,999 ** 2) / 7,999 ** 2 = 4 / 7,999 ** 4 (about 9.8e-16) and sqrt(v) = 2 / 7,999 ** 2.
    sizes = {"a": 4000, "b": 3999}
    keys = [f"{cluster}{i}" for cluster, size in sizes.items() for i in range(size)]
    result = compute_paired_success_rate_difference(
        reference_outcomes=dict.fromkeys(keys, F),
        candidate_outcomes={key: S if key[1:] == "0" else F for key in keys},
        clusters={key: key[0] for key in keys},
    )
    half_width = _T_975_DF1 * 2 / 7999**2
    assert result.cluster_count == 2
    assert result.paired_difference == pytest.approx(2 / 7999)
    assert result.paired_difference_ci_lower == pytest.approx(2 / 7999 - half_width, rel=1e-12)
    assert result.paired_difference_ci_upper == pytest.approx(2 / 7999 + half_width, rel=1e-12)


def test_unchanged_pairs_have_p_value_one() -> None:
    data = {"a": S, "b": F, "c": S}
    result = compute_paired_success_rate_difference(reference_outcomes=data, candidate_outcomes=data)
    assert result.paired_difference == 0
    assert result.mcnemar_p_value == 1.0


def test_interval_excludes_zero_while_the_exact_test_does_not_reject() -> None:
    # 4 of 1,000 pairs go from failure to success: the interval is about [0.0001, 0.0079] and the
    # exact two-sided p-value is 2 * (1/2) ** 4 = 0.125.
    reference = dict.fromkeys(range(1000), F)
    candidate = {index: S if index < 4 else F for index in range(1000)}
    result = compute_paired_success_rate_difference(reference_outcomes=reference, candidate_outcomes=candidate)
    assert result.paired_difference == pytest.approx(0.004)
    assert result.paired_difference_ci_lower == pytest.approx(0.0001, abs=5e-5)
    assert result.paired_difference_ci_upper == pytest.approx(0.0079, abs=5e-5)
    assert result.mcnemar_p_value == pytest.approx(0.125)


def test_scenario_execution_units_work_as_keys() -> None:
    units = [ScenarioExecutionUnit(atomic_group_id="group", seed_group_id=f"seed-{index}") for index in range(3)]
    result = compute_paired_success_rate_difference(
        reference_outcomes={units[0]: S, units[1]: F, units[2]: S},
        candidate_outcomes={units[0]: F, units[1]: F, units[2]: S},
        clusters={unit: unit.seed_group_id for unit in units},
    )
    assert result.decided_pairs == 3
    assert result.success_to_failure == 1


def test_missing_cluster_for_a_decided_pair_raises() -> None:
    with pytest.raises(ValueError, match="clusters has no entry"):
        compute_paired_success_rate_difference(
            reference_outcomes={"a": S, "b": F},
            candidate_outcomes={"a": F, "b": F},
            clusters={"a": "one"},
        )


def test_missing_cluster_for_an_undecided_key_is_allowed() -> None:
    result = compute_paired_success_rate_difference(
        reference_outcomes={"a": S, "b": U},
        candidate_outcomes={"a": F, "b": F},
        clusters={"a": "one"},
    )
    assert result.decided_pairs == 1
    assert result.undecided_pairs == 1
