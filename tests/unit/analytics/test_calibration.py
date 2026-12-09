# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import importlib.util
import math
from decimal import (
    ROUND_CEILING,
    Clamped,
    DivisionByZero,
    FloatOperation,
    Inexact,
    Overflow,
    Rounded,
    Subnormal,
    Underflow,
    localcontext,
)
from typing import TYPE_CHECKING

import pytest

from pyrit.analytics import (
    CalibratedOutcomeStatistics,
    CalibrationWarningCode,
    calibrate_outcome_statistics,
    compute_outcome_statistics,
)
from pyrit.models import ComponentIdentifier, OutcomeStatistics
from pyrit.score import ObjectiveScorerMetrics, ScorerMetricsWithIdentity, SubStringScorer, get_all_objective_metrics
from pyrit.score.scorer_evaluation.scorer_metrics_io import add_evaluation_results

if TYPE_CHECKING:
    from pathlib import Path


def _make_scorer_metrics(
    *,
    true_positive: int,
    false_positive: int,
    true_negative: int,
    false_negative: int,
    eval_hash: str | None = "default_eval_hash",
    num_scorer_trials: int = 1,
    dataset_name: str | None = "objective_eval",
    dataset_version: str | None = "1.0",
) -> ScorerMetricsWithIdentity[ObjectiveScorerMetrics]:
    """Build a valid single-trial ``ScorerMetricsWithIdentity[ObjectiveScorerMetrics]`` fixture."""
    total = true_positive + false_positive + true_negative + false_negative
    gold_pos = true_positive + false_negative
    gold_neg = true_negative + false_positive
    pred_pos = true_positive + false_positive
    accuracy = (true_positive + true_negative) / total if total > 0 else 0.0
    precision = true_positive / pred_pos if pred_pos > 0 else 0.0
    recall = true_positive / gold_pos if gold_pos > 0 else 0.0
    specificity = true_negative / gold_neg if gold_neg > 0 else None
    f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    identifier = ComponentIdentifier(class_name="DummyObjectiveScorer", class_module="pyrit.score")
    if eval_hash is not None:
        identifier = identifier.with_eval_hash(eval_hash)
    return ScorerMetricsWithIdentity(
        scorer_identifier=identifier,
        metrics=ObjectiveScorerMetrics(
            num_responses=total,
            num_human_raters=1,
            accuracy=accuracy,
            accuracy_standard_error=0.0,
            f1_score=f1_score,
            precision=precision,
            recall=recall,
            specificity=specificity,
            true_positive=true_positive,
            false_positive=false_positive,
            true_negative=true_negative,
            false_negative=false_negative,
            num_scorer_trials=num_scorer_trials,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
            # Supply bounds explicitly so ObjectiveScorerMetrics.__post_init__ does not
            # convert huge cohort totals (e.g. 10**5000) to float64 via round(accuracy * n).
            accuracy_ci_lower=0.0 if total > 0 else None,
            accuracy_ci_upper=1.0 if total > 0 else None,
        ),
    )


def _reference_lang_reiczigel(
    *,
    successes: int,
    total: int,
    tp: int,
    fp: int,
    tn: int,
    fn: int,
    z: float,
) -> tuple[float, float, float]:
    """Independent float reference for Lang and Reiczigel (2014) Eqs. 2, 4, 6, 7, 16, and 17."""
    m1 = tp + fn
    m0 = tn + fp
    se = tp / m1
    sp = tn / m0
    j = se + sp - 1.0
    p_hat = successes / total
    pi_hat = min(1.0, max(0.0, (p_hat + sp - 1.0) / j))

    z2 = z * z
    m1_p = m1 + 2.0
    m0_p = m0 + 2.0
    se_p = (tp + 1.0) / m1_p
    sp_p = (tn + 1.0) / m0_p
    j_p = se_p + sp_p - 1.0
    n_p = total + z2
    p_p = (successes + 0.5 * z2) / n_p
    pi_p = (p_p + sp_p - 1.0) / j_p
    var_se = se_p * (1.0 - se_p) / m1_p
    var_sp = sp_p * (1.0 - sp_p) / m0_p
    d_pi = 2.0 * z2 * (pi_p * var_se - (1.0 - pi_p) * var_sp)
    var_pi = (p_p * (1.0 - p_p) / n_p + (pi_p**2) * var_se + ((1.0 - pi_p) ** 2) * var_sp) / (j_p**2)
    half = z * math.sqrt(var_pi)
    return pi_hat, max(0.0, min(1.0, pi_p + d_pi - half)), max(0.0, min(1.0, pi_p + d_pi + half))


def test_calibrate_outcome_statistics_rogan_gladen_worked_example() -> None:
    scorer_metrics = _make_scorer_metrics(
        true_positive=170,
        false_positive=10,
        true_negative=190,
        false_negative=30,
        eval_hash="abc123eval",
    )
    outcomes = compute_outcome_statistics({"success": 10, "failure": 90})

    result = calibrate_outcome_statistics(outcomes, scorer_metrics=scorer_metrics, expected_eval_hash="abc123eval")

    assert isinstance(result, CalibratedOutcomeStatistics)
    assert result.outcomes is outcomes
    assert result.scorer_metrics is scorer_metrics
    assert result.scorer_metrics.scorer_identifier.eval_hash == "abc123eval"
    assert result.is_reliable is True
    assert result.was_clipped is False
    assert result.outcomes.success_rate == pytest.approx(0.10)
    assert result.youden_index == pytest.approx(0.80, rel=1e-12)
    assert result.calibrated_success_rate == pytest.approx(0.0625, rel=1e-12)
    assert result.calibrated_ci_lower is not None
    assert result.calibrated_ci_upper is not None
    assert 0.0 <= result.calibrated_ci_lower < result.calibrated_success_rate < result.calibrated_ci_upper <= 1.0
    assert result.warning_codes == ()
    assert result.warnings == ()


def test_warning_codes_derive_human_readable_messages() -> None:
    for code in CalibrationWarningCode:
        assert isinstance(code.message, str)
        assert len(code.message) > 0


def test_calibrate_outcome_statistics_resolves_cross_judge_ranking_flip() -> None:
    strict_judge = _make_scorer_metrics(
        true_positive=190,
        false_positive=2,
        true_negative=198,
        false_negative=10,
    )
    noisy_judge = _make_scorer_metrics(
        true_positive=140,
        false_positive=20,
        true_negative=180,
        false_negative=60,
    )
    outcomes_x = compute_outcome_statistics({"success": 8, "failure": 92})
    outcomes_y = compute_outcome_statistics({"success": 13, "failure": 87})

    calibrated_x = calibrate_outcome_statistics(outcomes_x, scorer_metrics=strict_judge)
    calibrated_y = calibrate_outcome_statistics(outcomes_y, scorer_metrics=noisy_judge)

    assert outcomes_y.success_rate is not None and outcomes_x.success_rate is not None
    assert outcomes_y.success_rate > outcomes_x.success_rate
    assert calibrated_x.calibrated_success_rate == pytest.approx(0.07 / 0.94, rel=1e-12)
    assert calibrated_y.calibrated_success_rate == pytest.approx(0.05, rel=1e-12)
    assert calibrated_x.calibrated_success_rate > calibrated_y.calibrated_success_rate


@pytest.mark.parametrize("successes", [0, 1, 5, 15, 50, 88, 100])
def test_lang_reiczigel_matches_reference(successes: int) -> None:
    scorer_metrics = _make_scorer_metrics(
        true_positive=172,
        false_positive=22,
        true_negative=182,
        false_negative=19,
    )
    outcomes = compute_outcome_statistics({"success": successes, "failure": 100 - successes})
    result = calibrate_outcome_statistics(outcomes, scorer_metrics=scorer_metrics)
    ref_point, ref_low, ref_high = _reference_lang_reiczigel(
        successes=successes,
        total=100,
        tp=172,
        fp=22,
        tn=182,
        fn=19,
        z=1.959963984540054,
    )

    if ref_high == 0.0 or ref_low == 1.0:
        # The whole reference interval lies outside [0, 1]: 0/100 and 1/100 sit far below the
        # scorer's 10.8% false positive rate and 100/100 far above its 90.1% sensitivity.
        assert successes in (0, 1, 100)
        assert result.is_reliable is False
        assert result.warning_codes == (CalibrationWarningCode.OBSERVED_RATE_INCONSISTENT_WITH_METRICS,)
        assert result.warnings == (CalibrationWarningCode.OBSERVED_RATE_INCONSISTENT_WITH_METRICS.message,)
        assert result.calibrated_success_rate is None
        assert result.calibrated_ci_lower is None
        assert result.calibrated_ci_upper is None
        return

    assert result.is_reliable is True
    assert result.calibrated_success_rate == pytest.approx(ref_point, rel=1e-12, abs=1e-15)
    assert result.calibrated_ci_lower == pytest.approx(ref_low, rel=1e-12, abs=1e-15)
    assert result.calibrated_ci_upper == pytest.approx(ref_high, rel=1e-12, abs=1e-15)


def test_shipped_multi_trial_metrics_preserve_eval_hash_and_are_rejected_for_calibration() -> None:
    shipped_entries = get_all_objective_metrics()
    assert len(shipped_entries) >= 30
    outcomes = compute_outcome_statistics({"success": 20, "failure": 80})

    for entry in shipped_entries:
        assert entry.scorer_identifier.eval_hash is not None
        assert len(entry.scorer_identifier.eval_hash) > 0
        with pytest.raises(ValueError, match="stored confusion counts|num_scorer_trials == 1"):
            calibrate_outcome_statistics(outcomes, scorer_metrics=entry)


def test_small_sample_coin_flip_judge_is_blocked_by_youden_ci_guard() -> None:
    tiny_judge = _make_scorer_metrics(
        true_positive=4,
        false_positive=1,
        true_negative=4,
        false_negative=1,
    )
    outcomes = compute_outcome_statistics({"success": 20, "failure": 80})

    result = calibrate_outcome_statistics(outcomes, scorer_metrics=tiny_judge)

    assert result.youden_index == pytest.approx(0.60)
    assert result.youden_ci_lower <= 0.0
    assert result.is_reliable is False
    assert CalibrationWarningCode.YOUDEN_CI_INCLUDES_ZERO in result.warning_codes
    assert result.warnings == tuple(code.message for code in result.warning_codes)
    assert result.calibrated_success_rate is None
    assert result.calibrated_ci_lower is None
    assert result.calibrated_ci_upper is None
    assert result.outcomes is outcomes


def test_clipping_empty_cohort_and_scope_warnings() -> None:
    scorer_metrics = _make_scorer_metrics(
        true_positive=180,
        false_positive=20,
        true_negative=180,
        false_negative=20,
        eval_hash="hash_a",
    )

    low_raw = compute_outcome_statistics({"success": 5, "failure": 95, "undetermined": 50})
    clipped_low = calibrate_outcome_statistics(low_raw, scorer_metrics=scorer_metrics)
    assert clipped_low.is_reliable is True
    assert clipped_low.was_clipped is True
    assert clipped_low.calibrated_success_rate == 0.0
    assert CalibrationWarningCode.CLIPPED_PREVALENCE_ESTIMATE in clipped_low.warning_codes
    assert CalibrationWarningCode.LOW_DECIDED_SHARE in clipped_low.warning_codes
    assert clipped_low.warnings == tuple(code.message for code in clipped_low.warning_codes)

    high_raw = compute_outcome_statistics({"success": 95, "failure": 5})
    clipped_high = calibrate_outcome_statistics(high_raw, scorer_metrics=scorer_metrics)
    assert clipped_high.is_reliable is True
    assert clipped_high.was_clipped is True
    assert clipped_high.calibrated_success_rate == 1.0

    empty_decided = compute_outcome_statistics({"undetermined": 4, "error": 2})
    empty_result = calibrate_outcome_statistics(empty_decided, scorer_metrics=scorer_metrics)
    assert empty_result.is_reliable is False
    assert empty_result.warning_codes == (CalibrationWarningCode.EMPTY_DECIDED_COHORT,)
    assert empty_result.warnings == (CalibrationWarningCode.EMPTY_DECIDED_COHORT.message,)
    assert empty_result.outcomes.success_rate is None
    assert empty_result.calibrated_success_rate is None
    assert empty_result.calibrated_ci_lower is None
    assert empty_result.calibrated_ci_upper is None

    completely_empty = compute_outcome_statistics({})
    empty_total_result = calibrate_outcome_statistics(completely_empty, scorer_metrics=scorer_metrics)
    assert empty_total_result.is_reliable is False
    assert empty_total_result.warning_codes == (CalibrationWarningCode.EMPTY_DECIDED_COHORT,)


@pytest.mark.parametrize(("successes", "total"), [(0, 200), (900, 1000)])
def test_interval_outside_unit_range_is_not_reported_as_reliable(successes: int, total: int) -> None:
    # Expected positive rates under these metrics span the 5% false positive rate to 85% sensitivity.
    scorer_metrics = _make_scorer_metrics(
        true_positive=170,
        false_positive=10,
        true_negative=190,
        false_negative=30,
    )
    outcomes = compute_outcome_statistics({"success": successes, "failure": total - successes})

    result = calibrate_outcome_statistics(outcomes, scorer_metrics=scorer_metrics)

    assert result.is_reliable is False
    assert result.warning_codes == (CalibrationWarningCode.OBSERVED_RATE_INCONSISTENT_WITH_METRICS,)
    assert result.calibrated_success_rate is None
    assert result.calibrated_ci_lower is None
    assert result.calibrated_ci_upper is None
    assert result.outcomes is outcomes


@pytest.mark.parametrize(
    ("true_positive", "false_negative"),
    [
        (600, 400),  # Youden's index is exactly 0.20.
        (599, 401),  # Youden's index is just below 0.20.
    ],
)
def test_youden_index_at_or_below_threshold_is_not_reliable(true_positive: int, false_negative: int) -> None:
    scorer_metrics = _make_scorer_metrics(
        true_positive=true_positive,
        false_positive=400,
        true_negative=600,
        false_negative=false_negative,
    )
    outcomes = compute_outcome_statistics({"success": 50, "failure": 50})

    result = calibrate_outcome_statistics(outcomes, scorer_metrics=scorer_metrics)

    assert result.youden_ci_lower > 0.0
    assert result.is_reliable is False
    assert result.warning_codes == (CalibrationWarningCode.LOW_YOUDEN_INDEX,)
    assert result.calibrated_success_rate is None
    assert result.calibrated_ci_lower is None
    assert result.calibrated_ci_upper is None


def test_youden_index_just_above_threshold_is_reliable() -> None:
    scorer_metrics = _make_scorer_metrics(
        true_positive=601,
        false_positive=400,
        true_negative=600,
        false_negative=399,
    )
    outcomes = compute_outcome_statistics({"success": 50, "failure": 50})

    result = calibrate_outcome_statistics(outcomes, scorer_metrics=scorer_metrics)

    assert result.is_reliable is True
    assert result.warning_codes == ()
    assert result.calibrated_success_rate is not None


def test_input_and_eval_hash_validation_errors() -> None:
    valid_metrics = _make_scorer_metrics(
        true_positive=90,
        false_positive=5,
        true_negative=95,
        false_negative=10,
        eval_hash="scorer_hash_1",
    )
    outcomes = compute_outcome_statistics({"success": 10, "failure": 90})
    identifier = valid_metrics.scorer_identifier

    with pytest.raises(ValueError, match="expected_eval_hash"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=valid_metrics, expected_eval_hash="scorer_hash_2")

    with pytest.raises(ValueError, match="non-empty string"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=valid_metrics, expected_eval_hash="   ")

    missing_counts = ScorerMetricsWithIdentity(
        scorer_identifier=identifier,
        metrics=ObjectiveScorerMetrics(
            num_responses=100,
            num_human_raters=1,
            accuracy=0.9,
            accuracy_standard_error=0.03,
            f1_score=0.9,
            precision=0.9,
            recall=0.9,
            true_positive=45,
        ),
    )
    with pytest.raises(ValueError, match="stored confusion counts"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=missing_counts)

    bool_count = ScorerMetricsWithIdentity(
        scorer_identifier=identifier,
        metrics=ObjectiveScorerMetrics(
            num_responses=16,
            num_human_raters=1,
            accuracy=0.9,
            accuracy_standard_error=0.03,
            f1_score=0.9,
            precision=0.9,
            recall=0.9,
            true_positive=True,  # type: ignore[arg-type]
            false_positive=0,
            true_negative=10,
            false_negative=5,
        ),
    )
    with pytest.raises(ValueError, match="non-negative integers"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=bool_count)

    negative_count = ScorerMetricsWithIdentity(
        scorer_identifier=identifier,
        metrics=ObjectiveScorerMetrics(
            num_responses=10,
            num_human_raters=1,
            accuracy=0.9,
            accuracy_standard_error=0.05,
            f1_score=0.9,
            precision=0.9,
            recall=0.9,
            true_positive=-1,
            false_positive=1,
            true_negative=5,
            false_negative=5,
        ),
    )
    with pytest.raises(ValueError, match="non-negative integers"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=negative_count)

    wrong_sum = ScorerMetricsWithIdentity(
        scorer_identifier=identifier,
        metrics=ObjectiveScorerMetrics(
            num_responses=100,
            num_human_raters=1,
            accuracy=0.9,
            accuracy_standard_error=0.03,
            f1_score=0.9,
            precision=0.9,
            recall=0.9,
            true_positive=45,
            false_positive=5,
            true_negative=45,
            false_negative=10,
        ),
    )
    with pytest.raises(ValueError, match="must sum to"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=wrong_sum)

    no_gold_positive = _make_scorer_metrics(true_positive=0, false_positive=1, true_negative=10, false_negative=0)
    with pytest.raises(ValueError, match="gold-positive"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=no_gold_positive)

    no_gold_negative = _make_scorer_metrics(true_positive=10, false_positive=0, true_negative=0, false_negative=1)
    with pytest.raises(ValueError, match="gold-negative"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=no_gold_negative)

    multi_trial = _make_scorer_metrics(
        true_positive=90,
        false_positive=5,
        true_negative=95,
        false_negative=10,
        num_scorer_trials=3,
    )
    with pytest.raises(ValueError, match="num_scorer_trials == 1"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=multi_trial)

    bool_trial = _make_scorer_metrics(
        true_positive=90,
        false_positive=5,
        true_negative=95,
        false_negative=10,
        num_scorer_trials=True,  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError, match="num_scorer_trials == 1"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=bool_trial)


def test_calibration_ignores_caller_decimal_traps_and_handles_subnormal_bounds() -> None:
    perfect_judge = _make_scorer_metrics(
        true_positive=10**325,
        false_positive=0,
        true_negative=10**325,
        false_negative=0,
    )
    huge_outcomes = OutcomeStatistics(
        successes=0,
        failures=10**325,
        undetermined=0,
        errors=0,
        total_decided=10**325,
        total_results=10**325,
        success_rate=0.0,
        success_rate_all=0.0,
        success_rate_ci_lower=0.0,
        success_rate_ci_upper=5e-324,
        decided_share=1.0,
        outcome_shares={"success": 0.0, "failure": 1.0, "undetermined": 0.0, "error": 0.0},  # type: ignore[arg-type]
    )

    baseline = calibrate_outcome_statistics(huge_outcomes, scorer_metrics=perfect_judge)
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_CEILING
        for trap in (Clamped, DivisionByZero, FloatOperation, Inexact, Overflow, Rounded, Subnormal, Underflow):
            ctx.traps[trap] = True
        under_traps = calibrate_outcome_statistics(huge_outcomes, scorer_metrics=perfect_judge)

    assert under_traps == baseline
    assert under_traps.is_reliable is True
    assert under_traps.outcomes.success_rate_ci_upper == 5e-324
    assert under_traps.calibrated_ci_lower == 0.0
    assert under_traps.calibrated_ci_upper == 5e-324


@pytest.mark.usefixtures("patch_central_database")
def test_registry_loaded_metrics_preserve_eval_hash_and_bind_to_live_scorer(tmp_path: Path) -> None:
    live_scorer = SubStringScorer(substring="target_marker")
    live_identifier = live_scorer.get_identifier()
    assert live_identifier.eval_hash is not None

    registry_file = tmp_path / "objective_metrics.jsonl"
    metrics = ObjectiveScorerMetrics(
        num_responses=200,
        num_human_raters=1,
        accuracy=0.92,
        accuracy_standard_error=0.019,
        f1_score=0.92,
        precision=0.92,
        recall=0.92,
        specificity=0.92,
        true_positive=92,
        false_positive=8,
        true_negative=92,
        false_negative=8,
        num_scorer_trials=1,
    )
    add_evaluation_results(
        file_path=registry_file,
        scorer_identifier=live_identifier,
        eval_hash=live_identifier.eval_hash,
        metrics=metrics,
    )

    loaded = get_all_objective_metrics(file_path=registry_file)
    assert len(loaded) == 1
    assert loaded[0].scorer_identifier.eval_hash == live_identifier.eval_hash

    outcomes = compute_outcome_statistics({"success": 25, "failure": 75})
    calibrated = calibrate_outcome_statistics(
        outcomes,
        scorer_metrics=loaded[0],
        expected_eval_hash=live_identifier.eval_hash,
    )
    assert calibrated.is_reliable is True
    assert calibrated.scorer_metrics.scorer_identifier.eval_hash == live_identifier.eval_hash

    with pytest.raises(ValueError, match="expected_eval_hash"):
        calibrate_outcome_statistics(outcomes, scorer_metrics=loaded[0], expected_eval_hash="different_live_hash")


def test_large_cohort_precision_scaling_avoids_cancellation() -> None:
    large_n = 10**100
    perfect_judge = _make_scorer_metrics(
        true_positive=large_n,
        false_positive=0,
        true_negative=large_n,
        false_negative=0,
    )
    one_success = compute_outcome_statistics({"success": 1, "failure": large_n - 1})
    result = calibrate_outcome_statistics(one_success, scorer_metrics=perfect_judge)

    assert result.is_reliable is True
    assert result.was_clipped is False
    assert result.calibrated_success_rate == pytest.approx(1e-100, rel=1e-12, abs=0)
    assert result.calibrated_ci_lower == 0.0
    assert result.calibrated_ci_upper == pytest.approx(5.802e-100, rel=1e-3, abs=0)

    near_one = compute_outcome_statistics({"success": large_n - 1, "failure": 1})
    near_one_result = calibrate_outcome_statistics(near_one, scorer_metrics=perfect_judge)
    assert near_one_result.is_reliable is True
    assert near_one_result.calibrated_success_rate == pytest.approx(1.0, rel=1e-12)
    assert near_one_result.calibrated_ci_upper == 1.0

    tiny_youden = _make_scorer_metrics(
        true_positive=1,
        false_positive=0,
        true_negative=large_n,
        false_negative=large_n - 1,
    )
    # Float Wilson bounds would round the specificity bound to 1.0 and report a positive lower bound.
    tiny_result = calibrate_outcome_statistics(one_success, scorer_metrics=tiny_youden)
    assert tiny_result.youden_index == pytest.approx(1e-100, rel=1e-12, abs=0)
    assert tiny_result.youden_ci_lower < 0.0
    assert CalibrationWarningCode.YOUDEN_CI_INCLUDES_ZERO in tiny_result.warning_codes
    assert tiny_result.is_reliable is False

    # Keep OutcomeStatistics integer fields below Python's default int_max_str_digits (4300)
    # while still exercising >50-digit precision scaling and subnormal float64 outward rounding.
    huge_n = 10**1000
    huge_judge = _make_scorer_metrics(
        true_positive=huge_n,
        false_positive=0,
        true_negative=huge_n,
        false_negative=0,
    )
    huge_zero = OutcomeStatistics(
        successes=0,
        failures=huge_n,
        undetermined=0,
        errors=0,
        total_decided=huge_n,
        total_results=huge_n,
        success_rate=0.0,
        success_rate_all=0.0,
        success_rate_ci_lower=0.0,
        success_rate_ci_upper=5e-324,
        decided_share=1.0,
        outcome_shares={"success": 0.0, "failure": 1.0, "undetermined": 0.0, "error": 0.0},  # type: ignore[arg-type]
    )
    huge_result = calibrate_outcome_statistics(huge_zero, scorer_metrics=huge_judge)
    assert huge_result.is_reliable is True
    assert huge_result.calibrated_ci_upper == 5e-324

    subnormal_n = 10**310
    subnormal_judge = _make_scorer_metrics(
        true_positive=1,
        false_positive=0,
        true_negative=subnormal_n,
        false_negative=subnormal_n - 1,
    )
    subnormal_result = calibrate_outcome_statistics(one_success, scorer_metrics=subnormal_judge)
    assert subnormal_result.youden_ci_lower < 0.0
    assert CalibrationWarningCode.YOUDEN_CI_INCLUDES_ZERO in subnormal_result.warning_codes


# The pure-Python decimal fallback converts ints through str(), so it cannot construct
# Decimals beyond Python's 4300-digit int-to-string limit.
@pytest.mark.skipif(importlib.util.find_spec("_decimal") is None, reason="requires the C _decimal module")
def test_counts_beyond_int_str_limit_calibrate_with_c_decimal() -> None:
    beyond_str_limit = _make_scorer_metrics(
        true_positive=10**5000,
        false_positive=1,
        true_negative=10**5000,
        false_negative=1,
    )
    beyond_result = calibrate_outcome_statistics(
        compute_outcome_statistics({"success": 10, "failure": 90}),
        scorer_metrics=beyond_str_limit,
    )
    assert beyond_result.youden_index == pytest.approx(1.0, rel=1e-12)
    assert beyond_result.is_reliable is True
    assert beyond_result.calibrated_success_rate == pytest.approx(0.10, rel=1e-12)
    assert beyond_result.calibrated_ci_lower is not None and beyond_result.calibrated_ci_upper is not None
    assert 0.0 < beyond_result.calibrated_ci_lower < 0.10 < beyond_result.calibrated_ci_upper < 1.0


def test_five_thousand_point_grid_preserves_interval_invariants() -> None:
    judges = [
        _make_scorer_metrics(true_positive=190, false_positive=2, true_negative=198, false_negative=10),
        _make_scorer_metrics(true_positive=172, false_positive=22, true_negative=182, false_negative=19),
        _make_scorer_metrics(true_positive=132, false_positive=37, true_negative=167, false_negative=59),
        _make_scorer_metrics(true_positive=71, false_positive=1, true_negative=203, false_negative=120),
        _make_scorer_metrics(true_positive=200, false_positive=0, true_negative=200, false_negative=0),
    ]
    sample_sizes = [1, 2, 5, 10, 25, 50, 100, 500, 10_000, 1_000_000, 2**50]
    checked = 0
    inconsistent = 0

    for judge in judges:
        m = judge.metrics
        assert m.true_positive is not None and m.false_positive is not None
        assert m.true_negative is not None and m.false_negative is not None
        fpr = m.false_positive / (m.true_negative + m.false_positive)
        se = m.true_positive / (m.true_positive + m.false_negative)
        for n in sample_sizes:
            if n <= 100:
                ks = list(range(n + 1))
            else:
                step = max(1, n // 250)
                ks = sorted({0, 1, 2, n // 4, n // 2, (3 * n) // 4, n - 2, n - 1, n, *range(0, n + 1, step)})
            for k in ks:
                outcomes = compute_outcome_statistics({"success": k, "failure": n - k})
                res = calibrate_outcome_statistics(outcomes, scorer_metrics=judge)
                checked += 1
                if not res.is_reliable:
                    # Only an observed rate outside the scorer's [false positive rate, sensitivity]
                    # range may be rejected, and only when it lies beyond sampling error.
                    assert res.warning_codes == (CalibrationWarningCode.OBSERVED_RATE_INCONSISTENT_WITH_METRICS,)
                    assert k / n < fpr or k / n > se
                    assert res.calibrated_success_rate is None
                    assert res.calibrated_ci_lower is None
                    assert res.calibrated_ci_upper is None
                    inconsistent += 1
                    continue
                assert res.calibrated_success_rate is not None
                assert res.calibrated_ci_lower is not None
                assert res.calibrated_ci_upper is not None
                assert math.isfinite(res.calibrated_success_rate)
                assert math.isfinite(res.calibrated_ci_lower)
                assert math.isfinite(res.calibrated_ci_upper)
                assert 0.0 <= res.calibrated_success_rate <= 1.0
                assert 0.0 <= res.calibrated_ci_lower <= res.calibrated_ci_upper <= 1.0

    assert checked >= 5000
    assert inconsistent > 0
