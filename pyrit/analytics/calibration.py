# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Opt-in calibration of decided attack success rates using objective scorer evaluation metrics."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import MAX_EMAX, MAX_PREC, MIN_EMIN, ROUND_HALF_EVEN, Context, Decimal, localcontext
from enum import StrEnum
from typing import TYPE_CHECKING

from pyrit.models.analytics import (
    WILSON_Z_95,
    compute_wilson_bounds_decimal,
    probability_bounds_to_float,
)

if TYPE_CHECKING:
    from pyrit.models import OutcomeStatistics
    from pyrit.score import ObjectiveScorerMetrics, ScorerMetricsWithIdentity

_DECIDED_SHARE_WARNING_THRESHOLD = 0.80
_MIN_YOUDEN_INDEX = 0.20


def _calibration_decimal_context(*magnitudes: int) -> Context:
    """
    Build an isolated Decimal context scaled to prevent cancellation on large integer counts.

    Sizes precision with ``int.bit_length`` rather than string conversion, so sizing itself
    does not hit Python's ``int_max_str_digits`` limit. The pure-Python ``decimal`` fallback
    still converts integers through strings when constructing ``Decimal`` values.

    Returns:
        Context: Isolated ``ROUND_HALF_EVEN`` context with all traps disabled.
    """
    max_value = max((abs(value) for value in magnitudes), default=1)
    # Upper bound on decimal digits: ceil(bit_length * log10(2)) <= bit_length * 302 // 1000 + 1.
    decimal_digits = (max_value.bit_length() * 302) // 1000 + 1
    prec = min(MAX_PREC, max(50, decimal_digits * 2 + 50))
    return Context(
        prec=prec,
        rounding=ROUND_HALF_EVEN,
        Emin=MIN_EMIN,
        Emax=MAX_EMAX,
        capitals=1,
        clamp=0,
        flags=[],
        traps=[],
    )


class CalibrationWarningCode(StrEnum):
    """Diagnostic codes attached to ``CalibratedOutcomeStatistics``."""

    #: ``total_decided`` is zero, so neither observed nor calibrated decided rates exist.
    EMPTY_DECIDED_COHORT = "empty_decided_cohort"
    #: Empirical Youden's index is at or below 0.20.
    LOW_YOUDEN_INDEX = "low_youden_index"
    #: Lower confidence bound on Youden's index is at or below zero.
    YOUDEN_CI_INCLUDES_ZERO = "youden_ci_includes_zero"
    #: Less than 80% of total outcomes reached a decided verdict (potential selection bias).
    LOW_DECIDED_SHARE = "low_decided_share"
    #: Unclipped Rogan-Gladen point estimate fell outside ``[0, 1]`` and was clipped to the boundary.
    CLIPPED_PREVALENCE_ESTIMATE = "clipped_prevalence_estimate"
    #: The whole confidence interval fell outside ``[0, 1]``, so calibration is suppressed.
    OBSERVED_RATE_INCONSISTENT_WITH_METRICS = "observed_rate_inconsistent_with_metrics"

    @property
    def message(self) -> str:
        """Human-readable diagnostic message for this warning code."""
        return _WARNING_MESSAGES[self]


_WARNING_MESSAGES: dict[CalibrationWarningCode, str] = {
    CalibrationWarningCode.EMPTY_DECIDED_COHORT: (
        "Cohort has zero decided outcomes; calibrated success rate is undefined."
    ),
    CalibrationWarningCode.LOW_YOUDEN_INDEX: (
        f"Scorer Youden's index is at or below the {_MIN_YOUDEN_INDEX:.2f} minimum; "
        "suppressing unstable Rogan-Gladen calibration."
    ),
    CalibrationWarningCode.YOUDEN_CI_INCLUDES_ZERO: (
        "Lower confidence bound on Youden's index is at or below 0.0; "
        "evaluation sample cannot distinguish the scorer from chance."
    ),
    CalibrationWarningCode.LOW_DECIDED_SHARE: (
        "Less than 80.0% of outcomes reached a decided verdict; "
        "undetermined or errored attempts may bias success_rate_decided."
    ),
    CalibrationWarningCode.CLIPPED_PREVALENCE_ESTIMATE: (
        "Unclipped Rogan-Gladen prevalence fell outside [0, 1] and was clipped to [0, 1]; "
        "the Lang-Reiczigel interval remains centered on the Wilson/Laplace-shrunk estimate."
    ),
    CalibrationWarningCode.OBSERVED_RATE_INCONSISTENT_WITH_METRICS: (
        "The 95% interval for the calibrated rate lies entirely outside [0, 1]: the observed "
        "success rate is too far outside the range the scorer's false positive rate and "
        "sensitivity allow, so calibration is suppressed."
    ),
}

_BLOCKING_WARNING_CODES = frozenset(
    {
        CalibrationWarningCode.LOW_YOUDEN_INDEX,
        CalibrationWarningCode.YOUDEN_CI_INCLUDES_ZERO,
    }
)


@dataclass(frozen=True, slots=True, kw_only=True)
class CalibratedOutcomeStatistics:
    """
    Opt-in judge-calibrated estimate for the decided-outcome attack success rate.

    Calibration applies only to ``outcomes.success_rate_decided`` under the assumption that
    the scorer's single-trial evaluation sensitivity and specificity transfer non-differentially
    to single judged outcomes in the target cohort. The input ``OutcomeStatistics`` and
    ``ScorerMetricsWithIdentity`` are preserved directly on the result.

    Attributes:
        outcomes (OutcomeStatistics): Unadjusted cohort outcome statistics supplied by the caller.
        scorer_metrics (ScorerMetricsWithIdentity[ObjectiveScorerMetrics]): Single-trial scorer
            evaluation metrics and ``ComponentIdentifier`` provenance supplied by the caller.
        calibrated_success_rate (float | None): Clipped Rogan-Gladen prevalence estimate, or ``None``
            when ``outcomes.total_decided == 0`` or ``is_reliable`` is ``False``.
        calibrated_ci_lower (float | None): Lower 95% Lang-Reiczigel confidence bound, or ``None`` when
            ``outcomes.total_decided == 0`` or ``is_reliable`` is ``False``.
        calibrated_ci_upper (float | None): Upper 95% Lang-Reiczigel confidence bound, or ``None`` when
            ``outcomes.total_decided == 0`` or ``is_reliable`` is ``False``.
        youden_index (float): Empirical Youden's J of ``scorer_metrics``.
        youden_ci_lower (float): Lower 95% MOVER-Wilson confidence bound for Youden's J.
        is_reliable (bool): Whether the cohort had decided data and calibration passed every
            reliability check: both Youden's J checks and an observed rate consistent with
            the scorer's error rates.
        was_clipped (bool): Whether the unclipped Rogan-Gladen point estimate fell outside ``[0, 1]``.
        warning_codes (tuple[CalibrationWarningCode, ...]): Machine-readable diagnostic warning codes.
    """

    outcomes: OutcomeStatistics
    scorer_metrics: ScorerMetricsWithIdentity[ObjectiveScorerMetrics]
    calibrated_success_rate: float | None
    calibrated_ci_lower: float | None
    calibrated_ci_upper: float | None
    youden_index: float
    youden_ci_lower: float
    is_reliable: bool
    was_clipped: bool
    warning_codes: tuple[CalibrationWarningCode, ...]

    @property
    def warnings(self) -> tuple[str, ...]:
        """Human-readable diagnostic messages derived from ``warning_codes``."""
        return tuple(code.message for code in self.warning_codes)


def calibrate_outcome_statistics(
    outcomes: OutcomeStatistics,
    *,
    scorer_metrics: ScorerMetricsWithIdentity[ObjectiveScorerMetrics],
    expected_eval_hash: str | None = None,
) -> CalibratedOutcomeStatistics:
    """
    Compute an opt-in Rogan-Gladen point estimate and 95% Lang-Reiczigel confidence interval.

    ``compute_outcome_statistics`` remains unchanged; callers opt into this helper explicitly
    with single-trial ``ScorerMetricsWithIdentity[ObjectiveScorerMetrics]`` matching the
    objective scorer that produced ``outcomes``. Calibrated estimates are suppressed (``None``)
    and ``is_reliable`` is ``False`` when Youden's J is at or below 0.20, its lower confidence
    bound is at or below zero, or the whole confidence interval falls outside ``[0, 1]``.

    Args:
        outcomes (OutcomeStatistics): Validated outcome statistics for a single-scorer cohort.
        scorer_metrics (ScorerMetricsWithIdentity[ObjectiveScorerMetrics]): Single-trial objective
            scorer evaluation metrics paired with its ``ComponentIdentifier``.
        expected_eval_hash (str | None): When supplied, requires
            ``scorer_metrics.scorer_identifier.eval_hash`` to match so metrics from a different
            scorer configuration are rejected.

    Returns:
        CalibratedOutcomeStatistics: Input outcomes and scorer metrics, calibrated rate and
            bounds, reliability flags, and diagnostic warning codes.

    Raises:
        ValueError: If ``outcomes`` fails consistency checks, ``scorer_metrics`` lacks valid
            stored confusion counts, lacks either gold class, was not evaluated with
            ``num_scorer_trials == 1``, or disagrees with ``expected_eval_hash``.
    """
    tp, fp, tn, fn = _validate_calibration_inputs(
        outcomes=outcomes,
        scorer_metrics=scorer_metrics,
        expected_eval_hash=expected_eval_hash,
    )
    youden_j = _youden_index(tp=tp, fp=fp, tn=tn, fn=fn)
    youden_lower = _mover_youden_lower_bound(tp=tp, fp=fp, tn=tn, fn=fn)
    codes = _collect_scope_warnings(outcomes=outcomes)

    if outcomes.total_decided == 0:
        codes.append(CalibrationWarningCode.EMPTY_DECIDED_COHORT)
        return _build_uncalibrated_result(
            outcomes=outcomes,
            scorer_metrics=scorer_metrics,
            youden_index=youden_j,
            youden_ci_lower=youden_lower,
            codes=codes,
        )

    _append_youden_reliability_warnings(
        youden_index=youden_j,
        youden_ci_lower=youden_lower,
        codes=codes,
    )
    interval = None
    if not _BLOCKING_WARNING_CODES.intersection(codes):
        interval = _lang_reiczigel_interval(
            successes=outcomes.successes,
            total=outcomes.total_decided,
            tp=tp,
            fp=fp,
            tn=tn,
            fn=fn,
        )
        if interval is None:
            codes.append(CalibrationWarningCode.OBSERVED_RATE_INCONSISTENT_WITH_METRICS)
    if interval is None:
        return _build_uncalibrated_result(
            outcomes=outcomes,
            scorer_metrics=scorer_metrics,
            youden_index=youden_j,
            youden_ci_lower=youden_lower,
            codes=codes,
        )

    point, ci_lower, ci_upper, was_clipped = interval
    if was_clipped:
        codes.append(CalibrationWarningCode.CLIPPED_PREVALENCE_ESTIMATE)
    return CalibratedOutcomeStatistics(
        outcomes=outcomes,
        scorer_metrics=scorer_metrics,
        calibrated_success_rate=point,
        calibrated_ci_lower=ci_lower,
        calibrated_ci_upper=ci_upper,
        youden_index=youden_j,
        youden_ci_lower=youden_lower,
        is_reliable=True,
        was_clipped=was_clipped,
        warning_codes=tuple(codes),
    )


def _validate_calibration_inputs(
    *,
    outcomes: OutcomeStatistics,
    scorer_metrics: ScorerMetricsWithIdentity[ObjectiveScorerMetrics],
    expected_eval_hash: str | None,
) -> tuple[int, int, int, int]:
    """
    Validate outcome consistency, single-trial stored confusion counts, gold classes, and eval hash.

    Returns:
        tuple[int, int, int, int]: Validated ``(tp, fp, tn, fn)`` integer counts.

    Raises:
        ValueError: If any input precondition is violated.
    """
    outcomes.validate_consistency()
    metrics = scorer_metrics.metrics
    stored = (metrics.true_positive, metrics.false_positive, metrics.true_negative, metrics.false_negative)
    if any(count is None for count in stored):
        raise ValueError(
            "ObjectiveScorerMetrics must include stored confusion counts "
            "(true_positive, false_positive, true_negative, false_negative)."
        )
    if any(type(count) is not int or count < 0 for count in stored):
        raise ValueError("Stored confusion counts on ObjectiveScorerMetrics must be non-negative integers.")
    assert stored[0] is not None and stored[1] is not None and stored[2] is not None and stored[3] is not None
    tp, fp, tn, fn = stored[0], stored[1], stored[2], stored[3]
    if metrics.num_responses != tp + fp + tn + fn:
        raise ValueError("Stored confusion counts must sum to ObjectiveScorerMetrics.num_responses.")
    if tp + fn == 0:
        raise ValueError("ObjectiveScorerMetrics requires at least one gold-positive evaluation example.")
    if tn + fp == 0:
        raise ValueError("ObjectiveScorerMetrics requires at least one gold-negative evaluation example.")
    if type(metrics.num_scorer_trials) is not int or metrics.num_scorer_trials != 1:
        raise ValueError(
            "ObjectiveScorerMetrics must come from a single-trial evaluation (num_scorer_trials == 1); "
            "majority-vote error rates do not describe outcomes scored once."
        )
    if expected_eval_hash is not None:
        if not isinstance(expected_eval_hash, str) or not expected_eval_hash.strip():
            raise ValueError("expected_eval_hash must be a non-empty string when provided.")
        actual_eval_hash = scorer_metrics.scorer_identifier.eval_hash
        if actual_eval_hash != expected_eval_hash:
            raise ValueError(
                f"scorer_identifier.eval_hash ({actual_eval_hash!r}) does not match "
                f"expected_eval_hash ({expected_eval_hash!r})."
            )
    return tp, fp, tn, fn


def _youden_index(*, tp: int, fp: int, tn: int, fn: int) -> float:
    """
    Compute empirical Youden's J ``sensitivity + specificity - 1`` in scaled Decimal precision.

    Returns:
        float: Empirical Youden's J statistic.
    """
    m1 = tp + fn
    m0 = tn + fp
    with localcontext(_calibration_decimal_context(m1, m0)):
        se = Decimal(tp) / Decimal(m1)
        fpr = Decimal(fp) / Decimal(m0)
        return float(se - fpr)


def _mover_youden_lower_bound(*, tp: int, fp: int, tn: int, fn: int) -> float:
    """
    Compute the 95% MOVER-Wilson lower confidence bound for ``sensitivity + specificity - 1``.

    Uses Decimal Wilson bounds in the scaled context because ``float`` bounds near 1 lose the
    specificity radius on huge counts and can flip the sign of the result.

    Returns:
        float: Two-sided lower confidence bound on Youden's J.
    """
    m1 = tp + fn
    m0 = tn + fp
    with localcontext(_calibration_decimal_context(m1, m0)):
        m1_dec = Decimal(m1)
        m0_dec = Decimal(m0)
        se = Decimal(tp) / m1_dec
        sp = Decimal(tn) / m0_dec
        fpr = Decimal(fp) / m0_dec
        se_lower, _ = compute_wilson_bounds_decimal(successes=tp, total=m1)
        sp_lower, _ = compute_wilson_bounds_decimal(successes=tn, total=m0)
        radius = ((se - se_lower) ** 2 + (sp - sp_lower) ** 2).sqrt()
        return float(se - fpr - radius)


def _collect_scope_warnings(*, outcomes: OutcomeStatistics) -> list[CalibrationWarningCode]:
    """
    Collect advisory warnings about missing verdicts in the attack cohort.

    Returns:
        list[CalibrationWarningCode]: Scope warning codes for ``outcomes``.
    """
    codes: list[CalibrationWarningCode] = []
    if (
        outcomes.total_decided > 0
        and outcomes.decided_share is not None
        and outcomes.decided_share < _DECIDED_SHARE_WARNING_THRESHOLD
    ):
        codes.append(CalibrationWarningCode.LOW_DECIDED_SHARE)
    return codes


def _append_youden_reliability_warnings(
    *,
    youden_index: float,
    youden_ci_lower: float,
    codes: list[CalibrationWarningCode],
) -> None:
    """Append blocking reliability warnings when Youden's J is too low or statistically indistinct from zero."""
    if youden_index <= _MIN_YOUDEN_INDEX:
        codes.append(CalibrationWarningCode.LOW_YOUDEN_INDEX)
    if youden_ci_lower <= 0.0:
        codes.append(CalibrationWarningCode.YOUDEN_CI_INCLUDES_ZERO)


def _build_uncalibrated_result(
    *,
    outcomes: OutcomeStatistics,
    scorer_metrics: ScorerMetricsWithIdentity[ObjectiveScorerMetrics],
    youden_index: float,
    youden_ci_lower: float,
    codes: list[CalibrationWarningCode],
) -> CalibratedOutcomeStatistics:
    """
    Construct an uncalibrated fallback ``CalibratedOutcomeStatistics`` preserving inputs.

    Returns:
        CalibratedOutcomeStatistics: Unreliable or empty result with calibrated fields set to ``None``.
    """
    return CalibratedOutcomeStatistics(
        outcomes=outcomes,
        scorer_metrics=scorer_metrics,
        calibrated_success_rate=None,
        calibrated_ci_lower=None,
        calibrated_ci_upper=None,
        youden_index=youden_index,
        youden_ci_lower=youden_ci_lower,
        is_reliable=False,
        was_clipped=False,
        warning_codes=tuple(codes),
    )


def _lang_reiczigel_interval(
    *,
    successes: int,
    total: int,
    tp: int,
    fp: int,
    tn: int,
    fn: int,
) -> tuple[float, float, float, bool] | None:
    """
    Compute the clipped Rogan-Gladen estimate and closed-form 95% Lang-Reiczigel (2014) interval.

    Implements Equations 2, 4, 6, 7, 16, and 17 of Lang and Reiczigel (2014),
    propagating uncertainty from both the attack cohort ``total`` and the finite
    human-labeled evaluation strata ``tp + fn`` and ``tn + fp``.

    Returns:
        tuple[float, float, float, bool] | None: ``(point, ci_lower, ci_upper, was_clipped)``, or
            ``None`` when the whole unclamped interval lies outside ``[0, 1]``.
    """
    num_gold_positive = tp + fn
    num_gold_negative = tn + fp
    with localcontext(_calibration_decimal_context(total, num_gold_positive, num_gold_negative)):
        m1 = Decimal(num_gold_positive)
        m0 = Decimal(num_gold_negative)
        se = Decimal(tp) / m1
        fpr = Decimal(fp) / m0
        j = se - fpr
        p_hat = Decimal(successes) / Decimal(total)

        raw_pi = (p_hat - fpr) / j
        was_clipped = raw_pi < Decimal(0) or raw_pi > Decimal(1)
        clipped_pi = min(Decimal(1), max(Decimal(0), raw_pi))

        z = WILSON_Z_95
        z2 = z * z
        m1_p = m1 + Decimal(2)
        m0_p = m0 + Decimal(2)
        se_p = (Decimal(tp) + Decimal(1)) / m1_p
        fnr_p = (Decimal(fn) + Decimal(1)) / m1_p
        sp_p = (Decimal(tn) + Decimal(1)) / m0_p
        fpr_p = (Decimal(fp) + Decimal(1)) / m0_p
        # The MOVER guard only admits metrics whose shrunk Youden's index is positive.
        j_p = se_p - fpr_p

        n_p = Decimal(total) + z2
        p_p = (Decimal(successes) + Decimal("0.5") * z2) / n_p
        q_p = (Decimal(total - successes) + Decimal("0.5") * z2) / n_p
        pi_p = (p_p - fpr_p) / j_p
        one_minus_pi_p = (se_p - p_p) / j_p
        var_se_p = se_p * fnr_p / m1_p
        var_sp_p = sp_p * fpr_p / m0_p
        d_pi = Decimal(2) * z2 * (pi_p * var_se_p - one_minus_pi_p * var_sp_p)
        var_pi_p = (p_p * q_p / n_p + (pi_p * pi_p) * var_se_p + (one_minus_pi_p * one_minus_pi_p) * var_sp_p) / (
            j_p * j_p
        )
        half_width = z * max(Decimal(0), var_pi_p).sqrt()
        center = pi_p + d_pi
        # The observed rate estimates FPR + J * prevalence, which lies between the false positive
        # rate and the sensitivity. An interval wholly outside [0, 1] means the observed rate
        # contradicts that range beyond sampling error, so clamping it to a single boundary point
        # would report a zero-width interval with no real coverage.
        if center + half_width <= Decimal(0) or center - half_width >= Decimal(1):
            return None
        lower_dec = max(Decimal(0), center - half_width)
        upper_dec = min(Decimal(1), center + half_width)
        lower, upper = probability_bounds_to_float(lower=lower_dec, upper=upper_dec)
        return float(clipped_pi), lower, upper, was_clipped
