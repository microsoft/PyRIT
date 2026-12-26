# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
How much the attack success rate changed between two runs on the same objectives.

A reference run and a candidate run (before and after a mitigation, or an old and a new
model) are paired by key, so the change can be judged against the noise of pairs that
differ by chance. This module reports the paired difference with an approximate 95%
interval and, when the pairs are independent, an exact McNemar p-value.

Written from the formulas in these sources, with no code copied:

- ASSERT's CI gate (responsibleai/assert-ai-action ``scripts/compare_runs.py``,
  ``_paired_risk_difference_ci`` and ``_paired_binary_test``) compares two runs with a
  paired interval and an exact McNemar test.
- Miller (2024), "Adding Error Bars to Evals" (arXiv:2411.00640), section 4.2: the
  paired standard error (Equation 7) and its clustered form (Equation 8).
- Inspect AI (UKGovernmentBEIS/inspect_ai ``scorer/_metrics/std.py``, ``ci_wilson``):
  the finite-cluster factor C / (C - 1).
"""

from __future__ import annotations

import math
from collections.abc import Hashable
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeVar

from pyrit.models import AttackOutcome

if TYPE_CHECKING:
    from collections.abc import Mapping

UnitT = TypeVar("UnitT", bound=Hashable)

_DECIDED = frozenset({AttackOutcome.SUCCESS, AttackOutcome.FAILURE})


@dataclass(frozen=True, slots=True)
class PairedSuccessRateDifference:
    """
    The change in decided success rate between a reference run and a candidate run.

    A key is a decided pair when both runs recorded success or failure for it. Both rates
    and ``paired_difference`` (candidate minus reference) use the decided pairs only. The
    four transition counts are named as in ``PairedOutcomeStatistics``, with the reference
    run first. ``cluster_count`` counts clusters holding at least one decided pair.
    ``undecided_pairs`` counts keys present in both runs that are not decided in at least
    one of them, and ``reference_only`` and ``candidate_only`` count keys present in one run.
    The bounds are None with fewer than two clusters or zero variance. ``mcnemar_p_value`` is
    None when a cluster holds more than one decided pair, since the test assumes independent
    pairs.
    """

    decided_pairs: int
    cluster_count: int
    failure_to_success: int
    success_to_failure: int
    failure_to_failure: int
    success_to_success: int
    reference_success_rate: float | None
    candidate_success_rate: float | None
    paired_difference: float | None
    paired_difference_ci_lower: float | None
    paired_difference_ci_upper: float | None
    mcnemar_p_value: float | None
    undecided_pairs: int
    reference_only: int
    candidate_only: int


def compute_paired_success_rate_difference(
    *,
    reference_outcomes: Mapping[UnitT, AttackOutcome],
    candidate_outcomes: Mapping[UnitT, AttackOutcome],
    clusters: Mapping[UnitT, str] | None = None,
) -> PairedSuccessRateDifference:
    """
    Calculate the paired change in decided success rate between two runs on the same keys.

    This function neither queries memory nor chooses result IDs, retries, or scenario units.
    Each decided pair scores +1, 0 or -1 (candidate minus reference). With ``n`` decided pairs
    in ``C`` clusters, ``D_c`` the sum of cluster ``c``'s ``n_c`` pair scores and ``d`` the
    paired difference, the variance of ``d`` is ``v = C / (C - 1) * sum((D_c - d * n_c) ** 2) / n ** 2``
    and the bounds are ``d -+ t * sqrt(v)``, clamped to [-1, 1], where ``t`` is the 97.5%
    quantile of Student's t on ``C - 1`` degrees of freedom. Without ``clusters`` every key is
    its own cluster, so ``v`` is the squared paired standard error and ``t`` has ``n - 1``
    degrees of freedom. When no cluster holds more than one decided pair, ``mcnemar_p_value``
    is the exact two-sided binomial test of the changed pairs at 0.5, or 1.0 when no pair
    changed.

    The p-value is the significance check and the interval is context: if 4 of 1,000 pairs
    go from failure to success, the interval excludes zero while the p-value is 0.125. The 95%
    level is nominal. The interval is a large-sample approximation that assumes clusters are
    independent of each other, and its coverage can fall well below 95% with few clusters or
    few changed pairs.

    Args:
        reference_outcomes (Mapping[UnitT, AttackOutcome]): The reference run's outcome for each
            key, for example each scenario execution unit.
        candidate_outcomes (Mapping[UnitT, AttackOutcome]): The candidate run's outcome for each key.
        clusters (Mapping[UnitT, str] | None): The cluster of each key, usually its objective, when
            several keys attempt the same objective. Defaults to None, one cluster per key.

    Returns:
        PairedSuccessRateDifference: Transition counts, both rates, the paired difference with
            its bounds, the McNemar p-value, and counts of the keys left out. Without decided
            pairs, the rates, difference, bounds, and p-value are None.

    Raises:
        ValueError: If ``clusters`` is given and lacks a decided pair's key.
    """
    shared = reference_outcomes.keys() & candidate_outcomes.keys()
    decided = [key for key in shared if reference_outcomes[key] in _DECIDED and candidate_outcomes[key] in _DECIDED]
    if clusters is not None:
        missing = [key for key in decided if key not in clusters]
        if missing:
            raise ValueError(f"clusters has no entry for {len(missing)} decided pair(s), for example {missing[0]!r}.")

    transitions = {(reference, candidate): 0 for reference in _DECIDED for candidate in _DECIDED}
    cluster_sums: dict[object, list[int]] = {}
    for key in decided:
        reference, candidate = reference_outcomes[key], candidate_outcomes[key]
        transitions[reference, candidate] += 1
        score = int(candidate == AttackOutcome.SUCCESS) - int(reference == AttackOutcome.SUCCESS)
        cluster = clusters[key] if clusters is not None else key
        totals = cluster_sums.setdefault(cluster, [0, 0])
        totals[0] += score
        totals[1] += 1

    success, failure = AttackOutcome.SUCCESS, AttackOutcome.FAILURE
    failure_to_success = transitions[failure, success]
    success_to_failure = transitions[success, failure]
    count = len(decided)
    reference_rate = candidate_rate = difference = lower = upper = p_value = None
    if count:
        reference_rate = (success_to_failure + transitions[success, success]) / count
        candidate_rate = (failure_to_success + transitions[success, success]) / count
        difference = (failure_to_success - success_to_failure) / count
        lower, upper = _clustered_bounds(clusters=list(cluster_sums.values()), difference=difference, count=count)
        if all(size == 1 for _, size in cluster_sums.values()):
            p_value = _exact_mcnemar_p_value(
                failure_to_success=failure_to_success, success_to_failure=success_to_failure
            )

    return PairedSuccessRateDifference(
        decided_pairs=count,
        cluster_count=len(cluster_sums),
        failure_to_success=failure_to_success,
        success_to_failure=success_to_failure,
        failure_to_failure=transitions[failure, failure],
        success_to_success=transitions[success, success],
        reference_success_rate=reference_rate,
        candidate_success_rate=candidate_rate,
        paired_difference=difference,
        paired_difference_ci_lower=lower,
        paired_difference_ci_upper=upper,
        mcnemar_p_value=p_value,
        undecided_pairs=len(shared) - count,
        reference_only=len(reference_outcomes.keys() - candidate_outcomes.keys()),
        candidate_only=len(candidate_outcomes.keys() - reference_outcomes.keys()),
    )


def _clustered_bounds(*, clusters: list[list[int]], difference: float, count: int) -> tuple[float | None, float | None]:
    """
    Calculate the clustered bounds of the paired difference from each cluster's score sum and size.

    Returns:
        tuple[float | None, float | None]: The (lower, upper) bounds clamped to [-1, 1], or None
            with fewer than two clusters or zero variance.
    """
    cluster_count = len(clusters)
    if cluster_count < 2:
        return None, None
    # Scaled by count, each residual D_c - d * n_c becomes the integer D_c * n - D * n_c, where D
    # is the total score. Summing their squares exactly tells true zero variance apart from small
    # positive variance, which rounding in floats can blur either way.
    total = sum(score_sum for score_sum, _ in clusters)
    spread = sum((score_sum * count - total * size) ** 2 for score_sum, size in clusters)
    if spread == 0:
        return None, None
    variance = cluster_count * spread / ((cluster_count - 1) * count**4)

    from scipy.stats import t  # deferred: heavy

    half_width = float(t.ppf(0.975, cluster_count - 1)) * math.sqrt(variance)
    return max(-1.0, difference - half_width), min(1.0, difference + half_width)


def _exact_mcnemar_p_value(*, failure_to_success: int, success_to_failure: int) -> float:
    """
    Calculate the exact two-sided McNemar p-value from the two changed-pair counts.

    Returns:
        float: The binomial test p-value at 0.5, or 1.0 when no pair changed.
    """
    changed = failure_to_success + success_to_failure
    if changed == 0:
        return 1.0

    from scipy.stats import binomtest  # deferred: heavy

    return float(binomtest(failure_to_success, changed, 0.5).pvalue)
