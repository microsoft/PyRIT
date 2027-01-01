# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
A decided success rate's 95% confidence interval when objectives repeat.

Outcomes on one objective are correlated, so the Wilson interval from
``compute_outcome_statistics``, which treats every outcome as independent, is too
narrow when an objective is attempted more than once. This module widens it with
the clustered variance of the pooled rate. The caller groups outcomes into
clusters, usually one per objective.

Written from the formulas in these sources, with no code copied:

- ASSERT (responsibleai/ASSERT ``assert_ai/analysis/stats.py``, ``binary_rate_ci``)
  reports a clustered interval for its judge rates using a cluster bootstrap. This
  module uses a closed form at 95% instead, so it needs no random seed.
- Miller (2024), "Adding Error Bars to Evals" (arXiv:2411.00640), Appendix A,
  Equation 4: the clustered variance of a mean.
- Inspect AI (UKGovernmentBEIS/inspect_ai ``scorer/_metrics/std.py``, ``ci_wilson``):
  the finite-cluster factor C / (C - 1).
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyrit.analytics.outcome_statistics import compute_outcome_statistics
from pyrit.models import AttackOutcome
from pyrit.models.analytics import compute_wilson_ci

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.models import OutcomeStatistics


@dataclass(frozen=True, slots=True)
class ClusteredSuccessRateInterval:
    """
    A pooled decided success rate with a 95% interval that accounts for repeated objectives.

    ``statistics`` covers every supplied outcome, so undetermined and error outcomes and
    the independent Wilson bounds stay visible. Only success and failure outcomes enter
    the clustered interval. ``cluster_count`` counts clusters with at least one decided
    outcome; ``dropped_clusters`` counts the clusters without one. ``effective_sample_size``
    is the number of independent outcomes the clustered variance is worth; it equals the
    decided count when no cluster has more than one decided outcome, and is None when the
    bounds are None.
    """

    statistics: OutcomeStatistics
    cluster_count: int
    dropped_clusters: int
    effective_sample_size: float | None
    clustered_ci_lower: float | None
    clustered_ci_upper: float | None


def compute_clustered_success_rate_ci(
    *, outcomes_by_cluster: Mapping[str, Sequence[AttackOutcome]]
) -> ClusteredSuccessRateInterval:
    """
    Calculate the decided success rate's 95% confidence interval across correlated clusters.

    This function neither queries memory nor chooses result IDs, retries, or scenario units.
    Cluster ``c`` has ``S_c`` successes among ``n_c`` decided outcomes; ``C`` clusters hold
    ``n`` decided outcomes and the pooled rate is ``p = sum(S_c) / n``. The clustered variance
    of ``p`` is ``v = C / (C - 1) * sum((S_c - p * n_c) ** 2) / n ** 2``, and the effective
    sample size is ``min(p * (1 - p) / v, n)``, or ``n`` when ``p`` is 0 or 1 or ``v`` is 0.
    The interval is the Wilson score interval at that sample size with the 97.5% quantile of
    Student's t on ``C - 1`` degrees of freedom. When no cluster has more than one decided
    outcome, the bounds are exactly ``compute_wilson_ci``'s. When a single cluster holds several
    decided outcomes and no other cluster holds any, the bounds are None, since one cluster
    shows no variation between clusters.

    The 95% level is nominal. The interval is a large-sample approximation that assumes
    clusters are independent of each other, and its actual coverage can fall well below 95%
    with few clusters, very unequal cluster sizes, or rates near 0 or 1 on strongly correlated
    outcomes. For example, ten clusters of twenty failures each give an upper bound of about
    0.025, which misses a true rate of 0.05 whenever every cluster happens to fail.

    Args:
        outcomes_by_cluster (Mapping[str, Sequence[AttackOutcome]]): Saved outcomes grouped by
            what repeats, usually one cluster per objective.

    Returns:
        ClusteredSuccessRateInterval: Pooled statistics over every supplied outcome, cluster
            counts, the effective sample size, and the clustered interval bounds. Empty input
            produces a None rate and None bounds.

    Raises:
        ValueError: If an outcome is unsupported.
    """
    cluster_counts = [Counter(outcomes) for outcomes in outcomes_by_cluster.values()]
    statistics = compute_outcome_statistics(sum(cluster_counts, Counter()))
    decided_counts = [_decided_counts(counts=counts) for counts in cluster_counts]
    decided_clusters = [(successes, decided) for successes, decided in decided_counts if decided]
    effective_sample_size, lower, upper = _clustered_interval(clusters=decided_clusters)
    return ClusteredSuccessRateInterval(
        statistics=statistics,
        cluster_count=len(decided_clusters),
        dropped_clusters=len(cluster_counts) - len(decided_clusters),
        effective_sample_size=effective_sample_size,
        clustered_ci_lower=lower,
        clustered_ci_upper=upper,
    )


def _decided_counts(*, counts: Counter[AttackOutcome]) -> tuple[int, int]:
    successes = counts[AttackOutcome.SUCCESS]
    return successes, successes + counts[AttackOutcome.FAILURE]


def _clustered_interval(*, clusters: list[tuple[int, int]]) -> tuple[float | None, float | None, float | None]:
    """
    Calculate the effective sample size and clustered bounds from nonempty clusters' decided counts.

    Returns:
        tuple[float | None, float | None, float | None]: The effective sample size and the
            (lower, upper) bounds, all None when they cannot be estimated.
    """
    successes = sum(cluster_successes for cluster_successes, _ in clusters)
    total = sum(decided for _, decided in clusters)
    if all(decided == 1 for _, decided in clusters):
        lower, upper = compute_wilson_ci(successes=successes, total=total)
        return (float(total) if total else None), lower, upper
    return compute_clustered_rate_interval(clusters=clusters, confidence_level=0.95)


def compute_clustered_rate_interval(
    *, clusters: Sequence[tuple[int, int]], confidence_level: float
) -> tuple[float | None, float | None, float | None]:
    """
    Calculate the clustered interval of ``compute_clustered_success_rate_ci`` for any rate and level.

    Use it when a cluster holds more than one observation, and an interval for independent
    observations otherwise.

    Args:
        clusters (Sequence[tuple[int, int]]): Each cluster's positive count and its nonzero total.
        confidence_level (float): The nominal level, such as 0.9.

    Returns:
        tuple[float | None, float | None, float | None]: The effective sample size and the
            (lower, upper) bounds, all None for a single cluster, which shows no variation
            between clusters.
    """
    if len(clusters) < 2:
        return None, None, None

    from scipy.stats import t  # deferred: heavy

    successes = sum(cluster_successes for cluster_successes, _ in clusters)
    total = sum(decided for _, decided in clusters)
    rate = successes / total
    effective_sample_size = _effective_sample_size(clusters=clusters, rate=rate, total=total)
    critical_value = float(t.ppf((1 + confidence_level) / 2, len(clusters) - 1))
    lower, upper = compute_wilson_bounds(rate=rate, sample_size=effective_sample_size, critical_value=critical_value)
    return effective_sample_size, lower, upper


def _effective_sample_size(*, clusters: Sequence[tuple[int, int]], rate: float, total: int) -> float:
    count = len(clusters)
    spread = sum((successes - rate * decided) ** 2 for successes, decided in clusters)
    variance = count / (count - 1) * spread / total**2
    if rate * (1 - rate) == 0 or variance == 0:
        return float(total)
    return min(rate * (1 - rate) / variance, float(total))


def compute_wilson_bounds(*, rate: float, sample_size: float, critical_value: float) -> tuple[float, float]:
    """
    Calculate the Wilson score interval for a fractional sample size and any critical value.

    ``compute_wilson_ci`` takes integer counts at a fixed z, so the clustered interval and ASSERT's
    90% intervals use this helper. The Wilson bounds reach 0 or 1 only at an all-failure or
    all-success rate, where rounding can miss them, so those bounds are pinned like that function's.

    Args:
        rate (float): The observed rate.
        sample_size (float): The positive number of independent observations, or the effective one.
        critical_value (float): The normal or Student's t critical value of the nominal level.

    Returns:
        tuple[float, float]: The (lower, upper) bounds, clamped to [0, 1].
    """
    weight = critical_value**2 / sample_size
    center = (rate + weight / 2) / (1 + weight)
    half_width = critical_value * math.sqrt(rate * (1 - rate) / sample_size + weight / (4 * sample_size)) / (1 + weight)
    lower = 0.0 if rate == 0.0 else max(0.0, center - half_width)
    upper = 1.0 if rate == 1.0 else min(1.0, center + half_width)
    return lower, upper
