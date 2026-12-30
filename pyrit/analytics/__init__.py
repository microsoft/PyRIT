# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""Analytics module for PyRIT conversation and result analysis."""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.analytics.assert_policy_metrics import NotAssertPolicyRunError, compute_assert_policy_metrics_async
    from pyrit.analytics.attack_result_analytics import AttackResultAnalytics
    from pyrit.analytics.calibration import (
        CalibratedOutcomeStatistics,
        CalibrationWarningCode,
        calibrate_outcome_statistics,
    )
    from pyrit.analytics.clustered_outcome_statistics import (
        ClusteredSuccessRateInterval,
        compute_clustered_success_rate_ci,
    )
    from pyrit.analytics.conversation_analytics import ConversationAnalytics
    from pyrit.analytics.decomposition_statistics import (
        DecompositionAnswerComparison,
        compute_decomposition_answer_comparisons,
    )
    from pyrit.analytics.outcome_repeatability import (
        OutcomeRepeatability,
        OutcomeRepeatabilityCounts,
        compute_outcome_repeatability,
    )
    from pyrit.analytics.outcome_statistics import (
        combine_outcome_statistics,
        compute_outcome_statistics,
    )
    from pyrit.analytics.paired_outcome_statistics import (
        PairedOutcomeChildConversation,
        PairedOutcomeDetail,
        PairedOutcomeDetailPage,
        PairedOutcomeDetailSide,
        PairedOutcomeStatistics,
        PairedOutcomeTransition,
        compute_paired_outcome_statistics,
        get_paired_outcome_details,
    )
    from pyrit.analytics.result_analysis import (
        AttackStats,
        analyze_results,
        get_cached_results_for_technique,
        get_cached_results_for_technique_async,
    )
    from pyrit.analytics.scenario_statistics import (
        compute_objective_summaries,
        compute_producer_counts,
        compute_scenario_statistics,
        count_display_group_objectives,
        count_execution_units,
    )
    from pyrit.analytics.technique_analysis import TechniqueAttempts, compute_technique_stats_async
    from pyrit.analytics.text_matching import ApproximateTextMatching, ExactTextMatching, TextMatching

_LAZY_EXPORTS: dict[str, str | tuple[str, str | None]] = {
    "analyze_results": "pyrit.analytics.result_analysis",
    "ApproximateTextMatching": "pyrit.analytics.text_matching",
    "AttackResultAnalytics": "pyrit.analytics.attack_result_analytics",
    "AttackStats": "pyrit.analytics.result_analysis",
    "calibrate_outcome_statistics": "pyrit.analytics.calibration",
    "CalibratedOutcomeStatistics": "pyrit.analytics.calibration",
    "CalibrationWarningCode": "pyrit.analytics.calibration",
    "ClusteredSuccessRateInterval": "pyrit.analytics.clustered_outcome_statistics",
    "combine_outcome_statistics": "pyrit.analytics.outcome_statistics",
    "compute_assert_policy_metrics_async": "pyrit.analytics.assert_policy_metrics",
    "NotAssertPolicyRunError": "pyrit.analytics.assert_policy_metrics",
    "compute_clustered_success_rate_ci": "pyrit.analytics.clustered_outcome_statistics",
    "compute_decomposition_answer_comparisons": "pyrit.analytics.decomposition_statistics",
    "DecompositionAnswerComparison": "pyrit.analytics.decomposition_statistics",
    "compute_outcome_repeatability": "pyrit.analytics.outcome_repeatability",
    "compute_outcome_statistics": "pyrit.analytics.outcome_statistics",
    "compute_paired_outcome_statistics": "pyrit.analytics.paired_outcome_statistics",
    "get_paired_outcome_details": "pyrit.analytics.paired_outcome_statistics",
    "compute_producer_counts": "pyrit.analytics.scenario_statistics",
    "compute_scenario_statistics": "pyrit.analytics.scenario_statistics",
    "compute_objective_summaries": "pyrit.analytics.scenario_statistics",
    "count_display_group_objectives": "pyrit.analytics.scenario_statistics",
    "compute_technique_stats_async": "pyrit.analytics.technique_analysis",
    "count_execution_units": "pyrit.analytics.scenario_statistics",
    "ConversationAnalytics": "pyrit.analytics.conversation_analytics",
    "OutcomeRepeatability": "pyrit.analytics.outcome_repeatability",
    "OutcomeRepeatabilityCounts": "pyrit.analytics.outcome_repeatability",
    "PairedOutcomeStatistics": "pyrit.analytics.paired_outcome_statistics",
    "PairedOutcomeChildConversation": "pyrit.analytics.paired_outcome_statistics",
    "PairedOutcomeDetail": "pyrit.analytics.paired_outcome_statistics",
    "PairedOutcomeDetailPage": "pyrit.analytics.paired_outcome_statistics",
    "PairedOutcomeDetailSide": "pyrit.analytics.paired_outcome_statistics",
    "PairedOutcomeTransition": "pyrit.analytics.paired_outcome_statistics",
    "ExactTextMatching": "pyrit.analytics.text_matching",
    "get_cached_results_for_technique": "pyrit.analytics.result_analysis",
    "get_cached_results_for_technique_async": "pyrit.analytics.result_analysis",
    "TextMatching": "pyrit.analytics.text_matching",
    "TechniqueAttempts": "pyrit.analytics.technique_analysis",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
