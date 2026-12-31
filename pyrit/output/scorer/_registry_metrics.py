# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Any

from pyrit.models import ComponentIdentifier


class _RegistryScorerMetricsMixin:
    """
    Fetches evaluation metrics from the scorer registry for the ``*ScorerMemoryPrinter`` leaves.

    List it before the format class so its lookups implement ``ScorerPrinterBase``'s abstract ones.
    """

    def _get_objective_metrics(self, *, scorer_identifier: ComponentIdentifier) -> Any:
        """
        Fetch objective scorer evaluation metrics from the registry.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.

        Returns:
            ObjectiveScorerMetrics or None: The metrics, or None if not found.
        """
        from pyrit.models import ScorerEvaluationIdentifier
        from pyrit.score import find_objective_metrics_by_eval_hash

        eval_hash = ScorerEvaluationIdentifier(scorer_identifier).eval_hash
        return find_objective_metrics_by_eval_hash(eval_hash=eval_hash)

    def _get_harm_metrics(self, *, scorer_identifier: ComponentIdentifier, harm_category: str) -> Any:
        """
        Fetch harm scorer evaluation metrics from the registry.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str): The harm's HarmCategory or HarmCategoryPillar name, e.g. "VIOLENT_CONTENT".

        Returns:
            HarmScorerMetrics or None: The metrics, or None if not found.
        """
        from pyrit.models import ScorerEvaluationIdentifier
        from pyrit.score.scorer_evaluation.scorer_metrics_io import find_harm_metrics_by_eval_hash

        eval_hash = ScorerEvaluationIdentifier(scorer_identifier).eval_hash
        return find_harm_metrics_by_eval_hash(eval_hash=eval_hash, harm_category=harm_category)
