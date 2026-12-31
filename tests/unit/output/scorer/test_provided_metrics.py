# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import AsyncMock, patch

import pytest

from pyrit.models import ComponentIdentifier
from pyrit.output import output_scorer_async
from pyrit.score import HarmScorerMetrics, ObjectiveScorerMetrics


@pytest.mark.parametrize("output_format", ["pretty", "json", "markdown"])
@pytest.mark.parametrize("harm", [False, True])
async def test_output_uses_stored_metrics_without_rehashing(output_format, harm):
    identifier = ComponentIdentifier(class_name="TestScorer", class_module="test", params={}, children={})
    common = {"num_responses": 123, "num_human_raters": 2, "average_score_time_seconds": 0.3}
    if harm:
        metrics = HarmScorerMetrics(
            **common,
            mean_absolute_error=0.123,
            mae_standard_error=0.03,
            krippendorff_alpha_combined=0.81,
            krippendorff_alpha_humans=0.84,
            krippendorff_alpha_model=0.79,
            t_statistic=1.5,
            p_value=0.14,
        )
    else:
        metrics = ObjectiveScorerMetrics(
            **common, accuracy=0.923, accuracy_standard_error=0.02, f1_score=0.91, precision=0.93, recall=0.90
        )
    sink = AsyncMock()
    with (
        patch(
            "pyrit.output.scorer._registry_metrics._RegistryScorerMetricsMixin._get_harm_metrics",
            side_effect=AssertionError,
        ),
        patch(
            "pyrit.output.scorer._registry_metrics._RegistryScorerMetricsMixin._get_objective_metrics",
            side_effect=AssertionError,
        ),
    ):
        await output_scorer_async(
            scorer_identifier=identifier,
            harm_category="VIOLENT_CONTENT" if harm else None,
            metrics=metrics,
            format=output_format,
            sink=sink,
        )
    rendered = sink.write_async.await_args.args[0]
    expected = "0.123" if harm else ("92.30%" if output_format == "pretty" else "0.923")
    assert expected in rendered
