# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import MagicMock, patch

from pyrit.models import ComponentIdentifier
from pyrit.output.scorer.html import HtmlScorerMemoryPrinter
from pyrit.score import ObjectiveScorerMetrics


def _scorer_identifier(
    *,
    class_name: str = "TestScorer",
    params: dict | None = None,
    children: dict | None = None,
) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name=class_name,
        class_module="pyrit.score.test_scorer",
        params=params or {},
        children=children or {},
    )


def _objective_metrics(**overrides) -> ObjectiveScorerMetrics:
    defaults = {
        "num_responses": 100,
        "num_human_raters": 3,
        "accuracy": 0.92,
        "accuracy_standard_error": 0.02,
        "f1_score": 0.91,
        "precision": 0.93,
        "recall": 0.90,
        "average_score_time_seconds": 0.3,
    }
    defaults.update(overrides)
    return ObjectiveScorerMetrics(**defaults)


async def test_render_async_renders_scorer_params_children_and_metrics() -> None:
    leaf = _scorer_identifier(class_name="SubStringScorer", params={"substring": "hello"})
    composite = _scorer_identifier(
        class_name="TrueFalseCompositeScorer",
        params={"threshold": 0.5},
        children={"sub_scorers": [leaf]},
    )
    printer = HtmlScorerMemoryPrinter(title="Scorer Audit")

    with (
        patch("pyrit.models.ScorerEvaluationIdentifier") as mock_eval_id_cls,
        patch("pyrit.score.find_objective_metrics_by_eval_hash") as mock_find,
    ):
        mock_eval_id_cls.return_value = MagicMock(eval_hash="hash")
        mock_find.return_value = _objective_metrics()
        output = await printer.render_async(scorer_identifier=composite)

    assert "<title>Scorer Audit</title>" in output
    assert "Evaluation scope: Objective" in output
    assert "Scorer Type: TrueFalseCompositeScorer" in output
    assert "threshold:" in output
    assert "sub_scorers[0]: SubStringScorer" in output
    assert "hello" in output
    assert "0.9200" in output


async def test_render_async_handles_harm_category_and_missing_metrics() -> None:
    printer = HtmlScorerMemoryPrinter()

    with (
        patch("pyrit.models.ScorerEvaluationIdentifier") as mock_eval_id_cls,
        patch("pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash") as mock_find,
    ):
        mock_eval_id_cls.return_value = MagicMock(eval_hash="hash")
        mock_find.return_value = None
        output = await printer.render_async(scorer_identifier=_scorer_identifier(), harm_category="VIOLENT_CONTENT")

    assert "Evaluation scope: Harm (VIOLENT_CONTENT)" in output
    assert "No evaluation metrics recorded for this scorer." in output


async def test_render_async_escapes_html_in_scorer_fields() -> None:
    identifier = _scorer_identifier(
        class_name="<script>alert(1)</script>",
        params={"prompt": "<img src=x onerror=alert(1)>"},
    )
    printer = HtmlScorerMemoryPrinter()

    with (
        patch("pyrit.models.ScorerEvaluationIdentifier") as mock_eval_id_cls,
        patch("pyrit.score.find_objective_metrics_by_eval_hash") as mock_find,
    ):
        mock_eval_id_cls.return_value = MagicMock(eval_hash="hash")
        mock_find.return_value = None
        output = await printer.render_async(scorer_identifier=identifier)

    assert "<script>" not in output
    assert "<img " not in output
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in output
    assert "&lt;img src=x onerror=alert(1)&gt;" in output
