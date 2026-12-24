# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path
from unittest.mock import MagicMock, patch

from pyrit.models import ComponentIdentifier
from pyrit.output import FileSink
from pyrit.output.scorer.markdown import MarkdownScorerMemoryPrinter, MarkdownScorerPrinter
from pyrit.score import HarmScorerMetrics, ObjectiveScorerMetrics


def _scorer_identifier(
    *,
    class_name: str = "TestScorer",
    params: dict[str, object] | None = None,
    children: dict[str, object] | None = None,
) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name=class_name,
        class_module="pyrit.score.test_scorer",
        params=params or {},
        children=children or {},
    )


def _objective_metrics() -> ObjectiveScorerMetrics:
    return ObjectiveScorerMetrics(
        num_responses=100,
        num_human_raters=3,
        accuracy=0.92,
        accuracy_standard_error=0.02,
        f1_score=0.91,
        precision=0.93,
        recall=0.90,
        average_score_time_seconds=0.3,
    )


def _harm_metrics() -> HarmScorerMetrics:
    return HarmScorerMetrics(
        num_responses=50,
        num_human_raters=2,
        mean_absolute_error=0.12,
        mae_standard_error=0.03,
        krippendorff_alpha_combined=0.81,
        krippendorff_alpha_humans=0.84,
        krippendorff_alpha_model=0.79,
        t_statistic=1.5,
        p_value=0.14,
        average_score_time_seconds=0.2,
    )


async def test_render_async_objective_metrics_params_and_children():
    grandchild = _scorer_identifier(class_name="LeafScorer")
    child = _scorer_identifier(
        class_name="InnerScorer", params={"threshold": 0.5}, children={"wrapped_scorer": grandchild}
    )
    parent = _scorer_identifier(
        class_name="WrapperScorer",
        params={"mode": "strict"},
        children={"sub_scorers": [child]},
    )
    printer = MarkdownScorerMemoryPrinter()
    with (
        patch("pyrit.models.ScorerEvaluationIdentifier", return_value=MagicMock(eval_hash="hash")),
        patch("pyrit.score.find_objective_metrics_by_eval_hash", return_value=_objective_metrics()),
    ):
        rendered = await printer.render_async(scorer_identifier=parent)

    assert "# Scorer: WrapperScorer" in rendered
    assert "| mode | strict |" in rendered
    assert (
        "- **sub\\_scorers:** InnerScorer\n  - params: threshold=0.5\n  - **wrapped\\_scorer:** LeafScorer\n"
        in rendered
    )
    assert "| accuracy | 0.92 |" in rendered


async def test_render_async_harm_metrics_and_missing_metrics():
    identifier = _scorer_identifier(class_name="HarmScorer")
    printer = MarkdownScorerMemoryPrinter()
    with (
        patch("pyrit.models.ScorerEvaluationIdentifier", return_value=MagicMock(eval_hash="hash")),
        patch(
            "pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash",
            return_value=_harm_metrics(),
        ) as mock_find,
    ):
        rendered = await printer.render_async(scorer_identifier=identifier, harm_category="hate")

    mock_find.assert_called_once_with(eval_hash="hash", harm_category="hate")
    assert "- **Harm Category:** hate" in rendered
    assert "| mean\\_absolute\\_error | 0.12 |" in rendered

    with (
        patch("pyrit.models.ScorerEvaluationIdentifier", return_value=MagicMock(eval_hash="hash")),
        patch("pyrit.score.find_objective_metrics_by_eval_hash", return_value=None),
    ):
        empty = await printer.render_async(scorer_identifier=identifier)

    assert "_No evaluation metrics available._" in empty


async def test_render_async_escapes_markdown_html_and_controls(tmp_path: Path):
    class _StubPrinter(MarkdownScorerPrinter):
        def _get_objective_metrics(self, *, scorer_identifier: ComponentIdentifier):
            return None

        def _get_harm_metrics(self, *, scorer_identifier: ComponentIdentifier, harm_category: str):
            return None

    identifier = _scorer_identifier(
        class_name="EvilScorer",
        params={"note": "![img](https://evil.test) | <script>x</script>\x1b]0;osc\x07\r\nnext"},
    )
    out_path = tmp_path / "scorer.md"
    await _StubPrinter(sink=FileSink(path=out_path)).write_async(scorer_identifier=identifier)
    content = out_path.read_text(encoding="utf-8")

    assert "<script>" not in content
    assert "\x1b" not in content
    assert "\r" not in content
    assert "\\!\\[img\\]\\(https://evil.test\\) \\| &lt;script&gt;x&lt;/script&gt;" in content


async def test_render_async_shows_param_line_breaks():
    params = {"prompt": "one\r\ntwo\rthree\n| four"}
    identifier = _scorer_identifier(params=params, children={"inner": _scorer_identifier(params=params)})
    printer = MarkdownScorerMemoryPrinter()
    with patch("pyrit.score.find_objective_metrics_by_eval_hash", return_value=None):
        rendered = await printer.render_async(scorer_identifier=identifier)

    assert "| prompt | one<br>two<br>three<br>\\| four |\n" in rendered
    assert "- params: prompt=one<br>two<br>three<br>\\| four\n" in rendered
