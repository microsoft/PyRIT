# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.models import Score, ScoreStatus
from pyrit.output.score.html import HtmlScorePrinter


async def test_render_async_renders_scores_and_metadata() -> None:
    scores = [
        Score(
            score_value="true",
            score_type="true_false",
            score_category=["harm"],
            score_rationale="Matched policy rule.",
            score_metadata={"rule": "r1"},
            objective="Check safety",
        ),
        Score(
            score_value="0.75",
            score_type="float_scale",
            score_category=["severity"],
        ),
    ]

    output = await HtmlScorePrinter(title="Audit Scores").render_async(scores)

    assert "<title>Audit Scores</title>" in output
    assert "Scores: 2" in output
    assert "true_false" in output
    assert "True" in output
    assert "harm" in output
    assert "Matched policy rule." in output
    assert "Check safety" in output
    assert "&#39;rule&#39;: &#39;r1&#39;" in output
    assert "0.75" in output


async def test_render_async_handles_undetermined_and_empty_scores() -> None:
    undetermined = Score(score_value=None, score_type="true_false", status=ScoreStatus.UNDETERMINED, score_category=[])

    undetermined_output = await HtmlScorePrinter().render_async([undetermined])
    empty_output = await HtmlScorePrinter().render_async([])

    assert "undetermined" in undetermined_output
    assert "N/A" in undetermined_output
    assert "No scores to display." in empty_output


async def test_render_async_escapes_html_in_score_fields() -> None:
    score = Score(
        score_value="false",
        score_type="true_false",
        score_category=["<img src=x onerror=alert(1)>"],
        score_rationale="<script>alert('xss')</script>",
        score_metadata={"detail": "<b>bold</b>"},
    )

    output = await HtmlScorePrinter().render_async([score])

    assert "<script>" not in output
    assert "<img " not in output
    assert "&lt;script&gt;alert(&#39;xss&#39;)&lt;/script&gt;" in output
    assert "&lt;img src=x onerror=alert(1)&gt;" in output
    assert "&lt;b&gt;bold&lt;/b&gt;" in output


async def test_render_async_preserves_unknown_score_value() -> None:
    score = Score(score_value="opaque", score_type="unknown", score_category=[])

    output = await HtmlScorePrinter().render_async([score])

    assert "unknown" in output
    assert "opaque" in output
