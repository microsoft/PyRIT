# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Standalone HTML printer for Score objects."""

from typing import Any

from jinja2 import Environment

from pyrit.models import Score, UndeterminedScoreError
from pyrit.output._derivation import resolve_scorer_name
from pyrit.output.base import PrinterBase
from pyrit.output.sink import Sink

# Autoescaping is enabled at render time so all score values, rationales, and metadata are HTML-escaped.
_SCORE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
  body {
    font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
    color: #201f1e;
    margin: 2rem auto;
    max-width: 50rem;
  }
  h1 { font-size: 1.5rem; margin-bottom: 0.5rem; }
  .meta { color: #605e5c; font-size: 0.85rem; margin-bottom: 1rem; }
  .empty { color: #605e5c; font-style: italic; }
  .score-card {
    border: 1px solid #d2d0ce;
    border-radius: 6px;
    margin: 1rem 0;
    padding: 0.75rem 1rem;
    background: #fafafa;
  }
  .score-header { font-weight: 600; font-size: 0.95rem; color: #323130; margin-bottom: 0.4rem; }
  .field { margin: 0.2rem 0; font-size: 0.9rem; }
  .label { font-weight: 600; color: #444; }
  .rationale { white-space: pre-wrap; word-break: break-word; margin-top: 0.25rem; }
  .code { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.85rem; }
</style>
</head>
<body>
  <h1>{{ title }}</h1>
  <div class="meta">Scores: {{ scores | length }}</div>
  {% if not scores %}
  <p class="empty">No scores to display.</p>
  {% else %}
  {% for s in scores %}
  <div class="score-card">
    <div class="score-header">{{ s.scorer or s.score_type }} &mdash; {{ s.value }}</div>
    <div class="field"><span class="label">Score Type:</span> {{ s.score_type }}</div>
    <div class="field"><span class="label">Value:</span> {{ s.value }}</div>
    <div class="field"><span class="label">Category:</span> {{ s.category }}</div>
    {% if s.objective %}
    <div class="field"><span class="label">Objective:</span> {{ s.objective }}</div>
    {% endif %}
    {% if s.rationale %}
    <div class="field"><span class="label">Rationale:</span><div class="rationale">{{ s.rationale }}</div></div>
    {% endif %}
    {% if s.metadata %}
    <div class="field"><span class="label">Metadata:</span> <span class="code">{{ s.metadata }}</span></div>
    {% endif %}
  </div>
  {% endfor %}
  {% endif %}
</body>
</html>
"""

_HTML_ENV = Environment(autoescape=True)
_TEMPLATE = _HTML_ENV.from_string(_SCORE_HTML_TEMPLATE)


class HtmlScorePrinter(PrinterBase):
    """
    Standalone HTML printer for individual Score objects.

    Renders a list of scores into an autoescaped HTML document with summary metadata,
    values, categories, rationales, and optional metadata.
    """

    def __init__(self, *, sink: Sink | None = None, title: str = "Scores") -> None:
        """
        Initialize the HTML score printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            title (str): HTML document title and heading. Defaults to "Scores".
        """
        super().__init__(sink=sink)
        self._title = title

    def _serialize_score(self, *, score: Score) -> dict[str, Any]:
        """
        Convert a single Score into template-ready strings.

        Args:
            score (Score): The score to format.

        Returns:
            dict[str, Any]: Template context fields for the score card.
        """
        try:
            raw_value = score.score_value if score.score_type == "unknown" else score.get_value()
        except UndeterminedScoreError:
            raw_value = None

        if raw_value is None:
            value_str = "undetermined"
        elif isinstance(raw_value, float):
            value_str = f"{raw_value:.2f}"
        else:
            value_str = str(raw_value)

        return {
            "scorer": resolve_scorer_name(score),
            "score_type": score.score_type,
            "value": value_str,
            "category": ", ".join(score.score_category) if score.score_category else "N/A",
            "objective": score.objective,
            "rationale": score.score_rationale,
            "metadata": str(score.score_metadata) if score.score_metadata else None,
        }

    async def render_async(self, scores: list[Score]) -> str:
        """
        Render a list of scores as an HTML document.

        Args:
            scores (list[Score]): The scores to render.

        Returns:
            str: The rendered HTML document.
        """
        rendered_scores = [self._serialize_score(score=score) for score in scores]
        return _TEMPLATE.render(title=self._title, scores=rendered_scores) + "\n"
