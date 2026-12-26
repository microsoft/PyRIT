# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Standalone HTML printer for scorer information and evaluation metrics."""

import asyncio
from typing import Any

from jinja2 import Environment

from pyrit.models import ComponentIdentifier
from pyrit.output.scorer.json import JsonScorerPrinter
from pyrit.output.sink import Sink

# Autoescaping is enabled at render time so all scorer names, parameters, and metrics are HTML-escaped.
_SCORER_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
  body {
    font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
    color: #201f1e;
    margin: 2rem auto;
    max-width: 56rem;
  }
  h1 { font-size: 1.5rem; margin-bottom: 0.5rem; }
  h2 { font-size: 1.1rem; margin-top: 1.25rem; margin-bottom: 0.5rem; color: #323130; }
  .meta { color: #605e5c; font-size: 0.85rem; margin-bottom: 1rem; }
  .card {
    border: 1px solid #d2d0ce;
    border-radius: 6px;
    margin: 0.75rem 0;
    padding: 0.75rem 1rem;
    background: #fafafa;
  }
  .child {
    border-left: 3px solid #c8c6c4;
    margin: 0.5rem 0 0.5rem 0.5rem;
    padding-left: 0.75rem;
  }
  .title { font-weight: 600; color: #323130; margin-bottom: 0.35rem; }
  .kv { margin: 0.2rem 0; font-size: 0.9rem; }
  .label { font-weight: 600; color: #444; }
  .code {
    font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
    font-size: 0.85rem;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .empty { color: #605e5c; font-style: italic; }
</style>
</head>
<body>
  <h1>{{ title }}</h1>
  <div class="meta">Evaluation scope: {{ scope_label }}</div>

  {% macro render_node(node, role_label="Scorer Type") %}
  <div class="card">
    <div class="title">{{ role_label }}: {{ node.class_name }}</div>
    {% if node.params %}
    <div class="kv"><span class="label">Parameters:</span></div>
    <ul>
      {% for key, value in node.params.items() %}
      <li><span class="label">{{ key }}:</span> <span class="code">{{ value }}</span></li>
      {% endfor %}
    </ul>
    {% endif %}
    {% if node.children %}
    <div class="kv"><span class="label">Children:</span></div>
    {% for child_name, child_value in node.children.items() %}
      <div class="child">
        {% if child_value is sequence and child_value is not mapping %}
          {% for item in child_value %}
            {{ render_node(item, child_name ~ "[" ~ loop.index0 ~ "]") }}
          {% endfor %}
        {% else %}
          {{ render_node(child_value, child_name) }}
        {% endif %}
      </div>
    {% endfor %}
    {% endif %}
  </div>
  {% endmacro %}

  {{ render_node(scorer_info) }}

  <h2>Evaluation Metrics</h2>
  {% if metrics %}
  <div class="card">
    {% for key, value in metrics.items() %}
    <div class="kv"><span class="label">{{ key }}:</span> <span class="code">{{ value }}</span></div>
    {% endfor %}
  </div>
  {% else %}
  <p class="empty">No evaluation metrics recorded for this scorer.</p>
  {% endif %}
</body>
</html>
"""

_HTML_ENV = Environment(autoescape=True)
_TEMPLATE = _HTML_ENV.from_string(_SCORER_HTML_TEMPLATE)


class HtmlScorerPrinter(JsonScorerPrinter):
    """
    Standalone HTML printer for scorer information and evaluation metrics.

    Reuses ``JsonScorerPrinter.build`` to collect behavioral parameters, nested
    children, and evaluation metrics, then renders them into an autoescaped HTML
    document. Subclasses implement ``_get_objective_metrics`` and
    ``_get_harm_metrics`` for data fetching.
    """

    def __init__(self, *, sink: Sink | None = None, title: str = "Scorer Information") -> None:
        """
        Initialize the HTML scorer printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            title (str): HTML document title and heading. Defaults to "Scorer Information".
        """
        super().__init__(sink=sink)
        self._title = title

    def _format_metrics(self, *, raw_metrics: dict[str, Any] | None) -> dict[str, str] | None:
        if not raw_metrics:
            return None
        formatted: dict[str, str] = {}
        for key, value in raw_metrics.items():
            if value is None:
                formatted[key] = "N/A"
            elif isinstance(value, float):
                formatted[key] = f"{value:.4f}"
            else:
                formatted[key] = str(value)
        return formatted

    async def render_async(self, *, scorer_identifier: ComponentIdentifier, harm_category: str | None = None) -> str:
        """
        Render scorer information and evaluation metrics as an HTML document.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.
            harm_category (str | None): The harm category. None for objective scorers.

        Returns:
            str: The rendered HTML document.
        """
        payload = await asyncio.to_thread(
            self.build,
            scorer_identifier=scorer_identifier,
            harm_category=harm_category,
        )
        scope_label = f"Harm ({harm_category})" if harm_category is not None else "Objective"
        metrics = self._format_metrics(raw_metrics=payload.get("metrics"))
        return _TEMPLATE.render(title=self._title, scope_label=scope_label, scorer_info=payload, metrics=metrics) + "\n"


class HtmlScorerMemoryPrinter(HtmlScorerPrinter):
    """HTML scorer printer that fetches evaluation metrics from the registry."""

    def _get_objective_metrics(self, *, scorer_identifier: ComponentIdentifier) -> Any:
        """
        Fetch objective scorer evaluation metrics from the registry.

        Args:
            scorer_identifier (ComponentIdentifier): The scorer identifier.

        Returns:
            Any: The metrics dataclass, or None if not found.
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
            Any: The metrics dataclass, or None if not found.
        """
        from pyrit.models import ScorerEvaluationIdentifier
        from pyrit.score.scorer_evaluation.scorer_metrics_io import find_harm_metrics_by_eval_hash

        eval_hash = ScorerEvaluationIdentifier(scorer_identifier).eval_hash
        return find_harm_metrics_by_eval_hash(eval_hash=eval_hash, harm_category=harm_category)
