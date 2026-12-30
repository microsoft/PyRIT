# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Standalone HTML printer for scenario scorer selection reports."""

from typing import Any

from jinja2 import Environment

from pyrit.models import ScenarioRunPlanGroupKind, ScorerSelectionEntry, ScorerSelectionReport
from pyrit.output.base import PrinterBase
from pyrit.output.sink import Sink

# Autoescaping is enabled at render time so all attack names, scorer labels, and reasons are HTML-escaped.
_SCORER_SELECTION_HTML_TEMPLATE = """<!DOCTYPE html>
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
  .meta { color: #605e5c; font-size: 0.85rem; margin-bottom: 1rem; }
  .empty { color: #605e5c; font-style: italic; }
  .entry {
    border: 1px solid #d2d0ce;
    border-radius: 6px;
    margin: 1rem 0;
    padding: 0.85rem 1rem;
    background: #fafafa;
  }
  .entry-header { font-weight: 600; font-size: 1rem; color: #107c10; margin-bottom: 0.4rem; }
  .field { margin: 0.25rem 0; font-size: 0.9rem; }
  .label { font-weight: 600; color: #323130; }
  .code { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.85rem; }
  .rejected-list { margin: 0.5rem 0 0 1.25rem; padding: 0; font-size: 0.88rem; }
  .rejected-item { margin: 0.2rem 0; color: #8a5300; }
</style>
</head>
<body>
  <h1>{{ title }}</h1>
  {% if not entries %}
  <p class="empty">No atomic group selected its scorer from a pool.</p>
  {% else %}
  <div class="meta">{{ entries | length }} atomic group(s) selected from a pool.</div>
  {% for entry in entries %}
  <div class="entry">
    <div class="entry-header">{{ entry.heading }}: <span class="code">{{ entry.selected_label }}</span></div>
    <div class="field"><span class="label">Group:</span> {{ entry.display_group }}</div>
    {% if entry.technique %}
    <div class="field"><span class="label">Technique:</span> {{ entry.technique }}</div>
    {% endif %}
    <div class="field"><span class="label">Requirements:</span> {{ entry.requirements }}</div>
    {% if entry.rejected %}
    <div class="field"><span class="label">Rejected Candidates:</span></div>
    <ul class="rejected-list">
      {% for item in entry.rejected %}
      <li class="rejected-item">
        <strong>#{{ item.candidate_index }}</strong>
        <span class="code">{{ item.candidate_label }}</span>{{ item.reason_kind }}: {{ item.reason }}
      </li>
      {% endfor %}
    </ul>
    {% endif %}
  </div>
  {% endfor %}
  {% endif %}
</body>
</html>
"""

_HTML_ENV = Environment(autoescape=True)
_TEMPLATE = _HTML_ENV.from_string(_SCORER_SELECTION_HTML_TEMPLATE)


class HtmlScorerSelectionReportPrinter(PrinterBase):
    """
    Standalone HTML printer for a scenario's scorer selection report.

    Renders each planned atomic group with its selected scorer, requirements, and
    any candidates rejected before it inside an autoescaped HTML document.
    """

    def __init__(self, *, sink: Sink | None = None, title: str = "Scorer Selection") -> None:
        """
        Initialize the HTML scorer selection report printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            title (str): HTML document title and heading. Defaults to "Scorer Selection".
        """
        super().__init__(sink=sink)
        self._title = title

    def _serialize_entry(self, *, entry: ScorerSelectionEntry) -> dict[str, Any]:
        """
        Convert a single scorer selection entry into template context fields.

        Args:
            entry (ScorerSelectionEntry): The group's scorer selection entry.

        Returns:
            dict[str, Any]: Template context fields for rendering the entry card.
        """
        kind = "" if entry.group_kind is ScenarioRunPlanGroupKind.ATTACK else f" ({entry.group_kind.value})"
        needs = [capability.value for capability in entry.required_capabilities]
        if entry.required_evaluation is not None:
            needs.append(f"evaluation '{entry.required_evaluation}'")
        needs.extend(f"condition ({' | '.join(condition_set)})" for condition_set in entry.required_conditions)

        return {
            "heading": f"{entry.atomic_attack_name}{kind}",
            "selected_label": entry.selected.candidate_label,
            "display_group": entry.display_group,
            "technique": entry.technique,
            "requirements": ", ".join(needs) if needs else "no requirements",
            "rejected": [
                {
                    "candidate_index": verdict.candidate_index,
                    "candidate_label": verdict.candidate_label,
                    "reason_kind": "" if verdict.reason_kind is None else f" ({verdict.reason_kind.value})",
                    "reason": verdict.reason or "",
                }
                for verdict in entry.rejected
            ],
        }

    async def render_async(self, report: ScorerSelectionReport) -> str:
        """
        Render a scorer selection report as an HTML document.

        Args:
            report (ScorerSelectionReport): The report to render.

        Returns:
            str: The rendered HTML document ending with a newline.
        """
        entries = [self._serialize_entry(entry=entry) for entry in report.entries]
        return _TEMPLATE.render(title=self._title, entries=entries) + "\n"
