# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Standalone HTML printer for scenario suite execution summaries."""

from collections.abc import Mapping, Sequence
from typing import Any

from jinja2 import Environment

from pyrit.common.text_helper import escape_control_characters
from pyrit.models import ScenarioResult, ScenarioSuiteExecutionSummary
from pyrit.output.scenario_suite_result.base import ScenarioSuiteResultPrinterBase, SuiteReportEntry
from pyrit.output.sink import Sink

# Autoescaping is enabled at render time, so all untrusted suite names, presets, and errors are HTML-escaped.
_SUITE_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PyRIT Scenario Suite — {{ suite.suite_name }}</title>
<style>
  body {
    font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
    color: #201f1e;
    margin: 2rem auto;
    max-width: 60rem;
  }
  h1 { font-size: 1.5rem; margin-bottom: 0.25rem; }
  h2 { font-size: 1.15rem; margin-top: 1.5rem; }
  .muted { color: #605e5c; font-size: 0.85rem; }
  table { border-collapse: collapse; margin: 0.75rem 0; width: 100%; }
  th, td { border: 1px solid #d2d0ce; padding: 0.45rem 0.65rem; text-align: left; font-size: 0.9rem; }
  th { background: #f3f2f1; }
  .num { text-align: right; }
  .err { color: #a4262c; }
</style>
</head>
<body>
  <h1>Scenario Suite Report: {{ suite.suite_name }}</h1>
  <div class="muted">Execution ID: {{ suite.suite_execution_id }} · Status: {{ suite.status }}</div>

  <h2>Target</h2>
  <table>
    <tr><th>Type</th><td>{{ target.type or "Unknown" }}</td></tr>
    <tr><th>Model</th><td>{{ target.model or "Unknown" }}</td></tr>
    <tr><th>Endpoint</th><td>{{ target.endpoint or "Unknown" }}</td></tr>
  </table>

  <h2>Scenarios ({{ entries | length }})</h2>
  {% if not entries %}
  <p class="muted">No suite entries.</p>
  {% else %}
  <table>
    <tr>
      <th class="num">#</th>
      <th>Scenario</th>
      <th>State</th>
      <th class="num">Completed</th>
      <th class="num">Successes</th>
      <th class="num">Failures</th>
      <th class="num">Errors</th>
      <th class="num">Undetermined</th>
      <th class="num">Success Rate</th>
      <th>Notes</th>
    </tr>
    {% for row in entries %}
    <tr>
      <td class="num">{{ row.position }}</td>
      <td>{{ row.preset_name }}</td>
      <td>{{ row.state }}</td>
      <td class="num">{{ row.completed }}</td>
      <td class="num">{{ row.successes }}</td>
      <td class="num">{{ row.failures }}</td>
      <td class="num">{{ row.errors }}</td>
      <td class="num">{{ row.undetermined }}</td>
      <td class="num">{{ row.success_rate }}</td>
      <td{% if row.has_error %} class="err"{% endif %}>{{ row.notes }}</td>
    </tr>
    {% endfor %}
  </table>
  {% endif %}
</body>
</html>
"""


class HtmlScenarioSuiteResultPrinter(ScenarioSuiteResultPrinterBase):
    """Render suite status and per-entry statistics as a standalone HTML document."""

    async def render_async(
        self,
        execution: ScenarioSuiteExecutionSummary,
        *,
        results: Mapping[str, ScenarioResult] | None = None,
    ) -> str:
        """
        Render suite status and per-entry results as HTML.

        Args:
            execution (ScenarioSuiteExecutionSummary): Suite status and ordered entry identities.
            results (Mapping[str, ScenarioResult] | None): Child results keyed by scenario result ID.
                When None, results are loaded by ``_get_scenario_results_async``. Defaults to None.

        Returns:
            str: The standalone HTML suite report.

        Raises:
            ValueError: If snapshot identities or result attribution are inconsistent.
        """
        rows = await self._build_entries_async(execution=execution, results=results)
        return self._render_html(execution=execution, rows=rows)

    def _render_html(self, *, execution: ScenarioSuiteExecutionSummary, rows: list[SuiteReportEntry]) -> str:
        target = self._get_target_info(rows)
        entry_views: list[dict[str, Any]] = []
        for row in rows:
            entry = row.entry
            if row.statistics is not None:
                stats = row.statistics
                completed = f"{stats.completed}/{stats.planned}" if stats.planned is not None else str(stats.completed)
                successes = str(stats.successes) if stats.successes is not None else "—"
                failures = str(stats.failures) if stats.failures is not None else "—"
                errors = str(stats.errors) if stats.errors is not None else "—"
                undetermined = str(stats.undetermined) if stats.undetermined is not None else "—"
                rate = f"{stats.success_percentage}%" if stats.success_percentage is not None else "—"
            else:
                completed = "—"
                successes = "—"
                failures = "—"
                errors = "—"
                undetermined = "—"
                rate = "—"

            notes_parts: list[str] = []
            if row.baseline_statistics is not None:
                base = row.baseline_statistics
                base_rate = f"{base.success_percentage}%" if base.success_percentage is not None else "—"
                notes_parts.append(f"baseline: {base.successes}/{base.completed} ({base_rate})")
            if row.error:
                notes_parts.append(f"error: {row.error}")

            entry_views.append(
                {
                    "position": entry.entry_position,
                    "preset_name": entry.preset_name,
                    "state": entry.state.value,
                    "completed": completed,
                    "successes": successes,
                    "failures": failures,
                    "errors": errors,
                    "undetermined": undetermined,
                    "success_rate": rate,
                    "notes": "; ".join(notes_parts) if notes_parts else "—",
                    "has_error": bool(row.error),
                }
            )

        template = Environment(autoescape=True).from_string(_SUITE_HTML_TEMPLATE)
        rendered = template.render(
            suite={
                "suite_name": execution.suite_name,
                "suite_execution_id": execution.suite_execution_id,
                "status": execution.status.value,
            },
            target=target,
            entries=entry_views,
        )
        return escape_control_characters(rendered)


class HtmlScenarioSuiteResultMemoryPrinter(HtmlScenarioSuiteResultPrinter):
    """HTML suite printer that loads omitted child results from CentralMemory."""

    def __init__(self, *, sink: Sink | None = None) -> None:
        """
        Initialize the HTML suite printer with a CentralMemory data source.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
        """
        super().__init__(sink=sink)
        from pyrit.memory import CentralMemory

        self._memory = CentralMemory.get_memory_instance()

    async def _get_scenario_results_async(self, *, scenario_result_ids: list[str]) -> Sequence[ScenarioResult]:
        """
        Load child results from CentralMemory.

        Args:
            scenario_result_ids (list[str]): Non-empty IDs of the submitted child runs.

        Returns:
            Sequence[ScenarioResult]: The stored results.
        """
        return await self._memory.get_scenario_results_async(scenario_result_ids=scenario_result_ids)
