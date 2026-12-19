# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Markdown suite execution summaries."""

import html
import re
from collections.abc import Mapping, Sequence

from pyrit.common.text_helper import escape_control_characters
from pyrit.models import ScenarioResult, ScenarioSuiteExecutionSummary
from pyrit.output._markdown_utils import markdown_code_span
from pyrit.output.scenario_suite_result.base import ScenarioSuiteResultPrinterBase, SuiteReportEntry
from pyrit.output.sink import Sink

_MD_SPECIAL_RE = re.compile(r"([\\`*_\[\]()#!|])")


def _md_cell(value: object) -> str:
    """
    Escape terminal controls, HTML entities, Markdown syntax, and line breaks for table cells.

    Returns:
        str: The escaped table cell text.
    """
    text = str(value) if value is not None else "—"
    normalized = text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    safe_controls = escape_control_characters(normalized)
    safe_md = _MD_SPECIAL_RE.sub(r"\\\1", safe_controls)
    return html.escape(safe_md, quote=True)


class MarkdownScenarioSuiteResultPrinter(ScenarioSuiteResultPrinterBase):
    """Render suite status and per-entry statistics as Markdown."""

    async def render_async(
        self,
        execution: ScenarioSuiteExecutionSummary,
        *,
        results: Mapping[str, ScenarioResult] | None = None,
    ) -> str:
        """
        Render suite status and per-entry results as Markdown.

        Args:
            execution (ScenarioSuiteExecutionSummary): Suite status and ordered entry identities.
            results (Mapping[str, ScenarioResult] | None): Child results keyed by scenario result ID.
                When None, results are loaded by ``_get_scenario_results_async``. Defaults to None.

        Returns:
            str: The Markdown suite report.

        Raises:
            ValueError: If snapshot identities or result attribution are inconsistent.
        """
        rows = await self._build_entries_async(execution=execution, results=results)
        return self._render_markdown(execution=execution, rows=rows)

    def _render_markdown(self, *, execution: ScenarioSuiteExecutionSummary, rows: list[SuiteReportEntry]) -> str:
        target = self._get_target_info(rows)
        lines: list[str] = [
            f"# Scenario Suite Report: {_md_cell(execution.suite_name)}",
            "",
            f"- **Suite Execution ID:** {markdown_code_span(str(execution.suite_execution_id))}",
            f"- **Status:** {_md_cell(execution.status.value)}",
            "",
            "## Target",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| Type | {_md_cell(target.type or 'Unknown')} |",
            f"| Model | {_md_cell(target.model or 'Unknown')} |",
            f"| Endpoint | {_md_cell(target.endpoint or 'Unknown')} |",
            "",
            "## Scenarios",
            "",
            "| # | Scenario | State | Completed | Successes | Failures | Errors | Success Rate | Notes |",
            "| ---: | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]

        for row in rows:
            entry = row.entry
            state = entry.state.value
            if row.statistics is not None:
                stats = row.statistics
                completed = f"{stats.completed}/{stats.planned}" if stats.planned is not None else str(stats.completed)
                successes = str(stats.successes) if stats.successes is not None else "—"
                failures = str(stats.failures) if stats.failures is not None else "—"
                errors = str(stats.errors) if stats.errors is not None else "—"
                rate = f"{stats.success_percentage}%" if stats.success_percentage is not None else "—"
            else:
                completed = "—"
                successes = "—"
                failures = "—"
                errors = "—"
                rate = "—"

            notes_parts: list[str] = []
            if row.baseline_statistics is not None:
                base = row.baseline_statistics
                base_rate = f"{base.success_percentage}%" if base.success_percentage is not None else "—"
                notes_parts.append(f"baseline: {base.successes}/{base.completed} ({base_rate})")
            if row.error:
                notes_parts.append(f"error: {row.error}")
            notes = _md_cell("; ".join(notes_parts)) if notes_parts else "—"

            lines.append(
                f"| {entry.entry_position} | {_md_cell(entry.preset_name)} | {_md_cell(state)} | "
                f"{completed} | {successes} | {failures} | {errors} | {rate} | {notes} |"
            )

        lines.append("")
        return "\n".join(lines)


class MarkdownScenarioSuiteResultMemoryPrinter(MarkdownScenarioSuiteResultPrinter):
    """Markdown suite printer that loads omitted child results from CentralMemory."""

    def __init__(self, *, sink: Sink | None = None) -> None:
        """
        Initialize the Markdown suite printer with a CentralMemory data source.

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
