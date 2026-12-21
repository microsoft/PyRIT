# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Markdown printer for scenario scorer selection reports."""

from pyrit.models import ScenarioRunPlanGroupKind, ScorerSelectionEntry, ScorerSelectionReport
from pyrit.output._markdown_utils import escape_markdown_text, markdown_code_span
from pyrit.output.base import PrinterBase
from pyrit.output.sink import Sink


def _format_candidate_label(label: str) -> str:
    """
    Collapse CR/LF to spaces before wrapping a candidate label in a Markdown code span.

    Args:
        label (str): Candidate scorer label.

    Returns:
        str: Single-line Markdown code span.
    """
    single_line = label.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
    return markdown_code_span(single_line)


class MarkdownScorerSelectionReportPrinter(PrinterBase):
    """
    Markdown printer for a scenario's scorer selection report.

    Each planned atomic group is rendered with its selected scorer, requirements,
    and any candidates rejected before it.
    """

    def __init__(self, *, sink: Sink | None = None) -> None:
        """
        Initialize the Markdown scorer selection report printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
        """
        super().__init__(sink=sink)

    def _format_entry(self, *, entry: ScorerSelectionEntry) -> list[str]:
        """
        Format one planned atomic group's selection as Markdown lines.

        Args:
            entry (ScorerSelectionEntry): The group's selection.

        Returns:
            list[str]: Markdown lines for the entry.
        """
        kind = "" if entry.group_kind is ScenarioRunPlanGroupKind.ATTACK else f" ({entry.group_kind.value})"
        lines = [
            f"## {escape_markdown_text(entry.atomic_attack_name)}{kind}",
            "",
            f"- **Selected Scorer:** {_format_candidate_label(entry.selected.candidate_label)}",
            f"- **Group:** {escape_markdown_text(entry.display_group)}",
        ]
        if entry.technique is not None:
            lines.append(f"- **Technique:** {escape_markdown_text(entry.technique)}")

        needs = [capability.value for capability in entry.required_capabilities]
        if entry.required_evaluation is not None:
            needs.append(f"evaluation '{entry.required_evaluation}'")
        requirements_str = escape_markdown_text(", ".join(needs)) if needs else "none"
        lines.append(f"- **Requirements:** {requirements_str}")

        if entry.rejected:
            lines.extend(["", "### Rejected Candidates", ""])
            for verdict in entry.rejected:
                reason_kind = "" if verdict.reason_kind is None else f" ({verdict.reason_kind.value})"
                reason = escape_markdown_text(verdict.reason or "")
                label = _format_candidate_label(verdict.candidate_label)
                lines.append(f"- **#{verdict.candidate_index}** {label}{reason_kind}: {reason}")

        return lines

    async def render_async(self, report: ScorerSelectionReport) -> str:
        """
        Render a scorer selection report as Markdown.

        Args:
            report (ScorerSelectionReport): The report to render.

        Returns:
            str: The rendered Markdown report.
        """
        lines = ["# Scorer Selection", ""]
        if not report.entries:
            lines.append("*No atomic group selected its scorer from a pool.*")
        else:
            lines.append(f"{len(report.entries)} atomic group(s) selected from a pool.")
            for entry in report.entries:
                lines.append("")
                lines.extend(self._format_entry(entry=entry))
        return "\n".join(lines) + "\n"
