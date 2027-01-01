# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
from urllib.parse import quote

from pyrit.output.base import PrinterBase
from pyrit.output.finding_report.format import TextFindingReportFormat
from pyrit.output.finding_report.report import (
    DETAIL_SEPARATOR,
    PATH_STEP_SEPARATOR,
    FindingReport,
    FindingReportColumn,
    FindingReportEvidence,
    FindingReportField,
    FindingReportPath,
    FindingReportStep,
    plain_text,
)
from pyrit.output.sink import Sink

_MARKDOWN_SPECIAL = re.compile(r"[\\`*_\[\]<>&#|~$]")
# List item markers and heading underlines, which only take effect at the start of a line.
_MARKDOWN_BLOCK_MARKER = re.compile(r"^([0-9]+(?=[.)])|(?=[-+=]))")
_MARKDOWN_DESTINATION_UNSAFE = re.compile(r"[<>\s]")
# The report title is h1, so findings start at h2 and sub-findings nest until Markdown's deepest heading.
_FINDING_HEADING_LEVEL = 2
_DEEPEST_HEADING_LEVEL = 6


class MarkdownFindingReportFormat(TextFindingReportFormat):
    """
    The finding report layout in Markdown.

    Lays a finding out like a two-column table read top to bottom, Assessment first, and keeps authored text as
    escaped prose. Each section is a block, and sub-findings follow their parent under deeper headings.
    """

    def start(self) -> None:
        """Begin a render without blocks."""
        self._blocks: list[str] = []

    def start_report(self, *, title: str, note: str) -> None:
        """
        Write the report's title as the only h1, and its note.

        Args:
            title (str): The report's title.
            note (str): The note under the title.
        """
        self._blocks.extend([f"# {_markdown_inline(title)}", _markdown_text(note)])

    def start_finding(self, *, heading: str, depth: int) -> None:
        """
        Write a finding's heading, one level deeper for each level of sub-finding, down to h6.

        Args:
            heading (str): The finding's numbered title.
            depth (int): 0 for a top-level finding.
        """
        level = min(_FINDING_HEADING_LEVEL + depth, _DEEPEST_HEADING_LEVEL)
        self._blocks.append(f"{'#' * level} {_markdown_inline(heading)}")

    def write_fields(self, fields: tuple[FindingReportField, ...], *, column: FindingReportColumn) -> None:
        """
        Write each field as its own block, with a bold label.

        Args:
            fields (tuple[FindingReportField, ...]): The fields.
            column (FindingReportColumn): Unused: Markdown has one column, which the layout orders.
        """
        self._blocks.extend(_markdown_field(field) for field in fields)

    def write_value(self, value: str) -> None:
        """
        Write a value as a block of escaped prose.

        Args:
            value (str): The authored text.
        """
        self._blocks.append(_markdown_text(value))

    def write_paths(self, paths: tuple[FindingReportPath, ...], *, label: str) -> None:
        """
        Write the paths as a numbered list, each with its steps and, below it, its description.

        Args:
            paths (tuple[FindingReportPath, ...]): The paths.
            label (str): The list's label.
        """
        lines = [f"**{_markdown_inline(label)}:**", ""]
        for index, path in enumerate(paths, start=1):
            steps = PATH_STEP_SEPARATOR.join(_markdown_step(step) for step in path.steps)
            # The bold name keeps authored text from starting a nested list inside the item.
            marker = f"{index}. "
            lines.append(f"{marker}**{_markdown_inline(path.name)}** ({_markdown_inline(path.status)}): {steps}")
            if path.description_field is not None:
                lines.append(_markdown_sub_item(_markdown_field(path.description_field), indent=len(marker)))
        self._blocks.append("\n".join(lines))

    def write_evidence(self, evidence: tuple[FindingReportEvidence, ...], *, label: str) -> None:
        """
        Write the evidence as a bulleted list of linked or bold titles, each with its fields as sub-items.

        Args:
            evidence (tuple[FindingReportEvidence, ...]): The evidence.
            label (str): The list's label.
        """
        lines = [f"**{_markdown_inline(label)}:**", ""]
        for entry in evidence:
            title = _markdown_inline(entry.title)
            if entry.link_url is not None:
                lines.append(f"- [{title}](<{_MARKDOWN_DESTINATION_UNSAFE.sub(_percent_encode, entry.link_url)}>)")
            else:
                lines.append(f"- **{title}**")
            items = [DETAIL_SEPARATOR.join(_markdown_field(field) for field in entry.summary)] if entry.summary else []
            items.extend(_markdown_field(field) for field in entry.details)
            if entry.note:
                items.append(_markdown_inline(entry.note))
            lines.extend(_markdown_sub_item(item) for item in items)
        self._blocks.append("\n".join(lines))

    def finish(self) -> str:
        """
        Join the blocks with blank lines.

        Returns:
            str: The Markdown, ending in a newline, or an empty string if nothing was written.
        """
        return "\n\n".join(self._blocks) + "\n" if self._blocks else ""


class MarkdownFindingReportPrinter(PrinterBase):
    """
    Markdown printer for a report of an Operation's findings.

    Renders the report with ``MarkdownFindingReportFormat`` and writes it to a sink.
    """

    def __init__(self, *, sink: Sink | None = None) -> None:
        """
        Initialize the markdown finding report printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
        """
        super().__init__(sink=sink)
        self._format = MarkdownFindingReportFormat()

    async def render_async(self, report: FindingReport) -> str:
        """
        Render the report as a Markdown document.

        Each finding lists its severity, status, and Assessment fields, then its Finding fields, its paths, and its
        evidence as bullets, followed by its sub-findings.

        Args:
            report (FindingReport): The findings to render.

        Returns:
            str: The Markdown document.
        """
        return self._format.render_report(report)


def _markdown_step(step: FindingReportStep) -> str:
    text = _markdown_inline(step.label)
    return f"{text} ({_markdown_inline(step.note)})" if step.note else text


def _markdown_sub_item(text: str, *, indent: int = 2) -> str:
    # Continuation lines are indented to the sub-item's content so they stay inside it.
    first, *rest = text.split("\n")
    prefix = " " * indent
    return "\n".join([f"{prefix}- {first}", *(f"{prefix}  {line}" if line else "" for line in rest)])


def _markdown_field(field: FindingReportField) -> str:
    return f"**{_markdown_inline(field.label)}:** {_markdown_prose(field.value)}"


def _markdown_inline(value: str) -> str:
    """
    Make text safe to place after other text on a Markdown line.

    Returns:
        str: The text on one line, with Markdown and HTML syntax characters escaped.
    """
    return _MARKDOWN_SPECIAL.sub(r"\\\g<0>", re.sub(r"\n+", " ", plain_text(value)))


def _markdown_text(value: str) -> str:
    """
    Keep text's lines and paragraphs as a block of its own, without letting any line start Markdown or HTML syntax.

    Returns:
        str: Escaped lines, joined by hard line breaks, with one blank line between paragraphs.
    """
    return _MARKDOWN_BLOCK_MARKER.sub(r"\1\\", _markdown_prose(value))


def _markdown_prose(value: str) -> str:
    """
    Keep a labelled value's lines and paragraphs without letting any line start Markdown or HTML syntax.

    Returns:
        str: Escaped lines, joined by hard line breaks, with one blank line between paragraphs.
    """
    paragraphs: list[list[str]] = [[]]
    for line in plain_text(value).split("\n"):
        text = line.lstrip(" \t")
        if text:
            paragraphs[-1].append(_MARKDOWN_SPECIAL.sub(r"\\\g<0>", text))
        elif paragraphs[-1]:
            paragraphs.append([])
    first, *rest = "\n\n".join("\\\n".join(lines) for lines in paragraphs if lines).split("\n")
    # The first line follows the label, so only later lines can start a list or heading.
    return "\n".join([first, *(_MARKDOWN_BLOCK_MARKER.sub(r"\1\\", line) for line in rest)])


def _percent_encode(match: re.Match[str]) -> str:
    return quote(match.group(0), safe="")
