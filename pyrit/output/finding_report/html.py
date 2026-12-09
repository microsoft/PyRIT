# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The finding report layout as an HTML fragment."""

import html
import re

from pyrit.output.finding_report.format import (
    FindingReportEvidenceView,
    FindingReportFormat,
    FindingReportPathView,
    FindingReportStepView,
)
from pyrit.output.finding_report.report import (
    DETAIL_SEPARATOR,
    PATH_STEP_SEPARATOR,
    FindingReportColumn,
    FindingReportField,
    plain_text,
)

# The report title is h1, so findings start at h2 and sub-findings nest until HTML's deepest heading.
_FINDING_HEADING_LEVEL = 2
_DEEPEST_HEADING_LEVEL = 6


class HtmlFindingReportFormat(FindingReportFormat[str]):
    """
    The finding report layout as an HTML fragment, such as for a work item's rich-text field.

    Lays a finding out like the Markdown format, Assessment first, with paragraphs, lists, and headings. Every
    authored text is escaped, line breaks become ``<br>``, and links come from the report, which keeps only ``http``
    and ``https`` links.
    """

    def start(self) -> None:
        """Begin a render without markup."""
        self._parts: list[str] = []

    def start_report(self, *, title: str, note: str) -> None:
        """
        Write the report's title as the only h1, and its note.

        Args:
            title (str): The report's title.
            note (str): The note under the title.
        """
        self._parts.extend([f"<h1>{_html_inline(title)}</h1>", f"<p>{_html(note)}</p>"])

    def start_finding(self, *, heading: str, depth: int) -> None:
        """
        Write a finding's heading, one level deeper for each level of sub-finding, down to h6.

        Args:
            heading (str): The finding's numbered title.
            depth (int): 0 for a top-level finding.
        """
        level = min(_FINDING_HEADING_LEVEL + depth, _DEEPEST_HEADING_LEVEL)
        self._parts.append(f"<h{level}>{_html_inline(heading)}</h{level}>")

    def write_fields(self, fields: tuple[FindingReportField, ...], *, column: FindingReportColumn) -> None:
        """
        Write each field as a paragraph with a bold label.

        Args:
            fields (tuple[FindingReportField, ...]): The fields.
            column (FindingReportColumn): Unused: HTML has one column, which the layout orders.
        """
        self._parts.extend(f"<p>{_html_field(field)}</p>" for field in fields)

    def write_value(self, value: str) -> None:
        """
        Write a value as an escaped paragraph.

        Args:
            value (str): The authored text.
        """
        self._parts.append(f"<p>{_html(value)}</p>")

    def write_paths(self, paths: tuple[FindingReportPathView, ...], *, label: str) -> None:
        """
        Write the paths as a numbered list, each with its steps and, below it, its description.

        Args:
            paths (tuple[FindingReportPathView, ...]): The paths.
            label (str): The list's label.
        """
        items = []
        for path in paths:
            steps = PATH_STEP_SEPARATOR.join(_html_step(step) for step in path.steps)
            item = f"<b>{_html_inline(path.name)}</b> ({_html_inline(path.status)}): {steps}"
            if path.description is not None:
                item += f"<ul><li>{_html_field(path.description)}</li></ul>"
            items.append(f"<li>{item}</li>")
        self._parts.append(f"<p><b>{_html_inline(label)}:</b></p><ol>{''.join(items)}</ol>")

    def write_evidence(self, evidence: tuple[FindingReportEvidenceView, ...], *, label: str) -> None:
        """
        Write the evidence as a list of linked or bold titles, each with its fields as sub-items.

        Args:
            evidence (tuple[FindingReportEvidenceView, ...]): The evidence.
            label (str): The list's label.
        """
        items = []
        for entry in evidence:
            title = _html_inline(entry.title)
            lead = (
                f'<a href="{html.escape(entry.link_url, quote=True)}">{title}</a>'
                if entry.link_url is not None
                else f"<b>{title}</b>"
            )
            lines = [DETAIL_SEPARATOR.join(_html_field(field) for field in entry.summary)] if entry.summary else []
            lines.extend(_html_field(field) for field in entry.details)
            if entry.note:
                lines.append(_html_inline(entry.note))
            details = f"<ul>{''.join(f'<li>{line}</li>' for line in lines)}</ul>" if lines else ""
            items.append(f"<li>{lead}{details}</li>")
        self._parts.append(f"<p><b>{_html_inline(label)}:</b></p><ul>{''.join(items)}</ul>")

    def finish(self) -> str:
        """
        Join the markup.

        Returns:
            str: The HTML fragment, or an empty string if nothing was written.
        """
        return "".join(self._parts)


def _html_step(step: FindingReportStepView) -> str:
    text = _html_inline(step.text)
    return f"{text} ({_html_inline(step.note)})" if step.note else text


def _html_field(field: FindingReportField) -> str:
    return f"<b>{_html_inline(field.label)}:</b> {_html(field.value)}"


def _html_inline(value: str) -> str:
    """
    Escape text for one line of HTML.

    Returns:
        str: The text with control characters marked, line breaks as spaces, and HTML escaped.
    """
    return html.escape(re.sub(r"\n+", " ", plain_text(value)))


def _html(value: str) -> str:
    """
    Escape authored text for HTML, keeping its line breaks.

    Returns:
        str: The text with control characters marked, HTML escaped, and line breaks as ``<br>``.
    """
    return html.escape(plain_text(value)).replace("\n", "<br>")
