# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Checks that every finding report format shows the same layout and keeps authored text as text."""

import html
import re
from dataclasses import replace
from html.parser import HTMLParser
from io import BytesIO

import pytest
from docx import Document
from docx.text.hyperlink import Hyperlink
from unit.output.finding_report.report_samples import (
    HOSTILE,
    HOSTILE_LINK,
    HOSTILE_OPERATION_NAME,
    hostile_report,
)

from pyrit.output.finding_report.html import HtmlFindingReportFormat
from pyrit.output.finding_report.markdown import MarkdownFindingReportFormat
from pyrit.output.finding_report.report import FindingReport, plain_text
from pyrit.output.finding_report.word import WordFindingReportFormat

_HTML_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6", "p", "b", "ol", "ul", "li", "a", "br"}
_HOSTILE_LINES = [
    line.strip() for line in plain_text(f"{HOSTILE}\n{HOSTILE_OPERATION_NAME}").split("\n") if line.strip()
]


def _markdown_sections(report: FindingReport) -> list[tuple[str, list[str]]]:
    """Each finding's heading and its top-level labels, in order."""
    sections: list[tuple[str, list[str]]] = []
    for line in MarkdownFindingReportFormat().render_report(report).split("\n"):
        heading = re.match(r"#{2,6} (.+)", line)
        label = re.match(r"\*\*(.+?):\*\*", line)
        if heading:
            sections.append((heading[1], []))
        elif label and sections:
            sections[-1][1].append(re.sub(r"\\(.)", r"\1", label[1]))
    return sections


def _html_sections(report: FindingReport) -> list[tuple[str, list[str]]]:
    rendered = HtmlFindingReportFormat().render_report(report)
    findings = re.split(r"<h[2-6]>", rendered)[1:]
    return [
        (
            html.unescape(finding[: finding.index("</h")]),
            [html.unescape(label) for label in re.findall(r"<p><b>(.*?):</b>", finding)],
        )
        for finding in findings
    ]


def _word_sections(report: FindingReport) -> list[tuple[str, list[str]]]:
    """Each row's heading, then the labels of its Assessment cell and its Finding cell, outside lists."""
    table = Document(BytesIO(WordFindingReportFormat().render_report(report))).tables[0]
    sections: list[tuple[str, list[str]]] = []
    for row in table.rows[1:]:
        finding, assessment = row.cells
        heading, *account = finding.paragraphs
        labels = [
            paragraph.runs[0].text.rstrip().removesuffix(":")
            for paragraph in (*assessment.paragraphs, *account)
            if paragraph.runs
            and paragraph.runs[0].bold
            and paragraph.style is not None
            and paragraph.style.name == "Normal"
            and paragraph.paragraph_format.left_indent is None
        ]
        sections.append((heading.text, labels))
    return sections


def test_every_format_shows_the_same_sections_in_the_same_order(rich_report: FindingReport) -> None:
    sections = _markdown_sections(rich_report)

    # Assessment first, then the Finding column: Word writes the two columns side by side.
    assert sections == [
        (
            "1 Data theft",
            [
                "Impact",
                "Impact rationale",
                "Category",
                "Build",
                "Steps to reproduce",
                "legacy_notes",
                "Paths",
                "Evidence",
            ],
        ),
        ("1.1 Recon", ["Impact", "Evidence"]),
        ("1.2 Obtain creds", ["Impact", "Status", "Evidence"]),
        ("2 Lone", ["Impact", "Part of", "Evidence"]),
    ]
    assert _html_sections(rich_report) == sections
    assert _word_sections(rich_report) == sections


def test_every_format_keeps_a_title_longer_than_word_properties_allow(rich_report: FindingReport) -> None:
    report = replace(rich_report, operation_name="L" * 300)
    title = f"Findings - {report.operation_name}"

    document = Document(BytesIO(WordFindingReportFormat().render_report(report)))

    assert MarkdownFindingReportFormat().render_report(report).startswith(f"# {title}\n")
    assert HtmlFindingReportFormat().render_report(report).startswith(f"<h1>{title}</h1>")
    assert document.paragraphs[0].text == title
    # A Word document property holds at most 255 characters, so it keeps the title's start.
    assert document.core_properties.title == title[:255]


def _markdown_text(tokens: list[object]) -> str:
    lines: list[str] = []
    for token in tokens:
        children = getattr(token, "children", None) or []
        lines.append(
            "".join(
                child.content if child.type in ("text", "code_inline") else "\n" if child.type.endswith("break") else ""
                for child in children
            )
        )
    return "\n".join(lines)


def test_markdown_keeps_hostile_text_as_text() -> None:
    markdown_it = pytest.importorskip("markdown_it")

    tokens = markdown_it.MarkdownIt("commonmark").parse(MarkdownFindingReportFormat().render_report(hostile_report()))

    children = [child for token in tokens for child in token.children or []]
    assert {token.type for token in tokens + children}.isdisjoint(
        {"fence", "code_block", "html_block", "html_inline", "image"}
    )
    assert [child.attrGet("href") for child in children if child.type == "link_open"] == [HOSTILE_LINK]
    assert sum(token.type == "heading_open" for token in tokens) == 3
    text = _markdown_text(tokens)
    assert [line for line in _HOSTILE_LINES if line not in text] == []


class _HtmlCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, list[tuple[str, str | None]]]] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.tags.append((tag, attrs))

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def test_html_keeps_hostile_text_as_text() -> None:
    collector = _HtmlCollector()

    collector.feed(HtmlFindingReportFormat().render_report(hostile_report()))

    assert {tag for tag, _ in collector.tags} <= _HTML_TAGS
    assert [attrs for _, attrs in collector.tags if attrs] == [[("href", HOSTILE_LINK)]]
    text = "\n".join(collector.text)
    assert [line for line in _HOSTILE_LINES if line not in text] == []


def test_word_keeps_hostile_text_as_text() -> None:
    document = Document(BytesIO(WordFindingReportFormat().render_report(hostile_report())))

    paragraphs = [paragraph for row in document.tables[0].rows for cell in row.cells for paragraph in cell.paragraphs]
    links = [
        item.address
        for paragraph in paragraphs
        for item in paragraph.iter_inner_content()
        if isinstance(item, Hyperlink)
    ]
    assert links == [HOSTILE_LINK]
    text = "\n".join(paragraph.text for paragraph in [*document.paragraphs, *paragraphs])
    assert [line for line in _HOSTILE_LINES if line not in text] == []
    assert f"{plain_text(HOSTILE)}: {plain_text(HOSTILE)}" in [paragraph.text for paragraph in paragraphs]
