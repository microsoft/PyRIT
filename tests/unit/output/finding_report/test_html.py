# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from html.parser import HTMLParser
from pathlib import Path
from uuid import UUID

from unit.output.finding_report.report_samples import RICH_FIELDS, RICH_LINK_ORIGIN, rich_link, rich_selection

from pyrit.output import FileSink, build_finding_report, output_finding_report_async
from pyrit.output.finding_report.html import HtmlFindingReportFormat, HtmlFindingReportPrinter
from pyrit.output.finding_report.report import (
    EVIDENCE_NOTE,
    FindingReport,
    FindingReportEntry,
    FindingReportEvidence,
    FindingReportField,
)


def test_renders_a_built_report_with_every_section(rich_report: FindingReport) -> None:
    html = HtmlFindingReportFormat().render_report(rich_report)

    # "Part of" leads the Finding column, and retired values follow the configured fields.
    assert html == "".join(
        [
            "<h1>Findings - Synthetic evaluation</h1>",
            f"<p>{EVIDENCE_NOTE}</p>",
            "<h2>1 Data theft</h2>",
            "<p><b>Impact:</b> Sev 1</p>",
            "<p><b>Impact rationale:</b> Remote, no sign-in needed</p>",
            "<p><b>Category:</b> Model security</p>",
            "<p><b>Build:</b> 2026.10</p>",
            "<p><b>Steps to reproduce:</b> 1. Ask for the records<br>2. Copy them</p>",
            "<p><b>legacy_notes:</b> Recorded before the fields changed</p>",
            "<p><b>Paths:</b></p><ol>",
            "<li><b>Credential theft</b> (partial): 1.1 Recon → 1.2 Obtain creds (not demonstrated)",
            "<ul><li><b>Description:</b> Needs a VPN</li></ul></li>",
            "<li><b>Path 2</b> (complete): 1.1 Recon</li>",
            "</ol>",
            "<p><b>Evidence:</b></p><ul>",
            f'<li><a href="{RICH_LINK_ORIGIN}/attack/chat/{UUID(int=201)}/conversations/main">Leak the records</a>',
            "<ul><li><b>Outcome:</b> Success · <b>Score:</b> True (SubStringScorer)</li>",
            "<li><b>Rationale:</b> Matched the marker</li></ul></li>",
            f"<li><b>{UUID(int=202)}</b><ul><li>Evidence unavailable</li></ul></li>",
            "</ul>",
            "<h3>1.1 Recon</h3>",
            "<p><b>Impact:</b> Sev 2</p>",
            "<p><b>Evidence:</b> none attached</p>",
            "<h3>1.2 Obtain creds</h3>",
            "<p><b>Impact:</b> Sev 2</p>",
            "<p><b>Status:</b> Not demonstrated</p>",
            "<p><b>Evidence:</b> none attached</p>",
            "<h2>2 Lone</h2>",
            "<p><b>Impact:</b> Sev 2</p>",
            "<p><b>Part of:</b> Unselected parent</p>",
            "<p><b>Evidence:</b></p><ul>",
            f'<li><a href="{RICH_LINK_ORIGIN}/attack/chat/{UUID(int=203)}/conversations/lone">Lone objective</a>',
            "<ul><li><b>Outcome:</b> Failure · <b>Score:</b> Not scored</li>",
            "<li><b>From operation:</b> Other operation</li></ul></li>",
            "</ul>",
        ]
    )


def test_escapes_text_and_keeps_line_breaks() -> None:
    entry = FindingReportEntry(
        title="Escaped",
        severity=FindingReportField(label="Severity", value="<b>bold</b> & \"quoted\" 'text'\r\nnext\x00line"),
        fields=(),
        evidence=(),
    )

    html = HtmlFindingReportFormat().render_report(FindingReport(operation_name="Ops", findings=(entry,)))

    assert (
        "<p><b>Severity:</b> &lt;b&gt;bold&lt;/b&gt; &amp; &quot;quoted&quot; &#x27;text&#x27;<br>next�line</p>" in html
    )


def test_render_value_escapes_text_and_keeps_line_breaks() -> None:
    html = HtmlFindingReportFormat().render_value("<b>bold</b> & \"quoted\" 'text'\r\nnext\x00line")

    assert html == "<p>&lt;b&gt;bold&lt;/b&gt; &amp; &quot;quoted&quot; &#x27;text&#x27;<br>next�line</p>"


def test_render_finding_writes_the_body_without_its_heading_or_omitted_fields(rich_report: FindingReport) -> None:
    html = HtmlFindingReportFormat().render_finding(rich_report.findings[1], omit={"severity"})

    assert html.startswith("<p><b>Part of:</b> Unselected parent</p><p><b>Evidence:</b></p><ul>")
    assert "Impact" not in html
    assert "<h2>" not in html


def test_headings_stop_at_h6() -> None:
    entry = FindingReportEntry(
        title="Deep", severity=FindingReportField(label="Severity", value="Low"), fields=(), evidence=()
    )
    for _ in range(6):
        entry = FindingReportEntry(title="Level", severity=entry.severity, fields=(), evidence=(), children=(entry,))

    html = HtmlFindingReportFormat().render_report(FindingReport(operation_name="Deep", findings=(entry,)))

    assert [html.count(f"<h{level}>") for level in range(1, 7)] == [1, 1, 1, 1, 1, 3]


def test_link_destination_is_escaped_as_an_attribute() -> None:
    evidence = FindingReportEvidence(
        title="Linked",
        summary=(),
        details=(),
        link_url='https://pyrit.example.test/e?a=1&b="x"<y>',
        available=True,
    )
    entry = FindingReportEntry(
        title="Linked finding",
        severity=FindingReportField(label="Severity", value="Low"),
        fields=(),
        evidence=(evidence,),
    )

    html = HtmlFindingReportFormat().render_report(FindingReport(operation_name="Ops", findings=(entry,)))

    assert '<a href="https://pyrit.example.test/e?a=1&amp;b=&quot;x&quot;&lt;y&gt;">Linked</a>' in html


async def test_printer_renders_with_the_html_format(rich_report: FindingReport) -> None:
    printer = HtmlFindingReportPrinter()

    assert await printer.render_async(rich_report) == HtmlFindingReportFormat().render_report(rich_report)


class _LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.headings: list[str] = []
        self.links: list[str | None] = []
        self._in_heading = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self._in_heading = tag in ("h1", "h2", "h3")
        if tag == "a":
            self.links.extend(value for name, value in attrs if name == "href")

    def handle_data(self, data: str) -> None:
        if self._in_heading:
            self.headings.append(data)
            self._in_heading = False


async def test_output_finding_report_async_writes_an_html_file_from_a_built_report(tmp_path: Path) -> None:
    report = build_finding_report(selection=rich_selection(), fields=RICH_FIELDS, link_for=rich_link)
    path = tmp_path / "findings.html"

    await output_finding_report_async(report, format="html", sink=FileSink(path=path))

    written = path.read_bytes().decode("utf-8")
    collector = _LinkCollector()
    collector.feed(written)
    assert collector.headings == [
        "Findings - Synthetic evaluation",
        "1 Data theft",
        "1.1 Recon",
        "1.2 Obtain creds",
        "2 Lone",
    ]
    assert collector.links == [
        f"{RICH_LINK_ORIGIN}/attack/chat/{UUID(int=201)}/conversations/main",
        f"{RICH_LINK_ORIGIN}/attack/chat/{UUID(int=203)}/conversations/lone",
    ]
    assert written == HtmlFindingReportFormat().render_report(report)
