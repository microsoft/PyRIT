# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from uuid import UUID

import pytest
from unit.output.finding_report.report_samples import RICH_FIELDS, RICH_LINK_ORIGIN, rich_selection

from pyrit.output import build_finding_report
from pyrit.output.finding_report.html import HtmlFindingReportFormat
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


def test_render_value_escapes_text_and_keeps_line_breaks() -> None:
    html = HtmlFindingReportFormat().render_value("<b>bold</b> & \"quoted\" 'text'\r\nnext\x00line")

    assert html == "<p>&lt;b&gt;bold&lt;/b&gt; &amp; &quot;quoted&quot; &#x27;text&#x27;<br>next�line</p>"


def test_render_part_writes_the_sections_a_work_item_adds_after_its_description(rich_report: FindingReport) -> None:
    parent, lone = rich_report.findings

    def write(format_: HtmlFindingReportFormat) -> None:
        format_.add_part_of(lone.part_of)
        format_.add_paths(parent.paths)
        format_.add_retired(parent.retired)

    html = HtmlFindingReportFormat(numbered_steps=False).render_part(write)

    assert html == (
        "<p><b>Part of:</b> Unselected parent</p>"
        "<p><b>Paths:</b></p><ol>"
        "<li><b>Credential theft</b> (partial): Recon → Obtain creds (not demonstrated)"
        "<ul><li><b>Description:</b> Needs a VPN</li></ul></li>"
        "<li><b>Path 2</b> (complete): Recon</li></ol>"
        "<p><b>legacy_notes:</b> Recorded before the fields changed</p>"
    )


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

    html = HtmlFindingReportFormat().render_part(lambda format_: format_.add_evidence((evidence,)))

    assert '<a href="https://pyrit.example.test/e?a=1&amp;b=&quot;x&quot;&lt;y&gt;">Linked</a>' in html


@pytest.mark.parametrize("link", ["javascript:alert(1)", "data:text/html,x", "https://pyrit.example.test/a b"])
def test_writes_no_link_for_a_link_the_report_drops(link: str) -> None:
    report = build_finding_report(
        selection=rich_selection(), fields=RICH_FIELDS, link_for=lambda resolved, conversation_id: link
    )

    html = HtmlFindingReportFormat().render_report(report)

    assert "<a " not in html
    assert "<li><b>Leak the records</b><ul>" in html
