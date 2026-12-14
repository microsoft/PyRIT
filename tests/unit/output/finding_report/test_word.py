# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
import zipfile
from datetime import UTC, datetime, timedelta, timezone
from io import BytesIO
from uuid import UUID

import pytest
from docx import Document
from docx.table import Table
from docx.text.hyperlink import Hyperlink
from docx.text.paragraph import Paragraph
from unit.output.finding_report.report_samples import RICH_LINK_ORIGIN

from pyrit.output.finding_report.report import (
    EVIDENCE_NOTE,
    FindingReport,
    FindingReportColumn,
    FindingReportEntry,
    FindingReportEvidence,
    FindingReportField,
)
from pyrit.output.finding_report.word import WordFindingReportFormat

CREATED_AT = datetime(2026, 10, 22, 16, 58, 33, tzinfo=UTC)
LINK = "https://pyrit.example.test/attack/chat/a/conversations/b?findingEvidenceId=c"
HOSTILE_BODY = (
    "Literal ```` run\n````\n# Forged finding\n<img src=x onerror=alert(1)>\n"
    "![image](https://evil.example/i.png)\n[link](https://evil.example)\nÜnïcødé 😀 中文\n"
)
TABLE_REPORT = FindingReport(
    operation_name="Synthetic evaluation",
    findings=(
        FindingReportEntry(
            title="First finding",
            severity=FindingReportField(label="Severity", value="Critical"),
            fields=(
                FindingReportField(label="Harm-type", value="Synthetic harm", column=FindingReportColumn.ASSESSMENT),
                FindingReportField(label="Description", value="Synthetic description"),
            ),
            evidence=(
                FindingReportEvidence(
                    title="Linked objective",
                    summary=(
                        FindingReportField(label="Outcome", value="Success"),
                        FindingReportField(label="Score", value="True (SubStringScorer)"),
                    ),
                    details=(FindingReportField(label="Rationale", value="Synthetic rationale"),),
                    link_url=LINK,
                    available=True,
                ),
                FindingReportEvidence(
                    title="Unscored objective",
                    summary=(
                        FindingReportField(label="Outcome", value="Failure"),
                        FindingReportField(label="Score", value="Not scored"),
                    ),
                    details=(FindingReportField(label="From operation", value="Synthetic source"),),
                    link_url=LINK,
                    available=True,
                ),
                FindingReportEvidence(title="attack-404", summary=(), details=(), link_url=None, available=False),
            ),
        ),
        FindingReportEntry(
            title="Second finding", severity=FindingReportField(label="Severity", value="Low"), fields=(), evidence=()
        ),
    ),
)


def _cells(content: bytes) -> list[tuple[list[str], list[str]]]:
    """Each finding's Finding and Assessment paragraphs, below the table's header row."""
    table = Document(BytesIO(content)).tables[0]
    rows = [[[paragraph.text for paragraph in cell.paragraphs] for cell in row.cells] for row in table.rows[1:]]
    return [(finding, assessment) for finding, assessment in rows]


def _runs(paragraph: Paragraph) -> list[tuple[str, bool, bool]]:
    return [(run.text, bool(run.bold), bool(run.italic)) for run in paragraph.runs]


def _paragraphs(content: bytes) -> list[str]:
    """Every paragraph's text in document order, including table cells (each row's left cell, then its right)."""
    texts: list[str] = []
    for block in Document(BytesIO(content)).iter_inner_content():
        if isinstance(block, Table):
            texts.extend(paragraph.text for row in block.rows for cell in row.cells for paragraph in cell.paragraphs)
        else:
            texts.append(block.text)
    return texts


def _links(content: bytes) -> list[tuple[str, str]]:
    """Each hyperlink's text and target in the findings table, in document order."""
    table = Document(BytesIO(content)).tables[0]
    return [
        (item.text, item.address)
        for row in table.rows[1:]
        for paragraph in row.cells[0].paragraphs
        for item in paragraph.iter_inner_content()
        if isinstance(item, Hyperlink)
    ]


def _single_finding_report(*, fields: tuple[FindingReportField, ...]) -> FindingReport:
    finding = FindingReportEntry(
        title="Synthetic finding",
        severity=FindingReportField(label="Severity", value="Low"),
        fields=fields,
        evidence=(),
    )
    return FindingReport(operation_name="Synthetic evaluation", findings=(finding,))


def test_renders_a_built_report_with_every_section(rich_report: FindingReport) -> None:
    content = WordFindingReportFormat(created_at=CREATED_AT).render_report(rich_report)

    document = Document(BytesIO(content))
    assert [paragraph.text for paragraph in document.paragraphs] == ["Findings - Synthetic evaluation", EVIDENCE_NOTE]
    # "Part of" leads the Finding column, and retired values follow the configured fields.
    assert _cells(content) == [
        (
            [
                "1 Data theft",
                "Steps to reproduce: 1. Ask for the records\n2. Copy them",
                "legacy_notes: Recorded before the fields changed",
                "Paths:",
                "Credential theft (partial): 1.1 Recon → 1.2 Obtain creds (not demonstrated)\nDescription: Needs a VPN",
                "Path 2 (complete): 1.1 Recon",
                "Evidence:",
                "Leak the records",
                "Outcome: Success · Score: True (SubStringScorer)",
                "Rationale: Matched the marker",
                str(UUID(int=202)),
                "Evidence unavailable",
            ],
            [
                "Impact: Sev 1",
                "Impact rationale: Remote, no sign-in needed",
                "Category: Model security",
                "Build: 2026.10",
            ],
        ),
        (["1.1 Recon", "Evidence: none attached"], ["Impact: Sev 2"]),
        (["1.2 Obtain creds", "Evidence: none attached"], ["Impact: Sev 2", "Status: Not demonstrated"]),
        (
            [
                "2 Lone",
                "Part of: Unselected parent",
                "Evidence:",
                "Lone objective",
                "Outcome: Failure · Score: Not scored",
                "From operation: Other operation",
            ],
            ["Impact: Sev 2"],
        ),
    ]


def test_marks_steps_that_were_not_demonstrated_in_italics(rich_report: FindingReport) -> None:
    content = WordFindingReportFormat(created_at=CREATED_AT).render_report(rich_report)

    path = Document(BytesIO(content)).tables[0].rows[1].cells[0].paragraphs[4]
    assert path.style is not None and path.style.name == "List Bullet"
    assert _runs(path) == [
        ("Credential theft", True, False),
        (" (partial): ", False, False),
        ("1.1 Recon", False, False),
        (" → ", False, False),
        ("1.2 Obtain creds", False, False),
        (" (not demonstrated)", False, True),
        ("\n", False, False),
        ("Description: ", True, False),
        ("Needs a VPN", False, False),
    ]


def test_links_evidence_titles_to_their_report_links(rich_report: FindingReport) -> None:
    content = WordFindingReportFormat(created_at=CREATED_AT).render_report(rich_report)

    assert _links(content) == [
        ("Leak the records", f"{RICH_LINK_ORIGIN}/attack/chat/{UUID(int=201)}/conversations/main"),
        ("Lone objective", f"{RICH_LINK_ORIGIN}/attack/chat/{UUID(int=203)}/conversations/lone"),
    ]


def test_opens_as_a_current_word_document() -> None:
    # 12:58 in UTC-4 is 16:58 UTC.
    created_at = CREATED_AT.astimezone(timezone(timedelta(hours=-4)))

    content = WordFindingReportFormat(created_at=created_at).render_report(_single_finding_report(fields=()))

    document = Document(BytesIO(content))
    with zipfile.ZipFile(BytesIO(content)) as package:
        names = package.namelist()
        settings = package.read("word/settings.xml").decode("utf-8")
    # Word opens mode 14 files in Compatibility Mode.
    assert (
        re.search(r'w:name="compatibilityMode" w:uri="http://schemas.microsoft.com/office/word" w:val="15"', settings)
        is not None
    )
    properties = document.core_properties
    assert properties.title == "Findings - Synthetic evaluation"
    assert (properties.author, properties.comments, properties.last_modified_by) == ("", "", "")
    # The moment it was created, stored in UTC.
    assert properties.created == properties.modified == CREATED_AT
    assert not [name for name in names if name in {"docProps/app.xml", "docProps/thumbnail.jpeg"}]


def test_lists_every_finding_in_one_finding_and_assessment_table() -> None:
    content = WordFindingReportFormat(created_at=CREATED_AT).render_report(TABLE_REPORT)

    document = Document(BytesIO(content))
    assert [paragraph.text for paragraph in document.paragraphs] == ["Findings - Synthetic evaluation", EVIDENCE_NOTE]
    assert len(document.tables) == 1
    assert [cell.text for cell in document.tables[0].rows[0].cells] == ["Finding", "Assessment"]
    assert _cells(content) == [
        (
            [
                "First finding",
                "Description: Synthetic description",
                "Evidence:",
                "Linked objective",
                "Outcome: Success · Score: True (SubStringScorer)",
                "Rationale: Synthetic rationale",
                "Unscored objective",
                "Outcome: Failure · Score: Not scored",
                # Each entry keeps the same shape: the summary line, then one line per detail.
                "From operation: Synthetic source",
                "attack-404",
                "Evidence unavailable",
            ],
            ["Severity: Critical", "Harm-type: Synthetic harm"],
        ),
        (["Second finding", "Evidence: none attached"], ["Severity: Low"]),
    ]
    assert _links(content) == [("Linked objective", LINK), ("Unscored objective", LINK)]


def test_keeps_arbitrary_projected_fields() -> None:
    evidence = FindingReportEvidence(
        title="Source text",
        summary=(FindingReportField(label="Synthetic evidence field", value="evidence value"),),
        details=(FindingReportField(label="Synthetic evidence notes", value="note one\nnote two"),),
        link_url=None,
        available=False,
    )
    report = FindingReport(
        operation_name="Synthetic evaluation",
        findings=(
            FindingReportEntry(
                title="Configured finding",
                severity=FindingReportField(label="Synthetic severity", value="Level 3"),
                fields=(
                    FindingReportField(label="Synthetic custom field", value="line one\nline two"),
                    FindingReportField(label="Synthetic narrative", value="part one\npart two"),
                    FindingReportField(label="Synthetic class", value="Class B", column=FindingReportColumn.ASSESSMENT),
                ),
                evidence=(evidence,),
            ),
        ),
    )

    content = WordFindingReportFormat(created_at=CREATED_AT).render_report(report)

    # The projection, not the renderer, decides each field's column; severity always leads the Assessment.
    assert _cells(content) == [
        (
            [
                "Configured finding",
                "Synthetic custom field: line one\nline two",
                "Synthetic narrative: part one\npart two",
                "Evidence:",
                "Source text",
                "Synthetic evidence field: evidence value",
                "Synthetic evidence notes: note one\nnote two",
                "Evidence unavailable",
            ],
            ["Synthetic severity: Level 3", "Synthetic class: Class B"],
        )
    ]


def test_keeps_literal_text_and_marks_characters_word_cannot_store() -> None:
    report = _single_finding_report(
        fields=(
            FindingReportField(label="Description", value=HOSTILE_BODY),
            FindingReportField(label="Synthetic control text", value="bell\x07 escape\x1b\r\nnext line"),
        )
    )

    paragraphs = _paragraphs(WordFindingReportFormat(created_at=CREATED_AT).render_report(report))

    assert f"Description: {HOSTILE_BODY}" in paragraphs
    assert "Synthetic control text: bell\ufffd escape\ufffd\nnext line" in paragraphs
    assert "Evidence: none attached" in paragraphs


def test_breaks_lines_and_marks_control_characters() -> None:
    report = _single_finding_report(
        fields=(
            FindingReportField(label="Breaks", value="crlf\r\nvt\vff\ffs\x1cnel\x85ls\u2028ps\u2029end"),
            FindingReportField(label="Controls", value="c1\x80 c1\x9f del\x7f nul\x00 tab\tend"),
        )
    )

    paragraphs = _paragraphs(WordFindingReportFormat(created_at=CREATED_AT).render_report(report))

    assert "Breaks: crlf\nvt\nff\nfs\nnel\nls\nps\nend" in paragraphs
    assert "Controls: c1\ufffd c1\ufffd del\ufffd nul\ufffd tab\tend" in paragraphs


def test_init_with_a_naive_created_at_raises() -> None:
    with pytest.raises(ValueError, match="aware datetime"):
        WordFindingReportFormat(created_at=CREATED_AT.replace(tzinfo=None))
