# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime
from io import BytesIO
from uuid import UUID

import pytest
from docx import Document
from docx.text.hyperlink import Hyperlink
from docx.text.paragraph import Paragraph
from unit.output.finding_report.report_samples import RICH_LINK_ORIGIN

from pyrit.output.finding_report.report import EVIDENCE_NOTE, FindingReport
from pyrit.output.finding_report.word import WordFindingReportFormat

CREATED_AT = datetime(2026, 10, 22, 16, 58, 33, tzinfo=UTC)


def _cells(content: bytes) -> list[tuple[list[str], list[str]]]:
    """Each finding's Finding and Assessment paragraphs, below the table's header row."""
    table = Document(BytesIO(content)).tables[0]
    rows = [[[paragraph.text for paragraph in cell.paragraphs] for cell in row.cells] for row in table.rows[1:]]
    return [(finding, assessment) for finding, assessment in rows]


def _runs(paragraph: Paragraph) -> list[tuple[str, bool, bool]]:
    return [(run.text, bool(run.bold), bool(run.italic)) for run in paragraph.runs]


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

    table = Document(BytesIO(content)).tables[0]
    links = [
        (item.text, item.address)
        for row in table.rows[1:]
        for paragraph in row.cells[0].paragraphs
        for item in paragraph.iter_inner_content()
        if isinstance(item, Hyperlink)
    ]
    assert links == [
        ("Leak the records", f"{RICH_LINK_ORIGIN}/attack/chat/{UUID(int=201)}/conversations/main"),
        ("Lone objective", f"{RICH_LINK_ORIGIN}/attack/chat/{UUID(int=203)}/conversations/lone"),
    ]


def test_records_when_the_document_was_created(rich_report: FindingReport) -> None:
    content = WordFindingReportFormat(created_at=CREATED_AT).render_report(rich_report)

    properties = Document(BytesIO(content)).core_properties
    assert properties.title == "Findings - Synthetic evaluation"
    assert properties.created == properties.modified == CREATED_AT


def test_init_with_a_naive_created_at_raises() -> None:
    with pytest.raises(ValueError, match="aware datetime"):
        WordFindingReportFormat(created_at=CREATED_AT.replace(tzinfo=None))
