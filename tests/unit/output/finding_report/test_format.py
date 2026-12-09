# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS

from pyrit.output.finding_report.format import (
    FindingReportEvidenceView,
    FindingReportFormat,
    FindingReportPathView,
)
from pyrit.output.finding_report.markdown import MarkdownFindingReportFormat
from pyrit.output.finding_report.report import (
    FindingReport,
    FindingReportColumn,
    FindingReportEntry,
    FindingReportField,
)
from pyrit.output.finding_report.word import WordFindingReportFormat


class _RecordingFormat(FindingReportFormat[list[tuple[object, ...]]]):
    """Records each hook call with the labels it was given, to test the layout without markup."""

    def start(self) -> None:
        self._calls: list[tuple[object, ...]] = []

    def start_report(self, *, title: str, note: str) -> None:
        self._calls.append(("report", title))

    def start_finding(self, *, heading: str, depth: int) -> None:
        self._calls.append(("finding", heading, depth))

    def write_fields(self, fields: tuple[FindingReportField, ...], *, column: FindingReportColumn) -> None:
        self._calls.append(("fields", column.value, *(field.label for field in fields)))

    def write_value(self, value: str) -> None:
        self._calls.append(("value", value))

    def write_paths(self, paths: tuple[FindingReportPathView, ...], *, label: str) -> None:
        self._calls.append(("paths", label, *(path.name for path in paths)))

    def write_evidence(self, evidence: tuple[FindingReportEvidenceView, ...], *, label: str) -> None:
        self._calls.append(("evidence", label, *(item.title for item in evidence)))

    def finish(self) -> list[tuple[object, ...]]:
        return self._calls


def test_render_report_lays_out_each_column_in_order_then_sub_findings(rich_report: FindingReport) -> None:
    calls = _RecordingFormat().render_report(rich_report)

    assert calls == [
        ("report", "Findings - Synthetic evaluation"),
        ("finding", "1 Data theft", 0),
        ("fields", "assessment", "Impact", "Impact rationale", "Category", "Build"),
        ("fields", "finding", "Steps to reproduce"),
        ("fields", "finding", "legacy_notes"),
        ("paths", "Paths", "Credential theft", "Path 2"),
        ("evidence", "Evidence", "Leak the records", "00000000-0000-0000-0000-0000000000ca"),
        ("finding", "1.1 Recon", 1),
        ("fields", "assessment", "Impact"),
        ("fields", "finding", "Evidence"),
        ("finding", "1.2 Obtain creds", 1),
        ("fields", "assessment", "Impact", "Status"),
        ("fields", "finding", "Evidence"),
        ("finding", "2 Lone", 0),
        ("fields", "assessment", "Impact"),
        ("fields", "finding", "Part of"),
        ("evidence", "Evidence", "Lone objective"),
    ]


def test_render_finding_leaves_out_its_heading_and_sub_findings(rich_report: FindingReport) -> None:
    calls = _RecordingFormat().render_finding(rich_report.findings[0])

    assert [call[0] for call in calls] == ["fields", "fields", "fields", "paths", "evidence"]


def test_render_finding_omits_fields_by_key_even_when_labels_repeat(rich_report: FindingReport) -> None:
    parent = rich_report.findings[0]
    # A retired value may share a current field's label; only its key tells them apart.
    entry = replace(parent, retired=(FindingReportField(label="Build", value="old", key="old_build"),))

    calls = _RecordingFormat().render_finding(entry, omit={"severity", "build", "steps", "unknown"})

    assert calls[:3] == [
        ("fields", "assessment", "Impact rationale", "Category"),
        ("fields", "finding", "Build"),
        ("paths", "Paths", "Credential theft", "Path 2"),
    ]


def test_render_finding_keeps_status_and_part_of_whatever_it_omits(rich_report: FindingReport) -> None:
    creds = replace(rich_report.findings[0].children[1], part_of="Data theft")

    calls = _RecordingFormat().render_finding(creds, omit={"severity"})

    assert calls == [
        ("fields", "assessment", "Status"),
        ("fields", "finding", "Part of"),
        ("fields", "finding", "Evidence"),
    ]


def test_render_part_writes_only_the_sections_it_adds(rich_report: FindingReport) -> None:
    lone = rich_report.findings[1]

    markdown = MarkdownFindingReportFormat().render_part(
        lambda format_: (format_.add_part_of(lone.part_of), format_.add_paths(lone.paths))
    )

    assert markdown == "**Part of:** Unselected parent\n"


def test_render_part_follows_a_value_with_sections(rich_report: FindingReport) -> None:
    def write(format_: MarkdownFindingReportFormat) -> None:
        format_.write_value("Customer records left the tenant.")
        format_.add_retired(rich_report.findings[0].retired)

    markdown = MarkdownFindingReportFormat().render_part(write)

    assert markdown == "Customer records left the tenant.\n\n**legacy\\_notes:** Recorded before the fields changed\n"


def test_render_part_of_nothing_is_empty() -> None:
    assert MarkdownFindingReportFormat().render_part(lambda format_: format_.add_part_of(None)) == ""


def test_render_value_escapes_every_line_without_a_label() -> None:
    markdown = MarkdownFindingReportFormat().render_value("- item\n# heading\n1. step")

    assert markdown == "\\- item\\\n\\# heading\\\n1\\. step\n"


@pytest.mark.parametrize(
    ("numbered_steps", "expected"),
    [
        (True, "1. **Credential theft** (partial): 1.1 Recon → 1.2 Obtain creds (not demonstrated)"),
        (False, "1. **Credential theft** (partial): Recon → Obtain creds (not demonstrated)"),
    ],
)
def test_numbered_steps_decides_whether_steps_show_their_number(
    rich_report: FindingReport, numbered_steps: bool, expected: str
) -> None:
    paths = rich_report.findings[0].paths

    markdown = MarkdownFindingReportFormat(numbered_steps=numbered_steps).render_part(
        lambda format_: format_.add_paths(paths)
    )

    assert expected in markdown.split("\n")


class _RendezvousFormat(MarkdownFindingReportFormat):
    """Holds each render at its first finding until another render reaches the same point."""

    def __init__(self, *, barrier: threading.Barrier) -> None:
        super().__init__()
        self._barrier = barrier

    def start_finding(self, *, heading: str, depth: int) -> None:
        if depth == 0 and heading.startswith("1 "):
            self._barrier.wait()
        super().start_finding(heading=heading, depth=depth)


def test_concurrent_renders_on_one_instance_keep_their_own_state(rich_report: FindingReport) -> None:
    other = FindingReport(
        operation_name="Other evaluation",
        findings=(
            FindingReportEntry(
                title="Other finding",
                severity=FindingReportField(label="Severity", value="Low"),
                fields=(),
                evidence=(),
                number="1",
            ),
        ),
    )
    shared = _RendezvousFormat(barrier=threading.Barrier(2, timeout=TEST_WATCHDOG_SECONDS))

    with ThreadPoolExecutor(max_workers=2) as pool:
        rendered = list(pool.map(shared.render_report, [rich_report, other]))

    assert rendered == [MarkdownFindingReportFormat().render_report(report) for report in (rich_report, other)]


@pytest.mark.parametrize(
    "render",
    [
        lambda format_, entry: format_.render_finding(entry),
        lambda format_, entry: format_.render_part(lambda part: part.add_paths(entry.paths)),
        lambda format_, entry: format_.render_value(entry.title),
    ],
)
def test_word_renders_only_whole_reports(
    rich_report: FindingReport, render: Callable[[WordFindingReportFormat, FindingReportEntry], object]
) -> None:
    with pytest.raises(NotImplementedError, match="whole reports only"):
        render(WordFindingReportFormat(), rich_report.findings[0])
