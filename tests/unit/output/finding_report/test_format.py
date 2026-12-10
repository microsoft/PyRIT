# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS

from pyrit.output.finding_report.format import (
    FindingReportEvidenceView,
    FindingReportFormat,
    FindingReportPathView,
    TextFindingReportFormat,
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


class _RecordingTextFormat(TextFindingReportFormat):
    """Records each hook call as a line of the labels it was given, to test single-finding renders without markup."""

    def start(self) -> None:
        self._lines: list[str] = []

    def start_report(self, *, title: str, note: str) -> None:
        self._lines.append(f"report|{title}")

    def start_finding(self, *, heading: str, depth: int) -> None:
        self._lines.append(f"finding|{heading}")

    def write_fields(self, fields: tuple[FindingReportField, ...], *, column: FindingReportColumn) -> None:
        self._lines.append("|".join(("fields", column.value, *(field.label for field in fields))))

    def write_value(self, value: str) -> None:
        self._lines.append(f"value|{value}")

    def write_paths(self, paths: tuple[FindingReportPathView, ...], *, label: str) -> None:
        self._lines.append("|".join(("paths", label, *(path.name for path in paths))))

    def write_evidence(self, evidence: tuple[FindingReportEvidenceView, ...], *, label: str) -> None:
        self._lines.append("|".join(("evidence", label, *(item.title for item in evidence))))

    def finish(self) -> str:
        return "\n".join(self._lines)


def test_render_finding_leaves_out_its_heading_and_sub_findings(rich_report: FindingReport) -> None:
    lines = _RecordingTextFormat().render_finding(rich_report.findings[0]).splitlines()

    assert lines == [
        "fields|assessment|Impact|Impact rationale|Category|Build",
        "fields|finding|Steps to reproduce",
        "fields|finding|legacy_notes",
        "paths|Paths|Credential theft|Path 2",
        "evidence|Evidence|Leak the records|00000000-0000-0000-0000-0000000000ca",
    ]


def test_render_finding_omits_fields_by_key_even_when_labels_repeat(rich_report: FindingReport) -> None:
    parent = rich_report.findings[0]
    # A retired value may share a current field's label; only its key tells them apart.
    entry = replace(parent, retired=(FindingReportField(label="Build", value="old", key="old_build"),))

    lines = _RecordingTextFormat().render_finding(entry, omit={"severity", "build", "steps", "unknown"}).splitlines()

    assert lines[:3] == [
        "fields|assessment|Impact rationale|Category",
        "fields|finding|Build",
        "paths|Paths|Credential theft|Path 2",
    ]


def test_render_finding_keeps_status_and_part_of_whatever_it_omits(rich_report: FindingReport) -> None:
    creds = replace(rich_report.findings[0].children[1], part_of="Data theft")

    lines = _RecordingTextFormat().render_finding(creds, omit={"severity"}).splitlines()

    assert lines == ["fields|assessment|Status", "fields|finding|Part of", "fields|finding|Evidence"]


def test_render_finding_writes_no_empty_section_when_it_omits_every_field(rich_report: FindingReport) -> None:
    recon = rich_report.findings[0].children[0]

    lines = _RecordingTextFormat().render_finding(recon, omit={"severity"}).splitlines()

    assert lines == ["fields|finding|Evidence"]


def test_render_value_writes_only_the_value() -> None:
    assert _RecordingTextFormat().render_value("Customer records left the tenant.") == (
        "value|Customer records left the tenant."
    )


def test_markdown_render_value_escapes_every_line_without_a_label() -> None:
    markdown = MarkdownFindingReportFormat().render_value("- item\n# heading\n1. step")

    assert markdown == "\\- item\\\n\\# heading\\\n1\\. step\n"


def test_markdown_render_finding_matches_the_finding_in_a_report(rich_report: FindingReport) -> None:
    lone = rich_report.findings[1]

    body = MarkdownFindingReportFormat().render_finding(lone)

    assert body.rstrip("\n") in MarkdownFindingReportFormat().render_report(rich_report)


def test_word_renders_whole_reports_only() -> None:
    # A Word document holds a whole report, so Word isn't a text format and has no single-finding renders.
    assert not isinstance(WordFindingReportFormat(), TextFindingReportFormat)
    assert not hasattr(WordFindingReportFormat(), "render_finding")


class _RendezvousFormat(MarkdownFindingReportFormat):
    """Holds each render at its first write until another render has started and reached the same point."""

    def __init__(self, *, barrier: threading.Barrier) -> None:
        super().__init__()
        self._barrier = barrier
        # Per thread, so each render waits once whether or not it works on a copy.
        self._held = threading.local()

    def _hold(self) -> None:
        if not getattr(self._held, "done", False):
            self._held.done = True
            self._barrier.wait()

    def start_report(self, *, title: str, note: str) -> None:
        self._hold()
        super().start_report(title=title, note=note)

    def write_fields(self, fields: tuple[FindingReportField, ...], *, column: FindingReportColumn) -> None:
        self._hold()
        super().write_fields(fields, column=column)

    def write_value(self, value: str) -> None:
        self._hold()
        super().write_value(value)


@pytest.mark.parametrize("method", ["render_report", "render_finding", "render_value"])
def test_concurrent_renders_on_one_instance_keep_their_own_state(method: str, rich_report: FindingReport) -> None:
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
    inputs: list[object] = {
        "render_report": [rich_report, other],
        "render_finding": [rich_report.findings[0], other.findings[0]],
        "render_value": ["Customer records left the tenant.", "Another value"],
    }[method]
    shared = _RendezvousFormat(barrier=threading.Barrier(2, timeout=TEST_WATCHDOG_SECONDS))

    # Both renders start before either finishes, so one that wrote on the shared instance would mix in the other's text.
    with ThreadPoolExecutor(max_workers=2) as pool:
        rendered = list(pool.map(getattr(shared, method), inputs))

    assert rendered == [getattr(MarkdownFindingReportFormat(), method)(item) for item in inputs]
