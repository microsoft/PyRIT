# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import threading
from concurrent.futures import ThreadPoolExecutor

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
