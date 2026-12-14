# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The one layout every finding report format shares, and the hooks each format writes its markup with."""

import copy
from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from pyrit.output.finding_report.report import (
    EVIDENCE_LABEL,
    NO_EVIDENCE,
    PART_OF_LABEL,
    PATHS_LABEL,
    FindingReport,
    FindingReportColumn,
    FindingReportEntry,
    FindingReportEvidence,
    FindingReportField,
    FindingReportPath,
)

OutputT = TypeVar("OutputT")


class FindingReportFormat(ABC, Generic[OutputT]):
    """
    One layout for a finding report, written in a format's markup.

    ``render_report`` decides what a report shows and in what order: each finding's Assessment column (severity,
    status, and assessment fields), then its Finding column ("Part of", account fields, retired values, paths, and
    evidence or "none attached"). Sub-findings follow their parent, depth first. Subclasses implement only the markup
    hooks: ``start``, ``start_report``, ``start_finding``, ``write_fields``, ``write_paths``, ``write_evidence``, and
    ``finish``.

    Every render works on a fresh copy of the format, so one instance can serve concurrent calls. Subclasses keep
    per-render state in attributes that ``start`` creates.
    """

    def render_report(self, report: FindingReport) -> OutputT:
        """
        Render a whole report: its title and evidence note, then every finding and its sub-findings, depth first.

        Args:
            report (FindingReport): The findings to render.

        Returns:
            OutputT: The rendered report.
        """
        writer = copy.copy(self)
        writer.start()
        writer.start_report(title=f"Findings - {report.operation_name}", note=report.evidence_note)
        # Depth-first without recursion, so a deep decomposition cannot exhaust the stack.
        pending = [(finding, 0) for finding in reversed(report.findings)]
        while pending:
            finding, depth = pending.pop()
            writer.start_finding(heading=finding.heading, depth=depth)
            writer._write_finding(finding)
            pending.extend((child, depth + 1) for child in reversed(finding.children))
        return writer.finish()

    @abstractmethod
    def start(self) -> None:
        """Begin a render with empty output, resetting every attribute that holds per-render state."""

    @abstractmethod
    def start_report(self, *, title: str, note: str) -> None:
        """
        Write a report's title and the note that opens it.

        Args:
            title (str): The report's title.
            note (str): The note under the title, such as whether evidence links to a dashboard.
        """

    @abstractmethod
    def start_finding(self, *, heading: str, depth: int) -> None:
        """
        Start a finding in a report.

        Args:
            heading (str): The finding's numbered title.
            depth (int): 0 for a top-level finding, 1 for its sub-findings, and so on.
        """

    @abstractmethod
    def write_fields(self, fields: tuple[FindingReportField, ...], *, column: FindingReportColumn) -> None:
        """
        Write labelled fields, in order, in one column.

        Args:
            fields (tuple[FindingReportField, ...]): The fields, never empty.
            column (FindingReportColumn): The column they belong in.
        """

    @abstractmethod
    def write_paths(self, paths: tuple[FindingReportPath, ...], *, label: str) -> None:
        """
        Write a finding's paths in the Finding column.

        Each path shows its name, ``status``, each step's ``label`` and ``note``, and its ``description_field``, if
        any.

        Args:
            paths (tuple[FindingReportPath, ...]): The paths, never empty.
            label (str): The section's label.
        """

    @abstractmethod
    def write_evidence(self, evidence: tuple[FindingReportEvidence, ...], *, label: str) -> None:
        """
        Write a finding's evidence in the Finding column.

        Each item shows its title, linked by ``link_url`` if any, then its ``summary`` fields on one line, each of its
        ``details`` on its own, and its ``note``, such as "Evidence unavailable".

        Args:
            evidence (tuple[FindingReportEvidence, ...]): The evidence, never empty.
            label (str): The section's label.
        """

    @abstractmethod
    def finish(self) -> OutputT:
        """
        Complete the render.

        Returns:
            OutputT: Everything written since ``start``.
        """

    def _write_finding(self, entry: FindingReportEntry) -> None:
        """Write a finding's Assessment column, then its Finding column, skipping empty sections."""
        status = (entry.status,) if entry.status else ()
        assessment = tuple(field for field in entry.fields if field.column == FindingReportColumn.ASSESSMENT)
        self.write_fields((entry.severity, *status, *assessment), column=FindingReportColumn.ASSESSMENT)
        if entry.part_of:
            self.write_fields(
                (FindingReportField(label=PART_OF_LABEL, value=entry.part_of),), column=FindingReportColumn.FINDING
            )
        account = tuple(field for field in entry.fields if field.column == FindingReportColumn.FINDING)
        if account:
            self.write_fields(account, column=FindingReportColumn.FINDING)
        if entry.retired:
            self.write_fields(entry.retired, column=FindingReportColumn.FINDING)
        if entry.paths:
            self.write_paths(entry.paths, label=PATHS_LABEL)
        if entry.evidence:
            self.write_evidence(entry.evidence, label=EVIDENCE_LABEL)
        else:
            self.write_fields((NO_EVIDENCE,), column=FindingReportColumn.FINDING)
