# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The one layout every finding report format shares, and the hooks each format writes its markup with."""

import copy
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Generic, TypeVar

from pyrit.output.finding_report.report import (
    EVIDENCE_LABEL,
    NO_EVIDENCE,
    PART_OF_LABEL,
    PATH_DESCRIPTION_LABEL,
    PATHS_LABEL,
    STEP_NOT_DEMONSTRATED,
    UNAVAILABLE_EVIDENCE,
    FindingReport,
    FindingReportColumn,
    FindingReportEntry,
    FindingReportEvidence,
    FindingReportField,
    FindingReportPath,
    FindingReportStep,
)

OutputT = TypeVar("OutputT")


@dataclass(frozen=True)
class FindingReportStepView:
    """A path step as the layout shows it: its text and, for a step that wasn't demonstrated, a note."""

    text: str
    note: str = ""


@dataclass(frozen=True)
class FindingReportPathView:
    """A path as the layout shows it: its name, status, steps, and labelled description, if any."""

    name: str
    status: str
    steps: tuple[FindingReportStepView, ...]
    description: FindingReportField | None = None


@dataclass(frozen=True)
class FindingReportEvidenceView:
    """
    Evidence as the layout shows it.

    The ``summary`` fields share one line, each of the ``details`` has its own, and ``note`` follows them, such as
    "Evidence unavailable".
    """

    title: str
    link_url: str | None
    summary: tuple[FindingReportField, ...]
    details: tuple[FindingReportField, ...]
    note: str = ""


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
    def write_paths(self, paths: tuple[FindingReportPathView, ...], *, label: str) -> None:
        """
        Write a finding's paths in the Finding column.

        Args:
            paths (tuple[FindingReportPathView, ...]): The paths, never empty.
            label (str): The section's label.
        """

    @abstractmethod
    def write_evidence(self, evidence: tuple[FindingReportEvidenceView, ...], *, label: str) -> None:
        """
        Write a finding's evidence in the Finding column.

        Args:
            evidence (tuple[FindingReportEvidenceView, ...]): The evidence, never empty.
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
            self.write_paths(tuple(_path_view(path) for path in entry.paths), label=PATHS_LABEL)
        if entry.evidence:
            self.write_evidence(tuple(_evidence_view(item) for item in entry.evidence), label=EVIDENCE_LABEL)
        else:
            self.write_fields((NO_EVIDENCE,), column=FindingReportColumn.FINDING)


def _path_view(path: FindingReportPath) -> FindingReportPathView:
    description = FindingReportField(label=PATH_DESCRIPTION_LABEL, value=path.description) if path.description else None
    return FindingReportPathView(
        name=path.name,
        status=path.status,
        steps=tuple(_step_view(step) for step in path.steps),
        description=description,
    )


def _step_view(step: FindingReportStep) -> FindingReportStepView:
    return FindingReportStepView(text=step.label, note="" if step.demonstrated else STEP_NOT_DEMONSTRATED)


def _evidence_view(evidence: FindingReportEvidence) -> FindingReportEvidenceView:
    return FindingReportEvidenceView(
        title=evidence.title,
        link_url=evidence.link_url,
        summary=evidence.summary,
        details=evidence.details,
        note=UNAVAILABLE_EVIDENCE if evidence.unavailable else "",
    )
