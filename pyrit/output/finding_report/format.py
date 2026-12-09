# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The one layout every finding report format shares, and the hooks each format writes its markup with."""

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable
from dataclasses import dataclass
from typing import Generic, Self, TypeVar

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
    One layout for a finding, written in a format's markup.

    The concrete methods decide what a report shows and in what order: each finding's Assessment column (severity,
    status, and assessment fields), then its Finding column ("Part of", account fields, retired values, paths, and
    evidence or "none attached"). Sub-findings follow their parent, depth first. The ``add_*`` methods write one
    section each, for ``render_part``. Subclasses implement only the markup hooks: ``start``, ``start_report``,
    ``start_finding``, ``write_fields``, ``write_value``, ``write_paths``, ``write_evidence``, and ``finish``.

    Every render works on a fresh copy of the format, so one instance can serve concurrent calls. Subclasses keep
    per-render state in attributes that ``start`` creates.
    """

    def __init__(self, *, numbered_steps: bool = True) -> None:
        """
        Initialize the format.

        Args:
            numbered_steps (bool): Whether path steps show their sub-finding's number, such as ``1.2 Obtain creds``,
                or only the title. Defaults to True.
        """
        self._numbered_steps = numbered_steps

    def render_report(self, report: FindingReport) -> OutputT:
        """
        Render a whole report: its title and evidence note, then every finding and its sub-findings, depth first.

        Args:
            report (FindingReport): The findings to render.

        Returns:
            OutputT: The rendered report.
        """
        writer = self._start_render()
        writer.start_report(title=f"Findings - {report.operation_name}", note=report.evidence_note)
        # Depth-first without recursion, so a deep decomposition cannot exhaust the stack.
        pending = [(finding, 0) for finding in reversed(report.findings)]
        while pending:
            finding, depth = pending.pop()
            writer.start_finding(heading=finding.heading, depth=depth)
            writer._add_finding(entry=finding, omit=frozenset())
            pending.extend((child, depth + 1) for child in reversed(finding.children))
        return writer.finish()

    def render_finding(self, entry: FindingReportEntry, *, omit: Collection[str] = ()) -> OutputT:
        """
        Render one finding's sections, without its heading or sub-findings, such as for a work item's body.

        Args:
            entry (FindingReportEntry): The finding to render.
            omit (Collection[str]): Keys of the fields to leave out, such as those a tracker sends to its own fields.
                Defaults to none.

        Returns:
            OutputT: The rendered finding.
        """
        writer = self._start_render()
        writer._add_finding(entry=entry, omit=frozenset(omit))
        return writer.finish()

    def render_part(self, write: Callable[[Self], None]) -> OutputT:
        """
        Render the sections that ``write`` adds, such as a finding's paths, for a tracker that splits a finding.

        Args:
            write (Callable[[Self], None]): Adds sections to the fresh format it is given, with the ``add_*`` methods
                and ``write_value``.

        Returns:
            OutputT: The rendered sections.
        """
        writer = self._start_render()
        write(writer)
        return writer.finish()

    def render_value(self, value: str) -> OutputT:
        """
        Render one field's value, escaped, without a label.

        Args:
            value (str): The authored text.

        Returns:
            OutputT: The rendered value.
        """
        return self.render_part(lambda writer: writer.write_value(value))

    def add_assessment(self, entry: FindingReportEntry, *, omit: Collection[str] = ()) -> None:
        """
        Add a finding's Assessment column: its severity, its status if not demonstrated, and its assessment fields.

        Args:
            entry (FindingReportEntry): The finding.
            omit (Collection[str]): Keys of the fields to leave out. Defaults to none.
        """
        status = (entry.status,) if entry.status else ()
        assessment = (field for field in entry.fields if field.column == FindingReportColumn.ASSESSMENT)
        self._add_fields((entry.severity, *status, *assessment), column=FindingReportColumn.ASSESSMENT, omit=omit)

    def add_account(self, entry: FindingReportEntry, *, omit: Collection[str] = ()) -> None:
        """
        Add a finding's fields in the Finding column, such as its description.

        Args:
            entry (FindingReportEntry): The finding.
            omit (Collection[str]): Keys of the fields to leave out. Defaults to none.
        """
        account = (field for field in entry.fields if field.column == FindingReportColumn.FINDING)
        self._add_fields(account, column=FindingReportColumn.FINDING, omit=omit)

    def add_part_of(self, part_of: str | None) -> None:
        """
        Add the finding a sub-finding is part of, if it is listed without its parent.

        Args:
            part_of (str | None): The parent's title, or None to add nothing.
        """
        if part_of:
            self.write_fields(
                (FindingReportField(label=PART_OF_LABEL, value=part_of),), column=FindingReportColumn.FINDING
            )

    def add_retired(self, retired: Iterable[FindingReportField], *, omit: Collection[str] = ()) -> None:
        """
        Add stored values that no finding field uses, labelled by their keys.

        Args:
            retired (Iterable[FindingReportField]): The retired values.
            omit (Collection[str]): Keys of the values to leave out. Defaults to none.
        """
        self._add_fields(retired, column=FindingReportColumn.FINDING, omit=omit)

    def add_paths(self, paths: tuple[FindingReportPath, ...]) -> None:
        """
        Add a finding's paths, if it has any.

        Args:
            paths (tuple[FindingReportPath, ...]): The paths.
        """
        if paths:
            self.write_paths(tuple(self._path_view(path) for path in paths), label=PATHS_LABEL)

    def add_evidence(self, evidence: tuple[FindingReportEvidence, ...]) -> None:
        """
        Add a finding's evidence, or say that none is attached.

        Args:
            evidence (tuple[FindingReportEvidence, ...]): The evidence.
        """
        if not evidence:
            self.write_fields((NO_EVIDENCE,), column=FindingReportColumn.FINDING)
            return
        self.write_evidence(tuple(_evidence_view(item) for item in evidence), label=EVIDENCE_LABEL)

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
    def write_value(self, value: str) -> None:
        """
        Write one field's value, escaped, without a label.

        Args:
            value (str): The authored text.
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

    def _start_render(self) -> Self:
        writer = copy.copy(self)
        writer.start()
        return writer

    def _add_finding(self, *, entry: FindingReportEntry, omit: frozenset[str]) -> None:
        self.add_assessment(entry, omit=omit)
        self.add_part_of(entry.part_of)
        self.add_account(entry, omit=omit)
        self.add_retired(entry.retired, omit=omit)
        self.add_paths(entry.paths)
        self.add_evidence(entry.evidence)

    def _add_fields(
        self, fields: Iterable[FindingReportField], *, column: FindingReportColumn, omit: Collection[str]
    ) -> None:
        kept = tuple(field for field in fields if field.key is None or field.key not in omit)
        if kept:
            self.write_fields(kept, column=column)

    def _path_view(self, path: FindingReportPath) -> FindingReportPathView:
        description = (
            FindingReportField(label=PATH_DESCRIPTION_LABEL, value=path.description) if path.description else None
        )
        return FindingReportPathView(
            name=path.name,
            status=path.status,
            steps=tuple(self._step_view(step) for step in path.steps),
            description=description,
        )

    def _step_view(self, step: FindingReportStep) -> FindingReportStepView:
        return FindingReportStepView(
            text=step.label if self._numbered_steps else step.title,
            note="" if step.demonstrated else STEP_NOT_DEMONSTRATED,
        )


def _evidence_view(evidence: FindingReportEvidence) -> FindingReportEvidenceView:
    return FindingReportEvidenceView(
        title=evidence.title,
        link_url=evidence.link_url,
        summary=evidence.summary,
        details=evidence.details,
        note=UNAVAILABLE_EVIDENCE if evidence.unavailable else "",
    )
