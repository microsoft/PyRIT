# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""An Operation's findings laid out for a report, and the text every report format shares."""

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from uuid import UUID

from pyrit.models import (
    DecompositionNode,
    DecompositionPath,
    DecompositionTree,
    Finding,
    FindingCreate,
    FindingFields,
    is_finding_path_complete,
)

EVIDENCE_NOTE = "Evidence is listed as references with links to the PyRIT dashboard; transcripts are not included."
UNLINKED_EVIDENCE_NOTE = "Evidence is listed as references; transcripts are not included."
UNAVAILABLE_EVIDENCE = "Evidence unavailable"
DETAIL_SEPARATOR = " · "
PATHS_LABEL = "Paths"
PATH_STEP_SEPARATOR = " → "
STEP_NOT_DEMONSTRATED = "not demonstrated"

_LINE_BREAK = re.compile("\r\n|[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]")
_UNPRINTABLE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff\ufffe\uffff]")


class FindingReportColumn(StrEnum):
    """The column of a two-column report that a field belongs in."""

    FINDING = "finding"
    ASSESSMENT = "assessment"


@dataclass(frozen=True)
class FindingReportField:
    """A labelled value, such as a finding's severity or an evidence item's score."""

    label: str
    value: str
    column: FindingReportColumn = FindingReportColumn.FINDING


NO_EVIDENCE = FindingReportField(label="Evidence", value="none attached")
NOT_DEMONSTRATED = FindingReportField(label="Status", value="Not demonstrated", column=FindingReportColumn.ASSESSMENT)


@dataclass(frozen=True)
class FindingReportEvidence:
    """
    An attack result attached to a finding, as a reference rather than a transcript.

    The ``summary`` fields share one line, and each of the ``details`` has its own. ``available`` is whether the
    attack result exists and its conversation has messages, whether or not the report links to it.
    """

    title: str
    summary: tuple[FindingReportField, ...]
    details: tuple[FindingReportField, ...]
    link_url: str | None
    available: bool

    @property
    def unavailable(self) -> bool:
        """Whether the evidence's attack result or its conversation is gone."""
        return not self.available


@dataclass(frozen=True)
class FindingReportStep:
    """A step of a path: a sub-finding's number and title, and whether it was demonstrated."""

    number: str
    title: str
    demonstrated: bool

    @property
    def label(self) -> str:
        """The sub-finding's numbered title."""
        return f"{self.number} {self.title}"


@dataclass(frozen=True)
class FindingReportPath:
    """
    One ordered chain of a finding's sub-findings that together demonstrate it.

    ``complete`` is whether every step was demonstrated, as ``is_finding_path_complete`` decides it. A partial path
    shows which steps are missing.
    """

    name: str
    steps: tuple[FindingReportStep, ...]
    complete: bool
    description: str = ""

    @property
    def status(self) -> str:
        """The path's completeness, as the report shows it."""
        return "complete" if self.complete else "partial"


@dataclass(frozen=True)
class FindingReportEntry:
    """
    A finding's title, severity, other populated fields in report order, evidence, paths, and sub-findings.

    ``number`` places the finding in the report, for example ``1.2`` for the second sub-finding of the first
    finding, so path steps can refer to sub-findings. ``finding_id`` is the saved finding's ID, which
    ``build_finding_report`` sets.
    """

    title: str
    severity: FindingReportField
    fields: tuple[FindingReportField, ...]
    evidence: tuple[FindingReportEvidence, ...]
    number: str = ""
    demonstrated: bool = True
    paths: tuple[FindingReportPath, ...] = ()
    children: tuple["FindingReportEntry", ...] = ()
    finding_id: UUID | None = None

    @property
    def heading(self) -> str:
        """The finding's numbered title."""
        return f"{self.number} {self.title}" if self.number else self.title

    @property
    def status(self) -> FindingReportField | None:
        """The finding's status, shown only when it was not demonstrated."""
        return None if self.demonstrated else NOT_DEMONSTRATED


@dataclass(frozen=True)
class FindingReport:
    """An Operation's selected findings, in report order. Sub-findings are nested in their parents."""

    operation_name: str
    findings: tuple[FindingReportEntry, ...]

    @property
    def evidence_note(self) -> str:
        """The report's opening note. It mentions dashboard links unless available evidence is listed without one."""
        # Depth-first without recursion, so a deep decomposition cannot exhaust the stack.
        pending = list(self.findings)
        while pending:
            entry = pending.pop()
            if any(item.available and item.link_url is None for item in entry.evidence):
                return UNLINKED_EVIDENCE_NOTE
            pending.extend(entry.children)
        return EVIDENCE_NOTE


@dataclass(frozen=True)
class FindingSelection:
    """
    An Operation's selected findings with their evidence: the inputs of ``build_finding_report``.

    ``evidence`` is keyed by finding ID, and ``part_of`` holds the titles of parents outside the selection, keyed by
    the parent's ID. Missing evidence means none, so a selection can be built from findings alone.
    """

    operation_name: str
    findings: tuple[Finding, ...]
    evidence: Mapping[UUID, tuple[FindingReportEvidence, ...]] = field(default_factory=dict)
    part_of: Mapping[UUID, str] = field(default_factory=dict)


def finding_report_entry(
    *, finding: FindingCreate, fields: FindingFields, evidence: Sequence[FindingReportEvidence] = ()
) -> FindingReportEntry:
    """
    Lay out a finding for a report, labelled by finding fields.

    Multi-line fields go in the Finding column; choices and single-line text go in the Assessment column. Values that
    no configured field uses follow in the Finding column, labelled by their stored keys.

    Args:
        finding (FindingCreate): The finding's title, severity, field values and demonstrated flag.
        fields (FindingFields): The finding fields that label the values.
        evidence (Sequence[FindingReportEvidence]): The finding's evidence references. Defaults to none.

    Returns:
        FindingReportEntry: The finding's severity, its filled fields in configured order, its retired values, and
            its evidence, without a number, paths, or sub-findings.
    """
    description = fields.describe_values(severity=finding.severity, field_values=finding.field_values)
    current = (
        FindingReportField(
            label=row.label,
            value=row.value,
            column=FindingReportColumn.FINDING if row.multiline else FindingReportColumn.ASSESSMENT,
        )
        for row in description.rows
    )
    retired = (FindingReportField(label=key, value=value) for key, value in description.retired)
    return FindingReportEntry(
        title=finding.title,
        severity=FindingReportField(label=fields.severity.label, value=description.severity_label),
        fields=(*current, *retired),
        evidence=tuple(evidence),
        demonstrated=finding.demonstrated,
    )


def build_finding_report(
    *,
    operation_name: str,
    findings: Sequence[Finding],
    fields: FindingFields,
    evidence: Mapping[UUID, tuple[FindingReportEvidence, ...]],
    part_of: Mapping[UUID, str],
) -> FindingReport:
    """
    Build a numbered report, preserving root order and sorting children oldest first.

    Args:
        operation_name (str): The report's operation name.
        findings (Sequence[Finding]): Complete selected subtrees, without repeated findings.
        fields (FindingFields): The finding fields that label each finding's values.
        evidence (Mapping[UUID, tuple[FindingReportEvidence, ...]]): Projected evidence for each finding. A
            finding without an entry has no evidence.
        part_of (Mapping[UUID, str]): Titles of parents outside the selected subtrees.

    Returns:
        FindingReport: The report, ready for a formatter without further data access.
    """
    by_id = {finding.id: finding for finding in findings}
    roots = [finding for finding in findings if finding.parent_finding_id not in by_id]
    children = sorted(
        (finding for finding in findings if finding.parent_finding_id in by_id),
        key=lambda finding: (finding.created_at, finding.id),
    )
    tree = DecompositionTree(
        DecompositionNode(
            id=finding.id,
            parent_id=finding.parent_finding_id if finding.parent_finding_id in by_id else None,
            paths=finding.paths,
        )
        for finding in (*roots, *children)
    )
    return FindingReport(
        operation_name=operation_name,
        findings=_project_entries(tree=tree, findings=by_id, fields=fields, evidence=evidence, part_of=part_of),
    )


def _project_entries(
    *,
    tree: DecompositionTree,
    findings: Mapping[UUID, Finding],
    fields: FindingFields,
    evidence: Mapping[UUID, tuple[FindingReportEvidence, ...]],
    part_of: Mapping[UUID, str],
) -> tuple[FindingReportEntry, ...]:
    numbers = {root: str(index) for index, root in enumerate(tree.roots, start=1)}
    visit_order = [finding_id for root in tree.roots for finding_id, _ in tree.walk(root)]
    for finding_id in visit_order:
        for index, child in enumerate(tree.get_children(finding_id), start=1):
            numbers[child] = f"{numbers[finding_id]}.{index}"
    entries: dict[UUID, FindingReportEntry] = {}
    roots = set(tree.roots)
    for finding_id in reversed(visit_order):
        finding = findings[finding_id]
        entry = finding_report_entry(finding=finding, fields=fields, evidence=evidence.get(finding_id, ()))
        parent_id = finding.parent_finding_id
        parent_title = part_of.get(parent_id) if parent_id is not None and finding_id in roots else None
        entries[finding_id] = replace(
            entry,
            fields=(FindingReportField(label="Part of", value=parent_title), *entry.fields)
            if parent_title
            else entry.fields,
            number=numbers[finding_id],
            paths=tuple(
                _project_path(index=index, path=path, findings=findings, numbers=numbers)
                for index, path in enumerate(finding.paths, start=1)
            ),
            children=tuple(entries[child] for child in tree.get_children(finding_id)),
            finding_id=finding_id,
        )
    return tuple(entries[root] for root in tree.roots)


def _project_path(
    *, index: int, path: DecompositionPath, findings: Mapping[UUID, Finding], numbers: Mapping[UUID, str]
) -> FindingReportPath:
    return FindingReportPath(
        name=path.name if path.name and path.name.strip() else f"Path {index}",
        complete=is_finding_path_complete(
            path=path, demonstrated={step: findings[step].demonstrated for step in path.steps}
        ),
        description=path.description,
        steps=tuple(
            FindingReportStep(
                number=numbers[step], title=findings[step].title, demonstrated=findings[step].demonstrated
            )
            for step in path.steps
        ),
    )


def plain_text(value: str) -> str:
    """
    Break lines at the same characters in every format, and mark each control character visibly rather than drop it.

    Args:
        value (str): Authored text.

    Returns:
        str: The text with ``\\n`` line breaks and U+FFFD in place of each control character.
    """
    return _UNPRINTABLE.sub("\ufffd", _LINE_BREAK.sub("\n", value))
