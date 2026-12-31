# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""An Operation's findings laid out for a report, and the text every report format shares."""

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from urllib.parse import urlsplit
from uuid import UUID

from pyrit.models import (
    DecompositionNode,
    DecompositionPath,
    DecompositionTree,
    Finding,
    FindingCreate,
    FindingFields,
    ResolvedFindingEvidence,
    Score,
    ScoreStatus,
    is_finding_path_complete,
)

EVIDENCE_NOTE = "Evidence is listed as references with links to the PyRIT dashboard; transcripts are not included."
UNLINKED_EVIDENCE_NOTE = "Evidence is listed as references; transcripts are not included."
UNAVAILABLE_EVIDENCE = "Evidence unavailable"
DETAIL_SEPARATOR = " · "
EVIDENCE_LABEL = "Evidence"
PART_OF_LABEL = "Part of"
PATHS_LABEL = "Paths"
PATH_DESCRIPTION_LABEL = "Description"
PATH_STEP_SEPARATOR = " → "
STEP_NOT_DEMONSTRATED = "not demonstrated"

_LINK_SCHEMES = ("http", "https")
_HUMAN_SCORER = "ManualScorer"
_UNKNOWN_SCORER = "Unknown"
_BOOLEAN_SCORES = {"true": "True", "false": "False"}
_LINE_BREAK = re.compile("\r\n|[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]")
_UNPRINTABLE = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\ud800-\udfff\ufffe\uffff]")


class FindingReportColumn(StrEnum):
    """The column of a two-column report that a field belongs in."""

    FINDING = "finding"
    ASSESSMENT = "assessment"


@dataclass(frozen=True)
class FindingReportField:
    """
    A labelled value, such as a finding's severity or an evidence item's score.

    ``key`` is the finding field's key for a finding's own values, including retired ones, and ``None`` for other
    values. Labels aren't unique, so code that picks fields, such as ``render_finding``'s ``omit``, matches keys.
    """

    label: str
    value: str
    column: FindingReportColumn = FindingReportColumn.FINDING
    key: str | None = None


NO_EVIDENCE = FindingReportField(label=EVIDENCE_LABEL, value="none attached")
NOT_DEMONSTRATED = FindingReportField(label="Status", value="Not demonstrated", column=FindingReportColumn.ASSESSMENT)


@dataclass(frozen=True)
class FindingReportEvidence:
    """
    An attack result attached to a finding, as a reference rather than a transcript.

    The ``summary`` fields share one line, and each of the ``details`` has its own. ``available`` is whether the
    attack result exists and its conversation has messages, whether or not the report links to it.
    ``build_finding_report`` always sets it. ``None`` infers it from ``link_url``, as before: evidence without a link
    is unavailable. ``link_url`` must be an absolute ``http`` or ``https`` URL with a host, without control characters
    or surrounding whitespace, so every format can write it as a link.
    """

    title: str
    summary: tuple[FindingReportField, ...]
    details: tuple[FindingReportField, ...]
    link_url: str | None
    available: bool | None = None

    def __post_init__(self) -> None:
        """
        Check the evidence's link.

        Raises:
            ValueError: If ``link_url`` is not an absolute ``http`` or ``https`` URL with a host, without control
                characters or surrounding whitespace.
        """
        if self.link_url is not None and not _is_safe_link(self.link_url):
            raise ValueError(
                "Evidence links must be absolute http or https URLs with a host, without control characters or "
                f"surrounding whitespace, got {self.link_url!r}."
            )

    @property
    def unavailable(self) -> bool:
        """Whether the evidence's attack result or its conversation is gone."""
        if self.available is None:
            return self.link_url is None
        return not self.available

    @property
    def note(self) -> str:
        """The note that follows the evidence's fields: "Evidence unavailable" when it is gone, otherwise empty."""
        return UNAVAILABLE_EVIDENCE if self.unavailable else ""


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

    @property
    def note(self) -> str:
        """The note after the step: "not demonstrated" when it wasn't demonstrated, otherwise empty."""
        return "" if self.demonstrated else STEP_NOT_DEMONSTRATED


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

    @property
    def description_field(self) -> FindingReportField | None:
        """The path's description, labelled as the report shows it, or None for a path without one."""
        return FindingReportField(label=PATH_DESCRIPTION_LABEL, value=self.description) if self.description else None


@dataclass(frozen=True)
class FindingReportEntry:
    """
    A finding's title, severity, other populated fields in report order, evidence, paths, and sub-findings.

    ``number`` places the finding in the report, for example ``1.2`` for the second sub-finding of the first
    finding, so path steps can refer to sub-findings. ``part_of`` names the parent of a sub-finding listed without
    it. ``retired`` holds the stored values that no finding field uses, each labelled by its key. ``finding_id`` is the
    saved finding's ID, which ``build_finding_report`` sets so other output, such as a publish plan, can join an entry
    to its finding. No report format shows it.
    """

    title: str
    severity: FindingReportField
    fields: tuple[FindingReportField, ...]
    evidence: tuple[FindingReportEvidence, ...]
    number: str = ""
    demonstrated: bool = True
    paths: tuple[FindingReportPath, ...] = ()
    children: tuple["FindingReportEntry", ...] = ()
    part_of: str | None = None
    retired: tuple[FindingReportField, ...] = ()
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
    """
    An Operation's selected findings, in report order. Sub-findings are nested in their parents.

    ``evidence_note`` opens the report and says whether evidence links to the PyRIT dashboard.
    """

    operation_name: str
    findings: tuple[FindingReportEntry, ...]
    evidence_note: str = EVIDENCE_NOTE


@dataclass(frozen=True)
class FindingSelection:
    """
    An Operation's selected findings, each with its resolved evidence, newest link first.

    ``evidence`` is keyed by finding ID, and ``part_of`` holds the titles of parents outside the selection, keyed by
    the parent's ID.
    """

    operation_id: UUID
    operation_name: str
    findings: tuple[Finding, ...]
    evidence: Mapping[UUID, tuple[ResolvedFindingEvidence, ...]]
    part_of: Mapping[UUID, str]


def finding_report_entry(
    *, finding: FindingCreate, fields: FindingFields, evidence: Sequence[FindingReportEvidence] = ()
) -> FindingReportEntry:
    """
    Lay out a finding for a report, labelled by finding fields.

    Multi-line fields go in the Finding column; choices and single-line text go in the Assessment column. Values that
    no configured field uses are retired values in the Finding column, labelled by their stored keys. Every field
    carries its key.

    Args:
        finding (FindingCreate): The finding's title, severity, field values and demonstrated flag.
        fields (FindingFields): The finding fields that label the values.
        evidence (Sequence[FindingReportEvidence]): The finding's evidence references. Defaults to none.

    Returns:
        FindingReportEntry: The finding's severity, its filled fields in configured order, its retired values, and
            its evidence, without a number, paths, sub-findings, or "Part of".
    """
    description = fields.describe_values(severity=finding.severity, field_values=finding.field_values)
    current = (
        FindingReportField(
            label=row.label,
            value=row.value,
            column=FindingReportColumn.FINDING if row.multiline else FindingReportColumn.ASSESSMENT,
            key=row.key,
        )
        for row in description.rows
    )
    return FindingReportEntry(
        title=finding.title,
        severity=FindingReportField(
            label=fields.severity.label, value=description.severity_label, key=fields.severity.key
        ),
        fields=tuple(current),
        evidence=tuple(evidence),
        demonstrated=finding.demonstrated,
        retired=tuple(FindingReportField(label=key, value=value, key=key) for key, value in description.retired),
    )


def build_finding_report(
    *,
    selection: FindingSelection,
    fields: FindingFields,
    link_for: Callable[[ResolvedFindingEvidence, str], str] | None = None,
) -> FindingReport:
    """
    Build a numbered report, preserving root order and sorting children oldest first.

    Each piece of evidence appears as its attack's objective, outcome, and score, in the selection's order.

    Args:
        selection (FindingSelection): Complete selected subtrees, without repeated findings, and their evidence. A
            finding without an evidence entry has no evidence.
        fields (FindingFields): The finding fields that label each finding's values.
        link_for (Callable[[ResolvedFindingEvidence, str], str] | None): Returns a link that opens the evidence in a
            PyRIT dashboard, given the resolved evidence and the ID of the conversation to open. It is called only for
            evidence whose conversation can be opened. Each link must be an absolute ``http`` or ``https`` URL with
            a host, without control characters or surrounding whitespace. Defaults to None, for a report without
            links.

    Returns:
        FindingReport: The report, ready for a formatter without further data access.

    Raises:
        ValueError: If ``link_for`` returns a link that ``FindingReportEvidence`` rejects.
    """
    findings = selection.findings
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
    evidence = {
        finding.id: tuple(
            _project_evidence(resolved=item, operation_id=selection.operation_id, link_for=link_for)
            for item in selection.evidence.get(finding.id, ())
        )
        for finding in findings
    }
    return FindingReport(
        operation_name=selection.operation_name,
        findings=_project_entries(
            tree=tree, findings=by_id, fields=fields, evidence=evidence, part_of=selection.part_of
        ),
        evidence_note=EVIDENCE_NOTE if link_for is not None else UNLINKED_EVIDENCE_NOTE,
    )


def _project_evidence(
    *,
    resolved: ResolvedFindingEvidence,
    operation_id: UUID,
    link_for: Callable[[ResolvedFindingEvidence, str], str] | None,
) -> FindingReportEvidence:
    if resolved.outcome is None:
        # The attack result is gone, so its saved ID stands in for its objective.
        return FindingReportEvidence(
            title=str(resolved.evidence.attack_result_id), summary=(), details=(), link_url=None, available=False
        )
    objective = resolved.objective if resolved.objective and resolved.objective.strip() else "No objective"
    summary = (
        FindingReportField(label="Outcome", value=resolved.outcome.value.capitalize()),
        FindingReportField(label="Score", value=_score_text(resolved.score)),
    )
    details = []
    if resolved.score is not None and resolved.score.score_rationale:
        details.append(FindingReportField(label="Rationale", value=resolved.score.score_rationale))
    # As on the dashboard, an attack's Operation is named only when it isn't the report's own.
    if resolved.source_operation_id != operation_id:
        details.append(
            FindingReportField(label="From operation", value=resolved.source_operation_name or "Not in an operation")
        )
    link_url = None
    if link_for is not None and resolved.available and resolved.conversation_id is not None:
        link_url = link_for(resolved, resolved.conversation_id)
    return FindingReportEvidence(
        title=objective,
        summary=summary,
        details=tuple(details),
        link_url=link_url,
        available=resolved.available,
    )


def _is_safe_link(url: str) -> bool:
    """
    Check that every format can write a link safely.

    Returns:
        bool: Whether the link is an absolute ``http`` or ``https`` URL with a host, without control characters or
            surrounding whitespace. Spaces inside it are allowed: Markdown percent-encodes them, and HTML and Word
            write them as given.
    """
    # Control characters include tabs and line breaks, which browsers and urlsplit remove before reading the scheme.
    # Unprintable characters add surrogates, U+FFFE and U+FFFF, which a Word document cannot store.
    if (
        url != url.strip()
        or _UNPRINTABLE.search(url)
        or any(unicodedata.category(character) == "Cc" for character in url)
    ):
        return False
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme.casefold() in _LINK_SCHEMES and bool(parts.hostname)


def _score_text(score: Score | None) -> str:
    if score is None:
        return "Not scored"
    if score.status == ScoreStatus.UNDETERMINED:
        value = "Undetermined"
    else:
        value = _BOOLEAN_SCORES.get(str(score.score_value).lower(), str(score.score_value))
    identifier = score.scorer_class_identifier
    scorer = identifier.class_name if identifier and identifier.class_name else _UNKNOWN_SCORER
    return f"{value} ({'human review' if scorer == _HUMAN_SCORER else scorer})"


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
            part_of=parent_title or None,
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
