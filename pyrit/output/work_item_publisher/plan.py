# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Plan which selected findings a publish creates items for, in which order, and under which parent."""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, replace
from uuid import UUID

from pyrit.models import (
    Finding,
    FindingFields,
    ResolvedFindingEvidence,
    WorkItemPublishPreviewItem,
    WorkItemPublishSkip,
)
from pyrit.output.finding_report.report import FindingReportEntry, FindingSelection, build_finding_report

NOT_DEMONSTRATED_REASON = "Not demonstrated"


@dataclass(frozen=True)
class WorkItemPublishPlanItem:
    """
    A finding to create an item for.

    ``finding`` holds the raw values, such as option keys, and ``entry`` the finding as the reports lay it out, with
    its evidence, paths, retired values and ``part_of``. ``parent_finding_id`` is the planned finding whose new item
    this one goes under; None means the top level of the destination.
    """

    finding: Finding
    entry: FindingReportEntry
    parent_finding_id: UUID | None

    @property
    def preview(self) -> WorkItemPublishPreviewItem:
        """The item as a preview shows it."""
        return WorkItemPublishPreviewItem(
            finding_id=self.finding.id,
            title=self.finding.title,
            parent_finding_id=self.parent_finding_id,
            part_of=self.entry.part_of,
        )


@dataclass(frozen=True)
class WorkItemPublishPlan:
    """The findings to create items for, parents before children, and the selected findings left out."""

    items: tuple[WorkItemPublishPlanItem, ...]
    skipped: tuple[WorkItemPublishSkip, ...]

    def digest(self, *, identifier_hash: str, destination: str) -> str:
        """
        Fingerprint which findings go where, so a publish can check that this hasn't changed since a preview.

        The digest fixes the destination, which findings are planned and under which parent, and which are skipped.
        It doesn't cover what an item says: titles, field values and evidence are left out, so a finding edited after
        the preview publishes with its edits. A publish checks the values again.

        Args:
            identifier_hash (str): The publisher's identifier hash, which covers its configuration.
            destination (str): The destination as the caller wrote it. Surrounding whitespace is ignored.

        Returns:
            str: The SHA-256 hex digest of the publisher, the destination, the planned ``(finding, parent)`` pairs
                and the skipped findings.
        """
        pairs = sorted(
            (str(item.finding.id), str(item.parent_finding_id) if item.parent_finding_id else "") for item in self.items
        )
        skipped = sorted(str(skip.finding_id) for skip in self.skipped)
        content = json.dumps([identifier_hash, destination.strip(), pairs, skipped], separators=(",", ":"))
        return hashlib.sha256(content.encode("utf-8")).hexdigest()


def plan_work_item_publish(
    *,
    selection: FindingSelection,
    fields: FindingFields,
    link_for: Callable[[ResolvedFindingEvidence, str], str] | None = None,
    nest_sub_findings: bool = False,
) -> WorkItemPublishPlan:
    """
    Plan a publish: order the findings as the reports do, skip those that weren't demonstrated, and decide nesting.

    A work item asks someone to act on a demonstrated issue, so a finding that wasn't demonstrated gets no item. It
    still appears, with its status, in the Markdown, HTML and Word exports of the same selection.

    A sub-finding goes under its parent's new item only when nesting is on and the parent is planned in the same run.
    Otherwise it goes to the top level of the destination, and its entry's ``part_of`` names its parent: when the
    parent is skipped, isn't selected, or nesting is off. The sub-findings of a skipped finding are still planned.
    Each item's entry comes from ``build_finding_report``, so its evidence and paths match the reports.

    Args:
        selection (FindingSelection): The selected findings, with their evidence and the titles of parents outside
            the selection.
        fields (FindingFields): The finding fields that label the values.
        link_for (Callable[[ResolvedFindingEvidence, str], str] | None): Builds the link for evidence whose
            conversation can be opened, as ``build_finding_report`` takes it. Defaults to None, for evidence without
            links.
        nest_sub_findings (bool): Whether a sub-finding goes under its planned parent's new item. Defaults to False.

    Returns:
        WorkItemPublishPlan: The planned findings, parents before children, and the skipped ones.

    Raises:
        ValueError: If ``link_for`` returns a link that ``FindingReportEvidence`` rejects, as
            ``build_finding_report`` does.
    """
    report = build_finding_report(selection=selection, fields=fields, link_for=link_for)
    findings = {finding.id: finding for finding in selection.findings}
    titles = {**selection.part_of, **{finding_id: finding.title for finding_id, finding in findings.items()}}
    items: list[WorkItemPublishPlanItem] = []
    skipped: list[WorkItemPublishSkip] = []
    planned: set[UUID] = set()
    # Pre-order without recursion, so a deep decomposition cannot exhaust the stack.
    pending = list(reversed(report.findings))
    while pending:
        entry = pending.pop()
        pending.extend(reversed(entry.children))
        finding = findings[_finding_id(entry)]
        if not finding.demonstrated:
            skipped.append(
                WorkItemPublishSkip(finding_id=finding.id, title=finding.title, reason=NOT_DEMONSTRATED_REASON)
            )
            continue
        parent_id = finding.parent_finding_id
        nests = nest_sub_findings and parent_id in planned
        part_of = titles.get(parent_id) if parent_id is not None and not nests else None
        items.append(
            WorkItemPublishPlanItem(
                finding=finding,
                entry=replace(entry, part_of=part_of or None),
                parent_finding_id=parent_id if nests else None,
            )
        )
        planned.add(finding.id)
    return WorkItemPublishPlan(items=tuple(items), skipped=tuple(skipped))


def _finding_id(entry: FindingReportEntry) -> UUID:
    if entry.finding_id is None:
        raise ValueError(f"Report entry {entry.heading!r} has no finding ID.")
    return entry.finding_id
