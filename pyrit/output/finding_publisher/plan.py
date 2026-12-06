# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Plan which selected findings a publish creates items for, in which order, and under which parent."""

import hashlib
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from uuid import UUID

from pyrit.models import Finding, FindingFields, FindingPublishPreviewItem, FindingPublishSkip
from pyrit.output.finding_report.report import (
    FindingEvidenceLinkTarget,
    FindingReportEntry,
    FindingSelection,
    build_finding_report,
)

NOT_DEMONSTRATED_REASON = "Not demonstrated"


@dataclass(frozen=True)
class FindingPublishPlanItem:
    """
    A finding to create an item for.

    ``finding`` holds the raw values, such as option keys, and ``entry`` the evidence and paths as the reports show
    them. ``parent_finding_id`` is the planned finding whose new item this one goes under; None means the destination.
    ``part_of`` is the parent's title when the finding has a parent but doesn't go under its new item. ``retired``
    holds the ``(key, value)`` of each stored value that no current field uses, in stored order.
    """

    finding: Finding
    entry: FindingReportEntry
    parent_finding_id: UUID | None
    part_of: str | None
    retired: tuple[tuple[str, str], ...]

    @property
    def preview(self) -> FindingPublishPreviewItem:
        """The item as a preview shows it."""
        return FindingPublishPreviewItem(
            finding_id=self.finding.id,
            title=self.finding.title,
            parent_finding_id=self.parent_finding_id,
            part_of=self.part_of,
        )


@dataclass(frozen=True)
class FindingPublishPlan:
    """The findings to create items for, parents before children, and the selected findings left out."""

    items: tuple[FindingPublishPlanItem, ...]
    skipped: tuple[FindingPublishSkip, ...]

    def digest(self, *, identifier_hash: str, destination: str) -> str:
        """
        Fingerprint what a publish would create, so it can check that nothing changed since a preview.

        Titles and field values are left out, because a publish checks them again. Evidence links are left out too:
        they change what an item says, not which items are created or where.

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


def plan_finding_publish(
    *,
    selection: FindingSelection,
    fields: FindingFields,
    link_for: Callable[[FindingEvidenceLinkTarget], str] | None = None,
    nest_sub_findings: bool = True,
) -> FindingPublishPlan:
    """
    Plan a publish: order the findings as the reports do, skip those that weren't demonstrated, and decide nesting.

    A sub-finding goes under its parent's new item only when the parent is planned in the same run. Otherwise it goes
    under the destination, with its parent's title as ``part_of``. The sub-findings of a skipped finding are still
    planned. Each item's evidence and paths come from ``build_finding_report``, as the reports show them.

    Args:
        selection (FindingSelection): The selected findings, with their evidence and the titles of parents outside
            the selection.
        fields (FindingFields): The finding fields that label the values.
        link_for (Callable[[FindingEvidenceLinkTarget], str] | None): Builds the link for evidence whose
            conversation can be opened. Defaults to None, for evidence without links.
        nest_sub_findings (bool): Whether a sub-finding goes under its planned parent's new item. Defaults to True.

    Returns:
        FindingPublishPlan: The planned findings, parents before children, and the skipped ones.
    """
    report = build_finding_report(selection=selection, fields=fields, link_for=link_for)
    findings = {finding.id: finding for finding in selection.findings}
    titles = {**selection.part_of, **{finding_id: finding.title for finding_id, finding in findings.items()}}
    items: list[FindingPublishPlanItem] = []
    skipped: list[FindingPublishSkip] = []
    planned: set[UUID] = set()
    # Pre-order without recursion, so a deep decomposition cannot exhaust the stack.
    pending = list(reversed(report.findings))
    while pending:
        entry = pending.pop()
        pending.extend(reversed(entry.children))
        finding = findings[_finding_id(entry)]
        if not finding.demonstrated:
            skipped.append(
                FindingPublishSkip(finding_id=finding.id, title=finding.title, reason=NOT_DEMONSTRATED_REASON)
            )
            continue
        items.append(
            _plan_item(
                finding=finding,
                entry=entry,
                nests=nest_sub_findings and finding.parent_finding_id in planned,
                titles=titles,
                fields=fields,
            )
        )
        planned.add(finding.id)
    return FindingPublishPlan(items=tuple(items), skipped=tuple(skipped))


def _plan_item(
    *,
    finding: Finding,
    entry: FindingReportEntry,
    nests: bool,
    titles: Mapping[UUID, str],
    fields: FindingFields,
) -> FindingPublishPlanItem:
    parent_id = finding.parent_finding_id
    retired = fields.describe_values(severity=finding.severity, field_values=finding.field_values).retired
    return FindingPublishPlanItem(
        finding=finding,
        entry=entry,
        parent_finding_id=parent_id if nests else None,
        part_of=titles.get(parent_id) if parent_id is not None and not nests else None,
        retired=tuple(retired),
    )


def _finding_id(entry: FindingReportEntry) -> UUID:
    if entry.finding_id is None:
        raise ValueError(f"Report entry {entry.heading!r} has no finding ID.")
    return entry.finding_id
