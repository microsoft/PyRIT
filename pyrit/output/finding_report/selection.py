# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Gather an Operation's selected findings and their evidence from memory, ready for a report."""

from collections.abc import Sequence
from uuid import UUID

from pyrit.models import FindingFields
from pyrit.output.finding_report.report import FindingSelection


class FindingSelectionNotFoundError(LookupError):
    """Raised when the Operation doesn't exist, or a selected finding isn't in it."""


class FindingSelectionTooLargeError(ValueError):
    """Raised when the selected findings, counting all of their sub-findings, are more than the caller allows."""

    def __init__(self, *, max_findings: int) -> None:
        """
        Name the limit the selection exceeded.

        Args:
            max_findings (int): The most findings the caller allows, counting sub-findings.
        """
        super().__init__(f"Select at most {max_findings:,} findings, counting sub-findings.")
        self.max_findings = max_findings


async def build_finding_selection_async(
    *,
    operation_id: UUID,
    finding_ids: Sequence[UUID],
    fields: FindingFields,
    max_findings: int | None = None,
) -> FindingSelection:
    """
    Read selected findings of an Operation with all of their sub-findings and evidence.

    The findings come from one consistent read, in the dashboard's listing order. Each finding's evidence is resolved
    to its attack's current outcome and score, newest link first. Pass the selection to ``build_finding_report``.

    Args:
        operation_id (UUID): The Operation the findings belong to.
        finding_ids (Sequence[UUID]): The selected findings. Each includes all of its sub-findings.
        fields (FindingFields): The finding fields whose severity order sorts the findings.
        max_findings (int | None): The most findings to read, counting sub-findings. Defaults to None, for no limit.

    Returns:
        FindingSelection: The findings, their evidence, and the titles of parents outside the selection.

    Raises:
        FindingSelectionNotFoundError: If the Operation doesn't exist, or a selected finding isn't in it.
        FindingSelectionTooLargeError: If there are more than ``max_findings`` findings, counting sub-findings.
    """
    from pyrit.memory import CentralMemory

    memory = CentralMemory.get_memory_instance()
    try:
        operation = await memory.require_operation_async(operation_id=operation_id)
    except LookupError as exc:
        raise FindingSelectionNotFoundError(f"Operation '{operation_id}' not found.") from exc
    # One snapshot of the selected trees: every path step is among these findings, so they are not read again.
    findings = await memory.get_finding_subtrees_async(
        operation_id=operation_id, finding_ids=finding_ids, severity_order=fields.severity_order
    )
    found = {finding.id for finding in findings}
    missing = next((finding_id for finding_id in finding_ids if finding_id not in found), None)
    if missing is not None:
        raise FindingSelectionNotFoundError(f"Finding '{missing}' not found in operation '{operation_id}'.")
    if max_findings is not None and len(findings) > max_findings:
        raise FindingSelectionTooLargeError(max_findings=max_findings)
    linked = await memory.get_finding_evidence_for_findings_async(finding_ids=[finding.id for finding in findings])
    resolved = await memory.get_resolved_finding_evidence_async(
        evidence=[item for finding in findings for item in linked.get(finding.id, [])]
    )
    by_id = {item.evidence.id: item for item in resolved}
    parents = await memory.get_findings_by_ids_async(
        operation_id=operation_id,
        finding_ids=list({finding.parent_finding_id for finding in findings if finding.parent_finding_id} - found),
    )
    return FindingSelection(
        operation_id=operation.id,
        operation_name=operation.name,
        findings=tuple(findings),
        evidence={finding.id: tuple(by_id[item.id] for item in linked.get(finding.id, [])) for finding in findings},
        part_of={parent.id: parent.title for parent in parents},
    )
