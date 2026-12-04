# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Gather an Operation's selected findings and their evidence from memory, ready for a report."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from uuid import UUID

from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackResultSelection,
    FindingEvidence,
    FindingFields,
    Score,
    ScoreStatus,
)
from pyrit.output.finding_report.report import FindingReportEvidence, FindingReportField, FindingSelection

# Keeps every ID list a batch reads within SQL Server's 2100-parameter limit.
_EVIDENCE_BATCH_SIZE = 500
_HUMAN_SCORER = "ManualScorer"
_UNKNOWN_SCORER = "Unknown"
_BOOLEAN_SCORES = {"true": "True", "false": "False"}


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


@dataclass(frozen=True)
class ResolvedFindingEvidence:
    """
    A finding's evidence with its attack's current outcome, score, and the conversation to open.

    ``available`` is whether the attack result exists and its conversation has messages. The other fields are
    ``None`` when the attack result is gone.
    """

    evidence: FindingEvidence
    available: bool
    scenario_result_id: UUID | None = None
    source_operation_id: UUID | None = None
    source_operation_name: str | None = None
    objective: str | None = None
    outcome: AttackOutcome | None = None
    score: Score | None = None
    conversation_id: str | None = None


@dataclass(frozen=True)
class FindingEvidenceLinkTarget:
    """What a link to available evidence can point at: the evidence, its attack, and the conversation to open."""

    evidence_id: UUID
    attack_result_id: UUID
    conversation_id: str
    scenario_result_id: UUID | None


async def resolve_finding_evidence_async(*, evidence: Sequence[FindingEvidence]) -> list[ResolvedFindingEvidence]:
    """
    Read each evidence link's attack, with its current outcome, score, and the conversation holding that score.

    Links whose attack result is gone are kept and marked unavailable.

    Args:
        evidence (Sequence[FindingEvidence]): The evidence to resolve.

    Returns:
        list[ResolvedFindingEvidence]: The evidence in input order.
    """
    resolved: list[ResolvedFindingEvidence] = []
    for start in range(0, len(evidence), _EVIDENCE_BATCH_SIZE):
        resolved.extend(await _resolve_batch_async(evidence=evidence[start : start + _EVIDENCE_BATCH_SIZE]))
    return resolved


async def build_finding_selection_async(
    *,
    operation_id: UUID,
    finding_ids: Sequence[UUID],
    fields: FindingFields,
    link_for: Callable[[FindingEvidenceLinkTarget], str] | None = None,
    max_findings: int | None = None,
) -> FindingSelection:
    """
    Read selected findings of an Operation with all of their sub-findings and evidence.

    The findings come from one consistent read, in the dashboard's listing order. Each finding's evidence appears as
    its attack's objective, outcome, and score, newest link first.

    Args:
        operation_id (UUID): The Operation the findings belong to.
        finding_ids (Sequence[UUID]): The selected findings. Each includes all of its sub-findings.
        fields (FindingFields): The finding fields whose severity order sorts the findings.
        link_for (Callable[[FindingEvidenceLinkTarget], str] | None): Builds the link for evidence whose
            conversation can be opened. Defaults to None, for evidence without links.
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
    resolved = await resolve_finding_evidence_async(
        evidence=[item for finding in findings for item in linked.get(finding.id, [])]
    )
    by_id = {item.evidence.id: item for item in resolved}
    evidence = {
        finding.id: tuple(
            _project_evidence(resolved=by_id[item.id], operation_id=operation_id, link_for=link_for)
            for item in linked.get(finding.id, [])
        )
        for finding in findings
    }
    parents = await memory.get_findings_by_ids_async(
        operation_id=operation_id,
        finding_ids=list({finding.parent_finding_id for finding in findings if finding.parent_finding_id} - found),
    )
    return FindingSelection(
        operation_name=operation.name,
        findings=tuple(findings),
        evidence=evidence,
        part_of={parent.id: parent.title for parent in parents},
    )


async def _resolve_batch_async(*, evidence: Sequence[FindingEvidence]) -> list[ResolvedFindingEvidence]:
    from pyrit.memory import CentralMemory

    memory = CentralMemory.get_memory_instance()
    attacks = await memory.get_attack_results_async(
        attack_result_ids=list({str(item.attack_result_id) for item in evidence}),
        result_selection=AttackResultSelection.ALL_RESULTS,
    )
    owners = {attack.attack_result_id: attack for attack in attacks}
    linked_ids = {attack.operation_id for attack in attacks if attack.operation_id is not None}
    operation_names = (
        {saved.id: saved.name for saved in await memory.get_operations_async(operation_ids=list(linked_ids))}
        if linked_ids
        else {}
    )
    conversations = await _score_conversations_async(attacks=attacks)
    stats = await memory.get_conversation_stats_async(conversation_ids=list(set(conversations.values())))
    resolved = []
    for item in evidence:
        owner = owners.get(str(item.attack_result_id))
        if owner is None:
            resolved.append(ResolvedFindingEvidence(evidence=item, available=False))
            continue
        conversation_id = conversations[owner.attack_result_id]
        resolved.append(
            ResolvedFindingEvidence(
                evidence=item,
                available=conversation_id in stats and stats[conversation_id].message_count > 0,
                scenario_result_id=UUID(owner.attribution_parent_id) if owner.attribution_parent_id else None,
                source_operation_id=owner.operation_id,
                source_operation_name=(
                    operation_names.get(owner.operation_id) if owner.operation_id else owner.operation
                ),
                objective=owner.objective,
                outcome=owner.outcome,
                score=owner.last_score,
                conversation_id=conversation_id,
            )
        )
    return resolved


async def _score_conversations_async(*, attacks: Sequence[AttackResult]) -> dict[str, str]:
    """
    Find the conversation holding each attack's score, so the score shown and the transcript opened agree.

    Returns:
        dict[str, str]: By attack result ID, the active conversation holding its score, otherwise its main one.
    """
    from pyrit.memory import CentralMemory

    piece_ids = [
        str(attack.last_score.message_piece_id)
        for attack in attacks
        if attack.last_score is not None and attack.last_score.message_piece_id is not None
    ]
    pieces = (
        await CentralMemory.get_memory_instance().get_message_pieces_async(prompt_ids=piece_ids) if piece_ids else []
    )
    scored_in: dict[str, str] = {str(piece.id): str(piece.conversation_id) for piece in pieces}
    conversations: dict[str, str] = {}
    for attack in attacks:
        score = attack.last_score
        scored = scored_in.get(str(score.message_piece_id)) if score is not None else None
        active = attack.get_active_conversation_ids()
        conversations[attack.attack_result_id] = (
            scored if scored is not None and scored in active else attack.conversation_id
        )
    return conversations


def _project_evidence(
    *,
    resolved: ResolvedFindingEvidence,
    operation_id: UUID,
    link_for: Callable[[FindingEvidenceLinkTarget], str] | None,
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
    # As on the dashboard, an attack's Operation is named only when it isn't the selection's own.
    if resolved.source_operation_id != operation_id:
        details.append(
            FindingReportField(label="From operation", value=resolved.source_operation_name or "Not in an operation")
        )
    link_url = None
    if link_for is not None and resolved.available and resolved.conversation_id is not None:
        link_url = link_for(
            FindingEvidenceLinkTarget(
                evidence_id=resolved.evidence.id,
                attack_result_id=resolved.evidence.attack_result_id,
                conversation_id=resolved.conversation_id,
                scenario_result_id=resolved.scenario_result_id,
            )
        )
    return FindingReportEvidence(
        title=objective,
        summary=summary,
        details=tuple(details),
        link_url=link_url,
        available=resolved.available,
    )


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
