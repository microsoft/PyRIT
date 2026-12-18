# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest

from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    Finding,
    FindingEvidence,
    Message,
    MessagePiece,
    Operation,
    ResolvedFindingEvidence,
)
from pyrit.output import (
    FindingSelection,
    FindingSelectionNotFoundError,
    FindingSelectionTooLargeError,
    build_finding_report,
    build_finding_selection_async,
)
from pyrit.output.finding_report.markdown import MarkdownFindingReportPrinter
from pyrit.output.finding_report.report import (
    EVIDENCE_NOTE,
    UNAVAILABLE_EVIDENCE,
    UNLINKED_EVIDENCE_NOTE,
    FindingReportEvidence,
    FindingReportField,
)
from pyrit.setup.finding_fields import get_active_finding_fields

pytestmark = pytest.mark.usefixtures("patch_central_database")

MISSING_ID = UUID(int=404)
NOT_SCORED = FindingReportField(label="Score", value="Not scored")


async def _add_attack_async(*, memory: SQLiteMemory, conversation_id: str, **fields: object) -> AttackResult:
    attack = AttackResult(conversation_id=conversation_id, objective=conversation_id, **fields)
    await memory.add_attack_results_to_memory_async(attack_results=[attack])
    await memory.add_message_to_memory_async(
        request=Message(
            message_pieces=[MessagePiece(role="user", original_value=conversation_id, conversation_id=conversation_id)]
        )
    )
    return attack


async def _link_async(*, memory: SQLiteMemory, finding: Finding, attack_result_id: str | UUID) -> FindingEvidence:
    return await memory.add_finding_evidence_async(
        evidence=FindingEvidence(finding_id=finding.id, attack_result_id=UUID(str(attack_result_id)))
    )


@pytest.fixture
async def selected_findings_async(sqlite_instance: SQLiteMemory) -> tuple[Operation, list[Finding]]:
    """Save a low, a critical, and a moderate finding, each with two available pieces of evidence."""
    operation = await sqlite_instance.add_operation_async(Operation(name="Selected"))
    findings = []
    for severity in ["low", "critical", "moderate"]:
        finding = await sqlite_instance.add_finding_async(
            finding=Finding(operation_id=operation.id, title=severity.title(), severity=severity)
        )
        for index in range(2):
            attack = await _add_attack_async(
                memory=sqlite_instance, conversation_id=f"{severity}-{index}", operation_id=operation.id
            )
            await _link_async(memory=sqlite_instance, finding=finding, attack_result_id=attack.attack_result_id)
        findings.append(finding)
    return operation, findings


async def _select_async(*, operation_id: UUID, finding_ids: list[UUID], **kwargs: object) -> FindingSelection:
    return await build_finding_selection_async(
        operation_id=operation_id, finding_ids=finding_ids, fields=get_active_finding_fields(), **kwargs
    )


async def test_build_finding_selection_reads_findings_once_in_listing_order(
    sqlite_instance: SQLiteMemory, selected_findings_async: tuple[Operation, list[Finding]]
) -> None:
    operation, findings = selected_findings_async
    finding_ids = [finding.id for finding in findings]
    with (
        patch.object(
            sqlite_instance, "get_finding_subtrees_async", wraps=sqlite_instance.get_finding_subtrees_async
        ) as subtrees,
        patch.object(
            sqlite_instance, "get_attack_results_async", wraps=sqlite_instance.get_attack_results_async
        ) as owners,
        patch.object(
            sqlite_instance, "get_conversation_stats_async", wraps=sqlite_instance.get_conversation_stats_async
        ) as stats,
        patch.object(sqlite_instance, "get_finding_evidence_async", side_effect=AssertionError("paged evidence read")),
        patch.object(sqlite_instance, "get_findings_async", side_effect=AssertionError("paged findings read")),
    ):
        selected = await _select_async(operation_id=operation.id, finding_ids=finding_ids)

    subtrees.assert_called_once()
    assert subtrees.call_args.kwargs["finding_ids"] == finding_ids
    owners.assert_called_once()
    stats.assert_called_once()
    assert selected.operation_name == "Selected"
    assert [finding.title for finding in selected.findings] == ["Critical", "Moderate", "Low"]
    assert {finding_id: len(items) for finding_id, items in selected.evidence.items()} == dict.fromkeys(finding_ids, 2)
    assert selected.part_of == {}


async def test_build_finding_selection_names_parents_outside_the_selection(sqlite_instance: SQLiteMemory) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Nested"))
    parent = await sqlite_instance.add_finding_async(
        finding=Finding(operation_id=operation.id, title="Parent", severity="low")
    )
    child = await sqlite_instance.add_finding_async(
        finding=Finding(operation_id=operation.id, title="Child", severity="low", parent_finding_id=parent.id)
    )
    grandchild = await sqlite_instance.add_finding_async(
        finding=Finding(operation_id=operation.id, title="Grandchild", severity="low", parent_finding_id=child.id)
    )

    selected = await _select_async(operation_id=operation.id, finding_ids=[child.id])

    assert {finding.id for finding in selected.findings} == {child.id, grandchild.id}
    assert selected.evidence == {child.id: (), grandchild.id: ()}
    assert selected.part_of == {parent.id: "Parent"}


async def test_build_finding_selection_rejects_missing_and_foreign_findings(
    sqlite_instance: SQLiteMemory, selected_findings_async: tuple[Operation, list[Finding]]
) -> None:
    operation, findings = selected_findings_async
    other = await sqlite_instance.add_operation_async(Operation(name="Other"))
    foreign = await sqlite_instance.add_finding_async(
        finding=Finding(operation_id=other.id, title="Foreign", severity="low")
    )
    unknown = uuid4()
    for finding_ids, named in [([findings[0].id, foreign.id, unknown], foreign.id), ([unknown, foreign.id], unknown)]:
        with pytest.raises(
            FindingSelectionNotFoundError, match=f"Finding '{named}' not found in operation '{operation.id}'"
        ):
            await _select_async(operation_id=operation.id, finding_ids=finding_ids)
    with pytest.raises(FindingSelectionNotFoundError, match=f"Operation '{MISSING_ID}' not found."):
        await _select_async(operation_id=MISSING_ID, finding_ids=[findings[0].id])


async def test_build_finding_selection_counts_sub_findings_before_reading_evidence(
    sqlite_instance: SQLiteMemory,
) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Capped"))
    parent = await sqlite_instance.add_finding_async(
        finding=Finding(operation_id=operation.id, title="Parent", severity="low")
    )
    await sqlite_instance.add_finding_async(
        finding=Finding(operation_id=operation.id, title="Child", severity="low", parent_finding_id=parent.id)
    )

    within = await _select_async(operation_id=operation.id, finding_ids=[parent.id], max_findings=2)
    with (
        patch.object(
            sqlite_instance,
            "get_finding_evidence_for_findings_async",
            side_effect=AssertionError("evidence read"),
        ),
        pytest.raises(FindingSelectionTooLargeError, match="Select at most 1 findings") as raised,
    ):
        await _select_async(operation_id=operation.id, finding_ids=[parent.id], max_findings=1)

    assert len(within.findings) == 2
    assert raised.value.max_findings == 1


async def test_finding_report_links_only_available_evidence_with_a_conversation(sqlite_instance: SQLiteMemory) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Links"))
    finding = await sqlite_instance.add_finding_async(
        finding=Finding(operation_id=operation.id, title="Linked", severity="low")
    )
    scenario_result_id = uuid4()
    available = await _add_attack_async(
        memory=sqlite_instance,
        conversation_id="main",
        operation_id=operation.id,
        outcome=AttackOutcome.SUCCESS,
        attribution_parent_id=str(scenario_result_id),
    )
    messageless = AttackResult(conversation_id="nothing-saved", objective="Messageless", operation_id=operation.id)
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[messageless])
    gone = uuid4()
    linked = await _link_async(memory=sqlite_instance, finding=finding, attack_result_id=available.attack_result_id)
    await _link_async(memory=sqlite_instance, finding=finding, attack_result_id=messageless.attack_result_id)
    await _link_async(memory=sqlite_instance, finding=finding, attack_result_id=gone)
    selected = await _select_async(operation_id=operation.id, finding_ids=[finding.id])
    targets: list[tuple[ResolvedFindingEvidence, str]] = []

    def link_for(resolved: ResolvedFindingEvidence, conversation_id: str) -> str:
        targets.append((resolved, conversation_id))
        return f"https://pyrit.example.test/link-{len(targets)}"

    (entry,) = build_finding_report(selection=selected, fields=get_active_finding_fields(), link_for=link_for).findings

    ((resolved, conversation_id),) = targets
    assert (resolved.evidence, resolved.scenario_result_id, conversation_id) == (linked, scenario_result_id, "main")
    assert set(entry.evidence) == {
        FindingReportEvidence(
            title="main",
            summary=(FindingReportField(label="Outcome", value="Success"), NOT_SCORED),
            details=(),
            link_url="https://pyrit.example.test/link-1",
            available=True,
        ),
        FindingReportEvidence(
            title="Messageless",
            summary=(FindingReportField(label="Outcome", value="Undetermined"), NOT_SCORED),
            details=(),
            link_url=None,
            available=False,
        ),
        FindingReportEvidence(title=str(gone), summary=(), details=(), link_url=None, available=False),
    }


async def test_finding_report_lists_evidence_newest_link_first(sqlite_instance: SQLiteMemory) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Ordered"))
    finding = await sqlite_instance.add_finding_async(
        finding=Finding(operation_id=operation.id, title="Twice linked", severity="low")
    )
    for conversation_id, minute in [("older", 1), ("newer", 2)]:
        attack = await _add_attack_async(memory=sqlite_instance, conversation_id=conversation_id)
        await sqlite_instance.add_finding_evidence_async(
            evidence=FindingEvidence(
                finding_id=finding.id,
                attack_result_id=UUID(attack.attack_result_id),
                attached_at=datetime(2026, 12, 4, 10, minute, tzinfo=UTC),
            )
        )

    selected = await _select_async(operation_id=operation.id, finding_ids=[finding.id])
    (entry,) = build_finding_report(selection=selected, fields=get_active_finding_fields()).findings

    assert [item.objective for item in selected.evidence[finding.id]] == ["newer", "older"]
    assert [evidence.title for evidence in entry.evidence] == ["newer", "older"]


@pytest.mark.parametrize("linked", [False, True])
async def test_finding_report_keeps_available_evidence_available_with_or_without_links(
    sqlite_instance: SQLiteMemory, linked: bool
) -> None:
    operation = await sqlite_instance.add_operation_async(Operation(name="Notebook"))
    finding = await sqlite_instance.add_finding_async(
        finding=Finding(operation_id=operation.id, title="Intact", severity="low")
    )
    attack = await _add_attack_async(
        memory=sqlite_instance, conversation_id="main", operation_id=operation.id, outcome=AttackOutcome.SUCCESS
    )
    await _link_async(memory=sqlite_instance, finding=finding, attack_result_id=attack.attack_result_id)
    selected = await _select_async(operation_id=operation.id, finding_ids=[finding.id])

    report = build_finding_report(
        selection=selected,
        fields=get_active_finding_fields(),
        link_for=(lambda resolved, _: f"https://pyrit.example.test/{resolved.evidence.id}") if linked else None,
    )
    rendered = await MarkdownFindingReportPrinter().render_async(report)

    ((evidence,),) = (entry.evidence for entry in report.findings)
    assert evidence.available
    assert (evidence.link_url is not None) == linked
    assert report.evidence_note == (EVIDENCE_NOTE if linked else UNLINKED_EVIDENCE_NOTE)
    assert report.evidence_note in rendered
    assert UNAVAILABLE_EVIDENCE not in rendered
