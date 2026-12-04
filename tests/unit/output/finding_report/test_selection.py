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
    ComponentIdentifier,
    Finding,
    FindingEvidence,
    Message,
    MessagePiece,
    Operation,
    Score,
)
from pyrit.output import (
    FindingEvidenceLinkTarget,
    FindingSelection,
    FindingSelectionNotFoundError,
    FindingSelectionTooLargeError,
    build_finding_selection_async,
)
from pyrit.output.finding_report import selection
from pyrit.output.finding_report.markdown import MarkdownFindingReportPrinter
from pyrit.output.finding_report.report import (
    EVIDENCE_NOTE,
    UNAVAILABLE_EVIDENCE,
    UNLINKED_EVIDENCE_NOTE,
    FindingReportEvidence,
    FindingReportField,
    build_finding_report,
)
from pyrit.output.finding_report.selection import ResolvedFindingEvidence, resolve_finding_evidence_async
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


async def test_build_finding_selection_links_only_available_evidence_with_a_conversation(
    sqlite_instance: SQLiteMemory,
) -> None:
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
    targets: list[FindingEvidenceLinkTarget] = []

    def link_for(target: FindingEvidenceLinkTarget) -> str:
        targets.append(target)
        return f"link-{len(targets)}"

    with_links = await _select_async(operation_id=operation.id, finding_ids=[finding.id], link_for=link_for)
    without_links = await _select_async(operation_id=operation.id, finding_ids=[finding.id])

    assert targets == [
        FindingEvidenceLinkTarget(
            evidence_id=linked.id,
            attack_result_id=UUID(available.attack_result_id),
            conversation_id="main",
            scenario_result_id=scenario_result_id,
        )
    ]
    assert set(with_links.evidence[finding.id]) == {
        FindingReportEvidence(
            title="main",
            summary=(FindingReportField(label="Outcome", value="Success"), NOT_SCORED),
            details=(),
            link_url="link-1",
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
    assert all(evidence.link_url is None for evidence in without_links.evidence[finding.id])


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
    fields = get_active_finding_fields()
    selected = await build_finding_selection_async(
        operation_id=operation.id,
        finding_ids=[finding.id],
        fields=fields,
        link_for=(lambda target: f"https://pyrit.example.test/{target.evidence_id}") if linked else None,
    )

    report = build_finding_report(
        operation_name=selected.operation_name,
        findings=selected.findings,
        fields=fields,
        evidence=selected.evidence,
        part_of=selected.part_of,
    )
    rendered = await MarkdownFindingReportPrinter().render_async(report)

    ((evidence,),) = selected.evidence.values()
    assert evidence.available
    assert (evidence.link_url is not None) == linked
    assert report.evidence_note == (EVIDENCE_NOTE if linked else UNLINKED_EVIDENCE_NOTE)
    assert report.evidence_note in rendered
    assert UNAVAILABLE_EVIDENCE not in rendered


async def test_resolve_finding_evidence_marks_missing_and_messageless_attacks_unavailable(
    sqlite_instance: SQLiteMemory,
) -> None:
    messageless = AttackResult(conversation_id="nothing-saved", objective="Messageless")
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[messageless])
    evidence = [
        FindingEvidence(finding_id=uuid4(), attack_result_id=uuid4()),
        FindingEvidence(finding_id=uuid4(), attack_result_id=UUID(messageless.attack_result_id)),
    ]

    gone, saved = await resolve_finding_evidence_async(evidence=evidence)

    assert gone == ResolvedFindingEvidence(evidence=evidence[0], available=False)
    assert (saved.available, saved.objective, saved.outcome, saved.conversation_id) == (
        False,
        "Messageless",
        AttackOutcome.UNDETERMINED,
        "nothing-saved",
    )


async def test_resolve_finding_evidence_keeps_an_older_attack_sharing_a_conversation(
    sqlite_instance: SQLiteMemory,
) -> None:
    attacks = [
        AttackResult(conversation_id="shared", objective=objective, timestamp=datetime(2026, 1, day, tzinfo=UTC))
        for day, objective in [(1, "First run"), (2, "Second run")]
    ]
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=attacks)
    await sqlite_instance.add_message_to_memory_async(
        request=Message(message_pieces=[MessagePiece(role="user", original_value="Shared", conversation_id="shared")])
    )
    evidence = [
        FindingEvidence(finding_id=uuid4(), attack_result_id=UUID(attack.attack_result_id)) for attack in attacks
    ]

    resolved = await resolve_finding_evidence_async(evidence=evidence)

    assert [(item.objective, item.available) for item in resolved] == [("First run", True), ("Second run", True)]


async def test_resolve_finding_evidence_reads_in_batches(
    sqlite_instance: SQLiteMemory, selected_findings_async: tuple[Operation, list[Finding]]
) -> None:
    _, findings = selected_findings_async
    linked = await sqlite_instance.get_finding_evidence_for_findings_async(
        finding_ids=[finding.id for finding in findings]
    )
    evidence = [item for items in linked.values() for item in items]
    unbatched = await resolve_finding_evidence_async(evidence=evidence)
    with (
        patch.object(selection, "_EVIDENCE_BATCH_SIZE", 2),
        patch.object(
            sqlite_instance, "get_attack_results_async", wraps=sqlite_instance.get_attack_results_async
        ) as owners,
    ):
        batched = await resolve_finding_evidence_async(evidence=evidence)

    assert len(evidence) == 6
    assert batched == unbatched
    assert [item.evidence for item in batched] == evidence
    assert owners.call_count == 3


@pytest.mark.parametrize(
    ("score_value", "scorer", "expected"),
    [
        ("true", "SubStringScorer", "True (SubStringScorer)"),
        ("false", "ManualScorer", "False (human review)"),
        ("0.75", "SelfAskLikertScorer", "0.75 (SelfAskLikertScorer)"),
    ],
)
def test_score_text_capitalizes_booleans_and_names_human_review(score_value: str, scorer: str, expected: str) -> None:
    score = Score(
        score_value=score_value,
        score_type="float_scale" if score_value == "0.75" else "true_false",
        score_rationale="Synthetic rationale",
        scorer_class_identifier=ComponentIdentifier(class_name=scorer, class_module="pyrit.score"),
        message_piece_id=uuid4(),
    )

    assert selection._score_text(score) == expected
