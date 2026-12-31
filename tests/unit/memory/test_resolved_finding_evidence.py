# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from sqlalchemy.orm import Session

from pyrit.memory import AttackResultEntry, SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    ConversationReference,
    ConversationType,
    FindingEvidence,
    Message,
    MessagePiece,
    Operation,
    ResolvedFindingEvidence,
    Score,
)

pytestmark = pytest.mark.usefixtures("patch_central_database")


async def _save_attacks_async(*, memory: SQLiteMemory, count: int) -> list[AttackResult]:
    """Save attacks that each have one saved message, so their evidence is available."""
    attacks = [
        AttackResult(conversation_id=f"conversation-{index}", objective=f"Objective {index}") for index in range(count)
    ]
    await memory.add_attack_results_to_memory_async(attack_results=attacks)
    for attack in attacks:
        await memory.add_message_to_memory_async(
            request=Message(
                message_pieces=[
                    MessagePiece(role="user", original_value="Saved", conversation_id=attack.conversation_id)
                ]
            )
        )
    return attacks


def _evidence_for(attacks: list[AttackResult]) -> list[FindingEvidence]:
    return [FindingEvidence(finding_id=uuid4(), attack_result_id=UUID(attack.attack_result_id)) for attack in attacks]


async def _save_pieces_async(*, memory: SQLiteMemory, conversation_ids: list[str]) -> dict[str, MessagePiece]:
    pieces = {
        conversation_id: MessagePiece(role="assistant", original_value=conversation_id, conversation_id=conversation_id)
        for conversation_id in conversation_ids
    }
    await memory.add_message_pieces_to_memory_async(message_pieces=list(pieces.values()))
    return pieces


async def _save_score_async(*, memory: SQLiteMemory, piece: MessagePiece, scorer: str, value: str) -> Score:
    score = Score(
        score_value=value,
        score_type="true_false",
        score_rationale=f"{scorer} on {piece.conversation_id}",
        scorer_class_identifier=ComponentIdentifier(class_name=scorer, class_module="pyrit.score"),
        message_piece_id=piece.id,
    )
    await memory.add_scores_to_memory_async(scores=[score])
    return score


async def test_get_resolved_finding_evidence_reads_in_constant_queries(sqlite_instance: SQLiteMemory) -> None:
    evidence = _evidence_for(await _save_attacks_async(memory=sqlite_instance, count=3))
    with (
        patch.object(
            sqlite_instance, "get_attack_results_async", wraps=sqlite_instance.get_attack_results_async
        ) as owners,
        patch.object(
            sqlite_instance, "get_conversation_stats_async", wraps=sqlite_instance.get_conversation_stats_async
        ) as stats,
    ):
        resolved = await sqlite_instance.get_resolved_finding_evidence_async(evidence=evidence)

    owners.assert_called_once()
    stats.assert_called_once()
    assert [(item.evidence, item.objective, item.available) for item in resolved] == [
        (item, f"Objective {index}", True) for index, item in enumerate(evidence)
    ]


async def test_get_resolved_finding_evidence_marks_missing_and_messageless_attacks_unavailable(
    sqlite_instance: SQLiteMemory,
) -> None:
    messageless = AttackResult(conversation_id="nothing-saved", objective="Messageless")
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[messageless])
    evidence = [
        FindingEvidence(finding_id=uuid4(), attack_result_id=uuid4()),
        FindingEvidence(finding_id=uuid4(), attack_result_id=UUID(messageless.attack_result_id)),
    ]

    gone, saved = await sqlite_instance.get_resolved_finding_evidence_async(evidence=evidence)

    assert gone == ResolvedFindingEvidence(evidence=evidence[0], available=False)
    assert (saved.available, saved.objective, saved.outcome, saved.conversation_id) == (
        False,
        "Messageless",
        AttackOutcome.UNDETERMINED,
        "nothing-saved",
    )


async def test_get_resolved_finding_evidence_keeps_an_older_attack_sharing_a_conversation(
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

    resolved = await sqlite_instance.get_resolved_finding_evidence_async(evidence=_evidence_for(attacks))

    assert [(item.objective, item.available) for item in resolved] == [("First run", True), ("Second run", True)]


async def test_get_resolved_finding_evidence_reads_in_batches(sqlite_instance: SQLiteMemory) -> None:
    evidence = _evidence_for(await _save_attacks_async(memory=sqlite_instance, count=6))
    unbatched = await sqlite_instance.get_resolved_finding_evidence_async(evidence=evidence)
    with (
        patch.object(sqlite_instance, "_RESOLVED_EVIDENCE_BATCH_SIZE", 2),
        patch.object(
            sqlite_instance, "get_attack_results_async", wraps=sqlite_instance.get_attack_results_async
        ) as owners,
    ):
        batched = await sqlite_instance.get_resolved_finding_evidence_async(evidence=evidence)

    assert batched == unbatched
    assert [item.evidence for item in batched] == evidence
    assert owners.call_count == 3


async def test_get_resolved_finding_evidence_opens_the_active_conversation_holding_the_score(
    sqlite_instance: SQLiteMemory,
) -> None:
    pieces = await _save_pieces_async(memory=sqlite_instance, conversation_ids=["main", "branch", "detached"])
    branch = ConversationReference(conversation_id="branch", conversation_type=ConversationType.PRUNED)
    attacks = [
        AttackResult(
            conversation_id="main",
            objective="Scored on a branch",
            automated_score=await _save_score_async(
                memory=sqlite_instance, piece=pieces["branch"], scorer="SelfAskTrueFalseScorer", value="true"
            ),
            related_conversations={branch},
        ),
        # A score on a conversation that is not part of the attack opens the main conversation.
        AttackResult(
            conversation_id="main",
            objective="Scored elsewhere",
            automated_score=await _save_score_async(
                memory=sqlite_instance, piece=pieces["detached"], scorer="SelfAskTrueFalseScorer", value="true"
            ),
        ),
        AttackResult(conversation_id="main", objective="Unscored"),
    ]
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=attacks)

    resolved = await sqlite_instance.get_resolved_finding_evidence_async(evidence=_evidence_for(attacks))

    assert [(item.objective, item.conversation_id, item.available) for item in resolved] == [
        ("Scored on a branch", "branch", True),
        ("Scored elsewhere", "main", True),
        ("Unscored", "main", True),
    ]


async def test_get_resolved_finding_evidence_returns_the_attacks_current_outcome_and_score(
    sqlite_instance: SQLiteMemory,
) -> None:
    pieces = await _save_pieces_async(memory=sqlite_instance, conversation_ids=["main", "branch"])
    automated = await _save_score_async(
        memory=sqlite_instance, piece=pieces["main"], scorer="SelfAskTrueFalseScorer", value="true"
    )
    human = await _save_score_async(
        memory=sqlite_instance, piece=pieces["branch"], scorer="ManualScorer", value="false"
    )
    attack = AttackResult(
        conversation_id="main",
        objective="Scored",
        automated_score=automated,
        human_score=human,
        outcome=AttackOutcome.FAILURE,
        related_conversations={
            ConversationReference(conversation_id="branch", conversation_type=ConversationType.PRUNED)
        },
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])

    (resolved,) = await sqlite_instance.get_resolved_finding_evidence_async(evidence=_evidence_for([attack]))

    # The human score is the attack's current score, so the branch it was given in is the one to open.
    assert resolved.outcome == AttackOutcome.FAILURE
    assert resolved.score is not None
    assert (resolved.score.id, resolved.score.score_rationale) == (human.id, "ManualScorer on branch")
    assert resolved.conversation_id == "branch"


async def test_get_resolved_finding_evidence_names_the_attacks_operation(sqlite_instance: SQLiteMemory) -> None:
    saved = await sqlite_instance.add_operation_async(Operation(name="Saved operation"))
    attacks = [
        AttackResult(conversation_id="main", objective="Linked", operation_id=saved.id),
        AttackResult(conversation_id="main", objective="Legacy", operation="Legacy operation"),
        AttackResult(conversation_id="main", objective="Unassigned"),
    ]
    # Legacy name-only rows predate Operation IDs and can no longer be written through the memory API.
    with Session(sqlite_instance.engine) as session:
        session.add_all(AttackResultEntry(entry=attack) for attack in attacks)
        session.commit()
    await _save_pieces_async(memory=sqlite_instance, conversation_ids=["main"])

    resolved = await sqlite_instance.get_resolved_finding_evidence_async(evidence=_evidence_for(attacks))

    assert [(item.source_operation_id, item.source_operation_name) for item in resolved] == [
        (saved.id, "Saved operation"),
        (None, "Legacy operation"),
        (None, None),
    ]
