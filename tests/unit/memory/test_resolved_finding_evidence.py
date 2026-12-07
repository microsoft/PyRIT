# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest

from pyrit.memory import SQLiteMemory
from pyrit.models import AttackOutcome, AttackResult, FindingEvidence, Message, MessagePiece, ResolvedFindingEvidence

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
