# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import uuid
from collections.abc import AsyncGenerator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from sqlalchemy import update

from pyrit.memory import MemoryInterface, SQLiteMemory
from pyrit.memory.memory_models import AgentConversationEntry
from pyrit.models import CoPyRITAgentConversation, MessagePiece
from pyrit.models.agent_approval import CoPyRITPendingCall

OPERATION = "create_operation"


async def _conversation_async(
    memory: MemoryInterface, *, owner: str | None = "local", turn_id: uuid.UUID | None = None
) -> uuid.UUID:
    conversation = CoPyRITAgentConversation(title="Approvals", owner_principal=owner)
    question = MessagePiece(role="user", conversation_id=str(conversation.id), original_value="Hello").to_message()
    await memory.add_copyrit_agent_conversation_async(
        conversation=conversation, first_message=question, turn_id=turn_id
    )
    return conversation.id


async def _round_async(
    memory: MemoryInterface, *, conversation_id: uuid.UUID, revises: list[uuid.UUID | None], operation: str = OPERATION
) -> list[CoPyRITPendingCall]:
    """Save one tool round with a result and pending call for each revision target."""

    def piece(role: str, text: str) -> MessagePiece:
        return MessagePiece(role=role, conversation_id=str(conversation_id), original_value=text)

    results = [piece("tool", f"held {index}") for index in range(len(revises))]
    calls = [
        CoPyRITPendingCall(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            tool_call_id=f"call-{index}",
            sequence=0,
            operation=operation,
            arguments={"name": f"Op {index}"},
            revises_proposal_id=revised,
        )
        for index, revised in enumerate(revises)
    ]
    messages = [piece("assistant", "calls").to_message(), *(result.to_message() for result in results)]
    await memory.add_copyrit_agent_round_async(
        messages=messages, calls_by_piece={result.id: call for result, call in zip(results, calls, strict=True)}
    )
    return calls


async def _expire_lease_async(memory: MemoryInterface, conversation_id: uuid.UUID) -> None:
    """Expire the conversation's lease, as when the worker holding it stopped renewing it."""
    async with await memory.get_session_async() as session, session.begin():
        await session.execute(
            update(AgentConversationEntry)
            .where(AgentConversationEntry.id == conversation_id)
            .values(lease_expires_at=datetime.now(UTC) - timedelta(seconds=1))
        )


async def _statuses_async(memory: MemoryInterface, conversation_id: uuid.UUID) -> dict[uuid.UUID, str]:
    return {
        call.id: call.status for call in await memory.get_copyrit_agent_calls_async(conversation_id=conversation_id)
    }


async def test_round_saves_calls_at_their_result_sequences(sqlite_instance: MemoryInterface) -> None:
    conversation_id = await _conversation_async(sqlite_instance)

    first, second = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[None, None])

    calls = await sqlite_instance.get_copyrit_agent_calls_async(conversation_id=conversation_id)
    assert [(call.id, call.sequence, call.status) for call in calls] == [
        (first.id, 2, "pending"),
        (second.id, 3, "pending"),
    ]
    messages = await sqlite_instance.get_conversation_messages_async(conversation_id=str(conversation_id))
    assert [message.api_role for message in messages] == ["user", "assistant", "tool", "tool"]
    assert await sqlite_instance.get_copyrit_agent_call_async(conversation_id=uuid.uuid4(), call_id=first.id) is None


async def test_replacement_supersedes_its_pending_original(sqlite_instance: MemoryInterface) -> None:
    conversation_id = await _conversation_async(sqlite_instance)
    (original,) = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[None])

    (replacement,) = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[original.id])

    saved = await sqlite_instance.get_copyrit_agent_call_async(conversation_id=conversation_id, call_id=original.id)
    assert saved is not None
    assert (saved.status, saved.superseded_by, saved.pending) == ("superseded", replacement.id, False)
    assert (
        await sqlite_instance.claim_copyrit_agent_call_async(
            conversation_id=conversation_id, call_id=original.id, decided_by="local", dismiss=True
        )
        is False
    )


@pytest.mark.parametrize("unavailable", ["unknown", "other operation", "dismissed", "same round twice"])
async def test_unavailable_replacement_rolls_back_the_whole_round(
    sqlite_instance: MemoryInterface, unavailable: str
) -> None:
    conversation_id = await _conversation_async(sqlite_instance)
    first, second = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[None, None])
    if unavailable == "dismissed":
        assert await sqlite_instance.claim_copyrit_agent_call_async(
            conversation_id=conversation_id, call_id=second.id, decided_by="local", dismiss=True
        )
    target = {"unknown": uuid.uuid4(), "same round twice": first.id}.get(unavailable, second.id)
    before = await sqlite_instance.get_conversation_messages_async(conversation_id=str(conversation_id))

    with pytest.raises(ValueError, match="can no longer be revised"):
        await _round_async(
            sqlite_instance,
            conversation_id=conversation_id,
            revises=[first.id, target],
            operation="other" if unavailable == "other operation" else OPERATION,
        )

    expected = {first.id: "pending", second.id: "dismissed" if unavailable == "dismissed" else "pending"}
    assert await _statuses_async(sqlite_instance, conversation_id) == expected
    after = await sqlite_instance.get_conversation_messages_async(conversation_id=str(conversation_id))
    assert len(after) == len(before)


async def test_round_rejects_a_call_without_a_saved_result_piece(sqlite_instance: MemoryInterface) -> None:
    conversation_id = await _conversation_async(sqlite_instance)
    call = CoPyRITPendingCall(
        id=uuid.uuid4(),
        conversation_id=conversation_id,
        tool_call_id="c",
        sequence=0,
        operation=OPERATION,
        arguments={},
    )
    message = MessagePiece(role="tool", conversation_id=str(conversation_id), original_value="held").to_message()

    with pytest.raises(ValueError, match="saved result piece"):
        await sqlite_instance.add_copyrit_agent_round_async(messages=[message], calls_by_piece={uuid.uuid4(): call})

    assert await sqlite_instance.get_copyrit_agent_calls_async(conversation_id=conversation_id) == []


async def test_approved_call_runs_once_and_records_its_outcome(sqlite_instance: MemoryInterface) -> None:
    conversation_id = await _conversation_async(sqlite_instance)
    (call,) = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[None])
    ids = {"conversation_id": conversation_id, "call_id": call.id}

    assert await sqlite_instance.claim_copyrit_agent_call_async(**ids, decided_by="local", dismiss=False)
    assert not await sqlite_instance.claim_copyrit_agent_call_async(**ids, decided_by="local", dismiss=False)
    assert await sqlite_instance.finish_copyrit_agent_call_async(
        **ids, status="succeeded", result={"id": 1}, detail=None
    )
    assert not await sqlite_instance.finish_copyrit_agent_call_async(**ids, status="failed", result=None, detail=None)

    saved = await sqlite_instance.get_copyrit_agent_call_async(**ids)
    assert saved is not None
    assert (saved.status, saved.result, saved.decided_by) == ("succeeded", {"id": 1}, "local")
    assert saved.decided_at is not None


@pytest.mark.parametrize(("dismiss", "status"), [(False, "executing"), (True, "dismissed")])
async def test_deciding_a_confirmed_failure_clears_its_outcome(
    sqlite_instance: MemoryInterface, dismiss: bool, status: str
) -> None:
    conversation_id = await _conversation_async(sqlite_instance)
    (call,) = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[None])
    ids = {"conversation_id": conversation_id, "call_id": call.id}
    assert await sqlite_instance.claim_copyrit_agent_call_async(**ids, decided_by="local", dismiss=False)
    assert await sqlite_instance.finish_copyrit_agent_call_async(
        **ids, status="failed", result={"status": 409}, detail="Name taken"
    )
    failed = await sqlite_instance.get_copyrit_agent_call_async(**ids)
    assert failed is not None and failed.pending

    assert await sqlite_instance.claim_copyrit_agent_call_async(**ids, decided_by="local", dismiss=dismiss)

    decided = await sqlite_instance.get_copyrit_agent_call_async(**ids)
    assert decided is not None
    assert (decided.status, decided.result, decided.detail) == (status, None, None)


@pytest.mark.parametrize(("owner", "decided_by", "claimed"), [("alice", None, False), (None, None, True)])
async def test_only_the_owner_can_decide(
    sqlite_instance: MemoryInterface, owner: str | None, decided_by: str | None, claimed: bool
) -> None:
    conversation_id = await _conversation_async(sqlite_instance, owner=owner)
    (call,) = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[None])

    result = await sqlite_instance.claim_copyrit_agent_call_async(
        conversation_id=conversation_id, call_id=call.id, decided_by=decided_by, dismiss=True
    )

    assert result is claimed
    assert await _statuses_async(sqlite_instance, conversation_id) == {call.id: "dismissed" if claimed else "pending"}


async def test_abandoned_execution_reads_unknown_and_is_never_retried(sqlite_instance: MemoryInterface) -> None:
    conversation_id = await _conversation_async(sqlite_instance)
    abandoned, other = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[None, None])
    ids = {"conversation_id": conversation_id, "call_id": abandoned.id}
    assert await sqlite_instance.claim_copyrit_agent_call_async(**ids, decided_by="local", dismiss=False)
    assert not await sqlite_instance.claim_copyrit_agent_call_async(
        conversation_id=conversation_id, call_id=other.id, decided_by="local", dismiss=False
    )

    await _expire_lease_async(sqlite_instance, conversation_id)

    assert (await _statuses_async(sqlite_instance, conversation_id))[abandoned.id] == "unknown"
    assert not await sqlite_instance.claim_copyrit_agent_call_async(**ids, decided_by="local", dismiss=False)
    assert await sqlite_instance.claim_copyrit_agent_call_async(
        conversation_id=conversation_id, call_id=other.id, decided_by="local", dismiss=True
    )
    turn_id = uuid.uuid4()
    assert await sqlite_instance.claim_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=turn_id)
    assert await sqlite_instance.finish_copyrit_agent_call_async(
        **ids, status="succeeded", result=None, detail="Finished late"
    )
    assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation_id) == turn_id

    assert (await _statuses_async(sqlite_instance, conversation_id))[abandoned.id] == "succeeded"


async def test_turn_lease_and_approvals_exclude_each_other(sqlite_instance: MemoryInterface) -> None:
    first_turn = uuid.uuid4()
    conversation_id = await _conversation_async(sqlite_instance, turn_id=first_turn)
    (call,) = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[None])
    claim = {"conversation_id": conversation_id, "call_id": call.id, "decided_by": "local", "dismiss": False}

    assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation_id) == first_turn
    assert not await sqlite_instance.claim_copyrit_agent_call_async(**claim)
    assert not await sqlite_instance.claim_copyrit_agent_lease_async(
        conversation_id=conversation_id, holder_id=uuid.uuid4()
    )
    await sqlite_instance.release_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=uuid.uuid4())
    assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation_id) == first_turn
    await sqlite_instance.release_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=first_turn)

    assert await sqlite_instance.claim_copyrit_agent_call_async(**claim)
    assert not await sqlite_instance.claim_copyrit_agent_lease_async(
        conversation_id=conversation_id, holder_id=uuid.uuid4()
    )
    assert await sqlite_instance.finish_copyrit_agent_call_async(
        conversation_id=conversation_id, call_id=call.id, status="unknown", result=None, detail=None
    )
    next_turn = uuid.uuid4()
    assert await sqlite_instance.claim_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=next_turn)
    assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation_id) == next_turn


async def test_expired_turn_lease_lets_another_turn_claim(sqlite_instance: MemoryInterface) -> None:
    with patch.object(MemoryInterface, "COPYRIT_AGENT_LEASE", timedelta(0)):
        conversation_id = await _conversation_async(sqlite_instance, turn_id=uuid.uuid4())
        assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation_id) is None
        assert await sqlite_instance.claim_copyrit_agent_lease_async(
            conversation_id=conversation_id, holder_id=uuid.uuid4()
        )


@pytest.fixture
async def file_memory(tmp_path: Path) -> AsyncGenerator[SQLiteMemory, None]:
    """A migrated file database, whose concurrent sessions use separate connections."""
    memory = SQLiteMemory.__new__(SQLiteMemory)
    with patch.object(memory, "cleanup"):
        memory.__init__(db_path=tmp_path / "approvals.sqlite", _defer_initialization=True)
    memory.results_path = str(tmp_path)
    memory.disable_embedding()
    try:
        await memory.initialize_async()
        yield memory
    finally:
        await memory.dispose_engine_async()


async def test_concurrent_decisions_on_separate_connections_admit_one(file_memory: SQLiteMemory) -> None:
    conversation_id = await _conversation_async(file_memory)
    calls = await _round_async(file_memory, conversation_id=conversation_id, revises=[None] * 4)
    lock = MemoryInterface._lock_copyrit_agent_conversation_async

    async def lock_then_pause_async(**kwargs: Any) -> AgentConversationEntry | None:
        # Without the lock, every claim reads the conversation as idle during this pause and then claims it.
        header = await lock(**kwargs)
        await asyncio.sleep(0.02)
        return header

    with patch.object(MemoryInterface, "_lock_copyrit_agent_conversation_async", staticmethod(lock_then_pause_async)):
        results = await asyncio.gather(
            *(
                file_memory.claim_copyrit_agent_call_async(
                    conversation_id=conversation_id, call_id=call.id, decided_by="local", dismiss=False
                )
                for call in [*calls, *calls]
            ),
            file_memory.claim_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=uuid.uuid4()),
        )

    assert results.count(True) == 1
    statuses = list((await _statuses_async(file_memory, conversation_id)).values())
    assert statuses.count("executing") == (0 if results[-1] else 1)


async def test_only_the_lease_holder_renews_it_and_an_approval_holds_it_until_its_outcome(
    sqlite_instance: MemoryInterface,
) -> None:
    turn_id = uuid.uuid4()
    conversation_id = await _conversation_async(sqlite_instance, turn_id=turn_id)
    (call,) = await _round_async(sqlite_instance, conversation_id=conversation_id, revises=[None])
    ids = {"conversation_id": conversation_id, "call_id": call.id}

    assert not await sqlite_instance.renew_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=call.id)
    assert await sqlite_instance.renew_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=turn_id)
    await sqlite_instance.release_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=turn_id)
    assert not await sqlite_instance.renew_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=turn_id)

    assert await sqlite_instance.claim_copyrit_agent_call_async(**ids, decided_by="local", dismiss=False)
    assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation_id) == call.id
    assert await sqlite_instance.renew_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=call.id)
    assert await sqlite_instance.finish_copyrit_agent_call_async(**ids, status="succeeded", result=None, detail=None)
    assert await sqlite_instance.get_copyrit_agent_lease_holder_async(conversation_id=conversation_id) is None


async def test_a_renewal_extends_the_lease_by_a_full_term(sqlite_instance: MemoryInterface) -> None:
    turn_id = uuid.uuid4()
    conversation_id = await _conversation_async(sqlite_instance, turn_id=turn_id)
    async with await sqlite_instance.get_session_async() as session, session.begin():
        await session.execute(
            update(AgentConversationEntry)
            .where(AgentConversationEntry.id == conversation_id)
            .values(lease_expires_at=datetime.now(UTC) + timedelta(seconds=5))
        )

    renewed_at = datetime.now(UTC)
    assert await sqlite_instance.renew_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=turn_id)

    async with await sqlite_instance.get_session_async() as session:
        header = await session.get(AgentConversationEntry, conversation_id)
    assert header is not None and header.lease_expires_at is not None
    assert header.lease_expires_at >= renewed_at + sqlite_instance.COPYRIT_AGENT_LEASE - timedelta(seconds=1)
