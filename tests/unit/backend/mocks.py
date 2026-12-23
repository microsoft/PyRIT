# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared attack and finding helpers for backend service tests."""

import asyncio
import json
from collections.abc import AsyncGenerator, Callable, Collection, Generator, Mapping
from contextlib import asynccontextmanager, contextmanager
from datetime import UTC, datetime
from typing import Any
from unittest.mock import MagicMock, patch

from pyrit.backend.models.message_sends import MessageSendState, MessageSendStatus
from pyrit.backend.rest_tools import RestOperation
from pyrit.backend.services.agent_tools import AgentRestToolset
from pyrit.backend.services.message_send_service import MessageSendService
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    CapabilityName,
    ComponentIdentifier,
    Finding,
    Message,
)
from pyrit.prompt_target import PromptTarget
from unit.async_utils import TEST_WATCHDOG_SECONDS


async def read_finding_async(*, memory: MemoryInterface, finding: Finding) -> Finding:
    """Read a finding back from memory, failing if it is gone."""
    stored = await memory.get_finding_async(operation_id=finding.operation_id, finding_id=finding.id)
    assert stored is not None
    return stored


@contextmanager
def failing_saves(
    memory: MemoryInterface, *, when: Callable[[Message], bool], error: Exception
) -> Generator[None, None, None]:
    """Make saving a message ``when`` matches raise ``error``; other messages save as usual."""
    save_async = memory.add_message_to_memory_async

    async def save_or_fail_async(*, request: Message) -> None:
        if when(request):
            raise error
        await save_async(request=request)

    with patch.object(memory, "add_message_to_memory_async", save_or_fail_async):
        yield


class MockRestToolset(AgentRestToolset):
    """
    Stands in for ``RestToolset``: answers each offered operation with a fixed result and records every call.

    With ``hold``, each call waits for it after being recorded, and sets ``entered``.
    """

    def __init__(
        self,
        *,
        results: Mapping[str, object] | None = None,
        failing: Collection[str] = (),
        writes: Collection[str] = (),
    ) -> None:
        self.results = dict(results or {})
        self.failing = set(failing)
        self.writes = set(writes)
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []
        self.entered = asyncio.Event()
        self.hold: asyncio.Event | None = None

    @property
    def operations(self) -> list[RestOperation]:
        return [
            RestOperation(
                name=name,
                read_only=name not in self.writes,
                method="get",
                path=f"/api/{name}",
                description=f"Call {name}.",
                path_parameters=(),
                query_parameters=(),
                has_body=False,
                input_schema={"type": "object", "properties": {}},
            )
            for name in self.results
        ]

    def validate_write_arguments(self, *, operation: RestOperation, arguments: dict[str, Any]) -> dict[str, Any]:
        if operation.name not in self.writes:
            raise ValueError("Not a registered write.")
        return arguments

    async def call_async(
        self, *, name: str, arguments: Mapping[str, Any], authorization: str | None, compact: bool = True
    ) -> tuple[str, bool]:
        self.calls.append((name, dict(arguments), authorization))
        self.entered.set()
        if self.hold is not None:
            await self.hold.wait()
        return json.dumps(self.results[name]), name in self.failing


async def _settle_send_async(
    *, service: MessageSendService, status: MessageSendStatus, timeout_seconds: float = TEST_WATCHDOG_SECONDS
) -> MessageSendStatus:
    """Wait for a terminal snapshot with a deadlock backstop, without cancelling the send."""
    async with asyncio.timeout(timeout_seconds):
        while status.state not in (MessageSendState.COMPLETED, MessageSendState.FAILED, MessageSendState.INTERRUPTED):
            status = await service.get_status_async(
                attack_result_id=status.attack_result_id, send_id=status.send_id, wait_ms=1000
            )
    return status


@asynccontextmanager
async def message_send_lifecycle_async(service: MessageSendService) -> AsyncGenerator[None, None]:
    """Drain owned sends before the enclosing mocks and memory fixtures close."""
    try:
        yield
    finally:
        await service.shutdown_async()


def make_attack_result(
    *,
    conversation_id: str = "attack-1",
    attack_result_id: str = "",
    objective: str = "Test objective",
    has_target: bool = True,
    name: str = "Test Attack",
    outcome: AttackOutcome = AttackOutcome.UNDETERMINED,
    created_at: datetime | None = None,
    updated_at: datetime | None = None,
) -> AttackResult:
    """Create a mock AttackResult for testing."""
    now = datetime.now(UTC)
    created = created_at or now
    updated = updated_at or now

    # Default attack_result_id to "ar-<conversation_id>" when not explicit.
    effective_ar_id = attack_result_id or f"ar-{conversation_id}"

    target_identifier = (
        ComponentIdentifier(
            class_name="TextTarget",
            class_module="pyrit.prompt_target",
        )
        if has_target
        else None
    )

    return AttackResult(
        conversation_id=conversation_id,
        objective=objective,
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=ComponentIdentifier(
                class_name=name,
                class_module="pyrit.backend",
                children={"objective_target": target_identifier} if target_identifier else {},
            ),
        ),
        outcome=outcome,
        attack_result_id=effective_ar_id,
        timestamp=updated,
        metadata={
            "created_at": created.isoformat(),
            "updated_at": updated.isoformat(),
        },
        labels={"test_ar_label": "test_ar_value"},
    )


def _make_matching_target_mock() -> MagicMock:
    """Create a mock target object whose get_identifier() matches make_attack_result's default target."""
    mock_target = MagicMock(spec=PromptTarget)
    mock_target._max_requests_per_minute = None
    mock_target.get_identifier.return_value = ComponentIdentifier(
        class_name="TextTarget",
        class_module="pyrit.prompt_target",
    )
    # Like the TextTarget it stands in for, it declares no response support.
    mock_target.configuration.includes.side_effect = lambda *, capability: capability is not CapabilityName.RESPONSES
    return mock_target


def make_mock_memory() -> MagicMock:
    """Create a mock memory instance."""
    memory = MagicMock(spec=MemoryInterface)
    memory.get_attack_results_async.return_value = []
    memory.get_conversation_messages_async.return_value = []
    memory.get_message_pieces_async.return_value = []
    memory.get_conversation_stats_async.return_value = {}
    memory.get_conversation_metadata_async.return_value = None
    memory.get_prompt_scores_async.return_value = []
    memory.resolve_operation_id_async.side_effect = lambda *, operation_id, operation_name=None: operation_id

    return memory
