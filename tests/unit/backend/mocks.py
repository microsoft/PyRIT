# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared attack and finding helpers for backend service tests."""

import asyncio
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any, cast
from unittest.mock import MagicMock

from pyrit.backend.models.message_sends import MessageSendState, MessageSendStatus
from pyrit.backend.services.message_send_service import MessageSendService
from pyrit.memory import AttackResultKeysetCursor, MemoryInterface
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    CapabilityName,
    ComponentIdentifier,
    Finding,
    ScenarioAttackResultDelta,
)
from pyrit.prompt_target import PromptTarget
from unit.async_utils import TEST_WATCHDOG_SECONDS


async def read_finding_async(*, memory: MemoryInterface, finding: Finding) -> Finding:
    """Read a finding back from memory, failing if it is gone."""
    stored = await memory.get_finding_async(operation_id=finding.operation_id, finding_id=finding.id)
    assert stored is not None
    return stored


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


class _ServedScenarioDeltaMemory:
    """Forward to a memory mock and count stored scenario results from the deltas it served."""

    def __init__(self, *, memory: MagicMock) -> None:
        self._memory = memory
        self._served: dict[str, dict[str, ScenarioAttackResultDelta]] = {}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._memory, name)

    async def get_scenario_attack_result_deltas_async(
        self, *, scenario_result_id: str, cursor: AttackResultKeysetCursor | None, limit: int
    ) -> tuple[list[ScenarioAttackResultDelta], bool]:
        deltas, has_more = await self._memory.get_scenario_attack_result_deltas_async(
            scenario_result_id=scenario_result_id, cursor=cursor, limit=limit
        )
        served = self._served.setdefault(scenario_result_id, {})
        for delta in deltas:
            served[delta.attack_result_id] = delta
        return deltas, has_more

    async def get_scenario_attack_result_count_async(
        self, *, scenario_result_id: str, through: AttackResultKeysetCursor | None = None
    ) -> int:
        served = self._served.get(scenario_result_id, {}).values()
        if through is None:
            return len(served)
        bound = (through.timestamp, through.attack_result_id)
        return sum(1 for delta in served if (delta.timestamp, delta.attack_result_id) <= bound)


def count_served_scenario_deltas(memory: MagicMock) -> MemoryInterface:
    """
    Wrap a memory mock so its scenario result count agrees with the deltas it has served.

    Mocked storage has no separate result count. Counting the served rows keeps the progress
    read model's late-commit check consistent with the mocked deltas. Configure and assert on
    the wrapped mock as usual; every other attribute is forwarded to it when used.

    Args:
        memory (MagicMock): The memory mock that serves scenario result deltas.

    Returns:
        MemoryInterface: A memory that forwards to ``memory`` and counts its served deltas.
    """
    return cast("MemoryInterface", _ServedScenarioDeltaMemory(memory=memory))
