# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The lease a running agent turn or approved call holds on its conversation, across workers."""

import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from uuid import UUID

from pyrit.memory import CentralMemory

logger = logging.getLogger(__name__)


@asynccontextmanager
async def hold_agent_lease_async(
    *, conversation_id: UUID, holder_id: UUID, on_lost: Callable[[], None] | None = None
) -> AsyncGenerator[None, None]:
    """
    Renew a conversation's lease for the turn or approved call holding it while the block runs.

    Renewing well before the lease expires keeps a long turn or call from being read as abandoned, while a worker
    that stops renewing, as after a crash, frees the conversation within one lease.

    Args:
        conversation_id (UUID): The agent conversation.
        holder_id (UUID): The turn or approved call holding its lease.
        on_lost (Callable[[], None] | None): Called once if the lease expires or another holder takes it, as after a
            database outage longer than the lease, so the holder can stop before it runs alongside the next one.

    Yields:
        None: While the lease is renewed.
    """
    renewal = asyncio.create_task(
        _renew_agent_lease_async(conversation_id=conversation_id, holder_id=holder_id, on_lost=on_lost)
    )
    try:
        yield
    finally:
        renewal.cancel()
        # Waiting doesn't raise the renewal's cancellation, so a cancellation of the caller still propagates.
        await asyncio.wait([renewal])


async def _renew_agent_lease_async(
    *, conversation_id: UUID, holder_id: UUID, on_lost: Callable[[], None] | None
) -> None:
    memory = CentralMemory.get_memory_instance()
    interval = memory.COPYRIT_AGENT_LEASE.total_seconds() / 3
    while True:
        await asyncio.sleep(interval)
        try:
            renewed = await memory.renew_copyrit_agent_lease_async(conversation_id=conversation_id, holder_id=holder_id)
        except Exception:
            logger.exception("Renewing the lease of %s in agent conversation %s failed", holder_id, conversation_id)
            continue
        if not renewed:
            logger.warning("Agent conversation %s no longer holds the lease of %s", conversation_id, holder_id)
            if on_lost is not None:
                on_lost()
            return
