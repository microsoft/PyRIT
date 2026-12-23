# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Owner decisions on stored REST calls. Tool providers never receive an execution capability."""

import asyncio
import json
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any, Literal
from uuid import UUID

import httpx

from pyrit.backend.models.common import SCENARIO_START_OUTCOME_UNKNOWN_PROBLEM_TYPE, STALE_FINDING_PROBLEM_TYPE
from pyrit.backend.services.agent_findings import FINDING_OPERATIONS, finding_receipt, reviewed_finding_arguments
from pyrit.backend.services.agent_tools import AgentRestToolset
from pyrit.memory import CentralMemory
from pyrit.models import CoPyRITFindingProposal, CoPyRITFindingValues
from pyrit.models.agent_approval import CoPyRITPendingCall

logger = logging.getLogger(__name__)


@asynccontextmanager
async def hold_agent_lease_async(*, conversation_id: UUID, holder_id: UUID) -> AsyncGenerator[None, None]:
    """
    Renew a conversation's lease for the turn or approved call holding it while the block runs.

    Renewing well before the lease expires keeps a long turn or call from being read as abandoned, while a worker
    that stops renewing, as after a crash, frees the conversation within one lease.

    Args:
        conversation_id (UUID): The agent conversation.
        holder_id (UUID): The turn or approved call holding its lease.

    Yields:
        None: While the lease is renewed.
    """
    renewal = asyncio.create_task(_renew_agent_lease_async(conversation_id=conversation_id, holder_id=holder_id))
    try:
        yield
    finally:
        renewal.cancel()
        # Waiting doesn't raise the renewal's cancellation, so a cancellation of the caller still propagates.
        await asyncio.wait([renewal])


async def _renew_agent_lease_async(*, conversation_id: UUID, holder_id: UUID) -> None:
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
            return


class AgentProposalConflictError(RuntimeError):
    """The selected proposal cannot accept this decision."""


class AgentProposalError(RuntimeError):
    """A registered operation reported an error to the owner."""

    def __init__(self, *, status_code: int, detail: str, stale: bool = False) -> None:
        """Keep the refusal's HTTP status and stale-edit signal for the owner."""
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
        self.stale = stale


class AgentApprovalService:
    """Claim an owner-approved call before dispatching its stored arguments."""

    @staticmethod
    def _arguments(*, call: CoPyRITPendingCall, values: CoPyRITFindingValues | None) -> dict[str, Any]:
        if call.operation in FINDING_OPERATIONS:
            finding = CoPyRITFindingProposal.model_validate(call.review.get("finding"))
            if finding.id != str(call.id) or finding.kind != FINDING_OPERATIONS[call.operation]:
                raise AgentProposalConflictError("The stored call does not match the reviewed finding.")
            return reviewed_finding_arguments(proposal=finding, arguments=call.arguments, values=values)
        if values is not None:
            raise AgentProposalError(status_code=422, detail="Only a finding can accept edited values.")
        return call.arguments

    async def decide_async(
        self,
        *,
        conversation_id: UUID,
        call_id: UUID,
        owner_principal: str | None,
        dismiss: bool,
        toolset: AgentRestToolset,
        authorization: str | None,
        values: CoPyRITFindingValues | None = None,
    ) -> CoPyRITPendingCall:
        """
        Apply a decision between turns. The database checks ownership again when claiming the call.

        Returns:
            CoPyRITPendingCall: The completed or dismissed call.

        Raises:
            LookupError: If the call is not in this conversation.
            AgentProposalConflictError: If a concurrent decision or turn won, or the operation is unavailable.
            AgentProposalError: If the route refused the request or the outcome is uncertain.
        """
        memory = CentralMemory.get_memory_instance()
        call = await memory.get_copyrit_agent_call_async(conversation_id=conversation_id, call_id=call_id)
        if call is None:
            raise LookupError("Approval request not found in this conversation.")
        if not call.pending:
            raise AgentProposalConflictError("This proposal is no longer pending. Check its recorded status.")
        if not dismiss and not toolset.allows(name=call.operation, read_only=False):
            raise AgentProposalConflictError("This operation is no longer available for approval.")
        arguments = None if dismiss else self._arguments(call=call, values=values)
        claimed = await memory.claim_copyrit_agent_call_async(
            conversation_id=conversation_id, call_id=call_id, decided_by=owner_principal, dismiss=dismiss
        )
        if not claimed:
            raise AgentProposalConflictError("A turn or another decision intervened. Refresh the conversation.")
        if arguments is None:
            return call.model_copy(update={"status": "dismissed", "result": None, "detail": None})
        return await self._execute_async(call=call, arguments=arguments, toolset=toolset, authorization=authorization)

    async def _execute_async(
        self,
        *,
        call: CoPyRITPendingCall,
        arguments: dict[str, Any],
        toolset: AgentRestToolset,
        authorization: str | None,
    ) -> CoPyRITPendingCall:
        memory = CentralMemory.get_memory_instance()
        outcome: Literal["succeeded", "failed", "unknown"] = "unknown"
        result: dict[str, Any] | None = None
        detail: str | None = (
            "The outcome could not be confirmed. Check the destination before requesting another change."
        )
        if call.operation == AgentRestToolset.SCAN:
            # A repeated start with the call's ID returns its scan instead of starting another.
            arguments = {**arguments, "client_request_id": str(call.id)}
        try:
            async with hold_agent_lease_async(conversation_id=call.conversation_id, holder_id=call.id):
                text, failed = await toolset.call_async(
                    name=call.operation, arguments=arguments, authorization=authorization, compact=False
                )
            if failed:
                code, reason = toolset.read_failure(text)
                if 400 <= code < 500 and code != 408 and not _start_outcome_unknown(text):
                    outcome = "failed"
                    detail = reason
                    error = json.loads(text).get("error")
                    stale = code == 409 and isinstance(error, dict) and error.get("type") == STALE_FINDING_PROBLEM_TYPE
                    raise AgentProposalError(status_code=code, detail=detail, stale=stale)
                raise AgentProposalError(status_code=500, detail=f"{detail} {reason}")
            # The response can contain caller-private data. Record only the scan a start returned, or the saved finding.
            if call.operation == AgentRestToolset.SCAN:
                result = {"scenario_result_id": _started_scan(text)}
            elif call.operation in FINDING_OPERATIONS:
                response = json.loads(text)
                if not isinstance(response, dict):
                    raise AgentProposalError(status_code=500, detail="The save is unconfirmed. Check the operation.")
                result = finding_receipt(operation=call.operation, arguments=arguments, response=response)
            outcome = "succeeded"
            detail = None
        except (httpx.HTTPError, OSError, ValueError) as error:
            raise AgentProposalError(
                status_code=500, detail="The outcome could not be confirmed. Check the destination."
            ) from error
        finally:
            # A lost reply or cancellation is not a refusal. Never unlock the call on that evidence.
            recorded = await memory.finish_copyrit_agent_call_async(
                conversation_id=call.conversation_id, call_id=call.id, status=outcome, result=result, detail=detail
            )
            if not recorded:
                raise AgentProposalError(
                    status_code=500, detail="The decision could not be recorded. Do not repeat it."
                )
        return call.model_copy(update={"status": outcome, "result": result, "detail": detail})


def _start_outcome_unknown(text: str) -> bool:
    error = json.loads(text).get("error")
    problem_type = error.get("type") if isinstance(error, dict) else None
    return isinstance(problem_type, str) and problem_type == SCENARIO_START_OUTCOME_UNKNOWN_PROBLEM_TYPE


def _started_scan(text: str) -> str:
    scan_id = json.loads(text).get("scenario_result_id")
    if not isinstance(scan_id, str) or not scan_id:
        raise ValueError("The start response named no scan.")
    return scan_id
