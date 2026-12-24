# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Owner decisions on stored REST calls. Tool providers never receive an execution capability."""

import json
import logging
from typing import Any, Literal
from uuid import UUID

import httpx

from pyrit.backend.models.common import SCENARIO_START_OUTCOME_UNKNOWN_PROBLEM_TYPE, STALE_FINDING_PROBLEM_TYPE
from pyrit.backend.services.agent_findings import FINDING_OPERATIONS, finding_receipt, reviewed_finding_arguments
from pyrit.backend.services.agent_lease import hold_agent_lease_async
from pyrit.backend.services.agent_tools import AgentRestToolset
from pyrit.memory import CentralMemory
from pyrit.models import CoPyRITFindingProposal, CoPyRITFindingValues, FindingValuesError
from pyrit.models.agent_approval import CoPyRITAgentCall

logger = logging.getLogger(__name__)


class AgentProposalConflictError(RuntimeError):
    """The selected proposal cannot accept this decision."""


class AgentDecisionNotRecordedError(RuntimeError):
    """The owner's approved call ran or may have run, but its outcome could not be recorded."""


class AgentApprovalService:
    """Claim an owner-approved call before dispatching its stored arguments."""

    @staticmethod
    def _arguments(*, call: CoPyRITAgentCall, values: CoPyRITFindingValues | None) -> dict[str, Any]:
        if call.operation in FINDING_OPERATIONS:
            finding = CoPyRITFindingProposal.model_validate(call.review.get("finding"))
            if finding.id != str(call.id) or finding.kind != FINDING_OPERATIONS[call.operation]:
                raise AgentProposalConflictError("The stored call does not match the reviewed finding.")
            return reviewed_finding_arguments(proposal=finding, arguments=call.arguments, values=values)
        if values is not None:
            raise FindingValuesError("Only a finding can accept edited values.")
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
    ) -> CoPyRITAgentCall:
        """
        Apply a decision between turns. The database checks ownership again when claiming the call.

        Returns:
            CoPyRITAgentCall: The call with its recorded status: ``dismissed``, ``succeeded``, ``failed`` when the
                route refused it, or ``unknown`` when its outcome could not be confirmed.

        Raises:
            LookupError: If the call is not in this conversation.
            AgentProposalConflictError: If a concurrent decision or turn won, or the operation is unavailable.
            AgentDecisionNotRecordedError: If the outcome could not be recorded.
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
        call: CoPyRITAgentCall,
        arguments: dict[str, Any],
        toolset: AgentRestToolset,
        authorization: str | None,
    ) -> CoPyRITAgentCall:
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
                    outcome, detail = "failed", reason
                    if _problem_type(text) == STALE_FINDING_PROBLEM_TYPE:
                        # Kept so the owner learns the finding changed, and that only a revision can save it.
                        result = {"problem_type": STALE_FINDING_PROBLEM_TYPE}
                else:
                    detail = f"{detail} {reason}"
            else:
                # The response can contain caller-private data. Record only the scan a start returned, or the saved
                # finding.
                if call.operation == AgentRestToolset.SCAN:
                    result = {"scenario_result_id": _started_scan(text)}
                elif call.operation in FINDING_OPERATIONS:
                    result = finding_receipt(operation=call.operation, arguments=arguments, response=_response(text))
                outcome, detail = "succeeded", None
        except (httpx.HTTPError, OSError, ValueError):
            logger.warning("Approved call %s has no confirmed outcome", call.id, exc_info=True)
        finally:
            # A lost reply or cancellation is not a refusal. Never unlock the call on that evidence.
            recorded = await memory.finish_copyrit_agent_call_async(
                conversation_id=call.conversation_id, call_id=call.id, status=outcome, result=result, detail=detail
            )
            if not recorded:
                raise AgentDecisionNotRecordedError("The decision could not be recorded. Do not repeat it.")
        return call.model_copy(update={"status": outcome, "result": result, "detail": detail})


def _problem_type(text: str) -> str | None:
    error = json.loads(text).get("error")
    problem_type = error.get("type") if isinstance(error, dict) else None
    return problem_type if isinstance(problem_type, str) else None


def _start_outcome_unknown(text: str) -> bool:
    return _problem_type(text) == SCENARIO_START_OUTCOME_UNKNOWN_PROBLEM_TYPE


def _response(text: str) -> dict[str, Any]:
    response = json.loads(text)
    if not isinstance(response, dict):
        raise ValueError("The response is not a JSON object.")
    return response


def _started_scan(text: str) -> str:
    scan_id = json.loads(text).get("scenario_result_id")
    if not isinstance(scan_id, str) or not scan_id:
        raise ValueError("The start response named no scan.")
    return scan_id
