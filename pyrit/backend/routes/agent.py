# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Agent API routes.

Turns run in the background: starting one returns 202 with its IDs, and the pane reads the
conversation with a short wait until the turn ends, as manual message sends do.
"""

import logging
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi.responses import JSONResponse
from pydantic import Field

from pyrit.backend.middleware.auth import caller_principal, current_user_alias
from pyrit.backend.models import ProblemDetail
from pyrit.backend.models.agent import (
    AgentConversationListResponse,
    AgentConversationResponse,
    AgentFindingApproval,
    AgentStatusResponse,
    AgentTurnRequest,
    AgentTurnStarted,
)
from pyrit.backend.models.common import MAX_ITEMS, CursorStr
from pyrit.backend.services.agent_service import (
    AgentProposalConflictError,
    AgentScanStartError,
    AgentScanStartNotRecordedError,
    AgentTurnActiveError,
    AgentTurnEndNotSavedError,
    get_agent_service,
)
from pyrit.backend.services.agent_targets import AgentTargetService
from pyrit.backend.services.agent_tools import AgentRestToolset
from pyrit.backend.services.operation_service import FindingConflictError, StaleFindingError
from pyrit.models import CoPyRITProposalDecision, CoPyRITProposalStart, FindingValuesError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["agent"])

_BAD_REQUEST = {"model": ProblemDetail, "description": "Blank message or a target that can't act as the agent"}
_NOT_OWNER = {"model": ProblemDetail, "description": "Another operator's conversation"}
_NOT_FOUND = {"model": ProblemDetail, "description": "Conversation not found"}


@contextmanager
def _conversation_errors() -> Generator[None, None, None]:
    try:
        yield
    except (AgentTurnActiveError, AgentProposalConflictError) as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc


async def _start_turn_async(
    *, request: Request, body: AgentTurnRequest, conversation_id: uuid.UUID | None
) -> AgentTurnStarted:
    # With sign-in, the caller's alias labels a new conversation, not the body's operator label.
    alias = current_user_alias(request)
    conversation, turn_id = await get_agent_service().start_turn_async(
        conversation_id=conversation_id,
        text=body.message,
        target_registry_name=body.agent_target_registry_name,
        operator=(alias if alias is not None else (body.operator or "").strip()) or None,
        owner_principal=caller_principal(request),
        toolset=AgentRestToolset(app=request.app),
        authorization=request.headers.get("authorization"),
        page_reference=body.page_reference,
        revises_proposal_id=body.revises_proposal_id,
    )
    return AgentTurnStarted(conversation_id=conversation.id, turn_id=turn_id)


@router.get("/status", response_model=AgentStatusResponse)
async def get_agent_status_async() -> AgentStatusResponse:
    """
    Report which registered targets can act as the agent.

    Returns:
        AgentStatusResponse: Each registered target's eligibility.
    """
    return AgentTargetService.check_registered_targets()


@router.post(
    "/conversations",
    response_model=AgentTurnStarted,
    status_code=status.HTTP_202_ACCEPTED,
    responses={400: _BAD_REQUEST},
)
async def start_agent_conversation_async(*, body: AgentTurnRequest, request: Request) -> AgentTurnStarted:
    """
    Save a new conversation with its first message and start the agent's reply.

    Returns:
        AgentTurnStarted: The conversation and turn, before the reply arrives.
    """
    return await _start_turn_async(request=request, body=body, conversation_id=None)


@router.get(
    "/conversations",
    response_model=AgentConversationListResponse,
    responses={400: {"model": ProblemDetail, "description": "Invalid cursor, or one listed with other operators"}},
)
async def list_agent_conversations_async(
    *,
    operator: Annotated[
        list[Annotated[str, Field(max_length=128)]] | None,
        Query(max_length=MAX_ITEMS, description="Only conversations of these operators; repeat for any of several"),
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100, description="Maximum conversations per page")] = 50,
    cursor: Annotated[
        CursorStr | None, Query(description="The previous page's next_cursor, listed with the same operators")
    ] = None,
) -> AgentConversationListResponse:
    """
    List conversations, most recently updated first, with how each one's last turn ended. Anyone can list.

    Returns:
        AgentConversationListResponse: The page and its pagination.
    """
    return await get_agent_service().list_conversations_async(operators=operator, limit=limit, cursor=cursor)


@router.post(
    "/conversations/{conversation_id}/turns",
    response_model=AgentTurnStarted,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        400: _BAD_REQUEST,
        403: _NOT_OWNER,
        404: _NOT_FOUND,
        409: {"model": ProblemDetail, "description": "The conversation already has a running turn"},
    },
)
async def start_agent_turn_async(
    *, conversation_id: uuid.UUID, body: AgentTurnRequest, request: Request
) -> AgentTurnStarted:
    """
    Add the operator's message to a conversation they own and start the agent's reply.

    Returns:
        AgentTurnStarted: The conversation and turn, before the reply arrives.
    """
    with _conversation_errors():
        return await _start_turn_async(request=request, body=body, conversation_id=conversation_id)


@router.get(
    "/conversations/{conversation_id}",
    response_model=AgentConversationResponse,
    responses={404: _NOT_FOUND},
)
async def get_agent_conversation_async(
    *,
    conversation_id: uuid.UUID,
    request: Request,
    after: Annotated[int | None, Query(ge=0, description="Return only messages after this sequence")] = None,
    wait_ms: Annotated[int, Query(ge=0, le=1000, description="How long to wait for a running turn to end")] = 0,
) -> AgentConversationResponse:
    """
    Read a conversation's messages after a sequence number and its running turn. Anyone can read.

    Returns:
        AgentConversationResponse: The messages, the running turn, whether the last turn was cut off, and whether
            the caller can continue the conversation.
    """
    response = await get_agent_service().get_conversation_async(
        conversation_id=conversation_id,
        caller_principal=caller_principal(request),
        after_sequence=after,
        wait_ms=wait_ms,
    )
    if response is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Agent conversation {conversation_id} not found"
        )
    return response


@router.post(
    "/conversations/{conversation_id}/turns/{turn_id}/stop",
    status_code=status.HTTP_204_NO_CONTENT,
    responses={
        403: _NOT_OWNER,
        404: {"model": ProblemDetail, "description": "Conversation not found, or the turn isn't running"},
        500: {"model": ProblemDetail, "description": "The turn stopped, but its turn end couldn't be saved"},
    },
)
async def stop_agent_turn_async(*, conversation_id: uuid.UUID, turn_id: uuid.UUID, request: Request) -> None:
    """Stop a running turn the caller owns, and wait until it has ended."""
    try:
        with _conversation_errors():
            await get_agent_service().stop_turn_async(
                conversation_id=conversation_id, turn_id=turn_id, owner_principal=caller_principal(request)
            )
    except AgentTurnEndNotSavedError as exc:
        logger.exception("Agent turn %s stopped, but its record wasn't saved", turn_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The reply stopped, but its record couldn't be saved. Check the server logs.",
        ) from exc


@router.post(
    "/conversations/{conversation_id}/proposals/{proposal_id}/start",
    response_model=CoPyRITProposalStart,
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        400: {"model": ProblemDetail, "description": "The scan start was refused; other refusals keep their status"},
        403: _NOT_OWNER,
        404: {"model": ProblemDetail, "description": "Conversation or proposal not found"},
        409: {
            "model": ProblemDetail,
            "description": "The proposal started a scan or may have, or a turn or another start is running",
        },
        500: {
            "model": ProblemDetail,
            "description": "A scan may have started: the scan route failed, or the scan wasn't recorded",
        },
    },
)
async def start_agent_proposal_async(
    *, conversation_id: uuid.UUID, proposal_id: uuid.UUID, request: Request
) -> CoPyRITProposalStart:
    """
    Start the scan the agent proposed, as the caller, labeled with the conversation's operator.

    Only the conversation's owner can start it, once, and not while a turn runs. The saved request is
    started; the request body is ignored. A start recorded as starting but never confirmed may have started
    a scan, so the proposal can't be started again.

    Returns:
        CoPyRITProposalStart: The started record, with the scan that runs in the background.
    """
    try:
        with _conversation_errors():
            return await get_agent_service().start_proposal_async(
                conversation_id=conversation_id,
                proposal_id=str(proposal_id),
                owner_principal=caller_principal(request),
                toolset=AgentRestToolset(app=request.app),
                authorization=request.headers.get("authorization"),
            )
    except AgentScanStartError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
    except AgentScanStartNotRecordedError as exc:
        logger.exception("A scan may have started from proposal %s, but it wasn't recorded", proposal_id)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=str(exc)) from exc


@router.post("/conversations/{conversation_id}/proposals/{proposal_id}/dismiss")
async def dismiss_agent_proposal_async(
    *, conversation_id: uuid.UUID, proposal_id: uuid.UUID, request: Request
) -> CoPyRITProposalDecision:
    """
    Dismiss a proposal without changing the operation.

    Returns:
        CoPyRITProposalDecision: The dismissal saved in shared history.
    """
    with _conversation_errors():
        return await get_agent_service().decide_proposal_async(
            conversation_id=conversation_id,
            proposal_id=str(proposal_id),
            owner_principal=caller_principal(request),
            action="dismiss",
        )


@router.post(
    "/conversations/{conversation_id}/proposals/{proposal_id}/save",
    response_model=CoPyRITProposalDecision,
    responses={403: _NOT_OWNER, 409: {"model": ProblemDetail, "description": "Stale finding or unavailable proposal"}},
)
async def save_agent_finding_async(
    *, conversation_id: uuid.UUID, proposal_id: uuid.UUID, request: Request, body: AgentFindingApproval
) -> CoPyRITProposalDecision | JSONResponse:
    """
    Save the owner's reviewed values or confirm the proposed evidence link.

    Returns:
        CoPyRITProposalDecision | JSONResponse: The saved decision or a stale finding conflict.
    """
    try:
        with _conversation_errors():
            return await get_agent_service().decide_proposal_async(
                conversation_id=conversation_id,
                proposal_id=str(proposal_id),
                owner_principal=caller_principal(request),
                action="save",
                values=body.values,
            )
    except FindingValuesError as exc:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)) from exc
    except StaleFindingError:
        problem = ProblemDetail(
            type="/errors/stale-finding",
            title="Finding changed",
            status=status.HTTP_409_CONFLICT,
            detail="The finding changed after this proposal was drafted. Nothing was saved.",
            instance=request.url.path,
        )
        return JSONResponse(
            status_code=problem.status,
            media_type="application/problem+json",
            content=problem.model_dump(exclude_none=True),
        )
    except FindingConflictError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
