# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Agent API routes.

Turns run in the background: starting one returns 202 with its IDs, and the pane reads the
conversation with a short wait until the turn ends, as manual message sends do.
"""

import logging
import uuid
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import Field

from pyrit.backend.mcp_server import MCPEndpoint
from pyrit.backend.middleware.auth import AuthenticatedUser, caller_principal, current_user_alias
from pyrit.backend.models import ProblemDetail
from pyrit.backend.models.agent import (
    AgentConversationListResponse,
    AgentConversationResponse,
    AgentStatusResponse,
    AgentTurnRequest,
    AgentTurnStarted,
)
from pyrit.backend.models.common import MAX_ITEMS, CursorStr
from pyrit.backend.services.agent_service import (
    AgentToolAccess,
    AgentTurnActiveError,
    AgentTurnEndNotSavedError,
    get_agent_service,
)
from pyrit.backend.services.agent_targets import AgentTargetService

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/agent", tags=["agent"])

_BAD_REQUEST = {"model": ProblemDetail, "description": "Blank message or a target that can't act as the agent"}
_NOT_OWNER = {"model": ProblemDetail, "description": "Another operator's conversation"}
_NOT_FOUND = {"model": ProblemDetail, "description": "Conversation not found"}
_MCP_NOT_RUNNING = "The MCP endpoint that serves the agent's tools isn't running."


def _operator_label(*, request: Request, operator: str | None) -> str | None:
    """
    Return the operator label a new conversation shows.

    Returns:
        str | None: With sign-in, the caller's alias; without, the body's operator label.
    """
    if isinstance(getattr(request.state, "user", None), AuthenticatedUser):
        return current_user_alias(request) or None
    return (operator or "").strip() or None


def _tool_access(request: Request) -> AgentToolAccess:
    """
    Return how the request's turn reaches this server's MCP tools as the caller.

    The address is the one the request arrived on, so it works wherever the server listens.

    Returns:
        AgentToolAccess: The MCP endpoint's URL, and the caller's Authorization header when it sent one.
    """
    host, port = request.scope["server"]
    address = f"[{host}]" if ":" in host else host
    if port is not None:
        address = f"{address}:{port}"
    authorization = request.headers.get("authorization")
    return AgentToolAccess(
        url=f"http://{address}{MCPEndpoint.PATH}",
        headers={} if authorization is None else {"Authorization": authorization},
    )


@router.get("/status", response_model=AgentStatusResponse)
async def get_agent_status_async(request: Request) -> AgentStatusResponse:
    """
    Report whether agent conversations can run, and which registered targets can act as the agent.

    Returns:
        AgentStatusResponse: Readiness and each registered target's eligibility.
    """
    eligible, excluded = AgentTargetService().check_registered_targets()
    endpoint = getattr(request.app.state, "mcp_endpoint", None)
    tools_served = isinstance(endpoint, MCPEndpoint) and endpoint.is_running
    return AgentStatusResponse(
        available=tools_served,
        unavailable_reason=None if tools_served else _MCP_NOT_RUNNING,
        eligible_target_names=eligible,
        excluded_targets=excluded,
    )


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
    conversation, turn_id = await get_agent_service().start_conversation_async(
        text=body.message,
        target_registry_name=body.agent_target_registry_name,
        operator=_operator_label(request=request, operator=body.operator),
        owner_principal=caller_principal(request),
        tool_access=_tool_access(request),
        page_reference=body.page_reference,
    )
    return AgentTurnStarted(conversation_id=conversation.id, turn_id=turn_id)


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
    try:
        turn_id = await get_agent_service().start_turn_async(
            conversation_id=conversation_id,
            text=body.message,
            target_registry_name=body.agent_target_registry_name,
            owner_principal=caller_principal(request),
            tool_access=_tool_access(request),
            page_reference=body.page_reference,
        )
    except AgentTurnActiveError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return AgentTurnStarted(conversation_id=conversation_id, turn_id=turn_id)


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
        await get_agent_service().stop_turn_async(
            conversation_id=conversation_id, turn_id=turn_id, owner_principal=caller_principal(request)
        )
    except PermissionError as exc:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except AgentTurnEndNotSavedError as exc:
        logger.exception("Agent turn %s stopped, but its record wasn't saved", turn_id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="The reply stopped, but its record couldn't be saved. Check the server logs.",
        ) from exc
