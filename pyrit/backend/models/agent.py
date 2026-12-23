# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
REST request and response types for the agent endpoints.
"""

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from pyrit.backend.models.attacks import MessageView
from pyrit.backend.models.common import IdentifierStr, PaginationInfo
from pyrit.models import (
    CoPyRITAgentLookup,
    CoPyRITAgentMessageDetails,
    CoPyRITAgentTurnOutcome,
    CoPyRITFindingValues,
    CoPyRITPageReference,
)
from pyrit.models.agent_approval import CoPyRITPendingCall, CoPyRITPendingCallStatus
from pyrit.models.agent_conversation import utf16_bound

MAX_AGENT_MESSAGE_LENGTH = 8_000


class ExcludedAgentTarget(BaseModel):
    """A registered target that can't act as the agent, and why."""

    name: str = Field(..., description="Target registry name")
    reason: str = Field(..., description="Why the target can't act as the agent")


class AgentStatusResponse(BaseModel):
    """Which registered targets can act as the agent."""

    eligible_target_names: list[str] = Field(..., description="Registry names of targets that can act as the agent")
    excluded_targets: list[ExcludedAgentTarget] = Field(
        ..., description="Registered targets that can't act as the agent"
    )


class AgentTurnRequest(BaseModel):
    """The operator's message and the agent target for one turn."""

    message: str = Field(..., max_length=MAX_AGENT_MESSAGE_LENGTH, description="The operator's message")
    agent_target_registry_name: IdentifierStr = Field(..., description="Registry name of this turn's agent target")
    operator: Annotated[str, utf16_bound(128)] | None = Field(
        None, description="The labels bar's operator label, shown on a new conversation; ignored with sign-in"
    )
    page_reference: CoPyRITPageReference | None = Field(
        None, description="The attack, scan, or other page the operator is viewing, to tell the agent"
    )
    revises_proposal_id: UUID | None = Field(None, description="The pending proposal selected for revision")


class AgentCallApproval(BaseModel):
    """Only the owner-reviewed values can change. The saved proposal fixes all record IDs and versions."""

    model_config = ConfigDict(extra="forbid")

    values: CoPyRITFindingValues | None = Field(None, description="Reviewed fields, omitted for evidence links")


class AgentCallView(BaseModel):
    """The approval card, without internal ownership and tool loop identifiers."""

    id: UUID
    sequence: int
    operation: str
    arguments: dict[str, Any]
    review: dict[str, Any]
    status: CoPyRITPendingCallStatus
    result: dict[str, Any] | None
    detail: str | None
    revises_proposal_id: UUID | None
    superseded_by: UUID | None

    @classmethod
    def from_call(cls, call: CoPyRITPendingCall, *, owner: bool) -> "AgentCallView":
        """
        Restrict refusal details to the caller who made the request.

        Returns:
            AgentCallView: The public approval state.
        """
        view = cls.model_validate(call, from_attributes=True)
        if not owner:
            view.detail = None
        return view


class AgentTurnStarted(BaseModel):
    """A turn that was accepted and is running."""

    conversation_id: UUID = Field(..., description="The agent conversation")
    turn_id: UUID = Field(..., description="The turn, for Stop")


class AgentConversationSummary(BaseModel):
    """An agent conversation's header."""

    id: UUID = Field(..., description="The agent conversation")
    title: str = Field(..., description="The first message, shortened")
    operator: str | None = Field(None, description="The operator who started the conversation")
    created_at: datetime = Field(..., description="When the conversation started")
    updated_at: datetime = Field(..., description="When a message was last added")


class AgentConversationListItem(AgentConversationSummary):
    """A listed agent conversation."""

    last_state: Literal["responding"] | CoPyRITAgentTurnOutcome | None = Field(
        None, description="Whether a turn is running or how the last turn ended without a reply; null after a reply"
    )


class AgentConversationListResponse(BaseModel):
    """A page of agent conversations, most recently updated first."""

    items: list[AgentConversationListItem] = Field(..., description="The conversations on this page")
    pagination: PaginationInfo = Field(..., description="Pagination metadata")


class ActiveAgentTurnView(BaseModel):
    """The conversation's running turn."""

    id: UUID = Field(..., description="The turn, for Stop")
    target_registry_name: str = Field(..., description="Registry name of the turn's agent target")
    lookups: list[CoPyRITAgentLookup] = Field(
        ..., description="The tool calls of the rounds the turn has finished so far, oldest first"
    )


class ActiveAgentDecisionView(BaseModel):
    """An owner action still running on the backend, not a historical receipt."""

    proposal_id: UUID
    action: Literal["execute", "start", "save"] = "execute"


class AgentConversationResponse(BaseModel):
    """A conversation's messages after a sequence number, and its running turn."""

    conversation: AgentConversationSummary = Field(..., description="The conversation's header")
    messages: list[MessageView] = Field(..., description="Messages after the requested sequence, oldest first")
    message_details: list[CoPyRITAgentMessageDetails] = Field(
        ..., description="One entry per returned message, in order"
    )
    pending_calls: list[AgentCallView] = Field(..., description="All approval cards, including completed decisions")
    active_turn: ActiveAgentTurnView | None = Field(None, description="The running turn, if any")
    active_decision: ActiveAgentDecisionView | None = None
    interrupted: bool = Field(
        ..., description="Whether the last turn ended without a reply or a saved turn end, as after a crash"
    )
    can_continue: bool = Field(..., description="Whether the caller owns the conversation, so can send and stop")
