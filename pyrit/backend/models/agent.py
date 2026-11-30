# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
REST request and response types for the agent endpoints.
"""

from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from pyrit.backend.models.attacks import MessageView
from pyrit.backend.models.common import IdentifierStr, PaginationInfo

__all__ = [
    "ActiveAgentTurnView",
    "AgentConversationListItem",
    "AgentConversationListResponse",
    "AgentConversationResponse",
    "AgentConversationSummary",
    "AgentLastState",
    "AgentLookupView",
    "AgentStatusResponse",
    "AgentTurnRequest",
    "AgentTurnStarted",
    "AttackPageReference",
    "ExcludedAgentTarget",
    "NamedPageReference",
    "PageReference",
    "ScanPageReference",
]

MAX_AGENT_MESSAGE_LENGTH = 8_000


class ExcludedAgentTarget(BaseModel):
    """A registered target that can't act as the agent, and why."""

    name: str = Field(..., description="Target registry name")
    reason: str = Field(..., description="Why the target can't act as the agent")


class AgentStatusResponse(BaseModel):
    """Whether agent conversations can run, and which registered targets can act as the agent."""

    available: bool = Field(..., description="Whether this server can run agent conversations")
    unavailable_reason: str | None = Field(None, description="Why agent conversations can't run")
    eligible_target_names: list[str] = Field(..., description="Registry names of targets that can act as the agent")
    excluded_targets: list[ExcludedAgentTarget] = Field(
        ..., description="Registered targets that can't act as the agent"
    )


class AttackPageReference(BaseModel):
    """An attack the operator is viewing."""

    kind: Literal["attack"]
    id: UUID = Field(..., description="The attack result's ID")


class ScanPageReference(BaseModel):
    """A scan the operator is viewing."""

    kind: Literal["scan"]
    id: UUID = Field(..., description="The scan's scenario result ID")


class NamedPageReference(BaseModel):
    """Another page the operator is viewing."""

    kind: Literal["page"]
    name: str = Field(
        ..., max_length=40, pattern=r"^[A-Za-z]+( [A-Za-z]+)*$", description="The page's name, such as 'Operations'"
    )


PageReference = Annotated[AttackPageReference | ScanPageReference | NamedPageReference, Field(discriminator="kind")]


class AgentTurnRequest(BaseModel):
    """The operator's message and the agent target for one turn."""

    message: str = Field(..., max_length=MAX_AGENT_MESSAGE_LENGTH, description="The operator's message")
    agent_target_registry_name: IdentifierStr = Field(..., description="Registry name of this turn's agent target")
    operator: str | None = Field(
        None,
        max_length=128,
        description="The labels bar's operator label, shown on a new conversation; ignored with sign-in",
    )
    page_reference: PageReference | None = Field(
        None, description="The attack, scan, or other page the operator is viewing, to tell the agent"
    )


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


class AgentLastState(StrEnum):
    """How a conversation's last turn ended without a reply, or that a turn is running."""

    RESPONDING = "responding"
    STOPPED = "stopped"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class AgentConversationListItem(AgentConversationSummary):
    """A listed agent conversation."""

    last_state: AgentLastState | None = Field(
        None, description="Whether a turn is running or how the last turn ended without a reply; null after a reply"
    )


class AgentConversationListResponse(BaseModel):
    """A page of agent conversations, most recently updated first."""

    items: list[AgentConversationListItem] = Field(..., description="The conversations on this page")
    pagination: PaginationInfo = Field(..., description="Pagination metadata")


class AgentLookupView(BaseModel):
    """A lookup the running turn has finished."""

    name: str = Field(..., description="The tool called")
    arguments: dict[str, Any] = Field(..., description="The arguments it was called with")
    failed: bool = Field(..., description="Whether the tool reported an error")


class ActiveAgentTurnView(BaseModel):
    """The conversation's running turn."""

    id: UUID = Field(..., description="The turn, for Stop")
    target_registry_name: str = Field(..., description="Registry name of the turn's agent target")
    lookups: list[AgentLookupView] = Field(..., description="The lookups the turn has finished so far, oldest first")


class AgentConversationResponse(BaseModel):
    """A conversation's messages after a sequence number, and its running turn."""

    conversation: AgentConversationSummary = Field(..., description="The conversation's header")
    messages: list[MessageView] = Field(..., description="Messages after the requested sequence, oldest first")
    active_turn: ActiveAgentTurnView | None = Field(None, description="The running turn, if any")
    interrupted: bool = Field(
        ..., description="Whether the last turn ended without a reply or a saved turn end, as after a crash"
    )
    can_continue: bool = Field(..., description="Whether the caller owns the conversation, so can send and stop")
