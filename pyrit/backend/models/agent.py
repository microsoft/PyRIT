# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
REST response types for the agent endpoints.
"""

from pydantic import BaseModel, Field

__all__ = [
    "AgentStatusResponse",
    "ExcludedAgentTarget",
]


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
