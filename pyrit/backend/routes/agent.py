# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Agent API routes.
"""

import asyncio
from importlib.util import find_spec

from fastapi import APIRouter

from pyrit.backend.models.agent import AgentStatusResponse
from pyrit.backend.services.agent_targets import AgentTargetService

router = APIRouter(prefix="/agent", tags=["agent"])

_SDK_MISSING_REASON = "This Co-PyRIT server doesn't have the GitHub Copilot SDK installed."
_NOT_READY_REASON = "This Co-PyRIT server can't run agent conversations yet."


@router.get("/status", response_model=AgentStatusResponse)
async def get_agent_status_async() -> AgentStatusResponse:
    """
    Report whether agent conversations can run, and which registered targets can act as the agent.

    Returns:
        AgentStatusResponse: Readiness and each registered target's eligibility.
    """
    sdk_spec = await asyncio.to_thread(find_spec, "copilot")
    eligible, excluded = AgentTargetService().check_registered_targets()
    return AgentStatusResponse(
        available=False,
        unavailable_reason=_SDK_MISSING_REASON if sdk_spec is None else _NOT_READY_REASON,
        eligible_target_names=eligible,
        excluded_targets=excluded,
    )
