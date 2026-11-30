# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Translate agent conversations into API views."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.backend.mappers.attack_mappers import pyrit_messages_to_dto_async
from pyrit.backend.models.agent import (
    ActiveAgentTurnView,
    AgentConversationResponse,
    AgentConversationSummary,
    AgentLookupView,
)

if TYPE_CHECKING:
    from pyrit.backend.services.agent_service import ActiveAgentTurn
    from pyrit.models import AgentConversation, Message


async def agent_conversation_to_response_async(
    *,
    conversation: AgentConversation,
    messages: list[Message],
    active_turn: ActiveAgentTurn | None,
    interrupted: bool,
) -> AgentConversationResponse:
    """
    Build the API view of one read of an agent conversation.

    Args:
        conversation (AgentConversation): The conversation's header.
        messages (list[Message]): The messages to return, oldest first.
        active_turn (ActiveAgentTurn | None): The running turn, if any.
        interrupted (bool): Whether the last turn ended without a reply or a saved turn end.

    Returns:
        AgentConversationResponse: The view, without the owner's Entra object ID.
    """
    return AgentConversationResponse(
        conversation=AgentConversationSummary.model_validate(conversation, from_attributes=True),
        # Agent replies are never scored, so no score lookup.
        messages=await pyrit_messages_to_dto_async(messages, scores=[]),
        active_turn=None if active_turn is None else _active_turn_view(active_turn),
        interrupted=interrupted,
    )


def _active_turn_view(turn: ActiveAgentTurn) -> ActiveAgentTurnView:
    return ActiveAgentTurnView(
        id=turn.id,
        target_registry_name=turn.target_registry_name,
        lookups=[
            AgentLookupView(name=lookup.name, arguments=lookup.arguments, failed=lookup.failed)
            for lookup in turn.tools.lookups
        ],
    )
