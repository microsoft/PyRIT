# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The agent's tools: this backend's REST operations, called in-process as the turn's caller."""

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from pyrit.backend.rest_tools import RestOperation, RestToolset
from pyrit.backend.services.agent_findings import FINDING_OPERATIONS, finding_tool_parameters, prepare_finding_async
from pyrit.models import CoPyRITAgentMessageDetails, CoPyRITFindingProposal, Message
from pyrit.models.agent_approval import CoPyRITPendingCall
from pyrit.prompt_target import Tool, ToolInputError


class AgentRestToolset(RestToolset):
    """The pane's registration. Writes can only be proposed, not run by the agent."""

    OPERATIONS: ClassVar[dict[str, bool]] = {
        **{name: True for name, read_only in RestToolset.OPERATIONS.items() if read_only},
        **dict.fromkeys(FINDING_OPERATIONS, False),
        "get_operation_finding_fields": True,
        "list_operation_findings": True,
        "list_finding_evidence": True,
    }

    def offered(self, operation: RestOperation) -> bool:
        """
        Exclude the agent's own control routes even if accidentally registered.

        Returns:
            bool: Whether the registered operation is eligible for the agent.
        """
        if operation.read_only and (
            RestToolset.OPERATIONS.get(operation.name) is False or operation.name in FINDING_OPERATIONS
        ):
            return False
        return not operation.path.startswith(("/api/agent/", "/agent/")) and operation.name not in {
            "execute_agent_call",
            "dismiss_agent_call",
        }

    def allows(self, *, name: str, read_only: bool) -> bool:
        """
        Check the current registration at the point of dispatch.

        Returns:
            bool: Whether the toolset offers this operation with the requested classification.
        """
        return any(
            operation.name == name and operation.read_only == read_only and self.offered(operation)
            for operation in self.operations
        )


@dataclass(frozen=True)
class _Draft:
    """Server-validated data awaiting the tool loop's result piece and call ID."""

    operation: str
    arguments: dict[str, Any]
    review: dict[str, Any]
    source: uuid.UUID | None


class AgentToolProvider:
    """Offer read-only lookups as the caller and local proposals that require an owner decision."""

    def __init__(
        self,
        *,
        toolset: AgentRestToolset,
        authorization: str | None,
        drafts: Sequence[CoPyRITPendingCall] = (),
    ) -> None:
        """
        Initialize the provider.

        Args:
            toolset (AgentRestToolset): The REST operations registered for the agent.
            authorization (str | None): The caller's Authorization header, sent with every call.
            drafts (Sequence[CoPyRITPendingCall]): Pending calls in scope for this turn.
        """
        self._toolset = toolset
        self._authorization = authorization
        self._drafts = {str(draft.id): draft for draft in drafts if draft.pending}
        self._held: dict[str, _Draft] = {}

    @property
    def identifier(self) -> dict[str, object]:
        """The provider's identifier, without the caller's credentials."""
        return {"type": type(self).__name__}

    async def get_tools_async(self) -> list[Tool]:
        """
        Return read-only operations and local drafts. No proposal can invoke a REST write.

        Returns:
            list[Tool]: The tools, in the toolset's order.
        """
        tools: list[Tool] = []
        for operation in self._toolset.operations:
            if not self._toolset.offered(operation):
                continue
            if operation.read_only:
                tools.append(_RestTool(operation=operation, provider=self))
            else:
                tools.append(_WriteProposalTool(operation=operation, provider=self))
        return tools

    def calls_for_round(
        self, *, conversation_id: uuid.UUID, messages: Sequence[Message]
    ) -> dict[uuid.UUID, CoPyRITPendingCall]:
        """
        Bind only this provider's drafts to the completed round, never arguments replayed from chat.

        Returns:
            dict[uuid.UUID, CoPyRITPendingCall]: New calls keyed by the result piece saved with each one.
        """
        if not self._held:
            return {}
        calls = {}
        for piece_id, (name, tool_id, reference) in CoPyRITAgentMessageDetails.pending_call_references(
            messages
        ).items():
            draft = self._held.pop(reference, None)
            if draft is None or draft.operation != name:
                raise ValueError("The approval reference does not match a draft from this turn.")
            calls[piece_id] = CoPyRITPendingCall(
                id=uuid.UUID(reference),
                conversation_id=conversation_id,
                tool_call_id=tool_id,
                sequence=0,
                operation=name,
                arguments=draft.arguments,
                review=draft.review,
                revises_proposal_id=draft.source,
            )
        return calls

    async def _lookup_async(self, *, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        if not self._toolset.allows(name=name, read_only=True):
            raise ToolInputError(f"'{name}' is not available as a read-only lookup.")
        return await self._toolset.call_async(name=name, arguments=arguments, authorization=self._authorization)


def _result(*, text: str, failed: bool = False) -> dict[str, object]:
    # The MCP result shape already used in saved conversations.
    return {"content": [{"type": "text", "text": text}], "is_error": failed}


class _WriteProposalTool(Tool):
    def __init__(self, *, operation: RestOperation, provider: AgentToolProvider) -> None:
        self._operation = operation
        sources = [key for key, draft in provider._drafts.items() if draft.operation == operation.name]
        schema = finding_tool_parameters(operation) if operation.name in FINDING_OPERATIONS else operation.input_schema
        properties = dict(schema["properties"])
        properties.pop(RestToolset.RESPONSE_FIELDS, None)
        if sources:
            properties["revises_proposal_id"] = {
                "type": "string",
                "enum": sources,
                "description": "Only for a replacement. Omit for an independent proposal.",
            }
        super().__init__(
            name=operation.name,
            description=f"Propose for owner approval only. Nothing is executed.\n{operation.description}",
            parameters={**schema, "properties": properties, "additionalProperties": False},
        )
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        payload = dict(arguments)
        original = None
        if "revises_proposal_id" in payload:
            reference = payload.pop("revises_proposal_id")
            original = self._provider._drafts.get(reference) if isinstance(reference, str) else None
            if original is None or original.operation != self.name:
                raise ToolInputError("Choose a pending proposal for this operation, respecting the owner's selection.")
        call_id = uuid.uuid4()
        review: dict[str, Any] = {}
        if self.name in FINDING_OPERATIONS:
            try:
                previous = CoPyRITFindingProposal.model_validate(original.review.get("finding")) if original else None
                payload, finding = await prepare_finding_async(
                    operation=self.name, arguments=payload, proposal_id=call_id, original=previous
                )
            except (ValueError, LookupError) as error:
                raise ToolInputError(f"No finding proposed. {error}") from error
            review = {"finding": finding.model_dump(mode="json")}
        else:
            try:
                payload = self._provider._toolset.validate_write_arguments(operation=self._operation, arguments=payload)
            except ValueError as error:
                raise ToolInputError(f"No change proposed. {error}") from error
            if original and any(
                payload.get(key) != original.arguments.get(key) for key in self._operation.path_parameters
            ):
                raise ToolInputError("A replacement cannot change the destination of this proposal.")
        source = original.id if original else None
        if source is not None and self._provider._drafts.pop(str(source), None) is None:
            raise ToolInputError("This proposal already has a replacement in this reply.")
        self._provider._held[str(call_id)] = _Draft(
            operation=self.name, arguments=payload, review=review, source=source
        )
        result = _result(text=json.dumps({"status": "awaiting_approval", "call_id": str(call_id)}))
        result["pending_call_id"] = str(call_id)
        return result


class _RestTool(Tool):
    def __init__(self, *, operation: RestOperation, provider: AgentToolProvider) -> None:
        super().__init__(name=operation.name, description=operation.description, parameters=operation.input_schema)
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        text, failed = await self._provider._lookup_async(name=self.name, arguments=arguments)
        return _result(text=text, failed=failed)
