# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The agent's tools: this backend's REST operations, called in-process as the turn's caller."""

import json
import uuid
from typing import Any

from pydantic import ValidationError

from pyrit.backend.rest_tools import RestOperation, RestToolset
from pyrit.models import CoPyRITScanProposal
from pyrit.models.catalog import RunScenarioRequest
from pyrit.prompt_target import Tool


class AgentToolProvider:
    """
    A tool provider that offers a REST toolset's operations as tools, called with the turn caller's credentials.

    The agent's ``start_scenario_run`` starts nothing. A valid request is answered as a proposal, which the
    operator starts from the conversation.
    """

    def __init__(self, *, toolset: RestToolset, authorization: str | None) -> None:
        """
        Initialize the provider.

        Args:
            toolset (RestToolset): The REST operations offered as tools.
            authorization (str | None): The caller's Authorization header, sent with every call.
        """
        self._toolset = toolset
        self._authorization = authorization

    @property
    def identifier(self) -> dict[str, object]:
        """The provider's identifier, without the caller's credentials."""
        return {"type": type(self).__name__}

    async def get_tools_async(self) -> list[Tool]:
        """
        Return one tool per offered operation.

        Returns:
            list[Tool]: The tools, in the toolset's order.
        """
        return [_RestTool(operation=operation, provider=self) for operation in self._toolset.operations]

    async def _call_tool_async(self, *, name: str, arguments: dict[str, Any]) -> dict[str, object]:
        if name == CoPyRITScanProposal.TOOL_NAME:
            text, failed = _propose_scan(arguments=arguments)
        else:
            text, failed = await self._toolset.call_async(
                name=name, arguments=arguments, authorization=self._authorization
            )
        # The shape of an MCP tool result, as saved conversations hold it.
        return {"content": [{"type": "text", "text": text}], "is_error": failed}


class _RestTool(Tool):
    def __init__(self, *, operation: RestOperation, provider: AgentToolProvider) -> None:
        super().__init__(name=operation.name, description=operation.description, parameters=operation.input_schema)
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        return await self._provider._call_tool_async(name=self.name, arguments=arguments)


def _propose_scan(*, arguments: dict[str, Any]) -> tuple[str, bool]:
    # Checked as the REST operation checks its body, so a proposal the operator starts can be started.
    try:
        RunScenarioRequest.model_validate(arguments.get("body"))
    except ValidationError as error:
        problems = [
            {"field": ".".join(["body", *(str(part) for part in problem["loc"])]), "message": problem["msg"]}
            for problem in error.errors(include_url=False, include_context=False, include_input=False)
        ]
        return json.dumps({"error": "invalid_request", "errors": problems}), True
    return json.dumps(CoPyRITScanProposal.result_for(proposal_id=str(uuid.uuid4()))), False
