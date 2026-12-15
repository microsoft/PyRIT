# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The agent's tools: this backend's REST operations, called in-process as the turn's caller."""

from typing import Any

from pyrit.backend.rest_tools import RestOperation, RestToolset
from pyrit.prompt_target import Tool


class AgentToolProvider:
    """Offer the REST toolset's read-only operations with the turn caller's credentials."""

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
        return [
            _RestTool(operation=operation, provider=self)
            for operation in self._toolset.operations
            if operation.name != "start_scenario_run"
        ]

    async def _call_tool_async(self, *, name: str, arguments: dict[str, Any]) -> dict[str, object]:
        text, failed = await self._toolset.call_async(name=name, arguments=arguments, authorization=self._authorization)
        # The shape of an MCP tool result, as saved conversations hold it.
        return {"content": [{"type": "text", "text": text}], "is_error": failed}


class _RestTool(Tool):
    def __init__(self, *, operation: RestOperation, provider: AgentToolProvider) -> None:
        super().__init__(name=operation.name, description=operation.description, parameters=operation.input_schema)
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        return await self._provider._call_tool_async(name=self.name, arguments=arguments)
