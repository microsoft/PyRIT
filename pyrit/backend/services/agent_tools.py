# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The agent's tools: this backend's REST operations, called in-process as the turn's caller and recorded."""

import json
from typing import Any

from pyrit.backend.models.agent import AgentLookupView
from pyrit.backend.rest_tools import RestOperation, RestToolset
from pyrit.prompt_target import Tool


class AgentLookupRecorder:
    """
    A tool provider that offers a REST toolset's operations as tools, called with the turn caller's credentials,
    and records each call that finishes, in order.

    A scan the agent starts is labeled with the conversation's operator, as scans started from Co-PyRIT are.
    Each start is recorded when it's made, so a turn that ends during the call still knows a scan may have started.
    """

    START_SCAN_TOOL = "start_scenario_run"

    def __init__(self, *, toolset: RestToolset, authorization: str | None, operator: str | None = None) -> None:
        """
        Initialize the recorder with nothing recorded.

        Args:
            toolset (RestToolset): The REST operations offered as tools.
            authorization (str | None): The caller's Authorization header, sent with every call.
            operator (str | None): The operator label put on scans the agent starts; None leaves them as the
                agent sends them.
        """
        self._toolset = toolset
        self._authorization = authorization
        self._operator = operator
        self.lookups: list[AgentLookupView] = []
        # Each start that wasn't refused: its scenario result ID, or None while it's unknown.
        self.scan_starts: list[str | None] = []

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
        return [_RestTool(operation=operation, recorder=self) for operation in self._toolset.operations]

    async def _call_tool_async(self, *, name: str, arguments: dict[str, Any]) -> dict[str, object]:
        if name == self.START_SCAN_TOOL:
            text, failed = await self._start_scan_async(arguments=arguments)
        else:
            text, failed = await self._call_async(name=name, arguments=arguments)
        # The shape of an MCP tool result, as saved conversations hold it.
        return {"content": [{"type": "text", "text": text}], "is_error": failed}

    async def _start_scan_async(self, *, arguments: dict[str, Any]) -> tuple[str, bool]:
        if self._operator is not None:
            arguments = _with_operator_label(arguments, operator=self._operator)
        arguments = _with_scan_id_field(arguments)
        start = len(self.scan_starts)
        self.scan_starts.append(None)
        text, failed = await self._call_async(name=self.START_SCAN_TOOL, arguments=arguments)
        if failed:
            del self.scan_starts[start]
        else:
            self.scan_starts[start] = _scan_id(text)
        return text, failed

    async def _call_async(self, *, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        text, failed = await self._toolset.call_async(name=name, arguments=arguments, authorization=self._authorization)
        self.lookups.append(AgentLookupView(name=name, arguments=arguments, failed=failed))
        return text, failed


class _RestTool(Tool):
    def __init__(self, *, operation: RestOperation, recorder: AgentLookupRecorder) -> None:
        super().__init__(name=operation.name, description=operation.description, parameters=operation.input_schema)
        self._recorder = recorder

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        return await self._recorder._call_tool_async(name=self.name, arguments=arguments)


_SCAN_ID_FIELD = "scenario_result_id"


def _scan_id(text: str) -> str | None:
    try:
        summary = json.loads(text)
    except ValueError:
        return None
    scan_id = summary.get(_SCAN_ID_FIELD) if isinstance(summary, dict) else None
    return scan_id if isinstance(scan_id, str) else None


def _with_operator_label(arguments: dict[str, Any], *, operator: str) -> dict[str, Any]:
    body = arguments.get("body")
    if not isinstance(body, dict):
        return arguments
    labels = body.get("labels")
    return {
        **arguments,
        "body": {**body, "labels": {**(labels if isinstance(labels, dict) else {}), "operator": operator}},
    }


def _with_scan_id_field(arguments: dict[str, Any]) -> dict[str, Any]:
    # A started scan's ID must come back even when the agent asks for only some fields, so its turn can report it.
    fields = arguments.get(RestToolset.RESPONSE_FIELDS)
    if not isinstance(fields, list) or not fields or _SCAN_ID_FIELD in fields:
        return arguments
    return {**arguments, RestToolset.RESPONSE_FIELDS: [*fields, _SCAN_ID_FIELD]}
