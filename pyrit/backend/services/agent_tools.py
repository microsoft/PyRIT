# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Wraps an agent turn's tools: records the calls that finish, and labels the scans it starts with the operator."""

from contextlib import AbstractAsyncContextManager, nullcontext
from dataclasses import dataclass

from pyrit.prompt_target import Tool, ToolProvider
from pyrit.prompt_target.common.tool_provider import _ScopedToolProvider

_START_SCAN_TOOL = "start_scenario_run"


@dataclass(frozen=True)
class AgentLookup:
    """A tool call that finished."""

    name: str
    arguments: dict[str, object]
    # Whether the tool reported an error in its MCP result's ``is_error``.
    failed: bool


class AgentLookupRecorder:
    """
    A tool provider that offers another provider's tools and records each call that finishes, in order.

    A scan the agent starts is labeled with the conversation's operator, as scans started from Co-PyRIT are.
    """

    def __init__(self, *, provider: ToolProvider, operator: str | None = None) -> None:
        """
        Initialize the recorder with nothing recorded.

        Args:
            provider (ToolProvider): The provider whose tools are offered.
            operator (str | None): The operator label put on scans the agent starts; None leaves them as the
                agent sends them.
        """
        self.provider = provider
        self.operator = operator
        self.lookups: list[AgentLookup] = []

    @property
    def identifier(self) -> dict[str, object]:
        """The wrapped provider's identifier."""
        return self.provider.identifier

    async def get_tools_async(self) -> list[Tool]:
        """
        Return the wrapped provider's tools, each recording its finished calls.

        Returns:
            list[Tool]: The recording tools, in the wrapped provider's order.
        """
        return [
            _RecordedTool(tool=tool, lookups=self.lookups, operator=self.operator)
            for tool in await self.provider.get_tools_async()
        ]

    def execution_scope_async(self) -> AbstractAsyncContextManager[None]:
        """
        Open the wrapped provider's send scope, if it has one.

        Returns:
            AbstractAsyncContextManager[None]: The wrapped provider's scope, or one that does nothing.
        """
        if isinstance(self.provider, _ScopedToolProvider):
            return self.provider.execution_scope_async()
        return nullcontext()


class _RecordedTool(Tool):
    def __init__(self, *, tool: Tool, lookups: list[AgentLookup], operator: str | None) -> None:
        super().__init__(name=tool.name, description=tool.description, parameters=tool.parameters, strict=tool.strict)
        self._tool = tool
        self._lookups = lookups
        self._operator = operator if tool.name == _START_SCAN_TOOL else None

    def validate_arguments(self, *, arguments: dict[str, object]) -> None:
        self._tool.validate_arguments(arguments=arguments)

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        sent = arguments if self._operator is None else _with_operator_label(arguments, operator=self._operator)
        # A call that raises or is cancelled isn't recorded.
        output = await self._tool.execute_async(arguments=sent)
        failed = isinstance(output, dict) and output.get("is_error") is True
        self._lookups.append(AgentLookup(name=self.name, arguments=arguments, failed=failed))
        return output


def _with_operator_label(arguments: dict[str, object], *, operator: str) -> dict[str, object]:
    body = arguments.get("body")
    if not isinstance(body, dict):
        return arguments
    labels = body.get("labels")
    return {
        **arguments,
        "body": {**body, "labels": {**(labels if isinstance(labels, dict) else {}), "operator": operator}},
    }
