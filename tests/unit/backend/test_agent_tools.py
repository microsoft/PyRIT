# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json

from pyrit.backend.main import app
from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.services.agent_tools import AgentToolProvider
from unit.backend.mocks import MockRestToolset


async def test_the_agent_exposes_only_explicitly_read_only_rest_operations_async() -> None:
    toolset = RestToolset(app=app)
    tools = await AgentToolProvider(toolset=toolset, authorization=None).get_tools_async()
    assert [tool.name for tool in tools] == [operation.name for operation in toolset.operations if operation.read_only]
    names = {tool.name for tool in tools}
    assert {"estimate_scenario_run_size", "get_scenario_readiness", "query_analytics"} <= names
    assert "start_scenario_run" not in names


async def test_only_lookups_are_offered_and_called_as_the_caller() -> None:
    toolset = MockRestToolset(
        results={"list_targets": {"items": []}, "new_write": {}, "get_target": {"name": "chat"}},
        writes={"new_write"},
        failing={"get_target"},
    )
    provider = AgentToolProvider(toolset=toolset, authorization="Bearer alice-token")

    list_targets, get_target = await provider.get_tools_async()
    output = await list_targets.execute_async(arguments={})
    failed = await get_target.execute_async(arguments={"name": "chat"})

    assert [(tool.name, tool.parameters) for tool in (list_targets, get_target)] == [
        ("list_targets", toolset.operations[0].input_schema),
        ("get_target", toolset.operations[2].input_schema),
    ]
    # The shape of an MCP tool result, which saved conversations already hold.
    assert output == {"content": [{"type": "text", "text": json.dumps({"items": []})}], "is_error": False}
    assert failed == {"content": [{"type": "text", "text": json.dumps({"name": "chat"})}], "is_error": True}
    assert toolset.calls == [
        ("list_targets", {}, "Bearer alice-token"),
        ("get_target", {"name": "chat"}, "Bearer alice-token"),
    ]
