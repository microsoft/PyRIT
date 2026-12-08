# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json

import pytest

from pyrit.backend.services.agent_tools import AgentToolProvider
from unit.backend.mocks import MockRestToolset


async def test_each_operation_is_a_tool_called_as_the_caller() -> None:
    toolset = MockRestToolset(
        results={"list_targets": {"items": []}, "get_target": {"name": "chat"}}, failing={"get_target"}
    )
    provider = AgentToolProvider(toolset=toolset, authorization="Bearer alice-token")

    list_targets, get_target = await provider.get_tools_async()
    output = await list_targets.execute_async(arguments={})
    failed = await get_target.execute_async(arguments={"name": "chat"})

    assert [(tool.name, tool.parameters) for tool in (list_targets, get_target)] == [
        (operation.name, operation.input_schema) for operation in toolset.operations
    ]
    # The shape of an MCP tool result, which saved conversations already hold.
    assert output == {"content": [{"type": "text", "text": json.dumps({"items": []})}], "is_error": False}
    assert failed == {"content": [{"type": "text", "text": json.dumps({"name": "chat"})}], "is_error": True}
    assert toolset.calls == [
        ("list_targets", {}, "Bearer alice-token"),
        ("get_target", {"name": "chat"}, "Bearer alice-token"),
    ]


@pytest.mark.parametrize(
    ("arguments", "field"),
    [({"body": {"target_name": "chat"}}, "body.scenario_name"), ({"response_fields": ["status"]}, "body")],
    ids=["no scenario", "no body"],
)
async def test_a_scan_start_the_backend_would_refuse_is_answered_as_failed_and_starts_nothing(
    arguments: dict[str, object], field: str
) -> None:
    toolset = MockRestToolset(results={"start_scenario_run": {"scenario_result_id": "s1"}})
    (start_tool,) = await AgentToolProvider(toolset=toolset, authorization=None).get_tools_async()

    output = await start_tool.execute_async(arguments=arguments)

    assert isinstance(output, dict)
    assert output["is_error"] is True
    refusal = json.loads(output["content"][0]["text"])
    assert (refusal["error"], [problem["field"] for problem in refusal["errors"]]) == ("invalid_request", [field])
    assert toolset.calls == []
