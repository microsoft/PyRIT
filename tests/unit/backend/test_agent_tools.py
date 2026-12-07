# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json

import pytest

from pyrit.backend.models.agent import AgentLookupView
from pyrit.backend.services.agent_tools import AgentLookupRecorder
from unit.backend.mocks import MockRestToolset


async def test_each_operation_is_a_tool_called_as_the_caller_and_finished_calls_are_recorded_in_order() -> None:
    toolset = MockRestToolset(
        results={"list_targets": {"items": []}, "get_target": {"name": "chat"}}, failing={"get_target"}
    )
    recorder = AgentLookupRecorder(toolset=toolset, authorization="Bearer alice-token")

    list_targets, get_target = await recorder.get_tools_async()
    output = await list_targets.execute_async(arguments={})
    await get_target.execute_async(arguments={"name": "chat"})

    assert [(tool.name, tool.parameters) for tool in (list_targets, get_target)] == [
        (operation.name, operation.input_schema) for operation in toolset.operations
    ]
    # The shape of an MCP tool result, which saved conversations already hold.
    assert output == {"content": [{"type": "text", "text": json.dumps({"items": []})}], "is_error": False}
    assert [authorization for _, _, authorization in toolset.calls] == ["Bearer alice-token"] * 2
    assert recorder.lookups == [
        AgentLookupView(name="list_targets", arguments={}, failed=False),
        AgentLookupView(name="get_target", arguments={"name": "chat"}, failed=True),
    ]


async def test_a_call_that_raises_is_not_recorded() -> None:
    class _RaisingToolset(MockRestToolset):
        async def call_async(self, **kwargs: object) -> tuple[str, bool]:
            raise RuntimeError("The backend is stopping.")

    recorder = AgentLookupRecorder(toolset=_RaisingToolset(results={"list_targets": {}}), authorization=None)
    (lookup_tool,) = await recorder.get_tools_async()

    with pytest.raises(RuntimeError, match="stopping"):
        await lookup_tool.execute_async(arguments={})
    assert recorder.lookups == []


@pytest.mark.parametrize(
    ("tool_name", "operator", "labels", "sent_labels"),
    [
        ("start_scenario_run", "alice", None, {"operator": "alice"}),
        ("start_scenario_run", "alice", {"operator": "mallory", "team": "red"}, {"operator": "alice", "team": "red"}),
        ("start_scenario_run", None, {"team": "red"}, {"team": "red"}),
        ("get_target", "alice", {"team": "red"}, {"team": "red"}),
    ],
    ids=["unlabeled scan", "scan labeled with another operator", "conversation without an operator", "other tool"],
)
async def test_only_a_scan_start_is_labeled_with_the_conversation_operator(
    tool_name: str, operator: str | None, labels: dict[str, str] | None, sent_labels: dict[str, str]
) -> None:
    body: dict[str, object] = {"scenario_name": "airt.jailbreak"}
    if labels is not None:
        body["labels"] = labels
    toolset = MockRestToolset(results={tool_name: {"scenario_result_id": "s1"}})
    recorder = AgentLookupRecorder(toolset=toolset, authorization=None, operator=operator)
    (tool,) = await recorder.get_tools_async()

    await tool.execute_async(arguments={"body": body})

    sent = {"body": {"scenario_name": "airt.jailbreak", "labels": sent_labels}}
    assert [arguments for _, arguments, _ in toolset.calls] == [sent]
    assert recorder.lookups[0].arguments == sent


@pytest.mark.parametrize(
    ("response_fields", "sent_fields"),
    [
        (["status"], ["status", "scenario_result_id"]),
        (["status", "scenario_result_id"], ["status", "scenario_result_id"]),
        (None, None),
    ],
    ids=["fields without the ID", "fields with the ID", "no fields"],
)
async def test_a_scan_start_always_asks_for_its_id(
    response_fields: list[str] | None, sent_fields: list[str] | None
) -> None:
    arguments: dict[str, object] = {"body": {"scenario_name": "airt.jailbreak"}}
    if response_fields is not None:
        arguments["response_fields"] = response_fields
    toolset = MockRestToolset(results={"start_scenario_run": {"scenario_result_id": "s1"}})
    recorder = AgentLookupRecorder(toolset=toolset, authorization=None)
    (tool,) = await recorder.get_tools_async()

    await tool.execute_async(arguments=arguments)

    ((_, sent, _),) = toolset.calls
    assert sent.get("response_fields") == sent_fields
    assert recorder.scan_starts == ["s1"]
