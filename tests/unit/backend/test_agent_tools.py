# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import pytest

from pyrit.backend.services.agent_tools import AgentLookup, AgentLookupRecorder
from pyrit.prompt_target import FunctionTool
from pyrit.prompt_target.common.tool_provider import _ScopedToolProvider
from unit.mocks import MockToolProvider


async def test_calls_run_in_the_inner_send_scope_and_finished_ones_are_recorded_in_order() -> None:
    inner = MockToolProvider(tools=[])

    async def get_target(name: str) -> dict[str, object]:
        assert inner.in_scope
        return {"name": name}

    inner.tools.append(FunctionTool(function=get_target))
    recorder = AgentLookupRecorder(provider=inner)

    assert isinstance(recorder, _ScopedToolProvider)
    assert recorder.identifier == inner.identifier
    async with recorder.execution_scope_async():
        (lookup_tool,) = await recorder.get_tools_async()
        with pytest.raises(ValueError):
            lookup_tool.validate_arguments(arguments={"target": "chat"})
        output = await lookup_tool.execute_async(arguments={"name": "chat"})
        await lookup_tool.execute_async(arguments={"name": "judge"})

    assert output == {"name": "chat"}
    assert recorder.lookups == [
        AgentLookup(name="get_target", arguments={"name": "chat"}, failed=False),
        AgentLookup(name="get_target", arguments={"name": "judge"}, failed=False),
    ]


async def test_a_call_that_raises_is_not_recorded() -> None:
    async def get_target(name: str) -> dict[str, object]:
        raise LookupError(f"Target '{name}' isn't registered.")

    recorder = AgentLookupRecorder(provider=MockToolProvider(tools=[FunctionTool(function=get_target)]))
    (lookup_tool,) = await recorder.get_tools_async()

    with pytest.raises(LookupError, match="chat"):
        await lookup_tool.execute_async(arguments={"name": "chat"})
    assert recorder.lookups == []


@pytest.mark.parametrize(
    ("labels", "sent_labels"),
    [
        (None, {"operator": "alice"}),
        ({"operator": "mallory", "team": "red"}, {"operator": "alice", "team": "red"}),
    ],
)
async def test_a_scan_the_agent_starts_is_labeled_with_the_operator(
    labels: dict[str, str] | None, sent_labels: dict[str, str]
) -> None:
    sent: list[dict[str, object]] = []

    async def start_scenario_run(body: dict[str, object]) -> dict[str, object]:
        sent.append(body)
        return {"scenario_result_id": "s1"}

    body: dict[str, object] = {"scenario_name": "airt.jailbreak"}
    if labels is not None:
        body["labels"] = labels
    recorder = AgentLookupRecorder(
        provider=MockToolProvider(tools=[FunctionTool(function=start_scenario_run)]), operator="alice"
    )
    (start_tool,) = await recorder.get_tools_async()

    await start_tool.execute_async(arguments={"body": body})

    assert sent == [{"scenario_name": "airt.jailbreak", "labels": sent_labels}]
    assert recorder.lookups[0].arguments == {"body": body}


@pytest.mark.parametrize(("tool_name", "operator"), [("get_target", "alice"), ("start_scenario_run", None)])
async def test_other_tools_and_conversations_without_an_operator_send_arguments_unchanged(
    tool_name: str, operator: str | None
) -> None:
    sent: list[dict[str, object]] = []

    async def call(body: dict[str, object]) -> dict[str, object]:
        sent.append(body)
        return {}

    recorder = AgentLookupRecorder(
        provider=MockToolProvider(tools=[FunctionTool(function=call, name=tool_name)]), operator=operator
    )
    (tool,) = await recorder.get_tools_async()

    await tool.execute_async(arguments={"body": {"scenario_name": "airt.jailbreak"}})

    assert sent == [{"scenario_name": "airt.jailbreak"}]
