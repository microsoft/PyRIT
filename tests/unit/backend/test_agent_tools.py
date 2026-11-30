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
