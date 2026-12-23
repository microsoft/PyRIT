# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json

import pytest
from fastapi import FastAPI

from pyrit.backend.main import app
from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.services.agent_findings import FINDING_OPERATIONS
from pyrit.backend.services.agent_tools import AgentRestToolset, AgentToolProvider
from pyrit.prompt_target import ToolInputError
from unit.backend.mocks import MockRestToolset


async def test_the_agent_offers_only_lookups_and_finding_proposals_async() -> None:
    toolset = AgentRestToolset(app=app)
    tools = await AgentToolProvider(toolset=toolset, authorization=None).get_tools_async()
    lookups = {name for name, read_only in RestToolset.OPERATIONS.items() if read_only}
    lookups.update({"get_operation_finding_fields", "list_operation_findings", "list_finding_evidence"})
    assert {tool.name for tool in tools} == lookups | set(FINDING_OPERATIONS)
    assert {operation.name for operation in toolset.operations if not operation.read_only} == set(FINDING_OPERATIONS)


async def test_only_lookups_are_dispatched_and_registered_writes_are_intercepted() -> None:
    toolset = MockRestToolset(
        results={"list_targets": {"items": []}, "new_write": {}, "get_target": {"name": "chat"}},
        writes={"new_write"},
        failing={"get_target"},
    )
    provider = AgentToolProvider(toolset=toolset, authorization="Bearer alice-token")

    list_targets, write, get_target = await provider.get_tools_async()
    proposal = await write.execute_async(arguments={})
    assert isinstance(proposal, dict)
    assert json.loads(proposal["content"][0]["text"])["status"] == "awaiting_approval"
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


async def test_control_endpoints_are_not_agent_tools_even_if_registered() -> None:
    toolset = MockRestToolset(
        results={"execute_agent_call": {}, "dismiss_agent_call": {}, "start_scenario_run": {}, "list_notes": {}},
        writes={"execute_agent_call"},
    )
    tools = await AgentToolProvider(toolset=toolset, authorization=None).get_tools_async()
    assert [tool.name for tool in tools] == ["list_notes"]


async def test_registered_write_checks_its_schema_and_never_dispatches() -> None:
    application = FastAPI()

    @application.post("/api/notes/{note_id}")
    async def save_note_async(note_id: int, body: dict[str, str]) -> None:
        pytest.fail("Proposing a note must not execute the write")

    class NoteTools(AgentRestToolset):
        OPERATIONS = {"save_note": False}

    (draft,) = await AgentToolProvider(toolset=NoteTools(app=application), authorization=None).get_tools_async()
    with pytest.raises(ToolInputError, match="required"):
        await draft.execute_async(arguments={"note_id": 1})
    with pytest.raises(ToolInputError, match="note_id"):
        await draft.execute_async(arguments={"note_id": "bad", "body": {"title": "Review"}})
    proposed = await draft.execute_async(arguments={"note_id": 1, "body": {"title": "Review"}})
    assert isinstance(proposed, dict)
    assert json.loads(proposed["content"][0]["text"]) == {
        "status": "awaiting_approval",
        "call_id": proposed["pending_call_id"],
    }
