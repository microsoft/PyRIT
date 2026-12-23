# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from typing import Any

import pytest
from fastapi import FastAPI

from pyrit.backend.main import app
from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.services.agent_findings import FINDING_OPERATIONS
from pyrit.backend.services.agent_tools import AgentRestToolset, AgentToolProvider
from pyrit.prompt_target import ToolInputError
from pyrit.prompt_target.common.tool_loop import MAX_ERROR_MESSAGE_CHARS
from unit.backend.mocks import MockRestToolset


async def test_the_agent_offers_only_lookups_and_scan_and_finding_proposals_async() -> None:
    toolset = AgentRestToolset(app=app)
    tools = await AgentToolProvider(toolset=toolset, authorization=None).get_tools_async()
    lookups = {name for name, read_only in RestToolset.OPERATIONS.items() if read_only}
    lookups.update({"get_operation_finding_fields", "list_operation_findings", "list_finding_evidence"})
    writes = {AgentRestToolset.SCAN, *FINDING_OPERATIONS}
    assert {tool.name for tool in tools} == lookups | writes
    assert {operation.name for operation in toolset.operations if not operation.read_only} == writes
    (proposal,) = [tool for tool in tools if tool.name == AgentRestToolset.SCAN]
    assert proposal.description == AgentToolProvider.PROPOSAL_NOTE
    assert "client_request_id" not in proposal.parameters["properties"]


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


async def _propose_async(toolset: MockRestToolset, arguments: dict[str, object]) -> tuple[bool, str]:
    tools = await AgentToolProvider(toolset=toolset, authorization="Bearer alice-token").get_tools_async()
    (start_tool,) = [tool for tool in tools if tool.name == "start_scenario_run"]
    output = await start_tool.execute_async(arguments=arguments)
    assert isinstance(output, dict)
    is_error, text = output["is_error"], output["content"][0]["text"]
    assert isinstance(is_error, bool) and isinstance(text, str)
    return is_error, text


async def _refusal_async(toolset: MockRestToolset, arguments: dict[str, object]) -> dict[str, Any]:
    with pytest.raises(ToolInputError) as refused:
        await _propose_async(toolset, arguments)
    message = str(refused.value)
    assert message.startswith("Nothing was proposed: ")
    assert "call start_scenario_run again" in message
    assert len(message) <= MAX_ERROR_MESSAGE_CHARS
    refusal: dict[str, Any] = json.loads(message[message.index("{") :])
    return refusal


@pytest.mark.parametrize(
    ("arguments", "field"),
    [({"body": {"target_name": "chat"}}, "body.scenario_name"), ({"response_fields": ["status"]}, "body")],
    ids=["no scenario", "no body"],
)
async def test_a_scan_start_the_backend_would_refuse_is_refused_before_it_runs_and_starts_nothing(
    arguments: dict[str, object], field: str
) -> None:
    toolset = MockRestToolset(
        results={"start_scenario_run": {"scenario_result_id": "s1"}}, writes={"start_scenario_run"}
    )

    refusal = await _refusal_async(toolset, arguments)

    assert refusal["error"] == "invalid_request"
    assert [problem["field"] for problem in refusal["errors"]] == [field]
    assert toolset.calls == []


async def test_a_refusal_with_many_errors_keeps_the_first_that_fit_the_tool_loops_message_limit() -> None:
    toolset = MockRestToolset(
        results={"start_scenario_run": {"scenario_result_id": "s1"}}, writes={"start_scenario_run"}
    )
    labels = {f"label_{index}": index for index in range(200)}

    refusal = await _refusal_async(toolset, {"body": {"scenario_name": "a.b", "target_name": "chat", "labels": labels}})

    shown = [problem["field"] for problem in refusal["errors"]]
    assert shown == [f"body.labels.label_{index}" for index in range(len(shown))]
    assert refusal["more_errors"] == 200 - len(shown) > 0


_ESTIMATE = "estimate_scenario_run_size"
_SCAN = {
    "scenario_name": "garak.system_prompt_extraction",
    "target_name": "chat",
    "datasets": {"sources": [{"name": "garak_drh_system_prompts", "max_size": "all"}]},
    "labels": {"team": "red"},
    "max_concurrency": 2,
}


@pytest.mark.parametrize("settings", [{"scenario_params": {"max_concurrency": 1}}, {"not_a_field": "ignored"}])
async def test_scan_refuses_ignored_settings_before_review(settings: dict[str, object]) -> None:
    toolset = MockRestToolset(results={"start_scenario_run": {}, _ESTIMATE: {}}, writes={"start_scenario_run"})
    refusal = await _refusal_async(toolset, {"body": {**_SCAN, **settings}})
    assert refusal["error"] == "invalid_request"
    assert not toolset.calls


async def test_a_proposal_cannot_dispatch_an_estimate_unless_it_is_read_only() -> None:
    toolset = MockRestToolset(
        results={"start_scenario_run": {}, _ESTIMATE: {}}, writes={"start_scenario_run", _ESTIMATE}
    )
    with pytest.raises(ToolInputError, match="read-only lookup"):
        await _propose_async(toolset, {"body": _SCAN})
    assert toolset.calls == []


def _estimate_failure(status: int) -> dict[str, object]:
    return {"status": status, "error": {"detail": f"The estimate failed with {status}."}}


@pytest.mark.parametrize("suffix", ["\u540d\u524d" * 320, '"\\\n' * 325], ids=["unicode", "escapes"])
async def test_a_long_estimate_detail_keeps_the_refusal_json_intact_async(suffix: str) -> None:
    detail = "Unknown dataset: " + suffix
    toolset = MockRestToolset(
        results={"start_scenario_run": {}, _ESTIMATE: {"status": 400, "error": {"detail": detail}}},
        failing={_ESTIMATE},
        writes={"start_scenario_run"},
    )

    refusal = await _refusal_async(toolset, {"body": _SCAN})

    assert refusal["status"] == 400
    assert refusal["detail"].startswith("Unknown dataset: ")
    assert refusal["detail"].endswith("...")


@pytest.mark.parametrize(
    ("estimate", "failing", "answer"),
    [
        (_estimate_failure(400), True, {"status": 400, "detail": "The estimate failed with 400."}),
        (_estimate_failure(404), True, {"status": 404, "detail": "The estimate failed with 404."}),
        (
            {
                "status": 422,
                "error": {
                    "type": "/errors/validation-error",
                    "title": "Validation Error",
                    "status": 422,
                    "detail": "Request validation failed",
                    "instance": "/api/scenarios/catalog/garak.system_prompt_extraction/estimate",
                    "errors": [{"field": "body.datasets", "message": "Unknown dataset", "code": "value_error"}],
                },
            },
            True,
            {
                "status": 422,
                "detail": "Request validation failed",
                "errors": [{"field": "body.datasets", "message": "Unknown dataset", "code": "value_error"}],
            },
        ),
        (
            {"error": "Invalid path parameters: scenario_name."},
            True,
            {"status": 400, "detail": "Invalid path parameters: scenario_name."},
        ),
        (_estimate_failure(401), True, "failed as it came"),
        (_estimate_failure(403), True, "failed as it came"),
        (_estimate_failure(413), True, "failed as it came"),
        (_estimate_failure(503), True, "failed as it came"),
        ({"dataset_size": {"kind": "bounded", "value": 3}}, False, "proposed"),
    ],
    ids=["400", "404", "422", "no status", "401", "403", "413", "503", "estimated"],
)
async def test_a_scan_is_checked_by_its_run_size_estimate_before_it_is_proposed(
    estimate: dict[str, object], failing: bool, answer: str | dict[str, object]
) -> None:
    toolset = MockRestToolset(
        results={"start_scenario_run": {"scenario_result_id": "s1"}, _ESTIMATE: estimate},
        failing={_ESTIMATE} if failing else set(),
        writes={"start_scenario_run"},
    )

    if isinstance(answer, dict):
        assert await _refusal_async(toolset, {"body": _SCAN}) == answer
    else:
        is_error, text = await _propose_async(toolset, {"body": _SCAN})
        if answer == "proposed":
            assert (is_error, json.loads(text)["status"]) == (False, "awaiting_approval")
        else:
            assert (is_error, text) == (True, json.dumps(estimate))
    # Launch-only fields such as labels aren't part of an estimate, which returns only what the card shows.
    estimated = {"target_name": "chat", "datasets": _SCAN["datasets"]}
    shown = ["status", "estimated_attack_count", "minimum_attack_count", "maximum_attack_count", "note"]
    assert toolset.calls == [
        (
            _ESTIMATE,
            {"scenario_name": "garak.system_prompt_extraction", "body": estimated, "response_fields": shown},
            "Bearer alice-token",
        )
    ]


@pytest.mark.parametrize(
    "unestimated",
    [{"initializers": ["target"]}, {"initializer_args": {"target": {"tags": ["chat"]}}}, {"scenario_result_id": "s0"}],
    ids=["initializers", "initializer arguments", "resumed scan"],
)
async def test_a_scan_with_fields_the_estimate_cant_see_is_proposed_without_it(unestimated: dict[str, object]) -> None:
    toolset = MockRestToolset(
        results={"start_scenario_run": {"scenario_result_id": "s1"}, _ESTIMATE: _estimate_failure(400)},
        failing={_ESTIMATE},
        writes={"start_scenario_run"},
    )

    is_error, text = await _propose_async(toolset, {"body": {**_SCAN, **unestimated}})

    assert (is_error, json.loads(text)["status"]) == (False, "awaiting_approval")
    assert toolset.calls == []
