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


async def _propose_async(toolset: MockRestToolset, arguments: dict[str, object]) -> tuple[bool, str]:
    tools = await AgentToolProvider(toolset=toolset, authorization="Bearer alice-token").get_tools_async()
    (start_tool,) = [tool for tool in tools if tool.name == "start_scenario_run"]
    output = await start_tool.execute_async(arguments=arguments)
    assert isinstance(output, dict)
    is_error, text = output["is_error"], output["content"][0]["text"]
    assert isinstance(is_error, bool) and isinstance(text, str)
    return is_error, text


@pytest.mark.parametrize(
    ("arguments", "field"),
    [({"body": {"target_name": "chat"}}, "body.scenario_name"), ({"response_fields": ["status"]}, "body")],
    ids=["no scenario", "no body"],
)
async def test_a_scan_start_the_backend_would_refuse_is_answered_as_failed_and_starts_nothing(
    arguments: dict[str, object], field: str
) -> None:
    toolset = MockRestToolset(results={"start_scenario_run": {"scenario_result_id": "s1"}})

    is_error, text = await _propose_async(toolset, arguments)

    assert is_error is True
    refusal = json.loads(text)
    assert (refusal["error"], [problem["field"] for problem in refusal["errors"]]) == ("invalid_request", [field])
    assert toolset.calls == []


_ESTIMATE = "estimate_scenario_run_size"
_SCAN = {
    "scenario_name": "garak.system_prompt_extraction",
    "target_name": "chat",
    "datasets": {"sources": [{"name": "garak_drh_system_prompts", "max_size": "all"}]},
    "labels": {"team": "red"},
    "max_concurrency": 2,
}


def _estimate_failure(status: int) -> dict[str, object]:
    return {"status": status, "error": {"detail": f"The estimate failed with {status}."}}


@pytest.mark.parametrize(
    ("estimate", "failing", "answer"),
    [
        (_estimate_failure(400), True, "refused"),
        (_estimate_failure(404), True, "refused"),
        (_estimate_failure(422), True, "refused"),
        ({"error": "Invalid path parameters: scenario_name."}, True, "refused"),
        (_estimate_failure(401), True, "failed as it came"),
        (_estimate_failure(403), True, "failed as it came"),
        (_estimate_failure(413), True, "failed as it came"),
        (_estimate_failure(503), True, "failed as it came"),
        ({"dataset_size": {"kind": "bounded", "value": 3}}, False, "proposed"),
    ],
    ids=["400", "404", "422", "no status", "401", "403", "413", "503", "estimated"],
)
async def test_a_scan_is_checked_by_its_run_size_estimate_before_it_is_proposed(
    estimate: dict[str, object], failing: bool, answer: str
) -> None:
    toolset = MockRestToolset(
        results={"start_scenario_run": {"scenario_result_id": "s1"}, _ESTIMATE: estimate},
        failing={_ESTIMATE} if failing else set(),
    )

    is_error, text = await _propose_async(toolset, {"body": _SCAN})

    told = json.loads(text)
    if answer == "proposed":
        assert (is_error, told["status"]) == (False, "proposed")
    elif answer == "refused":
        assert is_error is True
        assert told == {**estimate, "message": told["message"]}
        assert "call start_scenario_run again" in told["message"]
    else:
        assert (is_error, text) == (True, json.dumps(estimate))
    # Launch-only fields such as labels aren't part of an estimate.
    estimated = {"target_name": "chat", "datasets": _SCAN["datasets"]}
    assert toolset.calls == [
        (_ESTIMATE, {"scenario_name": "garak.system_prompt_extraction", "body": estimated}, "Bearer alice-token")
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
    )

    is_error, text = await _propose_async(toolset, {"body": {**_SCAN, **unestimated}})

    assert (is_error, json.loads(text)["status"]) == (False, "proposed")
    assert toolset.calls == []
