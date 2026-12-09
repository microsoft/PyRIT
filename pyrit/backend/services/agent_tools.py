# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The agent's tools: this backend's REST operations, called in-process as the turn's caller."""

import json
import uuid
from typing import Any

from pydantic import ValidationError

from pyrit.backend.rest_tools import RestOperation, RestToolset
from pyrit.models import CoPyRITScanProposal, ScenarioRunSizeEstimateRequest
from pyrit.models.catalog import RunScenarioRequest
from pyrit.prompt_target import Tool

_ESTIMATE_TOOL_NAME = "estimate_scenario_run_size"


class AgentToolProvider:
    """
    A tool provider that offers a REST toolset's operations as tools, called with the turn caller's credentials.

    The agent's ``start_scenario_run`` starts nothing. A request that the scan's run-size estimate accepts is
    answered as a proposal, which the operator starts from the conversation.
    """

    def __init__(self, *, toolset: RestToolset, authorization: str | None) -> None:
        """
        Initialize the provider.

        Args:
            toolset (RestToolset): The REST operations offered as tools.
            authorization (str | None): The caller's Authorization header, sent with every call.
        """
        self._toolset = toolset
        self._authorization = authorization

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
        return [_RestTool(operation=operation, provider=self) for operation in self._toolset.operations]

    async def _call_tool_async(self, *, name: str, arguments: dict[str, Any]) -> dict[str, object]:
        if name == CoPyRITScanProposal.TOOL_NAME:
            text, failed = await self._propose_scan_async(arguments=arguments)
        else:
            text, failed = await self._toolset.call_async(
                name=name, arguments=arguments, authorization=self._authorization
            )
        # The shape of an MCP tool result, as saved conversations hold it.
        return {"content": [{"type": "text", "text": text}], "is_error": failed}

    async def _propose_scan_async(self, *, arguments: dict[str, Any]) -> tuple[str, bool]:
        # Checked as the REST operation checks its body, so a proposal the operator starts can be started.
        try:
            request = RunScenarioRequest.model_validate(arguments.get("body"))
        except ValidationError as error:
            problems = [
                {"field": ".".join(["body", *(str(part) for part in problem["loc"])]), "message": problem["msg"]}
                for problem in error.errors(include_url=False, include_context=False, include_input=False)
            ]
            return json.dumps({"error": "invalid_request", "errors": problems}), True
        # The estimate runs the start's scenario and dataset checks without starting anything or reading datasets.
        estimated = request.model_dump(
            mode="json", exclude_unset=True, include=set(ScenarioRunSizeEstimateRequest.model_fields)
        )
        text, failed = await self._toolset.call_async(
            name=_ESTIMATE_TOOL_NAME,
            arguments={"scenario_name": request.scenario_name, "body": estimated},
            authorization=self._authorization,
        )
        refusal = _json_or_none(text) if failed else None
        status = refusal.get("status") if isinstance(refusal, dict) else None
        # Only a refused request is the agent's to fix; when the estimate itself fails, Start still checks the scan.
        if isinstance(refusal, dict) and isinstance(status, int) and 400 <= status < 500:
            message = (
                "Nothing was proposed: the scan can't start as requested. "
                "Fix the request and call start_scenario_run again."
            )
            return json.dumps({**refusal, "message": message}), True
        return json.dumps(CoPyRITScanProposal.result_for(proposal_id=str(uuid.uuid4()))), False


class _RestTool(Tool):
    def __init__(self, *, operation: RestOperation, provider: AgentToolProvider) -> None:
        super().__init__(name=operation.name, description=operation.description, parameters=operation.input_schema)
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        return await self._provider._call_tool_async(name=self.name, arguments=arguments)


def _json_or_none(text: str) -> object:
    try:
        return json.loads(text)
    except ValueError:
        return None
