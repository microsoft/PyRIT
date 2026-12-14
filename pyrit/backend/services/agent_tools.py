# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The agent's tools: this backend's REST operations, called in-process as the turn's caller."""

import json
import uuid
from itertools import accumulate
from typing import Any, ClassVar

from pydantic import ValidationError

from pyrit.backend.rest_tools import RestOperation, RestToolset, json_object
from pyrit.models import CoPyRITScanProposal, ScenarioRunSizeEstimateRequest
from pyrit.models.catalog import RunScenarioRequest
from pyrit.prompt_target import Tool, ToolInputError
from pyrit.prompt_target.common.tool_loop import MAX_ERROR_MESSAGE_CHARS


class AgentToolProvider:
    """
    A tool provider that offers a REST toolset's operations as tools, called with the turn caller's credentials.

    The agent's ``start_scenario_run`` starts nothing. A request that fails the operation's validation is refused
    with ``ToolInputError``, which tells the model to fix it. A valid request is sized with the scan's run-size
    estimate as a sanity check, skipped when the request sets ``initializers``, ``initializer_args``, or
    ``scenario_result_id``, which the estimate can't see. When the estimate fails, nothing is proposed: a 400,
    404, or 422 is refused in the same way, and any other failure comes back as it is. Otherwise the request is
    answered as a proposal, which the operator starts from the conversation. Start runs its own checks, so it can
    still refuse a proposed scan.
    """

    _NOTHING_PROPOSED: ClassVar[str] = (
        "Nothing was proposed: the scan can't start as requested. Fix the request and call start_scenario_run again."
    )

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
        # Checked as the REST operation checks its body.
        try:
            request = RunScenarioRequest.model_validate(arguments.get("body"))
        except ValidationError as error:
            problems = [
                {"field": ".".join(["body", *(str(part) for part in problem["loc"])]), "message": problem["msg"]}
                for problem in error.errors(include_url=False, include_context=False, include_input=False)
            ]
            raise self._refusal(reason={"error": "invalid_request"}, errors=problems) from error
        # Start runs initializers and resumes a scan before its own checks; the estimate sees neither, so it could
        # refuse a request Start accepts.
        if not (request.initializers or request.initializer_args or request.scenario_result_id):
            # The estimate checks the stored contents of the datasets its scenario requires; it fetches no providers
            # and calls no model.
            estimated = request.model_dump(
                mode="json", exclude_unset=True, include=set(ScenarioRunSizeEstimateRequest.model_fields)
            )
            text, failed = await self._toolset.call_async(
                name="estimate_scenario_run_size",
                arguments={"scenario_name": request.scenario_name, "body": estimated},
                authorization=self._authorization,
            )
            if failed:
                status, detail = RestToolset.read_failure(text)
                if status in (400, 404, 422):
                    problem = json_object(text).get("error")
                    errors = problem.get("errors") if isinstance(problem, dict) else None
                    raise self._refusal(
                        reason={"status": status, "detail": detail}, errors=errors if isinstance(errors, list) else []
                    )
                return text, True
        return json.dumps(CoPyRITScanProposal.result_for(proposal_id=str(uuid.uuid4()))), False

    @classmethod
    def _refusal(cls, *, reason: dict[str, Any], errors: list[Any]) -> ToolInputError:
        prefix = f"{cls._NOTHING_PROPOSED} "
        budget = MAX_ERROR_MESSAGE_CHARS - len(prefix)
        refusal = dict(reason)
        if errors:
            refusal.update(errors=[], more_errors=len(errors))

        # Escaping can expand the detail. Shorten the text, never the serialized JSON.
        detail = reason.get("detail", "")
        while detail and len(_compact_json(refusal)) > budget:
            detail = detail[: len(detail) // 2]
            refusal["detail"] = detail + "..."

        if errors:
            room = budget - len(_compact_json(refusal))
            shown = sum(size <= room for size in accumulate(len(_compact_json(error)) + 1 for error in errors))
            refusal["errors"] = errors[:shown]
            if shown < len(errors):
                refusal["more_errors"] = len(errors) - shown
            else:
                del refusal["more_errors"]
        return ToolInputError(prefix + _compact_json(refusal))


def _compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


class _RestTool(Tool):
    def __init__(self, *, operation: RestOperation, provider: AgentToolProvider) -> None:
        super().__init__(name=operation.name, description=operation.description, parameters=operation.input_schema)
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        return await self._provider._call_tool_async(name=self.name, arguments=arguments)
