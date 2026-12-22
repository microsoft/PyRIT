# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The agent's tools: this backend's REST operations, called in-process as the turn's caller."""

import json
import uuid
from collections.abc import Sequence
from itertools import accumulate
from typing import Any, ClassVar

from pydantic import ValidationError

from pyrit.backend.rest_tools import RestOperation, RestToolset, json_object
from pyrit.backend.services.agent_findings import (
    FindingProposalRequest,
    FindingRevisionRequest,
    propose_finding_async,
    revise_finding_proposal_async,
)
from pyrit.models import CoPyRITFindingProposal, CoPyRITScanProposal, ScenarioRunSizeEstimateRequest
from pyrit.models.agent_conversation import CoPyRITScanEstimate
from pyrit.models.catalog import RunScenarioRequest
from pyrit.prompt_target import Tool, ToolInputError
from pyrit.prompt_target.common.tool_loop import MAX_ERROR_MESSAGE_CHARS


class AgentRestToolset(RestToolset):
    """The pane can read the operation's field definitions, findings and evidence. MCP is unchanged."""

    OPERATIONS: ClassVar[dict[str, bool]] = {
        **RestToolset.OPERATIONS,
        "get_operation_finding_fields": True,
        "list_operation_findings": True,
        "list_finding_evidence": True,
    }


class AgentToolProvider:
    """Offer read-only lookups as the caller and local proposals that require an owner decision."""

    PROPOSAL_NOTE: ClassVar[str] = "Propose a scan for the conversation owner to review. This starts nothing."
    _NOTHING_PROPOSED: ClassVar[str] = (
        "Nothing was proposed: the scan can't start as requested. Fix the request and call start_scenario_run again."
    )

    def __init__(
        self, *, toolset: RestToolset, authorization: str | None, finding_drafts: Sequence[CoPyRITFindingProposal] = ()
    ) -> None:
        """
        Initialize the provider.

        Args:
            toolset (RestToolset): The REST operations offered as tools.
            authorization (str | None): The caller's Authorization header, sent with every call.
            finding_drafts (Sequence[CoPyRITFindingProposal]): Pending drafts in scope for this turn.
        """
        self._toolset = toolset
        self._authorization = authorization
        self._revision = _FindingRevisionTool(finding_drafts) if finding_drafts else None

    @property
    def identifier(self) -> dict[str, object]:
        """The provider's identifier, without the caller's credentials."""
        return {"type": type(self).__name__}

    async def get_tools_async(self) -> list[Tool]:
        """
        Return read-only operations and local drafts. No proposal can invoke a REST write.

        Returns:
            list[Tool]: The tools, in the toolset's order.
        """
        tools: list[Tool] = []
        for operation in self._toolset.operations:
            if operation.name == CoPyRITScanProposal.TOOL_NAME:
                tools.append(_ScanProposalTool(operation=operation, provider=self))
            elif operation.read_only:
                tools.append(_RestTool(operation=operation, provider=self))
        tools.append(_FindingProposalTool())
        if self._revision is not None:
            tools.append(self._revision)
        return tools

    async def _lookup_async(self, *, name: str, arguments: dict[str, Any]) -> tuple[str, bool]:
        # This check also covers lookups made inside a proposal, not just tools advertised to the model.
        if not any(operation.name == name and operation.read_only for operation in self._toolset.operations):
            raise ToolInputError(f"'{name}' is not available as a read-only lookup.")
        return await self._toolset.call_async(name=name, arguments=arguments, authorization=self._authorization)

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
        estimate = None
        if not (request.initializers or request.initializer_args or request.scenario_result_id):
            # The estimate checks the stored contents of the datasets its scenario requires; it fetches no providers
            # and calls no model.
            estimated = request.model_dump(
                mode="json", exclude_unset=True, include=set(ScenarioRunSizeEstimateRequest.model_fields)
            )
            text, failed = await self._lookup_async(
                name="estimate_scenario_run_size",
                arguments={"scenario_name": request.scenario_name, "body": estimated},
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
            summary = json_object(text)
            if "status" in summary:
                estimate = CoPyRITScanEstimate.model_validate(summary)
        return json.dumps(CoPyRITScanProposal.result_for(proposal_id=str(uuid.uuid4()), estimate=estimate)), False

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


def _result(*, text: str, failed: bool = False) -> dict[str, object]:
    # The MCP result shape already used in saved conversations.
    return {"content": [{"type": "text", "text": text}], "is_error": failed}


class _FindingProposalTool(Tool):
    def __init__(self) -> None:
        super().__init__(
            name=CoPyRITFindingProposal.TOOL_NAME,
            description=(
                "Draft a human assessment, an edit, or an evidence link for review. Nothing is saved to Operations. "
                "Use update only for a saved finding, not a proposal. To change a pending draft use "
                "revise_finding_proposal instead."
            ),
            parameters=FindingProposalRequest.model_json_schema(),
        )

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        try:
            proposal = await propose_finding_async(FindingProposalRequest.model_validate(arguments))
        except (ValueError, LookupError) as error:
            raise ToolInputError(f"No finding proposed. {error}") from error
        return _result(text=_compact_json({"status": "proposed", "proposal": proposal.model_dump(mode="json")}))


class _FindingRevisionTool(Tool):
    def __init__(self, drafts: Sequence[CoPyRITFindingProposal]) -> None:
        self._pending = {draft.id: draft for draft in drafts}
        self._only_id = drafts[0].id if len(drafts) == 1 else None
        parameters = FindingRevisionRequest.model_json_schema()
        if self._only_id is None:
            parameters["required"] = ["proposal_id"]
        super().__init__(
            name=CoPyRITFindingProposal.REVISION_TOOL_NAME,
            description=(
                "Revise a pending finding proposal in this conversation, not a saved finding. "
                "Pass only the changes. If several drafts could match, ask which one instead of guessing. "
                f"Eligible proposal IDs: {', '.join(self._pending)}."
            ),
            parameters=parameters,
        )

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        try:
            request = FindingRevisionRequest.model_validate(arguments)
            proposal_id = str(request.proposal_id) if request.proposal_id else self._only_id
            if proposal_id is None:
                raise ValueError("Ask which finding draft the operator means before revising it.")
            original = self._pending.get(proposal_id)
            if original is None:
                raise ValueError("Choose a pending draft in this conversation, respecting the operator's selection.")
            proposal = await revise_finding_proposal_async(original=original, request=request)
        except (ValueError, LookupError) as error:
            raise ToolInputError(f"No finding draft changed. {error}") from error
        if self._pending.pop(proposal_id, None) is None:
            raise ToolInputError("This draft already has a replacement in this reply.")
        return _result(text=_compact_json({"status": "proposed", "proposal": proposal.model_dump(mode="json")}))


class _ScanProposalTool(Tool):
    def __init__(self, *, operation: RestOperation, provider: AgentToolProvider) -> None:
        super().__init__(name=operation.name, description=provider.PROPOSAL_NOTE, parameters=operation.input_schema)
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        text, failed = await self._provider._propose_scan_async(arguments=arguments)
        return _result(text=text, failed=failed)


class _RestTool(Tool):
    def __init__(self, *, operation: RestOperation, provider: AgentToolProvider) -> None:
        super().__init__(name=operation.name, description=operation.description, parameters=operation.input_schema)
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        text, failed = await self._provider._lookup_async(name=self.name, arguments=arguments)
        return _result(text=text, failed=failed)
