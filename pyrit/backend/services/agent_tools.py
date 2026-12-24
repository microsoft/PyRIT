# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The agent's tools: this backend's REST operations, called in-process as the turn's caller."""

import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate
from typing import Any, ClassVar, Protocol

from pydantic import ValidationError

from pyrit.backend.rest_tools import RestOperation, RestToolset
from pyrit.backend.services.agent_findings import (
    FINDING_OPERATIONS,
    finding_receipt,
    finding_tool_parameters,
    prepare_finding_async,
    reviewed_finding_arguments,
)
from pyrit.models import (
    CoPyRITAgentMessageDetails,
    CoPyRITFindingProposal,
    CoPyRITFindingValues,
    FindingValuesError,
    Message,
    ScenarioRunSizeEstimateRequest,
)
from pyrit.models.agent_approval import CoPyRITAgentCall
from pyrit.models.agent_conversation import CoPyRITScanEstimate
from pyrit.models.catalog import RunScenarioRequest
from pyrit.prompt_target import Tool, ToolInputError
from pyrit.prompt_target.common.tool_loop import MAX_ERROR_MESSAGE_CHARS


class AgentProposalConflictError(RuntimeError):
    """The selected proposal cannot accept this decision."""


class AgentWrite(Protocol):
    """
    A registered write the agent can only propose: its proposal tool, how a proposal is checked without writing, what
    the owner's approval sends, and what the call keeps from the response.
    """

    def describe(self, operation: RestOperation) -> tuple[str, dict[str, Any]]:
        """Return the proposal tool's description and the JSON schema of what the agent may propose."""
        ...

    async def prepare_async(
        self,
        *,
        provider: "AgentToolProvider",
        operation: str,
        arguments: dict[str, Any],
        original: CoPyRITAgentCall | None,
        call_id: uuid.UUID,
    ) -> tuple[dict[str, Any], dict[str, Any]] | str:
        """
        Check a proposal as its route checks the request, without writing. Return the arguments approval sends and
        what the card shows, or a lookup's failure to return to the agent as is. Raise ``ToolInputError`` when
        nothing can be proposed as requested.
        """
        ...

    def approve(self, *, call: CoPyRITAgentCall, values: CoPyRITFindingValues | None) -> dict[str, Any]:
        """Return what the owner's approval sends: the saved arguments, with what approval adds and reviewed values."""
        ...

    def receipt(self, *, call: CoPyRITAgentCall, arguments: dict[str, Any], text: str) -> dict[str, Any]:
        """Return only what confirms the write, since the response can contain caller-private data."""
        ...


class _ScanWrite:
    def describe(self, operation: RestOperation) -> tuple[str, dict[str, Any]]:
        schema = operation.input_schema
        # The approval supplies its own request ID, which marks the run it starts.
        properties = {name: value for name, value in schema["properties"].items() if name != "client_request_id"}
        return AgentToolProvider.PROPOSAL_NOTE, {**schema, "properties": properties}

    async def prepare_async(
        self,
        *,
        provider: "AgentToolProvider",
        operation: str,
        arguments: dict[str, Any],
        original: CoPyRITAgentCall | None,
        call_id: uuid.UUID,
    ) -> tuple[dict[str, Any], dict[str, Any]] | str:
        return await provider._prepare_scan_async(arguments=arguments)

    def approve(self, *, call: CoPyRITAgentCall, values: CoPyRITFindingValues | None) -> dict[str, Any]:
        if values is not None:
            raise FindingValuesError("Only a finding can accept edited values.")
        # The call ID marks the run, so a start refused after its run was saved reads as unknown.
        return {**call.arguments, "client_request_id": str(call.id)}

    def receipt(self, *, call: CoPyRITAgentCall, arguments: dict[str, Any], text: str) -> dict[str, Any]:
        scan_id = json.loads(text).get("scenario_result_id")
        if not isinstance(scan_id, str) or not scan_id:
            raise ValueError("The start response named no scan.")
        return {"scenario_result_id": scan_id}


class _FindingWrite:
    def describe(self, operation: RestOperation) -> tuple[str, dict[str, Any]]:
        description = f"Propose for owner approval only. Nothing is executed.\n{operation.description}"
        return description, finding_tool_parameters(operation)

    async def prepare_async(
        self,
        *,
        provider: "AgentToolProvider",
        operation: str,
        arguments: dict[str, Any],
        original: CoPyRITAgentCall | None,
        call_id: uuid.UUID,
    ) -> tuple[dict[str, Any], dict[str, Any]] | str:
        try:
            previous = CoPyRITFindingProposal.model_validate(original.review.get("finding")) if original else None
            prepared, finding = await prepare_finding_async(
                operation=operation, arguments=arguments, proposal_id=call_id, original=previous
            )
        except (ValueError, LookupError) as error:
            raise ToolInputError(f"No finding proposed. {error}") from error
        return prepared, {"finding": finding.model_dump(mode="json")}

    def approve(self, *, call: CoPyRITAgentCall, values: CoPyRITFindingValues | None) -> dict[str, Any]:
        finding = CoPyRITFindingProposal.model_validate(call.review.get("finding"))
        if finding.id != str(call.id) or finding.kind != FINDING_OPERATIONS[call.operation]:
            raise AgentProposalConflictError("The stored call does not match the reviewed finding.")
        return reviewed_finding_arguments(proposal=finding, arguments=call.arguments, values=values)

    def receipt(self, *, call: CoPyRITAgentCall, arguments: dict[str, Any], text: str) -> dict[str, Any]:
        response = json.loads(text)
        if not isinstance(response, dict):
            raise ValueError("The response is not a JSON object.")
        return finding_receipt(operation=call.operation, arguments=arguments, response=response)


class AgentRestToolset(RestToolset):
    """The pane's registration. Writes can only be proposed, not run by the agent."""

    SCAN = "start_scenario_run"
    # The writes the agent can propose, each registered once.
    WRITES: ClassVar[dict[str, AgentWrite]] = {
        SCAN: _ScanWrite(),
        **dict.fromkeys(FINDING_OPERATIONS, _FindingWrite()),
    }
    OPERATIONS: ClassVar[dict[str, bool]] = {
        **{name: True for name, read_only in RestToolset.OPERATIONS.items() if read_only},
        **dict.fromkeys(WRITES, False),
        "get_operation_finding_fields": True,
        "list_operation_findings": True,
        "list_finding_evidence": True,
    }

    def offered(self, operation: RestOperation) -> bool:
        """
        Exclude the agent's own routes even if accidentally registered, and a write registered as a lookup.

        Agent lookups run with the owner's credentials, so reaching its own approval route would let the agent approve
        its own proposals. The allowlist is shared with the MCP server and its read-only flags are set by hand, so this
        check depends on neither.

        Returns:
            bool: Whether the registered operation is eligible for the agent.
        """
        if operation.read_only and (
            RestToolset.OPERATIONS.get(operation.name) is False or operation.name in self.WRITES
        ):
            return False
        return not operation.path.startswith(("/api/agent/", "/agent/"))

    def allows(self, *, name: str, read_only: bool) -> bool:
        """
        Check the current registration at the point of dispatch.

        Returns:
            bool: Whether the toolset offers this operation with the requested classification.
        """
        return any(
            operation.name == name and operation.read_only == read_only and self.offered(operation)
            for operation in self.operations
        )


@dataclass(frozen=True)
class _Draft:
    """Server-validated data awaiting the tool loop's result piece and call ID."""

    operation: str
    arguments: dict[str, Any]
    review: dict[str, Any]
    source: uuid.UUID | None


class AgentToolProvider:
    """Offer read-only lookups as the caller and local proposals that require an owner decision."""

    PROPOSAL_NOTE: ClassVar[str] = "Propose a scan for the conversation owner to review. This starts nothing."
    _NOTHING_PROPOSED: ClassVar[str] = (
        "Nothing was proposed: the scan can't start as requested. Fix the request and call start_scenario_run again."
    )

    def __init__(
        self,
        *,
        toolset: AgentRestToolset,
        authorization: str | None,
        drafts: Sequence[CoPyRITAgentCall] = (),
        operator: str | None = None,
    ) -> None:
        """
        Initialize the provider.

        Args:
            toolset (AgentRestToolset): The REST operations registered for the agent.
            authorization (str | None): The caller's Authorization header, sent with every call.
            drafts (Sequence[CoPyRITAgentCall]): Pending calls in scope for this turn.
            operator (str | None): The conversation's operator label, which a proposed scan is labeled with.
        """
        self._toolset = toolset
        self._authorization = authorization
        self._operator = operator
        self._drafts = {str(draft.id): draft for draft in drafts if draft.pending}
        self._held: dict[str, _Draft] = {}

    @property
    def identifier(self) -> dict[str, object]:
        """The provider's identifier, without the caller's credentials."""
        return {"type": type(self).__name__}

    async def get_tools_async(self) -> list[Tool]:
        """
        Return read-only operations and a proposal for each registered write. No proposal can invoke a REST write.

        Returns:
            list[Tool]: The tools, in the toolset's order.
        """
        tools: list[Tool] = []
        for operation in self._toolset.operations:
            if not self._toolset.offered(operation):
                continue
            if operation.read_only:
                tools.append(_RestTool(operation=operation, provider=self))
            elif (write := self._toolset.WRITES.get(operation.name)) is not None:
                tools.append(_ProposalTool(operation=operation, write=write, provider=self))
        return tools

    def calls_for_round(
        self, *, conversation_id: uuid.UUID, messages: Sequence[Message]
    ) -> dict[uuid.UUID, CoPyRITAgentCall]:
        """
        Bind only this provider's drafts to the completed round, never arguments replayed from chat.

        Returns:
            dict[uuid.UUID, CoPyRITAgentCall]: New calls keyed by the result piece saved with each one.
        """
        if not self._held:
            return {}
        calls = {}
        for piece_id, (name, tool_id, reference) in CoPyRITAgentMessageDetails.pending_call_references(
            messages
        ).items():
            draft = self._held.pop(reference, None)
            if draft is None or draft.operation != name:
                raise ValueError("The approval reference does not match a draft from this turn.")
            calls[piece_id] = CoPyRITAgentCall(
                id=uuid.UUID(reference),
                conversation_id=conversation_id,
                tool_call_id=tool_id,
                sequence=0,
                operation=name,
                arguments=draft.arguments,
                review=draft.review,
                revises_proposal_id=draft.source,
            )
        return calls

    async def _lookup_async(self, *, name: str, arguments: dict[str, Any], compact: bool = True) -> tuple[str, bool]:
        if not self._toolset.allows(name=name, read_only=True):
            raise ToolInputError(f"'{name}' is not available as a read-only lookup.")
        return await self._toolset.call_async(
            name=name, arguments=arguments, authorization=self._authorization, compact=compact
        )

    async def _prepare_scan_async(self, *, arguments: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]] | str:
        # Checked as the REST operation checks its body.
        try:
            request = RunScenarioRequest.model_validate(arguments.get("body"), extra="forbid")
        except ValidationError as error:
            problems = [
                {"field": ".".join(["body", *(str(part) for part in problem["loc"])]), "message": problem["msg"]}
                for problem in error.errors(include_url=False, include_context=False, include_input=False)
            ]
            raise self._refusal(reason={"error": "invalid_request"}, errors=problems) from error
        misplaced = [
            name
            for name in ("max_concurrency", "max_retries", "include_baseline")
            if name in (request.scenario_params or {}) and getattr(request, name) is not None
        ]
        problems = [
            {"field": f"body.scenario_params.{name}", "message": f"Set body.{name} instead."} for name in misplaced
        ]
        for key in arguments.keys() - {"body", RestToolset.RESPONSE_FIELDS}:
            problems.append({"field": key, "message": "Put scan settings inside body."})
        if problems:
            raise self._refusal(reason={"error": "invalid_request"}, errors=problems)
        # Start runs initializers and resumes a scan before its own checks; the estimate sees neither, so it could
        # refuse a request Start accepts.
        estimate = None
        default_target = None
        if not (request.initializers or request.initializer_args or request.scenario_result_id):
            # The estimate checks the stored contents of the datasets its scenario requires; it fetches no providers
            # and calls no model.
            estimated = request.model_dump(
                mode="json", exclude_unset=True, include=set(ScenarioRunSizeEstimateRequest.model_fields)
            )
            # The estimate fills the owner's card, not the model's context, so it is read in full.
            text, failed = await self._lookup_async(
                name="estimate_scenario_run_size",
                arguments={"scenario_name": request.scenario_name, "body": estimated},
                compact=False,
            )
            if failed:
                failure = _json_object(text)
                status, detail = self._toolset.read_failure(text)
                # A call refused before it was sent, such as one with invalid path parameters, has no status.
                if "status" not in failure and isinstance(failure.get("error"), str):
                    status = 400
                if status in (400, 404, 422):
                    problem = failure.get("error")
                    errors = problem.get("errors") if isinstance(problem, dict) else None
                    raise self._refusal(
                        reason={"status": status, "detail": detail}, errors=errors if isinstance(errors, list) else []
                    )
                # The estimate is read uncompacted for the card, so a failure gets the lookup limit before the model.
                if len(text) > RestToolset.MAX_RESPONSE_CHARS:
                    return _compact_json({"status": status, "detail": detail[: RestToolset.MAX_TEXT_CHARS]})
                return text
            summary = _json_object(text)
            if "status" in summary:
                estimate = CoPyRITScanEstimate.model_validate(summary)
            if request.target_name is None:
                default_target = await self._default_target_async(scenario_name=request.scenario_name, body=estimated)
        # Explicit defaults change model_fields_set, which the scenario route uses to resolve launch options.
        body = request.model_dump(mode="json", exclude_unset=True)
        labels = dict(request.labels or {})
        labels.pop("operator", None)
        if self._operator is not None:
            labels["operator"] = self._operator
        if labels or "labels" in body:
            body["labels"] = labels
        review: dict[str, Any] = {"estimate": estimate.model_dump(mode="json")} if estimate else {}
        if default_target is not None:
            review["default_target"] = default_target
        if not request.scenario_result_id:
            body["prepare_in_background"] = True
            # A new scan whose scenario declares concurrency, as every built-in one does, runs at the route's default.
            if "max_concurrency" not in request.model_fields_set:
                review["max_concurrency"] = request.max_concurrency
        return {"body": body}, review

    async def _default_target_async(self, *, scenario_name: str, body: dict[str, Any]) -> dict[str, Any] | None:
        # Start runs a request that names no target on the configured default, which readiness binds.
        text, failed = await self._lookup_async(
            name="get_scenario_readiness",
            arguments={"scenario_name": scenario_name, "body": body, RestToolset.RESPONSE_FIELDS: ["bindings"]},
        )
        bindings = [] if failed else _json_object(text).get("bindings", [])
        return next(
            (
                binding["identifier"]
                for binding in bindings
                if isinstance(binding, dict)
                and binding.get("role") == "objective_target"
                and isinstance(binding.get("identifier"), dict)
            ),
            None,
        )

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


def _json_object(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"))


def _result(*, text: str, failed: bool = False) -> dict[str, object]:
    # The MCP result shape already used in saved conversations.
    return {"content": [{"type": "text", "text": text}], "is_error": failed}


class _ProposalTool(Tool):
    def __init__(self, *, operation: RestOperation, write: AgentWrite, provider: AgentToolProvider) -> None:
        sources = [key for key, draft in provider._drafts.items() if draft.operation == operation.name]
        description, schema = write.describe(operation)
        properties = dict(schema["properties"])
        properties.pop(RestToolset.RESPONSE_FIELDS, None)
        if sources:
            properties["revises_proposal_id"] = {
                "type": "string",
                "enum": sources,
                "description": "Only for a replacement. Omit for an independent proposal.",
            }
        super().__init__(
            name=operation.name,
            description=description,
            parameters={**schema, "properties": properties, "additionalProperties": False},
        )
        self._write = write
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        payload = dict(arguments)
        original = None
        if "revises_proposal_id" in payload:
            reference = payload.pop("revises_proposal_id")
            original = self._provider._drafts.get(reference) if isinstance(reference, str) else None
            if original is None or original.operation != self.name:
                raise ToolInputError("Choose a pending proposal for this operation, respecting the owner's selection.")
        call_id = uuid.uuid4()
        prepared = await self._write.prepare_async(
            provider=self._provider, operation=self.name, arguments=payload, original=original, call_id=call_id
        )
        if isinstance(prepared, str):
            return _result(text=prepared, failed=True)
        payload, review = prepared
        source = original.id if original else None
        if source is not None and self._provider._drafts.pop(str(source), None) is None:
            raise ToolInputError("This proposal already has a replacement in this reply.")
        self._provider._held[str(call_id)] = _Draft(
            operation=self.name, arguments=payload, review=review, source=source
        )
        result = _result(text=json.dumps({"status": "awaiting_approval", "call_id": str(call_id)}))
        result["pending_call_id"] = str(call_id)
        return result


class _RestTool(Tool):
    def __init__(self, *, operation: RestOperation, provider: AgentToolProvider) -> None:
        super().__init__(name=operation.name, description=operation.description, parameters=operation.input_schema)
        self._provider = provider

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        text, failed = await self._provider._lookup_async(name=self.name, arguments=arguments)
        return _result(text=text, failed=failed)
