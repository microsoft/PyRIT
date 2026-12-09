# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Agent turns through a target's own tool loop.

Each turn sends the operator's message through a copy of the turn's agent target whose tools are
this backend's REST tools, called in-process with the caller's sign-in. The service saves each
message in PyRIT memory, as a conversation outside any attack, and a send context supplies the
saved history, so a conversation can change agent targets between turns. Turns run as background
tasks, one per conversation at a time. A scan the agent proposes starts only when the
conversation's owner starts it.
"""

import asyncio
import json
import logging
import uuid
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, ClassVar, Literal

from pyrit.backend.mappers import pyrit_messages_to_dto_async
from pyrit.backend.models import PaginationInfo
from pyrit.backend.models.agent import (
    ActiveAgentTurnView,
    AgentConversationListItem,
    AgentConversationListResponse,
    AgentConversationResponse,
    AgentConversationSummary,
)
from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.services.agent_targets import AgentTargetService
from pyrit.backend.services.agent_tools import AgentToolProvider
from pyrit.backend.services.component_lifecycle import construct_component_async, release_component_async
from pyrit.common.pagination import decode_keyset_cursor, encode_keyset_cursor, fingerprint_filters
from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.memory import CentralMemory
from pyrit.models import (
    CoPyRITAgentConversation,
    CoPyRITAgentMessageContext,
    CoPyRITAgentMessageDetails,
    CoPyRITAgentTurnEnd,
    CoPyRITAgentTurnOutcome,
    CoPyRITPageReference,
    CoPyRITProposalStart,
    CoPyRITScanProposal,
    Message,
    MessagePiece,
    SeedPrompt,
    TargetIdentifier,
    ToolLoopStop,
    ToolLoopStopReason,
)
from pyrit.prompt_target import PromptTarget
from pyrit.prompt_target.common.target_history import filter_non_replayable_messages
from pyrit.prompt_target.common.target_send_context import ProvidedHistorySendContext
from pyrit.registry import TargetRegistry

logger = logging.getLogger(__name__)

_TITLE_LENGTH = 80


def make_agent_system_prompt(*, target_name: str, target: PromptTarget) -> str:
    """
    Build the system prompt for a send: the agent's rules, the model it runs on, and the guide to its tools.

    Args:
        target_name (str): Registry name of the agent target.
        target (PromptTarget): The agent target.

    Returns:
        str: The system prompt.
    """
    identifier = TargetIdentifier.from_component_identifier(target.get_identifier())
    # A deployment name can be anything, so prefer the underlying model when it's set.
    model = identifier.underlying_model_name or identifier.model_name
    runs_on = (
        f"on the model {model}, through Co-PyRIT's agent target '{target_name}'."
        if model
        else f"through Co-PyRIT's agent target '{target_name}'; its model isn't known."
    )
    return _system_prompt_template().render_template_value(runs_on=runs_on, tool_guide=RestToolset.GUIDE)


@lru_cache(maxsize=1)
def _system_prompt_template() -> SeedPrompt:
    return SeedPrompt.from_yaml_file(EXECUTOR_SEED_PROMPT_PATH / "agent" / "system_prompt.yaml")


def make_agent_title(text: str) -> str:
    """
    Title a conversation with its first message, shortened on a word boundary.

    Args:
        text (str): The conversation's first message.

    Returns:
        str: The title.
    """
    collapsed = " ".join(text.split())
    if len(collapsed) <= _TITLE_LENGTH:
        return collapsed
    return collapsed[:_TITLE_LENGTH].rsplit(" ", 1)[0] + "…"


def _describe_error(error: BaseException) -> str:
    # A failure inside a task group arrives wrapped in a group; the operator needs what failed.
    if isinstance(error, BaseExceptionGroup):
        return "; ".join(_describe_error(inner) for inner in error.exceptions)
    return str(error) or type(error).__name__


def _with_operator_label(request: Mapping[str, Any], *, operator: str | None) -> dict[str, Any]:
    # The agent's operator label, possibly injected, never reaches the scan; the conversation's replaces it.
    labels = request.get("labels")
    kept = {key: value for key, value in labels.items() if key != "operator"} if isinstance(labels, dict) else {}
    if operator is not None:
        kept["operator"] = operator
    return {**request, "labels": kept} if kept or "labels" in request else dict(request)


def _json_object(text: str) -> dict[str, Any]:
    try:
        parsed = json.loads(text)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


async def _read_messages_async(*, conversation_id: uuid.UUID) -> list[Message]:
    memory = CentralMemory.get_memory_instance()
    return list(await memory.get_conversation_messages_async(conversation_id=str(conversation_id)))


async def _save_messages_async(*, conversation_id: uuid.UUID, messages: Sequence[Message]) -> None:
    memory = CentralMemory.get_memory_instance()
    # Updated first, so a failure there can't follow a fully saved reply as its turn's failure.
    await memory.mark_copyrit_agent_conversation_updated_async(conversation_id=conversation_id)
    # One at a time, each with the next sequence, as the prompt normalizer saves a send's responses.
    for message in messages:
        await memory.add_message_to_memory_async(request=message)


def _page_notes(*, conversation_id: str, message: Message) -> list[Message]:
    context = CoPyRITAgentMessageContext.from_message(message)
    return [] if context is None else context.page_notes(conversation_id=conversation_id)


def _without_reasoning(messages: Sequence[Message]) -> list[Message]:
    # A reasoning piece is one provider's replay data; Chat Completions targets refuse it.
    kept = (
        [piece for piece in message.message_pieces if piece.converted_value_data_type != "reasoning"]
        for message in messages
    )
    return [Message(message_pieces=pieces) for pieces in kept if pieces]


class AgentTurnActiveError(RuntimeError):
    """The conversation already has an active turn, or a scan start in progress."""


class AgentTurnEndNotSavedError(RuntimeError):
    """A stopped or interrupted turn ended, but its reply or turn end couldn't be saved."""


class AgentProposalStartedError(RuntimeError):
    """The proposal already started a scan, or may have."""


class AgentScanStartError(RuntimeError):
    """The scan start the operator asked for was refused, so nothing was recorded."""

    def __init__(self, *, status_code: int, detail: str) -> None:
        """
        Initialize the error with the refusal.

        Args:
            status_code (int): The HTTP status the scan start was refused with.
            detail (str): Why it was refused.
        """
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class AgentScanStartNotRecordedError(RuntimeError):
    """A scan may have started from a proposal, but the conversation couldn't record that it did."""


async def _call_scenario_run_route_async(
    *, toolset: RestToolset, request: Mapping[str, Any], authorization: str | None
) -> str | None:
    """
    Start a scan through the scenario run route, in-process as the caller.

    Returns:
        str | None: The started scan's scenario result ID, or None when it can't be read.

    Raises:
        AgentScanStartError: If the route refuses the start.
    """
    text, failed = await toolset.call_async(
        name=CoPyRITScanProposal.TOOL_NAME,
        arguments={"body": request, RestToolset.RESPONSE_FIELDS: ["scenario_result_id"]},
        authorization=authorization,
    )
    result = _json_object(text)
    if failed:
        # A refused REST call comes back as {"status": ..., "error": <its problem detail>}.
        status = result.get("status")
        error = result.get("error")
        detail = error.get("detail") if isinstance(error, dict) else None
        raise AgentScanStartError(
            status_code=status if isinstance(status, int) and 400 <= status < 600 else 400,
            detail=detail if isinstance(detail, str) else text,
        )
    scan_id = result.get("scenario_result_id")
    return scan_id if isinstance(scan_id, str) else None


async def _record_start_async(*, conversation_id: uuid.UUID, start: CoPyRITProposalStart) -> None:
    await _save_messages_async(
        conversation_id=conversation_id, messages=[start.build_message(conversation_id=str(conversation_id))]
    )


@dataclass
class ActiveAgentTurn:
    """A turn that is still running."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    target_registry_name: str
    # Supplies the turn's history and keeps each tool round as it finishes.
    context: ProvidedHistorySendContext
    # This turn's copy of its agent target, released when the turn ends.
    target: PromptTarget
    # The model call. Stop and shutdown cancel only this, so the turn's task always saves its record.
    reply: "asyncio.Task[list[Message]]" = field(init=False)
    task: "asyncio.Task[None]" = field(init=False)
    time_limit: asyncio.Timeout | None = None
    cancelled_as: CoPyRITAgentTurnOutcome | None = None


def _active_turn_view(turn: ActiveAgentTurn, *, owner: bool) -> ActiveAgentTurnView:
    details = CoPyRITAgentMessageDetails.describe(turn.context.tool_round_messages)
    shown = details if owner else [detail.for_other_readers() for detail in details]
    return ActiveAgentTurnView(
        id=turn.id,
        target_registry_name=turn.target_registry_name,
        lookups=[lookup for detail in shown for lookup in detail.lookups],
    )


class AgentService:
    """Runs agent turns through a tool-using copy of each turn's agent target, one active turn per conversation."""

    TURN_TIME_LIMIT_SECONDS: float = 300
    TIME_LIMIT_TEXT = f"The reply took longer than {TURN_TIME_LIMIT_SECONDS / 60:g} minutes and was stopped."
    CANCELLED_TEXT = {
        CoPyRITAgentTurnOutcome.STOPPED: "You stopped the reply.",
        CoPyRITAgentTurnOutcome.INTERRUPTED: "The backend stopped before the reply finished.",
    }
    # A reply the target's tool loop ended early is saved as a failed turn end with one of these texts, then the
    # loop's own reason.
    TOOL_LOOP_STOP_TEXT: ClassVar[dict[ToolLoopStopReason, str]] = {
        ToolLoopStopReason.MAX_TOOL_ROUNDS_EXHAUSTED: (
            f"The agent used all {AgentTargetService.MAX_TOOL_ROUNDS} rounds of lookups without answering, "
            "so the reply was stopped."
        ),
        ToolLoopStopReason.INVALID_TOOL_CALLS: (
            "The agent asked for lookups that couldn't be read, so the reply was stopped."
        ),
        ToolLoopStopReason.TOOL_INFRASTRUCTURE_ERROR: "A lookup couldn't run, so the reply was stopped.",
    }

    def __init__(self) -> None:
        """Initialize the service with no active turns."""
        self._turns: dict[uuid.UUID, ActiveAgentTurn] = {}
        # Conversations whose turn is saving the operator's message; a turn is listed once its task exists.
        self._starting: set[uuid.UUID] = set()
        # Conversations starting a scan from a proposal, which no turn may start beside.
        self._starting_scans: set[uuid.UUID] = set()

    def has_active_work(self) -> bool:
        """
        Return whether any turn is starting or still running.

        Returns:
            bool: Whether a turn is active.
        """
        return bool(self._turns or self._starting)

    def get_active_turn(self, *, conversation_id: uuid.UUID) -> ActiveAgentTurn | None:
        """
        Return the conversation's active turn.

        Args:
            conversation_id (uuid.UUID): The agent conversation.

        Returns:
            ActiveAgentTurn | None: The turn, or None when no turn is running.
        """
        return self._turns.get(conversation_id)

    async def start_turn_async(
        self,
        *,
        conversation_id: uuid.UUID | None,
        text: str,
        target_registry_name: str,
        operator: str | None,
        owner_principal: str | None,
        toolset: RestToolset,
        authorization: str | None,
        page_reference: CoPyRITPageReference | None = None,
    ) -> tuple[CoPyRITAgentConversation, uuid.UUID]:
        """
        Save the operator's message and start a turn, in a new conversation or a saved one the caller owns.

        Args:
            conversation_id (uuid.UUID | None): The agent conversation, or None to start a new one.
            text (str): The operator's message, which titles a new conversation.
            target_registry_name (str): Registry name of the turn's agent target.
            operator (str | None): The operator label a new conversation shows; a saved one keeps its own.
            owner_principal (str | None): The caller principal, which owns a new conversation.
            toolset (RestToolset): This backend's REST operations, the turn's tools.
            authorization (str | None): The caller's Authorization header, which the tools are called with.
            page_reference (CoPyRITPageReference | None): The page the operator is viewing, saved with the message.

        Returns:
            tuple[CoPyRITAgentConversation, uuid.UUID]: The conversation and the turn's ID.

        Raises:
            LookupError: If the conversation does not exist.
            PermissionError: If another operator owns the conversation.
            ValueError: If the message is blank, or the target can't act as the agent or be copied for the turn.
            AgentTurnActiveError: If the conversation already has an active turn.
        """
        saved = None
        if conversation_id is not None:
            saved = await self._get_owned_conversation_async(
                conversation_id=conversation_id, owner_principal=owner_principal
            )
        target = self._get_agent_target(text=text, target_registry_name=target_registry_name)
        conversation = saved or CoPyRITAgentConversation(
            title=make_agent_title(text), operator=operator, owner_principal=owner_principal
        )
        question = CoPyRITAgentMessageContext(
            target_registry_name=target_registry_name, page_reference=page_reference
        ).build_message(conversation_id=str(conversation.id), text=text)
        tools = AgentToolProvider(toolset=toolset, authorization=authorization)
        self._reserve_turn(conversation_id=conversation.id)
        try:
            async with self._turn_copy_async(target=target, tools=tools) as turn_target:
                memory = CentralMemory.get_memory_instance()
                if saved is None:
                    history: list[Message] = []
                    # The question is saved first, so no conversation is listed without one.
                    await memory.add_message_to_memory_async(request=question)
                    await memory.add_copyrit_agent_conversation_async(conversation=conversation)
                else:
                    history = await _read_messages_async(conversation_id=conversation.id)
                    await _save_messages_async(conversation_id=conversation.id, messages=[question])
                turn_id = self._run(
                    conversation_id=conversation.id,
                    target_registry_name=target_registry_name,
                    target=target,
                    turn_target=turn_target,
                    question=question,
                    history=history,
                )
        finally:
            self._starting.discard(conversation.id)
        return conversation, turn_id

    async def stop_turn_async(
        self, *, conversation_id: uuid.UUID, turn_id: uuid.UUID, owner_principal: str | None
    ) -> None:
        """
        Stop an active turn's model call, discarding any partial reply, and wait for the turn to end.

        A reply that has already arrived is kept.

        Args:
            conversation_id (uuid.UUID): The agent conversation.
            turn_id (uuid.UUID): The turn to stop.
            owner_principal (str | None): The caller principal.

        Raises:
            LookupError: If the conversation does not exist or the turn is not its active turn.
            PermissionError: If another operator owns the conversation.
            AgentTurnEndNotSavedError: If the turn ended but its record couldn't be saved.
        """
        await self._get_owned_conversation_async(conversation_id=conversation_id, owner_principal=owner_principal)
        turn = self._turns.get(conversation_id)
        if turn is None or turn.id != turn_id:
            raise LookupError(f"Turn {turn_id} is not active in agent conversation {conversation_id}")
        await self._cancel_turns_async(turns=[turn], outcome=CoPyRITAgentTurnOutcome.STOPPED)

    async def start_proposal_async(
        self,
        *,
        conversation_id: uuid.UUID,
        proposal_id: str,
        owner_principal: str | None,
        toolset: RestToolset,
        authorization: str | None,
    ) -> CoPyRITProposalStart:
        """
        Start the scan the agent proposed, as the caller, and record the start in the conversation.

        The saved request is started unchanged, except that its ``operator`` label is the conversation's, or
        left out when the conversation has none. A ``starting`` record is saved before the scan starts, then a
        ``started`` record with its ID or a ``refused`` one; a proposal left ``starting`` may have started a scan,
        so it isn't started again. The next turn tells the agent how the start went.

        Args:
            conversation_id (uuid.UUID): The agent conversation.
            proposal_id (str): The proposal, as the conversation's message details name it.
            owner_principal (str | None): The caller principal.
            toolset (RestToolset): This backend's REST operations, which start the scan in-process.
            authorization (str | None): The caller's Authorization header, which starts the scan.

        Returns:
            CoPyRITProposalStart: The proposal and the scan it started.

        Raises:
            LookupError: If the conversation or the proposal does not exist.
            PermissionError: If another operator owns the conversation.
            AgentTurnActiveError: If a turn or another scan start is running in the conversation.
            AgentProposalStartedError: If the proposal already started a scan, or may have.
            AgentScanStartError: If the scan route refuses the start with a client error, or the start couldn't be
                recorded before it was sent; the proposal can be started again.
            AgentScanStartNotRecordedError: If a scan may have started: the scan route failed with a server error,
                or the scan's ID couldn't be read or recorded.
        """
        conversation = await self._get_owned_conversation_async(
            conversation_id=conversation_id, owner_principal=owner_principal
        )
        if conversation_id in self._turns or conversation_id in self._starting:
            raise AgentTurnActiveError(f"Agent conversation {conversation_id} has an active turn.")
        if conversation_id in self._starting_scans:
            raise AgentTurnActiveError(f"Agent conversation {conversation_id} is already starting a scan.")
        self._starting_scans.add(conversation_id)
        try:
            proposal = await self._startable_proposal_async(conversation_id=conversation_id, proposal_id=proposal_id)
            return await self._start_recorded_async(
                conversation_id=conversation_id,
                proposal_id=proposal.id,
                request=_with_operator_label(proposal.request, operator=conversation.operator),
                toolset=toolset,
                authorization=authorization,
            )
        finally:
            self._starting_scans.discard(conversation_id)

    async def shutdown_async(self) -> None:
        """
        Cancel every active turn's model call and wait for each to be saved as interrupted. Nothing retries.

        Raises:
            AgentTurnEndNotSavedError: If a turn ended but its record couldn't be saved.
        """
        await self._cancel_turns_async(turns=list(self._turns.values()), outcome=CoPyRITAgentTurnOutcome.INTERRUPTED)

    async def get_conversation_async(
        self,
        *,
        conversation_id: uuid.UUID,
        caller_principal: str | None,
        after_sequence: int | None = None,
        wait_ms: int = 0,
    ) -> AgentConversationResponse | None:
        """
        Read a conversation's messages after a sequence number, with its active turn and whether the caller owns it.

        With ``wait_ms``, an active turn is given that long to finish first; waiting never cancels it.
        A conversation whose last message is unanswered (see ``CoPyRITAgentMessageDetails.unanswered``)
        and that has no active turn reads as interrupted: its reply was cut off without a saved turn end.
        A reader other than the owner gets the view ``CoPyRITAgentMessageDetails.messages_for_other_readers`` and
        ``CoPyRITAgentMessageDetails.for_other_readers`` give: tool calls without arguments, tool results as their
        tool's name and status, and proposals as their ID and scenario.

        Args:
            conversation_id (uuid.UUID): The agent conversation.
            caller_principal (str | None): The reader's caller principal. Only the owner's can continue.
            after_sequence (int | None): Return only messages after this sequence, or all when None.
            wait_ms (int): How long to wait for an active turn to end, in milliseconds. Defaults to 0.

        Returns:
            AgentConversationResponse | None: The API view, or None when the conversation does not exist.
        """
        memory = CentralMemory.get_memory_instance()
        conversation = await memory.get_copyrit_agent_conversation_async(conversation_id=conversation_id)
        if conversation is None:
            return None
        if wait_ms and (waiting := self._turns.get(conversation_id)) is not None:
            await asyncio.wait([waiting.task], timeout=wait_ms / 1000)
        # Read before the messages: a turn leaves the active list only once saving its record finishes or fails.
        turn = self._turns.get(conversation_id)
        # The whole conversation is read, so the messages before the requested sequence count too.
        messages = await _read_messages_async(conversation_id=conversation_id)
        # Checked again after: a start saves the operator's message before its turn is listed.
        turn = turn or self._turns.get(conversation_id)
        running = turn is not None or conversation_id in self._starting
        # Start records are saved between turns, so the last turn's question is the last message before them.
        unanswered = [
            flag
            for message, flag in zip(messages, CoPyRITAgentMessageDetails.unanswered(messages), strict=True)
            if not CoPyRITProposalStart.is_record(message)
        ]
        details = CoPyRITAgentMessageDetails.describe(messages)
        owner = conversation.owner_principal == caller_principal
        if not owner:
            # Lookups run as the owner, so their arguments and results can name the owner's private registry entries.
            messages = CoPyRITAgentMessageDetails.messages_for_other_readers(messages)
            details = [detail.for_other_readers() for detail in details]
        if after_sequence is not None:
            details = [detail for detail in details if detail.sequence > after_sequence]
            messages = [message for message in messages if message.sequence > after_sequence]
        return AgentConversationResponse(
            conversation=AgentConversationSummary.model_validate(conversation, from_attributes=True),
            # The pane shows no scores, so none are read.
            messages=await pyrit_messages_to_dto_async(messages, scores=[]),
            message_details=details,
            active_turn=None if turn is None else _active_turn_view(turn, owner=owner),
            interrupted=not running and unanswered[-1:] == [True],
            can_continue=owner,
        )

    async def list_conversations_async(
        self, *, operators: Sequence[str] | None = None, limit: int = 50, cursor: str | None = None
    ) -> AgentConversationListResponse:
        """
        List conversations most recently updated first, each with whether a turn is running or how its last ended.

        Args:
            operators (Sequence[str] | None): Only conversations labeled with one of these operators. None or an
                empty sequence lists every conversation.
            limit (int): The most conversations on the page. Defaults to 50.
            cursor (str | None): The previous page's ``next_cursor``, listed with the same operators.

        Returns:
            AgentConversationListResponse: The page and its pagination.

        Raises:
            ValueError: If the cursor is malformed or was minted for other operators.
        """
        fingerprint = fingerprint_filters(
            filters={"kind": "agent-conversations", "operators": sorted(set(operators or []))}
        )
        after = decode_keyset_cursor(cursor=cursor, fingerprint=fingerprint)
        if cursor is not None and after is None:
            raise ValueError("Invalid agent conversation cursor.")
        # Checked on both sides of the read, so a turn that starts or ends during it isn't taken for a cut-off reply.
        busy = {*self._turns, *self._starting}
        rows = await CentralMemory.get_memory_instance().get_copyrit_agent_conversations_async(
            operators=operators, after=after, limit=limit + 1
        )
        busy |= {*self._turns, *self._starting}
        page, next_cursor = rows[:limit], None
        if len(rows) > limit:
            last = page[-1][0]
            next_cursor = encode_keyset_cursor(
                timestamp=last.updated_at, identifier=str(last.id), fingerprint=fingerprint
            )
        items = [
            AgentConversationListItem(
                **conversation.model_dump(exclude={"owner_principal"}),
                last_state=await self._last_state_async(
                    conversation_id=conversation.id, last_message=last_message, responding=conversation.id in busy
                ),
            )
            for conversation, last_message in page
        ]
        pagination = PaginationInfo(
            limit=limit, has_more=next_cursor is not None, next_cursor=next_cursor, prev_cursor=cursor
        )
        return AgentConversationListResponse(items=items, pagination=pagination)

    def _get_agent_target(self, *, text: str, target_registry_name: str) -> PromptTarget:
        if not text.strip():
            raise ValueError("The message must not be blank.")
        target = TargetRegistry.get_registry_singleton().instances.get(target_registry_name)
        if target is None:
            raise ValueError(f"Target '{target_registry_name}' isn't registered.")
        reason = AgentTargetService.get_exclusion_reason(target=target)
        if reason is not None:
            raise ValueError(f"Target '{target_registry_name}' can't act as the agent. {reason}")
        return target

    def _reserve_turn(self, *, conversation_id: uuid.UUID) -> None:
        if conversation_id in self._turns or conversation_id in self._starting:
            raise AgentTurnActiveError(f"Agent conversation {conversation_id} already has an active turn.")
        if conversation_id in self._starting_scans:
            raise AgentTurnActiveError(f"Agent conversation {conversation_id} is starting a scan.")
        self._starting.add(conversation_id)

    @staticmethod
    async def _startable_proposal_async(*, conversation_id: uuid.UUID, proposal_id: str) -> CoPyRITScanProposal:
        details = CoPyRITAgentMessageDetails.describe(await _read_messages_async(conversation_id=conversation_id))
        proposal = next(
            (proposal for detail in details for proposal in detail.proposals if proposal.id == proposal_id), None
        )
        if proposal is None:
            raise LookupError(f"Proposal {proposal_id} not found in agent conversation {conversation_id}")
        records = [
            detail.proposal_start
            for detail in details
            if detail.proposal_start is not None and detail.proposal_start.proposal_id == proposal_id
        ]
        if records and records[-1].status == "started":
            raise AgentProposalStartedError(
                f"Proposal {proposal_id} already started scan {records[-1].scenario_result_id}."
            )
        if records and records[-1].status == "starting":
            raise AgentProposalStartedError(
                f"Proposal {proposal_id} may have started a scan whose ID wasn't recorded. Check Scan history."
            )
        return proposal

    @staticmethod
    async def _start_recorded_async(
        *,
        conversation_id: uuid.UUID,
        proposal_id: str,
        request: Mapping[str, Any],
        toolset: RestToolset,
        authorization: str | None,
    ) -> CoPyRITProposalStart:
        try:
            await _record_start_async(
                conversation_id=conversation_id, start=CoPyRITProposalStart(proposal_id=proposal_id, status="starting")
            )
        except Exception as error:
            logger.exception("Recording a start of proposal %s failed", proposal_id)
            raise AgentScanStartError(
                status_code=503, detail="The start couldn't be recorded, so no scan was started. Try again."
            ) from error
        try:
            scan_id = await _call_scenario_run_route_async(
                toolset=toolset, request=request, authorization=authorization
            )
        except AgentScanStartError as error:
            if error.status_code >= 500:
                # The route may have failed after the scan was queued, so the start stays unfinished.
                raise AgentScanStartNotRecordedError(
                    f"The scan start failed with status {error.status_code}, and the scan may have started. "
                    "Check Scan history."
                ) from error
            # The route refused the start, so no scan started and the proposal can be started again.
            refused = CoPyRITProposalStart(proposal_id=proposal_id, status="refused", detail=error.detail)
            await _record_start_async(conversation_id=conversation_id, start=refused)
            raise
        if scan_id is None:
            raise AgentScanStartNotRecordedError("A scan started, but its ID couldn't be read. Check Scan history.")
        started = CoPyRITProposalStart(proposal_id=proposal_id, status="started", scenario_result_id=scan_id)
        try:
            await _record_start_async(conversation_id=conversation_id, start=started)
        except Exception as error:
            raise AgentScanStartNotRecordedError(
                f"Scan {scan_id} started, but the conversation couldn't record it. Check Scan history."
            ) from error
        return started

    @asynccontextmanager
    async def _turn_copy_async(
        self, *, target: PromptTarget, tools: AgentToolProvider
    ) -> AsyncGenerator[PromptTarget, None]:
        # Built before the operator's message is saved, so a target that can't be copied saves nothing.
        turn_target = await construct_component_async(
            AgentTargetService.copy_for_turn, target=target, tool_providers=[tools]
        )
        try:
            yield turn_target
        except BaseException:
            # The turn didn't start, so its end won't release the copy.
            try:
                await release_component_async(turn_target)
            except Exception:
                # Why the turn didn't start matters more than a copy whose clients can't be closed.
                logger.exception("Releasing an agent turn's target copy failed")
            raise

    def _run(
        self,
        *,
        conversation_id: uuid.UUID,
        target_registry_name: str,
        target: PromptTarget,
        turn_target: PromptTarget,
        question: Message,
        history: list[Message],
    ) -> uuid.UUID:
        system_prompt = make_agent_system_prompt(target_name=target_registry_name, target=target)
        turn = ActiveAgentTurn(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            target_registry_name=target_registry_name,
            context=ProvidedHistorySendContext(
                conversation_id=str(conversation_id),
                history=self._turn_history(
                    conversation_id=str(conversation_id),
                    history=history,
                    question=question,
                    system_prompt=system_prompt,
                ),
            ),
            target=turn_target,
        )
        # Both tasks exist before the turn is listed, so Stop always has a model call to cancel.
        turn.reply = asyncio.create_task(self._send_async(turn=turn, question=question))
        turn.task = asyncio.create_task(self._finish_turn_async(turn=turn))
        self._turns[conversation_id] = turn
        return turn.id

    async def _cancel_turns_async(self, *, turns: list[ActiveAgentTurn], outcome: CoPyRITAgentTurnOutcome) -> None:
        # A turn already being cancelled keeps its first outcome; only its first caller reports a failed save.
        owned = [turn for turn in turns if turn.cancelled_as is None]
        for turn in owned:
            turn.cancelled_as = outcome
            turn.reply.cancel()
        if turns:
            # Waiting never cancels the turns, so they save their records even if this caller is cancelled.
            await asyncio.wait([turn.task for turn in turns])
        results = [turn.task.exception() for turn in owned if not turn.task.cancelled()]
        errors = [error for error in results if isinstance(error, Exception)]
        if errors:
            cause = errors[0] if len(errors) == 1 else ExceptionGroup("Saving agent turn ends failed.", errors)
            raise AgentTurnEndNotSavedError(f"A turn ended, but its record couldn't be saved: {cause}") from cause

    def _turn_history(
        self, *, conversation_id: str, history: Sequence[Message], question: Message, system_prompt: str
    ) -> list[Message]:
        # The turn's saved history. A question that got no reply is kept, followed by a note saying why, as
        # the operator sees it. A question sent with a page reference follows a note naming the page.
        system = MessagePiece(role="system", conversation_id=conversation_id, original_value=system_prompt)
        replayed = _without_reasoning(
            filter_non_replayable_messages(
                messages=CoPyRITAgentTurnEnd.history_with_notes(conversation_id=conversation_id, history=history)
            )
        )
        with_page_notes = [
            sent
            for message in replayed
            for sent in (*_page_notes(conversation_id=conversation_id, message=message), message)
        ]
        # The target sends this turn's question after the history, so its page note ends the history.
        question_notes = _page_notes(conversation_id=conversation_id, message=question)
        return [system.to_message(), *with_page_notes, *question_notes]

    async def _send_async(self, *, turn: ActiveAgentTurn, question: Message) -> list[Message]:
        async with asyncio.timeout(self.TURN_TIME_LIMIT_SECONDS) as time_limit:
            turn.time_limit = time_limit
            return await turn.target.send_prompt_async(message=question, send_context=turn.context)

    async def _finish_turn_async(self, *, turn: ActiveAgentTurn) -> None:
        await asyncio.wait([turn.reply])
        try:
            if turn.reply.cancelled():
                outcome = turn.cancelled_as or CoPyRITAgentTurnOutcome.INTERRUPTED
                await self._save_turn_end_async(turn=turn, outcome=outcome, text=self.CANCELLED_TEXT[outcome])
            elif isinstance(error := turn.reply.exception(), Exception):
                timed_out = turn.time_limit is not None and turn.time_limit.expired()
                text = self.TIME_LIMIT_TEXT if timed_out else _describe_error(error)
                await self._save_failure_async(turn=turn, error=error, text=text)
            else:
                await self._save_reply_async(turn=turn, messages=turn.reply.result())
        finally:
            try:
                await release_component_async(turn.target)
            except Exception:
                # The reply, or why it ended, still counts when the copy's clients can't be closed.
                logger.exception("Releasing an agent turn's target copy failed")
            finally:
                # Removed once saving the record finishes or fails; a turn whose record wasn't saved reads as
                # interrupted.
                del self._turns[turn.conversation_id]

    async def _save_reply_async(self, *, turn: ActiveAgentTurn, messages: list[Message]) -> None:
        try:
            await _save_messages_async(
                conversation_id=turn.conversation_id,
                messages=self._with_tool_loop_stop_as_turn_end(turn=turn, messages=messages),
            )
        except Exception as error:
            logger.error("Agent turn %s in conversation %s failed", turn.id, turn.conversation_id, exc_info=error)
            # Part of the reply, its tool rounds included, may be saved already, so only the turn end follows.
            turn_end = self._turn_end(turn=turn, outcome=CoPyRITAgentTurnOutcome.FAILED, text=_describe_error(error))
            await _save_messages_async(conversation_id=turn.conversation_id, messages=[turn_end])

    async def _save_failure_async(self, *, turn: ActiveAgentTurn, error: BaseException, text: str) -> None:
        # Logged before saving, so the cause is kept even when the turn end can't be saved.
        logger.error("Agent turn %s in conversation %s failed", turn.id, turn.conversation_id, exc_info=error)
        await self._save_turn_end_async(turn=turn, outcome=CoPyRITAgentTurnOutcome.FAILED, text=text)

    async def _save_turn_end_async(self, *, turn: ActiveAgentTurn, outcome: CoPyRITAgentTurnOutcome, text: str) -> None:
        # The tool rounds that finished before the turn ended come first, so the reader and the next turn keep them.
        await _save_messages_async(
            conversation_id=turn.conversation_id,
            messages=[*turn.context.tool_round_messages, self._turn_end(turn=turn, outcome=outcome, text=text)],
        )

    @staticmethod
    def _turn_end(*, turn: ActiveAgentTurn, outcome: CoPyRITAgentTurnOutcome, text: str) -> Message:
        return CoPyRITAgentTurnEnd(outcome=outcome).build_message(conversation_id=str(turn.conversation_id), text=text)

    def _with_tool_loop_stop_as_turn_end(self, *, turn: ActiveAgentTurn, messages: list[Message]) -> list[Message]:
        # The loop's error response is replaced, so the turn reads as failed and its text is readable.
        stop = ToolLoopStop.from_metadata(metadata=messages[-1].get_piece().prompt_metadata) if messages else None
        if stop is None:
            return messages
        text = f"{self.TOOL_LOOP_STOP_TEXT[stop.reason]} {messages[-1].get_piece().converted_value}"
        return [*messages[:-1], self._turn_end(turn=turn, outcome=CoPyRITAgentTurnOutcome.FAILED, text=text)]

    @staticmethod
    async def _get_owned_conversation_async(
        *, conversation_id: uuid.UUID, owner_principal: str | None
    ) -> CoPyRITAgentConversation:
        conversation = await CentralMemory.get_memory_instance().get_copyrit_agent_conversation_async(
            conversation_id=conversation_id
        )
        if conversation is None:
            raise LookupError(f"Agent conversation {conversation_id} not found")
        # The registry's rule for private entries: the caller principal must match the owner's.
        if conversation.owner_principal != owner_principal:
            raise PermissionError(
                "Only the operator who started this agent conversation can continue it, stop it, or start its scans."
            )
        return conversation

    @staticmethod
    async def _last_state_async(
        *, conversation_id: uuid.UUID, last_message: Message | None, responding: bool
    ) -> Literal["responding"] | CoPyRITAgentTurnOutcome | None:
        if responding:
            return "responding"
        if last_message is not None and CoPyRITProposalStart.is_record(last_message):
            # A start record comes after the last turn, which only the earlier messages show.
            return CoPyRITAgentMessageDetails.last_outcome(await _read_messages_async(conversation_id=conversation_id))
        return CoPyRITAgentMessageDetails.last_outcome([] if last_message is None else [last_message])


@lru_cache(maxsize=1)
def get_agent_service() -> AgentService:
    """Return this worker's owner of active agent turns."""
    return AgentService()
