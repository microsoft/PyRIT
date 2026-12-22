# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Agent turns through a target's own tool loop.

Each turn uses read-only REST tools and local proposals. Only the conversation owner can act on a
proposal, between turns. Messages and decisions live in the same conversation outside any attack.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache, partial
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
from pyrit.backend.rest_tools import RestToolset, json_object
from pyrit.backend.services.agent_findings import save_finding_async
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
    CoPyRITFindingProposal,
    CoPyRITFindingValues,
    CoPyRITPageReference,
    CoPyRITProposalDecision,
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
_SYSTEM_PROMPT_TEMPLATE = SeedPrompt.from_yaml_file(EXECUTOR_SEED_PROMPT_PATH / "agent" / "system_prompt.yaml")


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
    return _SYSTEM_PROMPT_TEMPLATE.render_template_value(runs_on=runs_on, tool_guide=RestToolset.guide(read_only=True))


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


async def _read_messages_async(*, conversation_id: uuid.UUID) -> list[Message]:
    memory = CentralMemory.get_memory_instance()
    return list(await memory.get_conversation_messages_async(conversation_id=str(conversation_id)))


async def _save_messages_async(*, conversation_id: uuid.UUID, messages: Sequence[Message]) -> None:
    memory = CentralMemory.get_memory_instance()
    # Updated first, so a failure there can't follow a fully saved reply as its turn's failure.
    await memory.mark_copyrit_agent_conversation_updated_async(conversation_id=conversation_id)
    # A tool round is one assistant message followed by all its tool results. Commit them together
    # so a reader never advances past a call before its results are available.
    start = 0
    for index, message in enumerate(messages):
        if index + 1 < len(messages) and messages[index + 1].api_role == "tool":
            continue
        if start == index:
            await memory.add_message_to_memory_async(request=message)
        else:
            await memory.add_messages_to_memory_async(messages=messages[start : index + 1])
        start = index + 1


def _page_notes(*, conversation_id: str, message: Message) -> list[Message]:
    context = CoPyRITAgentMessageContext.from_message(message)
    return [] if context is None else context.page_notes(conversation_id=conversation_id)


async def _release_turn_target_async(target: PromptTarget) -> None:
    try:
        await release_component_async(target)
    except Exception:
        # How the turn started or ended matters more than a copy whose clients can't be closed.
        logger.exception("Releasing an agent turn's target copy failed")


class AgentTurnActiveError(RuntimeError):
    """The conversation already has an active turn or proposal decision in progress."""


class AgentTurnEndNotSavedError(RuntimeError):
    """A stopped or interrupted turn ended, but its reply or turn end couldn't be saved."""


class AgentProposalConflictError(RuntimeError):
    """The selected proposal can no longer accept this decision."""


class AgentProposalStartedError(AgentProposalConflictError):
    """The proposal already started a scan, or may have."""


class AgentScanStartError(RuntimeError):
    """The scan start the operator asked for was refused, so no scan started."""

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


async def _record_decision_async(
    *, conversation_id: uuid.UUID, decision: CoPyRITProposalStart | CoPyRITProposalDecision
) -> None:
    await _save_messages_async(
        conversation_id=conversation_id, messages=[decision.build_message(conversation_id=str(conversation_id))]
    )


async def _record_refusal_async(*, conversation_id: uuid.UUID, proposal_id: str, refusal: AgentScanStartError) -> None:
    start = CoPyRITProposalStart(proposal_id=proposal_id, status="refused", detail=refusal.detail)
    try:
        await _record_decision_async(conversation_id=conversation_id, decision=start)
    except Exception as error:
        logger.exception("Recording a refused start of proposal %s failed", proposal_id)
        raise AgentScanStartError(
            status_code=refusal.status_code,
            detail=(
                f"{refusal.detail} No scan was started. The refusal couldn't be recorded, so ask the agent to "
                "propose the scan again."
            ),
        ) from error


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


def _active_turn_view(turn: ActiveAgentTurn) -> ActiveAgentTurnView:
    details = CoPyRITAgentMessageDetails.describe(turn.context.tool_round_messages)
    return ActiveAgentTurnView(
        id=turn.id,
        target_registry_name=turn.target_registry_name,
        lookups=[lookup for detail in details for lookup in detail.lookups],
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
        self._deciding: set[uuid.UUID] = set()

    def has_active_work(self) -> bool:
        """
        Return whether a turn or proposal decision is in progress.

        Returns:
            bool: Whether the service still uses the runtime.
        """
        return bool(self._turns or self._starting or self._deciding)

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
        revises_proposal_id: uuid.UUID | None = None,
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
            revises_proposal_id (uuid.UUID | None): The pending proposal selected by the owner.

        Returns:
            tuple[CoPyRITAgentConversation, uuid.UUID]: The conversation and the turn's ID.

        Raises:
            LookupError: If the conversation does not exist.
            PermissionError: If another operator owns the conversation.
            ValueError: If the message is blank, or the target can't act as the agent or be copied for the turn.
            AgentTurnActiveError: If the conversation already has an active turn.
        """
        if revises_proposal_id is not None and conversation_id is None:
            raise ValueError("Choose a proposal in an existing conversation.")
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
            target_registry_name=target_registry_name,
            page_reference=page_reference,
            revises_proposal_id=revises_proposal_id,
        ).build_message(conversation_id=str(conversation.id), text=text)
        self._require_idle(conversation.id)
        self._starting.add(conversation.id)
        try:
            history = await _read_messages_async(conversation_id=conversation.id) if saved else []
            details = CoPyRITAgentMessageDetails.describe(history)
            if revises_proposal_id is not None:
                selected = self._pending_proposal(details=details, proposal_id=str(revises_proposal_id))
                drafts = [selected] if isinstance(selected, CoPyRITFindingProposal) else []
            else:
                drafts = [draft for detail in details for draft in detail.finding_proposals if draft.pending]
            tools = AgentToolProvider(toolset=toolset, authorization=authorization, finding_drafts=drafts)
            async with self._turn_copy_async(target=target, tools=tools) as turn_target:
                memory = CentralMemory.get_memory_instance()
                if saved is None:
                    await memory.add_copyrit_agent_conversation_async(conversation=conversation, first_message=question)
                else:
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
        left out when the conversation has none, and a new scan loads its datasets in the background, as the
        Scenarios page starts one.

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
                recorded before it was sent.
            AgentScanStartNotRecordedError: If a scan may have started: the scan route failed with a server error,
                or the scan's ID couldn't be read or recorded.
        """
        async with self._owned_proposal_async(
            conversation_id=conversation_id, proposal_id=proposal_id, owner_principal=owner_principal
        ) as (conversation, proposal):
            if not isinstance(proposal, CoPyRITScanProposal):
                raise AgentProposalConflictError("Only a scan proposal can be started.")
            request = _with_operator_label(proposal.request, operator=conversation.operator)
            # Saved before its datasets load, a new scan reports a failed fetch itself instead of failing Start.
            if not request.get("scenario_result_id"):
                request["prepare_in_background"] = True
            return await self._start_recorded_async(
                conversation_id=conversation_id,
                proposal_id=proposal.id,
                request=request,
                toolset=toolset,
                authorization=authorization,
            )

    async def decide_proposal_async(
        self,
        *,
        conversation_id: uuid.UUID,
        proposal_id: str,
        owner_principal: str | None,
        action: Literal["dismiss", "save"],
        values: CoPyRITFindingValues | None = None,
    ) -> CoPyRITProposalDecision:
        """
        Dismiss a pending proposal or save the owner's reviewed finding values.

        Returns:
            CoPyRITProposalDecision: The decision saved with the conversation.
        """
        async with self._owned_proposal_async(
            conversation_id=conversation_id, proposal_id=proposal_id, owner_principal=owner_principal
        ) as (_, proposal):
            if action == "dismiss":
                decision = CoPyRITProposalDecision(proposal_id=proposal_id, status="dismissed")
            else:
                if not isinstance(proposal, CoPyRITFindingProposal):
                    raise AgentProposalConflictError("Only a finding proposal can be saved.")
                # A crash after the write must not make a second approval look safe.
                saving = CoPyRITProposalDecision(proposal_id=proposal_id, status="saving")
                await _record_decision_async(conversation_id=conversation_id, decision=saving)
                try:
                    decision = await save_finding_async(proposal=proposal, values=values)
                except (ValueError, LookupError):
                    refused = CoPyRITProposalDecision(proposal_id=proposal_id, status="refused")
                    await _record_decision_async(conversation_id=conversation_id, decision=refused)
                    raise
            await _record_decision_async(conversation_id=conversation_id, decision=decision)
            return decision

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
        A later decision or revision can update an earlier proposal, so incremental reads include its details.
        A reader other than the owner gets the view
        ``CoPyRITAgentMessageDetails.messages_for_other_readers`` describes.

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
        last_turn_message = next(
            (message for message in reversed(messages) if not CoPyRITAgentMessageDetails.is_decision(message)), None
        )
        interrupted = (
            not running
            and last_turn_message is not None
            and CoPyRITAgentMessageDetails.unanswered([last_turn_message])[0]
        )
        details = CoPyRITAgentMessageDetails.describe(messages)
        owner = conversation.owner_principal == caller_principal
        if not owner:
            # Tool results came back as the owner's, so they can name the owner's private registry entries.
            messages = CoPyRITAgentMessageDetails.messages_for_other_readers(messages)
            details = [detail.for_other_readers() for detail in details]
        if after_sequence is not None:
            details = [
                detail
                for detail in details
                if detail.sequence > after_sequence or detail.proposals or detail.finding_proposals
            ]
            messages = [message for message in messages if message.sequence > after_sequence]
        return AgentConversationResponse(
            conversation=AgentConversationSummary.model_validate(conversation, from_attributes=True),
            # The pane shows no scores, so none are read.
            messages=await pyrit_messages_to_dto_async(messages, scores=[]),
            message_details=details,
            active_turn=None if turn is None else _active_turn_view(turn),
            interrupted=interrupted,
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

    def _require_idle(self, conversation_id: uuid.UUID) -> None:
        if conversation_id in self._turns or conversation_id in self._starting:
            raise AgentTurnActiveError(f"Agent conversation {conversation_id} already has an active turn.")
        if conversation_id in self._deciding:
            raise AgentTurnActiveError(f"Agent conversation {conversation_id} is processing a proposal.")

    @asynccontextmanager
    async def _owned_proposal_async(
        self, *, conversation_id: uuid.UUID, proposal_id: str, owner_principal: str | None
    ) -> AsyncGenerator[tuple[CoPyRITAgentConversation, CoPyRITScanProposal | CoPyRITFindingProposal], None]:
        conversation = await self._get_owned_conversation_async(
            conversation_id=conversation_id, owner_principal=owner_principal
        )
        self._require_idle(conversation_id)
        self._deciding.add(conversation_id)
        try:
            messages = await _read_messages_async(conversation_id=conversation_id)
            details = CoPyRITAgentMessageDetails.describe(messages)
            yield conversation, self._pending_proposal(details=details, proposal_id=proposal_id)
        finally:
            self._deciding.discard(conversation_id)

    @staticmethod
    def _pending_proposal(
        *, details: Sequence[CoPyRITAgentMessageDetails], proposal_id: str
    ) -> CoPyRITScanProposal | CoPyRITFindingProposal:
        proposal = next(
            (
                item
                for detail in details
                for item in (*detail.proposals, *detail.finding_proposals)
                if item.id == proposal_id
            ),
            None,
        )
        if proposal is None:
            raise LookupError(f"Proposal {proposal_id} not found in this conversation.")
        if proposal.superseded_by is not None:
            raise AgentProposalConflictError("A newer proposal replaces this one. Review the new proposal instead.")
        if proposal.decision is not None and proposal.decision.status != "refused":
            raise AgentProposalConflictError("This proposal is no longer pending. Check its recorded status.")
        if isinstance(proposal, CoPyRITFindingProposal):
            return proposal
        if proposal.start is not None and proposal.start.status == "started":
            raise AgentProposalStartedError(
                f"Proposal {proposal_id} already started scan {proposal.start.scenario_result_id}."
            )
        if proposal.start is not None and proposal.start.status == "starting":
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
            await _record_decision_async(
                conversation_id=conversation_id,
                decision=CoPyRITProposalStart(proposal_id=proposal_id, status="starting"),
            )
        except Exception as error:
            logger.exception("Recording a start of proposal %s failed", proposal_id)
            raise AgentScanStartError(
                status_code=503, detail="The start couldn't be recorded, so no scan was started. Try again."
            ) from error
        text, failed = await toolset.call_async(
            name=CoPyRITScanProposal.TOOL_NAME,
            arguments={"body": request, RestToolset.RESPONSE_FIELDS: ["scenario_result_id"]},
            authorization=authorization,
        )
        if failed:
            status_code, detail = RestToolset.read_failure(text)
            if status_code >= 500:
                # The route may have failed after the scan was queued, so the start stays unfinished.
                raise AgentScanStartNotRecordedError(
                    f"The scan start failed with status {status_code}, and the scan may have started. "
                    f"Check Scan history. The scan route said: {detail}"
                )
            # The route refused the start, so no scan started; once the refusal is recorded, the proposal can be
            # started again.
            refusal = AgentScanStartError(status_code=status_code, detail=detail)
            await _record_refusal_async(conversation_id=conversation_id, proposal_id=proposal_id, refusal=refusal)
            raise refusal
        scan_id = json_object(text).get("scenario_result_id")
        if not isinstance(scan_id, str):
            raise AgentScanStartNotRecordedError("A scan started, but its ID couldn't be read. Check Scan history.")
        started = CoPyRITProposalStart(proposal_id=proposal_id, status="started", scenario_result_id=scan_id)
        try:
            await _record_decision_async(conversation_id=conversation_id, decision=started)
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
            await _release_turn_target_async(turn_target)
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
        turn.task.add_done_callback(partial(self._log_unreported_failure, turn=turn))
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
        replayed = filter_non_replayable_messages(
            messages=CoPyRITAgentTurnEnd.history_with_notes(conversation_id=conversation_id, history=history)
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
                # Logged before saving, so the cause is kept even when the turn end can't be saved.
                logger.error("Agent turn %s in conversation %s failed", turn.id, turn.conversation_id, exc_info=error)
                await self._save_turn_end_async(turn=turn, outcome=CoPyRITAgentTurnOutcome.FAILED, text=text)
            else:
                await self._save_reply_async(turn=turn, messages=turn.reply.result())
        finally:
            try:
                await _release_turn_target_async(turn.target)
            finally:
                # Once inactive, a question or tool round without a final reply or turn end reads as interrupted.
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

    async def _save_turn_end_async(self, *, turn: ActiveAgentTurn, outcome: CoPyRITAgentTurnOutcome, text: str) -> None:
        # The tool rounds that finished before the turn ended come first, so the reader and the next turn keep them.
        await _save_messages_async(
            conversation_id=turn.conversation_id,
            messages=[*turn.context.tool_round_messages, self._turn_end(turn=turn, outcome=outcome, text=text)],
        )

    @staticmethod
    def _turn_end(*, turn: ActiveAgentTurn, outcome: CoPyRITAgentTurnOutcome, text: str) -> Message:
        return CoPyRITAgentTurnEnd(outcome=outcome).build_message(conversation_id=str(turn.conversation_id), text=text)

    @staticmethod
    def _log_unreported_failure(task: "asyncio.Task[None]", *, turn: ActiveAgentTurn) -> None:
        # Stop and shutdown report the failures of the turns they end; no one else reads a turn's task.
        if task.cancelled() or turn.cancelled_as is not None or (error := task.exception()) is None:
            return
        logger.error(
            "Agent turn %s in conversation %s ended, but its record couldn't be saved",
            turn.id,
            turn.conversation_id,
            exc_info=error,
        )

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
                "Only the operator who started this agent conversation can continue it, stop it, or act on proposals."
            )
        return conversation

    @staticmethod
    async def _last_state_async(
        *, conversation_id: uuid.UUID, last_message: Message | None, responding: bool
    ) -> Literal["responding"] | CoPyRITAgentTurnOutcome | None:
        if responding:
            return "responding"
        if last_message is not None and CoPyRITAgentMessageDetails.is_decision(last_message):
            # A decision comes after the last turn, which only the earlier messages show.
            return CoPyRITAgentMessageDetails.last_outcome(await _read_messages_async(conversation_id=conversation_id))
        return CoPyRITAgentMessageDetails.last_outcome([] if last_message is None else [last_message])


@lru_cache(maxsize=1)
def get_agent_service() -> AgentService:
    """Return this worker's owner of active agent turns."""
    return AgentService()
