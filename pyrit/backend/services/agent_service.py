# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Agent turns through a target's own tool loop.

Each turn sends the operator's message through a copy of the turn's agent target whose tools are
this backend's read-only REST tools, called in-process with the caller's sign-in, and local proposals
that only the conversation owner can approve or dismiss, between turns. The service saves each
message in PyRIT memory, as a conversation outside any attack, and a send context supplies the
saved history, so a conversation can change agent targets between turns. Approvals are stored apart
from the messages. Turns run as background tasks, one per conversation at a time.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import lru_cache, partial
from typing import ClassVar

from pyrit.backend.mappers import pyrit_messages_to_dto_async
from pyrit.backend.models import PaginationInfo
from pyrit.backend.models.agent import (
    ActiveAgentDecisionView,
    ActiveAgentTurnView,
    AgentCallView,
    AgentConversationListItem,
    AgentConversationListResponse,
    AgentConversationResponse,
    AgentConversationSummary,
)
from pyrit.backend.rest_tools import RestToolset
from pyrit.backend.services.agent_approval import AgentApprovalService, AgentProposalConflictError
from pyrit.backend.services.agent_lease import hold_agent_lease_async
from pyrit.backend.services.agent_targets import AgentTargetService
from pyrit.backend.services.agent_tools import AgentRestToolset, AgentToolProvider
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
    Message,
    MessagePiece,
    SeedPrompt,
    TargetIdentifier,
    ToolLoopStop,
    ToolLoopStopReason,
)
from pyrit.models.agent_approval import CoPyRITPendingCall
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


async def _read_messages_async(*, conversation_id: uuid.UUID) -> list[Message]:
    memory = CentralMemory.get_memory_instance()
    return list(await memory.get_conversation_messages_async(conversation_id=str(conversation_id)))


async def _save_messages_async(
    *, conversation_id: uuid.UUID, messages: Sequence[Message], tools: AgentToolProvider | None = None
) -> None:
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
            batch = messages[start : index + 1]
            calls = tools.calls_for_round(conversation_id=conversation_id, messages=batch) if tools else {}
            if calls:
                await memory.add_copyrit_agent_round_async(messages=batch, calls_by_piece=calls)
            else:
                await memory.add_messages_to_memory_async(messages=batch)
        start = index + 1


def _page_notes(*, conversation_id: str, message: Message) -> list[Message]:
    context = CoPyRITAgentMessageContext.from_message(message)
    return [] if context is None else context.page_notes(conversation_id=conversation_id)


def _decision_notes(
    *, conversation_id: str, calls: Sequence[CoPyRITPendingCall]
) -> list[tuple[datetime | None, Message]]:
    # Each decided call's current outcome, with when it was decided, oldest first. A replaced proposal dates from its
    # replacement.
    proposed = {call.id: call.created_at for call in calls}
    notes: list[tuple[datetime | None, Message]] = []
    for call in calls:
        if call.status == "pending":
            continue
        outcome = f"superseded by {call.superseded_by}" if call.superseded_by else call.status
        if call.result and call.result.get("scenario_result_id"):
            outcome += f" scan {call.result['scenario_result_id']}"
        if call.status == "failed" and call.detail:
            outcome += f": {call.detail}"
        decided = proposed.get(call.superseded_by) if call.superseded_by else call.decided_at
        note = MessagePiece(
            role="user",
            conversation_id=conversation_id,
            original_value=f"[Co-PyRIT: proposal {call.id} ({call.operation}): {outcome}.]",
        ).to_message()
        notes.append((decided, note))
    return sorted(notes, key=lambda note: (note[0] is None, note[0] or datetime.min.replace(tzinfo=UTC)))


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


@dataclass
class ActiveAgentTurn:
    """A turn that is still running."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    target_registry_name: str
    tools: AgentToolProvider
    # Supplies the turn's history and keeps each tool round as it finishes.
    context: ProvidedHistorySendContext
    # This turn's copy of its agent target, released when the turn ends.
    target: PromptTarget
    # The model call. Stop and shutdown cancel only this, so the turn's task always saves its record.
    reply: "asyncio.Task[list[Message]]" = field(init=False)
    task: "asyncio.Task[None]" = field(init=False)
    time_limit: asyncio.Timeout | None = None
    cancelled_as: CoPyRITAgentTurnOutcome | None = None
    # Set when another holder took the conversation's lease, so the turn ends without saving anything more.
    lease_lost: bool = False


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
        self._approvals = AgentApprovalService()
        self._active_decisions = 0

    def has_active_work(self) -> bool:
        """
        Return whether a turn or proposal decision is in progress.

        Returns:
            bool: Whether the service still uses the runtime.
        """
        return bool(self._turns or self._starting or self._active_decisions)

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
        toolset: AgentRestToolset,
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
            toolset (AgentRestToolset): The REST operations registered for the agent.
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
        if conversation.id in self._turns or conversation.id in self._starting:
            raise AgentTurnActiveError(f"Agent conversation {conversation.id} already has an active turn.")
        turn_id = uuid.uuid4()
        memory = CentralMemory.get_memory_instance()
        claimed = False
        self._starting.add(conversation.id)
        try:
            if saved:
                claimed = await memory.claim_copyrit_agent_lease_async(
                    conversation_id=conversation.id, holder_id=turn_id
                )
                if not claimed:
                    raise AgentTurnActiveError("This conversation has an active turn or is processing a proposal.")
            history = await _read_messages_async(conversation_id=conversation.id) if saved else []
            calls = await memory.get_copyrit_agent_calls_async(conversation_id=conversation.id) if saved else []
            drafts = calls
            if revises_proposal_id is not None:
                drafts = [call for call in calls if call.id == revises_proposal_id]
                if not drafts:
                    raise LookupError("Approval request not found in this conversation.")
                if not drafts[0].pending:
                    raise AgentProposalConflictError("This proposal is no longer pending.")
            tools = AgentToolProvider(
                toolset=toolset, authorization=authorization, drafts=drafts, operator=conversation.operator
            )
            async with self._turn_copy_async(target=target, tools=tools) as turn_target:
                if saved is None:
                    await memory.add_copyrit_agent_conversation_async(
                        conversation=conversation, first_message=question, turn_id=turn_id
                    )
                    claimed = True
                else:
                    await _save_messages_async(conversation_id=conversation.id, messages=[question])
                self._run(
                    turn_id=turn_id,
                    tools=tools,
                    calls=calls,
                    conversation_id=conversation.id,
                    target_registry_name=target_registry_name,
                    target=target,
                    turn_target=turn_target,
                    question=question,
                    history=history,
                )
        finally:
            self._starting.discard(conversation.id)
            if claimed and conversation.id not in self._turns:
                await memory.release_copyrit_agent_lease_async(conversation_id=conversation.id, holder_id=turn_id)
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

    async def decide_call_async(
        self,
        *,
        conversation_id: uuid.UUID,
        call_id: uuid.UUID,
        owner_principal: str | None,
        dismiss: bool,
        toolset: AgentRestToolset,
        authorization: str | None,
    ) -> AgentCallView:
        """
        Approve or dismiss a stored call as the conversation owner.

        Returns:
            AgentCallView: The owner's updated approval card.
        """
        await self._get_owned_conversation_async(conversation_id=conversation_id, owner_principal=owner_principal)
        self._active_decisions += 1
        try:
            call = await self._approvals.decide_async(
                conversation_id=conversation_id,
                call_id=call_id,
                owner_principal=owner_principal,
                dismiss=dismiss,
                toolset=toolset,
                authorization=authorization,
            )
            return AgentCallView.from_call(call, owner=True)
        finally:
            self._active_decisions -= 1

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

        With ``wait_ms``, an active turn or decision is given that long to finish first; waiting never cancels it.
        Incremental reads include a separate, complete snapshot of the conversation's approval cards.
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
        elif wait_ms:
            calls = await memory.get_copyrit_agent_calls_async(conversation_id=conversation_id)
            if any(call.status == "executing" for call in calls) or await memory.get_copyrit_agent_lease_holder_async(
                conversation_id=conversation_id
            ):
                await asyncio.sleep(wait_ms / 1000)
        # Read before the messages so a turn finishing during the read gets a final poll.
        turn = self._turns.get(conversation_id)
        remote_turn = (
            None if turn else await memory.get_copyrit_agent_lease_holder_async(conversation_id=conversation_id)
        )
        # The whole conversation is read, so the messages before the requested sequence count too.
        messages = await _read_messages_async(conversation_id=conversation_id)
        # Checked again after: a start saves the operator's message before its turn is listed or holds the lease.
        turn = turn or self._turns.get(conversation_id)
        if turn is None and remote_turn is None:
            remote_turn = await memory.get_copyrit_agent_lease_holder_async(conversation_id=conversation_id)
        calls = await memory.get_copyrit_agent_calls_async(conversation_id=conversation_id)
        if remote_turn in {call.id for call in calls}:
            # An approved call holds the lease, which the active decision reports instead.
            remote_turn = None
        executing = next((call for call in calls if call.status == "executing"), None)
        running = turn is not None or remote_turn is not None or conversation_id in self._starting
        interrupted = not running and any(CoPyRITAgentMessageDetails.unanswered(messages[-1:]))
        details = CoPyRITAgentMessageDetails.describe(messages)
        active_turn = _active_turn_view(turn) if turn else None
        if not turn and remote_turn and conversation_id not in self._starting:
            target = next(
                (detail.target_registry_name for detail in reversed(details) if detail.target_registry_name), ""
            )
            active_turn = ActiveAgentTurnView(id=remote_turn, target_registry_name=target, lookups=[])
        owner = conversation.owner_principal == caller_principal
        if not owner:
            # Tool results came back as the owner's, so they can name the owner's private registry entries.
            messages = CoPyRITAgentMessageDetails.messages_for_other_readers(messages)
        if after_sequence is not None:
            details = [detail for detail in details if detail.sequence > after_sequence]
            messages = [message for message in messages if message.sequence > after_sequence]
        return AgentConversationResponse(
            conversation=AgentConversationSummary.model_validate(conversation, from_attributes=True),
            # The pane shows no scores, so none are read.
            messages=await pyrit_messages_to_dto_async(messages, scores=[]),
            message_details=details,
            pending_calls=[AgentCallView.from_call(call, owner=owner) for call in calls],
            active_turn=active_turn,
            active_decision=ActiveAgentDecisionView(
                proposal_id=executing.id, action="start" if executing.operation == AgentRestToolset.SCAN else "execute"
            )
            if executing
            else None,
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
                last_state="responding"
                if conversation.id in busy
                else CoPyRITAgentMessageDetails.last_outcome([] if last_message is None else [last_message]),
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
        turn_id: uuid.UUID,
        tools: AgentToolProvider,
        calls: Sequence[CoPyRITPendingCall],
        conversation_id: uuid.UUID,
        target_registry_name: str,
        target: PromptTarget,
        turn_target: PromptTarget,
        question: Message,
        history: list[Message],
    ) -> None:
        system_prompt = make_agent_system_prompt(target_name=target_registry_name, target=target)
        turn = ActiveAgentTurn(
            id=turn_id,
            tools=tools,
            conversation_id=conversation_id,
            target_registry_name=target_registry_name,
            context=ProvidedHistorySendContext(
                conversation_id=str(conversation_id),
                history=self._turn_history(
                    conversation_id=str(conversation_id),
                    history=history,
                    calls=calls,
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
        self,
        *,
        conversation_id: str,
        history: Sequence[Message],
        question: Message,
        system_prompt: str,
        calls: Sequence[CoPyRITPendingCall],
    ) -> list[Message]:
        # The turn's saved history. A question that got no reply is kept, followed by a note saying why, as
        # the operator sees it. A question sent with a page reference follows a note naming the page.
        system = MessagePiece(role="system", conversation_id=conversation_id, original_value=system_prompt)
        replayed = filter_non_replayable_messages(
            messages=CoPyRITAgentTurnEnd.history_with_notes(conversation_id=conversation_id, history=history)
        )
        # Decisions are stored separately. Each outcome goes before the first message the operator sent after it,
        # so a later turn doesn't read an old decision as new. The model never gets an execution capability.
        notes = _decision_notes(conversation_id=conversation_id, calls=calls)
        sent: list[Message] = []
        for message in replayed:
            context = CoPyRITAgentMessageContext.from_message(message)
            if context is not None:
                asked = message.get_piece().timestamp
                sent.extend(note for decided, note in notes if decided is not None and decided < asked)
                notes = [(decided, note) for decided, note in notes if decided is None or decided >= asked]
                sent.extend(context.page_notes(conversation_id=conversation_id))
            sent.append(message)
        sent.extend(note for _, note in notes)
        # The target sends this turn's question after the history, so its page note ends the history.
        question_notes = _page_notes(conversation_id=conversation_id, message=question)
        return [system.to_message(), *sent, *question_notes]

    async def _send_async(self, *, turn: ActiveAgentTurn, question: Message) -> list[Message]:
        async with asyncio.timeout(self.TURN_TIME_LIMIT_SECONDS) as time_limit:
            turn.time_limit = time_limit
            return await turn.target.send_prompt_async(message=question, send_context=turn.context)

    async def _finish_turn_async(self, *, turn: ActiveAgentTurn) -> None:
        # The lease is renewed until the turn's record is saved and its lease released.
        async with hold_agent_lease_async(
            conversation_id=turn.conversation_id, holder_id=turn.id, on_lost=partial(self._abandon_turn, turn)
        ):
            await self._end_turn_async(turn=turn)

    @staticmethod
    def _abandon_turn(turn: ActiveAgentTurn) -> None:
        # Another worker may run the conversation's next turn, so this one stops and saves nothing more, as if its
        # worker had crashed. Its question reads as interrupted.
        turn.lease_lost = True
        turn.reply.cancel()

    async def _end_turn_async(self, *, turn: ActiveAgentTurn) -> None:
        await asyncio.wait([turn.reply])
        try:
            if turn.lease_lost:
                logger.warning("Agent turn %s lost its lease in conversation %s", turn.id, turn.conversation_id)
            elif turn.reply.cancelled():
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
                try:
                    await CentralMemory.get_memory_instance().release_copyrit_agent_lease_async(
                        conversation_id=turn.conversation_id, holder_id=turn.id
                    )
                finally:
                    del self._turns[turn.conversation_id]

    async def _save_reply_async(self, *, turn: ActiveAgentTurn, messages: list[Message]) -> None:
        try:
            await _save_messages_async(
                conversation_id=turn.conversation_id,
                tools=turn.tools,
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
            tools=turn.tools,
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


@lru_cache(maxsize=1)
def get_agent_service() -> AgentService:
    """Return this worker's owner of active agent turns."""
    return AgentService()
