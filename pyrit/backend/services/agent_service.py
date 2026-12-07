# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Agent turns through a target's own tool loop.

Each turn sends the operator's message through a copy of the turn's agent target whose tools are
this backend's REST tools, called in-process with the caller's sign-in. A send context supplies the
history from the agent tables, so agent conversations never enter PyRIT memory. Turns run as
background tasks, one per conversation at a time.
"""

import asyncio
import logging
import uuid
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import lru_cache
from typing import ClassVar, Literal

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
from pyrit.backend.services.agent_tools import AgentLookupRecorder
from pyrit.backend.services.component_lifecycle import construct_component_async, release_component_async
from pyrit.common.pagination import decode_keyset_cursor, encode_keyset_cursor, fingerprint_filters
from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.memory import CentralMemory
from pyrit.models import (
    AgentConversation,
    AgentMessageDetails,
    AgentOperatorMessage,
    AgentPageReference,
    AgentTurnEnd,
    AgentTurnOutcome,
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


def _scan_sentences(scans: Sequence[str | None], *, started: str, unconfirmed: str) -> list[str]:
    sentences = [started.format(id=scan) for scan in scans if scan is not None]
    return [*sentences, unconfirmed] if None in scans else sentences


class AgentTurnActiveError(RuntimeError):
    """The conversation already has an active turn."""


class AgentTurnEndNotSavedError(RuntimeError):
    """A stopped or interrupted turn ended, but its reply or turn end couldn't be saved."""


@dataclass
class ActiveAgentTurn:
    """A turn that is still running."""

    id: uuid.UUID
    conversation_id: uuid.UUID
    target_registry_name: str
    tools: AgentLookupRecorder
    # This turn's copy of its agent target, released when the turn ends.
    target: PromptTarget
    # The model call. Stop and shutdown cancel only this, so the turn's task always saves its record.
    reply: "asyncio.Task[list[Message]]" = field(init=False)
    task: "asyncio.Task[None]" = field(init=False)
    cancelled_as: AgentTurnOutcome | None = None


def _active_turn_view(turn: ActiveAgentTurn) -> ActiveAgentTurnView:
    return ActiveAgentTurnView(
        id=turn.id, target_registry_name=turn.target_registry_name, lookups=list(turn.tools.lookups)
    )


class AgentService:
    """Runs agent turns through a tool-using copy of each turn's agent target, one active turn per conversation."""

    MAX_TOOL_ROUNDS = 10
    TURN_TIME_LIMIT_SECONDS: float = 300
    TIME_LIMIT_TEXT = f"The reply took longer than {TURN_TIME_LIMIT_SECONDS / 60:g} minutes and was stopped."
    CANCELLED_TEXT = {
        AgentTurnOutcome.STOPPED: "You stopped the reply.",
        AgentTurnOutcome.INTERRUPTED: "The backend stopped before the reply finished.",
    }
    # A reply the target's tool loop ended early is saved as a failed turn end with one of these texts.
    TOOL_LOOP_STOP_TEXT: ClassVar[dict[ToolLoopStopReason, str]] = {
        ToolLoopStopReason.MAX_TOOL_ROUNDS_EXHAUSTED: (
            f"The agent used all {MAX_TOOL_ROUNDS} rounds of lookups without answering, so the reply was stopped."
        ),
        ToolLoopStopReason.INVALID_TOOL_CALLS: (
            "The agent asked for lookups that couldn't be read, so the reply was stopped."
        ),
        ToolLoopStopReason.TOOL_INFRASTRUCTURE_ERROR: "A lookup couldn't run, so the reply was stopped.",
    }
    STARTED_SCAN_TEXT = "Before it ended, the agent started scan {id}."
    UNCONFIRMED_SCAN_TEXT = "Before it ended, the agent may have started a scan; check Scan history."

    def __init__(self) -> None:
        """Initialize the service with no active turns."""
        self._turns: dict[uuid.UUID, ActiveAgentTurn] = {}
        # Conversations whose turn is saving the operator's message; a turn is listed once its task exists.
        self._starting: set[uuid.UUID] = set()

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
        page_reference: AgentPageReference | None = None,
    ) -> tuple[AgentConversation, uuid.UUID]:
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
            page_reference (AgentPageReference | None): The page the operator is viewing, saved with the message.

        Returns:
            tuple[AgentConversation, uuid.UUID]: The conversation and the turn's ID.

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
        conversation = saved or AgentConversation(
            title=make_agent_title(text), operator=operator, owner_principal=owner_principal
        )
        question = AgentOperatorMessage.build_message(
            conversation_id=str(conversation.id),
            text=text,
            target_registry_name=target_registry_name,
            page_reference=page_reference,
        )
        tools = AgentLookupRecorder(toolset=toolset, authorization=authorization, operator=conversation.operator)
        self._reserve_turn(conversation_id=conversation.id)
        try:
            async with self._turn_copy_async(target=target, tools=tools) as turn_target:
                memory = CentralMemory.get_memory_instance()
                if saved is None:
                    history: list[Message] = []
                    await memory.add_agent_conversation_async(conversation=conversation, message=question)
                else:
                    history = await memory.get_agent_messages_async(conversation_id=conversation.id)
                    await memory.add_agent_messages_async(conversation_id=conversation.id, messages=[question])
                turn_id = self._run(
                    conversation_id=conversation.id,
                    target_registry_name=target_registry_name,
                    target=target,
                    turn_target=turn_target,
                    tools=tools,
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
        await self._cancel_turns_async(turns=[turn], outcome=AgentTurnOutcome.STOPPED)

    async def shutdown_async(self) -> None:
        """
        Cancel every active turn's model call and wait for each to be saved as interrupted. Nothing retries.

        Raises:
            AgentTurnEndNotSavedError: If a turn ended but its record couldn't be saved.
        """
        await self._cancel_turns_async(turns=list(self._turns.values()), outcome=AgentTurnOutcome.INTERRUPTED)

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
        A conversation whose last message is the operator's and that has no active turn reads as
        interrupted: its reply was cut off without a saved turn end, as after a crash.

        Args:
            conversation_id (uuid.UUID): The agent conversation.
            caller_principal (str | None): The reader's caller principal. Only the owner's can continue.
            after_sequence (int | None): Return only messages after this sequence, or all when None.
            wait_ms (int): How long to wait for an active turn to end, in milliseconds. Defaults to 0.

        Returns:
            AgentConversationResponse | None: The API view, or None when the conversation does not exist.
        """
        memory = CentralMemory.get_memory_instance()
        conversation = await memory.get_agent_conversation_async(conversation_id=conversation_id)
        if conversation is None:
            return None
        if wait_ms and (waiting := self._turns.get(conversation_id)) is not None:
            await asyncio.wait([waiting.task], timeout=wait_ms / 1000)
        # Read before the messages: a turn leaves the active list only once saving its record finishes or fails.
        turn = self._turns.get(conversation_id)
        # With no active turn, the whole conversation is read to find its last message. Otherwise the message at
        # the requested sequence is read too, to tell whether the next one follows an unanswered question.
        read_after = None if turn is None or after_sequence is None else after_sequence - 1
        messages = await memory.get_agent_messages_async(conversation_id=conversation_id, after_sequence=read_after)
        # Checked again after: a start saves the operator's message before its turn is listed.
        turn = turn or self._turns.get(conversation_id)
        interrupted = (
            turn is None
            and conversation_id not in self._starting
            and bool(messages)
            and messages[-1].api_role == "user"
        )
        details = AgentMessageDetails.describe(messages)
        if after_sequence is not None:
            details = [detail for detail in details if detail.sequence > after_sequence]
            messages = [message for message in messages if message.sequence > after_sequence]
        return AgentConversationResponse(
            conversation=AgentConversationSummary.model_validate(conversation, from_attributes=True),
            # Agent replies are never scored, so no score lookup.
            messages=await pyrit_messages_to_dto_async(messages, scores=[]),
            message_details=details,
            active_turn=None if turn is None else _active_turn_view(turn),
            interrupted=interrupted,
            can_continue=conversation.owner_principal == caller_principal,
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
        rows = await CentralMemory.get_memory_instance().get_agent_conversations_async(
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
                last_state=self._last_state(last_message=last_message, responding=conversation.id in busy),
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
        self._starting.add(conversation_id)

    @asynccontextmanager
    async def _turn_copy_async(
        self, *, target: PromptTarget, tools: AgentLookupRecorder
    ) -> AsyncGenerator[PromptTarget, None]:
        # Built before the operator's message is saved, so a target that can't be copied saves nothing.
        params = AgentTargetService.get_copy_parameters(
            target=target, tool_providers=[tools], max_tool_rounds=self.MAX_TOOL_ROUNDS
        )
        turn_target = await construct_component_async(
            TargetRegistry.get_registry_singleton().recreate_instance, source=target, params=params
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
        tools: AgentLookupRecorder,
        question: Message,
        history: list[Message],
    ) -> uuid.UUID:
        turn = ActiveAgentTurn(
            id=uuid.uuid4(),
            conversation_id=conversation_id,
            target_registry_name=target_registry_name,
            tools=tools,
            target=turn_target,
        )
        system_prompt = make_agent_system_prompt(target_name=target_registry_name, target=target)
        context = ProvidedHistorySendContext(
            conversation_id=str(conversation_id),
            history=self._turn_history(
                conversation_id=str(conversation_id), history=history, question=question, system_prompt=system_prompt
            ),
        )
        # Both tasks exist before the turn is listed, so Stop always has a model call to cancel.
        turn.reply = asyncio.create_task(self._send_async(target=turn_target, question=question, context=context))
        turn.task = asyncio.create_task(self._finish_turn_async(turn=turn))
        self._turns[conversation_id] = turn
        return turn.id

    async def _cancel_turns_async(self, *, turns: list[ActiveAgentTurn], outcome: AgentTurnOutcome) -> None:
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
        # The turn's history from the agent tables. A question that got no reply is kept, followed by a note
        # saying why, as the operator sees it. A question sent with a page reference follows a note naming the page.
        system = MessagePiece(role="system", conversation_id=conversation_id, original_value=system_prompt)
        replayed = filter_non_replayable_messages(
            messages=AgentTurnEnd.history_with_notes(conversation_id=conversation_id, history=history)
        )
        with_page_notes = [
            sent
            for message in replayed
            for sent in (*AgentOperatorMessage.page_notes(conversation_id=conversation_id, message=message), message)
        ]
        # The target sends this turn's question after the history, so its page note ends the history.
        question_notes = AgentOperatorMessage.page_notes(conversation_id=conversation_id, message=question)
        return [system.to_message(), *with_page_notes, *question_notes]

    async def _send_async(
        self, *, target: PromptTarget, question: Message, context: ProvidedHistorySendContext
    ) -> list[Message]:
        async with asyncio.timeout(self.TURN_TIME_LIMIT_SECONDS):
            return await target.send_prompt_async(message=question, send_context=context)

    async def _finish_turn_async(self, *, turn: ActiveAgentTurn) -> None:
        await asyncio.wait([turn.reply])
        try:
            if turn.reply.cancelled():
                outcome = turn.cancelled_as or AgentTurnOutcome.INTERRUPTED
                await self._save_turn_end_async(turn=turn, outcome=outcome, text=self.CANCELLED_TEXT[outcome])
            elif isinstance(timeout := turn.reply.exception(), TimeoutError):
                await self._save_failure_async(turn=turn, error=timeout, text=self.TIME_LIMIT_TEXT)
            else:
                try:
                    await CentralMemory.get_memory_instance().add_agent_messages_async(
                        conversation_id=turn.conversation_id,
                        messages=self._with_tool_loop_stop_as_turn_end(turn=turn, messages=turn.reply.result()),
                    )
                except Exception as error:
                    await self._save_failure_async(turn=turn, error=error, text=_describe_error(error))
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

    async def _save_failure_async(self, *, turn: ActiveAgentTurn, error: BaseException, text: str) -> None:
        # Logged before saving, so the cause is kept even when the turn end can't be saved.
        logger.error("Agent turn %s in conversation %s failed", turn.id, turn.conversation_id, exc_info=error)
        await self._save_turn_end_async(turn=turn, outcome=AgentTurnOutcome.FAILED, text=text)

    async def _save_turn_end_async(self, *, turn: ActiveAgentTurn, outcome: AgentTurnOutcome, text: str) -> None:
        # The turn's lookups aren't saved, but its turn end records the scans its agent started.
        await CentralMemory.get_memory_instance().add_agent_messages_async(
            conversation_id=turn.conversation_id, messages=[self._turn_end(turn=turn, outcome=outcome, text=text)]
        )

    def _turn_end(self, *, turn: ActiveAgentTurn, outcome: AgentTurnOutcome, text: str) -> Message:
        # Records the scans the turn's agent started, so they aren't started again.
        scans = turn.tools.scan_starts
        sentences = _scan_sentences(scans, started=self.STARTED_SCAN_TEXT, unconfirmed=self.UNCONFIRMED_SCAN_TEXT)
        return AgentTurnEnd.build_message(
            conversation_id=str(turn.conversation_id), outcome=outcome, text=" ".join([text, *sentences]), scans=scans
        )

    def _with_tool_loop_stop_as_turn_end(self, *, turn: ActiveAgentTurn, messages: list[Message]) -> list[Message]:
        # The loop's error response is replaced, so the turn reads as failed and its text is readable.
        stop = ToolLoopStop.from_metadata(metadata=messages[-1].get_piece().prompt_metadata) if messages else None
        if stop is None:
            return messages
        text = self.TOOL_LOOP_STOP_TEXT[stop.reason]
        return [*messages[:-1], self._turn_end(turn=turn, outcome=AgentTurnOutcome.FAILED, text=text)]

    @staticmethod
    async def _get_owned_conversation_async(
        *, conversation_id: uuid.UUID, owner_principal: str | None
    ) -> AgentConversation:
        conversation = await CentralMemory.get_memory_instance().get_agent_conversation_async(
            conversation_id=conversation_id
        )
        if conversation is None:
            raise LookupError(f"Agent conversation {conversation_id} not found")
        # The registry's rule for private entries: the caller principal must match the owner's.
        if conversation.owner_principal != owner_principal:
            raise PermissionError("Only the operator who started this agent conversation can continue or stop it.")
        return conversation

    @staticmethod
    def _last_state(
        *, last_message: Message | None, responding: bool
    ) -> Literal["responding"] | AgentTurnOutcome | None:
        if responding:
            return "responding"
        if last_message is None:
            return None
        outcome = AgentTurnEnd.get_outcome(last_message)
        if outcome is not None:
            return outcome
        # Cut off without a turn end, as after a crash; the conversation read's rule.
        return AgentTurnOutcome.INTERRUPTED if last_message.api_role == "user" else None


@lru_cache(maxsize=1)
def get_agent_service() -> AgentService:
    """Return this worker's owner of active agent turns."""
    return AgentService()
