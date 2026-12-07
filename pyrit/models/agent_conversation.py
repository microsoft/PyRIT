# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, ClassVar, Literal
from uuid import UUID, uuid4

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
)

from pyrit.models.messages.message import Message
from pyrit.models.messages.message_piece import MessagePiece
from pyrit.models.messages.tool_content import FunctionCallContent, FunctionOutputContent
from pyrit.models.target.tool_execution_metadata import ToolExecutionMetadata


def utf16_bound(limit: int) -> AfterValidator:
    """
    Bound a string by UTF-16 code units, which is how SQL Server sizes NVARCHAR columns.

    Args:
        limit (int): The column size.

    Returns:
        AfterValidator: A validator that rejects longer strings.
    """

    def _check(value: str) -> str:
        if len(value.encode("utf-16-le")) // 2 > limit:
            raise ValueError(f"Must be at most {limit} UTF-16 code units.")
        return value

    return AfterValidator(_check)


class AgentConversation(BaseModel):
    """
    A saved conversation between an operator and the agent. Its messages are stored separately.

    ``operator`` is the label people see. ``owner_principal`` is the caller principal that started the
    conversation (see ``pyrit.auth``); only a caller with the same principal can continue it.
    """

    model_config = ConfigDict(extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    operator: Annotated[str, StringConstraints(pattern=r"\S"), utf16_bound(128)] | None = None
    owner_principal: Annotated[str, StringConstraints(pattern=r"\S"), utf16_bound(128)] | None = None
    title: Annotated[str, StringConstraints(pattern=r"\S"), utf16_bound(200)]
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentTurnOutcome(StrEnum):
    """How an agent turn ended without a reply."""

    STOPPED = "stopped"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class AttackPageReference(BaseModel):
    """An attack the operator is viewing."""

    kind: Literal["attack"]
    id: UUID = Field(..., description="The attack result's ID")

    def note(self) -> str:
        """Return the note that tells the agent which page the operator is viewing."""
        return f"[Co-PyRIT: the operator is viewing attack {self.id}.]"


class ScanPageReference(BaseModel):
    """A scan the operator is viewing."""

    kind: Literal["scan"]
    id: UUID = Field(..., description="The scan's scenario result ID")

    def note(self) -> str:
        """Return the note that tells the agent which page the operator is viewing."""
        return f"[Co-PyRIT: the operator is viewing scan {self.id}.]"


class NamedPageReference(BaseModel):
    """Another page the operator is viewing."""

    kind: Literal["page"]
    name: str = Field(
        ..., max_length=40, pattern=r"^[A-Za-z]+( [A-Za-z]+)*$", description="The page's name, such as 'Operations'"
    )

    def note(self) -> str:
        """Return the note that tells the agent which page the operator is viewing."""
        return f"[Co-PyRIT: the operator is viewing the {self.name} page.]"


AgentPageReference = Annotated[
    AttackPageReference | ScanPageReference | NamedPageReference, Field(discriminator="kind")
]
_PAGE_REFERENCE_ADAPTER: TypeAdapter[AgentPageReference] = TypeAdapter(AgentPageReference)


def _note(*, conversation_id: str, text: str) -> Message:
    return MessagePiece(role="user", conversation_id=conversation_id, original_value=text).to_message()


class AgentOperatorMessage:
    """
    The saved record of an operator's message to the agent.

    The turn's agent target, and the page the operator was viewing, are stored in ``prompt_metadata``.
    """

    TARGET_METADATA_KEY: ClassVar[str] = "agent_target_registry_name"
    PAGE_REFERENCE_METADATA_KEY: ClassVar[str] = "agent_page_reference"

    @classmethod
    def build_message(
        cls,
        *,
        conversation_id: str,
        text: str,
        target_registry_name: str,
        page_reference: AgentPageReference | None = None,
    ) -> Message:
        """
        Build the operator's message.

        Args:
            conversation_id (str): The agent conversation's ID.
            text (str): The operator's message.
            target_registry_name (str): Registry name of the turn's agent target.
            page_reference (AgentPageReference | None): The page the operator is viewing. Defaults to None.

        Returns:
            Message: A single-piece message, without a sequence until memory assigns one.
        """
        metadata: dict[str, object] = {cls.TARGET_METADATA_KEY: target_registry_name}
        if page_reference is not None:
            metadata[cls.PAGE_REFERENCE_METADATA_KEY] = page_reference.model_dump(mode="json")
        return MessagePiece(
            role="user", conversation_id=conversation_id, original_value=text, prompt_metadata=metadata
        ).to_message()

    @classmethod
    def get_target_registry_name(cls, message: Message) -> str | None:
        """
        Read the agent target an operator's message was sent to.

        Args:
            message (Message): Any saved agent message.

        Returns:
            str | None: The target's registry name, or None when the message isn't the operator's or names none.
        """
        if message.api_role != "user":
            return None
        stored = message.get_piece().prompt_metadata.get(cls.TARGET_METADATA_KEY)
        return stored if isinstance(stored, str) else None

    @classmethod
    def get_page_reference(cls, message: Message) -> AgentPageReference | None:
        """
        Read the page the operator was viewing when they sent a message.

        Some targets copy the question's metadata onto their reply, so only the operator's messages count.

        Args:
            message (Message): Any saved agent message.

        Returns:
            AgentPageReference | None: The page, or None when there is none or it isn't a known kind.
        """
        if message.api_role != "user":
            return None
        stored = message.get_piece().prompt_metadata.get(cls.PAGE_REFERENCE_METADATA_KEY)
        if stored is None:
            return None
        try:
            return _PAGE_REFERENCE_ADAPTER.validate_python(stored)
        except ValidationError:
            return None

    @classmethod
    def page_notes(cls, *, conversation_id: str, message: Message) -> list[Message]:
        """
        Return the note naming the page the operator was viewing, to send before their message.

        Args:
            conversation_id (str): The agent conversation's ID.
            message (Message): Any saved agent message.

        Returns:
            list[Message]: The note, or nothing when the message has no page reference.
        """
        reference = cls.get_page_reference(message)
        return [] if reference is None else [_note(conversation_id=conversation_id, text=reference.note())]


class AgentTurnEnd:
    """
    The saved record of an agent turn that ended without a reply.

    It is an assistant ``error`` piece with ``response_error="processing"``, as PyRIT saves a failed send. The
    outcome, and any scans the turn's agent started, are stored in ``prompt_metadata``.
    """

    METADATA_KEY: ClassVar[str] = "agent_turn_outcome"
    SCANS_METADATA_KEY: ClassVar[str] = "agent_turn_scans"
    # Sent after an operator message that got no reply, in place of its turn end, so the model knows
    # the question went unanswered. Marked as Co-PyRIT's, so the model doesn't take it as the operator's words.
    NOTES: ClassVar[dict["AgentTurnOutcome", str]] = {
        AgentTurnOutcome.STOPPED: "[Co-PyRIT: the operator stopped the reply to the message above.]",
        AgentTurnOutcome.FAILED: "[Co-PyRIT: the reply to the message above failed.]",
        AgentTurnOutcome.INTERRUPTED: "[Co-PyRIT: the reply to the message above stopped when the backend did.]",
    }
    # Sent after the turn-end note of a turn whose agent started a scan, so the model doesn't start it again.
    STARTED_SCAN_NOTE: ClassVar[str] = "[Co-PyRIT: before that reply ended, the agent started scan {id}.]"
    UNCONFIRMED_SCAN_NOTE: ClassVar[str] = (
        "[Co-PyRIT: before that reply ended, the agent may have started a scan; check list_scenario_runs.]"
    )

    @classmethod
    def build_message(
        cls, *, conversation_id: str, outcome: AgentTurnOutcome, text: str, scans: Sequence[str | None] = ()
    ) -> Message:
        """
        Build the message that records how a turn ended.

        Args:
            conversation_id (str): The agent conversation's ID.
            outcome (AgentTurnOutcome): How the turn ended.
            text (str): What to show the operator, such as the error for a failed turn.
            scans (Sequence[str | None]): The scans the turn's agent started: each one's scenario result ID,
                or None when a start's ID never arrived. Defaults to none.

        Returns:
            Message: A single-piece message, without a sequence until memory assigns one.

        Raises:
            ValueError: If the text is blank.
        """
        if not text.strip():
            raise ValueError("A turn end needs text to show.")
        metadata: dict[str, object] = {cls.METADATA_KEY: outcome.value}
        if scans:
            metadata[cls.SCANS_METADATA_KEY] = list(scans)
        return MessagePiece(
            role="assistant",
            conversation_id=conversation_id,
            original_value=text,
            original_value_data_type="error",
            response_error="processing",
            prompt_metadata=metadata,
        ).to_message()

    @classmethod
    def get_outcome(cls, message: Message) -> AgentTurnOutcome | None:
        """
        Read how a turn ended from its turn-end message.

        Args:
            message (Message): Any saved agent message.

        Returns:
            AgentTurnOutcome | None: The outcome, or None when the message isn't a turn end or its stored
                outcome isn't a known one.
        """
        stored = message.get_piece().prompt_metadata.get(cls.METADATA_KEY)
        try:
            return None if stored is None else AgentTurnOutcome(stored)
        except ValueError:
            return None

    @classmethod
    def get_scans(cls, message: Message) -> list[str | None]:
        """
        Read the scans a turn's agent started from its turn-end message.

        Args:
            message (Message): Any saved agent message.

        Returns:
            list[str | None]: Each start's scenario result ID, or None where it's unknown; empty when none
                were recorded.
        """
        stored = message.get_piece().prompt_metadata.get(cls.SCANS_METADATA_KEY)
        if not isinstance(stored, list):
            return []
        return [scan if isinstance(scan, str) else None for scan in stored]

    @classmethod
    def history_with_notes(cls, *, conversation_id: str, history: Sequence[Message]) -> list[Message]:
        """
        Return saved messages as the agent reads them: each turn end replaced by a note saying why the
        question above it got no reply, and the scans its agent started.

        A question cut off without a saved turn end, as after a crash, is followed by the interrupted note.
        A response the tool loop couldn't use, such as one with invalid tool calls, is left out on its own.

        Args:
            conversation_id (str): The agent conversation's ID.
            history (Sequence[Message]): The conversation's saved messages, oldest first.

        Returns:
            list[Message]: The messages to send, with the notes as user messages.
        """
        sent: list[Message] = []
        for index, message in enumerate(history):
            outcome = cls.get_outcome(message)
            if outcome is not None:
                sent.append(_note(conversation_id=conversation_id, text=cls.NOTES[outcome]))
                scans = cls.get_scans(message)
                started = [cls.STARTED_SCAN_NOTE.format(id=scan) for scan in scans if scan is not None]
                notes = [*started, cls.UNCONFIRMED_SCAN_NOTE] if None in scans else started
                sent.extend(_note(conversation_id=conversation_id, text=note) for note in notes)
                continue
            if any(piece.response_error == "processing" for piece in message.message_pieces):
                continue
            sent.append(message)
            following = history[index + 1] if index + 1 < len(history) else None
            if message.api_role == "user" and (following is None or following.api_role == "user"):
                sent.append(_note(conversation_id=conversation_id, text=cls.NOTES[AgentTurnOutcome.INTERRUPTED]))
        return sent


class AgentLookup(BaseModel):
    """A tool call the agent made."""

    name: str = Field(..., description="The tool called")
    arguments: dict[str, Any] = Field(..., description="The arguments it was called with")
    failed: bool = Field(..., description="Whether the call didn't run, or ran and reported an error")


class AgentMessageDetails(BaseModel):
    """What a saved agent message means for the conversation, beyond its pieces."""

    sequence: int = Field(..., description="The message's sequence in its conversation")
    target_registry_name: str | None = Field(
        None, description="For the operator's message, registry name of the turn's agent target"
    )
    turn_end: AgentTurnOutcome | None = Field(None, description="For a turn end, how the turn ended without a reply")
    follows_unanswered: bool = Field(
        False,
        description=(
            "Whether this operator message follows one cut off without a reply or a saved turn end, as after a crash"
        ),
    )
    lookups: list[AgentLookup] = Field(default_factory=list, description="The tool calls the message holds, in order")

    @classmethod
    def describe(cls, messages: Sequence[Message]) -> list["AgentMessageDetails"]:
        """
        Describe each saved message: the operator's agent target, how a turn ended, whether an operator message
        follows an unanswered one, and the tool calls the agent made.

        A saved result answers the latest call before it with its call ID, since a provider can reuse call IDs
        across rounds. A call failed unless its result shows the tool loop ran it, and its output is neither an
        MCP ``is_error`` result nor an ``{"error": ...}`` one.

        Args:
            messages (Sequence[Message]): Consecutive saved messages, oldest first. Calls are matched to results
                among these.

        Returns:
            list[AgentMessageDetails]: One per message, in order.
        """
        succeeded = _succeeded_call_pieces(messages)
        details: list[AgentMessageDetails] = []
        for index, message in enumerate(messages):
            previous = messages[index - 1] if index > 0 else None
            lookups = [
                lookup
                for piece in message.message_pieces
                if piece.converted_value_data_type == "function_call"
                and (lookup := _lookup(piece, failed=piece.id not in succeeded)) is not None
            ]
            details.append(
                cls(
                    sequence=message.sequence,
                    target_registry_name=AgentOperatorMessage.get_target_registry_name(message),
                    turn_end=AgentTurnEnd.get_outcome(message),
                    follows_unanswered=message.api_role == "user"
                    and previous is not None
                    and previous.api_role == "user",
                    lookups=lookups,
                )
            )
        return details


def _parse_call(piece: MessagePiece) -> FunctionCallContent | None:
    try:
        call = FunctionCallContent.model_validate_json(piece.converted_value)
        call.validated_function()
    except ValueError:
        return None
    return call


def _lookup(piece: MessagePiece, *, failed: bool) -> AgentLookup | None:
    call = _parse_call(piece)
    if call is None:
        return None
    function = call.validated_function()
    try:
        arguments = json.loads(function.arguments)
    except ValueError:
        arguments = None
    return AgentLookup(name=function.name, arguments=arguments if isinstance(arguments, dict) else {}, failed=failed)


def _result_succeeded(*, piece: MessagePiece, output: object) -> bool:
    try:
        execution = ToolExecutionMetadata.from_metadata(metadata=piece.prompt_metadata)
    except ValueError:
        execution = None
    if execution is not None and not execution.invoked:
        return False
    if isinstance(output, str):
        try:
            output = json.loads(output)
        except ValueError:
            return True
    return not isinstance(output, dict) or (output.get("is_error") is not True and "error" not in output)


def _succeeded_call_pieces(messages: Sequence[Message]) -> set[Any]:
    call_pieces: dict[str, Any] = {}
    succeeded: set[Any] = set()
    for piece in (piece for message in messages for piece in message.message_pieces):
        if piece.converted_value_data_type == "function_call":
            call = _parse_call(piece)
            call_id = None if call is None else call.call_id or call.id
            if call_id:
                call_pieces[call_id] = piece.id
            continue
        if piece.converted_value_data_type != "function_call_output":
            continue
        try:
            result = FunctionOutputContent.model_validate_json(piece.converted_value)
        except ValueError:
            continue
        answered = call_pieces.get(result.call_id)
        if answered is not None and _result_succeeded(piece=piece, output=result.output):
            succeeded.add(answered)
    return succeeded
