# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, Any, ClassVar, Literal, Self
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

from pyrit.models.agent_approval import CoPyRITAgentCall
from pyrit.models.catalog.scenario import ScenarioRunSizeComponent
from pyrit.models.messages.message import Message
from pyrit.models.messages.message_piece import MessagePiece
from pyrit.models.messages.tool_content import FunctionArguments, FunctionCallContent, FunctionOutputContent
from pyrit.models.scenario_dataset import ScenarioDatasetSettings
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


class CoPyRITAgentConversation(BaseModel):
    """
    A saved conversation between an operator and Co-PyRIT's agent. Its messages are saved in PyRIT memory under its ID.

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


class CoPyRITAgentTurnOutcome(StrEnum):
    """How a turn of Co-PyRIT's agent ended without a reply."""

    STOPPED = "stopped"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class CoPyRITAttackPageReference(BaseModel):
    """An attack the operator is viewing."""

    kind: Literal["attack"]
    id: UUID = Field(..., description="The attack result's ID")

    def note(self) -> str:
        """Return the note that tells the agent which page the operator is viewing."""
        return f"[Co-PyRIT: the operator is viewing attack {self.id}.]"


class CoPyRITScanPageReference(BaseModel):
    """A scan the operator is viewing."""

    kind: Literal["scan"]
    id: UUID = Field(..., description="The scan's scenario result ID")

    def note(self) -> str:
        """Return the note that tells the agent which page the operator is viewing."""
        return f"[Co-PyRIT: the operator is viewing scan {self.id}.]"


class CoPyRITNamedPageReference(BaseModel):
    """Another page the operator is viewing."""

    kind: Literal["page"]
    name: str = Field(
        ..., max_length=40, pattern=r"^[A-Za-z]+( [A-Za-z]+)*$", description="The page's name, such as 'Operations'"
    )

    def note(self) -> str:
        """Return the note that tells the agent which page the operator is viewing."""
        return f"[Co-PyRIT: the operator is viewing the {self.name} page.]"


CoPyRITPageReference = Annotated[
    CoPyRITAttackPageReference | CoPyRITScanPageReference | CoPyRITNamedPageReference, Field(discriminator="kind")
]
_PAGE_REFERENCE_ADAPTER: TypeAdapter[CoPyRITPageReference] = TypeAdapter(CoPyRITPageReference)


def _note(*, conversation_id: str, text: str) -> Message:
    return MessagePiece(role="user", conversation_id=conversation_id, original_value=text).to_message()


class CoPyRITAgentMessageContext(BaseModel):
    """
    What an operator's message to Co-PyRIT's agent was sent with, saved in its ``prompt_metadata``: the registry name
    of the turn's agent target, the page the operator was viewing, and any proposal selected for revision.
    """

    METADATA_KEY: ClassVar[str] = "pyrit_copyrit_message"
    model_config = ConfigDict(frozen=True, extra="forbid")

    target_registry_name: str | None = None
    page_reference: CoPyRITPageReference | None = None
    revises_proposal_id: UUID | None = None

    def to_metadata(self) -> dict[str, Any]:
        """Return the metadata fragment for the operator's message."""
        return {self.METADATA_KEY: self.model_dump(mode="json", exclude_none=True)}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, Any]) -> Self | None:
        """
        Read the context saved in a message's metadata.

        A missing or unknown value, such as a page of a kind this version doesn't know, reads as unset.

        Returns:
            Self | None: The context, or None when the metadata holds none.
        """
        stored = metadata.get(cls.METADATA_KEY)
        if not isinstance(stored, dict):
            return None
        target_registry_name = stored.get("target_registry_name")
        try:
            page_reference = _PAGE_REFERENCE_ADAPTER.validate_python(stored.get("page_reference"))
        except ValidationError:
            page_reference = None
        revision = stored.get("revises_proposal_id")
        try:
            revision_id = UUID(revision) if isinstance(revision, str) else None
        except ValueError:
            revision_id = None
        return cls(
            target_registry_name=target_registry_name if isinstance(target_registry_name, str) else None,
            page_reference=page_reference,
            revises_proposal_id=revision_id,
        )

    @classmethod
    def from_message(cls, message: Message) -> Self | None:
        """
        Read the context of an operator's message.

        Some targets copy the question's metadata onto their reply, so only the operator's messages have one.

        Args:
            message (Message): Any saved agent message.

        Returns:
            Self | None: The context, or None when the message isn't the operator's or holds none.
        """
        if message.api_role != "user":
            return None
        return cls.from_metadata(metadata=message.get_piece().prompt_metadata)

    def build_message(self, *, conversation_id: str, text: str) -> Message:
        """
        Build the operator's message, sent with this context.

        Args:
            conversation_id (str): The agent conversation's ID.
            text (str): The operator's message.

        Returns:
            Message: A single-piece message, without a sequence until memory assigns one.
        """
        return MessagePiece(
            role="user", conversation_id=conversation_id, original_value=text, prompt_metadata=self.to_metadata()
        ).to_message()

    def page_notes(self, *, conversation_id: str) -> list[Message]:
        """
        Return the operator's page and proposal references to send before their message.

        Args:
            conversation_id (str): The agent conversation's ID.

        Returns:
            list[Message]: One note for each reference.
        """
        notes = [self.page_reference.note()] if self.page_reference else []
        if self.revises_proposal_id is not None:
            notes.append(f"[Co-PyRIT: the operator is asking for changes to proposal {self.revises_proposal_id}.]")
        return [_note(conversation_id=conversation_id, text=text) for text in notes]


class CoPyRITAgentTurnEnd(BaseModel):
    """
    How a turn of Co-PyRIT's agent ended without a reply, saved in the ``prompt_metadata`` of the turn's last message.

    That message is an assistant ``error`` piece with ``response_error="processing"``, as PyRIT saves a failed send.
    """

    METADATA_KEY: ClassVar[str] = "pyrit_copyrit_turn_end"
    # Sent after an operator message that got no reply, in place of its turn end, so the model knows
    # the question went unanswered. Marked as Co-PyRIT's, so the model doesn't take it as the operator's words.
    NOTES: ClassVar[dict[CoPyRITAgentTurnOutcome, str]] = {
        CoPyRITAgentTurnOutcome.STOPPED: "[Co-PyRIT: the operator stopped the reply to the message above.]",
        CoPyRITAgentTurnOutcome.FAILED: "[Co-PyRIT: the reply to the message above failed.]",
        CoPyRITAgentTurnOutcome.INTERRUPTED: (
            "[Co-PyRIT: the reply to the message above stopped when the backend did.]"
        ),
    }
    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: CoPyRITAgentTurnOutcome

    def to_metadata(self) -> dict[str, Any]:
        """Return the metadata fragment for the turn's last message."""
        return {self.METADATA_KEY: self.model_dump(mode="json")}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, Any]) -> Self | None:
        """
        Read how a turn ended from its last message's metadata.

        A missing outcome, or one this version doesn't know, reads as unset.

        Returns:
            Self | None: The turn end, or None when the metadata holds none with a known outcome.
        """
        stored = metadata.get(cls.METADATA_KEY)
        outcome = stored.get("outcome") if isinstance(stored, dict) else None
        try:
            return None if outcome is None else cls(outcome=outcome)
        except ValidationError:
            return None

    @classmethod
    def from_message(cls, message: Message) -> Self | None:
        """
        Read how a turn ended from a saved message.

        Args:
            message (Message): Any saved agent message.

        Returns:
            Self | None: The turn end, or None when the message isn't a turn end with a known outcome.
        """
        return cls.from_metadata(metadata=message.get_piece().prompt_metadata)

    def build_message(self, *, conversation_id: str, text: str) -> Message:
        """
        Build the message that records how the turn ended.

        Args:
            conversation_id (str): The agent conversation's ID.
            text (str): What to show the operator, such as the error for a failed turn.

        Returns:
            Message: A single-piece message, without a sequence until memory assigns one.

        Raises:
            ValueError: If the text is blank.
        """
        if not text.strip():
            raise ValueError("A turn end needs text to show.")
        return MessagePiece(
            role="assistant",
            conversation_id=conversation_id,
            original_value=text,
            original_value_data_type="error",
            response_error="processing",
            prompt_metadata=self.to_metadata(),
        ).to_message()

    @classmethod
    def history_with_notes(cls, *, conversation_id: str, history: Sequence[Message]) -> list[Message]:
        """
        Return saved messages as the agent reads them: each turn end replaced by a note saying why the
        question above it got no reply.

        For a turn cut off without a saved turn end, the interrupted note follows the last completed
        lookup or the question if there were no lookups. A response the tool loop couldn't use, such
        as one with invalid tool calls, is left out.

        Args:
            conversation_id (str): The agent conversation's ID.
            history (Sequence[Message]): The conversation's saved messages, oldest first.

        Returns:
            list[Message]: The messages to send, with the notes as user messages.
        """
        sent: list[Message] = []
        for message, unanswered in zip(history, CoPyRITAgentMessageDetails.unanswered(history), strict=True):
            turn_end = cls.from_message(message)
            if turn_end is not None:
                sent.append(_note(conversation_id=conversation_id, text=cls.NOTES[turn_end.outcome]))
                continue
            if not any(piece.response_error == "processing" for piece in message.message_pieces):
                sent.append(message)
            if unanswered:
                interrupted = cls.NOTES[CoPyRITAgentTurnOutcome.INTERRUPTED]
                sent.append(_note(conversation_id=conversation_id, text=interrupted))
        return sent


class CoPyRITScanEstimate(BaseModel):
    """What a proposed scan runs, as its run size estimate resolved it, shown to the owner at proposal time."""

    status: str
    estimated_attack_count: int | None = None
    minimum_attack_count: int | None = None
    maximum_attack_count: int | None = None
    note: str | None = None
    components: list[ScenarioRunSizeComponent] = Field(default_factory=list)
    effective_datasets: ScenarioDatasetSettings | None = None
    effective_parameters: dict[str, Any] = Field(default_factory=dict)


class CoPyRITAgentLookup(BaseModel):
    """A tool call Co-PyRIT's agent made."""

    name: str = Field(..., description="The tool called")
    arguments: dict[str, Any] = Field(..., description="The arguments it was called with")
    failed: bool = Field(..., description="Whether the call didn't run, or ran and reported an error")


class CoPyRITAgentMessageDetails(BaseModel):
    """What a saved message of Co-PyRIT's agent conversation means for the conversation, beyond its pieces."""

    sequence: int = Field(..., description="The message's sequence in its conversation")
    target_registry_name: str | None = Field(
        None, description="For the operator's message, registry name of the turn's agent target"
    )
    turn_end: CoPyRITAgentTurnOutcome | None = Field(
        None, description="For a turn end, how the turn ended without a reply"
    )
    follows_unanswered: bool = Field(
        False,
        description=(
            "Whether this operator message follows one cut off without a reply or a saved turn end, as after a crash"
        ),
    )
    lookups: list[CoPyRITAgentLookup] = Field(
        default_factory=list, description="The tool calls the message holds, in order"
    )

    finding_revision: Literal["revised", "unchanged", "failed"] | None = Field(
        None, description="The outcome of a finding follow-up, based on actual tool results, not the agent's prose"
    )

    @classmethod
    def describe(
        cls, messages: Sequence[Message], *, calls: Sequence[CoPyRITAgentCall] = ()
    ) -> list["CoPyRITAgentMessageDetails"]:
        """
        Describe messages and completed tool rounds without deriving approval state from transcript text.

        A saved result answers the latest call before it with its call ID, since a provider can reuse call IDs
        across rounds. A call failed unless its result shows the tool loop ran it, and its output is neither an
        MCP ``is_error`` result nor an ``{"error": ...}`` one.

        Args:
            messages (Sequence[Message]): Consecutive saved messages, oldest first. Calls are matched to results
                among these.
            calls (Sequence[CoPyRITAgentCall]): Recorded calls for identifying finding revisions.

        Returns:
            list[CoPyRITAgentMessageDetails]: One per message, in order.
        """
        succeeded = {result.call_piece.id: result for result in _tool_results(messages) if result.succeeded}
        unanswered = cls.unanswered(messages)
        findings = {call.id: call for call in calls if "finding" in call.review}
        finding_operations = {call.operation for call in findings.values()}
        revisions = {call.sequence for call in findings.values() if call.revises_proposal_id is not None}
        revision: Literal["revised", "unchanged", "failed"] | None = None
        details: list[CoPyRITAgentMessageDetails] = []
        for index, message in enumerate(messages):
            context = CoPyRITAgentMessageContext.from_message(message)
            turn_end = CoPyRITAgentTurnEnd.from_message(message)
            lookups = [
                CoPyRITAgentLookup(
                    name=function.name,
                    arguments=_arguments(function.arguments),
                    failed=piece.id not in succeeded,
                )
                for piece in message.message_pieces
                if piece.converted_value_data_type == "function_call"
                and (call := _parse_call(piece)) is not None
                and (function := call.validated_function())
            ]
            if message.api_role == "user":
                revision = "unchanged" if context and context.revises_proposal_id in findings else None
            if message.sequence in revisions:
                revision = "revised"
            elif revision != "revised" and any(
                call.failed and "revises_proposal_id" in call.arguments and call.name in finding_operations
                for call in lookups
            ):
                revision = "failed"
            reply = message.api_role == "assistant" and not lookups and not turn_end
            details.append(
                cls(
                    sequence=message.sequence,
                    target_registry_name=None if context is None else context.target_registry_name,
                    turn_end=None if turn_end is None else turn_end.outcome,
                    follows_unanswered=index > 0 and unanswered[index - 1],
                    lookups=lookups,
                    finding_revision=revision if reply else None,
                )
            )
        return details

    @staticmethod
    def pending_call_references(messages: Sequence[Message]) -> dict[UUID, tuple[str, str, str]]:
        """
        Link successful tool outputs to drafts held by this turn's provider.

        Returns:
            dict[UUID, tuple[str, str, str]]: Result piece ID to operation, provider call ID and approval ID.
        """
        return {
            result.output_piece.id: (result.function.name, result.call_id, reference)
            for result in _tool_results(messages)
            if result.succeeded and (reference := result.pending_id) is not None
        }

    @staticmethod
    def messages_for_other_readers(messages: Sequence[Message]) -> list[Message]:
        """
        Return copies of saved messages as a reader other than the conversation's owner sees them.

        The agent's tool calls ran as the owner, so what came back can name the owner's private registry entries:
        each tool result holds only its tool's name and status, ``succeeded``, ``proposed`` or ``failed``, by the rules
        ``describe`` follows. Every other piece, the tool calls and the agent's replies included, is kept as saved.

        Args:
            messages (Sequence[Message]): Consecutive saved messages, oldest first. Calls are matched to results
                among these.

        Returns:
            list[Message]: The messages, in order.
        """
        results = {result.output_piece.id: result for result in _tool_results(messages)}
        return [
            Message(
                message_pieces=[
                    _for_other_readers(piece, result=results.get(piece.id)) for piece in message.message_pieces
                ]
            )
            for message in messages
        ]

    @staticmethod
    def unanswered(messages: Sequence[Message]) -> list[bool]:
        """
        Mark the last saved message of each turn cut off without a final reply or a saved turn end.

        A question or tool round alone isn't an answer. A caller that knows the last turn is still
        running reads it as running instead.

        Args:
            messages (Sequence[Message]): Consecutive saved messages, oldest first.

        Returns:
            list[bool]: For each message, whether an interruption follows it.
        """
        return [
            (index + 1 == len(messages) or messages[index + 1].api_role == "user")
            and (
                message.api_role in ("user", "tool")
                or bool(message.get_pieces_by_type(converted_value_data_type="function_call"))
            )
            for index, message in enumerate(messages)
        ]

    @classmethod
    def last_outcome(cls, messages: Sequence[Message]) -> CoPyRITAgentTurnOutcome | None:
        """
        Return how the last turn among saved messages ended without a reply.

        A turn end gives its outcome. An unfinished turn (see ``unanswered``) reads as interrupted.

        Args:
            messages (Sequence[Message]): Consecutive saved messages, oldest first, ending with the conversation's
                last.

        Returns:
            CoPyRITAgentTurnOutcome | None: The outcome, or None after a reply or without messages.
        """
        if not messages:
            return None
        turn_end = CoPyRITAgentTurnEnd.from_message(messages[-1])
        if turn_end is not None:
            return turn_end.outcome
        return CoPyRITAgentTurnOutcome.INTERRUPTED if cls.unanswered(messages[-1:])[0] else None


@dataclass(frozen=True)
class _ToolResult:
    """A saved tool result and the call it answers."""

    call_piece: MessagePiece
    function: FunctionArguments
    output_piece: MessagePiece
    call_id: str
    output: Any

    @property
    def pending_id(self) -> str | None:
        """The wrapper's approval reference, never a value inside a REST response."""
        reference = self.output.get("pending_call_id") if isinstance(self.output, dict) else None
        return reference if isinstance(reference, str) else None

    @property
    def succeeded(self) -> bool:
        try:
            execution = ToolExecutionMetadata.from_metadata(metadata=self.output_piece.prompt_metadata)
        except ValueError:
            execution = None
        if execution is not None and not execution.invoked:
            return False
        output = self.output
        return not isinstance(output, dict) or (output.get("is_error") is not True and "error" not in output)


def _parse_call(piece: MessagePiece) -> FunctionCallContent | None:
    try:
        call = FunctionCallContent.model_validate_json(piece.converted_value)
        call.validated_function()
    except ValueError:
        return None
    return call


def _parse_result(piece: MessagePiece) -> FunctionOutputContent | None:
    try:
        return FunctionOutputContent.model_validate_json(piece.converted_value)
    except ValueError:
        return None


def _json_or_text(value: object) -> object:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def _arguments(arguments: str) -> dict[str, Any]:
    parsed = _json_or_text(arguments)
    return parsed if isinstance(parsed, dict) else {}


def _tool_results(messages: Sequence[Message]) -> list[_ToolResult]:
    calls: dict[str, tuple[MessagePiece, FunctionArguments]] = {}
    results: list[_ToolResult] = []
    for piece in (piece for message in messages for piece in message.message_pieces):
        if piece.converted_value_data_type == "function_call":
            call = _parse_call(piece)
            call_id = None if call is None else call.call_id or call.id
            if call is not None and call_id:
                calls[call_id] = (piece, call.validated_function())
            continue
        if piece.converted_value_data_type != "function_call_output":
            continue
        result = _parse_result(piece)
        answered = None if result is None else calls.get(result.call_id)
        if result is not None and answered is not None:
            results.append(
                _ToolResult(
                    call_piece=answered[0],
                    function=answered[1],
                    output_piece=piece,
                    call_id=result.call_id,
                    output=_json_or_text(result.output),
                )
            )
    return results


def _for_other_readers(piece: MessagePiece, *, result: _ToolResult | None) -> MessagePiece:
    if piece.converted_value_data_type != "function_call_output":
        return piece
    tool = result.function.name if result is not None else None
    status = "failed"
    if result is not None and result.succeeded:
        status = "proposed" if result.pending_id else "succeeded"
    parsed = _parse_result(piece)
    content = {
        "type": "function_call_output",
        **({} if parsed is None else {"call_id": parsed.call_id}),
        "output": json.dumps({"tool": tool, "status": status}, separators=(",", ":")),
    }
    value = json.dumps(content, separators=(",", ":"))
    return piece.model_copy(
        update={
            "original_value": value,
            "converted_value": value,
            "original_value_sha256": None,
            "converted_value_sha256": None,
        }
    )
