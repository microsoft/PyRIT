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
    model_validator,
)

from pyrit.models.agent_finding import CoPyRITFindingProposal, CoPyRITProposalDecision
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
    of the turn's agent target, and the page the operator was viewing.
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
        question above it got no reply, and each proposal decision by a note saying how it went.

        For a turn cut off without a saved turn end, the interrupted note follows the last completed
        lookup or the question if there were no lookups. A response the tool loop couldn't use, such
        as one with invalid tool calls, is left out.

        Args:
            conversation_id (str): The agent conversation's ID.
            history (Sequence[Message]): The conversation's saved messages, oldest first.

        Returns:
            list[Message]: The messages to send, with the notes as user messages.
        """
        records, interruptions = _turn_boundaries(history)
        last_records = {record.proposal_id: index for index, record in enumerate(records) if record is not None}
        sent: list[Message] = []
        for index, message in enumerate(history):
            turn_end = cls.from_message(message)
            if turn_end is not None:
                sent.append(_note(conversation_id=conversation_id, text=cls.NOTES[turn_end.outcome]))
                continue
            record = records[index]
            if record is not None:
                if record.status not in ("starting", "saving") or last_records[record.proposal_id] == index:
                    sent.append(_note(conversation_id=conversation_id, text=record.note()))
                continue
            if not any(piece.response_error == "processing" for piece in message.message_pieces):
                sent.append(message)
            if interruptions[index]:
                interrupted = cls.NOTES[CoPyRITAgentTurnOutcome.INTERRUPTED]
                sent.append(_note(conversation_id=conversation_id, text=interrupted))
        return sent


class CoPyRITProposalStart(BaseModel):
    """
    A record of the operator pressing Start on a proposal of Co-PyRIT's agent, saved in the ``prompt_metadata``
    of an assistant message added between turns.

    A ``starting`` record is saved before the scan is started, then a ``started`` or ``refused`` record finishes
    it. A proposal whose last record is ``starting`` may have started a scan whose ID was never recorded.
    """

    METADATA_KEY: ClassVar[str] = "pyrit_copyrit_proposal_start"
    model_config = ConfigDict(frozen=True, extra="forbid")

    proposal_id: str = Field(..., description="The proposal the operator pressed Start on")
    status: Literal["starting", "started", "refused"] = Field(..., description="How far the start got")
    scenario_result_id: str | None = Field(None, description="For a started scan, its scenario result ID")
    detail: str | None = Field(None, description="For a refused start, why the scan route refused it")

    @model_validator(mode="after")
    def _check_scan(self) -> Self:
        if (self.status == "started") != (self.scenario_result_id is not None):
            raise ValueError("Only a started record names its scan, and it must.")
        if self.detail is not None and self.status != "refused":
            raise ValueError("Only a refused record gives a reason.")
        return self

    def to_metadata(self) -> dict[str, Any]:
        """Return the metadata fragment for the message that records the start."""
        return {self.METADATA_KEY: self.model_dump(mode="json")}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, Any]) -> Self | None:
        """
        Read a start saved in a message's metadata.

        Returns:
            Self | None: The start, or None when the metadata holds none or an incomplete one.
        """
        stored = metadata.get(cls.METADATA_KEY)
        try:
            return cls.model_validate(stored) if isinstance(stored, dict) else None
        except ValidationError:
            return None

    @classmethod
    def from_message(cls, message: Message) -> Self | None:
        """
        Read the start a saved message records.

        Args:
            message (Message): Any saved agent message.

        Returns:
            Self | None: The start, or None when the message doesn't record one.
        """
        return cls.from_metadata(metadata=message.get_piece().prompt_metadata)

    def build_message(self, *, conversation_id: str) -> Message:
        """
        Build the message that records the start.

        Args:
            conversation_id (str): The agent conversation's ID.

        Returns:
            Message: A single-piece message, without a sequence until memory assigns one.
        """
        texts = {
            "starting": "You pressed Start on the agent's proposal.",
            "started": f"You started scan {self.scenario_result_id} from the agent's proposal.",
            "refused": "The scan you started from the agent's proposal was refused.",
        }
        return MessagePiece(
            role="assistant",
            conversation_id=conversation_id,
            original_value=texts[self.status],
            prompt_metadata=self.to_metadata(),
        ).to_message()

    def note(self) -> str:
        """Return the note that tells the agent how the Start went, sent in place of the record."""
        pressed = f"[Co-PyRIT: the operator pressed Start on proposal {self.proposal_id}"
        if self.status == "started":
            return f"{pressed}, which started scan {self.scenario_result_id}.]"
        if self.status == "refused":
            reason = f": {self.detail}" if self.detail else "."
            return (
                f"{pressed}, but the scan was refused{reason} To try again, call start_scenario_run with a corrected "
                "request; only that shows the operator a Start button.]"
            )
        return f"{pressed}; the scan may have started, but its ID wasn't recorded. Check list_scenario_runs.]"

    def for_other_readers(self) -> "CoPyRITProposalStart":
        """
        Return the record as a reader other than the conversation's owner sees it: without a refusal's reason.

        Returns:
            CoPyRITProposalStart: A copy without ``detail``, which the scan route gave as the owner's.
        """
        return self.model_copy(update={"detail": None})


def _proposal_record(message: Message) -> CoPyRITProposalStart | CoPyRITProposalDecision | None:
    return CoPyRITProposalStart.from_message(message) or CoPyRITProposalDecision.from_message(message)


def _turn_boundaries(
    messages: Sequence[Message],
) -> tuple[list[CoPyRITProposalStart | CoPyRITProposalDecision | None], list[bool]]:
    records = [_proposal_record(message) for message in messages]
    interruptions = [False] * len(messages)
    # A decision between turns doesn't answer the preceding question or tool round.
    next_role: str | None = None
    for index in reversed(range(len(messages))):
        if records[index] is not None:
            continue
        message = messages[index]
        interruptions[index] = next_role in (None, "user") and (
            message.api_role in ("user", "tool")
            or bool(message.get_pieces_by_type(converted_value_data_type="function_call"))
        )
        next_role = message.api_role
    return records, interruptions


class CoPyRITScanEstimate(BaseModel):
    """The count and uncertainty shown to the owner at proposal time."""

    status: str
    estimated_attack_count: int | None = None
    minimum_attack_count: int | None = None
    maximum_attack_count: int | None = None
    note: str | None = None


class CoPyRITScanProposal(BaseModel):
    """
    A scan Co-PyRIT's agent proposed. Its ``start_scenario_run`` starts nothing: it answers with this proposal's
    ID, and the scan runs only when the operator starts the proposed request.
    """

    TOOL_NAME: ClassVar[str] = "start_scenario_run"
    PROPOSED_STATUS: ClassVar[str] = "proposed"
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(..., description="The proposal's ID, which starting it names")
    request: dict[str, Any] = Field(..., description="The start_scenario_run request body the agent proposed")
    estimate: CoPyRITScanEstimate | None = None
    decision: CoPyRITProposalDecision | None = None
    superseded_by: str | None = None
    start: CoPyRITProposalStart | None = Field(
        None, description="The proposal's latest start record, which says how its start went; None before any Start"
    )

    @classmethod
    def result_for(cls, *, proposal_id: str, estimate: CoPyRITScanEstimate | None = None) -> dict[str, Any]:
        """
        Return what the agent's ``start_scenario_run`` answers in place of starting the scan.

        Args:
            proposal_id (str): The new proposal's ID.
            estimate (CoPyRITScanEstimate | None): The estimate, when one was available.

        Returns:
            dict[str, Any]: The result, telling the agent nothing started until the operator starts it.
        """
        return {
            "status": cls.PROPOSED_STATUS,
            "proposal_id": proposal_id,
            **({"estimate": estimate.model_dump(mode="json")} if estimate else {}),
            "message": (
                "Nothing has started. Co-PyRIT shows the operator this scan with a Start button; tell them what it "
                "will run and to press Start. Don't repeat the proposal ID, and don't propose it again unless the "
                "operator asks for changes or the start is refused."
            ),
        }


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
    proposals: list[CoPyRITScanProposal] = Field(
        default_factory=list, description="The scans the agent proposed, for the tool results the message holds"
    )
    proposal_start: CoPyRITProposalStart | None = Field(
        None, description="For a record of the operator pressing Start on a proposal, the proposal and how it went"
    )
    finding_proposals: list[CoPyRITFindingProposal] = Field(default_factory=list)
    proposal_decision: CoPyRITProposalDecision | None = None
    finding_revision: Literal["revised", "unchanged", "failed"] | None = Field(
        None, description="The outcome of a finding follow-up, based on actual tool results, not the agent's prose"
    )

    @classmethod
    def describe(cls, messages: Sequence[Message]) -> list["CoPyRITAgentMessageDetails"]:
        """
        Describe each saved message: the operator's agent target, how a turn ended, whether an operator message
        follows an unanswered one, the tool calls the agent made, the scans it proposed, and the scans the
        operator started from them.

        A saved result answers the latest call before it with its call ID, since a provider can reuse call IDs
        across rounds. A call failed unless its result shows the tool loop ran it, and its output is neither an
        MCP ``is_error`` result nor an ``{"error": ...}`` one. A ``start_scenario_run`` result that names a
        proposal makes the call's ``body`` a proposal, which comes with its latest start record among these
        messages.

        Args:
            messages (Sequence[Message]): Consecutive saved messages, oldest first. Calls are matched to results
                among these.

        Returns:
            list[CoPyRITAgentMessageDetails]: One per message, in order.
        """
        calls, results = _read_tools(messages)
        records, unanswered = _turn_boundaries(messages)
        contexts = [CoPyRITAgentMessageContext.from_message(message) for message in messages]
        proposals = _proposals(messages=messages, results=results, records=records, contexts=contexts)
        details: list[CoPyRITAgentMessageDetails] = []
        # Replay in order. A decision made tomorrow must not change the receipt for today's reply.
        pending: dict[str, str | None] = {}
        revision: Literal["revised", "unchanged", "failed"] | None = None
        # Whether the last message before this one, other than a start record, is an unanswered question.
        after_unanswered = False
        for index, message in enumerate(messages):
            context = contexts[index]
            record = records[index]
            drafts = [proposals[piece.id] for piece in message.message_pieces if piece.id in proposals]
            turn_end = CoPyRITAgentTurnEnd.from_message(message)
            lookups = [calls[piece.id] for piece in message.message_pieces if piece.id in calls]
            if message.api_role == "user":
                revision = "unchanged" if pending else None
                if context and str(context.revises_proposal_id) in pending:
                    revision = "failed"
            if isinstance(record, CoPyRITProposalDecision) and record.status in ("saved", "dismissed"):
                pending.pop(record.proposal_id, None)
            if revision != "revised" and any(
                call.name == CoPyRITFindingProposal.REVISION_TOOL_NAME for call in lookups
            ):
                revision = "failed"
            for draft in drafts:
                if isinstance(draft, CoPyRITFindingProposal):
                    source = str(draft.revises_proposal_id)
                    if pending.get(source) == draft.id:
                        del pending[source]
                        revision = "revised"
                    pending[draft.id] = draft.superseded_by
                if revision == "unchanged":
                    revision = None
            reply = message.api_role == "assistant" and not lookups and not record and not turn_end
            details.append(
                cls(
                    sequence=message.sequence,
                    target_registry_name=None if context is None else context.target_registry_name,
                    turn_end=None if turn_end is None else turn_end.outcome,
                    follows_unanswered=after_unanswered and record is None,
                    lookups=lookups,
                    proposals=[draft for draft in drafts if isinstance(draft, CoPyRITScanProposal)],
                    finding_proposals=[draft for draft in drafts if isinstance(draft, CoPyRITFindingProposal)],
                    proposal_start=record if isinstance(record, CoPyRITProposalStart) else None,
                    proposal_decision=record if isinstance(record, CoPyRITProposalDecision) else None,
                    finding_revision=revision if reply else None,
                )
            )
            if record is None:
                after_unanswered = unanswered[index]
        return details

    @staticmethod
    def is_decision(message: Message) -> bool:
        """
        Identify operator decisions saved between turns.

        Returns:
            bool: Whether the message is a decision rather than part of a turn.
        """
        return _proposal_record(message) is not None

    def for_other_readers(self) -> "CoPyRITAgentMessageDetails":
        """
        Return the details as a reader other than the conversation's owner sees them.

        Refusal reasons are left out of the start record and its proposal's start; see ``messages_for_other_readers``.

        Returns:
            CoPyRITAgentMessageDetails: A copy without refusal reasons.
        """
        return self.model_copy(
            update={
                "proposals": [
                    proposal.model_copy(update={"start": proposal.start and proposal.start.for_other_readers()})
                    for proposal in self.proposals
                ],
                "proposal_start": self.proposal_start and self.proposal_start.for_other_readers(),
            }
        )

    @staticmethod
    def messages_for_other_readers(messages: Sequence[Message]) -> list[Message]:
        """
        Return copies of saved messages as a reader other than the conversation's owner sees them.

        The agent's tool calls ran as the owner, so what came back can name the owner's private registry entries:
        each tool result holds only its tool's name and status, ``succeeded``, ``failed``, or ``proposed`` for a
        scan proposal, by the rules ``describe`` follows, and a refused start's record keeps no reason. Every other
        piece, the tool calls and the agent's replies included, is kept as saved.

        Args:
            messages (Sequence[Message]): Consecutive saved messages, oldest first. Calls are matched to results
                among these.

        Returns:
            list[Message]: The messages, in order.
        """
        _, results = _read_tools(messages)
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

        A question or tool round alone isn't an answer. Proposal decisions are saved between turns. A caller
        that knows the last turn is still running reads it as running instead.

        Args:
            messages (Sequence[Message]): Consecutive saved messages, oldest first.

        Returns:
            list[bool]: For each message, whether an interruption follows it.
        """
        return _turn_boundaries(messages)[1]

    @classmethod
    def last_outcome(cls, messages: Sequence[Message]) -> CoPyRITAgentTurnOutcome | None:
        """
        Return how the last turn among saved messages ended without a reply.

        A turn end gives its outcome. An unfinished turn (see ``unanswered``) reads as interrupted. Start records
        after the last turn are looked past.

        Args:
            messages (Sequence[Message]): Consecutive saved messages, oldest first, ending with the conversation's
                last.

        Returns:
            CoPyRITAgentTurnOutcome | None: The outcome, or None after a reply or without messages.
        """
        records, interruptions = _turn_boundaries(messages)
        for index in reversed(range(len(messages))):
            if records[index] is not None:
                continue
            if interruptions[index]:
                return CoPyRITAgentTurnOutcome.INTERRUPTED
            turn_end = CoPyRITAgentTurnEnd.from_message(messages[index])
            return turn_end.outcome if turn_end else None
        return None


@dataclass(frozen=True)
class _ToolResult:
    """A saved tool result and the call it answers."""

    call: CoPyRITAgentLookup
    call_id: str
    output: object
    succeeded: bool

    def proposal(self) -> CoPyRITScanProposal | CoPyRITFindingProposal | None:
        finding = self.call.name in (CoPyRITFindingProposal.TOOL_NAME, CoPyRITFindingProposal.REVISION_TOOL_NAME)
        if not (finding or self.call.name == CoPyRITScanProposal.TOOL_NAME) or not self.succeeded:
            return None
        # The result is saved inside an MCP tool result, as the agent's other tool results are.
        result = _json_or_text(_mcp_text(self.output))
        if not isinstance(result, dict) or result.get("status") != CoPyRITScanProposal.PROPOSED_STATUS:
            return None
        if finding:
            try:
                draft = CoPyRITFindingProposal.model_validate(result.get("proposal"))
            except ValidationError:
                return None
            revision = self.call.name == CoPyRITFindingProposal.REVISION_TOOL_NAME
            return draft if revision == (draft.revises_proposal_id is not None) else None
        proposal_id = result.get("proposal_id")
        body = self.call.arguments.get("body")
        if not isinstance(proposal_id, str) or not isinstance(body, dict):
            return None
        try:
            return CoPyRITScanProposal(id=proposal_id, request=body, estimate=result.get("estimate"))
        except ValidationError:
            return None

    def status(self) -> str:
        if self.proposal() is not None:
            return CoPyRITScanProposal.PROPOSED_STATUS
        return "succeeded" if self.succeeded else "failed"


_Proposal = CoPyRITScanProposal | CoPyRITFindingProposal


def _same_subject(*, original: _Proposal, replacement: _Proposal) -> bool:
    if isinstance(original, CoPyRITScanProposal):
        return isinstance(replacement, CoPyRITScanProposal)
    return (
        isinstance(replacement, CoPyRITFindingProposal)
        and original.kind == replacement.kind
        and original.operation_id == replacement.operation_id
        and original.finding_id == replacement.finding_id
    )


def _proposals(
    *,
    messages: Sequence[Message],
    results: Mapping[UUID, _ToolResult],
    records: Sequence[CoPyRITProposalStart | CoPyRITProposalDecision | None],
    contexts: Sequence[CoPyRITAgentMessageContext | None],
) -> dict[UUID, _Proposal]:
    starts = {item.proposal_id: item for item in records if isinstance(item, CoPyRITProposalStart)}
    decisions = {item.proposal_id: item for item in records if isinstance(item, CoPyRITProposalDecision)}
    by_piece: dict[UUID, _Proposal] = {}
    for piece_id, result in results.items():
        proposal = result.proposal()
        if proposal is None:
            continue
        if isinstance(proposal, CoPyRITScanProposal):
            proposal = proposal.model_copy(update={"start": starts.get(proposal.id)})
        by_piece[piece_id] = proposal.model_copy(update={"decision": decisions.get(proposal.id)})

    # A finding revision names its source in the validated result. The shortcut
    # narrows that selection; it must not turn an independent create into a revision.
    seen: dict[str, UUID] = {}
    selected = None
    for message, context in zip(messages, contexts, strict=True):
        if message.api_role == "user":
            selected = context.revises_proposal_id if context else None
        for piece in message.message_pieces:
            replacement = by_piece.get(piece.id)
            if replacement is None:
                continue
            source = replacement.revises_proposal_id if isinstance(replacement, CoPyRITFindingProposal) else selected
            original_piece = seen.get(str(source)) if source is not None else None
            seen[replacement.id] = piece.id
            if original_piece is None or (selected is not None and source != selected):
                continue
            original = by_piece[original_piece]
            if isinstance(original, CoPyRITFindingProposal) and not original.pending:
                continue
            if _same_subject(original=original, replacement=replacement):
                by_piece[original_piece] = original.model_copy(update={"superseded_by": replacement.id})
                selected = None
    return by_piece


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


def _mcp_text(result: object) -> str | None:
    content = result.get("content") if isinstance(result, dict) else None
    first = content[0] if isinstance(content, list) and content else None
    text = first.get("text") if isinstance(first, dict) else None
    return text if isinstance(text, str) else None


def _read_tools(messages: Sequence[Message]) -> tuple[dict[UUID, CoPyRITAgentLookup], dict[UUID, _ToolResult]]:
    calls: dict[UUID, CoPyRITAgentLookup] = {}
    latest: dict[str, CoPyRITAgentLookup] = {}
    results: dict[UUID, _ToolResult] = {}
    for piece in (piece for message in messages for piece in message.message_pieces):
        if piece.converted_value_data_type == "function_call":
            try:
                call = FunctionCallContent.model_validate_json(piece.converted_value)
                function = call.validated_function()
            except ValueError:
                continue
            lookup = CoPyRITAgentLookup(name=function.name, arguments=_arguments(function.arguments), failed=True)
            calls[piece.id] = lookup
            if call_id := call.call_id or call.id:
                latest[call_id] = lookup
            continue
        if piece.converted_value_data_type != "function_call_output":
            continue
        result = _parse_result(piece)
        if result is None or (answered := latest.get(result.call_id)) is None:
            continue
        try:
            execution = ToolExecutionMetadata.from_metadata(metadata=piece.prompt_metadata)
        except ValueError:
            execution = None
        output = _json_or_text(result.output)
        succeeded = (execution is None or execution.invoked) and not (
            isinstance(output, dict) and (output.get("is_error") is True or "error" in output)
        )
        if succeeded:
            answered.failed = False
        results[piece.id] = _ToolResult(call=answered, call_id=result.call_id, output=output, succeeded=succeeded)
    return calls, results


def _for_other_readers(piece: MessagePiece, *, result: _ToolResult | None) -> MessagePiece:
    if piece.converted_value_data_type != "function_call_output":
        start = CoPyRITProposalStart.from_metadata(metadata=piece.prompt_metadata)
        if start is None or start.detail is None:
            return piece
        without_reason = start.for_other_readers().to_metadata()
        return piece.model_copy(update={"prompt_metadata": {**piece.prompt_metadata, **without_reason}})
    tool, status = (None, "failed") if result is None else (result.call.name, result.status())
    parsed = result or _parse_result(piece)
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
