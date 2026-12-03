# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from typing import Annotated, ClassVar
from uuid import UUID, uuid4

from pydantic import AfterValidator, AwareDatetime, BaseModel, ConfigDict, Field

from pyrit.models.messages.message import Message
from pyrit.models.messages.message_piece import MessagePiece


def _utf16_bound(limit: int) -> AfterValidator:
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


def _reject_blank(value: str) -> str:
    """
    Reject a blank string without normalizing it.

    Returns:
        str: The original value.

    Raises:
        ValueError: If the value is blank.
    """
    if not value.strip():
        raise ValueError("Must not be blank.")
    return value


class AgentConversation(BaseModel):
    """
    A saved conversation between an operator and the agent. Its messages are stored separately.

    ``operator`` is the label people see. ``owner_principal`` is the caller principal that started the
    conversation (see ``pyrit.auth``); only a caller with the same principal can continue it.
    """

    model_config = ConfigDict(extra="forbid")

    id: UUID = Field(default_factory=uuid4)
    operator: Annotated[str, AfterValidator(_reject_blank), _utf16_bound(128)] | None = None
    owner_principal: Annotated[str, AfterValidator(_reject_blank), _utf16_bound(128)] | None = None
    title: Annotated[str, AfterValidator(_reject_blank), _utf16_bound(200)]
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentTurnOutcome(StrEnum):
    """How an agent turn ended without a reply."""

    STOPPED = "stopped"
    FAILED = "failed"
    INTERRUPTED = "interrupted"


class AgentTurnEnd:
    """
    The saved record of an agent turn that ended without a reply.

    It is an assistant ``error`` piece with ``response_error="processing"``, as PyRIT saves a failed send. The
    outcome, and any scans the turn's agent started, are stored in ``prompt_metadata``.
    """

    METADATA_KEY: ClassVar[str] = "agent_turn_outcome"
    SCANS_METADATA_KEY: ClassVar[str] = "agent_turn_scans"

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
            AgentTurnOutcome | None: The outcome, or None when the message isn't a turn end.

        Raises:
            ValueError: If the stored outcome isn't a known one.
        """
        stored = message.get_piece().prompt_metadata.get(cls.METADATA_KEY)
        return None if stored is None else AgentTurnOutcome(stored)

    @classmethod
    def get_scans(cls, message: Message) -> list[str | None]:
        """
        Read the scans a turn's agent started from its turn-end message.

        Args:
            message (Message): A turn-end message.

        Returns:
            list[str | None]: Each scan's scenario result ID, or None when a start's ID never arrived.
        """
        return list(message.get_piece().prompt_metadata.get(cls.SCANS_METADATA_KEY, []))
