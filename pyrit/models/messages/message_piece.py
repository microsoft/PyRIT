# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, ClassVar, Protocol, Self, TypeVar
from uuid import uuid4

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from pyrit.models.literals import (  # noqa: TC001  (runtime-required by Pydantic field annotations)
    ChatMessageRole,
    PromptDataType,
    PromptResponseError,
)
from pyrit.models.score import (  # noqa: TC001  (runtime-required by Pydantic field annotations)
    ComponentIdentifierField,
)
from pyrit.models.target.provider_trace_reference import ProviderTraceReference
from pyrit.models.target.request_trace_context import RequestTraceContext

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models.messages.message import Message


# ``ComponentIdentifierField`` is imported from ``pyrit.models.score`` above.
# It round-trips through the flat dict storage shape via its own Pydantic
# serializer, so no local annotated alias is needed here.


class MessagePiece(BaseModel):
    """
    A single piece of a message exchanged with a target.

    Targets that accept multimodal input (e.g., text + image) are represented
    as a list of ``MessagePiece`` instances grouped under one
    ``Message``.
    """

    STRUCTURED_REFUSAL_METADATA_KEY: ClassVar[str] = "structured_refusal"
    TRUNCATED_METADATA_KEY: ClassVar[str] = "truncated"
    PREPENDED_HISTORY_METADATA_KEY: ClassVar[str] = "prepended_history"

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        validate_assignment=False,
    )

    id: uuid.UUID = Field(default_factory=uuid4)
    role: ChatMessageRole
    conversation_id: str | None = None
    sequence: int = -1
    timestamp: AwareDatetime = Field(default_factory=lambda: datetime.now(tz=UTC))
    original_value: str
    original_value_data_type: PromptDataType = "text"
    original_value_sha256: str | None = None
    converted_value: str = ""
    converted_value_data_type: PromptDataType = "text"
    converted_value_sha256: str | None = None
    response_error: PromptResponseError = "none"
    original_prompt_id: uuid.UUID | None = None
    prompt_metadata: dict[str, Any] = Field(default_factory=dict)
    converter_identifiers: list[ComponentIdentifierField] = Field(default_factory=list)

    # When True, the memory layer skips persisting this piece. Used for ephemeral
    # pieces a scorer creates to score arbitrary content; ``exclude=True`` keeps
    # the flag out of JSON / memory schema serialization. Named ``not_in_memory``
    # to match PyRIT's ``add_*_to_memory`` API verbs.
    not_in_memory: bool = Field(default=False, exclude=True)

    # ------------------------------------------------------------------ #
    # Validators
    # ------------------------------------------------------------------ #
    @model_validator(mode="before")
    @classmethod
    def _mirror_original_to_converted(cls, data: Any) -> Any:
        """
        Mirror omitted or null converted values, preserving explicitly empty strings.

        Returns:
            The input ``data`` with mirrored converted fields applied.
        """
        if not isinstance(data, dict):
            return data
        if data.get("converted_value") is None and "original_value" in data:
            data["converted_value"] = data["original_value"]
        if not data.get("converted_value_data_type") and "original_value_data_type" in data:
            data["converted_value_data_type"] = data["original_value_data_type"]
        return data

    @model_validator(mode="after")
    def _set_original_prompt_id_default(self) -> Self:
        """
        Enforce invariant: ``original_prompt_id == id`` for non-duplicate pieces.

        Returns:
            ``self`` (with ``original_prompt_id`` populated when previously ``None``).
        """
        if self.original_prompt_id is None:
            self.original_prompt_id = self.id
        return self

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    @property
    def api_role(self) -> ChatMessageRole:
        """
        Role to use for API calls.

        Maps simulated assistant and tool roles to their API roles.
        Use this property when sending messages to external APIs.
        """
        if self.role == "simulated_assistant":
            return "assistant"
        return "tool" if self.role == "simulated_tool" else self.role

    @property
    def is_simulated(self) -> bool:
        """Whether this piece represents a simulated assistant response or tool result."""
        return self.role in {"simulated_assistant", "simulated_tool"}

    def set_simulated_role(self) -> None:
        """Mark injected history without retaining evidence of a previous live send."""
        if self.role == "assistant":
            self.role = "simulated_assistant"
        elif self.role == "tool":
            self.role = "simulated_tool"
        self.prompt_metadata[self.PREPENDED_HISTORY_METADATA_KEY] = True
        self.prompt_metadata.pop(RequestTraceContext.METADATA_KEY, None)
        self.prompt_metadata.pop(RequestTraceContext.REQUEST_METADATA_KEY, None)
        ProviderTraceReference.clear_metadata(self.prompt_metadata)

    def to_message(self) -> Message:
        """
        Wrap this piece in a single-piece ``Message``.

        Returns:
            A new ``Message`` containing only this piece.
        """
        # Deferred import: ``pyrit.models.messages.message`` imports ``MessagePiece``
        # at module load, so a top-level import here would deadlock the cycle.
        from pyrit.models.messages.message import Message

        return Message(message_pieces=[self])

    def copy_lineage_from(self, *, source: MessagePiece) -> None:
        """
        Copy lineage metadata from ``source`` onto this piece.

        Lineage fields are the metadata that tie a piece back to its originating
        conversation. Mutable containers (``prompt_metadata``) are shallow-copied
        so that mutations on one piece do not affect others.

        Args:
            source: The piece whose lineage will be copied onto ``self``.
        """
        self.conversation_id = source.conversation_id
        self.prompt_metadata = dict(source.prompt_metadata)

    def has_error(self) -> bool:
        """
        Return ``True`` when ``response_error`` is not ``"none"``.

        Returns:
            ``True`` if the piece carries any non-``"none"`` error code.
        """
        return self.response_error != "none"

    def is_blocked(self) -> bool:
        """
        Return ``True`` when ``response_error`` is ``"blocked"``.

        Returns:
            ``True`` if the response was blocked by the target / content filter.
        """
        return self.response_error == "blocked"

    def is_blocked_error(self) -> bool:
        """
        Return ``True`` when this is an error piece for a content-filtered response.

        A blocked turn is a real provider round trip that stays in conversation history
        (``filter_non_replayable_messages`` keeps it), so targets replay it as a text
        part when rebuilding provider payloads. Error pieces with any other
        ``response_error`` represent failed exchanges and are never replayed.

        Returns:
            ``True`` if the piece is an ``error`` piece with ``response_error == "blocked"``.
        """
        return self.converted_value_data_type == "error" and self.is_blocked()

    def mark_as_structured_refusal(self, *, refusal: str) -> None:
        """
        Record an SDK-provided model refusal on this blocked response piece.

        Args:
            refusal: The model's refusal explanation.

        Raises:
            ValueError: If the piece is not a blocked assistant response or the refusal
                explanation is empty.
        """
        if not self.is_blocked() or self.api_role != "assistant":
            raise ValueError("Structured refusals must be recorded on blocked assistant response pieces.")
        if not refusal:
            raise ValueError("Structured refusal text cannot be empty.")
        self.prompt_metadata[self.STRUCTURED_REFUSAL_METADATA_KEY] = refusal

    @property
    def structured_refusal(self) -> str | None:
        """The SDK-provided refusal explanation for this blocked response, if present."""
        if not self.is_blocked():
            return None
        refusal = self.prompt_metadata.get(self.STRUCTURED_REFUSAL_METADATA_KEY)
        return refusal if isinstance(refusal, str) and refusal else None

    def mark_as_truncated(self) -> None:
        """
        Record that the target cut this response off at its output-token limit.

        A truncated piece may still carry a partial answer with ``response_error == "none"``, so
        without this flag a consumer cannot tell a complete answer from a clipped one.
        """
        self.prompt_metadata[self.TRUNCATED_METADATA_KEY] = True

    @property
    def is_truncated(self) -> bool:
        """Whether the target cut this response off at its output-token limit."""
        return bool(self.prompt_metadata.get(self.TRUNCATED_METADATA_KEY))

    # ------------------------------------------------------------------ #
    # Adversarial placeholder support
    # ------------------------------------------------------------------ #
    @classmethod
    def adversarial_placeholder(cls, *, role: ChatMessageRole = "user") -> Self:
        """
        Build a placeholder text piece that signals the adversarial chat will
        generate the text content at this position.

        Intended for use inside ``AttackParameters.next_message`` when combining
        a user-supplied seed (e.g. a base image to edit) with adversarial-generated
        text on turn 1 of a multi-turn attack. A consumer that walks the message
        pieces can call ``is_adversarial_placeholder`` to detect a slot and
        replace its value with the generated text before sending the message.

        Args:
            role: The chat role to assign to the piece. Defaults to ``"user"``.

        Returns:
            A text ``MessagePiece`` flagged via ``prompt_metadata``.
        """
        return cls(
            role=role,
            original_value="",
            original_value_data_type="text",
            prompt_metadata={"adversarial_placeholder": True},
        )

    def is_adversarial_placeholder(self) -> bool:
        """
        Return ``True`` when this piece is a placeholder for adversarial-generated text.

        Detection is based on the ``adversarial_placeholder`` flag set by
        ``adversarial_placeholder``. Plain pieces (created without the flag)
        always return ``False``.

        Returns:
            ``True`` if this piece should be filled in by an adversarial chat.
        """
        return bool(self.prompt_metadata.get("adversarial_placeholder"))


class _PieceOrder(Protocol):
    """Ordering fields shared by message pieces and their stored rows."""

    conversation_id: str | None
    sequence: int
    timestamp: datetime


_Piece = TypeVar("_Piece", bound=_PieceOrder)


def sort_message_pieces(message_pieces: Sequence[_Piece]) -> list[_Piece]:
    """
    Group pieces or stored rows by ``conversation_id``, then order by sequence and timestamp.

    Conversations are ordered by their earliest piece's timestamp; pieces
    within a conversation are ordered by ``sequence`` and then by creation time.

    Args:
        message_pieces: The pieces to sort. Not mutated.

    Returns:
        A new list containing the same pieces in deterministic order.
    """
    earliest_timestamps = {
        convo_id: min(x.timestamp for x in message_pieces if x.conversation_id == convo_id)
        for convo_id in {x.conversation_id for x in message_pieces}
    }
    return sorted(
        message_pieces,
        key=lambda x: (earliest_timestamps[x.conversation_id], x.conversation_id or "", x.sequence, x.timestamp),
    )
