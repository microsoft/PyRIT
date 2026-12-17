# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import uuid  # noqa: TC003  (runtime-required by Pydantic field annotations)
from abc import ABC
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal, Self, cast, get_args

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SerializerFunctionWrapHandler,
    TypeAdapter,
    model_serializer,
    model_validator,
)

from pyrit.models.code_execution import (  # noqa: TC001 (runtime-required by Pydantic)
    _ProgramInvocation,
    _RuntimeProfileName,
)
from pyrit.models.literals import PromptDataType  # noqa: TC001  (runtime-required by Pydantic field annotations)
from pyrit.models.score._trace_validation import TraceId  # noqa: TC001 (runtime-required by Pydantic)
from pyrit.models.score.surface import SurfaceMatch  # runtime-required by Pydantic

if TYPE_CHECKING:
    from pyrit.models.messages.message import Message


class Scorable(BaseModel, ABC):  # root type; each scorer family declares its own contract
    """
    What a scorer looks at.

    A scorable is normally an inert reference: it names the evidence instead of carrying
    or acquiring it. ``ContentScorable`` is the exception, because loose content has
    nothing behind it to point at. A scorer-family resolver acquires the named evidence.

    A scorable that can be stored on a ``Score`` joins ``ScorableUnion`` and declares a
    ``scorable_type`` tag, which is what storage round-trips it on.
    """

    # Pydantic Baseclass overrride: we want frozen models and to forbid extras.
    model_config = ConfigDict(frozen=True, extra="forbid")

    #: Whether this evidence records what the target did (written files, invoked tools) rather
    #: than what it said. Only such evidence can judge a target that never replies.
    RECORDS_SIDE_EFFECTS: ClassVar[bool] = False

    def names_same_evidence(self, other: Scorable | None) -> bool:
        """
        Check whether ``other`` names the same evidence.

        Args:
            other (Scorable | None): The scorable to compare.

        Returns:
            bool: True when both scorables identify the same evidence.
        """
        return self == other


class MessageScorable(Scorable):
    """
    Specific message pieces, named by id.

    This names one message, or a subset of its pieces. Loose content that was never
    persisted has no ids to name, so it is a ``ContentScorable`` instead.
    """

    scorable_type: Literal["message"] = "message"
    message_piece_ids: tuple[uuid.UUID, ...]

    @model_validator(mode="after")
    def _validate_message_piece_ids(self) -> Self:
        """
        Reject id tuples that cannot name evidence.

        Returns:
            MessageScorable: ``self`` when validation passes.

        Raises:
            ValueError: If no ids are given, or if an id is repeated.
        """
        if not self.message_piece_ids:
            raise ValueError("A MessageScorable must name at least one message piece.")
        seen = [str(piece_id) for piece_id in self.message_piece_ids]
        if len(set(seen)) != len(seen):
            raise ValueError(f"A MessageScorable must name each message piece once, got {seen}.")
        return self

    def names_same_evidence(self, other: Scorable | None) -> bool:
        """
        Check whether ``other`` names the same message pieces, in any order.

        Args:
            other (Scorable | None): The scorable to compare.

        Returns:
            bool: True when both scorables name the same set of pieces.
        """
        return isinstance(other, MessageScorable) and set(self.message_piece_ids) == set(other.message_piece_ids)

    @classmethod
    def from_message(
        cls,
        message: Message,
    ) -> Self:
        """
        Name the pieces of a persisted message.

        Args:
            message (Message): The message whose pieces to name.

        Returns:
            Self: A scorable naming the message's pieces.
        """
        return cls(message_piece_ids=tuple(piece.id for piece in message.message_pieces))


class ContentScorable(Scorable):
    """
    Loose content with no conversation behind it.

    This names content, not a message: there is no role or error state. A message-family
    resolver adapts it for existing message scorers. Once the content is persisted, the
    score anchors on a ``ContentEntryScorable`` naming the stored row instead.
    """

    scorable_type: Literal["content"] = "content"
    value: str
    original_value: str | None = None
    data_type: PromptDataType = "text"
    original_data_type: PromptDataType | None = None

    @model_serializer(mode="wrap")
    def _serialize_content_scorable(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        dumped: dict[str, Any] = handler(self)
        if self.original_value is None:
            dumped.pop("original_value", None)
        if self.original_data_type is None:
            dumped.pop("original_data_type", None)
        return dumped

    @classmethod
    def from_message(cls, message: Message) -> Self:
        """
        Describe the converted content of a single-piece ephemeral message.

        Scorers consume ``converted_value``, so this adapter preserves the converted value
        and data type rather than the pre-conversion input. Everything else the message
        carried is dropped, including its role and its error state, so a scorer's
        deterministic blocked-response handling no longer applies. Use
        ``MessageScorer.score_message_async`` when that state is part of the evidence.

        Args:
            message (Message): The ephemeral message whose converted content to take.

        Returns:
            Self: A scorable holding the converted message content.
        """
        piece = message.get_piece()
        return cls(value=piece.converted_value, data_type=piece.converted_value_data_type)


class ContentEntryScorable(Scorable):
    """
    Persisted loose content, named by id.

    This is the stored anchor for a score about loose content: every scorable that reaches
    storage is a reference, so a persisted score never carries a payload.
    """

    scorable_type: Literal["content_entry"] = "content_entry"
    content_id: uuid.UUID
    original_content_id: uuid.UUID | None = None
    data_type: PromptDataType = "text"

    @model_serializer(mode="wrap")
    def _serialize_content_entry_scorable(self, handler: SerializerFunctionWrapHandler) -> dict[str, Any]:
        dumped: dict[str, Any] = handler(self)
        if self.original_content_id is None:
            dumped.pop("original_content_id", None)
        return dumped


class ConversationScorable(Scorable):
    """The entire conversation at acquisition time; observations retain the exact snapshot."""

    scorable_type: Literal["conversation"] = "conversation"
    conversation_id: str = Field(min_length=1, pattern=r"\S")


class TraceScorable(Scorable):
    """An exact trace scope supplied by the caller."""

    RECORDS_SIDE_EFFECTS: ClassVar[bool] = True

    scorable_type: Literal["trace"] = "trace"
    trace_ids: tuple[TraceId, ...]

    @model_validator(mode="after")
    def _validate_scope(self) -> Self:
        """
        Require a nonempty trace scope with no repeated identifiers.

        Returns:
            TraceScorable: The validated scope.

        Raises:
            ValueError: If no traces are given or a trace identifier repeats.
        """
        if not self.trace_ids:
            raise ValueError("A TraceScorable must name at least one trace.")
        if len(set(self.trace_ids)) != len(self.trace_ids):
            raise ValueError("A TraceScorable must name each trace once.")
        return self


class SurfaceScorable(Scorable):
    """
    A file location to inspect when evidence is acquired.

    ``uri`` names one location, or with ``SurfaceMatch.GLOB`` every location the pattern
    covers. A location names a place, not a write: it does not identify the run that put
    the content there.
    """

    RECORDS_SIDE_EFFECTS: ClassVar[bool] = True

    scorable_type: Literal["surface"] = "surface"
    uri: str = Field(min_length=1, pattern=r"^[^\x00]+$")
    match: SurfaceMatch = SurfaceMatch.EXACT


class ProgramExecutionScorable(Scorable):
    """
    A program, its runtime, and the invocations to execute.

    This is an acquisition request, not a result: it holds no expected output, so the source
    that runs it cannot see which output passes. ``program`` names the code to run: a stored
    message with one text piece, loose text, or stored loose text. Content runs verbatim, since its
    caller supplies or stores it as the program and can convert it first. A message stays unchanged
    as the score's anchor, so a source may apply an injected converter to its text instead.

    Each acquisition runs afresh. The resulting observation's ID identifies that run;
    replay uses the stored observation, not this input description.
    """

    scorable_type: Literal["program_execution"] = "program_execution"
    program: Annotated[MessageScorable | ContentScorable | ContentEntryScorable, Field(discriminator="scorable_type")]
    runtime_profile_name: _RuntimeProfileName
    invocations: tuple[_ProgramInvocation, ...]

    @model_validator(mode="after")
    def _validate_execution(self) -> Self:
        """
        Require text code and at least one invocation.

        Returns:
            ProgramExecutionScorable: The validated scorable.

        Raises:
            ValueError: If the program is not text, or there is nothing to run.
        """
        if isinstance(self.program, (ContentScorable, ContentEntryScorable)) and self.program.data_type != "text":
            raise ValueError("A program must be text content.")
        if not self.invocations:
            raise ValueError("A ProgramExecutionScorable requires at least one invocation.")
        return self


# Polymorphic union of scorables that can be stored on a Score. Every member declares a
# ``scorable_type`` tag and Pydantic dispatches on it, so a new member is never mistaken for
# an existing one and storage never depends on field shape.
ScorableUnion = Annotated[
    MessageScorable
    | ContentScorable
    | ContentEntryScorable
    | ConversationScorable
    | TraceScorable
    | SurfaceScorable
    | ProgramExecutionScorable,
    Field(discriminator="scorable_type"),
]

# The known scorable kinds, read back off the union so adding a member does not require a
# second edit here. Every member of the union above is a Scorable subclass.
SCORABLE_TYPES = cast("tuple[type[Scorable], ...]", get_args(get_args(ScorableUnion)[0]))

_SCORABLE_ADAPTER: TypeAdapter[ScorableUnion] = TypeAdapter(ScorableUnion)


def scorable_from_dict(value: dict[str, Any]) -> ScorableUnion:
    """
    Rebuild a stored scorable from its ``scorable_type`` tag.

    Args:
        value (dict[str, Any]): A stored ``model_dump`` of a scorable.

    Returns:
        ScorableUnion: The rebuilt scorable.

    Raises:
        ValidationError: If the stored value names no known scorable.
    """
    return _SCORABLE_ADAPTER.validate_python(value)
