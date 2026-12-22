# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from pyrit.models import ProviderTraceReference, RequestGenerationConfig, RequestGenerationInfo, RequestTraceContext

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import Message


class TargetSendContext(Protocol):
    """
    Internal contract coordinating one target send with caller-owned state.

    The target's normalization pipeline receives the history ``select_history`` returns, followed by
    the new message. A target that keeps its own session state may send less: ``WebSocketCopilotTarget``
    sends only the new message. ``PromptTarget.send_prompt_async`` saves nothing; the prompt normalizer
    saves the request and responses.
    """

    conversation_id: str

    @property
    def target_invocation_count(self) -> int:
        """
        Number of sends that reached target-specific execution.

        Increase it in ``mark_target_invoked`` and never reset it. The prompt normalizer compares it
        before and after a failed send. If it didn't increase, the normalizer raises without saving
        the request. If it did, the normalizer saves the request with an error response and then
        raises, except that an empty response is saved and returned. A cancelled send saves the
        request, without a response, only if it increased.
        """
        ...

    def begin_send(self) -> None:
        """Acquire caller-owned state for one complete send."""
        ...

    def select_history(self, *, messages: list[Message]) -> list[Message]:
        """
        Return the history this send uses, before the new message.

        The target copies the returned list before appending the new message, so the list itself is
        not changed. The target sets this send's conversation ID on every piece it sends, which can
        include the pieces of the returned messages.

        Args:
            messages: The conversation loaded from memory, without failed exchanges.
        """
        ...

    def mark_target_invoked(self) -> None:
        """Record that target-specific execution has begun."""
        ...

    def finish_send(self, *, succeeded: bool) -> None:
        """Release caller-owned state after the send and record successful delivery."""
        ...


@runtime_checkable
class ToolRoundRecorder(Protocol):
    """
    Optional capability of a ``TargetSendContext`` that receives the rounds of a target's local tool loop.

    A send context without ``record_tool_round`` doesn't receive them.
    """

    def record_tool_round(self, *, messages: Sequence[Message]) -> None:
        """
        Receive a round of the target's local tool loop as soon as every call in it has a result.

        A send that returns also returns these messages. When a send fails or is cancelled, the rounds
        recorded before are all that is left of its tool calls: a round cut short is recorded too, with
        the calls that had not finished answered without running.

        Args:
            messages: The model response with the calls, then one result message per call.
        """
        ...


class ProvidedHistorySendContext(TargetSendContext, ToolRoundRecorder):
    """
    A send context that supplies the given history instead of the conversation in memory.

    For a caller that keeps its conversation outside PyRIT memory. Every send uses this history,
    including any system message, followed by the new message. The rounds of a target's local tool
    loop are kept as they finish, so the caller can show them during a send and save them when it fails.
    """

    def __init__(self, *, conversation_id: str, history: Sequence[Message]) -> None:
        """
        Initialize the context.

        Args:
            conversation_id: The conversation ID of the messages sent with this context.
            history: The history every send uses, before the new message.
        """
        self.conversation_id = conversation_id
        self._history = tuple(history)
        self._target_invocation_count = 0
        self._tool_round_messages: list[Message] = []

    @property
    def target_invocation_count(self) -> int:
        """Number of sends that reached target-specific execution."""
        return self._target_invocation_count

    @property
    def tool_round_messages(self) -> list[Message]:
        """The messages of every tool round recorded by sends with this context, in order."""
        return list(self._tool_round_messages)

    def begin_send(self) -> None:
        """Do nothing: this context keeps no per-send state."""

    def select_history(self, *, messages: list[Message]) -> list[Message]:
        """
        Return the given history, ignoring the conversation in memory.

        Args:
            messages: The conversation loaded from memory.

        Returns:
            A new list of the history this context was created with.
        """
        return list(self._history)

    def mark_target_invoked(self) -> None:
        """Count a send that reached target-specific execution."""
        self._target_invocation_count += 1

    def finish_send(self, *, succeeded: bool) -> None:
        """Do nothing: this context keeps no per-send state."""

    def record_tool_round(self, *, messages: Sequence[Message]) -> None:
        """
        Keep a round of the target's local tool loop.

        Args:
            messages: The model response with the calls, then one result message per call.
        """
        self._tool_round_messages.extend(messages)


# The send context of the send running in this task, set by ``PromptTarget.send_prompt_async``. Not keyed
# by target, so the tool rounds of a composite's child reach the composite's send; a send without a
# context clears it, so a send that a tool makes doesn't record into the send running the tool.
_TOOL_ROUND_SEND_CONTEXT: ContextVar[TargetSendContext | None] = ContextVar(
    "target_tool_round_send_context", default=None
)


def _clear_request_send_metadata(messages: Sequence[Message]) -> None:
    """
    Remove the send-scoped metadata that responses copy from their request.

    Args:
        messages (Sequence[Message]): The responses to clean, changed in place.
    """
    for message in messages:
        for piece in message.message_pieces:
            piece.prompt_metadata = {
                key: value
                for key, value in piece.prompt_metadata.items()
                if key not in (RequestTraceContext.METADATA_KEY, RequestTraceContext.REQUEST_METADATA_KEY)
            }
            ProviderTraceReference.clear_metadata(piece.prompt_metadata)
            RequestGenerationConfig.clear_metadata(piece.prompt_metadata)
            RequestGenerationInfo.clear_metadata(piece.prompt_metadata)


def _record_tool_round(messages: Sequence[Message]) -> None:
    """
    Give a finished tool round, without its request metadata, to the running send's context, if it records them.

    Args:
        messages (Sequence[Message]): The model response with the calls, then one result message per call.
    """
    send_context = _TOOL_ROUND_SEND_CONTEXT.get()
    if not isinstance(send_context, ToolRoundRecorder):
        return
    _clear_request_send_metadata(messages)
    send_context.record_tool_round(messages=messages)
