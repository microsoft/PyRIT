# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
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
