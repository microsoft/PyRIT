# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from pyrit.models import Message


class TargetSendContext(Protocol):
    """
    Caller-owned history and lifecycle for one ``PromptTarget.send_prompt_async`` call.

    Pass one as ``send_context`` to choose the history a send uses: the target loads the
    conversation from memory, then sends what ``select_history`` returns, followed by the new
    message. A caller that keeps its conversation elsewhere can return its own history instead,
    including a system message. ``send_prompt_async`` itself saves neither the request nor the
    responses; the prompt normalizer does.
    """

    conversation_id: str

    @property
    def target_invocation_count(self) -> int:
        """Number of sends that reached target-specific execution."""
        ...

    def begin_send(self) -> None:
        """Acquire caller-owned state for one complete send."""
        ...

    def select_history(self, *, messages: list[Message]) -> list[Message]:
        """
        Return the history this send uses, before the new message.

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
