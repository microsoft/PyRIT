# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.message_normalizer._helpers import format_message_piece_for_context
from pyrit.message_normalizer.message_normalizer import MessageStringNormalizer
from pyrit.models import ComponentIdentifier, Message, MessagePiece


class ConversationContextNormalizer(MessageStringNormalizer):
    """
    Normalizer that formats conversation history as turn-based text.

    This is the standard format used by attacks like Crescendo and TAP
    for including conversation context in adversarial chat prompts.
    The output format is:

        Turn 1:
        user: <content>
        assistant: <content>

        Turn 2:
        user: <content>
        ...
    """

    def __init__(
        self,
        *,
        max_turns: int | None = None,
        include_system_messages: bool = False,
    ) -> None:
        """
        Initialize the conversation context normalizer.

        Args:
            max_turns (int | None): Maximum number of most recent turns to include.
                When None, all turns are included. Defaults to None.
            include_system_messages (bool): Whether to include ``system`` role messages in
                the formatted output. Defaults to False.

        Raises:
            ValueError: If ``max_turns`` is not a positive integer.
        """
        if max_turns is not None and (isinstance(max_turns, bool) or not isinstance(max_turns, int) or max_turns < 1):
            raise ValueError("max_turns must be a positive integer.")
        self._max_turns = max_turns
        self._include_system_messages = include_system_messages

    @property
    def include_system_messages(self) -> bool:
        """Whether ``system`` role messages are preserved in formatted output."""
        return self._include_system_messages

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity for this normalizer.

        Returns:
            ComponentIdentifier: The frozen identity including ``max_turns`` and ``include_system_messages``.
        """
        return ComponentIdentifier.of(
            self,
            params={
                "max_turns": self._max_turns,
                "include_system_messages": self._include_system_messages,
            },
        )

    async def normalize_string_async(self, messages: list[Message]) -> str:
        """
        Normalize a list of messages into a turn-based context string.

        Args:
            messages: The list of Message objects to normalize.

        Returns:
            A formatted string with turn numbers and role prefixes.

        Raises:
            ValueError: If the messages list is empty.
        """
        if not messages:
            raise ValueError("Messages list cannot be empty")

        system_prefix: list[str] = []
        turns: list[list[str]] = []
        turn_number = 0

        for message in messages:
            role = message.api_role

            if role == "system":
                if self._include_system_messages:
                    target = turns[-1] if turns else system_prefix
                    for piece in message.message_pieces:
                        target.append(f"{piece.api_role}: {self._format_piece_content(piece)}")
                continue

            # Start a new turn when we see a user message; its pieces belong to that one turn
            if role == "user":
                turn_number += 1
                turns.append([f"Turn {turn_number}:"])
            elif not turns:
                turns.append([])

            for piece in message.message_pieces:
                content = self._format_piece_content(piece)
                turns[-1].append(f"{piece.api_role}: {content}")

        if self._max_turns is not None:
            turns = turns[-self._max_turns :]

        context_parts = [*system_prefix, *(line for turn in turns for line in turn)]
        return "\n".join(context_parts)

    def _format_piece_content(self, piece: MessagePiece) -> str:
        """
        Format a single message piece into a content string.

        For text pieces, shows original and converted values (if different); an original
        that is media, such as transcribed audio, is shown as a placeholder instead of its path.
        For non-text pieces, uses context_description metadata or a placeholder.

        Args:
            piece: The message piece to format.

        Returns:
            The formatted content string.
        """
        return format_message_piece_for_context(piece=piece)
