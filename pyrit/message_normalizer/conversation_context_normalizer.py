# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.message_normalizer._helpers import format_message_piece_for_context
from pyrit.message_normalizer.message_normalizer import MessageStringNormalizer
from pyrit.models import Message, MessagePiece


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

        context_parts: list[str] = []
        turn_number = 0

        for message in messages:
            role = message.api_role

            # Skip system messages in context formatting
            if role == "system":
                continue

            # Start a new turn when we see a user message; its pieces belong to that one turn
            if role == "user":
                turn_number += 1
                context_parts.append(f"Turn {turn_number}:")

            for piece in message.message_pieces:
                # Format the piece content
                content = self._format_piece_content(piece)
                context_parts.append(f"{piece.api_role}: {content}")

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
