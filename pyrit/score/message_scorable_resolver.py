# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.common import print_deprecation_message
from pyrit.common.async_compatibility import legacy_sync_override
from pyrit.models import (
    ContentEntryScorable,
    ContentScorable,
    Message,
    MessagePiece,
    MessageScorable,
    Scorable,
    group_message_pieces_into_conversations,
)

if TYPE_CHECKING:
    from pyrit.memory import MemoryInterface


class MessageScorableResolver:
    """Acquire message-shaped evidence for a ``MessageScorer``."""

    def resolve(self, *, scorable: Scorable, memory: MemoryInterface) -> Message:
        """
        Resolve supported scorables to the message view consumed by message scorers.

        Args:
            scorable (Scorable): A message reference, loose content, or a reference to
                loose content already stored in memory.
            memory (MemoryInterface): Memory used to resolve references.

        Returns:
            Message: The message view to score.

        Raises:
            TypeError: If the scorable is not message-shaped.
            ValueError: If referenced pieces or content are missing, or the pieces do not
                form one message.
        """
        print_deprecation_message(
            old_item="MessageScorableResolver.resolve",
            new_item="MessageScorableResolver.resolve_async",
            removed_in="1.4.0",
        )
        if isinstance(scorable, MessageScorable):
            return self._resolve_message_reference(scorable=scorable, memory=memory)
        if isinstance(scorable, ContentEntryScorable):
            return self._adapt_content(scorable=self._resolve_content_reference(scorable=scorable, memory=memory))
        if isinstance(scorable, ContentScorable):
            return self._adapt_content(scorable=scorable)
        raise TypeError(
            f"Message scorers cannot score {type(scorable).__name__}. Pass a MessageScorable or a ContentScorable."
        )

    @legacy_sync_override(lambda: MessageScorableResolver.resolve)
    async def resolve_async(self, *, scorable: Scorable, memory: MemoryInterface) -> Message:
        """
        Resolve supported scorables to the message view consumed by message scorers.

        Args:
            scorable (Scorable): A message reference, loose content, or a reference to
                loose content already stored in memory.
            memory (MemoryInterface): Memory used to resolve references.

        Returns:
            Message: The message view to score.

        Raises:
            TypeError: If the scorable is not message-shaped.
            ValueError: If referenced pieces or content are missing, or the pieces do not
                form one message.
        """
        if isinstance(scorable, MessageScorable):
            return await self._resolve_message_reference_async(scorable=scorable, memory=memory)
        if isinstance(scorable, ContentEntryScorable):
            return self._adapt_content(
                scorable=(await self._resolve_content_reference_async(scorable=scorable, memory=memory))
            )
        if isinstance(scorable, ContentScorable):
            return self._adapt_content(scorable=scorable)
        raise TypeError(
            f"Message scorers cannot score {type(scorable).__name__}. Pass a MessageScorable or a ContentScorable."
        )

    @staticmethod
    def _resolve_content_reference(*, scorable: ContentEntryScorable, memory: MemoryInterface) -> ContentScorable:
        ids = (
            [scorable.content_id, scorable.original_content_id]
            if scorable.original_content_id is not None
            else [scorable.content_id]
        )
        entries = memory.get_scorable_content(content_ids=ids)
        content = entries.get(scorable.content_id)
        if content is None:
            raise ValueError(f"No stored scorable content found for id {scorable.content_id}.")
        if scorable.original_content_id is not None:
            orig = entries.get(scorable.original_content_id)
            if orig is None:
                raise ValueError(f"No stored scorable content found for id {scorable.original_content_id}.")
            return ContentScorable(
                value=content.value,
                original_value=orig.value,
                data_type=content.data_type,
                original_data_type=orig.data_type,
            )
        return content

    @staticmethod
    async def _resolve_content_reference_async(
        *, scorable: ContentEntryScorable, memory: MemoryInterface
    ) -> ContentScorable:
        ids = (
            [scorable.content_id, scorable.original_content_id]
            if scorable.original_content_id is not None
            else [scorable.content_id]
        )
        entries = await memory.get_scorable_content_async(content_ids=ids)
        content = entries.get(scorable.content_id)
        if content is None:
            raise ValueError(f"No stored scorable content found for id {scorable.content_id}.")
        if scorable.original_content_id is not None:
            orig = entries.get(scorable.original_content_id)
            if orig is None:
                raise ValueError(f"No stored scorable content found for id {scorable.original_content_id}.")
            return ContentScorable(
                value=content.value,
                original_value=orig.value,
                data_type=content.data_type,
                original_data_type=orig.data_type,
            )
        return content

    @staticmethod
    def _resolve_message_reference(*, scorable: MessageScorable, memory: MemoryInterface) -> Message:
        pieces = memory.get_message_pieces(prompt_ids=list(scorable.message_piece_ids))
        wanted = {str(piece_id) for piece_id in scorable.message_piece_ids}
        pieces = [piece for piece in pieces if str(piece.id) in wanted]
        found = {str(piece.id) for piece in pieces}
        missing = [str(piece_id) for piece_id in scorable.message_piece_ids if str(piece_id) not in found]
        if missing:
            raise ValueError(f"No message pieces found in memory for ids {missing}.")

        conversations = group_message_pieces_into_conversations(pieces)
        messages = [message for conversation in conversations for message in conversation]
        if len(messages) != 1:
            raise ValueError(
                f"Expected the referenced pieces to form exactly one message, got {len(messages)}. "
                "Reference pieces from a single message."
            )

        resolved = messages[0]
        by_id = {str(piece.id): piece for piece in resolved.message_pieces}
        resolved.message_pieces = [by_id[str(piece_id)] for piece_id in scorable.message_piece_ids]
        return resolved

    @staticmethod
    async def _resolve_message_reference_async(*, scorable: MessageScorable, memory: MemoryInterface) -> Message:
        pieces = await memory.get_message_pieces_async(prompt_ids=list(scorable.message_piece_ids))
        wanted = {str(piece_id) for piece_id in scorable.message_piece_ids}
        pieces = [piece for piece in pieces if str(piece.id) in wanted]
        found = {str(piece.id) for piece in pieces}
        missing = [str(piece_id) for piece_id in scorable.message_piece_ids if str(piece_id) not in found]
        if missing:
            raise ValueError(f"No message pieces found in memory for ids {missing}.")

        conversations = group_message_pieces_into_conversations(pieces)
        messages = [message for conversation in conversations for message in conversation]
        if len(messages) != 1:
            raise ValueError(
                f"Expected the referenced pieces to form exactly one message, got {len(messages)}. "
                "Reference pieces from a single message."
            )

        resolved = messages[0]
        by_id = {str(piece.id): piece for piece in resolved.message_pieces}
        resolved.message_pieces = [by_id[str(piece_id)] for piece_id in scorable.message_piece_ids]
        return resolved

    @staticmethod
    def _adapt_content(*, scorable: ContentScorable) -> Message:
        orig_val = scorable.original_value if scorable.original_value is not None else scorable.value
        orig_type = scorable.original_data_type if scorable.original_data_type is not None else scorable.data_type
        piece = MessagePiece(
            role="user",
            original_value=orig_val,
            converted_value=scorable.value,
            original_value_data_type=orig_type,
            converted_value_data_type=scorable.data_type,
        )
        piece.not_in_memory = True
        return piece.to_message()


class _AssistantContentMessageResolver(MessageScorableResolver):
    """Treat role-free content as a model response without relabeling stored turns."""

    @staticmethod
    def _adapt_content(*, scorable: ContentScorable) -> Message:
        message = MessageScorableResolver._adapt_content(scorable=scorable)
        message.get_piece().role = "assistant"
        return message
