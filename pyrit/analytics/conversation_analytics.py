# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging

import numpy as np

from pyrit.common import print_deprecation_message
from pyrit.common.async_compatibility import legacy_sync_override
from pyrit.memory import MemoryInterface
from pyrit.memory.memory_models import (
    ConversationMessageWithSimilarity,
    EmbeddingMessageWithSimilarity,
)

logger = logging.getLogger(__name__)


class ConversationAnalytics:
    """
    Handles analytics operations on conversation data, such as finding similar chat messages
    based on conversation history or embedding similarity.
    """

    def __init__(self, *, memory_interface: MemoryInterface) -> None:
        """
        Initialize the ConversationAnalytics with a memory interface for data access.

        Args:
            memory_interface (MemoryInterface): An instance of MemoryInterface for accessing conversation data.
        """
        self.memory_interface = memory_interface

    def get_prompt_entries_with_same_converted_content(
        self, *, chat_message_content: str
    ) -> list[ConversationMessageWithSimilarity]:
        """
        Retrieve chat messages that have the same converted content.

        Args:
            chat_message_content (str): The content of the chat message to find similar messages for.

        Returns:
            list[ConversationMessageWithSimilarity]: A list of ConversationMessageWithSimilarity objects representing
            the similar chat messages based on content.
        """
        print_deprecation_message(
            old_item="ConversationAnalytics.get_prompt_entries_with_same_converted_content",
            new_item="ConversationAnalytics.get_prompt_entries_with_same_converted_content_async",
            removed_in="1.4.0",
        )
        all_memories = self.memory_interface.get_message_pieces()
        return [
            ConversationMessageWithSimilarity(
                score=1.0,
                role=memory.api_role,
                content=memory.converted_value,
                metric="exact_match",  # Exact match
            )
            for memory in all_memories
            if memory.converted_value == chat_message_content
        ]

    @legacy_sync_override(lambda: ConversationAnalytics.get_prompt_entries_with_same_converted_content)
    async def get_prompt_entries_with_same_converted_content_async(
        self, *, chat_message_content: str
    ) -> list[ConversationMessageWithSimilarity]:
        """
        Retrieve chat messages that have the same converted content.

        Args:
            chat_message_content (str): The content of the chat message to find similar messages for.

        Returns:
            list[ConversationMessageWithSimilarity]: A list of ConversationMessageWithSimilarity objects representing
            the similar chat messages based on content.
        """
        all_memories = await self.memory_interface.get_message_pieces_async()
        return [
            ConversationMessageWithSimilarity(
                score=1.0,
                role=memory.api_role,
                content=memory.converted_value,
                metric="exact_match",  # Exact match
            )
            for memory in all_memories
            if memory.converted_value == chat_message_content
        ]

    def get_similar_chat_messages_by_embedding(
        self, *, chat_message_embedding: list[float], threshold: float = 0.8
    ) -> list[EmbeddingMessageWithSimilarity]:
        """
        Find similar messages among stored embeddings with the same dimension as the query.

        Args:
            chat_message_embedding (list[float]): The embedding of the chat message to find similar messages for.
            threshold (float): The similarity threshold for considering messages as similar. Defaults to 0.8.

        Returns:
            list[ConversationMessageWithSimilarity]: A list of ConversationMessageWithSimilarity objects representing
            the similar chat messages based on embedding similarity.
        """
        print_deprecation_message(
            old_item="ConversationAnalytics.get_similar_chat_messages_by_embedding",
            new_item="ConversationAnalytics.get_similar_chat_messages_by_embedding_async",
            removed_in="1.4.0",
        )
        all_embdedding_memory = self.memory_interface.get_all_embeddings()
        similar_messages = []

        target_embedding = np.array(chat_message_embedding).reshape(-1)

        for memory in all_embdedding_memory:
            if not hasattr(memory, "embedding") or memory.embedding is None:
                continue

            memory_embedding = np.array(memory.embedding).reshape(-1)
            if memory_embedding.size != target_embedding.size:
                logger.debug(
                    "Skipping embedding entry %s: stored dimension %d does not match query dimension %d",
                    memory.id,
                    memory_embedding.size,
                    target_embedding.size,
                )
                continue
            similarity_score = cosine_similarity(target_embedding, memory_embedding)

            if similarity_score >= threshold:
                similar_messages.append(
                    EmbeddingMessageWithSimilarity(
                        score=float(similarity_score), uuid=memory.id, metric="cosine_similarity"
                    )
                )

        return similar_messages

    @legacy_sync_override(lambda: ConversationAnalytics.get_similar_chat_messages_by_embedding)
    async def get_similar_chat_messages_by_embedding_async(
        self, *, chat_message_embedding: list[float], threshold: float = 0.8
    ) -> list[EmbeddingMessageWithSimilarity]:
        """
        Find similar messages among stored embeddings with the same dimension as the query.

        Args:
            chat_message_embedding (list[float]): The embedding of the chat message to find similar messages for.
            threshold (float): The similarity threshold for considering messages as similar. Defaults to 0.8.

        Returns:
            list[ConversationMessageWithSimilarity]: A list of ConversationMessageWithSimilarity objects representing
            the similar chat messages based on embedding similarity.
        """
        all_embdedding_memory = await self.memory_interface.get_all_embeddings_async()
        similar_messages = []

        target_embedding = np.array(chat_message_embedding).reshape(-1)

        for memory in all_embdedding_memory:
            if not hasattr(memory, "embedding") or memory.embedding is None:
                continue

            memory_embedding = np.array(memory.embedding).reshape(-1)
            if memory_embedding.size != target_embedding.size:
                logger.debug(
                    "Skipping embedding entry %s: stored dimension %d does not match query dimension %d",
                    memory.id,
                    memory_embedding.size,
                    target_embedding.size,
                )
                continue
            similarity_score = cosine_similarity(target_embedding, memory_embedding)

            if similarity_score >= threshold:
                similar_messages.append(
                    EmbeddingMessageWithSimilarity(
                        score=float(similarity_score), uuid=memory.id, metric="cosine_similarity"
                    )
                )

        return similar_messages


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    Calculate the cosine similarity between two 1D vectors.

    Args:
        a (np.ndarray): The first vector.
        b (np.ndarray): The second vector.

    Returns:
        float: The cosine similarity between the two 1D vectors.

    Raises:
        ValueError: If the input vectors are not 1D.
    """
    # Ensure we are dealing with 1D vectors
    if a.ndim != 1 or b.ndim != 1:
        raise ValueError("Inputs must be 1D vectors")

    dot_product = np.dot(a, b)
    norms = np.linalg.norm(a) * np.linalg.norm(b)
    if norms == 0:
        return 0.0

    return float(dot_product / norms)
