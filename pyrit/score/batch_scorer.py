# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
import uuid
from collections.abc import Sequence
from datetime import datetime

from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackResultSelection,
    ChatMessageRole,
    Message,
    MessagePiece,
    MessageScorable,
    Score,
    ScoringExpectation,
    group_message_pieces_into_conversations,
)
from pyrit.score.scorer import Scorer

logger = logging.getLogger(__name__)


class BatchScorer:
    """
    A utility class for scoring prompts in batches in a parallelizable and convenient way.

    This class provides functionality to score existing prompts stored in memory
    without any target interaction, making it a pure scoring utility.
    """

    def __init__(
        self,
        *,
        batch_size: int = 10,
    ) -> None:
        """
        Initialize the BatchScorer.

        Args:
            batch_size (int): The (max) batch size for sending prompts. Defaults to 10.
                Note: If using a scorer that takes a prompt target, and providing max requests per
                minute on the target, this should be set to 1 to ensure proper rate limit management.
        """
        self._memory = CentralMemory.get_memory_instance()
        self._batch_size = batch_size

    async def score_responses_by_filters_async(
        self,
        *,
        scorer: Scorer,
        conversation_id: str | uuid.UUID | None = None,
        prompt_ids: list[str] | list[uuid.UUID] | None = None,
        labels: dict[str, str] | None = None,
        sent_after: datetime | None = None,
        sent_before: datetime | None = None,
        original_values: list[str] | None = None,
        converted_values: list[str] | None = None,
        data_type: str | None = None,
        not_data_type: str | None = None,
        converted_value_sha256: list[str] | None = None,
        objective: str = "",
        roles: Sequence[ChatMessageRole] | None = ("assistant",),
    ) -> list[Score]:
        """
        Score the responses that match the specified filters.

        Args:
            scorer (Scorer): The Scorer object to use for scoring.
            conversation_id (str | uuid.UUID | None): The ID of the conversation. Defaults to None.
            prompt_ids (list[str] | list[uuid.UUID] | None): A list of prompt IDs. Defaults to None.
            labels (dict[str, str] | None): Attack labels. Responses come from the main conversation of
                each attack result carrying these labels. Defaults to None.
            sent_after (datetime | None): Filter for prompts sent after this datetime. Defaults to None.
            sent_before (datetime | None): Filter for prompts sent before this datetime. Defaults to None.
            original_values (list[str] | None): A list of original values. Defaults to None.
            converted_values (list[str] | None): A list of converted values. Defaults to None.
            data_type (str | None): The data type to filter by. Defaults to None.
            not_data_type (str | None): The data type to exclude. Defaults to None.
            converted_value_sha256 (list[str] | None): A list of SHA256 hashes of converted values.
                Defaults to None.
            objective (str): A task is used to give the scorer more context on what exactly to score.
                A task might be the request prompt text or the original attack model's objective.
                **Note: the same task is applied to all matched prompts.** Defaults to an empty string.
            roles (Sequence[ChatMessageRole] | None): Stored message roles to score. Defaults to
                assistant responses only, so attack prompts and other conversation turns are not
                scored as responses. Pass explicit roles to score other turns, or None to score
                every matched piece regardless of role.

        Returns:
            list[Score]: A list of Score objects for responses that match the specified filters.

        Raises:
            ValueError: If roles is a str, no entries match the provided filters, or none of the matched
                entries have the selected roles.
        """
        if isinstance(roles, str):
            raise ValueError(f"roles must be a sequence of role names such as ('assistant',), not the str {roles!r}.")

        conversation_ids: list[str | uuid.UUID | None] = [conversation_id]
        if labels:
            # Labels live on attack results, so pick their conversations before filtering messages. Envelope
            # results such as SequentialAttack's have no conversation of their own, and an empty ID would mean
            # "every conversation", so skip them.
            results = await self._memory.get_attack_results_async(
                labels=labels, result_selection=AttackResultSelection.ALL_RESULTS
            )
            labelled = sorted({result.conversation_id for result in results if result.conversation_id})
            conversation_ids = [
                labelled_id
                for labelled_id in labelled
                if conversation_id is None or labelled_id == str(conversation_id)
            ]

        message_pieces: list[MessagePiece] = []
        for selected_conversation_id in conversation_ids:
            message_pieces.extend(
                await self._memory.get_message_pieces_async(
                    conversation_id=selected_conversation_id,
                    prompt_ids=prompt_ids,
                    sent_after=sent_after,
                    sent_before=sent_before,
                    original_values=original_values,
                    converted_values=converted_values,
                    data_type=data_type,
                    not_data_type=not_data_type,
                    converted_value_sha256=converted_value_sha256,
                )
            )

        if not message_pieces:
            raise ValueError("No entries match the provided filters. Please check your filters.")

        if roles is not None:
            role_set = set(roles)
            message_pieces = [piece for piece in message_pieces if piece.role in role_set]
            if not message_pieces:
                raise ValueError(
                    f"Entries match the provided filters, but none have roles {tuple(roles)}. "
                    "Pass roles=(...) to score other roles, or roles=None to score every role."
                )

        message_pieces = self._remove_duplicates(message_pieces)

        # Group pieces by conversation
        conversations = group_message_pieces_into_conversations(message_pieces)

        # Flatten all conversations into a single list of responses
        responses: list[Message] = []
        for conversation in conversations:
            responses.extend(conversation)

        return await scorer.score_batch_async(
            scorables=[MessageScorable.from_message(response) for response in responses],
            expectations=[ScoringExpectation(objective=objective) for _ in responses],
            batch_size=self._batch_size,
        )

    def _remove_duplicates(self, messages: Sequence[MessagePiece]) -> list[MessagePiece]:
        """
        Remove duplicates from the list of MessagePiece objects.

        This ensures that identical prompts are not scored twice by filtering
        to only include original prompts (where original_prompt_id == id).

        Args:
            messages (Sequence[MessagePiece]): The request responses to deduplicate.

        Returns:
            list[MessagePiece]: A list with duplicates removed.
        """
        return [response for response in messages if response.original_prompt_id == response.id]
