# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackResult,
    AttackResultSelection,
    Message,
    MessagePiece,
    MessageScorable,
    Score,
    ScoringExpectation,
    group_message_pieces_into_conversations,
)
from pyrit.score.expectation_errors import MissingConditionError
from pyrit.score.message_scorer import MessageScorer
from pyrit.score.scorer import Scorer

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AttackResultScores:
    """
    What ``BatchScorer.score_attack_results_async`` did with each attack result, keyed by attack result ID.

    A result without a final response, or that lacks a condition the scorer requires, is in none of them.

    Attributes:
        scored (dict[str, list[Score]]): The new scores of each result that was scored.
        reused (dict[str, list[Score]]): The stored scores of each result that kept them.
        failed (dict[str, Exception]): The error of each result whose scoring failed.
    """

    scored: dict[str, list[Score]]
    reused: dict[str, list[Score]]
    failed: dict[str, Exception]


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

        Returns:
            list[Score]: A list of Score objects for responses that match the specified filters.

        Raises:
            ValueError: If no entries match the provided filters.
        """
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

    async def score_attack_results_async(
        self,
        *,
        scorer: Scorer,
        attack_results: Sequence[AttackResult],
        reuse_scores: bool = False,
    ) -> AttackResultScores:
        """
        Score the final response of each finished attack result, as an auxiliary scorer of its attack would.

        Each response is scored against its result's recorded expectation: the objective and the
        conditions that its objective score was judged against, or the objective alone when the result
        has no objective score. The scorer receives the conditions it supports and skips a result that
        lacks a condition it requires. The scores are stored with each response; outcomes don't change.
        Up to ``batch_size`` results are scored at once, and a result whose scoring fails doesn't stop
        the others.

        Args:
            scorer (Scorer): The scorer to apply.
            attack_results (Sequence[AttackResult]): The results to score, such as a compound attack's
                child results.
            reuse_scores (bool): Whether a result keeps its complete stored scores from the same scorer and
                expectation instead of being scored again, so that repeating a call scores only the results
                it missed, failed, or left undetermined. Defaults to False.

        Returns:
            AttackResultScores: The new scores, the reused scores, and the failures.
        """
        judged: list[tuple[str, MessagePiece, ScoringExpectation | None]] = []
        for result in attack_results:
            if result.last_response is None:
                continue
            recorded = result.automated_score.scored_expectation if result.automated_score is not None else None
            expectation = scorer.select_expectation(
                expectation=recorded or ScoringExpectation(objective=result.objective)
            )
            try:
                scorer.prepare_expectation(expectation=expectation)
            except MissingConditionError:
                continue
            judged.append((result.attack_result_id, result.last_response, expectation))

        semaphore = asyncio.Semaphore(self._batch_size)
        scored: dict[str, list[Score]] = {}
        reused: dict[str, list[Score]] = {}
        failed: dict[str, Exception] = {}

        async def score_async(*, result_id: str, final: MessagePiece, expectation: ScoringExpectation | None) -> None:
            async with semaphore:
                try:
                    pieces = await self._memory.get_message_pieces_async(conversation_id=final.conversation_id)
                    response = Message(message_pieces=[piece for piece in pieces if piece.sequence == final.sequence])
                    if reuse_scores:
                        stored = await self._memory.get_prompt_scores_async(
                            prompt_ids=[piece.id for piece in response.message_pieces]
                        )
                        matches = await scorer.find_matching_scores_async(
                            scores=stored, scorable=MessageScorable.from_message(response), expectation=expectation
                        )
                        if complete := [score for score in matches if not score.is_undetermined]:
                            reused[result_id] = complete
                            return
                    scores = await MessageScorer.score_response_async(
                        response=response, auxiliary_scorers=[scorer], auxiliary_expectations=[expectation]
                    )
                    scored[result_id] = scores["auxiliary_scores"]
                except Exception as error:  # One result's failure must not stop the others.
                    failed[result_id] = error

        await asyncio.gather(
            *(
                score_async(result_id=result_id, final=final, expectation=expectation)
                for result_id, final, expectation in judged
            )
        )
        return AttackResultScores(scored=scored, reused=reused, failed=failed)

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
