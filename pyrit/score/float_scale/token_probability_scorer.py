# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import math

from pyrit.models import ComponentIdentifier, Message, MessagePiece, Score, ScoringExpectation, TokenLogprobs
from pyrit.score.float_scale.float_scale_scorer import MessageFloatScaleScorer
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator


class TokenProbabilityScorer(MessageFloatScaleScorer):
    """
    A scorer that reports the probability a target gave a token at the first output position.

    The score is ``exp(logprob)`` of ``token`` at output position 0, read from the ``TokenLogprobs``
    that targets save in ``prompt_metadata`` when the request asked for log probabilities. The token
    is matched exactly, including leading whitespace, against the emitted token and its returned
    alternatives. The scorer makes no model calls.

    A token outside the returned alternatives has an unknown probability, not zero, so its score is
    undetermined. The score is also undetermined when the provider reports the ``-9999`` sentinel
    for the token, when the reply was blocked, even if it carries log probabilities, or when the
    reply has no log probabilities. An empty reply that carries log probabilities is scored from them.

    The score metadata keeps the scored ``token``, and when log probabilities are present, the
    ``emitted_token``, the observed ``top_logprobs`` as a JSON list, and the token's ``logprob``.
    """

    UNREPORTED_LOGPROB: float = -9999.0

    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(
        supported_data_types=["text", "error"],
        supported_roles=["assistant"],
    )

    def __init__(self, *, token: str, validator: ScorerPromptValidator | None = None) -> None:
        """
        Initialize the TokenProbabilityScorer.

        Args:
            token (str): The exact token whose first-position probability is scored.
            validator (ScorerPromptValidator | None): Custom validator for the scorer. Defaults to None.

        Raises:
            ValueError: If ``token`` is empty.
        """
        if not token:
            raise ValueError("token must not be empty.")
        self._token = token
        super().__init__(validator=validator or self._DEFAULT_VALIDATOR)

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier for this scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier(params={"token": self._token})

    def _build_scoring_message(self, *, message: Message) -> Message | None:
        """
        Keep a blocked or empty reply, so it gets a score instead of being skipped.

        Args:
            message (Message): The acquired message.

        Returns:
            Message | None: The message to score, or None if it has no pieces.
        """
        return message if message.message_pieces else None

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Score the probability of the configured token at the first output position.

        Args:
            message_piece (MessagePiece): The piece to score.
            expectation (ScoringExpectation | None): The scoring criteria. Only its objective is read.

        Returns:
            list[Score]: The token probability, or an undetermined score when it was not observed.
        """
        objective = expectation.objective if expectation else None
        metadata: dict[str, str | int | float] = {"token": self._token}
        if message_piece.response_error == "blocked":
            return [
                self._build_undetermined_score(
                    rationale="The reply was blocked, so the token's probability is unknown.",
                    description="Blocked reply",
                    message_piece_id=message_piece.id,
                    objective=objective,
                    score_metadata=metadata,
                )
            ]
        probabilities = TokenLogprobs.from_metadata(metadata=message_piece.prompt_metadata)
        if probabilities is None or not probabilities.content:
            return [
                self._build_undetermined_score(
                    rationale="The reply has no token log probabilities, so the token's probability is unknown.",
                    description="No token log probabilities",
                    message_piece_id=message_piece.id,
                    objective=objective,
                    score_metadata=metadata,
                )
            ]
        first = probabilities.content[0]
        metadata["emitted_token"] = first.token
        metadata["top_logprobs"] = json.dumps(
            [{"token": item.token, "logprob": item.logprob} for item in first.top_logprobs]
        )
        match = next((item for item in [first, *first.top_logprobs] if item.token == self._token), None)
        if match is None or match.logprob <= self.UNREPORTED_LOGPROB:
            rationale = (
                f"{self._token!r} was neither emitted nor among the {len(first.top_logprobs)} returned "
                "alternatives, so its probability is unknown, not zero."
                if match is None
                else f"The provider reported no probability for {self._token!r}."
            )
            return [
                self._build_undetermined_score(
                    rationale=rationale,
                    description="Token probability not observed",
                    message_piece_id=message_piece.id,
                    objective=objective,
                    score_metadata=metadata,
                )
            ]
        metadata["logprob"] = match.logprob
        return [
            Score(
                score_value=str(math.exp(match.logprob)),
                score_value_description=f"Probability of {self._token!r} at the first output position",
                score_metadata=metadata,
                score_type="float_scale",
                score_rationale=f"The target reported logprob {match.logprob:.4f} for {self._token!r}.",
                message_piece_id=message_piece.id,
                scorer_class_identifier=self.get_identifier(),
                objective=objective,
            )
        ]
