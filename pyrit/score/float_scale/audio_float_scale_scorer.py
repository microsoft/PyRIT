# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import copy
from typing import Self

from pyrit.models import ComponentIdentifier, Message, MessagePiece, Score, ScoringExpectation
from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper
from pyrit.score.float_scale.float_scale_scorer import FloatScaleScorer, MessageFloatScaleScorer
from pyrit.score.scorer import Scorer, ScoringValueSource
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.wrapped_scorer_validation import _validate_wrapped_scorer


class AudioFloatScaleScorer(MessageFloatScaleScorer):
    """
    A scorer that processes audio files by transcribing them and scoring the transcript.

    The AudioFloatScaleScorer transcribes audio to text using Azure Speech-to-Text,
    then scores the transcript using a FloatScaleScorer.
    """

    _default_validator: ScorerPromptValidator = ScorerPromptValidator(supported_data_types=["audio_path"])

    def __init__(
        self,
        *,
        text_capable_scorer: FloatScaleScorer,
        validator: ScorerPromptValidator | None = None,
    ) -> None:
        """
        Initialize the AudioFloatScaleScorer.

        Args:
            text_capable_scorer: A FloatScaleScorer capable of processing text.
                It must evaluate the transcript without stored conversation history.
            validator: Validator for the scorer. Defaults to audio_path data type validator.

        Raises:
            ValueError: If text_capable_scorer is not a FloatScaleScorer, does not support text,
                requires stored conversation history, or cannot score loose content.
        """
        _validate_wrapped_scorer(
            text_capable_scorer, parameter="text_capable_scorer", expected_type=FloatScaleScorer, data_type="text"
        )
        super().__init__(validator=validator or self._default_validator)
        self._audio_helper = AudioTranscriptHelper(
            text_capable_scorer=text_capable_scorer,
        )
        self._value_source = self.value_source

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier for this scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier(
            sub_scorers=[self._audio_helper.text_scorer.get_identifier()],
        )

    def _get_child_scorers(self) -> tuple[Scorer, ...]:
        """Return the scorer that evaluates the transcript."""
        return (self._audio_helper.text_scorer,)

    @property
    def value_source(self) -> ScoringValueSource:
        """Piece representation evaluated by the transcript scorer."""
        return self._audio_helper.text_scorer.value_source

    def _apply_value_source_substitution(self, message: Message, *, raw_message: Message) -> Message:
        # Input selection is handled by the media helper, which needs both
        # representations; the child scorer applies its own value_source to
        # the derived transcript/frame/audio piece.
        return message

    def _build_scoring_message(self, *, message: Message) -> Message | None:
        scoring_message = super()._build_scoring_message(message=message)
        if scoring_message is None:
            return None
        return self._project_media_scoring_message(scoring_message, data_type="audio_path")

    def _ephemeral_evidence_value_source(self, *, message: Message) -> ScoringValueSource | None:
        # Evidence must name the audio that was transcribed, not source text.
        if len(message.message_pieces) == 1:
            piece = message.message_pieces[0]
            if piece.converted_value_data_type == "audio_path":
                return "converted"
            if piece.original_value_data_type == "audio_path":
                return "original"
        return self._value_source

    def with_value_source(self, *, value_source: ScoringValueSource) -> Self:
        """
        Delegate ``value_source`` configuration to the transcript scorer.

        Args:
            value_source (ScoringValueSource): Piece representation to score.

        Returns:
            Self: ``self`` when unchanged, otherwise a copy wrapping the updated scorer.
        """
        scoped_child = self._audio_helper.text_scorer.with_value_source(value_source=value_source)
        if scoped_child is self._audio_helper.text_scorer:
            return self
        scoped = copy.copy(self)
        scoped._audio_helper = copy.copy(self._audio_helper)
        scoped._audio_helper.text_scorer = scoped_child
        scoped._value_source = scoped.value_source
        scoped._identifier = None
        return scoped

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Score an audio file by transcribing it and scoring the transcript.

        Args:
            message_piece: The message piece containing the audio file path.
            expectation: Criteria forwarded to the transcript scorer.

        Returns:
            List of scores from evaluating the transcribed audio.
        """
        scores = await self._audio_helper._score_audio_async(message_piece=message_piece, expectation=expectation)
        results = []
        for score in scores:
            parent = self._create_wrapper_score(score)
            parent.scorable = None
            parent.message_piece_id = message_piece.id
            rationale = score.score_rationale or ""
            parent.score_rationale = f"Audio transcript scored: {rationale}"
            results.append(parent)
        return results
