# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


from pyrit.models import ComponentIdentifier, MessagePiece, Score, ScoringExpectation
from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper
from pyrit.score.float_scale.float_scale_scorer import FloatScaleScorer, MessageFloatScaleScorer
from pyrit.score.scorer import Scorer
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
