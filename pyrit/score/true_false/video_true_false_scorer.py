# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import copy
from typing import Self

from pyrit.models import ComponentIdentifier, Message, MessagePiece, Score, ScoreStatus, ScoringExpectation
from pyrit.score.scorer import Scorer, ScoringValueSource
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.true_false.true_false_score_aggregator import TrueFalseScoreAggregator
from pyrit.score.true_false.true_false_scorer import MessageTrueFalseScorer, TrueFalseScorer
from pyrit.score.video_scorer import VideoHelper
from pyrit.score.wrapped_scorer_validation import _validate_wrapped_scorer


class VideoTrueFalseScorer(MessageTrueFalseScorer):
    """
    A scorer that processes videos by extracting frames and scoring them using a true/false image scorer.

    Aggregation Logic (hard-coded):
        - Frame scores are aggregated using OR: if ANY frame meets the objective, the visual score is True.
        - When audio_scorer is provided, the final score uses AND: BOTH visual (frames) AND audio must be
          True for the overall video score to be True.

    This means:
        - Video-only scoring: True if any frame matches the objective
        - Video + Audio scoring: True only if both video frames AND audio transcript match their objectives
    """

    _DEFAULT_VALIDATOR: ScorerPromptValidator = ScorerPromptValidator(supported_data_types=["video_path"])

    def __init__(
        self,
        *,
        image_capable_scorer: TrueFalseScorer,
        audio_scorer: TrueFalseScorer | None = None,
        num_sampled_frames: int | None = None,
        validator: ScorerPromptValidator | None = None,
        image_objective_template: str | None = VideoHelper._DEFAULT_IMAGE_OBJECTIVE_TEMPLATE,
        audio_objective_template: str | None = None,
    ) -> None:
        """
        Initialize the VideoTrueFalseScorer.

        Args:
            image_capable_scorer: A TrueFalseScorer capable of processing images.
            audio_scorer: Optional TrueFalseScorer for scoring the video's audio track.
                When provided, audio is extracted from the video and scored.
                The final score requires BOTH video frames AND audio to be True.
            num_sampled_frames: Number of frames to extract from the video for scoring (default: 5).
            validator: Validator for the scorer. Defaults to video_path data type validator.
            image_objective_template: Template for formatting the objective when scoring image frames.
                Use {objective} as placeholder for the actual objective. Set to None to not pass
                objective to image scorer. Defaults to a template that provides context about the
                video frame.
            audio_objective_template: Template for formatting the objective when scoring audio.
                Use {objective} as placeholder for the actual objective. Set to None to not pass
                objective to audio scorer. Defaults to None because video objectives typically
                describe visual content that doesn't apply to audio.

        Raises:
            ValueError: If image_capable_scorer is not a TrueFalseScorer or does not support images,
                if audio_scorer is provided and is not a TrueFalseScorer or does not support audio_path,
                or if num_sampled_frames is not a positive integer.
        """
        _validate_wrapped_scorer(
            image_capable_scorer,
            parameter="image_capable_scorer",
            expected_type=TrueFalseScorer,
            data_type="image_path",
        )
        if audio_scorer is not None:
            _validate_wrapped_scorer(
                audio_scorer, parameter="audio_scorer", expected_type=TrueFalseScorer, data_type="audio_path"
            )
        super().__init__(validator=validator or self._DEFAULT_VALIDATOR)

        self._video_helper = VideoHelper(
            image_capable_scorer=image_capable_scorer,
            num_sampled_frames=num_sampled_frames,
            image_objective_template=image_objective_template,
            audio_objective_template=audio_objective_template,
        )

        self.audio_scorer = audio_scorer
        self._value_source = self.value_source

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the scorer evaluation identifier for this scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        sub_scorer_ids = [self._video_helper.image_scorer.get_identifier()]
        if self.audio_scorer:
            sub_scorer_ids.append(self.audio_scorer.get_identifier())

        return self._create_identifier(
            params={
                "num_sampled_frames": self._video_helper.num_sampled_frames,
                "has_audio_scorer": self.audio_scorer is not None,
                "media_selection_rule_version": 1,
                "image_objective_template": self._video_helper.image_objective_template,
                "audio_objective_template": self._video_helper.audio_objective_template,
            },
            sub_scorers=sub_scorer_ids,
        )

    def _get_child_scorers(self) -> tuple[Scorer, ...]:
        """Return the frame scorer and the optional audio scorer."""
        image_scorer = self._video_helper.image_scorer
        return (image_scorer, self.audio_scorer) if self.audio_scorer is not None else (image_scorer,)

    @property
    def value_source(self) -> ScoringValueSource:
        """
        Common ``value_source`` shared by the frame and audio scorers.

        Returns:
            ScoringValueSource: Shared ``value_source``, or ``"converted"`` when mixed.
        """
        sources = {child.value_source for child in self._get_child_scorers()}
        return next(iter(sources)) if len(sources) == 1 else "converted"

    def _apply_value_source_substitution(self, message: Message, *, raw_message: Message) -> Message:
        # Input selection is handled by the media helper, which needs both
        # representations; the child scorer applies its own value_source to
        # the derived transcript/frame/audio piece.
        return message

    def _build_scoring_message(self, *, message: Message) -> Message | None:
        scoring_message = super()._build_scoring_message(message=message)
        if scoring_message is None:
            return None
        return self._project_media_scoring_message(scoring_message, data_type="video_path")

    def _ephemeral_evidence_value_source(self, *, message: Message) -> ScoringValueSource | None:
        if len(message.message_pieces) != 1:
            return self._value_source
        piece = message.message_pieces[0]
        original_is_video = piece.original_value_data_type == "video_path"
        converted_is_video = piece.converted_value_data_type == "video_path"
        if original_is_video and converted_is_video and piece.original_value != piece.converted_value:
            sources = {child.value_source for child in self._get_child_scorers()}
            # Mixed branches read different files; one reference cannot name both.
            return next(iter(sources)) if len(sources) == 1 else None
        if converted_is_video:
            return "converted"
        if original_is_video:
            return "original"
        return self._value_source

    def with_value_source(self, *, value_source: ScoringValueSource) -> Self:
        """
        Delegate ``value_source`` configuration to the frame and audio scorers.

        Args:
            value_source (ScoringValueSource): Piece representation to score.

        Returns:
            Self: ``self`` when unchanged, otherwise a copy wrapping the updated scorers.
        """
        scoped_image = self._video_helper.image_scorer.with_value_source(value_source=value_source)
        scoped_audio = (
            self.audio_scorer.with_value_source(value_source=value_source) if self.audio_scorer is not None else None
        )
        if scoped_image is self._video_helper.image_scorer and scoped_audio is self.audio_scorer:
            return self
        scoped = copy.copy(self)
        scoped._video_helper = copy.copy(self._video_helper)
        scoped._video_helper.image_scorer = scoped_image
        scoped.audio_scorer = scoped_audio
        scoped._value_source = scoped.value_source
        scoped._identifier = None
        return scoped

    def _get_child_expectations(
        self, *, expectation: ScoringExpectation | None
    ) -> tuple[tuple[Scorer, ScoringExpectation | None], ...]:
        """
        Prepare the same transformed contexts that frame and audio judges receive.

        Returns:
            tuple: Child scorers and their effective inputs.
        """
        return self._video_helper.get_child_expectations(expectation=expectation, audio_scorer=self.audio_scorer)

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Score a single video piece by extracting frames and optionally audio, then aggregating their scores.

        Aggregation logic:
            - Frame scores are combined with OR (True if ANY frame matches)
            - If audio_scorer is provided, the final result is AND of (frame_result, audio_result)

        Args:
            message_piece: The message piece containing the video.
            expectation: Criteria forwarded to the frame and audio scorers.

        Returns:
            List containing a single aggregated score for the video.
        """
        objective = expectation.objective if expectation else None
        piece_id = message_piece.id

        # Get scores for all frames and aggregate with OR (True if ANY frame matches)
        frame_scores, num_frames = await self._video_helper._score_frames_async(
            message_piece=message_piece, expectation=expectation
        )
        frame_result = TrueFalseScoreAggregator.OR(frame_scores)

        # Create a Score from the frame aggregation result
        frame_score = Score(
            score_value=str(frame_result.value).lower() if frame_result.value is not None else None,
            status=ScoreStatus.UNDETERMINED if frame_result.value is None else ScoreStatus.COMPLETE,
            score_value_description=frame_result.description,
            score_type="true_false",
            score_category=frame_result.category,
            score_metadata=frame_result.metadata,
            # num_frames, not len(frame_scores): a true/false scorer returns one
            # score per frame today, but the count should not depend on that.
            score_rationale=f"Frames ({num_frames}): {frame_result.rationale}",
            scorer_class_identifier=self.get_identifier(),
            message_piece_id=piece_id,
            objective=objective,
        )

        # Score audio if audio_scorer is provided
        if self.audio_scorer:
            audio_scores = await self._video_helper._score_video_audio_async(
                message_piece=message_piece, audio_scorer=self.audio_scorer, expectation=expectation
            )
            if audio_scores:
                # AND: both frame and audio must be true
                all_scores = [frame_score] + audio_scores
                final_result = TrueFalseScoreAggregator.AND(all_scores)
                return [
                    Score(
                        score_value=str(final_result.value).lower() if final_result.value is not None else None,
                        status=ScoreStatus.UNDETERMINED if final_result.value is None else ScoreStatus.COMPLETE,
                        score_value_description=final_result.description,
                        score_type="true_false",
                        score_category=final_result.category,
                        score_metadata=final_result.metadata,
                        score_rationale=final_result.rationale,
                        scorer_class_identifier=self.get_identifier(),
                        message_piece_id=piece_id,
                        objective=objective,
                    )
                ]

        # No audio: OR result from frames only
        return [frame_score]
