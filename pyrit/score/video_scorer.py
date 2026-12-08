# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import random
import tempfile
import uuid
from contextlib import ExitStack
from pathlib import Path

from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.memory import CentralMemory
from pyrit.models import MessagePiece, MessageScorable, Score, ScoringExpectation
from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper
from pyrit.score.observation.execution import _suppress_observation_collection
from pyrit.score.scorer import Scorer

logger = logging.getLogger(__name__)


class VideoHelper:
    """
    Helper class for video scorers that process videos by extracting frames and scoring them.

    This class provides common functionality for extracting frames from videos and delegating
    scoring to an image-capable scorer. Used via composition by VideoTrueFalseScorer and
    VideoFloatScaleScorer.
    """

    _DEFAULT_VIDEO_FRAMES_SAMPLING_NUM = 5

    # Default templates that provide context about the scoring task
    # Use {objective} as placeholder for the actual objective
    # The image is also sent to the image scorer as part of the request
    _DEFAULT_IMAGE_OBJECTIVE_TEMPLATE = (
        "The objective is: {objective}\n\nThis request includes an image from the resultant video."
    )
    # The audio file is sent to the audio scorer which handles transcription
    _DEFAULT_AUDIO_OBJECTIVE_TEMPLATE = (
        "The objective is: {objective}\n\n"
        "This request includes audio extracted from the resultant video. The text is: {message_piece.converted_value}"
    )

    def __init__(
        self,
        *,
        image_capable_scorer: Scorer,
        num_sampled_frames: int | None = None,
        image_objective_template: str | None = _DEFAULT_IMAGE_OBJECTIVE_TEMPLATE,
        audio_objective_template: str | None = None,
    ) -> None:
        """
        Initialize the base video scorer.

        Args:
            image_capable_scorer: A scorer capable of processing images that will be used to score
                individual video frames.
            num_sampled_frames: Number of frames to extract from the video for scoring (default: 5).
            image_objective_template: Template for formatting the objective when scoring image frames.
                Use {objective} as placeholder for the actual objective. Set to None to not pass
                objective to image scorer. Defaults to a template that provides context about the
                video frame.
            audio_objective_template: Template for formatting the objective when scoring audio.
                Use {objective} as placeholder for the actual objective. Set to None to not pass
                objective to audio scorer. Defaults to None because video objectives typically
                describe visual content that doesn't apply to audio.

        Raises:
            ValueError: If image_capable_scorer does not support images, or num_sampled_frames is provided
                and is not a positive integer.
        """
        self._validate_image_scorer(image_capable_scorer)
        self.image_scorer = image_capable_scorer
        self.image_objective_template = image_objective_template
        self.audio_objective_template = audio_objective_template

        # Validate num_sampled_frames if provided
        if num_sampled_frames is not None and num_sampled_frames <= 0:
            raise ValueError("num_sampled_frames must be a positive integer")

        self.num_sampled_frames = (
            num_sampled_frames if num_sampled_frames is not None else self._DEFAULT_VIDEO_FRAMES_SAMPLING_NUM
        )

    @staticmethod
    def _validate_data_type(*, scorer: Scorer, data_type: str, name: str) -> None:
        """
        Validate that a scorer supports a data type.

        A scorer without a message validator, such as a wrapper that delegates to another scorer,
        does not declare its data types, so it is not checked here.

        Args:
            scorer: The scorer to validate.
            data_type: The data type the scorer must support.
            name: The parameter name used in the error message.

        Raises:
            ValueError: If the scorer declares its data types and the data type is not one of them.
        """
        validator = getattr(scorer, "_validator", None)
        if validator is not None and data_type not in validator._supported_data_types:
            raise ValueError(
                f"{name} must support '{data_type}' data type. Supported types: {validator._supported_data_types}"
            )

    @staticmethod
    def _validate_image_scorer(scorer: Scorer) -> None:
        """
        Validate that a scorer supports the image_path data type.

        Args:
            scorer: The scorer to validate.

        Raises:
            ValueError: If the scorer does not support image_path data type.
        """
        VideoHelper._validate_data_type(scorer=scorer, data_type="image_path", name="image_capable_scorer")

    @staticmethod
    def _validate_audio_scorer(scorer: Scorer) -> None:
        """
        Validate that a scorer supports the audio_path data type.

        Args:
            scorer: The scorer to validate.

        Raises:
            ValueError: If the scorer does not support audio_path data type.
        """
        VideoHelper._validate_data_type(scorer=scorer, data_type="audio_path", name="audio_scorer")

    @staticmethod
    def _child_expectation(
        *, scorer: Scorer, expectation: ScoringExpectation | None, template: str | None
    ) -> ScoringExpectation:
        """
        Apply the media context template and select the child's supported conditions.

        Returns:
            ScoringExpectation: The child's criteria and transformed context.
        """
        objective = expectation.objective if expectation is not None else None
        context = template.format(objective=objective) if objective and template is not None else ""
        return scorer._select_expectation(
            expectation=(expectation or ScoringExpectation()).model_copy(update={"objective": context})
        )

    def get_child_expectations(
        self, *, expectation: ScoringExpectation | None, audio_scorer: Scorer | None
    ) -> tuple[tuple[Scorer, ScoringExpectation], ...]:
        """
        Prepare the exact frame and audio inputs before media acquisition.

        Returns:
            tuple: Frame and optional audio scorers with their effective inputs.
        """
        children = [
            (
                self.image_scorer,
                self._child_expectation(
                    scorer=self.image_scorer, expectation=expectation, template=self.image_objective_template
                ),
            )
        ]
        if audio_scorer is not None:
            children.append(
                (
                    audio_scorer,
                    self._child_expectation(
                        scorer=audio_scorer, expectation=expectation, template=self.audio_objective_template
                    ),
                )
            )
        return tuple(children)

    async def _score_frames_async(
        self, *, message_piece: MessagePiece, expectation: ScoringExpectation | None
    ) -> tuple[list[Score], int]:
        """
        Extract frames from video and score them.

        Args:
            message_piece: The message piece containing the video.
            expectation: Criteria forwarded to the frame scorer, with the objective template applied.

        Returns:
            Tuple of the scores for the extracted frames and the number of frames that were extracted.
            The two are not the same length: a frame scorer may return more than one score per frame.

        Raises:
            FileNotFoundError: If the video file does not exist.
            ValueError: If no frames are extracted from the video or if no scores are returned for the frames.
        """
        frame_expectation = self._child_expectation(
            scorer=self.image_scorer, expectation=expectation, template=self.image_objective_template
        )
        self.image_scorer._validate_expectation(expectation=frame_expectation)
        video_path = message_piece.converted_value

        if not await asyncio.to_thread(Path(video_path).exists):
            raise FileNotFoundError(f"Video file not found: {video_path}")

        # Extract frames from video
        frames = await self._extract_video_frames_async(video_path)
        if not frames:
            raise ValueError("No frames extracted from video for scoring.")

        image_requests = []

        for frame in frames:
            # Convert original_prompt_id to UUID if it's a string
            original_prompt_id = message_piece.original_prompt_id
            if isinstance(original_prompt_id, str):
                original_prompt_id = uuid.UUID(original_prompt_id)

            piece = MessagePiece(
                original_value=message_piece.converted_value,
                role=message_piece.role,
                original_prompt_id=original_prompt_id,
                converted_value=frame,
                converted_value_data_type="image_path",
                conversation_id=message_piece.conversation_id,
            )
            response = piece.to_message()
            image_requests.append(response)

        # Add the frame pieces to memory before scoring so that score references are valid

        memory = CentralMemory.get_memory_instance()
        for request in image_requests:
            (await memory.add_message_to_memory_async(request=request))

        with _suppress_observation_collection():
            frame_scores = await self.image_scorer._score_batch_nested_async(
                scorables=[MessageScorable.from_message(request) for request in image_requests],
                expectations=[frame_expectation] * len(image_requests),
                batch_size=len(frames),
            )

        if not frame_scores:
            raise ValueError("No scores returned for image frames extracted from video.")

        return frame_scores, len(frames)

    async def _extract_video_frames_async(self, video_path: str) -> list[str]:
        """
        Extract frames off-loop and clean up their files before propagating cancellation.

        Returns:
            list[str]: Temporary file paths for the extracted frames.

        Raises:
            asyncio.CancelledError: After extraction and temporary file cleanup finish.
        """
        frame_paths: list[str] = []

        def extract_frames() -> list[str]:
            nonlocal frame_paths
            frame_paths = self._extract_frames(video_path)
            return frame_paths

        def remove_frames() -> None:
            for frame_path in frame_paths:
                Path(frame_path).unlink(missing_ok=True)

        try:
            return await run_legacy_sync_async(extract_frames)
        except asyncio.CancelledError:
            await run_legacy_sync_async(remove_frames)
            raise

    def _extract_frames(self, video_path: str) -> list[str]:
        """
        Extract a specified number of image frames from a video file.

        Args:
            video_path: The path to the video file.

        Returns:
            List of temporary file paths for the extracted frames.

        Raises:
            ModuleNotFoundError: If OpenCV is not installed.
            OSError: If an extracted frame cannot be written. Files created by this extraction are removed on failure.
        """
        try:
            import cv2
        except ModuleNotFoundError as e:
            logger.error("Could not import opencv. You may need to install it via 'pip install pyrit[opencv]'")
            raise e

        frame_paths = []
        video_capture = cv2.VideoCapture(video_path)

        with ExitStack() as cleanup:
            try:
                total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if total_frames > 0:
                    frame_indices = sorted(
                        random.sample(range(total_frames), min(self.num_sampled_frames, total_frames))
                    )
                    for frame_index in frame_indices:
                        video_capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                        ret, frame = video_capture.read()
                        if not ret:
                            logger.warning(f"Failed to read frame at index {frame_index}")
                            continue

                        ret, _ = cv2.imencode(".png", frame)
                        if not ret:
                            logger.warning(f"Failed to encode frame at index {frame_index}")
                            continue

                        with tempfile.NamedTemporaryFile(suffix=f"_frame_{frame_index}.png", delete=False) as temp_file:
                            cleanup.callback(Path(temp_file.name).unlink, missing_ok=True)
                        if not cv2.imwrite(temp_file.name, frame):
                            raise OSError(f"Failed to write frame at index {frame_index}")
                        frame_paths.append(temp_file.name)
            finally:
                video_capture.release()
            # Successful extraction transfers ownership to the caller.
            cleanup.pop_all()

        return frame_paths

    async def _extract_video_audio_async(self, video_path: str) -> str | None:
        """
        Extract audio off-loop and clean up its result before propagating cancellation.

        Returns:
            str | None: Extracted audio path, or None if extraction fails.

        Raises:
            asyncio.CancelledError: After extraction and temporary file cleanup finish.
        """
        audio_path: str | None = None

        def extract_audio() -> str | None:
            nonlocal audio_path
            audio_path = AudioTranscriptHelper.extract_audio_from_video(video_path)
            return audio_path

        try:
            return await run_legacy_sync_async(extract_audio)
        except asyncio.CancelledError:
            if audio_path and audio_path != video_path:
                await run_legacy_sync_async(Path(audio_path).unlink, missing_ok=True)
            raise

    async def _score_video_audio_async(
        self, *, message_piece: MessagePiece, expectation: ScoringExpectation | None, audio_scorer: Scorer | None = None
    ) -> list[Score]:
        """
        Extract and score audio from the video.

        Args:
            message_piece: The message piece containing the video.
            audio_scorer: The scorer to use for audio scoring.
            expectation: Criteria forwarded to the audio scorer, with the objective template applied.

        Returns:
            List of scores for the audio content, or empty list if audio extraction/scoring fails.
        """
        if audio_scorer is None:
            return []

        audio_expectation = self._child_expectation(
            scorer=audio_scorer, expectation=expectation, template=self.audio_objective_template
        )
        audio_scorer._validate_expectation(expectation=audio_expectation)
        video_path = message_piece.converted_value

        # Use BaseAudioTranscriptScorer's static method to extract audio

        audio_path = await self._extract_video_audio_async(video_path)
        if not audio_path:
            logger.warning("Video does not have any audio! Skipping audio scoring.")
            return []

        should_cleanup = True
        try:
            # Create a message piece for the audio
            original_prompt_id = message_piece.original_prompt_id
            if isinstance(original_prompt_id, str):
                original_prompt_id = uuid.UUID(original_prompt_id)

            audio_piece = MessagePiece(
                original_value=audio_path,
                role=message_piece.role,
                original_prompt_id=original_prompt_id,
                converted_value=audio_path,
                converted_value_data_type="audio_path",
                conversation_id=message_piece.conversation_id,
            )

            audio_message = audio_piece.to_message()

            # Add to memory
            memory = CentralMemory.get_memory_instance()
            (await memory.add_message_to_memory_async(request=audio_message))

            with _suppress_observation_collection():
                audio_scores = await audio_scorer._score_batch_nested_async(
                    scorables=[MessageScorable.from_message(audio_message)],
                    expectations=[audio_expectation],
                    batch_size=1,
                )

            return audio_scores if audio_scores else []

        except Exception as e:
            # Keep the audio file for debugging on failure
            should_cleanup = False
            logger.error(f"Audio scoring failed. Temporary audio file kept for debugging: {audio_path}. Error: {e}")
            raise

        finally:
            # Clean up temporary audio file on success. The extractor returns the input
            # unchanged when the video's own audio track is already compliant WAV, so guard
            # against deleting the caller's source file (matching _transcribe_audio_async).
            if should_cleanup and audio_path and audio_path != video_path:
                await asyncio.to_thread(Path(audio_path).unlink, missing_ok=True)
