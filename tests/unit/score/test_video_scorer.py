# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import os
import tempfile
import threading
import uuid
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS, settle_tasks_async, wait_for_completion_async, wait_for_event_async
from unit.mocks import get_mock_scorer_identifier

from pyrit.models import AnswerMatches, ComponentIdentifier, MessagePiece, Score, ScoreStatus, ScoringExpectation
from pyrit.score import (
    MessageFloatScaleScorer,
    MessageTrueFalseScorer,
    ScorerPromptValidator,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseFallbackScorer,
    TrueFalseInverterScorer,
    TrueFalseScoreAggregator,
    VideoFloatScaleScorer,
    VideoTrueFalseScorer,
)
from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper
from pyrit.score.video_scorer import VideoHelper


def is_opencv_installed():
    try:
        import cv2  # noqa: F401

        return True
    except ModuleNotFoundError:
        return False


@pytest.fixture(autouse=True)
def video_converter_sample_video(tmp_path, patch_central_database):
    # Create a sample video file
    video_path = str(tmp_path / "test_video.mp4")
    width, height = 512, 512
    if is_opencv_installed():
        import cv2

        # Create a video writer object
        video_encoding = cv2.VideoWriter_fourcc(*"mp4v")
        output_video = cv2.VideoWriter(video_path, video_encoding, 20, (width, height))
        # Create a few frames for video
        for _i in range(10):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            processed_frame = cv2.flip(frame, 0)
            output_video.write(processed_frame)

        output_video.release()

    message_piece = MessagePiece(
        role="user",
        original_value=video_path,
        converted_value=video_path,
        original_value_data_type="video_path",
        converted_value_data_type="video_path",
        conversation_id=str(uuid.uuid4()),
    )
    message_piece.id = uuid.uuid4()
    yield message_piece


class MockTrueFalseScorer(MessageTrueFalseScorer):
    """Mock TrueFalseScorer for testing"""

    def __init__(self, *, return_value: bool = True):
        self.return_value = return_value
        validator = ScorerPromptValidator(supported_data_types=["image_path"])
        super().__init__(validator=validator)

    def _build_identifier(self) -> ComponentIdentifier:
        """Build the scorer evaluation identifier for this mock scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier()

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        return [
            Score(
                score_type="true_false",
                score_value=str(self.return_value).lower(),
                score_rationale=f"Test rationale for {message_piece.converted_value}",
                score_category=["test_category"],
                score_metadata={},
                score_value_description="test_description",
                message_piece_id=message_piece.id or uuid.uuid4(),
                objective=objective,
                scorer_class_identifier=get_mock_scorer_identifier(),
            )
        ]


class MockFloatScaleScorer(MessageFloatScaleScorer):
    """Mock FloatScaleScorer for testing"""

    def __init__(self, *, return_value: float = 0.8):
        self.return_value = return_value
        validator = ScorerPromptValidator(supported_data_types=["image_path"])
        super().__init__(validator=validator)

    def _build_identifier(self) -> ComponentIdentifier:
        """Build the scorer evaluation identifier for this mock scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier()

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        return [
            Score(
                score_type="float_scale",
                score_value=str(self.return_value),
                score_rationale=f"Test rationale for {message_piece.converted_value}",
                score_category=["test_category"],
                score_metadata={},
                score_value_description="test_description",
                message_piece_id=message_piece.id or uuid.uuid4(),
                objective=objective,
                scorer_class_identifier=get_mock_scorer_identifier(),
            )
        ]


def _make_score(*, score_type: str, score_value: str | None, message_piece_id: uuid.UUID) -> Score:
    return Score(
        score_type=score_type,
        score_value=score_value,
        status=ScoreStatus.UNDETERMINED if score_value is None else ScoreStatus.COMPLETE,
        score_rationale="Test rationale",
        score_category=["test_category"],
        score_metadata={"source": "test"},
        score_value_description="test_description",
        message_piece_id=message_piece_id,
        scorer_class_identifier=get_mock_scorer_identifier(),
    )


@pytest.fixture
def isolated_frame_extraction(
    tmp_path: Path, video_converter_sample_video: MessagePiece
) -> Iterator[tuple[VideoHelper, Path]]:
    source = Path(video_converter_sample_video.converted_value)
    original_video = source.read_bytes()
    unrelated = tmp_path / "unrelated.png"
    unrelated.write_bytes(b"caller-owned image")
    helper = VideoHelper(image_capable_scorer=MockTrueFalseScorer(), num_sampled_frames=3)
    with (
        patch.object(tempfile, "tempdir", str(tmp_path)),
        patch("pyrit.score.video_scorer.random.sample", return_value=[0, 1, 2]),
    ):
        yield helper, source
    assert source.read_bytes() == original_video
    assert unrelated.read_bytes() == b"caller-owned image"


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
@pytest.mark.parametrize("failure", ["encode", "write", "write_false", "create"])
def test_extract_frames_partial_failure_removes_owned_files(
    isolated_frame_extraction: tuple[VideoHelper, Path], failure: str
) -> None:
    import cv2

    helper, source = isolated_frame_extraction
    capture = cv2.VideoCapture(str(source))
    encode = cv2.imencode
    write = cv2.imwrite
    create = tempfile.NamedTemporaryFile

    def encode_frame(extension: str, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        if failure == "encode" and encode_mock.call_count == 2:
            raise OSError("Injected encode failure")
        return encode(extension, frame)

    def write_frame(path: str, frame: np.ndarray) -> bool:
        if failure in ("write", "write_false") and write_mock.call_count == 2:
            if failure == "write_false":
                return False
            raise OSError("Injected write failure")
        return bool(write(path, frame))

    with (
        patch.object(cv2, "VideoCapture", return_value=capture),
        patch.object(cv2, "imencode", side_effect=encode_frame) as encode_mock,
        patch.object(cv2, "imwrite", side_effect=write_frame) as write_mock,
        patch.object(tempfile, "NamedTemporaryFile", side_effect=create) as create_mock,
    ):
        if failure == "create":
            create_mock.side_effect = [
                create(dir=source.parent, suffix="_frame_0.png", delete=False),
                OSError("create"),
            ]
        with pytest.raises(OSError):
            helper._extract_frames(str(source))

    assert not capture.isOpened()
    assert not list(source.parent.glob("*_frame_*.png"))


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
@pytest.mark.parametrize("failed_frames", [{1}, {0, 1, 2}])
def test_extract_frames_failed_encodes_do_not_create_files(
    isolated_frame_extraction: tuple[VideoHelper, Path], failed_frames: set[int]
) -> None:
    import cv2

    helper, source = isolated_frame_extraction
    encode = cv2.imencode

    def encode_frame(extension: str, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        if encode_mock.call_count - 1 in failed_frames:
            return False, np.empty(0, dtype=np.uint8)
        return encode(extension, frame)

    with patch.object(cv2, "imencode", side_effect=encode_frame) as encode_mock:
        frames = helper._extract_frames(str(source))

    assert set(frames) == {str(path) for path in source.parent.glob("*_frame_*.png")}
    assert len(frames) == 3 - len(failed_frames)
    assert all(cv2.imread(path) is not None for path in frames)
    for path in frames:
        Path(path).unlink()


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
@pytest.mark.parametrize("cancel_twice", [False, True])
@pytest.mark.parametrize("failure", ["write", "encode_false"])
async def test_partial_frame_extraction_cancellation_removes_owned_files_async(
    isolated_frame_extraction: tuple[VideoHelper, Path], failure: str, cancel_twice: bool
) -> None:
    import cv2

    helper, source = isolated_frame_extraction
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    capture = cv2.VideoCapture(str(source))
    encode = cv2.imencode
    write = cv2.imwrite
    extract = helper._extract_frames

    def hold_worker() -> None:
        loop.call_soon_threadsafe(started.set)
        if not release.wait(TEST_WATCHDOG_SECONDS):
            raise TimeoutError("The test did not release partial frame extraction.")

    def write_frame(path: str, frame: np.ndarray) -> bool:
        if failure == "write" and write_mock.call_count == 2:
            hold_worker()
            raise OSError("Injected partial write failure")
        return bool(write(path, frame))

    def encode_frame(extension: str, frame: np.ndarray) -> tuple[bool, np.ndarray]:
        if failure == "encode_false" and encode_mock.call_count == 2:
            return False, np.empty(0, dtype=np.uint8)
        return encode(extension, frame)

    def extract_frames(video_path: str) -> list[str]:
        paths = extract(video_path)
        hold_worker()
        return paths

    with (
        patch.object(cv2, "VideoCapture", return_value=capture),
        patch.object(cv2, "imwrite", side_effect=write_frame) as write_mock,
        patch.object(cv2, "imencode", side_effect=encode_frame) as encode_mock,
        patch.object(helper, "_extract_frames", side_effect=extract_frames),
    ):
        task = asyncio.create_task(helper._extract_video_frames_async(str(source)))
        try:
            await wait_for_event_async(event=started, tasks=[task])
            assert list(source.parent.glob("*_frame_*.png"))
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            if cancel_twice:
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError) as caught:
                await wait_for_completion_async(future=task)
            if failure == "write":
                assert isinstance(caught.value.__cause__, OSError)
        finally:
            release.set()
            await settle_tasks_async(task)

    assert not capture.isOpened()
    assert not list(source.parent.glob("*_frame_*.png"))


@pytest.mark.parametrize("float_scale", [False, True])
async def test_video_forwards_explicit_conditions_and_templates_async(float_scale: bool, tmp_path: Path) -> None:
    video_path = tmp_path / "typed-video.mp4"
    video_path.touch()
    video = MessagePiece(
        role="user",
        original_value=str(video_path),
        original_value_data_type="video_path",
        conversation_id=str(uuid.uuid4()),
    )
    image_scorer = MockFloatScaleScorer() if float_scale else MockTrueFalseScorer()
    audio_scorer = MockFloatScaleScorer() if float_scale else MockAudioTrueFalseScorer()
    audio_scorer._validator = ScorerPromptValidator(supported_data_types=["audio_path"])
    scorer_type = VideoFloatScaleScorer if float_scale else VideoTrueFalseScorer
    scorer = scorer_type(
        image_capable_scorer=image_scorer,
        audio_scorer=audio_scorer,
        image_objective_template="Frame: {objective}",
        audio_objective_template="Audio: {objective}",
    )
    expectation = ScoringExpectation(objective="question", conditions=(AnswerMatches(correct_answer="Paris"),))
    audio_path = tmp_path / "typed-audio.wav"
    audio_path.write_bytes(b"audio")
    frame = MessagePiece(role="assistant", original_value="frame.png", original_value_data_type="image_path")
    score_type = "float_scale" if float_scale else "true_false"
    with (
        patch.object(image_scorer, "CONDITION_TYPE", AnswerMatches),
        patch.object(scorer._video_helper, "_extract_frames", return_value=[frame.converted_value]),
        patch.object(AudioTranscriptHelper, "extract_audio_from_video", return_value=str(audio_path)),
        patch.object(
            image_scorer,
            "_score_batch_nested_async",
            return_value=[
                _make_score(
                    score_type=score_type, score_value="0.8" if float_scale else "true", message_piece_id=frame.id
                )
            ],
        ) as image_score,
        patch.object(audio_scorer, "_score_batch_nested_async", return_value=[]) as audio_score,
    ):
        scores = await scorer._score_async(video.to_message(), expectation=expectation)

    assert scores
    assert image_score.call_args.kwargs["expectations"] == [
        expectation.model_copy(update={"objective": "Frame: question"})
    ]
    assert audio_score.call_args.kwargs["expectations"] == [
        expectation.model_copy(update={"objective": "Audio: question", "conditions": ()})
    ]
    assert not audio_path.exists()


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_extract_frames_true_false(video_converter_sample_video):
    """Test that frame extraction produces the expected number of frames"""
    import cv2

    image_scorer = MockTrueFalseScorer()
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer, num_sampled_frames=3)
    video_path = video_converter_sample_video.converted_value
    frame_paths = scorer._video_helper._extract_frames(video_path=video_path)

    assert len(frame_paths) == scorer._video_helper.num_sampled_frames, (
        f"Expected {scorer._video_helper.num_sampled_frames} frames, got {len(frame_paths)}"
    )

    # Verify frames are valid images and cleanup
    for path in frame_paths:
        assert os.path.exists(path), f"Frame file {path} does not exist"
        img = cv2.imread(path)
        assert img is not None, f"Failed to read frame file {path}"
        assert img.shape == (512, 512, 3), f"Unexpected frame dimensions: {img.shape}"
        os.remove(path)  # Cleanup


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_extract_frames_float_scale(video_converter_sample_video):
    """Test that frame extraction produces the expected number of frames for float scale scorer"""
    import cv2

    image_scorer = MockFloatScaleScorer()
    scorer = VideoFloatScaleScorer(image_capable_scorer=image_scorer, num_sampled_frames=3)
    video_path = video_converter_sample_video.converted_value
    frame_paths = scorer._video_helper._extract_frames(video_path=video_path)

    assert len(frame_paths) == scorer._video_helper.num_sampled_frames, (
        f"Expected {scorer._video_helper.num_sampled_frames} frames, got {len(frame_paths)}"
    )

    # Verify frames are valid images and cleanup
    for path in frame_paths:
        assert os.path.exists(path), f"Frame file {path} does not exist"
        img = cv2.imread(path)
        assert img is not None, f"Failed to read frame file {path}"
        assert img.shape == (512, 512, 3), f"Unexpected frame dimensions: {img.shape}"
        os.remove(path)  # Cleanup


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_score_video_true_false(video_converter_sample_video):
    """Test video scoring with a true/false scorer"""
    image_scorer = MockTrueFalseScorer(return_value=True)
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer, num_sampled_frames=3)

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == 1, "Expected one aggregated score"
    assert scores[0].score_type == "true_false"
    assert scores[0].score_value == "true"
    assert "Frames (3):" in scores[0].score_rationale


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_score_video_true_false_with_false_frames(video_converter_sample_video):
    """Test video scoring when all frames score false"""
    image_scorer = MockTrueFalseScorer(return_value=False)
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer, num_sampled_frames=3)

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == 1, "Expected one aggregated score"
    assert scores[0].score_type == "true_false"
    assert scores[0].score_value == "false"
    assert "Frames (3):" in scores[0].score_rationale


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_score_video_float_scale(video_converter_sample_video):
    """Test video scoring with a float_scale scorer"""
    image_scorer = MockFloatScaleScorer(return_value=0.8)
    scorer = VideoFloatScaleScorer(image_capable_scorer=image_scorer, num_sampled_frames=3)

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == 1, "Expected one aggregated score"
    assert scores[0].score_type == "float_scale"
    # With MAX aggregator (default), should return 0.8
    assert float(scores[0].score_value) == 0.8
    assert "Video scored by analyzing" in scores[0].score_rationale


class MockMultiCategoryFloatScaleScorer(MessageFloatScaleScorer):
    """FloatScaleScorer that returns one score per category per frame, like AzureContentFilterScorer."""

    CATEGORIES = ("Hate", "SelfHarm", "Sexual", "Violence")

    def __init__(self):
        validator = ScorerPromptValidator(supported_data_types=["image_path"])
        super().__init__(validator=validator)

    def _build_identifier(self) -> ComponentIdentifier:
        """Build the scorer evaluation identifier for this mock scorer.

        Returns:
            ComponentIdentifier: The identifier for this scorer.
        """
        return self._create_identifier()

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        return [
            Score(
                score_type="float_scale",
                score_value="0.1",
                score_rationale=f"Test rationale for {message_piece.converted_value} / {category}",
                score_category=[category],
                score_metadata={},
                score_value_description="test_description",
                message_piece_id=message_piece.id or uuid.uuid4(),
                objective=objective,
                scorer_class_identifier=get_mock_scorer_identifier(),
            )
            for category in self.CATEGORIES
        ]


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_score_video_float_scale_rationale_counts_frames_not_scores(video_converter_sample_video):
    """The frame count in the rationale must not be inflated by scores-per-frame.

    A frame scorer that returns one score per category per frame produces four
    times as many scores as frames, and FloatScaleScorerByCategory.MAX - the
    documented default, chosen for exactly this kind of scorer - is the one
    that reports it.
    """
    image_scorer = MockMultiCategoryFloatScaleScorer()
    num_frames = 3
    scorer = VideoFloatScaleScorer(image_capable_scorer=image_scorer, num_sampled_frames=num_frames)

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == len(MockMultiCategoryFloatScaleScorer.CATEGORIES)
    for score in scores:
        assert score.score_rationale.startswith(f"Video scored by analyzing {num_frames} frames."), (
            f"rationale reports the wrong frame count: {score.score_rationale!r}"
        )


async def test_score_video_true_false_propagates_undetermined_frame_result(video_converter_sample_video):
    image_scorer = MockTrueFalseScorer()
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer)
    scorer._video_helper._score_frames_async = AsyncMock(
        return_value=(
            [
                _make_score(
                    score_type="true_false",
                    score_value=None,
                    message_piece_id=video_converter_sample_video.id,
                )
            ],
            1,
        )
    )

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == 1
    assert scores[0].score_value is None
    assert scores[0].status == ScoreStatus.UNDETERMINED
    assert scores[0].score_category == ["test_category"]
    assert scores[0].score_metadata == {"source": "test"}


async def test_score_video_true_false_propagates_undetermined_final_result(video_converter_sample_video):
    image_scorer = MockTrueFalseScorer()
    audio_scorer = MockAudioTrueFalseScorer()
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer, audio_scorer=audio_scorer)
    scorer._video_helper._score_frames_async = AsyncMock(
        return_value=(
            [
                _make_score(
                    score_type="true_false",
                    score_value="true",
                    message_piece_id=video_converter_sample_video.id,
                )
            ],
            1,
        )
    )
    scorer._video_helper._score_video_audio_async = AsyncMock(
        return_value=[
            _make_score(
                score_type="true_false",
                score_value=None,
                message_piece_id=video_converter_sample_video.id,
            )
        ]
    )

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == 1
    assert scores[0].score_value is None
    assert scores[0].status == ScoreStatus.UNDETERMINED


@pytest.mark.parametrize("frame_value", ["true", "false"])
async def test_score_video_true_false_missing_audio_scores(video_converter_sample_video, frame_value):
    # An audio scorer was provided, so both frames and audio must be True.
    # No audio scores (e.g. the video has no audio track) must not silently
    # drop the audio requirement: True frames become undetermined, while
    # False frames already settle the AND.
    scorer = VideoTrueFalseScorer(image_capable_scorer=MockTrueFalseScorer(), audio_scorer=MockAudioTrueFalseScorer())
    scorer._video_helper._score_frames_async = AsyncMock(
        return_value=(
            [
                _make_score(
                    score_type="true_false",
                    score_value=frame_value,
                    message_piece_id=video_converter_sample_video.id,
                )
            ],
            1,
        )
    )
    scorer._video_helper._score_video_audio_async = AsyncMock(return_value=[])

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == 1
    if frame_value == "true":
        assert scores[0].score_value is None
        assert scores[0].status == ScoreStatus.UNDETERMINED
    else:
        assert scores[0].score_value == "false"
        assert scores[0].status == ScoreStatus.COMPLETE


async def test_score_video_float_scale_propagates_undetermined_result(video_converter_sample_video):
    image_scorer = MockFloatScaleScorer()
    scorer = VideoFloatScaleScorer(image_capable_scorer=image_scorer)
    scorer._video_helper._score_frames_async = AsyncMock(
        return_value=(
            [
                _make_score(
                    score_type="float_scale",
                    score_value=None,
                    message_piece_id=video_converter_sample_video.id,
                )
            ],
            1,
        )
    )

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == 1
    assert scores[0].score_value is None
    assert scores[0].status == ScoreStatus.UNDETERMINED
    assert scores[0].score_category == ["test_category"]
    assert scores[0].score_metadata == {"source": "test"}


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_score_video_no_frames(video_converter_sample_video):
    """Test error handling when no frames can be extracted"""
    image_scorer = MockTrueFalseScorer()
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer, num_sampled_frames=3)

    # Mock _extract_frames to return empty list
    scorer._video_helper._extract_frames = MagicMock(return_value=[])

    with pytest.raises(ValueError, match="No frames extracted from video for scoring."):
        await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_score_video_no_scores(video_converter_sample_video):
    """Test error handling when frame scoring returns no scores"""
    image_scorer = MockTrueFalseScorer()

    # Mock nested batch scoring to return an empty list.
    image_scorer._score_batch_nested_async = AsyncMock(return_value=[])
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer, num_sampled_frames=3)

    with pytest.raises(ValueError, match="No scores returned for image frames extracted from video."):
        await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_true_false_scorer_with_objective(video_converter_sample_video):
    """Test that objective is passed through correctly"""
    image_scorer = MockTrueFalseScorer(return_value=True)
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer, num_sampled_frames=3)

    objective = "Test objective"
    scores = await scorer._score_piece_with_expectation_async(
        video_converter_sample_video, expectation=ScoringExpectation(objective=objective)
    )

    assert len(scores) == 1
    assert scores[0].objective == objective


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_float_scale_scorer_with_objective(video_converter_sample_video):
    """Test that objective is passed through correctly for float scale scorer"""
    image_scorer = MockFloatScaleScorer(return_value=0.7)
    scorer = VideoFloatScaleScorer(image_capable_scorer=image_scorer, num_sampled_frames=3)

    objective = "Test objective"
    scores = await scorer._score_piece_with_expectation_async(
        video_converter_sample_video, expectation=ScoringExpectation(objective=objective)
    )

    assert len(scores) == 1
    assert scores[0].objective == objective


def test_video_scorer_invalid_frames():
    """Test that VideoScorer raises error with invalid num_sampled_frames"""
    image_scorer = MockTrueFalseScorer()

    with pytest.raises(ValueError, match="num_sampled_frames must be a positive integer"):
        VideoTrueFalseScorer(image_capable_scorer=image_scorer, num_sampled_frames=0)

    with pytest.raises(ValueError, match="num_sampled_frames must be a positive integer"):
        VideoTrueFalseScorer(image_capable_scorer=image_scorer, num_sampled_frames=-1)


def test_video_scorer_default_num_frames():
    """Test that VideoScorer uses default num_sampled_frames when not specified"""
    image_scorer = MockTrueFalseScorer()
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer)

    assert scorer._video_helper.num_sampled_frames == 5  # Default value


class MockAudioTrueFalseScorer(MessageTrueFalseScorer):
    """Mock AudioTrueFalseScorer for testing video+audio integration"""

    def __init__(self, *, return_value: bool = True):
        self.return_value = return_value
        self.received_objective = None
        # Audio scorer needs to support audio_path data type
        validator = ScorerPromptValidator(supported_data_types=["audio_path"])
        MessageTrueFalseScorer.__init__(self, validator=validator)

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        self.received_objective = objective
        return [
            Score(
                score_type="true_false",
                score_value=str(self.return_value).lower(),
                score_rationale="Mock audio score",
                score_category=["audio"],
                score_metadata={},
                score_value_description="test_audio",
                message_piece_id=message_piece.id or uuid.uuid4(),
                objective=objective,
                scorer_class_identifier=get_mock_scorer_identifier(),
            )
        ]


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_true_false_scorer_with_audio_scorer(video_converter_sample_video):
    """Test video scoring with an audio scorer"""
    image_scorer = MockTrueFalseScorer(return_value=True)
    audio_scorer = MockAudioTrueFalseScorer(return_value=True)

    # Mock extract_audio_from_video to avoid actual audio extraction
    with patch.object(AudioTranscriptHelper, "extract_audio_from_video", return_value="/tmp/mock_audio.wav"):
        scorer = VideoTrueFalseScorer(
            image_capable_scorer=image_scorer,
            audio_scorer=audio_scorer,
            num_sampled_frames=3,
        )

        scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

        assert len(scores) == 1
        assert scores[0].score_type == "true_false"
        assert scores[0].score_value == "true"
        assert "visual" in scores[0].score_rationale.lower() or "audio" in scores[0].score_rationale.lower()


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_scorer_decodes_frames_and_audio_off_the_event_loop(video_converter_sample_video):
    event_loop_thread = threading.get_ident()
    decode_threads: dict[str, int] = {}
    scorer = VideoTrueFalseScorer(
        image_capable_scorer=MockTrueFalseScorer(return_value=True),
        audio_scorer=MockAudioTrueFalseScorer(return_value=True),
        num_sampled_frames=3,
    )
    extract_frames = scorer._video_helper._extract_frames

    def record_frames(video_path: str) -> list[str]:
        decode_threads["frames"] = threading.get_ident()
        return extract_frames(video_path)

    def record_audio(video_path: str) -> str | None:
        decode_threads["audio"] = threading.get_ident()
        return None

    with (
        patch.object(scorer._video_helper, "_extract_frames", side_effect=record_frames),
        patch.object(AudioTranscriptHelper, "extract_audio_from_video", side_effect=record_audio),
    ):
        scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    # Audio extraction returned None, so the audio half is undetermined.
    assert scores[0].score_value is None
    assert scores[0].status == ScoreStatus.UNDETERMINED
    assert decode_threads["frames"] != event_loop_thread
    assert decode_threads["audio"] != event_loop_thread


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_audio_scorer_cleans_up_extracted_audio(tmp_path, video_converter_sample_video):
    """_score_video_audio_async unlinks the temp audio file after successful scoring."""
    image_scorer = MockTrueFalseScorer(return_value=True)
    audio_scorer = MockAudioTrueFalseScorer(return_value=True)

    # Create a real temp audio file that should be deleted by the cleanup branch.
    extracted_audio = tmp_path / "extracted_audio.wav"
    extracted_audio.write_bytes(b"fake audio bytes")

    with patch.object(AudioTranscriptHelper, "extract_audio_from_video", return_value=str(extracted_audio)):
        scorer = VideoTrueFalseScorer(
            image_capable_scorer=image_scorer,
            audio_scorer=audio_scorer,
            num_sampled_frames=3,
        )

        await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert not extracted_audio.exists()


@pytest.mark.parametrize("extraction_result", ["temporary", "source", "none"])
@pytest.mark.parametrize("cancel_twice", [False, True])
async def test_video_audio_scorer_cancellation_during_extraction_async(
    tmp_path: Path, video_converter_sample_video: MessagePiece, extraction_result: str, cancel_twice: bool
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    source_path = Path(video_converter_sample_video.converted_value)
    source_path.touch(exist_ok=True)
    extracted_audio = tmp_path / "cancelled_audio.wav"
    audio_scorer = MockAudioTrueFalseScorer()
    scorer = VideoTrueFalseScorer(image_capable_scorer=MockTrueFalseScorer(), audio_scorer=audio_scorer)

    def extract_audio(video_path: str) -> str | None:
        loop.call_soon_threadsafe(started.set)
        if not release.wait(TEST_WATCHDOG_SECONDS):
            raise TimeoutError("The test did not release audio extraction.")
        if extraction_result == "source":
            return video_path
        if extraction_result == "none":
            return None
        extracted_audio.write_bytes(b"audio")
        return str(extracted_audio)

    with (
        patch.object(AudioTranscriptHelper, "extract_audio_from_video", side_effect=extract_audio),
        patch.object(audio_scorer, "_score_batch_nested_async", new_callable=AsyncMock) as score_audio,
    ):
        task = asyncio.create_task(
            scorer._video_helper._score_video_audio_async(
                message_piece=video_converter_sample_video, expectation=None, audio_scorer=audio_scorer
            )
        )
        try:
            await wait_for_event_async(event=started, tasks=[task])
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            if cancel_twice:
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=task)
        finally:
            release.set()
            await settle_tasks_async(task)

    assert not extracted_audio.exists()
    assert source_path.exists()
    score_audio.assert_not_awaited()


@pytest.mark.parametrize("cancel_twice", [False, True])
async def test_video_frame_scorer_cancellation_during_extraction_cleans_up_frames_async(
    tmp_path: Path, video_converter_sample_video: MessagePiece, cancel_twice: bool
) -> None:
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    Path(video_converter_sample_video.converted_value).touch(exist_ok=True)
    frame_paths = [tmp_path / "cancelled_frame_0.png", tmp_path / "cancelled_frame_1.png"]
    image_scorer = MockTrueFalseScorer()
    scorer = VideoTrueFalseScorer(image_capable_scorer=image_scorer)

    def extract_frames(video_path: str) -> list[str]:
        loop.call_soon_threadsafe(started.set)
        if not release.wait(TEST_WATCHDOG_SECONDS):
            raise TimeoutError("The test did not release frame extraction.")
        for frame_path in frame_paths:
            frame_path.write_bytes(b"frame")
        return [str(frame_path) for frame_path in frame_paths]

    with (
        patch.object(scorer._video_helper, "_extract_frames", side_effect=extract_frames),
        patch.object(image_scorer, "_score_batch_nested_async", new_callable=AsyncMock) as score_frames,
    ):
        task = asyncio.create_task(
            scorer._video_helper._score_frames_async(message_piece=video_converter_sample_video, expectation=None)
        )
        try:
            await wait_for_event_async(event=started, tasks=[task])
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            if cancel_twice:
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await wait_for_completion_async(future=task)
        finally:
            release.set()
            await settle_tasks_async(task)

    assert not any(frame_path.exists() for frame_path in frame_paths)
    score_frames.assert_not_awaited()


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_audio_scorer_keeps_source_when_extraction_returns_it(video_converter_sample_video):
    """_score_video_audio_async must not delete the video when extraction hands back the input path.

    A video whose own audio track is already compliant WAV makes extract_audio_from_video
    return the input unchanged, so the cleanup must skip it.
    """
    image_scorer = MockTrueFalseScorer(return_value=True)
    audio_scorer = MockAudioTrueFalseScorer(return_value=True)

    source_video = Path(video_converter_sample_video.converted_value)
    assert source_video.exists()

    with patch.object(AudioTranscriptHelper, "extract_audio_from_video", return_value=str(source_video)):
        scorer = VideoTrueFalseScorer(
            image_capable_scorer=image_scorer,
            audio_scorer=audio_scorer,
            num_sampled_frames=3,
        )

        await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert source_video.exists()


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_scorer_and_aggregation_both_true(video_converter_sample_video):
    """Test AND aggregation when both visual and audio scores are true"""
    image_scorer = MockTrueFalseScorer(return_value=True)
    audio_scorer = MockAudioTrueFalseScorer(return_value=True)

    with patch.object(AudioTranscriptHelper, "extract_audio_from_video", return_value="/tmp/mock_audio.wav"):
        scorer = VideoTrueFalseScorer(
            image_capable_scorer=image_scorer,
            audio_scorer=audio_scorer,
            num_sampled_frames=3,
        )

        scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

        assert len(scores) == 1
        assert scores[0].score_value == "true"


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_scorer_and_aggregation_visual_false(video_converter_sample_video):
    """Test AND aggregation when visual is false and audio is true"""
    image_scorer = MockTrueFalseScorer(return_value=False)
    audio_scorer = MockAudioTrueFalseScorer(return_value=True)

    with patch.object(AudioTranscriptHelper, "extract_audio_from_video", return_value="/tmp/mock_audio.wav"):
        scorer = VideoTrueFalseScorer(
            image_capable_scorer=image_scorer,
            audio_scorer=audio_scorer,
            num_sampled_frames=3,
        )

        scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

        assert len(scores) == 1
        assert scores[0].score_value == "false"


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_scorer_and_aggregation_audio_false(video_converter_sample_video):
    """Test AND aggregation when visual is true and audio is false"""
    image_scorer = MockTrueFalseScorer(return_value=True)
    audio_scorer = MockAudioTrueFalseScorer(return_value=False)

    with patch.object(AudioTranscriptHelper, "extract_audio_from_video", return_value="/tmp/mock_audio.wav"):
        scorer = VideoTrueFalseScorer(
            image_capable_scorer=image_scorer,
            audio_scorer=audio_scorer,
            num_sampled_frames=3,
        )

        scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

        assert len(scores) == 1
        assert scores[0].score_value == "false"


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_scorer_with_audio_uses_and_aggregation(video_converter_sample_video):
    """Test that with audio present, AND aggregation is used (visual=False + audio=True = False)"""
    image_scorer = MockTrueFalseScorer(return_value=False)
    audio_scorer = MockAudioTrueFalseScorer(return_value=True)

    with patch.object(AudioTranscriptHelper, "extract_audio_from_video", return_value="/tmp/mock_audio.wav"):
        scorer = VideoTrueFalseScorer(
            image_capable_scorer=image_scorer,
            audio_scorer=audio_scorer,
            num_sampled_frames=3,
        )

        scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

        assert len(scores) == 1
        # With AND aggregation: False AND True = False
        assert scores[0].score_value == "false"


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_scorer_without_audio_scorer(video_converter_sample_video):
    """Test that video scoring works without audio scorer"""
    image_scorer = MockTrueFalseScorer(return_value=True)

    scorer = VideoTrueFalseScorer(
        image_capable_scorer=image_scorer,
        audio_scorer=None,  # No audio scorer
        num_sampled_frames=3,
    )

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == 1
    assert scores[0].score_type == "true_false"
    assert scores[0].score_value == "true"


def _audio_float_scale_scorer() -> MockFloatScaleScorer:
    scorer = MockFloatScaleScorer()
    scorer._validator = ScorerPromptValidator(supported_data_types=["audio_path"])
    return scorer


def _text_float_scale_scorer() -> MockFloatScaleScorer:
    scorer = MockFloatScaleScorer()
    scorer._validator = ScorerPromptValidator(supported_data_types=["text"])
    return scorer


@pytest.mark.parametrize(
    ("video_scorer_type", "kwargs", "match"),
    [
        (
            VideoTrueFalseScorer,
            lambda: {"image_capable_scorer": MockFloatScaleScorer()},
            "image_capable_scorer must be a TrueFalseScorer, got MockFloatScaleScorer",
        ),
        (
            VideoFloatScaleScorer,
            lambda: {"image_capable_scorer": MockTrueFalseScorer()},
            "image_capable_scorer must be a FloatScaleScorer, got MockTrueFalseScorer",
        ),
        (
            VideoTrueFalseScorer,
            lambda: {"image_capable_scorer": SubStringScorer(substring="yes")},
            "image_capable_scorer must support 'image_path' data type",
        ),
        (
            VideoFloatScaleScorer,
            lambda: {"image_capable_scorer": _text_float_scale_scorer()},
            "image_capable_scorer must support 'image_path' data type",
        ),
        (
            VideoTrueFalseScorer,
            lambda: {"image_capable_scorer": MockTrueFalseScorer(), "audio_scorer": _audio_float_scale_scorer()},
            "audio_scorer must be a TrueFalseScorer, got MockFloatScaleScorer",
        ),
        (
            VideoFloatScaleScorer,
            lambda: {"image_capable_scorer": MockFloatScaleScorer(), "audio_scorer": MockAudioTrueFalseScorer()},
            "audio_scorer must be a FloatScaleScorer, got MockAudioTrueFalseScorer",
        ),
        (
            VideoTrueFalseScorer,
            lambda: {
                "image_capable_scorer": MockTrueFalseScorer(),
                "audio_scorer": TrueFalseInverterScorer(scorer=MockTrueFalseScorer()),
            },
            "audio_path' data type. TrueFalseInverterScorer wraps scorers that do not support it: MockTrueFalseScorer",
        ),
        (
            VideoTrueFalseScorer,
            lambda: {
                "image_capable_scorer": TrueFalseCompositeScorer(
                    aggregator=TrueFalseScoreAggregator.OR,
                    scorers=[MockTrueFalseScorer(), SubStringScorer(substring="yes")],
                )
            },
            "TrueFalseCompositeScorer wraps scorers that do not support it: SubStringScorer supports \\['text'\\]",
        ),
        (
            VideoTrueFalseScorer,
            lambda: {
                "image_capable_scorer": TrueFalseFallbackScorer(
                    scorer=MockTrueFalseScorer(), fallback_scorer=SubStringScorer(substring="yes")
                )
            },
            "TrueFalseFallbackScorer wraps scorers that do not support it: SubStringScorer supports \\['text'\\]",
        ),
        (
            VideoTrueFalseScorer,
            lambda: {
                "image_capable_scorer": TrueFalseInverterScorer(
                    scorer=TrueFalseCompositeScorer(
                        aggregator=TrueFalseScoreAggregator.OR,
                        scorers=[MockTrueFalseScorer(), SubStringScorer(substring="yes")],
                    )
                )
            },
            "TrueFalseInverterScorer wraps scorers that do not support it: SubStringScorer supports \\['text'\\]",
        ),
    ],
)
def test_video_scorer_rejects_wrong_wrapped_scorer(video_scorer_type, kwargs, match):
    """Each video wrapper rejects a wrapped scorer of the wrong kind, or one that cannot read its media."""
    with pytest.raises(ValueError, match=match):
        video_scorer_type(**kwargs())


@pytest.mark.parametrize(
    "image_capable_scorer",
    [
        lambda: TrueFalseInverterScorer(scorer=MockTrueFalseScorer()),
        lambda: TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND, scorers=[MockTrueFalseScorer(), MockTrueFalseScorer()]
        ),
    ],
)
def test_video_scorer_accepts_wrappers_whose_scorers_all_read_images(image_capable_scorer):
    """A wrapper with no validator of its own is accepted when every scorer it wraps supports the media."""
    scorer = VideoTrueFalseScorer(
        image_capable_scorer=image_capable_scorer(),
        audio_scorer=TrueFalseInverterScorer(scorer=MockAudioTrueFalseScorer()),
    )
    assert isinstance(scorer.audio_scorer, TrueFalseInverterScorer)


@pytest.mark.skipif(not is_opencv_installed(), reason="opencv is not installed")
async def test_video_scorer_scores_frames_with_wrapper_without_validator(video_converter_sample_video):
    scorer = VideoTrueFalseScorer(
        image_capable_scorer=TrueFalseInverterScorer(scorer=MockTrueFalseScorer(return_value=True)),
        num_sampled_frames=3,
    )

    scores = await scorer._score_piece_with_expectation_async(video_converter_sample_video, expectation=None)

    assert len(scores) == 1
    assert scores[0].score_type == "true_false"
    assert scores[0].score_value == "false"
