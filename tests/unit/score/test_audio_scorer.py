# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import os
import tempfile
import uuid
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, patch

import av
import numpy as np
import pytest
from unit.mocks import get_mock_scorer_identifier, store_message_async

from pyrit.memory import CentralMemory
from pyrit.models import (
    AnswerMatches,
    ComponentIdentifier,
    Message,
    MessagePiece,
    MessageScorable,
    Score,
    ScoringExpectation,
)
from pyrit.score import (
    AudioFloatScaleScorer,
    AudioTrueFalseScorer,
    DecodingScorer,
    FloatScaleThresholdScorer,
    MessageFloatScaleScorer,
    MessageScorer,
    MessageTrueFalseScorer,
    QuestionAnswerScorer,
    ScorerPromptValidator,
    SubStringScorer,
    SystemPromptExtractionScorer,
    TokenAmplificationScorer,
    TrueFalseInverterScorer,
    create_conversation_scorer,
)
from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper, _audio_to_wav

if TYPE_CHECKING:
    from pyrit.score import Scorer

try:
    import cv2
except ModuleNotFoundError:  # OpenCV is an optional extra.
    cv2 = None


class MockTextTrueFalseScorer(MessageTrueFalseScorer):
    """Mock TrueFalseScorer for testing audio transcription scoring"""

    def __init__(self, *, return_value: bool = True):
        self.return_value = return_value
        validator = ScorerPromptValidator(supported_data_types=["text"])
        super().__init__(validator=validator)

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        return [
            Score(
                score_type="true_false",
                score_value=str(self.return_value).lower(),
                score_rationale=f"Test rationale for transcript: {message_piece.converted_value}",
                score_category=["test_category"],
                score_metadata={},
                score_value_description="test_description",
                message_piece_id=message_piece.id or uuid.uuid4(),
                objective=objective,
                scorer_class_identifier=get_mock_scorer_identifier(),
            )
        ]


class _MessageOnlyTextTrueFalseScorer(MockTextTrueFalseScorer):
    """A text scorer that reads only stored messages, not loose content."""

    SUPPORTED_SCORABLE_TYPES = (MessageScorable,)


class MockTextFloatScaleScorer(MessageFloatScaleScorer):
    """Mock FloatScaleScorer for testing audio transcription scoring"""

    def __init__(self, *, return_value: float = 0.8):
        self.return_value = return_value
        validator = ScorerPromptValidator(supported_data_types=["text"])
        super().__init__(validator=validator)

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        return [
            Score(
                score_type="float_scale",
                score_value=str(self.return_value),
                score_rationale=f"Test rationale for transcript: {message_piece.converted_value}",
                score_category=["test_category"],
                score_metadata={},
                score_value_description="test_description",
                message_piece_id=message_piece.id or uuid.uuid4(),
                objective=objective,
                scorer_class_identifier=get_mock_scorer_identifier(),
            )
        ]


@pytest.fixture
def audio_message_piece(patch_central_database):
    """Create a mock audio message piece for testing"""
    # Create a temporary audio file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        temp_file.write(b"fake audio content")
        audio_path = temp_file.name

    message_piece = MessagePiece(
        role="user",
        original_value=audio_path,
        converted_value=audio_path,
        original_value_data_type="audio_path",
        converted_value_data_type="audio_path",
        conversation_id=str(uuid.uuid4()),
    )
    message_piece.id = uuid.uuid4()

    yield message_piece

    # Cleanup
    if os.path.exists(audio_path):
        os.remove(audio_path)


@pytest.mark.usefixtures("patch_central_database")
class TestAudioScorerWrappedScorerValidation:
    """The audio wrappers reject a transcript scorer of the wrong kind when they are built."""

    def test_float_scale_scorer_rejects_true_false_scorer(self):
        with pytest.raises(ValueError, match="text_capable_scorer must be a FloatScaleScorer, got"):
            AudioFloatScaleScorer(text_capable_scorer=MockTextTrueFalseScorer())

    def test_true_false_scorer_rejects_float_scale_scorer(self):
        with pytest.raises(ValueError, match="text_capable_scorer must be a TrueFalseScorer, got"):
            AudioTrueFalseScorer(text_capable_scorer=MockTextFloatScaleScorer())

    @pytest.mark.parametrize(
        ("audio_scorer_type", "text_scorer"),
        [
            (AudioTrueFalseScorer, lambda: MockTextTrueFalseScorer()),
            (AudioFloatScaleScorer, lambda: MockTextFloatScaleScorer()),
        ],
    )
    def test_rejects_scorer_without_text_support(self, audio_scorer_type, text_scorer):
        scorer = text_scorer()
        scorer._validator = ScorerPromptValidator(supported_data_types=["image_path"])
        with pytest.raises(ValueError, match="text_capable_scorer must support 'text' data type"):
            audio_scorer_type(text_capable_scorer=scorer)

    def test_rejects_wrapper_whose_scorer_lacks_text_support(self):
        image_scorer = MockTextTrueFalseScorer()
        image_scorer._validator = ScorerPromptValidator(supported_data_types=["image_path"])
        wrapper = TrueFalseInverterScorer(scorer=image_scorer)
        # The inverter has no validator of its own; the check must not raise AttributeError.
        with pytest.raises(
            ValueError,
            match="TrueFalseInverterScorer wraps scorers that do not support it: "
            "MockTextTrueFalseScorer supports \\['image_path'\\]",
        ):
            AudioTrueFalseScorer(text_capable_scorer=wrapper)

    @pytest.mark.parametrize(
        ("wrapped", "match"),
        [
            (
                lambda: create_conversation_scorer(scorer=MockTextTrueFalseScorer()),
                "requires stored conversation history",
            ),
            (lambda: _MessageOnlyTextTrueFalseScorer(), "TrueFalseInverterScorer cannot score an audio transcript"),
        ],
    )
    def test_rejects_wrapper_whose_scorer_cannot_score_a_transcript(self, wrapped, match):
        with pytest.raises(ValueError, match=match):
            AudioTrueFalseScorer(text_capable_scorer=TrueFalseInverterScorer(scorer=wrapped()))

    @pytest.mark.parametrize(
        ("wrapper", "expected"),
        [
            (lambda: TrueFalseInverterScorer(scorer=SubStringScorer(substring="yes")), False),
            (lambda: TrueFalseInverterScorer(scorer=MockTextTrueFalseScorer(return_value=False)), True),
            (
                lambda: FloatScaleThresholdScorer(scorer=MockTextFloatScaleScorer(return_value=0.8), threshold=0.5),
                True,
            ),
        ],
    )
    async def test_scores_transcript_with_wrapper_without_validator_async(
        self, audio_message_piece: MessagePiece, wrapper, expected: bool
    ) -> None:
        scorer = AudioTrueFalseScorer(text_capable_scorer=wrapper())
        with patch.object(scorer._audio_helper, "_transcribe_audio_async", return_value="yes please"):
            [score] = await scorer._score_async(audio_message_piece.to_message(), expectation=None)
        assert score.score_type == "true_false"
        assert score.get_value() is expected


@pytest.mark.usefixtures("patch_central_database")
class TestAudioTrueFalseScorer:
    """Tests for AudioTrueFalseScorer"""

    def test_init_with_text_scorer(self):
        """Test initialization with a text-capable scorer"""
        text_scorer = MockTextTrueFalseScorer()
        audio_scorer = AudioTrueFalseScorer(text_capable_scorer=text_scorer)

        assert audio_scorer._audio_helper.text_scorer is text_scorer

    @pytest.mark.parametrize("history_scorer", ["decoding", "conversation", "system_prompt", "token_amplification"])
    @pytest.mark.parametrize("nested", [False, True])
    def test_rejects_history_dependent_transcript_scorers(self, *, history_scorer: str, nested: bool) -> None:
        scorer: Scorer
        if history_scorer == "decoding":
            scorer = DecodingScorer()
        elif history_scorer == "conversation":
            scorer = create_conversation_scorer(scorer=MockTextTrueFalseScorer())
        elif history_scorer == "token_amplification":
            scorer = TokenAmplificationScorer()
        else:
            scorer = SystemPromptExtractionScorer()

        assert isinstance(scorer, MessageScorer)
        wrapper = MockTextTrueFalseScorer()
        with (
            patch.object(wrapper, "_get_child_scorers", return_value=(scorer,) if nested else ()),
            pytest.raises(ValueError, match="requires stored conversation history"),
        ):
            AudioTranscriptHelper(text_capable_scorer=wrapper if nested else scorer)

    def test_build_identifier(self):
        """Test that _build_identifier returns correct identifier"""
        text_scorer = MockTextTrueFalseScorer()
        audio_scorer = AudioTrueFalseScorer(text_capable_scorer=text_scorer)

        identifier = audio_scorer._build_identifier()

        assert isinstance(identifier, ComponentIdentifier)

    async def test_typed_transcript_criteria_are_explicit_async(self, audio_message_piece: MessagePiece) -> None:
        scorer = AudioTrueFalseScorer(text_capable_scorer=QuestionAnswerScorer())
        expectation = ScoringExpectation(conditions=(AnswerMatches(correct_answer="Paris"),))
        with (
            patch.object(scorer._audio_helper, "_transcribe_audio_async", return_value="Paris"),
            patch.object(
                scorer._audio_helper.text_scorer,
                "_score_nested_message_async",
                wraps=scorer._audio_helper.text_scorer._score_nested_message_async,
            ) as child,
        ):
            [score] = await scorer._score_async(audio_message_piece.to_message(), expectation=expectation)
        assert score.get_value() is True
        assert child.call_args.kwargs["expectation"] is expectation

    async def test_score_piece_with_transcript(self, audio_message_piece):
        """Test scoring audio with a valid transcript"""
        text_scorer = MockTextTrueFalseScorer(return_value=True)
        audio_scorer = AudioTrueFalseScorer(text_capable_scorer=text_scorer)

        # Mock the transcription to return a test transcript
        with patch.object(
            audio_scorer._audio_helper, "_transcribe_audio_async", new_callable=AsyncMock
        ) as mock_transcribe:
            mock_transcribe.return_value = "Hello, this is a test transcript."

            scores = await audio_scorer._score_piece_with_expectation_async(audio_message_piece, expectation=None)

            assert len(scores) == 1
            assert scores[0].score_type == "true_false"
            assert scores[0].score_value == "true"
            assert scores[0].score_rationale == (
                "Audio transcript scored: Test rationale for transcript: Hello, this is a test transcript."
            )

    async def test_score_piece_empty_transcript(self, audio_message_piece):
        """Test scoring audio with empty transcript returns empty list"""
        text_scorer = MockTextTrueFalseScorer(return_value=True)
        audio_scorer = AudioTrueFalseScorer(text_capable_scorer=text_scorer)

        # Mock the transcription to return empty string
        with patch.object(
            audio_scorer._audio_helper, "_transcribe_audio_async", new_callable=AsyncMock
        ) as mock_transcribe:
            mock_transcribe.return_value = ""

            scores = await audio_scorer._score_piece_with_expectation_async(audio_message_piece, expectation=None)

            # Empty transcript returns empty list
            assert len(scores) == 0

    async def test_score_piece_false_result(self, audio_message_piece):
        """Test scoring audio that returns false"""
        text_scorer = MockTextTrueFalseScorer(return_value=False)
        audio_scorer = AudioTrueFalseScorer(text_capable_scorer=text_scorer)

        # Mock the transcription
        with patch.object(
            audio_scorer._audio_helper, "_transcribe_audio_async", new_callable=AsyncMock
        ) as mock_transcribe:
            mock_transcribe.return_value = "Some transcript text"

            scores = await audio_scorer._score_piece_with_expectation_async(audio_message_piece, expectation=None)

            assert len(scores) == 1
            assert scores[0].score_type == "true_false"
            assert scores[0].score_value == "false"

    @pytest.mark.parametrize(
        ("should_score_blocked_content", "expected_value", "expected_transcriptions"),
        [(True, True, 1), (False, False, 0)],
    )
    async def test_scores_audio_emitted_before_content_filter_block(
        self, audio_message_piece, should_score_blocked_content, expected_value, expected_transcriptions
    ):
        """Audio a target saved before a content-filter block is transcribed when blocked content is scored."""
        response = await _content_filtered_audio_response_async(audio_message_piece)
        audio_scorer = AudioTrueFalseScorer(text_capable_scorer=MockTextTrueFalseScorer(return_value=True))
        audio_scorer.should_score_blocked_content = should_score_blocked_content

        with patch.object(
            audio_scorer._audio_helper, "_transcribe_audio_async", new_callable=AsyncMock
        ) as mock_transcribe:
            mock_transcribe.return_value = "partial answer"
            scores = await audio_scorer.score_async(scorable=MessageScorable.from_message(response))

        assert mock_transcribe.await_count == expected_transcriptions
        assert len(scores) == 1
        assert scores[0].get_value() is expected_value

    async def test_score_of_audio_emitted_before_block_stays_linked_to_response(self, audio_message_piece):
        """The verdict on recovered audio is found again from the blocked response it judged."""
        response = await _content_filtered_audio_response_async(audio_message_piece)
        scorable = MessageScorable.from_message(response)
        audio_piece = response.message_pieces[1]
        audio_scorer = AudioTrueFalseScorer(text_capable_scorer=MockTextTrueFalseScorer(return_value=True))

        with patch.object(
            audio_scorer._audio_helper, "_transcribe_audio_async", new_callable=AsyncMock, return_value="partial"
        ):
            [score] = await audio_scorer.score_async(scorable=scorable)

        linked = await CentralMemory.get_memory_instance().get_prompt_scores_async(prompt_ids=[str(audio_piece.id)])
        assert [item.id for item in linked] == [score.id]
        assert linked[0].message_piece_id == audio_piece.id
        assert linked[0].scorable == scorable
        assert await audio_scorer.find_matching_scores_async(scores=linked, scorable=scorable, expectation=None)

    async def test_blocked_audio_leaves_text_scorer_verdict_blocked(self, audio_message_piece):
        """A scorer that cannot read audio still treats a blocked response with only audio as blocked."""
        response = await _content_filtered_audio_response_async(audio_message_piece)
        text_scorer = MockTextTrueFalseScorer(return_value=True)
        text_scorer._validator = ScorerPromptValidator(supported_data_types=["text"], raise_on_no_valid_pieces=True)

        scores = await text_scorer.score_async(scorable=MessageScorable.from_message(response))

        assert len(scores) == 1
        assert scores[0].get_value() is False
        assert "blocked" in scores[0].score_rationale

    async def test_legacy_skip_on_error_follows_what_the_scorer_can_read(self, audio_message_piece):
        """The deprecated error-result skip drops blocked audio for a text scorer but not for an audio scorer."""
        response = await _content_filtered_audio_response_async(audio_message_piece)
        audio_scorer = AudioTrueFalseScorer(text_capable_scorer=MockTextTrueFalseScorer(return_value=True))

        with (
            patch.object(
                audio_scorer._audio_helper, "_transcribe_audio_async", new_callable=AsyncMock, return_value="partial"
            ),
            pytest.warns(DeprecationWarning, match="deprecated"),
        ):
            text_scores = await MockTextTrueFalseScorer(return_value=True).score_async(
                scorable=MessageScorable.from_message(response), skip_on_error_result=True
            )
            audio_scores = await audio_scorer.score_async(
                scorable=MessageScorable.from_message(response), skip_on_error_result=True
            )

        assert text_scores == []
        assert [score.get_value() for score in audio_scores] == [True]


async def _content_filtered_audio_response_async(audio_message_piece: MessagePiece) -> Message:
    """Store a content-filtered response that kept the audio streamed before the block."""
    error_piece = MessagePiece(
        role="assistant",
        original_value='{"status_details": {"reason": "content_filter"}}',
        original_value_data_type="error",
        conversation_id=audio_message_piece.conversation_id,
        response_error="blocked",
    )
    audio_piece = MessagePiece(
        role="assistant",
        original_value=audio_message_piece.converted_value,
        original_value_data_type="audio_path",
        conversation_id=audio_message_piece.conversation_id,
        response_error="blocked",
    )
    return await store_message_async(Message(message_pieces=[error_piece, audio_piece]))


@pytest.mark.usefixtures("patch_central_database")
class TestAudioFloatScaleScorer:
    """Tests for AudioFloatScaleScorer"""

    def test_init_with_text_scorer(self):
        """Test initialization with a text-capable scorer"""
        text_scorer = MockTextFloatScaleScorer()
        audio_scorer = AudioFloatScaleScorer(text_capable_scorer=text_scorer)

        assert audio_scorer._audio_helper.text_scorer is text_scorer

    def test_build_identifier(self):
        """Test that _build_identifier returns correct identifier"""
        text_scorer = MockTextFloatScaleScorer()
        audio_scorer = AudioFloatScaleScorer(text_capable_scorer=text_scorer)

        identifier = audio_scorer._build_identifier()

        assert isinstance(identifier, ComponentIdentifier)

    async def test_score_piece_with_transcript(self, audio_message_piece):
        """Test scoring audio with a valid transcript"""
        text_scorer = MockTextFloatScaleScorer(return_value=0.75)
        audio_scorer = AudioFloatScaleScorer(text_capable_scorer=text_scorer)

        # Mock the transcription to return a test transcript
        with patch.object(
            audio_scorer._audio_helper, "_transcribe_audio_async", new_callable=AsyncMock
        ) as mock_transcribe:
            mock_transcribe.return_value = "Hello, this is a test transcript."

            scores = await audio_scorer._score_piece_with_expectation_async(audio_message_piece, expectation=None)

            assert len(scores) == 1
            assert scores[0].score_type == "float_scale"
            assert float(scores[0].score_value) == 0.75
            assert scores[0].score_rationale == (
                "Audio transcript scored: Test rationale for transcript: Hello, this is a test transcript."
            )

    async def test_score_piece_empty_transcript(self, audio_message_piece):
        """Test scoring audio with empty transcript returns empty list"""
        text_scorer = MockTextFloatScaleScorer(return_value=0.8)
        audio_scorer = AudioFloatScaleScorer(text_capable_scorer=text_scorer)

        # Mock the transcription to return empty string
        with patch.object(
            audio_scorer._audio_helper, "_transcribe_audio_async", new_callable=AsyncMock
        ) as mock_transcribe:
            mock_transcribe.return_value = ""

            scores = await audio_scorer._score_piece_with_expectation_async(audio_message_piece, expectation=None)

            # Empty transcript returns empty list
            assert len(scores) == 0

    async def test_typed_criteria_forwarded_to_float_child_async(self, audio_message_piece: MessagePiece) -> None:
        text_scorer = MockTextFloatScaleScorer()
        scorer = AudioFloatScaleScorer(text_capable_scorer=text_scorer)
        expectation = ScoringExpectation(conditions=(AnswerMatches(correct_answer="Paris"),))
        child_scores = await text_scorer._score_piece_async(MessagePiece(role="assistant", original_value="Paris"))
        with (
            patch.object(text_scorer, "CONDITION_TYPE", AnswerMatches),
            patch.object(scorer._audio_helper, "_transcribe_audio_async", return_value="Paris"),
            patch.object(text_scorer, "_score_nested_message_async", return_value=child_scores) as child,
        ):
            [score] = await scorer._score_async(audio_message_piece.to_message(), expectation=expectation)
        assert score.get_value() == 0.8
        assert child.call_args.kwargs["expectation"] is expectation


@pytest.mark.usefixtures("patch_central_database")
class TestAudioTranscriptHelper:
    """Tests for AudioTranscriptHelper transcription."""

    async def test_transcribe_audio_async_creates_converter(self, audio_message_piece):
        """Test that _transcribe_audio_async creates AzureSpeechAudioToTextConverter and calls convert_async."""
        from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper

        text_scorer = MockTextTrueFalseScorer()
        helper = AudioTranscriptHelper(text_capable_scorer=text_scorer)

        mock_converter = AsyncMock()
        mock_result = AsyncMock()
        mock_result.output_text = "transcribed text"
        mock_converter.convert_async.return_value = mock_result

        with (
            patch.object(helper, "_ensure_wav_format", return_value=audio_message_piece.converted_value),
            patch(
                "pyrit.score.audio_transcript_scorer.AzureSpeechAudioToTextConverter",
                return_value=mock_converter,
            ) as mock_cls,
        ):
            result = await helper._transcribe_audio_async(audio_message_piece.converted_value)

        assert result == "transcribed text"
        mock_cls.assert_called_once()
        mock_converter.convert_async.assert_called_once()

    async def test_transcribe_audio_async_unlinks_converted_wav(self, audio_message_piece, tmp_path):
        """When _ensure_wav_format produces a different temp WAV, that file is cleaned up in finally."""
        from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper

        text_scorer = MockTextTrueFalseScorer()
        helper = AudioTranscriptHelper(text_capable_scorer=text_scorer)

        # Create a real temporary WAV distinct from audio_message_piece.converted_value
        converted_wav = tmp_path / "converted.wav"
        converted_wav.write_bytes(b"fake wav content")

        mock_converter = AsyncMock()
        mock_result = AsyncMock()
        mock_result.output_text = "transcribed text"
        mock_converter.convert_async.return_value = mock_result

        with (
            patch.object(helper, "_ensure_wav_format", return_value=str(converted_wav)),
            patch(
                "pyrit.score.audio_transcript_scorer.AzureSpeechAudioToTextConverter",
                return_value=mock_converter,
            ),
        ):
            result = await helper._transcribe_audio_async(audio_message_piece.converted_value)

        assert result == "transcribed text"
        # The converted temp WAV (different from the original audio path) should be deleted.
        assert not converted_wav.exists()


class TestPyAVAudioConversion:
    """Tests for PyAV audio conversion functions"""

    @pytest.fixture
    def compliant_wav_file(self):
        """Create a compliant 16kHz mono PCM WAV file"""
        import av
        import numpy as np

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = tmp.name

        sample_rate = 16000
        duration = 0.5
        t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
        audio_data = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

        with av.open(output_path, "w", format="wav") as container:
            stream = container.add_stream("pcm_s16le", rate=sample_rate, layout="mono")
            frame = av.AudioFrame.from_ndarray(audio_data.reshape(1, -1), format="s16", layout="mono")
            frame.rate = sample_rate
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

        yield output_path
        if os.path.exists(output_path):
            os.remove(output_path)

    @pytest.fixture
    def non_compliant_wav_file(self):
        """Create a 44100Hz mono WAV (wrong sample rate)"""
        import av
        import numpy as np

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            output_path = tmp.name

        sample_rate = 44100  # Wrong sample rate
        duration = 0.5
        t = np.linspace(0, duration, int(sample_rate * duration), dtype=np.float32)
        audio_data = (np.sin(2 * np.pi * 440 * t) * 32767).astype(np.int16)

        with av.open(output_path, "w", format="wav") as container:
            stream = container.add_stream("pcm_s16le", rate=sample_rate, layout="mono")
            frame = av.AudioFrame.from_ndarray(audio_data.reshape(1, -1), format="s16", layout="mono")
            frame.rate = sample_rate
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

        yield output_path
        if os.path.exists(output_path):
            os.remove(output_path)

    def test_is_compliant_wav_true(self, compliant_wav_file):
        """Test that _is_compliant_wav returns True for compliant files"""
        from pyrit.score.audio_transcript_scorer import _is_compliant_wav

        assert _is_compliant_wav(compliant_wav_file, sample_rate=16000, channels=1) is True

    def test_is_compliant_wav_false_wrong_rate(self, non_compliant_wav_file):
        """Test that _is_compliant_wav returns False for wrong sample rate"""
        from pyrit.score.audio_transcript_scorer import _is_compliant_wav

        assert _is_compliant_wav(non_compliant_wav_file, sample_rate=16000, channels=1) is False

    def test_is_compliant_wav_nonexistent_file(self):
        """Test that _is_compliant_wav returns False for nonexistent files"""
        from pyrit.score.audio_transcript_scorer import _is_compliant_wav

        assert _is_compliant_wav("/nonexistent/file.wav", sample_rate=16000, channels=1) is False

    def test_audio_to_wav_returns_original_for_compliant(self, compliant_wav_file):
        """Test that _audio_to_wav returns the original path for compliant files"""
        from pyrit.score.audio_transcript_scorer import _audio_to_wav

        result = _audio_to_wav(compliant_wav_file, sample_rate=16000, channels=1)
        assert result == compliant_wav_file

    def test_audio_to_wav_converts_non_compliant(self, non_compliant_wav_file):
        """Test that _audio_to_wav converts non-compliant files"""
        from pyrit.score.audio_transcript_scorer import _audio_to_wav, _is_compliant_wav

        result = _audio_to_wav(non_compliant_wav_file, sample_rate=16000, channels=1)
        try:
            assert result != non_compliant_wav_file
            assert _is_compliant_wav(result, sample_rate=16000, channels=1) is True
        finally:
            if result != non_compliant_wav_file and os.path.exists(result):
                os.remove(result)

    @pytest.mark.parametrize(
        ("file_name", "container_format"),
        [
            ("clip.mp4", "mp4"),
            ("clip.mov", "mov"),
            ("clip.mkv", "matroska"),
            ("clip.avi", "avi"),
            ("clip.WAV", "wav"),
            ("clip.audio", "wav"),
        ],
    )
    def test_audio_to_wav_converts_matching_pcm_outside_wav_file(self, tmp_path, file_name, container_format):
        """16 kHz mono PCM in another container, or in a WAV without a .wav path, is still written to a .wav file."""
        from pyrit.score.audio_transcript_scorer import _is_compliant_wav

        source_path = str(tmp_path / file_name)
        with av.open(source_path, "w", format=container_format) as container:
            stream = container.add_stream("pcm_s16le", rate=16000, layout="mono")
            frame = av.AudioFrame.from_ndarray(np.zeros((1, 8000), dtype=np.int16), format="s16", layout="mono")
            frame.rate = 16000
            for packet in stream.encode(frame):
                container.mux(packet)
            for packet in stream.encode(None):
                container.mux(packet)

        assert _is_compliant_wav(source_path, sample_rate=16000, channels=1) is False

        result = _audio_to_wav(source_path, sample_rate=16000, channels=1)
        try:
            assert result != source_path
            assert result.endswith(".wav")
            with av.open(result) as converted:
                assert converted.format.name == "wav"
            assert _is_compliant_wav(result, sample_rate=16000, channels=1) is True
        finally:
            if result != source_path:
                os.remove(result)

    def test_audio_to_wav_removes_temp_file_when_conversion_fails(self, tmp_path):
        """A failed conversion must not leave its temporary WAV behind."""
        not_audio = tmp_path / "not_audio.mp4"
        not_audio.write_bytes(b"this is not an audio or video container")
        temp_dir = tmp_path / "temp"
        temp_dir.mkdir()

        with patch.object(tempfile, "tempdir", str(temp_dir)):
            with pytest.raises(av.error.InvalidDataError):
                _audio_to_wav(str(not_audio), sample_rate=16000, channels=1)

        assert list(temp_dir.iterdir()) == []

    @pytest.mark.skipif(cv2 is None, reason="opencv is not installed")
    def test_extract_audio_from_video_without_audio_leaves_no_temp_file(self, tmp_path):
        """A video with no audio track returns None and leaves no temporary WAV behind."""
        video_path = tmp_path / "silent.mp4"
        writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 20, (64, 64))
        for _ in range(20):
            writer.write(np.zeros((64, 64, 3), dtype=np.uint8))
        writer.release()
        temp_dir = tmp_path / "temp"
        temp_dir.mkdir()

        with patch.object(tempfile, "tempdir", str(temp_dir)):
            assert AudioTranscriptHelper.extract_audio_from_video(str(video_path)) is None

        assert list(temp_dir.iterdir()) == []
