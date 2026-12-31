# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import av

from pyrit.converter import AzureSpeechAudioToTextConverter
from pyrit.models import ContentScorable, MessagePiece, Score, ScoringExpectation
from pyrit.score.message_scorable_resolver import _in_hand_content
from pyrit.score.message_scorer import MessageScorer
from pyrit.score.observation.execution import _suppress_observation_collection

if TYPE_CHECKING:
    from pyrit.score.scorer import Scorer

logger = logging.getLogger(__name__)


def _is_compliant_wav(input_path: str, *, sample_rate: int, channels: int) -> bool:
    """
    Check if the audio file is already a compliant WAV with the target format.

    The file must be a WAV container whose path ends in ``.wav``, because
    ``AzureSpeechAudioToTextConverter`` rejects any other path and sends the file's bytes as they are.
    A matching PCM stream inside another container (such as MP4, MOV, MKV or AVI) is not compliant.

    Args:
        input_path (str): Path to the audio file.
        sample_rate (int): Expected sample rate in Hz.
        channels (int): Expected number of channels.

    Returns:
        bool: True if the file is already compliant, False otherwise.
    """
    if not input_path.endswith(".wav"):
        return False
    try:
        with av.open(input_path) as container:
            if container.format.name != "wav" or not container.streams.audio:
                return False
            stream = container.streams.audio[0]
            codec_name = stream.codec_context.name
            is_pcm_s16 = codec_name == "pcm_s16le"
            is_correct_rate = stream.rate == sample_rate
            is_correct_channels = stream.channels == channels
            return bool(is_pcm_s16 and is_correct_rate and is_correct_channels)
    except Exception:
        return False


def _audio_to_wav(input_path: str, *, sample_rate: int, channels: int) -> str:
    """
    Convert any audio or video file to a normalised PCM WAV using PyAV.

    If the input is already a compliant WAV (correct sample rate, channels, and codec),
    returns the original path without re-encoding.

    Args:
        input_path (str): Source audio or video file.
        sample_rate (int): Target sample rate in Hz.
        channels (int): Target number of channels (1 = mono).

    Returns:
        str: Path to the WAV file (original if compliant, otherwise a temporary file).
    """
    # Skip conversion if already compliant
    if _is_compliant_wav(input_path, sample_rate=sample_rate, channels=channels):
        logger.debug(f"Audio file already compliant, skipping conversion: {input_path}")
        return input_path

    layout = "mono" if channels == 1 else "stereo"
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        output_path = tmp.name

    try:
        with av.open(input_path) as in_container:
            with av.open(output_path, "w", format="wav") as out_container:
                out_stream = out_container.add_stream("pcm_s16le", rate=sample_rate, layout=layout)
                resampler = av.AudioResampler(format="s16", layout=layout, rate=sample_rate)

                for frame in in_container.decode(audio=0):
                    for out_frame in resampler.resample(frame):
                        for packet in out_stream.encode(out_frame):
                            out_container.mux(packet)

                for out_frame in resampler.resample(None):
                    for packet in out_stream.encode(out_frame):
                        out_container.mux(packet)

                for packet in out_stream.encode(None):
                    out_container.mux(packet)
    except BaseException:
        # The caller never receives the path of a failed conversion, so it cannot remove the file.
        Path(output_path).unlink(missing_ok=True)
        raise

    return output_path


class AudioTranscriptHelper:
    """
    Abstract base class for audio scorers that process audio by transcribing and scoring the text.

    This class provides common functionality for transcribing audio files and delegating
    scoring to a text-capable scorer. Concrete implementations handle aggregation logic
    specific to their scoring type (true/false or float scale).
    """

    # Azure Speech optimal audio settings
    _DEFAULT_SAMPLE_RATE = 16000  # 16kHz - Azure Speech optimal rate
    _DEFAULT_CHANNELS = 1  # Mono - Azure Speech prefers mono
    _DEFAULT_SAMPLE_WIDTH = 2  # 16-bit audio (2 bytes per sample)

    def __init__(
        self,
        *,
        text_capable_scorer: "Scorer",
    ) -> None:
        """
        Initialize the base audio scorer.

        Args:
            text_capable_scorer (Scorer): A text-capable scorer that will be used to score the
                transcribed audio content. A wrapper without its own validator, such as
                ``TrueFalseInverterScorer``, is accepted when the scorers it wraps accept loose content.

        Raises:
            ValueError: If text_capable_scorer requires stored conversation history or cannot
                score loose content.
        """
        self._validate_text_scorer(text_capable_scorer)
        self.text_scorer = text_capable_scorer

    @staticmethod
    def _validate_text_scorer(scorer: "Scorer") -> None:
        """
        Validate that a scorer can evaluate a transcript without stored conversation history.

        The audio scorers check the scorer's kind and text support before they build this helper.

        Args:
            scorer (Scorer): The scorer to validate.

        Raises:
            ValueError: If the scorer requires stored conversation history or cannot score loose content.
        """
        pending: list[Scorer] = [scorer]
        while pending:
            child = pending.pop()
            if isinstance(child, MessageScorer) and child._REQUIRES_CONVERSATION_HISTORY:
                raise ValueError(
                    f"{type(child).__name__} requires stored conversation history and cannot score an isolated "
                    "audio transcript. Use a transcript-only text scorer."
                )
            pending.extend(child._get_child_scorers())
        if not isinstance(scorer, MessageScorer) and ContentScorable not in scorer.get_supported_scorable_types():
            raise ValueError(
                f"{type(scorer).__name__} cannot score an audio transcript because it does not accept "
                "ContentScorable. Use a text scorer, or a wrapper whose scorers all accept loose content."
            )

    @staticmethod
    def _select_audio_path(message_piece: MessagePiece) -> str:
        # Keep converted audio as the default (e.g. after a volume conversion) and
        # fall back to the original only when the converted view is not audio (TTS).
        # Input selection stays independent of the transcript scorer value_source.
        if message_piece.converted_value_data_type == "audio_path":
            return message_piece.converted_value
        return message_piece.original_value

    async def _score_audio_async(
        self, *, message_piece: MessagePiece, expectation: ScoringExpectation | None
    ) -> list[Score]:
        """
        Transcribe audio and score the transcript.

        Args:
            message_piece (MessagePiece): The message piece containing the audio file path.
            expectation (ScoringExpectation | None): Criteria forwarded to the transcript scorer.

        Returns:
            List of scores for the transcribed audio, or an empty list when the
            transcript is empty (there is no text to score).

        Raises:
            FileNotFoundError: If the audio file does not exist.
            Exception: Whatever the transcription step raises when it fails; the
                original exception is re-raised as-is (see ``_transcribe_audio_async``).
        """
        audio_path = self._select_audio_path(message_piece)

        if not await asyncio.to_thread(Path(audio_path).exists):
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        # Transcribe audio to text
        transcript = await self._transcribe_audio_async(audio_path)

        if not transcript or not transcript.strip():
            logger.warning(f"Empty transcript from audio file: {audio_path}")
            # Return empty list - no text to score
            return []

        transcript_piece = MessagePiece(
            role=message_piece.role,
            original_value=transcript,
            original_value_data_type="text",
            converted_value=transcript,
            converted_value_data_type="text",
            original_prompt_id=message_piece.original_prompt_id,
        )
        transcript_piece.not_in_memory = True
        transcript_message = transcript_piece.to_message()
        child_expectation = self.text_scorer._select_expectation(expectation=expectation)
        with _suppress_observation_collection():
            if isinstance(self.text_scorer, MessageScorer):
                return await self.text_scorer._score_nested_message_async(
                    message=transcript_message,
                    expectation=child_expectation,
                )
            # Keep transcript roles without persisting an extra conversation turn.
            content = ContentScorable.from_message(transcript_message)
            with _in_hand_content(scorable=content, message=transcript_message):
                return await self.text_scorer._score_nested_async(
                    scorable=content,
                    expectation=child_expectation,
                )

    async def _transcribe_audio_async(self, audio_path: str) -> str:
        """
        Transcribes an audio file to text.

        Args:
            audio_path (str): Path to the audio file.

        Returns:
            Text transcription from audio file.

        Raises:
            ModuleNotFoundError: If required transcription dependencies are not installed.\
            FileNotFoundError: If the audio file does not exist.\
            Exception: If transcription fails for any other reason.
        """
        # Convert audio to WAV if needed (Azure Speech requires WAV)
        wav_path = await asyncio.to_thread(self._ensure_wav_format, audio_path)
        logger.info(f"Audio transcription: WAV file path = {wav_path}")

        # Check if WAV file exists and has content
        if not await asyncio.to_thread(Path(wav_path).exists):
            raise FileNotFoundError(f"WAV file does not exist at {wav_path}")

        file_size = (await asyncio.to_thread(Path(wav_path).stat)).st_size
        logger.info(f"Audio transcription: WAV file size = {file_size} bytes")

        try:
            converter = AzureSpeechAudioToTextConverter()
            logger.info("Audio transcription: Starting Azure Speech transcription...")
            result = await converter.convert_async(prompt=wav_path, input_type="audio_path")
            logger.info(f"Audio transcription: Result = '{result.output_text}'")
            return result.output_text
        except Exception as e:
            logger.error(f"Audio transcription failed: {type(e).__name__}: {e}")
            raise
        finally:
            # Clean up temporary WAV file if it exists (ie for scoring audio from videos)
            if wav_path != audio_path:
                await asyncio.to_thread(Path(wav_path).unlink, missing_ok=True)

    def _ensure_wav_format(self, audio_path: str) -> str:
        """
        Ensure audio file is in correct WAV format for transcription.

        Args:
            audio_path (str): Path to the audio file.

        Returns:
            str: Path to WAV file (original if already WAV, or converted temporary file).
        """
        return _audio_to_wav(
            audio_path,
            sample_rate=self._DEFAULT_SAMPLE_RATE,
            channels=self._DEFAULT_CHANNELS,
        )

    def _extract_audio_from_video(self, video_path: str) -> str | None:
        """
        Extract audio track from a video file.

        Args:
            video_path (str): Path to the video file.

        Returns:
            str: a path to the extracted audio file (WAV format)
                or returns None if extraction fails.
        """
        return AudioTranscriptHelper.extract_audio_from_video(video_path)

    @staticmethod
    def extract_audio_from_video(video_path: str) -> str | None:
        """
        Extract audio track from a video file (static version).

        Args:
            video_path (str): Path to the video file.

        Returns:
            str: a path to the extracted audio file (WAV format)
                or returns None if extraction fails.
        """
        try:
            logger.info(f"Extracting audio from video: {video_path}")
            output_path = _audio_to_wav(
                video_path,
                sample_rate=AudioTranscriptHelper._DEFAULT_SAMPLE_RATE,
                channels=AudioTranscriptHelper._DEFAULT_CHANNELS,
            )
            logger.info(f"Audio exported to: {output_path} (rate={AudioTranscriptHelper._DEFAULT_SAMPLE_RATE}Hz, mono)")
            return output_path
        except Exception as e:
            logger.warning(f"Failed to extract audio from video {video_path}: {e}")
            return None
