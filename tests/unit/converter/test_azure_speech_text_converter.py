# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import os
from contextlib import suppress
from threading import Event
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS, drain_tasks_async, wait_for_completion_async

from pyrit.converter import AzureSpeechAudioToTextConverter, ConverterResult


def is_speechsdk_installed():
    try:
        import azure.cognitiveservices.speech  # type: ignore[ty:import-not-found]  # noqa: F401

        return True
    except ModuleNotFoundError:
        return False


@pytest.mark.skipif(not is_speechsdk_installed(), reason="Azure Speech SDK is not installed.")
class TestAzureSpeechAudioToTextConverter:
    @patch(
        "pyrit.common.default_values.get_required_value", side_effect=lambda env_var_name, passed_value: passed_value
    )
    def test_azure_speech_audio_text_converter_initialization(self, mock_get_required_value):
        converter = AzureSpeechAudioToTextConverter(
            azure_speech_region="westus2", azure_speech_key="dummy_key", recognition_language="es-ES"
        )
        assert converter._recognition_language == "es-ES"
        assert converter._azure_speech_region == "westus2"
        assert converter._azure_speech_key == "dummy_key"
        assert converter.done is False

    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    @patch("azure.cognitiveservices.speech.SpeechRecognizer")
    @patch("pyrit.converter.azure_speech_audio_to_text_converter.logger")
    def test_stop_cb(self, mock_logger, MockSpeechRecognizer, mock_get_required_value):  # noqa: N803
        import azure.cognitiveservices.speech as speechsdk  # type: ignore[ty:import-not-found]

        # Create a mock event
        mock_event = MagicMock(spec=speechsdk.SpeechRecognitionCanceledEventArgs)
        mock_event.result.reason = speechsdk.ResultReason.Canceled
        mock_event.result.cancellation_details.reason = speechsdk.CancellationReason.EndOfStream
        mock_event.result.cancellation_details.error_details = "Mock error details"

        MockSpeechRecognizer.return_value = MagicMock()

        mock_logger.return_value = MagicMock()

        # Call the stop_cb function with the mock event
        converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus")
        converter.stop_cb(evt=mock_event, recognizer=MockSpeechRecognizer)

        # Check if the callback function worked as expected
        MockSpeechRecognizer.stop_continuous_recognition_async.assert_called_once()
        mock_logger.info.assert_any_call(f"CLOSING on {mock_event}")
        mock_logger.info.assert_any_call(f"Speech recognition canceled: {speechsdk.CancellationReason.EndOfStream}")
        mock_logger.info.assert_called_with("End of audio stream detected.")

    @patch("pyrit.converter.azure_speech_audio_to_text_converter.logger")
    def test_stop_cb_session_stopped_event_has_no_result(self, mock_logger):
        import azure.cognitiveservices.speech as speechsdk  # type: ignore[ty:import-not-found]

        # session_stopped delivers a SessionEventArgs, which has no `result`; spec keeps the mock
        # from inventing one.
        event = MagicMock(spec=speechsdk.SessionEventArgs)
        recognizer = MagicMock(spec=speechsdk.SpeechRecognizer)
        converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus", azure_speech_key="test_key")

        converter.stop_cb(evt=event, recognizer=recognizer)

        recognizer.stop_continuous_recognition_async.assert_called_once()
        assert converter.done is True
        assert not any("canceled" in str(c.args[0]) for c in mock_logger.info.call_args_list)
        mock_logger.error.assert_not_called()

    @patch("pyrit.converter.azure_speech_audio_to_text_converter.logger")
    def test_stop_cb_canceled_event_logs_error_details(self, mock_logger):
        import azure.cognitiveservices.speech as speechsdk  # type: ignore[ty:import-not-found]

        event = MagicMock(spec=speechsdk.SpeechRecognitionCanceledEventArgs)
        event.result.reason = speechsdk.ResultReason.Canceled
        event.result.cancellation_details.reason = speechsdk.CancellationReason.Error
        event.result.cancellation_details.error_details = "Mock error details"
        recognizer = MagicMock(spec=speechsdk.SpeechRecognizer)
        converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus", azure_speech_key="test_key")

        converter.stop_cb(evt=event, recognizer=recognizer)

        recognizer.stop_continuous_recognition_async.assert_called_once()
        assert converter.done is True
        mock_logger.info.assert_any_call(f"Speech recognition canceled: {speechsdk.CancellationReason.Error}")
        mock_logger.error.assert_called_once_with("Error details: Mock error details")

    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    @patch("azure.cognitiveservices.speech.SpeechRecognizer")
    @patch("pyrit.converter.azure_speech_audio_to_text_converter.logger")
    def test_transcript_cb(self, mock_logger, MockSpeechRecognizer, mock_get_required_value):  # noqa: N803
        import azure.cognitiveservices.speech as speechsdk  # type: ignore[ty:import-not-found]

        # Create a mock event
        mock_event = MagicMock()
        mock_event.result.reason = speechsdk.ResultReason.RecognizedSpeech
        mock_event.result.text = "Mock transcribed text"

        MockSpeechRecognizer.return_value = MagicMock()

        mock_logger.return_value = MagicMock()

        # Call the transcript_cb function with the mock event
        converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus")
        transcript = ["sample", "transcript"]
        converter.transcript_cb(evt=mock_event, transcript=transcript)

        # Check if the callback function logged the recognition
        mock_logger.info.assert_any_call(f"RECOGNIZED: {mock_event.result.text}")
        assert mock_event.result.text in transcript

    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    def test_azure_speech_audio_text_converter_input_supported(self, mock_get_required_value):
        converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus")
        assert converter.input_supported("image_path") is False
        assert converter.input_supported("audio_path") is True

    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    async def test_azure_speech_audio_text_converter_nonexistent_path(self, mock_get_required_value):
        converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus")
        prompt = "nonexistent_path2.wav"
        with pytest.raises(FileNotFoundError):
            assert await converter.convert_async(prompt=prompt, input_type="audio_path")

    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    @patch("os.path.exists", return_value=True)
    async def test_azure_speech_audio_text_converter_non_wav_file(self, mock_path_exists, mock_get_required_value):
        converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus")
        prompt = "dummy_audio.mp3"
        with pytest.raises(ValueError):
            assert await converter.convert_async(prompt=prompt, input_type="audio_path")

    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    def test_init_with_key_uses_key_auth(self, mock_get_required_value):
        converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus", azure_speech_key="test_key")
        assert converter._azure_speech_key == "test_key"
        assert converter._azure_speech_resource_id is None
        assert converter._token_provider is None

    def test_init_keeps_a_region_name_without_surrounding_whitespace(self):
        converter = AzureSpeechAudioToTextConverter(azure_speech_region=" EastUS ", azure_speech_key="test_key")
        assert converter._azure_speech_region == "EastUS"

    @pytest.mark.parametrize("region", ["example.com#", "example.com/x?"])
    def test_init_rejects_a_region_that_is_not_a_region_name(self, region):
        with pytest.raises(ValueError, match="azure_speech_region must be an Azure region name"):
            AzureSpeechAudioToTextConverter(azure_speech_region=region, azure_speech_key="test_key")

    def test_init_rejects_a_region_from_the_environment_that_is_not_a_region_name(self):
        region_variable = AzureSpeechAudioToTextConverter.AZURE_SPEECH_REGION_ENVIRONMENT_VARIABLE
        with patch.dict(os.environ, {region_variable: "example.com#"}):
            with pytest.raises(ValueError, match="azure_speech_region must be an Azure region name"):
                AzureSpeechAudioToTextConverter(azure_speech_key="test_key")

    @patch("pyrit.common.default_values.get_non_required_value", return_value="")
    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    def test_init_with_resource_id_auto_entra(self, mock_required, mock_non_required):
        converter = AzureSpeechAudioToTextConverter(
            azure_speech_region="eastus", azure_speech_resource_id="test_resource_id"
        )
        assert converter._azure_speech_key is None
        assert converter._azure_speech_resource_id == "test_resource_id"
        assert converter._token_provider is None

    @patch("pyrit.common.default_values.get_non_required_value", return_value="")
    @patch.dict("os.environ", {}, clear=True)
    def test_init_with_neither_key_nor_resource_id_raises(self, mock_non_required):
        with pytest.raises(ValueError):
            AzureSpeechAudioToTextConverter(azure_speech_region="eastus")

    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    def test_init_with_callable_key_stores_token_provider(self, mock_get_required_value):
        def my_provider():
            return "my_token"

        converter = AzureSpeechAudioToTextConverter(
            azure_speech_region="eastus",
            azure_speech_key=my_provider,
            azure_speech_resource_id="test_resource_id",
        )
        assert converter._token_provider is my_provider
        assert converter._azure_speech_key is None
        assert converter._azure_speech_resource_id == "test_resource_id"

    @patch("azure.cognitiveservices.speech.SpeechConfig")
    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    async def test_get_speech_config_async_with_sync_token_provider(self, mock_get_required_value, MockSpeechConfig):  # noqa: N803
        from pyrit.auth.azure_auth import get_speech_config_async

        def my_provider():
            return "my_token"

        converter = AzureSpeechAudioToTextConverter(
            azure_speech_region="eastus",
            azure_speech_key=my_provider,
            azure_speech_resource_id="test_resource_id",
        )
        await get_speech_config_async(
            token_provider=converter._token_provider,
            resource_id=converter._azure_speech_resource_id,
            key=converter._azure_speech_key,
            region=converter._azure_speech_region,
        )
        MockSpeechConfig.assert_called_once_with(auth_token="aad#test_resource_id#my_token", region="eastus")

    @patch("azure.cognitiveservices.speech.SpeechConfig")
    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    async def test_get_speech_config_async_with_async_token_provider(self, mock_get_required_value, MockSpeechConfig):  # noqa: N803
        from pyrit.auth.azure_auth import get_speech_config_async

        async def my_async_provider():
            return "my_async_token"

        converter = AzureSpeechAudioToTextConverter(
            azure_speech_region="eastus",
            azure_speech_key=my_async_provider,
            azure_speech_resource_id="test_resource_id",
        )
        await get_speech_config_async(
            token_provider=converter._token_provider,
            resource_id=converter._azure_speech_resource_id,
            key=converter._azure_speech_key,
            region=converter._azure_speech_region,
        )
        MockSpeechConfig.assert_called_once_with(auth_token="aad#test_resource_id#my_async_token", region="eastus")

    @patch("pyrit.common.default_values.get_non_required_value", return_value="")
    @patch.dict("os.environ", {}, clear=True)
    def test_init_with_callable_key_without_resource_id_raises(self, mock_non_required):
        def my_provider():
            return "my_token"

        with pytest.raises(ValueError, match="AZURE_SPEECH_RESOURCE_ID"):
            AzureSpeechAudioToTextConverter(azure_speech_region="eastus", azure_speech_key=my_provider)

    @patch(
        "pyrit.converter.azure_speech_audio_to_text_converter.get_speech_config_async",
        new_callable=AsyncMock,
    )
    @patch(
        "pyrit.converter.azure_speech_audio_to_text_converter.data_serializer_factory",
    )
    @patch(
        "pyrit.common.default_values.get_required_value",
        side_effect=lambda env_var_name, passed_value: passed_value or "dummy_value",
    )
    async def test_convert_async_happy_path(self, mock_required, mock_factory, mock_get_config):
        """Test convert_async exercises the get_speech_config_async + _recognize_audio path."""
        mock_serializer = AsyncMock()
        mock_serializer.read_data_async.return_value = b"fake audio bytes"
        mock_factory.return_value = mock_serializer

        mock_speech_config = MagicMock()
        mock_get_config.return_value = mock_speech_config

        converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus", azure_speech_key="test_key")

        with patch.object(converter, "_recognize_audio", return_value="hello world") as mock_recognize:
            result = await converter.convert_async(prompt="test.wav", input_type="audio_path")

        assert result.output_text == "hello world"
        assert result.output_type == "text"
        mock_get_config.assert_called_once()
        mock_recognize.assert_called_once_with(audio_bytes=b"fake audio bytes", speech_config=mock_speech_config)


def _recognize_with_events(*, texts: list[str], cancellation_reason: str) -> str:
    """Run ``_recognize_audio`` against a fake recognizer that fires the given events."""
    speechsdk = pytest.importorskip("azure.cognitiveservices.speech")

    canceled = MagicMock(spec=speechsdk.SpeechRecognitionCanceledEventArgs)
    canceled.result = MagicMock()
    canceled.result.cancellation_details.reason = getattr(speechsdk.CancellationReason, cancellation_reason)
    canceled.result.cancellation_details.error_details = "Authentication error (401)"

    recognizer = MagicMock(spec=speechsdk.SpeechRecognizer)
    for signal in ("recognized", "recognizing", "session_started", "session_stopped", "canceled"):
        setattr(recognizer, signal, MagicMock())

    def emit_events() -> None:
        for text in texts:
            recognized = MagicMock(spec=speechsdk.SpeechRecognitionEventArgs)
            recognized.result = MagicMock()
            recognized.result.text = text
            for connected in recognizer.recognized.connect.call_args_list:
                connected.args[0](recognized)
        # The SDK logs and drops exceptions raised by callbacks.
        for connected in recognizer.canceled.connect.call_args_list:
            with suppress(Exception):
                connected.args[0](canceled)
        # The SDK ends every canceled recognition with a session_stopped event.
        session_stopped = MagicMock(spec=speechsdk.SessionEventArgs)
        for connected in recognizer.session_stopped.connect.call_args_list:
            with suppress(Exception):
                connected.args[0](session_stopped)

    recognizer.start_continuous_recognition_async.side_effect = emit_events

    converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus", azure_speech_key="test_key")
    with (
        patch.object(speechsdk, "SpeechRecognizer", return_value=recognizer),
        patch.object(speechsdk.audio, "PushAudioInputStream"),
        patch.object(speechsdk.audio, "AudioConfig"),
    ):
        return converter._recognize_audio(audio_bytes=b"audio", speech_config=MagicMock())


@pytest.mark.parametrize("texts", [[], ["partial "]])
def test_recognize_audio_raises_when_canceled_with_error(texts: list[str]) -> None:
    with pytest.raises(RuntimeError, match=r"Authentication error \(401\)"):
        _recognize_with_events(texts=texts, cancellation_reason="Error")


@pytest.mark.parametrize("texts", [[], ["hello ", "world"]])
def test_recognize_audio_returns_transcript_at_end_of_stream(texts: list[str]) -> None:
    assert _recognize_with_events(texts=texts, cancellation_reason="EndOfStream") == "".join(texts)


def test_stop_cb_records_error_before_marking_done() -> None:
    """The error is recorded, and ``done`` is still set, even if logging fails."""
    speechsdk = pytest.importorskip("azure.cognitiveservices.speech")
    converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus", azure_speech_key="test_key")
    event = MagicMock(spec=speechsdk.SpeechRecognitionCanceledEventArgs)
    event.result = MagicMock()
    event.result.cancellation_details.reason = speechsdk.CancellationReason.Error
    event.result.cancellation_details.error_details = "Authentication error (401)"
    done_when_recorded: list[bool] = []

    class Errors(list[str]):
        def append(self, item: str) -> None:
            done_when_recorded.append(converter.done)
            super().append(item)

    errors = Errors()
    with (
        patch(
            "pyrit.converter.azure_speech_audio_to_text_converter.logger.error",
            side_effect=OSError("log handler failed"),
        ),
        pytest.raises(OSError),
    ):
        converter.stop_cb(event, recognizer=MagicMock(), errors=errors)

    assert errors == ["Authentication error (401)"]
    assert done_when_recorded == [False]
    assert converter.done is True


async def test_convert_async_concurrent_recognitions_complete_independently() -> None:
    speechsdk = pytest.importorskip("azure.cognitiveservices.speech")
    first_closed, second_closed, release_first = Event(), Event(), Event()
    recognizers = [MagicMock(spec=speechsdk.SpeechRecognizer) for _ in range(2)]
    for recognizer in recognizers:
        for signal in ("recognized", "recognizing", "session_started", "session_stopped", "canceled"):
            setattr(recognizer, signal, MagicMock())
    streams = [MagicMock(spec=speechsdk.audio.PushAudioInputStream) for _ in range(2)]

    def close_first_stream() -> None:
        first_closed.set()
        if not release_first.wait(TEST_WATCHDOG_SECONDS):
            raise TimeoutError("The first audio stream was not released")

    streams[0].close.side_effect = close_first_stream
    streams[1].close.side_effect = second_closed.set
    stopped = MagicMock(spec=speechsdk.SessionEventArgs)
    canceled = MagicMock(spec=speechsdk.SpeechRecognitionCanceledEventArgs)
    canceled.result = MagicMock()
    canceled.result.cancellation_details.reason = speechsdk.CancellationReason.Error
    canceled.result.cancellation_details.error_details = "Second recognition failed"
    recognized = MagicMock(spec=speechsdk.SpeechRecognitionEventArgs)
    recognized.result = MagicMock()
    recognized.result.text = "first transcript"
    serializer = AsyncMock()
    serializer.read_data_async.return_value = b"audio"
    converter = AzureSpeechAudioToTextConverter(azure_speech_region="eastus", azure_speech_key="test_key")
    tasks: list[asyncio.Task[ConverterResult]] = []

    def emit(*, recognizer: MagicMock, signal: str, event: object) -> None:
        for connected in getattr(recognizer, signal).connect.call_args_list:
            connected.args[0](event)

    with (
        patch.object(speechsdk, "SpeechRecognizer", side_effect=recognizers),
        patch.object(speechsdk.audio, "PushAudioInputStream", side_effect=streams),
        patch.object(speechsdk.audio, "AudioConfig"),
        patch(
            "pyrit.converter.azure_speech_audio_to_text_converter.data_serializer_factory",
            return_value=serializer,
        ),
        patch(
            "pyrit.converter.azure_speech_audio_to_text_converter.get_speech_config_async",
            new_callable=AsyncMock,
        ),
    ):
        try:
            tasks.append(asyncio.create_task(converter.convert_async(prompt="first.wav")))
            assert await asyncio.to_thread(first_closed.wait, TEST_WATCHDOG_SECONDS)
            emit(recognizer=recognizers[0], signal="recognized", event=recognized)
            emit(recognizer=recognizers[0], signal="session_stopped", event=stopped)
            tasks.append(asyncio.create_task(converter.convert_async(prompt="second.wav")))
            assert await asyncio.to_thread(second_closed.wait, TEST_WATCHDOG_SECONDS)

            release_first.set()
            result = await wait_for_completion_async(future=tasks[0])
            assert result.output_text == "first transcript"
            assert result.output_type == "text"

            emit(recognizer=recognizers[1], signal="canceled", event=canceled)
            with pytest.raises(RuntimeError, match="Second recognition failed"):
                await wait_for_completion_async(future=tasks[1])
        finally:
            release_first.set()
            emit(recognizer=recognizers[0], signal="session_stopped", event=stopped)
            emit(recognizer=recognizers[1], signal="canceled", event=canceled)
            await drain_tasks_async(*tasks)


def test_recognize_audio_propagates_terminal_callback_failure() -> None:
    with (
        patch.object(AzureSpeechAudioToTextConverter, "stop_cb", side_effect=OSError("SDK stop failed")),
        pytest.raises(OSError, match="SDK stop failed"),
    ):
        _recognize_with_events(texts=["partial"], cancellation_reason="EndOfStream")
