# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
from collections.abc import Awaitable, Callable
from threading import Event
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import azure.cognitiveservices.speech as speechsdk

from pyrit.auth.azure_auth import get_speech_config_async, validate_speech_region_shape
from pyrit.common import default_values
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.memory import data_serializer_factory
from pyrit.models import ComponentIdentifier, PromptDataType

logger = logging.getLogger(__name__)


class AzureSpeechAudioToTextConverter(Converter):
    """
    Transcribes a .wav audio file into text using Azure AI Speech service.

    Authentication is auto-detected from the provided credentials, in priority order:

    1. If ``azure_speech_key`` is a **callable** token provider, it takes highest priority — it is
       resolved at conversion time and used with Entra ID auth (``azure_speech_resource_id`` required).
    2. If ``azure_speech_key`` is a **string** (or the ``AZURE_SPEECH_KEY`` env var is set), API key auth is used.
    3. If **neither** is provided, Entra ID auth is used automatically via ``DefaultAzureCredential``
       and ``azure_speech_resource_id`` must be set.

    https://learn.microsoft.com/en-us/azure/ai-services/speech-service/speech-to-text
    """

    SUPPORTED_INPUT_TYPES = ("audio_path",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    #: The name of the Azure region.
    AZURE_SPEECH_REGION_ENVIRONMENT_VARIABLE: str = "AZURE_SPEECH_REGION"
    #: The API key for accessing the service.
    AZURE_SPEECH_KEY_ENVIRONMENT_VARIABLE: str = "AZURE_SPEECH_KEY"
    #: The resource ID for accessing the service when using Entra ID auth.
    AZURE_SPEECH_RESOURCE_ID_ENVIRONMENT_VARIABLE: str = "AZURE_SPEECH_RESOURCE_ID"

    COPY_LOCKED_PARAMETER_NAMES: ClassVar[frozenset[str]] = frozenset(
        {"azure_speech_region", "azure_speech_key", "azure_speech_resource_id"}
    )

    def __init__(
        self,
        *,
        azure_speech_region: str | None = None,
        azure_speech_key: str | Callable[[], str | Awaitable[str]] | None = None,
        azure_speech_resource_id: str | None = None,
        recognition_language: str = "en-US",
    ) -> None:
        """
        Initialize the converter with Azure Speech service credentials and recognition language.

        Args:
            azure_speech_region (str, Optional): The name of the Azure region.
            azure_speech_key (str | Callable[[], str | Awaitable[str]], Optional): The API key for accessing
                the service, or a sync/async callable that returns a token string.
                If a string key is provided (or the ``AZURE_SPEECH_KEY`` env var is set), key auth is used.
                If a callable token provider is provided, it is resolved at conversion time and used with
                Entra ID auth (``azure_speech_resource_id`` must also be set).
                If omitted, Entra ID auth via ``DefaultAzureCredential`` is used automatically.
            azure_speech_resource_id (str, Optional): The resource ID for accessing the service when using
                Entra ID auth. Required when using a callable token provider or when no API key is available.
            recognition_language (str): Recognition voice language. Defaults to "en-US".
                For more on supported languages, see the following link:
                https://learn.microsoft.com/en-us/azure/ai-services/speech-service/language-support

        Raises:
            ValueError: If the required environment variables or parameters are not set, or the region isn't
                an Azure region name.
        """
        self._azure_speech_region: str = validate_speech_region_shape(
            default_values.get_required_value(
                env_var_name=self.AZURE_SPEECH_REGION_ENVIRONMENT_VARIABLE,
                passed_value=azure_speech_region,
            )
        )

        self._token_provider: Callable[[], str | Awaitable[str]] | None = None
        self._azure_speech_key: str | None = None
        self._azure_speech_resource_id: str | None = None

        if azure_speech_key is not None and callable(azure_speech_key):
            self._token_provider = azure_speech_key  # type: ignore[ty:invalid-assignment]
            self._azure_speech_resource_id = default_values.get_required_value(
                env_var_name=self.AZURE_SPEECH_RESOURCE_ID_ENVIRONMENT_VARIABLE,
                passed_value=azure_speech_resource_id,
            )
        else:
            key_value = default_values.get_non_required_value(
                env_var_name=self.AZURE_SPEECH_KEY_ENVIRONMENT_VARIABLE,
                passed_value=azure_speech_key,
            )
            if key_value:
                self._azure_speech_key = key_value
            else:
                logger.info(
                    "No azure_speech_key provided. "
                    "Entra ID authentication will be attempted via DefaultAzureCredential."
                )
                self._azure_speech_resource_id = default_values.get_required_value(
                    env_var_name=self.AZURE_SPEECH_RESOURCE_ID_ENVIRONMENT_VARIABLE,
                    passed_value=azure_speech_resource_id,
                )

        self._recognition_language = recognition_language
        # Create a flag to indicate when recognition is finished
        self.done = False

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build identifier with speech recognition parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(
            params={
                "recognition_language": self._recognition_language,
            }
        )

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "audio_path") -> ConverterResult:
        """
        Convert the given audio file into its text representation.

        Args:
            prompt (str): File path to the audio file to be transcribed.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing the transcribed text.

        Raises:
            ValueError: If the input type is not supported or if the provided file is not a .wav file.
            RuntimeError: If speech recognition is canceled because of an error.
        """
        if not self.input_supported(input_type):
            raise ValueError("Input type not supported")

        if not prompt.endswith(".wav"):
            raise ValueError("Please provide a .wav audio file. Compressed formats are not currently supported.")

        audio_serializer = data_serializer_factory(
            category="prompt-memory-entries", data_type="audio_path", value=prompt
        )
        audio_bytes = await audio_serializer.read_data_async()

        try:
            speech_config = await get_speech_config_async(
                token_provider=self._token_provider,
                resource_id=self._azure_speech_resource_id,
                key=self._azure_speech_key,
                region=self._azure_speech_region,
            )
            transcript = await asyncio.to_thread(
                self._recognize_audio, audio_bytes=audio_bytes, speech_config=speech_config
            )
        except Exception as e:
            logger.error("Failed to convert audio file to text: %s", str(e))
            raise
        return ConverterResult(output_text=transcript, output_type="text")

    def _recognize_audio(self, *, audio_bytes: bytes, speech_config: "speechsdk.SpeechConfig") -> str:
        """
        Recognize audio from bytes using the given speech config.

        Args:
            audio_bytes (bytes): Audio bytes input.
            speech_config (speechsdk.SpeechConfig): Pre-built speech configuration.

        Returns:
            str: Transcribed text.

        Raises:
            ModuleNotFoundError: If the azure.cognitiveservices.speech module is not installed.
            RuntimeError: If speech recognition is canceled because of an error.
        """
        try:
            import azure.cognitiveservices.speech as speechsdk
        except ModuleNotFoundError as e:
            logger.error(
                "Could not import azure.cognitiveservices.speech. "
                "You may need to install it via 'pip install pyrit[speech]'"
            )
            raise e

        speech_config.speech_recognition_language = self._recognition_language

        push_stream = speechsdk.audio.PushAudioInputStream()
        audio_config = speechsdk.audio.AudioConfig(stream=push_stream)

        speech_recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_config)
        transcribed_text: list[str] = []
        errors: list[str] = []
        callback_errors: list[Exception] = []
        finished = Event()
        self.done = False

        def stop_recognition(evt: Any) -> None:
            try:
                self.stop_cb(evt, recognizer=speech_recognizer, errors=errors)
            except Exception as error:
                callback_errors.append(error)
            finally:
                finished.set()

        speech_recognizer.recognized.connect(lambda evt: self.transcript_cb(evt, transcript=transcribed_text))
        speech_recognizer.recognizing.connect(lambda evt: logger.info(f"RECOGNIZING: {evt}"))
        speech_recognizer.recognized.connect(lambda evt: logger.info(f"RECOGNIZED: {evt}"))
        speech_recognizer.session_started.connect(lambda evt: logger.info(f"SESSION STARTED: {evt}"))
        speech_recognizer.session_stopped.connect(lambda evt: logger.info(f"SESSION STOPPED: {evt}"))
        speech_recognizer.canceled.connect(stop_recognition)
        speech_recognizer.session_stopped.connect(stop_recognition)

        speech_recognizer.start_continuous_recognition_async()

        push_stream.write(audio_bytes)
        push_stream.close()

        finished.wait()

        if errors:
            raise RuntimeError(f"Speech recognition canceled with an error. Error details: {errors[0]}")
        if callback_errors:
            raise callback_errors[0]

        return "".join(transcribed_text)

    def transcript_cb(self, evt: Any, transcript: list[str]) -> None:
        """
        Append transcribed text upon receiving a "recognized" event.

        Args:
            evt (speechsdk.SpeechRecognitionEventArgs): Event.
            transcript (list): List to store transcribed text.
        """
        logger.info(f"RECOGNIZED: {evt.result.text}")
        transcript.append(evt.result.text)

    def stop_cb(self, evt: Any, recognizer: Any, *, errors: list[str] | None = None) -> None:
        """
        Stop continuous recognition upon receiving an event 'evt'.

        Connected to both ``canceled`` and ``session_stopped``: only a cancellation event carries a
        ``result`` with cancellation details, a session event (``SessionEventArgs``) has none.

        Args:
            evt (speechsdk.SessionEventArgs): Event, a ``SpeechRecognitionCanceledEventArgs`` on cancellation.
            recognizer (speechsdk.SpeechRecognizer): Speech recognizer object.
            errors (list[str] | None): Collects the error details of a cancellation caused by an error.

        Raises:
            ModuleNotFoundError: If the azure.cognitiveservices.speech module is not installed.
        """
        try:
            # Runtime import; the TYPE_CHECKING binding at module top is for type annotations only.
            import azure.cognitiveservices.speech as speechsdk
        except ModuleNotFoundError as e:
            logger.error(
                "Could not import azure.cognitiveservices.speech. "
                "You may need to install it via 'pip install pyrit[speech]'"
            )
            raise e

        logger.info(f"CLOSING on {evt}")
        try:
            if isinstance(evt, speechsdk.SpeechRecognitionCanceledEventArgs):
                cancellation_details = evt.result.cancellation_details
                logger.info(f"Speech recognition canceled: {cancellation_details.reason}")
                if cancellation_details.reason == speechsdk.CancellationReason.Error:
                    if errors is not None:
                        errors.append(cancellation_details.error_details)
                    logger.error(f"Error details: {cancellation_details.error_details}")
                elif cancellation_details.reason == speechsdk.CancellationReason.EndOfStream:
                    logger.info("End of audio stream detected.")
        finally:
            try:
                recognizer.stop_continuous_recognition_async()
            finally:
                self.done = True
