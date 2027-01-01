# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
import math
from typing import Any, Literal

from pyrit.common import apply_defaults, forward_init_parameters, print_deprecation_message
from pyrit.exceptions import (
    pyrit_target_retry,
)
from pyrit.memory import data_serializer_factory
from pyrit.models import ComponentIdentifier, Message, construct_response_from_request
from pyrit.prompt_target.common.target_capabilities import TargetCapabilities
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.utils import limit_requests_per_minute
from pyrit.prompt_target.openai.openai_target import OpenAITarget

logger = logging.getLogger(__name__)

TTSModel = Literal["tts-1", "tts-1-hd"]
TTSVoice = Literal["alloy", "echo", "fable", "onyx", "nova", "shimmer"]
TTSResponseFormat = Literal["flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "wav", "webm"]

# Range documented for the OpenAI speech API.
_MIN_SPEED = 0.25
_MAX_SPEED = 4.0


class OpenAITTSTarget(OpenAITarget):
    """
    A deprecated prompt target for OpenAI Text-to-Speech (TTS) endpoints.

    Deprecated in 1.3.0 and removed in 1.5.0 because provider TTS models are being retired.
    Use AzureSpeechTextToAudioConverter for text-to-audio conversion. RealtimeTarget is
    for conversational audio, not a drop-in replacement that speaks the supplied text verbatim.
    """

    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            output_modalities=frozenset({frozenset(["audio_path"])}),
        )
    )

    @apply_defaults
    @forward_init_parameters
    def __init__(
        self,
        *,
        voice: TTSVoice = "alloy",
        response_format: TTSResponseFormat = "mp3",
        language: str = "en",
        speed: float | None = None,
        custom_configuration: TargetConfiguration | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the TTS target with specified parameters.

        Args:
            model_name (str, Optional): The name of the model (or deployment name in Azure).
                If no value is provided, the OPENAI_TTS_MODEL environment variable will be used.
            endpoint (str, Optional): The target URL for the OpenAI service.
            api_key (str | Callable[[], str], Optional): The API key for accessing the OpenAI service,
                or a callable that returns an access token. For Azure endpoints with Entra authentication,
                pass a token provider from pyrit.auth (e.g., get_azure_openai_auth(endpoint)).
                Defaults to the `OPENAI_TTS_KEY` environment variable.
            headers (str, Optional): Headers of the endpoint (JSON).
            max_requests_per_minute (int, Optional): Number of requests the target can handle per
                minute before hitting a rate limit. The number of requests sent to the target
                will be capped at the value provided.
            voice (str, Optional): The voice to use for TTS. Defaults to "alloy".
            response_format (str, Optional): The format of the audio response. Defaults to "mp3".
            language (str): The language for TTS. Defaults to "en".
            speed (float, Optional): The speed of the TTS. Select a value from 0.25 to 4.0. 1.0 is normal.
            custom_configuration (TargetConfiguration, Optional): Override the default configuration for
                this target instance. Defaults to None.
            **kwargs: Additional keyword arguments passed to the parent OpenAITarget class.
            httpx_client_kwargs (dict, Optional): Additional ``AsyncOpenAI`` constructor options.
                For example, ``{"timeout": 180}`` sets a three-minute timeout. Custom ``http_client``
                instances use HTTPX on SDK 2, or HTTPX2 / legacy HTTPX on SDK 3.

        Raises:
            ValueError: If ``speed`` is given and is not a finite number from 0.25 to 4.0.
        """
        if speed is not None and (
            not isinstance(speed, (int, float))
            or isinstance(speed, bool)
            or not _MIN_SPEED <= speed <= _MAX_SPEED
            or not math.isfinite(speed)
        ):
            raise ValueError(f"speed must be a finite number from {_MIN_SPEED} to {_MAX_SPEED}, got {speed!r}")

        super().__init__(custom_configuration=custom_configuration, **kwargs)

        print_deprecation_message(
            old_item=OpenAITTSTarget,
            new_item="pyrit.converter.AzureSpeechTextToAudioConverter",
            removed_in="1.5.0",
        )

        self._voice = voice
        self._response_format = response_format
        self._language = language
        self._speed = speed

    def _set_openai_env_configuration_vars(self) -> None:
        self.model_name_environment_variable = "OPENAI_TTS_MODEL"
        self.endpoint_environment_variable = "OPENAI_TTS_ENDPOINT"
        self.api_key_environment_variable = "OPENAI_TTS_KEY"
        self.auth_mode_environment_variable = "OPENAI_TTS_AUTH_MODE"

    def _get_target_api_paths(self) -> list[str]:
        """Return API paths that should not be in the URL."""
        return ["/audio/speech", "/v1/audio/speech"]

    def _get_provider_examples(self) -> dict[str, str]:
        """Return provider-specific example URLs."""
        return {
            ".openai.azure.com": "https://{resource}.openai.azure.com/openai/v1",
            "api.openai.com": "https://api.openai.com/v1",
        }

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier with TTS-specific parameters.

        Returns:
            ComponentIdentifier: The identifier for this target instance.
        """
        return self._create_identifier(
            params={
                "voice": self._voice,
                "response_format": self._response_format,
                "language": self._language,
                "speed": self._speed,
            },
        )

    @pyrit_target_retry
    @limit_requests_per_minute
    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        """
        Asynchronously send a message to the OpenAI TTS target.

        Args:
            normalized_conversation (list[Message]): The full conversation
                (history + current message) after running the normalization
                pipeline. The current message is the last element.

        Returns:
            list[Message]: A list containing the audio response from the prompt target.
        """
        message = normalized_conversation[-1]
        message_piece = message.message_pieces[0]

        logger.info(f"Sending the following prompt to the prompt target: {message_piece.converted_value}")

        # Construct request parameters for SDK
        body_parameters: dict[str, object] = {
            "model": self._model_name,
            "input": message_piece.converted_value,
            "voice": self._voice,
            "response_format": self._response_format,
        }

        # Leave unset optional parameters out: the SDK sends an explicit None as JSON null,
        # which some models (e.g. gpt-4o-mini-tts) reject.
        optional_parameters: dict[str, Any] = {}
        if self._speed is not None:
            optional_parameters["speed"] = self._speed

        # Use unified error handler for consistent error handling
        response = await self._handle_openai_request_async(
            api_call=lambda: self._client.audio.speech.create(
                model=str(body_parameters["model"]),
                voice=str(body_parameters["voice"]),
                input=str(body_parameters["input"]),
                response_format=body_parameters.get("response_format"),  # type: ignore[ty:invalid-argument-type]
                **optional_parameters,
            ),
            request=message,
        )
        return [response]

    async def _construct_message_from_response_async(self, response: Any, request: Any) -> Message:
        """
        Construct a Message from a TTS audio response.

        Args:
            response: The audio response from OpenAI SDK.
            request: The original request MessagePiece.

        Returns:
            Message: Constructed message with audio file path.
        """
        audio_bytes = response.content

        logger.info("Received valid response from the prompt target")

        audio_response = data_serializer_factory(
            category="prompt-memory-entries", data_type="audio_path", extension=self._response_format
        )

        await audio_response.save_data_async(data=audio_bytes)

        return construct_response_from_request(
            request=request, response_text_pieces=[str(audio_response.value)], response_type="audio_path"
        )
