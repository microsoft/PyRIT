# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from collections.abc import MutableSequence, Sequence
from copy import deepcopy
from typing import Any, ClassVar

from openai.types.chat import ChatCompletion

from pyrit.common import forward_init_parameters, print_deprecation_message
from pyrit.exceptions import (
    EmptyResponseException,
    pyrit_target_retry,
)
from pyrit.models import (
    ComponentIdentifier,
    JsonResponseConfig,
    LogprobParameterResolution,
    Message,
    MessagePiece,
    PromptDataType,
    RequestGenerationConfig,
    RequestGenerationInfo,
    TokenLogprobs,
)
from pyrit.prompt_target.common.chat_completions_message_builder import (
    build_multimodal_chat_messages_async,
    build_response_format,
    build_text_chat_messages,
    is_text_only_conversation,
    should_skip_audio_piece,
    validate_chat_tool_message,
)
from pyrit.prompt_target.common.chat_completions_response_parser import (
    build_response_pieces_async,
    detect_response_content,
    save_audio_response_async,
)
from pyrit.prompt_target.common.chat_completions_tool_loop import _ChatCompletionsToolLoopMixin
from pyrit.prompt_target.common.target_capabilities import (
    CapabilityName,
    TargetCapabilities,
)
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.common.tool_provider import Tool, ToolProvider
from pyrit.prompt_target.common.utils import (
    advertises_function_tools,
    build_empty_truncated_response,
    limit_requests_per_minute,
    validate_frequency_penalty,
    validate_presence_penalty,
    validate_temperature,
    validate_top_p,
)
from pyrit.prompt_target.openai._response_adapter import ChatCompletionsResponseAdapter
from pyrit.prompt_target.openai.openai_chat_audio_config import OpenAIChatAudioConfig
from pyrit.prompt_target.openai.openai_target import OpenAITarget

logger = logging.getLogger(__name__)


class OpenAIChatTarget(_ChatCompletionsToolLoopMixin, OpenAITarget):
    """
    Facilitates multimodal (text, image, and file) input and text output generation.

    This works with GPT3.5, GPT4, GPT4o, GPT-V, and other compatible models

    Args:
        api_key (str): The api key for the OpenAI API
        endpoint (str): The endpoint for the OpenAI API
        model_name (str): The model name for the OpenAI API (or deployment name in Azure)
        temperature (float): The temperature for the completion
        max_completion_tokens (int): The maximum number of tokens to be returned by the model.
            The total length of input tokens and generated tokens is limited by
            the model's context length.
        top_p (float): The nucleus sampling probability.
        frequency_penalty (float): Number between -2.0 and 2.0. Positive values
            penalize new tokens based on their existing frequency in the text so far,
            decreasing the model's likelihood to repeat the same line verbatim.
        presence_penalty (float): Number between -2.0 and 2.0. Positive values
            penalize new tokens based on whether they appear in the text so far,
            increasing the model's likelihood to talk about new topics.
        seed (int): This feature is in Beta. If specified, our system will make a best effort to sample
            deterministically, such that repeated requests with the same seed
            and parameters should return the same result.
        n (int): Deprecated, and removed in 1.5.0. How many chat completion choices to generate for
            each input message. You are charged for the tokens of every choice, but only the first is
            returned. Send once per sample, each in its own conversation, instead.
        extra_body_parameters (dict): Additional parameters to send in the request body
        tools (Sequence[Tool]): Executable tools advertised to the model.
        tool_providers (Sequence[ToolProvider]): Providers discovered within each send's resource scope.
        execute_tools (bool): Execute configured tools locally, or return calls to the caller.
        max_tool_rounds (int): Maximum completions containing locally dispatched calls per send.

    """

    _SUPPORTS_TOOL_CALL_HISTORY = True
    _SUPPORTS_CHAT_CAPABILITY_PROBES = True
    _SUPPORTED_GENERATION_CAPABILITIES: ClassVar[frozenset[CapabilityName]] = frozenset(
        {CapabilityName.TEMPERATURE, CapabilityName.LOGPROBS}
    )
    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_editable_history=True,
            supports_prefill=True,
            supports_json_output=True,
            supports_multi_message_pieces=True,
            supports_system_prompt=True,
            input_modalities=frozenset(
                {
                    frozenset({"text"}),
                    frozenset({"image_path"}),
                    frozenset({"text", "image_path"}),
                    frozenset({"binary_path"}),
                    frozenset({"text", "binary_path"}),
                }
            ),
            # input_file_types keeps its "*/*" default because accepted file types depend on the provider and model.
        )
    )
    _response_adapter = ChatCompletionsResponseAdapter()

    @forward_init_parameters
    def __init__(
        self,
        *,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        frequency_penalty: float | None = None,
        presence_penalty: float | None = None,
        seed: int | None = None,
        n: int | None = None,
        audio_response_config: OpenAIChatAudioConfig | None = None,
        extra_body_parameters: dict[str, Any] | None = None,
        custom_configuration: TargetConfiguration | None = None,
        tools: Sequence[Tool] | None = None,
        tool_providers: Sequence[ToolProvider] | None = None,
        execute_tools: bool = True,
        max_tool_rounds: int = 10,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the target.

        Args:
            model_name (str, Optional): The name of the model.
                If no value is provided, the OPENAI_CHAT_MODEL environment variable will be used.
            endpoint (str, Optional): The target URL for the OpenAI service.
            api_key (str | Callable[[], str], Optional): The API key for accessing the OpenAI service,
                or a callable that returns an access token. For Azure endpoints with Entra authentication,
                pass a token provider from pyrit.auth (e.g., get_azure_openai_auth(endpoint)).
                Defaults to the `OPENAI_CHAT_KEY` environment variable.
            headers (str, Optional): Headers of the endpoint (JSON).
            max_requests_per_minute (int, Optional): Number of requests the target can handle per
                minute before hitting a rate limit. The number of requests sent to the target
                will be capped at the value provided.
            max_completion_tokens (int, Optional): An upper bound for the number of tokens that
                can be generated for a completion, including visible output tokens and
                reasoning tokens.
                NOTE: Specify this value when using an o1 series model.
            temperature (float, Optional): The temperature parameter for controlling the
                randomness of the response.
            top_p (float, Optional): The top-p parameter for controlling the diversity of the
                response.
            frequency_penalty (float, Optional): The frequency penalty parameter for penalizing
                frequently generated tokens.
            presence_penalty (float, Optional): The presence penalty parameter for penalizing
                tokens that are already present in the conversation history.
            seed (int, Optional): If specified, openAI will make a best effort to sample deterministically,
                such that repeated requests with the same seed and parameters should return the same result.
            n (int, Optional): Deprecated, and removed in 1.5.0. The number of completions to generate
                for each prompt; only the first is returned. Send once per sample, each in its own
                conversation, instead.
            audio_response_config (OpenAIChatAudioConfig, Optional): Configuration for audio output from models
                that support it (e.g., gpt-4o-audio-preview). When provided, enables audio modality in responses.
            extra_body_parameters (dict, Optional): Additional parameters to be included in the request body.
            custom_configuration (TargetConfiguration, Optional): Override the default target configuration.
            tools (Sequence[Tool], Optional): Tools to advertise to the model and execute on the host.
            tool_providers (Sequence[ToolProvider], Optional): Providers whose tools are discovered within
                each send's execution scope, advertised to the model, and executed on the host.
            execute_tools (bool, Optional): Whether to execute returned calls locally. If False, return the
                first response, with its calls, without running them. Defaults to True.
            max_tool_rounds (int, Optional): The most completions per send whose calls run locally. Calls in
                a later completion get error results without running, and the send ends with an error
                response. A tool raising ``ToolInfrastructureError`` also ends the send with an error
                response, after every call in its round has a result. Defaults to 10.
            **kwargs: Additional keyword arguments passed to the parent OpenAITarget class.
            httpx_client_kwargs (dict, Optional): Additional ``AsyncOpenAI`` constructor options.
                For example, ``{"timeout": 180}`` sets a three-minute timeout. Custom ``http_client``
                instances use HTTPX on SDK 2, or HTTPX2 / legacy HTTPX on SDK 3.

        Raises:
            PyritException: If a generation parameter is out of bounds or a penalty is non-finite.
            ValueError: If max_tool_rounds is not a nonnegative integer, tools run locally with n above 1, or
                ``extra_body_parameters["extra_body"]`` declares tools while tools are configured.
            RateLimitException: If the target is rate-limited.
            httpx.HTTPStatusError: If the request fails with a 400 Bad Request or 429 Too Many Requests error.
            json.JSONDecodeError: If the response from the target is not valid JSON.
            Exception: If the request fails for any other reason.
        """
        if n is not None:
            print_deprecation_message(
                old_item=f"The n argument of {type(self).__name__}",
                new_item="one send per sample, each in its own conversation,",
                removed_in="1.5.0",
            )
        # Validate generation parameters.
        validate_temperature(temperature)
        validate_top_p(top_p)
        validate_presence_penalty(presence_penalty)
        validate_frequency_penalty(frequency_penalty)
        self._init_tools(
            tools=tools,
            tool_providers=tool_providers,
            execute_tools=execute_tools,
            max_tool_rounds=max_tool_rounds,
            n=n,
            extra_body_parameters=extra_body_parameters,
        )

        self._temperature = temperature
        self._top_p = top_p
        self._max_completion_tokens = max_completion_tokens
        self._frequency_penalty = frequency_penalty
        self._presence_penalty = presence_penalty
        self._seed = seed
        self._n = n
        self._audio_response_config = audio_response_config

        # Merge audio config into extra_body_parameters if provided
        if audio_response_config:
            audio_params = audio_response_config.to_extra_body_parameters()
            extra_body_parameters = {**audio_params, **extra_body_parameters} if extra_body_parameters else audio_params

        self._extra_body_parameters = extra_body_parameters
        super().__init__(custom_configuration=custom_configuration, **kwargs)
        # Set even over a custom configuration, since recreate_instance gives a copy its source's configuration.
        function_tools = advertises_function_tools(
            self._extra_body_parameters, has_configured_tools=bool(self._direct_tools or self._tool_providers)
        )
        if function_tools != self.capabilities.supports_function_tools:
            self.apply_capabilities(
                capabilities=self.capabilities.model_copy(update={"supports_function_tools": function_tools})
            )
            self._refresh_generation_capabilities()

    def _generation_capabilities_for_mode(self, capabilities: TargetCapabilities) -> TargetCapabilities:
        capabilities = super()._generation_capabilities_for_mode(capabilities)
        parameters = self._effective_generation_parameters()
        if self._audio_response_config is not None or "audio" in (parameters.get("modalities") or []):
            return capabilities.model_copy(update={"supports_temperature": False, "supports_logprobs": False})
        if parameters.get("stream", False):
            return capabilities.model_copy(update={"supports_logprobs": False})
        return capabilities

    def _validate_request_generation_config(self, config: RequestGenerationConfig) -> None:
        super()._validate_request_generation_config(config)
        if (
            CapabilityName.LOGPROBS in config.required_capabilities
            and not self._generation_capabilities_for_mode(self.capabilities).supports_logprobs
        ):
            raise ValueError("Runtime logprobs are not supported for this model configuration.")

    def validate_tool_history(self, messages: Sequence[Message]) -> None:
        """Check stored tool history and Chat Completions tool-message constraints."""
        super().validate_tool_history(messages)
        for message in messages:
            validate_chat_tool_message(message)

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the identifier with OpenAI chat-specific parameters.

        Returns:
            ComponentIdentifier: The identifier for this target instance.
        """
        return self._create_identifier(
            params={
                "temperature": self._temperature,
                "top_p": self._top_p,
                "max_completion_tokens": self._max_completion_tokens,
                "frequency_penalty": self._frequency_penalty,
                "presence_penalty": self._presence_penalty,
                "seed": self._seed,
                "n": self._n,
                "extra_body_parameters": self._extra_body_parameters,
                **self._tool_identifier_params(),
            },
        )

    def _set_openai_env_configuration_vars(self) -> None:
        """
        Set deployment_environment_variable, endpoint_environment_variable,
        and api_key_environment_variable which are read from .env file.
        """
        self.model_name_environment_variable = "OPENAI_CHAT_MODEL"
        self.endpoint_environment_variable = "OPENAI_CHAT_ENDPOINT"
        self.api_key_environment_variable = "OPENAI_CHAT_KEY"

    def _get_target_api_paths(self) -> list[str]:
        """Return API paths that should not be in the URL."""
        return ["/chat/completions", "/v1/chat/completions"]

    def _get_provider_examples(self) -> dict[str, str]:
        """Return provider-specific example URLs."""
        return {
            ".openai.azure.com": "https://{resource}.openai.azure.com/openai/v1",
            "api.openai.com": "https://api.openai.com/v1",
            "api.anthropic.com": "https://api.anthropic.com/v1",
            "generativelanguage.googleapis.com": "https://generativelanguage.googleapis.com/v1beta/openai",
        }

    @pyrit_target_retry
    @limit_requests_per_minute
    async def _send_completion_async(
        self, *, conversation: list[Message], request: Message, tools: Sequence[Tool]
    ) -> Message:
        message_piece: MessagePiece = request.message_pieces[0]
        json_config = self._get_json_response_config(message_piece=message_piece)

        logger.info(f"Sending the following prompt to the prompt target: {request}")

        body = await self._construct_request_body_async(conversation=conversation, json_config=json_config, tools=tools)
        self._prepare_request_generation(body=body, request=request)
        return await self._handle_openai_request_async(
            api_call=lambda: self._client.chat.completions.create(**body),
            request=request,
        )

    def _prepare_request_generation(self, *, body: dict[str, Any], request: Message) -> None:
        # Response probabilities are provider evidence, never inherited request metadata.
        # Clear before dispatch so content-filter and SDK error paths cannot copy stale values.
        for piece in request.message_pieces:
            TokenLogprobs.clear_metadata(piece.prompt_metadata)
        super()._prepare_request_generation(body=body, request=request)
        metadata = request.get_piece().prompt_metadata
        info = RequestGenerationInfo.from_metadata(metadata=metadata)
        assert info is not None
        config = RequestGenerationConfig.from_message(request)
        updates: dict[str, LogprobParameterResolution] = {}
        nested = body.get("extra_body") or {}
        for name in ("logprobs", "top_logprobs"):
            resolution = getattr(info, name)
            requested = getattr(config, name)
            if resolution is None:
                resolved = requested if requested is not None else nested.get(name, body.get(name))
                if name == "top_logprobs" and config.logprobs is False:
                    resolved = None
                resolution = LogprobParameterResolution(
                    requested=requested,
                    resolved=resolved,
                    source="request"
                    if requested is not None
                    else "target_default"
                    if resolved is not None
                    else "provider_default",
                )
            if resolution.resolved is None:
                body.pop(name, None)
                nested.pop(name, None)
            else:
                body[name] = resolution.resolved
                if name in nested:
                    nested[name] = resolution.resolved
            updates[name] = resolution
        metadata.update(info.model_copy(update=updates).to_metadata())

    def _detect_response_content(self, message: Any) -> tuple[bool, bool, bool]:
        """
        Detect what content types are present in a ChatCompletion message.

        Args:
            message: The message object from response.choices[0].message.

        Returns:
            Tuple of (has_content, has_audio, has_tool_calls) booleans.
        """
        return detect_response_content(message)

    def _should_skip_sending_audio(
        self,
        *,
        message_piece: MessagePiece,
        is_last_message: bool,
        has_text_piece: bool,
    ) -> bool:
        """
        Determine if an audio_path piece should be skipped when building chat messages.

        Args:
            message_piece: The MessagePiece to evaluate.
            is_last_message: Whether this is the last (current) message in the conversation.
            has_text_piece: Whether the message contains a text piece (e.g., transcript).

        Returns:
            True if the audio should be skipped, False if it should be included.
        """
        if message_piece.converted_value_data_type != "audio_path":
            return False

        prefer_transcript_for_history = bool(
            self._audio_response_config and self._audio_response_config.prefer_transcript_for_history
        )
        return should_skip_audio_piece(
            message_piece=message_piece,
            is_last_message=is_last_message,
            has_text_piece=has_text_piece,
            prefer_transcript_for_history=prefer_transcript_for_history,
        )

    def _get_history_piece_data_type(
        self, *, message_piece: MessagePiece, has_text_piece: bool
    ) -> PromptDataType | None:
        """
        Match the Chat Completions adapter's replayed blocked errors and omitted audio history.

        Args:
            message_piece: Historical message piece to check.
            has_text_piece: Whether its message contains a text piece.

        Returns:
            PromptDataType | None: The wire modality, or None for omitted audio.
        """
        if self._should_skip_sending_audio(
            message_piece=message_piece, is_last_message=False, has_text_piece=has_text_piece
        ):
            return None
        if message_piece.is_blocked_error():
            return "text"
        return message_piece.converted_value_data_type

    async def _construct_message_from_response_async(self, response: ChatCompletion, request: MessagePiece) -> Message:
        """
        Construct a Message from a ChatCompletion response.

        Handles multiple response types:
        - Text content from message.content
        - Audio transcript and audio file from message.audio
        - Tool calls serialized as JSON from message.tool_calls

        Args:
            response: The ChatCompletion response from OpenAI SDK.
            request: The original request MessagePiece.

        Returns:
            Message: Constructed message with one or more MessagePiece entries.

        Raises:
            EmptyResponseException: If a non-truncated response contains no content, audio, or tool
                calls. A truncated (``finish_reason == "length"``) response with no content instead
                yields a graceful empty piece so the run continues. Truncated responses are flagged
                via ``MessagePiece.mark_as_truncated`` on the first piece.
        """
        audio_format = self._audio_response_config.audio_format if self._audio_response_config else "wav"
        truncated = self._is_truncated_response(response)
        pieces = await build_response_pieces_async(response=response, request=request, audio_format=audio_format)

        if not pieces:
            # A truncated (finish_reason == "length") response may legitimately produce no content;
            # return a graceful empty piece so the run continues. Validation already raised for
            # genuinely empty (non-truncated) responses.
            if truncated:
                empty_message = build_empty_truncated_response(request=request)
                for piece in empty_message.message_pieces:
                    TokenLogprobs.clear_metadata(piece.prompt_metadata)
                self._capture_response_metadata(response=response, pieces=empty_message.message_pieces)
                empty_message.message_pieces[0].mark_as_truncated()
                return empty_message
            raise EmptyResponseException(message="Failed to extract any response content.")

        # Capture token usage and the stop reason from the API response into the first piece.
        self._capture_response_metadata(response=response, pieces=pieces)
        for piece in pieces:
            TokenLogprobs.clear_metadata(piece.prompt_metadata)
        logprobs = response.choices[0].logprobs
        if logprobs is not None:
            # OpenAI-compatible providers may add fields (for example llama.cpp's token IDs).
            # Keep strict validation of canonical values without rejecting provider extensions.
            token_fields = {"token": True, "logprob": True, "bytes": True}
            position_fields = {**token_fields, "top_logprobs": {"__all__": token_fields}}
            payload = logprobs.model_dump(
                include={name: {"__all__": position_fields} for name in ("content", "refusal")}
            )
            pieces[0].prompt_metadata.update(TokenLogprobs.model_validate(payload).to_metadata())
        if truncated:
            pieces[0].mark_as_truncated()

        return Message(message_pieces=pieces)

    async def _save_audio_response_async(self, *, audio_data_base64: str) -> str:
        """
        Save audio data from an OpenAI audio response to a file.

        Args:
            audio_data_base64: Base64-encoded audio data from message.audio.data.

        Returns:
            str: The file path where the audio was saved.
        """
        audio_format = self._audio_response_config.audio_format if self._audio_response_config else "wav"
        return await save_audio_response_async(audio_data_base64=audio_data_base64, audio_format=audio_format)

    async def _build_chat_messages_async(self, conversation: MutableSequence[Message]) -> list[dict[str, Any]]:
        """
        Build chat messages based on message entries.

        Args:
            conversation (list[Message]): A list of Message objects.

        Returns:
            list[dict]: The list of constructed chat messages.
        """
        if self._is_text_message_format(conversation):
            return self._build_chat_messages_for_text(conversation)
        return await self._build_chat_messages_for_multi_modal_async(conversation)

    def _is_text_message_format(self, conversation: MutableSequence[Message]) -> bool:
        """
        Check if the message piece is in text message format.

        Args:
            conversation (list[Message]): The conversation

        Returns:
            bool: True if the message piece is in text message format, False otherwise.
        """
        return is_text_only_conversation(conversation)

    def _build_chat_messages_for_text(self, conversation: MutableSequence[Message]) -> list[dict[str, Any]]:
        """
        Build chat messages based on message entries. This is needed because many
        openai "compatible" models don't support multi-part content format (this is more universally accepted).

        Args:
            conversation (list[Message]): A list of Message objects.

        Returns:
            list[dict]: The list of constructed chat messages.

        Raises:
            ValueError: If any message does not have exactly one text piece.
            ValueError: If any message piece is not of type text.
        """
        return build_text_chat_messages(conversation)

    async def _build_chat_messages_for_multi_modal_async(
        self, conversation: MutableSequence[Message]
    ) -> list[dict[str, Any]]:
        """
        Build chat messages based on message entries.

        Args:
            conversation (list[Message]): A list of Message objects.

        Returns:
            list[dict]: The list of constructed chat messages.

        Raises:
            ValueError: If any message does not have a role.
            ValueError: If any message piece has an unsupported data type.
        """
        prefer_transcript_for_history = bool(
            self._audio_response_config and self._audio_response_config.prefer_transcript_for_history
        )
        return await build_multimodal_chat_messages_async(
            conversation, prefer_transcript_for_history=prefer_transcript_for_history
        )

    async def _construct_request_body_async(
        self, *, conversation: MutableSequence[Message], json_config: JsonResponseConfig, tools: Sequence[Tool] = ()
    ) -> dict[str, Any]:
        messages = await self._build_chat_messages_async(conversation)
        response_format = self._build_response_format(json_config)

        body_parameters = {
            "model": self._model_name,
            "max_completion_tokens": self._max_completion_tokens,
            "temperature": self._temperature,
            "top_p": self._top_p,
            "frequency_penalty": self._frequency_penalty,
            "presence_penalty": self._presence_penalty,
            "stream": False,
            "seed": self._seed,
            "n": self._n,
            "messages": messages,
            "response_format": response_format,
        }

        if self._extra_body_parameters:
            body_parameters.update(deepcopy(self._extra_body_parameters))

        # Filter out None values
        body: dict[str, Any] = {k: v for k, v in body_parameters.items() if v is not None}
        self._add_tool_definitions(body=body, tools=tools)
        return body

    def _build_response_format(self, json_config: JsonResponseConfig) -> dict[str, Any] | None:
        return build_response_format(json_config=json_config)
