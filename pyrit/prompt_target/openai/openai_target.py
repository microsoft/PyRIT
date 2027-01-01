# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
import logging
import re
from abc import abstractmethod
from collections.abc import Awaitable, Callable, Mapping
from copy import deepcopy
from functools import wraps
from types import MappingProxyType
from typing import Any, ClassVar, ParamSpec, Self, TypedDict, TypeVar
from urllib.parse import urlparse

import httpx
import httpx2
import openai
from openai import (
    AsyncOpenAI,
    BadRequestError,
    ContentFilterFinishReasonError,
    RateLimitError,
)
from openai._exceptions import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
)
from openai._models import FinalRequestOptions
from pydantic import TypeAdapter

from pyrit.auth import clean_credential_value, clean_request_headers, parse_request_headers, resolve_openai_auth
from pyrit.auth.credential_values import FRAMING_HEADER_NAMES
from pyrit.auth.openai_auth import OPENAI_KEY_PLACEHOLDER
from pyrit.common import apply_defaults, default_values, resolve_auth_mode
from pyrit.exceptions import (
    RateLimitException,
    handle_bad_request_exception,
)
from pyrit.models import (
    GenerationRange,
    GrammarResolution,
    GrammarSpec,
    Message,
    MessagePiece,
    ParameterResolution,
    RequestGenerationConfig,
    RequestGenerationInfo,
)
from pyrit.prompt_target.common.discover_target_capabilities import PROBE_METADATA_KEY
from pyrit.prompt_target.common.prompt_target import AuthMode, PromptTarget
from pyrit.prompt_target.common.target_capabilities import CapabilityName, TargetCapabilities
from pyrit.prompt_target.common.target_configuration import TargetConfiguration
from pyrit.prompt_target.openai._response_adapter import OpenAIResponseAdapter
from pyrit.prompt_target.openai.openai_error_handling import (
    _extract_error_payload,
    _extract_request_id_from_exception,
    _extract_retry_after_from_exception,
)

logger = logging.getLogger(__name__)

_P = ParamSpec("_P")
_T = TypeVar("_T")


def _sdk_signature(method: Callable[_P, _T]) -> Callable[[Callable[_P, _T]], Callable[_P, _T]]:
    """
    Preserve the SDK's keyword arguments without repeating them in a forwarding override.

    Returns:
        Callable: A decorator that retains the method signature for type checkers and runtime introspection.
    """

    def decorate(implementation: Callable[_P, _T]) -> Callable[_P, _T]:
        return wraps(method)(implementation)

    return decorate


async def _api_key_headers_async(
    *, name: str, api_key: str | Callable[[], Awaitable[str]]
) -> dict[str, str | openai.Omit]:
    """
    Resolve the key for this request or WebSocket handshake, never into the target's stored headers.

    Returns:
        dict[str, str | openai.Omit]: SDK overrides that replace Bearer authentication.
    """
    value = api_key if isinstance(api_key, str) else clean_credential_value(await api_key(), name="api_key")
    return {"Authorization": openai.omit, name: value}


class _ApiKeyHeaderClient(AsyncOpenAI):
    """Use the SDK's per-request header override for every OpenAI HTTP operation, including polling."""

    def __init__(self, *, api_key_header: str, api_key: str | Callable[[], Awaitable[str]], **kwargs: Any) -> None:
        super().__init__(api_key=OPENAI_KEY_PLACEHOLDER, **kwargs)
        self._api_key_header = api_key_header
        self._credential = api_key

    @_sdk_signature(AsyncOpenAI.copy)
    def copy(
        self,
        *,
        api_key: str | Callable[[], Awaitable[str]] | None = None,
        _extra_kwargs: Mapping[str, Any] | None = None,
        **options: Any,
    ) -> Self:
        # The SDK would otherwise inherit its placeholder, including for an empty replacement key.
        if isinstance(api_key, str):
            api_key = clean_credential_value(api_key, name="api_key")
        return super().copy(
            api_key=self._credential if api_key is None else api_key,
            _extra_kwargs={**(_extra_kwargs or {}), "api_key_header": self._api_key_header},
            **options,
        )

    with_options = copy

    async def _prepare_options(  # pyrit-async-suffix-exempt OpenAI SDK hook
        self, options: FinalRequestOptions
    ) -> FinalRequestOptions:
        options = await super()._prepare_options(options)
        # The SDK only recognizes an explicit Authorization omission in per-request headers.
        auth = await _api_key_headers_async(name=self._api_key_header, api_key=self._credential)
        options.headers = {**(options.headers or {}), **auth}
        # Unlike Authorization, an arbitrary header can follow a redirect to another host.
        options.follow_redirects = False
        return options


class _GenerationDeclarations(TypedDict, total=False):
    supports_temperature: bool
    supports_logprobs: bool
    ranges: dict[CapabilityName, tuple[float, float]]


class _OpenAIModelSampling:
    """Resolve shared OpenAI model sampling rules, independently of API-specific support."""

    _REASONING_DEFAULT_MODELS: ClassVar[frozenset[str]] = frozenset(
        {"gpt-5.5", "gpt-5.6", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-5.6-luna", "gpt-6.1-terra", "gpt-6-luna"}
    )
    _UNSUPPORTED_MODELS: ClassVar[frozenset[str]] = frozenset(
        {
            "gpt-5",
            "gpt-5-mini",
            "gpt-5-nano",
            "gpt-5-pro",
            "gpt-5.2-pro",
            "gpt-5.4-pro",
            "gpt-5.5-pro",
            "gpt-5-codex",
            "gpt-5.1-codex",
            "gpt-5.1-codex-mini",
            "gpt-5.1-codex-max",
            "gpt-5.2-codex",
            "gpt-5.3-codex",
            "gpt-6.2-sol",
            "gpt-6.2-astra",
            "o1",
            "o1-mini",
            "o1-preview",
            "o1-pro",
            "o3",
            "o3-mini",
            "o3-pro",
            "o4-mini",
            "gpt-4o-audio-preview",
            "gpt-4o-mini-audio-preview",
            "gpt-4o-realtime-preview",
            "gpt-4o-mini-realtime-preview",
        }
    )
    _SNAPSHOT_SUFFIX: ClassVar[re.Pattern[str]] = re.compile(r"-\d{4}-\d{2}-\d{2}$")

    @classmethod
    def generation_range(cls, *, capability: CapabilityName, model_name: object) -> tuple[float, float] | None:
        """
        Return inferred bounds for a generation capability.

        Returns:
            tuple[float, float] | None: Inclusive bounds, or None when no inference is available.
        """
        if capability != CapabilityName.TEMPERATURE:
            return None
        model = cls._SNAPSHOT_SUFFIX.sub("", model_name).lower() if isinstance(model_name, str) else ""
        return (0.0, 1.0) if model == "mistral-large-3" else (0.0, 2.0)

    @classmethod
    def supports_temperature(
        cls, *, model_name: object, reasoning_effort: object = None, declared_support: bool | None = None
    ) -> bool:
        """
        Resolve support from explicit declarations, then model inference.

        Args:
            model_name (object): Effective model or deployment name.
            reasoning_effort (object): Explicit effective effort, or None when omitted.
            declared_support (bool | None): Override model inference, including inferred reasoning defaults.
                Explicit reasoning effort other than "none" still disables temperature.

        Returns:
            bool: Inferred support. Unrecognized models default to supported; providers may still reject them.
        """
        if not isinstance(model_name, str) or reasoning_effort not in (None, "none"):
            return False
        if declared_support is not None:
            return declared_support
        # Only dated snapshots inherit a named model's rule, not arbitrary prefixed variants.
        model = cls._SNAPSHOT_SUFFIX.sub("", model_name).lower()
        if model in cls._UNSUPPORTED_MODELS:
            return False
        if model in cls._REASONING_DEFAULT_MODELS:
            return reasoning_effort == "none"
        return True

    @classmethod
    def supports_logprobs(
        cls, *, model_name: object, reasoning_effort: object = None, declared_support: bool | None = None
    ) -> bool:
        """
        Resolve log probability support, which is never inferred from a model name.

        Many OpenAI-compatible endpoints reject or silently ignore ``logprobs``, so support
        must come from a model profile, an explicit configuration, or capability discovery.

        Args:
            model_name (object): Effective model or deployment name.
            reasoning_effort (object): Explicit effective effort, or None when omitted.
            declared_support (bool | None): Declared support; None or False means unsupported.
                Explicit reasoning effort other than "none" still disables logprobs.

        Returns:
            bool: Whether a declared capability is usable in the current sampling mode.
        """
        if not declared_support:
            return False
        return cls.supports_temperature(model_name=model_name, reasoning_effort=reasoning_effort, declared_support=True)


class OpenAITarget(PromptTarget):
    """
    Abstract base class for OpenAI-based prompt targets.

    This class provides common functionality for interacting with OpenAI API
    endpoints, handling authentication, rate limiting, and request/response processing.

    Read more about the various models here:
    https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/models.
    """

    ADDITIONAL_REQUEST_HEADERS: str = "OPENAI_ADDITIONAL_REQUEST_HEADERS"
    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(supports_multi_message_pieces=True)
    )
    _GENERATION_RANGES_ADAPTER: ClassVar[TypeAdapter[dict[str, tuple[float, float]]]] = TypeAdapter(
        dict[str, GenerationRange]
    )
    _response_adapter: OpenAIResponseAdapter[Any] = OpenAIResponseAdapter()

    # OpenAI-family targets can mint an Entra ID token for a recognized Azure
    # endpoint (see ``is_azure_openai_endpoint``), and OpenAI-compatible servers
    # such as Ollama or vLLM may need no key at all.
    supported_auth_modes: ClassVar[tuple[AuthMode, ...]] = ("api_key", "identity", "none")
    # Empty headers read ``OPENAI_ADDITIONAL_REQUEST_HEADERS`` unless the mode is "none"; "{}" sends none.
    server_fallback_parameters: ClassVar[Mapping[str, str | None]] = MappingProxyType(
        {"api_key": None, "headers": "{}"}
    )
    destination_parameters: ClassVar[Mapping[str, bool]] = MappingProxyType({"endpoint": True})
    listed_credential_parameters: ClassVar[tuple[str, str] | None] = ("api_key", "endpoint")
    request_headers_parameter: ClassVar[str | None] = "headers"
    environment_backed_parameters: ClassVar[frozenset[str]] = frozenset({"endpoint", "model_name"})

    COPY_LOCKED_PARAMETER_NAMES: ClassVar[frozenset[str]] = frozenset(
        {"endpoint", "auth_mode", "api_key", "api_key_header", "headers", "httpx_client_kwargs"}
    )
    # Identifier params that describe or redact constructor inputs instead of repeating them, so copies keep the inputs.
    _DESCRIPTIVE_IDENTIFIER_PARAMS: ClassVar[frozenset[str]] = frozenset(
        {"tools", "tool_providers", "extra_body_parameters"}
    )

    # The OpenAI SDK adds these headers to every client it creates.
    server_header_variables: ClassVar[tuple[str, ...]] = ("OPENAI_CUSTOM_HEADERS",)

    model_name_environment_variable: str
    endpoint_environment_variable: str
    api_key_environment_variable: str
    auth_mode_environment_variable: str | None = None

    _async_client: AsyncOpenAI | None = None
    _reconstruction_parameters: dict[str, object] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        """Opt in OpenAI implementations to server-only reconstruction."""
        super().__init_subclass__(**kwargs)
        if "__init__" in cls.__dict__:
            from pyrit.common.constructor_capture import capture_constructor_parameters

            type.__setattr__(cls, "__init__", capture_constructor_parameters(cls.__init__))

    @property
    def _client(self) -> AsyncOpenAI:
        """
        Non-None accessor for the async client, used by subclasses.

        Raises:
            RuntimeError: If the AsyncOpenAI client is not initialized.
        """
        if self._async_client is None:
            raise RuntimeError("AsyncOpenAI client is not initialized")
        return self._async_client

    @apply_defaults
    def __init__(
        self,
        *,
        model_name: str | None = None,
        endpoint: str | None = None,
        api_key: str | Callable[[], str | Awaitable[str]] | None = None,
        api_key_header: str | None = None,
        auth_mode: AuthMode | None = None,
        headers: str | None = None,
        max_requests_per_minute: int | None = None,
        httpx_client_kwargs: dict[str, Any] | None = None,
        underlying_model: str | None = None,
        custom_configuration: TargetConfiguration | None = None,
        generation_ranges: dict[str, GenerationRange] | None = None,
    ) -> None:
        """
        Initialize an instance of OpenAITarget.

        Args:
            model_name (str, Optional): The name of the model (or name of deployment in Azure).
                If no value is provided, the environment variable will be used (set by subclass).
            endpoint (str, Optional): The target URL for the OpenAI service.
            api_key (str | Callable[[], str | Awaitable[str]], Optional): The API key for accessing the
                OpenAI service, or a callable that returns an access token (sync or async).
                You can pass a token provider from pyrit.auth
                (e.g., get_azure_openai_auth(endpoint) for async, or get_azure_token_provider(scope) for sync).
                Synchronous token providers are automatically wrapped to work with async clients.
                Defaults to the target-specific API key environment variable.
            api_key_header (str | None): Header name only (e.g. ``api-key``). Sends the raw API key in this
                header instead of Authorization: Bearer. Leave unset for Bearer authentication.
            auth_mode (AuthMode | None): Selects how to authenticate. ``"identity"``
                authenticates with a Microsoft Entra ID token minted for the endpoint; it ignores the
                API key environment variable, rejects an explicit ``api_key``, and requires a
                recognized Azure OpenAI / AI Foundry endpoint. ``"none"`` is for OpenAI-compatible
                endpoints that need no key: it reads neither the API key nor the
                ``OPENAI_ADDITIONAL_REQUEST_HEADERS`` environment variable, rejects an explicit
                ``api_key``, and sends the non-secret placeholder ``not-needed`` because the OpenAI
                SDK requires a key. ``"api_key"`` resolves the key as described above. Defaults to None:
                the configured default, or ``"api_key"`` if there is none. That default comes from an
                initializer or, when no ``api_key`` is passed, from the target-specific auth mode
                environment variable (e.g. ``OPENAI_CHAT_AUTH_MODE``).
            headers (str, Optional): Extra headers of the endpoint (JSON). Defaults to the
                ``OPENAI_ADDITIONAL_REQUEST_HEADERS`` environment variable unless ``auth_mode`` is ``"none"``.
            max_requests_per_minute (int, Optional): Number of requests the target can handle per
                minute before hitting a rate limit. The number of requests sent to the target
                will be capped at the value provided.
            httpx_client_kwargs (dict, Optional): Additional ``AsyncOpenAI`` constructor options,
                such as ``timeout`` or ``http_client``. SDK 2 uses HTTPX by default; SDK 3 uses
                HTTPX2. Existing HTTPX clients remain supported by SDK 3's compatibility layer.
            underlying_model (str, Optional): The underlying model name (e.g., "gpt-4o") used solely for
                target identifier purposes. This is useful when the deployment name in Azure differs
                from the actual model. If not provided, the identifier will use the model_name.
                Defaults to None.
            custom_configuration (TargetConfiguration, Optional): Override the default configuration for
                this target instance. If None, uses the class-level defaults. Defaults to None.
            generation_ranges (dict[str, GenerationRange] | None): Inclusive runtime bounds keyed by generation
                option name, overriding model inference for those options. Omitted entries retain inference.
                Logprob options are rejected; the provider enforces its own limits.
                Does not enable unsupported options or model modes, or change configured defaults.

        Raises:
            ValueError: If the auth mode isn't one of ``supported_auth_modes``, if identity auth is
                requested for an endpoint that is not a recognized Azure OpenAI / AI Foundry endpoint,
                if identity or no-key auth is requested with an explicit ``api_key``, or if
                ``"api_key"`` auth is requested and no key is available via parameter or environment
                variable. A custom key header must be valid and compatible with the chosen
                authentication mode and request headers.
        """
        self._headers: dict[str, str] = {}
        self._httpx_client_kwargs = dict(httpx_client_kwargs or {})
        if (default_headers := self._httpx_client_kwargs.get("default_headers")) is not None:
            self._httpx_client_kwargs["default_headers"] = clean_request_headers(default_headers)
        self._set_openai_env_configuration_vars()
        auth_mode = resolve_auth_mode(
            component_type=type(self),
            auth_mode=auth_mode,
            credential=api_key,
            environment_variable=self.auth_mode_environment_variable,
            supported_auth_modes=self.supported_auth_modes,
        )
        self._auth_mode = auth_mode
        self._api_key_header = api_key_header

        request_headers = (
            headers
            if auth_mode == "none"
            else default_values.get_non_required_value(
                env_var_name=self.ADDITIONAL_REQUEST_HEADERS, passed_value=headers
            )
        )

        self._headers = self._parse_request_headers(request_headers)

        self._model_name: str = default_values.get_required_value(
            env_var_name=self.model_name_environment_variable, passed_value=model_name
        )
        endpoint_value = default_values.get_required_value(
            env_var_name=self.endpoint_environment_variable, passed_value=endpoint
        )
        self._declared_generation: _GenerationDeclarations = {}
        if custom_configuration is not None:
            declared = custom_configuration.capabilities
            if "supports_temperature" in declared.model_fields_set:
                self._declared_generation["supports_temperature"] = declared.supports_temperature
        if CapabilityName.LOGPROBS in self._SUPPORTED_GENERATION_CAPABILITIES:
            # Logprobs are not inferred from the model name. Only a model profile, an explicit
            # configuration, or applied capability discovery enables them.
            configuration = custom_configuration or type(self).get_default_configuration(underlying_model)
            self._declared_generation["supports_logprobs"] = configuration.capabilities.supports_logprobs
        self._effective_generation = deepcopy(self._declared_generation)
        if generation_ranges is not None:
            for name, bounds in self._GENERATION_RANGES_ADAPTER.validate_python(generation_ranges).items():
                capability = RequestGenerationConfig.FIELD_CAPABILITIES.get(name)
                if capability is None:
                    raise ValueError(f"Unknown generation option: {name}")
                if capability == CapabilityName.LOGPROBS:
                    raise ValueError(f"{name} has no generation range; the provider enforces its own limit.")
                if capability == CapabilityName.GRAMMAR:
                    raise ValueError(f"{name} has no generation range.")
                self._apply_generation_range(capability=capability, bounds=bounds)
        self._declared_generation = deepcopy(self._effective_generation)

        # Initialize parent with endpoint and model_name
        PromptTarget.__init__(
            self,
            max_requests_per_minute=max_requests_per_minute,
            endpoint=endpoint_value,
            model_name=self._model_name,
            underlying_model=underlying_model,
            custom_configuration=custom_configuration,
        )

        self._api_key = resolve_openai_auth(
            endpoint=endpoint_value,
            api_key=api_key,
            api_key_environment_variable=self.api_key_environment_variable,
            auth_mode=auth_mode,
            api_key_header=api_key_header,
            auth_mode_environment_variable=self.auth_mode_environment_variable,
        )
        if auth_mode == "api_key" and isinstance(self._api_key, str):
            self._api_key = clean_credential_value(self._api_key, name="api_key")

        self._initialize_openai_client()
        if self._SUPPORTED_GENERATION_CAPABILITIES:
            self._refresh_generation_capabilities()

    def set_model_name(self, *, model_name: str) -> None:
        """Set the model name and refresh request-generation support for opted-in adapters."""
        super().set_model_name(model_name=model_name)
        if self._SUPPORTED_GENERATION_CAPABILITIES:
            self._refresh_generation_capabilities()

    def apply_capabilities(self, *, capabilities: TargetCapabilities) -> None:
        """Apply declared model support subject to the adapter's configured sampling mode."""
        self._effective_generation.pop("supports_temperature", None)
        if "supports_temperature" in capabilities.model_fields_set:
            self._effective_generation["supports_temperature"] = capabilities.supports_temperature
        if self._SUPPORTED_GENERATION_CAPABILITIES:
            capabilities = self._generation_capabilities_for_mode(capabilities)
        super().apply_capabilities(capabilities=capabilities)

    def generation_range(self, *, capability: CapabilityName) -> tuple[float, float] | None:
        """
        Resolve declared or inferred bounds independently of the current sampling mode.

        Returns:
            tuple[float, float] | None: Inclusive bounds for implemented generation options.
        """
        if capability not in self._SUPPORTED_GENERATION_CAPABILITIES:
            return None
        bounds = self._effective_generation.get("ranges", {}).get(capability)
        if bounds is not None:
            return bounds
        return _OpenAIModelSampling.generation_range(
            capability=capability, model_name=self._effective_generation_parameters()["model"]
        )

    def _apply_generation_range(self, *, capability: CapabilityName, bounds: tuple[float, float] | None) -> None:
        """
        Apply validated capability-specific bounds until the next model change; None restores inference.

        Raises:
            ValueError: The adapter does not implement the generation capability.
        """
        if bounds is None:
            self._effective_generation.get("ranges", {}).pop(capability, None)
            return
        if capability not in self._SUPPORTED_GENERATION_CAPABILITIES:
            raise ValueError(f"{type(self).__name__} does not implement runtime {capability.name.lower()}.")
        self._effective_generation.setdefault("ranges", {})[capability] = bounds

    def _refresh_generation_capabilities(self) -> None:
        self._effective_generation = deepcopy(self._declared_generation)
        parameters = self._effective_generation_parameters()
        support: dict[str, bool] = {}
        if CapabilityName.TEMPERATURE in self._SUPPORTED_GENERATION_CAPABILITIES:
            support["supports_temperature"] = _OpenAIModelSampling.supports_temperature(
                model_name=parameters["model"],
                reasoning_effort=parameters.get("reasoning_effort"),
                declared_support=self._declared_generation.get("supports_temperature"),
            )
        if CapabilityName.LOGPROBS in self._SUPPORTED_GENERATION_CAPABILITIES:
            support["supports_logprobs"] = _OpenAIModelSampling.supports_logprobs(
                model_name=parameters["model"],
                reasoning_effort=parameters.get("reasoning_effort"),
                declared_support=self._declared_generation.get("supports_logprobs"),
            )
        super().apply_capabilities(
            capabilities=self._generation_capabilities_for_mode(self.capabilities.model_copy(update=support))
        )

    def _effective_generation_parameters(self) -> dict[str, Any]:
        parameters = getattr(self, "_extra_body_parameters", None) or {}
        return {
            "model": self._underlying_model or self._model_name,
            **parameters,
            **(parameters.get("extra_body") or {}),
        }

    def _generation_capabilities_for_mode(self, capabilities: TargetCapabilities) -> TargetCapabilities:
        parameters = self._effective_generation_parameters()
        temperature_supported = (
            CapabilityName.TEMPERATURE in self._SUPPORTED_GENERATION_CAPABILITIES
            and capabilities.includes(capability=CapabilityName.TEMPERATURE)
            and _OpenAIModelSampling.supports_temperature(
                model_name=parameters["model"],
                reasoning_effort=parameters.get("reasoning_effort"),
                declared_support=self._effective_generation.get("supports_temperature"),
            )
            and not parameters.get("stream", False)
        )
        logprobs_supported = (
            CapabilityName.LOGPROBS in self._SUPPORTED_GENERATION_CAPABILITIES
            # The capability flag is the declaration, so capability discovery can probe it.
            and _OpenAIModelSampling.supports_logprobs(
                model_name=parameters["model"],
                reasoning_effort=parameters.get("reasoning_effort"),
                declared_support=capabilities.includes(capability=CapabilityName.LOGPROBS),
            )
        )
        return capabilities.model_copy(
            update={"supports_temperature": temperature_supported, "supports_logprobs": logprobs_supported}
        )

    def _validate_request_generation_config(self, config: RequestGenerationConfig) -> None:
        if config.temperature is None:
            return
        capabilities = self._generation_capabilities_for_mode(self.capabilities)
        if not capabilities.includes(capability=CapabilityName.TEMPERATURE):
            raise ValueError(
                f"Runtime temperature is not supported for this {type(self).__name__} model configuration."
            )

    def _prepare_request_generation(self, *, body: dict[str, Any], request: Message) -> None:
        # Public sends and wrapper dispatch clear incoming evidence. Retries and tool
        # continuations within this child invocation reuse its first resolution.
        metadata = request.get_piece().prompt_metadata
        info = RequestGenerationInfo.from_metadata(metadata=metadata)
        if info is None:
            config = self.validate_request_generation_config(request)
            info = self._resolve_request_generation(body=body, config=config)
        else:
            for name in self._generation_option_names():
                # An option left unset on the first resolution stays unset, even if defaults change.
                resolution = getattr(info, name)
                self._apply_request_option(
                    body=body, name=name, value=resolution.resolved if resolution is not None else None
                )
            self._apply_request_grammar(body=body, grammar=RequestGenerationConfig.from_message(request).grammar)
        metadata.update(info.to_metadata())

    def _generation_option_names(self) -> list[str]:
        """
        List the generation options this adapter resolves; temperature is always recorded.

        Returns:
            list[str]: Option names in ``RequestGenerationConfig`` order.
        """
        return [
            name
            for name, capability in RequestGenerationConfig.FIELD_CAPABILITIES.items()
            # A grammar is an output constraint, not a provider parameter; _apply_request_grammar handles it.
            if name != "grammar" and (name == "temperature" or capability in self._SUPPORTED_GENERATION_CAPABILITIES)
        ]

    def _resolve_request_generation(
        self, *, body: dict[str, Any], config: RequestGenerationConfig
    ) -> RequestGenerationInfo:
        """
        Apply request overrides and record each option's resolution once per logical send.

        Temperature is always recorded. Other options are recorded only when the request,
        a target default, or a passthrough parameter sets them, so unset options leave
        stored metadata unchanged.

        Returns:
            RequestGenerationInfo: Evidence for the resolved options.
        """
        nested = body.get("extra_body") or {}
        resolutions: dict[str, ParameterResolution[Any] | GrammarResolution] = {
            name: self._resolve_request_option(body=body, name=name, requested=getattr(config, name))
            for name in self._generation_option_names()
            if name == "temperature" or getattr(config, name) is not None or name in body or name in nested
        }
        grammar = self._apply_request_grammar(body=body, grammar=config.grammar)
        if grammar is not None:
            resolutions["grammar"] = grammar
        return RequestGenerationInfo.model_validate(resolutions)

    def _apply_request_grammar(self, *, body: dict[str, Any], grammar: GrammarSpec | None) -> GrammarResolution | None:
        """
        Apply a request-local grammar to the outgoing payload.

        Adapters that declare ``CapabilityName.GRAMMAR`` override this. The base never sees a grammar,
        because validation rejects it before any adapter without the capability is reached.

        Returns:
            GrammarResolution | None: The grammar that was submitted, or None when the request has none.
        """
        return None

    @staticmethod
    def _apply_request_option(*, body: dict[str, Any], name: str, value: object) -> None:
        nested = body.get("extra_body") or {}
        if value is None:
            body.pop(name, None)
            # Preserve explicit passthrough nulls on retries, rather than changing the provider payload.
            if nested.get(name) is not None:
                nested.pop(name, None)
        else:
            body[name] = value
            # The SDK merges extra_body after its named arguments.
            if name in nested:
                nested[name] = value

    def _resolve_request_option(
        self, *, body: dict[str, Any], name: str, requested: object
    ) -> ParameterResolution[Any]:
        nested = body.get("extra_body") or {}
        if requested is not None:
            self._apply_request_option(body=body, name=name, value=requested)
        resolved = nested.get(name, body.get(name))
        # RequestGenerationInfo validates each option's value type.
        return ParameterResolution[Any](
            requested=requested,
            resolved=resolved,
            source=(
                "request" if requested is not None else "target_default" if resolved is not None else "provider_default"
            ),
        )

    def get_reconstruction_parameters(self) -> dict[str, object]:
        """
        Return server-only inputs, including resolved authentication.

        Returns:
            dict[str, object]: Resolved constructor inputs.

        Raises:
            ValueError: If the source has an unsupported resource or temperature setting.
        """
        if self._httpx_client_kwargs.get("http_client") is not None:
            raise ValueError(
                f"{type(self).__name__} cannot be recreated with different settings because it uses a custom "
                "HTTP client supplied through httpx_client_kwargs['http_client']."
            )
        if "temperature" in (getattr(self, "_extra_body_parameters", None) or {}):
            raise ValueError(
                "Separate temperature settings are not supported when extra_body_parameters sets temperature"
            )
        identifier = self.get_identifier()
        return {
            **self._reconstruction_parameters,
            **{
                name: value
                for name, value in identifier.params.items()
                if name not in self._DESCRIPTIVE_IDENTIFIER_PARAMS
            },
            **identifier.promoted_scalar_values(),
            "model_name": self._model_name,
            "endpoint": self._endpoint,
            # Reuse the resolved key or token provider, not the original credential-selection mode. A no-key
            # target stays no-key, so a copy that overrides api_key or headers can't pick up a server value.
            "api_key": None if self._auth_mode == "none" else self._api_key,
            "api_key_header": self._api_key_header,
            "auth_mode": "none" if self._auth_mode == "none" else "api_key",
            "headers": json.dumps(self._headers),
            "max_requests_per_minute": self._max_requests_per_minute,
            "httpx_client_kwargs": dict(self._httpx_client_kwargs),
            "underlying_model": self._underlying_model,
            "custom_configuration": self.configuration,
            "generation_ranges": {
                name: bounds
                for name, capability in RequestGenerationConfig.FIELD_CAPABILITIES.items()
                if (bounds := self._effective_generation.get("ranges", {}).get(capability)) is not None
            },
        }

    async def cleanup_target_async(self) -> None:
        """Close this target's SDK client."""
        if self._async_client is not None:
            await self._async_client.close()

    def attach_reconstruction_source(self, source: object) -> None:
        """
        Share request pacing and health, not clients or behavioral configuration.

        Args:
            source (object): The registered target this copy was built from.
        """
        super().attach_reconstruction_source(source)
        self._rate_limit_source = getattr(source, "_rate_limit_source", source)

    def _credential_values(self) -> tuple[str, ...]:
        """
        Get the API key and the request header values this target sends.

        Returns:
            tuple[str, ...]: The values set as text; a token provider's tokens aren't held.
        """
        headers = {**(self._httpx_client_kwargs.get("default_headers") or {}), **self._headers}
        return tuple(value for value in (self._api_key, *headers.values()) if isinstance(value, str) and value)

    @property
    def supports_credential_updates(self) -> bool:
        """Whether this target can replace its API key or request headers in place; not with its own HTTP client."""
        return self._httpx_client_kwargs.get("http_client") is None

    def _check_api_key_header_conflicts(self, headers: Mapping[str, object]) -> None:
        if self._api_key_header is None:
            return
        reserved = {"authorization", self._api_key_header.lower()}
        if any(name.lower() in reserved for name in headers):
            raise ValueError("With api_key_header, set the key through api_key, not Authorization or the key header.")

    def update_credentials(self, *, api_key: str | None = None, headers: Mapping[str, str] | None = None) -> None:
        """
        Replace this target's API key or request headers in place, without changing anything else about it.

        A header replaces any header of the same name, whatever its case, wherever it was configured: in
        ``headers``, ``OPENAI_ADDITIONAL_REQUEST_HEADERS``, or ``httpx_client_kwargs``. A cookie is the
        ``Cookie`` header. The new SDK client shares the old one's connections, and requests already
        running finish with the old values. How the target authenticates never changes: a target that
        gets its tokens from a token provider, such as Microsoft Entra ID (with ``auth_mode="identity"``
        or a provider passed as ``api_key``), can't take an API key or an ``Authorization`` header, and a
        target that needs no key can't take an API key. A configured ``Authorization`` header takes precedence
        over an API key and must be updated explicitly. With ``api_key_header``, rotate the key through
        ``api_key`` rather than setting either authentication header. Errors never include a value.

        Args:
            api_key (str | None): The new API key or access token, or None to keep the current one.
            headers (Mapping[str, str] | None): Request headers to set. Defaults to None.

        Raises:
            ValueError: If the target can't update its credentials, a value is blank or can't be sent, a header
                controls how the request is sent, or the change would alter how the target authenticates.
        """
        if not self.supports_credential_updates:
            raise ValueError(f"This {type(self).__name__} can't update its credentials. Create a new target instead.")
        # A token provider, such as Entra ID passed as api_key by an initializer, is how the target authenticates
        # even when its auth_mode says "api_key"; a static key or Authorization header would replace it.
        uses_token_provider = self._auth_mode == "identity" or not isinstance(self._api_key, str)
        if api_key is not None and self._auth_mode != "api_key":
            raise ValueError(
                f"This target authenticates with auth_mode '{self._auth_mode}', so it can't take an API key. "
                "Create a new target instead."
            )
        if api_key is not None and uses_token_provider:
            raise ValueError(
                "This target authenticates with a token provider, so it can't take an API key. "
                "Create a new target instead."
            )
        updates = clean_request_headers(headers or {})
        self._check_api_key_header_conflicts(updates)
        blank = sorted(name for name, value in updates.items() if not value)
        if blank:
            raise ValueError(f"These headers need a nonblank value: {', '.join(blank)}")
        framing = sorted(name for name in updates if name.lower() in FRAMING_HEADER_NAMES)
        if framing:
            raise ValueError(f"These headers control how a request is sent and can't be set: {', '.join(framing)}")
        if uses_token_provider and any(name.lower() == "authorization" for name in updates):
            raise ValueError(
                "This target authenticates with a token provider, such as Microsoft Entra ID, so its Authorization "
                "header can't be set. Create a new target instead."
            )
        key = clean_credential_value(api_key, name="api_key") if api_key is not None else None
        # Keep the configured spelling, so the new value replaces a header instead of being sent beside it.
        configured = [*(self._httpx_client_kwargs.get("default_headers") or {}), *self._headers]
        spelling = {name.lower(): name for name in configured}
        replaced = {name.lower() for name in updates}
        if key is not None and "authorization" in spelling and "authorization" not in replaced:
            raise ValueError(
                "This target has an explicit Authorization header; update the Authorization header instead."
            )
        updates = {spelling.get(name.lower(), name): value for name, value in updates.items()}
        self._async_client = self._client.with_options(api_key=key, default_headers=updates or None)
        self._headers = {
            **{name: value for name, value in self._headers.items() if name.lower() not in replaced},
            **updates,
        }
        if key is not None:
            self._api_key = key
        self._reset_credential_status()

    @classmethod
    def get_auth_mode_parameters(cls, *, auth_mode: AuthMode) -> dict[str, object]:
        """
        Preserve explicit authentication intent through target construction.

        Args:
            auth_mode (AuthMode): Authentication mode selected by the caller.

        Returns:
            dict[str, object]: Constructor parameters that enforce the mode.
        """
        return {"auth_mode": auth_mode}

    @staticmethod
    def _parse_request_headers(value: object) -> dict[str, str]:
        """
        Parse JSON string headers supplied by the caller or environment.

        Returns:
            dict[str, str]: Decoded headers, or an empty mapping for non-string input.

        Raises:
            ValueError: If the JSON does not describe string-valued headers.
        """
        return parse_request_headers(value)

    def _extract_deployment_from_azure_url(self, url: str) -> str:
        """
        Extract deployment/model name from Azure OpenAI URL.

        Azure URLs have formats like:
        - https://{resource}.openai.azure.com/openai/deployments/{deployment}/chat/completions
        - https://{resource}.openai.azure.com/openai/deployments/{deployment}/responses

        Args:
            url: The Azure endpoint URL.

        Returns:
            The deployment name, or empty string if not found.
        """
        # Match /deployments/{deployment_name}/
        match = re.search(r"/deployments/([^/]+)/", url)
        if match:
            deployment = match.group(1)
            if isinstance(deployment, str):
                logger.info(f"Extracted deployment name from URL: {deployment}")
                return deployment

        return ""

    def _warn_old_azure_url_format(self, url: str) -> None:
        """
        Warn users about old Azure URL format without modifying the URL.

        Old formats that trigger warnings:
        - Deployment in path: /openai/deployments/{deployment}/...
        - API version in query: ?api-version=X

        These can appear independently or together.

        Recommended new format: https://{resource}.openai.azure.com/openai/v1
        Pass deployment name as model_name parameter.

        Args:
            url: The Azure endpoint URL to validate.
        """
        parsed = urlparse(url)
        suggested_url = f"{parsed.scheme}://{parsed.netloc}/openai/v1"

        # Check for both deployment in path and api-version
        deployment = self._extract_deployment_from_azure_url(url)
        has_api_version = "api-version" in parsed.query

        # Build the specific issue description
        if deployment and has_api_version:
            issue_desc = "with deployment in path and api-version parameter"
            recommendation = (
                f"with deployment '{deployment}' passed as model_name parameter and api-version parameter removed"
            )
        elif deployment:
            issue_desc = "with deployment in path"
            recommendation = f"with deployment '{deployment}' passed as model_name parameter"
        elif has_api_version:
            issue_desc = "with api-version parameter"
            recommendation = "without api-version parameter"
        else:
            return  # No issues found

        logger.warning(
            f"Old Azure URL format detected {issue_desc}. "
            f"Current URL: {url}. "
            f"Recommended format: {suggested_url} {recommendation}. "
            "Use the recommended format for compatibility with current Azure OpenAI clients. "
            f"See https://learn.microsoft.com/en-us/azure/ai-services/openai/api-version-deprecation "
            "for more information."
        )

    @abstractmethod
    def _get_target_api_paths(self) -> list[str]:
        """
        Return list of API paths that should not be in the URL for this target.

        The SDK automatically appends these paths, so they shouldn't be in the base URL.

        Returns:
            List of API paths (e.g., ["/chat/completions", "/v1/chat/completions"])
        """

    @abstractmethod
    def _get_provider_examples(self) -> dict[str, str]:
        """
        Return provider-specific example URLs for this target.

        Used in warnings to show users the correct format.

        Returns:
            Dict mapping provider patterns to example URLs
            (e.g., {".openai.azure.com": "https://{resource}.openai.azure.com/openai/v1"})
        """

    def _validate_url_for_target(self, endpoint_url: str) -> None:
        """
        Validate the URL format for this specific target and warn about issues.

        Checks for:
        - API-specific paths that should not be in the URL
        - Query parameters like api-version

        This method does NOT modify the URL - it only logs warnings.

        Args:
            endpoint_url: The endpoint URL to validate.
        """
        # Check for API paths that shouldn't be in the URL
        api_paths = self._get_target_api_paths()
        provider_examples = self._get_provider_examples()

        for api_path in api_paths:
            if api_path in endpoint_url:
                self._warn_url_with_api_path(
                    endpoint_url=endpoint_url, api_path=api_path, provider_examples=provider_examples
                )
                break  # Only warn once

        # Warn if query parameters are present
        self._warn_url_with_query_params(endpoint_url)

    def _warn_azure_url_path_issues(self, endpoint_url: str) -> None:
        """
        Warn about Azure URL path structure issues without modifying the URL.

        Expected formats:
        - Azure OpenAI: https://{resource}.openai.azure.com/openai/v1
        - Azure Foundry: https://{resource}.models.ai.azure.com (no /openai/v1 needed)

        Args:
            endpoint_url: The Azure endpoint URL to validate.
        """
        parsed = urlparse(endpoint_url)

        if parsed.netloc.endswith(".openai.azure.com"):
            # Check for various issues with Azure OpenAI URLs
            path = parsed.path.rstrip("/")

            if not path or path == "":
                logger.warning(
                    f"Azure OpenAI URL is missing path structure. "
                    f"Current: {endpoint_url}. "
                    f"Recommended: {endpoint_url.rstrip('/')}/openai/v1"
                )
            elif path == "/openai":
                logger.warning(
                    f"Azure OpenAI URL is missing /v1 suffix. "
                    f"Current: {endpoint_url}. "
                    f"Recommended: {endpoint_url.rstrip('/')}/v1"
                )
            elif not path.endswith("/openai/v1") and not path.startswith("/openai/v1"):
                # Check if it has an API extension that should be removed
                if any(
                    api_path in path
                    for api_path in [
                        "/chat/completions",
                        "/responses",
                        "/completions",
                        "/videos",
                        "/images/generations",
                        "/audio/speech",
                    ]
                ):
                    # This is handled by target-specific validation
                    pass
                elif "/openai" not in path:
                    logger.warning(
                        f"Azure OpenAI URL should include /openai/v1 path. "
                        f"Current: {endpoint_url}. "
                        f"Recommended: {parsed.scheme}://{parsed.netloc}/openai/v1"
                    )

    def _initialize_openai_client(self) -> None:
        """
        Initialize the OpenAI client using AsyncOpenAI.

        Validates the URL format and warns about potential issues, but does NOT modify
        the user-provided URL. This allows flexibility for custom endpoints and non-standard
        providers while helping users identify common configuration mistakes.

        Supported formats:
        - Platform OpenAI: https://api.openai.com/v1
        - Azure OpenAI: https://{resource}.openai.azure.com/openai/v1
        - Azure Foundry: https://{resource}.models.ai.azure.com
        - Anthropic: https://api.anthropic.com/v1
        - Google Gemini: https://generativelanguage.googleapis.com/v1beta/openai
        - Custom endpoints: Any format (warnings may be shown but URL is not modified)

        Raises:
            ValueError: If the HTTP client's authentication conflicts with a custom key header.
        """
        # Header names are case-insensitive; explicit target headers win over the SDK options.
        httpx_kwargs = self._httpx_client_kwargs.copy()
        configured = {
            name.lower(): (name, value)
            for headers in (httpx_kwargs.get("default_headers") or {}, self._headers)
            for name, value in headers.items()
        }
        self._check_api_key_header_conflicts(configured)
        if configured:
            httpx_kwargs["default_headers"] = dict(configured.values())

        # SDK 3 runs on HTTPX2, whose Timeout validation (>= 2.17) rejects legacy httpx.Timeout
        # objects, so the documented httpx_client_kwargs support needs the conversion here.
        timeout = httpx_kwargs.get("timeout")
        if isinstance(timeout, httpx.Timeout) and int(openai.__version__.split(".")[0]) >= 3:
            httpx_kwargs["timeout"] = httpx2.Timeout(
                connect=timeout.connect, read=timeout.read, write=timeout.write, pool=timeout.pool
            )

        # Determine if this is Azure OpenAI based on the endpoint
        is_azure = "azure" in self._endpoint.lower() if self._endpoint else False

        # Warn about old Azure format but don't modify
        warned_old_format = False
        if is_azure:
            parsed_url = urlparse(self._endpoint)
            # Check if it has api-version query parameter OR /deployments/ in path
            has_api_version = "api-version" in parsed_url.query
            has_deployments = "/deployments/" in parsed_url.path

            if has_deployments or has_api_version:
                self._warn_old_azure_url_format(self._endpoint)
                warned_old_format = True

        # Validate URL format for target-specific issues
        # Skip if we already warned about old format (to avoid duplicate warnings)
        if not warned_old_format:
            self._validate_url_for_target(self._endpoint)

        # Warn about Azure path structure issues
        if is_azure:
            self._warn_azure_url_path_issues(self._endpoint)

        # Use endpoint as-is - the user knows their provider best
        base_url = self._endpoint

        if self._api_key_header is not None:
            if (http_client := httpx_kwargs.get("http_client")) is not None:
                self._check_api_key_header_conflicts(http_client.headers)
                if http_client.auth is not None:
                    raise ValueError("api_key_header can't be combined with HTTP client authentication.")
            self._async_client = _ApiKeyHeaderClient(
                base_url=base_url, api_key=self._api_key, api_key_header=self._api_key_header, **httpx_kwargs
            )
        else:
            self._async_client = AsyncOpenAI(base_url=base_url, api_key=self._api_key, **httpx_kwargs)

    async def _handle_openai_request_async(
        self,
        *,
        api_call: Callable[..., Any],
        request: Message,
    ) -> Message:
        """
        Unified error handling wrapper for all OpenAI SDK requests.

        This method wraps any OpenAI SDK call and handles all common error scenarios:
        - Content filtering (both proactive checks and SDK exceptions)
        - Bad request errors (400s with content filter detection)
        - Rate limiting (429s with retry-after extraction)
        - API status errors (other HTTP errors)
        - Transient errors (timeouts, connection issues)
        - Authentication errors

        Automatically detects the response type and applies appropriate validation and content
        filter checks via abstract methods. On success, constructs and returns a Message object.

        Args:
            api_call: Async callable that invokes the OpenAI SDK method.
            request: The Message representing the user's request (for error responses).

        Returns:
            Message: The constructed message response (success or error).

        Raises:
            RateLimitException: For 429 rate limit errors.
            APIStatusError: For other API status errors.
            APITimeoutError: For transient infrastructure errors.
            APIConnectionError: For transient infrastructure errors.
            AuthenticationError: For authentication failures.
            ValueError: If there are no message pieces in the request.
        """
        try:
            # Execute the API call
            response = await api_call()

            # Extract MessagePiece for validation and construction (most targets use single piece)
            request_piece = request.message_pieces[0] if request.message_pieces else None
            if request_piece is None:
                raise ValueError("No message pieces in request")

            # Check for content filter via subclass implementation
            if self._check_content_filter(response):
                return self._handle_content_filter_response(response=response, request=request_piece)

            # Validate response via subclass implementation (raises on invalid responses)
            self._validate_response(response=response, request=request_piece)

            # Construct and return Message from validated response
            return await self._construct_message_from_response_async(response, request_piece)

        except ContentFilterFinishReasonError as e:
            # Content filter error raised by SDK during parse/structured output flows
            request_id = _extract_request_id_from_exception(e)
            logger.error(f"Content filter error (SDK raised). request_id={request_id} error={e}")

            # Convert exception to response-like object for consistent handling
            error_str = str(e)

            class _ErrorResponse:
                def model_dump_json(self) -> str:
                    return error_str

            request_piece = request.message_pieces[0] if request.message_pieces else None
            if request_piece is None:
                raise ValueError("No message pieces in request") from e
            return self._handle_content_filter_response(response=_ErrorResponse(), request=request_piece)
        except BadRequestError as e:
            # Handle 400 errors - includes input policy filters and some Azure output-filter 400s
            payload, is_content_filter = _extract_error_payload(e)
            request_id = _extract_request_id_from_exception(e)

            # Safely serialize payload for logging
            try:
                payload_str = payload if isinstance(payload, str) else json.dumps(payload)[:200]
            except (TypeError, ValueError):
                # If JSON serialization fails (e.g., contains non-serializable objects), use str()
                payload_str = str(payload)[:200]

            request_piece = request.message_pieces[0] if request.message_pieces else None
            # A provider refusing a feature is a normal result of a capability check.
            is_capability_probe = request_piece is not None and PROBE_METADATA_KEY in request_piece.prompt_metadata
            logger.log(
                logging.DEBUG if is_capability_probe else logging.WARNING,
                f"BadRequestError request_id={request_id} is_content_filter={is_content_filter} payload={payload_str}",
            )

            if request_piece is None:
                raise ValueError("No message pieces in request") from e
            return handle_bad_request_exception(
                response_text=str(payload),
                request=request_piece,
                error_code=400,
                is_content_filter=is_content_filter,
            )
        except RateLimitError as e:
            # SDK's RateLimitError (429)
            request_id = _extract_request_id_from_exception(e)
            retry_after = _extract_retry_after_from_exception(e)
            logger.warning(f"RateLimitError request_id={request_id} retry_after={retry_after} error={e}")
            raise RateLimitException from None
        except APIStatusError as e:
            # Other API status errors - check for 429 here as well
            request_id = _extract_request_id_from_exception(e)
            if getattr(e, "status_code", None) == 429:
                retry_after = _extract_retry_after_from_exception(e)
                logger.warning(f"429 via APIStatusError request_id={request_id} retry_after={retry_after}")
                raise RateLimitException from None
            logger.exception(
                f"APIStatusError request_id={request_id} status={getattr(e, 'status_code', None)} error={e}"
            )
            raise
        except (APITimeoutError, APIConnectionError) as e:
            # Transient infrastructure errors - these are retryable
            request_id = _extract_request_id_from_exception(e)
            logger.warning(f"Transient API error ({e.__class__.__name__}) request_id={request_id} error={e}")
            raise
        except AuthenticationError as e:
            # Authentication errors - non-retryable, surface quickly
            request_id = _extract_request_id_from_exception(e)
            logger.error(f"Authentication error request_id={request_id} error={e}")
            raise

    @abstractmethod
    async def _construct_message_from_response_async(self, response: Any, request: MessagePiece) -> Message:
        """
        Construct a Message from the OpenAI SDK response.

        This method extracts the relevant data from the SDK response object and
        constructs a Message with appropriate message pieces. It may include
        async operations like saving files for image/audio/video responses.

        Args:
            response: The response object from OpenAI SDK (e.g., ChatCompletion, Response, etc.).
            request: The original request MessagePiece.

        Returns:
            Message: Constructed message with extracted content.
        """

    def _check_content_filter(self, response: Any) -> bool:
        """
        Check if the response indicates content filtering.

        Response formats should implement this behavior in an ``OpenAIResponseAdapter`` and assign
        it to ``_response_adapter``. Override this hook only for target-specific behavior that does
        not belong to a reusable response format.

        Args:
            response: The response object from OpenAI SDK.

        Returns:
            bool: True if content filter detected, False otherwise.
        """
        return self._response_adapter.is_content_filtered(response=response)

    def _handle_content_filter_response(self, *, response: Any, request: MessagePiece) -> Message:
        """
        Handle content filter errors by creating a proper error Message.

        If the subclass provides partial content via ``_extract_partial_content``,
        it is attached to each response piece as ``prompt_metadata["partial_content"]``
        so that scorers can evaluate what the model produced before the block.

        Provider-reported metadata (token usage, stop reason) is captured via
        ``_capture_response_metadata`` so a filtered response records what it consumed.

        Args:
            response: The response object from OpenAI SDK.
            request: The original request message piece.

        Returns:
            Message object with error type indicating content was filtered.
        """
        logger.warning("Output content filtered by content policy.")

        partial_content = self._extract_partial_content(response)

        error_message = handle_bad_request_exception(
            response_text=response.model_dump_json(),
            request=request,
            error_code=200,
            is_content_filter=True,
        )

        if partial_content:
            for piece in error_message.message_pieces:
                piece.prompt_metadata["partial_content"] = partial_content

        self._capture_response_metadata(response=response, pieces=error_message.message_pieces)

        return error_message

    def _extract_partial_content(self, response: Any) -> str | None:
        """
        Extract any partial content the model generated before the content filter triggered.

        Response formats should implement this behavior in an ``OpenAIResponseAdapter`` and assign
        it to ``_response_adapter``. Override this hook only for target-specific behavior that does
        not belong to a reusable response format.

        Args:
            response: The response object from OpenAI SDK.

        Returns:
            The partial text content, or None if no content was generated.
        """
        return self._response_adapter.extract_partial_content(response=response)

    def _capture_response_metadata(self, *, response: Any, pieces: list[MessagePiece]) -> None:
        """
        Record provider-reported response metadata (token usage, stop reason) onto the pieces.

        Response formats should implement this behavior in an ``OpenAIResponseAdapter`` and assign
        it to ``_response_adapter``. Override this hook only for target-specific behavior that does
        not belong to a reusable response format.

        Subclasses call this on their success path and the base class calls it on the
        content-filter path, so a single override covers both. A filtered response still reports
        the tokens it consumed, which would otherwise be lost precisely where a red teamer most
        wants to see it.

        Args:
            response: The response object from OpenAI SDK. May be a synthetic stand-in that carries
                no usage or completion data, so implementations must tolerate missing attributes.
            pieces (list[MessagePiece]): The constructed response pieces.
        """
        self._response_adapter.capture_metadata(response=response, pieces=pieces)

    def _validate_response(self, *, response: Any, request: MessagePiece) -> None:
        """
        Validate the response, raising if it is invalid.

        Response formats should implement this behavior in an ``OpenAIResponseAdapter`` and assign
        it to ``_response_adapter``. Override this hook only for target-specific behavior that does
        not belong to a reusable response format. Validation only inspects the response; constructing
        the resulting Message is the responsibility of ``_construct_message_from_response_async``.

        Args:
            response: The response object from OpenAI SDK.
            request: The original request MessagePiece.

        Raises:
            Various exceptions for validation failures.
        """
        self._response_adapter.validate(response=response, is_truncated=self._is_truncated_response(response))

    def _is_truncated_response(self, response: Any) -> bool:
        """
        Return True if the response was cut off by the output-token limit.

        Every API shape signals truncation differently (Chat Completions
        ``finish_reason == "length"``, Responses ``status == "incomplete"`` with
        ``reason == "max_output_tokens"``). Response formats should implement this behavior in an
        ``OpenAIResponseAdapter`` and assign it to ``_response_adapter``. Override this hook only
        for target-specific behavior that does not belong to a reusable response format. A truncated
        response is valid but incomplete: ``_validate_response`` warns instead of raising, and
        ``_construct_message_from_response_async`` preserves whatever the model produced.

        Args:
            response: The response object from OpenAI SDK.

        Returns:
            bool: True if the response was truncated at the token limit, False otherwise.
        """
        return self._response_adapter.is_truncated(response=response)

    @abstractmethod
    def _set_openai_env_configuration_vars(self) -> None:
        """
        Set deployment_environment_variable, endpoint_environment_variable,
        and api_key_environment_variable which are read from .env file. Also set
        auth_mode_environment_variable to let the environment choose how the target authenticates.
        """
        raise NotImplementedError

    def _warn_url_with_api_path(
        self, *, endpoint_url: str, api_path: str, provider_examples: dict[str, str] | None = None
    ) -> None:
        """
        Warn if URL includes API-specific path that should be handled by the SDK.

        Args:
            endpoint_url: The endpoint URL to check.
            api_path: The API path to check for (e.g., "/chat/completions", "/responses").
            provider_examples: Optional dict mapping provider patterns to example base URLs.
        """
        if api_path in endpoint_url:
            parsed = urlparse(endpoint_url)
            base_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path.replace(api_path, '')}"

            message = (
                f"URL includes API path '{api_path}' which the OpenAI SDK handles automatically. "
                f"Current URL: {endpoint_url}. "
                f"Recommended: Remove '{api_path}' from the URL. "
            )

            # Add provider-specific guidance
            if provider_examples:
                for pattern, example in provider_examples.items():
                    if pattern in endpoint_url:
                        message += f"Example: {example}. "
                        break
            else:
                message += f"Suggested: {base_url}. "

            logger.warning(message)

    def _warn_url_with_query_params(self, endpoint_url: str) -> None:
        """
        Warn if URL includes query parameters like api-version.

        Args:
            endpoint_url: The endpoint URL to check.
        """
        parsed = urlparse(endpoint_url)
        if parsed.query:
            base_url = f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
            logger.warning(
                f"URL includes query parameters '{parsed.query}' which should be removed. "
                f"Current URL: {endpoint_url}. "
                f"Recommended: {base_url}"
            )

    def _warn_if_irregular_endpoint(self, expected_url_regex: list[str]) -> None:
        """
        Validate that the endpoint URL ends with one of the expected routes for this OpenAI target.

        Args:
            expected_url_regex: Expected regex pattern(s) for this target. Should be a list of regex strings.

        Prints a warning if the endpoint doesn't match any of the expected routes.
        This validation helps ensure the endpoint is configured correctly for the specific API.
        """
        if not self._endpoint or not expected_url_regex:
            return

        # Use urllib to extract the path part and normalize it
        parsed_url = urlparse(self._endpoint)
        normalized_route = parsed_url.path.lower().rstrip("/")

        # Check if the endpoint matches any of the expected regex patterns
        for regex_pattern in expected_url_regex:
            if re.search(regex_pattern, normalized_route):
                return

        # No matches found, log warning
        if len(expected_url_regex) == 1:
            # Convert regex back to human-readable format for the warning
            pattern_str = expected_url_regex[0].replace(r"[^/]+", "*").replace("$", "")
            expected_routes_str = pattern_str
        else:
            # Convert all regex patterns to human-readable format
            readable_patterns = [p.replace(r"[^/]+", "*").replace("$", "") for p in expected_url_regex]
            expected_routes_str = f"one of: {', '.join(readable_patterns)}"

        logger.warning(
            f"The provided endpoint URL {parsed_url} does not match any of the expected formats: {expected_routes_str}."
            f"This may be intentional, especially if you are using an endpoint other than Azure or OpenAI."
            f"For more details and guidance, please see the .env_example file in the repository."
        )

    def is_json_response_supported(self) -> bool:
        """
        Determine if JSON response format is supported by the target.

        Returns:
            bool: True if JSON response is supported, False otherwise.
        """
        return self.capabilities.supports_json_output
