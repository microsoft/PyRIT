# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Private construction, reconstruction, lifetime, and provenance regressions."""

import asyncio
import importlib.abc
import importlib.util
import sys
import threading
import uuid
from collections.abc import Iterator, Sequence
from importlib.machinery import ModuleSpec
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient
from openai import BadRequestError
from openai.resources.chat.completions import AsyncCompletions
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from pyrit.backend.authentication_policy import AuthenticationPolicy
from pyrit.backend.mappers import target_object_to_instance
from pyrit.backend.models import (
    ConverterPreviewRequest,
    CreateAttackRequest,
    CreateConversationRequest,
    CreateConverterRequest,
    CreateScorerRequest,
    CreateTargetRequest,
    MessagePieceRequest,
    MessageRequest,
)
from pyrit.backend.models.attacks import (
    SaveConversationRequest,
)
from pyrit.backend.models.message_sends import MessageSendFailureStage, MessageSendRequest, MessageSendState
from pyrit.backend.routes import converters, scorers, targets
from pyrit.backend.services import (
    AttackService,
    ConverterService,
    TargetService,
    get_converter_service,
    get_target_service,
)
from pyrit.backend.services.component_lifecycle import construct_component_async, release_component_async
from pyrit.backend.services.manual_send_scheduler import ManualSendScheduler
from pyrit.backend.services.message_send_service import MessageSendService, resolve_applied_converter_identifiers
from pyrit.backend.services.scorer_service import ScorerService, get_scorer_service
from pyrit.common import forward_init_parameters, reset_default_values, set_default_value
from pyrit.converter import (
    CaesarConverter,
    Converter,
    ConverterResult,
    LLMGenericTextConverter,
    PuzzledConverter,
    TranslationConverter,
)
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    CapabilityName,
    JSONValue,
    Operation,
    PromptDataType,
    RequestGenerationConfig,
    RequestGenerationInfo,
)
from pyrit.models.component_spec import SourceInstanceSpec, TargetBinding
from pyrit.prompt_target import (
    ClaudeChatTarget,
    HuggingFaceChatTarget,
    LiteLLMChatTarget,
    OpenAIChatTarget,
    OpenAICompletionTarget,
    OpenAIResponseTarget,
    PromptTarget,
    RoundRobinTarget,
)
from pyrit.prompt_target.common.utils import _get_rate_limit_lock
from pyrit.registry import ConverterRegistry, ScorerRegistry, TargetRegistry
from unit.async_utils import TEST_WATCHDOG_SECONDS, drain_tasks_async, wait_for_event_async
from unit.backend.mocks import _settle_send_async
from unit.mocks import openai_chat_response_json_dict
from unit.prompt_target.target.test_litellm_chat_target import _make_litellm_stub


@pytest.fixture(autouse=True)
def isolated_registries() -> Iterator[None]:
    for registry in (TargetRegistry, ConverterRegistry, ScorerRegistry):
        registry.reset_registry_singleton()
    for factory in (get_target_service, get_converter_service, get_scorer_service):
        factory.cache_clear()
    yield
    for factory in (get_target_service, get_converter_service, get_scorer_service):
        factory.cache_clear()
    for registry in (TargetRegistry, ConverterRegistry, ScorerRegistry):
        registry.reset_registry_singleton()


@pytest.fixture
def litellm_sdk() -> Iterator[None]:
    sdk, exceptions = _make_litellm_stub()
    with patch.dict(sys.modules, {"litellm": sdk, "litellm.exceptions": exceptions}):
        yield


def source_target() -> OpenAIChatTarget:
    return OpenAIChatTarget(
        endpoint="https://example.test/v1",
        model_name="test",
        api_key="test-only-key",
        temperature=0.2,
        extra_body_parameters={"example": "preserved"},
        max_requests_per_minute=30,
    )


class _MutableConverter(Converter):
    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    def __init__(self, *, settings: dict[str, list[str]]) -> None:
        super().__init__()
        self.settings = settings
        self.settings["values"].append("constructed")

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        return ConverterResult(output_text=prompt, output_type=input_type)


class _ForwardedConverter(LLMGenericTextConverter):
    @forward_init_parameters
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class _TorchStandIn(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Stand in for torch, noting the thread that first imports it and the one that first checks for CUDA."""

    def __init__(self) -> None:
        self.first_threads: dict[str, threading.Thread] = {}

    def find_spec(
        self, fullname: str, path: Sequence[str] | None, target: ModuleType | None = None
    ) -> ModuleSpec | None:
        return importlib.util.spec_from_loader(fullname, self) if fullname == "torch" else None

    def exec_module(self, module: ModuleType) -> None:
        self.first_threads.setdefault("import", threading.current_thread())
        module.cuda = SimpleNamespace(is_available=self._is_available)  # type: ignore[attr-defined]

    def _is_available(self) -> bool:
        self.first_threads.setdefault("cuda", threading.current_thread())
        return True


@pytest.mark.usefixtures("patch_central_database")
class TestTemporaryComponents:
    @pytest.mark.parametrize("register", [True, False])
    async def test_hugging_face_construction_uses_request_loop_async(self, register: bool) -> None:
        request_loop = asyncio.get_running_loop()
        constructed: list[HuggingFaceChatTarget] = []
        registry = TargetRegistry.get_registry_singleton()
        factory = registry.create_instance_async

        async def create(**kwargs: Any) -> HuggingFaceChatTarget:
            target = await factory(**kwargs)
            assert isinstance(target, HuggingFaceChatTarget)
            constructed.append(target)
            return target

        with (
            patch.dict("sys.modules", {"torch": ModuleType("torch")}),
            patch.object(HuggingFaceChatTarget, "load_model_and_tokenizer_async", new_callable=AsyncMock) as load,
            patch.object(registry, "create_instance_async", side_effect=create),
        ):
            response = await TargetService().create_target_async(
                request=CreateTargetRequest(
                    name="local-model" if register else None,
                    type="HuggingFaceChatTarget",
                    register=register,
                    params={"model_path": "test-model", "use_cuda": False, "hf_access_token": "test-only-token"},
                )
            )
            [target] = constructed
            await target.load_model_and_tokenizer_task
            assert target.load_model_and_tokenizer_task.get_loop() is request_loop
            load.assert_awaited_once()
            assert response.identifier.class_name == "HuggingFaceChatTarget"
            assert registry.instances.get_names() == (["local-model"] if register else [])

    @pytest.mark.parametrize(
        ("use_cuda", "steps"), [(False, ["import"]), ("false", ["import"]), (True, ["cuda", "import"])]
    )
    async def test_hugging_face_imports_torch_off_the_request_loop_async(
        self, use_cuda: bool | str, steps: list[str]
    ) -> None:
        torch = _TorchStandIn()
        with (
            patch.dict("sys.modules"),
            patch.object(sys, "meta_path", [torch, *sys.meta_path]),
            patch.object(HuggingFaceChatTarget, "load_model_and_tokenizer_async", new_callable=AsyncMock),
        ):
            sys.modules.pop("torch", None)
            await TargetService().create_target_async(
                request=CreateTargetRequest(
                    name="local-model",
                    type="HuggingFaceChatTarget",
                    params={"model_path": "test-model", "use_cuda": use_cuda, "hf_access_token": "test-only-token"},
                )
            )
            target = TargetRegistry.get_registry_singleton().instances.get("local-model")
            assert isinstance(target, HuggingFaceChatTarget)
            await target.load_model_and_tokenizer_task

        assert sorted(torch.first_threads) == steps
        assert threading.current_thread() not in torch.first_threads.values()
        assert target.load_model_and_tokenizer_task.get_loop() is asyncio.get_running_loop()

    async def test_hugging_face_without_torch_reports_the_constructor_error_async(self) -> None:
        with patch.dict("sys.modules", {"torch": None}), pytest.raises(RuntimeError, match="Could not import torch"):
            await TargetService().create_target_async(
                request=CreateTargetRequest(
                    name="local-model",
                    type="HuggingFaceChatTarget",
                    params={"model_path": "test-model", "use_cuda": True, "hf_access_token": "test-only-token"},
                )
            )

        assert TargetRegistry.get_registry_singleton().instances.get_names() == []

    async def test_hugging_face_use_cuda_that_is_not_a_boolean_is_refused_without_a_cuda_check_async(self) -> None:
        torch = _TorchStandIn()
        with (
            patch.dict("sys.modules"),
            patch.object(sys, "meta_path", [torch, *sys.meta_path]),
            pytest.raises(ValueError, match="expects bool"),
        ):
            sys.modules.pop("torch", None)
            await TargetService().create_target_async(
                request=CreateTargetRequest(
                    name="local-model",
                    type="HuggingFaceChatTarget",
                    params={"model_path": "test-model", "use_cuda": "maybe", "hf_access_token": "test-only-token"},
                )
            )

        assert "cuda" not in torch.first_threads

    @pytest.mark.parametrize("register", [None, True, False])
    @pytest.mark.parametrize(
        ("router", "path", "payload", "registry"),
        [
            (
                targets.router,
                "/api/targets",
                {
                    "type": "OpenAIChatTarget",
                    "params": {"endpoint": "https://example.test/v1", "model_name": "test", "api_key": "test-only-key"},
                },
                TargetRegistry,
            ),
            (
                converters.router,
                "/api/converters",
                {
                    "type": "CaesarConverter",
                    "params": {"caesar_offset": 3},
                },
                ConverterRegistry,
            ),
            (
                scorers.router,
                "/api/scorers",
                {
                    "type": "SubStringScorer",
                    "params": {"substring": "example"},
                },
                ScorerRegistry,
            ),
        ],
    )
    def test_rest_build_registration_contract(
        self,
        *,
        router: APIRouter,
        path: str,
        payload: dict[str, JSONValue],
        registry: type[TargetRegistry] | type[ConverterRegistry] | type[ScorerRegistry],
        register: bool | None,
    ) -> None:
        app = FastAPI()
        app.state.authentication_policy = AuthenticationPolicy(mode="local")
        app.include_router(router, prefix="/api")
        payload = dict(payload)
        if register is not None:
            payload["register"] = register
        if register is not False:
            payload["name"] = "created"
        with TestClient(app) as client:
            response = client.post(path, json=payload)
            schema = client.get("/openapi.json").json()
        assert response.status_code == 201, response.text
        assert "identifier" in response.json()
        handles = {"converter_id", "target_registry_name", "scorer_registry_name"} & response.json().keys()
        if register is False:
            assert not handles
        else:
            assert len(handles) == 1
            assert response.json()[handles.pop()] == "created"
        assert "test-only-key" not in response.text
        assert registry.get_registry_singleton().instances.get_names() == ([] if register is False else ["created"])
        request_schema = schema["paths"][path]["post"]["requestBody"]["content"]["application/json"]["schema"]["$ref"]
        properties = schema["components"]["schemas"][request_schema.rsplit("/", 1)[-1]]["properties"]
        assert properties["register"]["default"] is True
        assert "register_instance" not in properties

    @pytest.mark.parametrize("register", [True, False])
    @pytest.mark.parametrize(
        ("router", "path", "type_name", "params", "missing", "registry"),
        [
            (converters.router, "/api/converters", "CaesarConverter", {}, "caesar_offset", ConverterRegistry),
            (scorers.router, "/api/scorers", "SubStringScorer", {}, "substring", ScorerRegistry),
            # An empty target reference is treated as omitted.
            (scorers.router, "/api/scorers", "HarmBenchScorer", {"chat_target": ""}, "chat_target", ScorerRegistry),
        ],
    )
    def test_rest_build_reports_a_missing_required_parameter(
        self,
        *,
        router: APIRouter,
        path: str,
        type_name: str,
        params: dict[str, JSONValue],
        missing: str,
        registry: type[ConverterRegistry] | type[ScorerRegistry],
        register: bool,
    ) -> None:
        app = FastAPI()
        app.state.authentication_policy = AuthenticationPolicy(mode="local")
        app.include_router(router, prefix="/api")
        payload: dict[str, JSONValue] = {"type": type_name, "params": params, "register": register}
        if register:
            payload["name"] = "created"
        with TestClient(app) as client:
            response = client.post(path, json=payload)
        assert response.status_code == 400, response.text
        assert response.json()["detail"] == f"'{type_name}' is missing required parameter(s): {missing}"
        assert registry.get_registry_singleton().instances.get_names() == []

    async def test_temperature_reconstruction_is_private_and_preserves_auth_async(self) -> None:
        source = source_target()
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(source, name="source")
        original = source.get_identifier()
        service = TargetService()
        spec = SourceInstanceSpec(source_name="source", source_hash=original.hash, params={"temperature": 1.5})
        with (
            patch.object(service, "_enforce_code_execution_permission_async", new_callable=AsyncMock) as permission,
            patch.object(
                service, "_enforce_server_credential_permission", wraps=service._enforce_server_credential_permission
            ) as credential_permission,
        ):
            built = await service.create_target_async(
                request=CreateTargetRequest(
                    type="OpenAIChatTarget",
                    register=False,
                    source=spec,
                )
            )
        permission.assert_awaited_once()
        assert permission.call_args.kwargs["params"]["temperature"] == 1.5
        assert permission.call_args.kwargs["params"]["api_key"] == "test-only-key"
        assert permission.call_args.kwargs["is_admin"] is False
        credential_permission.assert_called_once()
        assert credential_permission.call_args.kwargs == permission.call_args.kwargs
        assert built.identifier.temperature == 1.5
        binding = TargetBinding(
            source_name="source",
            source_hash=original.hash,
            temperature=1.5,
            effective_hash=built.identifier.hash,
        )
        restored = await TargetService().resolve_binding_async(TargetBinding.from_metadata(binding.to_metadata()))
        try:
            assert restored is not source
            assert restored.get_identifier().hash == built.identifier.hash
            assert restored.get_reconstruction_parameters()["api_key"] == "test-only-key"
            assert restored._extra_body_parameters == {"example": "preserved"}
            assert restored._rate_limit_source is source
            assert _get_rate_limit_lock(restored) is _get_rate_limit_lock(source)
            assert not source._client.is_closed()
            assert source.get_identifier() is original
            assert source._temperature == 0.2
            assert registry.instances.get_names() == ["source"]
            assert "test-only-key" not in str(binding.to_metadata())
        finally:
            await restored.cleanup_target_async()
            await source.cleanup_target_async()

    async def test_identity_source_reuses_resolved_token_provider_async(self) -> None:
        provider = AsyncMock(return_value="test-token")
        with patch("pyrit.auth.openai_auth.get_azure_openai_auth", return_value=provider):
            source = OpenAIChatTarget(
                endpoint="https://example.openai.azure.com",
                model_name="test",
                auth_mode="identity",
            )
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(source, name="source")
        try:
            with patch(
                "pyrit.auth.openai_auth.get_azure_openai_auth",
                side_effect=AssertionError("Must reuse the source provider"),
            ):
                private = await TargetService().build_from_source_async(
                    SourceInstanceSpec(
                        source_name="source", source_hash=source.get_identifier().hash, params={"temperature": 0.8}
                    )
                )
            try:
                assert private._api_key is source._api_key
                assert await private._api_key() == "test-token"
                assert private.get_identifier().temperature == 0.8
            finally:
                await private.cleanup_target_async()
        finally:
            await source.cleanup_target_async()

    @pytest.mark.parametrize("auth_mode", ["none", "identity", "api_key"])
    def test_a_copy_uses_its_sources_auth_mode(self, auth_mode: str) -> None:
        source = SourceInstanceSpec(source_name="source", source_hash="hash", params={})

        with pytest.raises(ValidationError, match="a copy uses its source's auth mode"):
            CreateTargetRequest(type="OpenAIChatTarget", source=source, register=False, auth_mode=auth_mode)

    @pytest.mark.parametrize(
        ("fields", "message"),
        [
            ({}, "source requires register=false"),
            ({"register": False, "params": {"temperature": 0.8}}, "a copy takes its overrides in source.params"),
        ],
    )
    def test_a_copy_is_unregistered_and_takes_overrides_in_its_source(
        self, fields: dict[str, object], message: str
    ) -> None:
        source = SourceInstanceSpec(source_name="source", source_hash="hash", params={})

        with pytest.raises(ValidationError, match=message):
            CreateTargetRequest(type="OpenAIChatTarget", source=source, **fields)

    async def test_no_key_source_stays_no_key_async(self) -> None:
        source = OpenAIChatTarget(endpoint="http://localhost:11434/v1", model_name="llama3", auth_mode="none")
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(source, name="source")
        try:
            with patch.dict(
                "os.environ",
                {"OPENAI_CHAT_KEY": "server-key", "OPENAI_ADDITIONAL_REQUEST_HEADERS": '{"X-Server-Secret": "s"}'},
            ):
                private = await TargetService().build_from_source_async(
                    SourceInstanceSpec(
                        source_name="source", source_hash=source.get_identifier().hash, params={"temperature": 0.8}
                    )
                )
            try:
                assert private._api_key == "not-needed"
                assert private._headers == {}
                assert private.get_identifier().temperature == 0.8
            finally:
                await private.cleanup_target_async()
        finally:
            await source.cleanup_target_async()

    @pytest.mark.parametrize("overrides", [{"api_key": None}, {"headers": None}, {"headers": ""}])
    async def test_no_key_source_copy_cannot_clear_its_key_or_headers_async(self, overrides: dict[str, Any]) -> None:
        source = OpenAIChatTarget(endpoint="http://localhost:11434/v1", model_name="llama3", auth_mode="none")
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        try:
            with pytest.raises(ValueError, match=f"can't set {next(iter(overrides))}"):
                await TargetService().build_from_source_async(
                    SourceInstanceSpec(
                        source_name="source",
                        source_hash=source.get_identifier().hash,
                        params={"temperature": 0.8, **overrides},
                    )
                )
        finally:
            await source.cleanup_target_async()

    async def test_two_temperature_variants_are_isolated_async(self) -> None:
        source = source_target()
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        service = TargetService()
        first, second = await asyncio.gather(
            *[
                service.build_from_source_async(
                    SourceInstanceSpec(
                        source_name="source",
                        source_hash=source.get_identifier().hash,
                        params={"temperature": temperature},
                    )
                )
                for temperature in (0.8, 1.5)
            ]
        )
        try:
            assert first._temperature == 0.8
            assert second._temperature == 1.5
            assert source._temperature == 0.2
            assert first._client is not second._client
            first._extra_body_parameters["example"] = "private"
            assert second._extra_body_parameters == {"example": "preserved"}
            assert source._extra_body_parameters == {"example": "preserved"}
        finally:
            await first.cleanup_target_async()
            await second.cleanup_target_async()
            await source.cleanup_target_async()

    @pytest.mark.parametrize("target_type", ["OpenAIChatTarget", "OpenAICompletionTarget", "OpenAIResponseTarget"])
    async def test_generation_range_declarations_remain_python_only_async(self, target_type: str) -> None:
        with pytest.raises(ValueError, match="generation_ranges.*cannot be set through the API"):
            await TargetService().create_target_async(
                request=CreateTargetRequest(
                    type=target_type,
                    register=False,
                    params={
                        "model_name": "gpt-4o",
                        "endpoint": "https://example.test/v1",
                        "api_key": "test-only-key",
                        "generation_ranges": {"temperature": [0.2, 0.8]},
                    },
                )
            )
        assert not TargetRegistry.get_registry_singleton().instances.get_names()

    @pytest.mark.parametrize(
        "model, supported, maximum", [("gpt-4o", True, 2), ("Mistral-Large-3", True, 1), ("o3", False, 2)]
    )
    @pytest.mark.parametrize("wrapped", [False, True])
    async def test_gui_generation_capabilities_match_target_and_children_async(
        self, *, model: str, supported: bool, maximum: float, wrapped: bool
    ) -> None:
        async with httpx.AsyncClient() as client:
            children = [
                OpenAIChatTarget(
                    model_name=model,
                    endpoint="https://example.test/v1",
                    api_key="test-only-key",
                    httpx_client_kwargs={"http_client": client},
                )
                for _ in range(2 if wrapped else 1)
            ]
            target = RoundRobinTarget(targets=children) if wrapped else children[0]
            descriptor = target_object_to_instance("target", target)
            assert descriptor.capabilities.supports_temperature is supported
            assert descriptor.generation_ranges == {"temperature": (0, maximum)}
            assert descriptor.model_dump(mode="json")["generation_ranges"] == {"temperature": [0, maximum]}
            assert "generation_ranges" not in descriptor.model_dump(mode="json")["capabilities"]
            if descriptor.inner_targets:
                assert all(
                    child.generation_ranges == {"temperature": (0, maximum)} for child in descriptor.inner_targets
                )
            if wrapped:
                children[1].apply_capabilities(
                    capabilities=children[1].capabilities.model_copy(update={"supports_temperature": False})
                )
                assert not target_object_to_instance("target", target).capabilities.supports_temperature

    @pytest.mark.parametrize("register", [False, True])
    @pytest.mark.parametrize("declaration", ["constructor", "inferred"])
    @pytest.mark.parametrize("target_type", [OpenAIChatTarget, OpenAICompletionTarget, OpenAIResponseTarget])
    async def test_source_bounds_survive_reconstruction_and_descriptor_serialization_async(
        self,
        *,
        register: bool,
        declaration: str,
        target_type: type[OpenAIChatTarget | OpenAICompletionTarget | OpenAIResponseTarget],
    ) -> None:
        source = target_type(
            model_name="gpt-4o",
            endpoint="https://example.test/v1",
            api_key="test-only-key",
            generation_ranges={"temperature": (0.2, 0.8)} if declaration == "constructor" else None,
        )
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(source, name="source")
        copied: PromptTarget | None = None
        try:
            explicit = None if declaration == "inferred" else (0.2, 0.8)
            assert registry.get_reconstruction_parameters(source)["generation_ranges"] == (
                {"temperature": explicit} if explicit is not None else {}
            )
            service = TargetService()
            spec = SourceInstanceSpec(source_name="source", source_hash=source.get_identifier().hash, params={})
            if register:
                copied = await service.build_from_source_async(spec)
                registry.instances.register(copied, name="copy")
                descriptor = await service.get_target_async(target_registry_name="copy")
                assert descriptor is not None
            else:
                descriptor = await service.create_target_async(
                    request=CreateTargetRequest(type=target_type.__name__, register=False, source=spec)
                )
            expected = explicit or (0, 2)
            assert descriptor.generation_ranges == {"temperature": expected}
            assert descriptor.model_dump(mode="json")["generation_ranges"] == {"temperature": list(expected)}
            assert "generation_ranges" not in descriptor.model_dump(mode="json")["capabilities"]
            assert type(descriptor).model_validate_json(descriptor.model_dump_json()) == descriptor
            assert not source._client.is_closed()
            if copied is not None:
                assert isinstance(copied, target_type)
                copied.set_model_name(model_name="Mistral-Large-3")
                assert copied.generation_range(capability=CapabilityName.TEMPERATURE) == (explicit or (0, 1))
        finally:
            if copied is not None:
                await copied.cleanup_target_async()
            await source.cleanup_target_async()

    @pytest.mark.parametrize("client_setting", ["default", "none", "custom"])
    @pytest.mark.parametrize("target_type", [OpenAIChatTarget, OpenAICompletionTarget, OpenAIResponseTarget])
    async def test_runtime_temperature_is_independent_of_reconstruction_async(
        self,
        *,
        client_setting: str,
        target_type: type[OpenAIChatTarget | OpenAICompletionTarget | OpenAIResponseTarget],
    ) -> None:
        async with httpx.AsyncClient() as client:
            client_kwargs: dict[str, Any] = {}
            if client_setting != "default":
                client_kwargs["http_client"] = client if client_setting == "custom" else None
            source = target_type(
                endpoint="https://example.test/v1",
                model_name="gpt-4o",
                api_key="test-only-key",
                httpx_client_kwargs=client_kwargs,
            )
            try:
                descriptor = target_object_to_instance("source", source)
                assert descriptor.capabilities.supports_temperature
                schema = type(descriptor).model_json_schema()
                assert (
                    not {
                        "reconstructable",
                        "reconstruction_error",
                        "supports_temperature_override",
                    }
                    & descriptor.model_dump().keys()
                )
                assert (
                    not {
                        "reconstructable",
                        "reconstruction_error",
                        "supports_temperature_override",
                    }
                    & schema["$defs"]["TargetInstance"]["properties"].keys()
                )
                registry = TargetRegistry.get_registry_singleton()
                if client_setting == "custom":
                    with pytest.raises(ValueError, match="custom HTTP client"):
                        registry.get_reconstruction_parameters(source)
                    assert not client.is_closed
                else:
                    assert registry.get_reconstruction_parameters(source)["model_name"] == "gpt-4o"
            finally:
                await source.cleanup_target_async()

    async def test_effective_hash_mismatch_releases_only_the_private_target_async(self) -> None:
        source = source_target()
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(source, name="source")
        private = registry.recreate_instance(source=source, params={"temperature": 0.8})
        spec = SourceInstanceSpec(
            source_name="source",
            source_hash=source.get_identifier().hash,
            params={"temperature": 0.8},
            effective_hash="changed",
        )
        try:
            with patch.object(registry, "recreate_instance", return_value=private):
                with pytest.raises(ValueError, match="cannot be reconstructed"):
                    await TargetService().build_from_source_async(spec)
            assert private._client.is_closed()
            assert not source._client.is_closed()
        finally:
            await private.cleanup_target_async()
            await source.cleanup_target_async()

    def test_constructor_inputs_are_copied_and_custom_alias_is_resolved(self) -> None:
        source = _MutableConverter(settings={"values": ["source"]})
        registry = ConverterRegistry.get_registry_singleton()
        registry.register_class(_MutableConverter, name="custom")
        derived = registry.recreate_instance(source=source, params={})
        assert source.settings == {"values": ["source", "constructed"]}
        assert derived.settings == source.settings
        derived.settings["values"].append("derived")
        assert source.settings == {"values": ["source", "constructed"]}

    async def test_resolved_default_target_is_retained_async(self) -> None:
        source = source_target()
        replacement = source_target()
        try:
            set_default_value(class_type=LLMGenericTextConverter, parameter_name="converter_target", value=source)
            converter = LLMGenericTextConverter()
            set_default_value(class_type=LLMGenericTextConverter, parameter_name="converter_target", value=replacement)
            rebuilt = ConverterRegistry.get_registry_singleton().recreate_instance(source=converter, params={})
            assert rebuilt._converter_target is source
        finally:
            reset_default_values()
            await source.cleanup_target_async()
            await replacement.cleanup_target_async()

    async def test_clearing_an_optional_target_resets_it_async(self) -> None:
        target = source_target()
        try:
            source = PuzzledConverter(converter_target=target)

            rebuilt = ConverterRegistry.get_registry_singleton().recreate_instance(
                source=source, params={"converter_target": ""}, external_input=True
            )

            assert rebuilt._converter_target is None
            assert source._converter_target is target
        finally:
            await target.cleanup_target_async()

    async def test_clearing_a_defaulted_target_uses_the_current_default_async(self) -> None:
        target = source_target()
        replacement = source_target()
        try:
            set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=target)
            source = TranslationConverter(language="Spanish")
            set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=replacement)

            rebuilt = ConverterRegistry.get_registry_singleton().recreate_instance(
                source=source, params={"converter_target": ""}, external_input=True
            )

            assert rebuilt.converter_target is replacement
            assert source.converter_target is target
        finally:
            reset_default_values()
            await target.cleanup_target_async()
            await replacement.cleanup_target_async()

    async def test_translation_reconstruction_uses_only_its_declared_inputs_async(self) -> None:
        target = source_target()
        replacement = source_target()
        try:
            set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=target)
            source = TranslationConverter(language="Spanish", max_retries=7)
            identifier = source.get_identifier()
            set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=replacement)
            registry = ConverterRegistry.get_registry_singleton()
            inputs = registry.get_reconstruction_parameters(source)
            assert inputs["converter_target"] is target
            assert "system_prompt_template" not in inputs
            rebuilt = registry.recreate_instance(source=source, params={"language": "French", "max_retries": "4"})
            assert rebuilt.language == "french"
            assert rebuilt._prompt_kwargs["language"] == "french"
            assert rebuilt.converter_target is target
            assert rebuilt._max_retry_attempts == 4
            assert source.language == "spanish"
            assert source._max_retry_attempts == 7
            assert source.get_identifier() is identifier
        finally:
            reset_default_values()
            await target.cleanup_target_async()
            await replacement.cleanup_target_async()

    async def test_forwarded_constructor_reconstruction_retains_parent_defaults_async(self) -> None:
        target = source_target()
        replacement = source_target()
        try:
            set_default_value(class_type=LLMGenericTextConverter, parameter_name="converter_target", value=target)
            source = _ForwardedConverter()
            set_default_value(class_type=LLMGenericTextConverter, parameter_name="converter_target", value=replacement)
            registry = ConverterRegistry.get_registry_singleton()
            registry.register_class(_ForwardedConverter, name="forwarded")
            rebuilt = registry.recreate_instance(source=source, params={"max_retry_attempts": "5"})
            assert rebuilt._converter_target is target
            assert rebuilt._max_retry_attempts == 5
        finally:
            reset_default_values()
            await target.cleanup_target_async()
            await replacement.cleanup_target_async()

    async def test_opaque_constructor_inputs_are_not_silently_discarded_async(self) -> None:
        target = source_target()
        try:
            converter = LLMGenericTextConverter(converter_target=target, language="French")
            with pytest.raises(ValueError, match="undeclared constructor inputs: language"):
                ConverterRegistry.get_registry_singleton().recreate_instance(source=converter, params={})
        finally:
            await target.cleanup_target_async()

    async def test_target_reconstruction_rejects_undeclared_inputs_async(self) -> None:
        target = source_target()
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(target, name="source")
        try:
            with patch.dict(target._reconstruction_parameters, {"opaque_setting": "preserve"}):
                descriptor = await TargetService().get_target_async(target_registry_name="source")
                assert descriptor is not None
                assert descriptor.identifier.hash == target.get_identifier().hash
                with pytest.raises(ValueError, match="undeclared constructor inputs: opaque_setting"):
                    registry.recreate_instance(source=target, params={})
        finally:
            await target.cleanup_target_async()

    @pytest.mark.timeout(3 * TEST_WATCHDOG_SECONDS)
    async def test_cancelled_thread_build_releases_component_async(self) -> None:
        loop = asyncio.get_running_loop()
        started = asyncio.Event()
        finish = threading.Event()
        component = source_target()
        cleanup = AsyncMock()

        def build() -> OpenAIChatTarget:
            loop.call_soon_threadsafe(started.set)
            finish.wait()
            return component

        try:
            with patch.object(component, "cleanup_target_async", cleanup):
                task = asyncio.create_task(construct_component_async(build))
                try:
                    await wait_for_event_async(event=started, tasks=[task])
                    if task.done():
                        task.result()
                        pytest.fail("Construction completed before the worker was released")
                    task.cancel()
                    finish.set()
                    with pytest.raises(asyncio.CancelledError):
                        await task
                    cleanup.assert_awaited_once()
                finally:
                    finish.set()
                    if not task.done():
                        task.cancel()
                    await drain_tasks_async(task)
        finally:
            await component.cleanup_target_async()

    @pytest.mark.timeout(3 * TEST_WATCHDOG_SECONDS)
    @pytest.mark.parametrize(
        ("failure", "cancel_during_drain"),
        [
            (AssertionError, False),
            (TimeoutError, False),
            (asyncio.CancelledError, False),
            (asyncio.CancelledError, True),
        ],
    )
    async def test_thread_build_drains_worker_on_early_failure_async(
        self, *, failure: type[BaseException], cancel_during_drain: bool
    ) -> None:
        observe = wait_for_event_async
        drain = drain_tasks_async
        component = source_target()
        pending = asyncio.all_tasks()

        async def fail_after_readiness_async(*, event: asyncio.Event, tasks: list[asyncio.Task[Any]]) -> None:
            await observe(event=event, tasks=tasks)
            raise failure("injected failure after worker readiness")

        async def interrupt_drain_async(*tasks: asyncio.Task[OpenAIChatTarget]) -> None:
            if cancel_during_drain:
                task = asyncio.current_task()
                assert task is not None
                asyncio.get_running_loop().call_soon(task.cancel, "cleanup cancellation")
            await drain(*tasks)

        with (
            patch(f"{__name__}.source_target", return_value=component),
            patch(f"{__name__}.wait_for_event_async", side_effect=fail_after_readiness_async),
            patch(f"{__name__}.drain_tasks_async", side_effect=interrupt_drain_async),
        ):
            with pytest.raises(failure, match="injected failure"):
                await self.test_cancelled_thread_build_releases_component_async()

        assert component._client.is_closed()
        assert asyncio.all_tasks() == pending

    @pytest.mark.timeout(3 * TEST_WATCHDOG_SECONDS)
    async def test_thread_build_reports_failure_before_readiness_async(self) -> None:
        component = source_target()
        pending = asyncio.all_tasks()
        failure = RuntimeError("construction failed before readiness")
        to_thread = asyncio.to_thread

        def fail_build() -> None:
            raise failure

        async def fail_to_thread_async(*_args: Any, **_kwargs: Any) -> None:
            await to_thread(fail_build)

        with (
            patch(f"{__name__}.source_target", return_value=component),
            patch.object(asyncio, "to_thread", side_effect=fail_to_thread_async),
        ):
            with pytest.raises(RuntimeError, match="construction failed before readiness") as error:
                await self.test_cancelled_thread_build_releases_component_async()
        assert error.value is failure
        assert component._client.is_closed()
        assert asyncio.all_tasks() == pending

    async def test_attack_binding_persists_and_same_attack_is_immutable_async(
        self, sqlite_instance: SQLiteMemory
    ) -> None:
        source = source_target()
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        built = await TargetService().build_from_source_async(
            SourceInstanceSpec(
                source_name="source",
                source_hash=source.get_identifier().hash,
                params={"temperature": 0.8},
            )
        )
        binding = TargetBinding(
            source_name="source",
            source_hash=source.get_identifier().hash,
            temperature=0.8,
            effective_hash=built.get_identifier().hash,
        )
        await built.cleanup_target_async()
        sender = MessageSendService(scheduler=ManualSendScheduler())
        service = AttackService(message_send_service=sender)
        try:
            created = await service.create_attack_async(
                request=CreateAttackRequest(
                    target_registry_name="source",
                    target_binding=binding,
                    system_prompt="Test setup",
                )
            )
            [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[created.attack_result_id])
            assert TargetBinding.from_metadata(stored.metadata) == binding
            detail = await AttackService().get_attack_async(attack_result_id=created.attack_result_id)
            assert detail.target.binding == binding
            assert detail.target.identifier_hash == binding.effective_hash
            request = SaveConversationRequest(
                save_id=uuid.uuid4(),
                destination="same_attack",
                attack_result_id=created.attack_result_id,
                target_registry_name="source",
                target_binding=binding,
                messages=[MessageRequest(role="user", pieces=[MessagePieceRequest(original_value="test")])],
            )
            saved = await service.save_conversation_async(request=request)
            with patch(
                "pyrit.backend.services.attack_service.release_component_async", wraps=release_component_async
            ) as release:
                branch = await service.create_related_conversation_async(
                    attack_result_id=created.attack_result_id,
                    request=CreateConversationRequest(
                        source_conversation_id=saved.messages.conversation_id,
                        cutoff_index=0,
                    ),
                )
            assert branch is not None
            release.assert_awaited_once()
            private = release.await_args.args[0]
            assert private.get_identifier().hash == binding.effective_hash
            assert private._client.is_closed()
            assert not source._client.is_closed()
            request.target_binding = binding.model_copy(update={"temperature": 1.2})
            request.save_id = uuid.uuid4()
            with pytest.raises(ValueError, match="keep its temperature"):
                await service.save_conversation_async(request=request)
        finally:
            await sender.shutdown_async()
            await source.cleanup_target_async()

    @pytest.mark.parametrize("register", [False, True])
    async def test_reconstruction_rejects_wrong_type_unknown_override_and_effective_hash_async(
        self, register: bool
    ) -> None:
        source = CaesarConverter(caesar_offset=1)
        ConverterRegistry.get_registry_singleton().instances.register(source, name="source")
        spec = SourceInstanceSpec(
            source_name="source",
            source_hash=source.get_identifier().hash,
            params={"unknown": True},
        )
        service = ConverterService()
        try:
            with pytest.raises(ValueError, match="Unknown constructor parameters"):
                await service.create_converter_async(
                    request=CreateConverterRequest(
                        type="CaesarConverter",
                        source=spec,
                        register=register,
                        name="saved" if register else None,
                    )
                )
            with pytest.raises(ValueError, match="type does not match"):
                await service.create_converter_async(
                    request=CreateConverterRequest(
                        type="Base64Converter",
                        source=spec,
                        register=register,
                        name="saved" if register else None,
                    )
                )
            spec.params = {}
            spec.effective_hash = "different"
            with pytest.raises(ValueError, match="configuration has changed"):
                await service.create_converter_async(
                    request=CreateConverterRequest(
                        type="CaesarConverter",
                        source=spec,
                        register=register,
                        name="saved" if register else None,
                    )
                )
        finally:
            await service.close_async()

    async def test_missing_changed_and_renamed_sources_async(self) -> None:
        source = source_target()
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(source, name="source")
        spec = SourceInstanceSpec(
            source_name="source",
            source_hash=source.get_identifier().hash,
            params={"temperature": 0.8},
        )
        registry.instances.unregister("source")
        with pytest.raises(ValueError, match="missing or ambiguous"):
            await TargetService().build_from_source_async(spec)
        registry.instances.register(source, name="renamed")
        restored = await TargetService().build_from_source_async(spec)
        await restored.cleanup_target_async()
        changed = OpenAIChatTarget(
            endpoint="https://example.test/v1",
            model_name="different",
            api_key="test-only-key",
        )
        registry.instances.register(changed, name="source")
        with pytest.raises(ValueError, match="changed"):
            await TargetService().build_from_source_async(spec)
        await changed.cleanup_target_async()
        await source.cleanup_target_async()

    async def test_source_overrides_keep_external_input_validation_async(self) -> None:
        source = source_target()
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        try:
            with pytest.raises(ValueError, match="cannot be set through the API"):
                await TargetService().build_from_source_async(
                    SourceInstanceSpec(
                        source_name="source",
                        source_hash=source.get_identifier().hash,
                        params={"httpx_client_kwargs": {"timeout": 5}},
                    )
                )
        finally:
            await source.cleanup_target_async()

    @pytest.mark.parametrize(
        "params",
        [
            {"endpoint": "https://other.test/v1"},
            {"endpoint": "https://example.test/v1"},
            {"api_key": "other-key"},
            {"auth_mode": "identity"},
            {"headers": '{"X-Extra": "1"}'},
        ],
    )
    async def test_source_copy_keeps_connection_settings_async(self, params: dict[str, str]) -> None:
        source = source_target()
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        try:
            with pytest.raises(ValueError, match=f"can't set {next(iter(params))}"):
                await TargetService().build_from_source_async(
                    SourceInstanceSpec(source_name="source", source_hash=source.get_identifier().hash, params=params)
                )
        finally:
            await source.cleanup_target_async()

    @pytest.mark.usefixtures("litellm_sdk")
    async def test_litellm_source_copy_is_private_and_shares_pacing_async(self) -> None:
        source = ClaudeChatTarget(
            model_name="claude-sonnet-4-6", api_key="test-only-key", temperature=0.2, max_requests_per_minute=30
        )
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(source, name="source")
        private = await TargetService().build_from_source_async(
            SourceInstanceSpec(
                source_name="source", source_hash=source.get_identifier().hash, params={"temperature": 0.8}
            )
        )
        assert private.get_identifier().temperature == 0.8
        assert private._api_key == "test-only-key"
        assert _get_rate_limit_lock(private) is _get_rate_limit_lock(source)
        assert source._temperature == 0.2
        assert registry.instances.get_names() == ["source"]

    @pytest.mark.usefixtures("litellm_sdk")
    @pytest.mark.parametrize(
        "params", [{"model_name": "openai/gpt-4o"}, {"endpoint": "https://other.test"}, {"api_key": "other-key"}]
    )
    async def test_litellm_source_copy_keeps_connection_settings_async(self, params: dict[str, str]) -> None:
        source = LiteLLMChatTarget(model_name="anthropic/claude-sonnet-4-6", api_key="test-only-key")
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        with pytest.raises(ValueError, match=f"can't set {next(iter(params))}"):
            await TargetService().build_from_source_async(
                SourceInstanceSpec(source_name="source", source_hash=source.get_identifier().hash, params=params)
            )

    async def test_runtime_temperature_preserves_saved_variant_binding_async(
        self, sqlite_instance: SQLiteMemory
    ) -> None:
        source = OpenAIChatTarget(
            model_name="gpt-4o", endpoint="https://example.test/v1", api_key="test-only-key", temperature=0.2
        )
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        built = await TargetService().build_from_source_async(
            SourceInstanceSpec(
                source_name="source", source_hash=source.get_identifier().hash, params={"temperature": 0.8}
            )
        )
        binding = TargetBinding(
            source_name="source",
            source_hash=source.get_identifier().hash,
            temperature=0.8,
            effective_hash=built.get_identifier().hash,
        )
        await built.cleanup_target_async()
        sender = MessageSendService(scheduler=ManualSendScheduler())
        try:
            created = await AttackService(message_send_service=sender).create_attack_async(
                request=CreateAttackRequest(target_registry_name="source", target_binding=binding)
            )
            response = ChatCompletion.model_validate({**openai_chat_response_json_dict(), "created": 0})
            with patch.object(AsyncCompletions, "create", new_callable=AsyncMock, return_value=response) as send:
                for index, temperature in enumerate((0, None)):
                    status = await sender.submit_async(
                        attack_result_id=created.attack_result_id,
                        request=MessageSendRequest(
                            target_registry_name="source",
                            target_conversation_id=created.conversation_id,
                            submission_id=f"runtime-{index}",
                            role="user",
                            pieces=[
                                MessagePieceRequest(
                                    original_value="hello",
                                    prompt_metadata=RequestGenerationConfig(temperature=temperature).to_metadata(),
                                )
                            ],
                        ),
                    )
                    status = await _settle_send_async(service=sender, status=status)
                    assert status.state == MessageSendState.COMPLETED
            assert [call.kwargs["temperature"] for call in send.call_args_list] == [0, 0.8]
            [saved] = await sqlite_instance.get_attack_results_async(attack_result_ids=[created.attack_result_id])
            assert TargetBinding.from_metadata(saved.metadata) == binding
            messages = await sqlite_instance.get_conversation_messages_async(conversation_id=created.conversation_id)
            for message, expected in zip(messages, (0, 0, 0.8, 0.8), strict=True):
                assert "_pyrit_temperature" not in message.get_piece().prompt_metadata
                assert "request_temperature" not in message.get_piece().prompt_metadata
                info = RequestGenerationInfo.from_metadata(metadata=message.get_piece().prompt_metadata)
                assert info is not None
                assert info.temperature.resolved == expected
            assert source.get_identifier().hash == binding.source_hash
            assert source._temperature == 0.2
        finally:
            await sender.shutdown_async()
            await source.cleanup_target_async()

    @pytest.mark.parametrize("saved_binding", [False, True])
    @pytest.mark.parametrize("count", [1, 3])
    @pytest.mark.parametrize(
        ("temperature", "model", "extras", "error"),
        [
            (True, "gpt-4o", {}, "valid number"),
            ("0.3", "gpt-4o", {}, "valid number"),
            (float("nan"), "gpt-4o", {}, "finite"),
            (float("inf"), "gpt-4o", {}, "finite"),
            (-0.1, "gpt-4o", {}, "between 0 and 2"),
            (2.1, "gpt-4o", {}, "between 0 and 2"),
            (0, "gpt-5", {}, "does not support runtime temperature"),
            (0, "gpt-4o", {"reasoning_effort": "high"}, "does not support runtime temperature"),
        ],
    )
    async def test_generation_rejected_before_send_admission_async(
        self,
        sqlite_instance: SQLiteMemory,
        saved_binding: bool,
        count: int,
        temperature: Any,
        model: str,
        extras: dict[str, Any],
        error: str,
    ) -> None:
        source = OpenAIChatTarget(
            model_name=model,
            endpoint="https://example.test/v1",
            api_key="test-only-key",
            temperature=0.2,
            extra_body_parameters=extras,
        )
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        target_service = get_target_service()
        binding = None
        if saved_binding:
            built = await target_service.build_from_source_async(
                SourceInstanceSpec(
                    source_name="source", source_hash=source.get_identifier().hash, params={"temperature": 0.8}
                )
            )
            binding = TargetBinding(
                source_name="source",
                source_hash=source.get_identifier().hash,
                temperature=0.8,
                effective_hash=built.get_identifier().hash,
            )
            await built.cleanup_target_async()
        scheduler = ManualSendScheduler()
        sender = MessageSendService(scheduler=scheduler)
        resolved: list[PromptTarget] = []
        resolve_binding_async = target_service.resolve_binding_async

        async def track_binding_async(binding: TargetBinding) -> PromptTarget:
            target = await resolve_binding_async(binding)
            resolved.append(target)
            return target

        try:
            created = await AttackService(message_send_service=sender).create_attack_async(
                request=CreateAttackRequest(target_registry_name="source", target_binding=binding)
            )
            request = MessageSendRequest(
                target_registry_name="source",
                target_conversation_id=created.conversation_id,
                submission_id="invalid-generation",
                count=count,
                role="user",
                pieces=[
                    MessagePieceRequest(
                        original_value="hello",
                        prompt_metadata={"request_generation_config": {"temperature": temperature}},
                    )
                ],
            )
            with (
                patch.object(target_service, "resolve_binding_async", side_effect=track_binding_async),
                patch.object(AsyncCompletions, "create", new_callable=AsyncMock) as provider,
                patch.object(sender, "_run_send_async", new_callable=AsyncMock) as run_send,
                patch.object(
                    sqlite_instance, "add_message_to_memory_async", wraps=sqlite_instance.add_message_to_memory_async
                ) as store,
            ):
                with pytest.raises(ValueError, match=error):
                    await sender.submit_async(
                        attack_result_id=created.attack_result_id,
                        request=request,
                    )
                provider.assert_not_called()
                run_send.assert_not_called()
                store.assert_not_called()
            assert not sender._sends
            assert not sender._submissions
            assert not scheduler.has_active_work()
            with sender.reserve_conversation(created.conversation_id):
                assert scheduler.has_active_work()
            assert await sqlite_instance.get_conversation_messages_async(conversation_id=created.conversation_id) == []
            assert len(resolved) == int(saved_binding)
            for target in resolved:
                assert isinstance(target, OpenAIChatTarget)
                assert target is not source
                assert target._client.is_closed()
            assert not source._client.is_closed()
            assert source._temperature == 0.2
            [saved] = await sqlite_instance.get_attack_results_async(attack_result_ids=[created.attack_result_id])
            assert TargetBinding.from_metadata(saved.metadata) == binding
        finally:
            await sender.shutdown_async()
            await source.cleanup_target_async()

    async def test_unknown_model_provider_rejection_fails_accepted_send_async(
        self, sqlite_instance: SQLiteMemory
    ) -> None:
        source = source_target()
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        scheduler = ManualSendScheduler()
        sender = MessageSendService(scheduler=scheduler)
        try:
            created = await AttackService(message_send_service=sender).create_attack_async(
                request=CreateAttackRequest(target_registry_name="source")
            )
            rejection = BadRequestError(
                "Temperature is not supported with this model.",
                response=httpx.Response(400, request=httpx.Request("POST", "https://example.test/v1/chat/completions")),
                body={"code": "unsupported_parameter", "param": "temperature"},
            )
            with patch.object(AsyncCompletions, "create", new_callable=AsyncMock, side_effect=rejection) as provider:
                status = await sender.submit_async(
                    attack_result_id=created.attack_result_id,
                    request=MessageSendRequest(
                        target_registry_name="source",
                        target_conversation_id=created.conversation_id,
                        submission_id="provider-rejection",
                        role="user",
                        pieces=[
                            MessagePieceRequest(
                                original_value="hello",
                                prompt_metadata=RequestGenerationConfig(temperature=0).to_metadata(),
                            )
                        ],
                    ),
                )
                status = await _settle_send_async(service=sender, status=status)
            provider.assert_awaited_once()
            assert provider.call_args.kwargs["temperature"] == 0
            assert status.state == MessageSendState.FAILED
            assert status.failure_stage == MessageSendFailureStage.SENDING
            assert not scheduler.has_active_work()
            messages = await sqlite_instance.get_conversation_messages_async(conversation_id=created.conversation_id)
            assert len(messages) == 2
            assert messages[1].get_piece().response_error == "processing"
            assert "Temperature is not supported with this model." in messages[1].get_piece().original_value
            for message in messages:
                info = RequestGenerationInfo.from_metadata(metadata=message.get_piece().prompt_metadata)
                assert info is not None
                assert info.temperature.requested == info.temperature.resolved == 0
        finally:
            await sender.shutdown_async()
            await source.cleanup_target_async()

    @pytest.mark.parametrize("operation_by_id", [False, True])
    async def test_repeated_send_owns_each_temperature_target_async(
        self, sqlite_instance: SQLiteMemory, operation_by_id: bool
    ) -> None:
        source = source_target()
        TargetRegistry.get_registry_singleton().instances.register(source, name="source")
        built = await TargetService().build_from_source_async(
            SourceInstanceSpec(
                source_name="source", source_hash=source.get_identifier().hash, params={"temperature": 0.8}
            )
        )
        binding = TargetBinding(
            source_name="source",
            source_hash=source.get_identifier().hash,
            temperature=0.8,
            effective_hash=built.get_identifier().hash,
        )
        await built.cleanup_target_async()
        operation = await sqlite_instance.add_operation_async(Operation(name="Temporary target operation"))
        sender = MessageSendService(scheduler=ManualSendScheduler())
        try:
            created = await AttackService(message_send_service=sender).create_attack_async(
                request=CreateAttackRequest(
                    target_registry_name="source",
                    target_binding=binding,
                    operation_id=operation.id if operation_by_id else None,
                    operation=None if operation_by_id else operation.name,
                )
            )
            [saved] = await sqlite_instance.get_attack_results_async(attack_result_ids=[created.attack_result_id])
            assert saved.operation_id == operation.id
            assert TargetBinding.from_metadata(saved.metadata) == binding
            with patch.object(sender, "_execute_message_async", new_callable=AsyncMock) as execute:
                status = await sender.submit_async(
                    attack_result_id=created.attack_result_id,
                    request=MessageSendRequest(
                        target_registry_name="source",
                        target_conversation_id=created.conversation_id,
                        submission_id="temporary-repeat",
                        count=3,
                        role="user",
                        pieces=[MessagePieceRequest(original_value="test")],
                    ),
                )
                status = await _settle_send_async(service=sender, status=status)
            assert status.state == MessageSendState.COMPLETED
            targets = [call.kwargs["validated"].target for call in execute.await_args_list]
            assert len(targets) == 3
            assert len({id(target) for target in targets}) == 3
            assert all(target._temperature == 0.8 and target._client.is_closed() for target in targets)
            assert all(target is not source for target in targets)
            assert not source._client.is_closed()
        finally:
            await sender.shutdown_async()
            await source.cleanup_target_async()

    async def test_converter_preview_isolated_and_provenance_survives_discard_async(self) -> None:
        source = CaesarConverter(caesar_offset=1)
        registry = ConverterRegistry.get_registry_singleton()
        registry.instances.register(source, name="caesar")
        service = get_converter_service()
        spec = SourceInstanceSpec(
            source_name="caesar",
            source_hash=source.get_identifier().hash,
            params={"caesar_offset": 3},
        )
        built = await service.create_converter_async(
            request=CreateConverterRequest(
                type="CaesarConverter",
                register=False,
                source=spec,
            )
        )
        assert built.identifier.hash != source.get_identifier().hash
        preview = await service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value="abc",
                converter_ids=["caesar", "caesar"],
                converter_specs=[spec, None],
            )
        )
        assert preview.steps[0].output_value == "def"
        assert preview.converted_value == "efg"
        assert (await source.convert_async(prompt="abc", input_type="text")).output_text == "bcd"
        token = preview.steps[0].provenance
        assert token is not None
        registry.instances.unregister("caesar")
        piece = MessagePieceRequest(
            original_value="abc",
            converted_value="def",
            applied_converter_ids=["caesar"],
            applied_converter_provenance=[token],
        )
        assert resolve_applied_converter_identifiers([piece])[0][0].hash == preview.steps[0].identifier.hash
        with pytest.raises(ValueError, match="invalid"):
            service.read_provenance(("0" if token[0] != "0" else "1") + token[1:])
        replacement = ConverterService()
        with pytest.raises(ValueError, match="earlier runtime"):
            replacement.read_provenance(token)
        await replacement.close_async()
        await service.close_async()

    async def test_scorer_build_and_registration_default_async(self) -> None:
        service = ScorerService()
        await service.create_scorer_async(
            request=CreateScorerRequest(
                type="SubStringScorer",
                params={"substring": "test"},
                register=False,
            )
        )
        assert ScorerRegistry.get_registry_singleton().instances.get_names() == []
        await service.create_scorer_async(
            request=CreateScorerRequest(
                name="named",
                type="SubStringScorer",
                params={"substring": "test"},
            )
        )
        assert ScorerRegistry.get_registry_singleton().instances.get_names() == ["named"]

    @pytest.mark.parametrize("temperature", [-0.1, 2.1, float("nan"), float("inf")])
    def test_binding_rejects_invalid_temperature(self, temperature: float) -> None:
        with pytest.raises(ValueError):
            TargetBinding(source_name="source", source_hash="hash", effective_hash="hash", temperature=temperature)
