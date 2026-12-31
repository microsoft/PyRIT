# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for the merged ``TargetRegistry`` (buildable catalog + instance container)
and its introspection helpers.
"""

import asyncio
import json
import re
import threading
from collections.abc import Callable, Generator
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.common import reset_default_values, set_default_value
from pyrit.models import ComponentIdentifier, ComponentType, Message, MessagePiece
from pyrit.models.catalog import RegistryEntryOrigin
from pyrit.prompt_target import (
    CopilotType,
    HuggingFaceChatTarget,
    OpenAIChatTarget,
    OpenAITarget,
    PlaywrightCopilotTarget,
    PromptTarget,
    RoundRobinTarget,
    TargetCapabilities,
    TargetConfiguration,
    TextTarget,
)
from pyrit.registry import TargetMetadata, TargetRegistry
from pyrit.registry.instance_registry import registration_origin
from pyrit.registry.resolution import derive_parameters


class MockPromptTarget(PromptTarget):
    """Minimal PromptTarget (multi-turn capable) for registry tests."""

    _DEFAULT_CONFIGURATION: TargetConfiguration = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_multi_turn=True,
            supports_multi_message_pieces=True,
            supports_system_prompt=True,
            supports_editable_history=True,
        )
    )

    def __init__(self, *, model_name: str = "mock_model", endpoint: str | None = None) -> None:
        super().__init__(model_name=model_name, endpoint=endpoint)

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        return [MessagePiece(role="assistant", original_value="mock response").to_message()]

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        pass


class MockPromptChatTarget(PromptTarget):
    """A second mock target for multi-instance tests."""

    def __init__(self, *, model_name: str = "mock_chat_model", endpoint: str = "http://chat-test") -> None:
        super().__init__(model_name=model_name, endpoint=endpoint)

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        return [MessagePiece(role="assistant", original_value="chat response").to_message()]

    def _validate_request(self, *, normalized_conversation: list[Message]) -> None:
        pass


class _PageStub:
    """Minimal page object for constructing a Playwright Copilot target."""

    def __init__(self, *, url: str) -> None:
        self.url = url


@pytest.fixture
def registry():
    """Provide a fresh ``TargetRegistry`` singleton, reset around each test."""
    TargetRegistry.reset_registry_singleton()
    instance = TargetRegistry.get_registry_singleton()
    yield instance
    TargetRegistry.reset_registry_singleton()


# ---------------------------------------------------------------------------
# Instance container (reached via the ``instances`` property)
# ---------------------------------------------------------------------------


class TestTargetRegistrySingleton:
    """Tests for the singleton pattern in TargetRegistry."""

    def setup_method(self):
        TargetRegistry.reset_registry_singleton()

    def teardown_method(self):
        TargetRegistry.reset_registry_singleton()

    def test_get_registry_singleton_returns_same_instance(self):
        assert TargetRegistry.get_registry_singleton() is TargetRegistry.get_registry_singleton()

    def test_get_registry_singleton_returns_target_registry_type(self):
        assert isinstance(TargetRegistry.get_registry_singleton(), TargetRegistry)

    def test_reset_registry_singleton_clears_singleton(self):
        instance1 = TargetRegistry.get_registry_singleton()
        TargetRegistry.reset_registry_singleton()
        assert TargetRegistry.get_registry_singleton() is not instance1


@pytest.mark.usefixtures("patch_central_database")
class TestTargetRegistryRegisterInstance:
    """Tests for instance registration via the ``instances`` property."""

    def test_register_instance_with_custom_name(self, registry: TargetRegistry):
        target = MockPromptTarget()
        registry.instances.register(target, name="custom_target")

        assert "custom_target" in registry.instances
        assert registry.instances.get("custom_target") is target

    def test_register_instance_generates_name_from_class(self, registry: TargetRegistry):
        target = MockPromptTarget()
        registry.instances.register(target)

        names = registry.instances.get_names()
        assert len(names) == 1
        assert names[0].startswith("MockPromptTarget::")

    def test_register_instance_multiple_targets_unique_names(self, registry: TargetRegistry):
        registry.instances.register(MockPromptTarget())
        registry.instances.register(MockPromptChatTarget())

        assert len(registry.instances) == 2

    def test_register_instance_duplicate_name_raises(self, registry: TargetRegistry):
        first = MockPromptTarget(model_name="first")
        second = MockPromptTarget(model_name="second")

        registry.instances.register(first, name="same_name")

        with pytest.raises(ValueError, match="already exists"):
            registry.instances.register(second, name="same_name")

        assert registry.instances.get("same_name") is first

    def test_create_named_instance_builds_and_stores_target(self, registry: TargetRegistry):
        registry.register_class(MockPromptTarget)

        target = registry.create_named_instance(
            name="mock",
            type_name="MockPromptTarget",
            params={"model_name": "named-model"},
        )

        assert isinstance(target, MockPromptTarget)
        assert target.get_identifier().model_name == "named-model"
        assert registry.instances.get("mock") is target

    @pytest.mark.parametrize("name", ["types"])
    def test_create_named_instance_rejects_reserved_name(self, registry: TargetRegistry, name: str):
        registry.register_class(MockPromptTarget)

        with pytest.raises(ValueError, match="reserved"):
            registry.create_named_instance(name=name, type_name="MockPromptTarget")

    def test_register_instance_rejects_non_target(self, registry: TargetRegistry):
        class NotATarget:
            pass

        with pytest.raises(TypeError, match="PromptTarget"):
            registry.instances.register(NotATarget())  # type: ignore[arg-type]

        assert len(registry.instances) == 0


class TestTargetRegistryTemporaryClasses:
    """Tests for telling which classes a scan's launch scripts added."""

    def test_a_class_that_first_appears_in_a_launch_script_is_temporary(self, registry: TargetRegistry):
        registry.register_class(MockPromptChatTarget)
        with registration_origin(RegistryEntryOrigin.TEMPORARY):
            registry.register_class(TextTarget)
            registry.register_class(MockPromptTarget)
            registry.register_class(MockPromptChatTarget)
        with registration_origin(RegistryEntryOrigin.CONFIGURATION):
            registry.register_class(MockPromptTarget, name="startup_mock")

        assert registry.is_temporary_class("MockPromptTarget")
        assert not any(
            registry.is_temporary_class(name)
            for name in ("TextTarget", "OpenAIChatTarget", "MockPromptChatTarget", "startup_mock")
        )

    def test_classes_found_on_first_use_in_a_launch_script_are_not_temporary(self, registry: TargetRegistry):
        with registration_origin(RegistryEntryOrigin.TEMPORARY):
            assert registry.get_class("TextTarget") is TextTarget

        assert not registry.is_temporary_class("TextTarget")

    def test_a_class_a_launch_script_puts_in_place_of_another_is_temporary(self, registry: TargetRegistry):
        with registration_origin(RegistryEntryOrigin.TEMPORARY):
            registry.register_class(MockPromptTarget, name="TextTarget")

        assert registry.get_class("TextTarget") is MockPromptTarget
        assert registry.is_temporary_class("TextTarget")


@pytest.mark.usefixtures("patch_central_database")
class TestTargetRegistryGetInstanceByName:
    """Tests for instance lookup via ``instances.get``."""

    def test_get_instance_by_name_returns_target(self, registry: TargetRegistry):
        target = MockPromptTarget()
        registry.instances.register(target, name="test_target")
        assert registry.instances.get("test_target") is target

    def test_get_instance_by_name_nonexistent_returns_none(self, registry: TargetRegistry):
        assert registry.instances.get("nonexistent") is None


@pytest.mark.usefixtures("patch_central_database")
class TestTargetRegistryInstanceMetadata:
    """Tests for instance-level metadata (``instances.list_metadata``)."""

    def test_instance_metadata_is_component_identifier(self, registry: TargetRegistry):
        target = MockPromptTarget(model_name="test_model")
        registry.instances.register(target, name="mock_target")

        metadata = registry.instances.list_metadata()
        assert len(metadata) == 1
        assert isinstance(metadata[0], ComponentIdentifier)
        assert metadata[0].class_name == "MockPromptTarget"
        assert metadata[0].params["model_name"] == "test_model"

    def test_instance_metadata_filter_by_class_name(self, registry: TargetRegistry):
        registry.instances.register(MockPromptTarget(model_name="a"), name="t1")
        registry.instances.register(MockPromptTarget(model_name="b"), name="t2")
        registry.instances.register(MockPromptChatTarget(), name="chat")

        metadata = registry.instances.list_metadata(include_filters={"class_name": "MockPromptTarget"})
        assert len(metadata) == 2
        assert all(m.class_name == "MockPromptTarget" for m in metadata)


@pytest.mark.usefixtures("patch_central_database")
class TestTargetRegistryContainerProtocol:
    """Tests for the ``instances`` container protocol surface."""

    def test_contains_and_len_and_iter(self, registry: TargetRegistry):
        registry.instances.register(MockPromptTarget(), name="test_target")
        assert "test_target" in registry.instances
        assert "unknown_target" not in registry.instances
        assert len(registry.instances) == 1
        assert "test_target" in list(registry.instances)

    def test_get_names_returns_sorted_list(self, registry: TargetRegistry):
        registry.instances.register(MockPromptTarget(), name="zeta_target")
        registry.instances.register(MockPromptTarget(), name="alpha_target")
        assert registry.instances.get_names() == ["alpha_target", "zeta_target"]

    def test_get_all_instances_returns_all(self, registry: TargetRegistry):
        a = MockPromptTarget()
        b = MockPromptChatTarget()
        registry.instances.register(a, name="a")
        registry.instances.register(b, name="b")

        entry_map = {e.name: e for e in registry.instances.get_all_instances()}
        assert entry_map["a"].instance is a
        assert entry_map["b"].instance is b


# ---------------------------------------------------------------------------
# Buildable class catalog (discovery + introspection + build)
# ---------------------------------------------------------------------------


class TestDiscovery:
    """Tests for target class discovery."""

    def test_discovers_known_targets(self, registry: TargetRegistry):
        names = registry.get_class_names()
        assert "OpenAIChatTarget" in names
        assert "RoundRobinTarget" in names

    def test_does_not_register_base_class(self, registry: TargetRegistry):
        assert "PromptTarget" not in registry.get_class_names()

    def test_keyed_by_exact_class_name(self, registry: TargetRegistry):
        names = registry.get_class_names()
        assert "OpenAIChatTarget" in names
        assert "openai_chat_target" not in names


class TestGetClass:
    """Tests for get_class (the inherited class-catalog accessor)."""

    def test_returns_class(self, registry: TargetRegistry):
        assert registry.get_class("RoundRobinTarget") is RoundRobinTarget

    def test_unknown_type_raises(self, registry: TargetRegistry):
        with pytest.raises(KeyError, match="not found"):
            registry.get_class("NotARealTarget")

    def test_is_subclass_relationship(self, registry: TargetRegistry):
        assert issubclass(registry.get_class("RoundRobinTarget"), PromptTarget)


@pytest.mark.usefixtures("patch_central_database")
class TestCreateInstance:
    """Tests for create_instance (build via the shared resolver)."""

    def test_build_round_robin_resolves_targets_by_name(self, registry: TargetRegistry):
        # The list-aware resolution path: a ``list[str]`` of registry names is
        # resolved element by element into the registered target instances.
        registry.instances.register(MockPromptTarget(model_name="m", endpoint="http://a"), name="t1")
        registry.instances.register(MockPromptTarget(model_name="m", endpoint="http://b"), name="t2")

        rr = registry.create_instance("RoundRobinTarget", targets=["t1", "t2"])
        assert isinstance(rr, RoundRobinTarget)

    def test_build_round_robin_unknown_target_raises(self, registry: TargetRegistry):
        registry.instances.register(MockPromptTarget(model_name="m", endpoint="http://a"), name="t1")
        with pytest.raises(ValueError, match="not found"):
            registry.create_instance("RoundRobinTarget", targets=["t1", "missing"])

    def test_build_round_robin_resolves_prebuilt_instances_in_list(self, registry: TargetRegistry):
        # Passthrough path inside a list: already-built instances are passed through
        # unchanged rather than looked up by name.
        t1 = MockPromptTarget(model_name="m", endpoint="http://a")
        t2 = MockPromptTarget(model_name="m", endpoint="http://b")
        rr = registry.create_instance("RoundRobinTarget", targets=[t1, t2])
        assert isinstance(rr, RoundRobinTarget)

    def test_build_round_robin_mixes_names_and_instances(self, registry: TargetRegistry):
        registry.instances.register(MockPromptTarget(model_name="m", endpoint="http://a"), name="t1")
        t2 = MockPromptTarget(model_name="m", endpoint="http://b")
        rr = registry.create_instance("RoundRobinTarget", targets=["t1", t2])
        assert isinstance(rr, RoundRobinTarget)

    def test_build_round_robin_scalar_for_list_reference_raises(self, registry: TargetRegistry):
        registry.instances.register(MockPromptTarget(model_name="m", endpoint="http://a"), name="t1")
        with pytest.raises(ValueError, match="expected a list"):
            registry.create_instance("RoundRobinTarget", targets="t1")

    def test_build_playwright_copilot_coerces_type_string(self, registry: TargetRegistry) -> None:
        target = registry.create_instance(
            "PlaywrightCopilotTarget",
            page=_PageStub(url="https://m365.microsoft.com/copilot"),
            copilot_type="m365",
        )

        assert isinstance(target, PlaywrightCopilotTarget)
        assert target._type is CopilotType.M365
        assert target.get_identifier().params["copilot_type"] == "m365"

    def test_build_openai_chat_accepts_forwarded_base_parameters(self, registry: TargetRegistry) -> None:
        target = registry.create_instance(
            "OpenAIChatTarget",
            endpoint="https://test.openai.azure.com/",
            model_name="gpt-4o",
            api_key="test-key",
            max_requests_per_minute="12",
        )

        assert target._endpoint == "https://test.openai.azure.com/"
        assert target._model_name == "gpt-4o"
        assert target._max_requests_per_minute == 12

    def test_build_openai_chat_rejects_unknown_parameter(self, registry: TargetRegistry) -> None:
        with pytest.raises(ValueError, match="Unknown parameter 'unknown'"):
            registry.create_instance("OpenAIChatTarget", unknown="value")

    def test_unknown_type_raises(self, registry: TargetRegistry):
        with pytest.raises(KeyError, match="not found"):
            registry.create_instance("NotARealTarget")

    def test_build_does_not_register_instance(self, registry: TargetRegistry):
        registry.instances.register(MockPromptTarget(model_name="m", endpoint="http://a"), name="t1")
        registry.instances.register(MockPromptTarget(model_name="m", endpoint="http://b"), name="t2")
        registry.create_instance("RoundRobinTarget", targets=["t1", "t2"])
        # The two pre-registered targets remain; the built RR is not auto-registered.
        assert len(registry.instances) == 2


class TestClassMetadata:
    """Tests for target class-catalog metadata building."""

    def _metadata_for(self, registry: TargetRegistry, name: str) -> TargetMetadata:
        return next(m for m in registry.get_all_registered_class_metadata() if m.class_name == name)

    def test_metadata_is_target_metadata(self, registry: TargetRegistry):
        meta = self._metadata_for(registry, "RoundRobinTarget")
        assert isinstance(meta, TargetMetadata)
        assert meta.class_name == "RoundRobinTarget"

    def test_round_robin_targets_param_is_reference(self, registry: TargetRegistry):
        meta = self._metadata_for(registry, "RoundRobinTarget")
        assert any(p.is_reference_to(ComponentType.TARGET) for p in meta.parameters)

    def test_metadata_supported_auth_modes_projects_class_attribute(self, registry: TargetRegistry):
        # Identity-capable targets expose their modes; api-key-only targets expose one.
        assert self._metadata_for(registry, "OpenAIChatTarget").supported_auth_modes == ("api_key", "identity", "none")
        assert self._metadata_for(registry, "GitHubCopilotTarget").supported_auth_modes == ("api_key",)

    def test_metadata_supported_auth_modes_empty_for_credential_free_target(self, registry: TargetRegistry):
        # TextTarget writes to a local stream, so it must not advertise api-key auth.
        assert self._metadata_for(registry, "TextTarget").supported_auth_modes == ()

    def test_metadata_supported_auth_modes_sourced_from_class_attributes(self, registry: TargetRegistry):
        # Auth modes are read off the class via Param.ClassAttr, not a fabricated instance.
        meta = self._metadata_for(registry, "OpenAIChatTarget")
        assert "supported_auth_modes" in meta.class_attributes
        assert meta.class_attributes["supported_auth_modes"] == ("api_key", "identity", "none")

    @pytest.mark.usefixtures("patch_central_database")
    def test_instance_registration_does_not_invalidate_class_metadata(self, registry: TargetRegistry) -> None:
        registry.get_all_registered_class_metadata()
        initial_cache = registry._metadata_cache

        registry.instances.register(MockPromptTarget(), name="runtime-instance")

        assert registry._metadata_cache is initial_cache

    def test_openai_metadata_includes_forwarded_base_parameters(self, registry: TargetRegistry) -> None:
        params = {param.name: param for param in self._metadata_for(registry, "OpenAIChatTarget").parameters}

        assert params["endpoint"].param_type == str | None
        assert params["model_name"].param_type == str | None
        assert params["endpoint"].type_name == "str | None"
        assert params["model_name"].type_name == "str | None"
        assert "api_key" in params

    def test_http_request_metadata_is_multiline(self, registry: TargetRegistry) -> None:
        params = {param.name: param for param in self._metadata_for(registry, "HTTPTarget").parameters}

        assert params["http_request"].multiline is True

    def test_sas_token_metadata_conflicts_with_identity(self, registry: TargetRegistry) -> None:
        params = {param.name: param for param in self._metadata_for(registry, "AzureBlobStorageTarget").parameters}

        assert params["sas_token"].identity_conflicting is True


class TestRegistrationGate:
    """The identifier blueprint must line up with a resolvable contract for every target."""

    CREDENTIAL_NAME_PATTERN = re.compile(
        r"token|secret|password|credential|api_key|_key$|cookie|session_id", re.IGNORECASE
    )
    NON_CREDENTIAL_PARAMETER_NAMES = frozenset(
        {
            "api_key_header",
            "max_tokens",
            "max_new_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "skip_special_tokens",
        }
    )

    def test_discovery_validates_all_targets(self, registry: TargetRegistry) -> None:
        # Discovery registers every target through ``register_class``, which validates
        # each class; accessing the catalog therefore proves every target is buildable.
        names = registry.get_class_names()
        assert names
        assert "RoundRobinTarget" in names

    def test_every_target_reference_maps_to_a_wired_registry(self, registry: TargetRegistry) -> None:
        from pyrit.models import TargetIdentifier

        for name in registry.get_class_names():
            parameters = derive_parameters(cls=registry.get_class(name), identifier_type=TargetIdentifier)
            for param in parameters:
                if param.reference is not None:
                    assert param.reference.component_type in (
                        ComponentType.TARGET,
                        ComponentType.CONVERTER,
                        ComponentType.SCORER,
                    )

    def test_credential_parameters_are_sensitive(self, registry: TargetRegistry) -> None:
        from pyrit.models import TargetIdentifier

        for name in registry.get_class_names():
            parameters = derive_parameters(cls=registry.get_class(name), identifier_type=TargetIdentifier)
            for parameter in parameters:
                looks_like_credential = (
                    self.CREDENTIAL_NAME_PATTERN.search(parameter.name)
                    and parameter.name not in self.NON_CREDENTIAL_PARAMETER_NAMES
                )
                if looks_like_credential:
                    assert parameter.sensitive, f"{name}.{parameter.name} looks like a credential"

    def test_identity_targets_accept_an_explicit_auth_mode(self, registry: TargetRegistry) -> None:
        # Advertising identity support without accepting the explicit mode would silently
        # fall back to inferring auth from a missing key, which is the ambiguity the
        # explicit auth_mode contract exists to remove.
        for name in registry.get_class_names():
            target_cls = registry.get_class(name)
            if "identity" not in target_cls.supported_auth_modes:
                continue
            assert target_cls.get_auth_mode_parameters(auth_mode="identity") == {"auth_mode": "identity"}, (
                f"{name} advertises identity support but does not forward an explicit auth_mode"
            )

    def test_no_key_targets_accept_an_explicit_auth_mode(self, registry: TargetRegistry) -> None:
        # A no-key target that dropped the explicit mode would fall back to reading a key variable.
        for name in registry.get_class_names():
            target_cls = registry.get_class(name)
            if "none" not in target_cls.supported_auth_modes:
                continue
            assert target_cls.get_auth_mode_parameters(auth_mode="none") == {"auth_mode": "none"}, (
                f"{name} advertises no-key support but does not forward an explicit auth_mode"
            )


@pytest.mark.usefixtures("patch_central_database")
class TestCreateInstanceAsync:
    @pytest.mark.parametrize(("use_cuda", "asks_for_cuda"), [("false", False), ("true", True)])
    async def test_hugging_face_prepares_torch_off_the_calling_loop_then_builds_on_it_async(
        self, registry: TargetRegistry, use_cuda: str, asks_for_cuda: bool
    ) -> None:
        prepared: list[tuple[threading.Thread, bool]] = []
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True))

        def import_torch(*, use_cuda: bool) -> None:
            prepared.append((threading.current_thread(), use_cuda))

        with (
            patch.dict("sys.modules", {"torch": torch}),
            patch.object(HuggingFaceChatTarget, "_import_torch", side_effect=import_torch),
            patch.object(HuggingFaceChatTarget, "load_model_and_tokenizer_async", new_callable=AsyncMock),
        ):
            target = await registry.create_instance_async(
                name="HuggingFaceChatTarget", params={"model_path": "test-model", "use_cuda": use_cuda}
            )
            await target.load_model_and_tokenizer_task

        [(thread, cuda)] = prepared
        assert thread is not threading.current_thread()
        assert cuda is asks_for_cuda
        assert isinstance(target, HuggingFaceChatTarget)
        assert target.use_cuda is asks_for_cuda
        assert target.load_model_and_tokenizer_task.get_loop() is asyncio.get_running_loop()
        assert registry.instances.get_names() == []


@pytest.fixture
def temperature_default() -> Generator[Callable[[], None], None, None]:
    """Register the temperature default from the initializers page for one test."""

    def register() -> None:
        set_default_value(class_type=OpenAIChatTarget, parameter_name="temperature", value=0.9)

    try:
        yield register
    finally:
        reset_default_values()


@pytest.mark.usefixtures("patch_central_database")
class TestOpenAITargetDefaults:
    """Initializer defaults reach new OpenAI targets, and copies keep what their source has."""

    _SETTINGS: ClassVar[dict[str, str]] = {
        "endpoint": "https://api.openai.com/v1",
        "model_name": "gpt-4o",
        "api_key": "key",
    }

    def test_a_default_fills_only_what_the_caller_leaves_unset(self, temperature_default: Callable[[], None]) -> None:
        temperature_default()

        assert OpenAIChatTarget(**self._SETTINGS)._temperature == 0.9
        assert OpenAIChatTarget(**self._SETTINGS, temperature=0.2)._temperature == 0.2

    def test_a_copy_keeps_what_its_source_left_unset(
        self, registry: TargetRegistry, temperature_default: Callable[[], None]
    ) -> None:
        source = OpenAIChatTarget(**self._SETTINGS)
        temperature_default()

        copy = registry.recreate_instance(source=source, params={})
        changed = registry.recreate_instance(source=source, params={"top_p": 0.5})

        assert copy.get_identifier().hash == source.get_identifier().hash
        assert changed._temperature is None
        assert changed._top_p == 0.5

    def test_a_default_does_not_fill_in_what_a_copy_clears(self, registry: TargetRegistry) -> None:
        source = OpenAIChatTarget(**self._SETTINGS, extra_body_parameters={"tools": []})
        set_default_value(
            class_type=OpenAIChatTarget, parameter_name="extra_body_parameters", value={"tools": ["unwanted"]}
        )
        try:
            copy = registry.recreate_instance(source=source, params={"extra_body_parameters": None})
        finally:
            reset_default_values()

        assert copy._extra_body_parameters is None

    @pytest.mark.parametrize("external_input", [True, False])
    def test_synchronous_external_input_takes_no_defaults(
        self, registry: TargetRegistry, temperature_default: Callable[[], None], external_input: bool
    ) -> None:
        temperature_default()
        set_default_value(class_type=OpenAITarget, parameter_name="headers", value='{"X-Secret": "server"}')

        target = registry.create_named_instance(
            name="contoso", type_name="OpenAIChatTarget", params=self._SETTINGS, external_input=external_input
        )

        assert target._temperature == (None if external_input else 0.9)
        assert target._headers == ({} if external_input else {"X-Secret": "server"})

    @pytest.mark.parametrize("external_input", [True, False])
    def test_a_copy_that_clears_a_setting_takes_no_default(
        self, registry: TargetRegistry, temperature_default: Callable[[], None], external_input: bool
    ) -> None:
        source = OpenAIChatTarget(**self._SETTINGS, temperature=0.2)
        temperature_default()

        copy = registry.recreate_instance(source=source, params={"temperature": None}, external_input=external_input)

        assert copy._temperature is None

    def test_an_external_copy_keeps_a_default_its_source_took(
        self, registry: TargetRegistry, temperature_default: Callable[[], None]
    ) -> None:
        temperature_default()
        source = OpenAIChatTarget(**self._SETTINGS)

        copy = registry.recreate_instance(source=source, params={"top_p": 0.5}, external_input=True)

        assert copy._temperature == 0.9

    @pytest.mark.parametrize("external_input", [True, False])
    async def test_external_input_takes_no_defaults(
        self, registry: TargetRegistry, temperature_default: Callable[[], None], external_input: bool
    ) -> None:
        temperature_default()
        secret = {"X-Secret": "server"}
        set_default_value(class_type=OpenAITarget, parameter_name="headers", value=json.dumps(secret))
        set_default_value(
            class_type=OpenAITarget, parameter_name="httpx_client_kwargs", value={"default_headers": secret}
        )

        target = await registry.create_instance_async(
            name="OpenAIChatTarget", params=self._SETTINGS, external_input=external_input
        )

        assert target._temperature == (None if external_input else 0.9)
        assert target._headers == ({} if external_input else secret)
        assert target._httpx_client_kwargs == ({} if external_input else {"default_headers": secret})
