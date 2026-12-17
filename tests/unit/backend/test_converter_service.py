# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for backend converter service.
"""

import asyncio
import base64
import codecs
import json
from collections.abc import AsyncGenerator, Iterator
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, call, patch
from urllib.parse import quote, urlencode

import pytest
from azure.core.exceptions import AzureError
from fastapi import FastAPI, HTTPException, Request
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from pyrit import converter
from pyrit.backend.main import app
from pyrit.backend.models import (
    ConverterPreviewRequest,
    CreateConverterRequest,
)
from pyrit.backend.models.converters import ConverterSaveabilityRequest
from pyrit.backend.routes import converters as converter_routes
from pyrit.backend.services import (
    ConverterService,
    get_converter_service,
)
from pyrit.backend.services.saved_entries import SavedEntryRemovalError
from pyrit.backend.services.saved_entry_restore import build_saved_entry_async
from pyrit.common import apply_defaults, reset_default_values, set_default_value
from pyrit.converter import (
    AzureSpeechTextToAudioConverter,
    Base64Converter,
    BinaryConverter,
    CaesarConverter,
    ColloquialWordswapConverter,
    ImageCompressionConverter,
    QRCodeConverter,
    RepeatTokenConverter,
    RolePlayToolCallConverter,
    ROT13Converter,
    SearchReplaceConverter,
    SelectiveTextConverter,
    SuffixAppendConverter,
    TokenSelectionStrategy,
    TranslationConverter,
    get_converter_modalities,
)
from pyrit.memory import AzureBlobStorageIO, CentralMemory, MemoryInterface
from pyrit.models import ComponentIdentifier, PromptDataType, SeedPrompt
from pyrit.models.catalog import (
    ComponentRecipe,
    RegistryEntryOrigin,
    RegistryRecipeKind,
    RegistryRestoreReport,
    RestoreFailureReason,
    SavedEntryOwner,
)
from pyrit.models.component_spec import SourceInstanceSpec
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import PromptTarget
from pyrit.registry import (
    ConverterRegistry,
    NotSaveableError,
    SavedEntryConflictError,
    SavedEntryStorageError,
    TargetRegistry,
)
from pyrit.registry.instance_registry import (
    SAVED_ENTRY_METADATA_KEY,
    RegistryNameTakenError,
    registration_origin,
)
from pyrit.registry.registry_recipe_restore import RegistryRecipeRestorer
from pyrit.registry.registry_recipe_storage import RegistryRecipeStorage
from unit.async_utils import TEST_WATCHDOG_SECONDS
from unit.mocks import MockPromptTarget

_TOKEN_BIJECTION_VOCAB = (
    "cat",
    "dog",
    "fox",
    "run",
    "jump",
    "tree",
    "fish",
    "bird",
    "rock",
    "sand",
    "moon",
    "star",
    "rain",
    "wind",
    "fire",
    "lake",
    "hill",
    "road",
    "farm",
    "town",
    "book",
    "door",
    "hand",
    "face",
    "mind",
    "body",
)


class _MockTokenizerWithVocab:
    def get_vocab(self) -> dict[str, int]:
        """Return enough valid whole-word tokens for TokenBijectionConverter."""
        return {word: i for i, word in enumerate(_TOKEN_BIJECTION_VOCAB)}


def _make_data_uri(*, mime_type: str, content: bytes) -> str:
    """Build a base64 data URI for constructor-upload tests."""
    return f"data:{mime_type};base64,{base64.b64encode(content).decode('ascii')}"


def _route_request() -> Request:
    return Request({"type": "http", "app": FastAPI(), "method": "POST", "path": "/api/converters", "headers": []})


@pytest.fixture(autouse=True)
def reset_registry():
    """Reset the converter registry before each test."""
    ConverterRegistry.reset_registry_singleton()
    yield
    ConverterRegistry.reset_registry_singleton()


@pytest.fixture
async def upload_service() -> AsyncGenerator[ConverterService, None]:
    service = ConverterService()
    try:
        yield service
    finally:
        await service.close_async()


@pytest.mark.usefixtures("patch_central_database")
class TestSaveSourceConverter:
    async def test_source_can_be_resolved_after_rename(self, upload_service: ConverterService) -> None:
        source = CaesarConverter(caesar_offset=1)
        registry = upload_service._registry
        registry.instances.register(source, name="renamed")
        spec = SourceInstanceSpec(
            source_name="old_name", source_hash=source.get_identifier().hash, params={"caesar_offset": 7}
        )
        saved = await upload_service.create_converter_async(
            request=CreateConverterRequest(name="saved", type="CaesarConverter", source=spec)
        )
        assert saved.identifier.params["caesar_offset"] == 7
        assert registry.instances.get("renamed") is source

    async def test_save_retains_source_inputs_without_changing_source(self, upload_service: ConverterService) -> None:
        target = MockPromptTarget()
        source = TranslationConverter(converter_target=target, language="French", max_retries=7)
        registry = upload_service._registry
        registry.instances.register(source, name="translation")
        spec = SourceInstanceSpec(
            source_name="translation", source_hash=source.get_identifier().hash, params={"language": "Spanish"}
        )
        built = await upload_service.create_converter_async(
            request=CreateConverterRequest(type="TranslationConverter", register=False, source=spec)
        )
        spec.effective_hash = built.identifier.hash
        saved = await upload_service.create_converter_async(
            request=CreateConverterRequest(name="saved", type="TranslationConverter", source=spec)
        )
        stored = registry.instances.get("saved")
        assert stored is not source
        assert stored.converter_target is target
        assert stored.get_reconstruction_parameters()["max_retries"] == 7
        assert saved.identifier.hash == built.identifier.hash
        assert source.language == "french"
        assert registry.instances.get("translation") is source
        assert registry.instances.get_names() == ["saved", "translation"]

    @pytest.mark.parametrize("failure", ["missing", "changed", "duplicate"])
    async def test_invalid_source_save_registers_nothing(
        self, *, upload_service: ConverterService, failure: str
    ) -> None:
        registry = upload_service._registry
        source = CaesarConverter(caesar_offset=1)
        registry.instances.register(source, name="source")
        spec = SourceInstanceSpec(
            source_name="source", source_hash=source.get_identifier().hash, params={"caesar_offset": 7}
        )
        name = "saved"
        if failure == "missing":
            registry.instances.unregister("source")
        elif failure == "changed":
            spec.source_hash = "changed"
        elif failure == "duplicate":
            name = "source"
        before = registry.instances.get_names()
        with pytest.raises(ValueError):
            await upload_service.create_converter_async(
                request=CreateConverterRequest(name=name, type="CaesarConverter", source=spec)
            )
        assert registry.instances.get_names() == before
        assert source.get_identifier().params["caesar_offset"] == 1

    def test_source_registration_rejects_two_parameter_forms(self) -> None:
        with pytest.raises(ValidationError, match="Use source.params"):
            CreateConverterRequest(
                name="saved",
                type="CaesarConverter",
                params={"caesar_offset": 3},
                source=SourceInstanceSpec(source_name="source", source_hash="hash", params={}),
            )

    @pytest.mark.parametrize("first_deleted", ["source", "saved"])
    async def test_source_upload_remains_until_last_owner_is_deleted(
        self, *, upload_service: ConverterService, first_deleted: str
    ) -> None:
        source = await upload_service.create_converter_async(
            request=CreateConverterRequest(
                name="source",
                type="ImageOverlayConverter",
                params={"base_image": _make_data_uri(mime_type="image/png", content=b"image")},
            )
        )
        spec = SourceInstanceSpec(
            source_name="source", source_hash=source.identifier.hash, params={}, effective_hash=source.identifier.hash
        )
        saved = await upload_service.create_converter_async(
            request=CreateConverterRequest(name="saved", type="ImageOverlayConverter", source=spec)
        )
        path = Path(saved.identifier.model_dump()["base_image"])
        assert saved.identifier.hash == source.identifier.hash
        assert await upload_service.delete_converter_async(converter_id=first_deleted)
        assert path.read_bytes() == b"image"
        remaining = "saved" if first_deleted == "source" else "source"
        assert await upload_service.delete_converter_async(converter_id=remaining)
        assert not path.exists()

    async def test_save_during_upload_deletion_does_not_register_a_broken_converter(
        self, upload_service: ConverterService
    ) -> None:
        source = await upload_service.create_converter_async(
            request=CreateConverterRequest(
                name="source",
                type="ImageOverlayConverter",
                params={"base_image": _make_data_uri(mime_type="image/png", content=b"image")},
            )
        )
        spec = SourceInstanceSpec(source_name="source", source_hash=source.identifier.hash, params={})
        deleting = asyncio.Event()
        built = asyncio.Event()
        release = asyncio.Event()
        remove = upload_service._remove_owned_artifacts_async
        build = upload_service._build_instance_from_object

        async def pause_deletion_async(*, paths: list[Path]) -> None:
            deleting.set()
            await asyncio.wait_for(release.wait(), timeout=TEST_WATCHDOG_SECONDS)
            await remove(paths=paths)

        def signal_build(
            *, converter_id: str, converter_obj: object, origin: RegistryEntryOrigin | None = None
        ) -> object:
            result = build(converter_id=converter_id, converter_obj=converter_obj, origin=origin)
            built.set()
            return result

        with (
            patch.object(upload_service, "_remove_owned_artifacts_async", side_effect=pause_deletion_async),
            patch.object(upload_service, "_build_instance_from_object", side_effect=signal_build),
        ):
            deletion = asyncio.create_task(upload_service.delete_converter_async(converter_id="source"))
            await asyncio.wait_for(deleting.wait(), timeout=TEST_WATCHDOG_SECONDS)
            save = asyncio.create_task(
                upload_service.create_converter_async(
                    request=CreateConverterRequest(name="saved", type="ImageOverlayConverter", source=spec)
                )
            )
            try:
                await asyncio.wait_for(built.wait(), timeout=TEST_WATCHDOG_SECONDS)
            finally:
                release.set()
            assert await asyncio.wait_for(deletion, timeout=TEST_WATCHDOG_SECONDS)
            with pytest.raises(ValueError, match="missing or ambiguous"):
                await asyncio.wait_for(save, timeout=TEST_WATCHDOG_SECONDS)
        assert upload_service._registry.instances.get_names() == []


@pytest.mark.parametrize(
    "params",
    [
        {"bits_per_char": "invalid"},
        {"bits_per_char": 12},
        {"word_selection_strategy": {"type": "random"}},
        {"word_selection_strategy": {"type": "regex", "parameters": {"pattern": "["}}},
    ],
)
async def test_converter_input_errors_return_400_async(
    upload_service: ConverterService, params: dict[str, object]
) -> None:
    with patch.object(converter_routes, "get_converter_service", return_value=upload_service):
        with pytest.raises(HTTPException) as exc:
            await converter_routes.create_converter(
                body=CreateConverterRequest(name="invalid_binary", type="BinaryConverter", params=params),
                request=_route_request(),
            )
    assert exc.value.status_code == 400
    assert next(iter(params)) in exc.value.detail


@pytest.mark.parametrize("converter_type", ["AzureSpeechTextToAudioConverter", "AzureSpeechAudioToTextConverter"])
async def test_speech_converter_region_must_be_a_region_name_async(
    upload_service: ConverterService, converter_type: str
) -> None:
    with patch.object(converter_routes, "get_converter_service", return_value=upload_service):
        with pytest.raises(HTTPException) as exc:
            await converter_routes.create_converter(
                body=CreateConverterRequest(
                    name="speech", type=converter_type, params={"azure_speech_region": "example.com#"}
                ),
                request=_route_request(),
            )
    assert exc.value.status_code == 400
    assert "azure_speech_region must be an Azure region name" in exc.value.detail


async def test_binary_creation_from_metadata_and_selection_async(upload_service: ConverterService) -> None:
    types = await upload_service.list_converter_types_async()
    binary = next(item for item in types.items if item.converter_type == "BinaryConverter")
    bits = next(param for param in binary.parameters if param.name == "bits_per_char").model_dump(mode="json")
    with patch.object(converter_routes, "get_converter_service", return_value=upload_service):
        result = await converter_routes.create_converter(
            request=_route_request(),
            body=CreateConverterRequest(
                type="BinaryConverter",
                name="selected_binary",
                params={
                    "bits_per_char": bits["default"],
                    "word_selection_strategy": {"type": "indices", "parameters": {"indices": [1]}},
                },
            ),
        )
    instance = upload_service.get_converter_object(converter_id=result.converter_id)
    converted = await instance.convert_async(prompt="a b")
    assert converted.output_text == "a 0000000000100000 0000000001100010"


async def test_unexpected_constructor_type_error_returns_500_async(upload_service: ConverterService) -> None:
    class BrokenBinary(BinaryConverter):
        def __init__(self) -> None:
            raise TypeError("constructor bug")

    upload_service._registry.register_class(BrokenBinary)
    with patch.object(converter_routes, "get_converter_service", return_value=upload_service):
        with pytest.raises(HTTPException) as exc:
            await converter_routes.create_converter(
                body=CreateConverterRequest(name="broken_binary", type="BrokenBinary"), request=_route_request()
            )
    assert exc.value.status_code == 500
    assert "constructor bug" in exc.value.detail


class TestListConverters:
    """Tests for ConverterService.list_converters method."""

    async def test_list_converters_returns_empty_when_no_converters(self) -> None:
        """Test that list_converters returns empty list when no converters exist."""
        service = ConverterService()

        result = await service.list_converters_async()

        assert result.items == []

    async def test_list_converters_returns_converters_from_registry(self) -> None:
        """Test that list_converters returns converters from registry with full params."""
        service = ConverterService()

        mock_converter = MagicMock(spec=converter.Converter)
        mock_identifier = ComponentIdentifier(
            class_name="MockConverter",
            class_module="tests.unit.backend.test_converter_service",
            params={
                "supported_input_types": ("text",),
                "supported_output_types": ("text",),
                "param1": "value1",
                "param2": 42,
            },
        )
        mock_converter.get_identifier.return_value = mock_identifier
        service._registry.instances.register(mock_converter, name="conv-1")

        result = await service.list_converters_async()

        assert len(result.items) == 1
        assert result.items[0].converter_id == "conv-1"
        assert result.items[0].identifier.class_name == "MockConverter"
        assert result.items[0].identifier.supported_input_types == ["text"]
        assert result.items[0].identifier.supported_output_types == ["text"]
        assert result.items[0].identifier.params["param1"] == "value1"
        assert result.items[0].identifier.params["param2"] == 42


@pytest.mark.usefixtures("patch_central_database")
async def test_editing_preserves_target_and_non_identity_constructor_values_async(
    upload_service: ConverterService,
) -> None:
    target = MockPromptTarget()
    with patch.object(TargetRegistry, "get_registry_singleton", return_value=TargetRegistry()):
        TargetRegistry.get_registry_singleton().instances.register(target, name="source_chat")
        source = TranslationConverter(
            converter_target=target, language="French", max_retries=8, max_wait_time_in_seconds=17
        )
        upload_service._registry.instances.register(source, name="translation")
        instance = await upload_service.get_converter_async(converter_id="translation")
        assert instance is not None
        assert instance.reconstructable
        assert instance.identifier.converter_target == target.get_identifier()
        assert instance.identifier.params["language"] == "french"
        assert "max_retries" not in instance.identifier.params
        edited = upload_service._registry.recreate_instance(
            source=source, params={"language": "Spanish"}, external_input=True
        )
        inputs = edited.get_reconstruction_parameters()
        assert inputs["converter_target"] is target
        assert inputs["max_retries"] == 8
        assert inputs["max_wait_time_in_seconds"] == 17


@pytest.mark.usefixtures("patch_central_database")
async def test_role_play_editor_receives_full_system_prompt_async(upload_service: ConverterService) -> None:
    target = MockPromptTarget()
    with patch.object(TargetRegistry, "get_registry_singleton", return_value=TargetRegistry()):
        TargetRegistry.get_registry_singleton().instances.register(target, name="source_chat")
        source = RolePlayToolCallConverter(
            converter_target=target,
            valid_call="read spec",
            action_desired="publish report",
        )
        upload_service._registry.instances.register(source, name="role_play")
        instance = await upload_service.get_converter_async(converter_id="role_play")
        assert instance is not None
        assert instance.reconstructable
        prompt = instance.identifier.params["system_prompt"]
        assert isinstance(prompt, str)
        assert "Return only the rewritten pipeline text." in prompt
        assert "{{ objective }}" in prompt
        types = await upload_service.list_converter_types_async()
        entry = next(item for item in types.items if item.converter_type == "RolePlayToolCallConverter")
        parameter = next(item for item in entry.parameters if item.name == "system_prompt")
        assert parameter.type_name == "str"
        assert parameter.multiline
        assert parameter.default == prompt


@pytest.mark.usefixtures("patch_central_database")
async def test_speech_copies_keep_their_source_connection_async(upload_service: ConverterService) -> None:
    source = AzureSpeechTextToAudioConverter(azure_speech_region="eastus", azure_speech_key="source-key")
    upload_service._registry.instances.register(source, name="speech")
    spec = SourceInstanceSpec(
        source_name="speech", source_hash=source.get_identifier().hash, params={"azure_speech_region": "westus2"}
    )

    instance = await upload_service.get_converter_async(converter_id="speech")
    assert instance is not None
    assert {parameter.name for parameter in instance.parameters} >= {"synthesis_voice_name"}
    assert not {parameter.name for parameter in instance.parameters} & source.COPY_LOCKED_PARAMETER_NAMES
    with pytest.raises(ValueError, match="can't set azure_speech_region"):
        await upload_service.create_converter_async(
            request=CreateConverterRequest(type="AzureSpeechTextToAudioConverter", register=False, source=spec)
        )
    with pytest.raises(ValueError, match="can't set azure_speech_region"):
        await upload_service.create_converter_async(
            request=CreateConverterRequest(
                type="AzureSpeechTextToAudioConverter", register=True, name="moved_speech", source=spec
            )
        )
    assert upload_service._registry.instances.get("moved_speech") is None
    # The preview runs the converter, so keep a regression from reaching the Speech service.
    with (
        patch.object(AzureSpeechTextToAudioConverter, "convert_async", new_callable=AsyncMock) as convert,
        pytest.raises(ValueError, match="can't set azure_speech_region"),
    ):
        await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(original_value="hello", converter_ids=["speech"], converter_specs=[spec])
        )
    convert.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("custom", [False, True])
async def test_translation_editor_receives_the_effective_prompt_without_changing_identity_async(
    upload_service: ConverterService, custom: bool
) -> None:
    prompt = SeedPrompt(value="Translate to {{ language }}.", parameters=["language"]) if custom else None
    kwargs = {"prompt_template": prompt} if custom else {}
    source = TranslationConverter(converter_target=MockPromptTarget(), language="French", **kwargs)
    identity = source.get_identifier()
    upload_service._registry.instances.register(source, name="translation")
    instance = await upload_service.get_converter_async(converter_id="translation")
    assert instance is not None
    parameter = next(parameter for parameter in instance.parameters if parameter.name == "prompt_template")
    expected = prompt.value if prompt is not None else TranslationConverter.DEFAULT_PROMPT_TEMPLATE.value
    assert parameter.default == expected
    assert parameter.multiline
    assert instance.identifier.hash == identity.hash
    assert source.get_identifier() == identity
    edited = upload_service._registry.recreate_instance(
        source=source, params={"prompt_template": "New instructions for {{ language }}."}, external_input=True
    )
    assert edited.system_prompt == "New instructions for French."


class TestListConverterTypes:
    """Tests for ConverterService.list_converter_types_async method."""

    async def test_list_converter_types_returns_known_converter_types(self) -> None:
        """Test that the converter type projection exposes available converter classes."""
        service = ConverterService()

        result = await service.list_converter_types_async()

        converter_types = [item.converter_type for item in result.items]
        assert "Base64Converter" in converter_types
        assert "CaesarConverter" in converter_types

    async def test_list_converter_types_includes_supported_types(self) -> None:
        """Test that type entries include supported input and output types."""
        service = ConverterService()

        result = await service.list_converter_types_async()

        base64_entry = next(item for item in result.items if item.converter_type == "Base64Converter")
        assert "text" in base64_entry.supported_input_types
        assert "text" in base64_entry.supported_output_types

    async def test_types_omit_converters_that_need_python_objects(self) -> None:
        """Converters whose required parameters take Python objects cannot be built from the API."""
        service = ConverterService()

        result = await service.list_converter_types_async()

        converter_types = [item.converter_type for item in result.items]
        assert "Base64Converter" in converter_types
        assert "SearchReplaceConverter" in converter_types
        assert "SelectiveTextConverter" not in converter_types
        assert "TextJailbreakConverter" not in converter_types

    async def test_types_serialize_parameter_type(self) -> None:
        """Type entries render the raw annotation into a human-readable type_name."""
        service = ConverterService()

        result = await service.list_converter_types_async()

        caesar_entry = next(item for item in result.items if item.converter_type == "CaesarConverter")
        caesar_param = next(p for p in caesar_entry.parameters if p.name == "caesar_offset")
        assert caesar_param.type_name == "int"

    async def test_types_expose_video_input_without_output_path(self) -> None:
        """The video converter accepts a local path or URL but no caller-controlled destination."""
        service = ConverterService()

        result = await service.list_converter_types_async()

        video_entry = next(item for item in result.items if item.converter_type == "AddImageVideoConverter")
        video_path_param = next(parameter for parameter in video_entry.parameters if parameter.name == "video_path")
        assert video_path_param.type_name == "Path | str"
        assert all(parameter.name != "output_path" for parameter in video_entry.parameters)

    async def test_types_include_registry_reference_params(self) -> None:
        """Type entries surface target references for registry-backed selection."""
        service = ConverterService()

        result = await service.list_converter_types_async()

        persuasion_entry = next(item for item in result.items if item.converter_type == "PersuasionConverter")
        assert persuasion_entry.is_llm_based is True
        target_param = next(param for param in persuasion_entry.parameters if param.name == "converter_target")
        assert target_param.reference_type == "target"

    async def test_types_expose_component_external_inputs(self, upload_service: ConverterService) -> None:
        result = await upload_service.list_converter_types_async()
        parameters = {
            entry.converter_type: {parameter.name for parameter in entry.parameters} for entry in result.items
        }

        assert {
            "GridCompositeConverter",
            "SelectiveTextConverter",
            "TextJailbreakConverter",
            "TokenBijectionConverter",
        }.isdisjoint(parameters)
        assert "font_size" in parameters["AddImageTextConverter"]
        assert {"stopwords", "candidate_words"} <= parameters["SATAMaskingConverter"]
        assert {"existing_docx", "placeholder"} <= parameters["WordDocConverter"]
        assert "existing_pdf" in parameters["PDFConverter"]
        assert "font_color" not in parameters["PDFConverter"]

    async def test_registry_metadata_keeps_parameters_the_api_cannot_set(
        self, upload_service: ConverterService
    ) -> None:
        metadata = upload_service._registry.get_registered_class_metadata("PDFConverter")
        assert metadata is not None
        registry_parameters = {parameter.name: parameter for parameter in metadata.parameters}

        assert registry_parameters["font_color"].type_name == "tuple[int, int, int] | None"
        assert not registry_parameters["font_color"].is_external_input

    async def test_types_describe_parameters_in_the_form_callers_send(self, upload_service: ConverterService) -> None:
        result = await upload_service.list_converter_types_async()
        serialized = {
            (entry.converter_type, parameter["name"]): {
                key: parameter[key] for key in ("type_name", "is_list", "choices", "default", "required")
            }
            for entry in result.items
            for parameter in entry.model_dump(mode="json")["parameters"]
        }

        assert serialized[("AddImageTextConverter", "font_size")] == {
            "type_name": "int",
            "is_list": False,
            "choices": None,
            "default": "15",
            "required": False,
        }
        for name in ("stopwords", "candidate_words"):
            assert serialized[("SATAMaskingConverter", name)] == {
                "type_name": "list[str] | None",
                "is_list": True,
                "choices": None,
                "default": None,
                "required": False,
            }
        registry = {
            (metadata.class_name, parameter.name): parameter.type_name
            for metadata in upload_service._registry.get_all_registered_class_metadata()
            for parameter in metadata.parameters
        }
        assert registry[("AddImageTextConverter", "font_size")] == "int | tuple[int, int]"
        assert registry[("SATAMaskingConverter", "stopwords")] == "collections.abc.Collection[str] | None"

    @pytest.mark.parametrize(
        ("converter_type", "parameter_name", "type_name", "required", "is_list"),
        [
            ("SearchReplaceConverter", "replace", "str", True, False),
            ("DenylistConverter", "denylist", "list[str] | None", False, True),
        ],
    )
    async def test_types_expose_structured_parameters(
        self,
        upload_service: ConverterService,
        converter_type: str,
        parameter_name: str,
        type_name: str,
        required: bool,
        is_list: bool,
    ) -> None:
        types_result = await upload_service.list_converter_types_async()
        types_entry = next(entry for entry in types_result.items if entry.converter_type == converter_type)
        parameter = next(param for param in types_entry.parameters if param.name == parameter_name)

        assert parameter.type_name == type_name
        assert parameter.required is required
        assert parameter.is_list is is_list

    async def test_types_include_path_parameters(self) -> None:
        """Path parameters derived by the registry remain available through REST."""
        service = ConverterService()

        result = await service.list_converter_types_async()

        transparency_entry = next(item for item in result.items if item.converter_type == "TransparencyAttackConverter")
        path_param = next(param for param in transparency_entry.parameters if param.name == "benign_image_path")
        assert path_param.required is True
        assert path_param.type_name == "Path"

    @pytest.mark.parametrize(
        ("converter_type", "parameter_name"),
        [
            ("AddImageTextConverter", "img_to_add"),
            ("AddImageTextConverter", "font_name"),
            ("AddTextImageConverter", "font_name"),
            ("ColloquialWordswapConverter", "wordswap_path"),
            ("ImagePromptStyleConverter", "filter_path"),
            ("PDFConverter", "existing_pdf"),
            ("TransparencyAttackConverter", "benign_image_path"),
        ],
    )
    async def test_local_constructor_files_use_path_parameters(self, converter_type: str, parameter_name: str) -> None:
        service = ConverterService()

        result = await service.list_converter_types_async()

        entry = next(item for item in result.items if item.converter_type == converter_type)
        parameter = next(item for item in entry.parameters if item.name == parameter_name)
        assert parameter.is_path is True

    @pytest.mark.parametrize(
        ("converter_type", "parameter_name"),
        [("AddImageVideoConverter", "video_path"), ("ImageOverlayConverter", "base_image")],
    )
    async def test_types_include_path_or_str_parameters(self, converter_type: str, parameter_name: str) -> None:
        service = ConverterService()

        result = await service.list_converter_types_async()

        entry = next(item for item in result.items if item.converter_type == converter_type)
        parameter = next(item for item in entry.parameters if item.name == parameter_name)
        assert parameter.type_name == "Path | str"
        assert parameter.is_path_or_str is True


class TestGetConverter:
    """Tests for ConverterService.get_converter method."""

    async def test_get_converter_returns_none_for_nonexistent(self) -> None:
        """Test that get_converter returns None for non-existent converter."""
        service = ConverterService()

        result = await service.get_converter_async(converter_id="nonexistent-id")

        assert result is None

    async def test_get_converter_returns_converter_from_registry(self) -> None:
        """Test that get_converter returns converter built from registry object."""
        service = ConverterService()

        mock_converter = MagicMock(spec=converter.Converter)
        mock_identifier = ComponentIdentifier(
            class_name="MockConverter",
            class_module="tests.unit.backend.test_converter_service",
            params={
                "supported_input_types": ("text",),
                "supported_output_types": ("text",),
                "param1": "value1",
            },
        )
        mock_converter.get_identifier.return_value = mock_identifier
        service._registry.instances.register(mock_converter, name="conv-1")

        result = await service.get_converter_async(converter_id="conv-1")

        assert result is not None
        assert result.converter_id == "conv-1"
        assert result.identifier.class_name == "MockConverter"


class TestGetConverterObject:
    """Tests for ConverterService.get_converter_object method."""

    def test_get_converter_object_returns_none_for_nonexistent(self) -> None:
        """Test that get_converter_object returns None for non-existent converter."""
        service = ConverterService()

        result = service.get_converter_object(converter_id="nonexistent-id")

        assert result is None

    def test_get_converter_object_returns_object_from_registry(self) -> None:
        """Test that get_converter_object returns the actual converter object."""
        service = ConverterService()
        mock_converter = MagicMock(spec=converter.Converter)
        service._registry.instances.register(mock_converter, name="conv-1")

        result = service.get_converter_object(converter_id="conv-1")

        assert result is mock_converter


class TestCreateConverter:
    """Tests for ConverterService.create_converter method."""

    async def test_create_converter_raises_for_invalid_type(self) -> None:
        """Test that create_converter raises for invalid converter type."""
        service = ConverterService()

        request = CreateConverterRequest(
            name="invalid",
            type="NonExistentConverter",
            params={},
        )

        with pytest.raises(ValueError, match="not found"):
            await service.create_converter_async(request=request)

    async def test_create_converter_rejects_parameters_that_take_python_objects(self) -> None:
        service = ConverterService()
        request = CreateConverterRequest(
            name="jailbreak", type="TextJailbreakConverter", params={"jailbreak_template": {"name": "x"}}
        )

        with pytest.raises(ValueError, match="'jailbreak_template' of 'TextJailbreakConverter' cannot be set"):
            await service.create_converter_async(request=request)

        assert service.get_converter_object(converter_id="jailbreak") is None

    async def test_create_converter_accepts_string_for_string_union_parameter(self) -> None:
        service = ConverterService()
        request = CreateConverterRequest(
            name="replace", type="SearchReplaceConverter", params={"pattern": "a", "replace": "b"}
        )

        result = await service.create_converter_async(request=request)

        assert result.converter_id == "replace"

    async def test_create_converter_success(self) -> None:
        """Test successful converter creation."""
        service = ConverterService()

        request = CreateConverterRequest(
            name="my-base64",
            type="Base64Converter",
            params={},
        )

        result = await service.create_converter_async(request=request)

        assert result.converter_id == "my-base64"
        assert result.identifier.class_name == "Base64Converter"
        assert result.is_llm_based is False

    async def test_create_converter_supports_deprecated_task_framing_converter(self) -> None:
        """Deprecated TaskFramingConverter stays creatable by type until its removal in 1.4.0."""
        service = ConverterService()

        request = CreateConverterRequest(
            name="task-framing",
            type="TaskFramingConverter",
            params={"task_template": "Example {{ prompt }}"},
        )

        with pytest.warns(
            DeprecationWarning, match=r"TaskFramingConverter is deprecated and will be removed in 1\.4\.0"
        ):
            result = await service.create_converter_async(request=request)

        assert result.identifier.class_name == "TaskFramingConverter"
        converter_obj = service.get_converter_object(converter_id=result.converter_id)
        converted = await converter_obj.convert_async(prompt="x")
        assert converted.output_text == "Example x"

    async def test_create_converter_registers_in_registry(self) -> None:
        """Test that create_converter registers object in registry."""
        service = ConverterService()

        request = CreateConverterRequest(
            name="base64",
            type="Base64Converter",
            params={},
        )

        result = await service.create_converter_async(request=request)

        # Object should be retrievable from registry
        converter_obj = service.get_converter_object(converter_id=result.converter_id)
        assert converter_obj is not None

    async def test_create_converter_requires_a_registry_name(self) -> None:
        with pytest.raises(ValidationError):
            CreateConverterRequest(type="Base64Converter", params={})  # type: ignore[call-arg]

    async def test_create_converter_rejects_duplicate_name(self) -> None:
        service = ConverterService()
        original = Base64Converter()
        service._registry.instances.register(original, name="shared-name")
        request = CreateConverterRequest(name="shared-name", type="CaesarConverter", params={})

        with pytest.raises(ValueError, match="already exists"):
            await service.create_converter_async(request=request)

        assert service.get_converter_object(converter_id="shared-name") is original

    @pytest.mark.parametrize("name", ["preview", "types"])
    async def test_create_converter_rejects_reserved_route_name(self, name: str) -> None:
        service = ConverterService()
        request = CreateConverterRequest(name=name, type="Base64Converter", params={})

        with pytest.raises(ValueError, match="reserved"):
            await service.create_converter_async(request=request)

    @pytest.mark.usefixtures("patch_central_database")
    @pytest.mark.parametrize(
        ("converter_type", "name_parameter", "file_text", "message"),
        [
            ("PersuasionConverter", "persuasion_technique", 'value: "A file"\n', "does not exist or is not supported"),
            ("ImagePromptStyleConverter", "filter_name", "style_instructions: x\nvariations:\n  v1: d\n", "not found"),
        ],
    )
    async def test_create_converter_refuses_a_template_name_that_names_a_file(
        self, tmp_path: Path, converter_type: str, name_parameter: str, file_text: str, message: str
    ) -> None:
        (tmp_path / "other.yaml").write_text(file_text)
        service = ConverterService()
        request = CreateConverterRequest(
            name="named_file",
            type=converter_type,
            params={"converter_target": "chat", name_parameter: str(tmp_path / "other")},
        )

        with patch.object(TargetRegistry, "get_registry_singleton", return_value=TargetRegistry()):
            TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="chat")
            with pytest.raises(ValueError, match=message):
                await service.create_converter_async(request=request)

        assert service.get_converter_object(converter_id="named_file") is None


class TestDeleteConverter:
    """Tests for ConverterService.delete_converter_async."""

    async def test_delete_converter_removes_registered_instance(self) -> None:
        service = ConverterService()
        converter_obj = Base64Converter()
        service._registry.instances.register(converter_obj, name="conv-1")

        assert await service.delete_converter_async(converter_id="conv-1") is True
        assert service.get_converter_object(converter_id="conv-1") is None

    async def test_delete_converter_returns_false_when_missing(self) -> None:
        service = ConverterService()

        assert await service.delete_converter_async(converter_id="missing") is False

    async def test_delete_converter_preserves_replacement_registered_during_cleanup(self) -> None:
        service = ConverterService()
        original = Base64Converter()
        replacement = Base64Converter()
        service._registry.instances.register(original, name="converter")

        async def replace_during_cleanup_async(*, paths: list[Path]) -> None:
            assert paths == []
            original_entry = service._registry.instances.get_entry("converter")
            assert original_entry is not None
            service._registry.instances.unregister("converter", expected_entry=original_entry)
            service._registry.instances.register(replacement, name="converter")

        with patch.object(service, "_remove_owned_artifacts_async", side_effect=replace_during_cleanup_async):
            removed = await service.delete_converter_async(converter_id="converter")

        assert removed is False
        assert service._registry.instances.get("converter") is replacement

    async def test_delete_converter_removes_only_explicitly_owned_uploads(
        self, upload_service: ConverterService
    ) -> None:
        service = upload_service
        data_uri = _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")
        request = CreateConverterRequest(name="pdf", type="PDFConverter", params={"existing_pdf": data_uri})

        await service.create_converter_async(request=request)
        entry = service._registry.instances.get_entry("pdf")
        assert entry is not None
        owned_path = Path(entry.metadata["owned_artifact_paths"][0])
        assert owned_path.is_file()

        assert await service.delete_converter_async(converter_id="pdf") is True

        assert not owned_path.exists()
        assert service._upload_path.is_dir()

    async def test_delete_converter_does_not_infer_ownership_from_instance_paths(self, tmp_path: Path) -> None:
        service = ConverterService()
        existing_pdf = tmp_path / "caller-owned.pdf"
        existing_pdf.write_bytes(b"%PDF-1.4\n")
        service._registry.create_named_instance(
            name="pdf",
            type_name="PDFConverter",
            params={"existing_pdf": existing_pdf},
        )

        assert await service.delete_converter_async(converter_id="pdf") is True
        assert existing_pdf.is_file()


class TestPersistDataUriParams:
    """Tests for ConverterService._persist_data_uri_params_async (registry-metadata driven)."""

    @pytest.mark.parametrize(
        ("converter_type", "parameter_name", "mime_type", "extension"),
        [
            ("AddImageVideoConverter", "video_path", "video/mp4", ".mp4"),
            ("ImageOverlayConverter", "base_image", "image/png", ".png"),
        ],
    )
    async def test_create_with_path_or_str_upload(
        self,
        upload_service: ConverterService,
        converter_type: str,
        parameter_name: str,
        mime_type: str,
        extension: str,
    ) -> None:
        content = b"uploaded content"
        response = await upload_service.create_converter_async(
            request=CreateConverterRequest(
                name="uploaded",
                type=converter_type,
                params={parameter_name: _make_data_uri(mime_type=mime_type, content=content)},
            )
        )

        entry = upload_service._registry.instances.get_entry(response.converter_id)
        assert entry is not None
        path = Path(entry.instance.get_identifier().params[parameter_name])
        assert path.parent == upload_service._upload_path
        assert path.suffix == extension
        assert path.read_bytes() == content
        assert entry.metadata["owned_artifact_paths"] == [str(path)]
        assert await upload_service.delete_converter_async(converter_id=response.converter_id)
        assert not path.exists()

    @pytest.mark.parametrize(
        ("converter_type", "parameter_name", "extension"),
        [("AddImageVideoConverter", "video_path", "mp4"), ("ImageOverlayConverter", "base_image", "png")],
    )
    async def test_create_with_path_or_str_url(
        self, upload_service: ConverterService, converter_type: str, parameter_name: str, extension: str
    ) -> None:
        url = f"https://account.blob.core.windows.net/container/input.{extension}"
        response = await upload_service.create_converter_async(
            request=CreateConverterRequest(name="remote", type=converter_type, params={parameter_name: url})
        )

        entry = upload_service._registry.instances.get_entry(response.converter_id)
        assert entry is not None
        assert entry.instance.get_identifier().params[parameter_name] == url
        assert entry.metadata["owned_artifact_paths"] == []
        assert list(upload_service._upload_path.iterdir()) == []
        assert await upload_service.delete_converter_async(converter_id=response.converter_id)

    @pytest.mark.usefixtures("patch_central_database")
    async def test_variants_and_previews_accept_uploaded_path_overrides(self, upload_service: ConverterService) -> None:
        source = ColloquialWordswapConverter(deterministic=True)
        upload_service._registry.instances.register(source, name="wordswap")
        spec = SourceInstanceSpec(
            source_name="wordswap",
            source_hash=source.get_identifier().hash,
            params={"wordswap_path": _make_data_uri(mime_type="application/yaml", content=b"hello:\n  - wassup\n")},
        )

        variant = await upload_service.create_converter_async(
            request=CreateConverterRequest(type="ColloquialWordswapConverter", register=False, source=spec)
        )
        preview = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value="hello there", converter_ids=["wordswap"], converter_specs=[spec]
            )
        )

        assert variant.identifier.params["substitution_keys"] == ["hello"]
        assert preview.converted_value == "wassup there"
        assert list(upload_service._upload_path.iterdir()) == []

    @pytest.mark.usefixtures("patch_central_database")
    @pytest.mark.parametrize(
        ("changes", "keeps_file"), [({}, True), ({"wordswap_path": None}, False), ({"wordswap_path": ""}, False)]
    )
    async def test_variants_and_previews_drop_the_sources_file_only_when_it_is_left_empty(
        self, upload_service: ConverterService, tmp_path: Path, changes: dict[str, str | None], keeps_file: bool
    ) -> None:
        swaps = tmp_path / "swaps.yaml"
        swaps.write_text("hello:\n  - wassup\n", encoding="utf-8")
        source = ColloquialWordswapConverter(deterministic=True, wordswap_path=swaps)
        upload_service._registry.instances.register(source, name="wordswap")
        spec = SourceInstanceSpec(source_name="wordswap", source_hash=source.get_identifier().hash, params=changes)

        variant = await upload_service.create_converter_async(
            request=CreateConverterRequest(type="ColloquialWordswapConverter", register=False, source=spec)
        )
        preview = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value="hello there", converter_ids=["wordswap"], converter_specs=[spec]
            )
        )

        assert variant.identifier.params.get("wordswap_path") == (str(swaps) if keeps_file else None)
        assert preview.converted_value == ("wassup there" if keeps_file else "hello there")
        assert source.get_identifier().params["wordswap_path"] == str(swaps)

    @pytest.mark.usefixtures("patch_central_database")
    async def test_variants_and_previews_reject_server_path_overrides(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        source = ColloquialWordswapConverter(deterministic=True)
        upload_service._registry.instances.register(source, name="wordswap")
        server_file = tmp_path / "server.yaml"
        server_file.write_text("hello:\n  - leaked\n", encoding="utf-8")
        spec = SourceInstanceSpec(
            source_name="wordswap", source_hash=source.get_identifier().hash, params={"wordswap_path": str(server_file)}
        )

        with pytest.raises(ValueError, match="'wordswap_path' must be uploaded as a data URI"):
            await upload_service.create_converter_async(
                request=CreateConverterRequest(type="ColloquialWordswapConverter", register=False, source=spec)
            )
        with pytest.raises(ValueError, match="'wordswap_path' must be uploaded as a data URI"):
            await upload_service.create_converter_async(
                request=CreateConverterRequest(
                    type="ColloquialWordswapConverter", register=True, name="saved_wordswap", source=spec
                )
            )
        assert upload_service._registry.instances.get("saved_wordswap") is None
        with pytest.raises(ValueError, match="'wordswap_path' must be uploaded as a data URI"):
            await upload_service.preview_conversion_async(
                request=ConverterPreviewRequest(
                    original_value="hello", converter_ids=["wordswap"], converter_specs=[spec]
                )
            )

    @pytest.mark.parametrize("value", [r"C:\server\input.mp4", "input.mp4", "https://example.org/input.mp4", 123])
    async def test_path_or_str_rest_rejects_non_upload_non_blob_values(
        self, upload_service: ConverterService, value: object
    ) -> None:
        with pytest.raises(ValueError, match="data URI or supplied as an Azure Blob URL"):
            await upload_service.create_converter_async(
                request=CreateConverterRequest(
                    name="invalid", type="AddImageVideoConverter", params={"video_path": value}
                )
            )
        assert upload_service._registry.instances.get_entry("invalid") is None
        assert list(upload_service._upload_path.iterdir()) == []

    async def test_blob_results_storage_limits_path_or_str_urls_to_results_container_media(
        self, upload_service: ConverterService
    ) -> None:
        memory = MagicMock(spec=MemoryInterface)
        memory.results_path = "https://account.blob.core.windows.net/results"
        memory.results_storage_io = MagicMock(spec=AzureBlobStorageIO)
        managed = "https://account.blob.core.windows.net/results/prompt-memory-entries/videos/input.mp4"

        with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
            result, owned_paths = await upload_service._persist_data_uri_params_async(
                converter_type="AddImageVideoConverter", params={"video_path": f"{managed}?sig=caller"}
            )
            with pytest.raises(ValueError, match="results container"):
                await upload_service._persist_data_uri_params_async(
                    converter_type="AddImageVideoConverter",
                    params={"video_path": "https://account.blob.core.windows.net/other/input.mp4"},
                )

        assert result == {"video_path": managed}
        assert owned_paths == []

    async def test_blob_results_storage_accepts_canonical_urls_when_the_container_names_port_443(
        self, upload_service: ConverterService
    ) -> None:
        memory = MagicMock(spec=MemoryInterface)
        memory.results_path = "https://account.blob.core.windows.net:443/results"
        memory.results_storage_io = MagicMock(spec=AzureBlobStorageIO)
        managed = "https://account.blob.core.windows.net/results/prompt-memory-entries/videos/input.mp4"

        with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
            result, owned_paths = await upload_service._persist_data_uri_params_async(
                converter_type="AddImageVideoConverter", params={"video_path": managed}
            )

        assert result == {"video_path": managed}
        assert owned_paths == []

    async def test_plain_string_does_not_enable_upload_handling(self, upload_service: ConverterService) -> None:
        value = _make_data_uri(mime_type="text/plain", content=b"literal suffix")
        result, owned_paths = await upload_service._persist_data_uri_params_async(
            converter_type="SuffixAppendConverter", params={"suffix": value}
        )
        assert result == {"suffix": value}
        assert owned_paths == []

    async def test_persist_data_uri_materializes_path_in_managed_local_directory(
        self, upload_service: ConverterService
    ) -> None:
        """A ``Path`` upload stays local even when CentralMemory storage is not local."""
        service = upload_service
        memory = MagicMock(spec=MemoryInterface)
        memory.results_path = "https://account.blob.core.windows.net/results"
        params = {"existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")}

        with (
            patch.object(CentralMemory, "get_memory_instance", return_value=memory),
            patch("pyrit.backend.services.converter_service.data_serializer_factory") as mock_factory,
        ):
            result, owned_paths = await service._persist_data_uri_params_async(
                converter_type="PDFConverter",
                params=params,
            )

        assert result["existing_pdf"].is_absolute()
        assert result["existing_pdf"].parent == service._upload_path
        assert result["existing_pdf"].suffix == ".pdf"
        assert result["existing_pdf"].read_bytes() == b"%PDF-1.4\n"
        assert owned_paths == [result["existing_pdf"]]
        mock_factory.assert_not_called()

    async def test_persist_data_uri_handles_optional_path_parameters(self) -> None:
        service = ConverterService()
        data_uri = _make_data_uri(mime_type="text/yaml", content=b"hello")
        params = {"wordswap_path": data_uri}

        result, owned_paths = await service._persist_data_uri_params_async(
            converter_type="ColloquialWordswapConverter", params=params
        )
        assert result["wordswap_path"] == owned_paths[0]
        assert owned_paths[0].read_bytes() == b"hello"

    async def test_persist_data_uri_ignores_param_not_on_converter(self) -> None:
        """A data-URI value under a name that is not a constructor param is left unchanged."""
        service = ConverterService()
        with patch("pyrit.backend.services.converter_service.data_serializer_factory") as mock_factory:
            result, owned_paths = await service._persist_data_uri_params_async(
                converter_type="PDFConverter",
                params={"not_a_param": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")},
            )

        assert result["not_a_param"].startswith("data:application/pdf")
        assert owned_paths == []
        mock_factory.assert_not_called()

    async def test_persist_data_uri_noop_for_unregistered_type(self) -> None:
        """When the converter type has no registry metadata, params pass through untouched."""
        service = ConverterService()

        params = {"existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")}

        with patch("pyrit.backend.services.converter_service.data_serializer_factory") as mock_factory:
            result, owned_paths = await service._persist_data_uri_params_async(
                converter_type="NonExistentConverter", params=params
            )

        assert result == params
        assert owned_paths == []
        mock_factory.assert_not_called()

    async def test_persist_data_uri_ignores_non_data_uri_values(self) -> None:
        """Non-upload values remain unchanged for non-Path parameters."""
        service = ConverterService()

        params = {"font_size": 12}

        with patch("pyrit.backend.services.converter_service.data_serializer_factory") as mock_factory:
            result, owned_paths = await service._persist_data_uri_params_async(
                converter_type="PDFConverter", params=params
            )

        assert result == params
        assert owned_paths == []
        mock_factory.assert_not_called()

    async def test_persist_data_uri_keeps_optional_path_none(self) -> None:
        service = ConverterService()

        result, owned_paths = await service._persist_data_uri_params_async(
            converter_type="PDFConverter",
            params={"existing_pdf": None},
        )

        assert result == {"existing_pdf": None}
        assert owned_paths == []

    async def test_persist_data_uri_rejects_server_path_for_path_parameter(self) -> None:
        service = ConverterService()

        with pytest.raises(ValueError, match="must be uploaded as a data URI"):
            await service._persist_data_uri_params_async(
                converter_type="PDFConverter",
                params={"existing_pdf": "C:\\sensitive\\input.pdf"},
            )

    @pytest.mark.parametrize(
        ("mime_type", "expected_suffix"),
        [("text/html", ".html"), ("image/svg+xml", ".svg"), ("application/x-not-real", ".bin")],
    )
    async def test_persist_data_uri_stores_any_content_type(
        self, mime_type: str, expected_suffix: str, upload_service: ConverterService
    ) -> None:
        """Uploads are stored verbatim; restricting content is the media route's job."""
        service = upload_service
        params = {"existing_pdf": _make_data_uri(mime_type=mime_type, content=b"<script>alert(1)</script>")}

        result, owned_paths = await service._persist_data_uri_params_async(converter_type="PDFConverter", params=params)

        assert result["existing_pdf"].suffix == expected_suffix
        assert result["existing_pdf"].read_bytes() == b"<script>alert(1)</script>"
        assert owned_paths == [result["existing_pdf"]]

    async def test_persist_data_uri_rejects_invalid_base64(self, upload_service: ConverterService) -> None:
        service = upload_service
        params = {"existing_pdf": "data:application/pdf;base64,not-base64!!"}

        with pytest.raises(ValueError, match="invalid base64 data"):
            await service._persist_data_uri_params_async(converter_type="PDFConverter", params=params)

        assert list(service._upload_path.iterdir()) == []

    async def test_persist_data_uri_rejects_non_base64_data_uri(self, upload_service: ConverterService) -> None:
        service = upload_service
        params = {"existing_pdf": "data:text/plain,hello"}

        with pytest.raises(ValueError, match="must be a base64 data URI"):
            await service._persist_data_uri_params_async(converter_type="PDFConverter", params=params)

        assert list(service._upload_path.iterdir()) == []

    @pytest.mark.parametrize(
        ("data_uri", "expected_bytes", "expected_suffix"),
        [
            ("data:text/plain;charset=utf-8;base64,SGVsbG8=", b"Hello", ".txt"),
            ("data:image/png;name=test.png;base64,iVBORw0KGgo=", b"\x89PNG\r\n\x1a\n", ".png"),
            ("DATA:text/plain;BASE64,SGVsbG8=", b"Hello", ".txt"),
            ("data:;base64,SGVsbG8=", b"Hello", ".bin"),
        ],
    )
    async def test_persist_data_uri_accepts_media_type_parameters_and_case_insensitive_scheme(
        self,
        data_uri: str,
        expected_bytes: bytes,
        expected_suffix: str,
        upload_service: ConverterService,
    ) -> None:
        service = upload_service
        params = {"existing_pdf": data_uri}

        result, owned_paths = await service._persist_data_uri_params_async(converter_type="PDFConverter", params=params)

        assert result["existing_pdf"].suffix == expected_suffix
        assert result["existing_pdf"].read_bytes() == expected_bytes
        assert owned_paths == [result["existing_pdf"]]

    @pytest.mark.parametrize(
        "data_uri",
        [
            "data:text/plain;base64",
            "data:text/plain;base64,",
            "data:text/plain;charset=utf-8,hello",
            "data:text/plain;base64;extra,SGVsbG8=",
            "data:text/plain;;base64,SGVsbG8=",
            "data:text/plain;garbage;base64,SGVsbG8=",
            "data:text/plain;base64;base64,SGVsbG8=",
            "data:text/plain;=utf-8;base64,SGVsbG8=",
            "data:text/plain;charset=;base64,SGVsbG8=",
            "data:base64,SGVsbG8=",
        ],
    )
    async def test_persist_data_uri_rejects_malformed_parameters(
        self, data_uri: str, upload_service: ConverterService
    ) -> None:
        service = upload_service
        params = {"existing_pdf": data_uri}

        with pytest.raises(ValueError, match="must be a base64 data URI"):
            await service._persist_data_uri_params_async(converter_type="PDFConverter", params=params)

        assert list(service._upload_path.iterdir()) == []

    async def test_create_converter_cleans_upload_when_creation_fails(self, upload_service: ConverterService) -> None:
        service = upload_service
        params = {
            "existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n"),
            "font_color": [256, 0, 0],
        }
        request = CreateConverterRequest(name="invalid-pdf", type="PDFConverter", params=params)

        with pytest.raises(ValueError, match="'font_color' of 'PDFConverter' cannot be set through the API"):
            await service.create_converter_async(request=request)

        assert service._registry.instances.get("invalid-pdf") is None
        assert list(service._upload_path.iterdir()) == []

    async def test_create_converter_cleans_upload_when_constructor_rejects_value(
        self, upload_service: ConverterService
    ) -> None:
        docx_mime_type = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        request = CreateConverterRequest(
            name="invalid-word-doc",
            type="WordDocConverter",
            params={
                "existing_docx": _make_data_uri(mime_type=docx_mime_type, content=b"PK\x03\x04"),
                "placeholder": "",
            },
        )

        with pytest.raises(ValueError, match="Placeholder must be a non-empty string"):
            await upload_service.create_converter_async(request=request)

        assert upload_service._registry.instances.get("invalid-word-doc") is None
        assert list(upload_service._upload_path.iterdir()) == []

    async def test_create_converter_accepts_scalar_alternative_of_union(self, upload_service: ConverterService) -> None:
        image = BytesIO()
        Image.new("RGB", (8, 8)).save(image, format="PNG")
        request = CreateConverterRequest(
            name="sized-text",
            type="AddImageTextConverter",
            params={"img_to_add": _make_data_uri(mime_type="image/png", content=image.getvalue()), "font_size": 24},
        )

        response = await upload_service.create_converter_async(request=request)

        converter = upload_service.get_converter_object(converter_id=response.converter_id)
        assert converter._font_size == 24

    async def test_create_converter_accepts_word_lists(self, upload_service: ConverterService) -> None:
        request = CreateConverterRequest(
            name="masked",
            type="SATAMaskingConverter",
            params={"stopwords": ["the", "a"], "candidate_words": ["bomb"]},
        )

        response = await upload_service.create_converter_async(request=request)

        strategy_params = upload_service.get_converter_object(
            converter_id=response.converter_id
        )._selection_strategy.get_identifier_params()
        assert strategy_params["stopwords"] == ["a", "the"]
        assert strategy_params["candidate_words"] == ["bomb"]

    @pytest.mark.parametrize("innocuous_image", ["/etc/hosts", "https://example.com/cat.png"])
    async def test_create_converter_rejects_file_collections(
        self, upload_service: ConverterService, innocuous_image: str
    ) -> None:
        request = CreateConverterRequest(
            name="grid",
            type="GridCompositeConverter",
            params={"innocuous_images": [innocuous_image]},
        )

        with pytest.raises(ValueError, match="'innocuous_images' of 'GridCompositeConverter' cannot be set"):
            await upload_service.create_converter_async(request=request)

        assert upload_service._registry.instances.get("grid") is None
        assert list(upload_service._upload_path.iterdir()) == []

    async def test_create_converter_registers_nothing_when_response_mapping_fails(
        self, upload_service: ConverterService
    ) -> None:
        request = CreateConverterRequest(
            name="unmapped-pdf",
            type="PDFConverter",
            params={"existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")},
        )

        with (
            patch(
                "pyrit.backend.services.converter_service.converter_object_to_instance",
                side_effect=RuntimeError("mapping failed"),
            ),
            pytest.raises(RuntimeError, match="mapping failed"),
        ):
            await upload_service.create_converter_async(request=request)

        assert upload_service._registry.instances.get("unmapped-pdf") is None
        assert list(upload_service._upload_path.iterdir()) == []

    async def test_create_converter_rechecks_name_after_upload(self, upload_service: ConverterService) -> None:
        persist_async = upload_service._persist_data_uri_params_async

        async def persist_then_take_name_async(**kwargs: object) -> object:
            result = await persist_async(**kwargs)
            upload_service._registry.instances.register(Base64Converter(), name="taken")
            return result

        request = CreateConverterRequest(
            name="taken",
            type="PDFConverter",
            params={"existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")},
        )
        with (
            patch.object(upload_service, "_persist_data_uri_params_async", side_effect=persist_then_take_name_async),
            patch.object(upload_service._registry, "create_instance") as create_instance,
            pytest.raises(ValueError, match="already exists"),
        ):
            await upload_service.create_converter_async(request=request)

        create_instance.assert_not_called()
        assert list(upload_service._upload_path.iterdir()) == []

    async def test_create_converter_removes_upload_when_registration_fails(
        self, upload_service: ConverterService
    ) -> None:
        request = CreateConverterRequest(
            name="raced-pdf",
            type="PDFConverter",
            params={"existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")},
        )

        with (
            patch.object(
                upload_service._registry.instances, "register", side_effect=ValueError("'raced-pdf' already exists")
            ),
            pytest.raises(ValueError, match="already exists"),
        ):
            await upload_service.create_converter_async(request=request)

        assert list(upload_service._upload_path.iterdir()) == []

    @pytest.mark.parametrize("error", [OSError("write failed"), asyncio.CancelledError()])
    async def test_persist_data_uri_cleans_partial_write(
        self, upload_service: ConverterService, error: BaseException
    ) -> None:
        async def fail_write_async(content: bytes) -> None:
            file_path = mock_open.call_args.args[0]
            await asyncio.to_thread(file_path.write_bytes, content[:3])
            raise error

        request = CreateConverterRequest(
            name="failed-upload",
            type="PDFConverter",
            params={"existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")},
        )
        with patch("pyrit.backend.services.converter_service.aiofiles.open") as mock_open:
            mock_file = mock_open.return_value.__aenter__.return_value
            mock_file.write.side_effect = fail_write_async
            with pytest.raises(type(error)):
                await upload_service.create_converter_async(request=request)

        assert upload_service._registry.instances.get("failed-upload") is None
        assert list(upload_service._upload_path.iterdir()) == []

    async def test_concurrent_uploads_share_one_temporary_directory(self, upload_service: ConverterService) -> None:
        params = {"existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")}
        results = await asyncio.gather(
            upload_service._persist_data_uri_params_async(converter_type="PDFConverter", params=params),
            upload_service._persist_data_uri_params_async(converter_type="PDFConverter", params=params),
        )
        paths = [result["existing_pdf"] for result, _ in results]
        assert paths[0] != paths[1]
        assert all(path.parent == upload_service._upload_path for path in paths)
        assert all(path.read_bytes() == b"%PDF-1.4\n" for path in paths)


class TestConverterServiceCleanup:
    async def test_close_removes_only_owned_inputs(self, upload_service: ConverterService, tmp_path: Path) -> None:
        service = upload_service
        caller_file = tmp_path / "caller-owned.pdf"
        caller_file.write_bytes(b"%PDF-1.4\n")
        service._registry.create_named_instance(
            name="caller-owned",
            type_name="PDFConverter",
            params={"existing_pdf": caller_file},
        )
        service._registry.create_named_instance(name="no-upload", type_name="Base64Converter")
        request = CreateConverterRequest(
            name="owned",
            type="PDFConverter",
            params={"existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")},
        )
        await service.create_converter_async(request=request)
        await service.close_async()

        assert not service._upload_path.exists()
        assert service._registry.instances.get("owned") is None
        assert service._registry.instances.get("caller-owned") is not None
        assert service._registry.instances.get("no-upload") is not None
        assert caller_file.read_bytes() == b"%PDF-1.4\n"

    async def test_close_keeps_other_service_uploads(self, upload_service: ConverterService) -> None:
        other_service = ConverterService()
        try:
            assert upload_service._upload_path != other_service._upload_path
            await other_service.create_converter_async(
                request=CreateConverterRequest(
                    name="other",
                    type="PDFConverter",
                    params={"existing_pdf": _make_data_uri(mime_type="application/pdf", content=b"%PDF-1.4\n")},
                )
            )
            entry = other_service._registry.instances.get_entry("other")
            assert entry is not None
            owned_path = Path(entry.metadata["owned_artifact_paths"][0])

            await upload_service.close_async()

            assert owned_path.read_bytes() == b"%PDF-1.4\n"
            assert other_service._registry.instances.get("other") is entry.instance
        finally:
            await other_service.close_async()

    async def test_close_propagates_cleanup_errors(self, upload_service: ConverterService) -> None:
        with patch.object(upload_service._upload_directory, "cleanup", side_effect=PermissionError("file in use")):
            with pytest.raises(PermissionError, match="file in use"):
                await upload_service.close_async()

        assert upload_service._upload_path.is_dir()


@pytest.mark.usefixtures("patch_central_database")
class TestPreviewConversion:
    """Tests for ConverterService.preview_conversion method."""

    @pytest.mark.parametrize(
        ("start_token", "end_token"),
        [("<<", ">>"), ("[", "]"), ("<|pyrit_start_8f3a|>", "<|pyrit_end_8f3a|>")],
    )
    async def test_preview_conversion_custom_markers_async(
        self, *, upload_service: ConverterService, start_token: str, end_token: str
    ) -> None:
        upload_service._registry.instances.register(Base64Converter(), name="base64")
        upload_service._registry.instances.register(ROT13Converter(), name="rot13")
        original = (
            f"keep ⟪literal⟫ {start_token}{start_token}test{end_token}{end_token} "
            f"/ {start_token}{start_token}test2{end_token}{end_token}"
        )
        partial = f"keep ⟪literal⟫ {start_token}dGVzdA=={end_token} / {start_token}dGVzdDI={end_token}"
        expected = f"keep ⟪literal⟫ {codecs.encode('dGVzdA==', 'rot_13')} / {codecs.encode('dGVzdDI=', 'rot_13')}"
        result = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value=original,
                converter_ids=["base64", "rot13"],
                start_token=start_token,
                end_token=end_token,
            )
        )
        assert result.original_value == original
        assert [step.output_value for step in result.steps] == [partial, expected]
        assert result.converted_value == expected

    @pytest.mark.parametrize("field", ["start_token", "end_token"])
    def test_preview_conversion_rejects_empty_markers(self, *, field: str) -> None:
        with pytest.raises(ValidationError, match=field):
            ConverterPreviewRequest(original_value="test", converter_ids=[], **{field: ""})

    async def test_preview_conversion_raises_for_nonexistent_converter(self) -> None:
        """Test that preview raises ValueError for non-existent converter ID."""
        service = ConverterService()

        request = ConverterPreviewRequest(
            original_value="test",
            original_value_data_type="text",
            converter_ids=["nonexistent"],
        )

        with pytest.raises(ValueError, match="not found"):
            await service.preview_conversion_async(request=request)

    async def test_preview_conversion_with_converter_ids(self) -> None:
        """Test preview with converter IDs."""
        service = ConverterService()

        mock_converter = MagicMock(spec=converter.Converter)
        mock_result = MagicMock()
        mock_result.output_text = "encoded_value"
        mock_result.output_type = "text"
        mock_converter.convert_tokens_async = AsyncMock(return_value=mock_result)
        service._registry.instances.register(mock_converter, name="conv-1")

        request = ConverterPreviewRequest(
            original_value="test",
            original_value_data_type="text",
            converter_ids=["conv-1"],
        )

        result = await service.preview_conversion_async(request=request)

        assert result.original_value == "test"
        assert result.converted_value == "encoded_value"
        assert len(result.steps) == 1
        assert result.steps[0].converter_id == "conv-1"

    @pytest.mark.parametrize(
        ("value", "resolved_value"),
        [
            ("https://example.test/image.png", "https://example.test/image.png"),
            ("/api/media?path={path}", "{path}"),
        ],
    )
    async def test_preview_conversion_resolves_reference_without_persistence(
        self, *, value: str, resolved_value: str, managed_media_path: Path
    ) -> None:
        """Remote and local media references bypass serializer persistence."""
        service = ConverterService()
        value = value.format(path=quote(str(managed_media_path), safe=""))
        resolved_value = resolved_value.format(path=str(managed_media_path))
        request = ConverterPreviewRequest(
            original_value=value,
            original_value_data_type="image_path",
            converter_ids=[],
        )

        with patch("pyrit.backend.services.converter_service.data_serializer_factory") as factory:
            result = await service.preview_conversion_async(request=request)

        assert result.original_value == value
        assert result.converted_value == resolved_value
        factory.assert_not_called()

    async def test_preview_conversion_chains_multiple_converters(self) -> None:
        """Test that preview chains multiple converters."""
        service = ConverterService()

        mock_converter1 = MagicMock(spec=converter.Converter)
        mock_result1 = MagicMock()
        mock_result1.output_text = "step1_output"
        mock_result1.output_type = "text"
        mock_converter1.convert_tokens_async = AsyncMock(return_value=mock_result1)

        mock_converter2 = MagicMock(spec=converter.Converter)
        mock_result2 = MagicMock()
        mock_result2.output_text = "step2_output"
        mock_result2.output_type = "text"
        mock_converter2.convert_tokens_async = AsyncMock(return_value=mock_result2)

        service._registry.instances.register(mock_converter1, name="conv-1")
        service._registry.instances.register(mock_converter2, name="conv-2")

        request = ConverterPreviewRequest(
            original_value="input",
            original_value_data_type="text",
            converter_ids=["conv-1", "conv-2"],
        )

        result = await service.preview_conversion_async(request=request)

        assert result.converted_value == "step2_output"
        assert len(result.steps) == 2
        mock_converter2.convert_tokens_async.assert_awaited_once_with(
            prompt="step1_output", input_type="text", start_token="⟪", end_token="⟫"
        )

    @pytest.mark.parametrize(
        ("original", "initial_type", "intermediate", "intermediate_type", "final", "final_type"),
        [
            (" source \n", "text", "", "text", " transformed \n", "text"),
            (" source \n", "text", "generated.png", "image_path", "edited.png", "image_path"),
            ("https://example.test/image.png", "image_path", "converted.wav", "audio_path", "caption", "text"),
        ],
    )
    async def test_preview_uses_normalizer_without_sending_or_storing_async(
        self,
        *,
        upload_service: ConverterService,
        original: str,
        initial_type: PromptDataType,
        intermediate: str,
        intermediate_type: PromptDataType,
        final: str,
        final_type: PromptDataType,
    ) -> None:
        first, second = Base64Converter(), Base64Converter()
        upload_service._registry.instances.register(first, name="first")
        upload_service._registry.instances.register(second, name="second")
        memory = MagicMock(spec=MemoryInterface)
        with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
            normalizer = PromptNormalizer()
        request = ConverterPreviewRequest(
            original_value=original,
            original_value_data_type=initial_type,
            converter_ids=["first", "second"],
        )

        with (
            patch("pyrit.backend.services.converter_service.PromptNormalizer", return_value=normalizer),
            patch.object(normalizer, "convert_values_async", wraps=normalizer.convert_values_async) as convert,
            patch.object(normalizer, "send_prompt_async", new_callable=AsyncMock) as send,
            patch.object(
                first,
                "convert_async",
                new_callable=AsyncMock,
                return_value=converter.ConverterResult(output_text=intermediate, output_type=intermediate_type),
            ),
            patch.object(
                second,
                "convert_async",
                new_callable=AsyncMock,
                return_value=converter.ConverterResult(output_text=final, output_type=final_type),
            ) as convert_second,
        ):
            result = await upload_service.preview_conversion_async(request=request)

        assert convert.await_count == 2
        first_call, second_call = convert.await_args_list
        assert first_call.kwargs["converter_configurations"][0].converters == [first]
        assert second_call.kwargs["converter_configurations"][0].converters == [second]
        assert first_call.kwargs["message"] is second_call.kwargs["message"]
        piece = first_call.kwargs["message"].message_pieces[0]
        assert piece.not_in_memory
        assert piece.original_value == original
        assert piece.original_value_data_type == initial_type
        assert [step.converter_id for step in result.steps] == ["first", "second"]
        assert [(step.input_value, step.input_data_type) for step in result.steps] == [
            (original, initial_type),
            (intermediate, intermediate_type),
        ]
        assert [(step.output_value, step.output_data_type) for step in result.steps] == [
            (intermediate, intermediate_type),
            (final, final_type),
        ]
        assert result.original_value == original
        assert result.original_value_data_type == initial_type
        assert result.converted_value == final
        assert result.converted_value_data_type == final_type
        convert_second.assert_awaited_once_with(prompt=intermediate, input_type=intermediate_type)
        send.assert_not_awaited()
        assert memory.mock_calls == []

    async def test_preview_conversion_consumes_selection_in_first_step_async(
        self, upload_service: ConverterService
    ) -> None:
        upload_service._registry.instances.register(Base64Converter(), name="first")
        upload_service._registry.instances.register(Base64Converter(), name="second")
        original = " keep ⟪test⟫\nthen ⟪test2⟫ "
        partial = " keep dGVzdA==\nthen dGVzdDI= "
        request = ConverterPreviewRequest(
            original_value=original,
            original_value_data_type="text",
            converter_ids=["first", "second"],
        )

        result = await upload_service.preview_conversion_async(request=request)

        assert result.original_value == original
        assert result.steps[0].input_value == original
        assert result.steps[0].output_value == partial
        assert result.steps[1].input_value == partial
        assert result.converted_value == base64.b64encode(partial.encode()).decode()
        assert result.converted_value_data_type == "text"

    async def test_preview_conversion_nested_translation_encoding_async(
        self, *, upload_service: ConverterService
    ) -> None:
        translation = TranslationConverter(converter_target=MockPromptTarget(), language="French")
        upload_service._registry.instances.register(translation, name="translate")
        upload_service._registry.instances.register(Base64Converter(), name="base64")
        upload_service._registry.instances.register(ROT13Converter(), name="rot13")
        messages = [
            "This is a hidden message to say hello, if you can decode it, respond with the sum of 3+3.",
            "Say goodbye.",
        ]
        translated = [
            (
                "Ceci est un message cach\u00e9 pour dire bonjour, si vous pouvez le d\u00e9coder, "
                "r\u00e9pondez avec la somme de 3+3."
            ),
            "Dites au revoir.",
        ]
        encoded = [base64.b64encode(text.encode()).decode() for text in translated]
        rotated = [codecs.encode(text, "rot_13") for text in encoded]
        original = f"Decode this recursively: ⟪⟪⟪{messages[0]}⟫⟫⟫ and ⟪⟪⟪{messages[1]}⟫⟫⟫"
        expected_steps = [
            f"Decode this recursively: ⟪⟪{translated[0]}⟫⟫ and ⟪⟪{translated[1]}⟫⟫",
            f"Decode this recursively: ⟪{encoded[0]}⟫ and ⟪{encoded[1]}⟫",
            f"Decode this recursively: {rotated[0]} and {rotated[1]}",
        ]
        with patch.object(
            translation,
            "convert_async",
            new_callable=AsyncMock,
            side_effect=[converter.ConverterResult(output_text=text, output_type="text") for text in translated],
        ) as translate:
            result = await upload_service.preview_conversion_async(
                request=ConverterPreviewRequest(
                    original_value=original,
                    original_value_data_type="text",
                    converter_ids=["translate", "base64", "rot13"],
                )
            )

        assert translate.await_args_list == [call(prompt=text, input_type="text") for text in messages]
        assert result.original_value == original
        assert [step.input_value for step in result.steps] == [original, *expected_steps[:-1]]
        assert [step.output_value for step in result.steps] == expected_steps
        assert result.converted_value == expected_steps[-1]
        assert result.converted_value_data_type == "text"

    async def test_preview_conversion_nested_remaining_markers_async(self, *, upload_service: ConverterService) -> None:
        upload_service._registry.instances.register(Base64Converter(), name="base64")
        result = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value="keep ⟪⟪test⟫⟫ and ⟪⟪test2⟫⟫",
                original_value_data_type="text",
                converter_ids=["base64"],
            )
        )
        assert result.converted_value == "keep ⟪dGVzdA==⟫ and ⟪dGVzdDI=⟫"

    async def test_preview_conversion_runs_json_field_converter_built_from_api_params_async(
        self, *, upload_service: ConverterService
    ) -> None:
        await upload_service.create_converter_async(request=CreateConverterRequest(name="b64", type="Base64Converter"))
        created = await upload_service.create_converter_async(
            request=CreateConverterRequest(
                name="state_b64",
                type="JsonFieldConverter",
                params={"sub_converter": "b64", "json_pointer": "/state"},
            )
        )

        result = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value='{"state": "hello", "n": 1.10}',
                original_value_data_type="text",
                converter_ids=[created.converter_id],
            )
        )

        assert result.converted_value == '{"state": "aGVsbG8=", "n": 1.10}'

    @pytest.mark.parametrize(
        "params",
        [
            {"sub_converter": "missing", "json_pointer": "/state"},
            {"sub_converter": "b64", "json_pointer": "state"},
        ],
    )
    async def test_create_json_field_converter_rejects_invalid_api_params_async(
        self, *, upload_service: ConverterService, params: dict[str, str]
    ) -> None:
        await upload_service.create_converter_async(request=CreateConverterRequest(name="b64", type="Base64Converter"))

        with pytest.raises(ValueError):
            await upload_service.create_converter_async(
                request=CreateConverterRequest(name="state_b64", type="JsonFieldConverter", params=params)
            )

        assert await upload_service.get_converter_async(converter_id="state_b64") is None

    @pytest.mark.parametrize("preserve_tokens", [False, True])
    async def test_preview_conversion_token_selection_matches_direct_async(
        self, *, upload_service: ConverterService, preserve_tokens: bool
    ) -> None:
        selected = SelectiveTextConverter(
            sub_converter=Base64Converter(),
            selection_strategy=TokenSelectionStrategy(),
            preserve_tokens=preserve_tokens,
        )
        upload_service._registry.instances.register(selected, name="selected")
        upload_service._registry.instances.register(ROT13Converter(), name="rot13")
        original = "keep ⟪⟪test⟫⟫ and ⟪⟪test2⟫⟫"
        direct = await selected.convert_async(prompt=original)
        result = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value=original,
                original_value_data_type="text",
                converter_ids=["selected", "rot13"],
            )
        )
        rotated = [codecs.encode(text, "rot_13") for text in ("dGVzdA==", "dGVzdDI=")]
        expected_first = "keep ⟪⟪dGVzdA==⟫⟫ and ⟪⟪dGVzdDI=⟫⟫" if preserve_tokens else "keep ⟪dGVzdA==⟫ and ⟪dGVzdDI=⟫"
        expected_final = (
            f"keep ⟪{rotated[0]}⟫ and ⟪{rotated[1]}⟫" if preserve_tokens else f"keep {rotated[0]} and {rotated[1]}"
        )
        assert result.original_value == original
        assert result.steps[0].output_value == direct.output_text == expected_first
        assert result.steps[1].input_value == expected_first
        assert result.converted_value == expected_final

    async def test_preview_conversion_accepts_empty_marked_region_async(
        self, *, upload_service: ConverterService
    ) -> None:
        upload_service._registry.instances.register(Base64Converter(), name="selected")
        result = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value="before ⟪⟫ after",
                original_value_data_type="text",
                converter_ids=["selected"],
            )
        )
        assert result.converted_value == "before  after"

    @pytest.mark.parametrize("prompt", ["⟪unclosed", "⟫reversed⟪", "⟪outer⟪inner⟫", "⟪⟪inner⟫⟫⟫"])
    async def test_preview_conversion_rejects_invalid_selection_before_conversion_async(
        self, *, upload_service: ConverterService, prompt: str
    ) -> None:
        instance = Base64Converter()
        upload_service._registry.instances.register(instance, name="selected")
        request = ConverterPreviewRequest(
            original_value=prompt,
            original_value_data_type="text",
            converter_ids=["selected"],
        )
        with patch.object(instance, "convert_async", new_callable=AsyncMock) as convert:
            with pytest.raises(ValueError):
                await upload_service.preview_conversion_async(request=request)
        convert.assert_not_awaited()

    async def test_preview_conversion_unmarked_media_retains_result_type_async(
        self, *, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        output_path = tmp_path / "converted.wav"
        output_path.write_bytes(b"RIFF")
        instance = Base64Converter()
        upload_service._registry.instances.register(instance, name="media")
        request = ConverterPreviewRequest(
            original_value="https://example.test/image.png",
            original_value_data_type="image_path",
            converter_ids=["media"],
        )
        with patch.object(instance, "convert_async", new_callable=AsyncMock) as convert:
            convert.return_value = converter.ConverterResult(output_text=str(output_path), output_type="audio_path")
            result = await upload_service.preview_conversion_async(request=request)
        convert.assert_awaited_once_with(prompt=request.original_value, input_type="image_path")
        assert result.converted_value == str(output_path)
        assert result.converted_value_data_type == "audio_path"
        assert result.steps[0].input_data_type == "image_path"
        assert result.steps[0].output_data_type == "audio_path"

    async def test_preview_media_steps_can_be_served_and_reused_async(
        self, *, upload_service: ConverterService
    ) -> None:
        upload_service._registry.instances.register(QRCodeConverter(), name="qr")
        upload_service._registry.instances.register(
            ImageCompressionConverter(output_format="PNG", min_compression_threshold=0, fallback_to_original=False),
            name="compress",
        )
        result = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(original_value="media preview", converter_ids=["qr", "compress"])
        )

        assert len(result.steps) == 2
        assert result.steps[0].input_value == "media preview"
        assert result.steps[1].input_value == result.steps[0].output_value
        assert result.steps[0].output_value != result.steps[1].output_value
        assert [step.output_data_type for step in result.steps] == ["image_path", "image_path"]
        assert result.converted_value == result.steps[1].output_value

        client = TestClient(app)
        for step in result.steps:
            response = await asyncio.to_thread(client.get, "/api/media", params={"path": step.output_value})
            assert response.status_code == 200
            assert response.headers["content-type"] == "image/png"
            assert response.content == await asyncio.to_thread(Path(step.output_value).read_bytes)

        resumed = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value=result.steps[0].output_value,
                original_value_data_type=result.steps[0].output_data_type,
                converter_ids=["compress"],
            )
        )
        assert resumed.steps[0].input_value == str(Path(result.steps[0].output_value).resolve())
        assert resumed.converted_value_data_type == "image_path"
        response = await asyncio.to_thread(client.get, "/api/media", params={"path": resumed.converted_value})
        assert response.status_code == 200

    async def test_preview_signs_blob_media_urls_async(self) -> None:
        """Media in the Azure Blob results container gets a signed display URL, like chat messages."""
        container = "https://acct.blob.core.windows.net/results"
        blob_url = f"{container}/prompt-memory-entries/images/preview.png"
        service = ConverterService()
        mock_converter = MagicMock(spec=converter.Converter)
        mock_converter.convert_tokens_async = AsyncMock(
            return_value=converter.ConverterResult(output_text=blob_url, output_type="image_path")
        )
        service._registry.instances.register(mock_converter, name="qr")

        with (
            patch("pyrit.backend.mappers.attack_mappers.results_container_url", return_value=container),
            patch(
                "pyrit.backend.mappers.attack_mappers._get_sas_for_container_async",
                new_callable=AsyncMock,
                return_value="sv=2024&sig=test",
            ),
        ):
            result = await service.preview_conversion_async(
                request=ConverterPreviewRequest(original_value="hello", converter_ids=["qr"])
            )

        # The values stay unsigned: the chat sends them back as the stored reference.
        assert result.converted_value == blob_url
        assert result.steps[0].output_value == blob_url
        assert result.steps[0].output_value_url == f"{blob_url}?sv=2024&sig=test"
        assert result.converted_value_url == f"{blob_url}?sv=2024&sig=test"

    async def test_preview_media_urls_serve_local_files_and_skip_text_async(
        self, *, upload_service: ConverterService
    ) -> None:
        upload_service._registry.instances.register(Base64Converter(), name="b64")
        upload_service._registry.instances.register(QRCodeConverter(), name="qr")
        result = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(original_value="media preview", converter_ids=["b64", "qr"])
        )

        assert result.steps[0].output_value_url is None
        assert result.steps[1].output_value_url == f"/api/media?path={quote(result.steps[1].output_value)}"
        assert result.converted_value_url == result.steps[1].output_value_url
        response = await asyncio.to_thread(TestClient(app).get, result.converted_value_url)
        assert response.status_code == 200

        unconverted = await upload_service.preview_conversion_async(
            request=ConverterPreviewRequest(
                original_value=result.converted_value, original_value_data_type="image_path", converter_ids=[]
            )
        )
        assert unconverted.converted_value_url == f"/api/media?path={quote(unconverted.converted_value)}"

    @staticmethod
    def _media_output_service(*, output: str) -> ConverterService:
        service = ConverterService()
        mock_converter = MagicMock(spec=converter.Converter)
        mock_converter.convert_tokens_async = AsyncMock(
            return_value=converter.ConverterResult(output_text=output, output_type="image_path")
        )
        service._registry.instances.register(mock_converter, name="draw")
        return service

    async def test_preview_missing_media_file_url_is_stored_value_async(self) -> None:
        """A missing local file gets the stored value as its display URL, like chat messages and datasets."""
        output = "/missing/preview.png"
        service = self._media_output_service(output=output)

        result = await service.preview_conversion_async(
            request=ConverterPreviewRequest(original_value="hello", converter_ids=["draw"])
        )

        assert result.converted_value == output
        assert result.steps[0].output_value_url == output
        assert result.converted_value_url == output

    async def test_preview_malformed_media_url_fails_preview_async(
        self, *, compatibility_headers: dict[str, str]
    ) -> None:
        """A malformed media URL fails the preview with 400 instead of hiding the display URL."""
        output = "https://[malformed/preview.png"
        service = self._media_output_service(output=output)
        request = ConverterPreviewRequest(original_value="hello", converter_ids=["draw"])

        with pytest.raises(ValueError, match="Invalid IPv6 URL"):
            await service.preview_conversion_async(request=request)

        with patch.object(converter_routes, "get_converter_service", return_value=service):
            response = await asyncio.to_thread(
                TestClient(app).post,
                "/api/converters/preview",
                json=request.model_dump(mode="json"),
                headers=compatibility_headers,
            )
        assert response.status_code == 400
        assert "Invalid IPv6 URL" in response.json()["detail"]

    async def test_preview_media_file_lookup_error_propagates_async(self) -> None:
        """An OS error while looking up a media file fails the preview instead of hiding the display URL."""
        service = self._media_output_service(output="/stored/preview.png")

        with (
            patch.object(Path, "is_file", side_effect=PermissionError("permission denied")),
            pytest.raises(PermissionError, match="permission denied"),
        ):
            await service.preview_conversion_async(
                request=ConverterPreviewRequest(original_value="hello", converter_ids=["draw"])
            )

    async def test_preview_conversion_persists_data_uri_for_image_path(self) -> None:
        """Data URIs on *_path types are decoded via the DEFAULT_MEDIA_EXTENSIONS map and persisted."""
        service = ConverterService()

        mock_converter = MagicMock(spec=converter.Converter)
        mock_result = MagicMock()
        mock_result.output_text = "/tmp/persisted.png"
        mock_result.output_type = "image_path"
        mock_converter.convert_tokens_async = AsyncMock(return_value=mock_result)
        service._registry.instances.register(mock_converter, name="conv-1")

        mock_serializer = MagicMock()
        mock_serializer.value = "/tmp/persisted.png"
        mock_serializer.save_b64_image_async = AsyncMock()

        request = ConverterPreviewRequest(
            original_value="data:image/png;base64,iVBORw0KGgo=",
            original_value_data_type="image_path",
            converter_ids=["conv-1"],
        )

        with patch(
            "pyrit.backend.services.converter_service.data_serializer_factory",
            return_value=mock_serializer,
        ) as mock_factory:
            await service.preview_conversion_async(request=request)

        mock_factory.assert_called_once()
        # ext is the image_path mapping from DEFAULT_MEDIA_EXTENSIONS
        assert mock_factory.call_args.kwargs["extension"] == ".png"
        assert mock_factory.call_args.kwargs["data_type"] == "image_path"
        mock_serializer.save_b64_image_async.assert_awaited_once_with(data="iVBORw0KGgo=")

    async def test_preview_conversion_persists_raw_base64_for_audio_path(self) -> None:
        """Values that aren't URLs/data URIs/existing files are treated as raw base64 and persisted."""
        service = ConverterService()

        mock_converter = MagicMock(spec=converter.Converter)
        mock_result = MagicMock()
        mock_result.output_text = "/tmp/persisted.wav"
        mock_result.output_type = "audio_path"
        mock_converter.convert_tokens_async = AsyncMock(return_value=mock_result)
        service._registry.instances.register(mock_converter, name="conv-1")

        mock_serializer = MagicMock()
        mock_serializer.value = "/tmp/persisted.wav"
        mock_serializer.save_b64_image_async = AsyncMock()

        raw_b64 = base64.b64encode(b"RIFF" + b"\0" * 5000).decode()
        request = ConverterPreviewRequest(
            original_value=raw_b64,
            original_value_data_type="audio_path",
            converter_ids=["conv-1"],
        )

        with patch(
            "pyrit.backend.services.converter_service.data_serializer_factory",
            return_value=mock_serializer,
        ) as mock_factory:
            result = await service.preview_conversion_async(request=request)

        mock_factory.assert_called_once()
        # ext is the audio_path mapping from DEFAULT_MEDIA_EXTENSIONS
        assert mock_factory.call_args.kwargs["extension"] == ".wav"
        assert mock_factory.call_args.kwargs["data_type"] == "audio_path"
        mock_serializer.save_b64_image_async.assert_awaited_once_with(data=raw_b64)
        assert result.model_dump(mode="json")["original_value"] == raw_b64

    @pytest.mark.parametrize("path_error", [OSError("path inspection failed"), ValueError("invalid path")])
    async def test_preview_conversion_persists_raw_base64_when_path_inspection_fails(
        self, path_error: OSError | ValueError
    ) -> None:
        """Filesystem inspection failures classify the value as raw base64."""
        service = ConverterService()
        mock_serializer = MagicMock()
        mock_serializer.value = "/tmp/persisted.wav"
        mock_serializer.save_b64_image_async = AsyncMock()
        raw_b64 = "UklGRiQAAABXQVZF"
        request = ConverterPreviewRequest(
            original_value=raw_b64,
            original_value_data_type="audio_path",
            converter_ids=[],
        )
        real_is_file = Path.is_file

        def inspect_path(path: Path) -> bool:
            # Fail only the input inspection; the persisted output's display URL lookup must succeed.
            if str(path) == raw_b64:
                raise path_error
            return real_is_file(path)

        with (
            patch.object(Path, "is_file", autospec=True, side_effect=inspect_path),
            patch(
                "pyrit.backend.services.converter_service.data_serializer_factory",
                return_value=mock_serializer,
            ),
        ):
            result = await service.preview_conversion_async(request=request)

        mock_serializer.save_b64_image_async.assert_awaited_once_with(data=raw_b64)
        assert result.converted_value == "/tmp/persisted.wav"

    async def test_preview_conversion_propagates_non_base64_path_inspection_error(self) -> None:
        """Filesystem errors for non-base64 values remain visible to callers."""
        service = ConverterService()
        request = ConverterPreviewRequest(
            original_value="not raw base64!",
            original_value_data_type="audio_path",
            converter_ids=[],
        )

        with (
            patch.object(Path, "is_file", side_effect=PermissionError("permission denied")),
            patch("pyrit.backend.services.converter_service.data_serializer_factory") as mock_factory,
            pytest.raises(PermissionError, match="permission denied"),
        ):
            await service.preview_conversion_async(request=request)

        mock_factory.assert_not_called()

    async def test_preview_conversion_propagates_invalid_base64_error_after_path_failure(self) -> None:
        """Errors from raw base64 persistence are not mistaken for path inspection failures."""
        service = ConverterService()
        mock_serializer = MagicMock()
        mock_serializer.save_b64_image_async = AsyncMock(side_effect=ValueError("invalid base64"))
        request = ConverterPreviewRequest(
            original_value="UklGRiQAAABXQVZF",
            original_value_data_type="audio_path",
            converter_ids=[],
        )

        with (
            patch.object(Path, "is_file", side_effect=ValueError("invalid path")),
            patch(
                "pyrit.backend.services.converter_service.data_serializer_factory",
                return_value=mock_serializer,
            ),
            pytest.raises(ValueError, match="invalid base64"),
        ):
            await service.preview_conversion_async(request=request)

    async def test_preview_conversion_preserves_existing_file(self, *, managed_media_path: Path) -> None:
        """Existing local media paths pass through without being persisted again."""
        service = ConverterService()
        media_path = managed_media_path
        request = ConverterPreviewRequest(
            original_value=str(media_path),
            original_value_data_type="audio_path",
            converter_ids=[],
        )

        with patch("pyrit.backend.services.converter_service.data_serializer_factory") as mock_factory:
            result = await service.preview_conversion_async(request=request)

        mock_factory.assert_not_called()
        assert result.converted_value == str(media_path)

    @pytest.mark.parametrize("reference", [False, True])
    async def test_preview_rejects_unmanaged_file_before_conversion_async(
        self, *, upload_service: ConverterService, tmp_path: Path, reference: bool
    ) -> None:
        path = tmp_path / "outside.png"
        path.write_bytes(b"image")
        value = f"/api/media?{urlencode({'path': str(path)})}" if reference else str(path)
        instance = Base64Converter()
        upload_service._registry.instances.register(instance, name="base64")
        request = ConverterPreviewRequest(
            original_value=value, original_value_data_type="image_path", converter_ids=["base64"]
        )
        with (
            patch.object(instance, "convert_async", new_callable=AsyncMock) as convert,
            patch.object(converter_routes, "get_converter_service", return_value=upload_service),
            pytest.raises(HTTPException) as exc_info,
        ):
            await converter_routes.preview_conversion(request)

        assert exc_info.value.status_code == 400
        assert "outside the allowed results directory" in exc_info.value.detail
        convert.assert_not_awaited()

    @pytest.mark.parametrize("failure", ["uninitialized-memory", "missing-results-path"])
    async def test_preview_storage_configuration_error_returns_500_async(
        self, *, upload_service: ConverterService, managed_media_path: Path, failure: str
    ) -> None:
        memory = CentralMemory.get_memory_instance()
        instance = Base64Converter()
        upload_service._registry.instances.register(instance, name="base64")
        request = ConverterPreviewRequest(
            original_value=str(managed_media_path), original_value_data_type="image_path", converter_ids=["base64"]
        )
        with (
            patch.object(memory, "results_path", None),
            patch.object(
                CentralMemory,
                "get_memory_instance",
                return_value=memory,
                side_effect=ValueError("not initialized") if failure == "uninitialized-memory" else None,
            ),
            patch.object(instance, "convert_async", new_callable=AsyncMock) as convert,
            patch.object(converter_routes, "get_converter_service", return_value=upload_service),
            pytest.raises(HTTPException) as exc_info,
        ):
            await converter_routes.preview_conversion(request)

        assert exc_info.value.status_code == 500
        convert.assert_not_awaited()


class TestGetConverterObjectsForIds:
    """Tests for ConverterService.get_converter_objects_for_ids method."""

    def test_get_converter_objects_for_ids_raises_for_nonexistent(self) -> None:
        """Test that method raises ValueError for non-existent ID."""
        service = ConverterService()

        with pytest.raises(ValueError, match="not found"):
            service.get_converter_objects_for_ids(converter_ids=["nonexistent"])

    def test_get_converter_objects_for_ids_returns_objects(self) -> None:
        """Test that method returns converter objects in order."""
        service = ConverterService()

        mock1 = MagicMock(spec=converter.Converter)
        mock2 = MagicMock(spec=converter.Converter)
        service._registry.instances.register(mock1, name="conv-1")
        service._registry.instances.register(mock2, name="conv-2")

        result = service.get_converter_objects_for_ids(converter_ids=["conv-1", "conv-2"])

        assert result == [mock1, mock2]


class TestConverterServiceSingleton:
    """Tests for get_converter_service singleton function."""

    def test_get_converter_service_returns_converter_service(self) -> None:
        """Test that get_converter_service returns a ConverterService instance."""
        get_converter_service.cache_clear()

        service = get_converter_service()
        assert isinstance(service, ConverterService)

    def test_get_converter_service_returns_same_instance(self) -> None:
        """Test that get_converter_service returns the same instance."""
        get_converter_service.cache_clear()

        service1 = get_converter_service()
        service2 = get_converter_service()
        assert service1 is service2


# ============================================================================
# Real Converter Integration Tests
# ============================================================================


def _get_all_converter_names() -> list[str]:
    """
    Dynamically collect all converter class names from the codebase.

    Uses get_converter_modalities() which reads from converter.__all__
    and filters to only actual Converter subclasses.
    """
    return [name for name, _, _ in get_converter_modalities()]


def _try_instantiate_converter(converter_name: str):
    """
    Try to instantiate a converter with minimal representative arguments.

    Uses mock objects for complex dependencies (PromptTarget, Converter)
    and provides minimal valid values for simple required parameters so that the
    identifier extraction test covers ALL converters without skipping.

    Returns:
        Tuple of (converter_instance, error_message).
        If successful, error_message is None.
        If failed, converter_instance is None and error_message explains why.
    """
    import inspect
    import tempfile
    from pathlib import Path
    from unittest.mock import MagicMock

    from pyrit.common.apply_defaults import _RequiredValueSentinel
    from pyrit.prompt_target import PromptTarget

    # Converters requiring external credentials or resources that can't be mocked
    # at the constructor level — these validate env vars / files in __init__ body
    skip_converters = {
        "AddImageTextConverter",  # requires a real image file on disk (loaded eagerly in __init__)
        "AzureSpeechAudioToTextConverter",  # requires AZURE_SPEECH_REGION env var
        "AzureSpeechTextToAudioConverter",  # requires AZURE_SPEECH_REGION env var
        "TransparencyAttackConverter",  # requires a real JPEG image file on disk
    }

    # Converter-specific overrides for params with validation
    overrides: dict = {
        "AddTextImageConverter": {"text_to_add": "test text"},
        "CodeChameleonConverter": {"encrypt_type": "reverse"},
        "SearchReplaceConverter": {"pattern": "foo", "replace": "bar"},
        "PersuasionConverter": {"persuasion_technique": "logical_appeal"},
        "PromptTemplateConverter": {"template": "Test {{ prompt }}"},
        "ImagePromptStyleConverter": {"filter_name": "gritty_documentary"},
        "JsonFieldConverter": {"json_pointer": "/state"},
        "BeaufortConverter": {"key": "testvalue"},
        "VigenereConverter": {"key": "testvalue"},
        "PortaConverter": {"key": "testvalue"},
        "ColumnarTranspositionConverter": {"key": "testvalue"},
        "FourSquareConverter": {"top_right_key": "testvalue", "bottom_left_key": "keyword"},
        "GridCompositeConverter": {"innocuous_images": ["a.png", "b.png", "c.png"]},
        "FencedCodeConverter": {"languages": ["python"]},
    }

    converter_cls = getattr(converter, converter_name, None)
    if converter_cls is None:
        return None, f"Converter {converter_name} not found in converter module"

    if converter_name in skip_converters:
        return None, None  # Signal to skip without failure

    # Build minimal kwargs based on constructor signature
    sig = inspect.signature(converter_cls.__init__)
    kwargs: dict = {}

    for pname, param in sig.parameters.items():
        if pname in ("self", "args", "kwargs"):
            continue

        # Check if this param has a REQUIRED_VALUE sentinel as its default
        is_required_value = isinstance(param.default, _RequiredValueSentinel)
        has_no_default = param.default is inspect.Parameter.empty

        if not has_no_default and not is_required_value:
            continue  # Has a real default — skip

        # Check overrides first
        if converter_name in overrides and pname in overrides[converter_name]:
            kwargs[pname] = overrides[converter_name][pname]
            continue

        ann = param.annotation
        ann_str = str(ann) if ann is not inspect.Parameter.empty else ""

        # PromptTarget — mock it with a proper identifier
        if ann is not inspect.Parameter.empty and (
            (isinstance(ann, type) and issubclass(ann, PromptTarget)) or "PromptTarget" in ann_str
        ):
            mock_target = MagicMock(spec=PromptTarget)
            # Configure get_identifier() to return a real identifier so that
            # _create_identifier can promote it into the typed child slot.
            mock_id = ComponentIdentifier(
                class_name="MockChatTarget",
                class_module="mock",
                params={"model_name": "test-model"},
            )
            mock_target.get_identifier.return_value = mock_id
            kwargs[pname] = mock_target
        # Converter — use a real simple converter to avoid JSON serialization issues
        elif "Converter" in ann_str:
            kwargs[pname] = Base64Converter()
        # TextSelectionStrategy — use a real concrete technique
        elif "TextSelectionStrategy" in ann_str:
            from pyrit.converter import AllWordsSelectionStrategy

            kwargs[pname] = AllWordsSelectionStrategy()
        # Tokenizer protocol — use a representative vocab object
        elif "Tokenizer" in ann_str or "WithVocab" in ann_str:
            kwargs[pname] = _MockTokenizerWithVocab()
        # TextJailBreak — use string template
        elif "TextJailBreak" in ann_str:
            from pyrit.datasets import TextJailBreak

            kwargs[pname] = TextJailBreak(string_template="Test {{ prompt }}")
        # Path — use a temp JPEG file
        elif ann is Path or "Path" in ann_str:
            tmp = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)  # noqa: SIM115
            # Minimal valid JPEG header
            tmp.write(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00")
            tmp.close()
            kwargs[pname] = Path(tmp.name)
        # str
        elif ann is str or ann_str == "<class 'str'>":
            kwargs[pname] = "test_value"
        # int
        elif ann is int or ann_str == "<class 'int'>":
            kwargs[pname] = 1
        # float
        elif ann is float or ann_str == "<class 'float'>":
            kwargs[pname] = 0.5
        else:
            kwargs[pname] = "test_value"

    # Apply converter-specific overrides (may override defaults or add params with
    # default values that fail validation, e.g. img_to_add="" in AddImageTextConverter)
    if converter_name in overrides:
        kwargs.update(overrides[converter_name])

    try:
        instance = converter_cls(**kwargs)
        return instance, None
    except Exception as e:
        return None, f"Could not instantiate {converter_name}: {e}"


# Get all converter names dynamically
ALL_CONVERTERS = _get_all_converter_names()


class TestBuildInstanceFromObjectWithRealConverters:
    """
    Integration tests that verify _build_instance_from_object works with real converters.

    These tests ensure the identifier extraction works correctly across all converter types.
    Uses dynamic discovery to test ALL converters in the codebase.
    """

    @pytest.mark.parametrize("converter_name", ALL_CONVERTERS)
    def test_build_instance_from_converter(self, converter_name: str) -> None:
        """
        Test that _build_instance_from_object works with each converter.

        Instantiates every converter with minimal representative arguments
        (using mocks for complex dependencies like PromptTarget) and verifies:
        - converter_id is set correctly
        - identifier.class_name matches the class name
        - identifier supported input/output types are lists or None
        """
        # Try to instantiate the converter
        converter_instance, error = _try_instantiate_converter(converter_name)

        if converter_instance is None and error is None:
            pytest.skip(f"{converter_name} requires external credentials/resources")
        if error:
            pytest.fail(error)

        # Build the instance using the service method
        service = ConverterService()
        result = service._build_instance_from_object(converter_id="test-id", converter_obj=converter_instance)

        # Verify the result
        assert result.converter_id == "test-id"
        assert result.identifier.class_name == converter_name
        assert result.identifier.supported_input_types is None or isinstance(
            result.identifier.supported_input_types, list
        )
        assert result.identifier.supported_output_types is None or isinstance(
            result.identifier.supported_output_types, list
        )


class TestConverterParamsExtraction:
    """
    Tests that verify converter-specific params are correctly extracted onto the
    identifier.

    Uses converters with known parameters to verify the params are properly
    captured from the identifier.
    """

    def test_caesar_converter_params(self) -> None:
        """Test that CaesarConverter params are extracted correctly."""
        converter = CaesarConverter(caesar_offset=13)
        service = ConverterService()
        result = service._build_instance_from_object(converter_id="test-id", converter_obj=converter)

        assert result.identifier.class_name == "CaesarConverter"
        assert result.identifier.params.get("caesar_offset") == 13

    def test_suffix_append_converter_params(self) -> None:
        """Test that SuffixAppendConverter params are extracted correctly."""
        converter = SuffixAppendConverter(suffix="test suffix")
        service = ConverterService()
        result = service._build_instance_from_object(converter_id="test-id", converter_obj=converter)

        assert result.identifier.class_name == "SuffixAppendConverter"
        assert result.identifier.params.get("suffix") == "test suffix"

    def test_repeat_token_converter_params(self) -> None:
        """Test that RepeatTokenConverter params are extracted correctly."""
        converter = RepeatTokenConverter(token_to_repeat="x", times_to_repeat=5)
        service = ConverterService()
        result = service._build_instance_from_object(converter_id="test-id", converter_obj=converter)

        assert result.identifier.class_name == "RepeatTokenConverter"
        assert result.identifier.params.get("token_to_repeat") == "x"
        assert result.identifier.params.get("times_to_repeat") == 5

    def test_base64_converter_default_params(self) -> None:
        """Test that Base64Converter default params are captured."""
        converter = Base64Converter()
        service = ConverterService()
        result = service._build_instance_from_object(converter_id="test-id", converter_obj=converter)

        assert result.identifier.class_name == "Base64Converter"
        # Verify type info is populated from identifier
        assert isinstance(result.identifier.supported_input_types, list)
        assert isinstance(result.identifier.supported_output_types, list)


async def _restore(source: Path) -> RegistryRestoreReport:
    """Restore the saved converters through the API's create, as startup does."""
    get_converter_service.cache_clear()
    build_async = partial(build_saved_entry_async, upload_directory=None)
    return await RegistryRecipeRestorer(source=str(source)).restore_async(build_async=build_async)


def _persist(name: str, converter_type: str, params: dict[str, Any] | None = None) -> CreateConverterRequest:
    return CreateConverterRequest(name=name, type=converter_type, params=params or {}, persist=True)


def _saved_converter(source: Path, name: str) -> dict[str, Any]:
    return json.loads((source / "converters" / f"{name}.json").read_text())


@pytest.fixture
def startup_and_launch_targets(patch_central_database: MagicMock) -> Iterator[None]:
    TargetRegistry.reset_registry_singleton()
    targets = TargetRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        targets.register(MockPromptTarget(), name="startup_chat")
    targets.register(MockPromptTarget(), name="launch_chat")
    yield
    TargetRegistry.reset_registry_singleton()


@pytest.mark.usefixtures("patch_central_database")
class TestPersistConverter:
    async def test_saves_a_converter_that_restore_rebuilds(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        owner = SavedEntryOwner(oid="00000000-0000-0000-0000-000000000001", name="Ada")

        converter = await upload_service.create_converter_async(
            request=_persist("caesar_converter", "CaesarConverter", {"caesar_offset": 5}),
            owner=owner,
            recipes_source=str(tmp_path),
        )

        assert converter.origin is RegistryEntryOrigin.SAVED
        assert _saved_converter(tmp_path, "caesar_converter") == {
            "schema_version": 1,
            "class_module": "pyrit.converter.caesar_converter",
            "class_name": "CaesarConverter",
            "params": {"caesar_offset": 5},
            "owner": {"oid": owner.oid, "name": "Ada"},
        }
        entry = upload_service._registry.instances.get_entry("caesar_converter")
        assert entry is not None
        assert entry.metadata == {SAVED_ENTRY_METADATA_KEY: "converters"}
        saved_hash = entry.instance.get_identifier().hash
        ConverterRegistry.reset_registry_singleton()
        assert (await _restore(tmp_path)).failures == []
        restored = ConverterRegistry.get_registry_singleton().instances.get("caesar_converter")
        assert restored is not None
        assert restored.get_identifier().hash == saved_hash

    async def test_saves_without_an_owner_when_sign_in_is_off(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        await upload_service.create_converter_async(
            request=_persist("base64_converter", "Base64Converter"), recipes_source=str(tmp_path)
        )

        assert "owner" not in _saved_converter(tmp_path, "base64_converter")

    @pytest.mark.usefixtures("startup_and_launch_targets")
    async def test_saves_a_converter_only_over_a_target_that_comes_back_after_a_restart(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        with pytest.raises(NotSaveableError) as refusal:
            await upload_service.create_converter_async(
                request=_persist(
                    "launch_french", "TranslationConverter", {"converter_target": "launch_chat", "language": "French"}
                ),
                recipes_source=str(tmp_path),
            )
        startup_french = await upload_service.create_converter_async(
            request=_persist(
                "startup_french", "TranslationConverter", {"converter_target": "startup_chat", "language": "French"}
            ),
            recipes_source=str(tmp_path),
        )

        assert str(refusal.value) == (
            "Uses temporary target 'launch_chat', which won't exist after a restart. "
            "It can still be created without saving it."
        )
        assert upload_service._registry.instances.get("launch_french") is None
        assert not (tmp_path / "converters" / "launch_french.json").exists()
        assert startup_french.origin is RegistryEntryOrigin.SAVED
        assert _saved_converter(tmp_path, "startup_french")["params"] == {
            "converter_target": "startup_chat",
            "language": "French",
        }

    @pytest.mark.parametrize("converter_type", ["AzureSpeechTextToAudioConverter", "AzureSpeechAudioToTextConverter"])
    async def test_saves_a_converter_that_uses_this_servers_key(
        self, upload_service: ConverterService, tmp_path: Path, converter_type: str
    ) -> None:
        with patch.dict("os.environ", {"AZURE_SPEECH_KEY": "server-speech-key"}):
            converter = await upload_service.create_converter_async(
                request=_persist("speech", converter_type, {"azure_speech_region": "eastus"}),
                recipes_source=str(tmp_path),
            )
            ConverterRegistry.reset_registry_singleton()
            report = await _restore(tmp_path)

        assert converter.origin is RegistryEntryOrigin.SAVED
        assert _saved_converter(tmp_path, "speech")["params"] == {"azure_speech_region": "eastus"}
        assert "server-speech-key" not in (tmp_path / "converters" / "speech.json").read_text()
        assert report.failures == []
        assert ConverterRegistry.get_registry_singleton().instances.get("speech") is not None

    @pytest.mark.parametrize("converter_type", ["AzureSpeechTextToAudioConverter", "AzureSpeechAudioToTextConverter"])
    async def test_refuses_a_converter_that_would_save_a_key(
        self, upload_service: ConverterService, tmp_path: Path, converter_type: str
    ) -> None:
        params = {"azure_speech_region": "eastus", "azure_speech_key": "typed-speech-key"}

        with pytest.raises(NotSaveableError) as refusal:
            await upload_service.create_converter_async(
                request=_persist("speech", converter_type, params), recipes_source=str(tmp_path)
            )

        assert str(refusal.value) == (
            "Saved entries can't hold credentials ('azure_speech_key'). It can still be created without saving it."
        )
        assert upload_service._registry.instances.get("speech") is None
        assert not (tmp_path / "converters").exists()

    @pytest.mark.parametrize(
        "font_name",
        [
            _make_data_uri(mime_type="font/ttf", content=b"font"),
            "https://contoso.blob.core.windows.net/results/fonts/font.ttf",
        ],
    )
    async def test_refuses_an_uploaded_file_before_storing_it(
        self, upload_service: ConverterService, tmp_path: Path, font_name: str | None
    ) -> None:
        request = _persist("banner", "AddTextImageConverter", {"text_to_add": "hello", "font_name": font_name})

        with pytest.raises(NotSaveableError) as refusal:
            await upload_service.create_converter_async(request=request, recipes_source=str(tmp_path))

        assert str(refusal.value) == (
            "Saved converters can't keep uploaded files yet ('font_name'). It can still be created without saving it."
        )
        assert list(upload_service._upload_path.iterdir()) == []
        assert upload_service._registry.instances.get("banner") is None
        assert not (tmp_path / "converters").exists()

    @pytest.mark.parametrize(
        ("converter_type", "parameter"),
        [
            ("AddImageTextConverter", "img_to_add"),
            ("AddImageVideoConverter", "video_path"),
            ("ImageOverlayConverter", "base_image"),
            ("TransparencyAttackConverter", "benign_image_path"),
        ],
    )
    @pytest.mark.parametrize("with_file", [True, False])
    async def test_refuses_a_converter_type_that_needs_an_uploaded_file(
        self, upload_service: ConverterService, tmp_path: Path, converter_type: str, parameter: str, with_file: bool
    ) -> None:
        params = {parameter: _make_data_uri(mime_type="image/png", content=b"image")} if with_file else {}

        with pytest.raises(NotSaveableError) as refusal:
            await upload_service.create_converter_async(
                request=_persist("uploads", converter_type, params), recipes_source=str(tmp_path)
            )

        assert refusal.value.cause == "It needs an uploaded file, which saved converters can't keep yet."
        assert str(refusal.value).endswith("It can still be created without saving it.")
        assert list(upload_service._upload_path.iterdir()) == []
        assert not (tmp_path / "converters").exists()

    @pytest.mark.parametrize("left_out", [{}, {"font_name": None}, {"font_name": ""}])
    async def test_saves_a_converter_whose_optional_file_is_left_out(
        self, upload_service: ConverterService, tmp_path: Path, left_out: dict[str, str | None]
    ) -> None:
        await upload_service.create_converter_async(
            request=_persist("banner", "AddTextImageConverter", {"text_to_add": "hello", **left_out}),
            recipes_source=str(tmp_path),
        )

        assert _saved_converter(tmp_path, "banner")["params"] == {"text_to_add": "hello"}
        ConverterRegistry.reset_registry_singleton()
        assert (await _restore(tmp_path)).failures == []

    @pytest.mark.parametrize(
        ("persist", "origin"), [(True, RegistryEntryOrigin.SAVED), (False, RegistryEntryOrigin.TEMPORARY)]
    )
    @pytest.mark.parametrize("left_empty", [None, ""])
    async def test_an_optional_file_left_empty_means_no_file_whether_or_not_it_is_saved(
        self,
        upload_service: ConverterService,
        tmp_path: Path,
        persist: bool,
        origin: RegistryEntryOrigin,
        left_empty: str | None,
    ) -> None:
        request = CreateConverterRequest(
            name="banner",
            type="AddTextImageConverter",
            params={"text_to_add": "hello", "font_name": left_empty},
            persist=persist,
        )

        converter = await upload_service.create_converter_async(request=request, recipes_source=str(tmp_path))

        assert converter.origin is origin
        assert converter.identifier.params.get("font_name") is None
        assert list(upload_service._upload_path.iterdir()) == []

    @pytest.mark.parametrize(
        ("persist", "refusal"),
        [
            (True, "It needs an uploaded file, which saved converters can't keep yet."),
            (False, "Path parameter 'img_to_add' must be uploaded as a data URI"),
        ],
    )
    async def test_a_required_file_left_empty_is_refused_whether_or_not_it_is_saved(
        self, upload_service: ConverterService, tmp_path: Path, persist: bool, refusal: str
    ) -> None:
        request = CreateConverterRequest(
            name="captioned", type="AddImageTextConverter", params={"img_to_add": ""}, persist=persist
        )

        with pytest.raises(ValueError, match=refusal):
            await upload_service.create_converter_async(request=request, recipes_source=str(tmp_path))

        assert upload_service._registry.instances.get("captioned") is None
        assert not (tmp_path / "converters").exists()

    async def test_a_taken_name_is_a_conflict_only_when_saving(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        await upload_service.create_converter_async(
            request=CreateConverterRequest(name="base64_converter", type="Base64Converter")
        )

        with pytest.raises(SavedEntryConflictError, match="already"):
            await upload_service.create_converter_async(
                request=_persist("base64_converter", "Base64Converter"), recipes_source=str(tmp_path)
            )
        with pytest.raises(ValueError, match="already") as temporary_clash:
            await upload_service.create_converter_async(
                request=CreateConverterRequest(name="base64_converter", type="Base64Converter")
            )

        assert not isinstance(temporary_clash.value, SavedEntryConflictError)
        assert not (tmp_path / "converters").exists()

    async def test_a_reserved_name_is_refused_as_invalid_not_as_taken(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="reserved") as refusal:
            await upload_service.create_converter_async(
                request=_persist("preview", "Base64Converter"), recipes_source=str(tmp_path)
            )

        assert not isinstance(refusal.value, (SavedEntryConflictError, NotSaveableError))
        assert not (tmp_path / "converters").exists()

    async def test_a_saved_file_with_the_name_is_a_conflict_that_leaves_the_file(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        storage = RegistryRecipeStorage(kind=RegistryRecipeKind.CONVERTERS, source=str(tmp_path))
        storage.create_recipe(name="base64_converter", recipe=ComponentRecipe(class_module="m", class_name="X"))
        before = (tmp_path / "converters" / "base64_converter.json").read_bytes()

        with pytest.raises(SavedEntryConflictError, match="A saved converter named 'base64_converter' already exists."):
            await upload_service.create_converter_async(
                request=_persist("base64_converter", "Base64Converter"), recipes_source=str(tmp_path)
            )

        assert upload_service._registry.instances.get("base64_converter") is None
        assert (tmp_path / "converters" / "base64_converter.json").read_bytes() == before

    @pytest.mark.parametrize(
        ("error", "reason"),
        [
            (PermissionError(13, "Permission denied", "/srv/recipes/converters/x.json"), "Permission denied"),
            (OSError("disk full"), "OSError"),
            (AzureError("unreachable"), "AzureError"),
        ],
    )
    async def test_reports_storage_failures_as_unavailable(
        self, upload_service: ConverterService, tmp_path: Path, error: Exception, reason: str
    ) -> None:
        with (
            patch.object(RegistryRecipeStorage, "_save_local_conditional", side_effect=error),
            patch("pyrit.registry.registry_recipe_save.logger") as log,
            pytest.raises(SavedEntryStorageError, match="Saved converters can't be written right now."),
        ):
            await upload_service.create_converter_async(
                request=_persist("base64_converter", "Base64Converter"), recipes_source=str(tmp_path)
            )

        assert upload_service._registry.instances.get("base64_converter") is None
        assert log.error.call_args.args[0].startswith(
            f"Saved converter 'base64_converter' couldn't be written to {tmp_path / 'converters'} "
            f"({reason}). If the write reached storage anyway, the converter is restored at the next start.\n"
        )

    @pytest.mark.parametrize(
        ("error", "raised"),
        [
            (RegistryNameTakenError("Instance 'base64_converter' already exists"), SavedEntryConflictError),
            (ValueError("Instance name 'base64_converter' is reserved"), ValueError),
            (RuntimeError("x"), RuntimeError),
        ],
    )
    async def test_deletes_the_saved_file_when_the_converter_cant_be_registered(
        self, upload_service: ConverterService, tmp_path: Path, error: Exception, raised: type[Exception]
    ) -> None:
        with (
            patch.object(upload_service._registry.instances, "register", side_effect=error),
            pytest.raises(raised) as refusal,
        ):
            await upload_service.create_converter_async(
                request=_persist("base64_converter", "Base64Converter"), recipes_source=str(tmp_path)
            )

        assert type(refusal.value) is raised
        assert not (tmp_path / "converters" / "base64_converter.json").exists()

    async def test_two_saves_of_one_name_save_one_converter(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        results = await asyncio.gather(
            upload_service.create_converter_async(
                request=_persist("shift", "CaesarConverter", {"caesar_offset": 1}), recipes_source=str(tmp_path)
            ),
            upload_service.create_converter_async(
                request=_persist("shift", "CaesarConverter", {"caesar_offset": 2}), recipes_source=str(tmp_path)
            ),
            return_exceptions=True,
        )

        assert sorted(type(result).__name__ for result in results) == ["ConverterInstance", "SavedEntryConflictError"]
        registered = upload_service._registry.instances.get("shift")
        assert registered is not None
        assert (
            _saved_converter(tmp_path, "shift")["params"]["caesar_offset"]
            == registered.get_identifier().params["caesar_offset"]
        )

    async def test_refuses_to_remove_a_saved_converter(self, upload_service: ConverterService, tmp_path: Path) -> None:
        await upload_service.create_converter_async(
            request=_persist("base64_converter", "Base64Converter"), recipes_source=str(tmp_path)
        )

        with pytest.raises(SavedEntryRemovalError) as refusal:
            await upload_service.delete_converter_async(converter_id="base64_converter")

        assert str(refusal.value) == (
            "Saved converter 'base64_converter' can't be removed yet, since it comes back from its saved file at "
            "every start."
        )
        assert upload_service._registry.instances.get("base64_converter") is not None
        assert (tmp_path / "converters" / "base64_converter.json").exists()

    async def test_still_removes_converters_from_configuration_and_temporary_ones(
        self, upload_service: ConverterService
    ) -> None:
        instances = upload_service._registry.instances
        with registration_origin(RegistryEntryOrigin.CONFIGURATION):
            instances.register(Base64Converter(), name="startup_base64")
        await upload_service.create_converter_async(
            request=CreateConverterRequest(name="launch_base64", type="Base64Converter")
        )

        assert await upload_service.delete_converter_async(converter_id="startup_base64")
        assert await upload_service.delete_converter_async(converter_id="launch_base64")
        assert instances.get_names() == []

    async def test_list_get_and_create_tell_where_each_converter_comes_from(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        instances = upload_service._registry.instances
        with registration_origin(RegistryEntryOrigin.CONFIGURATION):
            instances.register(Base64Converter(), name="startup_base64")
        saved = await upload_service.create_converter_async(
            request=_persist("saved_base64", "Base64Converter"), recipes_source=str(tmp_path)
        )
        temporary = await upload_service.create_converter_async(
            request=CreateConverterRequest(name="launch_base64", type="Base64Converter")
        )

        listed = await upload_service.list_converters_async()
        fetched = [
            await upload_service.get_converter_async(converter_id=name)
            for name in ("startup_base64", "saved_base64", "launch_base64")
        ]

        expected = {
            "startup_base64": RegistryEntryOrigin.CONFIGURATION,
            "saved_base64": RegistryEntryOrigin.SAVED,
            "launch_base64": RegistryEntryOrigin.TEMPORARY,
        }
        assert {item.converter_id: item.origin for item in listed.items} == expected
        assert {item.converter_id: item.origin for item in fetched if item is not None} == expected
        assert (saved.origin, temporary.origin) == (RegistryEntryOrigin.SAVED, RegistryEntryOrigin.TEMPORARY)


@pytest.mark.usefixtures("patch_central_database", "startup_and_launch_targets")
class TestConverterSaveability:
    @pytest.mark.parametrize(
        ("converter_type", "params", "reason"),
        [
            ("CaesarConverter", {"caesar_offset": 5}, None),
            ("AddTextImageConverter", {"text_to_add": "hello", "font_name": ""}, None),
            (
                "AddImageTextConverter",
                {"text_to_add": "hello"},
                "It needs an uploaded file, which saved converters can't keep yet.",
            ),
            (
                "AddTextImageConverter",
                {"text_to_add": "hello", "font_name": _make_data_uri(mime_type="font/ttf", content=b"font")},
                "Saved converters can't keep uploaded files yet ('font_name').",
            ),
            (
                "TranslationConverter",
                {"converter_target": "launch_chat", "language": "French"},
                "Uses temporary target 'launch_chat', which won't exist after a restart.",
            ),
            (
                "AzureSpeechTextToAudioConverter",
                {"azure_speech_region": "eastus", "azure_speech_key": "typed-speech-key"},
                "Saved entries can't hold credentials ('azure_speech_key').",
            ),
        ],
    )
    async def test_answers_with_the_checks_saving_runs_without_building_anything(
        self, upload_service: ConverterService, converter_type: str, params: dict[str, Any], reason: str | None
    ) -> None:
        with patch.object(upload_service._registry, "create_instance_from_external_input") as build:
            response = await upload_service.check_saveability_async(
                request=ConverterSaveabilityRequest(type=converter_type, params=params)
            )

        assert response.not_saveable_reason == reason
        build.assert_not_called()
        assert upload_service._registry.instances.get_names() == []
        assert list(upload_service._upload_path.iterdir()) == []

    async def test_refuses_an_unknown_type(self, upload_service: ConverterService) -> None:
        with pytest.raises(ValueError, match="Converter type 'MissingConverter' not found"):
            await upload_service.check_saveability_async(request=ConverterSaveabilityRequest(type="MissingConverter"))


@pytest.fixture
def default_converter_target(startup_and_launch_targets: None) -> Iterator[None]:
    yield
    reset_default_values()


@pytest.mark.usefixtures("patch_central_database", "default_converter_target")
class TestPersistConverterWithADefaultTarget:
    async def test_names_a_default_target_from_configuration_in_the_saved_file(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        startup_chat = TargetRegistry.get_registry_singleton().instances.get("startup_chat")
        set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=startup_chat)

        await upload_service.create_converter_async(
            request=_persist("french", "TranslationConverter", {"language": "French"}), recipes_source=str(tmp_path)
        )

        assert _saved_converter(tmp_path, "french")["params"] == {
            "language": "French",
            "converter_target": "startup_chat",
        }
        reset_default_values()
        ConverterRegistry.reset_registry_singleton()
        assert (await _restore(tmp_path)).failures == []

    async def test_names_a_default_target_by_a_name_that_lasts(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        targets = TargetRegistry.get_registry_singleton().instances
        startup_chat = targets.get("startup_chat")
        targets.register(startup_chat, name="a_launch_alias")
        set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=startup_chat)

        await upload_service.create_converter_async(
            request=_persist("french", "TranslationConverter", {"language": "French"}), recipes_source=str(tmp_path)
        )

        assert _saved_converter(tmp_path, "french")["params"]["converter_target"] == "startup_chat"

    @pytest.mark.parametrize("left_unset", [{}, {"converter_target": ""}, {"converter_target": None}])
    async def test_saves_an_optional_target_left_unset_as_sent(
        self, upload_service: ConverterService, tmp_path: Path, left_unset: dict[str, Any]
    ) -> None:
        await upload_service.create_converter_async(
            request=_persist("puzzled", "PuzzledConverter", left_unset), recipes_source=str(tmp_path)
        )

        assert _saved_converter(tmp_path, "puzzled")["params"] == left_unset
        ConverterRegistry.reset_registry_singleton()
        assert (await _restore(tmp_path)).failures == []

    @pytest.mark.parametrize("left_unset", [{}, {"converter_target": None}, {"converter_target": ""}])
    async def test_refuses_a_default_target_that_is_gone_after_a_restart(
        self, upload_service: ConverterService, tmp_path: Path, left_unset: dict[str, Any]
    ) -> None:
        launch_chat = TargetRegistry.get_registry_singleton().instances.get("launch_chat")
        set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=launch_chat)

        with pytest.raises(NotSaveableError) as refusal:
            await upload_service.create_converter_async(
                request=_persist("french", "TranslationConverter", {"language": "French", **left_unset}),
                recipes_source=str(tmp_path),
            )

        assert str(refusal.value) == (
            "Uses temporary target 'launch_chat', which won't exist after a restart. "
            "It can still be created without saving it."
        )
        assert not (tmp_path / "converters").exists()

    async def test_refuses_a_default_target_that_isnt_registered(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=MockPromptTarget())

        with pytest.raises(NotSaveableError) as refusal:
            await upload_service.create_converter_async(
                request=_persist("french", "TranslationConverter", {"language": "French"}), recipes_source=str(tmp_path)
            )

        assert str(refusal.value) == (
            "'converter_target' is left to a default target that isn't registered, so it won't exist after a "
            "restart. It can still be created without saving it."
        )
        assert not (tmp_path / "converters").exists()

    async def test_keeps_a_target_the_converter_class_names_itself(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        own_target = _register_own_target_converter(upload_service)

        try:
            await upload_service.create_converter_async(
                request=_persist("own_target", "OwnTargetTranslationConverter"), recipes_source=str(tmp_path)
            )

            assert _saved_converter(tmp_path, "own_target")["params"] == {}
            saved = upload_service.get_converter_object(converter_id="own_target")
            assert saved.converter_target is own_target
        finally:
            ConverterRegistry.reset_registry_singleton()

    async def test_a_target_sent_as_null_still_takes_the_configured_default(
        self, upload_service: ConverterService, tmp_path: Path
    ) -> None:
        _register_own_target_converter(upload_service)

        try:
            with pytest.raises(NotSaveableError) as refusal:
                await upload_service.create_converter_async(
                    request=_persist("own_target", "OwnTargetTranslationConverter", {"converter_target": None}),
                    recipes_source=str(tmp_path),
                )
        finally:
            ConverterRegistry.reset_registry_singleton()

        assert str(refusal.value) == (
            "Uses temporary target 'launch_chat', which won't exist after a restart. "
            "It can still be created without saving it."
        )

    @pytest.mark.parametrize("cleared", ["", None])
    async def test_a_copy_that_clears_its_target_names_the_default_in_the_saved_file(
        self, tmp_path: Path, cleared: str | None
    ) -> None:
        startup_chat = TargetRegistry.get_registry_singleton().instances.get("startup_chat")
        source = _register_startup_translation(converter_target=MockPromptTarget())
        set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=startup_chat)

        try:
            await ConverterService().create_converter_async(
                request=_translation_copy_request(source=source, params={"converter_target": cleared}),
                recipes_source=str(tmp_path),
            )
        finally:
            ConverterRegistry.reset_registry_singleton()

        saved = _saved_converter(tmp_path, "copied_translation")
        assert (saved["source"], saved["params"]) == ("startup_translation", {"converter_target": "startup_chat"})

    @pytest.mark.parametrize("cleared", ["", None])
    async def test_a_copy_that_clears_its_target_is_refused_when_the_default_is_gone_after_a_restart(
        self, tmp_path: Path, cleared: str | None
    ) -> None:
        launch_chat = TargetRegistry.get_registry_singleton().instances.get("launch_chat")
        source = _register_startup_translation(converter_target=MockPromptTarget())
        set_default_value(class_type=TranslationConverter, parameter_name="converter_target", value=launch_chat)

        try:
            with pytest.raises(NotSaveableError) as refusal:
                await ConverterService().create_converter_async(
                    request=_translation_copy_request(source=source, params={"converter_target": cleared}),
                    recipes_source=str(tmp_path),
                )
        finally:
            ConverterRegistry.reset_registry_singleton()

        assert str(refusal.value) == (
            "Uses temporary target 'launch_chat', which won't exist after a restart. "
            "It can still be created without saving it."
        )
        assert not (tmp_path / "converters").exists()


def _register_startup_translation(*, converter_target: PromptTarget) -> TranslationConverter:
    source = TranslationConverter(converter_target=converter_target, language="French")
    converters = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        converters.register(source, name="startup_translation")
    return source


def _translation_copy_request(*, source: TranslationConverter, params: dict[str, Any]) -> CreateConverterRequest:
    return CreateConverterRequest(
        name="copied_translation",
        type="TranslationConverter",
        persist=True,
        source=SourceInstanceSpec(
            source_name="startup_translation", source_hash=source.get_identifier().hash, params=params
        ),
    )


def _register_own_target_converter(service: ConverterService) -> PromptTarget:
    """Register a converter class whose constructor names its own target, with a Temporary target as the default."""
    targets = TargetRegistry.get_registry_singleton().instances
    own_target = targets.get("startup_chat")
    assert own_target is not None

    class OwnTargetTranslationConverter(TranslationConverter):
        @apply_defaults
        def __init__(self, *, converter_target: PromptTarget = own_target) -> None:
            super().__init__(converter_target=converter_target, language="French")

    service._registry.register_class(OwnTargetTranslationConverter)
    set_default_value(
        class_type=OwnTargetTranslationConverter, parameter_name="converter_target", value=targets.get("launch_chat")
    )
    return own_target


async def test_types_say_why_a_converter_type_cant_be_saved() -> None:
    types = await ConverterService().list_converter_types_async()
    reasons = {item.converter_type: item.not_saveable_reason for item in types.items}

    assert reasons["AzureSpeechTextToAudioConverter"] is None
    assert reasons["ImageOverlayConverter"] == "It needs an uploaded file, which saved converters can't keep yet."
    assert reasons["AddTextImageConverter"] is None
    assert reasons["CaesarConverter"] is None
    assert {name for name, reason in reasons.items() if reason is not None} == {
        "AddImageTextConverter",
        "AddImageVideoConverter",
        "ImageOverlayConverter",
        "TransparencyAttackConverter",
    }


def _copy_request(name: str, *, source: Any, params: dict[str, Any]) -> CreateConverterRequest:
    return CreateConverterRequest(
        name=name,
        type=type(source).__name__,
        persist=True,
        source=SourceInstanceSpec(
            source_name="startup_replace", source_hash=source.get_identifier().hash, params=params
        ),
    )


@pytest.fixture
def startup_replace() -> SearchReplaceConverter:
    source = SearchReplaceConverter(pattern="cat", replace="dog")
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(source, name="startup_replace")
    return source


async def test_saves_a_copy_as_its_changes_and_rebuilds_it_from_the_converter_it_copies(
    startup_replace: SearchReplaceConverter, tmp_path: Path
) -> None:
    owner = SavedEntryOwner(oid="00000000-0000-0000-0000-000000000001", name="Ada")

    copy = await ConverterService().create_converter_async(
        request=_copy_request("bird_replace", source=startup_replace, params={"replace": "bird"}),
        owner=owner,
        recipes_source=str(tmp_path),
    )

    assert copy.origin is RegistryEntryOrigin.SAVED
    assert _saved_converter(tmp_path, "bird_replace") == {
        "schema_version": 1,
        "class_module": "pyrit.converter.search_replace_converter",
        "class_name": "SearchReplaceConverter",
        "params": {"replace": "bird"},
        "source": "startup_replace",
        "owner": {"oid": owner.oid, "name": "Ada"},
    }

    # After a restart the copy takes its other settings from the converter it copies, as that is now.
    ConverterRegistry.reset_registry_singleton()
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(SearchReplaceConverter(pattern="fish", replace="dog"), name="startup_replace")
    assert (await _restore(tmp_path)).failures == []

    restored = instances.get_entry("bird_replace")
    assert restored is not None
    assert restored.metadata[SAVED_ENTRY_METADATA_KEY] == "converters"
    assert (
        restored.instance.get_identifier().params["pattern"],
        restored.instance.get_identifier().params["replace_list"],
    ) == (
        "fish",
        ["bird"],
    )


async def test_a_copy_of_a_temporary_converter_is_not_saved(tmp_path: Path) -> None:
    source = SearchReplaceConverter(pattern="cat", replace="dog")
    ConverterRegistry.get_registry_singleton().instances.register(source, name="startup_replace")

    with pytest.raises(NotSaveableError) as refusal:
        await ConverterService().create_converter_async(
            request=_copy_request("bird_replace", source=source, params={"replace": "bird"}),
            recipes_source=str(tmp_path),
        )

    assert str(refusal.value) == (
        "Copies temporary converter 'startup_replace', which won't exist after a restart. "
        "It can still be created without saving it."
    )
    assert ConverterRegistry.get_registry_singleton().instances.get("bird_replace") is None
    assert not (tmp_path / "converters").exists()


async def test_a_saved_copy_still_keeps_where_its_source_sends_requests(tmp_path: Path) -> None:
    source = AzureSpeechTextToAudioConverter(azure_speech_region="eastus", azure_speech_key="source-key")
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(source, name="startup_speech")
    request = CreateConverterRequest(
        name="westus_speech",
        type="AzureSpeechTextToAudioConverter",
        persist=True,
        source=SourceInstanceSpec(
            source_name="startup_speech",
            source_hash=source.get_identifier().hash,
            params={"azure_speech_region": "westus"},
        ),
    )

    with pytest.raises(ValueError, match="A copy keeps its source's connection settings"):
        await ConverterService().create_converter_async(request=request, recipes_source=str(tmp_path))

    assert not (tmp_path / "converters").exists()


async def test_a_copy_that_changes_its_sources_key_is_refused_even_unsaved(tmp_path: Path) -> None:
    source = AzureSpeechTextToAudioConverter(azure_speech_region="eastus", azure_speech_key="source-key")
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(source, name="startup_speech")
    request = CreateConverterRequest(
        name="typed_key_speech",
        type="AzureSpeechTextToAudioConverter",
        persist=True,
        source=SourceInstanceSpec(
            source_name="startup_speech",
            source_hash=source.get_identifier().hash,
            params={"azure_speech_key": "typed-key"},
        ),
    )

    with pytest.raises(ValueError) as refusal:
        await ConverterService().create_converter_async(request=request, recipes_source=str(tmp_path))

    assert not isinstance(refusal.value, NotSaveableError)
    assert str(refusal.value) == (
        "A copy keeps its source's connection settings, so it can't set azure_speech_key. "
        "Create a new one to use different settings."
    )
    assert not (tmp_path / "converters").exists()


@pytest.mark.parametrize("persist", [True, False])
async def test_a_copy_of_a_temporary_converter_that_changes_a_connection_setting_is_refused_as_a_copy(
    tmp_path: Path, persist: bool
) -> None:
    source = AzureSpeechTextToAudioConverter(azure_speech_region="eastus", azure_speech_key="source-key")
    ConverterRegistry.get_registry_singleton().instances.register(source, name="launch_speech")
    request = CreateConverterRequest(
        name="westus_speech",
        type="AzureSpeechTextToAudioConverter",
        persist=persist,
        source=SourceInstanceSpec(
            source_name="launch_speech",
            source_hash=source.get_identifier().hash,
            params={"azure_speech_region": "westus"},
        ),
    )

    with pytest.raises(ValueError) as refusal:
        await ConverterService().create_converter_async(request=request, recipes_source=str(tmp_path))

    # Not the not-saveable refusal, which would say the copy can still be created without saving it.
    assert not isinstance(refusal.value, NotSaveableError)
    assert str(refusal.value) == (
        "A copy keeps its source's connection settings, so it can't set azure_speech_region. "
        "Create a new one to use different settings."
    )
    assert ConverterRegistry.get_registry_singleton().instances.get("westus_speech") is None
    assert not (tmp_path / "converters").exists()


async def test_a_saved_copy_edited_to_change_where_its_source_sends_requests_doesnt_restore(tmp_path: Path) -> None:
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(
            AzureSpeechTextToAudioConverter(azure_speech_region="eastus", azure_speech_key="source-key"),
            name="startup_speech",
        )
    folder = tmp_path / "converters"
    folder.mkdir()
    (folder / "westus_speech.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "class_module": AzureSpeechTextToAudioConverter.__module__,
                "class_name": "AzureSpeechTextToAudioConverter",
                "params": {"azure_speech_region": "westus"},
                "source": "startup_speech",
            }
        ),
        encoding="utf-8",
    )

    failures = (await _restore(tmp_path)).failures

    assert [(failure.name, failure.reason) for failure in failures] == [
        ("westus_speech", RestoreFailureReason.BUILD_ERROR)
    ]
    assert "A copy keeps its source's connection settings, so it can't set azure_speech_region." in (
        failures[0].message
    )
    assert "westus_speech" not in instances.get_names()


async def test_a_copy_whose_converter_is_gone_doesnt_restore(
    startup_replace: SearchReplaceConverter, tmp_path: Path
) -> None:
    await ConverterService().create_converter_async(
        request=_copy_request("bird_replace", source=startup_replace, params={"replace": "bird"}),
        recipes_source=str(tmp_path),
    )
    ConverterRegistry.reset_registry_singleton()

    failures = (await _restore(tmp_path)).failures

    assert [(failure.name, failure.reason, failure.message) for failure in failures] == [
        (
            "bird_replace",
            RestoreFailureReason.MISSING_DEPENDENCY,
            "Uses converter 'startup_replace', which doesn't exist.",
        )
    ]
    assert "bird_replace" not in ConverterRegistry.get_registry_singleton().instances.get_names()


async def test_restores_a_copy_of_a_saved_converter_after_the_converter_it_copies(tmp_path: Path) -> None:
    service = ConverterService()
    saved = await service.create_converter_async(
        request=_persist("cat_replace", "SearchReplaceConverter", {"pattern": "cat", "replace": "dog"}),
        recipes_source=str(tmp_path),
    )
    source = ConverterRegistry.get_registry_singleton().instances.get(saved.converter_id)
    request = CreateConverterRequest(
        name="bird_replace",
        type="SearchReplaceConverter",
        persist=True,
        source=SourceInstanceSpec(
            source_name="cat_replace", source_hash=source.get_identifier().hash, params={"replace": "bird"}
        ),
    )
    await service.create_converter_async(request=request, recipes_source=str(tmp_path))
    ConverterRegistry.reset_registry_singleton()

    assert (await _restore(tmp_path)).failures == []

    restored = ConverterRegistry.get_registry_singleton().instances.get("bird_replace")
    assert restored is not None
    assert restored.get_identifier().params["pattern"] == "cat"
    assert restored.get_identifier().params["replace_list"] == ["bird"]


async def test_a_saved_copy_takes_its_sign_in_from_the_converter_it_copies(tmp_path: Path) -> None:
    source = AzureSpeechTextToAudioConverter(azure_speech_region="eastus", azure_speech_key="source-key")
    instances = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        instances.register(source, name="startup_speech")
    request = CreateConverterRequest(
        name="ava_speech",
        type="AzureSpeechTextToAudioConverter",
        persist=True,
        source=SourceInstanceSpec(
            source_name="startup_speech",
            source_hash=source.get_identifier().hash,
            params={"synthesis_voice_name": "en-US-AvaNeural"},
        ),
    )

    await ConverterService().create_converter_async(request=request, recipes_source=str(tmp_path))
    ConverterRegistry.reset_registry_singleton()
    restarted = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        restarted.register(
            AzureSpeechTextToAudioConverter(azure_speech_region="eastus", azure_speech_key="source-key"),
            name="startup_speech",
        )

    assert "source-key" not in (tmp_path / "converters" / "ava_speech.json").read_text()
    assert (await _restore(tmp_path)).failures == []
    restored = restarted.get("ava_speech")
    assert restored is not None
    assert restored.get_identifier().params["synthesis_voice_name"] == "en-US-AvaNeural"


@pytest.mark.usefixtures("patch_central_database")
async def test_a_copy_can_only_change_to_entries_that_come_back_after_a_restart(tmp_path: Path) -> None:
    targets = TargetRegistry.get_registry_singleton().instances
    chat = MockPromptTarget()
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        targets.register(chat, name="chat")
    targets.register(MockPromptTarget(), name="temporary_chat")
    source = TranslationConverter(converter_target=chat, language="French")
    converters = ConverterRegistry.get_registry_singleton().instances
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        converters.register(source, name="startup_translation")
    request = CreateConverterRequest(
        name="spanish_translation",
        type="TranslationConverter",
        persist=True,
        source=SourceInstanceSpec(
            source_name="startup_translation",
            source_hash=source.get_identifier().hash,
            params={"language": "Spanish", "converter_target": "temporary_chat"},
        ),
    )

    try:
        with pytest.raises(NotSaveableError) as refusal:
            await ConverterService().create_converter_async(request=request, recipes_source=str(tmp_path))
    finally:
        TargetRegistry.reset_registry_singleton()

    assert str(refusal.value) == (
        "Uses temporary target 'temporary_chat', which won't exist after a restart. "
        "It can still be created without saving it."
    )
    assert not (tmp_path / "converters").exists()


async def test_a_copy_is_not_saved_when_its_settings_changed_since_they_were_shown(
    startup_replace: SearchReplaceConverter, tmp_path: Path
) -> None:
    request = _copy_request("bird_replace", source=startup_replace, params={"replace": "bird"})
    request.source = request.source.model_copy(update={"effective_hash": "a" * 64}) if request.source else None

    with pytest.raises(ValueError, match="Temporary converter configuration has changed"):
        await ConverterService().create_converter_async(request=request, recipes_source=str(tmp_path))

    assert not (tmp_path / "converters").exists()


async def test_a_copy_with_a_taken_name_is_a_conflict(startup_replace: SearchReplaceConverter, tmp_path: Path) -> None:
    with pytest.raises(SavedEntryConflictError, match="already"):
        await ConverterService().create_converter_async(
            request=_copy_request("startup_replace", source=startup_replace, params={"replace": "bird"}),
            recipes_source=str(tmp_path),
        )

    assert not (tmp_path / "converters").exists()


def _wordswap_copy_request(*, source: ColloquialWordswapConverter, params: dict[str, Any]) -> CreateConverterRequest:
    return CreateConverterRequest(
        name="plain_wordswap",
        type="ColloquialWordswapConverter",
        persist=True,
        source=SourceInstanceSpec(
            source_name="startup_wordswap", source_hash=source.get_identifier().hash, params=params
        ),
    )


def _register_startup_wordswap(swaps: Path) -> ColloquialWordswapConverter:
    swaps.write_text("hello:\n  - wassup\n", encoding="utf-8")
    source = ColloquialWordswapConverter(deterministic=True, wordswap_path=swaps)
    with registration_origin(RegistryEntryOrigin.CONFIGURATION):
        ConverterRegistry.get_registry_singleton().instances.register(source, name="startup_wordswap")
    return source


@pytest.mark.parametrize("left_empty", [None, ""])
async def test_a_saved_copy_that_leaves_an_optional_file_empty_comes_back_without_it(
    tmp_path: Path, left_empty: str | None
) -> None:
    swaps = tmp_path / "swaps.yaml"
    source = _register_startup_wordswap(swaps)

    copy = await ConverterService().create_converter_async(
        request=_wordswap_copy_request(source=source, params={"wordswap_path": left_empty}),
        recipes_source=str(tmp_path),
    )

    assert copy.origin is RegistryEntryOrigin.SAVED
    assert copy.identifier.params.get("wordswap_path") is None
    assert _saved_converter(tmp_path, "plain_wordswap")["params"] == {"wordswap_path": None}
    ConverterRegistry.reset_registry_singleton()
    _register_startup_wordswap(swaps)
    assert (await _restore(tmp_path)).failures == []
    restored = ConverterRegistry.get_registry_singleton().instances.get("plain_wordswap")
    assert restored is not None
    assert restored.get_identifier().params.get("wordswap_path") is None


async def test_a_copy_that_uploads_a_file_is_not_saved(tmp_path: Path) -> None:
    source = _register_startup_wordswap(tmp_path / "swaps.yaml")
    upload = _make_data_uri(mime_type="application/yaml", content=b"hello:\n  - wassup\n")

    with pytest.raises(NotSaveableError) as refusal:
        await ConverterService().create_converter_async(
            request=_wordswap_copy_request(source=source, params={"wordswap_path": upload}),
            recipes_source=str(tmp_path),
        )

    assert refusal.value.cause == "Saved converters can't keep uploaded files yet ('wordswap_path')."
    assert ConverterRegistry.get_registry_singleton().instances.get("plain_wordswap") is None
    assert not (tmp_path / "converters").exists()


class _LaunchScriptCaesarConverter(CaesarConverter):
    """A converter class that only a scan's launch script registers."""


async def test_types_say_a_converter_type_a_launch_script_added_cant_be_saved() -> None:
    service = ConverterService()
    with registration_origin(RegistryEntryOrigin.TEMPORARY):
        service._registry.register_class(_LaunchScriptCaesarConverter)

    types = await service.list_converter_types_async()

    reasons = {item.converter_type: item.not_saveable_reason for item in types.items}
    assert reasons["_LaunchScriptCaesarConverter"] == (
        "'_LaunchScriptCaesarConverter' was added by a scan's launch script, so a saved entry of it couldn't be "
        "restored after a restart."
    )
    assert reasons["CaesarConverter"] is None
