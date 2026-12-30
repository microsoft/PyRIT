# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Converter-related request and response models.

This module defines the Instance models and preview functionality.
"""

from typing import Any, Self

from pydantic import BaseModel, Field, model_validator

from pyrit.backend.models.common import (
    MAX_IDENTIFIER_LENGTH,
    MAX_ITEMS,
    REGISTRY_INSTANCE_NAME_PATTERN,
    IdentifierStr,
    RegistrationRequest,
)
from pyrit.models import ConverterIdentifier, Parameter, PromptDataType, validate_registry_name
from pyrit.models.catalog import RegistryEntryOrigin
from pyrit.models.component_spec import SourceInstanceSpec

__all__ = [
    "ConverterInstance",
    "ConverterInstanceListResponse",
    "ConverterTypeEntry",
    "ConverterTypeResponse",
    "CreateConverterRequest",
    "ConverterPreviewRequest",
    "ConverterPreviewResponse",
    "PreviewStep",
]


# ============================================================================
# Converter Types
# ============================================================================


class ConverterTypeEntry(BaseModel):
    """A converter type available from the backend registry."""

    converter_type: str = Field(..., description="Converter class name (e.g., 'Base64Converter')")
    supported_input_types: list[str] = Field(
        default_factory=list, description="Input data types supported by this converter type"
    )
    supported_output_types: list[str] = Field(
        default_factory=list, description="Output data types produced by this converter type"
    )
    parameters: list[Parameter] = Field(
        default_factory=list, description="Constructor parameters for dynamic form generation"
    )
    is_llm_based: bool = Field(False, description="Whether this converter requires an LLM target")
    description: str | None = Field(None, description="Short description of the converter from its docstring")
    not_saveable_reason: str | None = Field(
        None,
        description=(
            "Why a converter of this type can't be saved, or None when it can be. The values a converter is given "
            "are checked when it's saved"
        ),
    )


class ConverterTypeResponse(BaseModel):
    """Response for listing available converter types from the registry."""

    items: list[ConverterTypeEntry] = Field(..., description="List of available converter types")


# ============================================================================
# Converter Instances (Runtime Objects)
# ============================================================================


class ConverterInstance(BaseModel):
    """
    A registered converter instance.

    Pairs the registry name with the converter's identity and editable parameter
    metadata. Parameter defaults describe the registered instance's settings.
    """

    converter_id: str = Field(..., description="Converter instance registry name")
    identifier: ConverterIdentifier = Field(..., description="The converter's identity/configuration projection")
    is_llm_based: bool = Field(False, description="Whether this converter requires an LLM target")
    description: str | None = Field(None, description="Short description of the converter type")
    reconstructable: bool = False
    reconstruction_error: str | None = None
    parameters: list[Parameter] = Field(
        default_factory=list, description="Editable inputs with source-specific defaults"
    )
    origin: RegistryEntryOrigin | None = Field(
        None,
        description=(
            "Where the converter comes from: 'saved' (restored at every start), 'configuration' (the server's "
            "startup scripts), or 'temporary' (gone after a restart or reinitialization)"
        ),
    )


class ConverterInstanceListResponse(BaseModel):
    """Response for listing converter instances."""

    items: list[ConverterInstance] = Field(..., description="List of converter instances")


class ConverterParametersRequest(BaseModel):
    """The converter type and constructor parameters that a converter is built from."""

    type: IdentifierStr = Field(..., description="Converter type (e.g., 'Base64Converter')")
    params: dict[IdentifierStr, Any] = Field(
        default_factory=dict,
        max_length=MAX_ITEMS,
        description="Converter constructor parameters",
    )


class CreateConverterRequest(ConverterParametersRequest, RegistrationRequest):
    """Request to create a new converter instance."""

    name: str | None = Field(
        None,
        min_length=1,
        pattern=REGISTRY_INSTANCE_NAME_PATTERN,
        description="Unique registry name for the converter instance",
    )
    persist: bool = Field(
        False,
        description=(
            "Save the converter so it comes back after the backend restarts or is reinitialized (true), or keep it "
            "only until then (false). A saved converter needs a name of lowercase letters, digits, and underscores, "
            "can't hold a key or use an uploaded file, and can't be private or a copy made with source."
        ),
    )
    source: SourceInstanceSpec | None = None
    private: bool | None = Field(
        None,
        description=(
            "Whether only the signed-in user who creates it can see and use it. Omitted, it is shared, unless "
            "it is built on your private targets; then it is private and false is refused. true requires register=true."
        ),
    )

    @model_validator(mode="after")
    def _validate_registration(self) -> Self:
        if self.register_instance and not self.name:
            raise ValueError("name is required when register=true")
        if self.source is not None and self.params:
            raise ValueError("Use source.params for reconstruction overrides")
        return self

    @model_validator(mode="after")
    def _validate_persist(self) -> Self:
        if not self.persist:
            return self
        if not self.register_instance:
            raise ValueError("persist requires register=true")
        if self.name is None:
            raise ValueError("persist requires a name")
        validate_registry_name(self.name)
        if self.source is not None:
            raise ValueError("A copy made with source can't be saved; leave out persist or source")
        # A saved converter is restored with no caller, so it would come back shared.
        if self.private:
            raise ValueError("A private converter can't be saved; leave out persist or private")
        return self


class ConverterSaveabilityRequest(ConverterParametersRequest):
    """A converter to check, as a create request would give it, without building or saving it."""


class UnregisteredConverter(BaseModel):
    """A constructed descriptor, without a registry ID."""

    identifier: ConverterIdentifier


# ============================================================================
# Converter Preview
# ============================================================================


class PreviewStep(BaseModel):
    """A single step in the conversion preview."""

    converter_id: str = Field(..., description="Converter instance ID")
    converter_type: str = Field(..., description="Converter type")
    input_value: str = Field(..., description="Input to this converter")
    input_data_type: PromptDataType = Field(..., description="Input data type")
    output_value: str = Field(..., description="Output from this converter")
    output_data_type: PromptDataType = Field(..., description="Output data type")
    output_value_url: str | None = Field(
        default=None,
        description=(
            "Client-fetchable URL for a media output (e.g. /api/media?path=... or a SAS-signed blob URL). "
            "None for text."
        ),
    )
    source: SourceInstanceSpec | None = None
    identifier: ConverterIdentifier | None = None
    provenance: str | None = None


class ConverterPreviewRequest(BaseModel):
    """Request to preview converter transformation."""

    original_value: str = Field(..., description="Text to convert")
    original_value_data_type: PromptDataType = Field(default="text", description="Data type of original value")
    converter_ids: list[IdentifierStr] = Field(..., max_length=MAX_ITEMS, description="Converter instance IDs to apply")
    converter_specs: list[SourceInstanceSpec | None] | None = Field(None, max_length=MAX_ITEMS)

    @model_validator(mode="after")
    def _validate_specs(self) -> Self:
        if self.converter_specs is not None and len(self.converter_specs) != len(self.converter_ids):
            raise ValueError("converter_specs must match converter_ids in order")
        return self

    start_token: str = Field(
        default="⟪",
        min_length=1,
        max_length=MAX_IDENTIFIER_LENGTH,
        description="Opening marker for selected text regions",
    )
    end_token: str = Field(
        default="⟫",
        min_length=1,
        max_length=MAX_IDENTIFIER_LENGTH,
        description="Closing marker for selected text regions",
    )


class ConverterPreviewResponse(BaseModel):
    """Response from converter preview."""

    original_value: str = Field(..., description="Original input text")
    original_value_data_type: PromptDataType = Field(..., description="Data type of original value")
    converted_value: str = Field(..., description="Final converted text")
    converted_value_data_type: PromptDataType = Field(..., description="Data type of converted value")
    converted_value_url: str | None = Field(
        default=None,
        description=(
            "Client-fetchable URL for a media converted value (e.g. /api/media?path=... or a SAS-signed blob URL). "
            "None for text."
        ),
    )
    steps: list[PreviewStep] = Field(..., description="Step-by-step conversion results")
