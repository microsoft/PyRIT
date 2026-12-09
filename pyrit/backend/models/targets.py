# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
REST envelopes and write-request types for the target endpoints.

The canonical target instance type (``TargetInstance``) lives in
``pyrit.models.catalog.target`` and should be imported from there directly.
"""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from pyrit.backend.models.common import (
    MAX_ITEMS,
    REGISTRY_INSTANCE_NAME_PATTERN,
    IdentifierStr,
    PaginationInfo,
    RegistrationRequest,
)
from pyrit.common import AuthMode
from pyrit.models import (
    GenerationRange,
    JSONValue,
    Parameter,
    TargetCapabilities,
    TargetIdentifier,
    validate_registry_name,
)
from pyrit.models.catalog import TargetInstance
from pyrit.models.component_spec import SourceInstanceSpec
from pyrit.setup.environment_loading import _parse_akv_secret_url

__all__ = [
    "CreateTargetRequest",
    "DetectTargetCapabilitiesRequest",
    "ServerCredentialChoice",
    "TargetListResponse",
    "TargetTypeEntry",
    "TargetTypeResponse",
    "UpdateTargetCredentialsRequest",
]


class DetectTargetCapabilitiesRequest(BaseModel):
    """The target identity selected before starting discovery."""

    expected_hash: str = Field(..., min_length=1, max_length=128)


def _default_auth_modes() -> list[AuthMode]:
    return ["api_key"]


class ServerCredentialChoice(BaseModel):
    """A server credential users can pick, without the key or the variable that holds it."""

    name: str = Field(..., description="The name to send as server_credential")
    endpoint: str = Field(..., description="The only endpoint the credential is sent to")


class TargetTypeEntry(BaseModel):
    """A target type available from the backend registry."""

    target_type: str = Field(..., description="Target class name (e.g., 'OpenAIChatTarget')")
    parameters: list[Parameter] = Field(
        default_factory=list,
        description="Constructor parameters for dynamic form generation",
    )
    supported_auth_modes: list[AuthMode] = Field(
        default_factory=_default_auth_modes,
        description="Authentication modes this target type supports",
    )
    saveable_auth_modes: list[AuthMode] = Field(
        default_factory=list,
        description=(
            "The supported authentication modes a saved target of this type can use. Empty when the type can't "
            "be saved; not_saveable_reason says why. The values a target is given are checked when it's saved"
        ),
    )
    not_saveable_reason: str | None = Field(
        None, description="Why a target of this type can't be saved, or None when it can be with a saveable mode"
    )
    description: str | None = Field(None, description="Short description of the target from its docstring")
    server_credentials: list[ServerCredentialChoice] = Field(
        default_factory=list,
        description="Server credentials an administrator lets users pick for a target of this type",
    )
    supports_key_vault_secret: bool = Field(
        False,
        description="Whether an administrator can give a target of this type its key from a Key Vault secret",
    )


class TargetTypeResponse(BaseModel):
    """Response for listing available target types from the registry."""

    items: list[TargetTypeEntry] = Field(..., description="List of available target types")


class TargetListResponse(BaseModel):
    """Response for listing target instances."""

    items: list[TargetInstance] = Field(..., description="List of target instances")
    pagination: PaginationInfo = Field(..., description="Pagination metadata")


class TargetParametersRequest(BaseModel):
    """
    The target type, constructor parameters, auth mode, and server credential or Key Vault secret that a target is
    built from.
    """

    type: IdentifierStr = Field(..., description="Target type (e.g., 'OpenAIChatTarget')")
    params: dict[IdentifierStr, JSONValue] = Field(
        default_factory=dict, max_length=MAX_ITEMS, description="Target constructor parameters"
    )
    auth_mode: AuthMode = Field(
        "api_key",
        description=(
            "Authentication mode. 'api_key' uses the api_key in params (default). "
            "'identity' omits the key so the target authenticates itself via an ambient "
            "Azure identity (Entra ID token or DefaultAzureCredential); requires an Azure "
            "endpoint and is supported by OpenAI-family targets, AzureMLChatTarget, "
            "AzureBlobStorageTarget, and PromptShieldTarget. 'none' reads no key and sends a fixed "
            "placeholder, for OpenAI-compatible servers that need no key; supported by OpenAI-family targets."
        ),
    )
    server_credential: str | None = Field(
        None,
        pattern=r"^[a-z][a-z0-9_]{0,63}$",
        description=(
            "A server credential from this server's list to use as the target's key, with auth_mode 'api_key'. "
            "The target's endpoint must be the credential's; the key is never returned or saved"
        ),
    )
    key_vault_secret: str | None = Field(
        None,
        max_length=2048,
        description=(
            "The URL of an Azure Key Vault secret, https://<vault>.vault.azure.net/secrets/<name>[/<version>], whose "
            "value is the target's key, with auth_mode 'api_key'. This server reads it with its own Azure identity "
            "when the target is created and each time a saved one is restored, so only administrators can use it; "
            "the key is never returned or saved"
        ),
    )

    @field_validator("key_vault_secret")
    @classmethod
    def _validate_key_vault_secret_url(cls, value: str | None) -> str | None:
        if value is not None:
            _parse_akv_secret_url(value)
        return value

    @model_validator(mode="after")
    def _validate_server_credential(self) -> "TargetParametersRequest":
        if self.server_credential is None:
            return self
        if self.auth_mode != "api_key":
            raise ValueError("server_credential needs auth_mode 'api_key'")
        if self.params.get("api_key") not in (None, ""):
            raise ValueError("Send either an api_key or a server_credential, not both")
        return self

    @model_validator(mode="after")
    def _validate_key_vault_secret(self) -> "TargetParametersRequest":
        if self.key_vault_secret is None:
            return self
        if self.server_credential is not None:
            raise ValueError("Send either a server_credential or a key_vault_secret, not both")
        if self.auth_mode != "api_key":
            raise ValueError("key_vault_secret needs auth_mode 'api_key'")
        if self.params.get("api_key") not in (None, ""):
            raise ValueError("Send either an api_key or a key_vault_secret, not both")
        return self


class CreateTargetRequest(TargetParametersRequest, RegistrationRequest):
    """Request to create a new target instance."""

    name: str | None = Field(
        None,
        min_length=1,
        pattern=REGISTRY_INSTANCE_NAME_PATTERN,
        description="Unique registry name, required unless register is false",
    )
    persist: bool = Field(
        False,
        description=(
            "Save the target so it comes back after the backend restarts or is reinitialized (true), or keep it "
            "only until then (false). A saved target needs a name of lowercase letters, digits, and underscores, "
            "and can't hold a key: it authenticates with Microsoft Entra ID ('identity'), needs no key, or reads "
            "its key from a server_credential or key_vault_secret again at every restore."
        ),
    )
    source: SourceInstanceSpec | None = None
    private: bool | None = Field(
        None,
        description=(
            "Whether only the signed-in user who creates the target can see and use it, and anything built with "
            "it. Omitted, it is shared, unless it is built on your private targets; then it is private and false "
            "is refused. A private target requires register=true and can't be saved with persist."
        ),
    )
    allow_credential_updates: bool | None = Field(
        None,
        description=(
            "Whether the target's API key and request headers can be updated in place later, through "
            "PUT /api/targets/{name}/credentials: by you alone when the target is private, and by anyone signed in "
            "when it is shared. Omitted, a private target allows updates if its type can make them (OpenAI-family "
            "targets other than RealtimeTarget), and a shared target doesn't. True is refused for a type that "
            "can't, and for a saved target."
        ),
    )

    @model_validator(mode="after")
    def _validate_registration(self) -> Self:
        # A copy is never registered, so the source check reports a registered copy instead.
        if self.register_instance and self.name is None and self.source is None:
            raise ValueError("name is required when register=true")
        return self

    @model_validator(mode="after")
    def _validate_source(self) -> Self:
        if self.source is None:
            return self
        if self.server_credential is not None:
            raise ValueError("server_credential can't be used with source")
        if self.key_vault_secret is not None:
            raise ValueError("key_vault_secret can't be used with source")
        if self.register_instance:
            raise ValueError("source requires register=false")
        if self.params:
            raise ValueError("a copy takes its overrides in source.params")
        if "auth_mode" in self.model_fields_set:
            raise ValueError("a copy uses its source's auth mode, so auth_mode can't be set")
        return self

    @model_validator(mode="after")
    def _validate_persist(self) -> Self:
        if not self.persist:
            return self
        if not self.register_instance:
            raise ValueError("persist requires register=true")
        # A saved target is restored with no caller, so it would come back shared, and its credentials can't change.
        if self.private:
            raise ValueError("A private target can't be saved; leave out persist or private")
        if self.allow_credential_updates:
            raise ValueError(
                "A saved target's credentials can't be updated; leave out persist or allow_credential_updates"
            )
        if self.name is not None:
            validate_registry_name(self.name)
        return self


class TargetSaveabilityRequest(TargetParametersRequest):
    """A target to check, as a create request would give it, without building or saving it."""


class UnregisteredTarget(BaseModel):
    """A constructed target descriptor with no registry key or object handle."""

    identifier: TargetIdentifier
    capabilities: TargetCapabilities
    generation_ranges: dict[str, GenerationRange] = Field(
        default_factory=dict,
        description="Inclusive runtime bounds keyed by generation option name; missing entries mean unknown bounds",
    )


class UpdateTargetCredentialsRequest(BaseModel):
    """
    Request to update a target's API key or request headers in place.

    Only targets created with credential updates allowed accept it: a private one from its owner, a shared one
    from anyone signed in.
    """

    model_config = ConfigDict(extra="forbid")

    api_key: str | None = Field(
        None,
        max_length=16_384,
        description=(
            "The new API key or access token. If the target has an explicit Authorization header, update that "
            "header instead of sending just api_key. Never returned."
        ),
    )
    headers: dict[str, str] | None = Field(
        None,
        min_length=1,
        max_length=MAX_ITEMS,
        description=(
            "Request headers to set, each replacing any header of the same name (case-insensitive), wherever the "
            "target was configured with it. Any header that carries credentials can be set, such as Authorization, "
            "x-api-key, or Cookie (the whole cookie string). Values are never returned."
        ),
    )
    private: bool | None = Field(
        None,
        description=(
            "Whether you expect the target to be private. When set and the target's visibility differs, nothing "
            "changes and the request fails with 409, so a token meant for your private target never reaches a "
            "shared target that took its name."
        ),
    )

    @model_validator(mode="after")
    def _require_a_credential(self) -> Self:
        if self.api_key is None and not self.headers:
            raise ValueError("Set api_key, headers, or both")
        return self
