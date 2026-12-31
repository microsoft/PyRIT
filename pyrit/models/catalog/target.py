# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Target instance catalog models.

Targets have two concepts:

- Types: Static metadata bundled with the frontend (from the registry).
- Instances: Runtime objects created via the API with specific configuration.

The ``TargetInstance`` model is the wire-format snapshot for a runtime
target, used by both the backend (as a REST response payload) and external
REST clients (the CLI today, future external clients tomorrow). Because it
*is* the REST response model (FastAPI serves it directly), per-field
``Field(..., description=...)`` strings live here so they surface in the
generated OpenAPI schema.

Identity lives on the embedded ``TargetIdentifier`` (class
name, endpoint, model name, generation params, inner-target identifiers) and is
*not* duplicated as flat fields on ``TargetInstance``. Capabilities live on the
embedded ``TargetCapabilities``.
"""

from typing import Literal

from pydantic import BaseModel, Field

from pyrit.models.catalog.registry_recipe import RegistryEntryOrigin
from pyrit.models.identifiers.component_identifier import JSONValue
from pyrit.models.identifiers.target_identifier import TargetIdentifier
from pyrit.models.target.request_generation_config import GenerationRange
from pyrit.models.target.target_capabilities import TargetCapabilities
from pyrit.models.target.target_health import TargetHealth


class TargetInstance(BaseModel):
    """
    A runtime target instance.

    Created either by an initializer (at startup) or by user (via API).
    Also used as the create-target response (same shape as GET).

    Identity (class name, endpoint, model name, generation params, and inner
    target identifiers) is carried by the typed ``identifier``; those values are
    read from there rather than mirrored as flat fields. ``target_registry_name``,
    ``capabilities``, ``inner_targets``, and ``target_specific_params`` are
    presentation concerns the identifier does not own.
    """

    target_registry_name: str = Field(..., description="Target registry key (e.g., 'azure_openai_chat')")
    identifier: TargetIdentifier = Field(
        ...,
        description=(
            "The target's typed, lossless TargetIdentifier: class name, promoted "
            "params (endpoint, model_name, temperature, ...), content hash, and inner "
            "target identifiers. Source of truth for the target's identity."
        ),
    )
    capabilities: TargetCapabilities = Field(..., description="Structured snapshot of target capabilities")
    generation_ranges: dict[str, GenerationRange] = Field(
        default_factory=dict,
        description="Inclusive runtime bounds keyed by generation option name; missing entries mean unknown bounds",
    )
    supports_history_replay: bool = Field(
        False,
        description="Effective history replay support, including configured adapters and provider restoration",
    )
    target_specific_params: dict[str, JSONValue] | None = Field(
        None,
        description="Non-promoted constructor parameters, curated for display (e.g., RoundRobin weights)",
    )
    inner_targets: list["TargetInstance"] | None = Field(
        None,
        description="Inner targets for composite targets like RoundRobinTarget (full instances, not just identifiers)",
    )
    private: bool = Field(
        False,
        description="Whether the target is private: only the user who created it can see and use it",
    )
    allow_credential_updates: bool = Field(
        False,
        description=(
            "Whether the target's API key and request headers can be updated in place through "
            "PUT /api/targets/{name}/credentials: by its owner when it is private, by anyone signed in when it is "
            "shared"
        ),
    )
    health: TargetHealth | None = Field(
        None,
        description=(
            "What PyRIT last observed about whether the target can be used: from a request through it, or through "
            "a copy of it, or from a health check's test request. Null until something shows it, and after the "
            "target's credentials change"
        ),
    )
    capabilities_detected: bool = Field(
        False,
        description="Whether the capabilities come from detection, instead of being the ones the target declares",
    )
    capability_detection_error: str | None = Field(
        None,
        description=(
            "Why the latest capability detection failed, so the target kept the capabilities it had. Null when it "
            "didn't fail, and after the target's credentials change"
        ),
    )
    capability_detection_state: Literal["waiting", "checking"] | None = Field(
        None,
        description=(
            "Whether the target is waiting for capability detection or being checked, whoever started it. Null when "
            "no detection is queued"
        ),
    )
    origin: RegistryEntryOrigin | None = Field(
        None,
        description=(
            "Where the target comes from: 'saved' (restored at every start), 'configuration' (registered by "
            "the server's startup scripts), or 'temporary' (created through the API without saving, or "
            "registered by a scan's launch scripts; gone after a restart or a configuration apply). None for "
            "an inner target"
        ),
    )
