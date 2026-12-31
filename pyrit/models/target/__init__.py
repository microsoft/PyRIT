# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Canonical data models for how PyRIT interacts with targets.

This sub-package groups the value objects that describe a target interaction and
own their own ``MessagePiece.prompt_metadata`` (de)serialization:

* ``TokenUsage`` — provider-agnostic token accounting for a model call.
* ``JsonResponseConfig`` — PyRIT's canonical JSON-response request config.
* ``TargetCapabilities`` / ``CapabilityName`` — what a target natively supports.
* ``TargetHealth`` / ``TargetHealthStatus`` / ``TargetHealthProblem`` / ``TargetHealthSource`` — what PyRIT
  observed about whether a target can be used.
* ``JsonSchemaDefinition`` and the shared JSON-schema registry / metadata keys.

Everything here is re-exported from the top-level ``pyrit.models`` package, so
callers should keep importing from ``pyrit.models`` (e.g.
``from pyrit.models import TokenUsage``).
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit.models.target.json_response_config import JsonResponseConfig
    from pyrit.models.target.json_schema_definition import (
        COMMON_JSON_SCHEMAS,
        JSON_SCHEMA_METADATA_KEY,
        SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY,
        JsonSchemaDefinition,
        get_common_json_schema,
        register_common_json_schema,
        unregister_common_json_schema,
    )
    from pyrit.models.target.request_generation_config import (
        GenerationRange,
        GrammarResolution,
        GrammarSpec,
        ParameterResolution,
        RequestGenerationConfig,
        RequestGenerationInfo,
    )
    from pyrit.models.target.target_capabilities import CapabilityName, TargetCapabilities
    from pyrit.models.target.target_health import (
        TargetHealth,
        TargetHealthProblem,
        TargetHealthSource,
        TargetHealthStatus,
    )
    from pyrit.models.target.token_logprobs import TokenLogprob, TokenLogprobAlternative, TokenLogprobs
    from pyrit.models.target.token_usage import (
        TOKEN_USAGE_METADATA_PREFIX,
        TokenUsage,
        read_usage_int,
        read_usage_value,
    )
    from pyrit.models.target.web_search_config import WebSearchConfig, WebSearchMode

_LAZY_EXPORTS: dict[str, str] = {
    "COMMON_JSON_SCHEMAS": "pyrit.models.target.json_schema_definition",
    "CapabilityName": "pyrit.models.target.target_capabilities",
    "GenerationRange": "pyrit.models.target.request_generation_config",
    "GrammarResolution": "pyrit.models.target.request_generation_config",
    "GrammarSpec": "pyrit.models.target.request_generation_config",
    "JSON_SCHEMA_METADATA_KEY": "pyrit.models.target.json_schema_definition",
    "JsonResponseConfig": "pyrit.models.target.json_response_config",
    "JsonSchemaDefinition": "pyrit.models.target.json_schema_definition",
    "RequestGenerationConfig": "pyrit.models.target.request_generation_config",
    "RequestGenerationInfo": "pyrit.models.target.request_generation_config",
    "SEED_RESPONSE_JSON_SCHEMA_METADATA_KEY": "pyrit.models.target.json_schema_definition",
    "TOKEN_USAGE_METADATA_PREFIX": "pyrit.models.target.token_usage",
    "TargetCapabilities": "pyrit.models.target.target_capabilities",
    "TargetHealth": "pyrit.models.target.target_health",
    "TargetHealthProblem": "pyrit.models.target.target_health",
    "TargetHealthSource": "pyrit.models.target.target_health",
    "TargetHealthStatus": "pyrit.models.target.target_health",
    "ParameterResolution": "pyrit.models.target.request_generation_config",
    "TokenUsage": "pyrit.models.target.token_usage",
    "TokenLogprob": "pyrit.models.target.token_logprobs",
    "TokenLogprobAlternative": "pyrit.models.target.token_logprobs",
    "TokenLogprobs": "pyrit.models.target.token_logprobs",
    "WebSearchConfig": "pyrit.models.target.web_search_config",
    "WebSearchMode": "pyrit.models.target.web_search_config",
    "get_common_json_schema": "pyrit.models.target.json_schema_definition",
    "read_usage_int": "pyrit.models.target.token_usage",
    "read_usage_value": "pyrit.models.target.token_usage",
    "register_common_json_schema": "pyrit.models.target.json_schema_definition",
    "unregister_common_json_schema": "pyrit.models.target.json_schema_definition",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    """
    Resolve a public target export on first access.

    Args:
        name (str): The requested public name.

    Returns:
        object: The resolved export.
    """
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    """Return package attributes, including unresolved exports."""
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
