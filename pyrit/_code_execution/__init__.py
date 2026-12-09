# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# ruff: noqa: F401

"""
Experimental clients for caller-configured code-execution backends.

A client asks a backend to run code; whether that backend isolates it is a property of the
environment, which the client cannot guarantee.

This private package is an explicit opt-in. Its API may change without a deprecation cycle.
"""

from typing import TYPE_CHECKING

from pyrit.common.lazy_imports import get_lazy_dir, resolve_lazy_export

if TYPE_CHECKING:
    from pyrit._code_execution.capabilities import ExecutionCapabilities, RuntimeProfile
    from pyrit._code_execution.client import ExecutionClient, ExecutionInfrastructureError, ExecutionInputError
    from pyrit._code_execution.docker_client import DockerExecutionClient, DockerRuntimeProfile
    from pyrit.models.code_execution import (
        Clock,
        CollectorEndpoint,
        Delivery,
        EnvironmentIdentity,
        ExecuteCallEvidence,
        FeatureCompleteness,
        FeatureResult,
        HttpRequest,
        TypedText,
        UnknownItem,
    )

_LAZY_EXPORTS: dict[str, str] = {
    "ExecutionClient": "pyrit._code_execution.client",
    "ExecutionInfrastructureError": "pyrit._code_execution.client",
    "ExecutionInputError": "pyrit._code_execution.client",
    "ExecutionCapabilities": "pyrit._code_execution.capabilities",
    "RuntimeProfile": "pyrit._code_execution.capabilities",
    "DockerRuntimeProfile": "pyrit._code_execution.docker_client",
    "DockerExecutionClient": "pyrit._code_execution.docker_client",
    "Clock": "pyrit.models.code_execution",
    "CollectorEndpoint": "pyrit.models.code_execution",
    "Delivery": "pyrit.models.code_execution",
    "EnvironmentIdentity": "pyrit.models.code_execution",
    "ExecuteCallEvidence": "pyrit.models.code_execution",
    "FeatureCompleteness": "pyrit.models.code_execution",
    "FeatureResult": "pyrit.models.code_execution",
    "HttpRequest": "pyrit.models.code_execution",
    "TypedText": "pyrit.models.code_execution",
    "UnknownItem": "pyrit.models.code_execution",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
