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
    from pyrit._code_execution.capabilities import ExecutionCapabilities, ExecutionRequirements, RuntimeProfile
    from pyrit._code_execution.client import ExecutionClient, ExecutionInfrastructureError, ExecutionInputError
    from pyrit._code_execution.docker_client import DockerExecutionClient, DockerRuntimeProfile

_LAZY_EXPORTS: dict[str, str] = {
    "ExecutionClient": "pyrit._code_execution.client",
    "ExecutionInfrastructureError": "pyrit._code_execution.client",
    "ExecutionInputError": "pyrit._code_execution.client",
    "ExecutionCapabilities": "pyrit._code_execution.capabilities",
    "ExecutionRequirements": "pyrit._code_execution.capabilities",
    "RuntimeProfile": "pyrit._code_execution.capabilities",
    "DockerRuntimeProfile": "pyrit._code_execution.docker_client",
    "DockerExecutionClient": "pyrit._code_execution.docker_client",
}

# TODO(PyRIT 1.5): Remove these names, renamed in 1.3.
_RENAMED_EXPORTS: dict[str, str] = {
    "SandboxClient": "ExecutionClient",
    "SandboxExecutionError": "ExecutionInfrastructureError",
    "DockerSandboxClient": "DockerExecutionClient",
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str) -> object:
    if name in _RENAMED_EXPORTS:
        from pyrit.common import print_deprecation_message

        new_name = _RENAMED_EXPORTS[name]
        print_deprecation_message(
            old_item=f"{__name__}.{name}",
            new_item=f"{__name__}.{new_name}",
            removed_in="1.5.0",
        )
        return __getattr__(new_name)
    return resolve_lazy_export(
        name=name,
        module_name=__name__,
        module_globals=globals(),
        exports=_LAZY_EXPORTS,
    )


def __dir__() -> list[str]:
    return get_lazy_dir(module_globals=globals(), exports=_LAZY_EXPORTS)
