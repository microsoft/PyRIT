# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The experimental contract for connecting to a code-execution backend."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pyrit.models import ComponentIdentifier
    from pyrit.models.code_execution import _ExecutionRun, _ProgramInvocation, _RuntimeProfileName


class ExecutionInfrastructureError(Exception):
    """
    The execution backend could not run the program.

    This is an infrastructure failure, such as an unreachable service, a failed
    authentication, or an environment that could not be provisioned. It is never raised for a
    program that fails, times out, or exceeds a limit: those are observed behavior.
    """


@runtime_checkable
class ExecutionClient(Protocol):
    """
    Connect to a caller-configured backend that runs code.

    Each invocation runs in a fresh environment. The client requests execution and cleanup,
    and waits for cleanup before a cancelled call returns. It does not set up the backend
    service, build images, or retain environments between calls.
    Isolation is a property of the backend's environment, such as a container, a VM or a hosted
    sandbox; the client cannot guarantee it, so the caller chooses a backend that provides it.
    A runtime profile is a trusted name the client maps to its own configuration; the program
    cannot choose an image or a command. The caller supplies the running backend and trusted
    runtimes, and decides how to use the returned results.
    """

    def get_identifier(self) -> ComponentIdentifier:
        """Return the nonsecret client configuration."""
        ...

    def get_runtime_profile_names(self) -> frozenset[_RuntimeProfileName]:
        """Return the names that select this client's configured runtimes."""
        ...

    async def execute_async(
        self, *, program: str, runtime_profile_name: _RuntimeProfileName, invocations: tuple[_ProgramInvocation, ...]
    ) -> _ExecutionRun:
        """
        Run each invocation of the program once, in order, in a fresh environment.

        Args:
            program (str): The code to run, without extracting it from surrounding prose.
            runtime_profile_name (_RuntimeProfileName): One of the names returned by
                ``get_runtime_profile_names``. The client owns the configuration selected by this name.
            invocations (tuple[_ProgramInvocation, ...]): A nonempty sequence of arguments and input.

        Returns:
            _ExecutionRun: The invocation results and any execution gaps or cleanup warnings.

        Raises:
            ValueError: If the runtime profile is unsupported or there are no invocations.
            ExecutionInfrastructureError: If the backend could not run the program at all.
        """
        ...
