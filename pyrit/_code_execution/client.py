# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The experimental contract for connecting to a code-execution backend."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

if TYPE_CHECKING:
    from pyrit._code_execution.capabilities import ExecutionCapabilities
    from pyrit.models import ComponentIdentifier
    from pyrit.models.code_execution import _ExecutionRun, _ProgramInvocation, _RuntimeProfileName


class ExecutionInfrastructureError(Exception):
    """
    The execution backend could not run the program.

    This is an infrastructure failure, such as an unreachable service, a failed
    authentication, or an environment that could not be provisioned. It is never raised for a
    program that fails, times out, or exceeds a limit: those are observed behavior. ``invoked`` is
    False when the backend knows the program never started, so callers don't count it as run.
    """

    def __init__(self, message: str, *, invoked: bool = True) -> None:
        """
        Initialize the error.

        Args:
            message (str): What failed.
            invoked (bool): Whether the program may have started. Defaults to True, since the
                outcome is unknown unless the backend knows otherwise.
        """
        super().__init__(message)
        self.invoked = invoked


class ExecutionInputError(ValueError):
    """The request does not fit the backend, so nothing ran. The caller, or a model, can correct it."""


@runtime_checkable
class ExecutionClient(Protocol):
    """
    Connect to a caller-configured backend that runs code.

    When its profile declares ``fresh_per_invocation``, each invocation runs in a fresh
    environment. The client requests execution and cleanup, and waits for cleanup before a
    cancelled call returns. It does not set up the backend service or build images. It declares
    its runtimes, limits and freshness in ``get_capabilities``, and checks every request against
    them before anything runs.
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

    def get_capabilities(self) -> ExecutionCapabilities:
        """
        Return the backend's profile: its runtimes, its freshness, and the limits each invocation must fit.

        The profile is fixed for the client's lifetime, and this call does no I/O, because callers
        such as code-execution tools read it on every call. A client for a remote service loads
        its profile when it is created.

        Returns:
            ExecutionCapabilities: The backend's fixed profile.
        """
        ...

    async def execute_async(
        self,
        *,
        program: str,
        runtime_profile_name: _RuntimeProfileName,
        invocations: tuple[_ProgramInvocation, ...],
        timeout_seconds: float | None = None,
    ) -> _ExecutionRun:
        """
        Run each invocation of the program once, in order.

        Each runs in a fresh environment when the profile declares ``fresh_per_invocation``.

        Args:
            program (str): The code to run, without extracting it from surrounding prose.
            runtime_profile_name (_RuntimeProfileName): One of the names returned by
                ``get_runtime_profile_names``. The client owns the configuration selected by this name.
            invocations (tuple[_ProgramInvocation, ...]): A nonempty sequence of arguments and input.
            timeout_seconds (float | None): The time limit of each invocation: more than 0, at least
                the declared ``min_timeout_seconds`` when set, and at most ``max_timeout_seconds``.
                Defaults to the declared ``default_timeout_seconds``.

        Returns:
            _ExecutionRun: The invocation results and any execution gaps or cleanup warnings.

        Raises:
            ExecutionInputError: If the request does not fit the declared capabilities; nothing ran.
            ExecutionInfrastructureError: If the backend could not run the program at all.
        """
        ...
