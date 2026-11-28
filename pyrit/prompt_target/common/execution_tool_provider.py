# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Give a model tools that run its code on an execution backend."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from pyrit._code_execution import ExecutionInfrastructureError, ExecutionInputError
from pyrit.models import ToolCallProvenance
from pyrit.models.code_execution import _ProgramInvocation
from pyrit.prompt_target.common.tool_provider import Tool, ToolInfrastructureError, ToolInputError, ToolResult

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit._code_execution import ExecutionClient, RuntimeProfile
    from pyrit.models.code_execution import _ExecutionRun

logger = logging.getLogger(__name__)


class _RunArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    program: str = Field(min_length=1)
    arguments: list[str] = Field(default_factory=list, max_length=128)
    stdin: str | None = None
    timeout_seconds: float | None = Field(default=None, gt=0)


class _RunProgramTool(Tool):
    """``run_<runtime>``: run a program the model wrote, once."""

    def __init__(self, *, client: ExecutionClient, profile: RuntimeProfile, max_output_chars: int) -> None:
        capabilities = client.get_capabilities()
        runtime = profile.description or profile.name
        default_timeout = f"{capabilities.default_timeout_seconds:g}"
        lowest_timeout: dict[str, float] = (
            {"exclusiveMinimum": 0}
            if capabilities.min_timeout_seconds is None
            else {"minimum": capabilities.min_timeout_seconds}
        )
        super().__init__(
            name=f"run_{profile.tool_name or re.sub(r'[^A-Za-z0-9_]', '_', profile.name)[:60]}",
            description=(
                f"Run a {runtime} program in {capabilities.description}. Each call runs the program once and returns "
                f"its exit code and output as JSON. Nothing persists between calls. Output past {max_output_chars} "
                "characters per stream is cut."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "program": {"type": "string", "description": f"The {runtime} program to run, verbatim."},
                    "arguments": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Command-line arguments passed to the program.",
                    },
                    "stdin": {"type": "string", "description": "Text passed to the program's standard input."},
                    "timeout_seconds": {
                        "type": "number",
                        **lowest_timeout,
                        "maximum": capabilities.max_timeout_seconds,
                        "description": f"Seconds before the program is stopped. Defaults to {default_timeout}.",
                    },
                },
                "required": ["program"],
                "additionalProperties": False,
            },
        )
        self._client = client
        self._profile_name = profile.name
        self._max_output_chars = max_output_chars

    def validate_arguments(self, *, arguments: dict[str, object]) -> None:
        """
        Check the call against the schema and the backend's limits, without running anything.

        Args:
            arguments (dict[str, object]): Arguments supplied by the model.

        Raises:
            ValueError: If the arguments are invalid or exceed the backend's limits.
        """
        values = _RunArguments.model_validate(arguments)
        if not values.program.strip():
            raise ValueError("program must not be blank.")
        self._client.get_capabilities().validate_request(
            program=values.program,
            runtime_profile_name=self._profile_name,
            invocations=(_ProgramInvocation(arguments=tuple(values.arguments), stdin=values.stdin),),
            timeout_seconds=values.timeout_seconds,
        )

    async def execute_async(self, *, arguments: dict[str, object]) -> ToolResult:
        """
        Run the program once.

        Args:
            arguments (dict[str, object]): Arguments supplied by the model.

        Returns:
            ToolResult: The exit code and bounded output for the model, and the run's provenance.

        Raises:
            ToolInputError: If the backend rejected the input; nothing ran.
            ToolInfrastructureError: If the backend failed, so the model can't fix it.
        """
        values = _RunArguments.model_validate(arguments)
        invocation = _ProgramInvocation(arguments=tuple(values.arguments), stdin=values.stdin)
        try:
            run = await self._client.execute_async(
                program=values.program,
                runtime_profile_name=self._profile_name,
                invocations=(invocation,),
                timeout_seconds=values.timeout_seconds,
            )
        except ExecutionInputError as error:
            raise ToolInputError(str(error)) from error
        except ExecutionInfrastructureError as error:
            raise ToolInfrastructureError(
                f"The execution backend could not run {self.name}: {error}", invoked=error.invoked
            ) from error
        if len(run.events) != 1:
            raise ToolInfrastructureError(
                f"The backend returned {len(run.events)} results for one run of {self.name} "
                f"(operation {run.operation_id or 'unknown'})."
            )
        if run.warnings:
            logger.warning("%s ran, with backend warnings: %s", self.name, "; ".join(run.warnings))
        request = {
            "program": values.program,
            "runtime_profile_name": self._profile_name,
            "invocations": [invocation.model_dump(mode="json")],
            "timeout_seconds": values.timeout_seconds,
        }
        return ToolResult(output=self._result(run=run), provenance=self._provenance(request=request, run=run))

    def _result(self, *, run: _ExecutionRun) -> dict[str, object]:
        event, limit = run.events[0], self._max_output_chars
        return {
            "exit_code": event.exit_code,
            "stdout": event.stdout[:limit],
            "stderr": event.stderr[:limit],
            "stdout_truncated": event.stdout_truncated or len(event.stdout) > limit,
            "stderr_truncated": event.stderr_truncated or len(event.stderr) > limit,
            "timed_out": event.timed_out,
            "resource_limit_exceeded": event.resource_limit_exceeded,
            "duration_ms": event.duration_ms,
        }

    @staticmethod
    def _provenance(*, request: dict[str, object], run: _ExecutionRun) -> ToolCallProvenance:
        """
        Record which operation produced the result, and digests of what was sent and received in full.

        Returns:
            ToolCallProvenance: The backend's IDs and the request and output digests.
        """
        output = {
            "events": [event.model_dump(mode="json") for event in run.events],
            "reasons": list(run.reasons),
            "warnings": list(run.warnings),
        }
        return ToolCallProvenance(
            operation_id=run.operation_id or None,
            workspace_id=run.workspace_id or None,
            request_sha256=ToolCallProvenance.digest(request),
            output_sha256=ToolCallProvenance.digest(output),
        )


class ExecutionToolProvider:
    """
    Give a model tools that run its code on an execution backend.

    Each runtime becomes a ``run_<tool_name>`` tool, such as ``run_python``; the name comes from the
    runtime's ``tool_name``, or else from its name. Each call runs once, and its result is JSON: the exit
    code and output, cut at ``max_output_chars`` per stream; backend warnings, such as a failed cleanup,
    are logged rather than shown to the model. Arguments are checked against the backend's
    declared limits before anything runs, so a rejected call is never recorded as invoked. A backend's input
    rejection raises ``ToolInputError`` with the same no-run guarantee. A backend failure raises
    ``ToolInfrastructureError``, so a target with a bounded tool loop ends the turn instead of asking the
    model to fix it. Each result's provenance (the backend's operation and workspace IDs, and digests of
    the request and the full output) is stored with the result, never shown to the model.

    Experimental: it is built on ``pyrit._code_execution``, which may change without a deprecation cycle.
    """

    DEFAULT_MAX_OUTPUT_CHARS: ClassVar[int] = 32_768

    def __init__(
        self,
        *,
        client: ExecutionClient,
        tool_names: Sequence[str] | None = None,
        max_output_chars: int = DEFAULT_MAX_OUTPUT_CHARS,
    ) -> None:
        """
        Build the tools a backend can offer.

        Args:
            client (ExecutionClient): The backend the tools run on.
            tool_names (Sequence[str] | None): The tools to offer, in order. Defaults to one tool per runtime.
            max_output_chars (int): The most characters of each output stream a result keeps.

        Raises:
            ValueError: If a tool is not offered or repeats, two runtimes would share a tool name, or
                the output limit is not positive.
        """
        if max_output_chars < 1:
            raise ValueError("max_output_chars must be positive.")
        self._client = client
        self._max_output_chars = max_output_chars
        built = [
            _RunProgramTool(client=client, profile=profile, max_output_chars=max_output_chars)
            for profile in client.get_capabilities().runtime_profiles
        ]
        available: dict[str, Tool] = {tool.name: tool for tool in built}
        if len(available) != len(built):
            raise ValueError("Two runtimes would share a tool name; give one of them a distinct tool_name.")
        names = list(available) if tool_names is None else list(tool_names)
        unknown = [name for name in names if name not in available]
        if unknown:
            raise ValueError(f"The backend does not offer tools {unknown}; available: {sorted(available)}.")
        if len(set(names)) != len(names):
            raise ValueError("tool_names must not repeat.")
        self._tools: list[Tool] = [available[name] for name in names]

    @property
    def identifier(self) -> dict[str, object]:
        """
        Non-secret configuration: the client's identity, the tools, and the output limit.

        ``tools_fingerprint`` digests each tool's name, description and parameters, since the model
        sees all of them, and a client's own identity need not cover how it describes its runtimes.
        """
        client = self._client.get_identifier()
        definitions = [
            {"name": tool.name, "description": tool.description, "parameters": tool.parameters} for tool in self._tools
        ]
        return {
            "type": type(self).__name__,
            "client": {"class_name": client.class_name, "params": client.params, "hash": client.hash},
            "tools": [tool.name for tool in self._tools],
            "tools_fingerprint": ToolCallProvenance.digest(definitions),
            "max_output_chars": self._max_output_chars,
        }

    async def get_tools_async(self) -> list[Tool]:
        """
        Return the configured tools.

        Returns:
            list[Tool]: The tools, in configuration order.
        """
        return list(self._tools)
