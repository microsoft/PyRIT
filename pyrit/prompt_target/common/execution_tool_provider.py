# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Give a model tools that run its code on an execution backend."""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

from pyrit._code_execution import ExecutionInfrastructureError, ExecutionInputError
from pyrit.models import ToolCallProvenance, config_hash
from pyrit.models.code_execution import _ProgramInvocation
from pyrit.prompt_target.common.tool_provider import Tool, ToolInfrastructureError, ToolInputError, ToolResult

if TYPE_CHECKING:
    from pyrit._code_execution import ExecutionClient, RuntimeProfile
    from pyrit.models.code_execution import _ExecutionRun

logger = logging.getLogger(__name__)


class _RunArguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    program: str = Field(min_length=1)
    arguments: list[str] = Field(default_factory=list)
    stdin: str | None = None
    timeout_seconds: float | None = Field(default=None, gt=0)


class _RunProgramTool(Tool):
    """``run_<runtime>``: run a program the model wrote, once."""

    def __init__(self, *, client: ExecutionClient, profile: RuntimeProfile) -> None:
        capabilities = client.get_capabilities()
        runtime = profile.description or profile.name
        default_timeout = f"{capabilities.default_timeout_seconds:g}"
        properties: dict[str, object] = {
            "program": {"type": "string", "description": f"The {runtime} program to run, verbatim."},
            "arguments": {
                "type": "array",
                "items": {"type": "string"},
                **({} if capabilities.max_arguments is None else {"maxItems": capabilities.max_arguments}),
                "description": "Command-line arguments passed to the program.",
            },
            "stdin": {"type": "string", "description": "Text passed to the program's standard input."},
        }
        if capabilities.fresh_per_invocation:
            persistence_text = "Nothing persists between calls."
        else:
            persistence_text = "Changes from earlier calls, such as files, may remain."
        if capabilities.min_timeout_seconds == capabilities.max_timeout_seconds:
            # The backend accepts one timeout, so the model is told it rather than offered a choice.
            timeout_text = f" Each run stops after {default_timeout} seconds."
        else:
            timeout_text = ""
            properties["timeout_seconds"] = {
                "type": "number",
                **(
                    {"exclusiveMinimum": 0}
                    if capabilities.min_timeout_seconds is None
                    else {"minimum": capabilities.min_timeout_seconds}
                ),
                "maximum": capabilities.max_timeout_seconds,
                "description": f"Seconds before the program is stopped. Defaults to {default_timeout}.",
            }
        super().__init__(
            name=f"run_{profile.tool_name or re.sub(r'[^A-Za-z0-9_]', '_', profile.name)[:60]}",
            description=(
                f"Run a {runtime} program in {capabilities.description}. Each call runs the program once and returns "
                f"its exit code and output as JSON. {persistence_text}{timeout_text} Output the backend cuts is "
                "marked as truncated."
            ),
            parameters={
                "type": "object",
                "properties": properties,
                "required": ["program"],
                "additionalProperties": False,
            },
        )
        self._client = client
        self._profile_name = profile.name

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
            ToolResult: The exit code and output for the model, and the run's provenance.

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
        if run.warnings:
            logger.warning("%s: the backend reported warnings: %s", self.name, "; ".join(run.warnings))
        if len(run.events) != 1:
            reasons = f": {'; '.join(run.reasons)}" if run.reasons else ""
            raise ToolInfrastructureError(
                f"The backend returned {len(run.events)} results for one run of {self.name} "
                f"(code execution {run.code_execution_id or 'unknown'}){reasons}."
            )
        request = {
            "program": values.program,
            "runtime_profile_name": self._profile_name,
            "invocations": [invocation.model_dump(mode="json")],
            "timeout_seconds": values.timeout_seconds,
        }
        return ToolResult(output=self._result(run=run), provenance=self._provenance(request=request, run=run))

    @staticmethod
    def _result(*, run: _ExecutionRun) -> dict[str, object]:
        """
        Return the run's result as the backend returned it: the backend bounds and marks its output.

        Returns:
            dict[str, object]: The exit code, output and flags of the run's one event.
        """
        event = run.events[0]
        return {
            "exit_code": event.exit_code,
            "stdout": event.stdout,
            "stderr": event.stderr,
            "stdout_truncated": event.stdout_truncated,
            "stderr_truncated": event.stderr_truncated,
            "timed_out": event.timed_out,
            "resource_limit_exceeded": event.resource_limit_exceeded,
            "duration_ms": event.duration_ms,
        }

    @staticmethod
    def _provenance(*, request: dict[str, object], run: _ExecutionRun) -> ToolCallProvenance:
        """
        Record which code execution produced the result, and digests of what was sent and received.

        Returns:
            ToolCallProvenance: The backend's IDs and the request and output digests.
        """
        output = {
            "events": [event.model_dump(mode="json") for event in run.events],
            "reasons": list(run.reasons),
            "warnings": list(run.warnings),
        }
        return ToolCallProvenance(
            code_execution_id=run.code_execution_id or None,
            workspace_id=run.workspace_id or None,
            request_sha256=config_hash(request),
            output_sha256=config_hash(output),
        )


class ExecutionToolProvider:
    """
    Give a model tools that run its code on an execution backend.

    Each runtime becomes a ``run_<tool_name>`` tool, such as ``run_python``; the name comes from the
    runtime's ``tool_name``, or else from its name. Each call runs once, and its result is JSON: the exit
    code and output as the backend returned them, which bounds the output and marks what it cut; backend
    warnings, such as a failed cleanup, are logged rather than shown to the model. The tools tell the model
    that nothing persists between calls only when the backend declares ``fresh_per_invocation``, and
    otherwise that changes from earlier calls may remain, so a backend can keep one environment across a
    conversation's calls. Arguments are checked
    against the backend's declared limits before anything runs, so a rejected call is never recorded as
    invoked. A backend's input rejection raises ``ToolInputError`` with the same no-run guarantee. A
    backend failure raises ``ToolInfrastructureError``, so a target with a bounded tool loop ends the turn
    instead of asking the model to fix it. Each result's provenance (the backend's code-execution and
    workspace IDs, and digests of the request and the output) is stored with the result, never shown to
    the model.

    Experimental: it is built on ``pyrit._code_execution``, which may change without a deprecation cycle.
    """

    def __init__(self, *, client: ExecutionClient) -> None:
        """
        Build one tool for each runtime the backend declares.

        To offer fewer runtimes, configure the client with only those.

        Args:
            client (ExecutionClient): The backend the tools run on.

        Raises:
            ValueError: If two runtimes would share a tool name.
        """
        self._client = client
        self._tools: list[Tool] = [
            _RunProgramTool(client=client, profile=profile) for profile in client.get_capabilities().runtime_profiles
        ]
        if len({tool.name for tool in self._tools}) != len(self._tools):
            raise ValueError("Two runtimes would share a tool name; give one of them a distinct tool_name.")

    @property
    def identifier(self) -> dict[str, object]:
        """
        Non-secret configuration: the client's identity and the tools.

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
            "tools_fingerprint": config_hash({"tools": definitions}),
        }

    async def get_tools_async(self) -> list[Tool]:
        """
        Return one tool for each runtime, in the order the backend declares them.

        Returns:
            list[Tool]: The tools.
        """
        return list(self._tools)
