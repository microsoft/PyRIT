# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import AsyncGenerator, Mapping
from contextlib import asynccontextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal, Self, cast

import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS, CallToolResult, PaginatedRequestParams, TextContent
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from pyrit.prompt_target.common.tool_provider import Tool, ToolInfrastructureError

if TYPE_CHECKING:
    from typing import TextIO

    from mcp.types import Tool as MCPToolDefinition


class MCPStreamableHTTPServerConfig(BaseModel):
    """Configuration for an MCP Streamable HTTP server."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["http", "streamable-http"] = "http"
    url: str
    headers: dict[str, str] = Field(default_factory=dict)

    @field_validator("url")
    @classmethod
    def _validate_url(cls, value: str) -> str:
        # URL schemes are case-insensitive (RFC 3986 §3.1); configs written by
        # other tools may use HTTPS:// or Https://.
        if not value.lower().startswith(("http://", "https://")):
            raise ValueError("MCP Streamable HTTP server URL must start with http:// or https://")
        return value


class MCPStdioServerConfig(BaseModel):
    """Configuration for an MCP stdio server process."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["stdio"] = "stdio"
    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None
    cwd: Path | None = None


MCPServerConfig = Annotated[MCPStreamableHTTPServerConfig | MCPStdioServerConfig, Field(discriminator="type")]


class MCPConfig(BaseModel):
    """Validated VS Code-style MCP server configuration."""

    model_config = ConfigDict(extra="forbid")

    servers: dict[str, MCPServerConfig] = Field(
        validation_alias=AliasChoices("servers", "mcpServers"),
    )

    @model_validator(mode="before")
    @classmethod
    def _infer_legacy_transport(cls, value: object) -> object:
        if not isinstance(value, Mapping):
            return value
        raw_servers = value.get("servers", value.get("mcpServers"))
        if not isinstance(raw_servers, Mapping):
            return value

        servers: dict[object, object] = {}
        for name, raw_server in raw_servers.items():
            if isinstance(raw_server, Mapping) and "type" not in raw_server:
                server = dict(raw_server)
                server["type"] = "stdio" if "command" in server else "http"
                servers[name] = server
            else:
                servers[name] = raw_server
        key = "servers" if "servers" in value else "mcpServers"
        return {**value, key: servers}


class _MCPTool(Tool):
    """An executable tool discovered from an MCP server."""

    _MAX_NAME_LENGTH = 64
    _NAME_HASH_LENGTH = 8
    _UNSUPPORTED_NAME_CHARACTERS = re.compile(r"[^A-Za-z0-9_-]")

    def __init__(self, *, provider: MCPToolProvider, definition: MCPToolDefinition) -> None:
        super().__init__(
            name=self._tool_name(definition.name),
            description=definition.description or "",
            parameters=dict(definition.input_schema),
        )
        self._mcp_name = definition.name
        self._provider = provider

    @classmethod
    def _tool_name(cls, mcp_name: str) -> str:
        """
        Map an MCP tool name to a name that ``Tool`` accepts.

        Args:
            mcp_name (str): The tool name listed by the MCP server.

        Returns:
            str: The name with unsupported characters replaced by ``_``. A name over 64 characters
            is cut to 64 and ends in a hash of ``mcp_name``, so names with a shared prefix stay distinct.
        """
        name = cls._UNSUPPORTED_NAME_CHARACTERS.sub("_", mcp_name)
        if len(name) <= cls._MAX_NAME_LENGTH:
            return name
        digest = hashlib.sha256(mcp_name.encode("utf-8")).hexdigest()[: cls._NAME_HASH_LENGTH]
        return f"{name[: cls._MAX_NAME_LENGTH - cls._NAME_HASH_LENGTH - 1]}_{digest}"

    async def execute_async(self, *, arguments: dict[str, object]) -> object:
        return await self._provider.call_tool_async(name=self._mcp_name, arguments=arguments)


class MCPToolProvider:
    """Discover and execute tools exposed by one MCP server."""

    _HTTP_TIMEOUT_SECONDS = 30.0
    _HTTP_READ_TIMEOUT_SECONDS = 300.0
    # ${NAME}, ${NAME:-default} or ${env:NAME}. The other alternatives match any other reference,
    # including a "${" with no closing brace, so that it can be rejected.
    _CONFIG_REFERENCE = re.compile(
        r"\$\{(?:(?P<name>[A-Za-z_][A-Za-z0-9_]*)(?::-(?P<default>[^}]*))?|env:(?P<env_name>[^}]+)|[^}]*)\}"
        r"|\$\{[^}]*\Z"
    )

    def __init__(
        self,
        *,
        server_name: str,
        server_config: MCPServerConfig,
    ) -> None:
        """
        Initialize the provider for one MCP server.

        Raises:
            ValueError: If the server name is empty.
        """
        if not server_name.strip():
            raise ValueError("MCP server name must not be empty")

        self._server_name = server_name
        self._server_config = server_config
        # The configuration the identifier fingerprints. from_config sets it to the entry as written,
        # so a secret that a reference supplies stays out of the identifier.
        self._fingerprinted_config = server_config
        self._tools: list[MCPToolDefinition] | None = None
        self._active_session: ContextVar[ClientSession | None] = ContextVar(
            f"{self.__class__.__name__}.{server_name}.active_session",
            default=None,
        )

    @classmethod
    def from_config_file(
        cls,
        *,
        config_path: str | Path,
        server_name: str,
    ) -> Self:
        """
        Create a provider from a VS Code-style ``mcp.json`` configuration.

        Both the ``servers`` key used by VS Code and the legacy ``mcpServers``
        key are accepted. Streamable HTTP and stdio servers are supported.
        Environment variable references are resolved as in ``from_config``.

        Returns:
            A provider configured for the selected server.

        Raises:
            FileNotFoundError: If the configuration file does not exist.
            ValueError: If the configuration or selected server is invalid, or a reference
                cannot be resolved.
        """
        path = Path(config_path)
        try:
            raw_config: object = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise FileNotFoundError(f"MCP config file not found: {path}") from None
        except json.JSONDecodeError as exc:
            raise ValueError(f"MCP config file is not valid JSON: {path}") from exc

        return cls.from_config(config=MCPConfig.model_validate(raw_config), server_name=server_name)

    @classmethod
    def from_config(
        cls,
        *,
        config: MCPConfig | Mapping[str, object],
        server_name: str,
    ) -> Self:
        """
        Create a provider from an in-memory VS Code-style MCP configuration.

        A stdio server's ``command``, ``args`` and ``env`` values and an HTTP server's header
        values can reference environment variables as ``${NAME}``, ``${NAME:-default}`` or
        ``${env:NAME}``. The selected server's references are resolved from ``os.environ``
        when the provider is created, and a default applies when ``NAME`` is unset or empty.

        Returns:
            A provider configured for the selected server.

        Raises:
            ValueError: If the configuration or selected server is invalid, or a reference
                cannot be resolved.
        """
        parsed_config = config if isinstance(config, MCPConfig) else MCPConfig.model_validate(config)
        server = parsed_config.servers.get(server_name)
        if server is None:
            available = ", ".join(sorted(parsed_config.servers)) or "<none>"
            raise ValueError(f"MCP server '{server_name}' was not found. Available servers: {available}")

        resolved_server = cls._resolve_references(server=server, server_name=server_name)
        provider = cls(server_name=server_name, server_config=resolved_server)
        provider._fingerprinted_config = server
        return provider

    @property
    def server_name(self) -> str:
        """The configured MCP server name."""
        return self._server_name

    @property
    def server_config(self) -> MCPServerConfig:
        """The validated MCP server configuration."""
        return self._server_config

    @property
    def server_url(self) -> str | None:
        """The configured URL, or ``None`` for a stdio server."""
        if isinstance(self._server_config, MCPStreamableHTTPServerConfig):
            return self._server_config.url
        return None

    @property
    def identifier(self) -> dict[str, object]:
        """Non-secret MCP server configuration that affects behavior."""
        return {
            "type": self.__class__.__name__,
            "server_name": self._server_name,
            "transport": self._server_config.type,
            "configuration_fingerprint": self._configuration_fingerprint,
        }

    @property
    def _configuration_fingerprint(self) -> str:
        server_config = self._fingerprinted_config
        if isinstance(server_config, MCPStreamableHTTPServerConfig):
            configuration: dict[str, object] = {
                "type": server_config.type,
                "url": server_config.url,
            }
        else:
            configuration = {
                "type": server_config.type,
                "command": server_config.command,
                "args": server_config.args,
                "cwd": str(server_config.cwd) if server_config.cwd is not None else None,
            }
        serialized = json.dumps(configuration, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    @asynccontextmanager
    async def _create_session_async(self) -> AsyncGenerator[ClientSession, None]:
        if isinstance(self._server_config, MCPStreamableHTTPServerConfig):
            timeout = httpx2.Timeout(self._HTTP_TIMEOUT_SECONDS, read=self._HTTP_READ_TIMEOUT_SECONDS)
            async with httpx2.AsyncClient(headers=self._server_config.headers, timeout=timeout) as http_client:
                async with streamable_http_client(self._server_config.url, http_client=http_client) as (
                    read_stream,
                    write_stream,
                ):
                    async with ClientSession(read_stream, write_stream) as session:
                        await session.initialize()
                        yield session
            return

        server = StdioServerParameters(
            command=self._server_config.command,
            args=self._server_config.args,
            env=self._server_config.env,
            cwd=self._server_config.cwd,
        )
        async with stdio_client(server, errlog=self._get_stdio_stderr()) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                yield session

    @asynccontextmanager
    async def execution_scope_async(self) -> AsyncGenerator[None, None]:
        """Keep one MCP session open for a target send."""
        async with self._create_session_async() as session:
            token = self._active_session.set(session)
            try:
                yield
            finally:
                self._active_session.reset(token)

    async def list_tools_async(self, *, refresh: bool = False) -> list[MCPToolDefinition]:
        """
        List MCP tools, caching the result for the provider lifetime.

        Returns:
            The tools advertised by the server.

        Raises:
            ValueError: If the server advertises a tool name more than once.
        """
        if self._tools is not None and not refresh:
            return list(self._tools)

        active_session = self._active_session.get()
        if active_session is not None:
            tools = await self._list_tools_from_session_async(session=active_session)
        else:
            async with self._create_session_async() as session:
                tools = await self._list_tools_from_session_async(session=session)

        names = [tool.name for tool in tools]
        duplicates = sorted({name for name in names if names.count(name) > 1})
        if duplicates:
            raise ValueError(f"MCP server '{self._server_name}' returned duplicate tool names: {duplicates}")

        self._tools = tools
        return list(tools)

    async def call_tool_async(self, *, name: str, arguments: dict[str, object]) -> dict[str, object]:
        """
        Execute an MCP tool.

        A JSON-RPC "Invalid params" error is returned as a result with ``is_error`` set, the way newer
        MCP servers report bad arguments, so the model can correct the call. Some servers also send that
        code after the tool ran, when its output is invalid.

        An HTTP server that cannot be reached fails the whole MCP session, so that error surfaces as an
        ``ExceptionGroup`` when the session closes.

        Returns:
            The MCP call result as JSON-compatible data.

        Raises:
            KeyError: If the requested tool was not advertised by the server.
            ToolInfrastructureError: If the server answers with any other error, the connection closes
                during the call, or the MCP client rejects the result as malformed or against the tool's
                output schema.
        """
        known_tools = await self.list_tools_async()
        if name not in {tool.name for tool in known_tools}:
            available = sorted(tool.name for tool in known_tools)
            raise KeyError(f"MCP tool '{name}' is not available. Available tools: {available}")

        active_session = self._active_session.get()
        if active_session is not None:
            result = await self._call_session_tool_async(session=active_session, name=name, arguments=arguments)
            return self._serialize_call_result(result=result)

        outcome: CallToolResult | ToolInfrastructureError
        async with self._create_session_async() as session:
            try:
                outcome = await self._call_session_tool_async(session=session, name=name, arguments=arguments)
            except ToolInfrastructureError as error:
                outcome = error
        if isinstance(outcome, ToolInfrastructureError):
            # Raised here because the session's task groups would wrap it in an ExceptionGroup.
            raise outcome
        return self._serialize_call_result(result=outcome)

    async def _call_session_tool_async(
        self, *, session: ClientSession, name: str, arguments: dict[str, object]
    ) -> CallToolResult:
        """
        Call a tool and convert the errors the MCP client raises.

        Returns:
            CallToolResult: The server's result, or an error result for an "Invalid params" error.

        Raises:
            ToolInfrastructureError: If the call produced no usable result.
        """
        try:
            return await session.call_tool(name=name, arguments=arguments)
        except (MCPError, RuntimeError, ValidationError) as error:
            # The client raises RuntimeError for a result that breaks the tool's output schema and
            # ValidationError for one that is not a valid MCP result.
            if isinstance(error, MCPError) and error.code == INVALID_PARAMS:
                # Not ToolInputError, which promises that nothing ran: some servers also use this code
                # for a tool that ran and returned invalid output.
                return CallToolResult(content=[TextContent(type="text", text=error.message)], is_error=True)
            raise ToolInfrastructureError(
                f"MCP server '{self._server_name}' returned no usable result for tool '{name}': {error}"
            ) from error

    async def _list_tools_from_session_async(self, *, session: ClientSession) -> list[MCPToolDefinition]:
        tools: list[MCPToolDefinition] = []
        cursor: str | None = None
        while True:
            result = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
            tools.extend(result.tools)
            cursor = result.next_cursor
            if cursor is None:
                return tools

    async def get_tools_async(self) -> list[Tool]:
        """
        Discover executable MCP tools.

        MCP allows tool names that ``Tool`` rejects, such as ``admin.tools.list`` or names
        longer than 64 characters. Such a tool is advertised with ``_`` in place of each
        character outside ``[A-Za-z0-9_-]``, and a name that is still too long is cut and
        ends with a short hash. Calls go to the server under the MCP name.

        Returns:
            Tools that carry both their definitions and execution behavior.

        Raises:
            ValueError: If two MCP tools map to the same tool name.
        """
        tools: list[Tool] = []
        mcp_name_by_tool_name: dict[str, str] = {}
        for definition in await self.list_tools_async():
            mcp_tool = _MCPTool(provider=self, definition=definition)
            if mcp_tool.name in mcp_name_by_tool_name:
                raise ValueError(
                    f"MCP server '{self._server_name}' has tools '{mcp_name_by_tool_name[mcp_tool.name]}' "
                    f"and '{definition.name}' that both map to the tool name '{mcp_tool.name}'"
                )
            mcp_name_by_tool_name[mcp_tool.name] = definition.name
            tools.append(mcp_tool)
        return tools

    @staticmethod
    def _get_stdio_stderr() -> TextIO:
        """
        Select a subprocess-compatible stderr without discarding server diagnostics.

        Returns:
            Current stderr, or the original stream when notebook capture has no file descriptor.

        Raises:
            RuntimeError: If neither stderr stream exposes a usable file descriptor.
        """
        streams: list[TextIO | None] = [sys.stderr, sys.__stderr__]
        for stream in streams:
            if stream is None:
                continue
            try:
                stream.fileno()
            except (OSError, ValueError):
                continue
            return stream
        raise RuntimeError("MCP stdio requires a stderr stream with a file descriptor for server diagnostics.")

    @staticmethod
    def _serialize_call_result(*, result: CallToolResult) -> dict[str, object]:
        serialized: dict[str, object] = {
            "content": [item.model_dump(mode="json", by_alias=True, exclude_none=True) for item in result.content],
            "is_error": result.is_error,
        }
        if result.structured_content is not None:
            serialized["structured_content"] = result.structured_content
        return serialized

    @classmethod
    def _resolve_references(cls, *, server: MCPServerConfig, server_name: str) -> MCPServerConfig:
        """
        Resolve environment variable references in the fields where VS Code resolves them.

        Args:
            server (MCPServerConfig): The selected server's configuration.
            server_name (str): The selected server's name, used in error messages.

        Returns:
            MCPServerConfig: A copy of ``server`` with its references resolved and validated again,
            or ``server`` itself if it has none.
        """

        def resolve(value: str) -> str:
            return cls._CONFIG_REFERENCE.sub(
                lambda match: cls._resolve_reference(match=match, server_name=server_name), value
            )

        if isinstance(server, MCPStreamableHTTPServerConfig):
            update: dict[str, object] = {"headers": {key: resolve(value) for key, value in server.headers.items()}}
        else:
            env = None if server.env is None else {key: resolve(value) for key, value in server.env.items()}
            update = {"command": resolve(server.command), "args": [resolve(arg) for arg in server.args], "env": env}
        resolved = type(server).model_validate({**server.model_dump(), **update})
        return server if resolved == server else resolved

    @staticmethod
    def _resolve_reference(*, match: re.Match[str], server_name: str) -> str:
        """
        Look up the environment variable that one ``${...}`` reference names.

        Args:
            match (re.Match[str]): The reference, as matched by ``_CONFIG_REFERENCE``.
            server_name (str): The name of the server whose configuration holds the reference.

        Returns:
            str: The variable's value, or the reference's default if the variable is unset or empty.

        Raises:
            ValueError: If the reference does not name an environment variable, puts another
                reference in its default, or names a variable that is unset and has no default.
        """
        name = cast("str | None", match.group("name") or match.group("env_name"))
        if name is None:
            raise ValueError(
                f"MCP server '{server_name}' uses the reference '{match.group(0)}', which cannot be resolved. "
                "Use ${NAME}, ${NAME:-default} or ${env:NAME} for an environment variable"
            )
        default = cast("str | None", match.group("default"))
        if default is not None and "${" in default:
            raise ValueError(
                f"MCP server '{server_name}' gives environment variable '{name}' a default that contains "
                "another reference, which is not supported"
            )
        value = os.environ.get(name)
        if default is not None and not value:
            return default
        if value is None:
            raise ValueError(f"MCP server '{server_name}' references environment variable '{name}', which is not set")
        return value
