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
from typing import TYPE_CHECKING, Annotated, Literal

import httpx2
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import PaginatedRequestParams
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator, model_validator

from pyrit.prompt_target.common.tool_provider import Tool

if TYPE_CHECKING:
    from typing import TextIO

    from mcp.types import CallToolResult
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
        if not value.startswith(("http://", "https://")):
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
    _CONFIG_REFERENCE = re.compile(r"\$\{[^}]*(?:\}|$)")
    _ENVIRONMENT_VARIABLE_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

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
    ) -> MCPToolProvider:
        """
        Create a provider from a VS Code-style ``mcp.json`` configuration.

        Both the ``mcpServers`` and ``servers`` keys are accepted. Streamable HTTP and stdio
        servers are supported, with environment-variable references resolved as in ``from_config``.

        Returns:
            A provider configured for the selected server.

        Raises:
            FileNotFoundError: If the configuration file does not exist.
            ValueError: If the configuration or selected server is invalid.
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
    ) -> MCPToolProvider:
        """
        Create a provider from an in-memory VS Code-style MCP configuration.

        Resolve ``${NAME}``, ``${NAME:-default}``, and ``${env:NAME}`` in the selected
        server's stdio command, arguments, and environment values, or in its HTTP header values.
        A default applies when the variable is unset or empty.

        Returns:
            A provider configured for the selected server.

        Raises:
            ValueError: If the configuration or selected server is invalid, or a reference cannot be resolved.
        """
        parsed_config = config if isinstance(config, MCPConfig) else MCPConfig.model_validate(config)
        server = parsed_config.servers.get(server_name)
        if server is None:
            available = ", ".join(sorted(parsed_config.servers)) or "<none>"
            raise ValueError(f"MCP server '{server_name}' was not found. Available servers: {available}")

        return cls(server_name=server_name, server_config=cls._resolve_server_config(server))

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

    @classmethod
    def _resolve_server_config(cls, server: MCPServerConfig) -> MCPServerConfig:
        def resolve(value: str) -> str:
            return cls._CONFIG_REFERENCE.sub(cls._replace_config_reference, value)

        resolved_fields: dict[str, object]
        if isinstance(server, MCPStdioServerConfig):
            resolved_fields = {
                "command": resolve(server.command),
                "args": [resolve(arg) for arg in server.args],
                "env": {key: resolve(value) for key, value in server.env.items()} if server.env is not None else None,
            }
        else:
            resolved_fields = {"headers": {key: resolve(value) for key, value in server.headers.items()}}

        if all(getattr(server, field) == value for field, value in resolved_fields.items()):
            return server
        return type(server).model_validate({**server.model_dump(), **resolved_fields})

    @classmethod
    def _replace_config_reference(cls, reference: re.Match[str]) -> str:
        reference_text = reference.group()
        expression = reference_text.removeprefix("${").removesuffix("}")
        if expression.startswith("env:"):
            name = expression.removeprefix("env:")
            separator = default = ""
        else:
            name, separator, default = expression.partition(":-")

        if (
            not reference_text.endswith("}")
            or "${" in expression
            or expression == "workspaceFolder"
            or not cls._ENVIRONMENT_VARIABLE_NAME.fullmatch(name)
        ):
            raise ValueError(f"Unsupported MCP configuration reference {reference_text!r}")

        value = os.environ.get(name)
        if separator:
            return value or default
        if value is None:
            raise ValueError(f"MCP configuration environment variable '{name}' is not set")
        return value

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
        if isinstance(self._server_config, MCPStreamableHTTPServerConfig):
            configuration: dict[str, object] = {
                "type": self._server_config.type,
                "url": self._server_config.url,
            }
        else:
            configuration = {
                "type": self._server_config.type,
                "command": self._server_config.command,
                "args": self._server_config.args,
                "cwd": str(self._server_config.cwd) if self._server_config.cwd is not None else None,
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

        Returns:
            The MCP call result as JSON-compatible data.

        Raises:
            KeyError: If the requested tool was not advertised by the server.
        """
        known_tools = await self.list_tools_async()
        if name not in {tool.name for tool in known_tools}:
            available = sorted(tool.name for tool in known_tools)
            raise KeyError(f"MCP tool '{name}' is not available. Available tools: {available}")

        active_session = self._active_session.get()
        if active_session is not None:
            result = await active_session.call_tool(name=name, arguments=arguments)
        else:
            async with self._create_session_async() as session:
                result = await session.call_tool(name=name, arguments=arguments)

        return self._serialize_call_result(result=result)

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
