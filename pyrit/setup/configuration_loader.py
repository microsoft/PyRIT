# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Configuration loader for PyRIT initialization.

This module provides the ConfigurationLoader class that loads PyRIT configuration
from YAML files and initializes PyRIT accordingly.
"""

import asyncio
import copy
import logging
import math
import os
import pathlib
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, ClassVar

import yaml

from pyrit.common import YamlLoadable, print_deprecation_message, verify_and_resolve_path
from pyrit.common.path import DEFAULT_CONFIG_PATH
from pyrit.common.text_helper import is_non_empty_string
from pyrit.common.yaml_helper import safe_load_yaml
from pyrit.models import FindingFields, class_name_to_snake_case
from pyrit.models.catalog import ServerCredential
from pyrit.setup.environment_loading import (
    _default_pyrit_file_exists,
    _print_msg,
    validate_env_akv_strict,
    warn_about_unread_environment_files,
)
from pyrit.setup.initialization import AZURE_SQL, IN_MEMORY, SQLITE, _initialize_async, reinitialize_pyrit_async

if TYPE_CHECKING:
    from pyrit.registry import InitializerRegistry
    from pyrit.setup.pyrit_initializer import PyRITInitializer


# Type alias for YAML-serializable values that can be passed as initializer args
# This matches what YAML can represent: primitives, lists, and nested dicts
YamlPrimitive = str | int | float | bool | None
YamlValue = YamlPrimitive | list["YamlValue"] | dict[str, "YamlValue"]

logger = logging.getLogger(__name__)


@dataclass
class InitializerConfig:
    """
    Configuration for a single initializer.

    Attributes:
        name: The name of the initializer (must be registered in InitializerRegistry).
        args: Optional dictionary of YAML-serializable arguments to pass to the initializer constructor.
        background: Whether startup continues without waiting for the initializer. None keeps the initializer's
            own setting. Only an initializer that runs in the background by default can set it to True.
    """

    name: str
    args: dict[str, YamlValue] | None = None
    background: bool | None = None


@dataclass(frozen=True)
class PreparedReinitialization:
    """Validated replacement inputs that do not reference live setup registries."""

    environment_values: dict[str, str]
    initializer_registry: "InitializerRegistry"
    script_initializer_types: tuple[type["PyRITInitializer"], ...]


@dataclass
class ServerConfig:
    """
    Configuration for connecting to (or launching) a PyRIT backend server.

    Attributes:
        url: Base URL of the backend (e.g. ``http://localhost:8000``).
        startup_timeout: Seconds to wait for a locally launched backend to become healthy.
    """

    url: str = "http://localhost:8000"
    startup_timeout: float = 120.0


@dataclass(frozen=True)
class _ConfigurationLayer:
    """A parsed configuration value and the YAML key provenance needed for merging."""

    configuration: "ConfigurationLoader"
    present_fields: frozenset[str]
    top_level_extension_fields: frozenset[str]
    nested_extension_fields: frozenset[str]
    reset_extensions: bool


def _check_findings_initializers(initializers: Sequence["PyRITInitializer"]) -> None:
    """
    Check the finding fields that ``FindingsInitializer`` subclasses would set, without making them active.

    Code that calls ``set_active_finding_fields`` directly isn't checked.

    Args:
        initializers (Sequence[PyRITInitializer]): The initializers of the replacement setup pass.

    Raises:
        ValueError: If two or more ``FindingsInitializer`` subclasses are configured, or the configured one
            returns invalid fields or something other than ``FindingFields``.
    """
    from pyrit.setup.initializers import FindingsInitializer

    setters = [initializer for initializer in initializers if isinstance(initializer, FindingsInitializer)]
    if len(setters) > 1:
        first, second = (type(setter).__name__ for setter in setters[:2])
        raise ValueError(
            f"{first} and {second} both set the finding fields. Use one FindingsInitializer per deployment."
        )
    if not setters:
        return
    initializer = setters[0]
    result = initializer.get_finding_fields()
    if not isinstance(result, FindingFields):
        raise ValueError(
            f"{type(initializer).__name__}.get_finding_fields() must return FindingFields, not {type(result).__name__}."
        )


@dataclass
class ConfigurationLoader(YamlLoadable):
    """
    Loader for PyRIT configuration from YAML files.

    This class loads configuration from a YAML file and provides methods to
    initialize PyRIT with the loaded configuration.

    Attributes:
        memory_db_type: The type of memory database (in_memory, sqlite, azure_sql).
        initializers: List of initializer configurations (name + optional args).
        initialization_scripts: List of paths to custom initialization scripts.
            None means "use defaults", [] means "load nothing".
        env_files: List of environment file paths to load.
            None means auto-discover supported ``.env`` and ``.env.local``;
            [] means "load nothing".
        env_akv_ref: List containing at most one Key Vault bootstrap secret URL.
        env_akv_strict: Whether malformed or valueless entries in a Key Vault
            bootstrap document should fail initialization.
        custom_initializers_source: Local directory or Azure Blob container URI,
            optionally followed by a blob prefix, used to persist custom initializer Python scripts.
        scenario_presets_source: Local directory or Azure Blob container URI, optionally
            followed by a blob prefix, used to persist scenario presets.
        scenario_suites_source: Local directory or Azure Blob container URI, optionally
            followed by a blob prefix, used to persist scenario suites.
        registry_recipes_source: Local directory or Azure Blob container URI, optionally
            followed by a blob prefix, used to persist saved targets, converters, scorers, and techniques.
        server_credentials: Keys in this server's environment that users can pick for targets, each with a
            name users see, the environment variable that holds it, and the only endpoint it's sent to.
        silent: Whether to suppress initialization messages.
        target_health_checks: Whether scenarios and attacks check their targets before using them, and the
            backend API checks a target when creating it. False turns the checks off, for example for offline
            runs or mocked targets. Unset leaves the process's setting unchanged at a start, and turns the checks
            back on (the default) at a live reinitialization.
        seed: Optional root seed for deterministic converter operations.
        operator: Name for the current operator, e.g. a team or username.
        operation: Name for the current operation.
        enable_live_reinitialization: Whether administrators may replace the live
            single-process backend runtime from the GUI.
        target_upload_directory: Folder that targets created through the backend API may
            upload local files from. When unset, those targets cannot be created through the API.

    Example YAML configuration:
        memory_db_type: sqlite

        initializers:
          - scorer
          - name: target
            args:
              tags:
                - default

        initialization_scripts:
          - /path/to/custom_initializer.py

        env_files:
          - /path/to/.env
          - /path/to/.env.local

        silent: false

        operator: my_team
        operation: my_operation
    """

    # Mapping from snake_case config values to internal constants
    _MEMORY_DB_TYPE_MAP: ClassVar[dict[str, str]] = {
        "in_memory": IN_MEMORY,
        "sqlite": SQLITE,
        "azure_sql": AZURE_SQL,
    }

    memory_db_type: str = "sqlite"
    initializers: list[str | dict[str, Any]] = field(default_factory=list)
    initialization_scripts: list[str] | None = None
    env_files: list[str] | None = None
    env_akv_ref: list[str] | None = None
    env_akv_strict: bool = True
    silent: bool = False
    target_health_checks: bool | None = None
    seed: int | None = None
    operator: str | None = None
    operation: str | None = None
    max_concurrent_scenario_runs: int = 3
    enable_live_reinitialization: bool = False
    allow_custom_initializers: bool = False
    custom_initializers_source: str | None = None
    scenario_presets_source: str | None = None
    scenario_suites_source: str | None = None
    registry_recipes_source: str | None = None
    server_credentials: list[ServerCredential] = field(default_factory=list)
    target_upload_directory: str | None = None
    server: dict[str, Any] | None = None
    extensions: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Validate and normalize the configuration after loading.

        Raises:
            ValueError: If concurrency or source paths are invalid.
            TypeError: If a setting has the wrong type.
        """
        if type(self.max_concurrent_scenario_runs) is not int or self.max_concurrent_scenario_runs < 1:
            raise ValueError("max_concurrent_scenario_runs must be a positive integer.")
        for values in (self.env_files, self.initialization_scripts):
            if values is not None and (
                not isinstance(values, list) or any(not is_non_empty_string(value) for value in values)
            ):
                raise ValueError("Environment files and initialization scripts must be lists of non-empty paths.")
        for name, value in (("operator", self.operator), ("operation", self.operation)):
            if value is not None and not isinstance(value, str):
                raise TypeError(f"{name} must be a string or None.")
        if not isinstance(self.memory_db_type, str):
            raise TypeError("memory_db_type must be a string.")
        if not isinstance(self.initializers, list):
            raise TypeError("initializers must be a list.")
        if not isinstance(self.silent, bool):
            raise TypeError("silent must be a bool.")
        if self.seed is not None and type(self.seed) is not int:
            raise TypeError("seed must be an int or None.")
        validate_env_akv_strict(env_akv_strict=self.env_akv_strict)
        if not isinstance(self.enable_live_reinitialization, bool):
            raise TypeError("enable_live_reinitialization must be a bool.")
        if self.target_health_checks is not None and not isinstance(self.target_health_checks, bool):
            raise TypeError("target_health_checks must be a bool.")
        self._validate_allow_custom_initializers()
        self._normalize_memory_db_type()
        self._normalize_initializers()
        self._validate_env_akv_ref()
        self._validate_custom_initializers_source()
        self._validate_scenario_presets_source()
        self._validate_scenario_suites_source()
        self._validate_registry_recipes_source()
        self._normalize_server_credentials()
        self._validate_target_upload_directory()
        self._normalize_server()

    def _validate_allow_custom_initializers(self) -> None:
        """
        Validate that the custom initializer kill switch is a boolean.

        Raises:
            TypeError: If allow_custom_initializers is not a boolean.
        """
        if not isinstance(self.allow_custom_initializers, bool):
            raise TypeError("allow_custom_initializers must be a bool.")

    def _validate_custom_initializers_source(self) -> None:
        """
        Validate the optional custom initializer storage source.

        Raises:
            ValueError: If the source is not a non-empty string.
        """
        self._validate_document_source(name="custom_initializers_source", value=self.custom_initializers_source)

    def _validate_scenario_presets_source(self) -> None:
        """
        Validate the optional scenario preset storage source.

        Raises:
            ValueError: If the source is not a non-empty string.
        """
        self._validate_document_source(name="scenario_presets_source", value=self.scenario_presets_source)

    def _validate_scenario_suites_source(self) -> None:
        """
        Validate the optional scenario suite storage source.

        Raises:
            ValueError: If the source is not a non-empty string.
        """
        self._validate_document_source(name="scenario_suites_source", value=self.scenario_suites_source)

    def _validate_registry_recipes_source(self) -> None:
        """
        Validate the optional storage source for saved registry entries.

        Raises:
            ValueError: If the source is not a non-empty string.
        """
        self._validate_document_source(name="registry_recipes_source", value=self.registry_recipes_source)

    def _normalize_server_credentials(self) -> None:
        """
        Validate the server credentials users can pick, and turn each entry into a ``ServerCredential``.

        Raises:
            ValueError: If the list or an entry is malformed, or two entries share a name.
        """
        # The YAML gives plain mappings, which become ``ServerCredential`` entries here.
        entries: Any = self.server_credentials
        if not isinstance(entries, list):
            raise ValueError("server_credentials must be a list of entries with name, env_var, and endpoint.")
        credentials = [ServerCredential.model_validate(entry) for entry in entries]
        names = [credential.name for credential in credentials]
        if len(set(names)) != len(names):
            raise ValueError("Each server credential needs its own name.")
        self.server_credentials = credentials

    @staticmethod
    def _validate_document_source(*, name: str, value: Any) -> None:
        """
        Validate an optional document storage source.

        Args:
            name: The configuration key being validated, used in the error message.
            value: The configured value.

        Raises:
            ValueError: If the source is not a non-empty string.
        """
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError(f"{name} must be a non-empty local directory or container URI.")

    def _validate_target_upload_directory(self) -> None:
        """
        Validate the optional folder that API-created targets may upload files from.

        Raises:
            ValueError: If the folder is not a non-empty string.
        """
        if self.target_upload_directory is not None and not is_non_empty_string(self.target_upload_directory):
            raise ValueError("target_upload_directory must be a non-empty local directory.")

    def _validate_env_akv_ref(self) -> None:
        """
        Validate the Key Vault bootstrap secret reference.

        Raises:
            ValueError: If env_akv_ref is not a list of non-empty strings.
        """
        if self.env_akv_ref is None:
            return
        if not isinstance(self.env_akv_ref, list):
            raise ValueError("env_akv_ref must be a list of Azure Key Vault secret URLs.")
        if len(self.env_akv_ref) > 1:
            raise ValueError("env_akv_ref supports at most one Azure Key Vault bootstrap secret URL.")
        if any(not is_non_empty_string(secret_url) for secret_url in self.env_akv_ref):
            raise ValueError("env_akv_ref must contain only non-empty Azure Key Vault secret URLs.")

    def _normalize_memory_db_type(self) -> None:
        """
        Normalize and validate memory_db_type.

        Converts the input to lowercase snake_case and validates against known types.
        Stores the normalized snake_case value for config consistency, but maps
        to internal constants when initializing.

        Raises:
            ValueError: If the memory_db_type is not a valid database type.
        """
        # Normalize to lowercase
        normalized = self.memory_db_type.lower().replace("-", "_")

        # Also handle PascalCase inputs (e.g., "InMemory" -> "in_memory")
        if normalized not in self._MEMORY_DB_TYPE_MAP:
            # Try converting from PascalCase
            normalized = class_name_to_snake_case(self.memory_db_type)

        if normalized not in self._MEMORY_DB_TYPE_MAP:
            valid_types = list(self._MEMORY_DB_TYPE_MAP.keys())
            raise ValueError(f"Invalid memory_db_type. Must be one of: {', '.join(valid_types)}")

        # Store normalized snake_case value
        self.memory_db_type = normalized

    def _normalize_initializers(self) -> None:
        """
        Normalize initializer entries to InitializerConfig objects.

        Converts initializer names to snake_case for consistent registry lookup.

        Raises:
            ValueError: If an initializer entry is missing a 'name' field or has an invalid type.
            TypeError: If an entry's 'background' or 'args' has the wrong type.
        """
        normalized: list[InitializerConfig] = []
        for entry in self.initializers:
            if isinstance(entry, str):
                # Simple string entry: normalize name to snake_case
                name = class_name_to_snake_case(entry)
                normalized.append(InitializerConfig(name=name))
            elif isinstance(entry, dict):
                # Dict entry: name and optional args
                if not isinstance(entry.get("name"), str):
                    # Name only the fields: an argument's value can be a secret
                    fields_found = ", ".join(str(key) for key in entry) or "none"
                    raise ValueError(
                        f"Initializer configuration must have a 'name' field that is a string. Fields: {fields_found}"
                    )
                name = class_name_to_snake_case(entry["name"])
                background = entry.get("background")
                if background is not None and not isinstance(background, bool):
                    raise TypeError(f"Initializer '{name}': 'background' must be a bool.")
                if not isinstance(entry.get("args"), dict | None):
                    raise TypeError(f"Initializer '{name}': 'args' must be a mapping.")
                normalized.append(
                    InitializerConfig(
                        name=name,
                        args=entry.get("args"),
                        background=background,
                    )
                )
            else:
                raise ValueError(f"Initializer entry must be a string or dict, got: {type(entry).__name__}")
        self._initializer_configs = normalized

    def _normalize_server(self) -> None:
        """
        Normalize the optional ``server`` block to a ``ServerConfig``.

        Accepts ``None`` (no server configured) or a mapping with ``url`` and
        ``startup_timeout`` fields.

        Raises:
            ValueError: If ``server`` is invalid.
        """
        if self.server is None:
            self._server_config: ServerConfig | None = None
            return

        if isinstance(self.server, dict):
            url = self.server.get("url", "http://localhost:8000")
            if not isinstance(url, str):
                raise ValueError(f"Server 'url' must be a string. Got: {type(url).__name__}")
            startup_timeout = self.server.get("startup_timeout", 120.0)
            if (
                isinstance(startup_timeout, bool)
                or not isinstance(startup_timeout, int | float)
                or not math.isfinite(startup_timeout)
                or startup_timeout <= 0
            ):
                raise ValueError("Server 'startup_timeout' must be a finite number greater than 0.")
            self._server_config = ServerConfig(
                url=url.rstrip("/"),
                startup_timeout=float(startup_timeout),
            )
            return

        raise ValueError(f"Server entry must be a dict, got: {type(self.server).__name__}")

    @property
    def server_config(self) -> ServerConfig | None:
        """The normalized ``server:`` block, or ``None`` when not configured."""
        return self._server_config

    @property
    def initializer_configs(self) -> Sequence[InitializerConfig]:
        """The ordered initializer configurations with registry names normalized to snake case."""
        return self._initializer_configs

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ConfigurationLoader":
        """
        Create a ConfigurationLoader from a dictionary.

        Args:
            data: Dictionary containing configuration values.

        Returns:
            A new ConfigurationLoader instance.

        Raises:
            ValueError: If the removed ``scenario`` block is present, or ``extensions`` is not a dict.
        """
        return cls._parse_layer(data=data).configuration

    @classmethod
    def _parse_layer(cls, *, data: dict[str, Any]) -> _ConfigurationLayer:
        """
        Parse a configuration layer while retaining its YAML key provenance.

        Args:
            data: Dictionary containing one configuration layer.

        Returns:
            _ConfigurationLayer: The validated value and its merge provenance.

        Raises:
            ValueError: If the removed ``scenario`` block is present, or ``extensions`` is invalid.
        """
        if not isinstance(data, dict):
            raise ValueError("Configuration must be a YAML mapping.")
        if "scenario" in data:
            raise ValueError(
                "The 'scenario' configuration block is no longer supported. "
                "Pass the scenario name positionally and its parameters as CLI flags."
            )
        present_fields = frozenset(data)
        # Filter out None values only - empty lists are meaningful ("load nothing")
        filtered_data = {k: v for k, v in data.items() if v is not None}
        known_fields = {config_field.name for config_field in fields(cls) if config_field.init}
        top_level_extension_fields = frozenset(data.keys() - known_fields)
        known_data = {k: v for k, v in filtered_data.items() if k in known_fields and k != "extensions"}
        extra_data = {k: v for k, v in filtered_data.items() if k not in known_fields}
        nested_extension_fields: frozenset[str] = frozenset()
        reset_extensions = False
        if "extensions" in data:
            raw_extensions = data["extensions"]
            reset_extensions = raw_extensions is None or raw_extensions == {}
            if isinstance(raw_extensions, dict):
                if not all(isinstance(key, str) for key in raw_extensions):
                    raise ValueError("ConfigurationLoader.extensions keys must be strings.")
                nested_extension_fields = frozenset(key for key in raw_extensions if isinstance(key, str))
        if "extensions" in filtered_data:
            extensions = filtered_data["extensions"]
            if not isinstance(extensions, dict):
                raise ValueError(f"ConfigurationLoader.extensions must be a dict. Got: {type(extensions).__name__}")
            extra_data = {**extra_data, **extensions}
        config = cls(**known_data, extensions=extra_data)
        return _ConfigurationLayer(
            configuration=config,
            present_fields=present_fields,
            top_level_extension_fields=top_level_extension_fields,
            nested_extension_fields=nested_extension_fields,
            reset_extensions=reset_extensions,
        )

    @classmethod
    def from_yaml_file(cls, file: pathlib.Path | str) -> "ConfigurationLoader":
        """
        Load a configuration file. An empty file is valid and changes nothing.

        Args:
            file (pathlib.Path | str): The configuration file.

        Returns:
            ConfigurationLoader: The configuration.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the file is invalid. The error names the file.
        """
        return cls._load_layer_from_yaml_file(file=file).configuration

    @classmethod
    def _load_layer_from_yaml_file(cls, *, file: pathlib.Path | str) -> _ConfigurationLayer:
        """
        Load a configuration layer from YAML without attaching merge state to its value.

        Args:
            file: YAML configuration file path.

        Returns:
            _ConfigurationLayer: The validated value and its merge provenance.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the YAML or a value in it is invalid.
        """
        file_path = verify_and_resolve_path(file)
        content = file_path.read_bytes()
        try:
            yaml_data = safe_load_yaml(content.decode("utf-8"))
        except UnicodeDecodeError:
            raise ValueError(f"Invalid configuration file '{file_path}': it is not UTF-8 text.") from None
        except Exception as exc:
            # A YAML error can quote the file, which can hold secrets, so give only the position and drop the cause.
            mark = exc.problem_mark or exc.context_mark if isinstance(exc, yaml.MarkedYAMLError) else None
            position = f" near line {mark.line + 1}, column {mark.column + 1}" if mark else ""
            raise ValueError(
                f"Invalid configuration file '{file_path}': it repeats a key or is not valid YAML{position}."
            ) from None
        try:
            return cls._parse_layer(data={} if yaml_data is None else yaml_data)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid configuration file '{file_path}': {exc}") from exc

    @staticmethod
    def _merge_server_blocks(
        *,
        inherited: dict[str, Any] | None,
        overlay: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """
        Merge server fields while preserving an explicit null reset.

        Args:
            inherited: Server fields inherited from earlier layers.
            overlay: Server fields from the current layer.

        Returns:
            dict[str, Any] | None: The merged server block, or ``None`` for an explicit reset.
        """
        if overlay is None:
            return None
        inherited_fields = inherited if isinstance(inherited, dict) else {}
        return {**copy.deepcopy(inherited_fields), **copy.deepcopy(overlay)}

    @classmethod
    def _apply_layer(
        cls,
        *,
        config_data: dict[str, Any],
        layer: _ConfigurationLayer,
        init_fields: set[str],
    ) -> None:
        """Apply a parsed layer to mutable merged configuration data."""
        explicit_data = {name: copy.deepcopy(getattr(layer.configuration, name)) for name in init_fields}
        for field_name in layer.present_fields & (init_fields - {"extensions"}):
            if field_name == "server":
                config_data["server"] = cls._merge_server_blocks(
                    inherited=config_data["server"],
                    overlay=layer.configuration.server,
                )
            else:
                config_data[field_name] = explicit_data[field_name]

        if layer.reset_extensions:
            config_data["extensions"] = {}
        for field_name in layer.top_level_extension_fields:
            if field_name in layer.configuration.extensions:
                config_data["extensions"][field_name] = layer.configuration.extensions[field_name]
            else:
                config_data["extensions"].pop(field_name, None)
        for field_name in layer.nested_extension_fields:
            config_data["extensions"][field_name] = layer.configuration.extensions[field_name]

    @classmethod
    def load_with_overrides(
        cls,
        config_file: pathlib.Path | None = None,
        *,
        memory_db_type: str | None = None,
        initializers: Sequence[str | dict[str, Any]] | None = None,
        initialization_scripts: Sequence[str] | None = None,
        env_files: Sequence[str] | None = None,
        env_akv_ref: Sequence[str] | None = None,
        env_akv_strict: bool | None = None,
        strict: bool | None = None,
    ) -> "ConfigurationLoader":
        """
        Load configuration with optional overrides.

        This factory method implements a 3-layer configuration precedence:
        1. Default config file (~/.pyrit/.pyrit_conf) if it exists
        2. Explicit config_file argument if provided
        3. Individual override arguments (non-None values take precedence)

        ``~/.pyrit/.env`` and ``.env.local`` load because a configuration file points to them, which it does
        unless it sets ``env_files``. With neither a default nor an explicit file, they aren't read.

        Args:
            config_file: Optional path to a YAML-formatted configuration file.
            memory_db_type: Override for database type (in_memory, sqlite, azure_sql).
            initializers: Override for initializer list.
            initialization_scripts: Override for initialization script paths.
            env_files: Override for environment file paths.
            env_akv_ref: Override containing at most one Azure Key Vault bootstrap secret URL.
            env_akv_strict: Override for strict Key Vault bootstrap validation.
            strict: Deprecated, and has no effect: an invalid configuration file always raises.

        Returns:
            A merged ConfigurationLoader instance.

        Raises:
            FileNotFoundError: If an explicitly specified config_file does not exist.
            ValueError: If the configuration is invalid.
        """
        if strict is not None:
            print_deprecation_message(
                old_item="The 'strict' argument of ConfigurationLoader.load_with_overrides",
                new_item="ConfigurationLoader.load_with_overrides without 'strict'",
                removed_in="1.6.0",
            )

        init_fields = {config_field.name for config_field in fields(cls) if config_field.init}

        def to_init_data(config: ConfigurationLoader) -> dict[str, Any]:
            return {name: copy.deepcopy(getattr(config, name)) for name in init_fields}

        # Console messages are deferred until the merged ``silent`` value is known, so that ``silent: true`` in a
        # config file suppresses them just like it suppresses the other initialization messages.
        console_messages: list[str] = []

        # 1. Try loading default config file if it exists
        config_data = to_init_data(cls())
        default_config_path = DEFAULT_CONFIG_PATH
        has_default_file = _default_pyrit_file_exists(default_config_path)
        if has_default_file:
            logger.info(f"Loading default configuration file: {default_config_path}")
            console_messages.append(f"Loading default configuration file: {default_config_path}")
            config_data = to_init_data(cls.from_yaml_file(default_config_path))

        # 2. Load explicit config file if provided (overrides default)
        if config_file is not None:
            if not config_file.exists():
                raise FileNotFoundError(f"Configuration file not found: {config_file}")
            logger.info(f"Loading configuration file: {config_file}")
            console_messages.append(f"Loading configuration file: {config_file}")
            explicit_layer = cls._load_layer_from_yaml_file(file=config_file)
            cls._apply_layer(config_data=config_data, layer=explicit_layer, init_fields=init_fields)
        elif not has_default_file and env_files is None:
            warn_about_unread_environment_files(uses_key_vault=bool(env_akv_ref), silent=False)
        # 3. Apply overrides (non-None values take precedence)
        # Convert Sequence to list to match dataclass field types
        if memory_db_type is not None:
            # Normalize to snake_case
            normalized_db = memory_db_type.lower().replace("-", "_")
            if normalized_db == "inmemory":
                normalized_db = "in_memory"
            elif normalized_db == "azuresql":
                normalized_db = "azure_sql"
            config_data["memory_db_type"] = normalized_db

        # Initializers and scripts are one setting: passing either one replaces both
        if initializers is not None or initialization_scripts is not None:
            config_data["initializers"] = list(initializers or [])
            config_data["initialization_scripts"] = (
                None if initialization_scripts is None else list(initialization_scripts)
            )

        config_data |= cls._environment_overrides(env_files=env_files, env_akv_ref=env_akv_ref)
        if config_data["env_files"] is None and config_file is None and not has_default_file:
            # No configuration file points to the default environment files
            config_data["env_files"] = []

        if env_akv_strict is not None:
            config_data["env_akv_strict"] = env_akv_strict

        if not config_data.get("silent", False):
            for message in console_messages:
                print(message)

        return cls.from_dict(config_data)

    @classmethod
    def get_default_config_path(cls) -> pathlib.Path:
        """
        Get the default configuration file path.

        Returns:
            Path to the default config file in ~/.pyrit/.pyrit_conf
        """
        return DEFAULT_CONFIG_PATH

    def resolve_initializers(
        self,
        *,
        raise_on_initializer_error: bool = True,
        registry: "InitializerRegistry | None" = None,
    ) -> Sequence["PyRITInitializer"]:
        """
        Resolve initializer names to PyRITInitializer instances.

        Uses the InitializerRegistry to look up initializer classes by name
        and instantiate them with optional arguments.

        Args:
            raise_on_initializer_error: Whether to raise when an initializer cannot be resolved. If False,
                log the failure and continue resolving the remaining initializers.
            registry: Isolated initializer registry to use instead of the live singleton.

        Returns:
            Sequence of PyRITInitializer instances.

        Raises:
            ValueError: If an initializer name is not found in the registry, or one that can't run in the
                background is configured to.
        """
        from pyrit.registry import InitializerRegistry

        configs = self._initializer_configs
        resolved: list[PyRITInitializer] = []
        if not configs:
            return resolved

        registry = registry or InitializerRegistry.get_registry_singleton()

        logger.info("Running %d initializer(s)...", len(configs))

        for config in configs:
            try:
                instance = registry.create_and_configure(config.name, initializer_params=config.args)
                if config.background and not instance.background:
                    raise ValueError(f"Initializer '{config.name}' doesn't support running in the background.")
                if config.background is not None:
                    instance.background = config.background
            except KeyError as exc:
                available = ", ".join(sorted(registry.get_class_names()))
                error = ValueError(
                    f"Initializer '{config.name}' not found in registry.\nAvailable initializers: {available}"
                )
                if raise_on_initializer_error:
                    raise error from exc
                logger.exception("Skipping initializer '%s': resolution failed.", config.name)
                continue
            except Exception:
                if raise_on_initializer_error:
                    raise
                logger.exception("Skipping initializer '%s': resolution failed.", config.name)
                continue

            resolved.append(instance)

        return resolved

    async def preflight_reinitialization_async(
        self,
        *,
        environment_values: dict[str, str],
    ) -> PreparedReinitialization:
        """
        Validate replacement scripts and initializer configuration without changing live PyRIT state.

        Returns:
            PreparedReinitialization: Immutable inputs ready for the mutation phase.

        Raises:
            ValueError: If an initializer is invalid, a required environment value is missing, more than one
                ``FindingsInitializer`` subclass is configured, or the configured one returns invalid finding
                fields. Code that calls ``set_active_finding_fields`` directly isn't checked.
        """
        from pyrit.registry import InitializerRegistry
        from pyrit.setup.initializers import TargetInitializer, TechniqueInitializer

        registry = await asyncio.to_thread(InitializerRegistry)
        registry.configure_custom_scripts_source(self.custom_initializers_source)
        if self.allow_custom_initializers:
            await asyncio.to_thread(registry.register_stored_initializers, strict=True)

        initializers = list(
            await asyncio.to_thread(
                self.resolve_initializers,
                raise_on_initializer_error=True,
                registry=registry,
            )
        )
        script_paths = self.resolve_initialization_scripts()
        script_initializers: list[PyRITInitializer] = []
        if script_paths:
            script_initializers = await asyncio.to_thread(
                registry.create_from_script_paths,
                script_paths=script_paths,
                strict=True,
            )
            initializers.extend(script_initializers)
        if not initializers:
            initializers = [TechniqueInitializer(), TargetInitializer()]

        effective_environment = {**os.environ, **environment_values}
        for initializer in initializers:
            initializer.validate_params()
            missing = [name for name in initializer.required_env_vars if not effective_environment.get(name)]
            if missing:
                raise ValueError(
                    f"Initializer '{type(initializer).__name__}' has missing required environment variables."
                )
        _check_findings_initializers(initializers)

        return PreparedReinitialization(
            environment_values=dict(environment_values),
            initializer_registry=registry,
            script_initializer_types=tuple(type(item) for item in script_initializers),
        )

    def _construct_prepared_initializers(self, *, prepared: PreparedReinitialization) -> tuple["PyRITInitializer", ...]:
        """
        Construct fresh initializers from preflighted classes after applying the new environment.

        Returns:
            Initializers constructed under the replacement environment.
        """
        from pyrit.setup.initializers import TargetInitializer, TechniqueInitializer

        self._configure_scenario_sources()
        initializers = list(self.resolve_initializers(registry=prepared.initializer_registry))
        initializers.extend(initializer_type() for initializer_type in prepared.script_initializer_types)
        if not initializers:
            initializers = [TechniqueInitializer(), TargetInitializer()]
        return tuple(initializers)

    async def apply_prepared_reinitialization_async(self, *, prepared: PreparedReinitialization) -> None:
        """
        Apply a preflighted replacement while preserving the current memory instance.

        Raises:
            RuntimeError: If no live memory instance exists.
        """
        from pyrit.registry import InitializerRegistry
        from pyrit.setup.initialization import reset_setup_registries, validate_reinitialization_memory

        memory = validate_reinitialization_memory(
            memory_db_type=self._MEMORY_DB_TYPE_MAP[self.memory_db_type],
            environment=prepared.environment_values,
        )
        if memory is None:
            raise RuntimeError("Live reinitialization requires initialized memory.")
        reset_setup_registries()
        InitializerRegistry.set_registry_singleton(prepared.initializer_registry)
        self._apply_target_health_checks(replacing=True)
        await reinitialize_pyrit_async(
            memory=memory,
            initializer_factory=lambda: self._construct_prepared_initializers(prepared=prepared),
            environment_values=prepared.environment_values,
            seed=self.seed,
        )

    def resolve_initialization_scripts(self) -> Sequence[pathlib.Path] | None:
        """
        Resolve initialization script paths.

        Returns:
            None if field is None (use defaults), empty list if field is [],
            or a sequence of resolved Path objects.
        """
        # None means "use defaults" - return None to signal this
        if self.initialization_scripts is None:
            return None

        # Empty list means "load nothing" - return empty list
        if len(self.initialization_scripts) == 0:
            return list[pathlib.Path]()

        resolved: list[pathlib.Path] = []
        for script_str in self.initialization_scripts:
            script_path = pathlib.Path(script_str)
            if not script_path.is_absolute():
                script_path = pathlib.Path.cwd() / script_path
            resolved.append(script_path)

        return resolved

    def resolve_env_files(self) -> Sequence[pathlib.Path] | None:
        """
        Resolve environment file paths.

        Returns:
            None if field is None (use defaults), empty list if field is [],
            or Sequence of resolved Path objects if paths are specified.
        """
        # None means "use defaults" - return None to signal this
        if self.env_files is None:
            return None

        # Empty list means "load nothing" - return empty list
        if len(self.env_files) == 0:
            return list[pathlib.Path]()

        resolved: list[pathlib.Path] = []
        for env_str in self.env_files:
            env_path = pathlib.Path(env_str)
            if not env_path.is_absolute():
                env_path = pathlib.Path.cwd() / env_path
            resolved.append(env_path)

        return resolved

    def resolve_env_akv_ref(self) -> list[str] | None:
        """
        Return the AKV bootstrap secret URLs, or ``None`` when not configured.

        Returns:
            list[str] | None: The configured AKV bootstrap secret URLs, or ``None``.
        """
        return self.env_akv_ref

    async def initialize_pyrit_async(self, *, raise_on_initializer_error: bool = True) -> None:
        """
        Initialize PyRIT with the loaded configuration.

        Resolves the ``.pyrit_conf`` initializers to instances and calls the core
        ``initialize_pyrit_async`` function.

        Args:
            raise_on_initializer_error: Whether initializer resolution, loading, validation, or execution
                failures should abort initialization. Defaults to True.

        Raises:
            ValueError: If configuration is invalid or initializers cannot be resolved.
        """
        await self._initialize_for_caller_async(
            memory_db_type=self._MEMORY_DB_TYPE_MAP[self.memory_db_type],
            initializers=None,
            initialization_scripts=None,
            load_defaults=True,
            raise_on_initializer_error=raise_on_initializer_error,
            memory_instance_kwargs={},
        )

    async def _initialize_for_caller_async(
        self,
        *,
        memory_db_type: str,
        initializers: Sequence["PyRITInitializer"] | None,
        initialization_scripts: Sequence[str | pathlib.Path] | None,
        load_defaults: bool,
        raise_on_initializer_error: bool,
        memory_instance_kwargs: dict[str, Any],
    ) -> None:
        """
        Initialize PyRIT with this configuration, and the caller's initializers instead of its own if there are any.

        Args:
            memory_db_type (str): The memory type constant to use, whatever the configuration says.
            initializers (Sequence[PyRITInitializer] | None): The caller's initializers.
            initialization_scripts (Sequence[str | pathlib.Path] | None): The caller's scripts.
            load_defaults (bool): Whether to run the configuration's initializers, or the built-in ones if it
                has none, when the caller passes none.
            raise_on_initializer_error (bool): Whether an initializer failure aborts initialization.
            memory_instance_kwargs (dict[str, Any]): Arguments for the memory instance.
        """
        await asyncio.to_thread(self._configure_scenario_sources)
        if initializers is None and initialization_scripts is None and load_defaults:
            await asyncio.to_thread(self._register_missing_initializers)
            initializers = self.resolve_initializers(raise_on_initializer_error=raise_on_initializer_error)
            initialization_scripts = self.resolve_initialization_scripts()
            names = [config.name for config in self._initializer_configs] + [
                str(script) for script in initialization_scripts or []
            ]
            if names:
                _print_msg(
                    message=f"Running the configuration file's initializers: {', '.join(names)}",
                    quiet=self.silent,
                    log=False,
                )
        self._apply_target_health_checks()
        await _initialize_async(
            memory_db_type=memory_db_type,
            initialization_scripts=initialization_scripts,
            initializers=initializers,
            load_defaults=load_defaults,
            env_files=self.resolve_env_files(),
            env_akv_ref=self.env_akv_ref,
            env_akv_strict=self.env_akv_strict,
            silent=self.silent,
            seed=self.seed,
            raise_on_initializer_error=raise_on_initializer_error,
            memory_instance_kwargs=memory_instance_kwargs,
        )

    def _register_missing_initializers(self) -> None:
        """
        Register the stored custom initializers if the configuration allows them and names one.

        The backend registers them all before it initializes. A script or notebook that uses the same file gets
        them here, and running a cell again finds them registered.
        """
        from pyrit.registry import InitializerRegistry

        registry = InitializerRegistry.get_registry_singleton()
        if not self.allow_custom_initializers or {config.name for config in self._initializer_configs} <= set(
            registry.get_class_names()
        ):
            return
        registry.configure_custom_scripts_source(self.custom_initializers_source)
        registry.register_stored_initializers()

    @classmethod
    def _load_for_caller(
        cls,
        *,
        config_file: str | pathlib.Path | None,
        env_files: Sequence[str | pathlib.Path] | None,
        env_akv_ref: Sequence[str] | None,
        env_akv_strict: bool | None,
        silent: bool | None,
        seed: int | None,
    ) -> "ConfigurationLoader | None":
        """
        Load the configuration file ``initialize_pyrit_async`` uses, with the caller's settings in place of its own.

        Returns:
            ConfigurationLoader | None: The configuration, or None if none is named and there is no default file.
        """
        if config_file is None and not _default_pyrit_file_exists(DEFAULT_CONFIG_PATH):
            return None
        file = DEFAULT_CONFIG_PATH if config_file is None else pathlib.Path(config_file)
        config = cls.from_yaml_file(file)
        overrides: dict[str, Any] = {
            name: value
            for name, value in (("env_akv_strict", env_akv_strict), ("silent", silent), ("seed", seed))
            if value is not None
        }
        config = replace(
            config, **overrides, **cls._environment_overrides(env_files=env_files, env_akv_ref=env_akv_ref)
        )
        _print_msg(message=f"Loaded configuration file: {file}", quiet=config.silent, log=True)
        return config

    @staticmethod
    def _environment_overrides(
        *, env_files: Sequence[str | pathlib.Path] | None, env_akv_ref: Sequence[str] | None
    ) -> dict[str, Any]:
        """
        Return the caller's environment sources. Passing either one replaces both of the file's.

        Returns:
            dict[str, Any]: The two settings, or nothing if the caller passed neither.

        Raises:
            ValueError: If ``env_akv_ref`` is a single string.
        """
        if isinstance(env_akv_ref, str):
            raise ValueError("env_akv_ref must be a sequence of Azure Key Vault secret URLs.")
        if env_files is None and env_akv_ref is None:
            return {}
        return {
            "env_files": None if env_files is None else [str(env_file) for env_file in env_files],
            "env_akv_ref": None if env_akv_ref is None else list(env_akv_ref),
        }

    def _configure_scenario_sources(self) -> None:
        """Bind preset and suite storage before initializers register their definitions."""
        from pyrit.registry import ScenarioPresetRegistry, ScenarioSuiteRegistry

        ScenarioPresetRegistry.get_registry_singleton().configure_source(self.scenario_presets_source)
        ScenarioSuiteRegistry.get_registry_singleton().configure_source(self.scenario_suites_source)

    def _apply_target_health_checks(self, *, replacing: bool = False) -> None:
        """
        Turn target health checks on or off for the process as the configuration sets them.

        Args:
            replacing (bool): Whether this configuration replaces a live one, in which case an unset key turns the
                checks back on (the default); otherwise an unset key leaves the process's setting unchanged.
        """
        from pyrit.prompt_target import configure_target_health_checks

        enabled = True if self.target_health_checks is None and replacing else self.target_health_checks
        if enabled is not None:
            configure_target_health_checks(enabled=enabled)


async def initialize_from_config_async(
    config_path: str | pathlib.Path | None = None,
) -> ConfigurationLoader:
    """
    Initialize PyRIT from a configuration file.

    This is a convenience function that loads a ConfigurationLoader from
    a YAML file and initializes PyRIT.

    Args:
        config_path: Path to the configuration file. If None, uses the default
            path (~/.pyrit/.pyrit_conf). Can be a string or pathlib.Path.

    Returns:
        The loaded ConfigurationLoader instance.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the configuration is invalid.
    """
    if config_path is None:
        config_path = ConfigurationLoader.get_default_config_path()
    elif isinstance(config_path, str):
        config_path = pathlib.Path(config_path)

    config = ConfigurationLoader.from_yaml_file(config_path)
    await config.initialize_pyrit_async()
    return config
