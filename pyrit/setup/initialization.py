# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
import asyncio
import logging
import os
import pathlib
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from functools import partial
from typing import TYPE_CHECKING, Any, Literal, get_args

from pyrit.common import Singleton, reset_default_values
from pyrit.common.random_context import configure_random_seed
from pyrit.memory import AzureSQLMemory, CentralMemory, MemoryInterface, SQLiteMemory
from pyrit.setup.environment_loading import (
    _print_msg,
    describe_unread_environment_files,
    load_environment_async,
    validate_env_akv_strict,
)
from pyrit.setup.finding_fields import reset_active_finding_fields

if TYPE_CHECKING:
    from pyrit.setup.pyrit_initializer import PyRITInitializer

logger = logging.getLogger(__name__)

IN_MEMORY = "InMemory"
SQLITE = "SQLite"
AZURE_SQL = "AzureSQL"
MemoryDatabaseType = Literal["InMemory", "SQLite", "AzureSQL"]


def validate_reinitialization_memory(*, memory_db_type: str, environment: dict[str, str]) -> MemoryInterface | None:
    """
    Reject changed persistence configuration without exposing connection details.

    Returns:
        MemoryInterface | None: The unchanged live memory, or None before memory creation.

    Raises:
        ValueError: If the requested memory configuration requires a restart.
    """
    if memory_db_type not in get_args(MemoryDatabaseType):
        raise ValueError("Unsupported memory database type.")
    try:
        memory = CentralMemory.get_memory_instance()
    except ValueError:
        return None
    compatible = (
        isinstance(memory, SQLiteMemory) and memory_db_type == (IN_MEMORY if memory.db_path == ":memory:" else SQLITE)
    ) or (isinstance(memory, AzureSQLMemory) and memory_db_type == AZURE_SQL)
    if not compatible:
        raise ValueError("Memory configuration changed; a backend restart is required.")
    if isinstance(memory, AzureSQLMemory):
        effective = {**os.environ, **environment}
        for key, live in (
            (memory.AZURE_SQL_DB_CONNECTION_STRING, memory._connection_string),
            (memory.AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL, memory._results_container_url),
            (memory.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN, memory._results_container_sas_token),
        ):
            if (effective.get(key) or None) != (live or None):
                raise ValueError("Memory configuration changed; a backend restart is required.")
    return memory


def reset_setup_registries() -> None:
    """Discard only PyRIT's setup-owned registries, not persistence singletons."""
    from pyrit.registry import (
        AttackRegistry,
        AttackTechniqueRegistry,
        ConverterRegistry,
        InitializerRegistry,
        ScenarioPresetRegistry,
        ScenarioRegistry,
        ScenarioSuiteRegistry,
        ScorerRegistry,
        SourceRegistry,
        TargetRegistry,
    )
    from pyrit.scenario.scenarios._dynamic_techniques import reset_dynamic_technique_caches

    reset_dynamic_technique_caches()

    for registry in (
        AttackRegistry,
        AttackTechniqueRegistry,
        ConverterRegistry,
        InitializerRegistry,
        ScenarioPresetRegistry,
        ScenarioRegistry,
        ScenarioSuiteRegistry,
        ScorerRegistry,
        SourceRegistry,
        TargetRegistry,
    ):
        registry.reset_registry_singleton()


async def _execute_initializers_async(
    *,
    initializers: Sequence["PyRITInitializer"],
    raise_on_initializer_error: bool,
) -> None:
    """
    Execute PyRITInitializer instances in the order provided.

    Initializers are executed in the order they appear in the sequence, with two exceptions. Those with ``runs_last``
    set run after the others, and those with ``background`` set then start together, and nothing waits for them.

    Args:
        initializers: Sequence of PyRITInitializer instances to execute.
        raise_on_initializer_error: Whether to raise when an initializer fails. If False,
            log the failure and continue with the remaining initializers.

    Raises:
        ValueError: If an initializer is not a PyRITInitializer instance.
        Exception: If an initializer's validation or initialization fails.
    """
    # Import here to avoid circular imports
    from pyrit.setup.background_initializers import run_last_async, start_background_initializers
    from pyrit.setup.pyrit_initializer import PyRITInitializer

    # Validate all initializers first
    for initializer in initializers:
        if not isinstance(initializer, PyRITInitializer):
            raise ValueError(
                f"All initializers must be PyRITInitializer instances. Got {type(initializer).__name__}: {initializer}"
            )

    @contextmanager
    def handle_error(initializer: PyRITInitializer) -> Generator[None, None, None]:
        try:
            yield
        except Exception:
            logger.exception("Error executing initializer %s", type(initializer).__name__)
            if raise_on_initializer_error:
                raise

    async def run_async(initializer: PyRITInitializer) -> None:
        logger.info(f"Executing initializer: {type(initializer).__name__}")
        logger.debug(f"Description: {initializer.description}")
        # Initialize with tracking to capture what was configured
        await initializer.initialize_with_tracking_async()
        logger.debug(f"Successfully executed initializer: {type(initializer).__name__}")

    last: list[PyRITInitializer] = []
    for initializer in initializers:
        with handle_error(initializer):
            initializer.validate()
            if initializer.background or initializer.runs_last:
                last.append(initializer)
            else:
                await run_async(initializer)

    checked: list[PyRITInitializer] = []

    async def run_foreground_async(initializer: PyRITInitializer) -> None:
        with handle_error(initializer):
            await run_async(initializer)

    async def check_background_async(initializer: PyRITInitializer) -> None:
        with handle_error(initializer):
            await initializer.check_configuration_async()
            checked.append(initializer)

    async def start_background_async() -> None:
        start_background_initializers(checked)

    # These are separate steps so that a backend that is stopping can skip the rest.
    await run_last_async(
        [
            *(partial(run_foreground_async, initializer) for initializer in last if not initializer.background),
            *(partial(check_background_async, initializer) for initializer in last if initializer.background),
            start_background_async,
        ]
    )


async def initialize_pyrit_async(
    memory_db_type: MemoryDatabaseType | str,
    *,
    config_file: str | pathlib.Path | None = None,
    initialization_scripts: Sequence[str | pathlib.Path] | None = None,
    initializers: Sequence["PyRITInitializer"] | None = None,
    load_defaults: bool = True,
    env_files: Sequence[pathlib.Path] | None = None,
    env_akv_ref: Sequence[str] | None = None,
    env_akv_strict: bool | None = None,
    silent: bool | None = None,
    seed: int | None = None,
    raise_on_initializer_error: bool = True,
    **memory_instance_kwargs: Any,
) -> None:
    """
    Initialize PyRIT from its configuration file and the arguments passed here.

    PyRIT reads ``~/.pyrit/.pyrit_conf`` if it exists, or the file named by ``config_file``. That file says where
    environment variables come from: ``~/.pyrit/.env`` and ``~/.pyrit/.env.local``, unless it says otherwise.
    Without a configuration file, nothing in ``~/.pyrit`` is read, and PyRIT uses the process environment.
    An argument passed here always wins over the same setting in the file.

    Args:
        memory_db_type (MemoryDatabaseType): The MemoryDatabaseType string literal which indicates the memory
            instance to use for central memory. Options include "InMemory", "SQLite", and "AzureSQL".
            The configuration file's own ``memory_db_type`` is not used.
        config_file (str | pathlib.Path | None): The configuration file to use instead of
            ``~/.pyrit/.pyrit_conf``. It must exist.
        initialization_scripts (Sequence[str | pathlib.Path] | None): Optional sequence of local Python script paths
            that define PyRITInitializer subclasses. Every initializer subclass defined in each file is loaded and
            executed. Loading is handled by the InitializerRegistry.
        initializers (Sequence[PyRITInitializer] | None): Optional sequence of PyRITInitializer instances
            to execute directly. These provide type-safe, validated configuration with clear documentation.
            Passing this or ``initialization_scripts`` replaces the configuration file's initializers and scripts.
            Pass ``[]`` to run the default initializer set below instead of the file's.
        load_defaults (bool): If True (default) AND neither the caller nor the configuration file supplies
            initializers or scripts, a default initializer set is run so a bare
            ``initialize_pyrit_async(...)`` yields a usable environment: the core attack-technique catalog
            (``TechniqueInitializer``, populating the AttackTechniqueRegistry) plus the available default
            targets (``TargetInitializer``, registering whatever endpoints are configured via env vars).
            Supplying any initializer or script, here or in the file, skips these defaults. Set this to False to
            skip both them and the file's initializers (e.g. to start from an empty state). Only the
            ``core`` techniques and ``default`` targets are loaded — ``extra`` / per-source technique groups
            and ``scorer`` target variants remain opt-in.
        env_files (Sequence[pathlib.Path] | None): Optional sequence of environment file paths to load
            in order. Ordinary files fill missing process values; files named ``.env.local`` override.
            Passing this or ``env_akv_ref`` replaces both settings of the configuration file; ``[]`` loads none.
        env_akv_ref (Sequence[str] | None): Optional zero-or-one-item sequence containing an Azure Key Vault
            URL whose secret value is a bootstrap dotenv document. The document fills missing process values
            and supports complete-value references to scalar secrets. Requires ``azure-keyvault-secrets``.
            ``~/.pyrit/.env.local`` still overrides it when there is a configuration file.
        env_akv_strict (bool | None): If True, reject malformed bootstrap entries and Key Vault reference
            syntax. If False, warn and skip those entries. Operational Key Vault failures always raise.
            Defaults to None: the configuration file's value, or True.
        silent (bool | None): If True, suppresses print statements about configuration and environment file
            loading and schema migration. Defaults to None: the configuration file's value, or False.
        seed (int | None): Optional root seed for deterministic converter operations. Converters derive
            independent named child streams automatically. Initialize PyRIT before constructing components
            whose defaults are selected randomly. This does not control remote model output.
            Defaults to None: the configuration file's value, or no seed.
        raise_on_initializer_error (bool): If True, raise when loading or executing an initializer fails.
            If False, log each failure and continue with the remaining initializers. Defaults to True.
        **memory_instance_kwargs (Any | None): Additional keyword arguments to pass to the memory instance.
            Azure SQL checks the schema without migrating by default. Pass ``skip_schema_migration=False``
            to explicitly migrate a non-production database. SQLite retains automatic initialization.

    Raises:
        TypeError: If ``env_akv_strict`` is not a bool or seed is not an int or None.
        FileNotFoundError: If ``config_file`` does not exist.
        ValueError: If an unsupported memory_db_type is provided, the configuration file is invalid, or
            env_files contains non-existent files.
    """
    # Imported here because the loader imports this module
    from pyrit.setup.configuration_loader import ConfigurationLoader

    if env_akv_strict is not None:
        validate_env_akv_strict(env_akv_strict=env_akv_strict)
    config = await asyncio.to_thread(
        ConfigurationLoader._load_for_caller,
        config_file=config_file,
        env_files=env_files,
        env_akv_ref=env_akv_ref,
        env_akv_strict=env_akv_strict,
        silent=silent,
        seed=seed,
    )
    if config is not None:
        await config._initialize_for_caller_async(
            memory_db_type=memory_db_type,
            initializers=initializers,
            initialization_scripts=initialization_scripts,
            load_defaults=load_defaults,
            raise_on_initializer_error=raise_on_initializer_error,
            memory_instance_kwargs=memory_instance_kwargs,
        )
        return

    if env_files is None and (notice := describe_unread_environment_files()):
        logger.warning(notice)
        _print_msg(message=f"WARNING: {notice}", quiet=bool(silent), log=False)
    await _initialize_async(
        memory_db_type=memory_db_type,
        initialization_scripts=initialization_scripts,
        initializers=initializers,
        load_defaults=load_defaults,
        env_files=env_files or [],
        env_akv_ref=env_akv_ref,
        env_akv_strict=True if env_akv_strict is None else env_akv_strict,
        silent=bool(silent),
        seed=seed,
        raise_on_initializer_error=raise_on_initializer_error,
        memory_instance_kwargs=memory_instance_kwargs,
    )


async def _initialize_async(
    *,
    memory_db_type: MemoryDatabaseType | str,
    initialization_scripts: Sequence[str | pathlib.Path] | None,
    initializers: Sequence["PyRITInitializer"] | None,
    load_defaults: bool,
    env_files: Sequence[pathlib.Path] | None,
    env_akv_ref: Sequence[str] | None,
    env_akv_strict: bool,
    silent: bool,
    seed: int | None,
    raise_on_initializer_error: bool,
    memory_instance_kwargs: dict[str, Any],
) -> None:
    """
    Initialize PyRIT with settings that are already resolved, without looking for a configuration file.

    The arguments mean what they do for ``initialize_pyrit_async``, except that ``env_files=None`` loads the
    default environment files.

    Raises:
        ValueError: If a setting is invalid.
    """
    await load_environment_async(
        env_akv_ref=env_akv_ref, env_files=env_files, env_akv_strict=env_akv_strict, silent=silent
    )
    configure_random_seed(seed=seed)

    # Imported here because this module loads before the initializers do
    from pyrit.setup.background_initializers import stop_background_work_async

    await stop_background_work_async()

    # Reset all default values before executing initialization scripts
    # This ensures a clean state for each initialization
    reset_default_values()
    reset_active_finding_fields()

    # Set up memory BEFORE executing initialization scripts
    # This is critical because initialization scripts may instantiate objects
    # (like prompt targets) that require central memory to be initialized
    memory: MemoryInterface

    if memory_db_type not in get_args(MemoryDatabaseType):
        raise ValueError(
            f"Memory database type '{memory_db_type}' is not a supported type {get_args(MemoryDatabaseType)}"
        )
    memory_class = AzureSQLMemory if memory_db_type == AZURE_SQL else SQLiteMemory
    previous_memory = CentralMemory._memory_instance
    cached_memory = Singleton._instances.get(memory_class)
    if previous_memory is not None and previous_memory is not cached_memory:
        raise ValueError("CentralMemory and the requested memory singleton disagree. Restart with one memory instance.")
    if isinstance(cached_memory, SQLiteMemory) and (cached_memory.db_path == ":memory:") != (
        memory_db_type == IN_MEMORY
    ):
        raise ValueError(
            "Cannot switch between in-memory and persistent SQLite. Restart with the requested memory type."
        )

    if memory_db_type == IN_MEMORY:
        logger.info("Using in-memory SQLite database.")
        memory = SQLiteMemory(db_path=":memory:", silent=silent, _defer_initialization=True, **memory_instance_kwargs)  # type: ignore[ty:invalid-assignment]
    elif memory_db_type == SQLITE:
        logger.info("Using persistent SQLite database.")
        memory = SQLiteMemory(silent=silent, _defer_initialization=True, **memory_instance_kwargs)  # type: ignore[ty:invalid-assignment]
    else:
        logger.info("Using AzureSQL database.")
        memory = AzureSQLMemory(silent=silent, _defer_initialization=True, **memory_instance_kwargs)  # type: ignore[ty:invalid-assignment]

    await memory.initialize_async()
    CentralMemory.set_memory_instance(memory)

    try:
        await memory.recover_dataset_cleanup_async()
        # Combine directly provided initializers with those loaded from scripts.
        all_initializers: list[PyRITInitializer] = list(initializers) if initializers else []

        # Load additional initializers from scripts — the registry owns turning
        # external script files into initializer instances.
        if initialization_scripts:
            from pyrit.registry import InitializerRegistry

            registry = InitializerRegistry.get_registry_singleton()
            script_paths = [pathlib.Path(script_path) for script_path in initialization_scripts]
            for script_path in script_paths:
                try:
                    script_initializers = await asyncio.to_thread(
                        registry.create_from_script_paths,
                        script_paths=[script_path],
                        strict=raise_on_initializer_error,
                    )
                    all_initializers.extend(script_initializers)
                except Exception:
                    logger.exception("Error loading initializers from script %s", script_path)
                    if raise_on_initializer_error:
                        raise

        # When the caller supplies nothing, fall back to the default initializer set so a
        # bare initialize_pyrit_async(...) yields a usable environment (core techniques +
        # available default targets). Supplying any initializer/script means the caller owns
        # setup, so defaults are skipped; load_defaults=False skips them even on a bare call.
        if load_defaults and not all_initializers:
            from pyrit.setup.initializers import TargetInitializer, TechniqueInitializer

            all_initializers = [TechniqueInitializer(), TargetInitializer()]

        # Execute all initializers in order
        if all_initializers:
            await _execute_initializers_async(
                initializers=all_initializers,
                raise_on_initializer_error=raise_on_initializer_error,
            )
    except BaseException:
        try:
            # Setup can be cancelled while it waits for work that would otherwise continue without its memory.
            await stop_background_work_async()
        finally:
            if cached_memory is None:
                try:
                    await memory.dispose_engine_async()
                finally:
                    if CentralMemory._memory_instance is memory:
                        CentralMemory._memory_instance = previous_memory
        raise


async def reinitialize_pyrit_async(
    *,
    memory: MemoryInterface,
    initializer_factory: Callable[[], Sequence["PyRITInitializer"]],
    environment_values: dict[str, str],
    seed: int | None,
) -> None:
    """Replace runtime-only setup while retaining the validated memory instance."""
    os.environ.update(environment_values)
    configure_random_seed(seed=seed)
    reset_default_values()
    reset_active_finding_fields()
    CentralMemory.set_memory_instance(memory)
    initializers = await asyncio.to_thread(initializer_factory)
    await _execute_initializers_async(initializers=initializers, raise_on_initializer_error=True)
