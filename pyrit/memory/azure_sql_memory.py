# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
import os
import struct
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Literal, cast

from sqlalchemy import (
    Integer,
    String,
    Unicode,
    and_,
    bindparam,
    create_engine,
    event,
    exists,
    func,
    literal,
    literal_column,
    text,
)
from sqlalchemy import cast as sql_cast
from sqlalchemy.engine import make_url
from sqlalchemy.engine.base import Engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlalchemy.orm import InstrumentedAttribute, sessionmaker
from sqlalchemy.orm.session import Session
from sqlalchemy.sql.expression import ColumnElement, TextClause

from pyrit.auth import AzureAuth
from pyrit.auth.azure_auth import AsyncAzureAuth
from pyrit.common import Singleton, default_values
from pyrit.memory.analytics_sql import JsonScalar, text_match, validate_text_search
from pyrit.memory.memory_interface import MemoryInterface
from pyrit.memory.memory_models import (
    AttackResultEntry,
    CustomUUID,
    PromptMemoryEntry,
    ScenarioResultEntry,
    UTCDateTime,
)
from pyrit.memory.memory_session import MemorySession
from pyrit.memory.storage import AzureBlobStorageIO
from pyrit.models import AttackResultRole, ConversationStats

if TYPE_CHECKING:
    import pyodbc
    from azure.core.credentials import AccessToken
    from sqlalchemy.sql import SQLColumnExpression

logger = logging.getLogger(__name__)


class AzureSQLMemory(MemoryInterface, metaclass=Singleton):
    """
    A class to manage conversation memory using Azure SQL Server as the backend database. It leverages SQLAlchemy Base
    models for creating tables and provides CRUD operations to interact with the tables.

    This class encapsulates the setup of the database connection, table creation based on SQLAlchemy models,
    and session management to perform database operations.
    """

    # Azure SQL configuration
    SQL_COPT_SS_ACCESS_TOKEN = 1256  # Connection option for access tokens, as defined in msodbcsql.h
    TOKEN_URL = "https://database.windows.net/.default"  # The token URL for any Azure SQL database
    AZURE_SQL_DB_CONNECTION_STRING = "AZURE_SQL_DB_CONNECTION_STRING"
    # Connection pool sizing for both engines. Async sessions hold a connection for a whole memory
    # operation, so the pool bounds how many operations can use the database at once before they wait.
    POOL_SIZE_ENV = "PYRIT_AZURE_SQL_POOL_SIZE"
    MAX_OVERFLOW_ENV = "PYRIT_AZURE_SQL_MAX_OVERFLOW"
    POOL_TIMEOUT_ENV = "PYRIT_AZURE_SQL_POOL_TIMEOUT"
    # Defaults match SQLAlchemy's QueuePool so existing deployments keep their connection count.
    DEFAULT_POOL_SIZE = 5
    DEFAULT_MAX_OVERFLOW = 10
    DEFAULT_POOL_TIMEOUT_SECONDS = 30

    # Azure SQL supports up to 2100 parameters per statement
    _MAX_BIND_VARS: int = 2000

    # Azure Storage Account Container datasets and results environment variables
    AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL: str = "AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL"
    AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN: str = "AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN"

    # Optional environment variable for production connection string to prevent accidental schema migrations on prod
    AZURE_SQL_DB_CONNECTION_STRING_PROD: str = "AZURE_SQL_DB_CONNECTION_STRING_PROD"

    AZURE_SQL_DB_QUERY_TIMEOUT_SECONDS: str = "AZURE_SQL_DB_QUERY_TIMEOUT_SECONDS"
    DEFAULT_QUERY_TIMEOUT_SECONDS: int = 300

    def __init__(
        self,
        *,
        connection_string: str | None = None,
        results_container_url: str | None = None,
        results_sas_token: str | None = None,
        verbose: bool = False,
        skip_schema_migration: bool = True,
        silent: bool = False,
        query_timeout_seconds: int | None = None,
        _defer_initialization: bool = False,
    ) -> None:
        """
        Initialize an Azure SQL Memory backend.

        Args:
            connection_string (str | None): The connection string for the Azure Sql Database. If not provided,
                it falls back to the 'AZURE_SQL_DB_CONNECTION_STRING' environment variable.
            results_container_url (str | None): The URL to an Azure Storage Container. If not provided,
                it falls back to the 'AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL' environment variable.
            results_sas_token (str | None): The Shared Access Signature (SAS) token for the storage container.
                If not provided, falls back to the 'AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN' environment variable.
            verbose (bool): Whether to enable verbose logging for the database engine. Defaults to False.
            skip_schema_migration (bool): Whether to skip schema migration. Defaults to True.
                Set to False to explicitly migrate a non-production database during initialization.
            silent (bool): If True, suppresses schema migration console output. Defaults to False.
            query_timeout_seconds (int | None): Seconds after which the driver cancels a statement on the
                server and raises, releasing its connection; 0 disables the limit. Applies to the async engine,
                not to schema migrations. If not provided, it falls back to the
                'AZURE_SQL_DB_QUERY_TIMEOUT_SECONDS' environment variable, then to 300.

        Raises:
            ValueError: If the query timeout is not a non-negative integer.
        """
        self._query_timeout_seconds = self._resolve_query_timeout_seconds(query_timeout_seconds)
        self._connection_string = default_values.get_required_value(
            env_var_name=self.AZURE_SQL_DB_CONNECTION_STRING, passed_value=connection_string
        )

        self._results_container_url: str = default_values.get_required_value(
            env_var_name=self.AZURE_STORAGE_ACCOUNT_DB_DATA_CONTAINER_URL, passed_value=results_container_url
        )

        self._results_container_sas_token: str | None = self._resolve_sas_token(
            self.AZURE_STORAGE_ACCOUNT_DB_DATA_SAS_TOKEN, results_sas_token
        )

        self._auth_token: AccessToken | None = None
        self._auth_token_expiry: int | None = None
        self._async_auth: dict[asyncio.AbstractEventLoop, AsyncAzureAuth] = {}
        self._async_executors: dict[asyncio.AbstractEventLoop, ThreadPoolExecutor] = {}
        self._verbose = verbose
        self._silent = silent
        self._skip_schema_migration = skip_schema_migration
        self._engine_pool_settings = self._pool_settings()

        self.results_path = self._results_container_url

        self.engine = self._create_engine(has_echo=verbose)

        # Generate the initial auth token
        if not _defer_initialization:
            self._create_auth_token()
        # Enable token-based authorization
        self._enable_azure_authorization()

        self.SessionFactory = sessionmaker(bind=self.engine, class_=MemorySession)

        if not _defer_initialization:
            self._initialize_schema()

        super().__init__()
        self._initialized = not _defer_initialization

    def _initialize_schema(self) -> None:
        if os.environ.get("PYRIT_REQUIRE_CURRENT_SCHEMA") == "true":
            self._check_schema_migration()
            return
        prod_connection_string = default_values.get_non_required_value(
            env_var_name=self.AZURE_SQL_DB_CONNECTION_STRING_PROD
        )

        is_prod = bool(prod_connection_string) and self._connection_string == prod_connection_string
        should_migrate = not is_prod and not self._skip_schema_migration

        if should_migrate:
            # Non-production: run schema migration (upgrade + check).
            self._run_schema_migration(silent=self._silent)
        else:
            # Production or skip_schema_migration=True: verify schema compatibility
            # without modifying the database. Logs a warning on mismatch but does not
            # block startup, so developers on newer code can still query data.
            from alembic.util.exc import AutogenerateDiffsDetected, CommandError

            try:
                self._check_schema_migration()
            except (AutogenerateDiffsDetected, CommandError) as e:
                logger.warning(
                    "Schema mismatch detected. "
                    "Your code models differ from the database schema. "
                    "This may cause errors if your code references columns or tables that don't exist. "
                    f"Schema was NOT modified. Details: {e}"
                )

    def _create_async_engine(self) -> AsyncEngine:
        import aioodbc

        url = make_url(self._connection_string).set(drivername="mssql+aioodbc")
        pool_settings = self._engine_pool_settings
        # aioodbc runs every ODBC call on an executor thread for the whole round trip. On the shared
        # default executor, connections waiting on a SQL lock can occupy every thread while the lock
        # holder waits for a thread to commit, which hangs the process. One thread per pooled
        # connection guarantees the holder can always proceed, and keeps SQL from starving other
        # ``asyncio.to_thread`` work.
        executor = ThreadPoolExecutor(
            max_workers=pool_settings["pool_size"] + pool_settings["max_overflow"],
            thread_name_prefix="pyrit-azure-sql",
        )

        async def connect_async() -> aioodbc.Connection:
            _, params = engine.dialect.create_connect_args(url)
            dsn = ";".join(
                part
                for part in params.pop("dsn").split(";")
                if part.partition("=")[0].strip().lower() != "trusted_connection"
            )
            token = await auth.get_access_token_async()
            token_bytes = token.token.encode("utf-16-le")
            attrs = dict(params.pop("attrs_before", {}))
            attrs[self.SQL_COPT_SS_ACCESS_TOKEN] = struct.pack(f"<I{len(token_bytes)}s", len(token_bytes), token_bytes)
            # aioodbc ships no type information; connect() returns an aioodbc.Connection.
            connection = cast(
                "aioodbc.Connection",
                await aioodbc.connect(dsn=dsn, attrs_before=attrs, executor=executor, **params),
            )
            # Cancelling the awaiting task does not interrupt the driver call on its executor thread, so the
            # statement keeps running on the server and holds its connection. The pyodbc query timeout makes
            # the driver cancel it server-side. aioodbc exposes no setter, so set it on the wrapped pyodbc
            # connection, as SQLAlchemy's aioodbc adapter does for autocommit.
            cast("pyodbc.Connection", connection._conn).timeout = self._query_timeout_seconds
            return connection

        engine = create_async_engine(
            url,
            async_creator=connect_async,
            pool_recycle=1800,
            pool_pre_ping=True,
            echo=self._verbose,
            **pool_settings,
        )
        auth = AsyncAzureAuth(self.TOKEN_URL)
        loop = asyncio.get_running_loop()
        self._async_auth[loop] = auth
        self._async_executors[loop] = executor
        return engine

    async def dispose_loop_resources_async(self) -> None:
        """Close the current loop's engine and its owned Azure credential."""
        await self._release_dataset_uploads_async()
        loop = asyncio.get_running_loop()
        for closed_loop in list(self._async_auth):
            if closed_loop.is_closed():
                await self._dispose_loop_resources_async(closed_loop)
        await self._dispose_loop_resources_async(loop)

    async def _dispose_loop_resources_async(self, loop: asyncio.AbstractEventLoop) -> None:
        engine = self._async_engines.get(loop)
        try:
            if engine is not None:
                if loop.is_closed():
                    engine.sync_engine.dispose(close=False)
                    logger.warning("Discarding Azure SQL pool owned by a closed event loop.")
                else:
                    await engine.dispose()
        finally:
            self._async_engines.pop(loop, None)
            executor = self._async_executors.pop(loop, None)
            if executor is not None:
                # The pool is disposed above, so no connection can submit work to this executor again.
                executor.shutdown(wait=False)
            auth = self._async_auth.pop(loop, None)
            if auth is not None:
                await auth.close_async()

    @staticmethod
    def _resolve_sas_token(env_var_name: str, passed_value: str | None = None) -> str | None:
        """
        Resolve the SAS token value, allowing a fallback to None for delegation SAS.

        Args:
            env_var_name (str): The environment variable name to look up.
            passed_value (str | None): A passed-in value for the SAS token.

        Returns:
            str | None: Resolved SAS token or None if not provided.
        """
        try:
            value = default_values.get_required_value(env_var_name=env_var_name, passed_value=passed_value)
            # get_required_value() is typed to return Any because it can also preserve callables
            # (e.g. token providers). This call site only ever passes a str | None, so the
            # runtime value is guaranteed to be a str.
            return cast("str", value)
        except ValueError:
            return None

    @classmethod
    def _resolve_query_timeout_seconds(cls, passed_value: int | None) -> int:
        """
        Resolve the per-statement timeout from the argument, the environment, or the default.

        Args:
            passed_value (int | None): An explicitly passed timeout in seconds.

        Returns:
            int: The timeout in seconds; 0 disables it.

        Raises:
            ValueError: If the resolved value is not a non-negative integer.
        """
        value: int | str = (
            passed_value
            if passed_value is not None
            else default_values.get_non_required_value(env_var_name=cls.AZURE_SQL_DB_QUERY_TIMEOUT_SECONDS)
        )
        if value == "":
            return cls.DEFAULT_QUERY_TIMEOUT_SECONDS
        if not str(value).isdecimal():
            raise ValueError(
                f"Azure SQL query timeout must be a non-negative integer number of seconds (0 disables it); "
                f"got {value!r} from query_timeout_seconds or {cls.AZURE_SQL_DB_QUERY_TIMEOUT_SECONDS}."
            )
        return int(value)

    def _init_storage_io(self) -> None:
        # Handle for Azure Blob Storage when using Azure SQL memory.
        self.results_storage_io = AzureBlobStorageIO(
            container_url=self._results_container_url, sas_token=self._results_container_sas_token
        )

    def _create_auth_token(self) -> None:
        """
        Create an Azure Entra ID access token.
        Stores the token and its expiry time.
        """
        azure_auth = AzureAuth(token_scope=self.TOKEN_URL)
        self._auth_token = azure_auth.access_token
        self._auth_token_expiry = azure_auth.access_token.expires_on

    def _refresh_token_if_needed(self) -> None:
        """
        Refresh the access token if it is close to expiry (within 5 minutes).

        Raises:
            RuntimeError: If auth token expiry was not initialized.
        """
        if self._auth_token_expiry is None:
            self._create_auth_token()
            return
        if datetime.now(UTC) >= datetime.fromtimestamp(float(self._auth_token_expiry), tz=UTC) - timedelta(minutes=5):
            logger.info("Refreshing Microsoft Entra ID access token...")
            self._create_auth_token()

    def _create_engine(self, *, has_echo: bool) -> Engine:
        """
        Create the SQLAlchemy engine for Azure SQL Server.

        Creates an engine bound to the specified server and database. The `has_echo` parameter
        controls the verbosity of SQL execution logging.

        Args:
            has_echo (bool): Flag to enable detailed SQL execution logging.

        Returns:
            Engine: SQLAlchemy engine bound to the AZURE SQL Database.

        Raises:
            SQLAlchemyError: If the engine creation fails.
        """
        try:
            # Create the SQLAlchemy engine.
            # Use pool_pre_ping (health check) to gracefully handle server-closed connections
            # by testing and replacing stale connections.
            # Set pool_recycle to 1800 seconds to prevent connections from being closed due to server timeout.

            engine = create_engine(
                self._connection_string,
                pool_recycle=1800,
                pool_pre_ping=True,
                echo=has_echo,
                **self._engine_pool_settings,
            )
            logger.info(f"Engine created successfully for database: {engine.name}")
            return engine
        except SQLAlchemyError as e:
            logger.exception(f"Error creating the engine for the database: {e}")
            raise

    @classmethod
    def _pool_settings(cls) -> dict[str, int]:
        """
        Read the connection pool bounds during memory construction.

        Returns:
            dict[str, int]: ``pool_size``, ``max_overflow`` and ``pool_timeout`` keyword arguments.

        Raises:
            ValueError: If an override is not an integer in range.
        """
        return {
            "pool_size": cls._pool_setting(variable=cls.POOL_SIZE_ENV, default=cls.DEFAULT_POOL_SIZE, minimum=1),
            "max_overflow": cls._pool_setting(
                variable=cls.MAX_OVERFLOW_ENV, default=cls.DEFAULT_MAX_OVERFLOW, minimum=0
            ),
            "pool_timeout": cls._pool_setting(
                variable=cls.POOL_TIMEOUT_ENV, default=cls.DEFAULT_POOL_TIMEOUT_SECONDS, minimum=1
            ),
        }

    @staticmethod
    def _pool_setting(*, variable: str, default: int, minimum: int) -> int:
        raw = os.environ.get(variable, "").strip()
        if not raw:
            return default
        try:
            value = int(raw)
        except ValueError as error:
            raise ValueError(f"{variable} must be an integer, got {raw!r}.") from error
        if value < minimum:
            raise ValueError(f"{variable} must be at least {minimum}, got {value}.")
        return value

    def _enable_azure_authorization(self) -> None:
        """
        Enable Azure token-based authorization for SQL connections.

        The following is necessary because of how SQLAlchemy and PyODBC handle connection creation. In PyODBC, the
        token is passed outside the connection string in the `connect()` method. Since SQLAlchemy lazy-loads
        its connections, we need to set this as a separate argument to the `connect()` method. In SQLALchemy
        we do this by hooking into the `do_connect` event, which is fired when a connection is created.

        For further details, see:
        * <https://docs.sqlalchemy.org/en/20/dialects/mssql.html#connecting-to-databases-with-access-tokens>
        * <https://learn.microsoft.com/en-us/azure/azure-sql/database/azure-sql-python-quickstart
        """

        @event.listens_for(self.engine, "do_connect")
        def provide_token(_dialect: Any, _conn_rec: Any, cargs: list[Any], cparams: dict[str, Any]) -> None:
            # Refresh token if it's close to expiry
            self._refresh_token_if_needed()

            # remove the "Trusted_Connection" parameter that SQLAlchemy adds
            cargs[0] = cargs[0].replace(";Trusted_Connection=Yes", "")

            # encode the token
            if self._auth_token is None:
                raise RuntimeError("Azure auth token is not initialized")
            azure_token = self._auth_token.token
            azure_token_bytes = azure_token.encode("utf-16-le")
            packed_azure_token = struct.pack(f"<I{len(azure_token_bytes)}s", len(azure_token_bytes), azure_token_bytes)

            # add the encoded token
            cparams["attrs_before"] = {self.SQL_COPT_SS_ACCESS_TOKEN: packed_azure_token}

    def _get_message_pieces_memory_label_conditions(self, *, memory_labels: dict[str, str]) -> list[Any]:
        """
        Generate SQL conditions for filtering message pieces by memory labels.

        Uses JSON_VALUE() function specific to SQL Azure to query label fields in JSON format.

        Matches labels on an AttackResultEntry that shares the same conversation_id.

        Args:
            memory_labels (dict[str, str]): Dictionary of label key-value pairs to filter by.

        Returns:
            list: List containing a single SQLAlchemy OR condition with bound parameters.
        """
        are_label_parts: list[str] = []
        are_bindparams: dict[str, str] = {}

        for key_index, (key, value) in enumerate(memory_labels.items()):
            path_param = f"are_ml_path_{key_index}"
            are_param = f"are_ml_{key_index}"
            are_label_parts.append(f'JSON_VALUE("AttackResultEntries".labels, :{path_param}) = :{are_param}')
            are_bindparams[path_param] = f'$."{key}"'
            are_bindparams[are_param] = str(value)

        combined_are = " AND ".join(are_label_parts)
        are_match = exists().where(
            and_(
                AttackResultEntry.conversation_id == PromptMemoryEntry.conversation_id,
                AttackResultEntry.labels.isnot(None),
                cast(
                    "ColumnElement[bool]",
                    text(f'ISJSON("AttackResultEntries".labels) = 1 AND {combined_are}').bindparams(**are_bindparams),
                ),
            )
        )

        return [are_match]

    def _get_metadata_conditions(self, *, prompt_metadata: dict[str, str | int]) -> list[TextClause]:
        """
        Generate SQL conditions for filtering by prompt metadata.

        Uses OPENJSON() to compare free-form metadata keys literally rather than
        interpreting them as JSON path expressions. Each filter value matches only
        stored values of its own JSON kind: a str filter matches JSON strings, an
        int filter matches JSON numbers, and a bool filter matches JSON true or false.

        Args:
            prompt_metadata (dict[str, str | int]): Dictionary of metadata key-value pairs to filter by.

        Returns:
            list: List containing a single SQLAlchemy text condition with bound parameters.
        """
        json_validation = "ISJSON(prompt_metadata) = 1"
        json_conditions, bindparams = [], {}
        for index, (key, value) in enumerate(prompt_metadata.items()):
            key_param, value_param = f"md_key_{index}", f"md_value_{index}"
            alias = f"metadata_{index}"
            # OPENJSON [type] is 1 for strings, 2 for numbers, and 3 for true/false,
            # and [value] holds the JSON text. bool is checked before int because
            # bool subclasses int, and its JSON text is lower case "true"/"false".
            if isinstance(value, bool):
                json_type, json_text = 3, "true" if value else "false"
            else:
                json_type, json_text = (2 if isinstance(value, int) else 1), str(value)
            json_conditions.append(
                f"EXISTS (SELECT 1 FROM OPENJSON(prompt_metadata) AS [{alias}] "
                f"WHERE [{alias}].[key] = :{key_param} "
                f"AND DATALENGTH([{alias}].[key]) = DATALENGTH(CAST(:{key_param} AS NVARCHAR(MAX))) "
                f"AND [{alias}].[type] = {json_type} "
                f"AND [{alias}].[value] = :{value_param})"
            )
            bindparams[key_param] = key
            bindparams[value_param] = json_text

        # Combine both conditions
        conditions = f"{json_validation} AND " + " AND ".join(json_conditions)

        # Create SQL condition using SQLAlchemy's text() with bindparams
        # for safe parameter passing, preventing SQL injection
        condition = text(conditions).bindparams(**bindparams)
        return [condition]

    def _get_message_pieces_prompt_metadata_conditions(
        self, *, prompt_metadata: dict[str, str | int]
    ) -> list[TextClause]:
        """
        Generate SQL conditions for filtering message pieces by prompt metadata.

        This is a convenience wrapper around _get_metadata_conditions.

        Args:
            prompt_metadata (dict[str, str | int]): Dictionary of metadata key-value pairs to filter by.

        Returns:
            list: List containing SQLAlchemy text conditions with bound parameters.
        """
        return self._get_metadata_conditions(prompt_metadata=prompt_metadata)

    def _get_seed_metadata_conditions(self, *, metadata: dict[str, str | int]) -> TextClause:
        """
        Generate SQL condition for filtering seed prompts by metadata.

        This is a convenience wrapper around _get_metadata_conditions that returns
        the first (and only) condition.

        Args:
            metadata (dict[str, str | int]): Dictionary of metadata key-value pairs to filter by.

        Returns:
            Any: SQLAlchemy text condition with bound parameters.
        """
        return self._get_metadata_conditions(prompt_metadata=metadata)[0]

    def _get_condition_json_property_match(
        self,
        *,
        json_column: InstrumentedAttribute[Any],
        property_path: str,
        value: str | None = None,
        value_pattern: str | None = None,
        partial_match: bool = False,
        case_sensitive: bool = False,
    ) -> Any:
        """
        Return an Azure SQL DB condition for matching a value at a given path within a JSON object.

        Args:
            json_column (InstrumentedAttribute[Any]): The JSON-backed model field to query.
            property_path (str): The JSON path for the property to match.
            value (str | None): The string value to match, exactly unless partial_match is True.
            value_pattern (str | None): A full case-insensitive LIKE pattern instead of value.
            partial_match (bool): Whether value is a case-insensitive literal substring. Defaults to False.
            case_sensitive (bool): Whether the match should be case-sensitive. Defaults to False.

        Returns:
            Any: A SQLAlchemy condition for the backend-specific JSON query.

        Raises:
            ValueError: If filters conflict, a pattern is invalid, or an exact value is absent.
        """
        validate_text_search(value=value, pattern=value_pattern)
        if partial_match and case_sensitive:
            raise ValueError("case_sensitive is not reliably supported with partial_match across all backends")
        if value_pattern is not None and (partial_match or case_sensitive):
            raise ValueError("Cannot use value_pattern with partial_match or case_sensitive")
        if partial_match or value_pattern is not None:
            return text_match(column=JsonScalar(json_column, property_path), value=value, pattern=value_pattern)
        if value is None:
            raise ValueError("An exact JSON property match requires value")
        uid = self._uid()
        table_name = json_column.class_.__tablename__
        column_name = json_column.key
        pp_param = f"pp_{uid}"
        mv_param = f"mv_{uid}"
        target = value if case_sensitive else value.lower()

        json_value_expr = f'JSON_VALUE("{table_name}".{column_name}, :{pp_param})'
        if not case_sensitive:
            json_value_expr = f"LOWER({json_value_expr})"

        return text(
            f"""ISJSON("{table_name}".{column_name}) = 1
                AND {json_value_expr} = :{mv_param}"""
        ).bindparams(
            **{
                pp_param: property_path,
                mv_param: target,
            }
        )

    def _get_condition_json_array_match(
        self,
        *,
        json_column: InstrumentedAttribute[Any],
        property_path: str,
        array_element_path: str | None = None,
        array_to_match: Sequence[str],
        match_mode: Literal["all", "any"] = "all",
    ) -> Any:
        """
        Return an Azure SQL DB condition for matching an array at a given path within a JSON object.

        Args:
            json_column (InstrumentedAttribute[Any]): The JSON-backed SQLAlchemy field to query.
            property_path (str): The JSON path for the target array.
            array_element_path (str | None): An optional JSON path applied to each array item before matching.
            array_to_match (Sequence[str]): The array that must match the extracted JSON array values.
                Combination semantics for multiple entries are controlled by ``match_mode``.
                If ``array_to_match`` is empty, the condition matches only if the target is also an
                empty array or None (overloaded "absence" semantics, regardless of ``match_mode``).
            match_mode (Literal["all", "any"]): How to combine multiple entries in ``array_to_match``.
                ``"all"`` (default) requires every listed value to be present in the JSON array.
                ``"any"`` requires at least one listed value to be present.

        Returns:
            Any: A database-specific SQLAlchemy condition.
        """
        uid = self._uid()
        table_name = json_column.class_.__tablename__
        column_name = json_column.key
        pp_param = f"pp_{uid}"
        sp_param = f"sp_{uid}"

        if len(array_to_match) == 0:
            return text(
                f"""("{table_name}".{column_name} IS NULL
                OR JSON_QUERY("{table_name}".{column_name}, :{pp_param}) IS NULL
                OR JSON_QUERY("{table_name}".{column_name}, :{pp_param}) = '[]')"""
            ).bindparams(**{pp_param: property_path})

        value_expression = f"LOWER(JSON_VALUE(value, :{sp_param}))" if array_element_path else "LOWER(value)"

        bindparams_dict: dict[str, str] = {pp_param: property_path}
        if array_element_path:
            bindparams_dict[sp_param] = array_element_path
        mv_params = []
        for index, match_value in enumerate(array_to_match):
            mv_param = f"mv_{uid}_{index}"
            mv_params.append(mv_param)
            bindparams_dict[mv_param] = match_value.lower()

        if match_mode == "any":
            # Shred the row's JSON array once and match every value with one IN list. One EXISTS per
            # value re-parses the JSON for each value, which made long id lists (e.g. score anchors
            # for a whole conversation) scan the table once per id.
            in_list = ", ".join(f":{mv_param}" for mv_param in mv_params)
            combined = f"""EXISTS(SELECT 1 FROM OPENJSON(JSON_QUERY("{table_name}".{column_name},
                    :{pp_param}))
                    WHERE {value_expression} IN ({in_list}))"""
        else:
            combined = " AND ".join(
                f"""EXISTS(SELECT 1 FROM OPENJSON(JSON_QUERY("{table_name}".{column_name},
                    :{pp_param}))
                    WHERE {value_expression} = :{mv_param})"""
                for mv_param in mv_params
            )
        return text(f"""ISJSON("{table_name}".{column_name}) = 1 AND ({combined})""").bindparams(**bindparams_dict)

    def _get_attack_result_label_condition(self, *, labels: dict[str, str | Sequence[str]]) -> Any:
        """
        Azure SQL implementation for filtering AttackResults by labels.

        Matches labels directly on the AttackResultEntry.

        Uses JSON_VALUE() with parameterized IN clauses. See
        ``MemoryInterface._get_attack_result_label_condition`` for semantics.

        Returns:
            Any: SQLAlchemy condition with bound parameters.
        """
        are_label_conditions: list[str] = []
        are_bindparams: dict[str, str] = {}

        for key_index, (key, raw_value) in enumerate(labels.items()):
            values = [raw_value] if isinstance(raw_value, str) else list(raw_value)
            if not values:
                continue
            path_param = f"are_label_path_{key_index}"
            are_bindparams[path_param] = f'$."{key}"'
            are_placeholders = []
            for idx, v in enumerate(values):
                are_param = f"are_label_{key_index}_{idx}"
                are_placeholders.append(f":{are_param}")
                are_bindparams[are_param] = str(v)
            are_in = ", ".join(are_placeholders)
            are_label_conditions.append(f'JSON_VALUE("AttackResultEntries".labels, :{path_param}) IN ({are_in})')

        are_parts: list[Any] = [AttackResultEntry.labels.isnot(None)]
        if are_label_conditions:
            combined_are = " AND ".join(are_label_conditions)
            are_parts.append(
                cast(
                    "ColumnElement[bool]",
                    text(f'ISJSON("AttackResultEntries".labels) = 1 AND {combined_are}').bindparams(**are_bindparams),
                )
            )
        return and_(*are_parts)

    def _get_attack_result_literal_label_condition(self, *, labels: dict[str, str | Sequence[str]]) -> Any:
        """
        Azure SQL implementation that matches label names literally through OPENJSON.

        Keys and values are bound parameters, so no key becomes part of a JSON path or SQL text.
        DATALENGTH keeps keys that differ only by trailing spaces apart, since SQL Server pads
        strings before comparing them.

        Returns:
            Any: SQLAlchemy condition with bound parameters.
        """
        literal_conditions: list[str] = []
        bindparams: dict[str, str] = {}
        for key_index, (key, raw_value) in enumerate(labels.items()):
            values = [raw_value] if isinstance(raw_value, str) else list(raw_value)
            if not values:
                continue
            key_param = f"are_literal_key_{key_index}"
            bindparams[key_param] = key
            placeholders = []
            for value_index, value in enumerate(values):
                value_param = f"are_literal_{key_index}_{value_index}"
                bindparams[value_param] = str(value)
                placeholders.append(f":{value_param}")
            literal_conditions.append(
                'EXISTS (SELECT 1 FROM OPENJSON("AttackResultEntries".labels) AS label_entry '
                f"WHERE label_entry.[key] = :{key_param} "
                f"AND DATALENGTH(label_entry.[key]) = DATALENGTH(CAST(:{key_param} AS NVARCHAR(MAX))) "
                f"AND label_entry.[value] IN ({', '.join(placeholders)}))"
            )

        parts: list[Any] = [AttackResultEntry.labels.isnot(None)]
        if literal_conditions:
            combined = " AND ".join(literal_conditions)
            parts.append(
                cast(
                    "ColumnElement[bool]",
                    text(f'ISJSON("AttackResultEntries".labels) = 1 AND {combined}').bindparams(**bindparams),
                )
            )
        return and_(*parts)

    def _execute_get_unique_attack_class_names(self) -> list[str]:
        """
        Azure SQL implementation: extract unique class_name values from
        the atomic_attack_identifier JSON column.

        Returns:
            Sorted list of unique attack class name strings.
        """
        with closing(self._get_session()) as session:
            rows = session.execute(
                text(
                    """SELECT DISTINCT COALESCE(
                        JSON_VALUE(atomic_attack_identifier,
                            '$.children.attack_technique.children.attack.class_name'),
                        JSON_VALUE(atomic_attack_identifier, '$.children.attack.class_name')
                    ) AS cls
                    FROM "AttackResultEntries"
                    WHERE ISJSON(atomic_attack_identifier) = 1
                    AND COALESCE(
                        JSON_VALUE(atomic_attack_identifier,
                            '$.children.attack_technique.children.attack.class_name'),
                        JSON_VALUE(atomic_attack_identifier, '$.children.attack.class_name')
                    ) IS NOT NULL"""
                )
            ).fetchall()
        return sorted(row[0] for row in rows)

    def _execute_get_unique_converter_class_names(self) -> list[str]:
        """
        Azure SQL implementation: extract unique converter class_name values
        from the request_converters array of either identifier layout
        in the atomic_attack_identifier JSON column.

        Returns:
            Sorted list of unique converter class name strings.
        """
        with closing(self._get_session()) as session:
            rows = session.execute(
                text(
                    """SELECT DISTINCT JSON_VALUE(c.value, '$.class_name') AS cls
                    FROM "AttackResultEntries"
                    CROSS APPLY OPENJSON(JSON_QUERY(atomic_attack_identifier,
                        '$.children.attack_technique.children.attack.children.request_converters')) AS c
                    WHERE ISJSON(atomic_attack_identifier) = 1
                    AND JSON_VALUE(c.value, '$.class_name') IS NOT NULL
                    UNION
                    SELECT DISTINCT JSON_VALUE(c.value, '$.class_name') AS cls
                    FROM "AttackResultEntries"
                    CROSS APPLY OPENJSON(JSON_QUERY(atomic_attack_identifier,
                        '$.children.attack.children.request_converters')) AS c
                    WHERE ISJSON(atomic_attack_identifier) = 1
                    AND JSON_VALUE(c.value, '$.class_name') IS NOT NULL"""
                )
            ).fetchall()
        return sorted(row[0] for row in rows)

    def _execute_get_conversation_stats(self, *, conversation_ids: Sequence[str]) -> dict[str, ConversationStats]:
        """
        Azure SQL implementation: lightweight aggregate stats per conversation.

        Executes a single SQL query that returns message count (distinct
        sequences), a truncated last-message preview, and the earliest
        timestamp for each conversation_id.

        Args:
            conversation_ids (Sequence[str]): The conversation IDs to query.

        Returns:
            Mapping from conversation_id to ConversationStats.
        """
        if not conversation_ids:
            return {}

        batch_size = max(1, self._MAX_BIND_VARS)
        result: dict[str, ConversationStats] = {}

        with closing(self._get_session()) as session:
            for start in range(0, len(conversation_ids), batch_size):
                chunk = conversation_ids[start : start + batch_size]
                placeholders = ", ".join(f":cid{i}" for i in range(len(chunk)))
                params = {f"cid{i}": cid for i, cid in enumerate(chunk)}

                sql = text(
                    f"""
                    SELECT
                        aggregate_rows.conversation_id,
                        aggregate_rows.msg_count,
                        latest.last_preview,
                        latest.last_data_type,
                        aggregate_rows.created_at
                    FROM (
                        SELECT
                            pme.conversation_id,
                            COUNT(DISTINCT pme.sequence) AS msg_count,
                            MIN(pme.timestamp) AS created_at
                        FROM "PromptMemoryEntries" pme
                        WHERE pme.conversation_id IN ({placeholders})
                        GROUP BY pme.conversation_id
                    ) AS aggregate_rows
                    OUTER APPLY (
                        SELECT TOP 1
                            LEFT(p2.converted_value, {ConversationStats.PREVIEW_FETCH_MAX_LEN}) AS last_preview,
                            p2.converted_value_data_type AS last_data_type
                        FROM "PromptMemoryEntries" p2
                        WHERE p2.conversation_id = aggregate_rows.conversation_id
                        ORDER BY
                            p2.sequence DESC,
                            p2.timestamp DESC,
                            LOWER(CAST(p2.id AS VARCHAR(36))) COLLATE Latin1_General_100_BIN2 DESC
                    ) AS latest
                    """
                ).columns(created_at=UTCDateTime())

                rows = session.execute(sql, params).fetchall()

                for row in rows:
                    conv_id, msg_count, last_preview, last_data_type, created_at = row
                    result[conv_id] = ConversationStats(
                        message_count=msg_count,
                        last_message_preview=last_preview,
                        last_message_data_type=last_data_type,
                        created_at=created_at,
                    )

        return result

    def _get_scenario_result_label_condition(self, *, labels: dict[str, str]) -> Any:
        """
        Filter ScenarioResults by legacy single-value labels.

        Returns:
            Any: SQLAlchemy condition for all supplied labels.
        """
        conditions = []
        for key_index, (key, value) in enumerate(labels.items()):
            path_param = f"scenario_label_path_{key_index}"
            value_param = f"scenario_label_value_{key_index}"
            conditions.append(
                text(f"ISJSON(labels) = 1 AND JSON_VALUE(labels, :{path_param}) = :{value_param}").bindparams(
                    **{path_param: f'$."{key}"', value_param: value}
                )
            )
        return and_(*conditions)

    def _get_scenario_result_labels_condition(self, *, labels: Mapping[str, str | Sequence[str]]) -> Any:
        """
        Get the SQL Azure implementation for filtering ScenarioResults by labels.

        Uses JSON_VALUE() function specific to SQL Azure.

        Args:
            labels (dict[str, str]): Dictionary of label key-value pairs to filter by.

        Returns:
            Any: SQLAlchemy combined condition with bound parameters.
        """
        # Return combined conditions for all labels
        conditions = []
        for key_index, (key, raw_value) in enumerate(labels.items()):
            values = [raw_value] if isinstance(raw_value, str) else list(raw_value)
            placeholders = []
            path_param = f"scenario_label_path_{key_index}"
            bindparams: dict[str, str] = {path_param: f'$."{key}"'}
            for index, value in enumerate(values):
                param = f"scenario_label_value_{key_index}_{index}"
                placeholders.append(f":{param}")
                bindparams[param] = str(value)
            if placeholders:
                conditions.append(
                    text(
                        f"ISJSON(labels) = 1 AND JSON_VALUE(labels, :{path_param}) IN ({', '.join(placeholders)})"
                    ).bindparams(**bindparams)
                )
        return and_(*conditions)

    def _get_scenario_registry_name_condition(self, *, scenario_names: Sequence[str]) -> Any:
        """
        Match requested scenario registry names inside the persisted run plan.

        Returns:
            Any: SQL Server JSON condition for the requested names.
        """
        placeholders = []
        bindparams: dict[str, str] = {}
        for index, value in enumerate(scenario_names):
            param = f"scenario_registry_name_{index}"
            placeholders.append(f":{param}")
            bindparams[param] = value
        return text(
            "ISJSON(scenario_metadata) = 1 AND "
            "JSON_VALUE(scenario_metadata, '$.run_plan.scenario_registry_name') "
            f"IN ({', '.join(placeholders)})"
        ).bindparams(**bindparams)

    def _get_scenario_history_plan_expressions(self) -> tuple[Any, Any, Any]:
        """Return compact SQL Server run-plan fields without objective-bearing seed groups."""
        return (
            func.json_value(
                ScenarioResultEntry.scenario_metadata,
                "$.run_plan.scenario_registry_name",
            ),
            func.json_query(
                ScenarioResultEntry.scenario_metadata,
                "$.run_plan.atomic_groups",
            ),
            func.isnull(
                literal_column(
                    """
                    (
                        SELECT
                            JSON_VALUE(
                                CASE
                                    WHEN ISJSON([history_seed].[value]) = 1 THEN [history_seed].[value]
                                    ELSE N'{}'
                                END,
                                '$.id'
                            ) AS [id],
                            JSON_VALUE(
                                CASE
                                    WHEN ISJSON([history_seed].[value]) = 1 THEN [history_seed].[value]
                                    ELSE N'{}'
                                END,
                                '$.objective_sha256'
                            ) AS [objective_sha256]
                        FROM OPENJSON(
                            COALESCE(
                                JSON_QUERY(
                                    [ScenarioResultEntries].[scenario_metadata],
                                    '$.run_plan.seed_groups'
                                ),
                                N'[]'
                            )
                        ) AS [history_seed]
                        FOR JSON PATH, INCLUDE_NULL_VALUES
                    )
                    """
                ),
                literal_column("'[]'"),
            ),
        )

    def _get_scenario_started_at_expression(self) -> Any:
        """Return the persisted execution start without loading full scenario metadata."""
        return func.json_value(ScenarioResultEntry.scenario_metadata, "$.started_at")

    def _get_scenario_attempt_id_order_expression(
        self, *, attempt_id: "SQLColumnExpression[uuid.UUID]"
    ) -> "SQLColumnExpression[str]":
        # Native SQL Server UUID ordering differs from the SDK's canonical string comparison.
        return func.lower(sql_cast(attempt_id, String(36))).collate("Latin1_General_100_BIN2")

    def _get_scenario_role_match_condition(self, *, role_expression: Any, role: AttackResultRole) -> Any:
        """
        Return an exact case-sensitive and trailing-space-sensitive condition for AttackResultRole.

        SQL Server pads strings for '=' comparisons and uses case-insensitive collation by default.
        Binary collation ensures exact case matching, and DATALENGTH ensures trailing spaces or
        malformed padding are not ignored.

        Returns:
            A SQL Server condition strictly matching the specified AttackResultRole.
        """
        return and_(
            role_expression.collate("Latin1_General_100_BIN2") == role.value,
            func.datalength(role_expression) == func.datalength(literal(role.value, type_=Unicode)),
        )

    def _get_scenario_attempt_unit_expressions(self) -> tuple[Any, Any, Any, Any]:
        """Return SQL Server JSON expressions for persisted scenario attempt attribution."""
        atomic_name = func.coalesce(
            func.json_value(AttackResultEntry.attribution_data, '$."parent_collection"'),
            "",
        )
        technique_hash = func.coalesce(
            func.json_value(AttackResultEntry.attribution_data, '$."parent_eval_hash"'),
            "",
        )
        attributed_seed_group_id = func.nullif(
            func.json_value(AttackResultEntry.attribution_data, '$."seed_group_id"'),
            "",
        )
        identifier_seed_key = literal_column(
            f"""(
                SELECT STRING_AGG(CAST(JSON_VALUE([attempt_seed].[value], '$.hash') AS NVARCHAR(MAX)), ',')
                    WITHIN GROUP (ORDER BY CAST([attempt_seed].[key] AS INT))
                FROM OPENJSON(
                    [{AttackResultEntry.__tablename__}].[atomic_attack_identifier],
                    '$.children.seed_identifiers'
                ) AS [attempt_seed]
            )"""
        )
        return atomic_name, technique_hash, attributed_seed_group_id, identifier_seed_key

    def _get_scenario_plan_unit_subqueries(self, *, scenario_result_ids: Sequence[uuid.UUID]) -> tuple[Any, Any]:
        """Return SQL Server run-plan expansions for planned units and planned seed groups."""
        scenario_ids = bindparam(
            "history_plan_scenario_ids",
            value=list(scenario_result_ids),
            expanding=True,
            type_=CustomUUID(),
        )
        planned_units = (
            text(
                """
                SELECT
                    [plan_scenario].[id] AS [scenario_result_id],
                    CAST([plan_group].[key] AS INT) AS [group_ordinal],
                    JSON_VALUE([plan_group_json].[value], '$.id') AS [atomic_group_id],
                    JSON_VALUE([plan_group_json].[value], '$.atomic_attack_name') AS [atomic_attack_name],
                    JSON_VALUE([plan_group_json].[value], '$.technique_eval_hash') AS [technique_eval_hash],
                    [plan_group_seed].[value] AS [seed_group_id]
                FROM [ScenarioResultEntries] AS [plan_scenario]
                CROSS APPLY OPENJSON(
                    COALESCE(
                        JSON_QUERY(
                            [plan_scenario].[scenario_metadata],
                            '$.run_plan.atomic_groups'
                        ),
                        N'[]'
                    )
                ) AS [plan_group]
                CROSS APPLY (
                    SELECT CASE
                        WHEN ISJSON([plan_group].[value]) = 1 THEN [plan_group].[value]
                        ELSE N'{}'
                    END AS [value]
                ) AS [plan_group_json]
                CROSS APPLY OPENJSON([plan_group_json].[value], '$.seed_group_ids') AS [plan_group_seed]
                WHERE ISJSON([plan_scenario].[scenario_metadata]) = 1
                    AND [plan_scenario].[id] IN :history_plan_scenario_ids
                """
            )
            .bindparams(scenario_ids)
            .columns(
                scenario_result_id=CustomUUID(),
                group_ordinal=Integer(),
                atomic_group_id=Unicode(),
                atomic_attack_name=Unicode(),
                technique_eval_hash=Unicode(),
                seed_group_id=Unicode(),
            )
            .subquery("plan_units")
        )
        plan_seeds = (
            text(
                """
                SELECT
                    [plan_scenario].[id] AS [scenario_result_id],
                    JSON_VALUE([plan_seed_json].[value], '$.id') AS [seed_group_id],
                    JSON_VALUE([plan_seed_json].[value], '$.objective_sha256') AS [objective_sha256]
                FROM [ScenarioResultEntries] AS [plan_scenario]
                CROSS APPLY OPENJSON(
                    COALESCE(
                        JSON_QUERY(
                            [plan_scenario].[scenario_metadata],
                            '$.run_plan.seed_groups'
                        ),
                        N'[]'
                    )
                ) AS [plan_seed]
                CROSS APPLY (
                    SELECT CASE
                        WHEN ISJSON([plan_seed].[value]) = 1 THEN [plan_seed].[value]
                        ELSE N'{}'
                    END AS [value]
                ) AS [plan_seed_json]
                WHERE ISJSON([plan_scenario].[scenario_metadata]) = 1
                    AND [plan_scenario].[id] IN :history_plan_scenario_ids
                """
            )
            .bindparams(scenario_ids)
            .columns(
                scenario_result_id=CustomUUID(),
                seed_group_id=Unicode(),
                objective_sha256=Unicode(),
            )
            .subquery("plan_seeds")
        )
        return planned_units, plan_seeds

    def _get_sync_session(self) -> Session:
        """
        Provide a session for database operations.

        Returns:
            Session: A new SQLAlchemy session bound to the configured engine.
        """
        return self.SessionFactory(info={"dataset_storage_io": self.results_storage_io})
