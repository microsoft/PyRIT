# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Check or upgrade the configured Azure SQL memory schema without starting the backend."""

import argparse
import asyncio
import logging
import sys
from typing import cast

logger = logging.getLogger(__name__)


def _validate_database_target(*, connection_string: str, expected_server: str, expected_database: str) -> None:
    from sqlalchemy.engine import make_url

    url = make_url(connection_string)
    if (
        url.drivername != "mssql+pyodbc"
        or not url.host
        or url.host.casefold() != expected_server.casefold()
        or url.database != expected_database
        or any(key.casefold() in {"odbc_connect", "dsn", "host", "server", "database"} for key in url.query)
    ):
        raise ValueError("SQL connection target does not match the deployment server and database.")


async def _migrate_async(
    *,
    config_file: str,
    expected_server: str,
    expected_database: str,
    check_only: bool = False,
    check_upgradable: bool = False,
) -> None:
    from pyrit.backend.services.configuration_file_service import ConfigurationFileService
    from pyrit.common import default_values
    from pyrit.memory import AzureSQLMemory
    from pyrit.memory.migration import check_schema_migrations, check_schema_upgradable, run_schema_migrations
    from pyrit.setup import ConfigurationLoader
    from pyrit.setup.environment_loading import load_environment_async

    source = ConfigurationFileService(config_file_value=config_file)
    async with source.resolve_async() as file:
        config = await asyncio.to_thread(ConfigurationLoader.load_with_overrides, config_file=file, strict=True)
    if config.memory_db_type != "azure_sql":
        raise ValueError("Migration requires memory_db_type: AzureSQL.")
    await load_environment_async(
        env_files=config.resolve_env_files(),
        env_akv_ref=config.resolve_env_akv_ref(),
        env_akv_strict=config.env_akv_strict,
        silent=True,
    )
    connection_string = default_values.get_required_value(
        env_var_name=AzureSQLMemory.AZURE_SQL_DB_CONNECTION_STRING, passed_value=None
    )
    _validate_database_target(
        connection_string=connection_string, expected_server=expected_server, expected_database=expected_database
    )
    memory = cast(
        "AzureSQLMemory",
        AzureSQLMemory(
            connection_string=connection_string, _defer_initialization=True, skip_schema_migration=True, silent=True
        ),
    )
    try:
        engine = memory.engine
        if engine is None:
            raise RuntimeError("Azure SQL engine was not created.")
        if check_upgradable:
            await asyncio.to_thread(check_schema_upgradable, engine=engine)
            return
        if not check_only:
            await asyncio.to_thread(run_schema_migrations, engine=engine, silent=False)
        await asyncio.to_thread(check_schema_migrations, engine=engine, silent=True, classify_upgrade=check_only)
    finally:
        await memory.dispose_engine_async()


def _configure_progress_logging() -> None:
    """Show timestamped Alembic revision progress without enabling verbose Azure SDK logging."""
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("alembic.runtime.migration").setLevel(logging.INFO)


def main(*, args: list[str] | None = None) -> int:
    """
    Check the schema, check that it can be upgraded, or upgrade and then check it.

    Returns:
        int: 0 when the requested check passes or the upgraded schema is current, otherwise 1.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config-file", required=True)
    parser.add_argument("--expected-server", required=True)
    parser.add_argument("--expected-database", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true", help="Check the schema without applying migrations.")
    mode.add_argument(
        "--check-upgradable",
        action="store_true",
        help="Check that migrating can move the database to this release's head, without applying migrations.",
    )
    mode.add_argument(
        "--check-upgrade-required",
        action="store_true",
        help="Read-only predicate: succeed only when a supported schema upgrade is required.",
    )
    parsed = parser.parse_args(args)
    from pyrit.memory.migration import SchemaUpgradeRequiredError

    read_only = parsed.check_only or parsed.check_upgrade_required
    try:
        asyncio.run(
            _migrate_async(
                config_file=parsed.config_file,
                expected_server=parsed.expected_server,
                expected_database=parsed.expected_database,
                check_only=read_only,
                check_upgradable=parsed.check_upgradable,
            )
        )
    except SchemaUpgradeRequiredError:
        if parsed.check_upgrade_required:
            print("Database schema requires a supported upgrade.")
            return 0
        logger.warning("Database schema is not current.")
        return 1
    except Exception:
        if parsed.check_upgradable:
            logger.exception("Database revision check failed.")
        else:
            logger.exception("Database schema check failed." if read_only else "Database migration failed.")
        return 1
    if parsed.check_upgrade_required:
        print("Database schema is current; no upgrade is required.")
        return 1
    print("Database revision can be upgraded." if parsed.check_upgradable else "Database schema is current.")
    return 0


if __name__ == "__main__":
    _configure_progress_logging()
    sys.exit(main())
