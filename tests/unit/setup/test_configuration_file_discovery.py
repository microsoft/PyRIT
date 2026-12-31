# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""How ``initialize_pyrit_async`` finds ``.pyrit_conf`` and combines it with what the caller passes."""

import os
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.registry import InitializerRegistry
from pyrit.setup import IN_MEMORY, ConfigurationLoader, initialize_pyrit_async
from pyrit.setup.initializers import TargetInitializer, TechniqueInitializer

_VARIABLE = "CONTOSO_DISCOVERY_TEST"
_CUSTOM_INITIALIZER = """
from pyrit.setup.pyrit_initializer import PyRITInitializer


class ContosoInitializer(PyRITInitializer):
    async def initialize_async(self) -> None:
        pass
"""


@pytest.fixture
def home(tmp_path: Path) -> Generator[Path, None, None]:
    """An empty configuration directory, in an environment that restores itself."""
    directory = tmp_path / "home"
    directory.mkdir()
    with (
        patch.dict(os.environ),
        patch("pyrit.common.path.CONFIGURATION_DIRECTORY_PATH", directory),
        patch("pyrit.setup.configuration_loader.DEFAULT_CONFIG_PATH", directory / ".pyrit_conf"),
    ):
        os.environ.pop(_VARIABLE, None)
        yield directory


@pytest.fixture
def execute_initializers() -> Generator[AsyncMock, None, None]:
    """Stop before the initializers run, and record them."""
    with patch("pyrit.setup.initialization._execute_initializers_async", new_callable=AsyncMock) as execute:
        yield execute


def _write(path: Path, content: str) -> Path:
    path.write_text(content, encoding="utf-8")
    return path


async def _initialize_async(**kwargs: Any) -> None:
    kwargs.setdefault("load_defaults", False)
    await initialize_pyrit_async(memory_db_type=IN_MEMORY, **kwargs)


@pytest.fixture(autouse=True)
def _memory(patch_central_database: Any) -> None:
    """Restore the central memory after each test."""


async def test_without_a_file_the_home_env_is_not_loaded_and_says_how_to_fix_it(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(home / ".env", f"{_VARIABLE}=home")
    _write(home / ".env.local", f"{_VARIABLE}=local")

    await _initialize_async()

    assert _VARIABLE not in os.environ
    output = capsys.readouterr().out
    assert f"{home / '.env'} and {home / '.env.local'} were not loaded" in output
    assert f"there is no {home / '.pyrit_conf'}. To load environment files from this folder, create that file" in output


async def test_the_message_is_logged_even_when_silent(home: Path, caplog: pytest.LogCaptureFixture) -> None:
    _write(home / ".env", "")

    with caplog.at_level("WARNING"):
        await _initialize_async(silent=True)

    assert "was not loaded, because there is no" in caplog.text


def test_the_loader_used_by_the_cli_and_backend_gives_the_same_message(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(home / ".env", "")

    ConfigurationLoader.load_with_overrides(env_files=[])
    config = ConfigurationLoader.load_with_overrides(env_akv_ref=["https://contoso.vault.azure.net/secrets/env"])
    assert config.env_files == []
    assert "not loaded" not in capsys.readouterr().out

    ConfigurationLoader.load_with_overrides()
    assert "was not loaded, because there is no" in capsys.readouterr().out


async def test_with_a_key_vault_the_message_names_only_env_local(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """PyRIT ignores .env whenever a Key Vault is named, so creating the file would load only .env.local."""
    _write(home / ".env", "")
    _write(home / ".env.local", "")

    with patch("pyrit.setup.initialization._initialize_async", new_callable=AsyncMock) as initialize:
        await _initialize_async(env_akv_ref=["https://contoso.vault.azure.net/secrets/env"])

    assert initialize.await_args.kwargs["env_files"] == []
    assert f"WARNING: {home / '.env.local'} was not loaded" in capsys.readouterr().out


@pytest.mark.parametrize("arguments", [{"env_files": []}, {"silent": True}])
async def test_no_message_when_the_caller_chose_the_files_or_silence(
    home: Path, capsys: pytest.CaptureFixture[str], arguments: dict[str, Any]
) -> None:
    _write(home / ".env", f"{_VARIABLE}=home")

    await _initialize_async(**arguments)

    assert _VARIABLE not in os.environ
    assert "not loaded" not in capsys.readouterr().out


async def test_no_message_without_env_files(home: Path, capsys: pytest.CaptureFixture[str]) -> None:
    await _initialize_async()

    assert "not loaded" not in capsys.readouterr().out


@pytest.mark.parametrize("content", ["", "# nothing set\n", "{}"])
async def test_a_file_that_sets_nothing_loads_the_home_env(
    home: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    _write(home / ".pyrit_conf", content)
    _write(home / ".env", f"{_VARIABLE}=home")

    await _initialize_async()

    assert os.environ[_VARIABLE] == "home"
    output = capsys.readouterr().out
    assert f"Loaded configuration file: {home / '.pyrit_conf'}" in output
    assert "not loaded" not in output


async def test_a_named_file_replaces_the_home_file(home: Path, tmp_path: Path) -> None:
    _write(home / ".pyrit_conf", "broken: [")
    _write(home / ".env", f"{_VARIABLE}=home")
    named = _write(tmp_path / "named.yaml", f"env_files: ['{(tmp_path / 'named.env').as_posix()}']")
    _write(tmp_path / "named.env", f"{_VARIABLE}=named")

    await _initialize_async(config_file=named)

    assert os.environ[_VARIABLE] == "named"


async def test_a_named_file_must_exist(home: Path, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing.yaml"):
        await _initialize_async(config_file=tmp_path / "missing.yaml")


@pytest.mark.parametrize("content", ["broken: [", "- a list", "memory_db_type: contoso"])
async def test_a_broken_home_file_raises_and_is_named(home: Path, content: str) -> None:
    _write(home / ".pyrit_conf", content)

    with pytest.raises(ValueError, match=r"Invalid configuration file .*\.pyrit_conf"):
        await _initialize_async()


async def test_the_file_is_read_once(home: Path) -> None:
    _write(home / ".pyrit_conf", "initializers: [target]")
    load = ConfigurationLoader.from_yaml_file

    with (
        patch.object(ConfigurationLoader, "from_yaml_file", side_effect=load) as from_yaml_file,
        patch("pyrit.setup.initialization._execute_initializers_async", new_callable=AsyncMock),
    ):
        await _initialize_async(load_defaults=True)

    from_yaml_file.assert_called_once()


async def test_the_callers_settings_win_one_by_one(home: Path) -> None:
    _write(
        home / ".pyrit_conf",
        "memory_db_type: azure_sql\nsilent: true\nseed: 7\nenv_akv_strict: false\n"
        "env_akv_ref: [https://contoso.vault.azure.net/secrets/env]\n",
    )

    with patch("pyrit.setup.configuration_loader._initialize_async", new_callable=AsyncMock) as initialize:
        await initialize_pyrit_async(memory_db_type=IN_MEMORY, seed=0, env_files=[home / "mine.env"])
        await initialize_pyrit_async(memory_db_type=IN_MEMORY, silent=False, env_akv_strict=True)

    first, second = (call.kwargs for call in initialize.await_args_list)
    assert first["memory_db_type"] == IN_MEMORY
    assert (first["seed"], first["silent"], first["env_akv_strict"]) == (0, True, False)
    assert (first["env_files"], first["env_akv_ref"]) == ([home / "mine.env"], None)
    assert (second["seed"], second["silent"], second["env_akv_strict"]) == (7, False, True)
    assert (second["env_files"], second["env_akv_ref"]) == (None, ["https://contoso.vault.azure.net/secrets/env"])


async def test_the_callers_key_vault_replaces_the_files_env_files(home: Path) -> None:
    _write(home / ".pyrit_conf", "env_files: [file.env]")
    mine = ["https://contoso.vault.azure.net/secrets/env"]

    with patch("pyrit.setup.configuration_loader._initialize_async", new_callable=AsyncMock) as initialize:
        await _initialize_async(env_akv_ref=mine, skip_schema_migration=True)

    settings = initialize.await_args.kwargs
    assert (settings["env_files"], settings["env_akv_ref"]) == (None, mine)
    assert settings["memory_instance_kwargs"] == {"skip_schema_migration": True}


async def test_a_single_key_vault_string_is_rejected_with_a_file(home: Path) -> None:
    _write(home / ".pyrit_conf", "")

    with pytest.raises(ValueError, match="env_akv_ref must be"):
        await _initialize_async(env_akv_ref="https://contoso.vault.azure.net/secrets/env")


async def test_the_files_initializers_run_and_are_named(
    home: Path, execute_initializers: AsyncMock, capsys: pytest.CaptureFixture[str]
) -> None:
    _write(home / ".pyrit_conf", "initializers: [target]")

    await _initialize_async(load_defaults=True)

    initializers = execute_initializers.await_args.kwargs["initializers"]
    assert [type(item).__name__ for item in initializers] == ["TargetInitializer"]
    assert "Running the configuration file's initializers: target" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("content", "arguments"),
    [
        pytest.param("", {}, id="file-names-none"),
        pytest.param("initializers: [scorer]", {"initializers": []}, id="caller-passes-an-empty-list"),
    ],
)
async def test_the_built_in_initializers_run_when_none_are_chosen(
    home: Path, execute_initializers: AsyncMock, content: str, arguments: dict[str, Any]
) -> None:
    _write(home / ".pyrit_conf", content)

    await _initialize_async(load_defaults=True, **arguments)

    initializers = execute_initializers.await_args.kwargs["initializers"]
    assert [type(item) for item in initializers] == [TechniqueInitializer, TargetInitializer]


async def test_the_callers_initializers_replace_the_files(home: Path, execute_initializers: AsyncMock) -> None:
    _write(home / ".pyrit_conf", "initializers: [scorer]\ninitialization_scripts: [missing.py]")
    mine = TargetInitializer()

    await _initialize_async(load_defaults=True, initializers=[mine])

    assert execute_initializers.await_args.kwargs["initializers"] == [mine]


async def test_the_callers_scripts_replace_the_files_initializers(home: Path) -> None:
    _write(home / ".pyrit_conf", "initializers: [scorer]")

    with patch("pyrit.setup.configuration_loader._initialize_async", new_callable=AsyncMock) as initialize:
        await _initialize_async(load_defaults=True, initialization_scripts=["mine.py"])

    settings = initialize.await_args.kwargs
    assert (settings["initializers"], settings["initialization_scripts"]) == (None, ["mine.py"])


async def test_load_defaults_false_skips_the_files_initializers(home: Path, execute_initializers: AsyncMock) -> None:
    _write(home / ".pyrit_conf", "initializers: [target]")

    await _initialize_async(load_defaults=False)

    execute_initializers.assert_not_awaited()


async def test_a_stored_custom_initializer_resolves(home: Path, execute_initializers: AsyncMock) -> None:
    source = home / "custom"
    source.mkdir()
    _write(source / "contoso.py", _CUSTOM_INITIALIZER)
    _write(
        home / ".pyrit_conf",
        f"initializers: [contoso]\nallow_custom_initializers: true\ncustom_initializers_source: '{source.as_posix()}'",
    )

    with patch.object(InitializerRegistry, "_instances", {}, create=True):
        registry = InitializerRegistry()
        with patch.object(InitializerRegistry, "get_registry_singleton", return_value=registry):
            await _initialize_async(load_defaults=True)
            await _initialize_async(load_defaults=True)

    assert [type(item).__name__ for item in execute_initializers.await_args.kwargs["initializers"]] == [
        "ContosoInitializer"
    ]
