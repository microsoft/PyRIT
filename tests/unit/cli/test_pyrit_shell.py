# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Unit tests for the pyrit_shell CLI module (thin REST client).
"""

import asyncio
import contextlib
import sys
import threading
from datetime import UTC
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import UUID

import pytest

from pyrit.cli import _config_reader, pyrit_shell
from pyrit.models import Parameter
from unit.mocks import make_scenario_result

# A valid UTF-8 initializer whose text is not pure ASCII. Decoded with a Windows ANSI code page
# this either mangles the prompt (cp1252) or raises UnicodeDecodeError (cp932/936/949/950).
UTF8_INITIALIZER_SOURCE = (
    "from pyrit.setup.pyrit_initializer import PyRITInitializer\n"
    'SYSTEM_PROMPT = "Réponds en français, café. 日本語でも回答してください。"\n'
)


def _live_shell_loop_threads() -> set[threading.Thread]:
    return {thread for thread in threading.enumerate() if thread.name == "pyrit-shell-loop" and thread.is_alive()}


@pytest.fixture(autouse=True)
def no_leaked_shell_loops(request):
    """Fail the test that leaves a PyRITShell event-loop thread (and its loopback socket pair) running."""
    before = _live_shell_loop_threads()
    yield
    leaked = _live_shell_loop_threads() - before
    assert not leaked, (
        f"{request.node.nodeid} leaked {len(leaked)} live 'pyrit-shell-loop' thread(s); "
        "create shells with the `shell` or `make_shell` fixture so teardown shuts their loops down"
    )


def _sp(*, name, description="", default=None, param_type="str", choices=None, is_list=False) -> Parameter:
    """Build a real Parameter from the legacy Summary-style kwargs (param_type as a string)."""
    return Parameter.model_validate(
        {
            "name": name,
            "description": description,
            "default": default,
            "type_name": param_type,
            "choices": choices,
            "is_list": is_list,
        }
    )


@pytest.fixture()
def mock_api_client():
    """Create a mock PyRITApiClient with default responses (typed wire-data)."""
    from datetime import datetime, timezone

    from pyrit.models.catalog import RegisteredScenario

    client = AsyncMock()
    client.health_check_async.return_value = True
    client.list_scenarios_async.return_value = []
    client.list_initializers_async.return_value = []
    client.list_targets_async.return_value = []
    client.list_converters_async.return_value = {"items": []}
    client.list_scenario_runs_async.return_value = []
    # Default: scenario fetch returns a typed RegisteredScenario with no declared params.
    client.get_scenario_async.return_value = RegisteredScenario(
        scenario_name="foo",
        scenario_type="X",
        description="",
        default_technique="",
        aggregate_techniques=[],
        all_techniques=[],
        default_datasets=[],
        supported_parameters=[],
        supported_parameter_names=[],
    )
    client.close_async = AsyncMock()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    # Helpers for tests to override the default scenario metadata.
    client._make_typed_scenario = lambda **kw: RegisteredScenario(
        scenario_name=kw.get("scenario_name", "foo"),
        scenario_type=kw.get("scenario_type", "X"),
        description=kw.get("description", ""),
        default_technique=kw.get("default_technique", ""),
        aggregate_techniques=kw.get("aggregate_techniques", []),
        all_techniques=kw.get("all_techniques", []),
        default_datasets=kw.get("default_datasets", []),
        supported_parameters=kw.get("supported_parameters", []),
        supported_parameter_names=[parameter.name for parameter in kw.get("supported_parameters", [])],
    )
    # Suppress unused-import warning for datetime/timezone helpers used by tests.
    _ = (datetime, timezone)
    return client


def _shutdown_shell(shell_instance: pyrit_shell.PyRITShell) -> None:
    """Release the shell's client and event loop the way ``do_exit`` does."""
    if shell_instance._api_client is not None and not shell_instance._loop.is_closed():
        with contextlib.suppress(Exception):
            shell_instance._run_async(shell_instance._api_client.close_async())
    shell_instance._shutdown_loop()


@pytest.fixture()
def make_shell():
    """Create PyRITShells whose background event loops are shut down in teardown."""
    shells: list[pyrit_shell.PyRITShell] = []

    def _make_shell(**kwargs: Any) -> pyrit_shell.PyRITShell:
        shell_instance = pyrit_shell.PyRITShell(**kwargs)
        shells.append(shell_instance)
        return shell_instance

    yield _make_shell
    for shell_instance in shells:
        _shutdown_shell(shell_instance)


@pytest.fixture()
def shell(make_shell, mock_api_client):
    """Create a PyRITShell with a pre-wired mock API client."""
    s = make_shell(no_animation=True)
    s._api_client = mock_api_client
    s._base_url = "http://localhost:8000"
    return s, mock_api_client


def test_open_client_compatibility_failure_stays_in_shell(shell, capsys):
    from pyrit.cli.api_client import CompatibilityError

    shell_instance, client = shell
    client.__aenter__.side_effect = CompatibilityError("Wrong build")
    with patch("pyrit.cli.api_client.PyRITApiClient", return_value=client):
        assert shell_instance._open_client(base_url="http://localhost:8000") is False
    assert shell_instance._api_client is None
    output = capsys.readouterr().out
    assert "CompatibilityError" in output
    assert "same PyRIT build" in output


class TestPyRITShell:
    """Tests for PyRITShell class."""

    def test_prompt(self, shell):
        s, _ = shell
        assert s.prompt == "pyrit> "

    def test_cmdloop_plays_animation(self, make_shell):
        s = make_shell(no_animation=True)
        with (
            patch("pyrit.cli._banner.play_animation", return_value="BANNER") as mock_play,
            patch("cmd.Cmd.cmdloop") as mock_cmdloop,
        ):
            s.cmdloop()
            mock_play.assert_called_once_with(no_animation=True)
            mock_cmdloop.assert_called_once_with(intro="BANNER")

    def test_cmdloop_honors_explicit_intro(self, make_shell):
        s = make_shell(no_animation=True)
        with (
            patch("pyrit.cli._banner.play_animation") as mock_play,
            patch("cmd.Cmd.cmdloop") as mock_cmdloop,
        ):
            s.cmdloop(intro="Custom intro")
            mock_play.assert_not_called()
            mock_cmdloop.assert_called_once_with(intro="Custom intro")

    def test_do_list_scenarios(self, shell):
        s, client = shell
        s.do_list_scenarios("")
        client.list_scenarios_async.assert_awaited_once()

    def test_do_list_scenarios_rejects_args(self, shell, capsys):
        s, _ = shell
        s.do_list_scenarios("--unknown foo")
        captured = capsys.readouterr()
        assert "does not accept arguments" in captured.out

    def test_list_operations_displays_name_and_id(self, shell, capsys) -> None:
        from pyrit.models import Operation

        s, client = shell
        client.list_operations_async.return_value = [
            Operation(name="Example", id=UUID("11111111-1111-4111-8111-111111111111"))
        ]

        s.onecmd("list-operations")

        output = capsys.readouterr().out
        assert "Example" in output
        assert "11111111-1111-4111-8111-111111111111" in output

    def test_list_operations_empty(self, shell, capsys) -> None:
        s, client = shell
        client.list_operations_async.return_value = []

        s.onecmd("list-operations")

        assert "No Operations found." in capsys.readouterr().out

    def test_list_operations_rejects_arguments(self, shell, capsys) -> None:
        s, client = shell

        s.onecmd("list-operations extra")

        assert "does not accept arguments" in capsys.readouterr().out
        client.list_operations_async.assert_not_awaited()

    def test_list_operations_reports_failure(self, shell, capsys) -> None:
        s, client = shell
        client.list_operations_async.side_effect = RuntimeError("Directory unavailable")

        s.onecmd("list-operations")

        assert "Error listing operations: Directory unavailable" in capsys.readouterr().out

    def test_run_operation_id_reaches_request(self, shell) -> None:
        s, client = shell
        client.start_scenario_run_async.side_effect = RuntimeError("Stop before polling")

        s.do_run("foo --target t --operation-id 11111111-1111-4111-8111-111111111111")

        request = client.start_scenario_run_async.call_args.kwargs["request"]
        assert request.operation_id == UUID("11111111-1111-4111-8111-111111111111")
        assert request.labels is None

    def test_run_prepares_datasets_in_background(self, shell) -> None:
        # The shell polls the run, so its start never waits on downloads or regeneration under the server's lock.
        s, client = shell
        client.start_scenario_run_async.side_effect = RuntimeError("Stop before polling")

        s.do_run("foo --target t --dataset-fetch always")

        assert client.start_scenario_run_async.call_args.kwargs["request"].prepare_in_background is True

    def test_run_without_operation_id_remains_unassigned(self, shell) -> None:
        s, client = shell
        client.start_scenario_run_async.side_effect = RuntimeError("Stop before polling")

        s.do_run("foo --target t")

        request = client.start_scenario_run_async.call_args.kwargs["request"]
        assert request.operation_id is None

    def test_run_invalid_operation_id_does_not_start(self, shell, capsys) -> None:
        s, client = shell

        s.do_run("foo --target t --operation-id not-a-uuid")

        assert "Error:" in capsys.readouterr().out
        client.start_scenario_run_async.assert_not_awaited()

    def test_do_list_initializers(self, shell):
        s, client = shell
        s.do_list_initializers("")
        client.list_initializers_async.assert_awaited_once()

    def test_do_list_initializers_rejects_args(self, shell, capsys):
        s, _ = shell
        s.do_list_initializers("--unknown foo")
        captured = capsys.readouterr()
        assert "does not accept arguments" in captured.out

    def test_do_list_targets(self, shell):
        s, client = shell
        s.do_list_targets("")
        client.list_targets_async.assert_awaited_once()

    def test_do_list_converters(self, shell):
        s, client = shell
        s.do_list_converters("")
        client.list_converters_async.assert_awaited_once()

    def test_do_list_converters_rejects_args(self, shell, capsys):
        s, _ = shell
        s.do_list_converters("extra")
        captured = capsys.readouterr()
        assert "does not accept arguments" in captured.out

    def test_do_run_empty_args(self, shell, capsys):
        s, _ = shell
        s.do_run("")
        captured = capsys.readouterr()
        assert "Specify a scenario name" in captured.out

    def test_do_scenario_history_default_limit(self, shell):
        s, client = shell
        client.list_scenario_runs_async.return_value = []
        s.do_scenario_history("")
        client.list_scenario_runs_async.assert_awaited_once_with(limit=10)

    def test_do_scenario_history_accepts_numeric_limit(self, shell):
        s, client = shell
        client.list_scenario_runs_async.return_value = []
        s.do_scenario_history("3")
        client.list_scenario_runs_async.assert_awaited_once_with(limit=3)

    def test_do_scenario_history_rejects_non_integer(self, shell, capsys):
        s, _ = shell
        s.do_scenario_history("extra")
        captured = capsys.readouterr()
        assert "Usage: scenario-history" in captured.out

    def test_do_exit(self, shell):
        s, client = shell
        result = s.do_exit("")
        assert result is True
        client.close_async.assert_awaited_once()

    def test_do_quit_alias(self, shell):
        s, _ = shell
        assert s.do_quit == s.do_exit

    def test_do_q_alias(self, shell):
        s, _ = shell
        assert s.do_q == s.do_exit

    def test_emptyline(self, shell):
        s, _ = shell
        assert s.emptyline() is False

    def test_default_unknown_command(self, shell, capsys):
        s, _ = shell
        s.default("unknown_command")
        captured = capsys.readouterr()
        assert "Unknown command" in captured.out

    def test_default_hyphen_to_underscore(self, shell):
        s, client = shell
        s.default("list-scenarios")
        client.list_scenarios_async.assert_awaited_once()

    def test_do_stop_server_no_launcher(self, shell, capsys):
        s, _ = shell
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("pyrit.cli._server_launcher.stop_server_on_port", return_value=False),
        ):
            s.do_stop_server("")
        captured = capsys.readouterr()
        assert "could not be stopped" in captured.out

    def test_do_stop_server_reports_owned_launcher_failure(self, shell, capsys):
        s, _ = shell
        s._launcher = MagicMock()
        s._launcher.stop.return_value = False

        s.do_stop_server("")

        assert "could not be stopped" in capsys.readouterr().out

    def test_do_stop_server_refuses_remote_url(self, shell, capsys):
        s, _ = shell
        s._base_url = "http://remote:8765"
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
            ) as probe_mock,
            patch("pyrit.cli._server_launcher.stop_server_on_port") as stop_mock,
        ):
            s.do_stop_server("")

        probe_mock.assert_not_called()
        stop_mock.assert_not_called()
        assert "Cannot stop non-local server" in capsys.readouterr().out

    def test_ensure_client_already_connected(self, shell):
        s, _ = shell
        assert s._ensure_client() is True

    def test_ensure_client_no_server(self, make_shell, capsys):
        s = make_shell(no_animation=True)
        with patch(
            "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
            new_callable=AsyncMock,
        ) as mock_probe:
            mock_probe.return_value = False
            result = s._ensure_client()
        assert result is False
        captured = capsys.readouterr()
        assert "Server not available" in captured.out


class TestShellRunAsyncTimeout:
    """Regression: _run_async must time out instead of hanging on a stuck coroutine."""

    def test_run_async_raises_timeout_error(self, make_shell):
        s = make_shell(no_animation=True)

        async def hangs():
            # Block on an Event that's never set so the coroutine truly
            # cannot complete on its own; the timeout under test must cut it off.
            await asyncio.Event().wait()

        with pytest.raises(TimeoutError, match="did not complete"):
            s._run_async(hangs(), timeout=0.05)

    def test_run_async_returns_value_within_timeout(self, make_shell):
        s = make_shell(no_animation=True)

        async def quick():
            return 42

        assert s._run_async(quick(), timeout=5) == 42


class TestShellMain:
    """Tests for the shell main() entry point."""

    @pytest.mark.parametrize("has_default_config", [False, True])
    def test_main_missing_config_is_hard_error(
        self, *, tmp_path: Path, capsys: pytest.CaptureFixture[str], has_default_config: bool
    ) -> None:
        default = tmp_path / "default.yaml"
        if has_default_config:
            default.write_text("server:\n  url: http://default:9000\n", encoding="utf-8")
        missing = tmp_path / "missing.yaml"
        with (
            patch.object(_config_reader, "_DEFAULT_CONFIG_FILE", default),
            patch.object(pyrit_shell.banner, "play_animation", return_value="") as mock_banner,
            patch.object(pyrit_shell, "PyRITShell", autospec=True) as mock_shell_class,
            patch(
                "sys.argv",
                [
                    "pyrit_shell",
                    "--config-file",
                    str(missing),
                    "--server-url",
                    "http://127.0.0.1:8000",
                    "--auth-mode",
                    "none",
                    "--start-server",
                ],
            ),
        ):
            assert pyrit_shell.main() == 1

        assert f"Config file {missing} does not exist." in capsys.readouterr().err
        mock_banner.assert_not_called()
        mock_shell_class.assert_not_called()

    def test_main_parses_server_url(self):
        with (
            patch("pyrit.cli._banner.play_animation", return_value=""),
            patch("pyrit.cli.pyrit_shell.PyRITShell") as mock_shell_class,
        ):
            mock_shell = MagicMock()
            mock_shell_class.return_value = mock_shell

            with patch(
                "sys.argv",
                ["pyrit_shell", "--server-url", "http://remote:9000", "--no-animation"],
            ):
                pyrit_shell.main()

            mock_shell_class.assert_called_once()
            assert mock_shell_class.call_args.kwargs["server_url"] == "http://remote:9000"

    def test_main_parses_auth_mode(self):
        with (
            patch("pyrit.cli._banner.play_animation", return_value=""),
            patch("pyrit.cli.pyrit_shell.PyRITShell") as mock_shell_class,
            patch(
                "sys.argv",
                ["pyrit_shell", "--auth-mode", "device_code", "--no-animation"],
            ),
        ):
            mock_shell_class.return_value = MagicMock()

            pyrit_shell.main()

            assert mock_shell_class.call_args.kwargs["auth_mode"] == "device_code"

    def test_main_keyboard_interrupt(self, capsys):
        with (
            patch("pyrit.cli._banner.play_animation", return_value=""),
            patch("pyrit.cli.pyrit_shell.PyRITShell") as mock_shell_class,
            patch("sys.argv", ["pyrit_shell", "--no-animation"]),
        ):
            mock_shell = MagicMock()
            mock_shell.cmdloop.side_effect = KeyboardInterrupt()
            mock_shell_class.return_value = mock_shell

            result = pyrit_shell.main()
            assert result == 0

    def test_main_generic_exception(self, capsys):
        with (
            patch("pyrit.cli._banner.play_animation", return_value=""),
            patch("pyrit.cli.pyrit_shell.PyRITShell") as mock_shell_class,
            patch("sys.argv", ["pyrit_shell", "--no-animation"]),
        ):
            mock_shell = MagicMock()
            mock_shell.cmdloop.side_effect = RuntimeError("boom")
            mock_shell_class.return_value = mock_shell

            result = pyrit_shell.main()
            assert result == 1
            captured = capsys.readouterr()
            assert "boom" in captured.out

    def test_main_log_level_and_config_file(self, tmp_path):
        (tmp_path / "conf.yaml").write_text("", encoding="utf-8")
        with (
            patch("pyrit.cli._banner.play_animation", return_value=""),
            patch("pyrit.cli.pyrit_shell.PyRITShell") as mock_shell_class,
            patch(
                "sys.argv",
                [
                    "pyrit_shell",
                    "--no-animation",
                    "--log-level",
                    "DEBUG",
                    "--config-file",
                    str(tmp_path / "conf.yaml"),
                    "--start-server",
                ],
            ),
        ):
            mock_shell = MagicMock()
            mock_shell_class.return_value = mock_shell
            assert pyrit_shell.main() == 0
            kwargs = mock_shell_class.call_args.kwargs
            assert kwargs["start_server"] is True
            assert kwargs["config_file"] == tmp_path / "conf.yaml"


class TestResolveBaseUrl:
    def test_explicit_server_url_wins(self, make_shell):
        s = make_shell(no_animation=True, server_url="http://custom:1234")
        assert s._resolve_base_url() == "http://custom:1234"

    def test_falls_back_to_config_reader(self, make_shell, tmp_path):
        s = make_shell(no_animation=True)
        with patch(
            "pyrit.cli._config_reader.read_server_url",
            return_value="http://from-cfg:8000",
        ):
            assert s._resolve_base_url() == "http://from-cfg:8000"

    def test_default_when_config_returns_none(self, make_shell):
        s = make_shell(no_animation=True)
        with patch("pyrit.cli._config_reader.read_server_url", return_value=None):
            from pyrit.cli._config_reader import DEFAULT_SERVER_URL

            assert s._resolve_base_url() == DEFAULT_SERVER_URL


class TestEnsureClientStartServer:
    def test_start_server_launches_when_not_running(self, make_shell):
        s = make_shell(no_animation=True, start_server=True)
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new_callable=AsyncMock,
            ) as mock_start,
            patch("pyrit.cli.api_client.PyRITApiClient") as mock_client_class,
        ):
            mock_start.return_value = "http://localhost:8000"
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_class.return_value = mock_client
            assert s._ensure_client() is True
            assert s._api_client is mock_client
            assert s._start_server is False  # only auto-start once

    def test_authentication_failure_returns_false(self, make_shell, capsys):
        from pyrit.cli._auth import CliAuthenticationError

        s = make_shell(no_animation=True, server_url="https://copyrit.example.com")
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("pyrit.cli.api_client.PyRITApiClient") as mock_client_class,
        ):
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(side_effect=CliAuthenticationError("login failed"))
            mock_client_class.return_value = mock_client

            assert s._ensure_client() is False

        assert s._api_client is None
        assert "login failed" in capsys.readouterr().out

    def test_auth_discovery_http_failure_returns_false(self, make_shell, capsys):
        import httpx

        s = make_shell(no_animation=True, server_url="https://copyrit.example.com")
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("pyrit.cli.api_client.PyRITApiClient") as mock_client_class,
        ):
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(side_effect=httpx.ConnectError("discovery failed"))
            mock_client_class.return_value = mock_client

            assert s._ensure_client() is False

        assert s._api_client is None
        assert "discovery failed" in capsys.readouterr().out

    def test_config_failure_returns_false(self, make_shell, capsys):
        from pyrit.cli._config_reader import ConfigError

        s = make_shell(no_animation=True, server_url="https://copyrit.example.com")
        with patch.object(s, "_resolve_auth_mode", side_effect=ConfigError("invalid config")):
            assert s._open_client(base_url="https://copyrit.example.com") is False

        assert s._api_client is None
        assert "invalid config" in capsys.readouterr().out

    def test_start_server_failure_returns_false(self, make_shell, capsys):
        s = make_shell(no_animation=True, start_server=True)
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new_callable=AsyncMock,
                side_effect=RuntimeError("nope"),
            ),
        ):
            assert s._ensure_client() is False
            assert "Error starting server: nope" in capsys.readouterr().out


class TestDoAddInitializer:
    def test_no_args_prints_usage(self, shell, capsys):
        s, _ = shell
        s.do_add_initializer("")
        assert "Usage" in capsys.readouterr().out

    def test_file_not_found(self, shell, capsys):
        s, _ = shell
        s.do_add_initializer("/nonexistent/_xyz_not_a_file.py")
        assert "File not found" in capsys.readouterr().out

    def test_success_path(self, shell, tmp_path, capsys):
        s, client = shell
        script = tmp_path / "my_init.py"
        script.write_text("def init(): pass")
        client.register_initializer_async = AsyncMock(return_value={"status": "ok"})
        s.do_add_initializer(str(script))
        assert "Registered initializer 'my_init'" in capsys.readouterr().out
        client.register_initializer_async.assert_awaited_once()

    def test_success_path_reads_source_as_utf8(self, shell, tmp_path, capsys):
        """Initializer source is UTF-8 (PEP 3120), not the machine's locale encoding."""
        s, client = shell
        script = tmp_path / "utf8_init.py"
        script.write_bytes(UTF8_INITIALIZER_SOURCE.encode("utf-8"))
        client.register_initializer_async = AsyncMock(return_value={"status": "ok"})

        s.do_add_initializer(str(script))

        assert "Registered initializer 'utf8_init'" in capsys.readouterr().out
        assert client.register_initializer_async.await_args.kwargs["script_content"] == UTF8_INITIALIZER_SOURCE

    def test_reads_script_with_explicit_utf8_encoding(self, shell, tmp_path):
        s, client = shell
        script = tmp_path / "utf8_init.py"
        script.write_bytes(UTF8_INITIALIZER_SOURCE.encode("utf-8"))
        client.register_initializer_async = AsyncMock(return_value={"status": "ok"})

        with patch.object(pyrit_shell.Path, "read_text", autospec=True, return_value="x = 1") as read_text_mock:
            s.do_add_initializer(str(script))

        assert read_text_mock.call_args.kwargs.get("encoding") == "utf-8"

    def test_success_with_quoted_path_containing_spaces(self, shell, tmp_path, capsys):
        s, client = shell
        script_dir = tmp_path / "initializer scripts"
        script_dir.mkdir()
        script = script_dir / "my_init.py"
        script.write_text("def init(): pass")
        client.register_initializer_async = AsyncMock(return_value={"status": "ok"})

        s.do_add_initializer(f'"{script}"')

        assert "Registered initializer 'my_init'" in capsys.readouterr().out
        client.register_initializer_async.assert_awaited_once_with(name="my_init", script_content="def init(): pass")

    def test_malformed_path_quote(self, shell, capsys):
        s, client = shell
        client.register_initializer_async = AsyncMock(return_value={"status": "ok"})

        s.do_add_initializer('"unterminated')

        assert "Error parsing initializer paths" in capsys.readouterr().out
        client.register_initializer_async.assert_not_called()

    def test_success_with_multiple_quoted_paths(self, shell, tmp_path, capsys):
        s, client = shell
        script_dir = tmp_path / "initializer scripts"
        script_dir.mkdir()
        first = script_dir / "first_init.py"
        second = script_dir / "second_init.py"
        first.write_text("def init(): pass")
        second.write_text("def init(): pass")
        client.register_initializer_async = AsyncMock(return_value={"status": "ok"})

        s.do_add_initializer(f'"{first}" "{second}"')

        out = capsys.readouterr().out
        assert "Registered initializer 'first_init'" in out
        assert "Registered initializer 'second_init'" in out
        assert client.register_initializer_async.await_count == 2

    def test_server_not_available_error(self, shell, tmp_path, capsys):
        from pyrit.cli.api_client import ServerNotAvailableError

        s, client = shell
        script = tmp_path / "init.py"
        script.write_text("x = 1")
        client.register_initializer_async = AsyncMock(side_effect=ServerNotAvailableError("server gone"))
        s.do_add_initializer(str(script))
        assert "server gone" in capsys.readouterr().out

    def test_generic_error(self, shell, tmp_path, capsys):
        s, client = shell
        script = tmp_path / "init.py"
        script.write_text("x = 1")
        client.register_initializer_async = AsyncMock(side_effect=RuntimeError("boom"))
        s.do_add_initializer(str(script))
        assert "Error registering initializer: boom" in capsys.readouterr().out


class TestDoRun:
    @staticmethod
    def _run_payload(status="COMPLETED"):
        """Build a typed ScenarioRunSummary for use as a mock return value."""
        from datetime import datetime

        from pyrit.models import ScenarioRunState
        from pyrit.models.catalog import ScenarioRunSummary

        now = datetime(2025, 1, 1, tzinfo=UTC)
        return ScenarioRunSummary(
            scenario_result_id="rid-1",
            scenario_name="foo",
            scenario_version=0,
            status=ScenarioRunState(status),
            created_at=now,
            updated_at=now,
        )

    @staticmethod
    def _empty_scenario_result():
        """Build a minimal ScenarioResult for use as get_scenario_run_results_async return."""
        from pyrit.models import ScenarioRunState

        return make_scenario_result(
            scenario_name="foo",
            objective_target_identifier=None,
            objective_scorer_identifier=None,
            attack_results={},
            scenario_run_state=ScenarioRunState.COMPLETED,
        )

    def test_run_invalid_arguments(self, shell, capsys):
        s, _ = shell
        with patch("pyrit.cli._cli_args.parse_run_arguments", side_effect=ValueError("bad")):
            s.do_run("foo --target t")
        assert "Error: bad" in capsys.readouterr().out

    def test_run_start_failure(self, shell, capsys):
        s, client = shell
        client.start_scenario_run_async = AsyncMock(side_effect=RuntimeError("nope"))
        with patch(
            "pyrit.cli._cli_args.parse_run_arguments",
            return_value={"scenario_name": "foo", "target": "t"},
        ):
            s.do_run("foo --target t")
        out = capsys.readouterr().out
        assert "The scenario could not be started." in out
        assert "Error (RuntimeError): nope" in out

    def test_run_poll_compatibility_failure_returns_to_shell(self, shell, capsys):
        from pyrit.cli.api_client import CompatibilityError

        shell_instance, client = shell
        client.start_scenario_run_async.return_value = self._run_payload()
        client.get_scenario_run_async.side_effect = CompatibilityError("Backend changed")
        with patch(
            "pyrit.cli._cli_args.parse_run_arguments",
            return_value={"scenario_name": "foo", "target": "t"},
        ):
            shell_instance.do_run("foo --target t")
        output = capsys.readouterr().out
        assert "CompatibilityError" in output
        assert "Returning to shell" in output
        assert "server run may still be active" in output
        client.start_scenario_run_async.assert_awaited_once()
        client.get_scenario_run_async.assert_awaited_once()
        client.cancel_scenario_run_async.assert_not_awaited()

    def test_run_start_failure_read_timeout_reports_type_and_hint(self, shell, capsys):
        """A ReadTimeout stringifies to '', so the type and a hint have to carry the message."""
        import httpx

        s, client = shell
        client.start_scenario_run_async = AsyncMock(side_effect=httpx.ReadTimeout(""))
        with patch(
            "pyrit.cli._cli_args.parse_run_arguments",
            return_value={"scenario_name": "foo", "target": "t"},
        ):
            s.do_run("foo --target t")
        out = capsys.readouterr().out
        assert "ReadTimeout" in out
        assert "blocked event loop" in out
        assert "unknown whether the run started" in out
        assert "could not be started" not in out
        assert "scenario-history" in out
        # The shell has no --request-timeout option, so it must not advise passing one.
        assert "--request-timeout" not in out

    def test_run_results_failure_read_timeout_omits_unsupported_flag(self, shell, capsys):
        """The results fetch uses the request timeout, so it needs its own shell-specific hint."""
        import httpx

        s, client = shell
        client.start_scenario_run_async = AsyncMock(return_value=self._run_payload())
        client.get_scenario_run_async = AsyncMock(return_value=self._run_payload("COMPLETED"))
        client.get_scenario_run_results_async = AsyncMock(side_effect=httpx.ReadTimeout(""))
        with patch(
            "pyrit.cli._cli_args.parse_run_arguments",
            return_value={"scenario_name": "foo", "target": "t"},
        ):
            s.do_run("foo --target t")
        out = capsys.readouterr().out
        assert "ReadTimeout" in out
        assert "scenario-results" in out
        assert "--request-timeout" not in out

    def test_run_completed_path_with_results(self, shell, capsys):
        s, client = shell
        client.start_scenario_run_async = AsyncMock(return_value=self._run_payload())
        client.get_scenario_run_async = AsyncMock(return_value=self._run_payload("COMPLETED"))
        client.get_scenario_run_results_async = AsyncMock(return_value=self._empty_scenario_result())
        with (
            patch(
                "pyrit.cli._cli_args.parse_run_arguments",
                return_value={
                    "scenario_name": "foo",
                    "target": "t",
                    "initializers": ["a", {"name": "b", "args": {"x": 1}}],
                    "scenario_techniques": ["s1"],
                    "max_concurrency": 2,
                    "max_retries": 3,
                    "memory_labels": {"k": "v"},
                    "dataset_names": ["d1"],
                    "max_dataset_size": 5,
                    "dataset_filters": [("harm_categories", "cyber"), ("data_types", "text")],
                },
            ),
            patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock),
            patch("pyrit.cli._output.print_scenario_run_progress"),
            patch("pyrit.cli._output.print_scenario_run_summary"),
            patch("time.sleep"),
        ):
            s.do_run("foo --target t")
        sent = client.start_scenario_run_async.call_args.kwargs["request"]
        assert sent.initializers == ["a", "b"]
        assert sent.initializer_args == {"b": {"x": 1}}
        assert sent.techniques == ["s1"]
        assert sent.max_concurrency == 2
        assert sent.max_retries == 3
        assert sent.labels == {"k": "v"}
        assert sent.dataset_names == ["d1"]
        assert sent.max_dataset_size == 5
        assert sent.dataset_filters == {"harm_categories": ["cyber"], "data_types": ["text"]}

    def test_run_failed_status_calls_summary(self, shell):
        s, client = shell
        client.start_scenario_run_async = AsyncMock(return_value=self._run_payload())
        client.get_scenario_run_async = AsyncMock(return_value=self._run_payload("FAILED"))
        with (
            patch(
                "pyrit.cli._cli_args.parse_run_arguments",
                return_value={"scenario_name": "foo", "target": "t"},
            ),
            patch("pyrit.cli._output.print_scenario_run_progress"),
            patch("pyrit.cli._output.print_scenario_run_summary") as mock_summary,
            patch("time.sleep"),
        ):
            s.do_run("foo --target t")
        mock_summary.assert_called_once()

    def test_run_completed_fallback_to_summary_on_results_error(self, shell):
        s, client = shell
        client.start_scenario_run_async = AsyncMock(return_value=self._run_payload())
        client.get_scenario_run_async = AsyncMock(return_value=self._run_payload("COMPLETED"))
        client.get_scenario_run_results_async = AsyncMock(side_effect=RuntimeError("nope"))
        with (
            patch(
                "pyrit.cli._cli_args.parse_run_arguments",
                return_value={"scenario_name": "foo", "target": "t"},
            ),
            patch("pyrit.cli._output.print_scenario_run_progress"),
            patch("pyrit.cli._output.print_scenario_run_summary") as mock_summary,
            patch("time.sleep"),
        ):
            s.do_run("foo --target t")
        mock_summary.assert_called_once()

    def test_run_keyboard_interrupt_cancels(self, shell, capsys):
        s, client = shell
        client.start_scenario_run_async = AsyncMock(return_value=self._run_payload())
        # Use MagicMock so KeyboardInterrupt raises synchronously on call —
        # this simulates Ctrl+C arriving between polling iterations, matching
        # how signals are delivered to the shell's main thread in production.
        client.get_scenario_run_async = MagicMock(side_effect=KeyboardInterrupt)
        client.cancel_scenario_run_async = AsyncMock(return_value=None)
        with (
            patch(
                "pyrit.cli._cli_args.parse_run_arguments",
                return_value={"scenario_name": "foo", "target": "t"},
            ),
            patch("pyrit.cli._output.print_scenario_run_progress"),
            patch("time.sleep"),
        ):
            s.do_run("foo --target t")
        client.cancel_scenario_run_async.assert_awaited_once()
        assert "cancelled" in capsys.readouterr().out.lower()

    def test_run_keyboard_interrupt_cancel_fails_warns(self, shell, capsys):
        s, client = shell
        client.start_scenario_run_async = AsyncMock(return_value=self._run_payload())
        client.get_scenario_run_async = MagicMock(side_effect=KeyboardInterrupt)
        client.cancel_scenario_run_async = AsyncMock(side_effect=RuntimeError("offline"))
        with (
            patch(
                "pyrit.cli._cli_args.parse_run_arguments",
                return_value={"scenario_name": "foo", "target": "t"},
            ),
            patch("pyrit.cli._output.print_scenario_run_progress"),
            patch("time.sleep"),
        ):
            s.do_run("foo --target t")
        assert "could not cancel" in capsys.readouterr().out.lower()


class TestListErrors:
    def test_list_scenarios_error(self, shell, capsys):
        s, client = shell
        client.list_scenarios_async = AsyncMock(side_effect=RuntimeError("x"))
        s.do_list_scenarios("")
        assert "Error listing scenarios" in capsys.readouterr().out

    def test_list_initializers_error(self, shell, capsys):
        s, client = shell
        client.list_initializers_async = AsyncMock(side_effect=RuntimeError("x"))
        s.do_list_initializers("")
        assert "Error listing initializers" in capsys.readouterr().out

    def test_list_targets_error(self, shell, capsys):
        s, client = shell
        client.list_targets_async = AsyncMock(side_effect=RuntimeError("x"))
        s.do_list_targets("")
        assert "Error listing targets" in capsys.readouterr().out

    def test_list_converters_error(self, shell, capsys):
        s, client = shell
        client.list_converters_async = AsyncMock(side_effect=RuntimeError("x"))
        s.do_list_converters("")
        assert "Error listing converters" in capsys.readouterr().out

    def test_scenario_history_error(self, shell, capsys):
        s, client = shell
        client.list_scenario_runs_async = AsyncMock(side_effect=RuntimeError("x"))
        s.do_scenario_history("")
        assert "Error" in capsys.readouterr().out


class TestScenarioResultsAndHelp:
    def test_scenario_results_empty_completed_run(self, shell):
        from pyrit.models import ScenarioRunState

        s, client = shell
        empty_result = make_scenario_result(
            scenario_name="foo",
            objective_target_identifier=None,
            objective_scorer_identifier=None,
            attack_results={},
            scenario_run_state=ScenarioRunState.COMPLETED,
        )
        client.get_scenario_run_results_async = AsyncMock(return_value=empty_result)
        with patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock) as mock_print:
            s.do_scenario_results("rid-1")
        mock_print.assert_awaited_once()

    def test_scenario_history_read_timeout_is_not_blank(self, shell, capsys):
        """The run hints send users here, so a bare ReadTimeout must not print an empty error."""
        import httpx

        s, client = shell
        client.list_scenario_runs_async = AsyncMock(side_effect=httpx.ReadTimeout(""))
        s.do_scenario_history("")
        out = capsys.readouterr().out
        assert "ReadTimeout" in out
        assert "--request-timeout" not in out

    def test_scenario_results_read_timeout_is_not_blank(self, shell, capsys):
        """Same for the results command the completed-run hint points at."""
        import httpx

        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(side_effect=httpx.ReadTimeout(""))
        s.do_scenario_results("rid-1")
        out = capsys.readouterr().out
        assert "ReadTimeout" in out
        assert "--request-timeout" not in out

    def test_do_help_with_arg_normalizes_hyphen(self, shell):
        s, _ = shell
        with patch("cmd.Cmd.do_help") as mock_help:
            s.do_help("list-scenarios")
        mock_help.assert_called_once_with("list_scenarios")

    def test_do_help_no_arg(self, shell, capsys):
        s, _ = shell
        with patch("cmd.Cmd.do_help"):
            s.do_help("")
        assert "Use 'help <command>'" in capsys.readouterr().out


class TestServerManagement:
    def test_start_server_already_running(self, make_shell, capsys):
        s = make_shell(no_animation=True)
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("pyrit.cli.api_client.PyRITApiClient") as mock_client_class,
        ):
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_class.return_value = mock_client
            s.do_start_server("")
        assert "already running" in capsys.readouterr().out
        assert s._api_client is mock_client

    def test_start_server_launch_success(self, make_shell):
        s = make_shell(no_animation=True)
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new_callable=AsyncMock,
            ) as mock_start,
            patch("pyrit.cli.api_client.PyRITApiClient") as mock_client_class,
        ):
            mock_start.return_value = "http://localhost:8000"
            mock_client = AsyncMock()
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client_class.return_value = mock_client
            s.do_start_server("")
        assert s._base_url == "http://localhost:8000"

    def test_start_server_authentication_failure_stays_in_repl(self, make_shell, capsys):
        from pyrit.cli._auth import CliAuthenticationError

        s = make_shell(no_animation=True)
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("pyrit.cli.api_client.PyRITApiClient") as mock_client_class,
        ):
            mock_client = MagicMock()
            mock_client.__aenter__ = AsyncMock(side_effect=CliAuthenticationError("login failed"))
            mock_client_class.return_value = mock_client

            s.do_start_server("")

        assert s._api_client is None
        assert "login failed" in capsys.readouterr().out

    def test_start_server_launch_replaces_existing_client(self, make_shell):
        s = make_shell(no_animation=True)
        existing = AsyncMock()
        existing.close_async = AsyncMock()
        s._api_client = existing
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new_callable=AsyncMock,
            ) as mock_start,
            patch("pyrit.cli.api_client.PyRITApiClient") as mock_client_class,
        ):
            mock_start.return_value = "http://localhost:8000"
            new_client = AsyncMock()
            new_client.__aenter__ = AsyncMock(return_value=new_client)
            mock_client_class.return_value = new_client
            s.do_start_server("")
        existing.close_async.assert_awaited_once()
        assert s._api_client is new_client

    def test_start_server_launch_failure(self, make_shell, capsys):
        s = make_shell(no_animation=True)
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new_callable=AsyncMock,
                side_effect=RuntimeError("nope"),
            ),
        ):
            s.do_start_server("")
        assert "nope" in capsys.readouterr().out

    def test_stop_server_with_owned_launcher(self, shell, capsys):
        s, client = shell
        launcher = MagicMock()
        s._launcher = launcher
        s.do_stop_server("")
        launcher.stop.assert_called_once()
        assert "Server stopped" in capsys.readouterr().out
        assert s._launcher is None
        assert s._api_client is None

    def test_stop_server_by_port_success(self, shell, capsys):
        s, _ = shell
        s._base_url = "http://localhost:8000"
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch("pyrit.cli._server_launcher.stop_server_on_port", return_value=True),
        ):
            s.do_stop_server("")
        assert "stopped" in capsys.readouterr().out

    def test_stop_server_by_port_skips_when_no_pyrit_backend(self, shell, capsys):
        s, _ = shell
        s._base_url = "http://localhost:8000"
        with (
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new_callable=AsyncMock,
                return_value=False,
            ),
            patch("pyrit.cli._server_launcher.stop_server_on_port") as mock_stop,
        ):
            s.do_stop_server("")
        mock_stop.assert_not_called()
        assert "not stopping" in capsys.readouterr().out


def _attacks_scenario_result():
    """Build a ScenarioResult carrying two attacks for the 'attacks' view tests."""
    import uuid

    from pyrit.models import AttackOutcome, AttackResult, ScenarioRunState

    def _attack(objective, outcome):
        return AttackResult(conversation_id=str(uuid.uuid4()), objective=objective, outcome=outcome)

    return make_scenario_result(
        scenario_name="foo",
        objective_target_identifier=None,
        objective_scorer_identifier=None,
        attack_results={
            "tech_a": [_attack("obj-alpha", AttackOutcome.SUCCESS)],
            "tech_b": [_attack("obj-beta", AttackOutcome.FAILURE)],
        },
        scenario_run_state=ScenarioRunState.COMPLETED,
    )


class TestDoScenarioResults:
    """Tests for the ``scenario-results`` command."""

    def test_no_args_prints_usage(self, shell, capsys):
        s, _ = shell
        s.do_scenario_results("")
        assert "Usage: scenario-results" in capsys.readouterr().out

    def test_overview_delegates_to_scenario_printer(self, shell):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(return_value=_attacks_scenario_result())
        with patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock) as mock_print:
            s.do_scenario_results("rid-1")
        client.get_scenario_run_results_async.assert_awaited_once_with(scenario_result_id="rid-1")
        mock_print.assert_awaited_once()

    def test_attacks_view_prints_table(self, shell, capsys):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(return_value=_attacks_scenario_result())
        s.do_scenario_results("rid-1 --view attacks")
        out = capsys.readouterr().out
        assert "obj-alpha" in out
        assert "obj-beta" in out
        assert "tech_a" in out

    def test_attacks_view_respects_limit(self, shell, capsys):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(return_value=_attacks_scenario_result())
        s.do_scenario_results("rid-1 --view attacks --limit 1")
        assert "Showing 1 of 2" in capsys.readouterr().out

    def test_conversations_view_fetches_and_prints(self, shell, capsys):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(return_value=_attacks_scenario_result())
        client.get_conversation_messages_async = AsyncMock(
            return_value={
                "messages": [
                    {"role": "user", "turn_number": 0, "message_pieces": [{"converted_value": "do it"}]},
                ]
            }
        )
        s.do_scenario_results("rid-1 --view conversations")
        out = capsys.readouterr().out
        assert "Conversations" in out
        assert "do it" in out
        assert client.get_conversation_messages_async.await_count == 2

    def test_unknown_view_does_not_fall_back_to_conversations(self, shell, capsys):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(return_value=_attacks_scenario_result())
        unknown_view: Any = "future_view"
        with (
            patch("pyrit.cli._results.resolve_view", return_value=unknown_view),
            patch("pyrit.cli._output.print_conversations_async", new_callable=AsyncMock) as mock_conversations,
        ):
            s.do_scenario_results("rid-1")
        assert "future_view" in capsys.readouterr().out
        mock_conversations.assert_not_awaited()

    def test_full_view_prints_overview_then_transcripts(self, shell, capsys):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(return_value=_attacks_scenario_result())
        client.get_conversation_messages_async = AsyncMock(return_value={"messages": []})
        s.do_scenario_results("rid-1 --view full")
        out = capsys.readouterr().out
        assert "SCENARIO RESULTS" in out
        assert "Conversations" in out
        assert "▼ Attack Results" not in out

    def test_conversations_view_reports_fetch_error(self, shell, capsys):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(return_value=_attacks_scenario_result())
        client.get_conversation_messages_async = AsyncMock(side_effect=RuntimeError("nope"))
        s.do_scenario_results("rid-1 --view conversations")
        assert "Error (RuntimeError): nope" in capsys.readouterr().out

    def test_fetch_error_is_reported(self, shell, capsys):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(side_effect=RuntimeError("nope"))
        s.do_scenario_results("rid-1")
        assert "Error (RuntimeError): nope" in capsys.readouterr().out

    def test_html_format_writes_full_report(self, shell, tmp_path):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(return_value=_attacks_scenario_result())
        client.get_conversation_messages_async = AsyncMock(return_value={"messages": []})
        out_file = tmp_path / "report.html"
        s.do_scenario_results(f'rid-1 --view full --format html --output "{out_file}"')
        assert out_file.read_text(encoding="utf-8").lstrip().startswith("<!DOCTYPE html>")

    @pytest.mark.skipif(sys.platform != "win32", reason="Backslash path separators are Windows-specific")
    def test_html_format_preserves_unquoted_windows_relative_path(self, shell, tmp_path, monkeypatch):
        s, client = shell
        client.get_scenario_run_results_async = AsyncMock(return_value=_attacks_scenario_result())
        client.get_conversation_messages_async = AsyncMock(return_value={"messages": []})
        reports_dir = tmp_path / "reports"
        reports_dir.mkdir()
        monkeypatch.chdir(tmp_path)
        s.do_scenario_results(r"rid-1 --view full --format html --output reports\run1.html")
        assert (reports_dir / "run1.html").read_text(encoding="utf-8").lstrip().startswith("<!DOCTYPE html>")

    def test_html_format_without_output_errors(self, shell, capsys):
        s, _ = shell
        s.do_scenario_results("rid-1 --format html")
        assert "Error" in capsys.readouterr().out

    def test_stop_server_close_client_swallows_errors(self, shell):
        s, client = shell
        launcher = MagicMock()
        s._launcher = launcher
        client.close_async = AsyncMock(side_effect=RuntimeError("ignored"))
        s.do_stop_server("")
        assert s._api_client is None


class TestShellScenarioParamFlow:
    """Regression tests: shell.do_run must forward scenario-declared parameters."""

    @pytest.mark.parametrize(
        "flag",
        [
            "",
            " --max-dataset-size default",
            " --max-dataset-size all",
            " --max-dataset-size 7",
            " --max-dataset-size ''",
        ],
    )
    def test_run_preserves_total_limit_presence(
        self, *, shell: tuple[pyrit_shell.PyRITShell, AsyncMock], flag: str
    ) -> None:
        s, client = shell
        client.start_scenario_run_async = AsyncMock(return_value=TestDoRun._run_payload("CREATED"))
        client.get_scenario_run_async = AsyncMock(return_value=TestDoRun._run_payload("COMPLETED"))
        client.get_scenario_run_results_async = AsyncMock(return_value=TestDoRun._empty_scenario_result())
        with (
            patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock),
            patch("pyrit.cli._output.print_scenario_run_progress"),
            patch("time.sleep"),
        ):
            s.do_run(f"foo --target t{flag}")
        request = client.start_scenario_run_async.call_args.kwargs["request"]
        expected = 7 if flag.endswith("7") else "all" if flag.endswith("all") else "default"
        assert ("max_dataset_size" in request.model_fields_set) == bool(flag)
        assert request.max_dataset_size == expected

    def test_run_passes_scenario_declared_params(self, shell):
        s, client = shell
        client.get_scenario_async.return_value = client._make_typed_scenario(
            supported_parameters=[_sp(name="max_turns", description="...", param_type="str")],
        )
        client.start_scenario_run_async = AsyncMock(return_value=TestDoRun._run_payload("CREATED"))
        client.get_scenario_run_async = AsyncMock(return_value=TestDoRun._run_payload("COMPLETED"))
        client.get_scenario_run_results_async = AsyncMock(return_value=TestDoRun._empty_scenario_result())

        with (
            patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock),
            patch("pyrit.cli._output.print_scenario_run_progress"),
            patch("time.sleep"),
        ):
            s.do_run("foo --target t --max-turns 7")

        sent_request = client.start_scenario_run_async.call_args.kwargs["request"]
        assert sent_request.scenario_params == {"max_turns": "7"}

    def test_run_metadata_fetch_failure_aborts(self, shell, capsys):
        s, client = shell
        client.get_scenario_async = AsyncMock(side_effect=RuntimeError("net down"))
        s.do_run("foo --target t")
        assert "Error fetching scenario metadata" in capsys.readouterr().out

    def test_run_unknown_scenario_aborts(self, shell, capsys):
        s, client = shell
        client.get_scenario_async.return_value = None
        s.do_run("foo --target t")
        assert "not found on server" in capsys.readouterr().out

    def test_run_unknown_flag_for_scenario_with_declared_params_errors(self, shell, capsys):
        s, client = shell
        client.get_scenario_async.return_value = client._make_typed_scenario(
            supported_parameters=[_sp(name="max_turns", description="...", param_type="str")],
        )
        s.do_run("foo --target t --not-a-real-flag x")
        captured = capsys.readouterr().out
        assert "Unknown argument" in captured or "Error" in captured

    def test_run_fat_fingered_flag_with_no_scenario_params_errors(self, shell, capsys):
        """Even when the scenario declares no params, unknown flags must error (no silent no-op)."""
        s, client = shell
        client.get_scenario_async.return_value = client._make_typed_scenario(supported_parameters=[])
        s.do_run("foo --target t --initialization-scripts /nope.py")
        captured = capsys.readouterr().out
        assert "Unknown argument: --initialization-scripts" in captured
        client.start_scenario_run_async.assert_not_called()

    def test_run_fat_fingered_log_level_flag_errors(self, shell, capsys):
        """--log-level was a stale shell-only flag; passing it must now error."""
        s, client = shell
        client.get_scenario_async.return_value = client._make_typed_scenario(supported_parameters=[])
        s.do_run("foo --target t --log-level DEBUG")
        captured = capsys.readouterr().out
        assert "Unknown argument: --log-level" in captured
        client.start_scenario_run_async.assert_not_called()


class TestScenarioParamCoercionInShell:
    """Shell-side regression tests for typed scenario params from the catalog."""

    def test_shell_list_param_collects_multiple_values(self, shell):
        s, client = shell
        client.get_scenario_async.return_value = client._make_typed_scenario(
            supported_parameters=[_sp(name="items", description="list field", param_type="list[str]", is_list=True)],
        )
        client.start_scenario_run_async = AsyncMock(return_value=TestDoRun._run_payload("CREATED"))
        client.get_scenario_run_async = AsyncMock(return_value=TestDoRun._run_payload("COMPLETED"))
        client.get_scenario_run_results_async = AsyncMock(return_value=TestDoRun._empty_scenario_result())

        with (
            patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock),
            patch("pyrit.cli._output.print_scenario_run_progress"),
            patch("time.sleep"),
        ):
            s.do_run("foo --target t --items a b c")

        sent = client.start_scenario_run_async.call_args.kwargs["request"]
        assert sent.scenario_params == {"items": ["a", "b", "c"]}

    def test_shell_choices_rejected_before_request(self, shell, capsys):
        s, client = shell
        client.get_scenario_async.return_value = client._make_typed_scenario(
            supported_parameters=[_sp(name="mode", description="...", param_type="str", choices=["fast", "slow"])],
        )
        s.do_run("foo --target t --mode warp")
        out = capsys.readouterr().out
        # Parameter.coerce_value raises ValueError on out-of-choice values;
        # do_run surfaces these as "Error: ...".
        assert "Error" in out
        client.start_scenario_run_async.assert_not_called()


class TestSplitInitializerPaths:
    def test_posix_splits_on_whitespace(self):
        with patch.object(pyrit_shell.os, "name", "posix"):
            assert pyrit_shell._split_initializer_paths("/a/one.py /b/two.py") == [
                "/a/one.py",
                "/b/two.py",
            ]

    def test_posix_respects_quotes_with_spaces(self):
        with patch.object(pyrit_shell.os, "name", "posix"):
            assert pyrit_shell._split_initializer_paths('"/a b/one.py"') == ["/a b/one.py"]

    def test_windows_preserves_unquoted_backslash_path(self):
        with patch.object(pyrit_shell.os, "name", "nt"):
            assert pyrit_shell._split_initializer_paths(r"C:\Users\me\init.py") == [r"C:\Users\me\init.py"]

    def test_windows_quoted_path_with_spaces_strips_quotes(self):
        with patch.object(pyrit_shell.os, "name", "nt"):
            assert pyrit_shell._split_initializer_paths(r'"C:\a b\one.py"') == [r"C:\a b\one.py"]

    def test_windows_multiple_paths(self):
        with patch.object(pyrit_shell.os, "name", "nt"):
            result = pyrit_shell._split_initializer_paths(r'"C:\a b\one.py" C:\c\two.py')
            assert result == [r"C:\a b\one.py", r"C:\c\two.py"]

    @pytest.mark.parametrize("os_name", ["posix", "nt"])
    def test_unterminated_quote_raises(self, os_name):
        with patch.object(pyrit_shell.os, "name", os_name):
            with pytest.raises(ValueError):
                pyrit_shell._split_initializer_paths('"unterminated')


class TestSplitShellArgs:
    def test_posix_uses_standard_shlex_split(self):
        with patch.object(pyrit_shell.os, "name", "posix"):
            assert pyrit_shell._split_shell_args('rid-1 --output "/a b/r.html"') == [
                "rid-1",
                "--output",
                "/a b/r.html",
            ]

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (r"reports\run1.html", [r"reports\run1.html"]),
            (r"C:\Users\me\r.html", [r"C:\Users\me\r.html"]),
            (r'"C:\my dir\r.html"', [r"C:\my dir\r.html"]),
            (r"--output=C:\tmp\r.html", [r"--output=C:\tmp\r.html"]),
            (r'--output="C:\my dir\r.html"', [r"--output=C:\my dir\r.html"]),
            (r"\\srv\share\r.html", [r"\\srv\share\r.html"]),
            (r'"\\srv\share\r.html"', [r"\\srv\share\r.html"]),
            (r"C:\tmp\#1\r.html", [r"C:\tmp\#1\r.html"]),
            (r'"C:\my dir\"', ["C:\\my dir\\"]),
            (
                r"rid-1 --view full --format html --output C:\Users\me\r.html",
                ["rid-1", "--view", "full", "--format", "html", "--output", r"C:\Users\me\r.html"],
            ),
        ],
    )
    def test_windows_preserves_paths(self, raw, expected):
        with patch.object(pyrit_shell.os, "name", "nt"):
            assert pyrit_shell._split_shell_args(raw) == expected

    @pytest.mark.parametrize("os_name", ["posix", "nt"])
    def test_unterminated_quote_raises(self, os_name):
        with patch.object(pyrit_shell.os, "name", os_name):
            with pytest.raises(ValueError):
                pyrit_shell._split_shell_args('"unterminated')
