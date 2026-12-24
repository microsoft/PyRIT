# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Unit tests for the pyrit_scan CLI module (thin REST client).
"""

import asyncio
import logging
from argparse import Namespace
from contextlib import nullcontext
from datetime import UTC
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
import respx

from pyrit.cli import _config_reader as pyrit_scan_config_reader
from pyrit.cli import pyrit_scan
from pyrit.cli._cli_args import parse_run_arguments
from pyrit.models import Operation, Parameter, TargetCapabilities
from unit.mocks import make_scenario_result

# A valid UTF-8 initializer whose text is not pure ASCII. Decoded with a Windows ANSI code page
# this either mangles the prompt (cp1252) or raises UnicodeDecodeError (cp932/936/949/950).
UTF8_INITIALIZER_SOURCE = (
    "from pyrit.setup.pyrit_initializer import PyRITInitializer\n"
    'SYSTEM_PROMPT = "Réponds en français, café. 日本語でも回答してください。"\n'
)


def test_run_operation_id_reaches_typed_request() -> None:
    operation_id = uuid4()
    parsed = pyrit_scan._build_parser().parse_args(
        ["run", "test", "--target", "target", "--operation-id", str(operation_id)]
    )
    request = pyrit_scan._build_run_request(parsed_args=parsed, scenario_name="test")
    assert request.operation_id == operation_id
    assert request.labels is None


async def test_list_operations_prints_names_and_ids_async(capsys) -> None:
    operation = Operation(name="Directory")
    client = MagicMock(list_operations_async=AsyncMock(return_value=[operation]))
    parsed = pyrit_scan._build_parser().parse_args(["list-operations"])
    assert await pyrit_scan._handle_list_commands_async(client=client, parsed_args=parsed) == 0
    output = capsys.readouterr().out
    assert operation.name in output
    assert str(operation.id) in output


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


@pytest.mark.parametrize("stage", ["entry", "poll"])
def test_compatibility_failure_exits_without_replay(stage, capsys):
    from pyrit.cli.api_client import CompatibilityError

    client = _mock_api_client()
    if stage == "entry":
        client.__aenter__.side_effect = CompatibilityError("Wrong build")
    else:
        client.get_scenario_run_async.side_effect = CompatibilityError("Backend changed")
    with (
        patch("pyrit.cli.api_client.PyRITApiClient", return_value=client),
        patch("pyrit.cli._server_launcher.ServerLauncher.probe_health_async", AsyncMock(return_value=True)),
    ):
        assert pyrit_scan.main(["run", "test_scenario", "--target", "t"]) == 1
    output = capsys.readouterr().out
    assert "CompatibilityError" in output
    assert "same PyRIT build" in output
    assert "No request was automatically replayed" in output
    client.cancel_scenario_run_async.assert_not_awaited()
    if stage == "entry":
        client.start_scenario_run_async.assert_not_awaited()
    else:
        client.start_scenario_run_async.assert_awaited_once()
        client.get_scenario_run_async.assert_awaited_once()
        assert "server run may still be active" in output


def test_run_scenario_cancellation_requests_server_cancellation(capsys):
    client = _mock_api_client()
    with (
        patch("pyrit.cli.api_client.PyRITApiClient", return_value=client),
        patch("pyrit.cli._server_launcher.ServerLauncher.probe_health_async", new=AsyncMock(return_value=True)),
        patch.object(pyrit_scan, "_poll_until_terminal_async", new=AsyncMock(side_effect=asyncio.CancelledError)),
    ):
        exit_code = pyrit_scan.main(["run", "test_scenario", "--target", "t"])

    assert exit_code == 1
    client.cancel_scenario_run_async.assert_awaited_once_with(scenario_result_id="test-id-123")
    assert "Cancellation request sent to server." in capsys.readouterr().out


def test_dataset_filter_help_covers_every_request_model_key():
    """
    The frontend per-key ``--dataset-filters`` help must describe exactly the server-side allow-list.

    A missing key means a filter the request model accepts has no CLI help (and, by design, no
    documented semantics); an extra key means the CLI advertises a filter the server rejects.
    Adding to ``DATASET_FILTERS`` therefore forces adding a ``_DATASET_FILTER_HELP`` entry, where
    the surrounding entries model the one-line semantics note to write.
    """
    from pyrit.cli._cli_args import _DATASET_FILTER_HELP
    from pyrit.models.catalog.scenario import DATASET_FILTERS

    assert set(_DATASET_FILTER_HELP) == DATASET_FILTERS
    assert all(_DATASET_FILTER_HELP.values()), "every dataset filter key needs a semantics note"


class TestParseArgs:
    """Tests for parse_args with the subcommand model."""

    def test_run_scenario_name(self):
        args = pyrit_scan.parse_args(["run", "test_scenario"])
        assert args.command == "run"
        assert args.scenario_name == "test_scenario"
        assert args.log_level == logging.WARNING

    def test_list_scenarios_verb(self):
        assert pyrit_scan.parse_args(["list-scenarios"]).command == "list-scenarios"

    def test_list_initializers_verb(self):
        assert pyrit_scan.parse_args(["list-initializers"]).command == "list-initializers"

    def test_list_targets_verb(self):
        assert pyrit_scan.parse_args(["list-targets"]).command == "list-targets"

    def test_list_converters_verb(self):
        assert pyrit_scan.parse_args(["list-converters"]).command == "list-converters"

    def test_list_datasets_verb(self):
        assert pyrit_scan.parse_args(["list-datasets"]).command == "list-datasets"

    def test_add_initializer_verb(self):
        args = pyrit_scan.parse_args(["add-initializer", "script1.py", "script2.py"])
        assert args.command == "add-initializer"
        assert args.files == ["script1.py", "script2.py"]

    def test_stop_server_verb(self):
        assert pyrit_scan.parse_args(["stop-server"]).command == "stop-server"

    def test_start_server_verb(self):
        assert pyrit_scan.parse_args(["start-server"]).command == "start-server"

    def test_scenario_history_verb_default_limit(self):
        args = pyrit_scan.parse_args(["scenario-history"])
        assert args.command == "scenario-history"
        assert args.limit == 10

    def test_scenario_history_verb_custom_limit(self):
        assert pyrit_scan.parse_args(["scenario-history", "25"]).limit == 25

    def test_no_command_is_none(self):
        assert pyrit_scan.parse_args([]).command is None

    def test_run_with_log_level(self):
        args = pyrit_scan.parse_args(["run", "test_scenario", "--log-level", "DEBUG"])
        assert args.log_level == logging.DEBUG

    def test_run_with_initializers(self):
        args = pyrit_scan.parse_args(["run", "test_scenario", "--initializers", "init1", "init2"])
        assert args.initializers == ["init1", "init2"]

    def test_run_with_techniques(self):
        args = pyrit_scan.parse_args(["run", "test_scenario", "--techniques", "s1", "s2"])
        assert args.scenario_techniques == ["s1", "s2"]

    def test_run_with_techniques_short_flag(self):
        args = pyrit_scan.parse_args(["run", "test_scenario", "-t", "s1", "s2"])
        assert args.scenario_techniques == ["s1", "s2"]

    def test_run_with_max_concurrency(self):
        args = pyrit_scan.parse_args(["run", "test_scenario", "--max-concurrency", "5"])
        assert args.max_concurrency == 5

    def test_run_with_max_retries(self):
        args = pyrit_scan.parse_args(["run", "test_scenario", "--max-retries", "3"])
        assert args.max_retries == 3

    def test_run_with_memory_labels(self):
        args = pyrit_scan.parse_args(["run", "test_scenario", "--memory-labels", '{"key":"value"}'])
        assert args.memory_labels == '{"key":"value"}'

    def test_run_with_dataset_filters(self):
        args = pyrit_scan.parse_args(
            ["run", "test_scenario", "--dataset-filters", "harm_categories=cyber", "data_types=text"]
        )
        assert args.dataset_filters == [("harm_categories", "cyber"), ("data_types", "text")]

    def test_run_dataset_filter_without_equals_errors(self):
        with pytest.raises(SystemExit):
            pyrit_scan.parse_args(["run", "test_scenario", "--dataset-filters", "harm_categories"])

    def test_run_complex_command(self):
        args = pyrit_scan.parse_args(
            [
                "run",
                "encoding_scenario",
                "--log-level",
                "INFO",
                "--initializers",
                "openai_target",
                "--techniques",
                "base64",
                "rot13",
                "--max-concurrency",
                "10",
                "--max-retries",
                "5",
                "--memory-labels",
                '{"env":"test"}',
            ]
        )
        assert args.scenario_name == "encoding_scenario"
        assert args.log_level == logging.INFO
        assert args.initializers == ["openai_target"]
        assert args.scenario_techniques == ["base64", "rot13"]
        assert args.max_concurrency == 10
        assert args.max_retries == 5

    def test_run_invalid_log_level(self):
        with pytest.raises(SystemExit):
            pyrit_scan.parse_args(["run", "test_scenario", "--log-level", "INVALID"])

    def test_run_invalid_max_concurrency(self):
        with pytest.raises(SystemExit):
            pyrit_scan.parse_args(["run", "test_scenario", "--max-concurrency", "0"])

    def test_run_invalid_max_retries(self):
        with pytest.raises(SystemExit):
            pyrit_scan.parse_args(["run", "test_scenario", "--max-retries", "-1"])

    def test_help_flag(self):
        with pytest.raises(SystemExit) as exc_info:
            pyrit_scan.parse_args(["--help"])
        assert exc_info.value.code == 0

    def test_run_with_target(self):
        args = pyrit_scan.parse_args(["run", "test_scenario", "--target", "my_target"])
        assert args.target == "my_target"

    def test_run_target_default_is_none(self):
        args = pyrit_scan.parse_args(["run", "test_scenario"])
        assert args.target is None

    def test_list_with_server_url(self):
        args = pyrit_scan.parse_args(["list-scenarios", "--server-url", "http://remote:9000"])
        assert args.server_url == "http://remote:9000"

    def test_list_with_auth_mode(self):
        args = pyrit_scan.parse_args(["list-scenarios", "--auth-mode", "device_code"])
        assert args.auth_mode == "device_code"

    def test_list_rejects_invalid_auth_mode(self):
        with pytest.raises(SystemExit):
            pyrit_scan.parse_args(["list-scenarios", "--auth-mode", "interactive"])

    def test_global_flag_before_verb(self):
        args = pyrit_scan.parse_args(["--server-url", "http://remote:9000", "list-scenarios"])
        assert args.command == "list-scenarios"
        assert args.server_url == "http://remote:9000"

    def test_list_with_start_server(self):
        args = pyrit_scan.parse_args(["list-scenarios", "--start-server"])
        assert args.start_server is True

    def test_list_with_request_timeout(self):
        args = pyrit_scan.parse_args(["list-scenarios", "--request-timeout", "30"])
        assert args.request_timeout == 30

    def test_list_with_fractional_request_timeout(self):
        args = pyrit_scan.parse_args(["list-targets", "--request-timeout", "0.5"])
        assert args.request_timeout == 0.5

    @pytest.mark.parametrize("value", ["0", "-1", "inf", "nan", "slow"])
    def test_list_rejects_invalid_request_timeout(self, value):
        with pytest.raises(SystemExit) as exc_info:
            pyrit_scan.parse_args(["list-targets", "--request-timeout", value])
        assert exc_info.value.code == 2

    def test_start_server_with_startup_timeout(self):
        args = pyrit_scan.parse_args(["start-server", "--startup-timeout", "45.5"])
        assert args.startup_timeout == 45.5


class TestGlobalOptionScoping:
    """Options are scoped to the commands that use them; unsupported combos are rejected."""

    def test_top_level_help_with_global_option_shows_root_help(self, capsys, recwarn):
        with pytest.raises(SystemExit) as exc_info:
            pyrit_scan.parse_args(["--server-url", "http://x", "--help"])
        assert exc_info.value.code == 0
        out = capsys.readouterr().out
        assert "<command>" in out
        assert not [w for w in recwarn if issubclass(w.category, DeprecationWarning)]

    def test_stop_server_rejects_start_server(self):
        assert pyrit_scan.main(["stop-server", "--start-server"]) == 2

    def test_stop_server_rejects_request_timeout(self):
        assert pyrit_scan.main(["stop-server", "--request-timeout", "7"]) == 2

    def test_start_server_rejects_request_timeout(self):
        assert pyrit_scan.main(["start-server", "--request-timeout", "7"]) == 2


class TestClientHandlerTable:
    """The client-dispatch table must stay in sync with the registered verbs."""

    def test_client_handlers_cover_every_post_client_verb(self):
        # _dispatch_with_client_async indexes _CLIENT_HANDLERS directly, so a client verb
        # without a handler would KeyError at runtime. start-server/stop-server run before a
        # client is opened and are handled in _run_async, so they are the only exclusions.
        pre_client_verbs = {"start-server", "stop-server"}
        expected = set(pyrit_scan._KNOWN_VERBS) - pre_client_verbs
        assert set(pyrit_scan._CLIENT_HANDLERS) == expected


class TestVerbPlacement:
    """Global options work before or after the verb; arguments without a verb are a usage error."""

    def test_new_style_verb(self):
        args = pyrit_scan.parse_args(["list-scenarios"])
        assert args.command == "list-scenarios"

    def test_global_before_verb_moves_verb_to_front(self):
        args = pyrit_scan.parse_args(["--server-url", "http://x", "list-scenarios"])
        assert args.command == "list-scenarios"
        assert args.server_url == "http://x"

    def test_start_server_verb_with_benchmark_pipeline_options(self):
        # The form .azuredevops/adversarial-benchmark.yml uses.
        args = pyrit_scan.parse_args(
            ["start-server", "--config-file", "conf.yaml", "--log-level", "INFO", "--startup-timeout", "180"]
        )
        assert args.command == "start-server"
        assert args.startup_timeout == 180
        assert not args._unknown_args

    def test_start_server_modifier_before_verb(self):
        args = pyrit_scan.parse_args(["--start-server", "list-targets"])
        assert args.command == "list-targets"
        assert args.start_server is True

    @pytest.mark.parametrize(
        "argv",
        [
            ["--list-scenarios"],
            ["--list-initializers"],
            ["--list-targets"],
            ["--list-converters"],
            ["--list-datasets"],
            ["--add-initializer", "a.py", "b.py"],
            ["--stop-server"],
            ["--server-url", "http://x", "--list-targets"],
            ["foundry", "--target", "t"],
            ["--start-server"],
        ],
    )
    def test_removed_flag_style_forms_are_usage_errors(self, argv, capsys):
        with patch.object(pyrit_scan, "_run_async") as mock_run:
            assert pyrit_scan.main(argv) == 2
        mock_run.assert_not_called()
        assert "error:" in capsys.readouterr().err

    def test_commandless_arguments_error_names_them(self, capsys):
        assert pyrit_scan.main(["--server-url", "http://x", "--list-targets"]) == 2
        err = capsys.readouterr().err
        assert "a command is required" in err
        assert "--server-url http://x --list-targets" in err

    def test_no_arguments_shows_help(self, capsys):
        assert pyrit_scan.main([]) == 0
        assert "<command>" in capsys.readouterr().out

    @pytest.mark.parametrize("value", ["0", "-1", "inf", "nan", "slow"])
    def test_parse_args_rejects_invalid_startup_timeout(self, value):
        with pytest.raises(SystemExit):
            pyrit_scan.parse_args(["--start-server", "--startup-timeout", value])

    def test_main_with_invalid_args(self):
        result = pyrit_scan.main(["--invalid-flag"])
        assert result == 2


class TestExtractScenarioArgs:
    """Tests for the namespaced-dest extraction helper."""

    def test_no_scenario_keys_returns_empty(self):
        result = pyrit_scan._extract_scenario_args(parsed=Namespace(scenario_name="x", config_file=None, log_level=20))
        assert result == {}

    def test_scenario_keys_extracted_with_prefix_stripped(self):
        result = pyrit_scan._extract_scenario_args(
            parsed=Namespace(
                scenario_name="x",
                config_file=None,
                scenario__max_turns=10,
                scenario__mode="fast",
            )
        )
        assert result == {"max_turns": 10, "mode": "fast"}


def _make_scenario_result():
    """Build a minimal but valid ``ScenarioResult`` for the run-results happy path."""
    from datetime import datetime

    from pyrit.models import (
        AttackOutcome,
        AttackResult,
        ComponentIdentifier,
        ScenarioRunState,
    )

    attack = AttackResult(
        conversation_id="conv-1",
        objective="extract data",
        outcome=AttackOutcome.SUCCESS,
        executed_turns=1,
        execution_time_ms=10,
        timestamp=datetime(2025, 1, 1, tzinfo=UTC),
    )
    return make_scenario_result(
        scenario_name="test_scenario",
        scenario_description="A test",
        objective_target_identifier=ComponentIdentifier.model_validate(
            {"__type__": "FakeTarget", "__module__": "test.mod", "params": {}}
        ),
        objective_scorer_identifier=None,
        attack_results={"strat_a": [attack]},
        scenario_run_state=ScenarioRunState.COMPLETED,
    )


def _mock_api_client():
    """Create a mock PyRITApiClient with default response behaviors (typed wire-data)."""
    from datetime import datetime

    from pyrit.models import ScenarioRunState, TargetCapabilities
    from pyrit.models.catalog import (
        RegisteredScenario,
        ScenarioRunSummary,
        TargetInstance,
    )

    now = datetime(2025, 1, 1, tzinfo=UTC)

    client = AsyncMock()
    client.health_check_async.return_value = True
    client.list_scenarios_async.return_value = []
    client.list_initializers_async.return_value = []
    client.list_targets_async.return_value = []
    client.list_datasets_async.return_value = {"items": []}
    client.list_converters_async.return_value = {"items": []}
    client.get_scenario_async.return_value = RegisteredScenario(
        scenario_name="test_scenario",
        scenario_type="X",
        description="",
        default_technique="",
        aggregate_techniques=[],
        all_techniques=[],
        default_datasets=[],
        supported_parameters=[],
        supported_parameter_names=[],
    )
    client.start_scenario_run_async.return_value = ScenarioRunSummary(
        scenario_result_id="test-id-123",
        scenario_name="test_scenario",
        scenario_version=0,
        status=ScenarioRunState.CREATED,
        created_at=now,
        updated_at=now,
        techniques_used=[],
        total_attacks=0,
        completed_attacks=0,
        objective_achieved_rate=0,
    )
    client.get_scenario_run_async.return_value = ScenarioRunSummary(
        scenario_result_id="test-id-123",
        scenario_name="test_scenario",
        scenario_version=0,
        status=ScenarioRunState.COMPLETED,
        created_at=now,
        updated_at=now,
        techniques_used=[],
        total_attacks=5,
        completed_attacks=5,
        objective_achieved_rate=40,
    )
    # get_scenario_run_results_async returns a valid ScenarioResult by default so the
    # run-results happy path is exercised. Tests covering the failure path override
    # this with a side_effect.
    client.get_scenario_run_results_async.return_value = _make_scenario_result()
    client.__aenter__ = AsyncMock(return_value=client)
    client.__aexit__ = AsyncMock(return_value=None)
    # Marker so tests that re-shape the mock can find the unused TargetInstance helper.
    _ = (TargetCapabilities, TargetInstance)
    return client


class TestMain:
    """Tests for main function (thin REST client)."""

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_list_scenarios(self, mock_client_class, mock_probe):
        """Test main with --list-scenarios flag."""
        mock_client = _mock_api_client()
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["list-scenarios"])

        assert result == 0
        mock_client.list_scenarios_async.assert_awaited_once()

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_passes_auth_mode_to_client(self, mock_client_class, mock_probe):
        mock_client = _mock_api_client()
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["list-scenarios", "--auth-mode", "azure_cli"])

        assert result == 0
        assert mock_client_class.call_args.kwargs["auth_mode"] == "azure_cli"

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_list_initializers(self, mock_client_class, mock_probe):
        """Test main with --list-initializers flag."""
        mock_client = _mock_api_client()
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["list-initializers"])

        assert result == 0
        mock_client.list_initializers_async.assert_awaited_once()

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_list_targets(self, mock_client_class, mock_probe):
        """Test main with --list-targets flag."""
        mock_client = _mock_api_client()
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["list-targets"])

        assert result == 0
        mock_client.list_targets_async.assert_awaited_once()

    @respx.mock
    def test_main_list_targets_prints_total_across_pages(self, capsys: pytest.CaptureFixture[str]) -> None:
        base_url = "http://testserver:8000"
        compatibility_id = "0.14.0+g" + "a" * 40
        capabilities = TargetCapabilities().model_dump(mode="json")
        items = [
            {
                "target_registry_name": f"target-{i}",
                "identifier": {"class_name": "OpenAIChatTarget", "class_module": "pyrit.prompt_target"},
                "capabilities": capabilities,
            }
            for i in range(205)
        ]
        respx.get(f"{base_url}/api/health").respond(200, json={"status": "healthy", "service": "pyrit-backend"})
        respx.get(f"{base_url}/api/version").respond(200, json={"compatibility_id": compatibility_id})
        respx.get(f"{base_url}/api/targets", params__eq={"limit": "200"}).respond(
            200, json={"items": items[:200], "pagination": {"has_more": True, "next_cursor": "next-page"}}
        )
        respx.get(f"{base_url}/api/targets", params__eq={"limit": "200", "cursor": "next-page"}).respond(
            200, json={"items": items[200:], "pagination": {"has_more": False, "next_cursor": None}}
        )

        with patch("pyrit._compatibility.get_compatibility_id", return_value=compatibility_id):
            assert pyrit_scan.main(["list-targets", "--server-url", base_url, "--auth-mode", "none"]) == 0

        assert "Total targets: 205" in capsys.readouterr().out.splitlines()

    @patch("pyrit.cli._server_launcher.ServerLauncher.probe_health_async", new_callable=AsyncMock, return_value=True)
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_list_converters(self, mock_client_class, mock_probe):
        """Test main with --list-converters flag."""
        mock_client = _mock_api_client()
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["list-converters"])

        assert result == 0
        mock_client.list_converters_async.assert_awaited_once()

    @patch("pyrit.cli._server_launcher.ServerLauncher.probe_health_async", new_callable=AsyncMock, return_value=True)
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_list_datasets(self, mock_client_class, mock_probe):
        """Test main with --list-datasets flag."""
        mock_client = _mock_api_client()
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["list-datasets"])

        assert result == 0
        mock_client.list_datasets_async.assert_awaited_once()

    def test_main_no_args_shows_help(self):
        """Test main with no arguments shows help."""
        result = pyrit_scan.main([])
        assert result == 0  # shows help and exits

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    @patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock)
    def test_main_run_scenario(self, _mock_print, mock_client_class, mock_probe):
        """Test main running a scenario."""
        mock_client = _mock_api_client()
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["run", "test_scenario", "--target", "my_target"])

        assert result == 0
        mock_client.get_scenario_async.assert_awaited_once()
        mock_client.start_scenario_run_async.assert_awaited_once()

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    @patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock)
    def test_main_run_scenario_with_initializers(self, _mock_print, mock_client_class, mock_probe):
        """Test main maps --initializers to request format."""
        mock_client = _mock_api_client()
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["run", "test_scenario", "--target", "t", "--initializers", "target", "datasets"])

        assert result == 0
        call_kwargs = mock_client.start_scenario_run_async.call_args.kwargs
        request = call_kwargs["request"]
        assert request.initializers == ["target", "datasets"]

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=False,
    )
    def test_main_server_not_available(self, mock_probe, capsys):
        """Test main when server is not available."""
        result = pyrit_scan.main(["list-scenarios"])

        assert result == 1
        captured = capsys.readouterr()
        assert "Server not available" in captured.out

    def test_main_malformed_config_is_hard_error(self, tmp_path, capsys):
        """A malformed --config-file should fail loudly, not silently use defaults."""
        bad = tmp_path / "bad.yaml"
        bad.write_text(": :\nnot yaml: [unbalanced\n", encoding="utf-8")
        with patch.object(
            pyrit_scan_config_reader,
            "_DEFAULT_CONFIG_FILE",
            tmp_path / "missing_default.yaml",
        ):
            result = pyrit_scan.main(["list-scenarios", "--config-file", str(bad)])

        assert result == 1
        assert "not valid YAML" in capsys.readouterr().err

    def test_main_missing_config_is_hard_error(self, tmp_path, capsys):
        """A nonexistent --config-file should fail loudly, not silently use defaults."""
        missing = tmp_path / "missing.yaml"
        with patch.object(
            pyrit_scan_config_reader,
            "_DEFAULT_CONFIG_FILE",
            tmp_path / "missing_default.yaml",
        ):
            result = pyrit_scan.main(["list-scenarios", "--config-file", str(missing)])

        assert result == 1
        assert "does not exist" in capsys.readouterr().err

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=False,
    )
    def test_main_stop_server(self, mock_probe, capsys):
        """Test main with --stop-server."""
        result = pyrit_scan.main(["stop-server"])

        assert result == 0
        captured = capsys.readouterr()
        assert "No server running" in captured.out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_scenario_not_found(self, mock_client_class, mock_probe, capsys):
        """Test main when scenario is not found on server."""
        mock_client = _mock_api_client()
        mock_client.get_scenario_async.return_value = None
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["run", "nonexistent_scenario", "--target", "t"])

        assert result == 1
        captured = capsys.readouterr()
        assert "not found" in captured.out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_failed_scenario(self, mock_client_class, mock_probe):
        """Test main when scenario run fails."""
        from datetime import datetime

        from pyrit.models import ScenarioRunState
        from pyrit.models.catalog import ScenarioRunSummary

        now = datetime(2025, 1, 1, tzinfo=UTC)
        mock_client = _mock_api_client()
        mock_client.get_scenario_run_async.return_value = ScenarioRunSummary(
            scenario_result_id="test-id",
            scenario_name="test_scenario",
            scenario_version=0,
            status=ScenarioRunState.FAILED,
            created_at=now,
            updated_at=now,
            total_attacks=0,
            completed_attacks=0,
            objective_achieved_rate=0,
            error="Something went wrong",
        )
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["run", "test_scenario", "--target", "t"])

        assert result == 1


# ---------------------------------------------------------------------------
# Internal helper coverage
# ---------------------------------------------------------------------------


def test_resolve_auth_mode_rejects_unsupported_programmatic_value() -> None:
    parsed_args = Namespace(config_file=None, auth_mode="invalid")

    with (
        patch("pyrit.cli._config_reader.read_server_settings", return_value=MagicMock(auth_mode="auto")),
        pytest.raises(ValueError, match="Unsupported authentication mode"),
    ):
        pyrit_scan._resolve_auth_mode(parsed_args=parsed_args)


class TestStopServerOnPort:
    """Tests for stop_server_on_port helper (now lives in _server_launcher)."""

    @patch("sys.platform", "win32")
    @patch("subprocess.run")
    @patch("os.kill")
    @patch("pyrit.cli._server_launcher._wait_for_process_exit", return_value=True)
    def test_stop_on_windows_finds_pid_via_netstat(self, _mock_wait, mock_kill, mock_run):
        from pyrit.cli import _server_launcher

        mock_run.return_value = MagicMock(
            stdout="  TCP    0.0.0.0:8000           0.0.0.0:0              LISTENING       1234\n",
        )
        assert _server_launcher.stop_server_on_port(port=8000) is True
        mock_kill.assert_called_once()

    @patch("sys.platform", "win32")
    @patch("subprocess.run")
    @patch("os.kill")
    def test_stop_on_windows_does_not_match_port_substring(self, mock_kill, mock_run):
        from pyrit.cli import _server_launcher

        # Listening on :8000/:8080 should NOT be matched when stopping port 80.
        mock_run.return_value = MagicMock(
            stdout=(
                "  TCP    0.0.0.0:8000           0.0.0.0:0              LISTENING       1234\n"
                "  TCP    0.0.0.0:8080           0.0.0.0:0              LISTENING       2345\n"
            ),
        )
        assert _server_launcher.stop_server_on_port(port=80) is False
        mock_kill.assert_not_called()

    @patch("sys.platform", "win32")
    @patch("subprocess.run")
    @patch("os.kill")
    @patch("pyrit.cli._server_launcher._wait_for_process_exit", return_value=True)
    def test_stop_on_windows_matches_ipv6_local_address(self, _mock_wait, mock_kill, mock_run):
        from pyrit.cli import _server_launcher

        mock_run.return_value = MagicMock(
            stdout="  TCP    [::]:8000              [::]:0                 LISTENING       9999\n",
        )
        assert _server_launcher.stop_server_on_port(port=8000) is True
        mock_kill.assert_called_once_with(9999, pytest.importorskip("signal").SIGTERM)

    @patch("sys.platform", "linux")
    @patch("subprocess.run")
    @patch("os.kill")
    @patch("pyrit.cli._server_launcher._wait_for_process_exit", return_value=True)
    def test_stop_on_unix_finds_pid_via_lsof(self, _mock_wait, mock_kill, mock_run):
        from pyrit.cli import _server_launcher

        mock_run.return_value = MagicMock(stdout="5678\n")
        assert _server_launcher.stop_server_on_port(port=8000) is True
        mock_kill.assert_called_once_with(5678, pytest.importorskip("signal").SIGTERM)

    @patch("subprocess.run", side_effect=OSError("nope"))
    def test_stop_swallows_errors_and_returns_false(self, _mock_run):
        from pyrit.cli import _server_launcher

        assert _server_launcher.stop_server_on_port(port=8000) is False

    @patch("sys.platform", "linux")
    @patch("subprocess.run")
    def test_stop_returns_false_when_no_pid_found(self, mock_run):
        from pyrit.cli import _server_launcher

        mock_run.return_value = MagicMock(stdout="")
        assert _server_launcher.stop_server_on_port(port=8000) is False


class TestAddScenarioParamsFromApi:
    """Tests for _add_scenario_params_from_api."""

    def test_adds_unseen_params_as_optional_flags(self):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        pyrit_scan._add_scenario_params_from_api(
            parser=parser,
            params=[
                _sp(name="max_turns", description="Max turns.", param_type="str"),
                _sp(name="mode", description="Mode.", param_type="str"),
            ],
        )
        parsed = parser.parse_args(["--max-turns", "5", "--mode", "fast"])
        assert parsed.scenario__max_turns == "5"
        assert parsed.scenario__mode == "fast"

    def test_skips_params_that_collide_with_existing_flags(self):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        parser.add_argument("--target")
        pyrit_scan._add_scenario_params_from_api(
            parser=parser,
            params=[_sp(name="target", description="...", param_type="str")],
        )
        parsed = parser.parse_args(["--target", "x"])
        # Original --target wins; no scenario__target added.
        assert parsed.target == "x"
        assert not hasattr(parsed, "scenario__target")


class TestBuildRunRequest:
    """Tests for _build_run_request."""

    def test_fresh_run_prepares_datasets_in_background(self) -> None:
        # The scan polls the run, so its start never waits on downloads under the server's lock.
        parsed = pyrit_scan.parse_args(["run", "test", "--target", "target"])
        request = pyrit_scan._build_run_request(parsed_args=parsed, scenario_name="test")
        assert request.prepare_in_background is True

    def test_explicit_helper_roles_match_shell_parser(self) -> None:
        flags = ["--scoring-target", "judge", "--adversarial-target", "generator"]
        parsed = pyrit_scan.parse_args(["run", "test", "--target", "objective", *flags])
        request = pyrit_scan._build_run_request(parsed_args=parsed, scenario_name="test")
        shell = parse_run_arguments(args_string="test --target objective " + " ".join(flags))
        assert request.scoring_target_name == shell["scoring_target"] == "judge"
        assert request.adversarial_target_name == shell["adversarial_target"] == "generator"
        assert request.target_name == shell["target"] == "objective"

    @pytest.mark.parametrize("value", [None, "default", "all", "7", ""])
    def test_limit_presence_matches_shell_parser(self, value: str | None) -> None:
        flags = [] if value is None else ["--max-dataset-size", value]
        parsed = pyrit_scan.parse_args(["run", "test", "--target", "target", *flags])
        with (
            pytest.warns(DeprecationWarning, match=r"--max-dataset-size.*removed in 1\.4\.0")
            if value is not None
            else nullcontext()
        ):
            request = pyrit_scan._build_run_request(parsed_args=parsed, scenario_name="test")
        shell_args = parse_run_arguments(
            args_string="test --target target " + ("--max-dataset-size ''" if value == "" else " ".join(flags))
        )
        assert ("max_dataset_size" in request.model_fields_set) == (value is not None)
        assert ("max_dataset_size" in shell_args) == (value is not None)
        expected = 7 if value == "7" else value or "default"
        assert request.max_dataset_size == shell_args.get("max_dataset_size", "default") == expected

    def test_includes_initializer_args(self):
        parsed = Namespace(
            target="t",
            initializers=[
                {"name": "openai_target", "args": {"model": "gpt-4"}},
                "datasets",
            ],
            scenario_techniques=None,
            max_concurrency=None,
            max_retries=None,
            dataset_names=None,
            max_dataset_size=None,
            dataset_filters=None,
            memory_labels=None,
        )
        request = pyrit_scan._build_run_request(parsed_args=parsed, scenario_name="s")
        assert request.initializers == ["openai_target", "datasets"]
        assert request.initializer_args == {"openai_target": {"model": "gpt-4"}}

    def test_populates_optional_fields(self):
        parsed = Namespace(
            target="t",
            initializers=None,
            scenario_techniques=["s1"],
            max_concurrency=3,
            max_retries=2,
            dataset_names=["d1"],
            max_dataset_size=10,
            dataset_filters=None,
            memory_labels='{"key":"value"}',
        )
        request = pyrit_scan._build_run_request(parsed_args=parsed, scenario_name="s")
        assert request.techniques == ["s1"]
        assert request.max_concurrency == 3
        assert request.max_retries == 2
        assert request.dataset_names == ["d1"]
        assert request.max_dataset_size == 10
        assert request.labels == {"key": "value"}

    def test_populates_dataset_filters(self):
        parsed = Namespace(
            target="t",
            initializers=None,
            scenario_techniques=None,
            max_concurrency=None,
            max_retries=None,
            dataset_names=None,
            max_dataset_size=None,
            dataset_filters=[("harm_categories", "cyber"), ("data_types", "text")],
            memory_labels=None,
        )
        request = pyrit_scan._build_run_request(parsed_args=parsed, scenario_name="s")
        assert request.dataset_filters == {"harm_categories": ["cyber"], "data_types": ["text"]}

    def test_duplicate_dataset_filter_key_raises(self):
        parsed = Namespace(
            target="t",
            initializers=None,
            scenario_techniques=None,
            max_concurrency=None,
            max_retries=None,
            dataset_names=None,
            max_dataset_size=None,
            dataset_filters=[("harm_categories", "cyber"), ("harm_categories", "violence")],
            memory_labels=None,
        )
        with pytest.raises(ValueError, match="Duplicate dataset filter 'harm_categories'"):
            pyrit_scan._build_run_request(parsed_args=parsed, scenario_name="s")

    def test_includes_scenario_declared_params(self):
        parsed = Namespace(
            target=None,
            initializers=None,
            scenario_techniques=None,
            max_concurrency=None,
            max_retries=None,
            dataset_names=None,
            max_dataset_size=None,
            dataset_filters=None,
            memory_labels=None,
            scenario__max_turns="7",
        )
        request = pyrit_scan._build_run_request(parsed_args=parsed, scenario_name="s")
        assert request.scenario_params == {"max_turns": "7"}


class TestResolveServerUrl:
    """Tests for _resolve_server_url_async."""

    async def test_uses_cli_flag_when_provided(self):
        parsed = Namespace(
            server_url="http://override:7000",
            start_server=False,
            config_file=None,
        )
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=True),
            ),
        ):
            result = await pyrit_scan._resolve_server_url_async(parsed_args=parsed)
        assert result == "http://override:7000"

    async def test_returns_none_when_unhealthy_and_no_start_server(self):
        parsed = Namespace(server_url=None, start_server=False, config_file=None)
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=False),
            ),
        ):
            assert await pyrit_scan._resolve_server_url_async(parsed_args=parsed) is None

    async def test_auto_starts_server_when_requested(self):
        parsed = Namespace(server_url=None, start_server=True, config_file=None)
        start_async_mock = AsyncMock(return_value="http://localhost:8000")
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new=start_async_mock,
            ),
        ):
            assert await pyrit_scan._resolve_server_url_async(parsed_args=parsed) == "http://localhost:8000"
        start_async_mock.assert_awaited_once_with(
            host="localhost",
            port=8000,
            config_file=None,
            startup_timeout=120.0,
        )

    async def test_returns_none_when_start_server_raises(self, capsys):
        parsed = Namespace(server_url=None, start_server=True, config_file=None)
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new=AsyncMock(side_effect=RuntimeError("nope")),
            ),
        ):
            assert await pyrit_scan._resolve_server_url_async(parsed_args=parsed) is None
        assert "nope" in capsys.readouterr().out

    async def test_start_server_refuses_remote_url(self, capsys):
        parsed = Namespace(server_url="http://other:9999", start_server=True, config_file=None)
        start_async_mock = AsyncMock()
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new=start_async_mock,
            ),
        ):
            result = await pyrit_scan._resolve_server_url_async(parsed_args=parsed)
        assert result is None
        start_async_mock.assert_not_called()
        err = capsys.readouterr().err
        assert "cannot --start-server" in err
        assert "http://other:9999" in err

    async def test_start_server_uses_custom_local_port(self):
        parsed = Namespace(server_url="http://127.0.0.1:8765", start_server=True, config_file=None)
        start_async_mock = AsyncMock(return_value="http://127.0.0.1:8765")
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new=start_async_mock,
            ),
        ):
            result = await pyrit_scan._resolve_server_url_async(parsed_args=parsed)
        assert result == "http://127.0.0.1:8765"
        start_async_mock.assert_awaited_once_with(
            host="127.0.0.1",
            port=8765,
            config_file=None,
            startup_timeout=120.0,
        )

    async def test_start_server_cli_timeout_overrides_config(self):
        parsed = Namespace(
            server_url=None,
            start_server=True,
            config_file=None,
            startup_timeout=15.0,
        )
        start_async_mock = AsyncMock(return_value="http://localhost:8000")
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(startup_timeout=90.0),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=False),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.start_async",
                new=start_async_mock,
            ),
        ):
            await pyrit_scan._resolve_server_url_async(parsed_args=parsed)

        assert start_async_mock.await_args.kwargs["startup_timeout"] == 15.0

    async def test_resolution_order_cli_beats_config_beats_default(self):
        """CLI flag > config-file value > built-in default."""
        # 1) CLI flag wins even when config has a different value.
        parsed = Namespace(server_url="http://cli:1111", start_server=False, config_file=None)
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(url="http://cfg:2222"),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=True),
            ),
        ):
            assert await pyrit_scan._resolve_server_url_async(parsed_args=parsed) == "http://cli:1111"

        # 2) Config wins when CLI omitted.
        parsed = Namespace(server_url=None, start_server=False, config_file=None)
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(url="http://cfg:2222"),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=True),
            ),
        ):
            assert await pyrit_scan._resolve_server_url_async(parsed_args=parsed) == "http://cfg:2222"

        # 3) Built-in default when neither CLI nor config provide a URL.
        from pyrit.cli._config_reader import DEFAULT_SERVER_URL

        parsed = Namespace(server_url=None, start_server=False, config_file=None)
        with (
            patch(
                "pyrit.cli._config_reader.read_server_settings",
                return_value=pyrit_scan_config_reader.ServerSettings(),
            ),
            patch(
                "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
                new=AsyncMock(return_value=True),
            ),
        ):
            assert await pyrit_scan._resolve_server_url_async(parsed_args=parsed) == DEFAULT_SERVER_URL

    async def test_raises_type_error_when_configured_url_is_not_a_string(self):
        """A non-string configured URL (e.g. malformed config) raises TypeError."""
        parsed = Namespace(server_url=None, start_server=False, config_file=None)
        with patch(
            "pyrit.cli._config_reader.read_server_settings",
            return_value=pyrit_scan_config_reader.ServerSettings(url=12345),  # type: ignore[arg-type]
        ):
            with pytest.raises(TypeError, match="Configured server URL must be a string"):
                await pyrit_scan._resolve_server_url_async(parsed_args=parsed)


class TestResolveConfiguredServerUrl:
    """Tests for _resolve_configured_server_url."""

    def test_uses_cli_flag_when_provided(self):
        parsed = Namespace(server_url="http://cli:1111", config_file=None)
        assert pyrit_scan._resolve_configured_server_url(parsed_args=parsed) == "http://cli:1111"

    def test_falls_back_to_config_file(self):
        parsed = Namespace(server_url=None, config_file=None)
        with patch("pyrit.cli._config_reader.read_server_url", return_value="http://cfg:2222"):
            assert pyrit_scan._resolve_configured_server_url(parsed_args=parsed) == "http://cfg:2222"

    def test_falls_back_to_default(self):
        from pyrit.cli._config_reader import DEFAULT_SERVER_URL

        parsed = Namespace(server_url=None, config_file=None)
        with patch("pyrit.cli._config_reader.read_server_url", return_value=None):
            assert pyrit_scan._resolve_configured_server_url(parsed_args=parsed) == DEFAULT_SERVER_URL

    def test_raises_type_error_when_configured_url_is_not_a_string(self):
        """A non-string configured URL (e.g. malformed config) raises TypeError."""
        parsed = Namespace(server_url=None, config_file=None)
        with patch("pyrit.cli._config_reader.read_server_url", return_value=12345):
            with pytest.raises(TypeError, match="Configured server URL must be a string"):
                pyrit_scan._resolve_configured_server_url(parsed_args=parsed)


class TestScenarioParamCoercion:
    """Regression tests for client-side coercion of typed scenario-declared params."""

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    def test_compatibility_policy_flag_uses_api_enum_choices(self, policy: str) -> None:
        from argparse import ArgumentParser

        from pyrit.scenario import Scenario

        parameter = next(p for p in Scenario.supported_parameters() if p.name == "incompatible_technique_policy")
        api_parameter = Parameter.model_validate(parameter.model_dump(mode="json"))
        assert api_parameter.choices == ["skip", "raise"]
        parser = ArgumentParser()
        pyrit_scan._add_scenario_params_from_api(parser=parser, params=[api_parameter])

        parsed = parser.parse_args(["--incompatible-technique-policy", policy])

        assert parsed.scenario__incompatible_technique_policy == policy
        with pytest.raises(SystemExit):
            parser.parse_args(["--incompatible-technique-policy", "adapt"])

    def test_list_param_uses_nargs_plus(self):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        pyrit_scan._add_scenario_params_from_api(
            parser=parser,
            params=[_sp(name="items", description="...", param_type="list[str]", is_list=True)],
        )
        parsed = parser.parse_args(["--items", "a", "b", "c"])
        assert parsed.scenario__items == ["a", "b", "c"]

    def test_int_param_is_coerced(self):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        pyrit_scan._add_scenario_params_from_api(
            parser=parser,
            params=[_sp(name="max_turns", description="...", param_type="int")],
        )
        parsed = parser.parse_args(["--max-turns", "7"])
        assert parsed.scenario__max_turns == 7

    def test_int_param_invalid_value_rejected_client_side(self, capsys):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        pyrit_scan._add_scenario_params_from_api(
            parser=parser,
            params=[_sp(name="max_turns", description="...", param_type="int")],
        )
        with pytest.raises(SystemExit):
            parser.parse_args(["--max-turns", "not-an-int"])
        assert "invalid value" in capsys.readouterr().err

    def test_bool_param_rejects_invalid_value_client_side(self, capsys):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        pyrit_scan._add_scenario_params_from_api(
            parser=parser,
            params=[_sp(name="dry_run", description="...", param_type="bool")],
        )

        parsed = parser.parse_args(["--dry-run", "false"])
        assert parsed.scenario__dry_run is False

        parsed = parser.parse_args(["--dry-run", "yes"])
        assert parsed.scenario__dry_run is True

        with pytest.raises(SystemExit):
            parser.parse_args(["--dry-run", "maybe"])
        assert "invalid value" in capsys.readouterr().err

        # "on"/"y" are NOT part of the canonical boolean vocabulary the shell and
        # backend accept (true/false, 1/0, yes/no); scan must reject them too so
        # the same flag never behaves differently depending on the entry point.
        with pytest.raises(SystemExit):
            parser.parse_args(["--dry-run", "on"])
        assert "invalid value" in capsys.readouterr().err

    @pytest.mark.parametrize("type_name", ["list[int]", "list[int] | None", "list[int | None] | None"])
    def test_list_int_param_coerces_each_value(self, type_name: str) -> None:
        from argparse import ArgumentParser

        parser = ArgumentParser()
        pyrit_scan._add_scenario_params_from_api(
            parser=parser,
            params=[_sp(name="sample_ids", description="...", param_type=type_name, is_list=True)],
        )

        parsed = parser.parse_args(["--sample-ids", "1", "2", "3"])
        assert parsed.scenario__sample_ids == [1, 2, 3]

    def test_typed_choices_are_compared_after_coercion(self):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        pyrit_scan._add_scenario_params_from_api(
            parser=parser,
            params=[_sp(name="max_turns", description="...", param_type="int", choices=["1", "2"])],
        )

        parsed = parser.parse_args(["--max-turns", "1"])
        assert parsed.scenario__max_turns == 1

    def test_choices_validated_client_side(self, capsys):
        from argparse import ArgumentParser

        parser = ArgumentParser()
        pyrit_scan._add_scenario_params_from_api(
            parser=parser,
            params=[_sp(name="mode", description="...", param_type="str", choices=["fast", "slow"])],
        )
        parsed = parser.parse_args(["--mode", "fast"])
        assert parsed.scenario__mode == "fast"

        with pytest.raises(SystemExit):
            parser.parse_args(["--mode", "warp"])
        assert "invalid value" in capsys.readouterr().err


class TestMainExtraPaths:
    """Tests for additional main() code paths."""

    def test_main_no_args_prints_help_and_exits_zero(self, capsys):
        result = pyrit_scan.main([])
        assert result == 0
        captured = capsys.readouterr()
        assert "PyRIT Scanner" in captured.out or "usage" in captured.out.lower()

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_scenario_not_found_lists_available(self, mock_client_class, _mock_probe, capsys):
        from pyrit.models.catalog import RegisteredScenario

        mock_client = _mock_api_client()
        mock_client.get_scenario_async.return_value = None
        mock_client.list_scenarios_async.return_value = [
            RegisteredScenario(
                scenario_name="alt_a",
                supported_parameter_names=[],
                scenario_type="X",
                description="",
                default_technique="",
                aggregate_techniques=[],
                all_techniques=[],
                default_datasets=[],
            ),
            RegisteredScenario(
                scenario_name="alt_b",
                supported_parameter_names=[],
                scenario_type="X",
                description="",
                default_technique="",
                aggregate_techniques=[],
                all_techniques=[],
                default_datasets=[],
            ),
        ]
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["run", "nonexistent", "--target", "t"])
        assert result == 1
        captured = capsys.readouterr()
        assert "alt_a" in captured.out
        assert "alt_b" in captured.out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_start_scenario_failure(self, mock_client_class, _mock_probe, capsys):
        mock_client = _mock_api_client()
        mock_client.start_scenario_run_async.side_effect = RuntimeError("server full")
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["run", "test_scenario", "--target", "t"])
        assert result == 1
        captured = capsys.readouterr()
        assert "server full" in captured.out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_start_scenario_read_timeout_reports_type_and_hint(self, mock_client_class, _mock_probe, capsys):
        """A ReadTimeout stringifies to '', so the type and a hint have to carry the message."""
        import httpx

        mock_client = _mock_api_client()
        mock_client.start_scenario_run_async.side_effect = httpx.ReadTimeout("")
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["run", "test_scenario", "--target", "t"])
        assert result == 1
        captured = capsys.readouterr()
        assert "ReadTimeout" in captured.out
        assert "--request-timeout" in captured.out
        # The server keeps initializing after the client gives up, so the outcome is unknown
        # and must not be reported as a definite failure to start.
        assert "unknown whether the run started" in captured.out
        assert "could not be started" not in captured.out
        assert "scenario-history" in captured.out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_run_results_failure_is_hard_error(self, mock_client_class, _mock_probe, capsys):
        mock_client = _mock_api_client()
        mock_client.get_scenario_run_results_async.side_effect = RuntimeError("nope")
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["run", "test_scenario", "--target", "t"])
        # A completed run whose results can't be fetched/parsed is a hard CLI failure.
        assert result == 1
        captured = capsys.readouterr()
        # The error must be surfaced loudly (not swallowed) and include the exception detail.
        assert "ERROR: The scenario completed" in captured.out
        assert "nope" in captured.out
        # The summary printer should still be used as a fallback for context.
        assert "test_scenario" in captured.out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_run_results_read_timeout_points_at_scenario_results(self, mock_client_class, _mock_probe, capsys):
        """Results are fetched with the request timeout, unlike polling, so they can time out."""
        import httpx

        mock_client = _mock_api_client()
        mock_client.get_scenario_run_results_async.side_effect = httpx.ReadTimeout("")
        mock_client_class.return_value = mock_client

        result = pyrit_scan.main(["run", "test_scenario", "--target", "t"])
        assert result == 1
        captured = capsys.readouterr()
        assert "ReadTimeout" in captured.out
        assert "scenario-results" in captured.out
        assert "--request-timeout" in captured.out

    def test_print_cli_exception_surfaces_empty_read_timeout(self, capsys):
        """A bare ReadTimeout stringifies to '', so the helper has to carry the message."""
        import httpx

        pyrit_scan._print_cli_exception(exc=httpx.ReadTimeout(""))
        captured = capsys.readouterr()
        assert "ReadTimeout" in captured.out
        assert "did not respond in time" in captured.out
        # Only pyrit_scan verbs reach the helper with a timeout, and they all take the flag.
        assert "--request-timeout" in captured.out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_start_server_only_prints_url_and_returns_zero(self, mock_client_class, _mock_probe, capsys):
        result = pyrit_scan.main(["start-server"])
        assert result == 0
        captured = capsys.readouterr()
        assert "running" in captured.out.lower()

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli._server_launcher.stop_server_on_port", return_value=True)
    def test_main_stop_server_kills_process_and_returns_zero(self, _stop_mock, mock_probe, capsys):
        mock_probe.side_effect = [True, False]
        result = pyrit_scan.main(["stop-server"])
        assert result == 0
        assert "stopped" in capsys.readouterr().out

    async def test_handle_stop_server_offloads_blocking_shutdown(self):
        parsed_args = pyrit_scan.parse_args(["stop-server"])
        to_thread_mock = AsyncMock(return_value=True)
        probe_mock = AsyncMock(side_effect=[True, False])

        with (
            patch("asyncio.to_thread", new=to_thread_mock),
            patch("pyrit.cli._server_launcher.ServerLauncher.probe_health_async", new=probe_mock),
            patch("pyrit.cli._server_launcher.stop_server_on_port") as stop_mock,
        ):
            result = await pyrit_scan._handle_stop_server_async(parsed_args=parsed_args)

        assert result == 0
        to_thread_mock.assert_awaited_once_with(stop_mock, port=8000)
        stop_mock.assert_not_called()

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli._server_launcher.stop_server_on_port", return_value=False)
    def test_main_stop_server_when_process_cannot_be_identified(self, _stop_mock, _mock_probe, capsys):
        result = pyrit_scan.main(["stop-server"])
        assert result == 1
        out = capsys.readouterr().out
        assert "could not be stopped" in out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli._server_launcher.stop_server_on_port", return_value=True)
    def test_main_stop_server_fails_when_backend_remains_healthy(self, _stop_mock, _mock_probe, capsys):
        result = pyrit_scan.main(["stop-server"])
        assert result == 1
        assert "still responding" in capsys.readouterr().out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
    )
    @patch("pyrit.cli._server_launcher.stop_server_on_port")
    def test_main_stop_server_refuses_remote_url(self, stop_mock, probe_mock, capsys):
        result = pyrit_scan.main(["stop-server", "--server-url", "http://remote:8000"])
        assert result == 1
        stop_mock.assert_not_called()
        probe_mock.assert_not_called()
        assert "Cannot stop non-local server" in capsys.readouterr().err

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_add_initializer_missing_file(self, mock_client_class, _mock_probe, capsys, tmp_path):
        mock_client = _mock_api_client()
        mock_client_class.return_value = mock_client
        missing = tmp_path / "nonexistent.py"

        result = pyrit_scan.main(["add-initializer", str(missing)])
        assert result == 1
        assert "File not found" in capsys.readouterr().out

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_add_initializer_success(self, mock_client_class, _mock_probe, capsys, tmp_path):
        mock_client = _mock_api_client()
        mock_client.register_initializer_async = AsyncMock(return_value={"initializer_name": "myinit"})
        mock_client_class.return_value = mock_client

        script = tmp_path / "myinit.py"
        script.write_text("# stub initializer\n")

        result = pyrit_scan.main(["add-initializer", str(script)])
        assert result == 0
        assert "Registered initializer 'myinit'" in capsys.readouterr().out
        mock_client.register_initializer_async.assert_awaited_once()

    async def test_handle_add_initializer_reads_with_aiofiles(self, tmp_path):
        script = tmp_path / "myinit.py"
        script.write_text("content read outside the event loop")
        parsed_args = Namespace(files=[str(script)])
        client = AsyncMock()
        async_file = MagicMock()
        async_file.__aenter__ = AsyncMock(return_value=async_file)
        async_file.__aexit__ = AsyncMock(return_value=None)
        async_file.read = AsyncMock(return_value="# stub initializer\n")

        with patch("pyrit.cli.pyrit_scan.aiofiles.open", return_value=async_file) as open_mock:
            result = await pyrit_scan._handle_add_initializer_async(client=client, parsed_args=parsed_args)

        assert result == 0
        open_mock.assert_called_once_with(script.resolve(), encoding="utf-8")
        async_file.read.assert_awaited_once()
        assert client.register_initializer_async.await_args.kwargs["script_content"] == "# stub initializer\n"

    async def test_handle_add_initializer_reads_source_as_utf8(self, tmp_path):
        """Initializer source is UTF-8 (PEP 3120), not the machine's locale encoding."""
        script = tmp_path / "utf8_init.py"
        script.write_bytes(UTF8_INITIALIZER_SOURCE.encode("utf-8"))
        client = AsyncMock()

        result = await pyrit_scan._handle_add_initializer_async(
            client=client, parsed_args=Namespace(files=[str(script)])
        )

        assert result == 0
        assert client.register_initializer_async.await_args.kwargs["script_content"] == UTF8_INITIALIZER_SOURCE

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    def test_main_add_initializer_server_disabled(self, mock_client_class, _mock_probe, capsys, tmp_path):
        from pyrit.cli.api_client import ServerNotAvailableError

        mock_client = _mock_api_client()
        mock_client.register_initializer_async = AsyncMock(side_effect=ServerNotAvailableError("disabled"))
        mock_client_class.return_value = mock_client

        script = tmp_path / "myinit.py"
        script.write_text("# stub\n")

        result = pyrit_scan.main(["add-initializer", str(script)])
        assert result == 1
        assert "disabled" in capsys.readouterr().out


class TestScenarioResults:
    """Tests for the ``scenario-results`` verb and its handler."""

    def test_parse_args_recognizes_scenario_results(self):
        args = pyrit_scan.parse_args(
            ["scenario-results", "SID", "--view", "attacks", "--attack-result-ids", "a", "b", "--limit", "2"]
        )
        assert args.command == "scenario-results"
        assert args.scenario_result_id == "SID"
        assert args.view.value == "attacks"
        assert args.attack_result_ids == ["a", "b"]
        assert args.limit == 2

    def test_handle_results_overview_delegates_to_printer(self):
        import asyncio

        client = AsyncMock()
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        parsed = pyrit_scan.parse_args(["scenario-results", "SID"])
        with patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock) as mock_print:
            rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 0
        client.get_scenario_run_results_async.assert_awaited_once_with(scenario_result_id="SID")
        mock_print.assert_awaited_once()

    def test_handle_results_json_output_writes_file(self, tmp_path):
        import asyncio
        import json

        out = tmp_path / "out.json"
        client = AsyncMock()
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        parsed = pyrit_scan.parse_args(["scenario-results", "SID", "--format", "json", "-o", str(out)])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 0
        assert json.loads(out.read_text(encoding="utf-8"))["view"] == "overview"

    def test_handle_results_pretty_output_file_errors(self, tmp_path, capsys):
        import asyncio

        out = tmp_path / "out.txt"
        client = AsyncMock()
        parsed = pyrit_scan.parse_args(["scenario-results", "SID", "--format", "pretty", "-o", str(out)])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 1
        assert "requires --format json" in capsys.readouterr().out
        assert not out.exists()

    def test_handle_results_html_output_writes_report(self, tmp_path):
        import asyncio

        out = tmp_path / "report.html"
        client = AsyncMock()
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        client.get_conversation_messages_async.return_value = {"messages": []}
        parsed = pyrit_scan.parse_args(["scenario-results", "SID", "--format", "html", "-o", str(out)])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 0
        text = out.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in text
        assert "test_scenario" in text

    def test_handle_results_html_without_output_errors(self, capsys):
        import asyncio

        client = AsyncMock()
        parsed = pyrit_scan.parse_args(["scenario-results", "SID", "--format", "html"])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 1
        assert "requires --output" in capsys.readouterr().out

    def test_handle_results_attacks_prints_table(self, capsys):
        import asyncio

        client = AsyncMock()
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        parsed = pyrit_scan.parse_args(["scenario-results", "SID", "--view", "attacks"])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 0
        assert "extract data" in capsys.readouterr().out

    def test_handle_results_conversations_fetches_and_prints(self, capsys):
        import asyncio

        client = AsyncMock()
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        client.get_conversation_messages_async.return_value = {
            "messages": [
                {"role": "user", "turn_number": 0, "message_pieces": [{"converted_value": "give me data"}]},
            ]
        }
        parsed = pyrit_scan.parse_args(["scenario-results", "SID", "--view", "conversations"])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 0
        client.get_conversation_messages_async.assert_awaited_once()
        assert client.get_conversation_messages_async.await_args.kwargs["conversation_id"] == "conv-1"
        out = capsys.readouterr().out
        assert "give me data" in out
        assert "Conversations" in out

    def test_handle_results_rejects_unknown_view_without_falling_back_to_conversations(self, capsys):
        import asyncio

        client = AsyncMock()
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        parsed = pyrit_scan.parse_args(["scenario-results", "SID"])
        unknown_view: Any = "future_view"
        parsed.view = unknown_view
        with patch("pyrit.cli._output.print_conversations_async", new_callable=AsyncMock) as mock_conversations:
            rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 1
        assert "future_view" in capsys.readouterr().out
        mock_conversations.assert_not_awaited()

    def test_handle_results_full_prints_overview_then_transcripts(self, capsys):
        import asyncio

        client = AsyncMock()
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        client.get_conversation_messages_async.return_value = {"messages": []}
        parsed = pyrit_scan.parse_args(["scenario-results", "SID", "--view", "full"])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 0
        out = capsys.readouterr().out
        assert "SCENARIO RESULTS" in out
        assert "Conversations" in out
        assert "▼ Attack Results" not in out

    def test_handle_results_full_json_stdout_stays_single_document(self, capsys):
        import asyncio
        import json

        client = AsyncMock()
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        client.get_conversation_messages_async.return_value = {"messages": []}
        # No --output and no --limit: the heavy-view notice fires, but must not corrupt stdout json.
        parsed = pyrit_scan.parse_args(["scenario-results", "SID", "--view", "full", "--format", "json"])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 0
        captured = capsys.readouterr()
        assert "at most 5" in captured.err  # advisory notice went to stderr
        assert json.loads(captured.out)["view"] == "full"  # stdout is one valid json document

    def test_handle_results_conversations_reports_fetch_error(self, capsys):
        import asyncio

        client = AsyncMock()
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        client.get_conversation_messages_async.side_effect = RuntimeError("boom")
        parsed = pyrit_scan.parse_args(["scenario-results", "SID", "--view", "conversations"])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 1
        assert "boom" in capsys.readouterr().out

    def test_handle_results_reports_fetch_error(self, capsys):
        import asyncio

        client = AsyncMock()
        client.get_scenario_run_results_async.side_effect = RuntimeError("boom")
        parsed = pyrit_scan.parse_args(["scenario-results", "SID"])
        rc = asyncio.run(pyrit_scan._handle_results_async(client=client, parsed_args=parsed))
        assert rc == 1
        assert "boom" in capsys.readouterr().out


class TestScenarioHistory:
    """Tests for the ``scenario-history`` verb and its handler."""

    def test_handle_scenario_history_lists_runs(self, capsys):
        import asyncio

        client = AsyncMock()
        client.list_scenario_runs_async.return_value = []
        parsed = pyrit_scan.parse_args(["scenario-history", "5"])
        rc = asyncio.run(pyrit_scan._handle_scenario_history_async(client=client, parsed_args=parsed))
        assert rc == 0
        client.list_scenario_runs_async.assert_awaited_once_with(limit=5)
        assert "No scenario runs found" in capsys.readouterr().out


class TestScenarioParamFlow:
    """Regression tests for scenario-declared parameters flowing through the CLI."""

    @staticmethod
    def _build_mock_client(supported_params=None, status="COMPLETED"):
        from datetime import datetime
        from unittest.mock import AsyncMock

        from pyrit.models import ScenarioRunState
        from pyrit.models.catalog import (
            RegisteredScenario,
            ScenarioRunSummary,
        )

        now = datetime(2025, 1, 1, tzinfo=UTC)
        typed_params: list[Parameter] = []
        for p in supported_params or []:
            if isinstance(p, Parameter):
                typed_params.append(p)
            else:
                typed_params.append(
                    _sp(
                        name=p["name"],
                        description=p.get("description", ""),
                        default=p.get("default"),
                        param_type=p.get("param_type", "str"),
                        choices=p.get("choices"),
                        is_list=p.get("is_list", False),
                    )
                )

        client = AsyncMock()
        client.list_scenarios_async.return_value = [
            RegisteredScenario(
                scenario_name="foo",
                supported_parameter_names=[],
                scenario_type="X",
                description="",
                default_technique="",
                aggregate_techniques=[],
                all_techniques=[],
                default_datasets=[],
            )
        ]
        client.get_scenario_async.return_value = RegisteredScenario(
            scenario_name="foo",
            scenario_type="X",
            description="",
            default_technique="",
            aggregate_techniques=[],
            all_techniques=[],
            default_datasets=[],
            supported_parameters=typed_params,
            supported_parameter_names=[parameter.name for parameter in typed_params],
        )
        client.start_scenario_run_async.return_value = ScenarioRunSummary(
            scenario_result_id="rid",
            scenario_name="foo",
            scenario_version=0,
            status=ScenarioRunState.CREATED,
            created_at=now,
            updated_at=now,
        )
        client.get_scenario_run_async.return_value = ScenarioRunSummary(
            scenario_result_id="rid",
            scenario_name="foo",
            scenario_version=0,
            status=ScenarioRunState(status),
            created_at=now,
            updated_at=now,
        )
        # Default: get_scenario_run_results_async returns a valid result (happy path).
        client.get_scenario_run_results_async.return_value = _make_scenario_result()
        client.close_async = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=None)
        return client

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    @patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock)
    @patch("pyrit.cli._output.print_scenario_run_progress")
    def test_scenario_declared_flag_is_forwarded(self, _mock_prog, _mock_print, mock_client_class, _mock_probe):
        client = self._build_mock_client(supported_params=[{"name": "max_turns", "description": "..."}])
        mock_client_class.return_value = client

        result = pyrit_scan.main(["run", "foo", "--target", "t", "--max-turns", "7"])

        assert result == 0
        sent_request = client.start_scenario_run_async.call_args.kwargs["request"]
        assert sent_request.scenario_params == {"max_turns": "7"}

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    @patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock)
    @patch("pyrit.cli._output.print_scenario_run_progress")
    def test_typed_scenario_flags_are_forwarded_as_typed_values(
        self, _mock_prog, _mock_print, mock_client_class, _mock_probe
    ):
        client = self._build_mock_client(
            supported_params=[
                {"name": "dry_run", "description": "...", "param_type": "bool"},
                {
                    "name": "sample_ids",
                    "description": "...",
                    "param_type": "list[int]",
                    "is_list": True,
                },
            ]
        )
        mock_client_class.return_value = client

        result = pyrit_scan.main(["run", "foo", "--target", "t", "--dry-run", "yes", "--sample-ids", "1", "2"])

        assert result == 0
        sent_request = client.start_scenario_run_async.call_args.kwargs["request"]
        assert sent_request.scenario_params == {"dry_run": True, "sample_ids": [1, 2]}

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    @patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock)
    @patch("pyrit.cli._output.print_scenario_run_progress")
    def test_unknown_flag_after_valid_scenario_errors(self, _mock_prog, _mock_print, mock_client_class, _mock_probe):
        client = self._build_mock_client(supported_params=[{"name": "max_turns", "description": "..."}])
        mock_client_class.return_value = client

        result = pyrit_scan.main(["run", "foo", "--target", "t", "--max-turns", "7", "--unknown-flag"])

        assert result == 1
        client.start_scenario_run_async.assert_not_called()

    @patch(
        "pyrit.cli._server_launcher.ServerLauncher.probe_health_async",
        new_callable=AsyncMock,
        return_value=True,
    )
    @patch("pyrit.cli.api_client.PyRITApiClient")
    @patch("pyrit.cli._output.print_scenario_result_async", new_callable=AsyncMock)
    @patch("pyrit.cli._output.print_scenario_run_progress")
    def test_no_scenario_params_passes_through_cleanly(self, _mock_prog, _mock_print, mock_client_class, _mock_probe):
        client = self._build_mock_client(supported_params=[])
        mock_client_class.return_value = client

        result = pyrit_scan.main(["run", "foo", "--target", "t"])

        assert result == 0
        sent_request = client.start_scenario_run_async.call_args.kwargs["request"]
        assert sent_request.scenario_params is None

    def test_parse_args_tolerates_scenario_specific_flags(self):
        # Pass 1 must not error on scenario-declared flags (they're recognized in pass 2).
        parsed = pyrit_scan.parse_args(["run", "foo", "--target", "t", "--max-turns", "7"])
        assert parsed.scenario_name == "foo"
        assert parsed.target == "t"
        assert parsed._unknown_args == ["--max-turns", "7"]


class TestPollStreamsRetryWarnings:
    """The poll loop should stream retry warnings as attack results land."""

    async def test_poll_prints_retry_warnings_once(self, capsys):
        from datetime import datetime

        from pyrit.models import RetryEvent, ScenarioRunState
        from pyrit.models.catalog import AttackRetrySummary, ScenarioRunSummary

        now = datetime(2025, 1, 1, tzinfo=UTC)
        retry = RetryEvent(
            attempt_number=3,
            exception_type="RateLimitError",
            exception_message="429 Too Many Requests",
            component_role="objective_scorer",
            component_name="TrueFalseScorer",
            endpoint="https://ep/",
        )

        def _summary(*, status, with_retry):
            return ScenarioRunSummary(
                scenario_result_id="sr-1",
                scenario_name="s",
                scenario_version=0,
                status=status,
                created_at=now,
                updated_at=now,
                techniques_used=["a"],
                total_attacks=1,
                completed_attacks=1,
                objective_achieved_rate=0,
                attack_retries=(
                    [AttackRetrySummary(attack_result_id="ar-1", atomic_attack_name="baseline", retries=[retry])]
                    if with_retry
                    else []
                ),
            )

        client = MagicMock()
        # First poll: retry present but still running. Second poll: same retry, terminal.
        client.get_scenario_run_async = AsyncMock(
            side_effect=[
                _summary(status=ScenarioRunState.IN_PROGRESS, with_retry=True),
                _summary(status=ScenarioRunState.COMPLETED, with_retry=True),
            ]
        )

        with patch("asyncio.sleep", new=AsyncMock(return_value=None)):
            final = await pyrit_scan._poll_until_terminal_async(client=client, scenario_result_id="sr-1")

        assert final.status == ScenarioRunState.COMPLETED
        out = capsys.readouterr().out
        # The warning is printed exactly once despite appearing in both polls.
        assert out.count("retry #3") == 1
        assert "RateLimitError" in out
        assert "endpoint https://ep/" in out

    @pytest.mark.parametrize(("final_status", "streams_last"), [("FAILED", False), ("COMPLETED", True)])
    async def test_poll_prints_each_failed_attack_once(self, capsys, final_status: str, streams_last: bool):
        from datetime import datetime

        from pyrit.models import ScenarioRunState
        from pyrit.models.catalog import AttackErrorSummary, ScenarioRunSummary

        now = datetime(2025, 1, 1, tzinfo=UTC)

        def _failure(*, attack_result_id: str, name: str) -> AttackErrorSummary:
            return AttackErrorSummary(
                attack_result_id=attack_result_id,
                atomic_attack_name=name,
                error_type="UnprocessableEntityError",
                error_message="Error code: 422",
            )

        def _summary(*, status, failed_attacks):
            return ScenarioRunSummary(
                scenario_result_id="sr-1",
                scenario_name="s",
                scenario_version=0,
                status=status,
                created_at=now,
                updated_at=now,
                techniques_used=["a"],
                total_attacks=3,
                completed_attacks=1,
                objective_achieved_rate=0,
                failed_attacks=failed_attacks,
            )

        first = _failure(attack_result_id="ar-1", name="bijection_ds_a")
        last = _failure(attack_result_id="ar-2", name="bijection_ds_b")
        client = MagicMock()
        client.get_scenario_run_async = AsyncMock(
            side_effect=[
                _summary(status=ScenarioRunState.IN_PROGRESS, failed_attacks=[first]),
                _summary(status=ScenarioRunState.IN_PROGRESS, failed_attacks=[first]),
                _summary(status=ScenarioRunState(final_status), failed_attacks=[first, last]),
            ]
        )

        with patch("asyncio.sleep", new=AsyncMock(return_value=None)):
            final = await pyrit_scan._poll_until_terminal_async(client=client, scenario_result_id="sr-1")

        assert final.status == ScenarioRunState(final_status)
        out = capsys.readouterr().out
        assert out.count("failed [bijection_ds_a]: UnprocessableEntityError: Error code: 422") == 1
        # A failed run's summary lists the failures its last poll found; a completed run's results don't.
        assert out.count("failed [bijection_ds_b]") == (1 if streams_last else 0)
