# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import argparse
from uuid import UUID

import pytest

from pyrit.cli._cli_args import (
    parse_memory_labels,
    parse_run_arguments,
    positive_int,
)
from pyrit.models import Parameter


def test_parse_memory_labels_rejects_an_operation_name() -> None:
    assert parse_memory_labels('{"operator": "alice", "team": "red"}') == {"operator": "alice", "team": "red"}
    with pytest.raises(ValueError, match="--memory-labels contains 'operation'.*--operation-id"):
        parse_memory_labels('{"operation": "x", "team": "red"}')


def test_the_shell_says_what_replaces_max_retries(capsys: pytest.CaptureFixture[str]) -> None:
    assert parse_run_arguments(args_string="test --max-retries 2") == {"scenario_name": "test", "max_retries": 2}
    assert "use --scenario-error-policy instead" in capsys.readouterr().err


def test_shell_parsers_omit_unsupplied_arguments() -> None:
    assert parse_run_arguments(args_string="test") == {"scenario_name": "test"}


@pytest.mark.parametrize("annotation", [list[int], list[int] | None, list[int | None] | None])
def test_shell_nullable_catalog_lists_keep_per_element_coercion(annotation: object) -> None:
    original = Parameter(name="sample_ids", description="", param_type=annotation)
    restored = Parameter.model_validate_json(original.model_dump_json())
    assert parse_run_arguments(args_string="demo --sample-ids 1 2 3", declared_params=[restored]) == {
        "scenario_name": "demo",
        "scenario__sample_ids": [1, 2, 3],
    }
    assert parse_run_arguments(args_string="demo", declared_params=[restored]) == {"scenario_name": "demo"}


def _sp(*, name: str, description: str = "", param_type: str = "str") -> Parameter:
    """Build a real Parameter from Summary-style kwargs (param_type as a string)."""
    return Parameter.model_validate(
        {
            "name": name,
            "description": description,
            "default": None,
            "type_name": param_type,
            "choices": None,
            "is_list": False,
        }
    )


def test_argparse_validator_reports_a_value_error_to_argparse() -> None:
    assert positive_int("2") == 2
    with pytest.raises(argparse.ArgumentTypeError, match="must be at least 1"):
        positive_int("0")


def test_parse_run_arguments_skips_scenario_params_colliding_with_builtins():
    """
    Scenario ``supported_parameters`` include framework common params (e.g. memory_labels)
    whose flags match built-ins. Those must be silently dropped, not raise, so ``run`` works.
    """
    declared_params = [
        _sp(name="memory_labels", description="Common framework param."),
        _sp(name="max_concurrency", description="Common framework param.", param_type="int"),
        _sp(name="max_turns", description="Scenario custom param.", param_type="int"),
    ]

    result = parse_run_arguments(
        args_string="airt.scam --target openai_chat --max-turns 3",
        declared_params=declared_params,
    )

    assert result["scenario_name"] == "airt.scam"
    assert result["target"] == "openai_chat"
    # The dropped common params keep their built-in result keys (not scenario__-prefixed).
    assert result["scenario__max_turns"] == 3
    assert "scenario__memory_labels" not in result
    assert "scenario__max_concurrency" not in result


def test_parse_run_arguments_first_wins_on_scenario_vs_scenario_collision():
    """Two scenario params normalizing to the same CLI flag: first wins, second is dropped (parity with pyrit_scan)."""
    declared_params = [
        _sp(name="max_turns", description="First."),
        _sp(name="max-turns", description="Normalizes to the same flag."),
    ]

    result = parse_run_arguments(
        args_string="airt.scam --max-turns 4",
        declared_params=declared_params,
    )

    # The first declaration owns the flag; only one scenario__ key is produced.
    assert result["scenario__max_turns"] == "4"
    assert "scenario__max-turns" not in result


def test_parse_run_arguments_operation_id() -> None:
    result = parse_run_arguments(
        args_string="foo --target t --operation-id 11111111-1111-4111-8111-111111111111",
        declared_params=[_sp(name="operation_id")],
    )

    assert result["operation_id"] == UUID("11111111-1111-4111-8111-111111111111")
    assert "scenario__operation_id" not in result


def test_parse_run_arguments_without_operation_id() -> None:
    result = parse_run_arguments(args_string="foo --target t")

    assert "operation_id" not in result


@pytest.mark.parametrize("value", ["not-a-uuid", ""])
def test_parse_run_arguments_invalid_operation_id(value: str) -> None:
    with pytest.raises(ValueError):
        parse_run_arguments(args_string=f"foo --target t --operation-id {value}")
