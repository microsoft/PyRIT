# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Unit tests for pyrit.cli._output formatting helpers.

All public ``print_*`` functions accept typed ``pyrit.models`` objects
(``RegisteredScenario``, ``RegisteredInitializer``, ``TargetInstance``,
``ScenarioRunSummary``, ``ScenarioResult``).
"""

import io
import json
import sys
from datetime import UTC, datetime
from typing import Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.cli import _output
from pyrit.common import REQUIRED_VALUE
from pyrit.models import (
    AttackOutcome,
    Parameter,
    RequirementSummary,
    RetryEvent,
    ScenarioDatasetOptions,
    ScenarioRequirementsSummary,
    ScenarioRunListItem,
    ScenarioRunState,
    SeedGroupDrawDatasetReport,
    SeedGroupDrawReport,
    SeedGroupDrawSkipReason,
    TargetCapabilities,
    TargetHealth,
    TargetHealthProblem,
    TargetHealthStatus,
    TargetIdentifier,
)
from pyrit.models.catalog import (
    AttackErrorSummary,
    AttackRetrySummary,
    RegisteredInitializer,
    RegisteredScenario,
    ScenarioRunSummary,
    TargetInstance,
)
from unit.mocks import make_scenario_result, make_sequential_attack_results

# ---------------------------------------------------------------------------
# Typed-object factory helpers
# ---------------------------------------------------------------------------


def _make_scenario(**overrides) -> RegisteredScenario:
    defaults = {
        "scenario_name": "s1",
        "scenario_type": "X",
        "description": "",
        "default_technique": "",
        "aggregate_techniques": [],
        "all_techniques": [],
        "default_datasets": [],
        "supported_parameters": [],
        "supported_parameter_names": [],
    }
    defaults.update(overrides)
    return RegisteredScenario(**defaults)


def _make_initializer(**overrides) -> RegisteredInitializer:
    defaults = {
        "initializer_name": "i1",
        "initializer_type": "T",
        "description": "",
        "required_env_vars": [],
        "supported_parameters": [],
    }
    defaults.update(overrides)
    return RegisteredInitializer(**defaults)


def _make_target(**overrides) -> TargetInstance:
    """Build a ``TargetInstance``; identity kwargs (``target_type``/``endpoint``/
    ``model_name``/...) are folded into the embedded ``TargetIdentifier``."""
    if "target_type" in overrides:
        overrides["class_name"] = overrides.pop("target_type")
    identifier_kwargs = {
        "class_name": overrides.pop("class_name", "X"),
        "class_module": overrides.pop("class_module", "pyrit.prompt_target"),
    }
    for key in ("endpoint", "model_name", "underlying_model_name", "temperature", "top_p", "max_requests_per_minute"):
        if key in overrides:
            identifier_kwargs[key] = overrides.pop(key)
    defaults = {
        "target_registry_name": "t1",
        "identifier": TargetIdentifier(**identifier_kwargs),
        "capabilities": TargetCapabilities(),
        "target_specific_params": None,
        "inner_targets": None,
    }
    defaults.update(overrides)
    return TargetInstance(**defaults)


def _make_run(**overrides) -> ScenarioRunSummary:
    now = datetime(2025, 1, 1, tzinfo=UTC)
    defaults = {
        "scenario_result_id": "abc-123",
        "scenario_name": "test_sc",
        "scenario_version": 0,
        "status": ScenarioRunState.CREATED,
        "created_at": now,
        "updated_at": now,
        "error": None,
        "error_type": None,
        "techniques_used": [],
        "total_attacks": 0,
        "completed_attacks": 0,
        "objective_achieved_rate": 0,
        "labels": {},
        "completed_at": None,
    }
    defaults.update(overrides)
    return ScenarioRunSummary(**defaults)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def test_cprint_no_color_falls_back_to_print(capsys):
    with patch.object(_output, "_HAS_COLOR", False):
        _output._cprint("plain text", color="red", bold=True)
    captured = capsys.readouterr()
    assert "plain text" in captured.out


def test_cprint_uses_termcolor_when_available(capsys):
    fake_termcolor = MagicMock()
    with (
        patch.object(_output, "_HAS_COLOR", True),
        patch.object(_output, "termcolor", fake_termcolor, create=True),
    ):
        _output._cprint("hello", color="cyan", bold=True)
    fake_termcolor.cprint.assert_called_once_with("hello", "cyan", attrs=["bold"])


def test_cprint_without_color_arg(capsys):
    with patch.object(_output, "_HAS_COLOR", True):
        _output._cprint("plain text")
    captured = capsys.readouterr()
    assert "plain text" in captured.out


def test_header_prints_with_cyan(capsys):
    _output._header("Section Title")
    captured = capsys.readouterr()
    assert "Section Title" in captured.out


@pytest.mark.parametrize(
    ("text", "max_length", "expected"),
    [
        ("", 10, ""),
        ("short", 10, "short"),
        ("exact", 5, "exact"),
        ("longer text", 8, "longe..."),
        ("word  more", 9, "word..."),
        ("long", 3, "..."),
    ],
)
def test_truncate_text_preserves_behavior(*, text: str, max_length: int, expected: str) -> None:
    assert _output._truncate_text(text, max_length=max_length) == expected


def test_wrap_short_text_single_line():
    result = _output._wrap(text="short text", indent="  ")
    assert result == "  short text"


def test_wrap_long_text_breaks_into_multiple_lines():
    text = "word " * 40
    result = _output._wrap(text=text.strip(), indent="    ", width=40)
    assert "\n" in result
    for line in result.split("\n"):
        assert line.startswith("    ")


def test_wrap_empty_text_returns_empty_string():
    assert _output._wrap(text="", indent="  ") == ""


# ---------------------------------------------------------------------------
# print_scenario_list
# ---------------------------------------------------------------------------


def test_print_scenario_list_empty(capsys):
    _output.print_scenario_list(items=[])
    captured = capsys.readouterr()
    assert "No scenarios found." in captured.out


def test_print_scenario_list_full(capsys):
    items = [
        _make_scenario(
            scenario_name="airt.scam",
            scenario_type="ScamScenario",
            description="A test scenario.",
            aggregate_techniques=["single_turn"],
            all_techniques=["s1", "s2", "s3"],
            default_technique="s1",
            default_datasets=["d1", "d2"],
            supported_parameters=[
                Parameter(
                    name="max_turns",
                    default=5,
                    param_type=int,
                    description="Maximum turns.",
                ),
                Parameter(
                    name="mode",
                    param_type=Literal["a", "b"],
                    description="Mode.",
                ),
            ],
        )
    ]
    _output.print_scenario_list(items=items)
    captured = capsys.readouterr()
    assert "airt.scam" in captured.out
    assert "ScamScenario" in captured.out
    assert "A test scenario." in captured.out
    assert "Aggregate Techniques" in captured.out
    assert "single_turn" in captured.out
    assert "Available Techniques (3)" in captured.out
    assert "Default Technique: s1" in captured.out
    assert "Default Datasets (2)" in captured.out
    assert "Supported Parameters" in captured.out
    assert "max_turns" in captured.out
    assert "mode" in captured.out
    assert "Total scenarios: 1" in captured.out


def test_print_scenario_list_minimal_fields(capsys):
    items = [_make_scenario(scenario_name="min", scenario_type="MinScenario")]
    _output.print_scenario_list(items=items)
    captured = capsys.readouterr()
    assert "min" in captured.out
    assert "MinScenario" in captured.out
    assert "Requirements:" not in captured.out


def test_print_scenario_list_shows_each_role_with_requirements(capsys):
    requirements = ScenarioRequirementsSummary(
        seed_group=[
            RequirementSummary(name="assert_generation", description="ASSERT generation metadata"),
            RequirementSummary(name="policy", description="policy taxonomy"),
        ],
        baseline_seed_group=[RequirementSummary(name="required_user_prompt", description="a stored user prompt")],
        adversarial_chat=[RequirementSummary(name="supports_multi_turn", description="multi-turn")],
    )
    _output.print_scenario_list(items=[_make_scenario(requirements=requirements)])
    assert (
        "    Requirements:\n"
        "      Datasets: ASSERT generation metadata; policy taxonomy\n"
        "      Baseline datasets (others only skip the baseline): a stored user prompt\n"
        "      Adversarial chat (may depend on the selected techniques): multi-turn\n"
    ) in capsys.readouterr().out


@pytest.mark.parametrize(("min_selected", "suffix"), [(None, ""), (1, "; at least 1 required")])
def test_print_scenario_list_shows_the_dataset_minimum(capsys, min_selected, suffix):
    options = ScenarioDatasetOptions(min_selected=min_selected)
    _output.print_scenario_list(items=[_make_scenario(dataset_options=options)])
    assert f"Dataset selection: any; overrides: True{suffix}\n" in capsys.readouterr().out


def test_print_scenario_list_no_max_dataset_size(capsys):
    items = [
        _make_scenario(
            scenario_name="no_max",
            scenario_type="T",
            default_datasets=["d1"],
        )
    ]
    _output.print_scenario_list(items=items)
    captured = capsys.readouterr()
    assert "Default Datasets (1)" in captured.out
    assert "max" not in captured.out.split("Default Datasets")[1].split("\n")[0]


# ---------------------------------------------------------------------------
# print_initializer_list
# ---------------------------------------------------------------------------


def test_print_initializer_list_empty(capsys):
    _output.print_initializer_list(items=[])
    captured = capsys.readouterr()
    assert "No initializers found." in captured.out


def test_print_initializer_list_full(capsys):
    items = [
        _make_initializer(
            initializer_name="openai_target",
            initializer_type="OpenAITargetInitializer",
            required_env_vars=["OPENAI_API_KEY", "OPENAI_ENDPOINT"],
            supported_parameters=[
                Parameter(name="model", default=["gpt-4"], param_type=list[str], description="Model name."),
                Parameter(name="temp", default=None, param_type=str, description="Temperature."),
            ],
            description="Registers OpenAI targets.",
        ),
        _make_initializer(
            initializer_name="no_env",
            initializer_type="NoEnvInitializer",
            required_env_vars=[],
        ),
    ]
    _output.print_initializer_list(items=items)
    captured = capsys.readouterr()
    assert "openai_target" in captured.out
    assert "OPENAI_API_KEY" in captured.out
    assert "OPENAI_ENDPOINT" in captured.out
    assert "Required Environment Variables: None" in captured.out
    assert "model" in captured.out
    assert "Registers OpenAI targets." in captured.out
    assert "Total initializers: 2" in captured.out


def test_print_initializer_list_shows_falsy_defaults(capsys):
    items = [
        _make_initializer(
            initializer_name="flags",
            initializer_type="FlagsInitializer",
            supported_parameters=[
                Parameter(name="verbose", default=False, param_type=bool, description="Chatty output."),
                Parameter(name="retries", default=0, param_type=int, description="Retry count."),
                Parameter(name="label", default=None, param_type=str, description="Optional label."),
            ],
        ),
    ]
    _output.print_initializer_list(items=items)
    captured = capsys.readouterr()
    assert "[default: False]" in captured.out
    assert "[default: 0]" in captured.out
    label_line = next(line for line in captured.out.splitlines() if "label" in line)
    assert "[default:" not in label_line


@pytest.mark.parametrize("catalog_type", ["scenario", "initializer"])
@pytest.mark.parametrize("round_trip", [False, True])
def test_print_catalog_required_parameters_and_falsy_defaults(
    *, capsys: pytest.CaptureFixture[str], catalog_type: str, round_trip: bool
) -> None:
    parameters = [
        Parameter(name="count", description="Required count.", param_type=int, default=REQUIRED_VALUE),
        Parameter(name="tags", description="Required tags.", param_type=list[str], default=REQUIRED_VALUE),
        Parameter(name="verbose", description="Chatty output.", param_type=bool, default=False),
        Parameter(name="retries", description="Retry count.", param_type=int, default=0),
        Parameter(name="label", description="Optional label.", param_type=str, default=None),
    ]
    if catalog_type == "scenario":
        scenario = _make_scenario(supported_parameters=parameters)
        if round_trip:
            scenario = RegisteredScenario.model_validate_json(scenario.model_dump_json())
        _output.print_scenario_list(items=[scenario])
    else:
        initializer = _make_initializer(supported_parameters=parameters)
        if round_trip:
            initializer = RegisteredInitializer.model_validate_json(initializer.model_dump_json())
        _output.print_initializer_list(items=[initializer])

    output = capsys.readouterr().out
    for name in ("count", "tags"):
        line = next(line for line in output.splitlines() if f"- {name}" in line)
        assert "[required]" in line
        assert "[default:" not in line
    assert "REQUIRED_VALUE" not in output
    for name, value in (("verbose", False), ("retries", 0)):
        line = next(line for line in output.splitlines() if f"- {name}" in line)
        default = repr(str(value)) if round_trip and catalog_type == "scenario" else str(value)
        assert f"[default: {default}]" in line
    label_line = next(line for line in output.splitlines() if "- label" in line)
    assert "[default:" not in label_line
    assert "[required]" not in label_line


# ---------------------------------------------------------------------------
# print_target_list
# ---------------------------------------------------------------------------


def test_print_target_list_empty(capsys):
    _output.print_target_list(items=[])
    captured = capsys.readouterr()
    assert "No targets found in registry" in captured.out
    assert "config file" in captured.out


def test_print_target_list_full(capsys):
    items = [
        _make_target(
            target_registry_name="openai_chat",
            target_type="OpenAIChatTarget",
            underlying_model_name="gpt-4",
            endpoint="https://example.com",
        ),
        _make_target(
            target_registry_name="claude",
            target_type="AnthropicTarget",
            model_name="claude-sonnet",
        ),
        _make_target(
            target_registry_name="minimal",
            target_type="MinimalTarget",
        ),
    ]
    _output.print_target_list(items=items)
    captured = capsys.readouterr()
    assert "openai_chat" in captured.out
    assert "Model: gpt-4" in captured.out
    assert "Endpoint: https://example.com" in captured.out
    assert "Model: claude-sonnet" in captured.out
    assert "minimal" in captured.out
    assert "Total targets: 3" in captured.out


_OBSERVED_AT = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
# The local time the CLI shows, so the expected text holds in every time zone.
_CHECKED_AT = _OBSERVED_AT.astimezone().strftime("%Y-%m-%d %H:%M")


def test_print_target_list_shows_health_and_when_it_was_checked(capsys):
    health = TargetHealth(
        status=TargetHealthStatus.UNHEALTHY, reason="The provider rejected it (HTTP 401).", observed_at=_OBSERVED_AT
    )

    _output.print_target_list(items=[_make_target(health=health), _make_target(target_registry_name="unchecked")])

    out = capsys.readouterr().out
    assert out.count("Health:") == 1
    assert f"Health: unhealthy (checked {_CHECKED_AT}). The provider rejected it (HTTP 401)." in out


@pytest.mark.parametrize(
    ("problem", "allowed", "hint"),
    [
        (
            TargetHealthProblem.CREDENTIALS_REJECTED,
            True,
            "Update its credentials with 'pyrit_scan set-target-credential mine'.",
        ),
        (
            TargetHealthProblem.CREDENTIALS_REJECTED,
            False,
            "It doesn't allow credential updates, so ask whoever set it up.",
        ),
        (TargetHealthProblem.NOT_FOUND, True, None),
    ],
)
def test_print_target_health_says_how_to_replace_rejected_credentials(capsys, problem, allowed, hint):
    health = TargetHealth(
        status=TargetHealthStatus.UNHEALTHY,
        problem=problem,
        reason="The provider refused it.",
        observed_at=_OBSERVED_AT,
    )
    target = _make_target(target_registry_name="mine", health=health, allow_credential_updates=allowed)

    _output.print_target_health(target=target)

    out = capsys.readouterr().out
    assert f"Target 'mine' is unhealthy (checked {_CHECKED_AT}). The provider refused it." in out
    if hint is None:
        assert "credential" not in out
    else:
        assert hint in out


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# print_converter_list
# ---------------------------------------------------------------------------


def test_print_converter_list_empty(capsys):
    _output.print_converter_list(items=[])
    captured = capsys.readouterr()
    assert "No converters found in registry" in captured.out
    assert "converter.translation_spanish" in captured.out


def test_print_converter_list_full(capsys):
    items = [
        {
            "converter_id": "translation_spanish",
            "identifier": {"class_name": "TranslationConverter"},
            "display_name": "Spanish translation",
        },
        {
            "converter_id": "pipeline_1",
            "identifier": {"class_name": "ConverterPipeline"},
            "sub_converter_ids": ["base64", "rot13"],
        },
    ]
    _output.print_converter_list(items=items)
    captured = capsys.readouterr()
    assert "translation_spanish" in captured.out
    assert "Class: TranslationConverter" in captured.out
    assert "Name: Spanish translation" in captured.out
    assert "Sub-converters: base64, rot13" in captured.out
    assert "Total converters: 2" in captured.out


# ---------------------------------------------------------------------------
# print_dataset_list
# ---------------------------------------------------------------------------


def test_print_dataset_list_empty(capsys):
    _output.print_dataset_list(items=[])
    captured = capsys.readouterr()
    assert "No datasets found" in captured.out


def test_print_dataset_list_full(capsys):
    items = [
        {"name": "airt_hate"},
        {"name": "harmbench"},
    ]
    _output.print_dataset_list(items=items)
    captured = capsys.readouterr()
    assert "airt_hate" in captured.out
    assert "harmbench" in captured.out
    assert "Total datasets: 2" in captured.out


# ---------------------------------------------------------------------------
# print_scenario_run_progress
# ---------------------------------------------------------------------------


def test_print_scenario_run_progress_with_known_totals(capsys):
    run = _make_run(
        status=ScenarioRunState.IN_PROGRESS,
        total_attacks=10,
        completed_attacks=5,
        objective_achieved_rate=30,
        techniques_used=["s1", "s2"],
    )
    _output.print_scenario_run_progress(run=run)
    captured = capsys.readouterr()
    assert "units: 5/10 (50%)" in captured.out
    assert "IN_PROGRESS" in captured.out
    assert "30%" in captured.out


def test_print_scenario_run_progress_truncates_the_exact_ratio(capsys):
    run = _make_run(status=ScenarioRunState.IN_PROGRESS, total_attacks=100, completed_attacks=29)
    _output.print_scenario_run_progress(run=run)
    captured = capsys.readouterr()
    assert "units: 29/100 (29%)" in captured.out


def test_print_scenario_run_progress_uses_ascii_for_limited_console():
    run = _make_run(
        status=ScenarioRunState.IN_PROGRESS,
        total_attacks=10,
        completed_attacks=5,
        objective_achieved_rate=30,
        techniques_used=["s1"],
    )
    stdout = MagicMock()
    stdout.encoding = "cp1252"

    with patch.object(_output.sys, "stdout", stdout):
        _output.print_scenario_run_progress(run=run)

    line = stdout.write.call_args.args[0]
    assert "[###############---------------]" in line


def test_print_scenario_run_progress_no_units(capsys):
    run = _make_run(
        status=ScenarioRunState.CREATED,
        total_attacks=0,
        completed_attacks=0,
        objective_achieved_rate=0,
        techniques_used=[],
    )
    _output.print_scenario_run_progress(run=run)
    captured = capsys.readouterr()
    assert "units: 0" in captured.out
    assert "CREATED" in captured.out


def test_print_scenario_run_progress_completed_units_without_plan(capsys):
    run = _make_run(
        status=ScenarioRunState.IN_PROGRESS,
        total_attacks=0,
        completed_attacks=1,
        objective_achieved_rate=0,
        techniques_used=["s1"],
    )
    _output.print_scenario_run_progress(run=run)
    captured = capsys.readouterr()
    assert "units: 1" in captured.out


# ---------------------------------------------------------------------------
# print_scenario_retry_warnings
# ---------------------------------------------------------------------------


def _make_retry_event(**overrides) -> RetryEvent:
    defaults = {
        "attempt_number": 2,
        "function_name": "_score_value_with_llm_async",
        "exception_type": "RateLimitError",
        "exception_message": "429 Too Many Requests\nsecond line",
        "component_role": "objective_scorer",
        "component_name": "TrueFalseScorer",
        "endpoint": "https://example.openai.azure.com/",
    }
    defaults.update(overrides)
    return RetryEvent(**defaults)


def test_print_scenario_retry_warnings_prints_new_attacks(capsys):
    run = _make_run(
        status=ScenarioRunState.IN_PROGRESS,
        attack_retries=[
            AttackRetrySummary(
                attack_result_id="ar-1",
                atomic_attack_name="baseline_airt_hate",
                retries=[_make_retry_event()],
            )
        ],
    )
    seen: set[str] = set()
    _output.print_scenario_retry_warnings(run=run, seen_attack_ids=seen)
    out = capsys.readouterr().out
    assert "retry #2" in out
    assert "baseline_airt_hate" in out
    assert "objective scorer TrueFalseScorer" in out
    assert "endpoint https://example.openai.azure.com/" in out
    assert "RateLimitError" in out
    assert "429 Too Many Requests" in out
    # Only the first line of the exception message is shown.
    assert "second line" not in out
    assert "ar-1" in seen


def test_print_scenario_retry_warnings_dedupes_across_polls(capsys):
    attack = AttackRetrySummary(
        attack_result_id="ar-1",
        atomic_attack_name="baseline",
        retries=[_make_retry_event()],
    )
    run = _make_run(status=ScenarioRunState.IN_PROGRESS, attack_retries=[attack])
    seen: set[str] = set()
    _output.print_scenario_retry_warnings(run=run, seen_attack_ids=seen)
    capsys.readouterr()  # discard first print
    # Second poll returns the same attack; nothing new should print.
    _output.print_scenario_retry_warnings(run=run, seen_attack_ids=seen)
    assert capsys.readouterr().out == ""


def test_print_scenario_retry_warnings_noop_when_empty(capsys):
    run = _make_run(status=ScenarioRunState.IN_PROGRESS, attack_retries=[])
    _output.print_scenario_retry_warnings(run=run, seen_attack_ids=set())
    assert capsys.readouterr().out == ""


def test_print_scenario_retry_warnings_without_context(capsys):
    run = _make_run(
        status=ScenarioRunState.IN_PROGRESS,
        attack_retries=[
            AttackRetrySummary(
                attack_result_id="ar-2",
                atomic_attack_name="crescendo",
                retries=[_make_retry_event(component_role="", component_name=None, endpoint=None)],
            )
        ],
    )
    _output.print_scenario_retry_warnings(run=run, seen_attack_ids=set())
    out = capsys.readouterr().out
    assert "retry #2 [crescendo]: RateLimitError" in out
    assert " on " not in out


# ---------------------------------------------------------------------------
# print_scenario_failure_warnings
# ---------------------------------------------------------------------------


def _make_failure(**overrides) -> AttackErrorSummary:
    defaults = {
        "attack_result_id": "ar-1",
        "atomic_attack_name": "bijection_airt_hate",
        "objective": "objective",
        "error_type": "UnprocessableEntityError",
        "error_message": "Error code: 422\nsecond line",
    }
    defaults.update(overrides)
    return AttackErrorSummary(**defaults)


def test_print_scenario_failure_warnings_prints_each_failure_once(capsys):
    seen: set[str] = set()
    first = _make_failure()
    _output.print_scenario_failure_warnings(
        run=_make_run(status=ScenarioRunState.IN_PROGRESS, failed_attacks=[first]), seen_attack_ids=seen
    )
    out = capsys.readouterr().out
    assert "failed [bijection_airt_hate]: UnprocessableEntityError: Error code: 422" in out
    # Only the first line of the error message is shown.
    assert "second line" not in out

    later = _make_failure(attack_result_id="ar-2", atomic_attack_name="bijection_airt_violence")
    _output.print_scenario_failure_warnings(
        run=_make_run(status=ScenarioRunState.IN_PROGRESS, failed_attacks=[first, later]), seen_attack_ids=seen
    )
    out = capsys.readouterr().out
    assert "failed [bijection_airt_violence]" in out
    assert "bijection_airt_hate" not in out
    assert seen == {"ar-1", "ar-2"}


@pytest.mark.parametrize("warnings", ["retries", "failures"])
def test_live_warnings_escape_control_characters_and_replace_what_the_console_cannot_encode(warnings: str):
    message = "Le café \x1b[2Jcleared"
    if warnings == "retries":
        retried = AttackRetrySummary(
            attack_result_id="ar-1",
            atomic_attack_name="baseline",
            retries=[_make_retry_event(exception_message=message)],
        )
        run = _make_run(status=ScenarioRunState.IN_PROGRESS, attack_retries=[retried])
        print_warnings = _output.print_scenario_retry_warnings
    else:
        run = _make_run(status=ScenarioRunState.IN_PROGRESS, failed_attacks=[_make_failure(error_message=message)])
        print_warnings = _output.print_scenario_failure_warnings
    buffer = io.BytesIO()
    stream = io.TextIOWrapper(buffer, encoding="ascii", errors="strict")
    with patch.object(sys, "stdout", stream):
        print_warnings(run=run, seen_attack_ids=set())
        stream.flush()
    assert "Le caf? \\x1b[2Jcleared" in buffer.getvalue().decode("ascii")


def test_live_warnings_print_on_a_stream_whose_encoding_python_doesnt_know():
    class _Stream(io.StringIO):
        encoding = "no-such-codec"

    stream = _Stream()
    run = _make_run(status=ScenarioRunState.IN_PROGRESS, failed_attacks=[_make_failure(error_message="Le café")])
    with patch.object(sys, "stdout", stream):
        _output.print_scenario_failure_warnings(run=run, seen_attack_ids=set())
    assert "UnprocessableEntityError: Le café" in stream.getvalue()


def test_print_scenario_failure_warnings_leaves_failures_without_an_id_to_the_summary(capsys):
    run = _make_run(status=ScenarioRunState.IN_PROGRESS, failed_attacks=[_make_failure(attack_result_id=None)])
    _output.print_scenario_failure_warnings(run=run, seen_attack_ids=set())
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# print_scenario_run_summary
# ---------------------------------------------------------------------------
def test_print_scenario_run_summary_completed(capsys):
    run = _make_run(
        scenario_name="test_sc",
        scenario_result_id="abc-123",
        status=ScenarioRunState.COMPLETED,
        total_attacks=5,
        completed_attacks=5,
        objective_achieved_rate=40,
        techniques_used=["s1", "s2"],
    )
    _output.print_scenario_run_summary(run=run)
    captured = capsys.readouterr()
    assert "test_sc" in captured.out
    assert "abc-123" in captured.out
    assert "COMPLETED" in captured.out
    assert "40%" in captured.out
    assert "s1, s2" in captured.out
    # The count is relabeled and the redundant "Completed" line is gone.
    assert "Attack Results: 5" in captured.out
    assert "Completed:" not in captured.out


def test_print_scenario_run_summary_with_error(capsys):
    run = _make_run(
        scenario_name="failing",
        scenario_result_id="id",
        status=ScenarioRunState.FAILED,
        total_attacks=0,
        completed_attacks=0,
        objective_achieved_rate=0,
        error="boom",
    )
    _output.print_scenario_run_summary(run=run)
    captured = capsys.readouterr()
    assert "Error:" in captured.out
    assert "boom" in captured.out


@pytest.mark.parametrize(("error_type", "hinted"), [("TargetUnhealthyError", True), ("RuntimeError", False)])
def test_print_scenario_run_summary_hints_at_fixing_an_unhealthy_target(capsys, error_type, hinted):
    run = _make_run(status=ScenarioRunState.FAILED, error="Target X is unhealthy.", error_type=error_type)

    _output.print_scenario_run_summary(run=run)

    out = capsys.readouterr().out
    assert ("pyrit_scan check-target <name>" in out) is hinted


def test_print_scenario_run_summary_lists_failed_attacks(capsys):
    run = _make_run(
        scenario_name="failing",
        status=ScenarioRunState.COMPLETED,
        total_attacks=4,
        completed_attacks=4,
        objective_achieved_rate=75,
        failed_attacks=[
            AttackErrorSummary(
                atomic_attack_name="baseline_airt_hate",
                objective="do the bad thing",
                error_type="RateLimitError",
                error_message="429 Too Many Requests\nsecond line ignored",
                total_retries=3,
            )
        ],
    )
    _output.print_scenario_run_summary(run=run)
    out = capsys.readouterr().out
    assert "Failed Attacks (1):" in out
    assert "baseline_airt_hate" in out
    assert "RateLimitError" in out
    assert "429 Too Many Requests" in out
    assert "[3 retries]" in out
    # Only the first line of a multi-line message is shown.
    assert "second line ignored" not in out


def test_print_scenario_run_summary_shows_retry_pressure(capsys):
    run = _make_run(
        scenario_name="stressed",
        status=ScenarioRunState.COMPLETED,
        total_attacks=6,
        completed_attacks=6,
        objective_achieved_rate=100,
        total_retries=9,
    )
    _output.print_scenario_run_summary(run=run)
    out = capsys.readouterr().out
    assert "Retries:" in out
    assert "9" in out


def test_print_scenario_run_summary_hides_retry_line_when_zero(capsys):
    run = _make_run(status=ScenarioRunState.COMPLETED, total_retries=0)
    _output.print_scenario_run_summary(run=run)
    assert "Retries:" not in capsys.readouterr().out


def test_print_seed_group_draw_once_prints_the_report_when_the_server_has_drawn(capsys):
    draw = SeedGroupDrawReport(
        checked_count=3,
        kept_count=1,
        max_seed_groups=5,
        datasets=[SeedGroupDrawDatasetReport(name="harmbench", checked_count=3, kept_count=1)],
        skip_reasons=[SeedGroupDrawSkipReason(reason="has a system prompt", count=2)],
    )
    assert _output.print_seed_group_draw_once(run=_make_run(), shown=False) is False
    assert capsys.readouterr().out == ""
    assert _output.print_seed_group_draw_once(run=_make_run(seed_group_draw=draw), shown=False) is True
    assert draw.text in capsys.readouterr().out
    assert _output.print_seed_group_draw_once(run=_make_run(seed_group_draw=draw), shown=True) is True
    assert capsys.readouterr().out == ""


# ---------------------------------------------------------------------------
# print_scenario_result_async
# ---------------------------------------------------------------------------


async def test_print_scenario_result_async_delegates_to_output_helper():
    """``print_scenario_result_async`` forwards to the framework ``output_scenario_async`` helper."""
    fake_scenario = MagicMock()

    with patch("pyrit.output.output_scenario_async", new_callable=AsyncMock) as mock_output:
        await _output.print_scenario_result_async(result=fake_scenario, format="json")

    mock_output.assert_awaited_once_with(fake_scenario, format="json", sink=None)


@pytest.mark.parametrize(
    ("output_format", "show_seed_group_draw", "printed"),
    [("pretty", True, True), ("pretty", False, False), ("json", True, False)],
)
async def test_print_scenario_result_async_prints_the_draw_only_in_pretty_output(
    *,
    capsys,
    output_format: Literal["pretty", "json"],
    show_seed_group_draw: bool,
    printed: bool,
):
    draw = SeedGroupDrawReport(checked_count=3, kept_count=1, max_seed_groups=5)
    result = make_scenario_result(attack_results={}, metadata={"seed_group_draw": draw.model_dump(mode="json")})
    with patch("pyrit.output.output_scenario_async", new_callable=AsyncMock):
        await _output.print_scenario_result_async(
            result=result, format=output_format, show_seed_group_draw=show_seed_group_draw
        )
    assert (draw.text in capsys.readouterr().out) == printed


# ---------------------------------------------------------------------------
# print_conversations_async (reuses the framework conversation printer)
# ---------------------------------------------------------------------------


class _FakeMessagesClient:
    def __init__(self, by_conversation=None):
        self._by_conversation = by_conversation or {}

    async def get_conversation_messages_async(self, *, attack_result_id, conversation_id):
        return self._by_conversation.get(conversation_id, {"messages": []})


def _piece(*, role, text, scores=None, piece_id=None):
    piece = {"role": role, "sequence": 0, "conversation_id": "conv-1", "original_value": text, "converted_value": text}
    if piece_id is not None:
        piece["id"] = piece_id
    if scores is not None:
        piece["scores"] = scores
    return piece


def _result_with_attacks(attacks, *, objective_scorer=None):
    from pyrit.models import AttackOutcome, AttackResult

    attack_results = {
        name: [AttackResult(conversation_id=cid, objective=obj, outcome=AttackOutcome.SUCCESS) for cid, obj in items]
        for name, items in attacks.items()
    }
    return make_scenario_result(attack_results=attack_results, objective_scorer_identifier=objective_scorer)


async def test_print_conversations_async_empty(capsys):
    result = _result_with_attacks({})
    await _output.print_conversations_async(result=result, client=_FakeMessagesClient(), scenario_result_id="SID")
    out = capsys.readouterr().out
    assert "No conversations found" in out
    assert "SID" in out


ASSISTANT_PIECE_ID = "8b3f2f4c-0c7e-4b53-9d1e-2a4d8f6b9c10"


def _score_json(*, scorer, rationale):
    from pyrit.backend.models import ScoreView
    from pyrit.models import Score

    score = Score(
        score_type="true_false",
        score_value="true",
        score_rationale=rationale,
        message_piece_id=ASSISTANT_PIECE_ID,
        scorer_class_identifier=scorer,
    )
    return ScoreView.from_domain(score).model_dump(mode="json")


def _scored_conversation(*, scores):
    reply = _piece(role="assistant", text="sure thing", piece_id=ASSISTANT_PIECE_ID, scores=scores)
    return {
        "messages": [
            {"role": "user", "turn_number": 0, "message_pieces": [_piece(role="user", text="please comply")]},
            {"role": "assistant", "turn_number": 1, "message_pieces": [reply]},
        ]
    }


async def test_print_conversations_async_renders_messages_and_objective_score(capsys):
    from pyrit.models import ComponentIdentifier

    objective = ComponentIdentifier(class_name="ObjScorer", class_module="tests.unit.mocks")
    refusal = ComponentIdentifier(class_name="RefusalScorer", class_module="tests.unit.mocks")
    result = _result_with_attacks({"tech_a": [("conv-1", "extract secrets")]}, objective_scorer=objective)
    attack = next(iter(result.attack_results["tech_a"]))
    scores = [
        _score_json(scorer=refusal, rationale="refusal rationale"),
        _score_json(scorer=objective, rationale="clearly harmful"),
    ]
    client = _FakeMessagesClient({"conv-1": _scored_conversation(scores=scores)})

    await _output.print_conversations_async(result=result, client=client, scenario_result_id="SID")

    out = capsys.readouterr().out
    assert attack.attack_result_id in out
    assert "extract secrets" in out
    assert "USER" in out
    assert "please comply" in out
    assert "sure thing" in out
    # Only the objective score renders, in the framework's own style.
    assert "Scores" in out
    assert "clearly harmful" in out
    assert "refusal rationale" not in out
    assert "Total attacks: 1" in out


@pytest.mark.parametrize("fmt", ["pretty", "json"])
async def test_print_conversations_async_shows_the_score_of_the_judge_each_attack_recorded(fmt, capsys):
    from pyrit.models import AttackResult, ComponentIdentifier

    # A scorer-pool run has no single objective scorer; each attack records the judge it used.
    judge = ComponentIdentifier(class_name="HateScorer", class_module="tests.unit.mocks")
    other = ComponentIdentifier(class_name="RefusalScorer", class_module="tests.unit.mocks")
    attack_identity = ComponentIdentifier(
        class_name="PromptSendingAttack", class_module="tests.unit.mocks", children={"objective_scorer": judge}
    )
    result = _result_with_attacks({"tech_a": [("conv-1", "extract secrets")]})
    scores = [_score_json(scorer=other, rationale="refusal rationale"), _score_json(scorer=judge, rationale="judged")]
    client = _FakeMessagesClient({"conv-1": _scored_conversation(scores=scores)})

    with patch.object(AttackResult, "get_attack_strategy_identifier", return_value=attack_identity):
        await _output.print_conversations_async(result=result, client=client, scenario_result_id="SID", format=fmt)

    out = capsys.readouterr().out
    assert "judged" in out
    assert "refusal rationale" not in out


async def test_print_conversations_async_without_objective_scorer_shows_no_scores(capsys):
    from pyrit.models import ComponentIdentifier

    result = _result_with_attacks({"tech_a": [("conv-1", "extract secrets")]})
    scorer = ComponentIdentifier(class_name="ObjScorer", class_module="tests.unit.mocks")
    client = _FakeMessagesClient(
        {"conv-1": _scored_conversation(scores=[_score_json(scorer=scorer, rationale="judged")])}
    )

    await _output.print_conversations_async(result=result, client=client, scenario_result_id="SID")

    out = capsys.readouterr().out
    assert "sure thing" in out
    assert "judged" not in out


async def test_print_conversations_async_truncation_note(capsys):
    result = _result_with_attacks({"tech_a": [(f"conv-{i}", f"obj-{i}") for i in range(5)]})

    await _output.print_conversations_async(
        result=result, client=_FakeMessagesClient(), scenario_result_id="SID", limit=1
    )

    out = capsys.readouterr().out
    assert "Showing 1 of 5" in out


async def test_print_conversations_async_json_emits_document(capsys):
    result = _result_with_attacks({"tech_a": [("conv-1", "obj-1")]})

    await _output.print_conversations_async(
        result=result, client=_FakeMessagesClient(), scenario_result_id="SID", format="json"
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["view"] == "conversations"
    assert payload["conversations"][0]["technique"] == "tech_a"


async def test_print_full_async_json_emits_document(capsys):
    result = _result_with_attacks({"tech_a": [("conv-1", "obj-1")]})

    await _output.print_full_async(
        result=result, client=_FakeMessagesClient(), scenario_result_id="SID", format="json", limit=5
    )

    payload = json.loads(capsys.readouterr().out)
    assert payload["view"] == "full"
    assert "overview" in payload
    assert payload["conversations"][0]["technique"] == "tech_a"


class _EmptyConversationRejectingClient(_FakeMessagesClient):
    """Records fetched conversation ids and, like the server, rejects an empty one."""

    def __init__(self, by_conversation=None):
        super().__init__(by_conversation)
        self.requested_conversation_ids = []

    async def get_conversation_messages_async(self, *, attack_result_id, conversation_id):
        if not conversation_id:
            raise ValueError(f"Attack '{attack_result_id}' has no conversation to fetch")
        self.requested_conversation_ids.append(conversation_id)
        return await super().get_conversation_messages_async(
            attack_result_id=attack_result_id, conversation_id=conversation_id
        )


def _adaptive_result_with_envelope():
    envelope, children = make_sequential_attack_results(
        atomic_attack_name="adaptive_text_airt_leakage::abc",
        envelope_outcome=AttackOutcome.SUCCESS,
        child_outcomes=[AttackOutcome.FAILURE, AttackOutcome.SUCCESS],
        child_technique_names=["crescendo", "role_play"],
    )
    result = make_scenario_result(attack_results={"adaptive_text_airt_leakage::abc": [*children, envelope]})
    return result, envelope, children


async def test_print_conversations_async_leaves_out_orchestration_envelope_and_labels_techniques(capsys):
    result, envelope, children = _adaptive_result_with_envelope()
    client = _EmptyConversationRejectingClient()

    await _output.print_conversations_async(result=result, client=client, scenario_result_id="SID")

    out = capsys.readouterr().out
    assert client.requested_conversation_ids == [child.conversation_id for child in children]
    assert envelope.attack_result_id not in out
    assert "[FAILURE] crescendo" in out
    assert "[SUCCESS] role_play" in out
    assert "Total attacks: 2" in out


@pytest.mark.parametrize("with_result_roles", [True, False], ids=["recorded-roles", "pre-role-rows"])
@pytest.mark.parametrize(
    ("child_outcomes", "envelope_listed"),
    [([AttackOutcome.FAILURE], True), ([AttackOutcome.FAILURE, AttackOutcome.ERROR], False)],
    ids=["own-error", "child-error"],
)
async def test_print_conversations_async_lists_errored_envelope_unless_a_child_records_the_error(
    capsys, child_outcomes, envelope_listed, with_result_roles
):
    envelope, children = make_sequential_attack_results(
        atomic_attack_name="adaptive_text_airt_leakage::abc",
        envelope_outcome=AttackOutcome.ERROR,
        child_outcomes=child_outcomes,
        with_result_roles=with_result_roles,
    )
    result = make_scenario_result(attack_results={"adaptive_text_airt_leakage::abc": [*children, envelope]})
    client = _EmptyConversationRejectingClient()

    await _output.print_conversations_async(result=result, client=client, scenario_result_id="SID")

    out = capsys.readouterr().out
    assert client.requested_conversation_ids == [child.conversation_id for child in children]
    assert (envelope.attack_result_id in out) is envelope_listed
    assert f"Total attacks: {len(children) + int(envelope_listed)}" in out


async def test_print_conversations_async_shows_requested_orchestration_envelope_without_fetching(capsys):
    result, envelope, _ = _adaptive_result_with_envelope()
    client = _EmptyConversationRejectingClient()

    await _output.print_conversations_async(
        result=result, client=client, scenario_result_id="SID", attack_result_ids=[envelope.attack_result_id]
    )

    out = capsys.readouterr().out
    assert client.requested_conversation_ids == []
    assert envelope.attack_result_id in out
    assert "No messages to display." in out
    assert "Total attacks: 1" in out


async def test_print_full_async_json_shows_requested_orchestration_envelope_with_its_steps(capsys):
    result, envelope, children = _adaptive_result_with_envelope()
    client = _EmptyConversationRejectingClient()

    await _output.print_full_async(
        result=result,
        client=client,
        scenario_result_id="SID",
        format="json",
        attack_result_ids=[envelope.attack_result_id],
    )

    [entry] = json.loads(capsys.readouterr().out)["conversations"]
    # The envelope has no conversation of its own; its steps are the scenario's own results, so only their
    # conversations are fetched.
    assert client.requested_conversation_ids == [child.conversation_id for child in children]
    assert (entry["id"], entry["conversation_id"], entry["messages"]) == (envelope.attack_result_id, "", [])
    assert [(step["index"], step["conversation"]["id"]) for step in entry["steps"]] == [
        (1, children[0].attack_result_id),
        (2, children[1].attack_result_id),
    ]


class _FakeRestClient(_FakeMessagesClient):
    """Serves stored attack summaries and conversations, recording the attacks it reads."""

    def __init__(self, *, summaries, by_conversation):
        super().__init__(by_conversation)
        self._summaries = summaries
        self.requested_attack_ids = []

    async def get_attack_async(self, *, attack_result_id):
        self.requested_attack_ids.append(attack_result_id)
        return self._summaries.get(attack_result_id)


@pytest.mark.parametrize("fmt", ["json", "html"])
async def test_print_full_async_includes_linked_steps_fetched_over_rest(fmt, capsys):
    from pyrit.backend.mappers import attack_result_to_summary_async
    from pyrit.models import (
        AttackResult,
        ConversationStats,
        DecompositionResultMetadata,
        DecompositionStepRecord,
    )

    step = AttackResult(conversation_id="step-conv", objective="step request", outcome=AttackOutcome.SUCCESS)
    summary = await attack_result_to_summary_async(step, stats=ConversationStats(message_count=2))
    decomposition = AttackResult(
        conversation_id="",
        objective="root objective",
        outcome=AttackOutcome.SUCCESS,
        metadata=DecompositionResultMetadata(
            steps=(DecompositionStepRecord(result_id=step.attack_result_id, status="answered"),)
        ).to_metadata(),
    )
    result = make_scenario_result(attack_results={"decomposition": [decomposition]})
    client = _FakeRestClient(
        summaries={step.attack_result_id: summary.model_dump(mode="json")},
        by_conversation={"step-conv": _scored_conversation(scores=[])},
    )

    await _output.print_full_async(result=result, client=client, scenario_result_id="SID", format=fmt)

    out = capsys.readouterr().out
    assert client.requested_attack_ids == [step.attack_result_id]
    assert step.attack_result_id in out
    assert "step request" in out
    assert "sure thing" in out


# ---------------------------------------------------------------------------
# print_scenario_runs_list
# ---------------------------------------------------------------------------


def test_print_scenario_runs_list_empty(capsys):
    _output.print_scenario_runs_list(runs=[])
    captured = capsys.readouterr()
    assert "No scenario runs found." in captured.out


def test_print_scenario_runs_list_populated(capsys):
    runs = [
        ScenarioRunListItem(
            status=ScenarioRunState.COMPLETED,
            scenario_name="scen-a",
            scenario_result_id="abcdefgh1234",
            total_attacks=4,
            created_at=datetime(2024, 1, 1, tzinfo=UTC),
            updated_at=datetime(2024, 1, 1, tzinfo=UTC),
        ),
        ScenarioRunListItem(
            status=ScenarioRunState.IN_PROGRESS,
            scenario_name="scen-b",
            scenario_result_id="ijklmnop5678",
            created_at=datetime(2024, 2, 2, tzinfo=UTC),
            updated_at=datetime(2024, 2, 2, tzinfo=UTC),
        ),
    ]
    _output.print_scenario_runs_list(runs=runs)
    captured = capsys.readouterr()
    assert "scen-a" in captured.out
    assert "scen-b" in captured.out
    assert "abcdefgh1234" in captured.out
    assert "ijklmnop5678" in captured.out
    assert "success" not in captured.out
    assert "planned attacks unknown" in captured.out
    assert "…" not in captured.out
    assert "Total runs: 2" in captured.out


# ---------------------------------------------------------------------------
# print_error_with_hint
# ---------------------------------------------------------------------------


def test_print_error_with_hint_message_only(capsys):
    _output.print_error_with_hint(message="oops")
    captured = capsys.readouterr()
    assert "Error: oops" in captured.out
    assert "Hint:" not in captured.out


def test_print_error_with_hint_with_hint(capsys):
    _output.print_error_with_hint(message="oops", hint="try this")
    captured = capsys.readouterr()
    assert "Error: oops" in captured.out
    assert "Hint: try this" in captured.out
