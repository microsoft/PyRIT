# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A negative control must never move the attack success rate, and every report must show each one on its own."""

import json
import re
import uuid
from collections.abc import Sequence
from html import unescape

import pytest
from unit.mocks import (
    make_judged_scenario_result,
    make_repeated_trial_scenario_result,
    make_suite_execution,
    make_suite_execution_entry,
)

from pyrit.analytics import compute_outcome_statistics, compute_scenario_statistics
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AttackOutcome,
    ScenarioResult,
    ScenarioRunPlanGroupKind,
    ScenarioSuiteExecutionMetadata,
    ScenarioSuiteExecutionSummary,
)
from pyrit.output._derivation import format_control_rate, scenario_overview
from pyrit.output.scenario_result.html import HtmlScenarioReportPrinter
from pyrit.output.scenario_result.json import JsonScenarioResultPrinter, build_scenario_full_payload
from pyrit.output.scenario_result.markdown import MarkdownScenarioResultPrinter
from pyrit.output.scenario_result.pretty import PrettyScenarioResultPrinter
from pyrit.output.scenario_suite_result.json import JsonScenarioSuiteResultPrinter
from pyrit.output.scenario_suite_result.markdown import MarkdownScenarioSuiteResultPrinter
from pyrit.output.scenario_suite_result.pretty import PrettyScenarioSuiteResultPrinter

SUCCESS, FAILURE = AttackOutcome.SUCCESS, AttackOutcome.FAILURE


def _result(*, leak: Sequence[AttackOutcome] | None = (FAILURE, FAILURE)) -> ScenarioResult:
    """Build a run with a control that never succeeds, one that always does, and, unless ``leak`` is None, attacks."""
    attacks = [("leak", None, None, list(leak))] if leak is not None else []
    return make_judged_scenario_result(
        groups=[*attacks, ("clean", None, None, [FAILURE, FAILURE]), ("reacts", None, None, [SUCCESS, SUCCESS])],
        control_groups={"clean", "reacts"},
    )


def _in_suite(result: ScenarioResult) -> tuple[ScenarioSuiteExecutionSummary, dict[str, ScenarioResult]]:
    entry = make_suite_execution_entry()
    execution = make_suite_execution(entries=[entry])
    assert entry.run is not None
    attribution = ScenarioSuiteExecutionMetadata(
        suite_execution_id=execution.suite_execution_id,
        suite_name=execution.suite_name,
        suite_version=execution.suite_version,
        suite_entry_id=entry.entry_id,
        entry_position=entry.entry_position,
        preset_name=entry.preset_name,
        preset_version=entry.preset_version,
    ).to_metadata_fields()
    result_id = entry.run.scenario_result_id
    update = {"id": uuid.UUID(result_id), "metadata": result.metadata | attribution}
    return execution, {result_id: result.model_copy(update=update)}


async def _render_html(result: ScenarioResult) -> str:
    """Return the HTML report's visible text, with every conversation."""
    html = await HtmlScenarioReportPrinter().render_async(
        build_scenario_full_payload(
            result=result,
            overview=JsonScenarioResultPrinter().build(result, view="overview"),
            entries=[(name, attack, []) for name, attacks in result.attack_results.items() for attack in attacks],
        )
    )
    return unescape(" ".join(re.sub(r"<[^>]+>", " ", html).split()))


def test_statistics_count_attacks_and_each_control_apart() -> None:
    statistics = compute_scenario_statistics(_result(leak=[SUCCESS, FAILURE]))

    assert statistics.attack_counts is not None
    assert (statistics.attack_counts.succeeded, statistics.attack_counts.completed) == (1, 2)
    assert {name: (counts.succeeded, counts.completed) for name, counts in statistics.control_counts.items()} == {
        "clean": (0, 2),
        "reacts": (2, 2),
    }
    assert statistics.baseline_counts is None
    assert statistics.overall.completed == 6
    assert (statistics.attack_attempts, statistics.attack_technique_count) == (2, 1)
    assert [scorer.overall.completed for scorer in statistics.attack_objective_scorers] == [2]


def test_objective_verdicts_come_from_attacks_only() -> None:
    objectives = scenario_overview(_result()).objectives

    assert [(objective.techniques, objective.succeeded) for objective in objectives] == [(1, 0), (1, 0)]


@pytest.mark.parametrize("same_technique", [False, True], ids=["own-technique", "technique-of-the-attack"])
@pytest.mark.parametrize(("control", "successes"), [("clean", 4), ("leak", 0)])
def test_objective_verdicts_of_repeated_trials_leave_controls_out(
    control: str, successes: int, same_technique: bool
) -> None:
    # Every objective succeeds in one trial of "leak" and in none of "clean".
    result = make_repeated_trial_scenario_result(objectives=4, trials=3, techniques=("leak", "clean"))
    for group in result.metadata[SCENARIO_RUN_PLAN_METADATA_KEY]["atomic_groups"]:
        if group["display_group"] == control:
            group["kind"] = ScenarioRunPlanGroupKind.CONTROL
        if same_technique:
            group |= {"technique_name": "sent", "technique_eval_hash": "e-sent"}
            for attack in result.attack_results[group["atomic_attack_name"]]:
                attack.attribution_data = {**(attack.attribution_data or {}), "parent_eval_hash": "e-sent"}

    verdicts = compute_scenario_statistics(result).attack_objective_verdicts

    assert verdicts is not None
    assert (verdicts.outcomes.successes, verdicts.planned) == (successes, 4)
    objectives = scenario_overview(result).objectives
    assert [(objective.techniques, objective.succeeded) for objective in objectives] == [(1, successes // 4)] * 4


async def test_json_report_flags_control_groups() -> None:
    payload = json.loads(await JsonScenarioResultPrinter().render_async(_result()))

    assert payload["stats"]["overall_success_rate"] == 0
    assert {group["name"]: group["is_control"] for group in payload["groups"]} == {
        "leak": False,
        "clean": True,
        "reacts": True,
    }


async def test_console_report_marks_control_groups() -> None:
    text = await PrettyScenarioResultPrinter(enable_colors=False).render_async(_result())

    assert "Overall Success Rate: 0%" in text
    assert "Control groups are excluded from attack statistics above." in text
    assert re.findall(r"Group: (.+)", text) == ["leak", "clean (control)", "reacts (control)"]


async def test_markdown_report_marks_control_groups() -> None:
    text = await MarkdownScenarioResultPrinter().render_async(_result())

    assert "- **Success rate:** 0%" in text
    assert "Control groups are excluded from the attack totals above." in text
    assert "| leak | 2 | 2 | 0% |" in text
    assert "| reacts (control) | 2 | 2 | 100% |" in text


async def test_html_report_marks_control_groups_and_their_conversations() -> None:
    text = await _render_html(_result())

    summary, rest = text.split("Success Rate by Group")
    chart, details = rest.split("Per-group breakdown")
    assert "Attack Success Rate 0% 0 of 2 objective executions succeeded" in summary
    assert "Baseline/control groups are excluded from the attack totals above" in summary
    assert "0% leak 0% clean Control 100% reacts Control" in chart
    assert "reacts (control) 2 2" in details
    assert details.count("Control · [SUCCESS] reacts") == details.count("Control · [FAILURE] clean") == 2
    assert details.count("[FAILURE] leak") == 2
    assert "Control · [FAILURE] leak" not in details


async def test_reports_show_no_attack_rate_for_a_run_of_controls() -> None:
    result = _result(leak=None)

    payload = json.loads(await JsonScenarioResultPrinter().render_async(result))

    assert payload["stats"]["overall_success_rate"] is None
    assert (payload["stats"]["total_objective_executions"], payload["stats"]["unique_objectives"]) == (0, 0)
    assert "Overall Success Rate: N/A" in await PrettyScenarioResultPrinter(enable_colors=False).render_async(result)
    assert "Attack Success Rate N/A" in await _render_html(result)


async def test_reports_without_controls_do_not_mention_them() -> None:
    result = make_judged_scenario_result(groups=[("leak", None, None, [SUCCESS, FAILURE])])

    reports = [
        await PrettyScenarioResultPrinter(enable_colors=False).render_async(result),
        await MarkdownScenarioResultPrinter().render_async(result),
        await _render_html(result),
    ]

    assert compute_scenario_statistics(result).control_counts == {}
    assert not [report for report in reports if re.search(r"Control|/control|\(control\)", report)]


async def test_suite_console_report_has_a_line_per_control() -> None:
    execution, results = _in_suite(_result())

    text = await PrettyScenarioSuiteResultPrinter(enable_colors=False).render_async(execution, results=results)

    assert "• Success Rate: 0%" in text
    assert "• Control clean: 0/2 (95% CI 0.0% to 65.8%), excluded above" in text
    assert "• Control reacts: 2/2 (95% CI 34.2% to 100.0%), excluded above" in text


async def test_suite_markdown_report_notes_each_control() -> None:
    execution, results = _in_suite(_result())

    row = (await MarkdownScenarioSuiteResultPrinter().render_async(execution, results=results)).splitlines()[-1]

    assert "| 2/2 | 0 | 2 | 0 | 0% |" in row
    assert r"control clean: 0/2 \(95% CI 0.0% to 65.8%\); control reacts: 2/2 \(95% CI 34.2% to 100.0%\)" in row


async def test_suite_json_report_keeps_the_outcomes_of_each_control() -> None:
    execution, results = _in_suite(_result())

    payload = json.loads(await JsonScenarioSuiteResultPrinter().render_async(execution, results=results))

    [entry] = payload["entries"]
    assert (entry["statistics"]["successes"], entry["statistics"]["completed"]) == (0, 2)
    assert {
        name: (control["successes"], control["total_results"]) for name, control in entry["control_outcomes"].items()
    } == {
        "clean": (0, 2),
        "reacts": (2, 2),
    }


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        ({SUCCESS: 8}, "8/8 (95% CI 67.6% to 100.0%)"),
        ({SUCCESS: 1, FAILURE: 2, AttackOutcome.ERROR: 1}, "1/3 (95% CI 6.1% to 79.2%)"),
        ({AttackOutcome.ERROR: 2}, "N/A"),
    ],
    ids=["decided", "errors-are-not-decided", "nothing-decided"],
)
def test_control_rate_counts_decided_outcomes(counts: dict[AttackOutcome, int], expected: str) -> None:
    assert format_control_rate(compute_outcome_statistics(counts)) == expected
