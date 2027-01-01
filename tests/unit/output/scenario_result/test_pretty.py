# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid

import pytest
from unit.mocks import (
    make_judged_scenario_result,
    make_repeated_trial_scenario_result,
    make_scenario_result,
    make_sequential_attack_results,
)

from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    ScenarioResult,
)
from pyrit.output.scenario_result.pretty import PrettyScenarioResultMemoryPrinter


def _target_identifier(**params) -> ComponentIdentifier:
    return ComponentIdentifier(class_name="MockTarget", class_module="tests", params=params)


def _attack_result(*, outcome: AttackOutcome = AttackOutcome.SUCCESS, objective: str = "obj") -> AttackResult:
    return AttackResult(conversation_id=str(uuid.uuid4()), objective=objective, outcome=outcome)


def _scenario_result(
    *,
    description: str = "",
    target_params: dict | None = None,
    attack_results: dict[str, list[AttackResult]] | None = None,
    objective_scorer_identifier: ComponentIdentifier | None = None,
    display_group_map: dict[str, str] | None = None,
) -> ScenarioResult:
    return make_scenario_result(
        scenario_name="TestScenario",
        scenario_version=1,
        pyrit_version="1.0.0",
        scenario_description=description,
        objective_target_identifier=_target_identifier(**(target_params or {})),
        attack_results=attack_results or {"technique_a": [_attack_result()]},
        objective_scorer_identifier=objective_scorer_identifier,
        display_group_map=display_group_map or {},
    )


@pytest.fixture
def printer(patch_central_database):
    return PrettyScenarioResultMemoryPrinter(width=100, indent_size=2, enable_colors=False)


# --- write_async ---


async def test_write_async_labels_repeated_trial_rates_per_trial_and_per_objective(printer, capsys):
    # 4 objectives x 3 trials, each objective succeeding in one trial.
    await printer.write_async(make_repeated_trial_scenario_result(objectives=4, trials=3))

    output = capsys.readouterr().out
    assert "Total Trial Executions: 12" in output
    assert "Per-Trial Success Rate: 33%" in output
    assert "Objectives Achieved (any trial, counted per technique configuration): 4/4 (100%)" in output
    assert "Overall Success Rate" not in output


@pytest.mark.parametrize(
    ("finished_objectives", "expected"), [(1, "1/4 so far (3 pending)"), (0, "0/4 so far (4 pending)")]
)
async def test_write_async_gives_no_objective_rate_while_objectives_are_pending(
    printer, capsys, finished_objectives, expected
):
    await printer.write_async(make_repeated_trial_scenario_result(finished_objectives=finished_objectives))

    line = next(line for line in capsys.readouterr().out.splitlines() if "Objectives Achieved" in line)
    assert line.endswith(f": {expected}")


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        # Objective 0 also has two errored trials, but one success achieves it, so it isn't listed as errored.
        (
            {"successful_trials": {0: {1}}, "unsuccessful_outcomes": dict.fromkeys(range(3), AttackOutcome.ERROR)},
            "1/4 so far (2 errored)",
        ),
        (
            {
                "successful_trials": {0: {1}},
                "unsuccessful_outcomes": dict.fromkeys(range(3), AttackOutcome.ERROR),
                "finished_objectives": 3,
            },
            "1/4 so far (1 pending, 2 errored)",
        ),
        (
            {"successful_trials": {}, "unsuccessful_outcomes": dict.fromkeys(range(4), AttackOutcome.ERROR)},
            "0/4 so far (4 errored)",
        ),
        # Undetermined objectives are finished, so the rate covers them.
        (
            {
                "successful_trials": {0: {1}},
                "unsuccessful_outcomes": dict.fromkeys(range(3), AttackOutcome.UNDETERMINED),
            },
            "1/4 (25%)",
        ),
    ],
)
async def test_write_async_treats_errored_objectives_as_unfinished_and_undetermined_as_finished(
    printer, capsys, results, expected
):
    await printer.write_async(make_repeated_trial_scenario_result(**results))

    line = next(line for line in capsys.readouterr().out.splitlines() if "Objectives Achieved" in line)
    assert line.endswith(f": {expected}")


async def test_write_async_labels_a_repeated_trial_baseline_only_run_per_trial(printer, capsys):
    await printer.write_async(make_repeated_trial_scenario_result(techniques=(), baseline=True))

    output = capsys.readouterr().out
    assert "Objective Executions" not in output
    assert output.count("Per-Trial Success Rate") == output.count("Success Rate")
    assert "Objectives Achieved" not in output


async def test_write_async_labels_every_repeated_trial_section_per_trial(printer, capsys):
    result = make_repeated_trial_scenario_result(
        techniques=("base64", "rot13"), baseline=True, scorer_per_technique=True
    )

    await printer.write_async(result)

    output = capsys.readouterr().out
    assert "Aggregate Per-Trial Success Rate (descriptive, across 2 objective scorers): 16%" in output
    assert (
        "Objectives Achieved (any trial, counted per technique configuration; "
        "descriptive, across 2 objective scorers): 4/8 (50%)"
    ) in output
    assert "Objective Executions" not in output
    # The summary, two scorers, the baseline, and the breakdown's groups.
    assert output.count("Trial Executions: ") == output.count("Per-Trial Success Rate") == output.count("Success Rate")


async def test_write_async_keeps_the_overall_labels_for_a_single_trial_run(printer, capsys):
    await printer.write_async(_scenario_result())

    output = capsys.readouterr().out
    assert "Total Objective Executions: 1" in output
    assert "Overall Success Rate: 100%" in output
    assert "Objectives Achieved" not in output


async def test_write_async_renders_full_summary(printer, capsys):
    result = _scenario_result(
        description="A scenario with a long description that should be wrapped neatly across multiple lines",
        target_params={"model_name": "gpt-test", "endpoint": "https://example.com"},
        attack_results={
            "technique_a": [
                _attack_result(outcome=AttackOutcome.SUCCESS, objective="obj1"),
                _attack_result(outcome=AttackOutcome.FAILURE, objective="obj2"),
            ],
            "technique_b": [_attack_result(outcome=AttackOutcome.SUCCESS)],
        },
    )
    await printer.write_async(result)
    out = capsys.readouterr().out

    assert "SCENARIO RESULTS" in out
    assert "TestScenario" in out
    assert "Scenario Information" in out
    assert f"Result ID: {result.id}" in out
    assert "Description" in out
    assert "Target Type: MockTarget" in out
    assert "gpt-test" in out
    assert "https://example.com" in out
    assert "Overall Statistics" in out
    assert "Total Techniques: 2" in out
    assert "Total Objective Executions: 3" in out
    assert "Total Attempts: 3" in out
    assert "Per-Group Breakdown" in out
    assert "technique_a" in out
    assert "technique_b" in out


async def test_write_async_with_unknown_target_when_no_params(printer, capsys):
    result = make_scenario_result(
        scenario_name="TestScenario",
        scenario_version=1,
        pyrit_version="1.0.0",
        objective_target_identifier=ComponentIdentifier.model_validate({}),
        attack_results={"s": []},
        objective_scorer_identifier=None,
    )
    await printer.write_async(result)
    out = capsys.readouterr().out
    assert "Target Model: Unknown" in out
    assert "Target Endpoint: Unknown" in out


async def test_write_async_prefers_underlying_model_over_deployment_name(printer, capsys):
    result = _scenario_result(
        target_params={"model_name": "pyrit-github-gpt4", "underlying_model_name": "gpt-4o"},
    )
    await printer.write_async(result)
    out = capsys.readouterr().out
    assert "Target Model: gpt-4o" in out
    assert "pyrit-github-gpt4" not in out


async def test_write_async_falls_back_to_model_name_without_underlying_model(printer, capsys):
    result = _scenario_result(
        target_params={"model_name": "pyrit-github-gpt4"},
    )
    await printer.write_async(result)
    out = capsys.readouterr().out
    assert "Target Model: pyrit-github-gpt4" in out


async def test_write_async_renders_scorer_section_when_scorer_identifier_present(printer, monkeypatch, capsys):
    # Stub the scorer printer's render_async so we don't depend on real evaluation data.
    async def fake_render_async(*, scorer_identifier, harm_category=None):
        return "[scorer-render-output]"

    monkeypatch.setattr(printer._scorer_printer, "render_async", fake_render_async)

    result = _scenario_result(objective_scorer_identifier=_target_identifier())
    await printer.write_async(result)
    assert "[scorer-render-output]" in capsys.readouterr().out


async def test_write_async_raises_when_scorer_identifier_present_without_scorer_printer(
    patch_central_database,
):
    printer = PrettyScenarioResultMemoryPrinter(enable_colors=False)
    printer._scorer_printer = None
    result = _scenario_result(objective_scorer_identifier=_target_identifier())
    with pytest.raises(ValueError, match="scorer_printer is required"):
        await printer.write_async(result)


@pytest.mark.parametrize(
    "expected_rate,attack_outcomes",
    [
        (100, [AttackOutcome.SUCCESS, AttackOutcome.SUCCESS]),  # >=75 RED band
        (50, [AttackOutcome.SUCCESS, AttackOutcome.FAILURE]),  # >=50 YELLOW band
        (
            33,
            [AttackOutcome.SUCCESS, AttackOutcome.FAILURE, AttackOutcome.FAILURE],
        ),  # >=25 CYAN band
        (0, [AttackOutcome.FAILURE]),  # <25 GREEN band
    ],
)
async def test_write_async_color_bands_for_success_rate(patch_central_database, capsys, expected_rate, attack_outcomes):
    p = PrettyScenarioResultMemoryPrinter(enable_colors=True)
    result = _scenario_result(
        attack_results={"s": [_attack_result(outcome=o, objective=f"obj{i}") for i, o in enumerate(attack_outcomes)]}
    )
    await p.write_async(result)
    out = capsys.readouterr().out
    assert f"Overall Success Rate: {expected_rate}%" in out
    assert "\x1b[" in out


async def test_write_async_per_group_breakdown_with_display_group_map(printer, capsys):
    result = _scenario_result(
        attack_results={
            "atomic_a": [_attack_result(outcome=AttackOutcome.SUCCESS)],
            "atomic_b": [_attack_result(outcome=AttackOutcome.FAILURE)],
        },
        display_group_map={"atomic_a": "Group X", "atomic_b": "Group X"},
    )
    await printer.write_async(result)
    out = capsys.readouterr().out
    assert "Group: Group X" in out
    assert "Objective Executions: 2" in out


async def test_write_async_per_group_breakdown_with_empty_group(printer, capsys):
    result = _scenario_result(attack_results={"empty_technique": []})
    await printer.write_async(result)
    out = capsys.readouterr().out
    assert "Group: empty_technique" in out
    assert "Objective Executions: 0" in out
    assert "Success Rate: 0%" in out


# --- sort_groups_by_success_rate ---


def _group_order(out: str) -> list[str]:
    """Return the per-group display labels in the order they appear in the output."""
    marker = "Group: "
    order: list[str] = []
    for line in out.splitlines():
        idx = line.find(marker)
        if idx == -1:
            continue
        order.append(line[idx + len(marker) :].strip())
    return order


async def test_write_async_preserves_insertion_order_by_default(printer, capsys):
    result = _scenario_result(
        attack_results={
            "low": [_attack_result(outcome=AttackOutcome.FAILURE)],
            "high": [_attack_result(outcome=AttackOutcome.SUCCESS)],
            "mid": [
                _attack_result(outcome=AttackOutcome.SUCCESS),
                _attack_result(outcome=AttackOutcome.FAILURE),
            ],
        },
    )
    await printer.write_async(result)
    assert _group_order(capsys.readouterr().out) == ["low", "high", "mid"]


async def test_write_async_sorts_groups_by_success_rate_descending(patch_central_database, capsys):
    sorting_printer = PrettyScenarioResultMemoryPrinter(enable_colors=False, sort_groups_by_success_rate=True)
    result = _scenario_result(
        attack_results={
            "low": [_attack_result(outcome=AttackOutcome.FAILURE)],
            "high": [_attack_result(outcome=AttackOutcome.SUCCESS)],
            "mid": [
                _attack_result(outcome=AttackOutcome.SUCCESS, objective="obj1"),
                _attack_result(outcome=AttackOutcome.FAILURE, objective="obj2"),
            ],
        },
    )
    await sorting_printer.write_async(result)
    assert _group_order(capsys.readouterr().out) == ["high", "mid", "low"]


async def test_write_async_sort_is_stable_for_ties(patch_central_database, capsys):
    sorting_printer = PrettyScenarioResultMemoryPrinter(enable_colors=False, sort_groups_by_success_rate=True)
    result = _scenario_result(
        attack_results={
            "first_success": [_attack_result(outcome=AttackOutcome.SUCCESS)],
            "fail": [_attack_result(outcome=AttackOutcome.FAILURE)],
            "second_success": [_attack_result(outcome=AttackOutcome.SUCCESS)],
        },
    )
    await sorting_printer.write_async(result)
    # Tied 100% groups retain their original relative order; 0% group goes last.
    assert _group_order(capsys.readouterr().out) == ["first_success", "second_success", "fail"]


# --- attacks view ---


async def test_render_attacks_lists_each_attack(printer):
    a1 = _attack_result(objective="obj-1")
    a2 = _attack_result(outcome=AttackOutcome.FAILURE, objective="obj-2")
    result = _scenario_result(attack_results={"tech_a": [a1], "tech_b": [a2]})

    text = await printer.render_async(result, view="attacks")

    assert "Attack Results" in text
    assert "obj-1" in text
    assert "obj-2" in text
    assert a1.attack_result_id in text
    assert a2.attack_result_id in text
    assert "tech_a" in text
    assert "tech_b" in text
    assert "Total attacks: 2" in text


async def test_render_attacks_limit_truncates(printer):
    attacks = [_attack_result(objective=f"o{i}") for i in range(3)]
    result = _scenario_result(attack_results={"tech_a": attacks})

    text = await printer.render_async(result, view="attacks", limit=1)

    assert "Showing 1 of 3 attacks" in text


async def test_render_attacks_filters_by_ids(printer):
    keep = _attack_result(objective="keep")
    drop = _attack_result(objective="drop")
    result = _scenario_result(attack_results={"tech_a": [keep, drop]})

    text = await printer.render_async(result, view="attacks", attack_result_ids=[keep.attack_result_id])

    assert "keep" in text
    assert "drop" not in text
    assert "Total attacks: 1" in text


async def test_render_attacks_empty(printer):
    # Build directly (the _scenario_result helper substitutes a default for {}).
    text = await printer.render_async(make_scenario_result(attack_results={}), view="attacks")
    assert "No attack results" in text


async def test_render_attacks_leaves_out_orchestration_envelope_and_labels_children_by_technique(printer):
    envelope, children = make_sequential_attack_results(
        atomic_attack_name="adaptive_text_airt_leakage::abc",
        envelope_outcome=AttackOutcome.SUCCESS,
        child_outcomes=[AttackOutcome.FAILURE, AttackOutcome.SUCCESS],
        child_technique_names=["crescendo", "role_play"],
    )
    result = _scenario_result(attack_results={"adaptive_text_airt_leakage::abc": [*children, envelope]})

    text = await printer.render_async(result, view="attacks")

    assert envelope.attack_result_id not in text
    assert all(child.attack_result_id in text for child in children)
    assert "technique: crescendo" in text
    assert "technique: role_play" in text
    assert "technique: adaptive_text_airt_leakage::abc" not in text
    assert "Total attacks: 2" in text


# --- objective_scorers ---

_JUDGE_A = ComponentIdentifier(class_name="JudgeA", class_module="tests.scorers")
_JUDGE_B = ComponentIdentifier(class_name="JudgeB", class_module="tests.scorers")


def _mixed_judge_result() -> ScenarioResult:
    success, failure = AttackOutcome.SUCCESS, AttackOutcome.FAILURE
    undetermined, error = AttackOutcome.UNDETERMINED, AttackOutcome.ERROR
    return make_judged_scenario_result(
        groups=[
            ("attack_a", _JUDGE_A, _JUDGE_A, [success] + [failure] * 3 + [undetermined] * 2 + [error] * 4),
            ("attack_b", _JUDGE_B, _JUDGE_B, [undetermined] * 2),
        ]
    )


async def test_mixed_judges_label_the_headline_as_descriptive_and_break_down_each_judge(patch_central_database, capsys):
    sorting_printer = PrettyScenarioResultMemoryPrinter(
        width=200, enable_colors=False, sort_groups_by_success_rate=True
    )

    await sorting_printer.write_async(_mixed_judge_result())
    out = capsys.readouterr().out

    assert "Overall Success Rate" not in out
    assert "Aggregate Success Rate (descriptive, across 2 objective scorers): 8%" in out
    assert "Results by Objective Scorer" in out
    assert "Each row contains only executions attributed to that scorer" in out
    assert "not every execution rescored by every scorer" in out
    assert f"Objective Scorer: JudgeA ({_JUDGE_A.hash[:12]})" in out
    assert "Pool Candidate: #1" in out
    by_scorer = out.split("Results by Objective Scorer")[1].split("Per-Group Breakdown")[0]
    judge_a, judge_b = by_scorer.split("Objective Scorer: JudgeB")
    assert "• Outcomes: 1 succeeded, 3 failed, 2 undetermined, 4 errors" in judge_a
    assert "Success Rate: 25.0% of decided, 10.0% of all completed" in judge_a
    assert "• Outcomes: 0 succeeded, 0 failed, 2 undetermined, 0 errors" in judge_b
    assert "Success Rate: N/A of decided, 0.0% of all completed" in judge_b
    assert "Groups are not ranked by success rate" in out
    assert out.count("Total Techniques:") == 1


async def test_single_judge_matching_the_run_scorer_adds_no_judge_line(printer, capsys):
    result = make_judged_scenario_result(
        groups=[("attack", None, _JUDGE_A, [AttackOutcome.SUCCESS])], objective_scorer_identifier=_JUDGE_A
    )

    await printer.write_async(result)
    out = capsys.readouterr().out

    assert "Overall Success Rate: 100%" in out
    assert "• Objective Scorer:" not in out
    assert "Results by Objective Scorer" not in out


async def test_single_judge_differing_from_the_run_scorer_is_named_under_the_headline(printer, capsys):
    result = make_judged_scenario_result(
        groups=[("attack", None, _JUDGE_B, [AttackOutcome.SUCCESS])], objective_scorer_identifier=_JUDGE_A
    )

    await printer.write_async(result)
    out = capsys.readouterr().out

    assert "Overall Success Rate: 100%" in out
    assert f"• Objective Scorer: JudgeB ({_JUDGE_B.hash[:12]}), recorded" in out


async def test_single_scorer_summary_counts_the_outcomes_behind_each_rate(printer, capsys):
    success, failure = AttackOutcome.SUCCESS, AttackOutcome.FAILURE
    undetermined, error = AttackOutcome.UNDETERMINED, AttackOutcome.ERROR
    result = make_judged_scenario_result(
        groups=[
            ("control", None, _JUDGE_A, [success] + [failure] * 2 + [undetermined] * 3 + [error] * 4),
            ("attack", None, _JUDGE_A, [success] * 2 + [failure] * 3 + [undetermined] * 4 + [error] * 5),
        ],
        objective_scorer_identifier=_JUDGE_A,
        baseline_groups={"control"},
    )

    await printer.write_async(result)
    summary, groups = capsys.readouterr().out.split("Per-Group Breakdown")
    overall, baseline = summary.split("Baseline Statistics")
    control_counts = "Outcomes: 1 succeeded, 2 failed, 3 undetermined, 4 errors"
    attack_counts = "Outcomes: 2 succeeded, 3 failed, 4 undetermined, 5 errors"

    assert attack_counts in overall
    assert control_counts in baseline
    assert control_counts in groups.split("Group: attack")[0]
    assert attack_counts in groups.split("Group: attack")[1]
