# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from pathlib import Path

import pytest
from unit.mocks import make_judged_scenario_result, make_scenario_result

from pyrit.models import AttackOutcome, AttackResult, ComponentIdentifier, ScenarioResult
from pyrit.output import FileSink
from pyrit.output.scenario_result.markdown import (
    MarkdownScenarioResultMemoryPrinter,
    MarkdownScenarioResultPrinter,
)


def _target_identifier(**params: object) -> ComponentIdentifier:
    return ComponentIdentifier(class_name="MockTarget", class_module="tests", params=dict(params))


def _attack_result(*, outcome: AttackOutcome = AttackOutcome.SUCCESS, objective: str = "obj") -> AttackResult:
    return AttackResult(conversation_id=str(uuid.uuid4()), objective=objective, outcome=outcome)


def _scenario_result(
    *,
    description: str = "",
    target_params: dict[str, object] | None = None,
    attack_results: dict[str, list[AttackResult]] | None = None,
) -> ScenarioResult:
    return make_scenario_result(
        scenario_name="TestScenario",
        scenario_version=1,
        pyrit_version="1.0.0",
        scenario_description=description,
        objective_target_identifier=_target_identifier(**(target_params or {})),
        attack_results=attack_results or {"technique_a": [_attack_result()]},
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_overview_includes_target_summary_and_groups():
    result = _scenario_result(
        description="Scenario description",
        target_params={"model_name": "gpt-test", "endpoint": "https://example.com"},
        attack_results={
            "technique_a": [
                _attack_result(outcome=AttackOutcome.SUCCESS, objective="obj1"),
                _attack_result(outcome=AttackOutcome.FAILURE, objective="obj2"),
            ],
            "technique_b": [_attack_result(outcome=AttackOutcome.SUCCESS, objective="obj3")],
        },
    )

    rendered = await MarkdownScenarioResultPrinter().render_async(result)

    assert "# Scenario Report: TestScenario" in rendered
    assert "Scenario description" in rendered
    assert "| Model | gpt-test |" in rendered
    assert "| Endpoint | https://example.com |" in rendered
    assert "## Per-Group Breakdown" in rendered
    assert "| technique\\_a | 2 | 2 | 50% |" in rendered
    assert "| technique\\_b | 1 | 1 | 100% |" in rendered


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_overview_sorts_groups_when_requested():
    result = _scenario_result(
        attack_results={
            "low": [_attack_result(outcome=AttackOutcome.FAILURE)],
            "high": [_attack_result(outcome=AttackOutcome.SUCCESS)],
        }
    )

    rendered = await MarkdownScenarioResultPrinter(sort_groups_by_success_rate=True).render_async(result)

    assert rendered.index("| high |") < rendered.index("| low |")


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_overview_ranks_group_without_executions_last_and_without_rate():
    judged = ComponentIdentifier(class_name="ScorerA", class_module="tests")
    result = make_judged_scenario_result(
        groups=[("pending", None, None, []), ("failed", None, judged, [AttackOutcome.FAILURE])],
    )

    rendered = await MarkdownScenarioResultPrinter(sort_groups_by_success_rate=True).render_async(result)

    assert rendered.splitlines()[-2:] == ["| failed | 1 | 1 | 0% |", "| pending | 0 | 0 | N/A |"]


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_overview_explains_unranked_groups_when_scorers_are_mixed():
    s1 = ComponentIdentifier(class_name="ScorerA", class_module="tests")
    s2 = ComponentIdentifier(class_name="ScorerB", class_module="tests")
    result = make_judged_scenario_result(
        groups=[("low", s1, s1, [AttackOutcome.FAILURE]), ("high", s2, s2, [AttackOutcome.SUCCESS])],
    )

    rendered = await MarkdownScenarioResultPrinter(sort_groups_by_success_rate=True).render_async(result)

    assert "Groups are not ranked by success rate because different objective scorers scored them." in rendered
    assert rendered.index("| low |") < rendered.index("| high |")


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_attacks_view_filters_and_escapes_cells():
    a1 = _attack_result(outcome=AttackOutcome.SUCCESS, objective='pipe | and\nnewline <img src="x">')
    a2 = _attack_result(outcome=AttackOutcome.FAILURE, objective="failed obj")
    result = _scenario_result(attack_results={"technique_a": [a1, a2]})

    rendered = await MarkdownScenarioResultPrinter().render_async(
        result,
        view="attacks",
        outcome=AttackOutcome.SUCCESS,
    )

    assert "# Scenario Attacks (1 of 1)" in rendered
    assert "pipe \\| and newline &lt;img src=&quot;x&quot;&gt;" in rendered
    assert "failed obj" not in rendered


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_attacks_view_keeps_objectives_out_of_notebook_math():
    attacks = [_attack_result(objective="turn $100 into $1000"), _attack_result(objective=r"open \( here")]
    result = _scenario_result(attack_results={"technique": attacks})

    rendered = await MarkdownScenarioResultPrinter().render_async(result, view="attacks")

    assert "$" not in rendered
    assert "turn <span>&#36;</span>100 into <span>&#36;</span>1000 |" in rendered
    assert r"open <span>&#92;</span>\( here |" in rendered


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_attacks_view_shows_turns():
    attack = AttackResult(
        conversation_id=str(uuid.uuid4()), objective="obj", outcome=AttackOutcome.FAILURE, executed_turns=3
    )
    result = _scenario_result(attack_results={"technique": [attack]})

    rendered = await MarkdownScenarioResultPrinter().render_async(result, view="attacks")

    assert "| Attack ID | Technique | Outcome | Turns | Score | Objective |" in rendered
    assert "| technique | failure | 3 | — | obj |" in rendered


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_attacks_view_keeps_markdown_and_control_characters_literal():
    attack = AttackResult(
        attack_result_id="id` ![i](https://example.invalid/i.png)",
        conversation_id=str(uuid.uuid4()),
        objective="![m](https://example.invalid/m.png) a\\|b\rnext \x1b[31m",
        outcome=AttackOutcome.SUCCESS,
    )
    result = _scenario_result(attack_results={"technique": [attack]})

    rendered = await MarkdownScenarioResultPrinter().render_async(result, view="attacks")

    assert rendered.splitlines()[-1] == (
        r"| id\` \!\[i\]\(https://example.invalid/i.png\) | technique | success | 0 | — | "
        r"\!\[m\]\(https://example.invalid/m.png\) a<span>&#92;</span>\|b next <span>&#92;</span>x1b\[31m |"
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_overview_keeps_scenario_metadata_literal():
    result = make_scenario_result(
        scenario_name="Name <b>x</b> ![n](https://example.invalid/n.png)",
        scenario_description="first\n\n## Injected\r<img src=x> ![d](https://example.invalid/d.png) \x1b[31m",
        objective_target_identifier=_target_identifier(),
        attack_results={"technique": [_attack_result()]},
    )

    lines = (await MarkdownScenarioResultPrinter().render_async(result)).splitlines()

    assert lines[0] == (r"# Scenario Report: Name &lt;b&gt;x&lt;/b&gt; \!\[n\]\(https://example.invalid/n.png\)")
    assert (
        r"- **Description:** first ## Injected &lt;img src=x&gt; !\[d](https://example.invalid/d.png) \x1b[31m"
    ) in lines


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_overview_shows_single_scorer_and_mixed_scorer_warning():
    s1 = ComponentIdentifier(class_name="ScorerA", class_module="tests")
    s2 = ComponentIdentifier(class_name="ScorerB", class_module="tests")
    single_result = make_scenario_result(
        scenario_name="SingleScorerScenario",
        scenario_version=1,
        pyrit_version="1.0.0",
        objective_target_identifier=_target_identifier(),
        attack_results={"tech": [_attack_result(outcome=AttackOutcome.SUCCESS)]},
        objective_scorer_identifier=s1,
    )
    single_md = await MarkdownScenarioResultMemoryPrinter().render_async(single_result)
    assert "## Objective Scorers" in single_md
    assert "ScorerA" in single_md
    assert "Atomic Attacks" not in single_md

    mixed_result = make_judged_scenario_result(
        groups=[
            ("tech_a", s1, s1, [AttackOutcome.SUCCESS]),
            ("tech_b", s2, s2, [AttackOutcome.FAILURE]),
        ],
        objective_scorer_identifier=s1,
    )
    mixed_md = await MarkdownScenarioResultMemoryPrinter().render_async(mixed_result)
    assert "Aggregate success rate (descriptive, mixed objective scorers)" in mixed_md
    assert "compare rates only within the same objective scorer" in mixed_md
    assert "## Results by Objective Scorer" in mixed_md
    scorer_rows = [line for line in mixed_md.splitlines() if "| recorded | 1/1 |" in line]
    assert s1.hash[:12] in scorer_rows[0]
    assert s2.hash[:12] in scorer_rows[1]
    assert scorer_rows[0].endswith("| 100.0% | 100.0% | tech\\_a |")
    assert scorer_rows[1].endswith("| 0.0% | 0.0% | tech\\_b |")


@pytest.mark.usefixtures("patch_central_database")
async def test_render_async_overview_lists_planned_scorer_without_executions():
    completed = ComponentIdentifier(class_name="ScorerA", class_module="tests")
    pending = ComponentIdentifier(class_name="ScorerB", class_module="tests")
    result = make_judged_scenario_result(
        groups=[
            ("done", completed, completed, [AttackOutcome.SUCCESS] * 2),
            ("pending", pending, pending, []),
        ],
        objective_scorer_identifier=completed,
    )

    rendered = await MarkdownScenarioResultMemoryPrinter().render_async(result)

    assert f"| Scorer {pending.hash[:12]} | planned | 0/2 | N/A | N/A | pending |" in rendered


@pytest.mark.usefixtures("patch_central_database")
async def test_markdown_scenario_result_memory_printer_writes_file_sink(tmp_path: Path):
    result = _scenario_result()
    out_path = tmp_path / "scenario.md"
    printer = MarkdownScenarioResultMemoryPrinter(sink=FileSink(path=out_path))
    await printer.write_async(result)

    content = out_path.read_text(encoding="utf-8")
    assert "# Scenario Report: TestScenario" in content
    assert "| technique\\_a | 1 | 1 | 100% |" in content
