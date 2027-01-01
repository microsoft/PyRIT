# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import TYPE_CHECKING

from pyrit.common.text_helper import escape_control_characters
from pyrit.models import AttackOutcome, ScenarioResult
from pyrit.models._json_report_types import ScenarioAttacks, ScenarioOverview
from pyrit.output._derivation import format_rate
from pyrit.output._markdown_utils import escape_markdown_text, md_cell
from pyrit.output.scenario_result.base import ScenarioResultPrinterBase, ScenarioView
from pyrit.output.scenario_result.json import JsonScenarioResultPrinter
from pyrit.output.sink import Sink

if TYPE_CHECKING:
    from pyrit.output.scorer.json import JsonScorerPrinter


class MarkdownScenarioResultPrinter(ScenarioResultPrinterBase):
    """
    Markdown printer for scenario results (``overview`` and ``attacks`` views).

    Reuses ``JsonScenarioResultPrinter.build`` so statistics, scorer attribution,
    and attack selection match the JSON and HTML printers without duplicating derivation logic.
    """

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        scorer_printer: "JsonScorerPrinter | None" = None,
        sort_groups_by_success_rate: bool = False,
    ) -> None:
        """
        Initialize the Markdown scenario printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            scorer_printer (JsonScorerPrinter | None): Scorer printer whose ``build`` supplies the
                overview's scorer block. Required to render an overview when the result has an
                objective scorer; leaf classes provide a default. Defaults to None.
            sort_groups_by_success_rate (bool): When True, sort per-group rows by descending
                success rate unless mixed objective scorers were used. Defaults to False.
        """
        super().__init__(sink=sink)
        self._sort_groups_by_success_rate = sort_groups_by_success_rate
        self._json_printer = JsonScenarioResultPrinter(sink=sink, scorer_printer=scorer_printer)

    async def render_async(
        self,
        result: ScenarioResult,
        *,
        view: ScenarioView = "overview",
        attack_result_ids: list[str] | None = None,
        limit: int | None = None,
        outcome: AttackOutcome | None = None,
    ) -> str:
        """
        Render a scenario result's ``overview`` or ``attacks`` view as Markdown.

        Args:
            result (ScenarioResult): The scenario result to render.
            view (ScenarioView): Which projection to render (``"overview"`` or ``"attacks"``).
                Defaults to ``"overview"``.
            attack_result_ids (list[str] | None): For ``"attacks"``, restrict to these attack ids.
            limit (int | None): For ``"attacks"``, maximum number of attacks to show.
            outcome (AttackOutcome | None): For ``"attacks"``, filter by outcome before ``limit``.

        Returns:
            str: The rendered Markdown document.
        """
        if view == "attacks":
            attacks_doc = self._json_printer.build(
                result,
                view="attacks",
                attack_result_ids=attack_result_ids,
                limit=limit,
                outcome=outcome,
            )
            return self._render_attacks(attacks_doc)

        overview_doc = self._json_printer.build(result, view="overview")
        return self._render_overview(overview_doc)

    def _render_overview(self, doc: ScenarioOverview) -> str:
        scenario = doc["scenario"]
        stats = doc["stats"]
        target = doc["target"]
        lines: list[str] = [
            f"# Scenario Report: {md_cell(scenario['name'])}",
            "",
            f"- **Result ID:** `{scenario['id']}`",
            f"- **Version:** v{scenario['version']} (PyRIT {scenario['pyrit_version']})",
        ]
        if scenario.get("description"):
            description = escape_control_characters(" ".join(scenario["description"].split()))
            lines.append(f"- **Description:** {escape_markdown_text(description)}")

        is_mixed = stats.get("objective_scorer_scope") == "mixed_scorers"
        overall_rate = stats["overall_success_rate"]
        rate_label = "Aggregate success rate (descriptive, mixed objective scorers)" if is_mixed else "Success rate"
        lines.extend(
            [
                "",
                "## Target",
                "",
                "| Field | Value |",
                "| :--- | :--- |",
                f"| Type | {md_cell(target.get('type') or 'Unknown')} |",
                f"| Model | {md_cell(target.get('model') or 'Unknown')} |",
                f"| Endpoint | {md_cell(target.get('endpoint') or 'Unknown')} |",
                "",
                "## Summary",
                "",
                f"- **{rate_label}:** {f'{overall_rate}%' if overall_rate is not None else 'N/A'}",
                f"- **Techniques:** {stats['total_techniques']}",
                f"- **Objective executions:** {stats['total_objective_executions']}",
                f"- **Attempts:** {stats['total_attempts']}",
                f"- **Unique objectives:** {stats['unique_objectives']}",
            ]
        )
        if is_mixed:
            lines.append(
                "- **Note:** Different objective scorers judged attacks in this run; "
                "compare rates only within the same objective scorer."
            )

        scorers = doc["objective_scorers"]
        if scorers:
            compares_scorers = len(scorers) > 1
            lines.extend(
                [
                    "",
                    "## Results by Objective Scorer" if compares_scorers else "## Objective Scorers",
                    "",
                    "| Scorer | Attribution | Executions | Success Rate (Decided) | Success Rate (All) |"
                    + (" Atomic Attacks |" if compares_scorers else ""),
                    "| :--- | :--- | ---: | ---: | ---: |" + (" :--- |" if compares_scorers else ""),
                ]
            )
            for scorer in scorers:
                planned = f"/{scorer['planned']}" if scorer.get("planned") is not None else ""
                atomic_attacks = md_cell(", ".join(scorer["atomic_attacks"]) or "none")
                lines.append(
                    f"| {md_cell(scorer['label'])} | {md_cell(scorer['attribution'])} | "
                    f"{scorer['num_objective_executions']}{planned} | {format_rate(scorer['success_rate_decided'])} | "
                    f"{format_rate(scorer['success_rate_all'])} |"
                    + (f" {atomic_attacks} |" if compares_scorers else "")
                )

        baseline = doc["baseline_statistics"]
        if baseline is not None:
            baseline_rate = baseline["success_percentage"]
            lines.extend(
                [
                    "",
                    "## Baseline Statistics",
                    "",
                    "Excluded from the attack totals above.",
                    "",
                    f"- **Objective executions:** {baseline['completed']}",
                    f"- **Success rate:** {f'{baseline_rate}%' if baseline_rate is not None else 'N/A'}",
                ]
            )

        groups = list(doc.get("groups", []))
        lines.extend(["", "## Per-Group Breakdown", ""])
        if self._sort_groups_by_success_rate and is_mixed:
            notice = "Groups are not ranked by success rate because different objective scorers scored them."
            lines.extend([notice, ""])
        elif self._sort_groups_by_success_rate:
            # A group without executions has no rate, so it ranks after every measured group.
            groups.sort(key=lambda g: (g["num_objective_executions"] > 0, g["success_rate"]), reverse=True)
        if any(group["is_control"] for group in groups):
            lines.extend(["Control groups are excluded from the attack totals above.", ""])

        lines.extend(
            [
                "| Group | Objective Executions | Attempts | Success Rate |",
                "| :--- | ---: | ---: | ---: |",
            ]
        )
        for group in groups:
            executions = group["num_objective_executions"]
            rate = f"{group['success_rate']}%" if executions else "N/A"
            name = md_cell(group["name"]) + (" (control)" if group["is_control"] else "")
            lines.append(f"| {name} | {executions} | {group['num_attempts']} | {rate} |")
        lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _render_attacks(doc: ScenarioAttacks) -> str:
        lines: list[str] = [
            f"# Scenario Attacks ({doc['shown']} of {doc['total']})",
            "",
            "| Attack ID | Technique | Outcome | Turns | Score | Objective |",
            "| :--- | :--- | :--- | ---: | :--- | :--- |",
        ]
        lines.extend(
            f"| {md_cell(attack['id'])} | {md_cell(attack['technique'])} | "
            f"{md_cell(attack['outcome'])} | {attack['executed_turns']} | {md_cell(attack.get('score'))} | "
            f"{md_cell(attack['objective'])} |"
            for attack in doc["attacks"]
        )
        lines.append("")
        return "\n".join(lines)


class MarkdownScenarioResultMemoryPrinter(MarkdownScenarioResultPrinter):
    """Markdown scenario printer backed by ``CentralMemory`` (framework / notebook path)."""

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        sort_groups_by_success_rate: bool = False,
    ) -> None:
        """
        Initialize the Markdown scenario printer with a CentralMemory-backed scorer printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            sort_groups_by_success_rate (bool): When True, sort per-group rows by descending
                success rate unless mixed objective scorers were used. Defaults to False.
        """
        from pyrit.output.scorer.json import JsonScorerMemoryPrinter

        super().__init__(
            sink=sink,
            scorer_printer=JsonScorerMemoryPrinter(),
            sort_groups_by_success_rate=sort_groups_by_success_rate,
        )
