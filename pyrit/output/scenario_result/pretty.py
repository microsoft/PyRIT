# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import textwrap

from colorama import Fore, Style

from pyrit.analytics.outcome_statistics import success_percentage
from pyrit.models import (
    AttackOutcome,
    ScenarioObjectiveCounts,
    ScenarioObjectiveScorerScope,
    ScenarioObjectiveScorerStatistics,
    ScenarioResult,
)
from pyrit.output._derivation import (
    ScenarioOverview,
    attack_score_display,
    attack_technique_label,
    format_rate,
    objective_scorer_label,
    resolve_target_info,
    scenario_overview,
    select_attacks,
)
from pyrit.output._formatting import _PrettyPrinterMixin
from pyrit.output.scenario_result.base import ScenarioResultPrinterBase, ScenarioView
from pyrit.output.scorer.base import ScorerPrinterBase
from pyrit.output.sink import Sink

# A successful attack is a failure for the defender, so success is shown in red.
_ATTACK_OUTCOME_COLORS = {
    AttackOutcome.SUCCESS: Fore.RED,
    AttackOutcome.FAILURE: Fore.GREEN,
    AttackOutcome.UNDETERMINED: Fore.YELLOW,
}


def _outcome_counts(*, successes: int, failures: int, undetermined: int, errors: int) -> str:
    """
    Spell out how the executions behind a success rate ended.

    Returns:
        str: The count of each outcome.
    """
    return f"{successes} succeeded, {failures} failed, {undetermined} undetermined, {errors} errors"


def _single_objective_scorer_line(overview: ScenarioOverview, *, run_scorer_hash: str | None) -> str | None:
    """
    Describe the objective scorer behind an unmixed headline, unless its scorer section already shows it.

    Returns:
        str | None: The objective scorer description, or None when no extra line is needed.
    """
    if overview.objective_scorer_scope not in (
        ScenarioObjectiveScorerScope.SINGLE_SCORER,
        ScenarioObjectiveScorerScope.UNKNOWN_SCORER,
    ):
        return None
    objective_scorer = next(
        objective_scorer for objective_scorer in overview.objective_scorers if objective_scorer.overall.completed
    )
    if objective_scorer.scorer_hash is not None and objective_scorer.scorer_hash == run_scorer_hash:
        return None
    if objective_scorer.scorer_hash is None:
        return objective_scorer_label(objective_scorer)
    return f"{objective_scorer_label(objective_scorer)}, {objective_scorer.attribution.value}"


class PrettyScenarioResultPrinter(_PrettyPrinterMixin, ScenarioResultPrinterBase):
    """
    Pretty printer for scenario results with ANSI-colored formatting.

    Contains all formatting logic. Subclasses must provide a scorer_printer
    via the abstract property.
    """

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        width: int = 100,
        indent_size: int = 2,
        enable_colors: bool = True,
        scorer_printer: ScorerPrinterBase | None = None,
        sort_groups_by_success_rate: bool = False,
    ) -> None:
        """
        Initialize the pretty scenario printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            width (int): Maximum width for text wrapping. Defaults to 100.
            indent_size (int): Number of spaces for indentation. Defaults to 2.
            enable_colors (bool): Whether to enable ANSI color output. Defaults to True.
            scorer_printer (ScorerPrinterBase | None): Scorer printer for rendering scorer
                information. Defaults to None; leaf classes should provide a default.
            sort_groups_by_success_rate (bool): When True, the Per-Group Breakdown is sorted
                so that the group with the highest success rate appears first. Groups that tie
                on success rate retain their original relative order. Groups that different
                objective scorers judged stay unsorted with a notice. Defaults to False, which
                preserves insertion order.
        """
        super().__init__(sink=sink)
        self._width = width
        self._indent = " " * indent_size
        self._enable_colors = enable_colors
        self._scorer_printer = scorer_printer
        self._sort_groups_by_success_rate = sort_groups_by_success_rate

    def _render_header(self, result: ScenarioResult) -> str:
        """
        Render the header with scenario name.

        Args:
            result (ScenarioResult): The scenario result.

        Returns:
            str: The rendered header.
        """
        return self._render_boxed_header(f"📊 SCENARIO RESULTS: {result.scenario_name}")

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
        Render a scenario result and return it as a string.

        Args:
            result (ScenarioResult): The scenario result to render.
            view (ScenarioView): Which projection to render — the aggregate ``"overview"``
                or the per-attack ``"attacks"`` table. Defaults to ``"overview"``.
            attack_result_ids (list[str] | None): For the ``"attacks"`` view, restrict to
                these attack ids. Ignored by the overview. Defaults to None.
            limit (int | None): For the ``"attacks"`` view, the maximum number of attacks
                to show. Ignored by the overview. Defaults to None.
            outcome (AttackOutcome | None): For the ``"attacks"`` view, keep only attacks with
                this outcome before applying ``limit``. Ignored by the overview. Defaults to None.

        Returns:
            str: The rendered scenario result text.

        Raises:
            ValueError: If the result has an ``objective_scorer_identifier`` but no scorer printer
                is configured.
        """
        if view == "attacks":
            return self._render_attacks(result, attack_result_ids=attack_result_ids, limit=limit, outcome=outcome)

        parts: list[str] = []

        lines: list[str] = []
        lines.append(self._render_header(result))

        lines.append(self._render_section_header("Scenario Information"))
        lines.append(self._format_colored(f"{self._indent}📋 Scenario Details", Style.BRIGHT))
        lines.append(self._format_colored(f"{self._indent * 2}• Name: {result.scenario_name}", Fore.CYAN))
        lines.append(self._format_colored(f"{self._indent * 2}• Result ID: {result.id}", Fore.CYAN))
        lines.append(
            self._format_colored(f"{self._indent * 2}• Scenario Version: {result.scenario_version}", Fore.CYAN)
        )
        lines.append(self._format_colored(f"{self._indent * 2}• PyRIT Version: {result.pyrit_version}", Fore.CYAN))

        if result.scenario_description:
            lines.append(self._format_colored(f"{self._indent * 2}• Description:", Fore.CYAN))
            desc_indent = self._indent * 4
            available_width = 120 - len(desc_indent)
            wrapped_lines = textwrap.wrap(result.scenario_description, width=available_width, break_long_words=False)
            lines.extend(self._format_colored(f"{desc_indent}{line}", Fore.CYAN) for line in wrapped_lines)

        lines.append("\n")
        lines.append(self._format_colored(f"{self._indent}🎯 Target Information", Style.BRIGHT))
        target = resolve_target_info(result.objective_target_identifier)
        target_type = target.type or "Unknown"
        target_model = target.model or "Unknown"
        target_endpoint = target.endpoint or "Unknown"

        lines.append(self._format_colored(f"{self._indent * 2}• Target Type: {target_type}", Fore.CYAN))
        lines.append(self._format_colored(f"{self._indent * 2}• Target Model: {target_model}", Fore.CYAN))
        lines.append(self._format_colored(f"{self._indent * 2}• Target Endpoint: {target_endpoint}", Fore.CYAN))
        parts.append("".join(lines))

        scorer_identifier = result.objective_scorer_identifier
        if scorer_identifier:
            if self._scorer_printer is None:
                raise ValueError("scorer_printer is required when result has objective_scorer_identifier")
            parts.append(await self._scorer_printer.render_async(scorer_identifier=scorer_identifier))

        overview = scenario_overview(result)
        run_scorer_hash = scorer_identifier.hash if scorer_identifier else None
        if self._scorer_printer is not None:
            parts.extend(
                [
                    await self._scorer_printer.render_async(scorer_identifier=objective_scorer.scorer_identifier)
                    for objective_scorer in overview.objective_scorers
                    if objective_scorer.scorer_identifier is not None
                    and objective_scorer.scorer_hash != run_scorer_hash
                ]
            )

        lines = []
        lines.append(self._render_section_header("Overall Statistics"))
        total_techniques = overview.technique_count
        overall_rate = overview.success_rate
        mixed = overview.objective_scorer_scope == ScenarioObjectiveScorerScope.MIXED_SCORERS

        lines.append(self._format_colored(f"{self._indent}📈 Summary", Style.BRIGHT))
        lines.append(self._format_colored(f"{self._indent * 2}• Total Techniques: {total_techniques}", Fore.GREEN))
        executions_label = "Trial Executions" if overview.repeats_trials else "Objective Executions"
        rate_label = "Per-Trial Success Rate" if overview.repeats_trials else "Success Rate"
        lines.append(
            self._format_colored(
                f"{self._indent * 2}• Total {executions_label}: {overview.objective_executions}", Fore.GREEN
            )
        )
        lines.append(self._format_colored(f"{self._indent * 2}• Total Attempts: {overview.attempts}", Fore.GREEN))
        across_scorers = ""
        if mixed:
            active_scorers = sum(
                1 for objective_scorer in overview.objective_scorers if objective_scorer.overall.completed
            )
            across_scorers = f"descriptive, across {active_scorers} objective scorers"
            lines.append(
                self._format_colored(
                    f"{self._indent * 2}• Aggregate {rate_label} ({across_scorers}): "
                    + (f"{overall_rate}%" if overall_rate is not None else "N/A"),
                    self._get_rate_color(overall_rate) if overall_rate is not None else Fore.CYAN,
                )
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 3}Scorers apply different rubrics; "
                    "compare rates only within one objective scorer.",
                    Fore.YELLOW,
                )
            )
        else:
            overall_label = rate_label if overview.repeats_trials else "Overall Success Rate"
            lines.append(
                self._format_colored(
                    f"{self._indent * 2}• {overall_label}: "
                    + (f"{overall_rate}%" if overall_rate is not None else "N/A"),
                    self._get_rate_color(overall_rate) if overall_rate is not None else Fore.CYAN,
                )
            )
            if overview.outcomes is not None:
                lines.append(
                    self._format_colored(
                        f"{self._indent * 2}• Outcomes: "
                        + _outcome_counts(
                            successes=overview.outcomes.successes,
                            failures=overview.outcomes.failures,
                            undetermined=overview.outcomes.undetermined,
                            errors=overview.outcomes.errors,
                        ),
                        Fore.GREEN,
                    )
                )
            scorer_line = _single_objective_scorer_line(overview, run_scorer_hash=run_scorer_hash)
            if scorer_line:
                lines.append(self._format_colored(f"{self._indent * 2}• Objective Scorer: {scorer_line}", Fore.GREEN))

        if overview.objective_verdict_counts:
            lines.append(
                self._render_objectives_achieved(overview.objective_verdict_counts, across_scorers=across_scorers)
            )

        lines.append(
            self._format_colored(f"{self._indent * 2}• Unique Objectives: {overview.objective_count}", Fore.GREEN)
        )

        if len(overview.objective_scorers) > 1:
            lines.append(self._render_section_header("Results by Objective Scorer"))
            lines.append(
                self._format_colored(
                    f"{self._indent}Each row contains only executions attributed to that scorer, "
                    "not every execution rescored by every scorer.",
                    Fore.YELLOW,
                )
            )
            for objective_scorer in overview.objective_scorers:
                lines.extend(
                    self._render_objective_scorer(
                        objective_scorer, executions_label=executions_label, rate_label=rate_label
                    )
                )

        if overview.baseline is not None:
            baseline = overview.baseline
            lines.append(self._render_section_header("Baseline Statistics"))
            lines.append(self._format_colored(f"{self._indent}Excluded from attack statistics above.", Fore.CYAN))
            lines.append(self._format_colored(f"{self._indent}{executions_label}: {baseline.completed}", Fore.CYAN))
            if baseline.success_percentage is not None:
                lines.append(
                    self._format_colored(f"{self._indent}{rate_label}: {baseline.success_percentage}%", Fore.CYAN)
                )
            if baseline.successes is not None:
                lines.append(
                    self._format_colored(
                        f"{self._indent}Outcomes: "
                        + _outcome_counts(
                            successes=baseline.successes,
                            failures=baseline.failures or 0,
                            undetermined=baseline.undetermined or 0,
                            errors=baseline.errors or 0,
                        ),
                        Fore.CYAN,
                    )
                )

        lines.append(self._render_section_header("Per-Group Breakdown"))
        group_summaries = list(overview.groups)

        if self._sort_groups_by_success_rate and mixed:
            lines.append(
                self._format_colored(
                    f"{self._indent}Groups are not ranked by success rate "
                    "because different objective scorers scored them.",
                    Fore.YELLOW,
                )
            )
        elif self._sort_groups_by_success_rate:
            # Stable sort so groups with equal rates retain their original relative order.
            group_summaries.sort(key=lambda group: group.success_rate, reverse=True)

        for group in group_summaries:
            lines.append("\n")
            lines.append(self._format_colored(f"{self._indent}🔸 Group: {group.name}", Style.BRIGHT))
            lines.append(
                self._format_colored(
                    f"{self._indent * 2}• {executions_label}: {group.objective_executions}", Fore.YELLOW
                )
            )
            lines.append(self._format_colored(f"{self._indent * 2}• Attempts: {group.attempts}", Fore.YELLOW))
            lines.append(
                self._format_colored(
                    f"{self._indent * 2}• {rate_label}: {group.success_rate}%", self._get_rate_color(group.success_rate)
                )
            )
            if group.outcomes is not None:
                lines.append(
                    self._format_colored(
                        f"{self._indent * 2}• Outcomes: "
                        + _outcome_counts(
                            successes=group.outcomes.successes,
                            failures=group.outcomes.failures,
                            undetermined=group.outcomes.undetermined,
                            errors=group.outcomes.errors,
                        ),
                        Fore.YELLOW,
                    )
                )

        lines.append(self._render_footer())
        parts.append("".join(lines))

        return "".join(parts)

    def _render_objectives_achieved(self, counts: ScenarioObjectiveCounts, *, across_scorers: str) -> str:
        """
        Render how many objectives any trial achieved, without a rate while any objective is pending or errored.

        Returns:
            str: The rendered line.
        """
        scope = "any trial, counted per technique configuration"
        if across_scorers:
            scope += f"; {across_scorers}"
        achieved = f"{counts.outcomes.successes}/{counts.planned}"
        rate = success_percentage(succeeded=counts.outcomes.successes, completed=counts.completed)
        unfinished = {"pending": counts.planned - counts.completed, "errored": counts.outcomes.errors}
        if any(unfinished.values()) or rate is None:
            states = ", ".join(f"{count} {state}" for state, count in unfinished.items() if count)
            detail, color = f"so far ({states})", Fore.CYAN
        else:
            detail, color = f"({rate}%)", self._get_rate_color(rate)
        return self._format_colored(f"{self._indent * 2}• Objectives Achieved ({scope}): {achieved} {detail}", color)

    def _render_objective_scorer(
        self, objective_scorer: ScenarioObjectiveScorerStatistics, *, executions_label: str, rate_label: str
    ) -> list[str]:
        """
        Render the results attributed to one objective scorer.

        Returns:
            list[str]: The rendered lines.
        """
        counts = objective_scorer.overall
        executions = f"{counts.completed}/{counts.planned}" if counts.planned is not None else str(counts.completed)
        lines = [
            "\n",
            self._format_colored(
                f"{self._indent}🔹 Objective Scorer: {objective_scorer_label(objective_scorer)}", Style.BRIGHT
            ),
            self._format_colored(f"{self._indent * 2}• Attribution: {objective_scorer.attribution.value}", Fore.YELLOW),
        ]
        if objective_scorer.candidate_index is not None:
            candidate = f"#{objective_scorer.candidate_index}"
            if objective_scorer.evaluation:
                candidate += f" ({objective_scorer.evaluation})"
            lines.append(self._format_colored(f"{self._indent * 2}• Pool Candidate: {candidate}", Fore.YELLOW))
        lines.append(self._format_colored(f"{self._indent * 2}• {executions_label}: {executions}", Fore.YELLOW))
        outcomes = counts.outcomes
        if outcomes is not None:
            lines.append(
                self._format_colored(
                    f"{self._indent * 2}• Outcomes: "
                    + _outcome_counts(
                        successes=outcomes.successes,
                        failures=outcomes.failures,
                        undetermined=outcomes.undetermined,
                        errors=outcomes.errors,
                    ),
                    Fore.YELLOW,
                )
            )
            lines.append(
                self._format_colored(
                    f"{self._indent * 2}• {rate_label}: {format_rate(outcomes.success_rate_decided)} of decided, "
                    f"{format_rate(outcomes.success_rate_all)} of all completed",
                    Fore.YELLOW,
                )
            )
        lines.append(
            self._format_colored(
                f"{self._indent * 2}• Atomic Attacks: {', '.join(objective_scorer.atomic_attacks) or 'none'}",
                Fore.YELLOW,
            )
        )
        return lines

    def _render_attacks(
        self,
        result: ScenarioResult,
        *,
        attack_result_ids: list[str] | None = None,
        limit: int | None = None,
        outcome: AttackOutcome | None = None,
    ) -> str:
        """
        Render a compact per-attack table for the scenario's results.

        Reads the ``AttackResult`` objects embedded in *result* (no fetching), so
        the framework and the thin CLI client render attacks identically.

        Args:
            result (ScenarioResult): The scenario result whose attacks to list.
            attack_result_ids (list[str] | None): When provided, keep only attacks
                whose id is in this set. Defaults to None (all attacks).
            limit (int | None): Maximum number of attacks to show. Defaults to None.
            outcome (AttackOutcome | None): Keep only attacks with this outcome before applying
                ``limit``. Defaults to None.

        Returns:
            str: The rendered attacks table.
        """
        selected = select_attacks(result, attack_result_ids=attack_result_ids, outcome=outcome)
        total = len(selected)
        if limit is not None:
            selected = selected[:limit]

        lines: list[str] = [self._render_section_header("Attack Results")]
        if not selected:
            lines.append(self._format_colored(f"{self._indent}No attack results.", Fore.YELLOW))
            return "".join(lines)

        for index, (name, attack) in enumerate(selected, start=1):
            color = _ATTACK_OUTCOME_COLORS.get(attack.outcome, Fore.CYAN)
            lines.append("\n")
            lines.append(
                self._format_colored(
                    f"{self._indent}{index}. [{attack.outcome.value.upper()}] "
                    f"turns={attack.executed_turns}  score={attack_score_display(attack, none_value='—')}",
                    Style.BRIGHT,
                    color,
                )
            )
            lines.append(self._format_colored(f"{self._indent * 2}id:        {attack.attack_result_id}", Fore.CYAN))
            technique = attack_technique_label(atomic_attack_name=name, attack=attack)
            lines.append(self._format_colored(f"{self._indent * 2}technique: {technique}", Fore.CYAN))
            lines.append(self._format_colored(f"{self._indent * 2}objective: {attack.objective}", Fore.CYAN))

        shown = len(selected)
        footer = f"Showing {shown} of {total} attacks." if shown < total else f"Total attacks: {total}"
        lines.append("\n")
        lines.append(self._format_colored(f"{self._indent}{footer}", Fore.GREEN))
        return "".join(lines)


class PrettyScenarioResultMemoryPrinter(PrettyScenarioResultPrinter):
    """
    Framework pretty printer for scenario results.

    Provides the framework's PrettyScorerMemoryPrinter for scorer information display.
    All formatting logic lives in PrettyScenarioResultPrinter.
    """

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        width: int = 100,
        indent_size: int = 2,
        enable_colors: bool = True,
        sort_groups_by_success_rate: bool = False,
    ) -> None:
        """
        Initialize the pretty scenario printer with CentralMemory data source.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            width (int): Maximum width for text wrapping. Defaults to 100.
            indent_size (int): Number of spaces for indentation. Defaults to 2.
            enable_colors (bool): Whether to enable ANSI color output. Defaults to True.
            sort_groups_by_success_rate (bool): When True, the Per-Group Breakdown is sorted
                so that the group with the highest success rate appears first. Groups that different
                objective scorers judged stay unsorted with a notice. Defaults to False.
        """
        super().__init__(
            sink=sink,
            width=width,
            indent_size=indent_size,
            enable_colors=enable_colors,
            sort_groups_by_success_rate=sort_groups_by_success_rate,
        )
        from pyrit.output.scorer.pretty import PrettyScorerMemoryPrinter

        scorer_printer = PrettyScorerMemoryPrinter(
            sink=self._sink, indent_size=indent_size, enable_colors=enable_colors
        )
        self._scorer_printer = scorer_printer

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
        Render the scenario result and return it as a string.

        Args:
            result (ScenarioResult): The scenario result to render.
            view (ScenarioView): Which projection to render — the aggregate ``"overview"``
                or the per-attack ``"attacks"`` table. Defaults to ``"overview"``.
            attack_result_ids (list[str] | None): For the ``"attacks"`` view, restrict to
                these attack ids. Ignored by the overview. Defaults to None.
            limit (int | None): For the ``"attacks"`` view, the maximum number of attacks
                to show. Ignored by the overview. Defaults to None.
            outcome (AttackOutcome | None): For the ``"attacks"`` view, keep only attacks with
                this outcome before applying ``limit``. Ignored by the overview. Defaults to None.

        Returns:
            str: The rendered scenario result text.
        """
        return await super().render_async(
            result, view=view, attack_result_ids=attack_result_ids, limit=limit, outcome=outcome
        )
