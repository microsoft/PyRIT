# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared *derivation* helpers for the output printers.

These compute values from models (target fields, success rates, score display,
attack and objective-score selection, suite entry statistics) so the pretty /
markdown / json printers derive them **once** instead of each keeping its own
copy. Presentation (color, fallback strings) stays in the printers; these return
raw values with an optional ``none_value`` fallback.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

from pyrit.analytics import (
    compute_scenario_statistics,
)
from pyrit.analytics.scenario_statistics import (
    ScenarioPlanLookup,
    combine_execution_counts,
    load_scenario_run_plan,
    recorded_objective_scorer_identifier,
    resolve_attack_result_attempt,
    select_execution_attack_result_ids,
)
from pyrit.models import ScenarioObjectiveScorerAttribution

if TYPE_CHECKING:
    from pyrit.models import (
        AttackOutcome,
        AttackResult,
        ComponentIdentifier,
        MessagePiece,
        OutcomeStatistics,
        ScenarioObjectiveScorerScope,
        ScenarioObjectiveScorerStatistics,
        ScenarioProducerCounts,
        ScenarioResult,
        Score,
    )


class TargetInfo(NamedTuple):
    """A target's display fields derived from its identifier (``None`` when absent)."""

    type: str | None
    model: str | None
    endpoint: str | None


def resolve_target_info(target_id: ComponentIdentifier | None) -> TargetInfo:
    """
    Derive a target's type, model, and endpoint from its identifier.

    Model resolution prefers ``underlying_model_name`` then ``model_name``. Values are
    raw (``None`` when absent); callers apply their own display fallback.

    Args:
        target_id (ComponentIdentifier | None): The objective target identifier, if any.

    Returns:
        TargetInfo: The ``(type, model, endpoint)`` triple.
    """
    if target_id is None:
        return TargetInfo(None, None, None)
    # params values are JSONValue; keep only strings (None otherwise) for the str|None fields.
    model = target_id.params.get("underlying_model_name") or target_id.params.get("model_name")
    endpoint = target_id.params.get("endpoint")
    return TargetInfo(
        target_id.class_name,
        model if isinstance(model, str) else None,
        endpoint if isinstance(endpoint, str) else None,
    )


class GroupStatistics(NamedTuple):
    """Effective-unit statistics for one display group, alongside its raw attempt count."""

    name: str
    objective_executions: int
    attempts: int
    success_rate: int
    outcomes: OutcomeStatistics | None = None
    producer_counts: ScenarioProducerCounts | None = None


class ScenarioOverview(NamedTuple):
    """Overall and per-display-group statistics for a scenario report."""

    objective_executions: int
    attempts: int
    success_rate: int | None
    groups: list[GroupStatistics]
    outcomes: OutcomeStatistics | None = None
    producer_counts: ScenarioProducerCounts | None = None
    #: Statistics per objective scorer; rates are only comparable within one scorer.
    objective_scorers: tuple[ScenarioObjectiveScorerStatistics, ...] = ()
    objective_scorer_scope: ScenarioObjectiveScorerScope | None = None
    baseline: SuiteEntryStatistics | None = None


def reporting_population(result: ScenarioResult, *, baseline: bool = False) -> ScenarioResult:
    """
    Select recorded baseline or attack groups for reporting, preserving legacy unknown groups.

    Only explicit saved plan kinds establish a baseline; display names are not evidence.
    Selection uses group identity so shared atomic names do not mix configurations.
    This read-only projection changes neither execution nor persisted results.

    Args:
        result (ScenarioResult): Result carrying its saved run plan and attempts.
        baseline (bool): Select explicit baseline groups instead of other groups. Defaults to False.

    Returns:
        ScenarioResult: A shallow reporting projection with filtered attempts and plan groups.
    """
    from pyrit.models import SCENARIO_RUN_PLAN_METADATA_KEY, ScenarioRunPlanGroupKind

    plan = load_scenario_run_plan(result)
    if plan is None:
        return result.model_copy(update={"attack_results": {}}) if baseline else result
    selected = {g.id for g in plan.atomic_groups if (g.kind == ScenarioRunPlanGroupKind.BASELINE) == baseline}
    lookup = ScenarioPlanLookup.from_plan(plan=plan)
    attacks: dict[str, list[AttackResult]] = {}
    known = {g.id for g in plan.atomic_groups}
    for name, rows in result.attack_results.items():
        kept = []
        for row in rows:
            group_id = resolve_attack_result_attempt(
                atomic_attack_name=name, attack_result=row, plan_lookup=lookup
            ).unit.atomic_group_id
            # Unknown attempts stay on the attack side, in their original order.
            if group_id in selected or (not baseline and group_id not in known):
                kept.append(row)
        if kept or any(g.atomic_attack_name == name and g.id in selected for g in plan.atomic_groups):
            attacks[name] = kept
    filtered_plan = plan.model_copy(update={"atomic_groups": [g for g in plan.atomic_groups if g.id in selected]})
    metadata = {**result.metadata, SCENARIO_RUN_PLAN_METADATA_KEY: filtered_plan.model_dump(mode="json")}
    return result.model_copy(update={"attack_results": attacks, "metadata": metadata})


def scenario_overview(result: ScenarioResult) -> ScenarioOverview:
    """
    Summarize a scenario result for the reports, using ``pyrit.analytics.compute_scenario_statistics``.

    ``objective_executions`` (one objective run with one attack configuration) is the success-rate
    denominator; ``attempts`` counts execution attempts, retries included, without
    duplicate orchestration envelopes.

    Args:
        result (ScenarioResult): The scenario result to summarize.

    Returns:
        ScenarioOverview: The overall and per-group statistics.
    """
    statistics = compute_scenario_statistics(result)
    groups: list[GroupStatistics] = []
    for group_name in result.get_display_groups():
        atomic_attack_names = [
            name for name in result.attack_results if result.display_group_map.get(name, name) == group_name
        ]
        counts = combine_execution_counts(
            statistics.atomic_attacks[name] for name in atomic_attack_names if name in statistics.atomic_attacks
        )
        groups.append(
            GroupStatistics(
                name=group_name,
                objective_executions=counts.completed,
                attempts=sum(statistics.atomic_attack_attempts.get(name, 0) for name in atomic_attack_names),
                success_rate=counts.success_percentage or 0,
                outcomes=counts.outcomes,
                producer_counts=counts.producer_counts,
            )
        )
    attack_statistics = compute_scenario_statistics(
        reporting_population(result), resolution_plan=load_scenario_run_plan(result)
    )
    baseline_result = reporting_population(result, baseline=True)
    baseline_plan = load_scenario_run_plan(baseline_result)
    baseline = (
        suite_entry_statistics(result, baseline=True)
        if baseline_plan is not None and baseline_plan.atomic_groups
        else None
    )
    return ScenarioOverview(
        objective_executions=attack_statistics.overall.completed,
        attempts=attack_statistics.attempts,
        success_rate=attack_statistics.overall.success_percentage,
        groups=groups,
        outcomes=attack_statistics.overall.outcomes,
        producer_counts=attack_statistics.overall.producer_counts,
        objective_scorers=tuple(attack_statistics.objective_scorers),
        objective_scorer_scope=attack_statistics.objective_scorer_scope,
        baseline=baseline,
    )


def objective_scorer_label(objective_scorer: ScenarioObjectiveScorerStatistics) -> str:
    """
    Derive a short display label for an objective scorer's statistics.

    Args:
        objective_scorer (ScenarioObjectiveScorerStatistics): The scorer statistics to label.

    Returns:
        str: The scorer class and short hash, the short hash alone, or why the scorer is unknown.
    """
    if objective_scorer.scorer_identifier is not None and objective_scorer.scorer_hash is not None:
        return f"{objective_scorer.scorer_identifier.class_name} ({objective_scorer.scorer_hash[:12]})"
    if objective_scorer.scorer_hash is not None:
        return f"Scorer {objective_scorer.scorer_hash[:12]}"
    if objective_scorer.attribution == ScenarioObjectiveScorerAttribution.CONFLICT:
        return "Conflicting scorer records"
    return "Unknown scorer"


def format_rate(rate: float | None) -> str:
    """
    Format a 0-1 rate as a percentage with one decimal, or ``N/A`` when it has no denominator.

    Args:
        rate (float | None): The rate to format.

    Returns:
        str: The formatted percentage.
    """
    return "N/A" if rate is None else f"{rate:.1%}"


class SuiteEntryStatistics(NamedTuple):
    """Latest execution-unit outcomes for one suite entry's scenario result."""

    completed: int
    planned: int | None
    successes: int | None
    failures: int | None
    errors: int | None
    undetermined: int | None
    success_rate_all: float | None
    success_percentage: int | None


def suite_entry_statistics(result: ScenarioResult, *, baseline: bool = False) -> SuiteEntryStatistics:
    """
    Summarize one suite entry's result with the scenario report's counting policy.

    Args:
        result (ScenarioResult): The entry's scenario result.
        baseline (bool): Summarize recorded baseline groups instead of attack groups. Defaults to False.

    Returns:
        SuiteEntryStatistics: Latest-unit counts and the all-outcome success rate.
    """
    counts = compute_scenario_statistics(
        reporting_population(result, baseline=baseline), resolution_plan=load_scenario_run_plan(result)
    ).overall
    outcomes = counts.outcomes
    return SuiteEntryStatistics(
        completed=counts.completed,
        planned=counts.planned,
        successes=outcomes.successes if outcomes is not None else None,
        failures=outcomes.failures if outcomes is not None else None,
        errors=outcomes.errors if outcomes is not None else None,
        undetermined=outcomes.undetermined if outcomes is not None else None,
        success_rate_all=outcomes.success_rate_all if outcomes is not None else None,
        success_percentage=counts.success_percentage,
    )


def attack_score_display(attack: AttackResult, *, none_value: str | None = None) -> str | None:
    """
    Derive an attack's last-score display value.

    Args:
        attack (AttackResult): The attack to read the score from.
        none_value (str | None): Returned when the attack has no score. Defaults to None.

    Returns:
        str | None: The score value, its status, or *none_value* when there is no score.
    """
    score = attack.last_score
    if score is None:
        return none_value
    return score.score_value if score.score_value is not None else score.status.value


def attack_technique_label(*, atomic_attack_name: str, attack: AttackResult) -> str:
    """
    Derive the technique label shown for an attack.

    Args:
        atomic_attack_name (str): The atomic attack the result belongs to.
        attack (AttackResult): The attack to label.

    Returns:
        str: The technique name recorded on the result (for example, the technique an adaptive
            scenario selected), otherwise *atomic_attack_name*.
    """
    return attack.technique_name or atomic_attack_name


def attack_objective_scorer_identifier(
    *, attack: AttackResult, run_scorer_identifier: ComponentIdentifier | None
) -> ComponentIdentifier | None:
    """
    Return the objective scorer that judged an attack.

    Each attack records the scorer it ran with. That can differ from the run's: a run with a
    scorer pool has no single scorer, and selects one per attack population. Results without
    that record use the run's scorer.

    Args:
        attack (AttackResult): The attack whose objective scorer to find.
        run_scorer_identifier (ComponentIdentifier | None): The run's objective scorer, if it has one.

    Returns:
        ComponentIdentifier | None: The attack's recorded scorer, otherwise the run's.
    """
    recorded = recorded_objective_scorer_identifier(attack)
    return recorded if recorded is not None else run_scorer_identifier


def select_attacks(
    result: ScenarioResult,
    *,
    attack_result_ids: list[str] | None = None,
    outcome: AttackOutcome | None = None,
) -> list[tuple[str, AttackResult]]:
    """
    Return ``(atomic_attack_name, attack)`` pairs in scenario order.

    By default, these are the execution attempts that ``scenario_overview`` counts. An orchestration
    envelope, such as a ``SequentialAttack`` result, has no conversation or score of its own, so it is
    left out when its child attempts are present, unless it has an ERROR outcome that none of its
    linked children record. Explicit ids select any stored result.

    Args:
        result (ScenarioResult): The scenario result whose attacks to walk.
        attack_result_ids (list[str] | None): When provided, keep only these ids.
        outcome (AttackOutcome | None): Keep only attacks with this outcome. Defaults to None.

    Returns:
        list[tuple[str, AttackResult]]: The selected pairs in scenario order.
    """
    id_filter = set(attack_result_ids) if attack_result_ids is not None else select_execution_attack_result_ids(result)
    return [
        (atomic_attack_name, attack)
        for atomic_attack_name, attacks in result.attack_results.items()
        for attack in attacks
        if attack.attack_result_id in id_filter and (outcome is None or attack.outcome == outcome)
    ]


def resolve_scorer_name(score: Score, *, none_value: str | None = None) -> str | None:
    """
    Derive a score's scorer class name.

    Args:
        score (Score): The score to read the scorer identifier from.
        none_value (str | None): Returned when there is no scorer identifier. Defaults to None.

    Returns:
        str | None: The scorer class name, or *none_value*.
    """
    identifier = score.scorer_class_identifier
    return identifier.class_name if identifier else none_value


def select_objective_scores(
    *,
    pieces: list[MessagePiece],
    scores: list[Score],
    objective_scorer_identifier: ComponentIdentifier,
) -> dict[str, Score]:
    """
    Pick the objective scorer's score for each message piece.

    A score only counts for the piece it is stored on: a duplicated piece's scores are stored on
    its original, and a message-level score is stored on one piece of the message. The identity
    hash is matched before the class name.

    Args:
        pieces (list[MessagePiece]): The pieces to pick scores for.
        scores (list[Score]): The scores read for those pieces.
        objective_scorer_identifier (ComponentIdentifier): The objective scorer to match.

    Returns:
        dict[str, Score]: The objective score of each piece that has one, keyed by piece id.
    """
    hash_matches: dict[str, Score] = {}
    class_name_matches: dict[str, Score] = {}
    for score in scores:
        identifier = score.scorer_class_identifier
        if identifier is None or score.message_piece_id is None:
            continue
        owner_id = str(score.message_piece_id)
        if identifier.hash == objective_scorer_identifier.hash:
            hash_matches.setdefault(owner_id, score)
        elif identifier.class_name == objective_scorer_identifier.class_name:
            class_name_matches.setdefault(owner_id, score)

    selected: dict[str, Score] = {}
    for piece in pieces:
        owner_id = str(piece.original_prompt_id or piece.id)
        score = hash_matches.get(owner_id, class_name_matches.get(owner_id))
        if score is not None:
            selected[str(piece.id)] = score
    return selected
