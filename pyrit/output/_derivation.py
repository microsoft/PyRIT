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
    compute_objective_summaries,
    compute_scenario_statistics,
)
from pyrit.analytics.scenario_statistics import (
    ScenarioAttempt,
    ScenarioPlanLookup,
    combine_execution_counts,
    load_scenario_run_plan,
    objective_scorer_scope,
    recorded_objective_scorer_identifier,
    resolve_attack_result_attempt,
    select_execution_attack_result_ids,
)
from pyrit.models import AttackOutcome, ScenarioObjectiveScorerAttribution, ScenarioRunPlanGroupKind

if TYPE_CHECKING:
    from pyrit.models import (
        AttackResult,
        ComponentIdentifier,
        MessagePiece,
        OutcomeStatistics,
        ScenarioExecutionUnit,
        ScenarioObjectiveScorerScope,
        ScenarioObjectiveScorerStatistics,
        ScenarioProducerCounts,
        ScenarioProgressCounts,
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


class ObjectiveTrialOverview(NamedTuple):
    """Objective-level results for a run that sends each objective more than once."""

    #: Objectives, each counted once per technique configuration however many trials it had.
    objectives: int
    #: Objectives with at least one successful trial.
    successes: int
    #: ``successes`` as a truncated 0-100 percentage of ``objectives``.
    success_rate: int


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
    technique_count: int = 0
    objective_count: int = 0
    #: Objective-level results when the run planned more than one trial per objective, otherwise None.
    #: The other counts and rates are per trial.
    objective_trials: ObjectiveTrialOverview | None = None


def objective_trial_overview(result: ScenarioResult) -> ObjectiveTrialOverview | None:
    """
    Summarize a repeated-trial run per objective, using ``pyrit.analytics.compute_objective_summaries``.

    An objective counts once per technique configuration and succeeds if any of its trials succeeds.
    Baseline groups are left out, as they are from the attack statistics beside these results.

    Args:
        result (ScenarioResult): The scenario result to summarize.

    Returns:
        ObjectiveTrialOverview | None: The objective-level results, or None when the saved plan
            has no repeated trials.
    """
    plan = load_scenario_run_plan(result)
    if plan is None:
        return None
    baseline_ids = {group.id for group in plan.atomic_groups if group.kind == ScenarioRunPlanGroupKind.BASELINE}
    if not any(group.trial_index is not None for group in plan.atomic_groups if group.id not in baseline_ids):
        return None
    plan_lookup = ScenarioPlanLookup.from_plan(plan=plan)
    attempts_by_unit: dict[ScenarioExecutionUnit, list[ScenarioAttempt]] = {}
    for atomic_attack_name, attack_results in result.attack_results.items():
        for attack_result in attack_results:
            attempt = resolve_attack_result_attempt(
                atomic_attack_name=atomic_attack_name,
                attack_result=attack_result,
                plan_lookup=plan_lookup,
            )
            attempts_by_unit.setdefault(attempt.unit, []).append(attempt)
    summaries = [
        summary
        for summary in compute_objective_summaries(plan=plan, attempts_by_unit=attempts_by_unit)
        if not any(trial.atomic_group_id in baseline_ids for trial in summary.trials)
    ]
    if not summaries:
        return None
    successes = sum(1 for summary in summaries if summary.outcome == AttackOutcome.SUCCESS)
    return ObjectiveTrialOverview(
        objectives=len(summaries),
        successes=successes,
        success_rate=successes * 100 // len(summaries),
    )


def scenario_overview(result: ScenarioResult) -> ScenarioOverview:
    """
    Summarize a scenario result for the reports, using ``pyrit.analytics.compute_scenario_statistics``.

    ``objective_executions`` (one objective run with one attack configuration) is the success-rate
    denominator; ``attempts`` counts execution attempts, retries included, without
    duplicate orchestration envelopes. With repeated trials each trial is one execution, and
    ``objective_trials`` holds the objective-level results.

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
    counts = statistics.attack_counts if statistics.attack_counts is not None else statistics.overall
    return ScenarioOverview(
        objective_executions=counts.completed,
        attempts=statistics.attack_attempts,
        success_rate=counts.success_percentage,
        groups=groups,
        outcomes=counts.outcomes,
        producer_counts=counts.producer_counts,
        objective_scorers=tuple(statistics.attack_objective_scorers),
        objective_scorer_scope=objective_scorer_scope(statistics.attack_objective_scorers),
        baseline=(_suite_entry_counts(statistics.baseline_counts) if statistics.baseline_counts is not None else None),
        technique_count=statistics.attack_technique_count,
        objective_count=statistics.attack_objective_count,
        objective_trials=objective_trial_overview(result),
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


def suite_entry_statistics(result: ScenarioResult) -> SuiteEntryStatistics:
    """
    Summarize one suite entry's result with the scenario report's counting policy.

    Args:
        result (ScenarioResult): The entry's scenario result.

    Returns:
        SuiteEntryStatistics: Latest-unit counts and the all-outcome success rate.
    """
    return suite_entry_populations(result)[0]


def suite_entry_populations(result: ScenarioResult) -> tuple[SuiteEntryStatistics, SuiteEntryStatistics | None]:
    """
    Adapt one analytics result to the suite entry's attack and optional baseline summaries.

    Args:
        result (ScenarioResult): The entry's scenario result.

    Returns:
        tuple[SuiteEntryStatistics, SuiteEntryStatistics | None]: Attack counts and explicit baseline counts.
    """
    statistics = compute_scenario_statistics(result)
    return (
        _suite_entry_counts(statistics.attack_counts if statistics.attack_counts is not None else statistics.overall),
        _suite_entry_counts(statistics.baseline_counts) if statistics.baseline_counts is not None else None,
    )


def _suite_entry_counts(counts: ScenarioProgressCounts) -> SuiteEntryStatistics:
    """
    Adapt canonical analytics counts to the suite report's fields.

    Returns:
        SuiteEntryStatistics: Latest-unit counts and rates without changing their population.
    """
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
