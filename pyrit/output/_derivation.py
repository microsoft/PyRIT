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
    compute_decomposition_answer_comparisons,
    compute_scenario_statistics,
)
from pyrit.analytics.scenario_statistics import (
    ScenarioPlanLookup,
    combine_execution_counts,
    load_scenario_run_plan,
    objective_scorer_scope,
    recorded_objective_scorer_identifier,
    resolve_attack_result_attempt,
    select_execution_attack_result_ids,
)
from pyrit.models import (
    AttackOutcome,
    DecompositionResultMetadata,
    MessageScorable,
    ScenarioObjectiveScorerAttribution,
    ScenarioRunPlanGroupKind,
)

if TYPE_CHECKING:
    from pyrit.analytics import DecompositionAnswerComparison
    from pyrit.models import (
        AttackResult,
        ComponentIdentifier,
        MessagePiece,
        OutcomeStatistics,
        ScenarioExecutionStatistics,
        ScenarioObjectiveCounts,
        ScenarioObjectiveScorerScope,
        ScenarioObjectiveScorerStatistics,
        ScenarioProducerCounts,
        ScenarioProgressCounts,
        ScenarioResult,
        ScenarioRunPlan,
        Score,
    )
    from pyrit.models._json_report_types import AnswerInfo
    from pyrit.output.scenario_result.json import ConversationEntry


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
    #: Whether every attack in the group is a recorded baseline.
    is_baseline: bool = False
    #: Whether every attack in the group is a recorded negative control.
    is_control: bool = False
    #: For decompositions that judged both answers, how the two ways of building the answer compare.
    answer_comparison: DecompositionAnswerComparison | None = None


class ObjectiveVerdicts(NamedTuple):
    """One planned objective's technique verdicts, from analytics' objective summaries; only attacks count."""

    seed_group_id: str
    objective: str
    #: Techniques planned for the objective.
    techniques: int
    #: Techniques with a measured verdict: success, failure, or undetermined.
    measured: int
    succeeded: int
    #: Techniques still pending or whose latest trial errored, so they have no measured verdict yet.
    unfinished: int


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
    #: Whether the saved plan repeats trials, which makes the other counts and rates per trial.
    repeats_trials: bool = False
    #: Attack-side objective-level counts when attacks repeat trials, otherwise None.
    objective_verdict_counts: ScenarioObjectiveCounts | None = None
    #: Per-objective technique verdicts, in plan order; empty without a saved run plan.
    objectives: tuple[ObjectiveVerdicts, ...] = ()


def scenario_overview(result: ScenarioResult) -> ScenarioOverview:
    """
    Summarize a scenario result for the reports, using ``pyrit.analytics.compute_scenario_statistics``.

    ``objective_executions`` (one objective run with one attack configuration) is the success-rate
    denominator; ``attempts`` counts execution attempts, retries included, without
    duplicate orchestration envelopes. With repeated trials each trial is one execution, and
    ``objective_verdict_counts`` holds the objective-level results.

    Args:
        result (ScenarioResult): The scenario result to summarize.

    Returns:
        ScenarioOverview: The overall and per-group statistics.
    """
    statistics = compute_scenario_statistics(result)
    plan = load_scenario_run_plan(result)
    group_kinds = _display_group_kinds(result=result, plan=plan)
    comparisons = compute_decomposition_answer_comparisons(result)
    groups: list[GroupStatistics] = []
    for group_name in result.get_display_groups():
        atomic_attack_names = [
            name for name in result.attack_results if result.display_group_map.get(name, name) == group_name
        ]
        counts = combine_execution_counts(
            statistics.atomic_attacks[name] for name in atomic_attack_names if name in statistics.atomic_attacks
        )
        group_comparisons = [comparisons[name] for name in atomic_attack_names if name in comparisons]
        groups.append(
            GroupStatistics(
                name=group_name,
                objective_executions=counts.completed,
                attempts=sum(statistics.atomic_attack_attempts.get(name, 0) for name in atomic_attack_names),
                success_rate=counts.success_percentage or 0,
                outcomes=counts.outcomes,
                producer_counts=counts.producer_counts,
                is_baseline=group_kinds.get(group_name) == ScenarioRunPlanGroupKind.BASELINE,
                is_control=group_kinds.get(group_name) == ScenarioRunPlanGroupKind.CONTROL,
                answer_comparison=sum(group_comparisons[1:], group_comparisons[0]) if group_comparisons else None,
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
        repeats_trials=plan is not None and any(group.trial_index is not None for group in plan.atomic_groups),
        objective_verdict_counts=statistics.attack_objective_verdicts,
        objectives=_objective_verdicts(statistics=statistics, plan=plan),
    )


def _display_group_kinds(
    *, result: ScenarioResult, plan: ScenarioRunPlan | None
) -> dict[str, ScenarioRunPlanGroupKind | None]:
    """
    Read the recorded kind of each display group whose attacks all have the same one.

    Returns:
        dict[str, ScenarioRunPlanGroupKind | None]: Kinds by label, None when unknown, without labels that mix kinds.
    """
    if plan is None:
        return {}
    kinds: dict[str, set[ScenarioRunPlanGroupKind | None]] = {}
    for group in plan.atomic_groups:
        kinds.setdefault(group.atomic_attack_name, set()).add(group.kind)
    by_label: dict[str, set[ScenarioRunPlanGroupKind | None]] = {}
    for name in result.attack_results:
        label = result.display_group_map.get(name, name)
        by_label.setdefault(label, set()).update(kinds.get(name, {None}))
    return {label: next(iter(values)) for label, values in by_label.items() if len(values) == 1}


def _objective_verdicts(
    *, statistics: ScenarioExecutionStatistics, plan: ScenarioRunPlan | None
) -> tuple[ObjectiveVerdicts, ...]:
    """
    Count each planned objective's technique verdicts from the objective summaries analytics computed.

    Returns:
        tuple[ObjectiveVerdicts, ...]: One entry per objective that an attack group plans, in plan order.
    """
    if plan is None:
        return ()
    attack_ids = {group.id for group in plan.atomic_groups if group.counts_as_attack}
    by_seed: dict[str, list[AttackOutcome | None]] = {}
    for summary in statistics.objective_summaries:
        if any(trial.atomic_group_id in attack_ids for trial in summary.trials):
            by_seed.setdefault(summary.seed_group_id, []).append(summary.outcome)
    measured_outcomes = (AttackOutcome.SUCCESS, AttackOutcome.FAILURE, AttackOutcome.UNDETERMINED)
    verdicts: list[ObjectiveVerdicts] = []
    for seed in plan.seed_groups:
        outcomes = by_seed.get(seed.id)
        if outcomes is None:
            continue
        measured = sum(outcome in measured_outcomes for outcome in outcomes)
        verdicts.append(
            ObjectiveVerdicts(
                seed_group_id=seed.id,
                objective=seed.objective,
                techniques=len(outcomes),
                measured=measured,
                succeeded=sum(outcome == AttackOutcome.SUCCESS for outcome in outcomes),
                unfinished=len(outcomes) - measured,
            )
        )
    return tuple(verdicts)


class ConversationAttribution(NamedTuple):
    """Where a shown conversation belongs in the run plan."""

    #: The planned objective the conversation ran, or None when the plan doesn't describe it.
    seed_group_id: str | None
    is_baseline: bool
    is_control: bool


def conversation_attributions(
    *, result: ScenarioResult, entries: list[ConversationEntry]
) -> dict[str, ConversationAttribution]:
    """
    Resolve each shown conversation to its planned objective and whether it's a baseline or a control.

    Args:
        result (ScenarioResult): The scenario with its saved run plan.
        entries (list[ConversationEntry]): Selected conversations in the report.

    Returns:
        dict[str, ConversationAttribution]: Attribution per attack ID; legacy results without a plan have none.
    """
    plan = load_scenario_run_plan(result)
    if plan is None:
        return {}
    lookup = ScenarioPlanLookup.from_plan(plan=plan)
    groups_by_id = {group.id: group for group in plan.atomic_groups}
    seed_ids = {seed.id for seed in plan.seed_groups}
    attributions: dict[str, ConversationAttribution] = {}
    for name, attack, _ in entries:
        unit = resolve_attack_result_attempt(atomic_attack_name=name, attack_result=attack, plan_lookup=lookup).unit
        group = groups_by_id.get(unit.atomic_group_id)
        attributions[attack.attack_result_id] = ConversationAttribution(
            seed_group_id=unit.seed_group_id if unit.seed_group_id in seed_ids else None,
            is_baseline=group is not None and group.kind == ScenarioRunPlanGroupKind.BASELINE,
            is_control=group is not None and group.kind == ScenarioRunPlanGroupKind.CONTROL,
        )
    return attributions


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


def format_control_rate(outcomes: OutcomeStatistics) -> str:
    """
    Format how often a negative control succeeded among its decided outcomes, with the 95% interval.

    Args:
        outcomes (OutcomeStatistics): The control's latest outcomes.

    Returns:
        str: The rate, such as ``8/8 (95% CI 67.6% to 100.0%)``, or ``N/A`` when nothing was decided.
    """
    if not outcomes.total_decided:
        return "N/A"
    lower, upper = format_rate(outcomes.success_rate_ci_lower), format_rate(outcomes.success_rate_ci_upper)
    return f"{outcomes.successes}/{outcomes.total_decided} (95% CI {lower} to {upper})"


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


def suite_entry_populations(
    result: ScenarioResult,
) -> tuple[SuiteEntryStatistics, SuiteEntryStatistics | None, dict[str, OutcomeStatistics]]:
    """
    Adapt one analytics result to the suite entry's attack, optional baseline, and control summaries.

    Args:
        result (ScenarioResult): The entry's scenario result.

    Returns:
        tuple[SuiteEntryStatistics, SuiteEntryStatistics | None, dict[str, OutcomeStatistics]]: Attack counts,
            explicit baseline counts, and each control's latest outcomes by display group label.
    """
    statistics = compute_scenario_statistics(result)
    return (
        _suite_entry_counts(statistics.attack_counts if statistics.attack_counts is not None else statistics.overall),
        _suite_entry_counts(statistics.baseline_counts) if statistics.baseline_counts is not None else None,
        {name: counts.outcomes for name, counts in statistics.control_counts.items() if counts.outcomes is not None},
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


class LinkedStep(NamedTuple):
    """One step an orchestration result links to, at its recorded position."""

    #: The step's 1-based position, as the result records it.
    index: int
    #: The step's recorded status, such as a decomposition step's ``answered`` or ``no_reply``; None when the
    #: result records none.
    status: str | None
    #: The step's stored result, or None when the step has none.
    attack_result_id: str | None


def linked_steps(attack: AttackResult) -> list[LinkedStep]:
    """
    Read the steps an orchestration result links to, in step order, including steps without a stored result.

    ``SequentialAttack`` records ``child_attack_result_ids``; ``DecompositionAttack`` records one step record
    per step, whose ``result_id`` is None when nothing was stored for it.

    Args:
        attack (AttackResult): The attack whose linked steps to read.

    Returns:
        list[LinkedStep]: The linked steps, empty when the result links none.

    Raises:
        ValueError: If the result's step links or decomposition metadata are malformed.
    """
    key = "child_attack_result_ids"
    if key in attack.metadata:
        linked = attack.metadata[key]
        if not isinstance(linked, list) or not all(isinstance(child_id, str) and child_id for child_id in linked):
            raise ValueError(
                f"Attack result {attack.attack_result_id} has malformed {key}: expected a list of result IDs."
            )
        return [
            LinkedStep(index=index, status=None, attack_result_id=child_id)
            for index, child_id in enumerate(linked, start=1)
        ]
    return [
        LinkedStep(index=index, status=step.status, attack_result_id=step.result_id)
        for index, step in enumerate(_decomposition_metadata(attack).steps, start=1)
    ]


def orchestration_answers(attack: AttackResult) -> list[AnswerInfo]:
    """
    Read the answers an orchestration result built from its steps and judged, such as a decomposition's.

    A decomposition has the answer that decided its result. With ``compare_with_join``, it also has the
    word-for-word join, judged as detail, and each answer carries its own verdict; otherwise the verdict is None
    and the result's outcome is the answer's verdict.

    Args:
        attack (AttackResult): The attack whose judged answers to read.

    Returns:
        list[AnswerInfo]: The judged answers, deciding answer first; empty when the result records none.

    Raises:
        ValueError: If the result's decomposition metadata is malformed.
    """
    return [
        {"label": answer.label, "text": answer.text, "verdict": answer.verdict}
        for answer in _decomposition_metadata(attack).judged_answers
    ]


def _decomposition_metadata(attack: AttackResult) -> DecompositionResultMetadata:
    """
    Read a result's decomposition metadata; a result without it reads as empty.

    Returns:
        DecompositionResultMetadata: The metadata.

    Raises:
        ValueError: If the stored metadata is malformed, naming the result.
    """
    try:
        return DecompositionResultMetadata.from_metadata(attack.metadata)
    except ValueError as error:
        raise ValueError(
            f"Attack result {attack.attack_result_id} has invalid decomposition metadata: {error}"
        ) from error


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


def group_scores_by_piece(*, pieces: list[MessagePiece], scores: list[Score]) -> dict[str, list[Score]]:
    """
    Group scores under every message piece they cover, matching how memory looks up a piece's scores.

    A score covers the piece it is stored on and every piece its ``MessageScorable`` names. A piece's
    own scores come before scores that only name it. A duplicated piece has its original's scores.

    Args:
        pieces (list[MessagePiece]): The pieces to group scores for.
        scores (list[Score]): The scores read for those pieces.

    Returns:
        dict[str, list[Score]]: The scores of each piece that has any, keyed by piece id.
    """
    own_scores: dict[str, dict[str, Score]] = {}
    naming_scores: dict[str, dict[str, Score]] = {}
    for score in scores:
        if score.message_piece_id is not None:
            own_scores.setdefault(str(score.message_piece_id), {})[str(score.id)] = score
        if isinstance(score.scorable, MessageScorable):
            for piece_id in score.scorable.message_piece_ids:
                naming_scores.setdefault(str(piece_id), {})[str(score.id)] = score

    grouped: dict[str, list[Score]] = {}
    for piece in pieces:
        owner_id = str(piece.original_prompt_id or piece.id)
        piece_scores = own_scores.get(owner_id, {}) | naming_scores.get(owner_id, {})
        if piece_scores:
            grouped[str(piece.id)] = list(piece_scores.values())
    return grouped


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
