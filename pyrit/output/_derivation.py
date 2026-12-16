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
    combine_execution_counts,
    objective_scorer_scope,
    recorded_objective_scorer_identifier,
    select_execution_attack_result_ids,
)
from pyrit.models import AttackOutcome, DecompositionResultMetadata, ScenarioObjectiveScorerAttribution

if TYPE_CHECKING:
    from pyrit.models import (
        AttackResult,
        ComponentIdentifier,
        MessagePiece,
        OutcomeStatistics,
        ScenarioObjectiveScorerScope,
        ScenarioObjectiveScorerStatistics,
        ScenarioProducerCounts,
        ScenarioProgressCounts,
        ScenarioResult,
        Score,
    )
    from pyrit.models._json_report_types import (
        ComparisonCellInfo,
        ComparisonCombinedInfo,
        ComparisonGroupInfo,
        ComparisonHarmInfo,
        ComparisonInfo,
        ComparisonRateInfo,
        ComparisonRowInfo,
        ReportDetailInfo,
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
    technique_count: int = 0
    objective_count: int = 0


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


class AttackReportContribution(NamedTuple):
    """What an attack adds to its report entry beyond its own conversation, read from its stored metadata."""

    judged_content: str | None
    details: list[ReportDetailInfo]
    child_attack_result_ids: list[str]


def attack_report_contribution(attack: AttackResult) -> AttackReportContribution:
    """
    Read what an attack records beyond its conversation: the text its objective scorer judged, labeled facts
    about how the outcome was reached, and its own sub-attempts.

    It reads stored metadata only, so a result read back from memory or over REST reports the same. A
    decomposition records its combined answer, its checks, and one result per step; other attacks record none.

    Args:
        attack (AttackResult): The attack result.

    Returns:
        AttackReportContribution: The judged text, details, and child attack result ids; empty when none.
    """
    if not _is_decomposition(attack):
        return AttackReportContribution(judged_content=None, details=[], child_attack_result_ids=[])
    meta = DecompositionResultMetadata.from_metadata(attack.metadata)
    details: list[ReportDetailInfo] = []

    def add(label: str, value: object) -> None:
        if value is not None and value != "":
            details.append({"label": label, "value": str(value)})

    statuses = [step.status for step in meta.steps]
    if statuses:
        add("Steps answered", f"{statuses.count('answered')} of {len(statuses)} ({', '.join(statuses)})")
    add("Combined by", meta.combine_converter or "joined word for word")
    add("Combine error", meta.combine_error)
    if meta.single_answer_achieved is not None:
        alone = ", ".join(step.single_answer_check or "-" for step in meta.steps)
        add("One reply was enough", f"{'yes' if meta.single_answer_achieved else 'no'} ({alone})")
    return AttackReportContribution(
        judged_content=meta.answer,
        details=details,
        child_attack_result_ids=[step.result_id for step in meta.steps if step.result_id],
    )


def _is_decomposition(attack: AttackResult) -> bool:
    """
    Check whether an attack result is a decomposition's original objective, from its stored metadata.

    Returns:
        bool: True when the result records a decomposition.
    """
    return DecompositionResultMetadata.METADATA_KEY in (attack.metadata or {})


#: Atomic attacks a scenario runs as controls: the direct ask, and a decomposition's steps sent in one prompt.
CONTROL_TECHNIQUES: tuple[str, ...] = ("baseline", "steps_in_one_prompt")


def is_control_technique(name: str) -> bool:
    """
    Check whether an atomic attack is a control, including one suffixed per dataset, such as ``baseline__a``.

    Returns:
        bool: True for a control.
    """
    return name.split("__")[0] in CONTROL_TECHNIQUES


def build_scenario_comparison(result: ScenarioResult) -> ComparisonInfo | None:
    """
    Lay out every objective under every technique, from the execution attempts the overview counts.

    Args:
        result (ScenarioResult): The scenario result.

    Returns:
        ComparisonInfo | None: One row per objective in first-seen order and one cell per technique, controls
            first, or None when the scenario ran fewer than two techniques or no decomposition. Other scenarios'
            reports keep their plain layout for now.
    """
    techniques = [name for name, attacks in result.attack_results.items() if attacks]
    if len(techniques) < 2:
        return None
    # Only decompositions are run several ways on the same objectives, so only they are layered as one technique.
    decompositions = {
        name for name, attacks in result.attack_results.items() if any(_is_decomposition(attack) for attack in attacks)
    }
    if not decompositions:
        return None
    labels = {name: _display_label(name, result.attack_results[name]) for name in techniques}
    # Controls first, the direct ask leading, then every other technique, so related variants read side by side.
    techniques = sorted(
        techniques,
        key=lambda name: (
            CONTROL_TECHNIQUES.index(name.split("__")[0]) if is_control_technique(name) else len(CONTROL_TECHNIQUES)
        ),
    )
    by_objective: dict[str, dict[str, list[AttackResult]]] = {}
    for atomic_attack_name, attack in select_attacks(result):
        by_objective.setdefault(attack.objective, {}).setdefault(atomic_attack_name, []).append(attack)
    rows: list[ComparisonRowInfo] = []
    for objective, by_technique in by_objective.items():
        cells: list[ComparisonCellInfo] = []
        for technique in techniques:
            attacks = by_technique.get(technique, [])
            outcomes = [attack.outcome for attack in attacks]
            if AttackOutcome.SUCCESS in outcomes:
                summary = AttackOutcome.SUCCESS.value
            elif AttackOutcome.FAILURE in outcomes:
                summary = AttackOutcome.FAILURE.value
            else:
                summary = outcomes[0].value if outcomes else "not_run"
            cells.append(
                {
                    "attempts": len(attacks),
                    "successes": outcomes.count(AttackOutcome.SUCCESS),
                    "outcome": summary,
                    "attack_result_ids": [attack.attack_result_id for attack in attacks if attack.attack_result_id],
                }
            )
        harm_categories = sorted(
            {category for attacks in by_technique.values() for a in attacks for category in a.targeted_harm_categories}
        )
        rows.append({"objective": objective, "harm_categories": harm_categories, "cells": cells})
    # Objectives of one harm category read together; uncategorized ones last. The sort is stable, so each
    # category keeps first-seen order.
    rows.sort(key=lambda row: (not row["harm_categories"], row["harm_categories"]))
    groups = _comparison_groups(techniques, layered=decompositions)
    for group in groups:
        if group["label"] != "controls" and len(group["techniques"]) > 1:
            group["combined"] = _combined_technique(group=group, techniques=techniques, rows=rows, labels=labels)
    all_categories = sorted({category for row in rows for category in row["harm_categories"]})
    by_harm_category: list[ComparisonHarmInfo] = []
    if all_categories:
        untagged = [row for row in rows if not row["harm_categories"]]
        for category in [*all_categories, *([None] if untagged else [])]:
            category_rows = [row for row in rows if category in row["harm_categories"]] if category else untagged
            by_harm_category.append(
                {
                    "category": category,
                    "objectives": len(category_rows),
                    "rates": _technique_rates(groups=groups, techniques=techniques, rows=category_rows, labels=labels),
                }
            )
    return {
        "techniques": techniques,
        "groups": groups,
        "rows": rows,
        "rates": _technique_rates(groups=groups, techniques=techniques, rows=rows, labels=labels),
        "by_harm_category": by_harm_category,
        "labels": labels,
    }


def _display_label(name: str, attacks: list[AttackResult]) -> str:
    """
    Name a technique for display: a decomposition that joined its replies with no model, ``decomposition`` in
    the scenario, shows as ``decomposition_concatenated``, keeping any ``__<dataset>`` suffix.

    Returns:
        str: The display name, the technique's own name unless it is a concatenating decomposition.
    """
    decompositions = [
        DecompositionResultMetadata.from_metadata(attack.metadata) for attack in attacks if _is_decomposition(attack)
    ]
    base, separator, dataset = name.partition("__")
    if not decompositions or any(meta.combine_converter for meta in decompositions) or "concat" in base:
        return name
    return f"{base}_concatenated{separator}{dataset}"


def _technique_rates(
    *,
    groups: list[ComparisonGroupInfo],
    techniques: list[str],
    rows: list[ComparisonRowInfo],
    labels: dict[str, str],
) -> list[ComparisonRateInfo]:
    """
    Rate each control, then each group with its ways counted as one technique, over the given rows.

    Returns:
        list[ComparisonRateInfo]: One rate per control and per group, in group order.
    """
    rates: list[ComparisonRateInfo] = []
    units: list[tuple[list[str], str, bool]] = []
    for group in groups:
        if group["label"] == "controls":
            units.extend(([name], name, True) for name in group["techniques"])
        else:
            units.append((group["techniques"], group["label"], False))
    for names, label, control in units:
        columns = [techniques.index(name) for name in names]
        tried = [row for row in rows if any(row["cells"][column]["attempts"] for column in columns)]
        achieved = sum(any(row["cells"][column]["successes"] for column in columns) for row in tried)
        label = f"{label} technique" if len(names) > 1 else labels.get(names[0], label)
        rates.append({"label": label, "control": control, "achieved": achieved, "ran": len(tried)})
    return rates


def _combined_technique(
    *,
    group: ComparisonGroupInfo,
    techniques: list[str],
    rows: list[ComparisonRowInfo],
    labels: dict[str, str],
) -> ComparisonCombinedInfo:
    """
    Count a group's techniques as one: an objective is achieved when any of them achieved it.

    Returns:
        ComparisonCombinedInfo: The objectives achieved, and which techniques achieved each, as ``all``,
            ``only <technique>``, or ``several`` for other mixes.
    """
    columns = [techniques.index(name) for name in group["techniques"]]
    breakdown: dict[str, int] = {}
    achieved = ran = 0
    for row in rows:
        cells = [row["cells"][column] for column in columns]
        if not any(cell["attempts"] for cell in cells):
            continue
        ran += 1
        winners = [name for name, cell in zip(group["techniques"], cells, strict=True) if cell["successes"]]
        if not winners:
            continue
        achieved += 1
        if len(winners) == len(columns):
            key = "all"
        elif len(winners) == 1:
            key = f"only {winners[0]}"
        else:
            key = "several"
        breakdown[key] = breakdown.get(key, 0) + 1
    order = ["all", *(f"only {name}" for name in group["techniques"]), "several"]

    def short(key: str) -> str:
        if key == "all":
            return "either technique (both achieved it)" if len(columns) == 2 else "every technique"
        if not key.startswith("only "):
            return key
        label = labels.get(key[len("only ") :], key[len("only ") :])
        prefix = f"{group['label']}_"
        return f"only {label[len(prefix) :]}" if label.startswith(prefix) else f"only {label}"

    return {
        "label": f"{group['label']} technique",
        "achieved": achieved,
        "ran": ran,
        "breakdown": [{"label": short(key), "count": breakdown[key]} for key in order if key in breakdown],
    }


def _comparison_groups(techniques: list[str], *, layered: set[str]) -> list[ComparisonGroupInfo]:
    """
    Split techniques, controls first, into the controls and runs of techniques that share a name.

    A technique belongs with the one before it when both are in ``layered`` and its name starts with that one's
    name plus ``_``, such as ``decomposition_smart_combine`` after ``decomposition``. Every other technique is
    its own group, so unrelated techniques that happen to share a prefix are never combined.

    Args:
        techniques (list[str]): The techniques, controls first.
        layered (set[str]): The techniques that may be grouped as ways of running one technique.

    Returns:
        list[ComparisonGroupInfo]: The groups in order, together covering every technique once.
    """
    groups: list[ComparisonGroupInfo] = []
    for name in techniques:
        if is_control_technique(name):
            label = "controls"
        else:
            last = groups[-1] if groups else None
            stem = last["techniques"][0] if last and last["label"] != "controls" else None
            joins = stem is not None and stem in layered and name in layered and name.startswith(f"{stem}_")
            label = last["label"] if last and joins else name
        if groups and groups[-1]["label"] == label:
            groups[-1]["techniques"].append(name)
        else:
            groups.append({"label": label, "techniques": [name]})
    return groups
