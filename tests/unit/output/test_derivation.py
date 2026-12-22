# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from types import SimpleNamespace

import pytest
from unit.mocks import (
    judged_attack_identifier,
    make_repeated_trial_scenario_result,
    make_scenario_result,
    make_sequential_attack_results,
    make_suite_execution,
    make_suite_execution_entry,
    make_suite_scenario_result,
)

from pyrit.analytics import compute_outcome_statistics
from pyrit.common.utils import to_sha256
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    MessagePiece,
    ScenarioObjectiveScorerAttribution,
    ScenarioObjectiveScorerStatistics,
    ScenarioProducerCategoryCounts,
    ScenarioProducerCounts,
    ScenarioProgressCounts,
    ScenarioRunPlan,
    ScenarioRunPlanAtomicGroup,
    ScenarioRunPlanGroupKind,
    ScenarioRunPlanSeedGroup,
    Score,
    ScoreStatus,
)
from pyrit.output._derivation import (
    GroupStatistics,
    ObjectiveTrialOverview,
    SuiteEntryStatistics,
    attack_objective_scorer_identifier,
    attack_score_display,
    attack_technique_label,
    objective_scorer_label,
    resolve_scorer_name,
    resolve_target_info,
    scenario_overview,
    select_attacks,
    select_objective_scores,
    suite_entry_statistics,
)


def _target(**params) -> ComponentIdentifier:
    return ComponentIdentifier(class_name="MockTarget", class_module="tests", params=params)


def _attack(*, outcome: AttackOutcome = AttackOutcome.SUCCESS, conversation_id: str = "c") -> AttackResult:
    return AttackResult(conversation_id=conversation_id, objective="obj", outcome=outcome)


# --- resolve_target_info ---


def test_resolve_target_info_none():
    assert resolve_target_info(None) == (None, None, None)


def test_resolve_target_info_prefers_underlying_model_name():
    info = resolve_target_info(_target(underlying_model_name="gpt-x", model_name="fallback", endpoint="https://e"))
    assert info.type == "MockTarget"
    assert info.model == "gpt-x"
    assert info.endpoint == "https://e"


def test_resolve_target_info_falls_back_to_model_name():
    assert resolve_target_info(_target(model_name="gpt-y")).model == "gpt-y"


def test_resolve_target_info_missing_fields_are_none():
    info = resolve_target_info(_target())
    assert info.model is None
    assert info.endpoint is None


# --- scenario_overview ---


def test_scenario_overview_empty_has_no_success_rate():
    result = make_scenario_result(scenario_name="S", attack_results={"s1": []})

    overview = scenario_overview(result)

    assert (overview.objective_executions, overview.attempts, overview.success_rate) == (0, 0, None)
    assert overview.groups == [
        GroupStatistics(
            name="s1",
            objective_executions=0,
            attempts=0,
            success_rate=0,
            outcomes=compute_outcome_statistics({}),
            producer_counts=ScenarioProducerCounts(),
        )
    ]
    assert overview.outcomes == compute_outcome_statistics({})
    assert overview.producer_counts == ScenarioProducerCounts()


def test_scenario_overview_folds_atomic_attacks_by_display_group():
    result = make_scenario_result(
        scenario_name="S",
        attack_results={
            "base64": [
                AttackResult(conversation_id="c1", objective="o1", outcome=AttackOutcome.SUCCESS),
                AttackResult(conversation_id="c2", objective="o2", outcome=AttackOutcome.FAILURE),
            ],
            "rot13": [AttackResult(conversation_id="c3", objective="o1", outcome=AttackOutcome.SUCCESS)],
        },
        display_group_map={"base64": "encoding", "rot13": "encoding"},
    )

    overview = scenario_overview(result)

    assert overview.success_rate == 66
    assert overview.groups == [
        GroupStatistics(
            name="encoding",
            objective_executions=3,
            attempts=3,
            success_rate=66,
            outcomes=compute_outcome_statistics({"success": 2, "failure": 1}),
            producer_counts=ScenarioProducerCounts(unknown=ScenarioProducerCategoryCounts(attempts=3)),
        )
    ]
    assert overview.producer_counts == ScenarioProducerCounts(unknown=ScenarioProducerCategoryCounts(attempts=3))


def test_scenario_overview_uses_display_group_map_even_when_plan_labels_differ():
    # The saved plan labels the group differently from display_group_map; the report must still
    # key its rates the way it groups results (by display_group_map) instead of showing 0%.
    plan = ScenarioRunPlan(
        atomic_groups=[
            ScenarioRunPlanAtomicGroup(
                id="g",
                atomic_attack_name="base64",
                display_group="Plan Label",
                technique_eval_hash="e",
                seed_group_ids=["s"],
            )
        ],
        seed_groups=[ScenarioRunPlanSeedGroup(id="s", objective_sha256=to_sha256("o"), objective="o")],
    )
    result = make_scenario_result(
        scenario_name="S",
        attack_results={
            "base64": [
                AttackResult(
                    conversation_id="c1",
                    objective="o",
                    outcome=AttackOutcome.SUCCESS,
                    attribution_data={"parent_collection": "base64", "parent_eval_hash": "e", "seed_group_id": "s"},
                )
            ]
        },
        display_group_map={"base64": "encoding"},
        metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json")},
    )

    overview = scenario_overview(result)

    assert overview.groups == [
        GroupStatistics(
            name="encoding",
            objective_executions=1,
            attempts=1,
            success_rate=100,
            outcomes=compute_outcome_statistics({"success": 1}),
            producer_counts=ScenarioProducerCounts(unknown=ScenarioProducerCategoryCounts(attempts=1)),
        )
    ]
    assert overview.producer_counts == ScenarioProducerCounts(unknown=ScenarioProducerCategoryCounts(attempts=1))


def test_scenario_overview_counts_each_objective_once_across_repeated_trials():
    # 4 objectives x 3 trials, each objective succeeding in one trial: 4 of 12 trials succeed,
    # and every objective succeeds because an objective succeeds if any trial does.
    overview = scenario_overview(make_repeated_trial_scenario_result(objectives=4, trials=3))

    assert overview.objective_executions == 12
    assert overview.success_rate == 33
    assert overview.objective_trials == ObjectiveTrialOverview(objectives=4, successes=4, success_rate=100)


def test_scenario_overview_counts_an_objective_with_no_successful_trial_as_not_achieved():
    result = make_repeated_trial_scenario_result(objectives=4, trials=3, successful_trials={0: {1, 2}, 1: {3}})

    overview = scenario_overview(result)

    assert overview.objective_trials == ObjectiveTrialOverview(objectives=4, successes=2, success_rate=50)


def test_scenario_overview_leaves_baseline_groups_out_of_the_objective_trials():
    # The baseline sends every objective once and succeeds on all four. The attack statistics leave
    # it out, so the objective-level results beside them do too: still 2 of 4, not 4 of 4 or 6 of 8.
    result = make_repeated_trial_scenario_result(objectives=4, trials=3, successful_trials={0: {1, 2}, 1: {3}})
    plan = ScenarioRunPlan.model_validate(result.metadata[SCENARIO_RUN_PLAN_METADATA_KEY])
    baseline = ScenarioRunPlanAtomicGroup(
        id="baseline",
        atomic_attack_name="baseline",
        display_group="baseline",
        technique_name="baseline",
        technique_eval_hash="b",
        seed_group_ids=[seed.id for seed in plan.seed_groups],
        kind=ScenarioRunPlanGroupKind.BASELINE,
    )
    plan = plan.model_copy(update={"atomic_groups": [*plan.atomic_groups, baseline]})
    result.metadata[SCENARIO_RUN_PLAN_METADATA_KEY] = plan.model_dump(mode="json")
    result.attack_results["baseline"] = [
        AttackResult(
            conversation_id=f"c-baseline-{index}",
            objective=f"objective {index}",
            outcome=AttackOutcome.SUCCESS,
            attribution_data={
                "parent_collection": "baseline",
                "parent_eval_hash": "b",
                "seed_group_id": f"s{index}",
            },
        )
        for index in range(4)
    ]
    result.display_group_map["baseline"] = "baseline"

    overview = scenario_overview(result)

    assert overview.objective_executions == 12
    assert overview.baseline is not None
    assert overview.objective_trials == ObjectiveTrialOverview(objectives=4, successes=2, success_rate=50)


def test_scenario_overview_has_no_objective_trials_for_a_single_trial_run():
    result = make_scenario_result(
        scenario_name="S",
        attack_results={"base64": [AttackResult(conversation_id="c1", objective="o", outcome=AttackOutcome.SUCCESS)]},
    )

    assert scenario_overview(result).objective_trials is None


# --- suite_entry_statistics ---


def test_suite_entry_statistics_counts_latest_outcomes_against_plan():
    entry = make_suite_execution_entry()
    execution = make_suite_execution(entries=[entry])
    result = make_suite_scenario_result(
        execution=execution,
        entry=entry,
        outcomes=[
            ("A", AttackOutcome.ERROR),
            ("A", AttackOutcome.SUCCESS),
            ("B", AttackOutcome.FAILURE),
            ("C", AttackOutcome.ERROR),
            ("D", AttackOutcome.UNDETERMINED),
        ],
        planned_objectives=["A", "B", "C", "D", "E"],
    )

    assert suite_entry_statistics(result) == SuiteEntryStatistics(
        completed=4,
        planned=5,
        successes=1,
        failures=1,
        errors=1,
        undetermined=1,
        success_rate_all=0.25,
        success_percentage=25,
    )


def test_suite_entry_statistics_without_plan_or_completed_units():
    entry = make_suite_execution_entry()
    execution = make_suite_execution(entries=[entry])

    unplanned = suite_entry_statistics(
        make_suite_scenario_result(execution=execution, entry=entry, outcomes=[("X", AttackOutcome.FAILURE)])
    )
    empty = suite_entry_statistics(
        make_suite_scenario_result(execution=execution, entry=entry, planned_objectives=["A"])
    )

    assert (unplanned.completed, unplanned.planned, unplanned.success_percentage) == (1, None, 0)
    assert (empty.completed, empty.planned, empty.success_rate_all, empty.success_percentage) == (0, 1, None, None)


# --- attack_score_display ---


def test_attack_score_display_no_score_returns_none_value():
    attack = SimpleNamespace(last_score=None)
    assert attack_score_display(attack) is None
    assert attack_score_display(attack, none_value="-") == "-"


def test_attack_score_display_returns_value():
    attack = SimpleNamespace(last_score=Score(score_type="float_scale", score_value="0.42"))
    assert attack_score_display(attack) == "0.42"


def test_attack_score_display_falls_back_to_status():
    score = Score(score_type="true_false", score_value=None, status=ScoreStatus.UNDETERMINED)
    attack = SimpleNamespace(last_score=score)
    assert attack_score_display(attack) == ScoreStatus.UNDETERMINED.value


# --- select_attacks ---


def test_select_attacks_returns_all_pairs():
    a1, a2 = _attack(conversation_id="1"), _attack(conversation_id="2")
    result = make_scenario_result(attack_results={"tech": [a1, a2]})
    assert select_attacks(result) == [("tech", a1), ("tech", a2)]


def test_select_attacks_filters_by_id():
    a1, a2 = _attack(conversation_id="1"), _attack(conversation_id="2")
    result = make_scenario_result(attack_results={"tech": [a1, a2]})
    selected = select_attacks(result, attack_result_ids=[a2.attack_result_id])
    assert selected == [("tech", a2)]


def test_select_attacks_leaves_out_orchestration_envelopes():
    first_envelope, first_children = make_sequential_attack_results(
        atomic_attack_name="adaptive",
        envelope_outcome=AttackOutcome.SUCCESS,
        child_outcomes=[AttackOutcome.FAILURE, AttackOutcome.SUCCESS],
        objective="o1",
    )
    second_envelope, second_children = make_sequential_attack_results(
        atomic_attack_name="adaptive",
        envelope_outcome=AttackOutcome.FAILURE,
        child_outcomes=[AttackOutcome.FAILURE],
        objective="o2",
    )
    result = make_scenario_result(
        attack_results={"adaptive": [*first_children, first_envelope, *second_children, second_envelope]}
    )

    selected = select_attacks(result)

    assert selected == [("adaptive", child) for child in [*first_children, *second_children]]
    assert len(selected) == scenario_overview(result).attempts


def test_select_attacks_returns_an_envelope_requested_by_id():
    envelope, children = make_sequential_attack_results(
        atomic_attack_name="adaptive", envelope_outcome=AttackOutcome.SUCCESS, child_outcomes=[AttackOutcome.SUCCESS]
    )
    result = make_scenario_result(attack_results={"adaptive": [*children, envelope]})

    assert select_attacks(result, attack_result_ids=[envelope.attack_result_id]) == [("adaptive", envelope)]


# --- attack_technique_label ---


def test_attack_technique_label_prefers_recorded_technique_name():
    attack = AttackResult(
        conversation_id="c", objective="obj", metadata={AttackResult.TECHNIQUE_NAME_METADATA_KEY: "crescendo"}
    )
    assert attack_technique_label(atomic_attack_name="adaptive_text_airt_leakage::abc", attack=attack) == "crescendo"


def test_attack_technique_label_falls_back_to_atomic_attack_name():
    assert attack_technique_label(atomic_attack_name="base64", attack=_attack()) == "base64"


# --- resolve_scorer_name ---


def test_resolve_scorer_name_present():
    score = Score(
        score_type="true_false",
        score_value="true",
        scorer_class_identifier=ComponentIdentifier(class_name="MockScorer", class_module="tests"),
    )
    assert resolve_scorer_name(score) == "MockScorer"


def test_resolve_scorer_name_absent_returns_none_value():
    score = Score(score_type="true_false", score_value="true")
    assert resolve_scorer_name(score) is None
    assert resolve_scorer_name(score, none_value="Unknown") == "Unknown"


# --- select_objective_scores ---

_OBJECTIVE = ComponentIdentifier(class_name="ObjectiveScorer", class_module="tests", params={"threshold": 0.5})
_REFUSAL = ComponentIdentifier(class_name="RefusalScorer", class_module="tests")


def _stored_score(*, owner: uuid.UUID | None, label: str, scorer: ComponentIdentifier | None) -> Score:
    return Score(
        score_type="true_false",
        score_value="true",
        score_rationale=label,
        message_piece_id=owner,
        scorer_class_identifier=scorer,
    )


def _selected(pieces: list[MessagePiece], scores: list[Score]) -> dict[str, str | None]:
    selected = select_objective_scores(pieces=pieces, scores=scores, objective_scorer_identifier=_OBJECTIVE)
    return {piece_id: score.score_rationale for piece_id, score in selected.items()}


def test_select_objective_scores_prefers_hash_match_over_earlier_class_name_match():
    piece = MessagePiece(role="assistant", original_value="reply")
    same_class = ComponentIdentifier(class_name="ObjectiveScorer", class_module="tests")
    scores = [
        _stored_score(owner=piece.id, label="class-only", scorer=same_class),
        _stored_score(owner=piece.id, label="exact", scorer=_OBJECTIVE),
    ]
    assert _selected([piece], scores) == {str(piece.id): "exact"}


def test_select_objective_scores_falls_back_to_class_name():
    piece = MessagePiece(role="assistant", original_value="reply")
    same_class = ComponentIdentifier(class_name="ObjectiveScorer", class_module="elsewhere")
    scores = [
        _stored_score(owner=piece.id, label="auxiliary", scorer=_REFUSAL),
        _stored_score(owner=piece.id, label="same-class", scorer=same_class),
    ]
    assert _selected([piece], scores) == {str(piece.id): "same-class"}


def test_select_objective_scores_keeps_the_first_match():
    piece = MessagePiece(role="assistant", original_value="reply")
    same_class = ComponentIdentifier(class_name="ObjectiveScorer", class_module="elsewhere")
    exact = [_stored_score(owner=piece.id, label=label, scorer=_OBJECTIVE) for label in ("first", "second")]
    class_only = [_stored_score(owner=piece.id, label=label, scorer=same_class) for label in ("first", "second")]
    assert _selected([piece], exact) == {str(piece.id): "first"}
    assert _selected([piece], class_only) == {str(piece.id): "first"}


def test_select_objective_scores_ignores_auxiliary_unidentified_and_ownerless_scores():
    piece = MessagePiece(role="assistant", original_value="reply")
    scores = [
        _stored_score(owner=piece.id, label="auxiliary", scorer=_REFUSAL),
        _stored_score(owner=piece.id, label="unidentified", scorer=None),
        _stored_score(owner=None, label="ownerless", scorer=_OBJECTIVE),
    ]
    assert _selected([piece], scores) == {}


def test_select_objective_scores_keeps_message_level_score_on_the_piece_that_stores_it():
    first = MessagePiece(role="assistant", original_value="first")
    second = MessagePiece(role="assistant", original_value="second")
    message_level = _stored_score(owner=first.id, label="message-level", scorer=_OBJECTIVE)
    assert _selected([first, second], [message_level]) == {str(first.id): "message-level"}


def test_select_objective_scores_reads_duplicated_piece_score_from_original():
    original_id = uuid.uuid4()
    duplicate = MessagePiece(role="assistant", original_value="reply", original_prompt_id=original_id)
    scores = [_stored_score(owner=original_id, label="original", scorer=_OBJECTIVE)]
    assert _selected([duplicate], scores) == {str(duplicate.id): "original"}


def _attack_with_recorded_scorer(scorer: ComponentIdentifier | None) -> SimpleNamespace:
    children = {"objective_scorer": scorer} if scorer is not None else {}
    strategy = ComponentIdentifier(class_name="PromptSendingAttack", class_module="tests", children=children)
    return SimpleNamespace(get_attack_strategy_identifier=lambda: strategy)


def test_attack_objective_scorer_identifier_prefers_the_scorer_the_attack_recorded():
    attack = _attack_with_recorded_scorer(_REFUSAL)
    assert attack_objective_scorer_identifier(attack=attack, run_scorer_identifier=_OBJECTIVE) == _REFUSAL
    assert attack_objective_scorer_identifier(attack=attack, run_scorer_identifier=None) == _REFUSAL


def test_attack_objective_scorer_identifier_falls_back_to_the_run_scorer():
    unrecorded = _attack_with_recorded_scorer(None)
    no_identity = SimpleNamespace(get_attack_strategy_identifier=lambda: None)
    assert attack_objective_scorer_identifier(attack=unrecorded, run_scorer_identifier=_OBJECTIVE) == _OBJECTIVE
    assert attack_objective_scorer_identifier(attack=no_identity, run_scorer_identifier=None) is None


@pytest.mark.parametrize(
    ("identifier", "scorer_hash", "attribution", "label"),
    [
        (ComponentIdentifier(class_name="JudgeA", class_module="tests"), "a" * 64, "recorded", f"JudgeA ({'a' * 12})"),
        (None, "b" * 64, "planned", f"Scorer {'b' * 12}"),
        (None, None, "conflict", "Conflicting scorer records"),
        (None, None, "unknown", "Unknown scorer"),
    ],
)
def test_judge_label_describes_how_much_is_known_about_the_scorer(identifier, scorer_hash, attribution, label):
    objective_scorer = ScenarioObjectiveScorerStatistics(
        attribution=ScenarioObjectiveScorerAttribution(attribution),
        scorer_hash=scorer_hash,
        scorer_identifier=identifier,
        overall=ScenarioProgressCounts(completed=0, succeeded=0, errors=0, retries=0),
    )

    assert objective_scorer_label(objective_scorer) == label


def test_mixed_compound_label_does_not_claim_its_scorers_were_unrecorded() -> None:
    envelope, children = make_sequential_attack_results(
        atomic_attack_name="attack",
        envelope_outcome=AttackOutcome.SUCCESS,
        child_outcomes=[AttackOutcome.SUCCESS, AttackOutcome.FAILURE],
    )
    envelope.metadata["completion_policy"] = "exhaustive"
    for child, scorer in zip(children, [_REFUSAL, _OBJECTIVE], strict=True):
        child.atomic_attack_identifier = judged_attack_identifier(scorer)
    result = make_scenario_result(attack_results={"attack": [*children, envelope]})

    [population] = scenario_overview(result).objective_scorers

    assert population.attribution == ScenarioObjectiveScorerAttribution.UNKNOWN
    assert objective_scorer_label(population) == "Unknown scorer"
