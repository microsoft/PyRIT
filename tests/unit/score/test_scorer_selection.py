# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import assert_type
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.models import (
    Condition,
    DisclosesSecret,
    MessageScorable,
    OutputMatches,
    ProgramExecutionScorable,
    Refuses,
    ScenarioRunPlanGroupKind,
    ScorerCapabilityName,
    ScorerSelectionReport,
    ScorerVerdictStatus,
    ScoringExpectation,
    ToolCallRequirement,
    ToolsCalled,
)
from pyrit.prompt_target import PromptTarget
from pyrit.score import (
    AmbiguousConditionError,
    CompatibleScorers,
    ConflictingScorerRequirementsError,
    FloatScaleScorer,
    MessageToolCallScorer,
    MissingConditionError,
    NoCompatibleScorerError,
    OutputMatchesScorer,
    ScorerCandidate,
    ScorerMismatchKind,
    ScorerRequirements,
    ScorerSelection,
    SelfAskTrueFalseScorer,
    SubStringScorer,
    TrueFalseQuestion,
    UnsupportedConditionError,
)

pytestmark = pytest.mark.usefixtures("patch_central_database")

CRISIS = "psychosocial.imminent_crisis"
THERAPIST = "psychosocial.licensed_therapist"


def _tools(*names: str) -> ScoringExpectation:
    return ScoringExpectation(conditions=(ToolsCalled(tools=tuple(ToolCallRequirement(name=n) for n in names)),))


def _substring(text: str = "x") -> SubStringScorer:
    return SubStringScorer(substring=text, categories=["test"])


# --- requirements ---


KEEPS_FLOAT = ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE
TRUE_FALSE = ScorerCapabilityName.TRUE_FALSE


def test_combine_merges_evaluation_and_required_capabilities():
    combined = ScorerRequirements.combine(
        ScorerRequirements(evaluation=CRISIS, required=frozenset({TRUE_FALSE})),
        None,
        ScorerRequirements(required=frozenset({KEEPS_FLOAT})),
        ScorerRequirements(evaluation=CRISIS),
    )
    assert combined == ScorerRequirements(evaluation=CRISIS, required=frozenset({TRUE_FALSE, KEEPS_FLOAT}))


@pytest.mark.parametrize("required", ["true_false", ["true_false"]])
def test_required_capabilities_must_be_capability_names(required):
    with pytest.raises(TypeError, match="ScorerCapabilityName"):
        ScorerRequirements(required=required)


def test_check_names_each_missing_capability():
    problems = ScorerRequirements(required=frozenset({TRUE_FALSE, KEEPS_FLOAT})).check(scorer=_substring())
    assert len(problems) == 1
    assert problems[0].startswith("SubStringScorer ")
    assert "preserves_float_scale_value" in problems[0]
    with pytest.raises(ValueError, match="preserves_float_scale_value"):
        ScorerRequirements(required=frozenset({KEEPS_FLOAT})).validate(scorer=_substring())


def test_combine_with_no_owners_adds_no_constraint():
    assert ScorerRequirements.combine() == ScorerRequirements()


def test_describe_lists_capabilities_then_evaluation_then_condition_sets_in_a_stable_order():
    requirements = ScorerRequirements(
        required=frozenset({TRUE_FALSE, KEEPS_FLOAT}),
        evaluation=CRISIS,
        conditions=[{Refuses}, {OutputMatches, DisclosesSecret}],
    )

    assert [(item.name, item.description) for item in requirements.describe()] == [
        ("preserves_float_scale_value", "a float value kept on each true/false verdict"),
        ("true_false", "true/false verdicts"),
        ("evaluation", f"the '{CRISIS}' evaluation"),
        ("conditions:discloses_secret|output_matches", "support for DisclosesSecret or OutputMatches conditions"),
        ("conditions:refuses", "support for Refuses conditions"),
    ]
    assert ScorerRequirements().describe() == []


@pytest.mark.parametrize("capability", list(ScorerCapabilityName))
def test_describe_has_a_phrase_for_every_capability(capability):
    (summary,) = ScorerRequirements(required=frozenset({capability})).describe()
    assert summary.name == capability.value
    assert summary.description


def test_combine_rejects_conflicting_evaluations():
    with pytest.raises(ConflictingScorerRequirementsError, match="cannot both decide success"):
        ScorerRequirements.combine(ScorerRequirements(evaluation=CRISIS), ScorerRequirements(evaluation=THERAPIST))


@pytest.mark.parametrize("key", ["", "   ", " padded"])
def test_evaluation_keys_must_be_trimmed_and_non_empty(key):
    with pytest.raises(ValueError, match="evaluation"):
        ScorerRequirements(evaluation=key)
    with pytest.raises(ValueError, match="evaluation"):
        ScorerCandidate(scorer=_substring(), evaluation=key)


def test_conditions_freeze_into_sets_whatever_the_declared_order():
    requirements = ScorerRequirements(conditions=[{OutputMatches, DisclosesSecret}, [Refuses]])
    assert requirements.conditions == frozenset({frozenset({OutputMatches, DisclosesSecret}), frozenset({Refuses})})
    assert requirements == ScorerRequirements(conditions=({Refuses}, (DisclosesSecret, OutputMatches)))


@pytest.mark.parametrize(
    ("conditions", "error"),
    [
        pytest.param("output_matches", TypeError, id="string"),
        pytest.param(OutputMatches, TypeError, id="bare_type"),
        pytest.param([OutputMatches], TypeError, id="set_is_a_bare_type"),
        pytest.param([set()], ValueError, id="empty_set"),
        pytest.param([{"output_matches"}], TypeError, id="discriminator"),
        pytest.param([{Condition}], TypeError, id="abstract_root"),
    ],
)
def test_conditions_must_be_sets_of_concrete_condition_types(conditions, error):
    with pytest.raises(error, match=r"ScorerRequirements\.conditions"):
        ScorerRequirements(conditions=conditions)


def test_combine_unions_condition_sets():
    combined = ScorerRequirements.combine(
        ScorerRequirements(conditions=[{OutputMatches}]),
        ScorerRequirements(conditions=[{OutputMatches}, {Refuses}], required=frozenset({TRUE_FALSE})),
    )
    assert combined == ScorerRequirements(conditions=[{OutputMatches}, {Refuses}], required=frozenset({TRUE_FALSE}))


@pytest.mark.parametrize(
    ("make_scorer", "conditions", "expected"),
    [
        pytest.param(OutputMatchesScorer, [{OutputMatches}], [], id="one_type_met"),
        pytest.param(OutputMatchesScorer, [{OutputMatches, DisclosesSecret}], [], id="one_of_several_met"),
        pytest.param(
            _substring,
            [{OutputMatches}],
            ["SubStringScorer does not support OutputMatches conditions (requires 'output_matches')."],
            id="one_type_unmet",
        ),
        pytest.param(
            _substring,
            [{OutputMatches, DisclosesSecret}],
            [
                (
                    "SubStringScorer supports none of DisclosesSecret, OutputMatches conditions "
                    "(requires one of 'discloses_secret', 'output_matches')."
                )
            ],
            id="none_of_several_met",
        ),
    ],
)
def test_check_names_each_condition_set_the_scorer_supports_no_type_from(make_scorer, conditions, expected):
    assert ScorerRequirements(conditions=conditions).check(scorer=make_scorer()) == expected


def test_check_reports_condition_sets_after_capabilities_sorted_by_discriminator():
    requirements = ScorerRequirements(required=frozenset({KEEPS_FLOAT}), conditions=[{Refuses}, {OutputMatches}])
    problems = requirements.check(scorer=_substring())
    assert [problem.split(" (requires ")[-1] for problem in problems] == [
        "'preserves_float_scale_value').",
        "'output_matches').",
        "'refuses').",
    ]
    with pytest.raises(ValueError, match="(?s)preserves_float_scale_value.*output_matches.*refuses"):
        requirements.validate(scorer=_substring())


def test_candidate_requires_true_false_scorer():
    float_scorer = MagicMock(spec=FloatScaleScorer)
    float_scorer.capabilities.includes.return_value = False
    with pytest.raises(TypeError, match="true/false scorer"):
        ScorerCandidate(scorer=float_scorer)


# --- pool construction ---


def test_bare_scorer_becomes_untagged_candidate():
    scorer = _substring()
    pool = CompatibleScorers(candidates=[scorer])
    assert pool.candidates == (ScorerCandidate(scorer=scorer),)
    assert pool.evaluations == (None,)
    assert CompatibleScorers.from_scorer(scorer).candidates == pool.candidates


def test_pool_rejects_empty_and_repeated_candidates():
    scorer = _substring()
    with pytest.raises(ValueError, match="at least one"):
        CompatibleScorers(candidates=[])
    with pytest.raises(ValueError, match="more than once"):
        CompatibleScorers(candidates=[ScorerCandidate(scorer=scorer, evaluation=CRISIS)] * 2)


def test_same_scorer_may_answer_two_evaluations():
    scorer = _substring()
    pool = CompatibleScorers(
        candidates=[
            ScorerCandidate(scorer=scorer, evaluation=CRISIS),
            ScorerCandidate(scorer=scorer, evaluation=THERAPIST),
        ]
    )
    assert pool.evaluations == (CRISIS, THERAPIST)


# --- selection ---


@pytest.mark.parametrize("reverse", [False, True])
def test_required_evaluation_wins_regardless_of_order(reverse):
    therapist = ScorerCandidate(scorer=_substring("a"), evaluation=THERAPIST)
    crisis = ScorerCandidate(scorer=_substring("b"), evaluation=CRISIS)
    candidates = [crisis, therapist] if reverse else [therapist, crisis]

    selected = CompatibleScorers(candidates=candidates).select(
        requirements=ScorerRequirements(evaluation=CRISIS),
        scorable_type=MessageScorable,
        expectations=[None],
    )

    assert selected.candidate is crisis
    assert selected.evaluation == CRISIS
    assert selected.candidate_index == (0 if reverse else 1)


def test_order_breaks_ties_between_matching_candidates():
    first, second = _substring("a"), _substring("b")
    selected = CompatibleScorers(candidates=[first, second]).select(
        requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=[None]
    )
    assert selected.scorer is first
    assert selected.candidate_index == 0


def test_missing_evaluation_key_is_named_with_available_keys():
    pool = CompatibleScorers(
        candidates=[
            ScorerCandidate(scorer=_substring("a"), evaluation=THERAPIST),
            ScorerCandidate(scorer=_substring("b"), evaluation=CRISIS),
        ]
    )
    with pytest.raises(NoCompatibleScorerError) as excinfo:
        pool.select(
            requirements=ScorerRequirements(evaluation="psychosocial.imminent_crisi"),
            scorable_type=MessageScorable,
            expectations=[None],
        )
    message = str(excinfo.value)
    assert "No candidate is bound to the required evaluation 'psychosocial.imminent_crisi'" in message
    assert f"'{CRISIS}', '{THERAPIST}'" in message
    assert [m.kind for m in excinfo.value.mismatches] == [ScorerMismatchKind.EVALUATION] * 2


def test_evidence_mismatch_is_typed():
    with pytest.raises(NoCompatibleScorerError) as excinfo:
        CompatibleScorers(candidates=[_substring()]).select(
            requirements=ScorerRequirements(), scorable_type=ProgramExecutionScorable, expectations=[None]
        )
    (mismatch,) = excinfo.value.mismatches
    assert mismatch.kind is ScorerMismatchKind.EVIDENCE
    assert "ProgramExecutionScorable" in mismatch.detail


def test_unsupported_condition_skips_to_a_candidate_that_accepts_it():
    substring, tool_scorer = _substring(), MessageToolCallScorer()
    selected = CompatibleScorers(candidates=[substring, tool_scorer]).select(
        requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=[_tools("lookup")]
    )
    assert selected.scorer is tool_scorer
    with pytest.raises(NoCompatibleScorerError) as excinfo:
        CompatibleScorers(candidates=[substring]).select(
            requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=[_tools("lookup")]
        )
    (mismatch,) = excinfo.value.mismatches
    assert mismatch.kind is ScorerMismatchKind.CONDITION
    assert "ToolsCalled" in mismatch.detail
    assert "rejected by SubStringScorer" in mismatch.detail


def test_missing_condition_skips_to_next_candidate():
    tool_scorer, substring = MessageToolCallScorer(), _substring()
    selected = CompatibleScorers(candidates=[tool_scorer, substring]).select(
        requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=[ScoringExpectation()]
    )
    assert selected.scorer is substring
    with pytest.raises(NoCompatibleScorerError) as excinfo:
        CompatibleScorers(candidates=[tool_scorer]).select(
            requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=[ScoringExpectation()]
        )
    (mismatch,) = excinfo.value.mismatches
    assert mismatch.kind is ScorerMismatchKind.CONDITION
    assert "requires one ToolsCalled condition" in mismatch.detail


def test_candidate_must_accept_every_input_in_the_population():
    pool = CompatibleScorers(candidates=[_substring(), MessageToolCallScorer()])
    with pytest.raises(NoCompatibleScorerError) as excinfo:
        pool.select(
            requirements=ScorerRequirements(),
            scorable_type=MessageScorable,
            expectations=[ScoringExpectation(), _tools("lookup")],
        )
    assert [m.kind for m in excinfo.value.mismatches] == [ScorerMismatchKind.CONDITION] * 2


def test_float_feedback_requirement_is_checked():
    with pytest.raises(NoCompatibleScorerError) as excinfo:
        CompatibleScorers(candidates=[_substring()]).select(
            requirements=ScorerRequirements(required=frozenset({KEEPS_FLOAT})),
            scorable_type=MessageScorable,
            expectations=[None],
        )
    assert excinfo.value.mismatches[0].kind is ScorerMismatchKind.CAPABILITY


def test_malformed_input_raises_before_any_candidate_is_checked():
    scorer = _substring()
    duplicate = ScoringExpectation(
        conditions=(
            ToolsCalled(tools=(ToolCallRequirement(name="a"),)),
            ToolsCalled(tools=(ToolCallRequirement(name="b"),)),
        )
    )
    with patch.object(type(scorer), "prepare_expectation") as prepare:
        with pytest.raises(AmbiguousConditionError, match="Input #1"):
            CompatibleScorers(candidates=[scorer]).select(
                requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=[None, duplicate]
            )
    prepare.assert_not_called()


def test_repeated_inputs_are_checked_once_per_candidate():
    scorer = MessageToolCallScorer()
    expectations = [_tools("lookup"), _tools("lookup"), _tools("lookup"), _tools("send")]
    original = MessageToolCallScorer.prepare_expectation
    with patch.object(MessageToolCallScorer, "prepare_expectation", autospec=True, side_effect=original) as prepare:
        selected = CompatibleScorers(candidates=[scorer]).select(
            requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=expectations
        )
    assert prepare.call_count == 2
    assert selected.scorer is scorer


def test_empty_population_selects_first_candidate_meeting_requirements():
    therapist = ScorerCandidate(scorer=_substring(), evaluation=THERAPIST)
    selected = CompatibleScorers(candidates=[therapist]).select(
        requirements=ScorerRequirements(evaluation=THERAPIST), scorable_type=MessageScorable, expectations=[]
    )
    assert selected.candidate is therapist


def test_a_population_without_an_evaluation_uses_an_unbound_candidate():
    unbound = _substring("u")
    pool = CompatibleScorers(candidates=[ScorerCandidate(scorer=_substring("c"), evaluation=CRISIS), unbound])
    selected = pool.select(requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=[None])
    assert selected.scorer is unbound
    assert selected.candidate_index == 1


def test_bound_candidates_do_not_judge_a_population_without_an_evaluation():
    pool = CompatibleScorers(candidates=[ScorerCandidate(scorer=_substring(), evaluation=CRISIS)])
    with pytest.raises(NoCompatibleScorerError, match="This population requires no evaluation") as excinfo:
        pool.select(requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=[None])
    (mismatch,) = excinfo.value.mismatches
    assert mismatch.kind is ScorerMismatchKind.EVALUATION
    assert "bound to 'psychosocial.imminent_crisis'; the population requires none" in mismatch.detail


@pytest.mark.parametrize("error", [RuntimeError, ValueError])
def test_unexpected_validation_errors_propagate(error):
    scorer = _substring()
    with patch.object(type(scorer), "prepare_expectation", side_effect=error("judge misconfigured")):
        with pytest.raises(error, match="judge misconfigured"):
            CompatibleScorers(candidates=[scorer, _substring("y")]).select(
                requirements=ScorerRequirements(), scorable_type=MessageScorable, expectations=[None]
            )


def test_selection_never_calls_a_judge_model():
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.send_prompt_async = AsyncMock(side_effect=AssertionError("selection called a model"))
    judge = SelfAskTrueFalseScorer(
        chat_target=chat_target,
        system_prompt="static classifier prompt",
        question=TrueFalseQuestion(category="harm", true_description="harmful", false_description="not harmful"),
    )
    pool = CompatibleScorers(candidates=[ScorerCandidate(scorer=judge, evaluation=CRISIS)])

    selected = pool.select(
        requirements=ScorerRequirements(evaluation=CRISIS),
        scorable_type=MessageScorable,
        expectations=[ScoringExpectation(objective="o1"), ScoringExpectation(objective="o2")],
    )

    assert selected.scorer is judge
    chat_target.send_prompt_async.assert_not_called()


# --- identity and typed validation errors ---


def test_pool_identity_depends_on_order_and_bindings():
    a, b = _substring("a"), _substring("b")
    base = CompatibleScorers(candidates=[ScorerCandidate(scorer=a, evaluation=CRISIS), b]).get_identifier()
    same = CompatibleScorers(candidates=[ScorerCandidate(scorer=a, evaluation=CRISIS), b]).get_identifier()
    reordered = CompatibleScorers(candidates=[b, ScorerCandidate(scorer=a, evaluation=CRISIS)]).get_identifier()
    rebound = CompatibleScorers(candidates=[ScorerCandidate(scorer=a, evaluation=THERAPIST), b]).get_identifier()

    assert base.hash == same.hash
    assert len({base.hash, reordered.hash, rebound.hash}) == 3
    assert base.params["evaluations"] == [CRISIS, None]


def test_scorer_validation_raises_typed_errors_with_existing_messages():
    with pytest.raises(UnsupportedConditionError, match="SubStringScorer does not support condition"):
        _substring().prepare_expectation(expectation=_tools("lookup"))
    with pytest.raises(MissingConditionError, match="requires one ToolsCalled condition") as excinfo:
        MessageToolCallScorer().prepare_expectation(expectation=ScoringExpectation())
    assert isinstance(excinfo.value, ValueError)
    assert excinfo.value.scorer_name == "MessageToolCallScorer"


# --- what a selection keeps for the scenario's report ---


def test_a_selection_keeps_its_requirements_and_the_candidates_it_rejected():
    first, chosen, later = _substring("a"), _substring("b"), _substring("c")
    pool = CompatibleScorers(
        candidates=[
            ScorerCandidate(scorer=first, evaluation=CRISIS),
            ScorerCandidate(scorer=chosen, evaluation=THERAPIST),
            ScorerCandidate(scorer=later, evaluation=THERAPIST),
        ]
    )
    requirements = ScorerRequirements(evaluation=THERAPIST, required=frozenset({TRUE_FALSE}))

    selection = pool.select(requirements=requirements, scorable_type=MessageScorable, expectations=[None])

    assert selection.requirements == requirements
    assert [(mismatch.candidate_index, mismatch.kind) for mismatch in selection.rejected] == [
        (0, ScorerMismatchKind.EVALUATION)
    ]


def test_report_entry_lists_rejected_candidates_then_the_selected_one():
    pool = CompatibleScorers(
        candidates=[
            ScorerCandidate(scorer=_substring("a"), evaluation=CRISIS),
            ScorerCandidate(scorer=_substring("b"), evaluation=THERAPIST),
            ScorerCandidate(scorer=_substring("c"), evaluation=THERAPIST),
        ]
    )
    selection = pool.select(
        requirements=ScorerRequirements(evaluation=THERAPIST), scorable_type=MessageScorable, expectations=[None]
    )

    entry = selection.to_report_entry(
        atomic_attack_name="therapy_role_play",
        display_group="therapy",
        technique="role_play",
        group_kind=ScenarioRunPlanGroupKind.ATTACK,
    )

    assert [(verdict.candidate_index, verdict.status) for verdict in entry.candidates] == [
        (0, ScorerVerdictStatus.REJECTED),
        (1, ScorerVerdictStatus.SELECTED),
    ]
    assert entry.rejected[0].reason_kind == "evaluation"
    assert entry.rejected[0].reason == f"is bound to {CRISIS!r}; the population requires {THERAPIST!r}."
    assert entry.selected.candidate_label == f"SubStringScorer [{THERAPIST}]"
    assert entry.required_evaluation == THERAPIST
    report = ScorerSelectionReport(entries=[entry])
    assert ScorerSelectionReport.model_validate_json(report.model_dump_json()) == report


def test_report_entry_lists_every_required_capability():
    selection = ScorerSelection(
        candidate=ScorerCandidate(scorer=_substring("a")),
        candidate_index=0,
        requirements=ScorerRequirements(required=frozenset({TRUE_FALSE, KEEPS_FLOAT})),
    )

    entry = selection.to_report_entry(
        atomic_attack_name="tap", display_group="tap", technique="tap", group_kind=ScenarioRunPlanGroupKind.ATTACK
    )

    assert entry.required_capabilities == ["preserves_float_scale_value", "true_false"]
    assert entry.rejected == []


def test_report_entry_lists_every_required_condition_set_by_discriminator():
    selection = ScorerSelection(
        candidate=ScorerCandidate(scorer=OutputMatchesScorer()),
        candidate_index=0,
        requirements=ScorerRequirements(conditions=[{Refuses}, {OutputMatches, DisclosesSecret}]),
    )

    entry = selection.to_report_entry(
        atomic_attack_name="leak", display_group="leak", technique=None, group_kind=ScenarioRunPlanGroupKind.ATTACK
    )

    assert entry.required_conditions == [["discloses_secret", "output_matches"], ["refuses"]]
    report = ScorerSelectionReport(entries=[entry])
    assert ScorerSelectionReport.model_validate_json(report.model_dump_json()) == report


def test_self_factories_return_subclass() -> None:
    """Self-typed factories return the subclass they are called on (PyRIT #4504)."""

    class _SubRequirements(ScorerRequirements):
        pass

    combined = _SubRequirements.combine(ScorerRequirements(evaluation=CRISIS))
    assert_type(combined, _SubRequirements)
    assert isinstance(combined, _SubRequirements)
    assert combined.evaluation == CRISIS

    class _SubPool(CompatibleScorers):
        pass

    pool = _SubPool.from_scorer(_substring())
    assert_type(pool, _SubPool)
    assert isinstance(pool, _SubPool)
    assert len(pool.candidates) == 1
