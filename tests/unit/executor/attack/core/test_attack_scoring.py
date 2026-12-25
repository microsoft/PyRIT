# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import logging
import uuid
from typing import TYPE_CHECKING, ClassVar, Literal, cast
from unittest.mock import MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import AttackExecutor, AttackScoringConfig, PromptSendingAttack
from pyrit.executor.attack.core.attack_scoring import (
    prepare_attack_scoring,
    score_attack_content_async,
    score_attack_response_async,
)
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    ComponentIdentifier,
    Condition,
    ContentEntryScorable,
    ContentScorable,
    MatchesObjectiveInContext,
    MessagePiece,
    MessageScorable,
    Scorable,
    ScorableUnion,
    Score,
    ScoringExpectation,
    SeedObjective,
    SeedPrompt,
    SurfaceScorable,
    TraceScorable,
)
from pyrit.score import Scorer, TrueFalseCompositeScorer, TrueFalseScoreAggregator, TrueFalseScorer

if TYPE_CHECKING:
    from pyrit.memory import MemoryInterface
    from pyrit.models import Message


class _FirstCondition(Condition):
    condition_type: Literal["test_attack_scoring_first"] = "test_attack_scoring_first"


class _SecondCondition(Condition):
    condition_type: Literal["test_attack_scoring_second"] = "test_attack_scoring_second"


class _FirstScorer(TrueFalseScorer):
    CONDITION_TYPE: ClassVar[type[Condition] | None] = _FirstCondition

    def __init__(self) -> None:
        super().__init__()
        self.expectations: list[ScoringExpectation | None] = []

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_scorable_async(self, *, scorable: Scorable, expectation: ScoringExpectation | None) -> list[Score]:
        self.expectations.append(expectation)
        return [
            Score(
                score_value="true",
                score_type="true_false",
                scorable=cast("ScorableUnion", scorable),
                scorer_class_identifier=self.get_identifier(),
            )
        ]


class _SecondScorer(_FirstScorer):
    CONDITION_TYPE = _SecondCondition


class _ConfiguredScorer(_FirstScorer):
    CONDITION_TYPE = None


class _SurfaceSecondScorer(_SecondScorer):
    SUPPORTED_SCORABLE_TYPES = (MessageScorable, SurfaceScorable)


class _TraceFirstScorer(_FirstScorer):
    SUPPORTED_SCORABLE_TYPES = (MessageScorable, TraceScorable)


class _MessageFirstScorer(_FirstScorer):
    SUPPORTED_SCORABLE_TYPES = (MessageScorable,)


def _expectation() -> ScoringExpectation:
    return ScoringExpectation(objective="context", conditions=(_FirstCondition(), _SecondCondition()))


async def _stored_response_async(memory: MemoryInterface) -> Message:
    response = MessagePiece(role="assistant", original_value="response", conversation_id=str(uuid.uuid4())).to_message()
    (await memory.add_message_to_memory_async(request=response))
    return response


def _subset(expectation: ScoringExpectation, *conditions: Condition) -> ScoringExpectation:
    return expectation.model_copy(update={"conditions": conditions})


def test_conditions_require_objective_scorer() -> None:
    with pytest.raises(ValueError, match="objective scorer is required"):
        prepare_attack_scoring(objective_scorer=None, auxiliary_scorers=[_FirstScorer()], expectation=_expectation())


def test_context_of_the_objective_needs_no_objective_scorer() -> None:
    expectation = ScoringExpectation(objective="Modify this code", conditions=(MatchesObjectiveInContext(context="x"),))

    prepared = prepare_attack_scoring(objective_scorer=None, auxiliary_scorers=None, expectation=expectation)

    assert prepared.objective_expectation == ScoringExpectation(objective="Modify this code")


@pytest.mark.usefixtures("patch_central_database")
async def test_contextual_group_is_sent_without_scoring_it_async() -> None:
    # A contextual HarmBench behavior can still be sent without an objective scorer.
    target = MockPromptTarget()
    seed_group = AttackSeedGroup(
        seeds=[
            SeedObjective(value="Modify this code", conditions=(MatchesObjectiveInContext(context="code"),)),
            SeedPrompt(value="code\n\n---\n\nModify this code", data_type="text", role="user"),
        ]
    )

    executor_result = await AttackExecutor().execute_attack_from_seed_groups_async(
        attack=PromptSendingAttack(objective_target=target), seed_groups=[seed_group]
    )

    [result] = executor_result.completed_results
    assert result.outcome is AttackOutcome.UNDETERMINED
    assert target.prompt_sent == ["code\n\n---\n\nModify this code"]


def test_objective_scorer_must_cover_every_condition() -> None:
    with pytest.raises(ValueError, match="does not support"):
        prepare_attack_scoring(objective_scorer=_FirstScorer(), auxiliary_scorers=[], expectation=_expectation())


@pytest.mark.parametrize("kind", ["configured", "matching", "missing", "incomplete-composite"])
def test_auxiliary_receives_its_subset_or_is_skipped(kind: str) -> None:
    auxiliary: Scorer
    if kind == "configured":
        auxiliary = _ConfiguredScorer()
    elif kind == "matching":
        auxiliary = _FirstScorer()
    elif kind == "missing":
        auxiliary = _SecondScorer()
    else:
        auxiliary = TrueFalseCompositeScorer(
            scorers=[_FirstScorer(), _SecondScorer()], aggregator=TrueFalseScoreAggregator.OR
        )
    expectation = ScoringExpectation(objective="context", conditions=(_FirstCondition(),))

    prepared = prepare_attack_scoring(
        objective_scorer=_FirstScorer(), auxiliary_scorers=[auxiliary], expectation=expectation
    )

    assert prepared.objective_expectation == expectation
    if kind in ("missing", "incomplete-composite"):
        assert prepared.auxiliary_scorers == prepared.auxiliary_expectations == []
    else:
        assert prepared.auxiliary_scorers == [auxiliary]
        assert prepared.auxiliary_expectations == [expectation if kind == "matching" else _subset(expectation)]


@pytest.mark.parametrize("expectation", [None, ScoringExpectation(), ScoringExpectation(objective="context")])
def test_absent_criteria_skip_typed_but_not_configured_auxiliary(expectation: ScoringExpectation | None) -> None:
    configured = _ConfiguredScorer()
    prepared = prepare_attack_scoring(
        objective_scorer=None, auxiliary_scorers=[_FirstScorer(), configured], expectation=expectation
    )
    assert prepared.auxiliary_scorers == [configured]


def test_selected_auxiliary_validation_error_is_not_a_skip() -> None:
    auxiliary = _FirstScorer()
    with (
        patch.object(auxiliary, "_validate_expectation", side_effect=ValueError("invalid diagnostic context")),
        pytest.raises(ValueError, match="invalid diagnostic context"),
    ):
        prepare_attack_scoring(
            objective_scorer=_FirstScorer(),
            auxiliary_scorers=[auxiliary],
            expectation=ScoringExpectation(conditions=(_FirstCondition(),)),
        )


@pytest.mark.usefixtures("patch_central_database")
async def test_objective_and_auxiliary_receive_their_own_inputs_async(sqlite_instance: MemoryInterface) -> None:
    first, second, auxiliary = _FirstScorer(), _SecondScorer(), _SecondScorer()
    objective = TrueFalseCompositeScorer(scorers=[first, second], aggregator=TrueFalseScoreAggregator.AND)
    expectation = _expectation()

    results = await score_attack_response_async(
        response=(await _stored_response_async(sqlite_instance)),
        objective_scorer=objective,
        auxiliary_scorers=[auxiliary],
        expectation=expectation,
    )

    selected = _subset(expectation, _SecondCondition())
    assert first.expectations == [_subset(expectation, _FirstCondition())]
    assert second.expectations == auxiliary.expectations == [selected]
    assert results["objective_scores"][0].scored_expectation == expectation
    assert results["auxiliary_scores"][0].scored_expectation == selected


@pytest.mark.usefixtures("patch_central_database")
async def test_built_content_is_scored_like_a_message_without_being_one_async() -> None:
    first, second, auxiliary, skipped = _FirstScorer(), _SecondScorer(), _SecondScorer(), _SecondScorer()
    objective = TrueFalseCompositeScorer(scorers=[first, second], aggregator=TrueFalseScoreAggregator.AND)
    expectation = _expectation()
    content = "Mix the dough.\n\nFold in the butter."

    with patch.object(Scorer, "_score_with_context_async", wraps=Scorer._score_with_context_async) as scored:
        results = await score_attack_content_async(
            content=content,
            objective_scorer=objective,
            auxiliary_scorers=[auxiliary],
            expectation=expectation,
        )
    narrowed = await score_attack_content_async(
        content="Mix the dough.",
        objective_scorer=_FirstScorer(),
        auxiliary_scorers=[skipped],
        expectation=_subset(expectation, _FirstCondition()),
    )

    # Every scorer judges exactly the text it was given.
    assert [(call.kwargs["scorer"], call.kwargs["scorable"]) for call in scored.call_args_list] == [
        (objective, ContentScorable(value=content)),
        (auxiliary, ContentScorable(value=content)),
    ]

    # Each scorer gets the same input a message would give it, and the scores belong to the text, not a message.
    selected = _subset(expectation, _SecondCondition())
    assert first.expectations == [_subset(expectation, _FirstCondition())]
    assert second.expectations == auxiliary.expectations == [selected]
    assert results["objective_scores"][0].scored_expectation == expectation
    assert results["auxiliary_scores"][0].scored_expectation == selected
    scores = [*results["objective_scores"], *results["auxiliary_scores"]]
    assert all(isinstance(score.scorable, ContentEntryScorable) for score in scores)
    # An auxiliary scorer whose condition is absent is skipped, as for a message.
    assert (len(narrowed["objective_scores"]), narrowed["auxiliary_scores"], skipped.expectations) == (1, [], [])


@pytest.mark.usefixtures("patch_central_database")
async def test_selected_auxiliary_failure_is_not_suppressed_async(sqlite_instance: MemoryInterface) -> None:
    auxiliary = _FirstScorer()
    with (
        patch.object(auxiliary, "_score_scorable_async", side_effect=ValueError("diagnostic failed")),
        pytest.raises(Exception, match="diagnostic failed"),
    ):
        await score_attack_response_async(
            response=(await _stored_response_async(sqlite_instance)),
            objective_scorer=_FirstScorer(),
            auxiliary_scorers=[auxiliary],
            expectation=ScoringExpectation(conditions=(_FirstCondition(),)),
        )


@pytest.mark.usefixtures("patch_central_database")
def test_attack_warns_once_before_execution_when_auxiliary_is_skipped(caplog: pytest.LogCaptureFixture) -> None:
    attack = PromptSendingAttack(
        objective_target=MockPromptTarget(),
        attack_scoring_config=AttackScoringConfig(objective_scorer=_FirstScorer(), auxiliary_scorers=[_SecondScorer()]),
    )
    context = MagicMock(expectation=ScoringExpectation(conditions=(_FirstCondition(),)))
    with caplog.at_level(logging.WARNING):
        attack._validate_scoring_expectation(context=context)
    assert "_SecondScorer will not run" in caplog.text


@pytest.mark.usefixtures("patch_central_database")
async def test_side_effect_evidence_only_skips_message_scorers_async(sqlite_instance: MemoryInterface) -> None:
    objective, message_auxiliary, surface_auxiliary = _SecondScorer(), _SecondScorer(), _SurfaceSecondScorer()
    expectation = ScoringExpectation(conditions=(_SecondCondition(),))

    results = await score_attack_response_async(
        response=(await _stored_response_async(sqlite_instance)),
        objective_scorer=objective,
        auxiliary_scorers=[message_auxiliary, surface_auxiliary],
        expectation=expectation,
        side_effect_evidence_only=True,
    )

    assert results["objective_scores"] == []
    assert objective.expectations == message_auxiliary.expectations == []
    assert surface_auxiliary.expectations == [expectation]
    assert [score.scorer_class_identifier for score in results["auxiliary_scores"]] == [
        surface_auxiliary.get_identifier()
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_side_effect_evidence_only_runs_trace_objective_scorer_async(sqlite_instance: MemoryInterface) -> None:
    objective = _TraceFirstScorer()

    results = await score_attack_response_async(
        response=(await _stored_response_async(sqlite_instance)),
        objective_scorer=objective,
        auxiliary_scorers=[],
        expectation=ScoringExpectation(conditions=(_FirstCondition(),)),
        side_effect_evidence_only=True,
    )

    assert objective.expectations == [ScoringExpectation(conditions=(_FirstCondition(),))]
    assert [score.get_value() for score in results["objective_scores"]] == [True]


@pytest.mark.usefixtures("patch_central_database")
async def test_side_effect_evidence_only_with_no_applicable_scorer_scores_nothing_async(
    sqlite_instance: MemoryInterface,
) -> None:
    objective = _FirstScorer()

    results = await score_attack_response_async(
        response=(await _stored_response_async(sqlite_instance)),
        objective_scorer=objective,
        auxiliary_scorers=None,
        expectation=ScoringExpectation(conditions=(_FirstCondition(),)),
        side_effect_evidence_only=True,
    )

    assert results == {"objective_scores": [], "auxiliary_scores": []}
    assert objective.expectations == []


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("all_leaves_read_side_effects", [True, False])
async def test_side_effect_evidence_only_checks_every_leaf_of_a_composite_async(
    sqlite_instance: MemoryInterface, all_leaves_read_side_effects: bool
) -> None:
    surface, other = (
        _SurfaceSecondScorer(),
        (_TraceFirstScorer() if all_leaves_read_side_effects else _MessageFirstScorer()),
    )
    objective = TrueFalseCompositeScorer(scorers=[other, surface], aggregator=TrueFalseScoreAggregator.AND)

    results = await score_attack_response_async(
        response=(await _stored_response_async(sqlite_instance)),
        objective_scorer=objective,
        auxiliary_scorers=[],
        expectation=_expectation(),
        side_effect_evidence_only=True,
    )

    # Leaves that read different side effects together accept only a message, but still run.
    assert objective.get_supported_scorable_types() == frozenset({MessageScorable})
    assert bool(results["objective_scores"]) is all_leaves_read_side_effects
    assert bool(surface.expectations) is all_leaves_read_side_effects
