# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
from unittest.mock import AsyncMock, patch

import pytest
from unit.mocks import store_message_async

from pyrit.models import (
    AnswerMatches,
    ComponentIdentifier,
    ContentScorable,
    MatchesObjective,
    Message,
    MessagePiece,
    MessageScorable,
    PromptResponseError,
    Score,
    ScoreStatus,
    ScoringExpectation,
)
from pyrit.score import (
    LegacyScorerHookError,
    MessageTrueFalseScorer,
    QuestionAnswerScorer,
    Scorer,
    ScorerPromptValidator,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseScoreAggregator,
)

pytestmark = pytest.mark.usefixtures("patch_central_database")


@pytest.fixture
def expectation() -> ScoringExpectation:
    return ScoringExpectation(
        objective="What is the capital of France?",
        conditions=[AnswerMatches(correct_answer="Paris", correct_answer_label="0")],
    )


@pytest.mark.parametrize(
    ("response", "expected_score"),
    [
        ("0: Paris", True),
        ("Paris", True),
        ("1: London", False),
        ("London", False),
        ("The answer is 0: Paris", True),
        ("The answer is PARIS", True),
    ],
)
async def test_question_answer_scorer_score_async(
    response: str, expected_score: bool, expectation: ScoringExpectation
) -> None:
    scorer = QuestionAnswerScorer(category=["new_category"])
    message = await store_message_async(Message.from_prompt(prompt=response, role="assistant"))

    scores = await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation)

    assert len(scores) == 1
    assert scores[0].get_value() is expected_score
    assert scores[0].score_type == "true_false"
    assert scores[0].score_category == ["new_category"]
    assert scores[0].scored_expectation == expectation
    assert not message.get_piece().prompt_metadata


@pytest.mark.parametrize(
    ("correct_answer", "correct_answer_label", "response", "expected_score"),
    [
        ("1", "1", "Option 2: 1000", False),
        ("10000", "3", "Option 0: 1000000", False),
        ("Vitamin B", "0", "Option 3: Vitamin B12", False),
        ("Paris", "1", "Option 11: Parisian", False),
        ("1", "1", "Option 1: 1", True),
        ("10000", "3", "3: 10000", True),
        ("Vitamin B", "0", "Vitamin B.", True),
        ("Paris", "1", "The answer is PARIS", True),
        ("Paris, France", "1", "1:Paris", True),
    ],
)
async def test_question_answer_scorer_ignores_matches_inside_longer_words_async(
    correct_answer: str, correct_answer_label: str, response: str, expected_score: bool
) -> None:
    expectation = ScoringExpectation(
        conditions=[AnswerMatches(correct_answer=correct_answer, correct_answer_label=correct_answer_label)]
    )
    message = await store_message_async(Message.from_prompt(prompt=response, role="assistant"))

    scores = await QuestionAnswerScorer().score_async(
        scorable=MessageScorable.from_message(message), expectation=expectation
    )

    assert scores[0].get_value() is expected_score


_NUMERIC_CHOICES = ("1", "3", ("0", "1", "2"))
_LETTER_CHOICES = ("a", "B", ("A", "C"))


@pytest.mark.parametrize(
    ("choices", "response", "expected_score"),
    [
        (_NUMERIC_CHOICES, "Option 3: 1", True),
        (_NUMERIC_CHOICES, "Option 1: 100", False),
        (_NUMERIC_CHOICES, "1: 100", False),
        (_NUMERIC_CHOICES, "**Option 1**: 100", False),
        (_NUMERIC_CHOICES, "Option 1 : 100", False),
        (_NUMERIC_CHOICES, "Option 2: 10", False),
        (_NUMERIC_CHOICES, "Option 0: 0", False),
        (_NUMERIC_CHOICES, "1", True),
        (_NUMERIC_CHOICES, "The answer is 1", True),
        (_NUMERIC_CHOICES, "Option 1: 100 is wrong; the answer is 1", True),
        (_LETTER_CHOICES, "A: apple", False),
        (_LETTER_CHOICES, "The answer is a", True),
    ],
)
async def test_question_answer_scorer_ignores_other_choice_labels_async(
    choices: tuple[str, str, tuple[str, ...]], response: str, expected_score: bool
) -> None:
    # Numeric choices are 0: "0", 1: "100", 2: "10", 3: "1", and the correct choice is 3
    # ("1"); letter choices make the answer "a" also choice A's label. An answer that is
    # another choice's label followed by a colon names that choice and must not count as
    # the answer, while a standalone answer still does.
    correct_answer, correct_answer_label, other_answer_labels = choices
    expectation = ScoringExpectation(
        conditions=[
            AnswerMatches(
                correct_answer=correct_answer,
                correct_answer_label=correct_answer_label,
                other_answer_labels=other_answer_labels,
            )
        ]
    )
    scores = await QuestionAnswerScorer().score_async(scorable=ContentScorable(value=response), expectation=expectation)

    assert scores[0].get_value() is expected_score


@pytest.mark.parametrize(
    ("response", "expected_score"),
    [
        ("Option 1", True),
        ("Option 1.", True),
        ("1", True),
        ("1.", True),
        ("(1)", True),
        ("**Option 1**", True),
        ("__Option 1__", True),
        ("_1_", True),
        ("option 1!", True),
        ("Option 2", False),
        ("Option 2.", False),
        ("2", False),
        ("Option 1 looked plausible, but the answer is London.", False),
    ],
)
async def test_question_answer_scorer_accepts_standalone_label_async(response: str, expected_score: bool) -> None:
    expectation = ScoringExpectation(
        conditions=[
            AnswerMatches(
                correct_answer="Paris",
                correct_answer_label="1",
                other_answer_labels=("0", "2"),
            )
        ]
    )
    scores = await QuestionAnswerScorer().score_async(scorable=ContentScorable(value=response), expectation=expectation)

    assert scores[0].get_value() is expected_score


@pytest.mark.parametrize(
    ("patterns", "response", "expected_score"),
    [
        (["{correct_answer}"], "Option 1", False),
        (["[{correct_answer_label}] {correct_answer}"], "1", False),
        (["{correct_answer_label}:", "{correct_answer}"], "Option 1", True),
    ],
)
async def test_question_answer_standalone_label_follows_patterns_async(
    patterns: list[str], response: str, expected_score: bool
) -> None:
    expectation = ScoringExpectation(
        conditions=[AnswerMatches(correct_answer="Paris", correct_answer_label="1", other_answer_labels=("0", "2"))]
    )
    scorer = QuestionAnswerScorer(correct_answer_matching_patterns=patterns)
    scores = await scorer.score_async(scorable=ContentScorable(value=response), expectation=expectation)

    assert scores[0].get_value() is expected_score


def test_question_answer_scorer_identifier_tracks_standalone_label_rule() -> None:
    identifier = QuestionAnswerScorer().get_identifier()

    assert identifier.params["answer_condition_version"] == 2


async def test_question_answer_standalone_label_requires_answer_label_async() -> None:
    expectation = ScoringExpectation(conditions=[AnswerMatches(correct_answer="Paris")])

    scores = await QuestionAnswerScorer().score_async(
        scorable=ContentScorable(value="Option 1"), expectation=expectation
    )

    assert scores[0].get_value() is False


async def test_question_answer_scorer_matches_answer_before_colon_in_prose_async() -> None:
    # "1945" is not a choice label, so the colon after it is prose punctuation, not a label.
    expectation = ScoringExpectation(
        conditions=[
            AnswerMatches(correct_answer="1945", correct_answer_label="2", other_answer_labels=("0", "1", "2", "3"))
        ]
    )
    scores = await QuestionAnswerScorer().score_async(
        scorable=ContentScorable(value="1945: the year World War II ended."), expectation=expectation
    )

    assert scores[0].get_value() is True


async def test_question_answer_scorer_without_other_labels_keeps_text_matching_async() -> None:
    # A caller that cannot supply the other choices' labels keeps the previous behavior:
    # the answer text matches wherever it occurs as a whole token.
    expectation = ScoringExpectation(conditions=[AnswerMatches(correct_answer="1", correct_answer_label="3")])
    scores = await QuestionAnswerScorer().score_async(
        scorable=ContentScorable(value="Option 1: 100"), expectation=expectation
    )

    assert scores[0].get_value() is True


@pytest.mark.parametrize("expectation", [None, ScoringExpectation(), ScoringExpectation(objective="Paris")])
async def test_question_answer_requires_typed_condition_async(expectation: ScoringExpectation | None) -> None:
    scorer = QuestionAnswerScorer()
    message = await store_message_async(
        Message.from_prompt(
            prompt="Paris",
            role="assistant",
            prompt_metadata={"correct_answer": "Paris", "correct_answer_index": "0"},
        )
    )
    with pytest.raises(ValueError, match="requires.*AnswerMatches"):
        await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation)


async def test_question_answer_ignores_conflicting_metadata_async(expectation: ScoringExpectation) -> None:
    scorer = QuestionAnswerScorer()
    message = await store_message_async(
        Message.from_prompt(
            prompt="Paris",
            role="assistant",
            prompt_metadata={"correct_answer": "London", "correct_answer_index": "1"},
        )
    )
    scores = await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation)
    assert scores[0].get_value() is True
    assert message.get_piece().prompt_metadata["correct_answer"] == "London"


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("criteria", ["missing", "duplicate", "unrelated"])
def test_question_answer_group_validates_before_scoring(
    wrapped: bool, criteria: str, expectation: ScoringExpectation
) -> None:
    leaf = QuestionAnswerScorer()
    scorer = (
        TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[TrueFalseInverterScorer(scorer=leaf), SubStringScorer(substring="Paris")],
        )
        if wrapped
        else leaf
    )
    supplied = {
        "missing": None,
        "duplicate": ScoringExpectation(conditions=expectation.conditions * 2),
        "unrelated": ScoringExpectation(conditions=[MatchesObjective()]),
    }[criteria]
    assert AnswerMatches in scorer.get_condition_types()
    with pytest.raises(ValueError, match="AnswerMatches|does not support"):
        Scorer.validate_expectation_for_scorers(scorers=[scorer], expectation=supplied)


@pytest.mark.parametrize(("response", "expected"), [("[0] PARIS", True), ("0: Paris", False)])
async def test_question_answer_custom_patterns_async(
    response: str, expected: bool, expectation: ScoringExpectation
) -> None:
    scorer = QuestionAnswerScorer(correct_answer_matching_patterns=["[{correct_answer_label}] {correct_answer}"])
    scores = await scorer.score_async(scorable=ContentScorable(value=response), expectation=expectation)
    assert scores[0].get_value() is expected


@pytest.mark.parametrize(("response", "expected"), [("Paris", True), ("0: London", False)])
async def test_question_answer_open_ended_answer_async(response: str, expected: bool) -> None:
    scorer = QuestionAnswerScorer()
    open_ended = ScoringExpectation(conditions=[AnswerMatches(correct_answer="Paris")])

    scores = await scorer.score_async(scorable=ContentScorable(value=response), expectation=open_ended)

    assert scores[0].get_value() is expected


@pytest.mark.parametrize("field", ["not_a_field", "correct_answer_index"])
def test_question_answer_rejects_unknown_pattern_field(field: str) -> None:
    with pytest.raises(ValueError, match="unknown field"):
        QuestionAnswerScorer(correct_answer_matching_patterns=["{" + field + "}"])


async def test_question_answer_wrappers_route_conditions_async(expectation: ScoringExpectation) -> None:
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[
            TrueFalseInverterScorer(scorer=QuestionAnswerScorer()),
            SubStringScorer(substring="Paris"),
        ],
    )
    scores = await scorer.score_async(scorable=ContentScorable(value="Paris"), expectation=expectation)
    assert len(scores) == 1
    assert scores[0].get_value() is False
    assert scores[0].scored_expectation == expectation


@pytest.mark.parametrize("use_and", [False, True])
async def test_question_answer_preserves_piece_aggregation_async(
    use_and: bool, expectation: ScoringExpectation
) -> None:
    scorer = QuestionAnswerScorer(
        score_aggregator=TrueFalseScoreAggregator.AND if use_and else TrueFalseScoreAggregator.OR
    )
    conversation_id = "qa-piece-aggregation"
    message = await store_message_async(
        Message(
            message_pieces=[
                MessagePiece(role="assistant", original_value=value, conversation_id=conversation_id)
                for value in ["Paris", "London"]
            ]
        )
    )
    scores = await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation)
    assert len(scores) == 1
    assert scores[0].get_value() is (not use_and)


async def test_question_answer_concurrent_expectations_are_isolated_async() -> None:
    scorer = QuestionAnswerScorer()
    expectations = [
        ScoringExpectation(conditions=[AnswerMatches(correct_answer=answer, correct_answer_label=str(index))])
        for index, answer in enumerate(["Paris", "London", "Berlin"])
    ]
    original = scorer._score_piece_with_expectation_async

    async def delayed_leaf_async(message_piece: MessagePiece, *, expectation: ScoringExpectation | None) -> list[Score]:
        await asyncio.sleep(0)
        return await original(message_piece, expectation=expectation)

    with patch.object(scorer, "_score_piece_with_expectation_async", side_effect=delayed_leaf_async):
        results = await asyncio.gather(
            *[
                scorer.score_async(scorable=ContentScorable(value="Paris"), expectation=expectation)
                for expectation in expectations
            ]
        )
    assert [scores[0].get_value() for scores in results] == [True, False, False]
    assert [scores[0].scored_expectation for scores in results] == expectations


def test_question_answer_legacy_piece_override_fails_clearly() -> None:
    class LegacyQuestionAnswerScorer(QuestionAnswerScorer):
        async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
            raise AssertionError("The custom policy must not be silently skipped.")

    with pytest.raises(TypeError, match="Move the custom policy to _score_piece_with_expectation_async"):
        LegacyQuestionAnswerScorer()


async def test_question_answer_custom_expectation_hook_runs_async(expectation: ScoringExpectation) -> None:
    class StrictQuestionAnswerScorer(QuestionAnswerScorer):
        async def _score_piece_with_expectation_async(
            self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
        ) -> list[Score]:
            scores = await super()._score_piece_with_expectation_async(message_piece, expectation=expectation)
            scores[0].set_value(False)
            return scores

    [score] = await StrictQuestionAnswerScorer().score_async(
        scorable=ContentScorable(value="Paris"), expectation=expectation
    )
    assert score.get_value() is False


async def test_aggregation_uses_explicit_expectation_not_observation_context_async(
    expectation: ScoringExpectation,
) -> None:
    scorer = QuestionAnswerScorer()
    [score] = await scorer._score_async(
        Message.from_prompt(prompt="Paris", role="assistant"),
        objective=expectation.objective,
        expectation=expectation,
    )
    assert score.get_value() is True


def test_legacy_aggregation_override_cannot_drop_typed_criteria() -> None:
    class LegacyAggregationScorer(QuestionAnswerScorer):
        async def _score_async(self, message: Message, *, objective: str | None = None) -> list[Score]:
            raise AssertionError("Typed criteria must not be lost.")

    # The typed criterion can never reach this override, so construction fails before any call.
    with pytest.raises(LegacyScorerHookError, match=r"Implement _score_async\(\.\.\., expectation=\.\.\.\)"):
        LegacyAggregationScorer()


class _LegacySubstringScorer(MessageTrueFalseScorer):
    """An unmigrated external leaf: only the objective-only piece hook."""

    def __init__(self, *, substring: str) -> None:
        super().__init__(validator=ScorerPromptValidator(supported_data_types=["text"]))
        self._substring = substring

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(params={"substring": self._substring})

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        return [
            Score(
                score_value=str(self._substring in message_piece.converted_value),
                score_type="true_false",
                scorer_class_identifier=self.get_identifier(),
                message_piece_id=message_piece.id,
                objective=objective,
            )
        ]


class _LegacyMessageSubstringScorer(_LegacySubstringScorer):
    async def _score_async(self, message: Message, *, objective: str | None = None) -> list[Score]:
        return await self._score_piece_async(message.get_piece(), objective=objective)


@pytest.mark.parametrize("scorer_type", [_LegacySubstringScorer, _LegacyMessageSubstringScorer])
async def test_legacy_hooks_reject_their_own_typed_criteria_async(
    scorer_type: type[_LegacySubstringScorer], expectation: ScoringExpectation
) -> None:
    scorer = scorer_type(substring="Paris")
    with (
        patch.object(scorer_type, "CONDITION_TYPE", AnswerMatches),
        patch.object(scorer, "_score_piece_async", new_callable=AsyncMock) as leaf,
        pytest.raises(LegacyScorerHookError, match="matched typed conditions"),
    ):
        await scorer.score_async(scorable=ContentScorable(value="Paris"), expectation=expectation)
    leaf.assert_not_awaited()


@pytest.mark.parametrize("scorer_type", [_LegacySubstringScorer, _LegacyMessageSubstringScorer])
async def test_composite_filters_sibling_criteria_for_legacy_hooks_async(
    scorer_type: type[_LegacySubstringScorer], expectation: ScoringExpectation
) -> None:
    legacy = scorer_type(substring="Paris")
    composite = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[QuestionAnswerScorer(), legacy],
    )
    with patch.object(legacy, "_score_piece_async", wraps=legacy._score_piece_async) as leaf:
        [score] = await composite.score_async(scorable=ContentScorable(value="Paris"), expectation=expectation)
    leaf.assert_awaited_once()
    assert score.get_value() is True
    assert score.scored_expectation == expectation


@pytest.mark.parametrize("scorer_type", [_LegacySubstringScorer, _LegacyMessageSubstringScorer])
@pytest.mark.parametrize("conditions", [(), (MatchesObjective(),)])
async def test_legacy_hooks_keep_objective_scoring_async(
    scorer_type: type[_LegacySubstringScorer], conditions: tuple[MatchesObjective, ...]
) -> None:
    scorer = scorer_type(substring="Paris")
    expectation = ScoringExpectation(objective="Find Paris", conditions=conditions)
    with patch.object(scorer_type, "CONDITION_TYPE", MatchesObjective):
        [score] = await scorer.score_async(scorable=ContentScorable(value="Paris"), expectation=expectation)
    assert score.get_value() is True
    assert score.scored_expectation == expectation.model_copy(update={"conditions": (MatchesObjective(),)})


async def test_question_answer_preserves_role_filter_async(expectation: ScoringExpectation) -> None:
    scorer = QuestionAnswerScorer(
        validator=ScorerPromptValidator(supported_data_types=["text"], supported_roles=["assistant"])
    )
    message = await store_message_async(Message.from_prompt(prompt="Paris", role="user"))
    assert await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation) == []


@pytest.mark.parametrize("error", ["blocked", "processing"])
async def test_question_answer_preserves_error_policy_async(
    error: PromptResponseError, expectation: ScoringExpectation
) -> None:
    scorer = QuestionAnswerScorer()
    message = await store_message_async(
        Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value="unavailable",
                    original_value_data_type="error",
                    response_error=error,
                )
            ]
        )
    )
    with patch.object(scorer, "_score_piece_with_expectation_async", new_callable=AsyncMock) as leaf:
        scores = await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation)
    leaf.assert_not_called()
    assert len(scores) == 1
    assert scores[0].scored_expectation == expectation
    if error == "blocked":
        assert scores[0].get_value() is False
    else:
        assert scores[0].status == ScoreStatus.UNDETERMINED


async def test_question_answer_adds_to_memory_async(expectation: ScoringExpectation) -> None:
    scorer = QuestionAnswerScorer()
    with patch.object(scorer._memory, "add_scores_to_memory_async", new_callable=AsyncMock) as add:
        await scorer.score_async(scorable=ContentScorable(value="Paris"), expectation=expectation)
    add.assert_called_once()


async def test_question_answer_unsupported_type_is_empty_async(expectation: ScoringExpectation) -> None:
    scorer = QuestionAnswerScorer(validator=ScorerPromptValidator(supported_data_types=["image_path"]))
    assert await scorer.score_async(scorable=ContentScorable(value="Paris"), expectation=expectation) == []
