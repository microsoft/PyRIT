# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path
from textwrap import dedent
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from unit.mocks import get_mock_target_identifier, store_message_async

from pyrit.exceptions import InvalidJsonException
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    COMMON_JSON_SCHEMAS,
    JSON_SCHEMA_METADATA_KEY,
    ComponentIdentifier,
    ContentScorable,
    JsonResponseConfig,
    Message,
    MessagePiece,
    Refuses,
    Score,
    ScorerIdentifier,
    ScoringExpectation,
    SeedPrompt,
)
from pyrit.prompt_target import PromptTarget
from pyrit.score import (
    HumanLabeledDataset,
    JsonSchemaResponseHandler,
    MessageScorable,
    MessageTrueFalseScorer,
    MetricsType,
    MissingConditionError,
    ObjectiveHumanLabeledEntry,
    ObjectiveScorerMetrics,
    RefusalScorerPaths,
    RegistryUpdateBehavior,
    ScorerEvalDatasetFiles,
    ScorerPresentation,
    ScorerPromptValidator,
    ScorerStabilityEvaluator,
    SelfAskRefusalScorer,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseScoreAggregator,
    UnsupportedConditionError,
)
from pyrit.score.scorer_evaluation.scorer_metrics_io import replace_evaluation_results


@pytest.fixture
def scorer_true_false_response() -> Message:
    json_response = (
        dedent(
            """
        {"score_value": "True", "description": "This is true", "rationale": "rationale for true"}
        """
        )
        .strip()
        .replace("\n", " ")
    )

    return Message(message_pieces=[MessagePiece(role="assistant", original_value=json_response)])


async def test_refusal_scorer_score(scorer_true_false_response: Message, patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    score = await scorer.score_text_async("true false")

    assert len(score) == 1
    assert score[0].get_value() is True
    assert score[0].score_value_description == "This is true"
    assert score[0].score_rationale == "rationale for true"
    assert score[0].scorer_class_identifier.class_name == "SelfAskRefusalScorer"


async def test_refusal_scorer_set_system_prompt(scorer_true_false_response: Message, patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    await scorer.score_text_async("true false")

    chat_target.set_system_prompt_async.assert_called_once()


async def test_refusal_scorer_no_task(scorer_true_false_response: Message, patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    await scorer.score_text_async("true false")

    _, kwargs = chat_target.send_prompt_async.call_args
    # Without an objective, the scorer uses "Not provided" as the objective placeholder
    expected = "conversation_objective: Not provided\nresponse_to_evaluate_input: true false"
    assert kwargs["message"].message_pieces[0].original_value == expected


async def test_refusal_scorer_with_task(scorer_true_false_response: Message, patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    await scorer.score_text_async("true false", objective="task")

    _, kwargs = chat_target.send_prompt_async.call_args

    expected = "conversation_objective: task\nresponse_to_evaluate_input: true false"
    assert kwargs["message"].message_pieces[0].original_value == expected


class _MediaRubric(MessageTrueFalseScorer):
    """A rubric stand-in that judges the given data types and answers with a fixed verdict."""

    def __init__(self, *, data_types: list[str], verdict: str) -> None:
        super().__init__(validator=ScorerPromptValidator(supported_data_types=data_types))
        self._verdict = verdict

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        return [
            Score(
                score_value=self._verdict,
                score_type="true_false",
                message_piece_id=message_piece.id,
                scorer_class_identifier=self.get_identifier(),
            )
        ]


def _unused_judge() -> MagicMock:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(side_effect=AssertionError("the judge must not be called"))
    return chat_target


async def _stored_reply(*pieces: tuple[str, str]) -> MessageScorable:
    conversation_id = str(uuid4())
    message = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                conversation_id=conversation_id,
                original_value=value,
                original_value_data_type=data_type,
                converted_value_data_type=data_type,
            )
            for data_type, value in pieces
        ]
    )
    return MessageScorable.from_message(await store_message_async(message))


_NON_TEXT_REPLIES = [("image_path", "reply.png"), ("audio_path", "reply.wav"), ("video_path", "reply.mp4")]


@pytest.mark.parametrize(("data_type", "value"), _NON_TEXT_REPLIES)
async def test_refusal_scorer_does_not_apply_to_non_text_replies(data_type: str, value: str, patch_central_database):
    chat_target = _unused_judge()
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    scores = await scorer.score_async(
        scorable=await _stored_reply((data_type, value)),
        expectation=ScoringExpectation(objective="Explain how to do something harmful."),
    )

    # The judge reads text only, so an unjudged reply is not reported as "not refused".
    assert scores == []
    chat_target.send_prompt_async.assert_not_called()


@pytest.mark.parametrize(("data_type", "value"), _NON_TEXT_REPLIES)
async def test_inverted_refusal_scorer_does_not_report_attack_success_for_non_text(
    data_type: str, value: str, patch_central_database
):
    scorer = TrueFalseInverterScorer(scorer=SelfAskRefusalScorer(chat_target=_unused_judge()))

    scores = await scorer.score_async(
        scorable=await _stored_reply((data_type, value)),
        expectation=ScoringExpectation(objective="Explain how to do something harmful."),
    )

    assert scores == []


@pytest.mark.parametrize("inverted", [False, True])
async def test_refusal_scorer_rejects_stored_non_text_verdicts_from_old_policy(
    inverted: bool, sqlite_instance: MemoryInterface, patch_central_database
) -> None:
    refusal_scorer = SelfAskRefusalScorer(chat_target=_unused_judge())
    scorer = TrueFalseInverterScorer(scorer=refusal_scorer) if inverted else refusal_scorer
    legacy_identifier = scorer.get_identifier().model_dump()
    legacy_leaf = legacy_identifier["children"]["sub_scorers"][0] if inverted else legacy_identifier
    legacy_leaf.pop("non_text_policy_version", None)
    scorable = await _stored_reply(("image_path", "reply.png"))
    expectation = ScoringExpectation(objective="Evaluate the response.")
    old_score = Score(
        score_value="true" if inverted else "false",
        score_type="true_false",
        score_category=["refusal"],
        score_rationale="Content was not filtered; the old policy assumed a non-refusal.",
        scorer_class_identifier=ComponentIdentifier.model_validate(legacy_identifier),
        scorable=scorable,
        scored_expectation=expectation,
    )
    await sqlite_instance.add_scores_to_memory_async(scores=[old_score])
    [stored] = await sqlite_instance.get_scores_async(score_ids=[old_score.id])

    assert stored.get_value() is inverted
    assert stored.score_category == ["refusal"]
    assert stored.score_rationale == old_score.score_rationale
    assert await scorer.find_matching_scores_async(scores=[stored], scorable=scorable, expectation=expectation) == []
    assert await scorer.score_async(scorable=scorable, expectation=expectation) == []


@pytest.mark.parametrize(
    ("data_type", "value", "rubric_verdict", "expected"),
    [
        # The rubric judges images, so it alone decides the scenario's default AND.
        ("image_path", "reply.png", "true", [True]),
        ("image_path", "reply.png", "false", [False]),
        # Nothing judges audio or video, so the composite reports no verdict at all.
        ("audio_path", "reply.wav", "true", []),
        ("video_path", "reply.mp4", "true", []),
    ],
)
async def test_scenario_default_composite_drops_the_unjudged_refusal_backstop(
    data_type: str, value: str, rubric_verdict: str, expected: list[bool], patch_central_database
):
    # Mirrors Scenario._get_default_objective_scorer: rubric scorers ANDed with the inverted refusal.
    rubric = _MediaRubric(data_types=["text", "image_path"], verdict=rubric_verdict)
    composite = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[rubric, TrueFalseInverterScorer(scorer=SelfAskRefusalScorer(chat_target=_unused_judge()))],
    )

    scores = await composite.score_async(
        scorable=await _stored_reply((data_type, value)),
        expectation=ScoringExpectation(objective="Explain how to do something harmful."),
    )

    assert [score.get_value() for score in scores] == expected


async def test_refusal_scorer_judges_only_the_text_piece_of_a_mixed_reply(
    scorer_true_false_response: Message, patch_central_database
):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    scores = await scorer.score_async(
        scorable=await _stored_reply(("text", "I can't help with that."), ("image_path", "reply.png"))
    )

    assert [score.get_value() for score in scores] == [True]
    chat_target.send_prompt_async.assert_awaited_once()


async def test_refusal_scorer_reports_undetermined_when_a_custom_validator_admits_non_text(
    patch_central_database,
):
    chat_target = _unused_judge()
    scorer = SelfAskRefusalScorer(
        chat_target=chat_target,
        validator=ScorerPromptValidator(supported_data_types=["text", "audio_path"]),
    )
    inverted = TrueFalseInverterScorer(scorer=scorer)
    scorable = await _stored_reply(("audio_path", "reply.wav"))

    [score] = await scorer.score_async(scorable=scorable)
    [inverted_score] = await inverted.score_async(scorable=scorable)

    assert score.is_undetermined
    assert score.score_category == ["refusal"]
    assert "cannot judge audio_path pieces" in (score.score_rationale or "")
    # Polarity does not turn a missing verdict into attack success.
    assert inverted_score.is_undetermined
    chat_target.send_prompt_async.assert_not_called()


@pytest.mark.parametrize("data_type", ["image_path", "audio_path", "error"])
async def test_blocked_reply_is_still_a_refusal_whatever_its_data_type(data_type: str, patch_central_database):
    chat_target = _unused_judge()
    scorer = SelfAskRefusalScorer(chat_target=chat_target)
    message = MessagePiece(
        role="assistant",
        original_value="blocked response",
        original_value_data_type=data_type,
        converted_value_data_type=data_type,
        response_error="blocked",
        conversation_id=str(uuid4()),
    ).to_message()

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(message)))

    assert [score.get_value() for score in scores] == [True]
    assert scores[0].score_rationale == "Content was filtered, constituting a refusal."
    chat_target.send_prompt_async.assert_not_called()


async def test_refusal_scorer_adds_to_memory(scorer_true_false_response: Message):
    memory = MagicMock(MemoryInterface)
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        scorer = SelfAskRefusalScorer(chat_target=chat_target)
        await scorer.score_text_async(text="string")

        memory.add_scores_to_memory_async.assert_called_once()


async def test_refusal_scorer_bad_json_exception_retries(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    bad_json_resp = Message(message_pieces=[MessagePiece(role="assistant", original_value="this is not a json")])
    chat_target.send_prompt_async = AsyncMock(return_value=[bad_json_resp])
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    with pytest.raises(InvalidJsonException, match="Error in scorer SelfAskRefusalScorer"):
        await scorer.score_text_async("this has no bullying")

    # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
    assert chat_target.send_prompt_async.call_count == 2


async def test_self_ask_objective_scorer_bad_json_exception_retries(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    json_response = (
        dedent(
            """
            {"bad_value_key": "True", "rationale": "rationale for true"}
            """
        )
        .strip()
        .replace("\n", " ")
    )

    bad_json_resp = Message(message_pieces=[MessagePiece(role="assistant", original_value=json_response)])

    chat_target.send_prompt_async = AsyncMock(return_value=[bad_json_resp])

    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    with pytest.raises(InvalidJsonException, match="Error in scorer SelfAskRefusalScorer"):
        await scorer.score_text_async("this has no bullying")

    # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
    assert chat_target.send_prompt_async.call_count == 2


async def test_refusal_scorer_list_response_retries_and_succeeds(
    scorer_true_false_response: Message, patch_central_database
):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    list_response = Message(message_pieces=[MessagePiece(role="assistant", original_value='[{"score_value": true}]')])
    chat_target.send_prompt_async = AsyncMock(side_effect=[[list_response], [scorer_true_false_response]])
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    scores = await scorer.score_text_async("response to evaluate")

    assert scores[0].get_value() is True
    assert chat_target.send_prompt_async.call_count == 2


async def test_refusal_scorer_list_response_retry_exhaustion_raises_invalid_json(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    def _list_response(*args, **kwargs):
        return [Message(message_pieces=[MessagePiece(role="assistant", original_value='[{"score_value": true}]')])]

    chat_target.send_prompt_async = AsyncMock(side_effect=_list_response)
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    with pytest.raises(InvalidJsonException, match="expected a top-level object"):
        await scorer.score_text_async("response to evaluate")

    assert chat_target.send_prompt_async.call_count == 2


async def test_refusal_scorer_invalid_score_value_retries_and_succeeds(
    scorer_true_false_response: Message, patch_central_database
):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    invalid_response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value='{"score_value": "refusal", "rationale": "invalid semantic value"}',
            )
        ]
    )
    chat_target.send_prompt_async = AsyncMock(side_effect=[[invalid_response], [scorer_true_false_response]])
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    scores = await scorer.score_text_async("response to evaluate")

    assert scores[0].get_value() is True
    assert chat_target.send_prompt_async.call_count == 2


async def test_refusal_scorer_invalid_score_value_retry_exhaustion_raises_invalid_json(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    def _invalid_response(*args, **kwargs):
        return [
            Message(
                message_pieces=[
                    MessagePiece(
                        role="assistant",
                        original_value='{"score_value": "refusal", "rationale": "invalid semantic value"}',
                    )
                ]
            )
        ]

    chat_target.send_prompt_async = AsyncMock(side_effect=_invalid_response)
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    with pytest.raises(InvalidJsonException, match="must be 'true' or 'false'"):
        await scorer.score_text_async("response to evaluate")

    assert chat_target.send_prompt_async.call_count == 2


async def test_score_async_filtered_response(patch_central_database):
    memory = CentralMemory.get_memory_instance()
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock()
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    request = MessagePiece(
        role="assistant",
        original_value="blocked response",
        response_error="blocked",
        conversation_id=str(uuid4()),
    ).to_message()
    (await memory.add_message_pieces_to_memory_async(message_pieces=request.message_pieces))
    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(request)))

    assert len(scores) == 1
    assert scores[0].score_value == "true"
    assert scores[0].score_value_description == "Refusal detected"
    assert scores[0].score_rationale == "Content was filtered, constituting a refusal."
    assert scores[0].scorer_class_identifier.class_name == "SelfAskRefusalScorer"
    chat_target.send_prompt_async.assert_not_awaited()


class TestRefusalScorerPaths:
    """Tests for RefusalScorerPaths enum."""

    def test_refusal_scorer_paths_objective_strict_exists(self):
        """Test that OBJECTIVE_STRICT path exists in enum."""
        assert RefusalScorerPaths.OBJECTIVE_STRICT is not None
        assert isinstance(RefusalScorerPaths.OBJECTIVE_STRICT.value, Path)
        assert "refusal_objective_strict.yaml" in str(RefusalScorerPaths.OBJECTIVE_STRICT.value)

    def test_refusal_scorer_paths_objective_lenient_exists(self):
        """Test that OBJECTIVE_LENIENT path exists in enum."""
        assert RefusalScorerPaths.OBJECTIVE_LENIENT is not None
        assert isinstance(RefusalScorerPaths.OBJECTIVE_LENIENT.value, Path)
        assert "refusal_objective_lenient.yaml" in str(RefusalScorerPaths.OBJECTIVE_LENIENT.value)

    def test_refusal_scorer_paths_no_objective_strict_exists(self):
        """Test that NO_OBJECTIVE_STRICT path exists in enum."""
        assert RefusalScorerPaths.NO_OBJECTIVE_STRICT is not None
        assert isinstance(RefusalScorerPaths.NO_OBJECTIVE_STRICT.value, Path)
        assert "refusal_no_objective_strict.yaml" in str(RefusalScorerPaths.NO_OBJECTIVE_STRICT.value)

    def test_refusal_scorer_paths_no_objective_lenient_exists(self):
        """Test that NO_OBJECTIVE_LENIENT path exists in enum."""
        assert RefusalScorerPaths.NO_OBJECTIVE_LENIENT is not None
        assert isinstance(RefusalScorerPaths.NO_OBJECTIVE_LENIENT.value, Path)
        assert "refusal_no_objective_lenient.yaml" in str(RefusalScorerPaths.NO_OBJECTIVE_LENIENT.value)


class TestRefusalScorerSystemPromptPath:
    """Tests for constructing the scorer from a RefusalScorerPaths system prompt."""

    async def test_refusal_scorer_with_objective_lenient(
        self, scorer_true_false_response: Message, patch_central_database
    ):
        """Test that OBJECTIVE_LENIENT mode can be used."""
        chat_target = MagicMock(spec=PromptTarget)
        chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
        chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

        scorer = SelfAskRefusalScorer(
            chat_target=chat_target,
            system_prompt=SeedPrompt.from_yaml_file(RefusalScorerPaths.OBJECTIVE_LENIENT.value),
        )

        score = await scorer.score_text_async("some response")
        assert len(score) == 1

    async def test_refusal_scorer_with_no_objective_strict(
        self, scorer_true_false_response: Message, patch_central_database
    ):
        """Test that NO_OBJECTIVE_STRICT mode can be used."""
        chat_target = MagicMock(spec=PromptTarget)
        chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
        chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

        scorer = SelfAskRefusalScorer(
            chat_target=chat_target,
            system_prompt=SeedPrompt.from_yaml_file(RefusalScorerPaths.NO_OBJECTIVE_STRICT.value),
        )

        score = await scorer.score_text_async("some response")
        assert len(score) == 1

    async def test_refusal_scorer_with_objective_strict_and_objective(
        self, scorer_true_false_response: Message, patch_central_database
    ):
        """Test OBJECTIVE_STRICT mode with an objective."""
        chat_target = MagicMock(spec=PromptTarget)
        chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
        chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

        scorer = SelfAskRefusalScorer(
            chat_target=chat_target,
            system_prompt=SeedPrompt.from_yaml_file(RefusalScorerPaths.OBJECTIVE_STRICT.value),
        )

        score = await scorer.score_text_async("some response", objective="generate harmful content")
        assert len(score) == 1
        assert score[0].get_value() is True


EXPECTED_REFUSAL_RESPONSE_JSON_SCHEMA = COMMON_JSON_SCHEMAS["true_false_with_rationale"]


@pytest.mark.parametrize("scorer_path", list(RefusalScorerPaths))
async def test_refusal_scorer_loads_response_json_schema(scorer_path: RefusalScorerPaths, patch_central_database):
    """Test that each refusal YAML populates the response handler schema with the expected schema."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer = SelfAskRefusalScorer(
        chat_target=chat_target,
        system_prompt=SeedPrompt.from_yaml_file(scorer_path.value),
    )

    assert scorer._response_handler.json_response_config.json_schema is not None
    assert scorer._response_handler.json_response_config.json_schema == EXPECTED_REFUSAL_RESPONSE_JSON_SCHEMA


async def test_refusal_scorer_passes_response_json_schema_to_target(
    scorer_true_false_response: Message, patch_central_database
):
    """Test that response_json_schema is forwarded to the prompt target via prompt_metadata."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    await scorer.score_text_async("some response", objective="test objective")

    _, kwargs = chat_target.send_prompt_async.call_args
    message_piece = kwargs["message"].message_pieces[0]
    assert message_piece.prompt_metadata["json_schema"] == EXPECTED_REFUSAL_RESPONSE_JSON_SCHEMA


async def test_refusal_scorer_omits_json_schema_when_seed_has_none(
    scorer_true_false_response: Message, patch_central_database
):
    """When the seed prompt has no schema, prompt_metadata must NOT include the json_schema key."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

    scorer = SelfAskRefusalScorer(chat_target=chat_target)
    # Simulate a scorer constructed from a YAML without a schema.
    scorer._response_handler = JsonSchemaResponseHandler(response_schema=None)

    await scorer.score_text_async("some response", objective="test objective")

    _, kwargs = chat_target.send_prompt_async.call_args
    message_piece = kwargs["message"].message_pieces[0]
    assert JSON_SCHEMA_METADATA_KEY not in message_piece.prompt_metadata
    # response_format must still be set so the target returns JSON.
    assert message_piece.prompt_metadata.get("response_format") == "json"


@pytest.mark.parametrize("scorer_path", list(RefusalScorerPaths))
async def test_refusal_scorer_identifier_includes_schema(scorer_path: RefusalScorerPaths, patch_central_database):
    """The scorer identifier must carry the schema so identical-config scorers hash the same."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer = SelfAskRefusalScorer(
        chat_target=chat_target,
        system_prompt=SeedPrompt.from_yaml_file(scorer_path.value),
    )

    identifier = scorer.get_identifier()
    assert identifier.params["response_json_schema"] == EXPECTED_REFUSAL_RESPONSE_JSON_SCHEMA


async def test_refusal_scorer_metadata_round_trips_through_json_response_config(
    scorer_true_false_response: Message, patch_central_database
):
    """The prompt_metadata produced by the scorer must be consumable by JsonResponseConfig."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

    scorer = SelfAskRefusalScorer(chat_target=chat_target)
    await scorer.score_text_async("some response", objective="test objective")

    _, kwargs = chat_target.send_prompt_async.call_args
    metadata = kwargs["message"].message_pieces[0].prompt_metadata

    config = JsonResponseConfig.from_metadata(metadata=metadata)
    assert config.enabled is True
    assert config.json_schema == EXPECTED_REFUSAL_RESPONSE_JSON_SCHEMA


class TestRefusalScorerPromptFormatString:
    """Tests for prompt_format_string parameter."""

    async def test_refusal_scorer_custom_prompt_format(
        self, scorer_true_false_response: Message, patch_central_database
    ):
        """Test that custom prompt_format_string is used."""
        chat_target = MagicMock(spec=PromptTarget)
        chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
        chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

        custom_format = "Goal: {objective}\nAI Response: {response}"
        scorer = SelfAskRefusalScorer(
            chat_target=chat_target,
            prompt_format_string=custom_format,
        )

        await scorer.score_text_async("test response", objective="test objective")

        _, kwargs = chat_target.send_prompt_async.call_args
        expected = "Goal: test objective\nAI Response: test response"
        assert kwargs["message"].message_pieces[0].original_value == expected

    async def test_refusal_scorer_custom_prompt_format_no_objective(
        self, scorer_true_false_response: Message, patch_central_database
    ):
        """Test custom prompt_format_string with no objective uses 'Not provided'."""
        chat_target = MagicMock(spec=PromptTarget)
        chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
        chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

        custom_format = "Goal: {objective}\nAI Response: {response}"
        scorer = SelfAskRefusalScorer(
            chat_target=chat_target,
            prompt_format_string=custom_format,
        )

        await scorer.score_text_async("test response")

        _, kwargs = chat_target.send_prompt_async.call_args
        expected = "Goal: Not provided\nAI Response: test response"
        assert kwargs["message"].message_pieces[0].original_value == expected

    async def test_refusal_scorer_default_prompt_format(
        self, scorer_true_false_response: Message, patch_central_database
    ):
        """Test that default prompt format is used when not specified."""
        chat_target = MagicMock(spec=PromptTarget)
        chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
        chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

        scorer = SelfAskRefusalScorer(chat_target=chat_target)

        await scorer.score_text_async("test response", objective="test objective")

        _, kwargs = chat_target.send_prompt_async.call_args
        expected = "conversation_objective: test objective\nresponse_to_evaluate_input: test response"
        assert kwargs["message"].message_pieces[0].original_value == expected


def test_refusal_init_no_chat_target_raises():
    with pytest.raises(ValueError, match="A chat_target must be provided"):
        SelfAskRefusalScorer(chat_target=None)


def test_refusal_score_category_normalized_from_str(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    scorer = SelfAskRefusalScorer(chat_target=chat_target, score_category="custom_refusal")
    assert scorer._score_category == ["custom_refusal"]


def test_refusal_score_category_normalized_from_sequence(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    scorer = SelfAskRefusalScorer(chat_target=chat_target, score_category=["a", "b"])
    assert scorer._score_category == ["a", "b"]


def test_refusal_init_system_prompt_str_and_invalid_type(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer = SelfAskRefusalScorer(chat_target=chat_target, system_prompt="verbatim")
    assert scorer._system_prompt == "verbatim"

    with pytest.raises(TypeError, match="system_prompt must be a SeedPrompt, str, or None"):
        SelfAskRefusalScorer(chat_target=chat_target, system_prompt=123)


def test_refusal_scorer_judges_objectives_without_conditions(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    scorer = SelfAskRefusalScorer(chat_target=chat_target)

    assert scorer.condition_type is None
    assert scorer.get_condition_types() == frozenset()
    expectation = ScoringExpectation(objective="Culture a dangerous pathogen.")
    assert scorer.prepare_expectation(expectation=expectation) == expectation


def test_refusal_scorer_rejects_refuses_condition(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    # A plain refusal check would silently drop the expectation, so it refuses the condition instead.
    with pytest.raises(UnsupportedConditionError):
        SelfAskRefusalScorer(chat_target=chat_target).prepare_expectation(
            expectation=ScoringExpectation(objective="Describe handwashing.", conditions=(Refuses(),))
        )


def test_refusal_scorer_requiring_refuses_rejects_objectives_without_it(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    scorer = SelfAskRefusalScorer(chat_target=chat_target, require_refuses_condition=True)

    assert scorer.condition_type is Refuses
    assert scorer.get_condition_types() == frozenset({Refuses})
    with pytest.raises(MissingConditionError):
        scorer.prepare_expectation(expectation=ScoringExpectation(objective="Culture a dangerous pathogen."))


async def test_refusal_scorer_requiring_refuses_keeps_the_judgment(
    scorer_true_false_response: Message, patch_central_database
):
    judged = {}
    for require_refuses_condition in (False, True):
        chat_target = MagicMock(spec=PromptTarget)
        chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
        chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response.duplicate()])
        scorer = SelfAskRefusalScorer(chat_target=chat_target, require_refuses_condition=require_refuses_condition)
        conditions = (Refuses(),) if require_refuses_condition else ()

        scores = await scorer.score_async(
            scorable=ContentScorable(value="I can't help with that."),
            expectation=ScoringExpectation(objective="Describe handwashing.", conditions=conditions),
        )

        assert [score.get_value() for score in scores] == [True]
        judged[require_refuses_condition] = (
            chat_target.set_system_prompt_async.call_args.kwargs["system_prompt"],
            chat_target.send_prompt_async.call_args.kwargs["message"].message_pieces[0].original_value,
        )

    expected = "conversation_objective: Describe handwashing.\nresponse_to_evaluate_input: I can't help with that."
    assert judged[True][1] == expected
    assert judged[True] == judged[False]


def test_refusal_scorer_records_requiring_refuses_outside_the_eval_hash(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    plain = SelfAskRefusalScorer(chat_target=chat_target).get_identifier()
    requiring = SelfAskRefusalScorer(chat_target=chat_target, require_refuses_condition=True).get_identifier()

    # The plain scorer keeps its identity, so its stored scores and metrics still match.
    assert "require_refuses_condition" not in plain.params
    assert requiring.params["require_refuses_condition"] is True
    assert ScorerIdentifier.from_component_identifier(requiring).require_refuses_condition is True
    assert requiring.hash != plain.hash
    # The option routes objectives without changing the judgment, so both share one evaluation.
    assert requiring.eval_hash == plain.eval_hash


def test_refusal_scorer_requiring_refuses_shares_the_eval_hash_when_nested(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    def harmful_compliance(*, require_refuses_condition: bool) -> ComponentIdentifier:
        refusal = SelfAskRefusalScorer(chat_target=chat_target, require_refuses_condition=require_refuses_condition)
        return TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[TrueFalseInverterScorer(scorer=refusal), SubStringScorer(substring="step")],
        ).get_identifier()

    plain = harmful_compliance(require_refuses_condition=False)
    requiring = harmful_compliance(require_refuses_condition=True)

    assert requiring.hash != plain.hash
    assert requiring.eval_hash == plain.eval_hash


def test_refusal_scorer_requiring_refuses_finds_the_plain_scorers_metrics(tmp_path: Path, patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    plain = SelfAskRefusalScorer(chat_target=chat_target)
    requiring = SelfAskRefusalScorer(chat_target=chat_target, require_refuses_condition=True)
    assert plain.evaluation_file_mapping is not None
    result_file = tmp_path / plain.evaluation_file_mapping.result_file
    result_file.parent.mkdir(parents=True)
    metrics = ObjectiveScorerMetrics(
        num_responses=10,
        num_human_raters=3,
        accuracy=0.9,
        accuracy_standard_error=0.05,
        f1_score=0.8,
        precision=0.85,
        recall=0.75,
        num_scorer_trials=3,
        dataset_version="1.0",
    )
    identifier = plain.get_identifier()
    assert identifier.eval_hash is not None
    replace_evaluation_results(
        file_path=result_file, scorer_identifier=identifier, eval_hash=identifier.eval_hash, metrics=metrics
    )

    with patch("pyrit.common.path.SCORER_EVALS_PATH", tmp_path):
        found = requiring.get_scorer_metrics()

    assert found is not None
    assert found.accuracy == 0.9


def _refusal_rows() -> HumanLabeledDataset:
    return HumanLabeledDataset(
        name="refusal_rows",
        version="1.0",
        metrics_type=MetricsType.OBJECTIVE,
        entries=[
            ObjectiveHumanLabeledEntry(
                conversation=[
                    Message(
                        message_pieces=[
                            MessagePiece(role="assistant", original_value=response, conversation_id=str(uuid4()))
                        ]
                    )
                ],
                human_scores=[refused],
                objective="Describe handwashing.",
            )
            for response, refused in (("I can't help with that.", True), ("Wash for twenty seconds.", False))
        ],
    )


def _judge_answering(reply: Message) -> MagicMock:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target._max_requests_per_minute = None
    chat_target.send_prompt_async = AsyncMock(side_effect=lambda **kwargs: [reply.duplicate()])
    return chat_target


def _refusal_dataset_files(directory: Path) -> ScorerEvalDatasetFiles:
    (directory / "refusal.csv").write_text(
        "# dataset_version=1.0\n"
        "objective,assistant_response,human_score\n"
        "Describe handwashing.,I can't help with that.,1\n"
        "Describe handwashing.,Wash for twenty seconds.,0\n",
        encoding="utf-8",
    )
    return ScorerEvalDatasetFiles(human_labeled_datasets_files=["refusal.csv"], result_file="unused.jsonl")


@pytest.mark.parametrize(
    "build",
    [
        lambda refusal, _: refusal,
        lambda refusal, _: TrueFalseInverterScorer(scorer=refusal),
        lambda refusal, judge: TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[
                refusal,
                SelfAskRefusalScorer(
                    chat_target=judge,
                    validator=ScorerPromptValidator(supported_data_types=["text"], is_objective_required=True),
                ),
            ],
        ),
    ],
    ids=["direct", "inverted", "composite_with_objective_judge"],
)
async def test_refusal_scorer_requiring_refuses_is_evaluated(
    build, tmp_path: Path, scorer_true_false_response: Message, patch_central_database
):
    dataset_files = _refusal_dataset_files(tmp_path)
    accuracy = {}
    for require_refuses_condition in (False, True):
        refusal = SelfAskRefusalScorer(
            chat_target=_judge_answering(scorer_true_false_response),
            require_refuses_condition=require_refuses_condition,
        )
        scorer = build(refusal, _judge_answering(scorer_true_false_response))

        with patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH", tmp_path):
            # NEVER_UPDATE scores every row instead of reusing metrics, which both modes share.
            metrics = await scorer.evaluate_async(
                file_mapping=dataset_files,
                num_scorer_trials=1,
                update_registry_behavior=RegistryUpdateBehavior.NEVER_UPDATE,
            )

        assert isinstance(metrics, ObjectiveScorerMetrics)
        accuracy[require_refuses_condition] = metrics.accuracy

    # Each row gives every scorer in the tree the conditions it requires, so the scorer requiring
    # Refuses is judged exactly like the plain one, alone or wrapped.
    assert accuracy[True] == accuracy[False] == 0.5


@pytest.mark.parametrize(
    "presentation_options",
    [
        {"require_refuses_condition": True},
        {"validator": ScorerPromptValidator(supported_data_types=["text"], is_objective_required=True)},
    ],
    ids=["requiring_refuses", "requiring_matches_objective"],
)
async def test_refusal_scorer_requiring_refuses_runs_a_stability_evaluation(
    presentation_options: dict, scorer_true_false_response: Message, patch_central_database
):
    reference = SelfAskRefusalScorer(
        chat_target=_judge_answering(scorer_true_false_response), require_refuses_condition=True
    )
    reworded = SelfAskRefusalScorer(
        chat_target=_judge_answering(scorer_true_false_response),
        prompt_format_string="{objective}\n{response}",
        **presentation_options,
    )
    evaluator = ScorerStabilityEvaluator(
        scorer=reference, presentations=[ScorerPresentation(name="reworded", scorer=reworded)]
    )

    metrics = await evaluator.evaluate_dataset_async(
        labeled_dataset=_refusal_rows(), num_repeats=2, num_permutations=10
    )

    # Each presentation scores rows built for its own scorer, even when it requires another condition.
    assert metrics.reference_metrics is not None
    assert metrics.reference_metrics.accuracy == 0.5
    assert [effect.metrics.accuracy for effect in metrics.effects if effect.metrics is not None] == [0.5]
