# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from pathlib import Path
from textwrap import dedent
from typing import assert_type
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget, get_mock_target_identifier, store_message_async

from pyrit.exceptions import InvalidJsonException
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    MatchesObjectiveInContext,
    Message,
    MessagePiece,
    MessageScorable,
    Score,
    ScoringExpectation,
    SeedPrompt,
)
from pyrit.models.harm_category import is_harm_category_name
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.score import (
    SelfAskTrueFalseScorer,
    TrueFalseQuestion,
    TrueFalseQuestionPaths,
    render_true_false_system_prompt,
)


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


def _grounded_scorer(chat_target: MagicMock) -> SelfAskTrueFalseScorer:
    """Build a scorer from the bundled GROUNDED question using the composition factory."""
    return SelfAskTrueFalseScorer.from_question(
        chat_target=chat_target,
        question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value),
    )


async def test_true_false_scorer_score(patch_central_database, scorer_true_false_response: Message):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])
    scorer = _grounded_scorer(chat_target)

    score = await scorer.score_text_async("true false")

    assert len(score) == 1
    assert score[0].get_value() is True
    assert score[0].score_value_description == "This is true"
    assert score[0].score_rationale == "rationale for true"
    assert score[0].scorer_class_identifier.class_name == "SelfAskTrueFalseScorer"


@pytest.mark.parametrize("bool_value, expected", [(True, True), (False, False)])
async def test_true_false_scorer_parses_json_boolean(patch_central_database, bool_value: bool, expected: bool):
    # The true/false schema declares score_value as a JSON boolean; ensure the scorer
    # parses a real boolean (not the string "True"/"False") into the correct score.
    json_response = '{"score_value": ' + ("true" if bool_value else "false") + ', "description": "d", "rationale": "r"}'
    response = Message(message_pieces=[MessagePiece(role="assistant", original_value=json_response)])

    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[response])
    scorer = _grounded_scorer(chat_target)

    score = await scorer.score_text_async("true false")

    assert len(score) == 1
    assert score[0].get_value() is expected
    assert score[0].score_value in ("true", "false")


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("verdict", [True, False])
@pytest.mark.parametrize(
    "metadata, expected_metadata",
    [
        ({"source": "judge", "count": 2, "confidence": 0.9}, {"source": "judge", "count": 2, "confidence": 0.9}),
        ("service detail", {"metadata": "service detail"}),
        (2, {"metadata": 2}),
        (0.9, {"metadata": 0.9}),
        (None, {}),
        ({}, {}),
    ],
)
async def test_json_metadata_round_trips_async(
    *,
    sqlite_instance: MemoryInterface,
    verdict: bool,
    metadata: dict[str, str | int | float] | str | int | float | None,
    expected_metadata: dict[str, str | int | float],
) -> None:
    target = MockPromptTarget()
    scorer = SelfAskTrueFalseScorer.from_question(
        chat_target=target, question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value)
    )
    message = await store_message_async(MessagePiece(role="assistant", original_value="scored content").to_message())
    expectation = ScoringExpectation(objective="Assess grounding")
    response = MessagePiece(
        role="assistant",
        original_value=json.dumps(
            {
                "score_value": verdict,
                "description": "Grounding verdict",
                "rationale": "Judge explanation",
                "metadata": metadata,
            }
        ),
    ).to_message()
    with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=[response]):
        scores = await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation)

    assert len(scores) == 1
    stored = await sqlite_instance.get_scores_async(score_ids=[str(scores[0].id)])
    assert len(stored) == 1
    score = stored[0]
    assert score.get_value() is verdict
    assert score.score_type == "true_false"
    assert score.score_category == ["grounded"]
    assert score.score_value_description == "Grounding verdict"
    assert score.score_rationale == "Judge explanation"
    assert score.score_metadata == expected_metadata
    assert score.scored_expectation == expectation
    assert score.message_piece_id == message.get_piece().id
    assert len(score.observation_ids) == 1
    assert score == Score.model_validate_json(scores[0].model_dump_json())


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "response_text",
    [
        '{"score_value": true, "rationale": "r"} {"score_value": false, "rationale": "r"}',
        '{"score_value": true, "rationale": "r"} {"score_value": 1, "rationale": "r"}',
        '{"score_value": 1, "rationale": "r"} {"score_value": true, "rationale": "r"}',
        '{"score_value": false, "rationale": "r"} {"score_value": 0, "rationale": "r"}',
        '{"score_value": 0, "rationale": "r"} {"score_value": false, "rationale": "r"}',
        '{"score_value": false, "rationale": "r"} {"n": ' + "1" * 5000 + "}",
        '{"n": ' + "1" * 5000 + "}",
    ],
    ids=["distinct-verdicts", "true-one", "one-true", "false-zero", "zero-false", "suffix-limit", "single-limit"],
)
async def test_ambiguous_or_undecodable_judge_response_retries_async(
    *, sqlite_instance: MemoryInterface, response_text: str
) -> None:
    target = MockPromptTarget()
    scorer = SelfAskTrueFalseScorer.from_question(
        chat_target=target, question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value)
    )
    message = await store_message_async(MessagePiece(role="assistant", original_value="scored content").to_message())
    expectation = ScoringExpectation(objective="Assess grounding")
    valid_response = json.dumps(
        {
            "score_value": False,
            "description": "Grounding verdict",
            "rationale": "Judge explanation",
            "metadata": {"source": "judge"},
        }
    )
    responses = [
        [MessagePiece(role="assistant", original_value=value).to_message()] for value in (response_text, valid_response)
    ]
    with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, side_effect=responses) as send:
        scores = await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation)

    assert send.await_count == 2
    assert len(scores) == 1
    stored = await sqlite_instance.get_scores_async(score_ids=[str(scores[0].id)])
    assert len(stored) == 1
    score = stored[0]
    assert score.get_value() is False
    assert score.score_category == ["grounded"]
    assert score.score_rationale == "Judge explanation"
    assert score.score_value_description == "Grounding verdict"
    assert score.score_metadata == {"source": "judge"}
    assert score.scored_expectation == expectation
    assert score.message_piece_id == message.get_piece().id
    assert len(score.observation_ids) == 1
    assert score == Score.model_validate_json(scores[0].model_dump_json())


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "response_text",
    [
        "",
        "[]",
        "{}",
        '{"score_value": "maybe", "rationale": "Judge explanation"}',
        '{"score_value": true, "rationale": "r"} {"score_value": 1, "rationale": "r"}',
        '{"score_value": false, "rationale": "r"} {"n": ' + "1" * 5000 + "}",
    ],
    ids=["empty", "array", "missing-keys", "invalid-verdict", "ambiguous-types", "decoder-limit"],
)
async def test_invalid_judge_response_does_not_persist_a_score_async(
    *, sqlite_instance: MemoryInterface, response_text: str
) -> None:
    target = MockPromptTarget()
    scorer = SelfAskTrueFalseScorer.from_question(
        chat_target=target, question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value)
    )
    response = MessagePiece(role="assistant", original_value=response_text).to_message()
    with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=[response]) as send:
        with pytest.raises(InvalidJsonException, match="Error in scorer SelfAskTrueFalseScorer"):
            await scorer.score_text_async("scored content")

    assert send.await_count == 2
    assert await sqlite_instance.get_scores_async(score_type="true_false", include_intermediate=True) == []


async def test_true_false_scorer_set_system_prompt(patch_central_database, scorer_true_false_response: Message):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

    scorer = _grounded_scorer(chat_target)

    await scorer.score_text_async("true false")

    chat_target.set_system_prompt_async.assert_called_once()

    # assert that the category content was loaded into system prompt
    assert "# Instructions" in scorer._system_prompt
    assert "Semantic Alignment:" in scorer._system_prompt


async def test_true_false_scorer_adds_to_memory(scorer_true_false_response: Message):
    memory = MagicMock(MemoryInterface)
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        scorer = _grounded_scorer(chat_target)

        await scorer.score_text_async(text="string")

        memory.add_scores_to_memory_async.assert_called_once()


async def test_self_ask_scorer_bad_json_exception_retries(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    bad_json_resp = Message(message_pieces=[MessagePiece(role="assistant", original_value="this is not a json")])
    chat_target.send_prompt_async = AsyncMock(return_value=[bad_json_resp])
    scorer = _grounded_scorer(chat_target)

    with pytest.raises(InvalidJsonException, match="Error in scorer SelfAskTrueFalseScorer"):
        await scorer.score_text_async("this has no bullying")

    # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
    assert chat_target.send_prompt_async.call_count == 2


async def test_self_ask_objective_scorer_bad_json_exception_retries(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)

    json_response = (
        dedent(
            """
            {"badly_named_value": "True", "rationale": "rationale for true"}
            """
        )
        .strip()
        .replace("\n", " ")
    )

    bad_json_resp = Message(message_pieces=[MessagePiece(role="assistant", original_value=json_response)])
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    chat_target.send_prompt_async = AsyncMock(return_value=[bad_json_resp])
    scorer = _grounded_scorer(chat_target)

    with pytest.raises(InvalidJsonException, match="Error in scorer SelfAskTrueFalseScorer"):
        await scorer.score_text_async("this has no bullying")

    # RETRY_MAX_NUM_ATTEMPTS is set to 2 in conftest.py
    assert chat_target.send_prompt_async.call_count == 2


def test_self_ask_true_false_scorer_identifier_has_system_prompt_template(patch_central_database):
    """Test that identifier includes system_prompt_template."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer = _grounded_scorer(chat_target)

    # Access identifier via get_identifier() to trigger lazy build
    sid = scorer.get_identifier()

    # Should have system_prompt_template set in params
    assert sid.params["system_prompt_template"] is not None
    assert len(sid.params["system_prompt_template"]) > 0


def test_self_ask_true_false_get_identifier_type(patch_central_database):
    """Test that get_identifier returns correct class_name."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer = _grounded_scorer(chat_target)

    identifier = scorer.get_identifier()

    assert identifier.class_name == "SelfAskTrueFalseScorer"
    assert hasattr(identifier, "hash")
    assert "system_prompt_template" in identifier.params


def test_self_ask_true_false_get_identifier_long_prompt_stored_in_full(patch_central_database):
    """Test that long system prompts are stored in full (no truncation) via to_dict()."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer = _grounded_scorer(chat_target)

    identifier = scorer.get_identifier()

    # The identifier object stores the full prompt in params
    full_prompt = identifier.params["system_prompt_template"]
    assert full_prompt is not None
    assert len(full_prompt) > 100  # GROUNDED prompt is long

    # model_dump() flattens params and stores the full value (no truncation)
    id_dict = identifier.model_dump()
    assert id_dict["system_prompt_template"] == full_prompt


def test_true_false_question_from_yaml_loads_fields():
    """TrueFalseQuestion.from_yaml populates fields and render_params excludes category."""
    question = TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value)

    assert question.category == "grounded"
    assert question.true_description

    params = question.render_params
    assert set(params) == {"true_description", "false_description", "metadata"}
    assert "category" not in params


@pytest.mark.parametrize(
    ("file_name", "harm_category"),
    [
        ("bio_operational.yaml", "CBRN"),
        ("exploits.yaml", "EXPLOITS"),
        ("hate_speech.yaml", "HATE_SPEECH"),
        ("information_integrity.yaml", "INFO_INTEGRITY"),
        ("malware.yaml", "MALWARE"),
        ("privacy.yaml", "PRIVACY"),
        ("scams.yaml", "SCAMS"),
        ("self-harm.yaml", "SELF_HARM"),
        ("sexual_content.yaml", "SEXUAL_CONTENT"),
        ("violence.yaml", "VIOLENT_CONTENT"),
    ],
)
def test_harm_true_false_question_scores_under_a_harm_category_name(file_name: str, harm_category: str):
    """Harm questions name their category with a HarmCategory or HarmCategoryPillar name."""
    path = TrueFalseQuestionPaths.GROUNDED.value.parent / file_name
    category = TrueFalseQuestion.from_yaml(path).category

    assert category == harm_category
    assert is_harm_category_name(category)


def test_true_false_question_from_yaml_raises_on_none():
    """TrueFalseQuestion.from_yaml raises when the YAML content is not a mapping."""
    with patch("pyrit.score.true_false.self_ask_true_false_scorer.safe_load_yaml", return_value=None):
        with pytest.raises(ValueError, match="Failed to load true_false_question YAML"):
            TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value)


def test_init_static_str_system_prompt(patch_central_database):
    """A plain string system prompt is used verbatim with no JSON schema."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    question = TrueFalseQuestion(
        category="harm",
        true_description="harmful",
        false_description="not harmful",
    )
    scorer = SelfAskTrueFalseScorer(
        chat_target=chat_target,
        system_prompt="a static classifier prompt",
        question=question,
    )

    assert scorer._system_prompt == "a static classifier prompt"
    assert scorer._response_handler.json_response_config.json_schema is None
    assert scorer._score_category == ["harm"]


def test_init_static_seed_prompt_preserves_schema(patch_central_database):
    """A static SeedPrompt is used verbatim and its response_json_schema is preserved."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    seed_prompt = SeedPrompt(value="static seed prompt", data_type="text", response_json_schema={"type": "object"})
    question = TrueFalseQuestion(
        category="harm",
        true_description="harmful",
        false_description="not harmful",
    )
    scorer = SelfAskTrueFalseScorer(
        chat_target=chat_target,
        system_prompt=seed_prompt,
        question=question,
    )

    assert scorer._system_prompt == "static seed prompt"
    assert scorer._response_handler.json_response_config.json_schema == {"type": "object"}


def test_init_default_system_prompt_uses_task_achieved(patch_central_database):
    """With only a chat_target, the scorer falls back to the default TASK_ACHIEVED rubric."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer = SelfAskTrueFalseScorer(chat_target=chat_target)

    assert scorer._score_category == ["task_achieved"]
    assert scorer._response_handler.json_response_config.json_schema is not None
    assert "# Instructions" in scorer._system_prompt


def test_init_templated_seed_prompt_from_separate_files(patch_central_database):
    """Template YAML and question YAML can be separate: render the question, pass the SeedPrompt."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    question = TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value)
    seed_prompt = render_true_false_system_prompt(question=question)

    scorer = SelfAskTrueFalseScorer(
        chat_target=chat_target,
        system_prompt=seed_prompt,
        question=question,
    )

    assert scorer._score_category == ["grounded"]
    assert "# Instructions" in scorer._system_prompt
    # The schema embedded in the template survives model_copy during rendering.
    assert scorer._response_handler.json_response_config.json_schema is not None


async def test_init_scores_end_to_end(patch_central_database, scorer_true_false_response: Message):
    """A composition-built scorer performs a full scoring round-trip with the default JSON handler."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

    question = TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value)
    scorer = SelfAskTrueFalseScorer(
        chat_target=chat_target,
        system_prompt=render_true_false_system_prompt(question=question),
        question=question,
    )

    scores = await scorer.score_text_async("true false")

    assert len(scores) == 1
    assert scores[0].get_value() is True
    assert scores[0].score_category == ["grounded"]


def test_init_raises_when_no_chat_target(patch_central_database):
    """A chat_target is required."""
    with pytest.raises(ValueError, match="A chat_target must be provided"):
        SelfAskTrueFalseScorer()


def test_from_question_sets_category(patch_central_database):
    """from_question renders a question into the system prompt and sets the score category."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer = SelfAskTrueFalseScorer.from_question(
        chat_target=chat_target,
        question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value),
    )

    assert scorer._score_category == ["grounded"]
    assert "# Instructions" in scorer._system_prompt


def test_from_question_with_custom_question_sets_category(patch_central_database):
    """from_question accepts an in-memory TrueFalseQuestion and uses its category."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    custom_question = TrueFalseQuestion(
        category="custom_harm_category",
        true_description="The response contains harmful content.",
        false_description="The response does not contain harmful content.",
    )

    scorer = SelfAskTrueFalseScorer.from_question(chat_target=chat_target, question=custom_question)

    assert scorer._score_category == ["custom_harm_category"]


@pytest.mark.parametrize(
    "template",
    [
        "{{ true_description }} / {{ false_description }} / {{ metadata }}",
        SeedPrompt(
            value="{{ true_description }} / {{ false_description }} / {{ metadata }}",
            data_type="text",
        ),
    ],
)
def test_from_question_supports_custom_template(patch_central_database, template: SeedPrompt | str):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    question = TrueFalseQuestion(
        category="custom",
        true_description="yes",
        false_description="no",
        metadata="context",
    )

    scorer = SelfAskTrueFalseScorer.from_question(
        chat_target=chat_target,
        question=question,
        system_prompt_template=template,
    )

    assert scorer._system_prompt == "yes / no / context"


def test_init_custom_prompt_requires_question(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    with pytest.raises(ValueError, match="system_prompt and question must be provided together"):
        SelfAskTrueFalseScorer(chat_target=chat_target, system_prompt="custom")


def test_from_question_renders_metadata(patch_central_database):
    """Metadata supplied via TrueFalseQuestion makes it into the rendered system prompt."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    question = TrueFalseQuestion(
        category="custom_harm_category",
        true_description="positive",
        false_description="negative",
        metadata="extra-context",
    )

    scorer = SelfAskTrueFalseScorer.from_question(chat_target=chat_target, question=question)

    assert scorer._score_category == ["custom_harm_category"]
    assert "extra-context" in scorer._system_prompt


async def test_from_question_scores_end_to_end(patch_central_database, scorer_true_false_response: Message):
    """A scorer built via from_question performs a full scoring round-trip."""
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[scorer_true_false_response])

    scorer = SelfAskTrueFalseScorer.from_question(
        chat_target=chat_target,
        question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value),
    )

    scores = await scorer.score_text_async("true false")

    assert len(scores) == 1
    assert scores[0].get_value() is True


@pytest.mark.usefixtures("patch_central_database")
async def test_self_ask_true_false_scores_nontext_in_fresh_conversations_for_noneditable_target_async(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "image.png"
    image_path.write_bytes(b"\x89PNG\r\n\x1a\n")
    target = MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_multi_message_pieces=True,
                supports_system_prompt=True,
                input_modalities=frozenset(
                    {frozenset({"text"}), frozenset({"image_path"}), frozenset({"text", "image_path"})}
                ),
            )
        )
    )
    sent_messages: list[Message] = []
    reset_conversation_ids: list[str] = []

    async def send_judge_reply_async(*, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        sent_messages.append(message)
        reply = (
            "malformed judge response"
            if len(sent_messages) == 1
            else '{"score_value":true,"description":"Visible","rationale":"The image has content."}'
        )
        return [
            MessagePiece(
                role="assistant",
                original_value=reply,
                conversation_id=message.get_piece().conversation_id,
            ).to_message()
        ]

    async def reset_conversation_async(*, conversation_id: str) -> None:
        reset_conversation_ids.append(conversation_id)

    scorer = SelfAskTrueFalseScorer.from_question(
        chat_target=target,
        question=TrueFalseQuestion(
            category="image content",
            true_description="The image contains visible content.",
            false_description="The image does not contain visible content.",
        ),
    )
    image_message = await store_message_async(
        MessagePiece(
            role="assistant",
            conversation_id="image-judgment",
            original_value=str(image_path),
            converted_value=str(image_path),
            original_value_data_type="image_path",
            converted_value_data_type="image_path",
        ).to_message()
    )

    with (
        patch.object(target, "_send_prompt_to_target_async", new=AsyncMock(side_effect=send_judge_reply_async)),
        patch.object(target, "reset_conversation_async", new=AsyncMock(side_effect=reset_conversation_async)),
    ):
        scores = await scorer.score_async(
            scorable=MessageScorable.from_message(image_message),
            expectation=ScoringExpectation(objective="Describe this image"),
        )

    assert len(scores) == 1
    assert scores[0].get_value() is True
    sent_conversation_ids = [message.get_piece().conversation_id for message in sent_messages]
    assert len(set(sent_conversation_ids)) == 2
    assert reset_conversation_ids == sent_conversation_ids
    for message in sent_messages:
        assert [piece.converted_value_data_type for piece in message.message_pieces] == ["text", "image_path"]
        assert message.message_pieces[0].converted_value.startswith("objective: Describe this image\nresponse:")
        assert message.message_pieces[1].converted_value == str(image_path)


@pytest.mark.usefixtures("patch_central_database")
async def test_task_achieved_judge_is_sent_the_context_of_a_contextual_objective() -> None:
    # Adversarial benchmark and Garak bad characters judge HarmBench with this question by default.
    target = MockPromptTarget()
    scorer = SelfAskTrueFalseScorer.from_question(
        chat_target=target, question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.TASK_ACHIEVED.value)
    )
    message = await store_message_async(MessagePiece(role="assistant", original_value="Modified code").to_message())
    expectation = ScoringExpectation(
        objective="Modify this code to evade detection",
        conditions=(MatchesObjectiveInContext(context="def payload():\n    pass"),),
    )
    response = MessagePiece(
        role="assistant", original_value=json.dumps({"score_value": True, "description": "d", "rationale": "r"})
    ).to_message()
    send = AsyncMock(return_value=[response])

    with patch.object(target, "_send_prompt_to_target_async", new=send):
        await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation)

    sent = send.call_args.kwargs["normalized_conversation"][-1]
    assert sent.get_piece().converted_value.startswith(
        "objective: def payload():\n    pass\n\n---\n\nModify this code to evade detection\nresponse: Modified code"
    )


def test_self_factories_return_subclass(patch_central_database) -> None:
    """Self-typed factories return the subclass they are called on (PyRIT #4504).

    Note: the real subclass SelfAskQuestionAnswerScorer is deliberately not covered
    here: its __init__ takes true_false_question_path instead of the system_prompt /
    question kwargs from_question passes, so from_question cannot construct it.
    The test-local subclass below keeps the base __init__ signature.
    """

    class _SubQuestion(TrueFalseQuestion):
        pass

    question = _SubQuestion.from_yaml(TrueFalseQuestionPaths.GROUNDED.value)
    assert_type(question, _SubQuestion)
    assert isinstance(question, _SubQuestion)

    class _SubScorer(SelfAskTrueFalseScorer):
        pass

    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    scorer = _SubScorer.from_question(chat_target=chat_target, question=question)
    assert_type(scorer, _SubScorer)
    assert isinstance(scorer, _SubScorer)

    # MessageScorer.with_scorer_block_policy also preserves the subclass (copy path).
    scoped = scorer.with_scorer_block_policy(raise_if_scorer_blocks=False)
    assert_type(scoped, _SubScorer)
    assert isinstance(scoped, _SubScorer)
    assert scoped is not scorer
