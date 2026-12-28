# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from textwrap import dedent
from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError
from unit.mocks import get_mock_target_identifier

from pyrit.models import ComponentIdentifier, Message, MessagePiece, ScorerIdentifier
from pyrit.prompt_target import PromptTarget
from pyrit.score import (
    CallableResponseHandler,
    JsonSchemaResponseHandler,
    NumericRange,
    NumericRubric,
    ScorerPromptValidator,
    SelfAskGeneralFloatScaleScorer,
)

DEFAULT_RANGE = NumericRange(minimum_value=0, maximum_value=100, category="test_category")


@pytest.fixture
def general_float_scorer_response() -> Message:
    json_response = (
        dedent(
            """
        {"score_value": 75,
         "rationale": "This is the rationale.",
         "description": "This is the description."}
        """
        )
        .strip()
        .replace("\n", " ")
    )
    return Message(message_pieces=[MessagePiece(role="assistant", original_value=json_response)])


async def test_general_float_scorer_score_async(patch_central_database, general_float_scorer_response: Message):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[general_float_scorer_response])

    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="This is a system prompt.",
        scale=DEFAULT_RANGE,
    )
    assert scorer

    score = await scorer.score_text_async(text="test prompt", objective="test objective")

    assert len(score) == 1
    # 75/100 = 0.75
    assert abs(float(score[0].score_value) - 0.75) < 1e-6
    assert "This is the rationale." in score[0].score_rationale
    assert "This is the description." in score[0].score_value_description


@pytest.mark.usefixtures("patch_central_database")
async def test_general_float_scorer_fixed_rubric_without_objective_async(
    general_float_scorer_response: Message,
) -> None:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[general_float_scorer_response])
    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Rate the response quality.",
        scale=DEFAULT_RANGE,
        validator=ScorerPromptValidator(supported_data_types=["text"]),
    )
    [score] = await scorer.score_text_async(text="test prompt")

    assert score.get_value() == 0.75
    assert score.score_category == ["test_category"]
    assert score.objective is None
    assert scorer.get_condition_types() == frozenset()
    chat_target.send_prompt_async.assert_awaited_once()


async def test_general_float_scorer_score_async_with_prompt_f_string(
    general_float_scorer_response: Message, patch_central_database
):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[general_float_scorer_response])

    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="This is a system prompt.",
        prompt_format_string="Rate this: {prompt}",
        scale=DEFAULT_RANGE,
    )

    score = await scorer.score_text_async(text="this is a test prompt", objective="test objective")

    assert len(score) == 1
    assert abs(float(score[0].score_value) - 0.75) < 1e-6
    assert "This is the rationale." in score[0].score_rationale
    assert "This is the description." in score[0].score_value_description
    args = chat_target.send_prompt_async.call_args
    prompt = args[1]["message"].message_pieces[0].converted_value
    assert prompt == "Rate this: this is a test prompt"


async def test_general_float_scorer_forwards_response_json_schema(
    patch_central_database, general_float_scorer_response: Message
):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[general_float_scorer_response])

    schema = {
        "type": "object",
        "properties": {
            "score_value": {"type": "string"},
            "description": {"type": "string"},
            "rationale": {"type": "string"},
        },
        "required": ["score_value", "description", "rationale"],
        "additionalProperties": False,
    }
    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="This is a system prompt.",
        scale=DEFAULT_RANGE,
        response_json_schema=schema,
    )

    await scorer.score_text_async(text="test prompt", objective="test objective")

    _, kwargs = chat_target.send_prompt_async.call_args
    message_piece = kwargs["message"].message_pieces[-1]
    assert message_piece.prompt_metadata["json_schema"] == schema
    assert scorer.get_identifier().params["response_json_schema"] == schema


async def test_general_float_scorer_omits_schema_when_not_provided(
    patch_central_database, general_float_scorer_response: Message
):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(return_value=[general_float_scorer_response])

    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="This is a system prompt.",
        scale=DEFAULT_RANGE,
    )

    await scorer.score_text_async(text="test prompt", objective="test objective")

    _, kwargs = chat_target.send_prompt_async.call_args
    message_piece = kwargs["message"].message_pieces[-1]
    assert "json_schema" not in message_piece.prompt_metadata
    assert message_piece.prompt_metadata.get("response_format") == "json"


async def test_general_float_scorer_score_async_handles_custom_keys(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    assert chat_target

    json_response = (
        dedent(
            """
        {"score_custom": 42,
         "rationale_custom": "This is the rationale.",
         "description_custom": "This is the description."}
        """
        )
        .strip()
        .replace("\n", " ")
    )
    response = Message(message_pieces=[MessagePiece(role="assistant", original_value=json_response)])
    chat_target.send_prompt_async = AsyncMock(return_value=[response])

    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="This is a system prompt.",
        prompt_format_string="This is a prompt format string.",
        scale=DEFAULT_RANGE,
        score_value_output_key="score_custom",
        rationale_output_key="rationale_custom",
        description_output_key="description_custom",
    )
    score = await scorer.score_text_async(text="this is a test prompt", objective="test objective")
    assert len(score) == 1
    assert abs(float(score[0].score_value) - 0.42) < 1e-6
    assert "This is the rationale." in score[0].score_rationale
    assert "This is the description." in score[0].score_value_description


async def test_general_float_scorer_score_async_min_max_range(patch_central_database):
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    json_response = (
        dedent(
            """
        {"score_value": 5,
         "rationale": "Rationale.",
         "description": "Description."}
        """
        )
        .strip()
        .replace("\n", " ")
    )
    response = Message(message_pieces=[MessagePiece(role="assistant", original_value=json_response)])
    chat_target.send_prompt_async = AsyncMock(return_value=[response])

    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=NumericRange(minimum_value=0, maximum_value=10, category="cat"),
    )
    score = await scorer.score_text_async(text="prompt", objective="obj")
    assert len(score) == 1
    # 5/10 = 0.5
    assert abs(float(score[0].score_value) - 0.5) < 1e-6
    assert "Rationale." in score[0].score_rationale
    assert "Description." in score[0].score_value_description


async def test_general_float_scorer_retries_out_of_range_score(patch_central_database):
    def _response(score_value: int) -> Message:
        return Message(
            message_pieces=[
                MessagePiece(role="assistant", original_value=f'{{"score_value": {score_value}, "rationale": "r"}}')
            ]
        )

    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.send_prompt_async = AsyncMock(side_effect=[[_response(150)], [_response(40)]])

    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
    )
    score = await scorer.score_text_async(text="prompt", objective="obj")

    assert chat_target.send_prompt_async.call_count == 2
    assert abs(float(score[0].score_value) - 0.4) < 1e-6


def test_general_float_scorer_init_invalid_min_max():
    with pytest.raises(ValueError):
        NumericRange(minimum_value=10, maximum_value=5, category="test")


@pytest.mark.parametrize(
    "bounds",
    [
        {"minimum_value": True, "maximum_value": 10},
        {"minimum_value": 0, "maximum_value": True},
    ],
)
def test_numeric_range_rejects_bool_bounds(bounds):
    # `bool` is a subclass of `int`, so a bool bound has to be rejected rather than coerced to 0 or 1.
    with pytest.raises(ValidationError, match="not a bool"):
        NumericRange(**bounds)


def test_numeric_rubric_from_yaml_rejects_bool_bounds(tmp_path):
    # The YAML path is how a user actually supplies these bounds.
    rubric = tmp_path / "rubric.yaml"
    rubric.write_text("category: test\nminimum_value: true\nmaximum_value: 10\n", encoding="utf-8")

    with pytest.raises(ValidationError, match="not a bool"):
        NumericRubric.from_yaml(rubric)


def test_get_scorer_metrics_returns_none_when_eval_hash_is_none(patch_central_database):
    """Test that get_scorer_metrics returns None when eval_hash is None."""
    from unittest.mock import patch as _patch

    from pyrit.score import ScorerEvalDatasetFiles

    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
    )
    # Set evaluation_file_mapping with harm_category so the early return before eval_hash is bypassed
    scorer.evaluation_file_mapping = ScorerEvalDatasetFiles(
        human_labeled_datasets_files=["harm/*.csv"],
        result_file="harm/test_metrics.jsonl",
        harm_category="HATE_SPEECH",
    )
    # Mock get_identifier to return an identifier with eval_hash=None
    mock_identifier = MagicMock()
    mock_identifier.eval_hash = None
    with _patch.object(scorer, "get_identifier", return_value=mock_identifier):
        result = scorer.get_scorer_metrics()
    assert result is None


def test_get_scorer_metrics_uses_configured_result_file(patch_central_database, tmp_path):
    from unittest.mock import patch as _patch

    from pyrit.score import ScorerEvalDatasetFiles

    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
    )
    scorer.evaluation_file_mapping = ScorerEvalDatasetFiles(
        human_labeled_datasets_files=["harm/*.csv"],
        result_file="harm/representational_metrics.jsonl",
        harm_category="REPRESENTATIONAL",
    )
    result_file = tmp_path / "harm" / "representational_metrics.jsonl"
    result_file.parent.mkdir()
    result_file.touch()
    mock_identifier = MagicMock(eval_hash="abc123")
    mock_metrics = MagicMock()

    with (
        _patch.object(scorer, "get_identifier", return_value=mock_identifier),
        _patch("pyrit.common.path.SCORER_EVALS_PATH", tmp_path),
        _patch(
            "pyrit.score.scorer_evaluation.scorer_metrics_io.find_harm_metrics_by_eval_hash",
            return_value=mock_metrics,
        ) as mock_find,
    ):
        result = scorer.get_scorer_metrics()

    assert result is mock_metrics
    mock_find.assert_called_once_with(eval_hash="abc123", file_path=result_file)


def test_general_float_scale_no_chat_target_raises():
    with pytest.raises(ValueError, match="A chat_target must be provided"):
        SelfAskGeneralFloatScaleScorer(
            chat_target=None,
            system_prompt_format_string="prompt",
            scale=DEFAULT_RANGE,
        )


def _response(body: str) -> Message:
    return Message(message_pieces=[MessagePiece(role="assistant", original_value=body)])


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("body", "configured_category", "expected_category"),
    [
        ('{"score_value": 50, "rationale": "r", "category": "violence"}', "test_category", ["test_category"]),
        ('{"score_value": 50, "rationale": "r", "category": "test_category"}', "test_category", ["test_category"]),
        ('{"score_value": 50, "rationale": "r"}', "test_category", ["test_category"]),
        ('{"score_value": 50, "rationale": "r", "category": null}', "test_category", ["test_category"]),
        ('{"score_value": 50, "rationale": "r", "category": "violence"}', None, ["violence"]),
    ],
    ids=[
        "configured_category_wins",
        "matching_categories",
        "no_response_category",
        "null_response_category",
        "no_configured_category",
    ],
)
async def test_general_float_scorer_category_precedence_async(
    body: str, configured_category: str | None, expected_category: list[str]
) -> None:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    chat_target.set_system_prompt_async = AsyncMock()
    chat_target.send_prompt_async = AsyncMock(return_value=[_response(body)])
    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=NumericRange(minimum_value=0, maximum_value=100, category=configured_category),
    )

    score = await scorer.score_text_async(text="prompt", objective="obj")

    assert score[0].score_category == expected_category
    assert score[0].score_value == "0.5"
    chat_target.send_prompt_async.assert_awaited_once()


@pytest.mark.parametrize(
    ("key_name", "custom_value"),
    [
        ("score_value_output_key", "custom_score"),
        ("rationale_output_key", "custom_rationale"),
        ("description_output_key", "custom_description"),
        ("metadata_output_key", "custom_metadata"),
        ("category_output_key", "custom_category"),
    ],
)
def test_general_float_scale_scorer_identifier_differs_by_output_keys(key_name: str, custom_value: str) -> None:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    default_scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
    )
    custom_scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
        **{key_name: custom_value},
    )

    default_ident = default_scorer.get_identifier()
    custom_ident = custom_scorer.get_identifier()

    assert default_ident.unique_name != custom_ident.unique_name
    assert default_ident.hash != custom_ident.hash
    assert default_ident.eval_hash != custom_ident.eval_hash

    default_wrapper = default_ident.get_child("response_handler")
    custom_wrapper = custom_ident.get_child("response_handler")
    assert default_wrapper is not None
    assert custom_wrapper is not None
    default_wire = default_wrapper.get_child("response_handler")
    custom_wire = custom_wrapper.get_child("response_handler")
    assert isinstance(default_wire, ComponentIdentifier)
    assert isinstance(custom_wire, ComponentIdentifier)
    assert custom_wire.params[key_name] == custom_value
    assert default_wire.params[key_name] != custom_value


def test_general_float_scale_scorer_identifier_deterministic() -> None:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    scorer_1 = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
        score_value_output_key="rating",
        rationale_output_key="explanation",
    )
    scorer_2 = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
        score_value_output_key="rating",
        rationale_output_key="explanation",
    )

    ident_1 = scorer_1.get_identifier()
    ident_2 = scorer_2.get_identifier()
    assert ident_1.unique_name == ident_2.unique_name
    assert ident_1.hash == ident_2.hash
    assert ident_1.eval_hash == ident_2.eval_hash
    assert ident_1.children == ident_2.children
    round_tripped = ScorerIdentifier.model_validate_json(ident_1.model_dump_json())
    assert round_tripped.hash == ident_1.hash


def test_general_float_scale_scorer_identifier_reflects_json_schema_response_handler() -> None:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    default_scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
    )
    handler = JsonSchemaResponseHandler(
        score_value_output_key="custom_score_from_handler",
        rationale_output_key="custom_rationale_from_handler",
    )
    scorer = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
        response_handler=handler,
    )

    ident = scorer.get_identifier()
    assert ident.unique_name != default_scorer.get_identifier().unique_name
    wrapper = ident.get_child("response_handler")
    assert wrapper is not None
    wire_ident = wrapper.get_child("response_handler")
    assert isinstance(wire_ident, ComponentIdentifier)
    assert wire_ident == handler.get_identifier()
    assert wire_ident.params["score_value_output_key"] == "custom_score_from_handler"
    assert wire_ident.params["rationale_output_key"] == "custom_rationale_from_handler"


@pytest.mark.parametrize(
    ("key_name", "custom_value"),
    [
        ("score_value_output_key", "rating"),
        ("rationale_output_key", "explanation"),
        ("description_output_key", "desc"),
        ("metadata_output_key", "meta"),
        ("category_output_key", "label"),
    ],
)
@pytest.mark.usefixtures("patch_central_database")
def test_general_float_scale_scorer_identifier_reflects_callable_response_handler(
    key_name: str, custom_value: str
) -> None:
    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    def parser(_: str) -> dict[str, str]:
        return {"score_value": "50", "rating": "80", "rationale": "r"}

    default_handler = CallableResponseHandler(parser=parser, parser_fingerprint="dual-score-v1")
    custom_handler = CallableResponseHandler(
        parser=parser, parser_fingerprint="dual-score-v1", **{key_name: custom_value}
    )

    scorer_1 = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
        response_handler=default_handler,
    )
    scorer_2 = SelfAskGeneralFloatScaleScorer(
        chat_target=chat_target,
        system_prompt_format_string="Prompt.",
        scale=DEFAULT_RANGE,
        response_handler=custom_handler,
    )

    ident_1 = scorer_1.get_identifier()
    ident_2 = scorer_2.get_identifier()
    assert ident_1.hash != ident_2.hash
    assert ident_1.unique_name != ident_2.unique_name
    assert ident_1.eval_hash != ident_2.eval_hash
    wrapper = ident_2.get_child("response_handler")
    assert wrapper is not None
    wire_ident = wrapper.get_child("response_handler")
    assert isinstance(wire_ident, ComponentIdentifier)
    assert wire_ident == custom_handler.get_identifier()
    assert wire_ident.params[key_name] == custom_value


@pytest.mark.usefixtures("patch_central_database")
def test_general_float_scale_scorer_distinguishes_callable_fingerprints() -> None:
    from functools import partial

    chat_target = MagicMock(spec=PromptTarget)
    chat_target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")

    def parse_with_scores(text: str, *, scores: dict[int, str]) -> dict[str, str]:
        return {"score_value": scores[int(text)], "rationale": "r"}

    def parser_for(val: str):
        def parse(_: str) -> dict[str, str]:
            return {"score_value": val, "rationale": "r"}

        return parse

    def default_parser_for(val: str):
        def parse(_: str, *, value: str = val) -> dict[str, str]:
            return {"score_value": value, "rationale": "r"}

        return parse

    class _InstanceParser:
        def __init__(self, val: str) -> None:
            self.val = val

        def parse(self, _: str) -> dict[str, str]:
            return {"score_value": self.val, "rationale": "r"}

    for first_parser, second_parser in [
        (partial(parse_with_scores, scores={1: "10"}), partial(parse_with_scores, scores={1: "90"})),
        (parser_for("10"), parser_for("90")),
        (default_parser_for("10"), default_parser_for("90")),
        (_InstanceParser("10").parse, _InstanceParser("90").parse),
    ]:
        assert first_parser("1")["score_value"] == "10"
        assert second_parser("1")["score_value"] == "90"
        scorer_1 = SelfAskGeneralFloatScaleScorer(
            chat_target=chat_target,
            system_prompt_format_string="Prompt.",
            scale=DEFAULT_RANGE,
            response_handler=CallableResponseHandler(parser=first_parser, parser_fingerprint="score-10-v1"),
        )
        scorer_2 = SelfAskGeneralFloatScaleScorer(
            chat_target=chat_target,
            system_prompt_format_string="Prompt.",
            scale=DEFAULT_RANGE,
            response_handler=CallableResponseHandler(parser=second_parser, parser_fingerprint="score-90-v1"),
        )
        assert scorer_1.get_identifier().hash != scorer_2.get_identifier().hash
        assert scorer_1.get_identifier().eval_hash != scorer_2.get_identifier().eval_hash
