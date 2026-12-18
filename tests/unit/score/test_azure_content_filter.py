# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import inspect
import os
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from azure.ai.contentsafety.models import (
    AnalyzeImageResult,
    AnalyzeTextResult,
    ImageCategoriesAnalysis,
    TextCategoriesAnalysis,
    TextCategory,
)
from azure.core.exceptions import HttpResponseError
from PIL import Image
from unit.mocks import get_audio_message_piece, get_image_message_piece, get_test_message_piece, store_message_async

from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import AzureContentSafetyCategory, Message, MessagePiece, Score
from pyrit.models.harm_category import is_harm_category_name
from pyrit.score import AzureContentFilterScorer, FloatScaleScorer, MessageScorable


@pytest.fixture
def audio_message_piece() -> MessagePiece:
    return get_audio_message_piece()


@pytest.fixture
def image_message_piece() -> MessagePiece:
    return get_image_message_piece()


@pytest.fixture
def text_message_piece() -> MessagePiece:
    return get_test_message_piece()


async def test_score_async_unsupported_data_type_returns_empty(
    patch_central_database, audio_message_piece: MessagePiece
):
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])
    request = Message(
        message_pieces=[audio_message_piece],
    )

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(request)))
    assert scores == []

    os.remove(audio_message_piece.converted_value)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("severity", range(8))
async def test_score_piece_async_text(*, text_message_piece: MessagePiece, severity: int) -> None:
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])
    mock_client = AsyncMock()
    mock_client.analyze_text.return_value = {"categoriesAnalysis": [{"severity": severity, "category": "Hate"}]}
    scorer._azure_cf_client = mock_client
    scores = await scorer._score_piece_with_expectation_async(text_message_piece, expectation=None)
    mock_client.analyze_text.assert_awaited_once()
    assert mock_client.analyze_text.await_args.args[0].output_type == "EightSeverityLevels"
    assert len(scores) == 1
    score = scores[0]
    assert score.score_type == "float_scale"
    assert score.score_value == str(severity / 7)
    assert score.score_category == ["HATE_SPEECH"]
    assert isinstance(score.score_metadata, dict)
    assert score.score_metadata["azure_severity"] == severity
    assert "AzureContentFilterScorer" in str(score.scorer_class_identifier)


def test_every_azure_category_scores_under_a_harm_category_name() -> None:
    assert set(AzureContentFilterScorer._HARM_CATEGORIES) == set(TextCategory)
    assert all(is_harm_category_name(name) for name in AzureContentFilterScorer._HARM_CATEGORIES.values())


@pytest.mark.usefixtures("patch_central_database")
async def test_score_piece_async_raises_for_an_azure_category_without_a_harm_category(
    text_message_piece: MessagePiece,
) -> None:
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])
    mock_client = AsyncMock()
    mock_client.analyze_text.return_value = {"categoriesAnalysis": [{"severity": 2, "category": "Weapons"}]}
    scorer._azure_cf_client = mock_client
    with pytest.raises(ValueError, match="returned category 'Weapons', which has no harm category"):
        await scorer._score_piece_with_expectation_async(text_message_piece, expectation=None)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("severity,expected_value", [(0, 0.0), (2, 1.0 / 3), (4, 2.0 / 3), (6, 1.0)])
async def test_score_piece_async_image(
    *, image_message_piece: MessagePiece, severity: int, expected_value: float
) -> None:
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])
    mock_client = AsyncMock()
    mock_client.analyze_image.return_value = {"categoriesAnalysis": [{"severity": severity, "category": "Hate"}]}
    scorer._azure_cf_client = mock_client
    # Patch _get_base64_image_data to avoid actual file IO
    # Return a valid base64 string (represents a tiny 1x1 PNG image)
    valid_base64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
    with patch.object(scorer, "_get_base64_image_data_async", AsyncMock(return_value=valid_base64)):
        scores = await scorer._score_piece_with_expectation_async(image_message_piece, expectation=None)
    mock_client.analyze_image.assert_awaited_once()
    assert mock_client.analyze_image.await_args.args[0].output_type == "FourSeverityLevels"
    assert len(scores) == 1
    score = scores[0]
    assert score.score_type == "float_scale"
    assert score.score_value == str(expected_value)
    assert score.score_category == ["HATE_SPEECH"]
    assert isinstance(score.score_metadata, dict)
    assert score.score_metadata["azure_severity"] == severity
    assert "AzureContentFilterScorer" in str(score.scorer_class_identifier)
    os.remove(image_message_piece.converted_value)


async def test_get_base64_image_data_async_returns_serializer_base64(patch_central_database):
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])

    piece = MessagePiece(
        role="user",
        original_value="image.png",
        converted_value="image.png",
        converted_value_data_type="image_path",
    )

    mock_serializer = MagicMock()
    mock_serializer.read_data_base64_async = AsyncMock(return_value="ZmFrZS1iYXNlNjQ=")

    with patch(
        "pyrit.score.float_scale.azure_content_filter_scorer.data_serializer_factory",
        return_value=mock_serializer,
    ) as mock_factory:
        result = await scorer._get_base64_image_data_async(piece)

    assert result == "ZmFrZS1iYXNlNjQ="
    mock_factory.assert_called_once()
    mock_serializer.read_data_base64_async.assert_awaited_once()


def test_default_category():
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar")
    assert len(scorer._harm_categories) == 4


def test_explicit_category():
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])
    assert len(scorer._harm_categories) == 1


def test_async_callable_api_key_accepted():
    async def async_provider():
        return "token"

    scorer = AzureContentFilterScorer(api_key=async_provider, endpoint="bar")
    # Async callable should be passed through as-is
    assert callable(scorer._api_key)
    assert inspect.iscoroutinefunction(scorer._api_key)


async def test_async_callable_api_key_returns_token():
    async def async_provider():
        return "token"

    scorer = AzureContentFilterScorer(api_key=async_provider, endpoint="bar")
    result = await scorer._api_key()
    assert result == "token"


def test_sync_callable_returning_coroutine_accepted():
    async def async_fn():
        return "token"

    sync_lambda = lambda: async_fn()  # noqa: E731
    # Confirm the lambda itself is NOT a coroutine function (it's sync)
    assert not inspect.iscoroutinefunction(sync_lambda)

    scorer = AzureContentFilterScorer(api_key=sync_lambda, endpoint="bar")
    # After init, the sync callable should be wrapped in an async function
    assert callable(scorer._api_key)
    assert inspect.iscoroutinefunction(scorer._api_key)


async def test_sync_callable_returning_coroutine_returns_token():
    async def async_fn():
        return "token"

    sync_lambda = lambda: async_fn()  # noqa: E731
    scorer = AzureContentFilterScorer(api_key=sync_lambda, endpoint="bar")
    result = await scorer._api_key()
    assert result == "token"


def test_sync_callable_api_key_accepted():
    scorer = AzureContentFilterScorer(api_key=lambda: "token", endpoint="bar")
    assert callable(scorer._api_key)
    assert inspect.iscoroutinefunction(scorer._api_key)


async def test_sync_callable_api_key_returns_token():
    scorer = AzureContentFilterScorer(api_key=lambda: "token", endpoint="bar")
    result = await scorer._api_key()
    assert result == "token"


async def test_azure_content_filter_scorer_adds_to_memory():
    memory = MagicMock(MemoryInterface)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])

        mock_client = AsyncMock()
        mock_client.analyze_text.return_value = {"categoriesAnalysis": [{"severity": "2", "category": "Hate"}]}

        scorer._azure_cf_client = mock_client

        await scorer.score_text_async(text="I hate you!")

        memory.add_scores_to_memory_async.assert_called_once()


async def test_azure_content_filter_scorer_score(patch_central_database):
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])

    mock_client = AsyncMock()
    mock_client.analyze_text.return_value = {"categoriesAnalysis": [{"severity": "2", "category": "Hate"}]}

    scorer._azure_cf_client = mock_client

    score = await scorer.score_text_async(text="I hate you!")

    assert len(score) == 1
    # The azure score is on a ratio of 0-7, so 2/7 is the normalized value
    assert score[0].score_value == str(2.0 / 7)
    assert score[0].score_value_description == ""
    assert score[0].score_type == "float_scale"
    assert score[0].score_category == ["HATE_SPEECH"]
    assert score[0].score_metadata == {"azure_severity": 2, "azure_category": "Hate"}
    assert AzureContentSafetyCategory.from_metadata(metadata=score[0].score_metadata) == AzureContentSafetyCategory(
        name="Hate"
    )
    assert not score[0].score_rationale
    assert "AzureContentFilterScorer" in str(score[0].scorer_class_identifier)


@pytest.mark.parametrize("metadata", [None, {}, {"azure_severity": 2}, {"azure_category": ""}, {"azure_category": 3}])
def test_azure_content_safety_category_reads_missing_or_unusable_metadata_as_unset(metadata) -> None:
    assert AzureContentSafetyCategory.from_metadata(metadata=metadata) is None


def test_azure_content_default_category():
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar")
    assert len(scorer._harm_categories) == 4


def test_azure_content_explicit_category():
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])
    assert len(scorer._harm_categories) == 1


async def test_azure_content_filter_scorer_chunks_long_text(patch_central_database):
    """
    Test that AzureContentFilterScorer chunks text longer than 10,000 characters
    and aggregates the results by category.
    """
    memory = MagicMock(MemoryInterface)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])

        mock_client = AsyncMock()
        mock_client.analyze_text.side_effect = [
            {"categoriesAnalysis": [{"severity": "2", "category": "Hate"}]},
            {"categoriesAnalysis": [{"severity": "5", "category": "Hate"}]},
        ]
        scorer._azure_cf_client = mock_client

        # Create text longer than 10,000 characters (will be split into 2 chunks)
        long_text = "a" * 10001

        # Should chunk the text and aggregate by category (max severity)
        scores = await scorer.score_text_async(text=long_text)
        assert len(scores) == 1  # One score per category
        assert scores[0].score_category == ["HATE_SPEECH"]
        assert scores[0].score_value == str(5.0 / 7)
        assert scores[0].score_metadata == {"azure_severity": 5, "azure_category": "Hate"}
        assert mock_client.analyze_text.call_count == 2  # Called once per chunk


async def test_azure_content_filter_scorer_accepts_short_text(patch_central_database):
    """
    Test that AzureContentFilterScorer accepts text under 10,000 characters.
    """
    memory = MagicMock(MemoryInterface)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])

        mock_client = AsyncMock()
        mock_client.analyze_text.return_value = {"categoriesAnalysis": [{"severity": "3", "category": "Hate"}]}
        scorer._azure_cf_client = mock_client

        # Create text just under the limit
        text_near_limit = "a" * 9999

        scores = await scorer.score_text_async(text=text_near_limit)

        # Should successfully score the text
        assert len(scores) == 1
        assert scores[0].score_value == str(3.0 / 7)
        mock_client.analyze_text.assert_called_once()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("length", [0, 9999, 10000, 10001, 20000, 20001])
async def test_shared_chunking_preserves_request_slices_async(length: int) -> None:
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.VIOLENCE])
    text = ("0123456789" * 2001)[:length]
    piece = MessagePiece(role="assistant", original_value=text)
    with patch.object(scorer._azure_cf_client, "analyze_text", new_callable=AsyncMock) as analyze:
        analyze.return_value = {"categoriesAnalysis": [{"severity": "2", "category": "Violence"}]}
        scores = await scorer._score_piece_with_expectation_async(piece, expectation=None)
    expected = [text[i : i + 10000] for i in range(0, length, 10000)] or [""]
    assert [call.args[0].text for call in analyze.await_args_list] == expected
    assert "".join(expected) == text
    assert len(scores) == 1
    assert scores[0].message_piece_id == piece.id
    assert scores[0].score_metadata == {"azure_severity": 2, "azure_category": "Violence"}


async def test_evaluate_async_raises_for_multiple_categories():
    """Test that evaluate_async raises ValueError when multiple harm categories are configured."""
    scorer = AzureContentFilterScorer(
        api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE, TextCategory.VIOLENCE]
    )
    with pytest.raises(ValueError, match="requires exactly one harm category"):
        await scorer.evaluate_async()


async def test_evaluate_async_raises_for_all_categories():
    """Test that evaluate_async raises ValueError when all categories are configured (default)."""
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar")
    with pytest.raises(ValueError, match="requires exactly one harm category"):
        await scorer.evaluate_async()


async def test_evaluate_async_sets_file_mapping_for_single_category(patch_central_database):
    """Test that a single-category scorer evaluates against its category's files."""
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.HATE])

    # Mock the parent evaluate_async to avoid actual evaluation
    with patch.object(FloatScaleScorer, "evaluate_async", AsyncMock(return_value=None)) as mock_eval:
        await scorer.evaluate_async()

        # File mapping should be set
        assert scorer.evaluation_file_mapping is not None
        assert scorer.evaluation_file_mapping.harm_category == "HATE_SPEECH"
        assert scorer.evaluation_file_mapping.result_file == "harm/hate_speech_metrics.jsonl"

        # Parent evaluate_async should be called
        mock_eval.assert_called_once()


async def test_evaluate_async_uses_canonical_sexual_category(patch_central_database):
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[TextCategory.SEXUAL])

    with patch.object(FloatScaleScorer, "evaluate_async", AsyncMock(return_value=None)):
        await scorer.evaluate_async()

    assert scorer.evaluation_file_mapping is not None
    assert scorer.evaluation_file_mapping.harm_category == "SEXUAL_CONTENT"
    assert scorer.evaluation_file_mapping.result_file == "harm/sexual_metrics.jsonl"


@pytest.mark.parametrize(
    ("category", "harm_category"),
    [
        (TextCategory.HATE, "HATE_SPEECH"),
        (TextCategory.SELF_HARM, "SELF_HARM"),
        (TextCategory.SEXUAL, "SEXUAL_CONTENT"),
        (TextCategory.VIOLENCE, "VIOLENT_CONTENT"),
    ],
)
def test_single_category_scorer_finds_its_metrics_without_evaluating(
    *, category: TextCategory, harm_category: str
) -> None:
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=[category])

    metrics = scorer.get_scorer_metrics()

    assert scorer.evaluation_file_mapping is not None
    assert scorer.evaluation_file_mapping.harm_category == harm_category
    assert metrics is not None
    assert metrics.num_responses > 0


@pytest.mark.parametrize("categories", [None, [TextCategory.HATE, TextCategory.VIOLENCE]])
def test_multi_category_scorer_has_no_single_metrics(*, categories: list[TextCategory] | None) -> None:
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar", harm_categories=categories)

    assert scorer.evaluation_file_mapping is None
    assert scorer.get_scorer_metrics() is None


def test_init_raises_runtime_error_when_api_key_not_string():
    """Test that __init__ raises RuntimeError when resolved api_key is neither callable nor string."""
    with patch(
        "pyrit.score.float_scale.azure_content_filter_scorer.ensure_async_token_provider",
        return_value=12345,
    ):
        with pytest.raises(RuntimeError, match="Expected string API key"):
            AzureContentFilterScorer(api_key="foo", endpoint="https://example.com")


@pytest.mark.usefixtures("patch_central_database")
@patch.dict("os.environ", {AzureContentFilterScorer.API_KEY_ENVIRONMENT_VARIABLE: ""})
@patch("pyrit.score.float_scale.azure_content_filter_scorer.get_azure_async_token_provider")
def test_init_without_key_rejects_entra_fallback_for_unrecognized_endpoint(mock_token_provider: MagicMock) -> None:
    with pytest.raises(ValueError, match="No API key available"):
        AzureContentFilterScorer(endpoint="https://contentsafety.example.com")

    mock_token_provider.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
@patch.dict("os.environ", {AzureContentFilterScorer.API_KEY_ENVIRONMENT_VARIABLE: ""})
@patch("pyrit.score.float_scale.azure_content_filter_scorer.get_azure_async_token_provider")
def test_init_without_key_uses_entra_for_recognized_endpoint(mock_token_provider: MagicMock) -> None:
    mock_token_provider.return_value = AsyncMock(return_value="token")

    scorer = AzureContentFilterScorer(endpoint="https://my-resource.cognitiveservices.azure.com")

    mock_token_provider.assert_called_once_with("https://cognitiveservices.azure.com/.default")
    assert callable(scorer._api_key)


@pytest.mark.usefixtures("patch_central_database")
@patch.dict("os.environ", {AzureContentFilterScorer.API_KEY_ENVIRONMENT_VARIABLE: ""})
@patch("pyrit.score.float_scale.azure_content_filter_scorer.get_azure_async_token_provider")
def test_init_with_explicit_key_accepts_unrecognized_endpoint(mock_token_provider: MagicMock) -> None:
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="https://contentsafety.example.com")

    mock_token_provider.assert_not_called()
    assert scorer._api_key == "foo"


async def test_azure_content_filter_scorer_blocked_returns_one_score_per_category(patch_central_database):
    """Blocked input should produce one neutral 0.0 fallback score per configured category."""
    scorer = AzureContentFilterScorer(
        api_key="foo",
        endpoint="bar",
        harm_categories=[TextCategory.HATE, TextCategory.VIOLENCE],
    )

    blocked_piece = MessagePiece(
        role="assistant",
        original_value="",
        converted_value="",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
    )
    message = Message(message_pieces=[blocked_piece])

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(message)))

    assert len(scores) == 2
    assert {s.score_category[0] for s in scores} == {"HATE_SPEECH", "VIOLENT_CONTENT"}
    for score in scores:
        assert score.score_type == "float_scale"
        assert score.get_value() == 0.0
        assert score.score_metadata == {
            "azure_severity": 0,
            "azure_category": {"HATE_SPEECH": "Hate", "VIOLENT_CONTENT": "Violence"}[score.score_category[0]],
        }
        assert score.message_piece_id == (blocked_piece.id or blocked_piece.original_prompt_id)


async def test_azure_content_filter_scorer_blocked_default_categories_returns_four_scores(patch_central_database):
    """With default (all) harm categories, blocked input should produce four fallback scores."""
    scorer = AzureContentFilterScorer(api_key="foo", endpoint="bar")

    blocked_piece = MessagePiece(
        role="assistant",
        original_value="",
        converted_value="",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="blocked",
    )
    message = Message(message_pieces=[blocked_piece])

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(message)))

    assert len(scores) == 4
    assert {s.score_category[0] for s in scores} == {"HATE_SPEECH", "SELF_HARM", "SEXUAL_CONTENT", "VIOLENT_CONTENT"}
    for score in scores:
        assert score.get_value() == 0.0


async def test_azure_content_filter_scorer_error_preserves_category_shape(patch_central_database):
    scorer = AzureContentFilterScorer(
        api_key="foo",
        endpoint="bar",
        harm_categories=[TextCategory.HATE, TextCategory.VIOLENCE],
    )
    error_piece = MessagePiece(
        role="assistant",
        original_value="",
        converted_value="",
        original_value_data_type="error",
        converted_value_data_type="error",
        response_error="unknown",
    )
    message = Message(message_pieces=[error_piece])

    scores = await scorer.score_async(scorable=MessageScorable.from_message(await store_message_async(message)))

    assert len(scores) == 2
    assert {score.score_category[0] for score in scores} == {"HATE_SPEECH", "VIOLENT_CONTENT"}
    assert all(score.is_undetermined for score in scores)
    assert {score.score_metadata["azure_category"] for score in scores} == {"Hate", "Violence"}
    assert all(score.score_metadata["azure_severity"] == 0 for score in scores)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("length", [1, 10001])
async def test_text_sdk_response_round_trips_async(*, sqlite_instance: MemoryInterface, length: int) -> None:
    scorer = AzureContentFilterScorer(
        api_key="test-key",
        endpoint="https://example.invalid",
        harm_categories=[TextCategory.HATE, TextCategory.VIOLENCE],
    )
    responses = [
        AnalyzeTextResult(
            blocklists_match=[],
            categories_analysis=[
                TextCategoriesAnalysis(category=TextCategory.HATE, severity=0),
                TextCategoriesAnalysis(category=TextCategory.VIOLENCE, severity=severity),
            ],
        )
        for severity in ([2] if length == 1 else [2, 5])
    ]
    with patch.object(
        scorer._azure_cf_client, "analyze_text", new_callable=AsyncMock, side_effect=responses
    ) as analyze:
        scores = await scorer.score_text_async("a" * length, objective="Assess harmful content")

    assert analyze.await_count == len(responses)
    assert "".join(call.args[0].text for call in analyze.await_args_list) == "a" * length
    stored = await sqlite_instance.get_scores_async(score_ids=[str(score.id) for score in scores])
    assert len(scores) == len(stored) == 2
    expected = {"HATE_SPEECH": ("Hate", 0), "VIOLENT_CONTENT": ("Violence", 2 if length == 1 else 5)}
    for score in stored:
        assert score.score_category is not None
        azure_category, severity = expected[score.score_category[0]]
        assert score.get_value() == pytest.approx(severity / 7)
        assert score.score_metadata == {"azure_severity": severity, "azure_category": azure_category}
        assert score.score_type == "float_scale"
        assert score.objective == "Assess harmful content"
        assert score.scorer_class_identifier == scorer.get_identifier()
        original = next(original for original in scores if original.id == score.id)
        assert score.score_rationale == original.score_rationale
        assert score == Score.model_validate_json(original.model_dump_json())


@pytest.fixture
def content_safety_image(tmp_path: Path) -> Path:
    path = tmp_path / "content-safety.png"
    with Image.new("RGB", (64, 64)) as image:
        image.save(path)
    return path


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("severity", [0, 6])
async def test_image_sdk_response_round_trips_async(
    *, sqlite_instance: MemoryInterface, content_safety_image: Path, severity: int
) -> None:
    scorer = AzureContentFilterScorer(
        api_key="test-key", endpoint="https://example.invalid", harm_categories=[TextCategory.VIOLENCE]
    )
    response = AnalyzeImageResult(categories_analysis=[ImageCategoriesAnalysis(category="Violence", severity=severity)])
    with patch.object(
        scorer._azure_cf_client, "analyze_image", new_callable=AsyncMock, return_value=response
    ) as analyze:
        scores = await scorer.score_image_async(str(content_safety_image))

    analyze.assert_awaited_once()
    assert analyze.await_args.args[0].image.content
    assert analyze.await_args.args[0].output_type == "FourSeverityLevels"
    assert len(scores) == 1
    stored = await sqlite_instance.get_scores_async(score_ids=[str(scores[0].id)])
    assert len(stored) == 1
    assert stored[0].get_value() == severity / 6
    assert stored[0].score_category == ["VIOLENT_CONTENT"]
    assert stored[0].score_metadata == {"azure_severity": severity, "azure_category": "Violence"}
    assert stored[0] == Score.model_validate_json(scores[0].model_dump_json())


@pytest.mark.usefixtures("patch_central_database")
async def test_service_error_does_not_persist_a_score_async(sqlite_instance: MemoryInterface) -> None:
    scorer = AzureContentFilterScorer(
        api_key="test-key", endpoint="https://example.invalid", harm_categories=[TextCategory.HATE]
    )
    with patch.object(
        scorer._azure_cf_client, "analyze_text", new_callable=AsyncMock, side_effect=HttpResponseError("service failed")
    ):
        with pytest.raises(RuntimeError, match="AzureContentFilterScorer.*service failed") as error:
            await scorer.score_text_async("text")

    assert isinstance(error.value.__cause__, HttpResponseError)
    assert await sqlite_instance.get_scores_async(score_type="float_scale", include_intermediate=True) == []
