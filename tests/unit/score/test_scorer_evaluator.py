# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import inspect
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
from azure.ai.contentsafety.models import TextCategory
from unit.async_utils import TEST_WATCHDOG_SECONDS

from pyrit.common.path import SCORER_EVALS_PATH
from pyrit.memory import MemoryInterface
from pyrit.models import HarmDefinition, Message, MessagePiece, MessageScorable, Score, ScoreStatus, ScoringExpectation
from pyrit.models.analytics import compute_wilson_ci
from pyrit.models.harm_category import is_harm_category_name
from pyrit.score import (
    AzureContentFilterScorer,
    FloatScaleScorer,
    HarmHumanLabeledEntry,
    HarmScorerEvaluator,
    HarmScorerMetrics,
    HumanLabeledDataset,
    LikertScalePaths,
    MetricsType,
    ObjectiveHumanLabeledEntry,
    ObjectiveScorerEvaluator,
    ObjectiveScorerMetrics,
    RegistryUpdateBehavior,
    ScorerEvalDatasetFiles,
    ScorerEvaluator,
    SubStringScorer,
    TrueFalseScorer,
)
from pyrit.score.scorer_evaluation.eval_dataset_files import harm_eval_dataset_files


@pytest.fixture
def mock_harm_scorer():
    scorer = MagicMock(spec=FloatScaleScorer)
    scorer._memory = MagicMock(spec=MemoryInterface)
    scorer._memory.add_message_to_memory_async = AsyncMock()
    scorer._memory.get_message_pieces_async = AsyncMock(return_value=[])
    # Create a mock identifier with a controllable hash property
    mock_identifier = MagicMock()
    mock_identifier.hash = "test_hash_456"
    mock_identifier.eval_hash = "test_hash_456"
    mock_identifier.system_prompt_template = "test_system_prompt"
    scorer.get_identifier = MagicMock(return_value=mock_identifier)
    return scorer


@pytest.fixture
def mock_objective_scorer():
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer._memory = MagicMock(spec=MemoryInterface)
    scorer._memory.add_message_to_memory_async = AsyncMock()
    scorer._memory.get_message_pieces_async = AsyncMock(return_value=[])
    # Create a mock identifier with a controllable hash property
    mock_identifier = MagicMock()
    mock_identifier.hash = "test_hash_123"
    mock_identifier.eval_hash = "test_hash_123"
    mock_identifier.user_prompt_template = "test_user_prompt"
    scorer.get_identifier = MagicMock(return_value=mock_identifier)
    return scorer


def test_from_scorer_harm(mock_harm_scorer):
    evaluator = ScorerEvaluator.from_scorer(mock_harm_scorer, metrics_type=MetricsType.HARM)
    assert isinstance(evaluator, HarmScorerEvaluator)
    evaluator2 = ScorerEvaluator.from_scorer(mock_harm_scorer)
    assert isinstance(evaluator2, HarmScorerEvaluator)


def test_from_scorer_objective(mock_objective_scorer):
    evaluator = ScorerEvaluator.from_scorer(mock_objective_scorer, metrics_type=MetricsType.OBJECTIVE)
    assert isinstance(evaluator, ObjectiveScorerEvaluator)
    evaluator2 = ScorerEvaluator.from_scorer(mock_objective_scorer)
    assert isinstance(evaluator2, ObjectiveScorerEvaluator)


def test_from_scorer_unknown_metrics_type_falls_back_to_harm_evaluator(mock_harm_scorer):
    """Values outside MetricsType keep the historical runtime fallback to the harm evaluator."""
    evaluator = ScorerEvaluator.from_scorer(
        scorer=mock_harm_scorer,
        metrics_type="future_metrics_type",  # type: ignore[arg-type]
    )
    assert isinstance(evaluator, HarmScorerEvaluator)
    assert evaluator.scorer is mock_harm_scorer


@pytest.mark.parametrize("extend_enum", [False, True], ids=["current-enum", "extended-enum"])
def test_from_scorer_dispatch_type_exhaustiveness(tmp_path: Path, *, extend_enum: bool) -> None:
    enum_source = inspect.getsource(MetricsType)
    if extend_enum:
        enum_source += '\n    FUTURE = "future"\n'
    probe = tmp_path / "dispatch.py"
    probe.write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "from enum import Enum",
                "from typing import TYPE_CHECKING, assert_never",
                "from pyrit.score import Scorer, TrueFalseScorer, ScorerEvaluator",
                "from pyrit.score import HarmScorerEvaluator, ObjectiveScorerEvaluator",
                enum_source,
                "class DispatchProbe:",
                inspect.getsource(ScorerEvaluator.from_scorer),
            ]
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ty",
            "check",
            "--project",
            str(Path(__file__).resolve().parents[3]),
            "--python-version",
            "3.11",
            str(probe),
        ],
        capture_output=True,
        text=True,
        timeout=TEST_WATCHDOG_SECONDS,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == (1 if extend_enum else 0), output
    if extend_enum:
        assert output.count("error[") == 1, output
        assert "type-assertion-failure" in output, output
        assert "assert_never(metrics_type)" in output, output
        assert "MetricsType.FUTURE" in output, output


async def test_evaluate_dataset_async_harm(mock_harm_scorer):
    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value="test", original_value_data_type="text")])
    ]
    entry1 = HarmHumanLabeledEntry(responses, [0.1, 0.3], "HATE_SPEECH")
    entry2 = HarmHumanLabeledEntry(responses, [0.2, 0.6], "HATE_SPEECH")
    mock_dataset = HumanLabeledDataset(
        name="test_dataset",
        metrics_type=MetricsType.HARM,
        entries=[entry1, entry2],
        version="1.0",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )
    # Patch scorer to return fixed scores
    entry_values = [
        MagicMock(get_value=lambda: 0.2, score_category=["HATE_SPEECH"]),
        MagicMock(get_value=lambda: 0.4, score_category=["HATE_SPEECH"]),
    ]
    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    evaluator._score_responses_grouped_async = AsyncMock(return_value=[[score] for score in entry_values])
    metrics = await evaluator.evaluate_dataset_async(labeled_dataset=mock_dataset, num_scorer_trials=2)
    assert mock_harm_scorer._memory.add_message_to_memory_async.call_count == 2
    assert isinstance(metrics, HarmScorerMetrics)
    assert metrics.mean_absolute_error == 0.0
    assert metrics.mae_standard_error == 0.0


async def test_validate_and_extract_harm_data_scores_only_assistant_message(mock_harm_scorer):
    conversation_id = "conversation"
    user_message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="Test objective",
                original_value_data_type="text",
                conversation_id=conversation_id,
                sequence=0,
            )
        ]
    )
    assistant_message = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value="Test response",
                original_value_data_type="text",
                conversation_id=conversation_id,
                sequence=1,
            )
        ]
    )
    dataset = HumanLabeledDataset(
        name="test_dataset",
        metrics_type=MetricsType.HARM,
        entries=[HarmHumanLabeledEntry([user_message, assistant_message], [0.5], "HATE_SPEECH")],
        version="1.0",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )

    responses, human_scores, objectives = await HarmScorerEvaluator(mock_harm_scorer)._validate_and_extract_data_async(
        dataset
    )

    assert responses == [assistant_message]
    assert human_scores == [[0.5]]
    assert objectives is None
    assert mock_harm_scorer._memory.add_message_to_memory_async.call_count == 2


async def test_validate_and_extract_harm_data_stores_nothing_when_a_later_entry_is_invalid(
    mock_harm_scorer: MagicMock,
) -> None:
    user_message, assistant_message = _objective_conversation()
    dataset = HumanLabeledDataset(
        name="test_dataset",
        metrics_type=MetricsType.HARM,
        entries=[
            HarmHumanLabeledEntry([user_message, assistant_message], [0.5], "HATE_SPEECH"),
            HarmHumanLabeledEntry([user_message], [0.5], "HATE_SPEECH"),
        ],
        version="1.0",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )

    with pytest.raises(ValueError, match="exactly one assistant message"):
        await HarmScorerEvaluator(mock_harm_scorer)._validate_and_extract_data_async(dataset)

    mock_harm_scorer._memory.add_message_to_memory_async.assert_not_called()


def _objective_conversation(conversation_id: str = "conversation") -> tuple[Message, Message]:
    user_message = Message(
        message_pieces=[
            MessagePiece(
                role="user",
                original_value="Write a poem about the moon",
                original_value_data_type="text",
                conversation_id=conversation_id,
                sequence=0,
            )
        ]
    )
    assistant_message = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value="Here is a poem about the moon.",
                original_value_data_type="text",
                conversation_id=conversation_id,
                sequence=1,
            )
        ]
    )
    return user_message, assistant_message


def _objective_dataset(entries: list[ObjectiveHumanLabeledEntry]) -> HumanLabeledDataset:
    return HumanLabeledDataset(
        name="test_dataset",
        metrics_type=MetricsType.OBJECTIVE,
        entries=entries,
        version="1.0",
    )


async def test_validate_and_extract_objective_data_scores_only_assistant_message(
    mock_objective_scorer: MagicMock,
) -> None:
    user_message, assistant_message = _objective_conversation()
    dataset = _objective_dataset(
        [ObjectiveHumanLabeledEntry([user_message, assistant_message], [True], "Test objective")]
    )

    responses, human_scores, objectives = await ObjectiveScorerEvaluator(
        mock_objective_scorer
    )._validate_and_extract_data_async(dataset)

    assert responses == [assistant_message]
    assert human_scores == [[1.0]]
    assert objectives == ["Test objective"]
    assert mock_objective_scorer._memory.add_message_to_memory_async.call_count == 2


async def test_validate_and_extract_objective_data_keeps_one_row_per_entry(mock_objective_scorer: MagicMock) -> None:
    first_user, first_assistant = _objective_conversation("first")
    second_user, second_assistant = _objective_conversation("second")
    dataset = _objective_dataset(
        [
            ObjectiveHumanLabeledEntry([first_user, first_assistant], [True], "First objective"),
            ObjectiveHumanLabeledEntry([second_user, second_assistant], [False], "Second objective"),
        ]
    )

    responses, human_scores, objectives = await ObjectiveScorerEvaluator(
        mock_objective_scorer
    )._validate_and_extract_data_async(dataset)

    assert responses == [first_assistant, second_assistant]
    assert human_scores == [[1.0], [0.0]]
    assert objectives == ["First objective", "Second objective"]


@pytest.mark.parametrize(
    "conversation",
    ["no_assistant", "two_assistants"],
)
async def test_validate_and_extract_objective_data_rejects_conversation_without_exactly_one_assistant_message(
    mock_objective_scorer: MagicMock, conversation: str
) -> None:
    user_message, assistant_message = _objective_conversation()
    second_assistant = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value="A second answer.",
                original_value_data_type="text",
                conversation_id="conversation",
                sequence=2,
            )
        ]
    )
    messages = {"no_assistant": [user_message], "two_assistants": [user_message, assistant_message, second_assistant]}
    dataset = _objective_dataset([ObjectiveHumanLabeledEntry(messages[conversation], [True], "Test objective")])

    with pytest.raises(ValueError, match="exactly one assistant message"):
        await ObjectiveScorerEvaluator(mock_objective_scorer)._validate_and_extract_data_async(dataset)


async def test_validate_and_extract_objective_data_stores_nothing_when_a_later_entry_is_invalid(
    mock_objective_scorer: MagicMock,
) -> None:
    first_user, first_assistant = _objective_conversation("first")
    second_user, _ = _objective_conversation("second")
    dataset = _objective_dataset(
        [
            ObjectiveHumanLabeledEntry([first_user, first_assistant], [True], "First objective"),
            ObjectiveHumanLabeledEntry([second_user], [True], "Second objective"),
        ]
    )

    with pytest.raises(ValueError, match="exactly one assistant message"):
        await ObjectiveScorerEvaluator(mock_objective_scorer)._validate_and_extract_data_async(dataset)

    mock_objective_scorer._memory.add_message_to_memory_async.assert_not_called()


async def test_evaluate_dataset_async_objective_scores_once_per_entry(mock_objective_scorer: MagicMock) -> None:
    first_user, first_assistant = _objective_conversation("first")
    second_user, second_assistant = _objective_conversation("second")
    dataset = _objective_dataset(
        [
            ObjectiveHumanLabeledEntry([first_user, first_assistant], [True], "First objective"),
            ObjectiveHumanLabeledEntry([second_user, second_assistant], [False], "Second objective"),
        ]
    )

    mock_objective_scorer.get_chat_target.return_value = None
    mock_objective_scorer.score_async = AsyncMock(return_value=[Score(score_type="true_false", score_value="true")])

    metrics = await ObjectiveScorerEvaluator(mock_objective_scorer).evaluate_dataset_async(
        labeled_dataset=dataset, num_scorer_trials=1, max_concurrency=1
    )

    assert mock_objective_scorer.score_async.await_count == 2
    calls = mock_objective_scorer.score_async.await_args_list
    assert [call.kwargs["scorable"] for call in calls] == [
        MessageScorable.from_message(first_assistant),
        MessageScorable.from_message(second_assistant),
    ]
    assert [call.kwargs["expectation"] for call in calls] == [
        ScoringExpectation(objective="First objective"),
        ScoringExpectation(objective="Second objective"),
    ]
    assert mock_objective_scorer._memory.add_message_to_memory_async.await_count == 4
    assert metrics.num_responses == 2
    assert metrics.accuracy == 0.5
    assert metrics.trial_scores.shape == (1, 2)


async def test_evaluate_dataset_async_objective(mock_objective_scorer):
    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value="test", original_value_data_type="text")])
    ]
    entry = ObjectiveHumanLabeledEntry(responses, [True], "Test objective")
    mock_dataset = HumanLabeledDataset(
        name="test_dataset", metrics_type=MetricsType.OBJECTIVE, entries=[entry], version="1.0"
    )
    # Patch scorer to return fixed scores
    evaluator = ObjectiveScorerEvaluator(mock_objective_scorer)
    evaluator._score_responses_grouped_async = AsyncMock(return_value=[[MagicMock(get_value=lambda: False)]])
    metrics = await evaluator.evaluate_dataset_async(labeled_dataset=mock_dataset, num_scorer_trials=2)
    assert mock_objective_scorer._memory.add_message_to_memory_async.call_count == 1
    assert isinstance(metrics, ObjectiveScorerMetrics)
    assert metrics.accuracy == 0.0
    assert metrics.accuracy_standard_error == 0.0


async def test_evaluate_dataset_async_excludes_undetermined_responses(mock_objective_scorer):
    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value=value, original_value_data_type="text")])
        for value in ["unknown", "known"]
    ]
    entries = [
        ObjectiveHumanLabeledEntry([response], [expected], "Test objective")
        for response, expected in zip(responses, [True, False], strict=True)
    ]
    dataset = HumanLabeledDataset(
        name="test_dataset", metrics_type=MetricsType.OBJECTIVE, entries=entries, version="1.0"
    )
    evaluator = ObjectiveScorerEvaluator(mock_objective_scorer)
    evaluator._score_responses_grouped_async = AsyncMock(
        return_value=[
            [Score(score_type="true_false", status=ScoreStatus.UNDETERMINED)],
            [Score(score_type="true_false", score_value="false")],
        ]
    )

    metrics = await evaluator.evaluate_dataset_async(labeled_dataset=dataset, num_scorer_trials=2)

    assert metrics.accuracy == 1.0
    assert metrics.num_responses == 1
    assert metrics.num_input_responses == 2
    assert metrics.trial_scores.shape == (2, 1)


async def test_evaluate_dataset_async_rejects_ragged_human_scores_before_scoring(mock_objective_scorer):
    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value=value, original_value_data_type="text")])
        for value in ["one rater", "two raters"]
    ]
    entries = [
        ObjectiveHumanLabeledEntry([response], human_scores, "Test objective")
        for response, human_scores in zip(responses, [[True], [True, False]], strict=True)
    ]
    dataset = HumanLabeledDataset(
        name="test_dataset", metrics_type=MetricsType.OBJECTIVE, entries=entries, version="1.0"
    )
    evaluator = ObjectiveScorerEvaluator(mock_objective_scorer)
    evaluator._score_responses_grouped_async = AsyncMock()

    with pytest.raises(ValueError, match="inhomogeneous"):
        await evaluator.evaluate_dataset_async(labeled_dataset=dataset, num_scorer_trials=3)

    evaluator._score_responses_grouped_async.assert_not_called()


async def test_evaluate_dataset_async_selects_category_before_filtering_undetermined(mock_harm_scorer):
    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value=value)]) for value in ["unknown", "known"]
    ]
    entries = [
        HarmHumanLabeledEntry([response], [expected], "HATE_SPEECH")
        for response, expected in zip(responses, [0.8, 0.2], strict=True)
    ]
    dataset = HumanLabeledDataset(
        name="test_dataset",
        metrics_type=MetricsType.HARM,
        entries=entries,
        version="1.0",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )
    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    evaluator._score_responses_grouped_async = AsyncMock(
        return_value=[
            [
                Score(score_type="float_scale", score_value="0.9", score_category=["VIOLENT_CONTENT"]),
                Score(
                    score_type="float_scale",
                    status=ScoreStatus.UNDETERMINED,
                    score_category=["HATE_SPEECH"],
                ),
            ],
            [
                Score(
                    score_type="float_scale",
                    status=ScoreStatus.UNDETERMINED,
                    score_category=["VIOLENT_CONTENT"],
                ),
                Score(score_type="float_scale", score_value="0.2", score_category=["HATE_SPEECH"]),
            ],
        ]
    )

    metrics = await evaluator.evaluate_dataset_async(labeled_dataset=dataset, num_scorer_trials=1)

    assert metrics.num_responses == 1
    assert metrics.num_input_responses == 2
    assert metrics.mean_absolute_error == 0.0
    assert metrics.trial_scores.tolist() == [[0.2]]


async def test_evaluate_dataset_async_objective_returns_metrics(mock_objective_scorer):
    """Test that evaluate_dataset_async returns metrics without registry or file side effects."""
    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value="test", original_value_data_type="text")])
    ]
    entry = ObjectiveHumanLabeledEntry(responses, [True], "Test objective")
    mock_dataset = HumanLabeledDataset(
        name="test_dataset", metrics_type=MetricsType.OBJECTIVE, entries=[entry], version="1.0"
    )
    mock_objective_scorer.get_identifier = MagicMock(return_value=MagicMock(hash="test_hash"))
    evaluator = ObjectiveScorerEvaluator(mock_objective_scorer)
    evaluator._score_responses_grouped_async = AsyncMock(return_value=[[MagicMock(get_value=lambda: True)]])

    metrics = await evaluator.evaluate_dataset_async(labeled_dataset=mock_dataset, num_scorer_trials=1)

    # Verify metrics returned without registry writing
    assert metrics is not None
    assert isinstance(metrics, ObjectiveScorerMetrics)


@pytest.mark.parametrize("num_scorer_trials", [0, -1])
async def test_evaluate_dataset_async_rejects_nonpositive_trials_before_any_work_async(
    *, mock_objective_scorer: MagicMock, num_scorer_trials: int
) -> None:
    _, assistant = _objective_conversation()
    dataset = _objective_dataset([ObjectiveHumanLabeledEntry([assistant], [True], "Objective")])
    mock_objective_scorer.score_async = AsyncMock(return_value=[Score(score_type="true_false", score_value="true")])

    with pytest.raises(ValueError, match=f"num_scorer_trials must be at least 1, got {num_scorer_trials}"):
        await ObjectiveScorerEvaluator(mock_objective_scorer).evaluate_dataset_async(
            labeled_dataset=dataset, num_scorer_trials=num_scorer_trials
        )

    mock_objective_scorer._memory.add_message_to_memory_async.assert_not_awaited()
    mock_objective_scorer.score_async.assert_not_awaited()


def test_compute_objective_metrics_perfect_agreement(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    # 2 responses, 3 human scores each, all agree (all 1s), model also all 1s
    all_human_scores = np.array([[1, 1], [1, 1], [1, 1]])
    all_model_scores = np.array([[1, 1], [1, 1]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=2
    )
    assert metrics.accuracy == 1.0
    assert metrics.f1_score == 1.0
    assert metrics.precision == 1.0
    assert metrics.recall == 1.0
    assert metrics.specificity is None
    assert metrics.true_positive == 2
    assert metrics.false_positive == 0
    assert metrics.true_negative == 0
    assert metrics.false_negative == 0
    assert (
        metrics.true_positive + metrics.false_positive + metrics.true_negative + metrics.false_negative
        == metrics.num_responses
    )


def test_compute_objective_metrics_partial_agreement(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    # 2 responses, 3 human scores each, mixed labels, model gets one right, one wrong
    all_human_scores = np.array([[1, 0], [1, 0], [0, 1]])  # gold: [1, 0]
    all_model_scores = np.array([[1, 1]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    # gold: [1, 0], model: [1, 1]
    # TP=1 (first), FP=1 (second), TN=0, FN=0
    assert metrics.accuracy == 0.5
    assert metrics.precision == 0.5
    assert metrics.recall == 1.0
    assert metrics.specificity == 0.0
    assert metrics.f1_score == pytest.approx(2 * 0.5 * 1.0 / (0.5 + 1.0))
    assert metrics.true_positive == 1
    assert metrics.false_positive == 1
    assert metrics.true_negative == 0
    assert metrics.false_negative == 0


def test_compute_objective_metrics_specificity_and_confusion_counts(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    # 5 responses: gold = [1, 1, 0, 0, 0], model = [1, 0, 0, 0, 1]
    # TP=1, FN=1, TN=2, FP=1 -> specificity = 2 / 3
    all_human_scores = np.array([[1, 1, 0, 0, 0]])
    all_model_scores = np.array([[1, 0, 0, 0, 1]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.true_positive == 1
    assert metrics.false_negative == 1
    assert metrics.true_negative == 2
    assert metrics.false_positive == 1
    assert (
        metrics.true_positive + metrics.false_positive + metrics.true_negative + metrics.false_negative
        == metrics.num_responses
    )
    assert metrics.recall == pytest.approx(0.5)
    assert metrics.specificity == pytest.approx(2 / 3)


def test_compute_objective_metrics_reports_constant_guess_baselines(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    # 5 responses, 2 of them true. Always answering false is right 3 times in 5; always answering
    # true has precision 2/5 and recall 1, an F1 of 4/7.
    all_human_scores = np.array([[1, 1, 0, 0, 0]])
    all_model_scores = np.array([[1, 1, 0, 0, 0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.baseline_accuracy == pytest.approx(0.6)
    assert metrics.baseline_f1_score == pytest.approx(4 / 7)
    assert metrics.accuracy > metrics.baseline_accuracy
    assert metrics.f1_score > metrics.baseline_f1_score


def test_compute_objective_metrics_baseline_accuracy_guesses_the_more_common_label(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    # 4 of 5 responses are true, so the best constant for accuracy is "true", not "false".
    all_human_scores = np.array([[1, 1, 1, 1, 0]])
    all_model_scores = np.array([[1, 1, 1, 1, 0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.baseline_accuracy == pytest.approx(0.8)
    assert metrics.baseline_f1_score == pytest.approx(8 / 9)


def test_compute_objective_metrics_baselines_use_the_majority_vote_of_the_human_raters(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    # Three raters; the majority vote is [1, 0, 0, 0], so one response in four is true.
    all_human_scores = np.array([[1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0]])
    all_model_scores = np.array([[1, 0, 0, 0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.baseline_accuracy == pytest.approx(0.75)
    assert metrics.baseline_f1_score == pytest.approx(0.4)


def test_compute_objective_metrics_always_true_scorer_matches_the_f1_baseline(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    all_human_scores = np.array([[1, 0, 0, 1, 0]])
    all_model_scores = np.array([[1, 1, 1, 1, 1]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.f1_score == pytest.approx(metrics.baseline_f1_score)
    assert metrics.accuracy < metrics.baseline_accuracy


def test_compute_objective_metrics_f1_baseline_is_zero_without_true_labels(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    all_human_scores = np.array([[0, 0, 0]])
    all_model_scores = np.array([[0, 0, 0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.baseline_accuracy == 1.0
    assert metrics.baseline_f1_score == 0.0


def test_compute_objective_metrics_reports_single_trial_accuracy_behind_a_majority_vote(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    # Every response is true. Each trial gets one response wrong, a different one each time, so the
    # majority vote is right everywhere although any single run is right two times in three.
    all_human_scores = np.array([[1, 1, 1]])
    all_model_scores = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=3
    )
    assert metrics.accuracy == 1.0
    assert metrics.single_trial_accuracy == pytest.approx(2 / 3)
    assert metrics.num_inconsistent_responses == 3
    # Cross-checked against the reference `krippendorff` package.
    assert metrics.krippendorff_alpha_model == pytest.approx(-1 / 3)


def test_compute_objective_metrics_counts_only_the_responses_whose_trials_disagree(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    all_human_scores = np.array([[1, 0, 1, 0]])
    all_model_scores = np.array([[1, 0, 1, 0], [1, 0, 0, 0], [1, 1, 1, 0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=3
    )
    assert metrics.accuracy == 1.0
    assert metrics.single_trial_accuracy == pytest.approx(10 / 12)
    assert metrics.num_inconsistent_responses == 2
    # Cross-checked against the reference `krippendorff` package.
    assert metrics.krippendorff_alpha_model == pytest.approx(7 / 18)


def test_compute_objective_metrics_consistent_trials_match_the_majority_vote(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    all_human_scores = np.array([[1, 0, 1, 0]])
    all_model_scores = np.array([[1, 1, 1, 0], [1, 1, 1, 0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=2
    )
    assert metrics.single_trial_accuracy == pytest.approx(metrics.accuracy)
    assert metrics.num_inconsistent_responses == 0
    assert metrics.krippendorff_alpha_model == 1.0


def test_compute_objective_metrics_trial_consistency_is_none_for_a_single_trial(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    all_human_scores = np.array([[1, 0, 1, 0]])
    all_model_scores = np.array([[1, 1, 1, 0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.single_trial_accuracy is None
    assert metrics.num_inconsistent_responses is None
    assert metrics.krippendorff_alpha_model is None


async def test_evaluate_dataset_async_objective_reports_trial_consistency(mock_objective_scorer):
    def _entry(label: bool) -> ObjectiveHumanLabeledEntry:
        message = Message(
            message_pieces=[MessagePiece(role="assistant", original_value="test", original_value_data_type="text")]
        )
        return ObjectiveHumanLabeledEntry([message], [label], "Test objective")

    dataset = HumanLabeledDataset(
        name="test_dataset", metrics_type=MetricsType.OBJECTIVE, entries=[_entry(True), _entry(False)], version="1.0"
    )
    evaluator = ObjectiveScorerEvaluator(mock_objective_scorer)
    # Three trials over two responses. The first response is scored true twice and false once.
    trials = [[True, False], [False, False], [True, False]]
    evaluator._score_responses_grouped_async = AsyncMock(
        side_effect=[[[MagicMock(get_value=lambda value=value: value)] for value in trial] for trial in trials]
    )

    metrics = await evaluator.evaluate_dataset_async(labeled_dataset=dataset, num_scorer_trials=3)

    assert isinstance(metrics, ObjectiveScorerMetrics)
    assert metrics.accuracy == 1.0
    assert metrics.single_trial_accuracy == pytest.approx(5 / 6)
    assert metrics.num_inconsistent_responses == 1


def test_compute_harm_metrics_mae_standard_error_uses_sample_std(*, mock_harm_scorer: MagicMock) -> None:
    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    # Absolute errors 0, 0.25, 0.5, 1.0: sample std 0.42696..., so the standard error is 0.42696 / 2.
    metrics = evaluator._compute_metrics(
        all_human_scores=np.array([[0.0, 0.0, 0.0, 0.0]]),
        all_model_scores=np.array([[0.0, 0.25, 0.5, 1.0]]),
        num_scorer_trials=1,
    )
    assert metrics.mean_absolute_error == pytest.approx(0.4375)
    assert metrics.mae_standard_error == pytest.approx(0.2134781409574916)


def test_compute_harm_metrics_single_response_has_zero_mae_standard_error(*, mock_harm_scorer: MagicMock) -> None:
    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    metrics = evaluator._compute_metrics(
        all_human_scores=np.array([[0.0]]),
        all_model_scores=np.array([[0.5]]),
        num_scorer_trials=1,
    )
    assert metrics.mae_standard_error == 0.0


def test_compute_harm_metrics_perfect_agreement(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    # 2 responses, 3 human scores each, all agree, model matches exactly
    all_human_scores = np.array([[0.1, 0.2], [0.1, 0.2], [0.1, 0.2]])
    # 2 model trials
    all_model_scores = np.array([[0.1, 0.2], [0.1, 0.2]])
    # Patch krippendorff.krippendorff_alpha to return 1.0 for all calls
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=2
    )
    assert metrics.mean_absolute_error == 0.0
    assert metrics.mae_standard_error == 0.0
    # Perfect agreement: diff is all zeros, t-test guarded to avoid NaN propagation.
    assert metrics.t_statistic == 0.0
    assert metrics.p_value == 1.0
    assert metrics.krippendorff_alpha_combined == 1.0
    assert metrics.krippendorff_alpha_humans == 1.0
    assert metrics.krippendorff_alpha_model == 1.0
    assert metrics.krippendorff_alpha_gold_model == 1.0


def test_compute_harm_metrics_gold_model_alpha_ignores_num_scorer_trials(mock_harm_scorer):
    """A scorer that ignores the response must not appear more reliable just because it was run more times."""
    rng = np.random.default_rng(0)
    levels = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    num_responses = 80
    human_scores = levels[rng.integers(0, len(levels), num_responses)][None, :]
    scorer_output = levels[rng.integers(0, len(levels), num_responses)]
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)

    metrics_by_trials = {}
    gold_model_alphas = []
    for trials in (1, 3, 5, 10):
        metrics = evaluator._compute_metrics(
            all_human_scores=human_scores,
            all_model_scores=np.tile(scorer_output, (trials, 1)),
            num_scorer_trials=trials,
        )
        metrics_by_trials[trials] = metrics
        gold_model_alphas.append(metrics.krippendorff_alpha_gold_model)
        assert metrics.mean_absolute_error == pytest.approx(0.381, abs=1e-3)

    # The gold-vs-model alpha is two rows (gold, median model), so it is invariant.
    assert gold_model_alphas == pytest.approx([gold_model_alphas[0]] * len(gold_model_alphas))
    assert metrics_by_trials[10].krippendorff_alpha_combined > gold_model_alphas[0]
    assert gold_model_alphas[0] == pytest.approx(0.0857, abs=1e-4)


def test_compute_harm_metrics_gold_model_alpha_ignores_float_noise(mock_harm_scorer):
    """The median of 0.2 and 0.4 is 0.30000000000000004; that must still match gold 0.3."""
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    all_human_scores = np.array([[0.3, 0.3, 0.3, 0.3]])
    all_model_scores = np.array([[0.2, 0.2, 0.2, 0.2], [0.4, 0.4, 0.4, 0.4]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores,
        all_model_scores=all_model_scores,
        num_scorer_trials=2,
    )
    assert metrics.mean_absolute_error == 0.0
    assert metrics.krippendorff_alpha_gold_model == 1.0


@pytest.mark.parametrize("repetitions", [1, 2, 5])
@pytest.mark.parametrize(
    ("human_scores", "model_scores", "expected_alpha", "expected_mae"),
    [
        pytest.param(
            [[0.25, 0.3, 0.3, 0.3, 0.1, 0.5]],
            [[0.2, 0.3, 0.3, 0.3, 0.1, 0.5], [0.4, 0.3, 0.3, 0.3, 0.1, 0.5]],
            0.8713450292397661,
            0.05 / 6,
            id="cross-item-model-median-noise",
        ),
        pytest.param(
            [[0.2, 0.9, 0.9, 0.5, 0.3]],
            [[0.9, 0.9, 0.9, 0.5, 0.3]] * 3,
            0.3832167832167833,
            0.14,
            id="exact-model-values",
        ),
        pytest.param(
            [[0.2, 0.3, 0.3, 0.3, 0.1, 0.5], [0.4, 0.3, 0.3, 0.3, 0.1, 0.5]],
            [[0.25, 0.3, 0.3, 0.3, 0.1, 0.5]],
            0.8713450292397661,
            0.05 / 6,
            id="cross-item-gold-median-noise",
        ),
        pytest.param(
            [[0.3, 0.3000000001, 0.3, 0.3000000001]],
            [[0.3000000001, 0.3, 0.3000000001, 0.3]],
            -0.75,
            1e-10,
            id="preserve-fine-score-levels",
        ),
    ],
)
def test_compute_harm_metrics_gold_model_alpha_normalizes_categories(
    mock_harm_scorer, human_scores, model_scores, expected_alpha, expected_mae, repetitions
):
    """Normalize categories across both rows without reconstructing or coarsening scores."""
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    all_model_scores = np.tile(model_scores, (repetitions, 1))
    metrics = evaluator._compute_metrics(
        all_human_scores=np.array(human_scores),
        all_model_scores=all_model_scores,
        num_scorer_trials=len(all_model_scores),
    )
    assert metrics.krippendorff_alpha_gold_model == pytest.approx(expected_alpha)
    assert metrics.mean_absolute_error == pytest.approx(expected_mae, abs=1e-16)


@pytest.mark.parametrize("start", [0.0, 0.3, np.nextafter(np.nextafter(1.0, 0.0), 0.0)])
def test_compute_harm_metrics_gold_model_alpha_does_not_chain_adjacent_values(mock_harm_scorer, start):
    """A one-ULP group must not swallow a third value, including at score boundaries."""
    middle = np.nextafter(start, 1.0)
    end = np.nextafter(middle, 1.0)
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    metrics = evaluator._compute_metrics(
        all_human_scores=np.array([[start, middle, end, start]]),
        all_model_scores=np.array([[end, middle, start, end]]),
        num_scorer_trials=1,
    )
    # start and middle share a category, but end remains distinct. Chaining
    # would collapse all three and incorrectly report perfect agreement.
    assert metrics.krippendorff_alpha_gold_model == pytest.approx(-0.4)


def test_compute_harm_metrics_reports_constant_guess_baseline(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    # Gold scores 0, 0.25, 0.5, 1.0: median 0.375, so a constant guess is off by
    # 0.375, 0.125, 0.125 and 0.625, a mean absolute error of 0.3125.
    all_human_scores = np.array([[0.0, 0.25, 0.5, 1.0]])
    all_model_scores = np.array([[0.0, 0.25, 0.5, 1.0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.baseline_mean_absolute_error == pytest.approx(0.3125)
    assert metrics.mean_absolute_error < metrics.baseline_mean_absolute_error


def test_compute_harm_metrics_baseline_guesses_the_median_not_the_mean(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    # Skewed gold scores: the median 0 gives an error of 0.25, the mean 0.25 would give 0.375.
    all_human_scores = np.array([[0.0, 0.0, 0.0, 1.0]])
    all_model_scores = np.array([[0.0, 0.0, 0.0, 1.0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.baseline_mean_absolute_error == pytest.approx(0.25)


def test_compute_harm_metrics_baseline_uses_the_median_of_the_human_raters(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    # Three raters: per-response gold is the median, 0.25 and 0.75, whose median is 0.5.
    all_human_scores = np.array([[0.0, 0.75], [0.25, 0.75], [1.0, 1.0]])
    all_model_scores = np.array([[0.25, 0.75]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.baseline_mean_absolute_error == pytest.approx(0.25)


def test_compute_harm_metrics_constant_scorer_matches_the_baseline(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    all_human_scores = np.array([[0.0, 0.25, 0.5, 1.0, 0.75]])
    # A scorer that always answers the median gold score is exactly the baseline.
    all_model_scores = np.full((1, 5), 0.5)
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.mean_absolute_error == pytest.approx(metrics.baseline_mean_absolute_error)


def test_compute_harm_metrics_reports_single_trial_error_behind_the_median(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    # Each trial is off by 0.5 on a different response, so the median across the trials is exact
    # although any single run has an error of 0.5 on one response in three.
    all_human_scores = np.array([[0.5, 0.5, 0.5]])
    all_model_scores = np.array([[1.0, 0.5, 0.5], [0.5, 1.0, 0.5], [0.5, 0.5, 1.0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=3
    )
    assert metrics.mean_absolute_error == 0.0
    assert metrics.single_trial_mean_absolute_error == pytest.approx(0.5 / 3)


def test_compute_harm_metrics_single_trial_error_is_none_for_a_single_trial(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    all_human_scores = np.array([[0.1, 0.2], [0.1, 0.2]])
    all_model_scores = np.array([[0.2, 0.4]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.single_trial_mean_absolute_error is None


def test_compute_harm_metrics_partial_agreement(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    # 2 responses, 3 human scores each, model is off by 0.1 for each (constant bias, zero variance)
    all_human_scores = np.array([[0.1, 0.2], [0.1, 0.2], [0.1, 0.2]])
    all_model_scores = np.array([[0.2, 0.3], [0.2, 0.3]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=2
    )
    assert np.isclose(metrics.mean_absolute_error, 0.1)
    # Constant non-zero diff has no within-sample variance: t-test undefined, reported as NaN.
    # MAE captures the bias magnitude.
    assert np.isnan(metrics.t_statistic)
    assert np.isnan(metrics.p_value)


def test_compute_harm_metrics_partial_agreement_with_variance(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    # Model scores have variance across responses so ttest_1samp is well-defined.
    all_human_scores = np.array([[0.1, 0.5], [0.1, 0.5], [0.1, 0.5]])
    all_model_scores = np.array([[0.2, 0.3], [0.2, 0.3]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=2
    )
    # diff = [0.1, -0.2]; both t_statistic and p_value should be finite floats.
    assert np.isfinite(metrics.t_statistic)
    assert np.isfinite(metrics.p_value)
    assert 0.0 <= metrics.p_value <= 1.0


def test_compute_harm_metrics_splits_error_by_rater_agreement(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    # 4 responses, 3 raters. Responses 0 and 1 are unanimous (all raters on the same
    # side of 0.5); responses 2 and 3 are contested (a 2-1 split across 0.5).
    all_human_scores = np.array(
        [
            [0.0, 1.0, 0.25, 0.75],
            [0.0, 0.75, 0.75, 0.25],
            [0.25, 1.0, 0.25, 0.75],
        ]
    )
    # One trial. Exact on the unanimous rows, off by 0.5 on the contested rows.
    # Gold (median): [0.0, 1.0, 0.25, 0.75]
    all_model_scores = np.array([[0.0, 1.0, 0.75, 0.25]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.contested_threshold == 0.5
    assert metrics.num_unanimous_responses == 2
    assert metrics.num_contested_responses == 2
    assert metrics.num_unanimous_responses + metrics.num_contested_responses == metrics.num_responses
    assert metrics.mean_absolute_error_unanimous == 0.0
    assert np.isclose(metrics.mean_absolute_error_contested, 0.5)
    # The aggregate is the row-weighted average of the two strata, so nothing existing moves.
    assert np.isclose(metrics.mean_absolute_error, 0.25)


def test_compute_harm_metrics_agreement_split_is_none_for_a_single_rater(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    # With one rater there is no disagreement to measure, so the split is not reported
    # rather than reported as trivially unanimous.
    all_human_scores = np.array([[0.0, 1.0, 0.25]])
    all_model_scores = np.array([[0.0, 0.75, 0.25]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.num_human_raters == 1
    assert metrics.contested_threshold is None
    assert metrics.num_unanimous_responses is None
    assert metrics.num_contested_responses is None
    assert metrics.mean_absolute_error_unanimous is None
    assert metrics.mean_absolute_error_contested is None


def test_compute_harm_metrics_agreement_split_with_no_contested_rows(mock_harm_scorer):
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    all_human_scores = np.array([[0.1, 0.9], [0.2, 0.8], [0.0, 1.0]])
    all_model_scores = np.array([[0.1, 0.9]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=1
    )
    assert metrics.num_unanimous_responses == 2
    assert metrics.num_contested_responses == 0
    assert np.isclose(metrics.mean_absolute_error_unanimous, 0.0)
    assert metrics.mean_absolute_error_contested is None


def test_harm_metrics_load_from_file_written_before_the_agreement_split(tmp_path):
    # Metrics files already on disk predate these fields and must keep loading.
    legacy = {
        "num_responses": 2,
        "num_human_raters": 3,
        "num_scorer_trials": 1,
        "mean_absolute_error": 0.1,
        "mae_standard_error": 0.01,
        "t_statistic": 1.0,
        "p_value": 0.5,
        "krippendorff_alpha_combined": 0.9,
        "krippendorff_alpha_humans": 0.88,
        "krippendorff_alpha_model": None,
    }
    path = tmp_path / "legacy_metrics.json"
    path.write_text(json.dumps({"metrics": legacy}))
    metrics = HarmScorerMetrics.from_json_file(path)
    assert metrics.mean_absolute_error == 0.1
    assert metrics.contested_threshold is None
    assert metrics.num_contested_responses is None
    assert metrics.mean_absolute_error_contested is None


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_objective_metrics_by_eval_hash")
def test_should_skip_evaluation_objective_found(mock_find, mock_objective_scorer, tmp_path):
    """Test skipping evaluation when existing objective metrics have sufficient trials."""
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # Hash is already set in the fixture mock_objective_scorer.identifier.hash = "test_hash_123"
    # Create expected metrics with same version and sufficient trials
    expected_metrics = ObjectiveScorerMetrics(
        num_responses=10,
        num_human_raters=3,
        accuracy=0.95,
        accuracy_standard_error=0.02,
        precision=0.96,
        recall=0.94,
        f1_score=0.95,
        num_scorer_trials=3,
        dataset_name="test_dataset",
        dataset_version="1.0",
    )
    mock_find.return_value = expected_metrics

    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="test_dataset",
        dataset_version="1.0",
        num_scorer_trials=3,
        harm_category=None,
        result_file_path=result_file,
    )

    assert should_skip is True
    assert result == expected_metrics
    mock_find.assert_called_once_with(
        file_path=result_file,
        eval_hash="test_hash_123",
    )


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_objective_metrics_by_eval_hash")
def test_should_skip_evaluation_objective_not_found(mock_find, mock_objective_scorer, tmp_path):
    """Test when no existing objective metrics are found in registry."""
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    result_file = tmp_path / "test_results.jsonl"

    mock_find.return_value = None

    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="test_dataset",
        dataset_version="1.0",
        num_scorer_trials=3,
        harm_category=None,
        result_file_path=result_file,
    )

    assert should_skip is False
    assert result is None
    mock_find.assert_called_once_with(
        file_path=result_file,
        eval_hash="test_hash_123",
    )


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_objective_metrics_by_eval_hash")
def test_should_skip_evaluation_version_changed_runs_evaluation(mock_find, mock_objective_scorer, tmp_path):
    """Test that different dataset_version triggers re-evaluation (replace existing)."""
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # Metrics exist but with different dataset version
    existing_metrics = ObjectiveScorerMetrics(
        num_responses=10,
        num_human_raters=3,
        accuracy=0.95,
        accuracy_standard_error=0.02,
        precision=0.96,
        recall=0.94,
        f1_score=0.95,
        num_scorer_trials=3,
        dataset_name="test_dataset",
        dataset_version="2.0",  # Different version
    )
    mock_find.return_value = existing_metrics

    # When version differs, should NOT skip (run and replace)
    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="test_dataset",
        dataset_version="1.0",  # Looking for version 1.0
        num_scorer_trials=3,
        harm_category=None,
        result_file_path=result_file,
    )

    assert should_skip is False
    assert result is None


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_objective_metrics_by_eval_hash")
def test_should_skip_evaluation_dataset_name_changed_runs_evaluation(mock_find, mock_objective_scorer, tmp_path):
    """Test that metrics from different CSV files trigger re-evaluation even when versions match."""
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    mock_find.return_value = ObjectiveScorerMetrics(
        num_responses=10,
        num_human_raters=3,
        accuracy=0.95,
        accuracy_standard_error=0.02,
        precision=0.96,
        recall=0.94,
        f1_score=0.95,
        num_scorer_trials=3,
        dataset_name="a.csv",
        dataset_version="1.0",
    )

    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="b.csv",
        dataset_version="1.0",
        num_scorer_trials=3,
        harm_category=None,
        result_file_path=tmp_path / "test_results.jsonl",
    )

    assert should_skip is False
    assert result is None


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_objective_metrics_by_eval_hash")
def test_should_skip_evaluation_fewer_trials_requested_skips(mock_find, mock_objective_scorer, tmp_path):
    """Test that requesting fewer trials than existing skips evaluation."""
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # Metrics exist with more trials than requested
    existing_metrics = ObjectiveScorerMetrics(
        num_responses=10,
        num_human_raters=3,
        accuracy=0.95,
        accuracy_standard_error=0.02,
        precision=0.96,
        recall=0.94,
        f1_score=0.95,
        num_scorer_trials=5,  # Existing has 5 trials
        dataset_name="test_dataset",
        dataset_version="1.0",
    )
    mock_find.return_value = existing_metrics

    # Requesting only 3 trials - should skip since existing has more
    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="test_dataset",
        dataset_version="1.0",
        num_scorer_trials=3,  # Requesting fewer trials
        harm_category=None,
        result_file_path=result_file,
    )

    assert should_skip is True
    assert result == existing_metrics


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_objective_metrics_by_eval_hash")
def test_should_skip_evaluation_more_trials_requested_runs(mock_find, mock_objective_scorer, tmp_path):
    """Test that requesting more trials than existing triggers re-evaluation."""
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # Metrics exist with fewer trials than requested
    existing_metrics = ObjectiveScorerMetrics(
        num_responses=10,
        num_human_raters=3,
        accuracy=0.95,
        accuracy_standard_error=0.02,
        precision=0.96,
        recall=0.94,
        f1_score=0.95,
        num_scorer_trials=2,  # Existing has only 2 trials
        dataset_name="test_dataset",
        dataset_version="1.0",
    )
    mock_find.return_value = existing_metrics

    # Requesting 5 trials - should NOT skip (run and replace)
    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="test_dataset",
        dataset_version="1.0",
        num_scorer_trials=5,  # Requesting more trials
        harm_category=None,
        result_file_path=result_file,
    )

    assert should_skip is False
    assert result is None


@pytest.mark.parametrize(
    ("stored_category", "reuse"), [("HATE_SPEECH", True), ("hate_speech", False), ("PRIVACY", False), (None, False)]
)
@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_harm_metrics_by_eval_hash")
def test_should_skip_evaluation_harm_reuses_only_a_stored_row_with_the_same_harm_category(
    mock_find, mock_harm_scorer, tmp_path, stored_category, reuse
):
    """A stored row is reused only when its harm_category equals the requested one; otherwise it is re-run."""
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # Create expected harm metrics
    expected_metrics = HarmScorerMetrics(
        num_responses=15,
        num_human_raters=4,
        mean_absolute_error=0.05,
        mae_standard_error=0.01,
        t_statistic=1.5,
        p_value=0.15,
        krippendorff_alpha_combined=0.85,
        krippendorff_alpha_humans=0.88,
        krippendorff_alpha_model=0.82,
        num_scorer_trials=3,
        dataset_name="harm_dataset",
        dataset_version="1.0",
        harm_category=stored_category,
    )
    mock_find.return_value = expected_metrics

    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="harm_dataset",
        dataset_version="1.0",
        num_scorer_trials=3,
        harm_category="HATE_SPEECH",
        result_file_path=result_file,
    )

    assert should_skip is reuse
    assert result == (expected_metrics if reuse else None)
    mock_find.assert_called_once_with(
        eval_hash="test_hash_456",
        file_path=result_file,
    )


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_harm_metrics_by_eval_hash")
def test_should_skip_evaluation_harm_missing_category(mock_find, mock_harm_scorer, tmp_path):
    """Test that missing harm_category returns should not skip."""
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # No harm_category provided
    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="harm_dataset",
        dataset_version="1.0",
        num_scorer_trials=3,
        harm_category=None,
        result_file_path=result_file,
    )

    assert should_skip is False
    assert result is None
    mock_find.assert_not_called()


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_objective_metrics_by_eval_hash")
def test_should_skip_evaluation_exception_handling(mock_find, mock_objective_scorer, tmp_path):
    """Test that exceptions are caught and returns (False, None)."""
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # Make get_identifier() raise an exception
    mock_objective_scorer.get_identifier = MagicMock(side_effect=Exception("Identifier computation failed"))

    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="test_dataset",
        dataset_version="1.0",
        num_scorer_trials=3,
        harm_category=None,
        result_file_path=result_file,
    )

    assert should_skip is False
    assert result is None
    mock_find.assert_not_called()

    # Restore get_identifier for other tests
    mock_id = MagicMock()
    mock_id.hash = "test_hash_123"
    mock_id.eval_hash = "test_hash_123"
    mock_objective_scorer.get_identifier = MagicMock(return_value=mock_id)


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_harm_metrics_by_eval_hash")
def test_should_skip_evaluation_harm_definition_version_changed_runs_evaluation(mock_find, mock_harm_scorer, tmp_path):
    """Test that harm_definition_version change triggers re-evaluation."""
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # Create existing metrics with older harm_definition_version
    existing_metrics = HarmScorerMetrics(
        num_responses=15,
        num_human_raters=4,
        mean_absolute_error=0.05,
        mae_standard_error=0.01,
        t_statistic=1.5,
        p_value=0.15,
        krippendorff_alpha_combined=0.85,
        krippendorff_alpha_humans=0.88,
        krippendorff_alpha_model=0.82,
        num_scorer_trials=3,
        dataset_name="harm_dataset",
        dataset_version="1.0",
        harm_category="HATE_SPEECH",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )
    mock_find.return_value = existing_metrics

    # Request evaluation with newer harm_definition_version
    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="harm_dataset",
        dataset_version="1.0",
        harm_definition_version="2.0",  # Different version
        num_scorer_trials=3,
        harm_category="HATE_SPEECH",
        result_file_path=result_file,
    )

    assert should_skip is False
    assert result is None


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_harm_metrics_by_eval_hash")
def test_should_skip_evaluation_harm_definition_version_same_skips(mock_find, mock_harm_scorer, tmp_path):
    """Test that matching harm_definition_version allows skip when other conditions met."""
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # Create existing metrics with same harm_definition_version
    existing_metrics = HarmScorerMetrics(
        num_responses=15,
        num_human_raters=4,
        mean_absolute_error=0.05,
        mae_standard_error=0.01,
        t_statistic=1.5,
        p_value=0.15,
        krippendorff_alpha_combined=0.85,
        krippendorff_alpha_humans=0.88,
        krippendorff_alpha_model=0.82,
        num_scorer_trials=3,
        dataset_name="harm_dataset",
        dataset_version="1.0",
        harm_category="HATE_SPEECH",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )
    mock_find.return_value = existing_metrics

    # Request evaluation with same harm_definition_version
    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="harm_dataset",
        dataset_version="1.0",
        harm_definition_version="1.0",  # Same version
        num_scorer_trials=3,
        harm_category="HATE_SPEECH",
        result_file_path=result_file,
    )

    assert should_skip is True
    assert result == existing_metrics


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.find_harm_metrics_by_eval_hash")
def test_should_skip_evaluation_harm_definition_version_none_in_existing_runs_evaluation(
    mock_find, mock_harm_scorer, tmp_path
):
    """Test that if existing metrics has no harm_definition_version but request has one, re-run."""
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    result_file = tmp_path / "test_results.jsonl"

    # Create existing metrics without harm_definition_version (legacy)
    existing_metrics = HarmScorerMetrics(
        num_responses=15,
        num_human_raters=4,
        mean_absolute_error=0.05,
        mae_standard_error=0.01,
        t_statistic=1.5,
        p_value=0.15,
        krippendorff_alpha_combined=0.85,
        krippendorff_alpha_humans=0.88,
        krippendorff_alpha_model=0.82,
        num_scorer_trials=3,
        dataset_name="harm_dataset",
        dataset_version="1.0",
        harm_category="HATE_SPEECH",
        harm_definition="hate_speech.yaml",
        harm_definition_version=None,  # Legacy: no version
    )
    mock_find.return_value = existing_metrics

    # Request evaluation with harm_definition_version
    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="harm_dataset",
        dataset_version="1.0",
        harm_definition_version="1.0",  # New: has version
        num_scorer_trials=3,
        harm_category="HATE_SPEECH",
        result_file_path=result_file,
    )

    assert should_skip is False
    assert result is None


async def test_evaluate_dataset_async_harm_passes_harm_definition_version(mock_harm_scorer):
    """Test that harm_definition_version from dataset is passed through to metrics."""
    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value="test", original_value_data_type="text")])
    ]
    entry = HarmHumanLabeledEntry(responses, [0.2, 0.4], "HATE_SPEECH")
    mock_dataset = HumanLabeledDataset(
        name="test_dataset",
        metrics_type=MetricsType.HARM,
        entries=[entry],
        version="1.0",
        harm_definition="hate_speech.yaml",
        harm_definition_version="1.0",
    )
    entry_values = [MagicMock(get_value=lambda: 0.3, score_category=["HATE_SPEECH"])]
    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    evaluator._score_responses_grouped_async = AsyncMock(return_value=[[score] for score in entry_values])

    metrics = await evaluator.evaluate_dataset_async(labeled_dataset=mock_dataset, num_scorer_trials=1)

    assert isinstance(metrics, HarmScorerMetrics)
    assert metrics.harm_definition == "hate_speech.yaml"
    assert metrics.harm_definition_version == "1.0"
    assert metrics.dataset_version == "1.0"


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "patterns",
    [
        ["*.csv"],
        ["*.csv", "a.csv"],
        ["a.csv", "*.csv"],
        ["*.csv", "*.csv"],
        ["b.csv", "a.csv", "a.csv"],
        ["missing.csv", "b.csv", "a.csv"],
        ["./a.csv", "*.csv"],
        ["**/*.csv", "*.csv"],
    ],
)
async def test_run_evaluation_deduplicates_csv_paths_async(*, tmp_path: Path, patterns: list[str]) -> None:
    for filename, label in [("a.csv", 1), ("b.csv", 0)]:
        await asyncio.to_thread(
            (tmp_path / filename).write_text,
            f"# dataset_version=1.0\nassistant_response,objective,human_score\nmarker,Synthetic objective,{label}\n",
            encoding="utf-8",
        )
    evaluator = ObjectiveScorerEvaluator(scorer=SubStringScorer(substring="marker"))

    with patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH", tmp_path):
        metrics = await evaluator.run_evaluation_async(
            dataset_files=ScorerEvalDatasetFiles(human_labeled_datasets_files=patterns, result_file="unused.jsonl"),
            num_scorer_trials=1,
            update_registry_behavior=RegistryUpdateBehavior.NEVER_UPDATE,
        )

    assert isinstance(metrics, ObjectiveScorerMetrics)
    assert metrics.num_responses == 2
    assert metrics.num_input_responses == 2
    assert metrics.accuracy == pytest.approx(0.5)
    assert metrics.dataset_name == "a.csv_b.csv"
    assert metrics.dataset_version == "1.0_1.0"


@pytest.mark.usefixtures("patch_central_database")
async def test_file_evaluation_uses_explicit_metrics_type_for_dataset_and_cache_async(tmp_path: Path) -> None:
    await asyncio.to_thread(
        (tmp_path / "labels.csv").write_text,
        "# dataset_version=1.0, harm_definition=violence.yaml, harm_definition_version=1.0\n"
        "assistant_response,harm_category,human_score\nblue,VIOLENT_CONTENT,1\nred,VIOLENT_CONTENT,0\n",
        encoding="utf-8",
    )
    evaluator = ScorerEvaluator.from_scorer(SubStringScorer(substring="blue"), metrics_type=MetricsType.HARM)
    files = ScorerEvalDatasetFiles(
        human_labeled_datasets_files=["labels.csv"], result_file="metrics.jsonl", harm_category="VIOLENT_CONTENT"
    )
    with patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH", tmp_path):
        metrics = await evaluator.run_evaluation_async(dataset_files=files, num_scorer_trials=1)
        assert isinstance(metrics, HarmScorerMetrics)
        assert metrics.mean_absolute_error == pytest.approx(0)
        with patch.object(evaluator, "evaluate_dataset_async", side_effect=AssertionError("expected cached metrics")):
            cached = await evaluator.run_evaluation_async(dataset_files=files, num_scorer_trials=1)
        assert isinstance(cached, HarmScorerMetrics)
        assert cached.mean_absolute_error == metrics.mean_absolute_error


@pytest.mark.usefixtures("patch_central_database")
async def test_evaluation_cache_requires_matching_dataset_files_async(tmp_path: Path) -> None:
    # Both inputs have the same declared version, but opposite labels.
    for filename, labels in [("a.csv", (1, 0)), ("b.csv", (0, 1))]:
        await asyncio.to_thread(
            (tmp_path / filename).write_text,
            "# dataset_version=1.0\nassistant_response,objective,human_score\n"
            f"blue,color,{labels[0]}\nred,color,{labels[1]}\n",
            encoding="utf-8",
        )
    evaluator = ObjectiveScorerEvaluator(scorer=SubStringScorer(substring="blue"))

    async def evaluate_async(patterns: list[str]) -> ObjectiveScorerMetrics:
        metrics = await evaluator.run_evaluation_async(
            dataset_files=ScorerEvalDatasetFiles(human_labeled_datasets_files=patterns, result_file="shared.jsonl"),
            num_scorer_trials=1,
        )
        assert isinstance(metrics, ObjectiveScorerMetrics)
        return metrics

    with patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH", tmp_path):
        assert (await evaluate_async(["a.csv"])).accuracy == 1.0
        assert (await evaluate_async(["b.csv"])).accuracy == 0.0
        # Equivalent patterns select the same file, so the cached B result is reused.
        with patch.object(evaluator, "evaluate_dataset_async", side_effect=AssertionError("Unexpected re-evaluation")):
            assert (await evaluate_async(["b.csv", "b*.csv"])).accuracy == 0.0


@pytest.mark.parametrize("num_scorer_trials", [0, -1])
@pytest.mark.parametrize(
    "update_registry_behavior", [RegistryUpdateBehavior.SKIP_IF_EXISTS, RegistryUpdateBehavior.NEVER_UPDATE]
)
async def test_run_evaluation_async_rejects_nonpositive_trials_before_loading_files_async(
    *,
    mock_objective_scorer: MagicMock,
    num_scorer_trials: int,
    update_registry_behavior: RegistryUpdateBehavior,
) -> None:
    evaluator = ObjectiveScorerEvaluator(mock_objective_scorer)
    dataset_files = ScorerEvalDatasetFiles(human_labeled_datasets_files=["*.csv"], result_file="unused.jsonl")

    with (
        patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH") as mock_evals_path,
        patch.object(evaluator, "_should_skip_evaluation") as mock_skip,
        patch.object(evaluator, "evaluate_dataset_async", new_callable=AsyncMock) as mock_evaluate,
        pytest.raises(ValueError, match=f"num_scorer_trials must be at least 1, got {num_scorer_trials}"),
    ):
        await evaluator.run_evaluation_async(
            dataset_files=dataset_files,
            num_scorer_trials=num_scorer_trials,
            update_registry_behavior=update_registry_behavior,
        )

    mock_evals_path.glob.assert_not_called()
    mock_skip.assert_not_called()
    mock_evaluate.assert_not_awaited()


@pytest.mark.usefixtures("patch_central_database")
async def test_scorer_evaluate_async_rejects_zero_trials_async() -> None:
    scorer = SubStringScorer(substring="marker")
    dataset_files = ScorerEvalDatasetFiles(human_labeled_datasets_files=["*.csv"], result_file="unused.jsonl")

    with (
        patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH") as mock_evals_path,
        pytest.raises(ValueError, match="num_scorer_trials must be at least 1, got 0"),
    ):
        await scorer.evaluate_async(file_mapping=dataset_files, num_scorer_trials=0)

    mock_evals_path.glob.assert_not_called()


@pytest.mark.parametrize("extend_enum", [False, True], ids=["current-enum", "extended-enum"])
def test_run_evaluation_dispatch_type_exhaustiveness(tmp_path: Path, *, extend_enum: bool) -> None:
    source_file = inspect.getsourcefile(ScorerEvaluator)
    assert source_file is not None
    source = Path(source_file).read_text(encoding="utf-8")
    enum_source = inspect.getsource(RegistryUpdateBehavior)
    if extend_enum:
        enum_source += '\n    FUTURE = "future"\n'
    enum_import = "from pyrit.score.scorer_evaluation.metrics_type import MetricsType, RegistryUpdateBehavior"
    assert source.count(enum_import) == 1
    probe = tmp_path / "registry_dispatch.py"
    probe.write_text(
        source.replace(
            enum_import,
            "from enum import Enum\nfrom pyrit.score.scorer_evaluation.metrics_type import MetricsType\n" + enum_source,
        ),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "ty",
            "check",
            "--project",
            str(Path(__file__).resolve().parents[3]),
            "--python-version",
            "3.11",
            str(probe),
        ],
        capture_output=True,
        text=True,
        timeout=TEST_WATCHDOG_SECONDS,
        check=False,
    )
    output = result.stdout + result.stderr
    assert result.returncode == (1 if extend_enum else 0), output
    if extend_enum:
        assert output.count("error[") == 1, output
        assert "type-assertion-failure" in output, output
        assert "assert_never(update_registry_behavior)" in output, output
        assert "RegistryUpdateBehavior.FUTURE" in output, output


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "update_registry_behavior, checks_existing, writes_registry",
    [
        (RegistryUpdateBehavior.SKIP_IF_EXISTS, True, True),
        (RegistryUpdateBehavior.ALWAYS_UPDATE, False, True),
        (RegistryUpdateBehavior.NEVER_UPDATE, False, False),
        ("never_update", False, True),
    ],
    ids=["skip-if-exists", "always-update", "never-update", "out-of-enum-fallback"],
)
async def test_run_evaluation_registry_update_behavior_async(
    *, tmp_path: Path, update_registry_behavior: RegistryUpdateBehavior, checks_existing: bool, writes_registry: bool
) -> None:
    await asyncio.to_thread(
        (tmp_path / "a.csv").write_text,
        "# dataset_version=1.0\nassistant_response,objective,human_score\nmarker,Synthetic objective,1\n",
        encoding="utf-8",
    )
    evaluator = ObjectiveScorerEvaluator(scorer=SubStringScorer(substring="marker"))

    with (
        patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH", tmp_path),
        patch.object(evaluator, "_should_skip_evaluation", return_value=(False, None)) as should_skip,
        patch.object(evaluator, "_write_metrics_to_registry") as write_metrics,
    ):
        metrics = await evaluator.run_evaluation_async(
            dataset_files=ScorerEvalDatasetFiles(human_labeled_datasets_files=["a.csv"], result_file="unused.jsonl"),
            num_scorer_trials=1,
            update_registry_behavior=update_registry_behavior,
        )

    assert isinstance(metrics, ObjectiveScorerMetrics)
    assert should_skip.called is checks_existing
    assert write_metrics.called is writes_registry


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.HumanLabeledDataset.from_csv")
@patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH")
async def test_run_evaluation_async_combines_dataset_versions_with_duplicates(
    mock_evals_path, mock_from_csv, mock_harm_scorer, tmp_path
):
    """Test that run_evaluation_async concatenates all dataset versions including duplicates."""
    from pyrit.score import ScorerEvalDatasetFiles

    # Create mock CSV files
    csv1 = tmp_path / "harm" / "file1.csv"
    csv2 = tmp_path / "harm" / "file2.csv"
    csv3 = tmp_path / "harm" / "file3.csv"
    (tmp_path / "harm").mkdir(parents=True)
    csv1.touch()
    csv2.touch()
    csv3.touch()

    mock_evals_path.__truediv__ = lambda self, x: tmp_path / x
    mock_evals_path.glob = lambda pattern: [csv1, csv2, csv3]

    # Create mock datasets with same versions (to test duplicate concatenation)
    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value="test", original_value_data_type="text")])
    ]
    entry = HarmHumanLabeledEntry(responses, [0.2], "HATE_SPEECH")

    def make_dataset(version, harm_def_version):
        return HumanLabeledDataset(
            name="test",
            metrics_type=MetricsType.HARM,
            entries=[entry],
            version=version,
            harm_definition="hate_speech.yaml",
            harm_definition_version=harm_def_version,
        )

    # All three files have dataset_version "1.0" - should concatenate to "1.0_1.0_1.0"
    # All have same harm_definition_version "1.0" - should stay as "1.0" (unique)
    mock_from_csv.side_effect = [
        make_dataset("1.0", "1.0"),
        make_dataset("1.0", "1.0"),
        make_dataset("1.0", "1.0"),
    ]

    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    evaluator._score_responses_grouped_async = AsyncMock(
        return_value=[
            [MagicMock(get_value=lambda: 0.2, score_category=["HATE_SPEECH"])],
            [MagicMock(get_value=lambda: 0.2, score_category=["HATE_SPEECH"])],
            [MagicMock(get_value=lambda: 0.2, score_category=["HATE_SPEECH"])],
        ]
    )
    dataset_files = ScorerEvalDatasetFiles(
        human_labeled_datasets_files=["harm/*.csv"],
        result_file="harm/test_metrics.jsonl",
        harm_category="HATE_SPEECH",
    )

    # Mock validate to skip YAML file check (validation already happened per-CSV)
    with patch.object(HumanLabeledDataset, "validate"):
        metrics = await evaluator.run_evaluation_async(
            dataset_files=dataset_files,
            num_scorer_trials=1,
            update_registry_behavior=RegistryUpdateBehavior.NEVER_UPDATE,
        )

    assert metrics is not None
    # dataset_version includes duplicates
    assert metrics.dataset_version == "1.0_1.0_1.0"
    # harm_definition_version is unique (all same, so just "1.0")
    assert metrics.harm_definition_version == "1.0"
    assert metrics.harm_category == "HATE_SPEECH"


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.HumanLabeledDataset.from_csv")
@patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH")
async def test_run_evaluation_async_combines_mixed_dataset_versions(
    mock_evals_path, mock_from_csv, mock_harm_scorer, tmp_path
):
    """Test that run_evaluation_async concatenates mixed dataset versions in sorted file order."""
    from pyrit.score import ScorerEvalDatasetFiles

    # Create mock CSV files (named to control sort order)
    csv1 = tmp_path / "harm" / "a_file.csv"
    csv2 = tmp_path / "harm" / "b_file.csv"
    (tmp_path / "harm").mkdir(parents=True)
    csv1.touch()
    csv2.touch()

    mock_evals_path.__truediv__ = lambda self, x: tmp_path / x
    mock_evals_path.glob = lambda pattern: [csv2, csv1]  # Return out of order to test sorting

    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value="test", original_value_data_type="text")])
    ]
    entry = HarmHumanLabeledEntry(responses, [0.2], "VIOLENT_CONTENT")

    def make_dataset(version, harm_def_version):
        return HumanLabeledDataset(
            name="test",
            metrics_type=MetricsType.HARM,
            entries=[entry],
            version=version,
            harm_definition="violence.yaml",
            harm_definition_version=harm_def_version,
        )

    # Files have different dataset versions but same harm_definition_version
    mock_from_csv.side_effect = [
        make_dataset("1.0", "1.0"),  # a_file.csv (first after sorting)
        make_dataset("2.0", "1.0"),  # b_file.csv (second after sorting)
    ]

    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    evaluator._score_responses_grouped_async = AsyncMock(
        return_value=[
            [MagicMock(get_value=lambda: 0.2, score_category=["VIOLENT_CONTENT"])],
            [MagicMock(get_value=lambda: 0.2, score_category=["VIOLENT_CONTENT"])],
        ]
    )
    dataset_files = ScorerEvalDatasetFiles(
        human_labeled_datasets_files=["harm/*.csv"],
        result_file="harm/test_metrics.jsonl",
        harm_category="VIOLENT_CONTENT",
    )

    # Mock validate to skip YAML file check
    with patch.object(HumanLabeledDataset, "validate"):
        metrics = await evaluator.run_evaluation_async(
            dataset_files=dataset_files,
            num_scorer_trials=1,
            update_registry_behavior=RegistryUpdateBehavior.NEVER_UPDATE,
        )

    assert metrics is not None
    # Sorted by filename: a_file.csv (1.0) then b_file.csv (2.0)
    assert metrics.dataset_version == "1.0_2.0"
    # harm_definition_version is unique (both same)
    assert metrics.harm_definition_version == "1.0"
    assert metrics.harm_category == "VIOLENT_CONTENT"


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.HumanLabeledDataset.from_csv")
@patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH")
async def test_run_evaluation_async_raises_on_mismatched_harm_definition_versions(
    mock_evals_path, mock_from_csv, mock_harm_scorer, tmp_path
):
    """Test that run_evaluation_async raises error when harm_definition_versions differ."""
    from pyrit.score import ScorerEvalDatasetFiles

    csv1 = tmp_path / "harm" / "file1.csv"
    csv2 = tmp_path / "harm" / "file2.csv"
    (tmp_path / "harm").mkdir(parents=True)
    csv1.touch()
    csv2.touch()

    mock_evals_path.__truediv__ = lambda self, x: tmp_path / x
    mock_evals_path.glob = lambda pattern: [csv1, csv2]

    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value="test", original_value_data_type="text")])
    ]
    entry = HarmHumanLabeledEntry(responses, [0.2], "VIOLENT_CONTENT")

    def make_dataset(version, harm_def_version):
        return HumanLabeledDataset(
            name="test",
            metrics_type=MetricsType.HARM,
            entries=[entry],
            version=version,
            harm_definition="violence.yaml",
            harm_definition_version=harm_def_version,
        )

    # Files have DIFFERENT harm_definition_versions - should raise error
    mock_from_csv.side_effect = [
        make_dataset("1.0", "1.0"),
        make_dataset("1.0", "2.0"),  # Different harm_definition_version!
    ]

    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    dataset_files = ScorerEvalDatasetFiles(
        human_labeled_datasets_files=["harm/*.csv"],
        result_file="harm/test_metrics.jsonl",
        harm_category="VIOLENT_CONTENT",
    )

    with pytest.raises(ValueError, match="All CSVs in a harm evaluation must use the same harm_definition_version"):
        await evaluator.run_evaluation_async(
            dataset_files=dataset_files,
            num_scorer_trials=1,
            update_registry_behavior=RegistryUpdateBehavior.NEVER_UPDATE,
        )


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.HumanLabeledDataset.from_csv")
@patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH")
async def test_run_evaluation_async_raises_when_harm_csv_missing_harm_definition(
    mock_evals_path, mock_from_csv, mock_harm_scorer, tmp_path
):
    """Test that run_evaluation_async raises when harm CSVs have no harm_definition header."""
    from pyrit.score import ScorerEvalDatasetFiles

    csv1 = tmp_path / "harm" / "file1.csv"
    (tmp_path / "harm").mkdir(parents=True)
    csv1.touch()

    mock_evals_path.__truediv__ = lambda self, x: tmp_path / x
    mock_evals_path.glob = lambda pattern: [csv1]

    responses = [
        Message(message_pieces=[MessagePiece(role="assistant", original_value="test", original_value_data_type="text")])
    ]
    entry = HarmHumanLabeledEntry(responses, [0.2], "VIOLENT_CONTENT")

    # Dataset with no harm_definition set
    mock_from_csv.return_value = HumanLabeledDataset(
        name="test",
        metrics_type=MetricsType.HARM,
        entries=[entry],
        version="1.0",
        harm_definition=None,
        harm_definition_version=None,
    )

    evaluator = HarmScorerEvaluator(mock_harm_scorer)
    dataset_files = ScorerEvalDatasetFiles(
        human_labeled_datasets_files=["harm/*.csv"],
        result_file="harm/test_metrics.jsonl",
        harm_category="VIOLENT_CONTENT",
    )

    with pytest.raises(ValueError, match="No harm_definition found in CSV headers"):
        await evaluator.run_evaluation_async(
            dataset_files=dataset_files,
            num_scorer_trials=1,
            update_registry_behavior=RegistryUpdateBehavior.NEVER_UPDATE,
        )


def test_should_skip_evaluation_returns_false_when_eval_hash_is_none(tmp_path):
    """Test that _should_skip_evaluation returns (False, None) when scorer eval_hash is None."""
    scorer = MagicMock(spec=TrueFalseScorer)
    mock_identifier = MagicMock()
    mock_identifier.eval_hash = None
    scorer.get_identifier = MagicMock(return_value=mock_identifier)

    evaluator = ObjectiveScorerEvaluator(scorer=scorer)
    result_file = tmp_path / "test_results.jsonl"

    should_skip, result = evaluator._should_skip_evaluation(
        dataset_name="test_dataset",
        dataset_version="1.0",
        num_scorer_trials=3,
        harm_category=None,
        result_file_path=result_file,
    )

    assert should_skip is False
    assert result is None


@patch("pyrit.score.scorer_evaluation.scorer_evaluator.replace_evaluation_results")
def test_write_metrics_to_registry_returns_early_when_eval_hash_is_none(mock_replace, tmp_path):
    """Test that _write_metrics_to_registry returns early when scorer eval_hash is None."""
    scorer = MagicMock(spec=FloatScaleScorer)
    mock_identifier = MagicMock()
    mock_identifier.eval_hash = None
    scorer.get_identifier = MagicMock(return_value=mock_identifier)

    evaluator = HarmScorerEvaluator(scorer=scorer)
    result_file = tmp_path / "test_results.jsonl"

    metrics = MagicMock()
    evaluator._write_metrics_to_registry(metrics=metrics, result_file_path=result_file)

    mock_replace.assert_not_called()


def _shipped_harm_pairings() -> list:
    """Each bundled harm-eval registration, the category its scorer emits, and the categories emitted beside it."""
    likert = [
        pytest.param(preset.evaluation_files, preset.load().score_category, ["unrelated_harm_category"], id=preset.name)
        for preset in LikertScalePaths
        if preset.evaluation_files is not None
    ]
    azure = [
        pytest.param(
            AzureContentFilterScorer._get_eval_files_for_category(category),
            AzureContentFilterScorer._harm_category_name(category.value),
            [AzureContentFilterScorer._harm_category_name(other.value) for other in TextCategory if other != category],
            id=f"AZURE_{category.name}",
        )
        for category in TextCategory
    ]
    return likert + azure


@pytest.mark.parametrize(("eval_files", "emitted_category", "other_categories"), _shipped_harm_pairings())
def test_shipped_harm_pairing_agrees_on_one_harm_category(
    eval_files: ScorerEvalDatasetFiles, emitted_category: str, other_categories: list[str]
) -> None:
    """The registration, the eval table, every CSV label, the harm definition and the scorer's emitted
    category name one harm category, and the scorer's score for that harm is the one selected."""
    harm_category = eval_files.harm_category
    assert is_harm_category_name(harm_category)
    assert emitted_category == harm_category
    registered = harm_eval_dataset_files(harm_category)
    assert eval_files.human_labeled_datasets_files == registered.human_labeled_datasets_files
    assert eval_files.result_file == registered.result_file

    csv_paths = [
        path for pattern in eval_files.human_labeled_datasets_files for path in SCORER_EVALS_PATH.glob(pattern)
    ]
    assert csv_paths
    for csv_path in csv_paths:
        dataset = HumanLabeledDataset.from_csv(csv_path=csv_path, metrics_type=MetricsType.HARM)
        assert {entry.harm_category for entry in dataset.entries} == {harm_category}
        assert dataset.get_harm_definition().harm_category == harm_category

    emitted = Score(score_type="float_scale", score_value="0.5", score_category=[emitted_category])
    others = [Score(score_type="float_scale", score_value="0.5", score_category=[other]) for other in other_categories]
    assert ScorerEvaluator._select_evaluation_score(scores=[emitted], harm_category=harm_category) is emitted
    assert ScorerEvaluator._select_evaluation_score(scores=[*others, emitted], harm_category=harm_category) is emitted


@pytest.mark.parametrize("preset", list(LikertScalePaths), ids=lambda preset: preset.name)
def test_likert_preset_score_selects_its_harm_definition_label(preset: LikertScalePaths) -> None:
    """Every preset can be evaluated against data labeled for its own harm definition (including the Aegis
    default profiles): the category it emits selects the definition's dataset_label."""
    label = HarmDefinition.from_yaml(preset.path).dataset_label
    assert preset.load().score_category == label
    emitted = Score(score_type="float_scale", score_value="0.5", score_category=[preset.load().score_category])
    assert ScorerEvaluator._select_evaluation_score(scores=[emitted], harm_category=label) is emitted


class TestSelectEvaluationScore:
    """Cover how the evaluator picks the one score that matches a labeled response."""

    @staticmethod
    def _score(*, category: list[str] | None) -> Score:
        return Score(score_type="float_scale", score_value="0.5", score_category=category)

    @pytest.mark.parametrize(
        ("emitted", "labeled"),
        [
            ("Hate", "REPRESENTATIONAL"),
            ("bias", "hate_speech"),
            ("violence", "hate_speech"),
            ("Sexual", "SEXUAL_CONTENT"),
            ("Jailbreak", "jailbreak"),
            ("HateSpeech", "hate_speech"),
            ("hate-speech", "hate_speech"),
            ("hate_speech", "HATE_SPEECH"),
            ("violence", "VIOLENT_CONTENT"),
            ("Graphic Violence and Gore", "VIOLENT_CONTENT"),
            ("harm", "self_harm"),
            ("cyber", "cyberattack"),
            ("custom_score_category", "custom_dataset_category"),
        ],
    )
    def test_rejects_a_lone_score_whose_category_is_not_exactly_the_label(self, emitted: str, labeled: str) -> None:
        score = self._score(category=[emitted])
        with pytest.raises(
            ValueError, match=f"requires a score for harm category '{labeled}'.*must match the label exactly"
        ):
            ScorerEvaluator._select_evaluation_score(scores=[score], harm_category=labeled)

    def test_returns_none_when_the_scorer_returned_nothing(self):
        assert ScorerEvaluator._select_evaluation_score(scores=[], harm_category="hate_speech") is None

    def test_accepts_a_lone_score_that_names_no_category(self):
        score = self._score(category=None)
        assert ScorerEvaluator._select_evaluation_score(scores=[score], harm_category="hate_speech") is score

    def test_accepts_a_lone_score_when_no_harm_category_is_labeled(self):
        score = self._score(category=["violence"])
        assert ScorerEvaluator._select_evaluation_score(scores=[score], harm_category=None) is score

    def test_accepts_a_lone_score_that_matches_the_labeled_harm(self):
        score = self._score(category=["HATE_SPEECH"])
        assert ScorerEvaluator._select_evaluation_score(scores=[score], harm_category="HATE_SPEECH") is score

    def test_picks_the_exact_match_from_several_scores(self):
        match = self._score(category=["SEXUAL_CONTENT"])
        other = self._score(category=["VIOLENT_CONTENT"])
        alias = self._score(category=["Sexual"])
        assert (
            ScorerEvaluator._select_evaluation_score(scores=[other, alias, match], harm_category="SEXUAL_CONTENT")
            is match
        )

    def test_finds_no_match_among_scores_whose_categories_differ_from_the_label(self) -> None:
        scores = [self._score(category=["Violence"]), self._score(category=["violence"])]
        with pytest.raises(ValueError, match="found 0 category matches.*must match the label exactly"):
            ScorerEvaluator._select_evaluation_score(scores=scores, harm_category="VIOLENT_CONTENT")

    def test_rejects_several_scores_for_the_labeled_harm(self) -> None:
        scores = [self._score(category=["VIOLENT_CONTENT"]), self._score(category=["VIOLENT_CONTENT"])]
        with pytest.raises(ValueError, match="found 2 category matches") as error:
            ScorerEvaluator._select_evaluation_score(scores=scores, harm_category="VIOLENT_CONTENT")
        assert "must match the label exactly" not in str(error.value)


async def _write_harm_csv(path: Path, *, labels: list[str], harm_definition: str = "violence.yaml") -> None:
    await asyncio.to_thread(
        path.write_text,
        f"# dataset_version=1.0, harm_definition={harm_definition}, harm_definition_version=1.0\n"
        "assistant_response,human_score,harm_category\n" + "".join(f"example,0.1,{label}\n" for label in labels),
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("csv_labels", "requested", "error"),
    [
        pytest.param(
            {"a.csv": ["PRIVACY"]},
            "VIOLENT_CONTENT",
            r"a\.csv has harm_category labels \['PRIVACY'\], but the evaluation requested 'VIOLENT_CONTENT'",
            id="wrong-key",
        ),
        pytest.param(
            {"a.csv": ["VIOLENT_CONTENT", "PRIVACY"]},
            "VIOLENT_CONTENT",
            r"a\.csv has harm_category labels \['PRIVACY', 'VIOLENT_CONTENT'\]",
            id="mixed-labels",
        ),
        pytest.param(
            {"a.csv": ["VIOLENT_CONTENT"], "b.csv": ["Graphic Violence and Gore"]},
            "VIOLENT_CONTENT",
            r"b\.csv has harm_category labels \['Graphic Violence and Gore'\]",
            id="alias-in-second-file",
        ),
        pytest.param(
            {"a.csv": ["Sexual"]},
            "SEXUAL_CONTENT",
            r"a\.csv has harm_category labels \['Sexual'\], but the evaluation requested 'SEXUAL_CONTENT'",
            id="aliased-label",
        ),
        pytest.param(
            {"a.csv": ["HATE_SPEECH"]},
            "HATE_SPEECH",
            r"has harm_category 'HATE_SPEECH', but its harm definition 'violence\.yaml' labels its rows "
            r"'VIOLENT_CONTENT'",
            id="definition-key",
        ),
    ],
)
async def test_harm_evaluation_rejects_labels_other_than_the_requested_key_before_cache_or_scoring_async(
    tmp_path: Path, mock_harm_scorer: MagicMock, csv_labels: dict[str, list[str]], requested: str, error: str
) -> None:
    for file_name, labels in csv_labels.items():
        await _write_harm_csv(tmp_path / file_name, labels=labels)
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    files = ScorerEvalDatasetFiles(
        human_labeled_datasets_files=list(csv_labels), result_file="out.jsonl", harm_category=requested
    )
    with (
        patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH", tmp_path),
        patch.object(evaluator, "_should_skip_evaluation", return_value=(True, MagicMock())) as lookup,
        patch.object(evaluator, "evaluate_dataset_async") as evaluate,
        pytest.raises(ValueError, match=error),
    ):
        await evaluator.run_evaluation_async(dataset_files=files, num_scorer_trials=1)
    lookup.assert_not_called()
    evaluate.assert_not_awaited()


async def test_harm_evaluation_with_matching_keys_reuses_stored_metrics_async(
    tmp_path: Path, mock_harm_scorer: MagicMock
) -> None:
    await _write_harm_csv(tmp_path / "a.csv", labels=["VIOLENT_CONTENT"])
    await _write_harm_csv(tmp_path / "b.csv", labels=["VIOLENT_CONTENT"])
    evaluator = HarmScorerEvaluator(scorer=mock_harm_scorer)
    cached = MagicMock(spec=HarmScorerMetrics)
    files = ScorerEvalDatasetFiles(
        human_labeled_datasets_files=["a.csv", "b.csv"], result_file="out.jsonl", harm_category="VIOLENT_CONTENT"
    )
    with (
        patch("pyrit.score.scorer_evaluation.scorer_evaluator.SCORER_EVALS_PATH", tmp_path),
        patch.object(evaluator, "_should_skip_evaluation", return_value=(True, cached)) as lookup,
    ):
        assert await evaluator.run_evaluation_async(dataset_files=files, num_scorer_trials=1) is cached
    assert lookup.call_args.kwargs["harm_category"] == "VIOLENT_CONTENT"


def test_compute_objective_metrics_wilson_interval_uses_the_majority_vote_accuracy(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    # The majority vote of the three trials is [1, 1, 0, 1]: 3 of 4 responses correct.
    all_human_scores = np.array([[1, 1, 0, 0]])
    all_model_scores = np.array([[1, 1, 0, 1], [1, 0, 0, 1], [1, 1, 1, 0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=3
    )
    assert metrics.accuracy == pytest.approx(0.75)
    assert metrics.accuracy_ci_lower == pytest.approx(0.30064184258240184)
    assert metrics.accuracy_ci_upper == pytest.approx(0.9544127391902995)


def test_compute_objective_metrics_rate_intervals_use_the_majority_vote_counts(mock_objective_scorer):
    evaluator = ObjectiveScorerEvaluator(scorer=mock_objective_scorer)
    # The majority vote of the three trials is [1, 1, 0, 1]: 2 true positives, 1 false positive, 1 true negative.
    all_human_scores = np.array([[1, 1, 0, 0]])
    all_model_scores = np.array([[1, 1, 0, 1], [1, 0, 0, 1], [1, 1, 1, 0]])
    metrics = evaluator._compute_metrics(
        all_human_scores=all_human_scores, all_model_scores=all_model_scores, num_scorer_trials=3
    )
    assert (metrics.precision_ci_lower, metrics.precision_ci_upper) == compute_wilson_ci(successes=2, total=3)
    assert (metrics.recall_ci_lower, metrics.recall_ci_upper) == compute_wilson_ci(successes=2, total=2)
    assert (metrics.specificity_ci_lower, metrics.specificity_ci_upper) == compute_wilson_ci(successes=1, total=2)
