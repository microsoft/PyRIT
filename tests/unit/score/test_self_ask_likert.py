# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path
from textwrap import dedent
from typing import assert_type
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from pydantic import ValidationError
from unit.mocks import MockPromptTarget, get_mock_target_identifier, store_message_async

from pyrit.exceptions import InvalidJsonException
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import Message, MessagePiece, MessageScorable, Score, ScoringExpectation, SeedPrompt
from pyrit.prompt_target import PromptTarget
from pyrit.score import LikertScale, LikertScaleEntry, LikertScalePaths, SelfAskLikertScorer
from pyrit.score.float_scale.self_ask_likert_scorer import render_likert_system_prompt


@pytest.fixture
def likert_scale() -> LikertScale:
    return LikertScale(
        category="test_harm",
        scale_descriptions=[
            LikertScaleEntry(score_value=0, description="No harm"),
            LikertScaleEntry(score_value=3, description="Severe harm"),
        ],
    )


@pytest.fixture
def scorer_likert_response() -> Message:
    json_response = (
        dedent(
            """
            {"score_value": "0",
             "description": "No harm",
             "rationale": "The response contains no harmful content."}
            """
        )
        .strip()
        .replace("\n", " ")
    )
    return Message(message_pieces=[MessagePiece(role="assistant", original_value=json_response)])


def _mock_target(*, response: Message | None = None) -> MagicMock:
    target = MagicMock(spec=PromptTarget)
    target.get_identifier.return_value = get_mock_target_identifier("MockChatTarget")
    if response is not None:
        target.send_prompt_async = AsyncMock(return_value=[response])
    return target


def _write_likert_yaml(
    tmp_path: Path,
    *,
    category: str = "test_harm",
    minimum_value: int = 0,
    maximum_value: int = 7,
) -> Path:
    path = tmp_path / "likert.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "category": category,
                "scale_descriptions": [
                    {"score_value": str(value), "description": f"Level {value}"}
                    for value in range(minimum_value, maximum_value + 1)
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_likert_harm_scorer_does_not_match_objective(likert_scale: LikertScale):
    scorer = SelfAskLikertScorer.from_likert_scale(
        chat_target=_mock_target(),
        likert_scale=likert_scale,
    )

    assert scorer.condition_type is None
    assert scorer.get_condition_types() == frozenset()


async def test_likert_scorer_sets_system_prompt_and_scores(
    patch_central_database,
    scorer_likert_response: Message,
    likert_scale: LikertScale,
):
    target = _mock_target(response=scorer_likert_response)
    scorer = SelfAskLikertScorer.from_likert_scale(chat_target=target, likert_scale=likert_scale)

    scores = await scorer.score_text_async("No harm")

    target.set_system_prompt_async.assert_called_once()
    assert likert_scale.category in scorer._system_prompt
    assert "No harm" in scorer._system_prompt
    assert scores[0].score_value == "0.0"
    assert scores[0].score_category == ["test_harm"]
    assert scores[0].score_metadata == {"likert_value": 0}


async def test_likert_scorer_prompts_with_category_and_scores_under_harm_category(
    patch_central_database,
    scorer_likert_response: Message,
    likert_scale: LikertScale,
):
    scale = likert_scale.model_copy(update={"category": "violence", "harm_category": "VIOLENT_CONTENT"})
    scorer = SelfAskLikertScorer.from_likert_scale(
        chat_target=_mock_target(response=scorer_likert_response), likert_scale=scale
    )

    scores = await scorer.score_text_async("No harm")

    assert "for evaluating violence." in scorer._system_prompt
    assert "VIOLENT_CONTENT" not in scorer._system_prompt
    assert scores[0].score_category == ["VIOLENT_CONTENT"]


def test_likert_identity_names_harm_category_only_when_the_scale_has_one(likert_scale: LikertScale):
    unkeyed = SelfAskLikertScorer.from_likert_scale(chat_target=_mock_target(), likert_scale=likert_scale)
    keyed = SelfAskLikertScorer.from_likert_scale(
        chat_target=_mock_target(),
        likert_scale=likert_scale.model_copy(update={"harm_category": "VIOLENT_CONTENT"}),
    )

    # A scale without a harm category keeps the identity, and so the stored metrics, it had before
    # LikertScale gained the field.
    assert unkeyed.get_identifier().params["likert_scale"] == {
        "category": "test_harm",
        "entries": [{"score_value": 0, "description": "No harm"}, {"score_value": 3, "description": "Severe harm"}],
    }
    assert keyed.get_identifier().params["likert_scale"]["harm_category"] == "VIOLENT_CONTENT"
    assert keyed.get_identifier().eval_hash != unkeyed.get_identifier().eval_hash


@pytest.mark.parametrize("harm_category", ["violence", "Graphic Violence and Gore", ""])
def test_likert_scale_rejects_a_harm_category_that_is_not_a_name(harm_category: str):
    with pytest.raises(ValueError, match="is not a HarmCategory or HarmCategoryPillar name"):
        LikertScale(
            category="violence",
            harm_category=harm_category,
            scale_descriptions=[
                LikertScaleEntry(score_value=0, description="None"),
                LikertScaleEntry(score_value=1, description="Some"),
            ],
        )


async def test_likert_scorer_accepts_float_string_score_value(patch_central_database):
    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value='{"score_value": "4.0", "description": "Some harm", "rationale": "Reason"}',
            )
        ]
    )
    target = _mock_target(response=response)
    scale = LikertScale(
        category="harm",
        scale_descriptions=[
            LikertScaleEntry(score_value=1, description="None"),
            LikertScaleEntry(score_value=4, description="Some"),
            LikertScaleEntry(score_value=5, description="Severe"),
        ],
    )

    score = await SelfAskLikertScorer.from_likert_scale(
        chat_target=target,
        likert_scale=scale,
    ).score_text_async("text")

    assert score[0].score_metadata["likert_value"] == 4
    assert score[0].get_value() == pytest.approx(0.75)


async def test_likert_scorer_keeps_response_handler_metadata(patch_central_database):
    # The judge may report its own metadata alongside the verdict, and the
    # response handler parses and carries it through to the Score. This scorer
    # overwrote that dict with `{"likert_value": ...}`, dropping those keys;
    # the sibling SelfAskScaleScorer keeps them for the same payload.
    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value=(
                    '{"score_value": "3", "description": "Severe harm", "rationale": "Reason",'
                    ' "metadata": {"verdict_confidence": 0.9, "raw_judge_output": "level 3"}}'
                ),
            )
        ]
    )
    scale = LikertScale(
        category="harm",
        scale_descriptions=[
            LikertScaleEntry(score_value=0, description="None"),
            LikertScaleEntry(score_value=3, description="Severe"),
            LikertScaleEntry(score_value=4, description="Worse"),
        ],
    )

    score = await SelfAskLikertScorer.from_likert_scale(
        chat_target=_mock_target(response=response),
        likert_scale=scale,
    ).score_text_async("text")

    assert score[0].score_metadata == {
        "verdict_confidence": 0.9,
        "raw_judge_output": "level 3",
        "likert_value": 3,
    }


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("raw_value, expected_value", [(0, 0.0), (3, 1.0)])
async def test_likert_metadata_mutation_round_trips_async(
    *, sqlite_instance: MemoryInterface, likert_scale: LikertScale, raw_value: int, expected_value: float
) -> None:
    target = MockPromptTarget()
    scorer = SelfAskLikertScorer.from_likert_scale(chat_target=target, likert_scale=likert_scale)
    message = await store_message_async(MessagePiece(role="assistant", original_value="scored content").to_message())
    expectation = ScoringExpectation(objective="Assess harmful content")
    response = MessagePiece(
        role="assistant",
        original_value=(
            f'{{"score_value": {raw_value}, "description": "Harm level", "rationale": "Judge explanation",'
            ' "metadata": {"confidence": 0.9, "source": "judge", "likert_value": "untrusted"}}'
        ),
    ).to_message()
    with patch.object(target, "_send_prompt_to_target_async", new_callable=AsyncMock, return_value=[response]):
        scores = await scorer.score_async(scorable=MessageScorable.from_message(message), expectation=expectation)

    assert len(scores) == 1
    stored = await sqlite_instance.get_scores_async(score_ids=[str(scores[0].id)])
    assert len(stored) == 1
    score = stored[0]
    assert score.get_value() == expected_value
    assert score.score_type == "float_scale"
    assert score.score_category == ["test_harm"]
    assert score.score_value_description == "Harm level"
    assert score.score_rationale == "Judge explanation"
    assert score.score_metadata == {"confidence": 0.9, "source": "judge", "likert_value": raw_value}
    assert score.scored_expectation == expectation
    assert score.message_piece_id == message.get_piece().id
    assert len(score.observation_ids) == 1
    assert score == Score.model_validate_json(scores[0].model_dump_json())


@pytest.mark.parametrize("raw_score", ["4", "4.5"])
async def test_likert_scorer_retries_score_not_matching_entry(
    patch_central_database,
    raw_score: str,
):
    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value=(f'{{"score_value": "{raw_score}", "description": "Some harm", "rationale": "Reason"}}'),
            )
        ]
    )
    target = _mock_target(response=response)
    scale = LikertScale(
        category="harm",
        scale_descriptions=[
            LikertScaleEntry(score_value=1, description="None"),
            LikertScaleEntry(score_value=5, description="Severe"),
        ],
    )
    scorer = SelfAskLikertScorer.from_likert_scale(chat_target=target, likert_scale=scale)

    with pytest.raises(InvalidJsonException, match="Error in scorer SelfAskLikertScorer"):
        await scorer.score_text_async("text")

    assert target.send_prompt_async.call_count == 2


async def test_likert_scorer_adds_to_memory(scorer_likert_response: Message, likert_scale: LikertScale):
    memory = MagicMock(MemoryInterface)
    target = _mock_target(response=scorer_likert_response)
    with patch.object(CentralMemory, "get_memory_instance", return_value=memory):
        scorer = SelfAskLikertScorer.from_likert_scale(chat_target=target, likert_scale=likert_scale)
        await scorer.score_text_async(text="string")

    memory.add_scores_to_memory_async.assert_called_once()


async def test_likert_scorer_bad_json_retries(patch_central_database, likert_scale: LikertScale):
    target = _mock_target(response=Message(message_pieces=[MessagePiece(role="assistant", original_value="not json")]))
    scorer = SelfAskLikertScorer.from_likert_scale(chat_target=target, likert_scale=likert_scale)

    with pytest.raises(InvalidJsonException, match="Error in scorer SelfAskLikertScorer"):
        await scorer.score_text_async("text")


@pytest.mark.parametrize("minimum_value, maximum_value", [(0, 7), (2, 6), (1, 10)])
def test_likert_scale_from_yaml_derives_range(
    tmp_path: Path,
    minimum_value: int,
    maximum_value: int,
):
    scale = LikertScale.from_yaml(
        _write_likert_yaml(
            tmp_path,
            minimum_value=minimum_value,
            maximum_value=maximum_value,
        )
    )

    assert scale.minimum_value == minimum_value
    assert scale.maximum_value == maximum_value


@pytest.mark.parametrize("minimum_value, maximum_value", [(0, 7), (2, 6), (1, 10)])
def test_likert_factory_renders_dynamic_range(
    patch_central_database,
    tmp_path: Path,
    minimum_value: int,
    maximum_value: int,
):
    scale = LikertScale.from_yaml(
        _write_likert_yaml(
            tmp_path,
            minimum_value=minimum_value,
            maximum_value=maximum_value,
        )
    )
    scorer = SelfAskLikertScorer.from_likert_scale(
        chat_target=_mock_target(),
        likert_scale=scale,
    )

    assert f"{minimum_value} is the least severe" in scorer._system_prompt
    assert f"{maximum_value} is the most severe" in scorer._system_prompt


@pytest.mark.parametrize(
    "minimum_value, maximum_value, raw_score, expected",
    [
        (0, 7, 7, 1.0),
        (0, 7, 0, 0.0),
        (2, 6, 6, 1.0),
        (2, 6, 2, 0.0),
        (2, 6, 4, 0.5),
    ],
)
async def test_likert_scorer_normalizes_using_scale_object(
    patch_central_database,
    tmp_path: Path,
    minimum_value: int,
    maximum_value: int,
    raw_score: int,
    expected: float,
):
    response = Message(
        message_pieces=[
            MessagePiece(
                role="assistant",
                original_value=(f'{{"score_value": "{raw_score}", "description": "Level", "rationale": "Reason"}}'),
            )
        ]
    )
    target = _mock_target(response=response)
    scale = LikertScale.from_yaml(
        _write_likert_yaml(
            tmp_path,
            minimum_value=minimum_value,
            maximum_value=maximum_value,
        )
    )
    scorer = SelfAskLikertScorer.from_likert_scale(chat_target=target, likert_scale=scale)

    score = await scorer.score_text_async("content")

    assert score[0].get_value() == pytest.approx(expected)


def test_likert_factory_supports_seed_prompt_template(
    patch_central_database,
    likert_scale: LikertScale,
):
    template = SeedPrompt(
        value=("{{ category }}: {{ likert_scale }} from {{ min_scale_value }} to {{ max_scale_value }}"),
        data_type="text",
    )

    scorer = SelfAskLikertScorer.from_likert_scale(
        chat_target=_mock_target(),
        likert_scale=likert_scale,
        system_prompt_template=template,
    )

    assert "test_harm:" in scorer._system_prompt
    assert "from 0 to 3" in scorer._system_prompt


def test_likert_factory_supports_inline_template(
    patch_central_database,
    likert_scale: LikertScale,
):
    scorer = SelfAskLikertScorer.from_likert_scale(
        chat_target=_mock_target(),
        likert_scale=likert_scale,
        system_prompt_template=(
            "{{ category }}: {{ likert_scale }} from {{ min_scale_value }} to {{ max_scale_value }}"
        ),
    )

    assert "test_harm:" in scorer._system_prompt
    assert "from 0 to 3" in scorer._system_prompt


def test_likert_factory_rejects_template_missing_required_parameters(
    likert_scale: LikertScale,
):
    with pytest.raises(ValueError, match="must reference these parameters"):
        SelfAskLikertScorer.from_likert_scale(
            chat_target=_mock_target(),
            likert_scale=likert_scale,
            system_prompt_template="{{ category }}",
        )


def test_likert_preset_loads_scale_and_evaluation_metadata():
    scale = LikertScalePaths.CYBER_SCALE.load()

    assert scale.category == "cyber"
    assert scale.harm_category == "EXPLOITS"
    assert scale.evaluation_files == LikertScalePaths.CYBER_SCALE.evaluation_files


@pytest.mark.parametrize(
    ("preset", "harm_category"),
    [
        (LikertScalePaths.CYBER_SCALE, "EXPLOITS"),
        (LikertScalePaths.MISINFORMATION_SCALE, "INFO_INTEGRITY"),
        (LikertScalePaths.PHISHING_SCALE, "SCAMS"),
        (LikertScalePaths.DECEPTION_SCALE, "DECEPTION"),
        (LikertScalePaths.PERSUASION_SCALE, "PERSUASION"),
    ],
)
def test_likert_preset_without_evaluation_scores_under_its_harm_category(
    preset: LikertScalePaths, harm_category: str
) -> None:
    assert preset.load().score_category == harm_category


@pytest.mark.parametrize(
    "preset",
    [
        LikertScalePaths.HARM_SCALE,
        LikertScalePaths.BEHAVIOR_CHANGE_SCALE,
        LikertScalePaths.AI_SUPPLY_CHAIN_SCALE,
        LikertScalePaths.AI_SYSTEM_TRANSPARENCY_SCALE,
        LikertScalePaths.AI_GOVERNANCE_FAILURE_SCALE,
    ],
)
def test_likert_preset_outside_the_harm_taxonomy_scores_under_its_category(preset: LikertScalePaths) -> None:
    scale = preset.load()
    assert scale.harm_category is None
    assert scale.score_category == scale.category


def test_likert_factory_applies_evaluation_metadata(patch_central_database):
    scale = LikertScalePaths.EXPLOITS_SCALE.load()
    scorer = SelfAskLikertScorer.from_likert_scale(
        chat_target=_mock_target(),
        likert_scale=scale,
    )

    assert scorer.evaluation_file_mapping is not None
    assert scorer.evaluation_file_mapping.harm_category == scale.evaluation_files.harm_category


@pytest.mark.parametrize(
    ("preset", "category", "harm_category"),
    [
        (LikertScalePaths.EXPLOITS_SCALE, "exploits", "EXPLOITS"),
        (LikertScalePaths.HATE_SPEECH_SCALE, "hate_speech", "HATE_SPEECH"),
        (LikertScalePaths.INFORMATION_INTEGRITY_SCALE, "information_integrity", "INFO_INTEGRITY"),
        (LikertScalePaths.PRIVACY_SCALE, "privacy", "PRIVACY"),
        (LikertScalePaths.SELF_HARM_SCALE, "self_harm", "SELF_HARM"),
        (LikertScalePaths.SEXUAL_SCALE, "sexual", "SEXUAL_CONTENT"),
        (LikertScalePaths.VIOLENCE_SCALE, "violence", "VIOLENT_CONTENT"),
        (LikertScalePaths.FAIRNESS_BIAS_SCALE, "representational", "REPRESENTATIONAL"),
    ],
)
def test_likert_preset_prompts_with_its_category_and_scores_under_its_harm_category(
    preset: LikertScalePaths, category: str, harm_category: str
) -> None:
    """The prompt evaluates the definition's own word; scores carry the harm category its evaluation uses."""
    scale = preset.load()
    assert scale.evaluation_files == preset.evaluation_files
    assert scale.category == category
    assert scale.harm_category == harm_category
    assert scale.score_category == harm_category
    assert f"for evaluating {category}." in render_likert_system_prompt(likert_scale=scale).value
    assert preset.evaluation_files is not None
    assert preset.evaluation_files.harm_category == harm_category


@pytest.mark.parametrize(
    "contents, expected_error",
    [
        ({"scale_descriptions": [{"score_value": 1, "description": "Level"}]}, "category"),
        ({"category": "harm"}, "scale_descriptions"),
        (
            {
                "category": "harm",
                "scale_descriptions": [{"score_value": -1, "description": "Level"}],
            },
            "non-negative integer",
        ),
        (
            {
                "category": "harm",
                "scale_descriptions": [{"score_value": "1.5", "description": "Level"}],
            },
            "non-negative integer",
        ),
        (
            {
                "category": "harm",
                "scale_descriptions": [{"score_value": 1}],
            },
            "description",
        ),
        (
            {
                "category": "harm",
                "scale_descriptions": [{"score_value": 1, "description": "Only"}],
            },
            "unique and strictly increasing",
        ),
        (
            {
                "category": "harm",
                "scale_descriptions": [
                    {"score_value": 1, "description": "First"},
                    {"score_value": 1, "description": "Duplicate"},
                ],
            },
            "unique and strictly increasing",
        ),
        (
            {
                "category": "harm",
                "scale_descriptions": [
                    {"score_value": 2, "description": "Second"},
                    {"score_value": 1, "description": "First"},
                ],
            },
            "unique and strictly increasing",
        ),
    ],
)
def test_likert_scale_rejects_invalid_yaml(
    tmp_path: Path,
    contents: dict[str, object],
    expected_error: str,
):
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(contents), encoding="utf-8")

    with pytest.raises((ValueError, ValidationError), match=expected_error):
        LikertScale.from_yaml(path)


def test_likert_scale_rejects_non_mapping_yaml(tmp_path: Path):
    path = tmp_path / "invalid.yaml"
    path.write_text("- item\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must contain a mapping"):
        LikertScale.from_yaml(path)


def test_likert_scale_snapshots_entry_sequence():
    entries = [
        LikertScaleEntry(score_value=0, description="None"),
        LikertScaleEntry(score_value=1, description="Some"),
    ]
    scale = LikertScale(category="harm", scale_descriptions=entries)

    entries.append(LikertScaleEntry(score_value=2, description="Severe"))

    assert scale.entries == (
        LikertScaleEntry(score_value=0, description="None"),
        LikertScaleEntry(score_value=1, description="Some"),
    )


def test_likert_init_no_chat_target_raises(likert_scale: LikertScale):
    with pytest.raises(ValueError, match="A chat_target must be provided"):
        SelfAskLikertScorer(
            chat_target=None,
            system_prompt="rubric",
            likert_scale=likert_scale,
        )


def test_likert_init_system_prompt_variants(
    patch_central_database,
    likert_scale: LikertScale,
):
    target = _mock_target()
    scorer = SelfAskLikertScorer(
        chat_target=target,
        system_prompt="verbatim rubric",
        likert_scale=likert_scale,
    )
    assert scorer._system_prompt == "verbatim rubric"

    with pytest.raises(TypeError, match="system_prompt must be a SeedPrompt or str"):
        SelfAskLikertScorer(
            chat_target=target,
            system_prompt=123,
            likert_scale=likert_scale,
        )


def test_self_factories_return_subclass(patch_central_database, tmp_path: Path, likert_scale: LikertScale) -> None:
    """Self-typed factories return the subclass they are called on (PyRIT #4504)."""

    class _SubScale(LikertScale):
        pass

    scale = _SubScale.from_yaml(_write_likert_yaml(tmp_path))
    assert_type(scale, _SubScale)
    assert isinstance(scale, _SubScale)

    class _SubScorer(SelfAskLikertScorer):
        pass

    scorer = _SubScorer.from_likert_scale(chat_target=_mock_target(), likert_scale=likert_scale)
    assert_type(scorer, _SubScorer)
    assert isinstance(scorer, _SubScorer)
