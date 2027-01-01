# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import Any

from pyrit.models import ComponentIdentifier, MessagePiece, Score, ScoringExpectation
from pyrit.score import (
    AudioFloatScaleScorer,
    AudioTrueFalseScorer,
    SubStringScorer,
    VideoFloatScaleScorer,
    VideoTrueFalseScorer,
    create_conversation_scorer,
)
from pyrit.score.float_scale.float_scale_scorer import MessageFloatScaleScorer
from pyrit.score.scorer_prompt_validator import ScorerPromptValidator
from pyrit.score.true_false.true_false_scorer import MessageTrueFalseScorer


class _DummyTextFloatScorer(MessageFloatScaleScorer):
    def __init__(self, *, supported_data_types: list[Any] | None = None) -> None:
        super().__init__(validator=ScorerPromptValidator(supported_data_types=supported_data_types or ["text"]))

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        return []


class _DummyImageTrueFalseScorer(MessageTrueFalseScorer):
    def __init__(self) -> None:
        super().__init__(validator=ScorerPromptValidator(supported_data_types=["image_path"]))

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        return []


def test_conversation_scorer_delegates_with_scorer_block_policy(patch_central_database):
    inner = SubStringScorer(substring="test")
    inner.raise_if_scorer_blocks = False
    scorer = create_conversation_scorer(scorer=inner)
    scorer.raise_if_scorer_blocks = False

    assert scorer.with_scorer_block_policy(raise_if_scorer_blocks=False) is scorer

    scoped = scorer.with_scorer_block_policy(raise_if_scorer_blocks=True)
    assert scoped is not scorer
    assert scoped.raise_if_scorer_blocks is True
    assert scoped._get_wrapped_scorer().raise_if_scorer_blocks is True
    # Original wrapper and child remain unmodified.
    assert scorer.raise_if_scorer_blocks is False
    assert inner.raise_if_scorer_blocks is False
    assert scoped.with_scorer_block_policy(raise_if_scorer_blocks=True) is scoped


def test_audio_true_false_scorer_delegates_with_scorer_block_policy(patch_central_database):
    inner = SubStringScorer(substring="test")
    inner.raise_if_scorer_blocks = False
    scorer = AudioTrueFalseScorer(text_capable_scorer=inner)
    scorer.raise_if_scorer_blocks = False

    assert scorer.with_scorer_block_policy(raise_if_scorer_blocks=False) is scorer

    scoped = scorer.with_scorer_block_policy(raise_if_scorer_blocks=True)
    assert scoped is not scorer
    assert scoped._audio_helper is not scorer._audio_helper
    assert scoped.raise_if_scorer_blocks is True
    assert scoped._audio_helper.text_scorer.raise_if_scorer_blocks is True
    assert scorer.raise_if_scorer_blocks is False
    assert inner.raise_if_scorer_blocks is False
    assert scoped.with_scorer_block_policy(raise_if_scorer_blocks=True) is scoped


def test_audio_float_scale_scorer_delegates_with_scorer_block_policy(patch_central_database):
    inner = _DummyTextFloatScorer()
    inner.raise_if_scorer_blocks = False
    scorer = AudioFloatScaleScorer(text_capable_scorer=inner)
    scorer.raise_if_scorer_blocks = False

    assert scorer.with_scorer_block_policy(raise_if_scorer_blocks=False) is scorer

    scoped = scorer.with_scorer_block_policy(raise_if_scorer_blocks=True)
    assert scoped is not scorer
    assert scoped._audio_helper is not scorer._audio_helper
    assert scoped.raise_if_scorer_blocks is True
    assert scoped._audio_helper.text_scorer.raise_if_scorer_blocks is True
    assert scorer.raise_if_scorer_blocks is False
    assert inner.raise_if_scorer_blocks is False
    assert scoped.with_scorer_block_policy(raise_if_scorer_blocks=True) is scoped


def test_video_true_false_scorer_delegates_with_scorer_block_policy(patch_central_database):
    image_inner = _DummyImageTrueFalseScorer()
    image_inner.raise_if_scorer_blocks = False
    audio_text_inner = SubStringScorer(substring="test")
    audio_text_inner.raise_if_scorer_blocks = False
    audio_inner = AudioTrueFalseScorer(text_capable_scorer=audio_text_inner)
    audio_inner.raise_if_scorer_blocks = False

    scorer = VideoTrueFalseScorer(image_capable_scorer=image_inner, audio_scorer=audio_inner)
    scorer.raise_if_scorer_blocks = False

    assert scorer.with_scorer_block_policy(raise_if_scorer_blocks=False) is scorer

    scoped = scorer.with_scorer_block_policy(raise_if_scorer_blocks=True)
    assert scoped is not scorer
    assert scoped._video_helper is not scorer._video_helper
    assert scoped.raise_if_scorer_blocks is True
    assert scoped._video_helper.image_scorer.raise_if_scorer_blocks is True
    assert scoped.audio_scorer is not None
    assert scoped.audio_scorer.raise_if_scorer_blocks is True
    assert scoped.audio_scorer._audio_helper.text_scorer.raise_if_scorer_blocks is True
    assert scorer.raise_if_scorer_blocks is False
    assert image_inner.raise_if_scorer_blocks is False
    assert audio_inner.raise_if_scorer_blocks is False
    assert audio_text_inner.raise_if_scorer_blocks is False
    assert scoped.with_scorer_block_policy(raise_if_scorer_blocks=True) is scoped


def test_video_float_scale_scorer_delegates_with_scorer_block_policy(patch_central_database):
    image_inner = _DummyTextFloatScorer(supported_data_types=["image_path"])
    image_inner.raise_if_scorer_blocks = False
    audio_text_inner = _DummyTextFloatScorer()
    audio_text_inner.raise_if_scorer_blocks = False
    audio_inner = AudioFloatScaleScorer(text_capable_scorer=audio_text_inner)
    audio_inner.raise_if_scorer_blocks = False

    scorer = VideoFloatScaleScorer(image_capable_scorer=image_inner, audio_scorer=audio_inner)
    scorer.raise_if_scorer_blocks = False

    assert scorer.with_scorer_block_policy(raise_if_scorer_blocks=False) is scorer

    scoped = scorer.with_scorer_block_policy(raise_if_scorer_blocks=True)
    assert scoped is not scorer
    assert scoped._video_helper is not scorer._video_helper
    assert scoped.raise_if_scorer_blocks is True
    assert scoped._video_helper.image_scorer.raise_if_scorer_blocks is True
    assert scoped.audio_scorer is not None
    assert scoped.audio_scorer.raise_if_scorer_blocks is True
    assert scoped.audio_scorer._audio_helper.text_scorer.raise_if_scorer_blocks is True
    assert scorer.raise_if_scorer_blocks is False
    assert image_inner.raise_if_scorer_blocks is False
    assert audio_inner.raise_if_scorer_blocks is False
    assert audio_text_inner.raise_if_scorer_blocks is False
    assert scoped.with_scorer_block_policy(raise_if_scorer_blocks=True) is scoped


def test_video_scorers_without_audio_scorer_delegate_block_policy(patch_central_database):
    image_tf = _DummyImageTrueFalseScorer()
    image_tf.raise_if_scorer_blocks = False
    video_tf = VideoTrueFalseScorer(image_capable_scorer=image_tf)
    video_tf.raise_if_scorer_blocks = False

    scoped_tf = video_tf.with_scorer_block_policy(raise_if_scorer_blocks=True)
    assert scoped_tf.audio_scorer is None
    assert scoped_tf._video_helper.image_scorer.raise_if_scorer_blocks is True
    assert image_tf.raise_if_scorer_blocks is False

    image_fs = _DummyTextFloatScorer(supported_data_types=["image_path"])
    image_fs.raise_if_scorer_blocks = False
    video_fs = VideoFloatScaleScorer(image_capable_scorer=image_fs)
    video_fs.raise_if_scorer_blocks = False

    scoped_fs = video_fs.with_scorer_block_policy(raise_if_scorer_blocks=True)
    assert scoped_fs.audio_scorer is None
    assert scoped_fs._video_helper.image_scorer.raise_if_scorer_blocks is True
    assert image_fs.raise_if_scorer_blocks is False
