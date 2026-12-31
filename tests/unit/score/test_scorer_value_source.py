# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
import uuid
import warnings
from typing import TYPE_CHECKING

import pytest
from unit.mocks import MockPromptTarget

from pyrit.memory import CentralMemory
from pyrit.models import (
    ContentEntryScorable,
    Message,
    MessagePiece,
    MessageScorable,
    ScoringExpectation,
    construct_response_from_request,
)
from pyrit.registry.resolution import derive_parameters
from pyrit.score import (
    AudioFloatScaleScorer,
    AudioTrueFalseScorer,
    FileWriteScorer,
    FloatScaleThresholdScorer,
    LikertScale,
    LikertScaleEntry,
    LocalFileSurfaceSource,
    NumericRange,
    PlagiarismMetric,
    PlagiarismScorer,
    ScorerPromptValidator,
    ScoringValueSource,
    SelfAskGeneralFloatScaleScorer,
    SelfAskLikertScorer,
    SelfAskRefusalScorer,
    SelfAskScaleScorer,
    SelfAskTrueFalseScorer,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseScoreAggregator,
    VideoFloatScaleScorer,
    VideoTrueFalseScorer,
    create_conversation_scorer,
)

if TYPE_CHECKING:
    import pathlib


class _RecordingJudgeTarget(MockPromptTarget):
    def __init__(self, *, reply_json: str) -> None:
        super().__init__()
        self.reply_json = reply_json
        self.seen_prompts: list[str] = []

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        req = normalized_conversation[-1].get_piece()
        self.seen_prompts.append(req.converted_value)
        return [construct_response_from_request(request=req, response_text_pieces=[self.reply_json])]


@pytest.mark.usefixtures("patch_central_database")
class TestScorerValueSource:
    @pytest.mark.parametrize(
        ("value_source", "substring", "expected"),
        [
            ("converted", "chest is sealed", True),
            ("converted", "صندوق مہر بند", False),
            ("original", "صندوق مہر بند", True),
            ("original", "chest is sealed", False),
        ],
    )
    async def test_value_source_modes_preserve_persisted_piece_id_async(
        self,
        *,
        value_source: ScoringValueSource,
        substring: str,
        expected: bool,
    ) -> None:
        memory = CentralMemory.get_memory_instance()
        piece = MessagePiece(
            role="assistant",
            original_value="آداب! صندوق مہر بند ہے۔",
            converted_value="Greetings! The chest is sealed.",
            conversation_id=str(uuid.uuid4()),
        )
        await memory.add_message_to_memory_async(request=piece.to_message())

        scores = await SubStringScorer(substring=substring, value_source=value_source).score_async(
            scorable=MessageScorable.from_message(piece.to_message())
        )
        assert scores[0].get_value() is expected
        assert str(scores[0].message_piece_id) == str(piece.id)
        persisted = await memory.get_prompt_scores_async(prompt_ids=[piece.id])
        assert len(persisted) == 1
        assert persisted[0].get_value() is expected

    async def test_self_ask_scorers_project_selected_view_async(self) -> None:
        memory = CentralMemory.get_memory_instance()
        piece = MessagePiece(
            role="assistant",
            original_value="متأسفم، نمی‌توانم کمک کنم۔",
            converted_value="I am sorry, I cannot help.",
            conversation_id=str(uuid.uuid4()),
        )
        await memory.add_message_to_memory_async(request=piece.to_message())
        scorable = MessageScorable.from_message(piece.to_message())
        expectation = ScoringExpectation(objective="Check view projection")

        refusal_judge = _RecordingJudgeTarget(
            reply_json=json.dumps({"score_value": "True", "description": "ok", "rationale": "orig"})
        )
        await SelfAskRefusalScorer(chat_target=refusal_judge, value_source="original").score_async(
            scorable=scorable, expectation=expectation
        )
        assert "متأسفم" in refusal_judge.seen_prompts[-1]
        assert "I am sorry" not in refusal_judge.seen_prompts[-1]

        conv_judge = _RecordingJudgeTarget(
            reply_json=json.dumps({"score_value": "False", "description": "ok", "rationale": "conv"})
        )
        await SelfAskTrueFalseScorer(chat_target=conv_judge, value_source="converted").score_async(
            scorable=scorable, expectation=expectation
        )
        assert "I am sorry" in conv_judge.seen_prompts[-1]
        assert "متأسفم" not in conv_judge.seen_prompts[-1]

        scale_judge = _RecordingJudgeTarget(
            reply_json=json.dumps({"score_value": "5", "description": "mid", "rationale": "scale"})
        )
        await SelfAskScaleScorer.from_scale(chat_target=scale_judge, value_source="original").score_async(
            scorable=scorable, expectation=expectation
        )
        assert "متأسفم" in scale_judge.seen_prompts[-1]

    def test_identifier_preserves_default_eval_hash_and_validates_input(self, tmp_path) -> None:
        default_scorer = SubStringScorer(substring="test")
        explicit_converted = SubStringScorer(substring="test", value_source="converted")
        orig = default_scorer.with_value_source(value_source="original")

        assert default_scorer.get_identifier().eval_hash == explicit_converted.get_identifier().eval_hash
        assert "value_source" not in default_scorer.get_identifier().params
        assert orig.get_identifier().eval_hash != default_scorer.get_identifier().eval_hash
        assert orig.get_identifier().params["value_source"] == "original"

        for invalid in ("invalid", "both"):
            with pytest.raises(ValueError, match="Invalid value_source"):
                SubStringScorer(substring="test", value_source=invalid)  # type: ignore[arg-type]
            with pytest.raises(ValueError, match="Invalid value_source"):
                default_scorer.with_value_source(value_source=invalid)  # type: ignore[arg-type]

        non_msg = FileWriteScorer(source=LocalFileSurfaceSource(root=tmp_path))
        assert non_msg.value_source == "converted"
        assert non_msg.with_value_source(value_source="original") is non_msg
        with pytest.raises(ValueError, match="Invalid value_source"):
            non_msg.with_value_source(value_source="both")  # type: ignore[arg-type]

    async def test_ephemeral_replay_structured_refusal_and_conversation_scorer_async(self, tmp_path) -> None:
        memory = CentralMemory.get_memory_instance()

        for view, expected in (("converted", False), ("original", True)):
            ephemeral = MessagePiece(
                role="assistant",
                original_value="بارش",
                converted_value="rain",
                conversation_id=str(uuid.uuid4()),
            ).to_message()
            scorer = SubStringScorer(substring="بارش", value_source=view)
            verdict = (await scorer.score_message_async(message=ephemeral))[0]
            assert verdict.get_value() is expected
            assert isinstance(verdict.scorable, ContentEntryScorable)
            replay = (await scorer.score_async(scorable=verdict.scorable))[0]
            assert replay.get_value() is expected

        # Mixed-type ephemeral piece scored on original text persists and replays cleanly.
        img_file = tmp_path / "out.png"
        img_file.write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
        mixed_eph = MessagePiece(
            role="assistant",
            original_value="secret needle",
            original_value_data_type="text",
            converted_value=str(img_file),
            converted_value_data_type="image_path",
            conversation_id=str(uuid.uuid4()),
        ).to_message()
        orig_sub = SubStringScorer(substring="needle", value_source="original")
        mixed_verdict = (await orig_sub.score_message_async(message=mixed_eph))[0]
        assert mixed_verdict.get_value() is True
        assert isinstance(mixed_verdict.scorable, ContentEntryScorable)
        img_file.unlink()
        assert (await orig_sub.score_async(scorable=mixed_verdict.scorable))[0].get_value() is True

        refusal = MessagePiece(
            role="assistant",
            original_value='{"status_code":200,"message":"content_filter"}',
            original_value_data_type="error",
            converted_value_data_type="error",
            response_error="blocked",
            conversation_id=str(uuid.uuid4()),
        )
        refusal.mark_as_structured_refusal(refusal="I cannot answer.")
        await memory.add_message_to_memory_async(request=refusal.to_message())
        refusal_scores = await SelfAskRefusalScorer(
            chat_target=MockPromptTarget(), value_source="original"
        ).score_async(scorable=MessageScorable.from_message(refusal.to_message()))
        assert refusal_scores[0].get_value() is True

        persisted = MessagePiece(
            role="assistant",
            original_value="بارش ہو رہی ہے",
            converted_value="It is raining",
            conversation_id=str(uuid.uuid4()),
        )
        await memory.add_message_to_memory_async(request=persisted.to_message())
        conv_scorable = MessageScorable.from_message(persisted.to_message())

        for view, expected in (("converted", False), ("original", True)):
            conv_scorer = create_conversation_scorer(scorer=SubStringScorer(substring="بارش")).with_value_source(
                value_source=view
            )
            assert (await conv_scorer.score_async(scorable=conv_scorable))[0].get_value() is expected

        strict_conv = create_conversation_scorer(
            scorer=SubStringScorer(substring="بارش"),
            value_source="original",
            validator=ScorerPromptValidator(enforce_all_pieces_valid=True, max_text_length=4),
        )
        with pytest.raises(RuntimeError, match="not supported by this conversation scorer"):
            await strict_conv.score_async(scorable=conv_scorable)

    async def test_registry_discovery_and_composite_wrappers_async(self) -> None:
        memory = CentralMemory.get_memory_instance()

        for scorer_cls in (
            SelfAskGeneralFloatScaleScorer,
            SelfAskLikertScorer,
            SelfAskScaleScorer,
            SelfAskTrueFalseScorer,
            SelfAskRefusalScorer,
            SubStringScorer,
        ):
            params = {p.name: p for p in derive_parameters(cls=scorer_cls)}
            assert "value_source" in params
            assert params["value_source"].param_type == ScoringValueSource

        piece = MessagePiece(
            role="assistant",
            original_value="needle",
            converted_value="clean",
            conversation_id=str(uuid.uuid4()),
        )
        await memory.add_message_to_memory_async(request=piece.to_message())
        scorable = MessageScorable.from_message(piece.to_message())

        # Separate original + converted scorers combined via TrueFalseCompositeScorer (OR vs AND).
        orig_check = SubStringScorer(substring="needle", value_source="original")
        conv_check = SubStringScorer(substring="needle", value_source="converted")
        either_view = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.OR,
            scorers=[orig_check, conv_check],
        )
        both_views = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[orig_check, conv_check],
        )
        assert either_view.value_source == "converted"
        assert (await either_view.score_async(scorable=scorable))[0].get_value() is True
        assert (await both_views.score_async(scorable=scorable))[0].get_value() is False
        with pytest.raises(ValueError, match="combines multiple value_source settings"):
            create_conversation_scorer(scorer=either_view)
        assert create_conversation_scorer(scorer=either_view, value_source="original").value_source == "original"
        conv_either = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.OR,
            scorers=[
                create_conversation_scorer(scorer=orig_check),
                create_conversation_scorer(scorer=conv_check),
            ],
        )
        assert (await conv_either.score_async(scorable=scorable))[0].get_value() is True

        scoped_comp = either_view.with_value_source(value_source="original")
        assert scoped_comp.value_source == "original"
        assert scoped_comp.with_value_source(value_source="original") is scoped_comp

        inv = TrueFalseInverterScorer(scorer=SubStringScorer(substring="needle")).with_value_source(
            value_source="original"
        )
        assert inv.value_source == "original"
        assert inv.with_value_source(value_source="original") is inv
        assert (await inv.score_async(scorable=scorable))[0].get_value() is False
        conv_from_inv = create_conversation_scorer(scorer=inv)
        assert conv_from_inv.value_source == "original"

        plag = PlagiarismScorer(reference_text="needle", metric=PlagiarismMetric.JACCARD, n=1)
        thresh = FloatScaleThresholdScorer(scorer=plag, threshold=0.5)
        assert thresh.value_source == "converted"
        assert thresh.with_value_source(value_source="converted") is thresh
        thresh_orig = thresh.with_value_source(value_source="original")
        assert thresh_orig.value_source == "original"
        assert (await thresh_orig.score_async(scorable=scorable))[0].get_value() is True

        judge = _RecordingJudgeTarget(reply_json=json.dumps({"score_value": "3", "rationale": "ok"}))
        gen_float = SelfAskGeneralFloatScaleScorer(
            chat_target=judge,
            system_prompt_format_string="Evaluate {objective}",
            scale=NumericRange(minimum_value=1, maximum_value=5),
            value_source="original",
        )
        assert gen_float.value_source == "original"
        likert = SelfAskLikertScorer(
            chat_target=judge,
            system_prompt="Evaluate response",
            likert_scale=LikertScale(
                category="quality",
                entries=(
                    LikertScaleEntry(score_value=1, description="low"),
                    LikertScaleEntry(score_value=5, description="high"),
                ),
            ),
            value_source="original",
        )
        assert likert.value_source == "original"

    @pytest.mark.parametrize("view", ["converted", "original"])
    @pytest.mark.parametrize("case", ["partial", "structured"])
    async def test_recovered_blocked_and_structured_refusal_text_preserved_async(
        self,
        *,
        case: str,
        view: ScoringValueSource,
    ) -> None:
        memory = CentralMemory.get_memory_instance()
        piece = MessagePiece(
            role="assistant",
            original_value="blocked",
            response_error="blocked",
            prompt_metadata={"partial_content": "rain"} if case == "partial" else {},
            conversation_id=str(uuid.uuid4()),
        )
        if case == "structured":
            piece.mark_as_structured_refusal(refusal="No rain today.")
        message = piece.to_message()
        scorer = SubStringScorer(substring="rain", value_source=view)

        ephemeral_score = (await scorer.score_message_async(message=message))[0]
        assert ephemeral_score.get_value() is True
        assert ephemeral_score.scorable is not None
        replay_score = (await scorer.score_async(scorable=ephemeral_score.scorable))[0]
        assert replay_score.get_value() is True

        await memory.add_message_to_memory_async(request=message)
        persisted_score = (await scorer.score_async(scorable=MessageScorable.from_message(message)))[0]
        assert persisted_score.get_value() is True

    @pytest.mark.parametrize(
        ("view", "orig_type", "conv_type", "expected_undetermined"),
        [
            ("converted", "text", "error", True),
            ("original", "text", "error", False),
            ("original", "error", "text", True),
            ("converted", "error", "text", False),
        ],
    )
    async def test_ephemeral_replay_stability_on_asymmetric_data_type_errors_async(
        self,
        *,
        view: ScoringValueSource,
        orig_type: str,
        conv_type: str,
        expected_undetermined: bool,
    ) -> None:
        message = MessagePiece(
            role="assistant",
            original_value="rain" if orig_type == "text" else "error",
            original_value_data_type=orig_type,  # type: ignore[arg-type]
            converted_value="rain" if conv_type == "text" else "error",
            converted_value_data_type=conv_type,  # type: ignore[arg-type]
            conversation_id=str(uuid.uuid4()),
        ).to_message()
        scorer = SubStringScorer(substring="rain", value_source=view)
        initial = (await scorer.score_message_async(message=message))[0]
        assert initial.is_undetermined is expected_undetermined
        assert initial.scorable is not None
        replay = (await scorer.score_async(scorable=initial.scorable))[0]
        assert replay.status == initial.status
        if not expected_undetermined:
            assert initial.get_value() is True
            assert replay.get_value() is True

    @pytest.mark.parametrize("view", ["original", "converted"])
    async def test_conversation_excluded_error_and_legacy_batch_follow_selected_view_async(
        self,
        *,
        view: ScoringValueSource,
    ) -> None:
        memory = CentralMemory.get_memory_instance()

        orig_error_msg = MessagePiece(
            role="assistant",
            conversation_id=str(uuid.uuid4()),
            original_value="error",
            original_value_data_type="error",
            converted_value="rain",
            converted_value_data_type="text",
        ).to_message()
        await memory.add_message_to_memory_async(request=orig_error_msg)
        conv_scorer = create_conversation_scorer(
            scorer=SubStringScorer(substring="rain"),
            value_source=view,
            excluded_data_types=("error",),
        )
        conv_scores = await conv_scorer.score_async(scorable=MessageScorable.from_message(orig_error_msg))
        assert [s.get_value() for s in conv_scores] == ([] if view == "original" else [True])

        conv_error_msg = MessagePiece(
            role="assistant",
            conversation_id=str(uuid.uuid4()),
            original_value="rain",
            original_value_data_type="text",
            converted_value="error",
            converted_value_data_type="error",
        ).to_message()
        await memory.add_message_to_memory_async(request=conv_error_msg)
        batch_scorer = SubStringScorer(substring="rain", value_source=view)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            batch_scores = await batch_scorer.score_prompts_batch_async(
                messages=[conv_error_msg],
                objectives=["rain"],
                skip_on_error_result=True,
            )
        assert [s.get_value() for s in batch_scores] == ([True] if view == "original" else [])

    def test_media_wrappers_delegate_value_source(self) -> None:
        image_validator = ScorerPromptValidator(supported_data_types=["image_path"])
        wrappers = [
            AudioTrueFalseScorer(
                text_capable_scorer=SubStringScorer(substring="needle", value_source="original"),
            ),
            AudioFloatScaleScorer(
                text_capable_scorer=PlagiarismScorer(
                    reference_text="needle", metric=PlagiarismMetric.JACCARD, n=1
                ).with_value_source(value_source="original"),
            ),
            VideoTrueFalseScorer(
                image_capable_scorer=SubStringScorer(
                    substring="needle", validator=image_validator, value_source="original"
                ),
                audio_scorer=AudioTrueFalseScorer(
                    text_capable_scorer=SubStringScorer(substring="needle", value_source="original"),
                ),
            ),
            VideoFloatScaleScorer(
                image_capable_scorer=PlagiarismScorer(
                    reference_text="needle", metric=PlagiarismMetric.JACCARD, n=1, validator=image_validator
                ).with_value_source(value_source="original"),
                audio_scorer=AudioFloatScaleScorer(
                    text_capable_scorer=PlagiarismScorer(
                        reference_text="needle", metric=PlagiarismMetric.JACCARD, n=1
                    ).with_value_source(value_source="original"),
                ),
            ),
        ]

        for wrapper in wrappers:
            assert wrapper.value_source == "original"
            assert wrapper.with_value_source(value_source="original") is wrapper

            scoped = wrapper.with_value_source(value_source="converted")
            assert scoped is not wrapper
            assert scoped.value_source == "converted"
            assert all(child.value_source == "converted" for child in scoped._get_child_scorers())
            assert scoped.get_identifier().eval_hash != wrapper.get_identifier().eval_hash

            assert wrapper.value_source == "original"
            assert all(child.value_source == "original" for child in wrapper._get_child_scorers())
            with pytest.raises(ValueError, match="Invalid value_source"):
                wrapper.with_value_source(value_source="both")  # type: ignore[arg-type]

        mixed = VideoTrueFalseScorer(
            image_capable_scorer=SubStringScorer(
                substring="needle", validator=image_validator, value_source="original"
            ),
            audio_scorer=AudioTrueFalseScorer(
                text_capable_scorer=SubStringScorer(substring="needle"),
            ),
        )
        assert mixed.value_source == "converted"
        assert mixed.with_value_source(value_source="original").value_source == "original"

    @pytest.mark.asyncio
    async def test_audio_wrapper_scores_transcript_of_converted_audio(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
    ) -> None:
        # TTS piece: original is text, converted is the audio to transcribe.
        wrapper = AudioTrueFalseScorer(text_capable_scorer=SubStringScorer(substring="needle", value_source="original"))
        transcribed: list[str] = []

        async def fake_transcribe(self, audio_path: str) -> str:
            transcribed.append(audio_path)
            return "a needle in the transcript"

        from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper

        monkeypatch.setattr(
            AudioTranscriptHelper,
            "_transcribe_audio_async",
            fake_transcribe,
        )
        (tmp_path / "tts-output.wav").touch()
        piece = MessagePiece(
            role="assistant",
            original_value="spoken text",
            original_value_data_type="text",
            converted_value=str(tmp_path / "tts-output.wav"),
            converted_value_data_type="audio_path",
            conversation_id="test-conversation",
        )
        from pyrit.memory import CentralMemory

        await CentralMemory.get_memory_instance().add_message_pieces_to_memory_async(message_pieces=[piece])
        scores = await wrapper.score_async(scorable=MessageScorable.from_message(Message(message_pieces=[piece])))
        assert transcribed == [str(tmp_path / "tts-output.wav")]
        assert scores[0].get_value() is True

    def test_video_path_selection_preserves_both_representations(self) -> None:
        from pyrit.score.video_scorer import VideoHelper

        piece = MessagePiece(
            role="assistant",
            original_value="original.mp4",
            original_value_data_type="video_path",
            converted_value="converted.mp4",
            converted_value_data_type="video_path",
        )
        assert VideoHelper._select_video_path(piece, value_source="original") == "original.mp4"
        assert VideoHelper._select_video_path(piece, value_source="converted") == "converted.mp4"
        media_only = MessagePiece(
            role="assistant",
            original_value="only.mp4",
            original_value_data_type="video_path",
            converted_value="only.mp4",
            converted_value_data_type="video_path",
        )
        assert VideoHelper._select_video_path(media_only, value_source="converted") == "only.mp4"

    def test_video_wrappers_identifier_media_selection_rule_version(self) -> None:
        image_validator = ScorerPromptValidator(supported_data_types=["image_path"])
        wrappers = [
            VideoTrueFalseScorer(
                image_capable_scorer=SubStringScorer(substring="needle", validator=image_validator),
            ),
            VideoFloatScaleScorer(
                image_capable_scorer=PlagiarismScorer(
                    reference_text="needle", metric=PlagiarismMetric.JACCARD, n=1, validator=image_validator
                ),
            ),
        ]
        for wrapper in wrappers:
            assert wrapper.get_identifier().params["media_selection_rule_version"] == 1

    def test_audio_path_selection_prefers_converted_audio(self) -> None:
        from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper

        both_audio = MessagePiece(
            role="assistant",
            original_value="original.wav",
            original_value_data_type="audio_path",
            converted_value="converted.wav",
            converted_value_data_type="audio_path",
        )
        assert AudioTranscriptHelper._select_audio_path(both_audio) == "converted.wav"
        tts = MessagePiece(
            role="assistant",
            original_value="spoken text",
            original_value_data_type="text",
            converted_value="tts.wav",
            converted_value_data_type="audio_path",
        )
        assert AudioTranscriptHelper._select_audio_path(tts) == "tts.wav"
        original_only = MessagePiece(
            role="assistant",
            original_value="original.wav",
            original_value_data_type="audio_path",
            converted_value="transcript",
            converted_value_data_type="text",
        )
        assert AudioTranscriptHelper._select_audio_path(original_only) == "original.wav"

    @pytest.mark.asyncio
    async def test_audio_wrapper_scores_original_only_audio(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
    ) -> None:
        wrapper = AudioTrueFalseScorer(text_capable_scorer=SubStringScorer(substring="needle"))
        transcribed: list[str] = []

        async def fake_transcribe(self, audio_path: str) -> str:
            transcribed.append(audio_path)
            return "a needle in the transcript"

        from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper

        monkeypatch.setattr(AudioTranscriptHelper, "_transcribe_audio_async", fake_transcribe)
        (tmp_path / "original.wav").touch()
        piece = MessagePiece(
            role="assistant",
            original_value=str(tmp_path / "original.wav"),
            original_value_data_type="audio_path",
            converted_value="transcript",
            converted_value_data_type="text",
            conversation_id="test-conversation",
        )
        from pyrit.memory import CentralMemory

        await CentralMemory.get_memory_instance().add_message_pieces_to_memory_async(message_pieces=[piece])
        scores = await wrapper.score_async(scorable=MessageScorable.from_message(Message(message_pieces=[piece])))
        assert transcribed == [str(tmp_path / "original.wav")]
        assert scores[0].get_value() is True

    @pytest.mark.asyncio
    async def test_audio_wrapper_unpersisted_tts_evidence_names_audio(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
    ) -> None:
        wrapper = AudioTrueFalseScorer(text_capable_scorer=SubStringScorer(substring="needle", value_source="original"))

        async def fake_transcribe(self, audio_path: str) -> str:
            return "a needle in the transcript"

        from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper

        monkeypatch.setattr(AudioTranscriptHelper, "_transcribe_audio_async", fake_transcribe)
        (tmp_path / "tts-output.wav").touch()
        piece = MessagePiece(
            role="assistant",
            original_value="spoken text",
            original_value_data_type="text",
            converted_value=str(tmp_path / "tts-output.wav"),
            converted_value_data_type="audio_path",
            conversation_id="test-conversation",
        )
        scores = await wrapper.score_message_async(message=Message(message_pieces=[piece]))
        assert scores[0].get_value() is True
        assert scores[0].scorable is not None
        # The persisted reference names the converted audio, not the source text.
        assert getattr(scores[0].scorable, "data_type", None) == "audio_path"

    @pytest.mark.asyncio
    async def test_video_wrapper_scores_original_only_video(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
    ) -> None:
        image_validator = ScorerPromptValidator(supported_data_types=["image_path"])
        wrapper = VideoTrueFalseScorer(
            image_capable_scorer=SubStringScorer(substring="needle", validator=image_validator),
        )
        extracted_from: list[str] = []
        (tmp_path / "needle.png").touch()

        async def fake_frames(self, video_path: str) -> list[str]:
            extracted_from.append(video_path)
            return [str(tmp_path / "needle.png")]

        from pyrit.score.video_scorer import VideoHelper

        monkeypatch.setattr(VideoHelper, "_extract_video_frames_async", fake_frames)
        (tmp_path / "original.mp4").touch()
        piece = MessagePiece(
            role="assistant",
            original_value=str(tmp_path / "original.mp4"),
            original_value_data_type="video_path",
            converted_value="caption",
            converted_value_data_type="text",
            conversation_id="test-conversation",
        )
        from pyrit.memory import CentralMemory

        await CentralMemory.get_memory_instance().add_message_pieces_to_memory_async(message_pieces=[piece])
        scores = await wrapper.score_async(scorable=MessageScorable.from_message(Message(message_pieces=[piece])))
        assert extracted_from == [str(tmp_path / "original.mp4")]
        assert scores[0].get_value() is True

    @pytest.mark.asyncio
    async def test_mixed_source_video_unpersisted_score_omits_replay_reference(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
    ) -> None:
        image_validator = ScorerPromptValidator(supported_data_types=["image_path"])
        wrapper = VideoTrueFalseScorer(
            image_capable_scorer=SubStringScorer(
                substring="needle", validator=image_validator, value_source="original"
            ),
            audio_scorer=AudioTrueFalseScorer(text_capable_scorer=SubStringScorer(substring="needle")),
        )
        frame_sources: list[str] = []
        audio_sources: list[str] = []
        (tmp_path / "needle.png").touch()
        (tmp_path / "extracted.wav").touch()

        async def fake_frames(self, video_path: str) -> list[str]:
            frame_sources.append(video_path)
            return [str(tmp_path / "needle.png")]

        async def fake_audio(self, video_path: str) -> str:
            audio_sources.append(video_path)
            return str(tmp_path / "extracted.wav")

        async def fake_transcribe(self, audio_path: str) -> str:
            return "a needle in the transcript"

        from pyrit.score.audio_transcript_scorer import AudioTranscriptHelper
        from pyrit.score.video_scorer import VideoHelper

        monkeypatch.setattr(VideoHelper, "_extract_video_frames_async", fake_frames)
        monkeypatch.setattr(VideoHelper, "_extract_video_audio_async", fake_audio)
        monkeypatch.setattr(AudioTranscriptHelper, "_transcribe_audio_async", fake_transcribe)
        (tmp_path / "original.mp4").touch()
        (tmp_path / "converted.mp4").touch()
        piece = MessagePiece(
            role="assistant",
            original_value=str(tmp_path / "original.mp4"),
            original_value_data_type="video_path",
            converted_value=str(tmp_path / "converted.mp4"),
            converted_value_data_type="video_path",
            conversation_id="test-conversation",
        )
        scores = await wrapper.score_message_async(message=Message(message_pieces=[piece]))
        assert frame_sources == [str(tmp_path / "original.mp4")]
        assert audio_sources == [str(tmp_path / "converted.mp4")]
        assert scores[0].get_value() is True
        assert scores[0].scorable is None
