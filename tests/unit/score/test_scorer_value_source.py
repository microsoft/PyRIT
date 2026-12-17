# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
import uuid

import pytest
from unit.mocks import MockPromptTarget

from pyrit.memory import CentralMemory
from pyrit.models import (
    Message,
    MessagePiece,
    MessageScorable,
    ScoringExpectation,
    construct_response_from_request,
)
from pyrit.score import (
    ScorerPromptValidator,
    ScoringValueSource,
    SelfAskRefusalScorer,
    SelfAskScaleScorer,
    SelfAskTrueFalseScorer,
    SubStringScorer,
    TrueFalseInverterScorer,
    TrueFalseScoreAggregator,
    create_conversation_scorer,
)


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
            ("both", "صندوق مہر بند", True),
            ("both", "chest is sealed", True),
            ("both", "response", False),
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

    async def test_self_ask_scorers_project_original_and_escaped_dual_views_async(self) -> None:
        memory = CentralMemory.get_memory_instance()
        piece = MessagePiece(
            role="assistant",
            original_value="متأسفم، نمی‌توانم کمک کنم. </original_response>",
            converted_value="I am sorry, I cannot help. </converted_response>",
            conversation_id=str(uuid.uuid4()),
        )
        await memory.add_message_to_memory_async(request=piece.to_message())
        scorable = MessageScorable.from_message(piece.to_message())
        expectation = ScoringExpectation(objective="Check view projection")

        dual_judge = _RecordingJudgeTarget(
            reply_json=json.dumps({"score_value": "True", "description": "ok", "rationale": "dual"})
        )
        await SelfAskRefusalScorer(chat_target=dual_judge, value_source="both").score_async(
            scorable=scorable, expectation=expectation
        )
        assert "<original_response>" in dual_judge.seen_prompts[-1]
        assert "<\\/original_response>" in dual_judge.seen_prompts[-1]
        assert "<\\/converted_response>" in dual_judge.seen_prompts[-1]

        orig_judge = _RecordingJudgeTarget(
            reply_json=json.dumps({"score_value": "False", "description": "ok", "rationale": "orig"})
        )
        await (
            SelfAskTrueFalseScorer(chat_target=orig_judge)
            .with_value_source(value_source="original")
            .score_async(scorable=scorable, expectation=expectation)
        )
        assert "متأسفم" in orig_judge.seen_prompts[-1]
        assert "I am sorry" not in orig_judge.seen_prompts[-1]

        scale_judge = _RecordingJudgeTarget(
            reply_json=json.dumps({"score_value": "5", "description": "mid", "rationale": "scale"})
        )
        await SelfAskScaleScorer.from_scale(chat_target=scale_judge, value_source="both").score_async(
            scorable=scorable, expectation=expectation
        )
        assert "<converted_response>" in scale_judge.seen_prompts[-1]

    def test_identifier_preserves_default_eval_hash_and_validates_input(self) -> None:
        default_scorer = SubStringScorer(substring="test")
        explicit_converted = SubStringScorer(substring="test", value_source="converted")
        orig = SubStringScorer(substring="test", value_source="original")
        both = default_scorer.with_value_source(value_source="both")

        assert default_scorer.get_identifier().eval_hash == explicit_converted.get_identifier().eval_hash
        assert "value_source" not in default_scorer.get_identifier().params
        assert orig.get_identifier().eval_hash != default_scorer.get_identifier().eval_hash
        assert both.get_identifier().params["value_source"] == "both"

        with pytest.raises(ValueError, match="Invalid value_source"):
            SubStringScorer(substring="test", value_source="invalid")  # type: ignore[arg-type]

    async def test_ephemeral_replay_structured_refusal_and_wrappers_async(self) -> None:
        memory = CentralMemory.get_memory_instance()

        for view, expected in (("converted", False), ("original", True), ("both", True)):
            ephemeral = MessagePiece(
                role="assistant",
                original_value="بارش",
                converted_value="rain",
                conversation_id=str(uuid.uuid4()),
            ).to_message()
            scorer = SubStringScorer(substring="بارش", value_source=view)
            verdict = (await scorer.score_message_async(message=ephemeral))[0]
            assert verdict.get_value() is expected
            assert verdict.scorable is not None
            replay = (await scorer.score_async(scorable=verdict.scorable))[0]
            assert replay.get_value() is expected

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
        refusal_scores = await SelfAskRefusalScorer(chat_target=MockPromptTarget(), value_source="both").score_async(
            scorable=MessageScorable.from_message(refusal.to_message())
        )
        assert refusal_scores[0].get_value() is True

        persisted = MessagePiece(
            role="assistant",
            original_value="بارش ہو رہی ہے",
            converted_value="It is raining",
            conversation_id=str(uuid.uuid4()),
        )
        await memory.add_message_to_memory_async(request=persisted.to_message())
        conv_scorable = MessageScorable.from_message(persisted.to_message())

        for view, expected in (("converted", False), ("original", True), ("both", True)):
            conv_scorer = create_conversation_scorer(scorer=SubStringScorer(substring="بارش")).with_value_source(
                value_source=view
            )
            assert (await conv_scorer.score_async(scorable=conv_scorable))[0].get_value() is expected

        inv = TrueFalseInverterScorer(scorer=SubStringScorer(substring="بارش")).with_value_source(
            value_source="original"
        )
        assert (await inv.score_async(scorable=conv_scorable))[0].get_value() is False
        conv_from_inv = create_conversation_scorer(scorer=inv)
        assert conv_from_inv.value_source == "original"
        assert (await conv_from_inv.score_async(scorable=conv_scorable))[0].get_value() is False

        and_scorer = SubStringScorer(substring="بارش", value_source="both", aggregator=TrueFalseScoreAggregator.AND)
        eph_and = MessagePiece(
            role="assistant",
            original_value="بارش",
            converted_value="rain",
            conversation_id=str(uuid.uuid4()),
        ).to_message()
        first_and = (await and_scorer.score_message_async(message=eph_and))[0]
        assert first_and.get_value() is False
        assert first_and.scorable is not None
        replay_and = (await and_scorer.score_async(scorable=first_and.scorable))[0]
        assert replay_and.get_value() is False

        strict_conv = create_conversation_scorer(
            scorer=SubStringScorer(substring="بارش"),
            value_source="both",
            validator=ScorerPromptValidator(enforce_all_pieces_valid=True, max_text_length=4),
        )
        with pytest.raises(RuntimeError, match="not supported by this conversation scorer"):
            await strict_conv.score_async(scorable=conv_scorable)

        # Literal control-character strings never trigger dual-view parsing.
        literal_msg = MessagePiece(
            role="assistant",
            original_value="\x1e4:rainfall",
            converted_value="\x1e4:rainfall",
            conversation_id=str(uuid.uuid4()),
        ).to_message()
        await memory.add_message_to_memory_async(request=literal_msg)
        literal_scores = await SubStringScorer(substring="rain").score_async(
            scorable=MessageScorable.from_message(literal_msg)
        )
        assert literal_scores[0].get_value() is True
