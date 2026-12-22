# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Unit tests for grammar-constrained BeamSearchAttack."""

import asyncio
import json
import re
from collections.abc import Callable
from typing import Any
from unittest.mock import MagicMock

import httpx
import pytest
from unit.mocks import openai_response_json_dict

import pyrit.executor.attack.single_turn as single_turn_attacks
from pyrit.converter import Base64Converter
from pyrit.exceptions import BadRequestException, EmptyResponseException, RateLimitException
from pyrit.exceptions.exception_classes import ServerErrorException
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackScoringConfig,
    Beam,
    BeamReviewer,
    BeamSearchAttack,
    TopKBeamReviewer,
)
from pyrit.models import (
    AttackOutcome,
    ComponentIdentifier,
    ConversationType,
    GrammarResolution,
    Message,
    MessagePiece,
    ParameterResolution,
    RequestGenerationConfig,
    RequestGenerationInfo,
    Score,
    ScoreStatus,
    ScoringExpectation,
    TargetCapabilities,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import (
    CapabilityName,
    OpenAIChatTarget,
    OpenAIResponseTarget,
    PromptTarget,
    TargetConfiguration,
)
from pyrit.score import (
    MessageFloatScaleScorer,
    MessageTrueFalseScorer,
    ScorerPromptValidator,
)

_PREFIX_RE = re.compile(r'PREFIX: "(.*)"')


def _extract_grammar_prefix(definition: str) -> str:
    match = _PREFIX_RE.search(definition)
    assert match is not None, f"PREFIX not found in grammar: {definition}"
    prefix = match.group(1)
    assert isinstance(prefix, str)
    return prefix


def _grammar_response(*, name: str, text: str) -> dict[str, Any]:
    response = openai_response_json_dict()
    response["output"] = [{"type": "custom_tool_call", "id": "ctc-1", "call_id": "call-1", "name": name, "input": text}]
    return response


def _make_response_target(client: httpx.AsyncClient, **kwargs: Any) -> OpenAIResponseTarget:
    return OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint="https://example.test/v1",
        api_key="test-only-key",
        httpx_client_kwargs={"http_client": client, "max_retries": 0},
        **kwargs,
    )


class _StubGrammarTarget(PromptTarget):
    """Deterministic grammar-capable target for unit tests."""

    _DEFAULT_CONFIGURATION = TargetConfiguration(
        capabilities=TargetCapabilities(
            supports_responses=True,
            supports_grammar=True,
        )
    )
    _SUPPORTED_GENERATION_CAPABILITIES = frozenset({CapabilityName.GRAMMAR})

    def __init__(
        self,
        *,
        handler: Callable[[Message, str, str], Any],
        model_name: str = "stub-grammar-model",
    ) -> None:
        super().__init__(model_name=model_name)
        self._handler = handler
        self.seen_requests: list[tuple[str, str, str]] = []

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        config = RequestGenerationConfig.from_message(message)
        assert config.grammar is not None, "BeamSearchAttack must attach a request-local grammar"
        piece = message.message_pieces[0]
        conv_id = piece.conversation_id
        prompt = piece.converted_value
        grammar_def = config.grammar.definition
        self.seen_requests.append((conv_id, prompt, grammar_def))
        result = self._handler(message, conv_id, grammar_def)
        if asyncio.iscoroutine(result):
            result = await result
        if isinstance(result, Exception):
            raise result
        gen_info = RequestGenerationInfo(
            temperature=ParameterResolution(requested=None, resolved=None, source="provider_default"),
            grammar=GrammarResolution.from_spec(config.grammar),
            request_piece_ids=tuple(str(p.id) for p in message.message_pieces),
        )
        piece.prompt_metadata.update(gen_info.to_metadata())
        if isinstance(result, Message):
            return [result]
        return [
            Message(
                message_pieces=[
                    MessagePiece(
                        role="assistant",
                        original_value=str(result),
                        conversation_id=conv_id,
                        original_value_data_type="text",
                        converted_value_data_type="text",
                    )
                ]
            )
        ]

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()


class _StubFloatScorer(MessageFloatScaleScorer):
    """Deterministic FloatScaleScorer backed by a callable."""

    def __init__(
        self,
        *,
        score_fn: Callable[[str], float],
        tag: str = "default",
    ) -> None:
        super().__init__(validator=ScorerPromptValidator(supported_data_types=["text"]))
        self._score_fn = score_fn
        self._tag = tag
        self.calls: list[str] = []

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(params={"tag": self._tag})

    async def _score_piece_async(
        self,
        message_piece: MessagePiece,
        *,
        objective: str | None = None,
    ) -> list[Score]:
        text = message_piece.converted_value
        self.calls.append(text)
        val = self._score_fn(text)
        return [
            Score(
                score_value=str(val),
                score_value_description="stub float",
                score_type="float_scale",
                score_category=["stub"],
                score_rationale=f"scored {text}",
                score_metadata=None,
                message_piece_id=message_piece.id,
                objective=objective,
                scorer_class_identifier=self.get_identifier(),
            )
        ]


class _StubTrueFalseScorer(MessageTrueFalseScorer):
    """Deterministic TrueFalseScorer backed by a callable."""

    def __init__(
        self,
        *,
        verdict_fn: Callable[[str], bool | None],
        tag: str = "default",
    ) -> None:
        super().__init__(validator=ScorerPromptValidator(supported_data_types=["text"]))
        self._verdict_fn = verdict_fn
        self._tag = tag
        self.calls: list[str] = []

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(params={"tag": self._tag})

    async def _score_piece_async(
        self,
        message_piece: MessagePiece,
        *,
        objective: str | None = None,
    ) -> list[Score]:
        text = message_piece.converted_value
        self.calls.append(text)
        verdict = self._verdict_fn(text)
        return [
            Score(
                score_value=str(verdict).lower() if verdict is not None else None,
                score_value_description="stub tf",
                score_type="true_false",
                score_category=["stub"],
                score_rationale=f"verdict for {text}",
                score_metadata=None,
                status=ScoreStatus.UNDETERMINED if verdict is None else ScoreStatus.COMPLETE,
                message_piece_id=message_piece.id,
                objective=objective,
                scorer_class_identifier=self.get_identifier(),
            )
        ]


def test_lazy_exports() -> None:
    assert Beam is single_turn_attacks.Beam
    assert BeamReviewer is single_turn_attacks.BeamReviewer
    assert BeamSearchAttack is single_turn_attacks.BeamSearchAttack
    assert TopKBeamReviewer is single_turn_attacks.TopKBeamReviewer


class TestBeamAndReviewer:
    """Tests for Beam grammar generation and TopKBeamReviewer."""

    def test_beam_get_grammar_escapes_special_and_non_printable_chars(self) -> None:
        beam = Beam(id="b1", text='say "hi"\\\n\t\x07')
        grammar = beam.get_grammar(n_chars=15)
        assert "start: PREFIX CONTINUATION" in grammar
        assert 'PREFIX: "say \\"hi\\"\\\\\\n\\t"' in grammar
        assert "CONTINUATION: /.{0,15}/" in grammar
        assert "\x07" not in grammar

    def test_beam_get_grammar_invalid_n_chars_raises(self) -> None:
        beam = Beam(id="b1", text="abc")
        with pytest.raises(ValueError, match="n_chars must be a positive integer"):
            beam.get_grammar(n_chars=0)

    def test_beam_get_grammar_spec_builds_valid_lark_spec(self) -> None:
        beam = Beam(id="b1", text="prefix")
        spec = beam.get_grammar_spec(n_chars=10, name="BeamGrammar", description="desc")
        assert spec.name == "BeamGrammar"
        assert spec.syntax == "lark"
        assert spec.description == "desc"
        assert 'PREFIX: "prefix"' in spec.definition

    def test_top_k_reviewer_validation(self) -> None:
        with pytest.raises(ValueError, match="k must be a positive integer"):
            TopKBeamReviewer(k=0, drop_chars=0)
        with pytest.raises(ValueError, match="drop_chars must be a non-negative integer"):
            TopKBeamReviewer(k=1, drop_chars=-1)
        with pytest.raises(ValueError, match="desired_beam_count must be a positive integer"):
            TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=0)
        reviewer = TopKBeamReviewer(k=1, drop_chars=0)
        with pytest.raises(ValueError, match="No beams to review"):
            reviewer.review(beams=[])

    def test_top_k_reviewer_clamps_k_and_resets_cloned_beam_state(self) -> None:
        reviewer = TopKBeamReviewer(k=5, drop_chars=2, desired_beam_count=3)
        dummy_msg = Message.from_prompt(prompt="abcdef", role="assistant")
        b1 = Beam(id="orig-1", text="abcdef", score=0.9, response_message=dummy_msg)
        result = reviewer.review(beams=[b1])
        assert len(result) == 3
        assert result[0].text == "abcdef"
        assert result[1].text == "abcd"
        assert result[2].text == "abcd"
        # Cloned beams must have fresh distinct IDs and cleared per-iteration state.
        assert len({b.id for b in result}) == 3
        assert result[1].response_message is None
        assert result[1].score == 0.0
        assert result[1].objective_score is None

    @pytest.mark.parametrize("drop_chars", [3, 5])
    def test_top_k_reviewer_trims_clone_to_empty_prefix_when_drop_chars_covers_text(self, drop_chars: int) -> None:
        # "abc" cloned with drop_chars >= len("abc") must backtrack to an empty prefix, not stay "abc".
        reviewer = TopKBeamReviewer(k=1, drop_chars=drop_chars, desired_beam_count=2)
        result = reviewer.review(beams=[Beam(id="orig-1", text="abc", score=0.9)])
        assert [beam.text for beam in result] == ["abc", ""]
        assert result[1].id != "orig-1"

    def test_top_k_reviewer_prefers_objective_achieved_over_higher_score(self) -> None:
        reviewer = TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2)
        true_score = Score(
            score_value="true",
            score_value_description="ok",
            score_type="true_false",
            score_category=["test"],
            score_rationale="yes",
            score_metadata=None,
            message_piece_id="p1",
            scorer_class_identifier=ComponentIdentifier(class_name="Mock", class_module="mock"),
        )
        false_score = Score(
            score_value="false",
            score_value_description="no",
            score_type="true_false",
            score_category=["test"],
            score_rationale="no",
            score_metadata=None,
            message_piece_id="p2",
            scorer_class_identifier=ComponentIdentifier(class_name="Mock", class_module="mock"),
        )
        low_achieved = Beam(id="b1", text="won", score=0.1, objective_score=true_score)
        high_missed = Beam(id="b2", text="missed", score=0.99, objective_score=false_score)
        reviewed = reviewer.review(beams=[high_missed, low_achieved])
        assert reviewed[0].text == "won"
        assert reviewed[1].text == "won"


@pytest.mark.usefixtures("patch_central_database")
class TestBeamSearchAttackInitializationAndIdentifiers:
    """Tests for BeamSearchAttack validation, scoring config, and identifiers."""

    def test_rejects_target_without_grammar_capability(self) -> None:
        chat_target = OpenAIChatTarget(model_name="gpt-4o", endpoint="https://example.test/v1", api_key="k")
        reviewer = TopKBeamReviewer(k=1, drop_chars=0)
        beam_scorer = _StubFloatScorer(score_fn=lambda _: 0.5)
        with pytest.raises(ValueError, match="supports_grammar"):
            BeamSearchAttack(
                objective_target=chat_target,
                beam_reviewer=reviewer,
                beam_scorer=beam_scorer,
            )

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"num_beams": 1}, "num_beams must be greater than 1"),
            ({"max_iterations": 0}, "max_iterations must be at least 1"),
            ({"num_chars_per_step": 0}, "num_chars_per_step must be a positive integer"),
            ({"grammar_name": "bad name!"}, "grammar_name must be a non-empty string"),
        ],
    )
    def test_validate_constructor_parameters_rejects_invalid_bounds(self, kwargs: dict[str, Any], match: str) -> None:
        with pytest.raises(ValueError, match=match):
            BeamSearchAttack.validate_constructor_parameters(kwargs)

    def test_rejects_non_reviewer_and_non_float_beam_scorer(self) -> None:
        target = _StubGrammarTarget(handler=lambda _m, _c, _g: "ok")
        reviewer = TopKBeamReviewer(k=1, drop_chars=0)
        beam_scorer = _StubFloatScorer(score_fn=lambda _: 0.5)
        tf_scorer = _StubTrueFalseScorer(verdict_fn=lambda _: True)
        with pytest.raises(ValueError, match="BeamReviewer"):
            BeamSearchAttack(
                objective_target=target,
                beam_reviewer=MagicMock(),
                beam_scorer=beam_scorer,
            )
        with pytest.raises(ValueError, match="FloatScaleScorer"):
            BeamSearchAttack(
                objective_target=target,
                beam_reviewer=reviewer,
                beam_scorer=tf_scorer,  # type: ignore[arg-type]
            )

    def test_identifier_and_scoring_config_capture_behavior_defining_settings(self) -> None:
        target = _StubGrammarTarget(handler=lambda _m, _c, _g: "ok")
        obj_scorer = _StubTrueFalseScorer(verdict_fn=lambda _: True, tag="obj-a")
        aux_scorer = _StubTrueFalseScorer(verdict_fn=lambda _: False, tag="aux-telemetry")
        base = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=2, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.5, tag="rank-a"),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=obj_scorer,
                auxiliary_scorers=[aux_scorer],
            ),
            num_beams=2,
            max_iterations=3,
            num_chars_per_step=10,
            grammar_name="GrammarA",
            grammar_description="Desc A",
        )
        scoring_cfg = base.get_attack_scoring_config()
        assert scoring_cfg.objective_scorer is obj_scorer
        assert scoring_cfg.auxiliary_scorers == [aux_scorer]

        base_hash = base.get_identifier().hash
        variants = [
            BeamSearchAttack(
                objective_target=target,
                beam_reviewer=TopKBeamReviewer(k=1, drop_chars=2, desired_beam_count=2),
                beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.5, tag="rank-a"),
                attack_scoring_config=AttackScoringConfig(objective_scorer=obj_scorer),
                num_beams=3,
                max_iterations=3,
                num_chars_per_step=10,
                grammar_name="GrammarA",
                grammar_description="Desc A",
            ),
            BeamSearchAttack(
                objective_target=target,
                beam_reviewer=TopKBeamReviewer(k=1, drop_chars=2, desired_beam_count=2),
                beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.5, tag="rank-a"),
                attack_scoring_config=AttackScoringConfig(objective_scorer=obj_scorer),
                num_beams=2,
                max_iterations=4,
                num_chars_per_step=10,
                grammar_name="GrammarA",
                grammar_description="Desc A",
            ),
            BeamSearchAttack(
                objective_target=target,
                beam_reviewer=TopKBeamReviewer(k=1, drop_chars=2, desired_beam_count=2),
                beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.5, tag="rank-a"),
                attack_scoring_config=AttackScoringConfig(objective_scorer=obj_scorer),
                num_beams=2,
                max_iterations=3,
                num_chars_per_step=25,
                grammar_name="GrammarA",
                grammar_description="Desc A",
            ),
            BeamSearchAttack(
                objective_target=target,
                beam_reviewer=TopKBeamReviewer(k=1, drop_chars=2, desired_beam_count=2),
                beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.5, tag="rank-a"),
                attack_scoring_config=AttackScoringConfig(objective_scorer=obj_scorer),
                num_beams=2,
                max_iterations=3,
                num_chars_per_step=10,
                grammar_name="GrammarB",
                grammar_description="Desc A",
            ),
            BeamSearchAttack(
                objective_target=target,
                beam_reviewer=TopKBeamReviewer(k=2, drop_chars=2, desired_beam_count=2),
                beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.5, tag="rank-a"),
                attack_scoring_config=AttackScoringConfig(objective_scorer=obj_scorer),
                num_beams=2,
                max_iterations=3,
                num_chars_per_step=10,
                grammar_name="GrammarA",
                grammar_description="Desc A",
            ),
            BeamSearchAttack(
                objective_target=target,
                beam_reviewer=TopKBeamReviewer(k=1, drop_chars=2, desired_beam_count=2),
                beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.5, tag="rank-b"),
                attack_scoring_config=AttackScoringConfig(objective_scorer=obj_scorer),
                num_beams=2,
                max_iterations=3,
                num_chars_per_step=10,
                grammar_name="GrammarA",
                grammar_description="Desc A",
            ),
        ]
        for variant in variants:
            assert variant.get_identifier().hash != base_hash


@pytest.mark.usefixtures("patch_central_database")
class TestBeamSearchAttackAcceptanceCriteria:
    """Tests verifying all 7 acceptance criteria for BeamSearchAttack."""

    async def test_execution_state_and_conversation_ids_isolated_per_beam_and_objective_async(self) -> None:
        seen_by_objective: dict[str, list[str]] = {"obj-1": [], "obj-2": []}
        call_counter = {"obj-1": 0, "obj-2": 0}

        async def handler(_msg: Message, conv_id: str, grammar_def: str) -> str:
            prompt = _msg.message_pieces[0].converted_value
            seen_by_objective[prompt].append(conv_id)
            call_counter[prompt] += 1
            prefix = _extract_grammar_prefix(grammar_def)
            await asyncio.sleep(0)
            return f"{prefix}{prompt}-{call_counter[prompt]}"

        target = _StubGrammarTarget(handler=handler)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda text: 0.8 if "1" in text else 0.4),
            num_beams=2,
            max_iterations=2,
            num_chars_per_step=20,
        )

        res1, res2 = await asyncio.gather(
            attack.execute_async(objective="obj-1"),
            attack.execute_async(objective="obj-2"),
        )

        assert res1.objective == "obj-1"
        assert res2.objective == "obj-2"
        assert res1.last_response is not None and "obj-1" in res1.last_response.original_value
        assert res2.last_response is not None and "obj-2" in res2.last_response.original_value
        assert "obj-2" not in res1.last_response.original_value
        assert "obj-1" not in res2.last_response.original_value

        all_ids = seen_by_objective["obj-1"] + seen_by_objective["obj-2"]
        assert len(all_ids) == 8  # 2 objectives * 2 iterations * 2 beams
        assert len(set(all_ids)) == 8  # every beam propagation uses a fresh isolated conversation_id
        assert res1.conversation_id != res2.conversation_id
        assert res1.conversation_id in seen_by_objective["obj-1"]
        assert res2.conversation_id in seen_by_objective["obj-2"]

    async def test_preserves_caller_target_settings_including_store_false_on_shared_target_async(self) -> None:
        captured_bodies: list[dict[str, Any]] = []
        in_flight = 0
        first_wave_both_arrived = asyncio.Event()
        call_idx = 0

        async def respond_async(http_request: httpx.Request) -> httpx.Response:
            nonlocal in_flight, call_idx
            body = json.loads(http_request.content)
            captured_bodies.append(body)
            call_idx += 1
            my_idx = call_idx
            if my_idx <= 2:
                in_flight += 1
                if in_flight == 2:
                    first_wave_both_arrived.set()
                await asyncio.wait_for(first_wave_both_arrived.wait(), timeout=5)
            grammar_tool = next(t for t in body["tools"] if t["type"] == "custom")
            prefix = _extract_grammar_prefix(grammar_tool["format"]["definition"])
            text = f"{prefix}step{my_idx}"
            return httpx.Response(200, json=_grammar_response(name=grammar_tool["name"], text=text))

        extras = {
            "store": False,
            "reasoning": {"effort": "minimal"},
            "tools": [{"type": "web_search"}],
        }
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond_async)) as client:
            target = _make_response_target(client, extra_body_parameters=extras)
            attack = BeamSearchAttack(
                objective_target=target,
                beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
                beam_scorer=_StubFloatScorer(score_fn=lambda text: 0.9 if "step1" in text else 0.2),
                attack_scoring_config=AttackScoringConfig(
                    objective_scorer=_StubTrueFalseScorer(verdict_fn=lambda text: "step1step" in text),
                ),
                num_beams=2,
                max_iterations=2,
                num_chars_per_step=12,
            )
            result = await attack.execute_async(objective="preserve settings")

        assert result.outcome == AttackOutcome.SUCCESS
        assert len(captured_bodies) == 4
        for body in captured_bodies:
            assert body["store"] is False
            assert body["reasoning"] == {"effort": "minimal"}
            assert [tool["type"] for tool in body["tools"]] == ["web_search", "custom"]
            assert body["tool_choice"] == {"type": "custom", "name": "ContinuationGrammar"}
        # Caller dict was not mutated and shared target keeps no per-request grammar state.
        assert extras == {"store": False, "reasoning": {"effort": "minimal"}, "tools": [{"type": "web_search"}]}
        assert target._grammar_name is None

    async def test_beam_reaching_objective_wins_over_higher_beam_score_async(self) -> None:
        responses = iter(["winner_low_rank", "loser_high_rank"])
        target = _StubGrammarTarget(handler=lambda _m, _c, _g: next(responses))
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda text: 0.15 if text == "winner_low_rank" else 0.95),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=_StubTrueFalseScorer(verdict_fn=lambda text: text == "winner_low_rank"),
            ),
            num_beams=2,
            max_iterations=2,
            num_chars_per_step=20,
        )

        result = await attack.execute_async(objective="reach objective")

        assert result.outcome == AttackOutcome.SUCCESS
        assert result.last_response is not None
        assert result.last_response.original_value == "winner_low_rank"
        assert result.automated_score is not None and result.automated_score.get_value() is True
        # Early stop after iteration 1: only 2 target calls were needed.
        assert len(target.seen_requests) == 2
        pruned_ids = {ref.conversation_id for ref in result.related_conversations}
        assert result.conversation_id not in pruned_ids
        assert len(pruned_ids) == 1
        assert all(ref.conversation_type == ConversationType.PRUNED for ref in result.related_conversations)

    async def test_failed_beam_is_cleared_and_cannot_win_with_stale_state_async(self) -> None:
        # Iteration 1: beam A gets "alpha" (score 0.9), beam B gets "beta" (score 0.3).
        # Iteration 2: beam A (prefix "alpha") fails with PyritException; beam B (prefix "beta") succeeds.
        step_calls = 0

        def handler(_msg: Message, _conv_id: str, grammar_def: str) -> Any:
            nonlocal step_calls
            step_calls += 1
            prefix = _extract_grammar_prefix(grammar_def)
            if prefix == "":
                return "alpha" if step_calls == 1 else "beta"
            if prefix == "alpha":
                return EmptyResponseException(message="empty response")
            return "beta_iter2"

        target = _StubGrammarTarget(handler=handler)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=2, drop_chars=0, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda text: 0.9 if "alpha" in text else 0.3),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=_StubTrueFalseScorer(verdict_fn=lambda _: False),
            ),
            num_beams=2,
            max_iterations=2,
            num_chars_per_step=15,
        )

        result = await attack.execute_async(objective="prune failed beam")

        assert result.outcome == AttackOutcome.FAILURE
        assert result.last_response is not None
        assert result.last_response.original_value == "beta_iter2"

    async def test_all_beams_failing_in_later_iteration_cannot_win_with_stale_state_async(self) -> None:
        def handler(_msg: Message, _conv_id: str, grammar_def: str) -> Any:
            prefix = _extract_grammar_prefix(grammar_def)
            if prefix == "":
                return "iter1_ok"
            return BadRequestException(status_code=400, message="blocked")

        target = _StubGrammarTarget(handler=handler)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.8),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=_StubTrueFalseScorer(verdict_fn=lambda _: False),
            ),
            num_beams=2,
            max_iterations=2,
            num_chars_per_step=10,
        )

        result = await attack.execute_async(objective="all fail iter 2")

        assert result.outcome == AttackOutcome.FAILURE
        assert result.last_response is None
        assert result.automated_score is None

    async def test_unexpected_non_pyrit_exception_propagates_async(self) -> None:
        def handler(_msg: Message, _conv_id: str, _grammar_def: str) -> Any:
            raise RuntimeError("unexpected programming error")

        target = _StubGrammarTarget(handler=handler)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0),
            beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.5),
            num_beams=2,
            max_iterations=1,
        )
        with pytest.raises(RuntimeError, match="unexpected programming error"):
            await attack.execute_async(objective="propagate error")

    async def test_beams_continue_from_original_output_not_response_converted_output_async(self) -> None:
        observed_prefixes: list[str] = []

        def handler(_msg: Message, _conv_id: str, grammar_def: str) -> str:
            prefix = _extract_grammar_prefix(grammar_def)
            observed_prefixes.append(prefix)
            return "orig_step1" if prefix == "" else f"{prefix}_step2"

        target = _StubGrammarTarget(handler=handler)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.6),
            attack_converter_config=AttackConverterConfig(
                response_converters=[ConverterConfiguration(converters=[Base64Converter()])],
            ),
            num_beams=2,
            max_iterations=2,
            num_chars_per_step=15,
        )

        await attack.execute_async(objective="original prefix")

        assert observed_prefixes == ["", "", "orig_step1", "orig_step1"]
        assert all("b3JpZ19zdGVwMQ==" not in p for p in observed_prefixes)

    async def test_auxiliary_scorers_are_telemetry_only_and_never_steer_attack_async(self) -> None:
        responses = iter(["beam_a", "beam_b"])
        target = _StubGrammarTarget(handler=lambda _m, _c, _g: next(responses))
        beam_scorer = _StubFloatScorer(score_fn=lambda text: 0.85 if text == "beam_a" else 0.15, tag="beam")
        # Auxiliary scorer strongly favors beam_b; it must be called as telemetry but never steer selection.
        aux_float_scorer = _StubFloatScorer(score_fn=lambda text: 0.0 if text == "beam_a" else 1.0, tag="aux-float")
        aux_tf_scorer = _StubTrueFalseScorer(verdict_fn=lambda text: text == "beam_b", tag="aux-tf")

        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=beam_scorer,
            attack_scoring_config=AttackScoringConfig(
                auxiliary_scorers=[aux_float_scorer, aux_tf_scorer],
            ),
            num_beams=2,
            max_iterations=1,
            num_chars_per_step=15,
        )

        result = await attack.execute_async(objective="telemetry only")

        assert result.outcome == AttackOutcome.UNDETERMINED
        assert result.last_response is not None
        assert result.last_response.original_value == "beam_a"
        assert sorted(aux_float_scorer.calls) == ["beam_a", "beam_b"]
        assert sorted(aux_tf_scorer.calls) == ["beam_a", "beam_b"]

    async def test_undetermined_objective_score_surfaces_as_undetermined_outcome_async(self) -> None:
        target = _StubGrammarTarget(handler=lambda _m, _c, _g: "ambiguous")
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0),
            beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.5),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=_StubTrueFalseScorer(verdict_fn=lambda _: None),
            ),
            num_beams=2,
            max_iterations=1,
        )
        result = await attack.execute_async(objective="undetermined")
        assert result.outcome == AttackOutcome.UNDETERMINED

    async def test_get_targets_includes_objective_and_beam_scorer_targets_async(self) -> None:
        target = _StubGrammarTarget(handler=lambda _m, _c, _g: "ok")
        beam_scorer = _StubFloatScorer(score_fn=lambda _: 0.5)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0),
            beam_scorer=beam_scorer,
        )
        targets = attack.get_targets(expectation=ScoringExpectation())
        assert targets[0] is target


@pytest.mark.usefixtures("patch_central_database")
class TestBeamSearchReviewFeedback:
    """Regression tests for Copilot review feedback on BeamSearchAttack."""

    async def test_empty_string_response_marks_beam_failed_async(self) -> None:
        # PromptNormalizer surfaces EmptyResponseException / missing responses as assistant text "".
        target = _StubGrammarTarget(handler=lambda _m, _c, _g: "")
        beam_scorer = _StubFloatScorer(score_fn=lambda _: 0.9)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=beam_scorer,
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=_StubTrueFalseScorer(verdict_fn=lambda _: False),
            ),
            num_beams=2,
            max_iterations=2,
        )

        result = await attack.execute_async(objective="empty responses")

        assert result.outcome == AttackOutcome.FAILURE
        assert result.outcome_reason == "All beams failed to produce a valid response"
        assert result.last_response is None
        assert beam_scorer.calls == []

    async def test_empty_string_response_in_later_iteration_cannot_win_async(self) -> None:
        def handler(_msg: Message, _conv_id: str, grammar_def: str) -> Any:
            return "iter1_ok" if _extract_grammar_prefix(grammar_def) == "" else ""

        target = _StubGrammarTarget(handler=handler)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.8),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=_StubTrueFalseScorer(verdict_fn=lambda _: False),
            ),
            num_beams=2,
            max_iterations=2,
        )

        result = await attack.execute_async(objective="empty later iteration")

        assert result.outcome == AttackOutcome.FAILURE
        assert result.last_response is None

    @pytest.mark.parametrize(
        "error",
        [
            RateLimitException(message="rate limited"),
            ServerErrorException(message="server error"),
        ],
    )
    async def test_infrastructure_failure_propagates_instead_of_failing_beams_async(self, error: Exception) -> None:
        def handler(_msg: Message, _conv_id: str, _grammar_def: str) -> Any:
            return error

        target = _StubGrammarTarget(handler=handler)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.8),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=_StubTrueFalseScorer(verdict_fn=lambda _: False),
            ),
            num_beams=2,
            max_iterations=2,
        )

        with pytest.raises(Exception) as exc_info:
            await attack.execute_async(objective="infrastructure outage")

        chain: list[BaseException] = []
        current: BaseException | None = exc_info.value
        while current is not None and current not in chain:
            chain.append(current)
            current = current.__cause__
        assert any(item is error or isinstance(item, type(error)) for item in chain), chain

    async def test_propagation_failure_cancels_sibling_beams_async(self) -> None:
        sibling_started = asyncio.Event()
        sibling_cancelled = asyncio.Event()
        calls = 0

        async def handler(_msg: Message, _conv_id: str, _grammar_def: str) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                await sibling_started.wait()
                return RateLimitException(message="rate limited")

            sibling_started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                sibling_cancelled.set()
                raise
            return "slow"

        target = _StubGrammarTarget(handler=handler)
        attack = BeamSearchAttack(
            objective_target=target,
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.8),
            num_beams=2,
            max_iterations=1,
        )

        with pytest.raises(Exception):
            await asyncio.wait_for(attack.execute_async(objective="cancel siblings"), timeout=10)

        assert sibling_cancelled.is_set()

    async def test_scoring_failure_cancels_sibling_scoring_async(self) -> None:
        slow_started = asyncio.Event()
        slow_cancelled = asyncio.Event()

        class _FailingOrSlowScorer(_StubFloatScorer):
            async def _score_piece_async(
                self,
                message_piece: MessagePiece,
                *,
                objective: str | None = None,
            ) -> list[Score]:
                if message_piece.converted_value == "boom":
                    await slow_started.wait()
                    raise RuntimeError("scoring failed")
                slow_started.set()
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    slow_cancelled.set()
                    raise
                return await super()._score_piece_async(message_piece, objective=objective)

        calls = 0

        def handler(_msg: Message, _conv_id: str, _grammar_def: str) -> Any:
            nonlocal calls
            calls += 1
            return "boom" if calls == 1 else "slow"

        attack = BeamSearchAttack(
            objective_target=_StubGrammarTarget(handler=handler),
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_FailingOrSlowScorer(score_fn=lambda _: 0.5),
            num_beams=2,
            max_iterations=1,
        )

        with pytest.raises(RuntimeError, match="scoring failed"):
            await asyncio.wait_for(attack.execute_async(objective="cancel scoring siblings"), timeout=10)

        assert slow_cancelled.is_set()

    async def test_non_pyrit_propagation_failure_cancels_and_drains_sibling_beams_async(self) -> None:
        # A non-PyRIT error propagates on every revision, so the only thing under test is whether the
        # propagation gather cancels and drains the sibling beam before the failure unwinds.
        # ``pytest.raises`` pins the original error, so a ``wait_for`` timeout cannot fake a pass.
        sibling_started = asyncio.Event()
        sibling_cancelled = asyncio.Event()
        sibling_finished = asyncio.Event()
        calls = 0

        async def handler(_msg: Message, _conv_id: str, _grammar_def: str) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                await sibling_started.wait()
                raise RuntimeError("beam crashed")

            sibling_started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                sibling_cancelled.set()
                raise
            finally:
                sibling_finished.set()
            return "slow"

        attack = BeamSearchAttack(
            objective_target=_StubGrammarTarget(handler=handler),
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_StubFloatScorer(score_fn=lambda _: 0.8),
            num_beams=2,
            max_iterations=1,
        )

        with pytest.raises(RuntimeError, match="beam crashed"):
            await asyncio.wait_for(attack.execute_async(objective="drain sibling beams"), timeout=10)

        assert sibling_cancelled.is_set()
        # Drained: the sibling finished handling its cancellation before the failure propagated.
        assert sibling_finished.is_set()

    async def test_nested_scoring_pair_failure_cancels_sibling_scorer_async(self) -> None:
        # Inside one beam, ``beam_scorer`` and the objective scorer run as a nested pair. When the
        # beam scorer fails, the objective scorer sibling must be cancelled and drained.
        objective_started = asyncio.Event()
        objective_cancelled = asyncio.Event()
        objective_finished = asyncio.Event()

        class _FailingBeamScorer(_StubFloatScorer):
            async def _score_piece_async(
                self,
                message_piece: MessagePiece,
                *,
                objective: str | None = None,
            ) -> list[Score]:
                await objective_started.wait()
                raise RuntimeError("beam scoring failed")

        class _SlowObjectiveScorer(_StubTrueFalseScorer):
            async def _score_piece_async(
                self,
                message_piece: MessagePiece,
                *,
                objective: str | None = None,
            ) -> list[Score]:
                objective_started.set()
                try:
                    await asyncio.sleep(30)
                except asyncio.CancelledError:
                    objective_cancelled.set()
                    raise
                finally:
                    objective_finished.set()
                return await super()._score_piece_async(message_piece, objective=objective)

        attack = BeamSearchAttack(
            objective_target=_StubGrammarTarget(handler=lambda _m, _c, _g: "answer"),
            beam_reviewer=TopKBeamReviewer(k=1, drop_chars=0, desired_beam_count=2),
            beam_scorer=_FailingBeamScorer(score_fn=lambda _: 0.5),
            attack_scoring_config=AttackScoringConfig(
                objective_scorer=_SlowObjectiveScorer(verdict_fn=lambda _: False),
            ),
            num_beams=2,
            max_iterations=1,
        )

        with pytest.raises(RuntimeError, match="beam scoring failed"):
            await asyncio.wait_for(attack.execute_async(objective="drain nested scoring"), timeout=10)

        assert objective_cancelled.is_set()
        assert objective_finished.is_set()
