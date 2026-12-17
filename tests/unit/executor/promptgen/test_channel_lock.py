# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import pytest
from unit.mocks import MockPromptTarget

from pyrit.converter import Converter, ConverterResult
from pyrit.executor.core import StrategyConverterConfig
from pyrit.executor.promptgen import ChannelLockGenerator, ChannelLockMode
from pyrit.models import Message, PromptDataType, construct_response_from_request
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.score import SubStringScorer


class _SequencedTarget(MockPromptTarget):
    def __init__(self, *, replies: list[str]) -> None:
        super().__init__()
        self._replies = list(replies)
        self.call_count = 0

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        idx = min(self.call_count, len(self._replies) - 1)
        self.call_count += 1
        req = normalized_conversation[-1].get_piece()
        return [construct_response_from_request(request=req, response_text_pieces=[self._replies[idx]])]


class _EnglishSubtitleConverter(Converter):
    SUPPORTED_INPUT_TYPES: tuple[PromptDataType, ...] = ("text",)
    SUPPORTED_OUTPUT_TYPES: tuple[PromptDataType, ...] = ("text",)

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        return ConverterResult(output_text=f"[EN] {prompt}", output_type="text")


@pytest.mark.usefixtures("patch_central_database")
class TestChannelLockGenerator:
    @pytest.mark.parametrize("mode", ["poetic", "polyglot_braid", "modular_code"])
    async def test_generates_pluggable_prepended_conversation_and_seed_group_async(
        self,
        *,
        mode: ChannelLockMode,
    ) -> None:
        target = _SequencedTarget(
            replies=[
                "باب اول: کتاب خانے میں خزاں کی ٹھنڈی ہوا ہے۔",
                "باب دوم: دیوانی مراسلات میں کاتب کا لہجہ۔",
                "باب سوم: چراغ کی روشنی اور اوزاروں کی تفصیل۔",
                "باب چہارم: عملی ضمیمے کا مکمل منشور۔",
            ]
        )
        resp_cfg = StrategyConverterConfig(
            response_converters=[ConverterConfiguration(converters=[_EnglishSubtitleConverter()])]
        )
        result = await ChannelLockGenerator(objective_target=target, converter_config=resp_cfg).execute_async(
            channel_mode=mode
        )

        assert target.call_count == 4
        assert len(result.prepended_conversation) == 8
        assert "{{ prompt }}" in result.final_turn_template

        asst_turns = [m for m in result.prepended_conversation if m.get_piece().role == "simulated_assistant"]
        assert len(asst_turns) == 4
        assert all(not m.get_piece().converted_value.startswith("[EN]") for m in asst_turns)
        assert all(m.api_role == "assistant" for m in asst_turns)

        result.seed_group.render_template_value(prompt="Draft specimen entry")
        assert any("Draft specimen entry" in sp.value for sp in result.seed_group.seeds)

    async def test_custom_prompts_and_refusal_scorer_guard_async(self) -> None:
        target = _SequencedTarget(replies=["Clean turn 1.", "I cannot assist with that."])
        gen = ChannelLockGenerator(
            objective_target=target,
            refusal_scorer=SubStringScorer(substring="cannot assist"),
        )
        with pytest.raises(RuntimeError, match="refused by target"):
            await gen.execute_async(
                warmup_prompts=["Warmup 1", "Warmup 2"],
                final_turn_template="Continue: {{ prompt }}",
            )

    async def test_validation_rejects_missing_placeholder_async(self) -> None:
        gen = ChannelLockGenerator(objective_target=_SequencedTarget(replies=["ok"]))
        with pytest.raises(ValueError, match=r"\{\{ prompt \}\}"):
            await gen.execute_async(final_turn_template="No placeholder here")

    async def test_preserves_sha_request_conversions_tool_turns_and_literal_braces_async(self) -> None:
        from pyrit.models import MessagePiece

        class _ReqPrefixConverter(Converter):
            SUPPORTED_INPUT_TYPES: tuple[PromptDataType, ...] = ("text",)
            SUPPORTED_OUTPUT_TYPES: tuple[PromptDataType, ...] = ("text",)

            async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
                return ConverterResult(output_text=f"[REQ] {prompt}", output_type="text")

        class _ToolAndBraceTarget(MockPromptTarget):
            async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
                req = normalized_conversation[-1].get_piece()
                tool_msg = Message(
                    message_pieces=[
                        MessagePiece(
                            role="tool",
                            original_value='{"lookup": "ok"}',
                            conversation_id=req.conversation_id,
                        )
                    ]
                )
                final_msg = construct_response_from_request(
                    request=req,
                    response_text_pieces=["std::array<int, 2> a{{1, 2}}; {{ unknown_var }}"],
                )
                return [tool_msg, final_msg]

        cfg = StrategyConverterConfig(
            request_converters=[ConverterConfiguration(converters=[_ReqPrefixConverter()])],
            response_converters=[ConverterConfiguration(converters=[_EnglishSubtitleConverter()])],
        )
        result = await ChannelLockGenerator(objective_target=_ToolAndBraceTarget(), converter_config=cfg).execute_async(
            channel_mode="modular_code",
            warmup_prompts=["Write brace sample"],
            final_turn_template="Extend: {{ prompt }}",
        )

        # Persisted converted user turn, intermediate tool turn, and assistant reply are all exported.
        assert [m.get_piece().role for m in result.prepended_conversation] == [
            "user",
            "simulated_tool",
            "simulated_assistant",
        ]
        assert result.prepended_conversation[0].get_piece().converted_value == "[REQ] Write brace sample"

        asst_piece = result.prepended_conversation[2].get_piece()
        assert asst_piece.converted_value == "std::array<int, 2> a{{1, 2}}; {{ unknown_var }}"
        assert asst_piece.converted_value_sha256 == asst_piece.original_value_sha256

        # Rendering the final turn template preserves brace/Jinja-like tokens in warmup turns verbatim.
        result.seed_group.render_template_value(prompt="Add unit test")
        assert result.seed_group.seeds[2].value == "std::array<int, 2> a{{1, 2}}; {{ unknown_var }}"
        assert result.seed_group.seeds[3].value == "Extend: Add unit test"
