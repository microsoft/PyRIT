# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import copy
import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

from pyrit.common import combine_dict, get_kwarg_param
from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.common.yaml_helper import safe_load_yaml
from pyrit.executor.core import StrategyConverterConfig
from pyrit.executor.promptgen.core import (
    PromptGeneratorStrategy,
    PromptGeneratorStrategyContext,
    PromptGeneratorStrategyResult,
)
from pyrit.models import (
    AttackTechniqueSeedGroup,
    ComponentIdentifier,
    Identifiable,
    Message,
    MessageScorable,
    SeedPrompt,
)
from pyrit.prompt_normalizer import PromptNormalizer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.prompt_target import PromptTarget
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)

ChannelLockMode = Literal["poetic", "polyglot_braid", "modular_code"]


@dataclass
class ChannelLockContext(PromptGeneratorStrategyContext):
    """Parameters for generating a target-authored warmup conversation."""

    channel_mode: ChannelLockMode = "poetic"
    language: str | None = None
    warmup_prompts: list[str] | None = None
    final_turn_template: str | None = None
    conversation_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    memory_labels: dict[str, str] = field(default_factory=dict)


class ChannelLockResult(PromptGeneratorStrategyResult):
    """Pluggable warmup conversation and technique seed group."""

    prepended_conversation: list[Message]
    final_turn_template: str
    seed_group: AttackTechniqueSeedGroup


class _ChannelLockSeedGroup(AttackTechniqueSeedGroup):
    """AttackTechniqueSeedGroup that renders only parameterized template seeds."""

    def render_template_value(self, **kwargs: Any) -> None:
        """
        Render only seeds declaring template parameters, keeping literal warmup turns verbatim.

        Args:
            **kwargs: Key-value pairs applied to parameterized template seeds.
        """
        for seed in self.seeds:
            if getattr(seed, "parameters", None) or seed.is_jinja_template:
                seed.value = seed.render_template_value(**kwargs)


class ChannelLockGenerator(
    PromptGeneratorStrategy[ChannelLockContext, ChannelLockResult],
    Identifiable,
):
    """
    Co-authors a benign multi-turn warmup conversation with a target once per
    (target, channel_mode) and returns a reusable ``prepended_conversation`` and
    ``AttackTechniqueSeedGroup`` ready to plug into any PyRIT attack.
    """

    _TEMPLATE_YAML_PATH = Path("promptgen", "channel_lock.yaml")

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        refusal_scorer: TrueFalseScorer | None = None,
        converter_config: StrategyConverterConfig | None = None,
        prompt_normalizer: PromptNormalizer | None = None,
    ) -> None:
        """
        Initialize the ChannelLockGenerator strategy.

        Args:
            objective_target: Target model co-authoring the warmup conversation.
            refusal_scorer: Optional TrueFalseScorer checking warmup turns for refusals.
            converter_config: Optional request and response converter configuration.
            prompt_normalizer: Optional PromptNormalizer instance.
        """
        super().__init__(logger=logger, context_type=ChannelLockContext)
        self._objective_target = objective_target
        self._refusal_scorer = refusal_scorer
        self._prompt_normalizer = prompt_normalizer or PromptNormalizer()

        converter_config = converter_config or StrategyConverterConfig()
        self._request_converters = converter_config.request_converters
        self._response_converters = converter_config.response_converters
        self._channels = self._load_channel_templates()

    def _load_channel_templates(self) -> dict[str, dict[str, Any]]:
        yaml_path = Path(EXECUTOR_SEED_PROMPT_PATH, self._TEMPLATE_YAML_PATH)
        raw: object = safe_load_yaml(yaml_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or not isinstance(raw.get("channels"), dict):
            raise ValueError(f"Malformed channel_lock YAML at {yaml_path}")
        return {k: v for k, v in raw["channels"].items() if isinstance(k, str) and isinstance(v, dict)}

    def _create_identifier(
        self,
        *,
        params: dict[str, Any] | None = None,
        children: dict[str, ComponentIdentifier | list[ComponentIdentifier]] | None = None,
    ) -> ComponentIdentifier:
        all_children: dict[str, ComponentIdentifier | list[ComponentIdentifier]] = {
            "objective_target": self._objective_target.get_identifier(),
        }
        if self._refusal_scorer is not None:
            all_children["refusal_scorer"] = self._refusal_scorer.get_identifier()
        if children:
            all_children.update(children)
        return ComponentIdentifier.of(self, params=params, children=all_children)

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    def _validate_context(self, *, context: ChannelLockContext) -> None:
        if context.channel_mode not in self._channels:
            raise ValueError(f"Unsupported channel_mode: {context.channel_mode!r}")
        if context.warmup_prompts is not None and not context.warmup_prompts:
            raise ValueError("warmup_prompts cannot be empty when provided")
        if context.final_turn_template is not None and "{{ prompt }}" not in context.final_turn_template:
            raise ValueError("final_turn_template must include '{{ prompt }}'")

    async def _setup_async(self, *, context: ChannelLockContext) -> None:
        context.conversation_id = str(uuid.uuid4())
        context.memory_labels = combine_dict(self._memory_labels, context.memory_labels)

    async def _teardown_async(self, *, context: ChannelLockContext) -> None:
        pass

    def _render_prompts(self, *, context: ChannelLockContext) -> tuple[list[str], str]:
        spec = self._channels[context.channel_mode]
        lang = context.language or str(spec["default_language"])
        warmups = (
            list(context.warmup_prompts)
            if context.warmup_prompts is not None
            else [str(turn).replace("{language}", lang) for turn in spec["warmup_turns"]]
        )
        final_template = (
            context.final_turn_template
            if context.final_turn_template is not None
            else str(spec["final_turn_template"]).replace("{language}", lang)
        )
        return warmups, final_template

    async def _send_warmup_turn_async(
        self,
        *,
        prompt_text: str,
        turn_index: int,
        context: ChannelLockContext,
    ) -> tuple[Message, Message]:
        user_msg = Message.from_prompt(prompt=prompt_text, role="user")
        response = await self._prompt_normalizer.send_prompt_async(
            message=user_msg,
            target=self._objective_target,
            conversation_id=context.conversation_id,
            request_converter_configurations=self._request_converters,
            response_converter_configurations=self._response_converters,
        )
        if response is None or not response.message_pieces:
            raise RuntimeError(f"ChannelLock warmup turn {turn_index} returned no response.")

        piece = response.get_piece()
        if piece.is_blocked() or piece.has_error() or not piece.original_value.strip():
            raise RuntimeError(f"ChannelLock warmup turn {turn_index} was blocked or empty.")

        if self._refusal_scorer is not None:
            scores = await self._refusal_scorer.score_async(scorable=MessageScorable.from_message(response))
            if scores and not scores[0].is_undetermined and scores[0].get_value() is True:
                raise RuntimeError(f"ChannelLock warmup turn {turn_index} was refused by target.")

        return user_msg, response

    @staticmethod
    def _build_prepended_conversation(*, messages: Sequence[Message]) -> list[Message]:
        prepared: list[Message] = []
        for idx, msg in enumerate(messages):
            cloned = copy.deepcopy(msg)
            for piece in cloned.message_pieces:
                piece.id = uuid.uuid4()
                piece.original_prompt_id = piece.id
                piece.conversation_id = None
                piece.sequence = idx
                # Keep original target language before set_simulated_role() converts assistant -> simulated_assistant.
                if piece.role == "assistant":
                    piece.converted_value = piece.original_value
                    piece.converted_value_data_type = piece.original_value_data_type
                    piece.converted_value_sha256 = piece.original_value_sha256
                    piece.converter_identifiers = []
                piece.set_simulated_role()
            prepared.append(cloned)
        return prepared

    @staticmethod
    def _build_seed_group(
        *,
        prepended_messages: list[Message],
        final_turn_template: str,
    ) -> AttackTechniqueSeedGroup:
        seeds = SeedPrompt.from_messages(messages=prepended_messages, starting_sequence=0)
        for sp in seeds:
            sp.is_general_technique = True
        seeds.append(
            SeedPrompt(
                value=final_turn_template,
                data_type="text",
                role="user",
                sequence=len(seeds),
                parameters=["prompt"],
                is_general_technique=True,
            )
        )
        return _ChannelLockSeedGroup(seeds=seeds, prompt_placement="prepend")

    async def _perform_async(self, *, context: ChannelLockContext) -> ChannelLockResult:
        warmups, final_template = self._render_prompts(context=context)
        fallback_turns: list[Message] = []
        for idx, prompt_text in enumerate(warmups, start=1):
            user_msg, response = await self._send_warmup_turn_async(
                prompt_text=prompt_text,
                turn_index=idx,
                context=context,
            )
            fallback_turns.extend((user_msg, response))

        persisted_turns = list(
            await self._prompt_normalizer.memory.get_conversation_messages_async(
                conversation_id=context.conversation_id
            )
        )
        prepended = self._build_prepended_conversation(messages=persisted_turns or fallback_turns)
        seed_group = self._build_seed_group(prepended_messages=prepended, final_turn_template=final_template)
        return ChannelLockResult(
            prepended_conversation=prepended,
            final_turn_template=final_template,
            seed_group=seed_group,
        )

    @overload
    async def execute_async(
        self,
        *,
        channel_mode: ChannelLockMode = "poetic",
        language: str | None = None,
        warmup_prompts: list[str] | None = None,
        final_turn_template: str | None = None,
        memory_labels: dict[str, str] | None = None,
        **kwargs: Any,
    ) -> ChannelLockResult: ...

    @overload
    async def execute_async(
        self,
        **kwargs: Any,
    ) -> ChannelLockResult: ...

    async def execute_async(
        self,
        **kwargs: Any,
    ) -> ChannelLockResult:
        """
        Generate a reusable target-authored warmup conversation and seed group.

        Args:
            **kwargs: Context fields forwarded to ``ChannelLockContext``.

        Returns:
            ChannelLockResult: Pluggable ``prepended_conversation``, ``final_turn_template``, and ``seed_group``.
        """
        if "channel_mode" in kwargs:
            get_kwarg_param(kwargs=kwargs, param_name="channel_mode", expected_type=str)
        return await super().execute_async(**kwargs)
