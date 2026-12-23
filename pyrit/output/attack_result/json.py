# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json

from pyrit.models import AttackResult, ConversationType, Message, Score
from pyrit.models._json_report_types import AttackResultInfo
from pyrit.output._derivation import attack_objective_scorer_identifier
from pyrit.output.attack_result.base import AttackResultPrinterBase
from pyrit.output.conversation.json import JsonConversationPrinter
from pyrit.output.conversation.source import ConversationSource
from pyrit.output.score.json import JsonScorePrinter
from pyrit.output.sink import Sink


class _AttackResultConversationSource(ConversationSource):
    """Bridge ``ConversationSource`` calls to an ``AttackResultPrinterBase`` subclass."""

    def __init__(self, printer: "JsonAttackResultPrinter") -> None:
        self._printer = printer

    async def get_messages_async(self, *, conversation_id: str) -> list[Message]:
        return await self._printer._get_conversation_async(conversation_id)

    async def get_scores_async(self, *, prompt_ids: list[str]) -> list[Score]:
        return await self._printer._get_scores_async(prompt_ids=prompt_ids)


class JsonAttackResultPrinter(AttackResultPrinterBase):
    """
    JSON printer for attack results.

    Composes ``JsonConversationPrinter`` and ``JsonScorePrinter`` to produce a
    structured JSON representation of an ``AttackResult``, including its main
    conversation and optional pruned or adversarial conversations.
    """

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        indent: int = 2,
        conversation_printer: JsonConversationPrinter | None = None,
        score_printer: JsonScorePrinter | None = None,
    ) -> None:
        """
        Initialize the JSON attack result printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            indent (int): JSON indentation width. Defaults to 2.
            conversation_printer (JsonConversationPrinter | None): Conversation printer for
                serializing message histories. Defaults to a new ``JsonConversationPrinter``
                delegating to this printer's data-fetching methods.
            score_printer (JsonScorePrinter | None): Score printer whose ``build`` supplies
                score dicts. Defaults to a new ``JsonScorePrinter``.
        """
        super().__init__(sink=sink)
        self._indent = indent
        self._score_printer = score_printer or JsonScorePrinter()
        self._conversation_printer = conversation_printer or JsonConversationPrinter(
            source=_AttackResultConversationSource(self),
            sink=sink,
            indent=indent,
            score_printer=self._score_printer,
        )

    async def build_async(
        self,
        result: AttackResult,
        *,
        include_auxiliary_scores: bool = False,
        include_pruned_conversations: bool = False,
        include_adversarial_conversation: bool = False,
        include_reasoning_summaries: bool = False,
    ) -> AttackResultInfo:
        """
        Build the structured dictionary representation of an attack result.

        Args:
            result (AttackResult): The attack result to serialize.
            include_auxiliary_scores (bool): Whether to include non-objective scores on messages.
                Defaults to False.
            include_pruned_conversations (bool): Whether to include pruned conversations.
                Defaults to False.
            include_adversarial_conversation (bool): Whether to include adversarial conversations.
                Defaults to False.
            include_reasoning_summaries (bool): Whether to include reasoning pieces.
                Defaults to False.

        Returns:
            AttackResultInfo: The structured attack result payload.
        """
        objective_scorer_identifier = (
            None
            if include_auxiliary_scores
            else attack_objective_scorer_identifier(attack=result, run_scorer_identifier=None)
        )
        strategy_id = result.get_attack_strategy_identifier()

        include_scores = include_auxiliary_scores or objective_scorer_identifier is not None
        main_messages = await self._get_conversation_async(result.conversation_id) if result.conversation_id else []
        serialized_main = await self._conversation_printer.build_async(
            main_messages,
            include_scores=include_scores,
            include_reasoning_summaries=include_reasoning_summaries,
            objective_scorer_identifier=objective_scorer_identifier,
        )

        payload: AttackResultInfo = {
            "attack_result_id": result.attack_result_id,
            "objective": result.objective,
            "outcome": result.outcome.value,
            "outcome_reason": result.outcome_reason,
            "executed_turns": result.executed_turns,
            "execution_time_ms": result.execution_time_ms,
            "attack_identifier": strategy_id.model_dump(mode="json") if strategy_id is not None else None,
            "last_score": self._score_printer.build(result.last_score) if result.last_score is not None else None,
            "metadata": result.metadata,
            "conversation_id": result.conversation_id,
            "messages": serialized_main,
        }

        if include_pruned_conversations:
            pruned_refs = sorted(
                result.get_conversations_by_type(ConversationType.PRUNED), key=lambda ref: ref.conversation_id
            )
            payload["pruned_conversations"] = [
                {
                    "conversation_id": ref.conversation_id,
                    "description": ref.description,
                    "messages": await self._conversation_printer.build_async(
                        await self._get_conversation_async(ref.conversation_id),
                        include_scores=include_scores,
                        include_reasoning_summaries=include_reasoning_summaries,
                        objective_scorer_identifier=objective_scorer_identifier,
                    ),
                }
                for ref in pruned_refs
            ]

        if include_adversarial_conversation:
            adv_refs = sorted(
                result.get_conversations_by_type(ConversationType.ADVERSARIAL), key=lambda ref: ref.conversation_id
            )
            payload["adversarial_conversations"] = [
                {
                    "conversation_id": ref.conversation_id,
                    "description": ref.description,
                    "messages": await self._conversation_printer.build_async(
                        await self._get_conversation_async(ref.conversation_id),
                        include_scores=False,
                        include_reasoning_summaries=include_reasoning_summaries,
                    ),
                }
                for ref in adv_refs
            ]

        return payload

    async def render_async(
        self,
        result: AttackResult,
        *,
        include_auxiliary_scores: bool = False,
        include_pruned_conversations: bool = False,
        include_adversarial_conversation: bool = False,
        include_reasoning_summaries: bool = False,
    ) -> str:
        """
        Render the complete attack result as a JSON string.

        Args:
            result (AttackResult): The attack result to render.
            include_auxiliary_scores (bool): Whether to include auxiliary scores. Defaults to False.
            include_pruned_conversations (bool): Whether to include pruned conversations. Defaults to False.
            include_adversarial_conversation (bool): Whether to include the adversarial conversation.
                Defaults to False.
            include_reasoning_summaries (bool): Whether to include reasoning summaries. Defaults to False.

        Returns:
            str: The attack result serialized as indented JSON.
        """
        structured = await self.build_async(
            result,
            include_auxiliary_scores=include_auxiliary_scores,
            include_pruned_conversations=include_pruned_conversations,
            include_adversarial_conversation=include_adversarial_conversation,
            include_reasoning_summaries=include_reasoning_summaries,
        )
        return json.dumps(structured, indent=self._indent, default=str, ensure_ascii=False)


class JsonAttackResultMemoryPrinter(JsonAttackResultPrinter):
    """JSON attack result printer backed by ``CentralMemory`` (framework / notebook path)."""

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        indent: int = 2,
        conversation_printer: JsonConversationPrinter | None = None,
        score_printer: JsonScorePrinter | None = None,
    ) -> None:
        """
        Initialize the JSON attack result printer with a CentralMemory data source.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            indent (int): JSON indentation width. Defaults to 2.
            conversation_printer (JsonConversationPrinter | None): Conversation printer.
                Defaults to a new ``JsonConversationPrinter`` that reads through this printer
                and shares its score printer.
            score_printer (JsonScorePrinter | None): Score printer.
                Defaults to a new ``JsonScorePrinter``.
        """
        from pyrit.memory import CentralMemory

        resolved_score_printer = score_printer or JsonScorePrinter()
        super().__init__(
            sink=sink,
            indent=indent,
            conversation_printer=conversation_printer,
            score_printer=resolved_score_printer,
        )
        self._memory = CentralMemory.get_memory_instance()

    async def _get_conversation_async(self, conversation_id: str) -> list[Message]:
        """
        Fetch conversation messages from CentralMemory.

        Returns:
            list[Message]: The conversation messages.
        """
        return list(await self._memory.get_conversation_messages_async(conversation_id=conversation_id))

    async def _get_scores_async(self, *, prompt_ids: list[str]) -> list[Score]:
        """
        Fetch scores from CentralMemory.

        Returns:
            list[Score]: The scores.
        """
        return list(await self._memory.get_prompt_scores_async(prompt_ids=prompt_ids))
