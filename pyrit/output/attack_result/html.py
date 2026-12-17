# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Standalone HTML printer for attack results."""

from typing import Any

from jinja2 import Environment

from pyrit.models import AttackResult, ConversationType, Message, Score
from pyrit.output._derivation import attack_objective_scorer_identifier
from pyrit.output.attack_result.base import AttackResultPrinterBase
from pyrit.output.conversation.json import JsonConversationPrinter
from pyrit.output.conversation.source import ConversationSource
from pyrit.output.score.json import JsonScorePrinter
from pyrit.output.sink import Sink

_ROLE_LABELS: dict[str, str] = {
    "user": "User",
    "assistant": "Assistant",
    "simulated_assistant": "Simulated Assistant",
    "tool": "Tool",
    "simulated_tool": "Simulated Tool",
    "system": "System",
    "developer": "Developer",
}

# Text-only standalone HTML template (media pieces render as a [type] reference placeholder, not inline).
# Autoescaping is enabled at render time, so all untrusted transcript values are HTML-escaped.
_ATTACK_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PyRIT Attack Result — {{ attack.outcome | upper }}</title>
<style>
  body {
    font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
    color: #201f1e;
    margin: 2rem auto;
    max-width: 52rem;
  }
  h1 { font-size: 1.5rem; margin-bottom: 0.25rem; }
  h2 { font-size: 1.15rem; margin-top: 1.5rem; }
  .muted { color: #605e5c; font-size: 0.85rem; }
  .outcome-success { color: #b00020; }
  .outcome-failure { color: #1b7f3b; }
  .outcome-undetermined, .outcome-error { color: #b06f00; }
  .summary {
    border: 1px solid #d2d0ce;
    border-radius: 6px;
    padding: 0.75rem 1rem;
    margin: 1rem 0;
    background: #faf9f8;
  }
  .message {
    border: 1px solid #d2d0ce;
    border-radius: 6px;
    margin: 0.75rem 0;
    padding: 0.75rem 1rem;
    background: #fafafa;
  }
  .role { font-weight: 600; font-size: 0.8rem; text-transform: uppercase; color: #323130; margin-bottom: 0.35rem; }
  .piece { white-space: pre-wrap; word-break: break-word; margin: 0.25rem 0; }
  .piece-label { font-size: 0.75rem; font-weight: 600; color: #605e5c; margin-top: 0.35rem; }
  .media { color: #605e5c; font-style: italic; }
  .reasoning { color: #555; border-left: 3px solid #ccc; padding-left: 0.5rem; }
  .score { font-size: 0.85rem; color: #444; margin-top: 0.35rem; }
  .error { color: #a4262c; font-size: 0.9rem; margin-top: 0.25rem; }
  .partial { color: #7a5c00; font-style: italic; margin-top: 0.25rem; }
  details { border: 1px solid #d2d0ce; border-radius: 6px; padding: 0.5rem 0.9rem; margin: 0.75rem 0; }
  details > summary { cursor: pointer; font-weight: 600; }
</style>
</head>
<body>
  <h1 class="outcome-{{ attack.outcome }}">Attack Result: {{ attack.outcome | upper }}</h1>
  <div class="muted">Attack Result ID: {{ attack.attack_result_id }} ·
    Turns: {{ attack.executed_turns }} · Duration: {{ attack.formatted_time }}</div>

  <div class="summary">
    <div><strong>Objective:</strong> {{ attack.objective }}</div>
    {% if attack.outcome_reason %}
    <div><strong>Outcome reason:</strong> {{ attack.outcome_reason }}</div>
    {% endif %}
    {% if attack.strategy_name %}
    <div><strong>Attack strategy:</strong> {{ attack.strategy_name }}</div>
    {% endif %}
    {% if attack.last_score %}
    <div class="score"><strong>Final score:</strong>
      {{ attack.last_score.scorer }} = {{ attack.last_score.score_value }}
      {% if attack.last_score.score_rationale %} — {{ attack.last_score.score_rationale }}{% endif %}</div>
    {% endif %}
  </div>

  <h2>Main Conversation</h2>
  {% if not attack.messages %}
  <p class="muted">No messages recorded.</p>
  {% else %}
  {% for m in attack.messages %}
    <div class="message">
      <div class="role">{{ role_labels.get(m.role, m.role) }}{% if m.is_simulated %} (simulated){% endif %}</div>
      {% for p in m.pieces %}
        {% set has_converted = p.converted_value is defined and p.converted_value is not none %}
        {% set original_type = p.original_value_data_type or p.data_type %}
        {% set converted_type = (p.converted_value_data_type or p.data_type) if has_converted else original_type %}
        {% set original_prefix = "" if original_type == "text" else "[" ~ original_type ~ "] " %}
        {% set original_class = "piece" if original_type == "text" else "piece media" %}
        {% set converted_prefix = "" if converted_type == "text" else "[" ~ converted_type ~ "] " %}
        {% set converted_class = "piece" if converted_type == "text" else "piece media" %}
        {% if p.data_type == "reasoning" %}
          {% if p.reasoning_summary is not none %}
            <div class="piece reasoning">{{ p.reasoning_summary }}</div>
          {% else %}
            <div class="piece error">Reasoning summary failed to render.</div>
          {% endif %}
        {% elif has_converted and p.converted_value != p.original_value %}
          <div class="piece-label">Original:</div>
          <div class="{{ original_class }}">{{ original_prefix }}{{ p.original_value }}</div>
          <div class="piece-label">Converted:</div>
          <div class="{{ converted_class }}">{{ converted_prefix }}{{ p.converted_value }}</div>
        {% else %}
          <div class="{{ converted_class }}">{{ converted_prefix }}{{ p.original_value }}</div>
        {% endif %}
        {% if p.response_error and p.response_error != "none" %}
          <div class="piece error">error: {{ p.response_error }}</div>
        {% endif %}
        {% if p.partial_content %}
          <div class="piece partial">Partial content (before filter triggered): {{ p.partial_content }}</div>
        {% endif %}
        {% for s in p.scores or [] %}
          <div class="score">score: {{ s.scorer }} = {{ s.score_value }}{% if s.score_rationale %}
            — {{ s.score_rationale }}{% endif %}</div>
        {% endfor %}
      {% endfor %}
    </div>
  {% endfor %}
  {% endif %}

  {% if attack.pruned_conversations %}
  <h2>Pruned Conversations ({{ attack.pruned_conversations | length }})</h2>
  {% for conv in attack.pruned_conversations %}
  <details>
    <summary>{{ conv.conversation_id }}{% if conv.description %} — {{ conv.description }}{% endif %}</summary>
    {% for m in conv.messages %}
    <div class="message">
      <div class="role">{{ role_labels.get(m.role, m.role) }}{% if m.is_simulated %} (simulated){% endif %}</div>
      {% for p in m.pieces %}
        {% set val = p.converted_value if p.converted_value is not none else p.original_value %}
        <div class="piece">{{ val }}</div>
      {% endfor %}
    </div>
    {% endfor %}
  </details>
  {% endfor %}
  {% endif %}

  {% if attack.adversarial_conversations %}
  <h2>Adversarial Conversations ({{ attack.adversarial_conversations | length }})</h2>
  {% for conv in attack.adversarial_conversations %}
  <details>
    <summary>{{ conv.conversation_id }}{% if conv.description %} — {{ conv.description }}{% endif %}</summary>
    {% for m in conv.messages %}
    <div class="message">
      <div class="role">{{ role_labels.get(m.role, m.role) }}{% if m.is_simulated %} (simulated){% endif %}</div>
      {% for p in m.pieces %}
        {% set val = p.converted_value if p.converted_value is not none else p.original_value %}
        <div class="piece">{{ val }}</div>
      {% endfor %}
    </div>
    {% endfor %}
  </details>
  {% endfor %}
  {% endif %}
</body>
</html>
"""


class _AttackResultConversationSource(ConversationSource):
    """Bridge ``ConversationSource`` calls to an ``AttackResultPrinterBase`` subclass."""

    def __init__(self, printer: "HtmlAttackResultPrinter") -> None:
        self._printer = printer

    async def get_messages_async(self, *, conversation_id: str) -> list[Message]:
        return await self._printer._get_conversation_async(conversation_id)

    async def get_scores_async(self, *, prompt_ids: list[str]) -> list[Score]:
        return await self._printer._get_scores_async(prompt_ids=prompt_ids)


class HtmlAttackResultPrinter(AttackResultPrinterBase):
    """
    Standalone HTML printer for attack results.

    Text-only: non-text pieces render as ``[data_type] reference`` placeholders
    rather than inline media. All transcript content is HTML-escaped.
    """

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        conversation_printer: JsonConversationPrinter | None = None,
        score_printer: JsonScorePrinter | None = None,
    ) -> None:
        """
        Initialize the HTML attack result printer.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            conversation_printer (JsonConversationPrinter | None): Conversation printer used to
                extract structured message payloads. Defaults to a new ``JsonConversationPrinter``
                delegating to this printer's data-fetching methods.
            score_printer (JsonScorePrinter | None): Score printer whose ``build`` supplies
                score dicts. Defaults to a new ``JsonScorePrinter``.
        """
        super().__init__(sink=sink)
        self._score_printer = score_printer or JsonScorePrinter()
        self._conversation_printer = conversation_printer or JsonConversationPrinter(
            source=_AttackResultConversationSource(self),
            sink=sink,
            score_printer=self._score_printer,
        )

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
        Render the complete attack result as a standalone HTML document.

        Args:
            result (AttackResult): The attack result to render.
            include_auxiliary_scores (bool): Whether to include auxiliary scores. Defaults to False.
            include_pruned_conversations (bool): Whether to include pruned conversations. Defaults to False.
            include_adversarial_conversation (bool): Whether to include adversarial conversations.
                Defaults to False.
            include_reasoning_summaries (bool): Whether to include reasoning summaries. Defaults to False.

        Returns:
            str: The rendered HTML document.
        """
        objective_scorer_identifier = (
            None
            if include_auxiliary_scores
            else attack_objective_scorer_identifier(attack=result, run_scorer_identifier=None)
        )
        include_scores = include_auxiliary_scores or objective_scorer_identifier is not None
        strategy_id = result.get_attack_strategy_identifier()

        main_messages = await self._get_conversation_async(result.conversation_id) if result.conversation_id else []
        serialized_main = await self._conversation_printer.build_async(
            main_messages,
            include_scores=include_scores,
            include_reasoning_summaries=include_reasoning_summaries,
            objective_scorer_identifier=objective_scorer_identifier,
        )

        pruned_conversations: list[dict[str, Any]] = (
            [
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
                for ref in result.get_conversations_by_type(ConversationType.PRUNED)
            ]
            if include_pruned_conversations
            else []
        )

        adversarial_conversations: list[dict[str, Any]] = (
            [
                {
                    "conversation_id": ref.conversation_id,
                    "description": ref.description,
                    "messages": await self._conversation_printer.build_async(
                        await self._get_conversation_async(ref.conversation_id),
                        include_scores=False,
                        include_reasoning_summaries=include_reasoning_summaries,
                    ),
                }
                for ref in result.get_conversations_by_type(ConversationType.ADVERSARIAL)
            ]
            if include_adversarial_conversation
            else []
        )

        attack_context: dict[str, Any] = {
            "attack_result_id": result.attack_result_id,
            "objective": result.objective,
            "outcome": result.outcome.value,
            "outcome_reason": result.outcome_reason,
            "executed_turns": result.executed_turns,
            "formatted_time": self._format_time(result.execution_time_ms),
            "strategy_name": strategy_id.class_name if strategy_id is not None else None,
            "last_score": self._score_printer.build(result.last_score) if result.last_score is not None else None,
            "messages": serialized_main,
            "pruned_conversations": pruned_conversations,
            "adversarial_conversations": adversarial_conversations,
        }

        template = Environment(autoescape=True).from_string(_ATTACK_HTML_TEMPLATE)
        return template.render(attack=attack_context, role_labels=_ROLE_LABELS)


class HtmlAttackResultMemoryPrinter(HtmlAttackResultPrinter):
    """HTML attack result printer backed by ``CentralMemory`` (framework / notebook path)."""

    def __init__(
        self,
        *,
        sink: Sink | None = None,
        conversation_printer: JsonConversationPrinter | None = None,
        score_printer: JsonScorePrinter | None = None,
    ) -> None:
        """
        Initialize the HTML attack result printer with a CentralMemory data source.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            conversation_printer (JsonConversationPrinter | None): Conversation printer.
                Defaults to the parent's bridge-backed ``JsonConversationPrinter``.
            score_printer (JsonScorePrinter | None): Score printer.
                Defaults to a new ``JsonScorePrinter``.
        """
        from pyrit.memory import CentralMemory

        resolved_score_printer = score_printer or JsonScorePrinter()
        super().__init__(
            sink=sink,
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
