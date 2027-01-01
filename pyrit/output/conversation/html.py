# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from jinja2 import Environment

from pyrit.models import ComponentIdentifier, Message
from pyrit.output.conversation.base import ConversationPrinterBase
from pyrit.output.conversation.json import JsonConversationPrinter
from pyrit.output.conversation.source import ConversationSource, MemoryConversationSource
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
# Autoescaping is enabled at render time, so all transcript values (untrusted) are HTML-escaped.
_CONVERSATION_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{{ title }}</title>
<style>
  body {
    font-family: -apple-system, "Segoe UI", Roboto, sans-serif;
    color: #201f1e;
    margin: 2rem auto;
    max-width: 50rem;
  }
  h1 { font-size: 1.5rem; margin-bottom: 0.5rem; }
  .meta { color: #605e5c; font-size: 0.85rem; margin-bottom: 1rem; }
  .empty { color: #605e5c; font-style: italic; }
  .message {
    border: 1px solid #d2d0ce;
    border-radius: 6px;
    margin: 1rem 0;
    padding: 0.75rem 1rem;
    background: #fafafa;
  }
  .role { font-weight: 600; font-size: 0.85rem; text-transform: uppercase; color: #323130; margin-bottom: 0.35rem; }
  .piece { white-space: pre-wrap; word-break: break-word; margin: 0.25rem 0; }
  .piece-label { font-size: 0.75rem; font-weight: 600; color: #605e5c; margin-top: 0.35rem; }
  .media { color: #605e5c; font-style: italic; }
  .reasoning { color: #555; border-left: 3px solid #ccc; padding-left: 0.5rem; }
  .score { font-size: 0.85rem; color: #444; margin-top: 0.35rem; }
  .error { color: #a4262c; font-size: 0.9rem; margin-top: 0.25rem; }
  .partial { color: #7a5c00; font-style: italic; margin-top: 0.25rem; }
</style>
</head>
<body>
  <h1>{{ title }}</h1>
  <div class="meta">Messages: {{ messages | length }}</div>
  {% if not messages %}
  <p class="empty">No messages to display.</p>
  {% else %}
  {% for m in messages %}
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
          <div class="piece error">{{ reasoning_warning }}</div>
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
        {% set verdict = s.score_value if s.score_value is not none else "undetermined" %}
        <div class="score">score: {{ s.scorer }} = {{ verdict }}{% if s.score_rationale %}
          — {{ s.score_rationale }}{% endif %}</div>
      {% endfor %}
    {% endfor %}
  </div>
  {% endfor %}
  {% endif %}
</body>
</html>
"""


class HtmlConversationPrinter(ConversationPrinterBase):
    """
    Standalone HTML printer for conversation message histories.

    Text-only: non-text pieces (images, audio, video) render as ``[data_type] reference``
    placeholders rather than inline media. All transcript content is HTML-escaped.
    """

    def __init__(
        self,
        *,
        source: ConversationSource,
        sink: Sink | None = None,
        score_printer: JsonScorePrinter | None = None,
        title: str = "PyRIT Conversation",
    ) -> None:
        """
        Initialize the HTML conversation printer.

        Args:
            source (ConversationSource): Data source used to fetch inline scores.
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            score_printer (JsonScorePrinter | None): Score printer whose ``build`` supplies inline
                score dicts. Defaults to a new ``JsonScorePrinter``.
            title (str): Document title and heading. Defaults to "PyRIT Conversation".
        """
        super().__init__(sink=sink)
        self._source = source
        self._title = title
        self._json_printer = JsonConversationPrinter(source=source, score_printer=score_printer)

    async def render_async(
        self,
        messages: list[Message],
        *,
        include_scores: bool = False,
        include_reasoning_summaries: bool = False,
        objective_scorer_identifier: ComponentIdentifier | None = None,
    ) -> str:
        """
        Render a conversation as a standalone HTML document.

        Args:
            messages (list[Message]): The messages to render.
            include_scores (bool): Whether to attach inline scores. Defaults to False.
            include_reasoning_summaries (bool): Whether to include reasoning pieces. Defaults to False.
            objective_scorer_identifier (ComponentIdentifier | None): With ``include_scores``, attach only
                this scorer's score on each piece. Defaults to None (every score).

        Returns:
            str: The rendered HTML document.
        """
        structured = await self._json_printer.build_async(
            messages,
            include_scores=include_scores,
            include_reasoning_summaries=include_reasoning_summaries,
            objective_scorer_identifier=objective_scorer_identifier,
        )
        template = Environment(autoescape=True).from_string(_CONVERSATION_HTML_TEMPLATE)
        return template.render(
            title=self._title,
            messages=structured,
            role_labels=_ROLE_LABELS,
            reasoning_warning=self._REASONING_RENDER_WARNING,
        )


class HtmlConversationMemoryPrinter(HtmlConversationPrinter):
    """HTML conversation printer backed by ``CentralMemory`` (framework / notebook path)."""

    def __init__(self, *, sink: Sink | None = None, title: str = "PyRIT Conversation") -> None:
        """
        Initialize with a CentralMemory-backed source.

        Args:
            sink (Sink | None): Output sink. Defaults to StdoutSink().
            title (str): Document title and heading. Defaults to "PyRIT Conversation".
        """
        super().__init__(source=MemoryConversationSource(), sink=sink, title=title)
