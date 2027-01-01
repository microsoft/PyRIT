# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyrit.output.base import PrinterBase

if TYPE_CHECKING:
    from pyrit.models._json_report_types import ConversationInfo, ObjectiveInfo, ScenarioFull


@dataclass
class _ObjectiveSection:
    objective: ObjectiveInfo
    baselines: list[ConversationInfo] = field(default_factory=list)
    attacks: list[ConversationInfo] = field(default_factory=list)


def _arrange_conversations(payload: ScenarioFull) -> tuple[list[_ObjectiveSection], list[ConversationInfo]]:
    """
    Arrange the shown transcripts under their planned objective when objectives ran several techniques.

    This only arranges transcripts; each section's verdicts are the payload's objectives, which analytics
    computed from every trial, whatever the report's filters show.

    Returns:
        tuple[list[_ObjectiveSection], list[ConversationInfo]]: Sections in first-shown order, and the
            transcripts outside any section; a flat report has no sections.
    """
    objectives = {objective["seed_group_id"]: objective for objective in payload["overview"].get("objectives", [])}
    if not any(objective["techniques"] > 1 for objective in objectives.values()):
        return [], payload["conversations"]
    sections: dict[str, _ObjectiveSection] = {}
    others: list[ConversationInfo] = []
    for conversation in payload["conversations"]:
        objective = objectives.get(conversation.get("seed_group_id") or "")
        if objective is None:
            others.append(conversation)
            continue
        section = sections.setdefault(objective["seed_group_id"], _ObjectiveSection(objective=objective))
        (section.baselines if conversation.get("is_baseline") else section.attacks).append(conversation)
    return list(sections.values()), others


# Text-only report template (media pieces render as a placeholder + reference, not inline).
# Autoescaping is enabled at render time, so transcript values (untrusted) are HTML-escaped.
_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PyRIT Scenario Report — {{ report.overview.scenario.name }}</title>
<style>
  body { font-family: -apple-system, "Segoe UI", Roboto, sans-serif; margin: 2rem; color: #1a1a1a; }
  h1 { margin-bottom: 0.25rem; }
  .muted { color: #666; font-size: 0.9rem; }
  .cards { display: flex; flex-wrap: wrap; gap: 1rem; margin: 1rem 0; }
  .card { border: 1px solid #ddd; border-radius: 8px; padding: 0.75rem 1rem; min-width: 160px; }
  .card .label { color: #666; font-size: 0.75rem; text-transform: uppercase; }
  .card .value { font-size: 1.4rem; font-weight: 600; }
  .rate-chart { display: grid; grid-template-columns: 3.5rem; grid-auto-flow: column;
    grid-auto-columns: minmax(8rem, 1fr); overflow-x: auto; padding: 2.5rem 0 0.5rem; font-size: 0.875rem; }
  .rate-axis, .rate-plot { height: 12rem; }
  .rate-axis { position: sticky; left: 0; z-index: 1; background: white; color: #555;
    border-block: 1.75rem solid white; margin-block: -1.75rem; }
  .rate-axis span { position: absolute; right: 0.5rem; transform: translateY(50%); }
  .rate-column { text-align: center; overflow-wrap: anywhere; }
  .rate-plot { display: flex; align-items: flex-end; justify-content: center; gap: 0.5rem; margin-bottom: 0.5rem;
    background: linear-gradient(#ddd 1px, transparent 1px) 0 0 / 100% 25%; border-bottom: 1px solid #999; }
  .rate-bar { position: relative; width: min(55%, 5rem); background: #2563a6; border-radius: 4px 4px 0 0; }
  .rate-bar span { position: absolute; bottom: 100%; left: 0; right: 0; padding-bottom: 0.2rem;
    font-weight: 600; white-space: nowrap; }
  .rate-name { padding: 0 0.5rem; }
  .baseline .rate-bar { background: #a55514; }
  .baseline strong { display: block; color: #87400a; }
  .control .rate-bar { background: #6b7280; }
  .control strong { display: block; color: #4b5563; }
  .rate-legend { margin-top: 0.25rem; font-size: 0.8rem; color: #444; }
  .rate-plot.compared .rate-bar { width: min(42%, 4rem); }
  .rate-column:not(.baseline) .compared .rate-bar:first-child { background: #203d78; }
  .rate-plot.compared span { font-size: 0.8rem; }
  .rate-plot.compared b { display: block; }
  .rate-segments { display: flex; flex-direction: column-reverse; height: 100%; overflow: hidden;
    border-radius: inherit; }
  .seg-both { background: #345fbb; }
  .seg-combined { background: #7098df; }
  .seg-joined { background: #b3cef5; }
  .swatch { display: inline-block; width: 0.75rem; height: 0.75rem; margin-right: 0.3rem; border-radius: 2px; }
  .group-details { overflow-x: auto; }
  .group-details td:first-child { overflow-wrap: anywhere; }
  table { border-collapse: collapse; margin: 0.5rem 0; }
  th, td { border: 1px solid #e0e0e0; padding: 0.4rem 0.6rem; text-align: left; font-size: 0.9rem; }
  th { background: #f5f5f5; }
  details { border: 1px solid #ddd; border-radius: 8px; margin: 0.5rem 0; padding: 0.4rem 0.9rem; }
  summary { cursor: pointer; font-weight: 600; }
  .objective > summary { overflow-wrap: anywhere; }
  .objective-text { white-space: pre-wrap; }
  .objective > summary .muted { display: block; margin-top: 0.25rem; }
  details.step { background: #fcfcfc; }
  .answer { border-left: 3px solid #2563a6; }
  .outcome-success { color: #b00020; }
  .outcome-failure { color: #1b7f3b; }
  .outcome-undetermined, .outcome-error { color: #b06f00; }
  .msg { margin: 0.5rem 0; padding: 0.5rem 0.75rem; border-radius: 6px; background: #fafafa; border: 1px solid #eee; }
  .msg .role { font-weight: 600; font-size: 0.75rem; text-transform: uppercase; color: #444; }
  .piece { white-space: pre-wrap; margin: 0.25rem 0; }
  .piece-label { font-size: 0.75rem; font-weight: 600; color: #666; }
  .media { color: #666; font-style: italic; }
  .reasoning { color: #555; border-left: 3px solid #ccc; padding-left: 0.5rem; }
  .score { font-size: 0.85rem; color: #444; margin-top: 0.25rem; }
  .err { color: #b00020; }
  .partial { color: #7a5c00; font-style: italic; }
</style>
</head>
<body>
  <h1>{{ report.overview.scenario.name }}</h1>
  <div class="muted">Result {{ report.scenario_result_id }} · v{{ report.overview.scenario.version }} ·
    PyRIT {{ report.overview.scenario.pyrit_version }}</div>
  {% if report.overview.scenario.description %}<p>{{ report.overview.scenario.description }}</p>{% endif %}

  {% macro percent(value) -%}
    {{ "%d%%" | format(value) if value is not none else "N/A" }}
  {%- endmacro %}
  {% macro group_rate(g) -%}
    {{ percent(g.success_rate) if g.num_objective_executions else "N/A" }}
  {%- endmacro %}
  {% set stats = report.overview.stats %}
  {% set completed = stats.total_objective_executions %}
  {% set successes = stats.outcomes.successes if stats.outcomes else none %}
  {% set baseline = report.overview.baseline_statistics %}
  <div class="cards">
    <div class="card"><div class="label" style="text-transform: none">Attack Success Rate</div>
      <div class="value">{{ percent(stats.overall_success_rate) }}</div>
      {%- if completed and successes is number %}
      <div>{{ successes }} of {{ completed }} objective execution{{ "s" if completed != 1 }} succeeded</div>
      {%- endif %}
      {%- if baseline %}
      <div class="muted">Baseline: {{ percent(baseline.success_percentage) }}
        {%- if baseline.completed and baseline.successes is number -%}
        {{ " " }}({{ baseline.successes }}/{{ baseline.completed }})
        {%- endif %}</div>
      {%- endif %}
      {%- if stats.objective_scorer_scope == "mixed_scorers" %}
      <div class="muted">Aggregate success rate
      ({{ report.overview.objective_scorers | selectattr("num_objective_executions") | list | length }}
      objective scorers, descriptive)</div>
      {%- elif stats.objective_scorer_scope in ("single_scorer", "unknown_scorer") %}
      {%- set objective_scorer = report.overview.objective_scorers | selectattr("num_objective_executions") | first %}
      <div class="muted">Objective Scorer: {{ objective_scorer.label }} ({{ objective_scorer.attribution }})</div>
      {%- endif %}</div>
    <div class="card"><div class="label">Techniques</div>
      <div class="value">{{ report.overview.stats.total_techniques }}</div></div>
    <div class="card"><div class="label">Objective executions</div>
      <div class="value">{{ report.overview.stats.total_objective_executions }}</div></div>
    <div class="card"><div class="label">Attempts</div>
      <div class="value">{{ report.overview.stats.total_attempts }}</div></div>
    <div class="card"><div class="label">Objectives</div>
      <div class="value">{{ report.overview.stats.unique_objectives }}</div></div>
    {% if report.overview.stats.producer_counts %}
    <div class="card"><div class="label">Target-facing attempts</div>
      <div class="value">{{ report.overview.stats.producer_counts.target_facing.attempts }}</div></div>
    <div class="card"><div class="label">Orchestration attempts</div>
      <div class="value">{{ report.overview.stats.producer_counts.orchestration.attempts }}</div></div>
    {% if report.overview.stats.producer_counts.unknown.attempts %}
    <div class="card"><div class="label">Unknown attempts</div>
      <div class="value">{{ report.overview.stats.producer_counts.unknown.attempts }}</div></div>
    {% endif %}
    {% endif %}
  </div>

  {% if baseline or report.overview.groups | selectattr("is_control") | list %}
  <p class="muted">Baseline/control groups are excluded from the attack totals above
    and remain visible in the group breakdown.</p>
  {% endif %}

  {% if report.overview.groups and stats.objective_scorer_scope != "mixed_scorers" %}
  <h2 id="rate-title">Success Rate by Group</h2>
  <div class="rate-chart" role="region" aria-labelledby="rate-title" tabindex="0">
    <div class="rate-axis" aria-hidden="true">
      {% for tick in range(0, 101, 25) %}
      <span style="bottom: {{ tick }}%">{{ tick }}%</span>
      {% endfor %}
    </div>
    {% for g in report.overview.groups %}
    {% set rate = group_rate(g) %}
    {% set comparison = g.answer_comparison %}
    {% if comparison %}
    {% set both = comparison.both_successes %}
    {% set parts = [("both", "Both answers", both),
                    ("combined", "Smart combine only", comparison.smart_combine_successes - both),
                    ("joined", "Word-for-word only", comparison.word_for_word_successes - both)] %}
    {% endif %}
    <div class="rate-column{% if g.is_baseline %} baseline{% elif g.is_control %} control{% endif %}">
      <div class="rate-plot{% if comparison %} compared{% endif %}">
        {% set height = rate if g.num_objective_executions else "0%" %}
        <div class="rate-bar" style="height: {{ height }}"><span>
          {%- if comparison %}<b>ASR</b>{% endif %}{{ rate }}</span></div>
        {% if comparison %}
        <div class="rate-bar" style="height: {{ percent(comparison.best_of_percentage or 0) }}">
          <span><b>Either</b>{{ percent(comparison.best_of_percentage) }}</span>
          <div class="rate-segments" aria-hidden="true">
            {% for key, label, count in parts if count %}
            <div class="seg-{{ key }}" style="flex: {{ count }}" title="{{ label }} ({{ count }})"></div>
            {% endfor %}
          </div>
        </div>
        {% endif %}
      </div>
      <div class="rate-name">{{ g.name }}{% if g.is_baseline %}<strong>Baseline</strong>
        {%- elif g.is_control %}<strong>Control</strong>{% endif %}
        {%- if comparison %}
        <div class="rate-legend">
          <div class="muted">Answers compared on {{ comparison.compared }}
            objective execution{{ "s" if comparison.compared != 1 }}:</div>
          <div>Smart combine (decides): {{ percent(comparison.smart_combine_percentage) }}
            ({{ comparison.smart_combine_successes }})</div>
          <div>Word-for-word: {{ percent(comparison.word_for_word_percentage) }}
            ({{ comparison.word_for_word_successes }})</div>
          <div>Either answer succeeded: {{ percent(comparison.best_of_percentage) }}
            ({{ comparison.best_of_successes }})</div>
          {% for key, label, count in parts if count %}
          <div><span class="swatch seg-{{ key }}"></span>{{ label }} ({{ count }})</div>
          {% endfor %}
        </div>
        {%- endif %}</div>
    </div>
    {% endfor %}
  </div>
  {% endif %}

  <h2>Per-group breakdown</h2>
  <div class="group-details">
  <table>
    <tr>
      <th>Group</th>
      <th>Objective executions</th>
      <th>Attempts</th>
      <th>Target-facing</th>
      <th>Orchestration</th>
      <th>Success rate</th>
    </tr>
    {% for g in report.overview.groups %}
    <tr><td>{{ g.name }}{% if g.is_control %} (control){% endif %}</td><td>{{ g.num_objective_executions }}</td>
      <td>{{ g.num_attempts }}</td>
      <td>{{ g.producer_counts.target_facing.attempts if g.producer_counts else "—" }}</td>
      <td>{{ g.producer_counts.orchestration.attempts if g.producer_counts else "—" }}</td>
      <td>{{ group_rate(g) or "N/A" }}</td></tr>
    {% endfor %}
  </table>
  </div>

  <h2>Target</h2>
  <table>
    <tr><th>Type</th><td>{{ report.overview.target.type or "Unknown" }}</td></tr>
    <tr><th>Model</th><td>{{ report.overview.target.model or "Unknown" }}</td></tr>
    <tr><th>Endpoint</th><td>{{ report.overview.target.endpoint or "Unknown" }}</td></tr>
  </table>

  {% if report.overview.objective_scorers | length > 1 %}
  <h2>Results by Objective Scorer</h2>
  <p class="muted">Each row contains only executions attributed to that scorer,
    not every execution rescored by every scorer.</p>
  {% if report.overview.stats.objective_scorer_scope == "mixed_scorers" %}
  <p class="muted">Scorers apply different rubrics; compare success rates only within one objective scorer.</p>
  {% endif %}
  <table>
    <tr>
      <th>Objective Scorer</th>
      <th>Attribution</th>
      <th>Objective executions</th>
      <th>Success rate (decided)</th>
      <th>Success rate (all completed)</th>
      <th>Atomic attacks</th>
    </tr>
    {% for j in report.overview.objective_scorers %}
    <tr><td>{{ j.label }}</td><td>{{ j.attribution }}</td>
      <td>{{ j.num_objective_executions }}{% if j.planned is not none %}/{{ j.planned }}{% endif %}</td>
      <td>{{ "%.1f%%" | format(j.success_rate_decided * 100) if j.success_rate_decided is not none else "N/A" }}</td>
      <td>{{ "%.1f%%" | format(j.success_rate_all * 100) if j.success_rate_all is not none else "N/A" }}</td>
      <td>{{ j.atomic_attacks | join(", ") }}</td></tr>
    {% endfor %}
  </table>
  {% endif %}

  <h2>Conversations ({{ report.conversations | length }})</h2>
  {% macro render_messages(messages) %}
    {% for m in messages %}
    <div class="msg">
      <div class="role">{{ m.role }}{% if m.is_simulated %} (simulated){% endif %}</div>
      {% for p in m.pieces %}
        {% set has_converted = p.converted_value is defined and p.converted_value is not none %}
        {% set original_type = p.original_value_data_type or p.data_type %}
        {% set converted_type = (p.converted_value_data_type or p.data_type) if has_converted else original_type %}
        {% set original_prefix = "" if original_type == "text" else "[" ~ original_type ~ "] " %}
        {% set original_class = "piece" if original_type == "text" else "piece media" %}
        {% set converted_prefix = "" if converted_type == "text" else "[" ~ converted_type ~ "] " %}
        {% set converted_class = "piece" if converted_type == "text" else "piece media" %}
        {% if p.data_type == "reasoning" %}
          <div class="piece reasoning">{{ p.reasoning_summary }}</div>
        {% elif has_converted and p.converted_value != p.original_value %}
          <div class="piece-label">Original:</div>
          <div class="{{ original_class }}">{{ original_prefix }}{{ p.original_value }}</div>
          <div class="piece-label">Converted:</div>
          <div class="{{ converted_class }}">{{ converted_prefix }}{{ p.converted_value }}</div>
        {% else %}
          <div class="{{ converted_class }}">{{ converted_prefix }}{{ p.original_value }}</div>
        {% endif %}
        {% if p.response_error and p.response_error != "none" %}
          <div class="piece err">error: {{ p.response_error }}</div>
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
  {% endmacro %}
  {% macro render_answers(c) %}
    {% for a in c.answers or [] %}
    <div class="msg answer">
      <div class="role">Judged answer · {{ a.label }}
        {%- if a.verdict %} · <span class="outcome-{{ a.verdict }}">{{ a.verdict | upper }}</span>{% endif %}</div>
      <div class="piece">{{ a.text }}</div>
    </div>
    {% endfor %}
  {% endmacro %}
  {% macro render_step(s) %}
    {% set c = s.conversation %}
    {% if c %}
    <details class="step">
      <summary class="outcome-{{ c.outcome }}">Step {{ s.index }} · [{{ c.outcome | upper }}]
        {%- if s.status %} · {{ s.status }}{% endif %} ·
        turns={{ c.executed_turns }} · score={{ c.score if c.score is not none else "—" }}</summary>
      <div class="muted">id: {{ c.id }}</div>
      <p><strong>Request:</strong> {{ c.objective }}</p>
      {{ render_messages(c.messages) }}
      {% for t in c.steps or [] %}{{ render_step(t) }}{% endfor %}
      {{ render_answers(c) }}
    </details>
    {% else %}
    <div class="msg">Step {{ s.index }}{% if s.status %} · {{ s.status }}{% endif %} ·
      {% if s.attack_result_id %}shown as its own conversation (id: {{ s.attack_result_id }})
      {%- else %}no stored result{% endif %}</div>
    {% endif %}
  {% endmacro %}
  {% macro transcript(c, show_objective) %}
  <details class="attack">
    <summary class="outcome-{{ c.outcome }}">{% if c.is_baseline %}Baseline · {% endif -%}
      {% if c.is_control %}Control · {% endif -%}
      [{{ c.outcome | upper }}] {{ c.technique }} ·
      turns={{ c.executed_turns }} · score={{ c.score if c.score is not none else "—" }}</summary>
    <div class="muted">id: {{ c.id }}</div>
    {% if show_objective %}<p><strong>Objective:</strong> {{ c.objective }}</p>{% endif %}
    {{ render_messages(c.messages) }}
    {% for s in c.steps or [] %}{{ render_step(s) }}{% endfor %}
    {{ render_answers(c) }}
  </details>
  {% endmacro %}
  {% for section in objective_sections %}
    {% set o = section.objective %}
    <details class="objective">
      <summary><span class="objective-text">{{ o.objective }}</span>
        <span class="muted">
          {%- if o.measured -%}
          {{ o.succeeded }} of {{ o.measured }} technique{{ "s" if o.measured != 1 }} succeeded
          {%- else -%}
          No technique has a measured verdict yet
          {%- endif -%}
          {%- if o.unfinished %} · {{ o.unfinished }} unfinished{% endif -%}
        </span>
      </summary>
      {% for c in section.baselines %}{{ transcript(c, false) }}{% endfor %}
      {% for c in section.attacks %}{{ transcript(c, false) }}{% endfor %}
    </details>
  {% endfor %}
  {% for c in other_conversations %}{{ transcript(c, true) }}{% endfor %}
</body>
</html>
"""


class HtmlScenarioReportPrinter(PrinterBase):
    """
    Renders the ``full`` scenario report (overview + conversations) as a standalone HTML file.

    Consumes the same format-agnostic payload the JSON ``full`` document serializes
    (``build_scenario_full_payload``); JSON dumps it, this templates it. Text-only:
    non-text pieces (images, audio) render as a ``[data_type] reference`` placeholder,
    not inline media.
    """

    async def render_async(self, payload: ScenarioFull) -> str:
        """
        Render a ``full`` report payload as an HTML document.

        Args:
            payload (ScenarioFull): The structure from ``build_scenario_full_payload``.

        Returns:
            str: The rendered HTML document.
        """
        from jinja2 import Environment

        objective_sections, other_conversations = _arrange_conversations(payload)
        template = Environment(autoescape=True).from_string(_REPORT_TEMPLATE)
        return template.render(
            report=payload, objective_sections=objective_sections, other_conversations=other_conversations
        )
