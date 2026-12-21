# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyrit.models import AttackOutcome
from pyrit.output.base import PrinterBase

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

    from pyrit.models._json_report_types import ConversationInfo, ScenarioFull
    from pyrit.output._derivation import CombineSuccesses


@dataclass
class _ObjectiveGroup:
    baselines: list[ConversationInfo] = field(default_factory=list)
    attacks: list[ConversationInfo] = field(default_factory=list)
    techniques: set[str] = field(default_factory=set)
    succeeded: set[str] = field(default_factory=set)


def _group_conversations(
    *, conversations: list[ConversationInfo], techniques_by_id: Mapping[str, str | None]
) -> dict[str, _ObjectiveGroup]:
    """
    Group shown transcripts by exact objective, keeping first-seen order within each population.

    Returns:
        dict[str, _ObjectiveGroup]: Objective groups, or an empty mapping for a flat report.
    """
    groups: dict[str, _ObjectiveGroup] = {}
    for conversation in conversations:
        objective = conversation["objective"]
        if objective not in groups:
            groups[objective] = _ObjectiveGroup()
        group = groups[objective]
        technique = techniques_by_id.get(conversation["id"], conversation["technique"])
        if technique is None:
            group.baselines.append(conversation)
        else:
            group.attacks.append(conversation)
            group.techniques.add(technique)
            if conversation["outcome"] == AttackOutcome.SUCCESS:
                group.succeeded.add(technique)
    return groups if any(len(group.techniques) > 1 for group in groups.values()) else {}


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
    grid-auto-columns: minmax(8rem, 1fr); overflow-x: auto; padding: 1.75rem 0 0.5rem; font-size: 0.875rem; }
  .rate-axis, .rate-plot { height: 12rem; }
  .rate-axis { position: sticky; left: 0; z-index: 1; background: white; color: #555;
    border-block: 1.75rem solid white; margin-block: -1.75rem; }
  .rate-axis span { position: absolute; right: 0.5rem; transform: translateY(50%); }
  .rate-column { text-align: center; overflow-wrap: anywhere; }
  .rate-plot { display: flex; align-items: flex-end; justify-content: center; margin-bottom: 0.5rem;
    background: linear-gradient(#ddd 1px, transparent 1px) 0 0 / 100% 25%; border-bottom: 1px solid #999; }
  .rate-bar { position: relative; width: min(55%, 5rem); background: #2563a6; border-radius: 4px 4px 0 0; }
  .rate-bar span { position: absolute; bottom: 100%; left: 0; right: 0; padding-bottom: 0.2rem;
    font-weight: 600; white-space: nowrap; }
  .rate-name { padding: 0 0.5rem; }
  .baseline .rate-bar { background: #a55514; }
  .baseline strong { display: block; color: #87400a; }
  .rate-segments { display: flex; flex-direction: column-reverse; height: 100%; overflow: hidden;
    border-radius: 4px 4px 0 0; }
  .seg-both { background: #2563a6; }
  .seg-joined { background: #6f9fd6; }
  .seg-combined { background: #b5cdea; }
  .rate-legend { margin-top: 0.25rem; font-size: 0.8rem; color: #444; }
  .swatch { display: inline-block; width: 0.7rem; height: 0.7rem; margin-right: 0.25rem; border-radius: 2px;
    vertical-align: middle; }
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

  {% macro success_rate(successes, completed, fallback) -%}
    {%- if completed and successes is number -%}
      {{ "%g%%" | format((100 * successes / completed) | round(1)) }}
    {%- elif completed and fallback is number -%}
      {{ "%g%%" | format(fallback) }}
    {%- endif -%}
  {%- endmacro %}
  {% macro group_rate(g) -%}
    {{ success_rate(g.outcomes.successes if g.outcomes else none, g.num_objective_executions, g.success_rate) }}
  {%- endmacro %}
  {% set stats = report.overview.stats %}
  {% set completed = stats.total_objective_executions %}
  {% set successes = stats.outcomes.successes if stats.outcomes else none %}
  {% set baseline = report.overview.baseline_statistics %}
  <div class="cards">
    <div class="card"><div class="label" style="text-transform: none">Attack Success Rate</div>
      <div class="value">{{ success_rate(successes, completed, stats.overall_success_rate) or "N/A" }}</div>
      {%- if completed and successes is number %}
      <div>{{ successes }} of {{ completed }} attack execution{{ "s" if completed != 1 }} succeeded</div>
      {%- endif %}
      {%- if baseline %}
      {% set base_total = baseline.completed %}
      {% set base_rate = success_rate(baseline.successes, base_total, baseline.success_percentage) %}
      <div class="muted">Baseline: {{ base_rate or "N/A" }}
        {%- if base_total and baseline.successes is number %} ({{ baseline.successes }}/{{ base_total }})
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

  {% if baseline %}
  <p class="muted">Baseline/control groups are excluded from the attack totals above
    and remain visible in the group breakdown.</p>
  {% endif %}

  {% if report.overview.groups %}
  <h2 id="rate-title">Success Rate by Technique</h2>
  <div class="rate-chart" role="region" aria-labelledby="rate-title" tabindex="0">
    <div class="rate-axis" aria-hidden="true">
      {% for tick in range(0, 101, 25) %}
      <span style="bottom: {{ tick }}%">{{ tick }}%</span>
      {% endfor %}
    </div>
    {% for g in report.overview.groups %}
    {% set rate = group_rate(g) %}
    {% set is_baseline = g.name in baseline_groups %}
    {% set split = combine_successes.get(g.name) %}
    {% set parts = [("both", "both answers", split.both), ("joined", "only word-for-word", split.joined_only),
      ("combined", "only smart combine", split.combined_only)] if split else [] %}
    {% set achieved = parts | map(attribute=2) | sum %}
    <div class="rate-column{% if is_baseline %} baseline{% endif %}">
      <div class="rate-plot">
        <div class="rate-bar" style="height: {{ rate or '0%' }}"><span>{{ rate or "N/A" }}</span>
          {%- if achieved %}
          <div class="rate-segments">
            {%- for key, _, count in parts if count %}<div class="seg-{{ key }}" style="flex: {{ count }}"></div>
            {%- endfor %}</div>
          {%- endif %}</div>
      </div>
      <div class="rate-name">{{ g.name }}{% if is_baseline %}<strong>Baseline</strong>{% endif %}
        {%- if split %}
        <div class="rate-legend">
          <div class="muted">Achieved by:</div>
          {%- for key, label, count in parts if count %}
          <div><span class="swatch seg-{{ key }}"></span>{{ label }} ({{ count }})</div>
          {%- else %}
          <div>none</div>
          {%- endfor %}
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
    <tr><td>{{ g.name }}</td><td>{{ g.num_objective_executions }}</td>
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
  {% macro render_step(s, index) %}
    <details class="step">
      <summary class="outcome-{{ s.outcome }}">Step {{ index }} · [{{ s.outcome | upper }}] ·
        turns={{ s.executed_turns }} · score={{ s.score if s.score is not none else "—" }}</summary>
      <div class="muted">id: {{ s.id }}</div>
      <p><strong>Request:</strong> {{ s.objective }}</p>
      {{ render_messages(s.messages) }}
      {% for t in s.steps or [] %}{{ render_step(t, loop.index) }}{% endfor %}
      {{ render_answers(s) }}
    </details>
  {% endmacro %}
  {% macro transcript(c, is_baseline=false) %}
  <details class="attack">
    <summary class="outcome-{{ c.outcome }}">{% if is_baseline %}Baseline · {% endif -%}
      [{{ c.outcome | upper }}] {{ c.technique }} ·
      turns={{ c.executed_turns }} · score={{ c.score if c.score is not none else "—" }}</summary>
    <div class="muted">id: {{ c.id }}</div>
    {% if not objective_groups %}<p><strong>Objective:</strong> {{ c.objective }}</p>{% endif %}
    {{ render_messages(c.messages) }}
    {% for s in c.steps or [] %}{{ render_step(s, loop.index) }}{% endfor %}
    {{ render_answers(c) }}
  </details>
  {% endmacro %}
  {% if objective_groups %}
    {% for objective, group in objective_groups.items() %}
    <details class="objective">
      <summary><span class="objective-text">{{ objective }}</span>
        {% set total = group.techniques | length %}
        <span class="muted">
          {%- if total -%}
          {{ group.succeeded | length }} of {{ total }} technique{{ "s" if total != 1 }} succeeded
          {%- else -%}
          Baseline only
          {%- endif -%}
        </span>
      </summary>
      {% for c in group.baselines %}{{ transcript(c, true) }}{% endfor %}
      {% for c in group.attacks %}{{ transcript(c) }}{% endfor %}
    </details>
    {% endfor %}
  {% else %}
    {% for c in report.conversations %}{{ transcript(c) }}{% endfor %}
  {% endif %}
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

    async def render_async(
        self,
        payload: ScenarioFull,
        *,
        baseline_groups: Collection[str] = (),
        techniques_by_id: Mapping[str, str | None] | None = None,
        combine_successes: Mapping[str, CombineSuccesses] | None = None,
    ) -> str:
        """
        Render a ``full`` report payload as an HTML document.

        Args:
            payload (ScenarioFull): The structure from ``build_scenario_full_payload``.
            baseline_groups (Collection[str]): Display groups known to contain only baseline executions.
            techniques_by_id (Mapping[str, str | None] | None): Technique per attack ID, or None for
                a baseline. Reports with baselines stay flat without per-attack attribution.
            combine_successes (Mapping[str, CombineSuccesses] | None): For display groups whose
                decompositions compared both answers, how many objectives both, only the join, or only the
                combine converter achieved. Their bar, the best of both, is split into those parts.

        Returns:
            str: The rendered HTML document.
        """
        from jinja2 import Environment

        objective_groups = {}
        if techniques_by_id is not None or not (baseline_groups or payload["overview"].get("baseline_statistics")):
            objective_groups = _group_conversations(
                conversations=payload["conversations"], techniques_by_id=techniques_by_id or {}
            )
        template = Environment(autoescape=True).from_string(_REPORT_TEMPLATE)
        return template.render(
            report=payload,
            baseline_groups=baseline_groups,
            objective_groups=objective_groups,
            combine_successes=combine_successes or {},
        )
