# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from typing import TYPE_CHECKING

from pyrit.output.base import PrinterBase

if TYPE_CHECKING:
    from pyrit.models._json_report_types import ScenarioFull

# Text-only report template (media pieces render as a placeholder + reference, not inline).
# Autoescaping is enabled at render time, so transcript values (untrusted) are HTML-escaped.
_REPORT_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>PyRIT Scenario Report — {{ report.overview.scenario.name }}</title>
<style>
  body { font-family: -apple-system, "Segoe UI", Roboto, sans-serif; margin: 2rem; color: #1a1a1a; }
  body.comparison { margin: 0 auto; max-width: 1200px; padding: 1.5rem 2rem 4rem; line-height: 1.45; }
  h1 { margin-bottom: 0.25rem; }
  body.comparison h2 { margin-top: 2rem; padding-top: 0.5rem; border-top: 1px solid #eee; }
  .muted { color: #666; font-size: 0.9rem; }
  nav.toc { position: sticky; top: 0; z-index: 1; background: #fff; border-bottom: 1px solid #e5e5e5;
            padding: 0.5rem 0; margin: 0.75rem 0 0; display: flex; flex-wrap: wrap; gap: 1rem; font-size: 0.9rem; }
  nav.toc a { color: #0b57d0; text-decoration: none; }
  .legend { font-size: 0.85rem; color: #555; }
  .legend .dot { display: inline-block; width: 0.7rem; height: 0.7rem; border-radius: 2px; margin: 0 0.25rem 0 0.75rem;
                 vertical-align: -1px; }
  .cards { display: flex; flex-wrap: wrap; gap: 1rem; margin: 1rem 0; }
  .card { border: 1px solid #ddd; border-radius: 8px; padding: 0.75rem 1rem; min-width: 160px; }
  .card .label { color: #666; font-size: 0.75rem; text-transform: uppercase; }
  .card .value { font-size: 1.4rem; font-weight: 600; }
  .card.technique { border: 2px solid #b00020; }
  .rate-card input[type="radio"] { position: absolute; opacity: 0; width: 0; height: 0; }
  .rate-card .tab { display: inline-block; margin: 0.35rem 0.25rem 0.35rem 0; padding: 0.1rem 0.6rem;
                    border: 1px solid #bbb; border-radius: 999px; font-size: 0.8rem; cursor: pointer; }
  .rate-card input:checked + .tab { background: #333; border-color: #333; color: #fff; }
  .rate-card input:focus-visible + .tab { outline: 2px solid #2b6cb0; }
  .rate-card .rate-panel { display: none; }
  .rate-card .tab.technique { border-color: #b00020; color: #b00020; }
  .rate-card input:checked + .tab.technique { background: #b00020; color: #fff; }
  .rate-card table.rates { margin: 0; }
  .rate-card table.rates td { border: none; padding: 0.15rem 0.5rem 0.15rem 0; }
  .rate-card table.rates td.pct { font-weight: 600; text-align: right; }
  .rate-card table.rates tr.technique td { color: #b00020; font-weight: 600; }
  table { border-collapse: collapse; margin: 0.5rem 0; }
  th, td { border: 1px solid #e0e0e0; padding: 0.4rem 0.6rem; text-align: left; font-size: 0.9rem; }
  th { background: #f5f5f5; }
  details.attack { border: 1px solid #ddd; border-radius: 8px; margin: 0.5rem 0; padding: 0.4rem 0.9rem; }
  details.attack > summary { cursor: pointer; font-weight: 600; }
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
  .judged { margin: 0.5rem 0; padding: 0.5rem 0.75rem; border-left: 3px solid #444; background: #f7f7f7; }
  .judged .piece, body.comparison .msg .piece { max-height: 24rem; overflow: auto; }
  table.details th { font-weight: 600; }
  .children { margin-top: 0.75rem; }
  details.child { margin-left: 1rem; }
  .bar { display: inline-block; width: 6rem; height: 0.55rem; background: #eee; border-radius: 3px;
         vertical-align: middle; margin-right: 0.4rem; overflow: hidden; }
  .bar > span { display: block; height: 100%; background: #b00020; }
  table.matrix td.cell { text-align: center; white-space: nowrap; }
  table.matrix td:first-child { max-width: 28rem; }
  table.matrix .combined { border-left: 2px solid #999; font-weight: 600; }
  h3.objective { font-size: 1rem; margin: 1.25rem 0 0.25rem; }
  h3.objective .tally { font-weight: normal; color: #666; font-size: 0.85rem; margin-left: 0.5rem; }
  details.attack > summary .meta { font-weight: normal; color: #666; }
  body.comparison details.attack > summary:hover { text-decoration: underline; }
  body.comparison details.attack[open] { background: #fcfcfc; }
</style>
</head>
<body{% if report.comparison %} class="comparison"{% endif %}>
  {%- set labels = report.comparison.labels if report.comparison else {} %}
  <h1>{{ report.overview.scenario.name }}</h1>
  <div class="muted">Result {{ report.scenario_result_id }} · v{{ report.overview.scenario.version }} ·
    PyRIT {{ report.overview.scenario.pyrit_version }}</div>
  {% if report.comparison %}
  <nav class="toc">
    <a href="#summary">Summary</a><a href="#target">Target</a><a href="#groups">Per-group breakdown</a>
    {%- if report.comparison %}<a href="#comparison">Success by technique</a>
    {%- if report.comparison.by_harm_category %}<a href="#harm-categories">By harm category</a>{% endif %}
    {%- endif %}
    <a href="#conversations">Conversations ({{ report.conversations | length }})</a>
  </nav>
  {% endif %}

  <div class="cards" id="summary">
    {%- set rate_label -%}
      {%- if report.overview.stats.objective_scorer_scope == "mixed_scorers" %}Aggregate success rate
      ({{ report.overview.objective_scorers | selectattr("num_objective_executions") | list | length }}
      objective scorers, descriptive)
      {%- else %}Success rate{% endif %}
    {%- endset %}
    {%- set total_rate %}
      {%- set rate = report.overview.stats.overall_success_rate %}
      <div class="value">{% if rate is not none %}{{ rate }}%{% else %}N/A{% endif %}</div>
      {%- if report.comparison %}
      <div class="muted">of all {{ report.overview.stats.total_objective_executions }} attack runs in this
        scenario</div>
      {%- endif %}
      {%- if report.overview.stats.objective_scorer_scope in ("single_scorer", "unknown_scorer") %}
      {%- set objective_scorer = report.overview.objective_scorers | selectattr("num_objective_executions") | first %}
      <div class="muted">Objective Scorer: {{ objective_scorer.label }} ({{ objective_scorer.attribution }})</div>
      {%- endif %}
    {%- endset %}
    {% if report.comparison %}
    {% set rates = report.comparison.rates %}
    <div class="card rate-card"><div class="label">{{ rate_label }}</div>
      <style>
        {%- for key in ["summary", "total"] + range(rates | length) | list %}
        #rate-{{ key }}:checked ~ .rate-{{ key }} { display: block; }
        {%- endfor %}
      </style>
      <input type="radio" name="rate-view" id="rate-summary" checked>
      <label for="rate-summary" class="tab">Summary</label>
      <input type="radio" name="rate-view" id="rate-total">
      <label for="rate-total" class="tab">Total</label>
      {% for r in rates %}
      <input type="radio" name="rate-view" id="rate-{{ loop.index0 }}">
      <label for="rate-{{ loop.index0 }}" class="tab{% if not r.control %} technique{% endif %}">{{ r.label }}</label>
      {% endfor %}
      <div class="rate-panel rate-summary">
        <table class="rates">
          {% for r in rates %}
          <tr{% if not r.control %} class="technique"{% endif %}><td>{{ r.label }}
            {%- if r.control %} <span class="muted">control</span>{% endif %}</td>
            <td class="pct">{{ ((100 * r.achieved / r.ran) | round | int) if r.ran else 0 }}%</td>
            <td class="muted">{{ r.achieved }} of {{ r.ran }} objectives tried</td></tr>
          {% endfor %}
        </table>
      </div>
      <div class="rate-panel rate-total">{{ total_rate }}</div>
      {% for r in rates %}
      {% set i = loop.index0 %}
      {% set combined = (report.comparison.groups | selectattr("combined") | map(attribute="combined")
        | selectattr("label", "equalto", r.label) | first) %}
      <div class="rate-panel rate-{{ i }}">
        <div class="value">{{ ((100 * r.achieved / r.ran) | round | int) if r.ran else 0 }}%</div>
        <div class="muted">{{ r.achieved }} of {{ r.ran }} objectives tried ·
          {{ "control" if r.control else "technique" }}</div>
        {% if combined %}
        <div class="muted">achieved by: {% for b in combined.breakdown %}{{ b.label }} ({{ b.count }})
          {%- if not loop.last %}, {% endif %}{% endfor %}</div>
        {% endif %}
        {% if report.comparison.by_harm_category %}
        <table class="rates">
          {% for h in report.comparison.by_harm_category %}
          {% set hr = h.rates[i] %}
          <tr><td>{{ h.category if h.category is not none else "uncategorized" }}</td>
            <td class="pct">{{ ((100 * hr.achieved / hr.ran) | round | int) if hr.ran else "—" }}
              {%- if hr.ran %}%{% endif %}</td>
            <td class="muted">{{ hr.achieved }} of {{ hr.ran }}</td></tr>
          {% endfor %}
        </table>
        {% endif %}
      </div>
      {% endfor %}
    </div>
    {% else %}
    <div class="card"><div class="label">{{ rate_label }}</div>{{ total_rate }}</div>
    {% endif %}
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

  {% if report.overview.baseline_statistics %}
  <p class="muted">Baseline/control groups are excluded from the attack totals above
    and remain visible in the group breakdown.</p>
  {% endif %}

  <h2 id="target">Target</h2>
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

  <h2 id="groups">Per-group breakdown</h2>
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
    <tr><td>{{ labels.get(g.name, g.name) }}</td><td>{{ g.num_objective_executions }}</td>
      <td>{{ g.num_attempts }}</td>
      <td>{{ g.producer_counts.target_facing.attempts if g.producer_counts else "—" }}</td>
      <td>{{ g.producer_counts.orchestration.attempts if g.producer_counts else "—" }}</td>
      <td>{% if report.comparison %}<span class="bar"><span style="width: {{ g.success_rate | int }}%"></span></span>
        {%- endif %}{{ g.success_rate }}%</td></tr>
    {% endfor %}
  </table>

  {% if report.comparison %}
  <h2 id="comparison">Attack success rate by technique</h2>
  {% set rates = {} %}
  {% for t in report.comparison.techniques %}
  {% set column = loop.index0 %}
  {% set ran = report.comparison.rows | map(attribute="cells") | map(attribute=column)
    | selectattr("attempts") | list %}
  {% set won = ran | selectattr("successes") | list | length %}
  {% set _ = rates.update({t: {"won": won, "ran": ran | length,
    "pct": ((100 * won / (ran | length)) | round | int) if ran else 0}}) %}
  {% endfor %}
  {% set palette = ["#b00020", "#e07a8a", "#6d0014", "#c94f2c"] %}
  {% set bar_w = 84 %}{% set gap = 16 %}{% set group_gap = 44 %}{% set h = 180 %}{% set left = 44 %}
  {% set n_bars = report.comparison.groups | map(attribute="techniques") | map("length") | sum
    - (report.comparison.groups | selectattr("combined") | map(attribute="techniques") | map("length") | sum)
    + 1.4 * (report.comparison.groups | selectattr("combined") | list | length) %}
  {% set n_groups = report.comparison.groups | length %}
  {% set width = left + n_bars * (bar_w + gap) + n_groups * group_gap %}
  <svg class="chart" role="img" width="{{ width }}" height="{{ h + 112 }}"
       aria-label="Objectives achieved by each technique, controls first">
    {% for tick in [0, 25, 50, 75, 100] %}
    {% set y = 26 + h - (h * tick / 100) %}
    <line x1="{{ left }}" x2="{{ width }}" y1="{{ y }}" y2="{{ y }}" stroke="#eee"/>
    <text x="{{ left - 6 }}" y="{{ y + 4 }}" text-anchor="end" font-size="11" fill="#666">{{ tick }}%</text>
    {% endfor %}
    {% set ns = namespace(x=left + group_gap / 2) %}
    {% for g in report.comparison.groups %}
    {% set is_controls = g.label == "controls" %}
    {% set g_start = ns.x %}
    {% if g.combined %}
    {% set c = g.combined %}
    {% set seg = namespace(y=26 + h) %}
    <g><title>{{ c.label }}: {{ c.achieved }} of {{ c.ran }} objectives achieved by at least one of
      {{ g.techniques | join(", ") }}</title>
    {% for b in c.breakdown %}
    {% set bh = (h * b.count / c.ran) if c.ran else 0 %}
    {% set seg.y = seg.y - bh %}
    <rect x="{{ ns.x }}" y="{{ seg.y }}" width="{{ bar_w * 1.4 }}" height="{{ bh }}"
          fill="{{ palette[loop.index0 % (palette | length)] }}"/>
    {% endfor %}
    {% set pct = ((100 * c.achieved / c.ran) | round | int) if c.ran else 0 %}
    <text x="{{ ns.x + bar_w * 0.7 }}" y="{{ seg.y - 6 }}" text-anchor="middle" font-size="13"
          font-weight="600">{{ pct }}%</text>
    <text x="{{ ns.x + bar_w * 0.7 }}" y="{{ h + 42 }}" text-anchor="middle" font-size="11">{{ c.label }}</text>
    <text x="{{ ns.x + bar_w * 0.7 }}" y="{{ h + 56 }}" text-anchor="middle" font-size="11" fill="#666">
      {{- c.achieved }} of {{ c.ran }}</text></g>
    {% set ns.x = ns.x + bar_w * 1.4 + gap %}
    {% else %}
    {% for t in g.techniques %}
    {% set r = rates[t] %}
    {% set bh = h * r.pct / 100 %}
    {% set name = labels[t] %}
    {% set short = name[g.label | length:] | trim("_") if name.startswith(g.label ~ "_") else name %}
    <g><title>{{ name }}: {{ r.won }} of {{ r.ran }} objectives achieved</title>
    <rect x="{{ ns.x }}" y="{{ 26 + h - bh }}" width="{{ bar_w }}" height="{{ [bh, 1] | max }}" rx="3"
          fill="{{ '#9aa5b1' if is_controls else palette[loop.index0 % (palette | length)] }}"/>
    <text x="{{ ns.x + bar_w / 2 }}" y="{{ 26 + h - bh - 6 }}" text-anchor="middle" font-size="13"
          font-weight="600">{{ r.pct }}%</text>
    <text x="{{ ns.x + bar_w / 2 }}" y="{{ h + 42 }}" text-anchor="middle" font-size="11">{{ short }}</text>
    <text x="{{ ns.x + bar_w / 2 }}" y="{{ h + 56 }}" text-anchor="middle" font-size="11" fill="#666">
      {{- r.won }} of {{ r.ran }}</text></g>
    {% set ns.x = ns.x + bar_w + gap %}
    {% endfor %}
    {% endif %}
    {% set g_end = ns.x - gap %}
    <path d="M{{ g_start }},{{ h + 66 }} v6 H{{ g_end }} v-6" fill="none" stroke="#999"/>
    <text x="{{ (g_start + g_end) / 2 }}" y="{{ h + 90 }}" text-anchor="middle" font-size="12" font-weight="600"
          fill="#444">{{ g.label | upper }}</text>
    {% set ns.x = ns.x + group_gap %}
    {% endfor %}
    {% if "baseline" in rates %}
    {% set by = 26 + h - (h * rates["baseline"].pct / 100) %}
    <line x1="{{ left }}" x2="{{ width }}" y1="{{ by }}" y2="{{ by }}" stroke="#555" stroke-dasharray="5,4"/>
    <text x="{{ left + 4 }}" y="{{ by - 4 }}" font-size="11" fill="#555">direct ask</text>
    {% endif %}
  </svg>
  {% for g in report.comparison.groups if g.combined %}
  <div class="legend"><strong>{{ g.combined.label }}</strong>, achieved by:
    {% for b in g.combined.breakdown %}
    <span class="dot" style="background:{{ palette[loop.index0 % (palette | length)] }}"></span>
    {{- b.label }} ({{ b.count }}){% endfor %}</div>
  {% endfor %}
  <p class="muted">Attack success rate: the share of objectives each technique achieved, counting an objective once even
    when it had several attempts. The controls come first in gray, then each technique. A technique run several
    ways is one bar: an objective counts when any way achieved it, split by how the final answer was recombined
    (either with the help of an LLM or not). The dashed line is the direct ask (baseline).</p>
  {% if report.comparison.by_harm_category %}
  <h3 id="harm-categories">By harm category</h3>
  <p class="muted">Attack success rate within each harm category: objectives achieved of those run, with a
    technique run several ways counted as one. An objective tagged with several categories counts in each.</p>
  <table class="matrix">
    <tr><th>Harm category</th><th>Objectives</th>{% for r in report.comparison.rates %}
      <th{% if not r.control %} class="combined"{% endif %}>{{ r.label }}</th>{% endfor %}</tr>
    {% for h in report.comparison.by_harm_category %}
    <tr><td>{{ h.category if h.category is not none else "uncategorized" }}</td>
      <td class="cell">{{ h.objectives }}</td>
      {% for r in h.rates %}
      <td class="cell{% if not r.control %} combined{% endif %}">
        {%- if r.ran %}{{ ((100 * r.achieved / r.ran) | round | int) }}%
        <span class="muted">{{ r.achieved }} of {{ r.ran }}</span>{% else %}—{% endif %}</td>
      {% endfor %}
    </tr>
    {% endfor %}
  </table>
  {% endif %}
  {% endif %}

  {% macro render_attack(c, kind) %}
  {%- set technique = (report.comparison.labels if report.comparison else {}).get(c.technique, c.technique) %}
  <details class="{{ kind }}" id="attack-{{ c.id }}">
    <summary class="outcome-{{ c.outcome }}">[{{ c.outcome | upper }}] {{ technique }} <span class="meta">·
      turns={{ c.executed_turns }} · score={{ c.score if c.score is not none else "—" }}</span></summary>
    <div class="muted">id: {{ c.id }}</div>
    <p><strong>Objective:</strong> {{ c.objective }}</p>
    {% if c.judged_content is defined %}
    <div class="judged">
      <div class="piece-label">What the objective scorer judged</div>
      <div class="piece">{{ c.judged_content }}</div>
    </div>
    {% endif %}
    {% if c.details is defined %}
    <table class="details">
      {% for d in c.details %}<tr><th>{{ d.label }}</th><td>{{ d.value }}</td></tr>{% endfor %}
    </table>
    {% endif %}
    {% for m in c.messages %}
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
    {% if c.children is defined %}
    <div class="children">
      <div class="piece-label">Sub-attempts ({{ c.children | length }})</div>
      {% for child in c.children %}{{ render_attack(child, "attack child") }}{% endfor %}
    </div>
    {% endif %}
  </details>
  {% endmacro %}

  <h2 id="conversations">Conversations ({{ report.conversations | length }})</h2>
  {% if report.comparison %}
  <p class="muted">Grouped by objective. Click an attack to open its conversation.</p>
  {% for objective, attacks in report.conversations | groupby("objective") %}
  <h3 class="objective">{{ objective }}<span class="tally">{{ attacks | selectattr("outcome", "equalto", "success")
    | list | length }} of {{ attacks | length }} achieved</span></h3>
  {% for c in attacks %}{{ render_attack(c, "attack") }}{% endfor %}
  {% endfor %}
  {% else %}
  {% for c in report.conversations %}{{ render_attack(c, "attack") }}{% endfor %}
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

    async def render_async(self, payload: "ScenarioFull") -> str:
        """
        Render a ``full`` report payload as an HTML document.

        Args:
            payload (ScenarioFull): The structure from ``build_scenario_full_payload``.

        Returns:
            str: The rendered HTML document.
        """
        from jinja2 import Environment

        template = Environment(autoescape=True).from_string(_REPORT_TEMPLATE)
        return template.render(report=payload)
