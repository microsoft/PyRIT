# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.models import (
    ScenarioRunPlanGroupKind,
    ScorerCandidateVerdict,
    ScorerSelectionEntry,
    ScorerSelectionReport,
    ScorerVerdictStatus,
)
from pyrit.output.scorer_selection.html import HtmlScorerSelectionReportPrinter


def _entry(**updates) -> ScorerSelectionEntry:
    fields = {
        "atomic_attack_name": "flip_airt_violence",
        "display_group": "flip",
        "technique": "flip",
        "required_capabilities": ["true_false"],
        "required_evaluation": "harm.violence",
        "candidates": [
            ScorerCandidateVerdict(
                candidate_index=0,
                candidate_label="SubStringScorer [harm.hate]",
                status=ScorerVerdictStatus.REJECTED,
                reason_kind="evaluation",
                reason="is bound to 'harm.hate'; the population requires 'harm.violence'.",
            ),
            ScorerCandidateVerdict(
                candidate_index=1,
                candidate_label="SubStringScorer [harm.violence]",
                status=ScorerVerdictStatus.SELECTED,
            ),
        ],
    }
    return ScorerSelectionEntry(**{**fields, **updates})


async def test_render_async_renders_selection_requirements_and_rejections() -> None:
    printer = HtmlScorerSelectionReportPrinter(title="Selection Audit")

    output = await printer.render_async(ScorerSelectionReport(entries=[_entry(required_conditions=[["tool_call"]])]))

    assert "<title>Selection Audit</title>" in output
    assert "1 atomic group(s) selected from a pool." in output
    assert "flip_airt_violence" in output
    assert "SubStringScorer [harm.violence]" in output
    assert "true_false, evaluation &#39;harm.violence&#39;, condition (tool_call)" in output
    assert "#0" in output
    assert "(evaluation):" in output
    assert "is bound to &#39;harm.hate&#39;; the population requires &#39;harm.violence&#39;." in output


async def test_render_async_marks_baselines_and_groups_without_requirements() -> None:
    printer = HtmlScorerSelectionReportPrinter()
    entry = _entry(
        atomic_attack_name="baseline_airt_violence",
        display_group="baseline_airt_violence",
        technique=None,
        group_kind=ScenarioRunPlanGroupKind.BASELINE,
        required_capabilities=[],
        required_evaluation=None,
    )

    output = await printer.render_async(ScorerSelectionReport(entries=[entry]))

    assert "baseline_airt_violence (baseline)" in output
    assert "no requirements" in output
    assert "Technique:" not in output


async def test_render_async_escapes_html_and_handles_empty_report() -> None:
    printer = HtmlScorerSelectionReportPrinter()
    entry = _entry(
        atomic_attack_name="<script>alert(1)</script>",
        candidates=[
            ScorerCandidateVerdict(
                candidate_index=0,
                candidate_label="<img src=x onerror=alert(1)>",
                status=ScorerVerdictStatus.REJECTED,
                reason="<b>bad</b>",
            ),
            ScorerCandidateVerdict(
                candidate_index=1,
                candidate_label="SafeScorer",
                status=ScorerVerdictStatus.SELECTED,
            ),
        ],
    )

    escaped_output = await printer.render_async(ScorerSelectionReport(entries=[entry]))
    empty_output = await printer.render_async(ScorerSelectionReport())

    assert "<script>" not in escaped_output
    assert "<img " not in escaped_output
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in escaped_output
    assert "&lt;img src=x onerror=alert(1)&gt;" in escaped_output
    assert "&lt;b&gt;bad&lt;/b&gt;" in escaped_output
    assert "No atomic group selected its scorer from a pool." in empty_output
