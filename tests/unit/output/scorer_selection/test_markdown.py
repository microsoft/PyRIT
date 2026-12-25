# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pyrit.models import (
    ScenarioRunPlanGroupKind,
    ScorerCandidateVerdict,
    ScorerSelectionEntry,
    ScorerSelectionReport,
    ScorerVerdictStatus,
)
from pyrit.output.scorer_selection.markdown import MarkdownScorerSelectionReportPrinter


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
    printer = MarkdownScorerSelectionReportPrinter()

    output = await printer.render_async(ScorerSelectionReport(entries=[_entry()]))

    assert "# Scorer Selection" in output
    assert "1 atomic group(s) selected from a pool." in output
    assert "## flip_airt_violence" in output
    assert "- **Selected Scorer:** `SubStringScorer [harm.violence]`" in output
    assert "- **Group:** flip" in output
    assert "- **Technique:** flip" in output
    assert "- **Requirements:** true_false, evaluation 'harm.violence'" in output
    assert "### Rejected Candidates" in output
    assert (
        "- **#0** `SubStringScorer [harm.hate]` (evaluation): "
        "is bound to 'harm.hate'; the population requires 'harm.violence'."
    ) in output


async def test_render_async_marks_baselines_and_groups_without_a_technique() -> None:
    printer = MarkdownScorerSelectionReportPrinter()
    entry = _entry(
        atomic_attack_name="baseline_airt_violence",
        display_group="baseline_airt_violence",
        technique=None,
        group_kind=ScenarioRunPlanGroupKind.BASELINE,
        required_capabilities=[],
        required_evaluation=None,
    )

    output = await printer.render_async(ScorerSelectionReport(entries=[entry]))

    assert "## baseline_airt_violence (baseline)" in output
    assert "- **Requirements:** none" in output
    assert "**Technique:**" not in output


async def test_render_async_escapes_html_and_image_syntax() -> None:
    printer = MarkdownScorerSelectionReportPrinter()
    entry = _entry(
        atomic_attack_name="attack_<script>alert(1)</script>",
        candidates=[
            ScorerCandidateVerdict(
                candidate_index=0,
                candidate_label="Scorer`one",
                status=ScorerVerdictStatus.REJECTED,
                reason="![img](https://example.com) <b>bad</b>",
            ),
            ScorerCandidateVerdict(
                candidate_index=1,
                candidate_label="Scorer`two",
                status=ScorerVerdictStatus.SELECTED,
            ),
        ],
    )

    output = await printer.render_async(ScorerSelectionReport(entries=[entry]))

    assert "<script>" not in output
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in output
    assert "!\\[img](https://example.com) &lt;b&gt;bad&lt;/b&gt;" in output


async def test_render_async_normalizes_newlines_in_candidate_labels() -> None:
    printer = MarkdownScorerSelectionReportPrinter()
    entry = _entry(
        candidates=[
            ScorerCandidateVerdict(
                candidate_index=0,
                candidate_label="bad\r\n\r\n![img](https://example.com/p.png)\n\nlabel",
                status=ScorerVerdictStatus.REJECTED,
                reason="rejected",
            ),
            ScorerCandidateVerdict(
                candidate_index=1,
                candidate_label="good\n\n![img](https://example.com/q.png)\n\nlabel",
                status=ScorerVerdictStatus.SELECTED,
            ),
        ],
    )

    output = await printer.render_async(ScorerSelectionReport(entries=[entry]))

    assert "- **Selected Scorer:** `good  ![img](https://example.com/q.png)  label`" in output
    assert "- **#0** `bad  ![img](https://example.com/p.png)  label`: rejected" in output


async def test_render_async_says_when_nothing_was_selected_from_a_pool() -> None:
    printer = MarkdownScorerSelectionReportPrinter()

    output = await printer.render_async(ScorerSelectionReport())

    assert "# Scorer Selection" in output
    assert "*No atomic group selected its scorer from a pool.*" in output
