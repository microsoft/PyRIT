# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json

from pyrit.models import (
    ScenarioRunPlanGroupKind,
    ScorerCandidateVerdict,
    ScorerSelectionEntry,
    ScorerSelectionReport,
    ScorerVerdictStatus,
)
from pyrit.output.scorer_selection.json import JsonScorerSelectionReportPrinter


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


async def test_render_async_serializes_entries_requirements_and_rejections() -> None:
    printer = JsonScorerSelectionReportPrinter()

    output = await printer.render_async(ScorerSelectionReport(entries=[_entry()]))
    payload = json.loads(output)

    assert payload["view"] == "scorer_selection"
    assert payload["entry_count"] == 1
    assert len(payload["entries"]) == 1
    entry = payload["entries"][0]
    assert entry["atomic_attack_name"] == "flip_airt_violence"
    assert entry["display_group"] == "flip"
    assert entry["group_kind"] == "attack"
    assert entry["technique"] == "flip"
    assert entry["required_capabilities"] == ["true_false"]
    assert entry["required_evaluation"] == "harm.violence"
    assert entry["selected"]["candidate_label"] == "SubStringScorer [harm.violence]"
    assert entry["selected"]["status"] == "selected"
    assert len(entry["rejected"]) == 1
    assert entry["rejected"][0]["candidate_index"] == 0
    assert entry["rejected"][0]["reason_kind"] == "evaluation"


async def test_render_async_handles_baseline_and_empty_requirements() -> None:
    printer = JsonScorerSelectionReportPrinter()
    entry = _entry(
        atomic_attack_name="baseline_airt_violence",
        display_group="baseline_airt_violence",
        technique=None,
        group_kind=ScenarioRunPlanGroupKind.BASELINE,
        required_capabilities=[],
        required_evaluation=None,
    )

    payload = json.loads(await printer.render_async(ScorerSelectionReport(entries=[entry])))

    rendered_entry = payload["entries"][0]
    assert rendered_entry["group_kind"] == "baseline"
    assert rendered_entry["technique"] is None
    assert rendered_entry["required_capabilities"] == []
    assert rendered_entry["required_evaluation"] is None


async def test_render_async_handles_empty_report() -> None:
    printer = JsonScorerSelectionReportPrinter()

    payload = json.loads(await printer.render_async(ScorerSelectionReport()))

    assert payload == {"view": "scorer_selection", "entry_count": 0, "entries": []}
