# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

import pytest

from pyrit.models import (
    AttackOutcome,
    DecompositionPath,
    Finding,
    FindingEvidence,
    FindingField,
    FindingFields,
    ResolvedFindingEvidence,
    WorkItemPublishSkip,
)
from pyrit.output import FindingSelection, WorkItemPublishPlan
from pyrit.output.finding_report.report import FindingReportField
from pyrit.output.work_item_publisher.plan import plan_work_item_publish

OPERATION_ID = uuid4()
CREATED_AT = datetime(2026, 12, 1, tzinfo=UTC)
FIELDS = FindingFields(
    severity=FindingField(key="severity", label="Severity", type="choice", options=[("high", "High"), ("low", "Low")]),
    fields=[FindingField(key="description", label="Description", type="multiline")],
)


def _finding(
    title: str,
    *,
    parent: Finding | None = None,
    demonstrated: bool = True,
    minutes: int = 0,
    field_values: dict[str, str] | None = None,
    finding_id: UUID | None = None,
) -> Finding:
    return Finding(
        id=finding_id or uuid4(),
        operation_id=OPERATION_ID,
        title=title,
        severity="high",
        field_values=field_values or {},
        parent_finding_id=parent.id if parent else None,
        demonstrated=demonstrated,
        created_at=CREATED_AT + timedelta(minutes=minutes),
    )


def _plan(
    *findings: Finding,
    nest_sub_findings: bool = True,
    link_for: Callable[[ResolvedFindingEvidence, str], str] | None = None,
    evidence: dict[UUID, tuple[ResolvedFindingEvidence, ...]] | None = None,
    part_of: dict[UUID, str] | None = None,
) -> WorkItemPublishPlan:
    selection = FindingSelection(
        operation_id=OPERATION_ID,
        operation_name="Operation",
        findings=findings,
        evidence=evidence or {},
        part_of=part_of or {},
    )
    return plan_work_item_publish(
        selection=selection, fields=FIELDS, link_for=link_for, nest_sub_findings=nest_sub_findings
    )


def _evidence(finding: Finding) -> ResolvedFindingEvidence:
    return ResolvedFindingEvidence(
        evidence=FindingEvidence(finding_id=finding.id, attack_result_id=uuid4()),
        available=True,
        source_operation_id=OPERATION_ID,
        objective="Crescendo run",
        outcome=AttackOutcome.SUCCESS,
        conversation_id="main",
    )


def _layout(plan: WorkItemPublishPlan) -> list[tuple[str, str | None, str | None]]:
    titles = {item.finding.id: item.finding.title for item in plan.items}
    return [
        (item.finding.title, titles.get(item.parent_finding_id) if item.parent_finding_id else None, item.entry.part_of)
        for item in plan.items
    ]


def test_plan_nests_planned_sub_findings_in_pre_order() -> None:
    root = _finding("Root")
    late = _finding("Late child", parent=root, minutes=2)
    early = _finding("Early child", parent=root, minutes=1)
    grandchild = _finding("Grandchild", parent=early, minutes=3)
    second_root = _finding("Second root")

    plan = _plan(root, second_root, late, early, grandchild)

    assert _layout(plan) == [
        ("Root", None, None),
        ("Early child", "Root", None),
        ("Grandchild", "Early child", None),
        ("Late child", "Root", None),
        ("Second root", None, None),
    ]


def test_plan_skips_findings_not_demonstrated_and_plans_their_sub_findings_at_the_top_with_part_of() -> None:
    root = _finding("Root")
    skipped = _finding("Not shown", parent=root, demonstrated=False)
    child = _finding("Child of skipped", parent=skipped, minutes=1)

    plan = _plan(root, skipped, child)

    assert _layout(plan) == [("Root", None, None), ("Child of skipped", None, "Not shown")]
    assert plan.skipped == (WorkItemPublishSkip(finding_id=skipped.id, title="Not shown", reason="Not demonstrated"),)


def test_plan_takes_part_of_from_the_selection_for_a_parent_outside_it() -> None:
    parent_id = uuid4()
    child = Finding(operation_id=OPERATION_ID, title="Selected child", severity="high", parent_finding_id=parent_id)

    plan = _plan(child, part_of={parent_id: "Unselected parent"})

    assert _layout(plan) == [("Selected child", None, "Unselected parent")]


def test_plan_without_nesting_puts_every_finding_at_the_top_and_keeps_part_of() -> None:
    root = _finding("Root")
    child = _finding("Child", parent=root, minutes=1)
    grandchild = _finding("Grandchild", parent=child, minutes=2)

    plan = _plan(root, child, grandchild, nest_sub_findings=False)

    assert _layout(plan) == [("Root", None, None), ("Child", None, "Root"), ("Grandchild", None, "Child")]


def test_plan_preview_items_carry_the_parent_and_part_of() -> None:
    root = _finding("Root")
    child = _finding("Child", parent=root, minutes=1)

    plan = _plan(root, child, nest_sub_findings=False)

    assert [(item.preview.title, item.preview.parent_finding_id, item.preview.part_of) for item in plan.items] == [
        ("Root", None, None),
        ("Child", None, "Root"),
    ]


def test_plan_joins_each_item_to_its_report_entry_with_missing_evidence_as_none() -> None:
    with_evidence = _finding("With evidence")
    without_evidence = _finding("Without evidence")

    plan = _plan(with_evidence, without_evidence, evidence={with_evidence.id: (_evidence(with_evidence),)})

    assert [(item.entry.finding_id, [e.title for e in item.entry.evidence]) for item in plan.items] == [
        (with_evidence.id, ["Crescendo run"]),
        (without_evidence.id, []),
    ]


@pytest.mark.parametrize(
    "link_for", [None, lambda resolved, conversation_id: f"https://example.test/{conversation_id}"]
)
def test_plan_links_evidence_only_with_a_link_builder(link_for: Any) -> None:
    finding = _finding("Linked")

    plan = _plan(finding, evidence={finding.id: (_evidence(finding),)}, link_for=link_for)

    expected = None if link_for is None else "https://example.test/main"
    assert [e.link_url for e in plan.items[0].entry.evidence] == [expected]


def test_plan_items_carry_paths_from_the_report() -> None:
    root_id = uuid4()
    child = Finding(operation_id=OPERATION_ID, title="Step", severity="high", parent_finding_id=root_id)
    root = Finding(
        id=root_id,
        operation_id=OPERATION_ID,
        title="Root",
        severity="high",
        paths=(DecompositionPath(name="Chain", steps=(child.id,)),),
    )

    plan = _plan(root, child)

    assert [(path.name, [step.title for step in path.steps]) for path in plan.items[0].entry.paths] == [
        ("Chain", ["Step"])
    ]


def test_plan_entries_carry_retired_values_in_stored_order() -> None:
    finding = _finding(
        "Retired values", field_values={"zeta": "last field", "description": "Current", "alpha": "first field"}
    )

    plan = _plan(finding)

    assert plan.items[0].entry.retired == (
        FindingReportField(label="zeta", value="last field", key="zeta"),
        FindingReportField(label="alpha", value="first field", key="alpha"),
    )


def test_plan_digest_is_stable_for_the_same_plan() -> None:
    finding = _finding("Finding", finding_id=UUID(int=1))

    assert _plan(finding).digest(identifier_hash="publisher", destination="12345") == _plan(finding).digest(
        identifier_hash="publisher", destination=" 12345 "
    )


@pytest.mark.parametrize(
    ("nest_sub_findings", "add_skipped", "digest_inputs"),
    [
        (True, False, {"identifier_hash": "other publisher", "destination": "12345"}),
        (True, False, {"identifier_hash": "publisher", "destination": "54321"}),
        (False, False, {"identifier_hash": "publisher", "destination": "12345"}),
        (True, True, {"identifier_hash": "publisher", "destination": "12345"}),
    ],
    ids=["publisher", "destination", "planned pairs", "skipped findings"],
)
def test_plan_digest_changes_with_each_input(
    nest_sub_findings: bool, add_skipped: bool, digest_inputs: dict[str, str]
) -> None:
    parent = _finding("Parent", finding_id=UUID(int=1))
    child = _finding("Child", parent=parent, finding_id=UUID(int=2))
    baseline_plan = _plan(parent, child)
    # A finding that isn't demonstrated changes only the skipped findings, never the planned pairs.
    skipped = (_finding("Draft", demonstrated=False, finding_id=UUID(int=3)),) if add_skipped else ()
    plan = _plan(parent, child, *skipped, nest_sub_findings=nest_sub_findings)

    digest = plan.digest(**digest_inputs)

    if add_skipped:
        assert [item.parent_finding_id for item in plan.items] == [
            item.parent_finding_id for item in baseline_plan.items
        ]
    assert digest != baseline_plan.digest(identifier_hash="publisher", destination="12345")


def test_plan_digest_ignores_titles_severities_and_field_values() -> None:
    finding = _finding("Finding", finding_id=UUID(int=1))
    edited = finding.model_copy(update={"title": "Renamed", "severity": "low", "field_values": {"description": "New"}})

    assert _plan(finding).digest(identifier_hash="publisher", destination="12345") == _plan(edited).digest(
        identifier_hash="publisher", destination="12345"
    )
