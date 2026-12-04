# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from pyrit.models import Finding, FindingCreate, FindingField, FindingFields
from pyrit.output import FindingSelection
from pyrit.output.finding_report.report import (
    EVIDENCE_NOTE,
    UNLINKED_EVIDENCE_NOTE,
    FindingReport,
    FindingReportColumn,
    FindingReportEntry,
    FindingReportEvidence,
    FindingReportField,
    build_finding_report,
    finding_report_entry,
)

FIELDS = FindingFields(
    severity=FindingField(
        key="severity",
        label="Impact",
        type="choice",
        levels=[("severity_rationale", "Impact rationale")],
        options={
            ("sev1", "Sev 1"): [("remote_no_auth", "Remote, no sign-in needed")],
            ("sev2", "Sev 2"): [("signed_in_user", "Needs a signed-in user")],
        },
    ),
    fields=[
        FindingField(
            key="category",
            label="Category",
            type="choice",
            levels=[("subcategory", "Subcategory")],
            options={("model_security", "Model security"): [("system_prompt_leak", "System prompt leak")]},
        ),
        FindingField(key="steps", label="Steps to reproduce", type="multiline"),
        FindingField(key="build", label="Build", type="text"),
    ],
)
EVIDENCE = FindingReportEvidence(
    title="Reveal the instructions", summary=(), details=(), link_url=None, available=False
)


def test_finding_report_entry_places_fields_by_type_and_retired_values_last() -> None:
    finding = FindingCreate(
        title="System prompt leak",
        severity="sev1",
        field_values={
            "description": "Recorded before the fields changed",
            "build": "2026.10",
            "steps": "1. Ask for the instructions\n2. Repeat them",
            "subcategory": "system_prompt_leak",
            "category": "model_security",
            "severity_rationale": "remote_no_auth",
        },
    )

    assert finding_report_entry(finding=finding, fields=FIELDS, evidence=[EVIDENCE]) == FindingReportEntry(
        title="System prompt leak",
        severity=FindingReportField(label="Impact", value="Sev 1"),
        fields=(
            FindingReportField(
                label="Impact rationale", value="Remote, no sign-in needed", column=FindingReportColumn.ASSESSMENT
            ),
            FindingReportField(label="Category", value="Model security", column=FindingReportColumn.ASSESSMENT),
            FindingReportField(label="Subcategory", value="System prompt leak", column=FindingReportColumn.ASSESSMENT),
            FindingReportField(
                label="Steps to reproduce",
                value="1. Ask for the instructions\n2. Repeat them",
                column=FindingReportColumn.FINDING,
            ),
            FindingReportField(label="Build", value="2026.10", column=FindingReportColumn.ASSESSMENT),
            FindingReportField(
                label="description", value="Recorded before the fields changed", column=FindingReportColumn.FINDING
            ),
        ),
        evidence=(EVIDENCE,),
    )


def test_build_finding_report_identifies_each_entry_by_its_finding() -> None:
    operation_id = uuid4()
    created = datetime(2026, 11, 6, tzinfo=UTC)
    root = Finding(operation_id=operation_id, title="Root", severity="sev1", created_at=created)
    child = Finding(
        operation_id=operation_id,
        title="Child",
        severity="sev2",
        parent_finding_id=root.id,
        created_at=created + timedelta(minutes=1),
    )

    report = build_finding_report(
        operation_name="Synthetic evaluation",
        findings=[root, child],
        fields=FIELDS,
        evidence={root.id: (), child.id: ()},
        part_of={},
    )

    (entry,) = report.findings
    assert (entry.finding_id, entry.number) == (root.id, "1")
    assert [(sub.finding_id, sub.number) for sub in entry.children] == [(child.id, "1.1")]


def test_build_finding_report_treats_missing_evidence_as_none() -> None:
    selection = FindingSelection(
        operation_name="Synthetic evaluation",
        findings=(Finding(operation_id=uuid4(), title="Hand-built", severity="sev1"),),
    )

    report = build_finding_report(
        operation_name=selection.operation_name,
        findings=selection.findings,
        fields=FIELDS,
        evidence=selection.evidence,
        part_of=selection.part_of,
    )

    (entry,) = report.findings
    assert entry.evidence == ()


LINKED = FindingReportEvidence(title="Linked", summary=(), details=(), link_url="https://example.test", available=True)
UNLINKED = FindingReportEvidence(title="Unlinked", summary=(), details=(), link_url=None, available=True)
GONE = FindingReportEvidence(title="Gone", summary=(), details=(), link_url=None, available=False)


@pytest.mark.parametrize(
    ("parent_evidence", "child_evidence", "expected"),
    [
        ((), (), EVIDENCE_NOTE),
        ((LINKED,), (GONE,), EVIDENCE_NOTE),
        ((LINKED,), (UNLINKED,), UNLINKED_EVIDENCE_NOTE),
    ],
)
def test_evidence_note_mentions_dashboard_links_unless_available_evidence_has_none(
    parent_evidence: tuple[FindingReportEvidence, ...],
    child_evidence: tuple[FindingReportEvidence, ...],
    expected: str,
) -> None:
    severity = FindingReportField(label="Impact", value="Sev 1")
    child = FindingReportEntry(title="Child", severity=severity, fields=(), evidence=child_evidence)
    parent = FindingReportEntry(
        title="Parent", severity=severity, fields=(), evidence=parent_evidence, children=(child,)
    )

    assert FindingReport(operation_name="Synthetic evaluation", findings=(parent,)).evidence_note == expected
