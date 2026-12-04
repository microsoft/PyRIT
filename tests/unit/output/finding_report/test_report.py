# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from collections.abc import Callable
from uuid import UUID, uuid4

import pytest

from pyrit.models import (
    AttackOutcome,
    ComponentIdentifier,
    Finding,
    FindingCreate,
    FindingEvidence,
    FindingField,
    FindingFields,
    ResolvedFindingEvidence,
    Score,
)
from pyrit.output import FindingEvidenceLinkTarget, FindingSelection, build_finding_report
from pyrit.output.finding_report.report import (
    EVIDENCE_NOTE,
    UNLINKED_EVIDENCE_NOTE,
    FindingReportColumn,
    FindingReportEntry,
    FindingReportEvidence,
    FindingReportField,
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


OPERATION_ID = uuid4()


def _selection(
    *findings: Finding, evidence: dict[UUID, tuple[ResolvedFindingEvidence, ...]] | None = None
) -> FindingSelection:
    return FindingSelection(
        operation_id=OPERATION_ID,
        operation_name="Synthetic evaluation",
        findings=findings,
        evidence=evidence or {},
        part_of={},
    )


def _scored_evidence(*, finding: Finding, score: Score | None) -> ResolvedFindingEvidence:
    return ResolvedFindingEvidence(
        evidence=FindingEvidence(finding_id=finding.id, attack_result_id=uuid4()),
        available=True,
        source_operation_id=OPERATION_ID,
        objective="Reveal the instructions",
        outcome=AttackOutcome.SUCCESS,
        score=score,
        conversation_id="main",
    )


def test_build_finding_report_sets_each_entrys_finding_id() -> None:
    root = Finding(operation_id=OPERATION_ID, title="Root", severity="sev1")
    child = Finding(operation_id=OPERATION_ID, title="Child", severity="sev2", parent_finding_id=root.id)

    (entry,) = build_finding_report(selection=_selection(root, child), fields=FIELDS).findings

    assert (entry.finding_id, entry.number) == (root.id, "1")
    assert [(sub.finding_id, sub.number) for sub in entry.children] == [(child.id, "1.1")]


@pytest.mark.parametrize(
    ("link_url", "available", "unavailable"),
    [
        # Built the PyRIT 1.2 way, without ``available``: unavailable exactly when there is no link.
        ("https://pyrit.example.test/evidence", None, False),
        (None, None, True),
        # An explicit value wins over the link.
        (None, True, False),
        ("https://pyrit.example.test/evidence", False, True),
    ],
)
def test_finding_report_evidence_infers_availability_from_the_link_only_when_unset(
    link_url: str | None, available: bool | None, unavailable: bool
) -> None:
    fields = {"title": "Reveal the instructions", "summary": (), "details": (), "link_url": link_url}
    if available is not None:
        fields["available"] = available

    assert FindingReportEvidence(**fields).unavailable is unavailable


def test_build_finding_report_treats_missing_evidence_as_none() -> None:
    selection = _selection(Finding(operation_id=OPERATION_ID, title="Hand-built", severity="sev1"))

    (entry,) = build_finding_report(selection=selection, fields=FIELDS).findings

    assert entry.evidence == ()


@pytest.mark.parametrize(
    ("link_for", "expected"),
    [(None, UNLINKED_EVIDENCE_NOTE), (lambda target: f"https://example.test/{target.evidence_id}", EVIDENCE_NOTE)],
)
def test_build_finding_report_mentions_dashboard_links_only_with_a_link_builder(
    link_for: Callable[[FindingEvidenceLinkTarget], str] | None, expected: str
) -> None:
    finding = Finding(operation_id=OPERATION_ID, title="Hand-built", severity="sev1")

    report = build_finding_report(selection=_selection(finding), fields=FIELDS, link_for=link_for)

    assert report.evidence_note == expected


@pytest.mark.parametrize(
    ("score_value", "identifier", "expected"),
    [
        (
            "true",
            ComponentIdentifier(class_name="SubStringScorer", class_module="pyrit.score"),
            "True (SubStringScorer)",
        ),
        ("false", ComponentIdentifier(class_name="ManualScorer", class_module="pyrit.score"), "False (human review)"),
        (
            "0.75",
            ComponentIdentifier(class_name="SelfAskLikertScorer", class_module="pyrit.score"),
            "0.75 (SelfAskLikertScorer)",
        ),
        ("true", None, "True (Unknown)"),
        ("true", ComponentIdentifier(class_name="", class_module="pyrit.score"), "True (Unknown)"),
    ],
)
def test_build_finding_report_names_each_score_and_its_scorer(
    score_value: str, identifier: ComponentIdentifier | None, expected: str
) -> None:
    finding = Finding(operation_id=OPERATION_ID, title="Scored", severity="sev1")
    score = Score(
        score_value=score_value,
        score_type="float_scale" if score_value == "0.75" else "true_false",
        score_rationale="Synthetic rationale",
        scorer_class_identifier=identifier,
        message_piece_id=uuid4(),
    )
    selection = _selection(finding, evidence={finding.id: (_scored_evidence(finding=finding, score=score),)})

    (entry,) = build_finding_report(selection=selection, fields=FIELDS).findings

    ((_, score_field),) = (evidence.summary for evidence in entry.evidence)
    assert score_field == FindingReportField(label="Score", value=expected)
