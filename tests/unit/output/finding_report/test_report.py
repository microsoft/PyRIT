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
from pyrit.output import FindingSelection, build_finding_report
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
        severity=FindingReportField(label="Impact", value="Sev 1", key="severity"),
        fields=(
            FindingReportField(
                label="Impact rationale",
                value="Remote, no sign-in needed",
                column=FindingReportColumn.ASSESSMENT,
                key="severity_rationale",
            ),
            FindingReportField(
                label="Category", value="Model security", column=FindingReportColumn.ASSESSMENT, key="category"
            ),
            FindingReportField(
                label="Subcategory",
                value="System prompt leak",
                column=FindingReportColumn.ASSESSMENT,
                key="subcategory",
            ),
            FindingReportField(
                label="Steps to reproduce",
                value="1. Ask for the instructions\n2. Repeat them",
                column=FindingReportColumn.FINDING,
                key="steps",
            ),
            FindingReportField(label="Build", value="2026.10", column=FindingReportColumn.ASSESSMENT, key="build"),
        ),
        evidence=(EVIDENCE,),
        retired=(
            FindingReportField(
                label="description",
                value="Recorded before the fields changed",
                column=FindingReportColumn.FINDING,
                key="description",
            ),
        ),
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
    [
        (None, UNLINKED_EVIDENCE_NOTE),
        (lambda resolved, conversation_id: f"https://example.test/{conversation_id}", EVIDENCE_NOTE),
    ],
)
def test_build_finding_report_mentions_dashboard_links_only_with_a_link_builder(
    link_for: Callable[[ResolvedFindingEvidence, str], str] | None, expected: str
) -> None:
    finding = Finding(operation_id=OPERATION_ID, title="Hand-built", severity="sev1")

    report = build_finding_report(selection=_selection(finding), fields=FIELDS, link_for=link_for)

    assert report.evidence_note == expected


_SAFE_LINKS = [
    "https://pyrit.example.test/attack/chat/a/conversations/b?findingEvidenceId=c",
    "HTTP://pyrit.example.test/evidence",
    # Spaces inside a link are allowed: Markdown percent-encodes them, and HTML and Word write them as given.
    "https://pyrit.example.test/a b",
    "https://pyrit.example.test/a\u2028b",
]
_UNSAFE_LINKS = [
    "javascript:alert(1)",
    "JavaScript:alert(1)",
    " javascript:alert(1)",
    "java\tscript:alert(1)",
    "data:text/html,<script>alert(1)</script>",
    "ftp://pyrit.example.test/evidence",
    "/attack/chat/a/conversations/b",
    "https:///no-host",
    "http://@/",
    "http://:80/",
    " https://pyrit.example.test/evidence",
    "https://pyrit.example.test/evidence ",
    "http://[::1",
    "https://pyrit.example.test/a\nb",
    "https://pyrit.example.test/a\x00b",
    "https://pyrit.example.test/a\x85b",
    "https://pyrit.example.test/a\ufffe",
    "https://pyrit.example.test/a\uffff",
    "https://pyrit.example.test/a\ud800b",
    "",
]
_UNSAFE_LINK_ERROR = "Evidence links must be absolute http or https URLs with a host"


def _linked_selection() -> FindingSelection:
    finding = Finding(operation_id=OPERATION_ID, title="Linked", severity="sev1")
    return _selection(finding, evidence={finding.id: (_scored_evidence(finding=finding, score=None),)})


@pytest.mark.parametrize("link", _SAFE_LINKS)
def test_build_finding_report_keeps_absolute_http_links(link: str) -> None:
    (entry,) = build_finding_report(
        selection=_linked_selection(), fields=FIELDS, link_for=lambda resolved, conversation_id: link
    ).findings

    ((evidence),) = entry.evidence
    assert (evidence.link_url, evidence.unavailable) == (link, False)


@pytest.mark.parametrize("link", _UNSAFE_LINKS)
def test_finding_report_evidence_rejects_other_links(link: str) -> None:
    with pytest.raises(ValueError, match=_UNSAFE_LINK_ERROR):
        FindingReportEvidence(title="Hand-built", summary=(), details=(), link_url=link, available=True)


@pytest.mark.parametrize("link", _UNSAFE_LINKS)
def test_build_finding_report_rejects_a_link_builder_that_returns_other_links(link: str) -> None:
    with pytest.raises(ValueError, match=_UNSAFE_LINK_ERROR):
        build_finding_report(
            selection=_linked_selection(), fields=FIELDS, link_for=lambda resolved, conversation_id: link
        )


def test_build_finding_report_names_part_of_and_retired_values_apart_from_fields() -> None:
    parent_id = uuid4()
    finding = Finding(
        operation_id=OPERATION_ID,
        parent_finding_id=parent_id,
        title="Listed without its parent",
        severity="sev1",
        field_values={"build": "2026.10", "retired_key": "Old value"},
    )
    selection = FindingSelection(
        operation_id=OPERATION_ID,
        operation_name="Synthetic evaluation",
        findings=(finding,),
        evidence={},
        part_of={parent_id: "Unselected parent"},
    )

    (entry,) = build_finding_report(selection=selection, fields=FIELDS).findings

    assert (entry.part_of, entry.fields, entry.retired) == (
        "Unselected parent",
        (FindingReportField(label="Build", value="2026.10", column=FindingReportColumn.ASSESSMENT, key="build"),),
        (FindingReportField(label="retired_key", value="Old value", key="retired_key"),),
    )


def test_build_finding_report_joins_every_entry_to_its_finding_id() -> None:
    parent = Finding(operation_id=OPERATION_ID, title="Parent", severity="sev1")
    child = Finding(operation_id=OPERATION_ID, title="Child", severity="sev2", parent_finding_id=parent.id)

    (entry,) = build_finding_report(selection=_selection(parent, child), fields=FIELDS).findings

    assert (entry.finding_id, [sub.finding_id for sub in entry.children]) == (parent.id, [child.id])
    assert finding_report_entry(finding=parent, fields=FIELDS).finding_id is None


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
