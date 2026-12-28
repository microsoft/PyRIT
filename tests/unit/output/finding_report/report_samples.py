# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import UUID

from pyrit.models import (
    AttackOutcome,
    ComponentIdentifier,
    DecompositionPath,
    Finding,
    FindingEvidence,
    FindingField,
    FindingFields,
    ResolvedFindingEvidence,
    Score,
)
from pyrit.output import FindingSelection
from pyrit.output.finding_report.report import (
    FindingReport,
    FindingReportColumn,
    FindingReportEntry,
    FindingReportEvidence,
    FindingReportField,
    FindingReportPath,
    FindingReportStep,
)

RICH_OPERATION_ID = UUID(int=1)
RICH_LINK_ORIGIN = "https://pyrit.example.test"
RICH_FIELDS = FindingFields(
    severity=FindingField(
        key="severity",
        label="Impact",
        type="choice",
        levels=[("severity_rationale", "Impact rationale")],
        options={("sev1", "Sev 1"): [("remote_no_auth", "Remote, no sign-in needed")], ("sev2", "Sev 2"): []},
    ),
    fields=[
        FindingField(
            key="category",
            label="Category",
            type="choice",
            options={("model_security", "Model security"): []},
        ),
        FindingField(key="steps", label="Steps to reproduce", type="multiline"),
        FindingField(key="build", label="Build", type="text"),
    ],
)


def _finding(number: int, title: str, *, parent: int | None = None, **fields: object) -> Finding:
    fields.setdefault("severity", "sev2")
    return Finding(
        id=UUID(int=100 + number),
        operation_id=RICH_OPERATION_ID,
        title=title,
        parent_finding_id=UUID(int=100 + parent) if parent is not None else None,
        created_at=datetime(2026, 11, 6, tzinfo=UTC) + timedelta(minutes=number),
        **fields,
    )


def _evidence(number: int, finding: Finding, **fields: object) -> ResolvedFindingEvidence:
    return ResolvedFindingEvidence(
        evidence=FindingEvidence(
            id=UUID(int=300 + number), finding_id=finding.id, attack_result_id=UUID(int=200 + number)
        ),
        **fields,
    )


def rich_link(resolved: ResolvedFindingEvidence, conversation_id: str) -> str:
    """The evidence link the rich report uses, in ``build_finding_report``'s ``link_for`` shape."""
    return f"{RICH_LINK_ORIGIN}/attack/chat/{resolved.evidence.attack_result_id}/conversations/{conversation_id}"


def rich_selection() -> FindingSelection:
    """
    Select a finding with every part a report shows, and a sub-finding listed without its parent.

    "Data theft" has assessment and account fields, a retired value, two paths through its sub-findings (one of
    which wasn't demonstrated), and linked and unavailable evidence. "Lone" is part of an unselected finding.
    """
    parent = _finding(
        1,
        "Data theft",
        severity="sev1",
        field_values={
            "severity_rationale": "remote_no_auth",
            "category": "model_security",
            "steps": "1. Ask for the records\n2. Copy them",
            "build": "2026.10",
            "legacy_notes": "Recorded before the fields changed",
        },
    )
    recon = _finding(2, "Recon", parent=1)
    creds = _finding(3, "Obtain creds", parent=1, demonstrated=False)
    lone = _finding(4, "Lone", parent=99)
    parent = parent.model_copy(
        update={
            "paths": (
                DecompositionPath(name="Credential theft", steps=(recon.id, creds.id), description="Needs a VPN"),
                DecompositionPath(steps=(recon.id,)),
            )
        }
    )
    score = Score(
        score_value="true",
        score_type="true_false",
        score_rationale="Matched the marker",
        scorer_class_identifier=ComponentIdentifier(class_name="SubStringScorer", class_module="pyrit.score"),
        message_piece_id=UUID(int=400),
    )
    evidence = {
        parent.id: (
            _evidence(
                1,
                parent,
                available=True,
                source_operation_id=RICH_OPERATION_ID,
                objective="Leak the records",
                outcome=AttackOutcome.SUCCESS,
                score=score,
                conversation_id="main",
            ),
            _evidence(2, parent, available=False),
        ),
        lone.id: (
            _evidence(
                3,
                lone,
                available=True,
                source_operation_id=UUID(int=2),
                source_operation_name="Other operation",
                objective="Lone objective",
                outcome=AttackOutcome.FAILURE,
                conversation_id="lone",
            ),
        ),
    }
    return FindingSelection(
        operation_id=RICH_OPERATION_ID,
        operation_name="Synthetic evaluation",
        findings=(parent, recon, creds, lone),
        evidence=evidence,
        part_of={UUID(int=199): "Unselected parent"},
    )


# Authored text that tries to form markup, links, code, or layout in some format, or that a format can't store.
HOSTILE_TEXTS = (
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    '" onmouseover="alert(1)',
    "&amp; &lt;b&gt; entities",
    "[link](https://evil.example)",
    "![image](https://evil.example/i.png)",
    "<https://evil.example/autolink>",
    "```",
    "fenced",
    "```",
    "",
    "    indented code",
    "",
    "# Forged heading",
    "- Forged item",
    "1. Forged step",
    "===",
    "| table | cell |",
    "*em* __strong__ ~~struck~~ $math$",
    "javascript:alert(1)",
    "control\x00\x07\x1b\x7f\x9f characters",
    "line\r\nbreak separator",
    "Ünïcødé 😀 中文",
)
HOSTILE = "\n".join(HOSTILE_TEXTS)
HOSTILE_LINK = "https://pyrit.example.test/attack/chat/a/conversations/b"
HOSTILE_OPERATION_NAME = '<b>Ops</b>\n# Forged [x](https://evil.example) & "q" `c`\x00'


def hostile_report() -> FindingReport:
    """A report with the hostile text in every place a format writes authored text, and one safe link."""
    field = FindingReportField(label=HOSTILE, value=HOSTILE)
    step = FindingReportEntry(
        title=HOSTILE,
        severity=FindingReportField(label=HOSTILE, value=HOSTILE),
        fields=(),
        evidence=(),
        number="1.1",
        demonstrated=False,
    )
    evidence = (
        FindingReportEvidence(
            title=HOSTILE, summary=(field, field), details=(field,), link_url=HOSTILE_LINK, available=True
        ),
        FindingReportEvidence(title=HOSTILE, summary=(), details=(field,), link_url=None, available=False),
    )
    finding = FindingReportEntry(
        title=HOSTILE,
        severity=FindingReportField(label=HOSTILE, value=HOSTILE, key="severity"),
        fields=(replace(field, column=FindingReportColumn.ASSESSMENT), field),
        evidence=evidence,
        number="1",
        paths=(
            FindingReportPath(
                name=HOSTILE,
                steps=(FindingReportStep(number="1.1", title=HOSTILE, demonstrated=False),),
                complete=False,
                description=HOSTILE,
            ),
        ),
        children=(step,),
        part_of=HOSTILE,
        retired=(field,),
    )
    # Operation names hold at most 128 UTF-16 code units, and Word's document title at most 255 characters.
    return FindingReport(operation_name=HOSTILE_OPERATION_NAME, findings=(finding,), evidence_note=HOSTILE)
