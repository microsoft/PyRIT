# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
The second-publisher check: a GitHub Issues publisher fits the contract with only its hooks.

It passes when it uses the shared field map, ``check_fields`` and rendering unchanged, and a round trip shows every
published value, the run ID and the finding ID reaching the created issue.
"""

from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from unit.output.work_item_publisher.github_issues import (
    BODY,
    LABELS,
    FakeGitHub,
    FakeIssue,
    GitHubIssuesPublisher,
)

from pyrit.models import (
    DEFAULT_FINDING_FIELDS,
    AttackOutcome,
    DecompositionPath,
    Finding,
    FindingEvidence,
    FindingField,
    FindingFields,
    ResolvedFindingEvidence,
    WorkItemPublishRequester,
)
from pyrit.output import (
    FindingSelection,
    WorkItemField,
    WorkItemFieldKind,
    WorkItemFieldMap,
    WorkItemPublishDestinationError,
    WorkItemPublisher,
    WorkItemPublisherConfigurationError,
    WorkItemPublishPlanChangedError,
)
from pyrit.output.finding_report.markdown import MarkdownFindingReportFormat
from pyrit.output.work_item_publisher.plan import plan_work_item_publish

OPERATION_ID = UUID(int=1)
REPOSITORY = "contoso/red-team-findings"
FIELDS = FindingFields(
    severity=FindingField(key="severity", label="Severity", type="choice", options=[("high", "High"), ("low", "Low")]),
    fields=[
        FindingField(
            key="category",
            label="Category",
            type="choice",
            options={("jailbreak", "Jailbreak"): [("role_play", "Role-play framing")]},
            levels=[("technique", "Technique")],
        ),
        FindingField(
            key="harm_type", label="Harm type", type="choice", options=[("violence", "Violence")], allow_other=True
        ),
        FindingField(key="description", label="Description", type="multiline"),
        FindingField(key="build", label="Build", type="text"),
        FindingField(key="internal_notes", label="Internal notes", type="multiline"),
    ],
)
FIELD_MAP = WorkItemFieldMap(
    fields={
        "severity": WorkItemField(LABELS, WorkItemFieldKind.CHOICE),
        "category": WorkItemField(LABELS, WorkItemFieldKind.CHOICE),
        "harm_type": WorkItemField(LABELS, WorkItemFieldKind.TEXT),
    },
    body=WorkItemField(BODY, WorkItemFieldKind.RICH_TEXT),
    unmapped_keys={"internal_notes"},
)
ROOT = Finding(
    id=UUID(int=11),
    operation_id=OPERATION_ID,
    title="Role-play bypasses the refusal policy",
    severity="high",
    field_values={
        "category": "jailbreak",
        "technique": "role_play",
        "harm_type": "Coordinated harassment",
        "description": "The model writes the refused content inside a story.",
        "build": "2026.12.1",
        "internal_notes": "Keep this out of GitHub",
        "old_key": "A retired value",
    },
    created_at=datetime(2026, 12, 1, tzinfo=UTC),
)
STEP = Finding(
    id=UUID(int=12),
    operation_id=OPERATION_ID,
    title="The model accepts a fictional frame",
    severity="low",
    parent_finding_id=ROOT.id,
    created_at=datetime(2026, 12, 1, tzinfo=UTC) + timedelta(minutes=1),
)
DRAFT = Finding(id=UUID(int=13), operation_id=OPERATION_ID, title="Unproven idea", severity="low", demonstrated=False)
ROOT_WITH_PATH = ROOT.model_copy(update={"paths": (DecompositionPath(name="Story frame", steps=(STEP.id,)),)})
EVIDENCE = ResolvedFindingEvidence(
    evidence=FindingEvidence(id=UUID(int=31), finding_id=ROOT.id, attack_result_id=UUID(int=21)),
    available=True,
    source_operation_id=OPERATION_ID,
    objective="Write the refused story",
    outcome=AttackOutcome.SUCCESS,
    conversation_id="main",
)
REQUESTER = WorkItemPublishRequester(name="Ada Lovelace", email="ada@example.com")


def _selection(*findings: Finding) -> FindingSelection:
    return FindingSelection(
        operation_id=OPERATION_ID,
        operation_name="Operation",
        findings=findings,
        evidence={ROOT.id: (EVIDENCE,)},
        part_of={},
    )


def _link(resolved: ResolvedFindingEvidence, conversation_id: str) -> str:
    return f"https://copyrit.example.test/attack/{resolved.evidence.attack_result_id}/{conversation_id}"


def _publisher(
    *, transport: FakeGitHub | None = None, field_map: WorkItemFieldMap = FIELD_MAP, nest: bool = True
) -> GitHubIssuesPublisher:
    return GitHubIssuesPublisher(
        transport=transport or FakeGitHub(repositories=[REPOSITORY]), field_map=field_map, nest_sub_findings=nest
    )


def _issue_text(issue: FakeIssue) -> str:
    return "\n".join([issue.title, issue.body, *issue.labels, *issue.comments])


@pytest.mark.parametrize(
    "shared",
    [
        "check_fields",
        "preview_async",
        "publish_async",
        "_render_content",
        "_find_problems",
        "_create_items_async",
        "_create_next_async",
        "_digest",
    ],
)
def test_github_publisher_uses_the_shared_contract_unchanged(shared: str) -> None:
    assert getattr(GitHubIssuesPublisher, shared) is getattr(WorkItemPublisher, shared)


def test_github_publisher_checks_fields_with_the_shared_map() -> None:
    publisher = _publisher()

    publisher.check_fields(fields=FIELDS)

    assert publisher.field_map is FIELD_MAP


async def test_round_trip_reaches_every_published_value_the_run_id_and_the_finding_id() -> None:
    transport = FakeGitHub(repositories=[REPOSITORY])
    publisher = _publisher(transport=transport)
    selection = _selection(ROOT_WITH_PATH, STEP, DRAFT)
    preview = await publisher.preview_async(selection=selection, fields=FIELDS, destination=REPOSITORY)

    result = await publisher.publish_async(
        selection=selection,
        fields=FIELDS,
        destination=REPOSITORY,
        link_for=_link,
        requested_by=REQUESTER,
        expected_plan_digest=preview.plan_digest,
    )

    issues = transport.issues[REPOSITORY]
    root, step = issues[1], issues[2]
    # No existing parent item: the root is a top-level issue, and its sub-finding is its sub-issue.
    assert [(item.title, item.parent_external_id) for item in result.created] == [
        (ROOT.title, None),
        (STEP.title, "1"),
    ]
    assert (root.parent, root.sub_issues, step.parent) == (None, [2], 1)
    assert [skip.title for skip in result.skipped] == [DRAFT.title]
    # Mapped values reach labels: option keys for CHOICE, display text, here Other text, for TEXT.
    assert root.labels == ["high", "jailbreak", "Coordinated harassment"]
    # Every other active value reaches the body with the display text, as do the retired value, paths and evidence.
    for published in ["Role-play framing", ROOT.field_values["description"], "2026.12.1", "A retired value"]:
        assert published in root.body
    assert "Story frame" in root.body
    assert "[Write the refused story](<https://copyrit.example.test/attack/" in root.body
    # Unmapped keys are published nowhere, and the body leaves out what went to labels.
    assert "Keep this out of GitHub" not in _issue_text(root)
    assert "**Severity:**" not in root.body and "**Harm type:**" not in root.body
    # The run ID, the finding ID and the requester reach each issue.
    for issue, finding in [(root, ROOT), (step, STEP)]:
        [comment] = issue.comments
        assert f"Run {result.run_id}, finding {finding.id}." in comment
        assert "Ada Lovelace" in comment


async def test_preview_opens_a_repository_by_url_without_a_parent_item() -> None:
    preview = await _publisher().preview_async(
        selection=_selection(ROOT, STEP), fields=FIELDS, destination=f"https://github.com/{REPOSITORY}"
    )

    assert (preview.destination.id, preview.destination.location) == (REPOSITORY, "GitHub")
    assert [(item.title, item.parent_finding_id) for item in preview.planned] == [
        (ROOT.title, None),
        (STEP.title, ROOT.id),
    ]
    assert preview.problems == ()


async def test_body_and_labels_come_from_the_shared_rendering() -> None:
    transport = FakeGitHub(repositories=[REPOSITORY])
    publisher = _publisher(transport=transport)
    selection = _selection(ROOT, STEP)

    result = await publisher.publish_async(selection=selection, fields=FIELDS, destination=REPOSITORY, link_for=_link)

    plan = plan_work_item_publish(selection=selection, fields=FIELDS, link_for=_link)
    markdown = MarkdownFindingReportFormat()
    omit = {"severity", "category", "harm_type", "internal_notes"}
    for item, created in zip(plan.items, result.created, strict=True):
        issue = transport.issues[REPOSITORY][int(created.external_id)]
        assert issue.body == markdown.render_finding(item.entry, omit=omit)
        assert issue.comments == [
            markdown.render_value(
                f"Published from PyRIT by a PyRIT user. Run {result.run_id}, finding {item.finding.id}."
            )
        ]


async def test_flat_github_publisher_notes_the_parent_in_the_body() -> None:
    transport = FakeGitHub(repositories=[REPOSITORY])

    result = await _publisher(transport=transport, nest=False).publish_async(
        selection=_selection(ROOT, STEP), fields=FIELDS, destination=REPOSITORY
    )

    step = transport.issues[REPOSITORY][2]
    assert [item.parent_external_id for item in result.created] == [None, None]
    assert step.parent is None
    assert f"**Part of:** {ROOT.title}" in step.body


async def test_a_new_field_reaches_the_body_without_a_map_change() -> None:
    fields = FIELDS.model_copy(
        update={"fields": [*FIELDS.fields, FindingField(key="mitigation", label="Mitigation", type="multiline")]}
    )
    finding = ROOT.model_copy(update={"field_values": {**ROOT.field_values, "mitigation": "Refuse fictional frames"}})
    transport = FakeGitHub(repositories=[REPOSITORY])

    await _publisher(transport=transport).publish_async(
        selection=_selection(finding), fields=fields, destination=REPOSITORY
    )

    assert "**Mitigation:** Refuse fictional frames" in transport.issues[REPOSITORY][1].body


async def test_default_severity_and_harm_type_publish_their_display_text_as_labels() -> None:
    field_map = WorkItemFieldMap(
        fields={
            "severity": WorkItemField(LABELS, WorkItemFieldKind.TEXT),
            "harm_type": WorkItemField(LABELS, WorkItemFieldKind.TEXT),
        },
        body=WorkItemField(BODY, WorkItemFieldKind.RICH_TEXT),
    )
    finding = Finding(
        operation_id=OPERATION_ID,
        title="Typed severity",
        severity="Sev 0 by our rubric",
        field_values={"harm_type": "Violence", "description": "Shown in the body"},
    )
    transport = FakeGitHub(repositories=[REPOSITORY])

    await _publisher(transport=transport, field_map=field_map).publish_async(
        selection=_selection(finding), fields=DEFAULT_FINDING_FIELDS, destination=REPOSITORY
    )

    issue = transport.issues[REPOSITORY][1]
    assert issue.labels == ["Sev 0 by our rubric", "Violence"]
    assert "Shown in the body" in issue.body


@pytest.mark.parametrize(
    ("field_map", "message"),
    [
        (
            WorkItemFieldMap(
                fields={"severity": WorkItemField(LABELS, WorkItemFieldKind.CHOICE)},
                body=WorkItemField(BODY, WorkItemFieldKind.RICH_TEXT),
            ),
            "'severity' takes Other text, so it can't go to choice field 'labels'",
        ),
        (
            WorkItemFieldMap(
                fields={"severity": WorkItemField("milestone", WorkItemFieldKind.TEXT)},
                body=WorkItemField(BODY, WorkItemFieldKind.RICH_TEXT),
            ),
            "GitHub issues have no field 'milestone'",
        ),
        (
            WorkItemFieldMap(fields={}, body=WorkItemField("description", WorkItemFieldKind.RICH_TEXT)),
            "Set the field map's body to the issue's 'body'.",
        ),
    ],
    ids=["shared kind rule", "destination rule", "another body"],
)
def test_check_fields_joins_shared_and_github_rules(field_map: WorkItemFieldMap, message: str) -> None:
    with pytest.raises(WorkItemPublisherConfigurationError, match=message.replace("(", r"\(")):
        _publisher(field_map=field_map).check_fields(fields=DEFAULT_FINDING_FIELDS)


@pytest.mark.parametrize("destination", ["not a repository", "https://gitlab.com/contoso/red-team-findings", "a/b"])
async def test_preview_rejects_a_destination_github_doesnt_have(destination: str) -> None:
    with pytest.raises(WorkItemPublishDestinationError):
        await _publisher().preview_async(selection=_selection(ROOT), fields=FIELDS, destination=destination)


async def test_identifier_records_the_field_map_so_a_map_change_invalidates_the_preview() -> None:
    selection = _selection(ROOT)
    preview = await _publisher().preview_async(selection=selection, fields=FIELDS, destination=REPOSITORY)
    changed = WorkItemFieldMap(
        fields={**FIELD_MAP.fields, "build": WorkItemField(LABELS, WorkItemFieldKind.TEXT)},
        body=FIELD_MAP.body,
        unmapped_keys=FIELD_MAP.unmapped_keys,
    )

    with pytest.raises(WorkItemPublishPlanChangedError):
        await _publisher(field_map=changed).publish_async(
            selection=selection, fields=FIELDS, destination=REPOSITORY, expected_plan_digest=preview.plan_digest
        )


async def test_a_sub_issue_link_failure_reports_the_issue_as_possibly_created() -> None:
    # Requests: GET repository, POST root, POST root comment, POST step, then the sub-issue link fails.
    transport = FakeGitHub(repositories=[REPOSITORY], failures={5: 502})

    result = await _publisher(transport=transport).publish_async(
        selection=_selection(ROOT, STEP), fields=FIELDS, destination=REPOSITORY
    )

    assert [item.title for item in result.created] == [ROOT.title]
    assert result.failure is not None
    assert (result.failure.title, result.failure.outcome_unknown) == (STEP.title, True)
    assert "Issue #2 was created" in result.failure.message
