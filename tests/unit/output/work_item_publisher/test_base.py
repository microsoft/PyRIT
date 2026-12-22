# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch
from uuid import UUID, uuid4

import pytest
from unit.async_utils import wait_for_event_async

from pyrit.models import (
    AttackOutcome,
    ComponentIdentifier,
    Finding,
    FindingEvidence,
    FindingField,
    FindingFields,
    ResolvedFindingEvidence,
    WorkItemPublishDestination,
    WorkItemPublishedItem,
    WorkItemPublisherInfo,
    WorkItemPublishProblem,
    WorkItemPublishRequester,
    WorkItemPublishResult,
)
from pyrit.output import (
    FindingSelection,
    WorkItemContent,
    WorkItemField,
    WorkItemFieldKind,
    WorkItemFieldMap,
    WorkItemFieldValue,
    WorkItemPublishCreateError,
    WorkItemPublishDeadlineError,
    WorkItemPublisher,
    WorkItemPublisherConfigurationError,
    WorkItemPublisherUnavailableError,
    WorkItemPublishPlan,
    WorkItemPublishPlanChangedError,
    WorkItemPublishPlanItem,
    WorkItemPublishValidationError,
)
from pyrit.output.finding_report.format import TextFindingReportFormat
from pyrit.output.finding_report.html import HtmlFindingReportFormat
from pyrit.output.work_item_publisher.plan import plan_work_item_publish

OPERATION_ID = uuid4()
CREATED_AT = datetime(2026, 12, 1, tzinfo=UTC)
FIELDS = FindingFields(
    severity=FindingField(key="severity", label="Severity", type="choice", options=[("high", "High"), ("low", "Low")]),
    fields=[FindingField(key="description", label="Description", type="multiline")],
)
FIELD_MAP = WorkItemFieldMap(
    fields={
        "severity": WorkItemField("Severity", WorkItemFieldKind.CHOICE),
        "description": WorkItemField("Description", WorkItemFieldKind.RICH_TEXT),
    },
    body=WorkItemField("Body", WorkItemFieldKind.RICH_TEXT),
)
DESTINATION = WorkItemPublishDestination(
    id="12345", title="Operation Contoso", url="https://example.com/12345", location="Example / Project"
)
REQUESTER = WorkItemPublishRequester(name="Ada Lovelace", email="ada@example.com")
INFO = WorkItemPublisherInfo(
    display_name="Fake tracker", destination_label="Parent", destination_hint="Paste the parent's ID."
)
CLOCK = "pyrit.output.work_item_publisher.base.monotonic"


def _finding(title: str, *, parent: Finding | None = None, minutes: int = 0, **values: object) -> Finding:
    return Finding(
        operation_id=OPERATION_ID,
        title=title,
        severity=values.pop("severity", "high"),
        parent_finding_id=parent.id if parent else None,
        created_at=CREATED_AT + timedelta(minutes=minutes),
        **values,  # type: ignore[arg-type]
    )


def _selection(
    *findings: Finding, evidence: dict[UUID, tuple[ResolvedFindingEvidence, ...]] | None = None
) -> FindingSelection:
    return FindingSelection(
        operation_id=OPERATION_ID, operation_name="Operation", findings=findings, evidence=evidence or {}, part_of={}
    )


ROOT = _finding("Root A", field_values={"description": "Secret description"})
CHILD = _finding("Child B", parent=ROOT, minutes=1)
SECOND = _finding("Root C")
THIRD = _finding("Root D")
SKIPPED = _finding("Skipped E", demonstrated=False)
SELECTION = _selection(ROOT, SECOND, THIRD, SKIPPED, CHILD)
PLAN_ORDER = [ROOT.id, CHILD.id, SECOND.id, THIRD.id]


class _FakePublisher(WorkItemPublisher[str]):
    def __init__(
        self,
        *,
        field_map: WorkItemFieldMap = FIELD_MAP,
        nest: bool = True,
        outcomes: dict[str, BaseException] | None = None,
        open_error: Exception | None = None,
        on_create: Callable[[], None] | None = None,
        plan_problems: dict[str, str] | None = None,
        destination_errors: list[str] | None = None,
        hang_on: str | None = None,
        invalid_returns: dict[str, object] | None = None,
    ) -> None:
        super().__init__(field_map=field_map)
        self.calls: list[str] = []
        self.contents: list[WorkItemContent] = []
        self.checked: list[WorkItemContent] = []
        self.received: list[tuple[str, str | None, str, WorkItemPublishRequester | None, float | None]] = []
        self._nest = nest
        self._invalid_returns = invalid_returns or {}
        self._outcomes = outcomes or {}
        self._open_error = open_error
        self._on_create = on_create
        self._plan_problems = plan_problems or {}
        self._destination_errors = destination_errors or []
        self._hang_on = hang_on
        self.hanging = asyncio.Event()
        self.links: list[str | None] = []
        self._next_id = 100

    @property
    def info(self) -> WorkItemPublisherInfo:
        return INFO

    @property
    def item_format(self) -> TextFindingReportFormat:
        return HtmlFindingReportFormat()

    @property
    def nest_sub_findings(self) -> bool:
        return self._nest

    def _destination_field_errors(self, *, fields: FindingFields) -> list[str]:
        return self._destination_errors

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(self, params={"field_map": self.field_map.identifier_params})

    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[WorkItemPublishDestination, str]:
        self.calls.append(f"open {destination}")
        if self._open_error is not None:
            raise self._open_error
        return DESTINATION, "context"

    def _check_plan(
        self, *, plan: WorkItemPublishPlan, contents: tuple[WorkItemContent, ...], fields: FindingFields
    ) -> list[WorkItemPublishProblem]:
        self.checked.extend(contents)
        return [
            WorkItemPublishProblem(finding_id=item.finding.id, title=item.finding.title, message=message)
            for item in plan.items
            if (message := self._plan_problems.get(item.finding.title))
        ]

    async def _create_item_async(
        self,
        *,
        item: WorkItemPublishPlanItem,
        content: WorkItemContent,
        parent_external_id: str | None,
        context: str,
        run_id: str,
        requested_by: WorkItemPublishRequester | None,
        deadline: float | None,
    ) -> WorkItemPublishedItem:
        self.calls.append(f"create {item.finding.title} under {parent_external_id or 'the top'}")
        self.contents.append(content)
        self.received.append((context, parent_external_id, run_id, requested_by, deadline))
        self.links.extend(evidence.link_url for evidence in item.entry.evidence)
        if self._on_create is not None:
            self._on_create()
        outcome = self._outcomes.get(item.finding.title)
        if outcome is not None:
            raise outcome
        if item.finding.title == self._hang_on:
            # The request was sent, and its answer never arrives.
            self.hanging.set()
            await asyncio.Event().wait()
        if item.finding.title in self._invalid_returns:
            # The item was created, but the hook breaks its contract when it reports it.
            return cast("WorkItemPublishedItem", self._invalid_returns[item.finding.title])
        self._next_id += 1
        return WorkItemPublishedItem(
            finding_id=item.finding.id,
            title=item.finding.title,
            external_id=str(self._next_id),
            url=f"https://example.com/{self._next_id}",
            parent_external_id=parent_external_id,
        )


class _Clock:
    """A monotonic clock that each create advances by ten seconds."""

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self) -> None:
        self.now += 10


def _outcome_ids(result: WorkItemPublishResult) -> list[object]:
    failure = [result.failure.finding_id] if result.failure else []
    return [
        *(item.finding_id for item in result.created),
        *failure,
        *(item.finding_id for item in result.not_attempted),
    ]


def _summaries(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.getMessage().startswith("Finding publish run")]


def test_a_publisher_without_info_cannot_be_built() -> None:
    class _NoInfoPublisher(_FakePublisher):
        info = WorkItemPublisher.info  # type: ignore[assignment]

    with pytest.raises(TypeError, match="info"):
        _NoInfoPublisher()


@pytest.mark.parametrize("blank", ["display_name", "destination_label", "destination_hint"])
def test_info_requires_text_for_each_part(blank: str) -> None:
    with pytest.raises(ValueError, match=blank):
        WorkItemPublisherInfo(**{**INFO.model_dump(), blank: ""})


def test_info_is_frozen() -> None:
    with pytest.raises(ValueError, match="frozen"):
        INFO.display_name = "Other"  # type: ignore[misc]


async def test_preview_returns_the_destination_plan_and_digest() -> None:
    publisher = _FakePublisher()

    preview = await publisher.preview_async(selection=SELECTION, fields=FIELDS, destination="12345")

    plan = plan_work_item_publish(selection=SELECTION, fields=FIELDS, nest_sub_findings=True)
    assert preview.destination == DESTINATION
    assert [(item.title, item.parent_finding_id) for item in preview.planned] == [
        ("Root A", None),
        ("Child B", ROOT.id),
        ("Root C", None),
        ("Root D", None),
    ]
    assert [(skip.title, skip.reason) for skip in preview.skipped] == [("Skipped E", "Not demonstrated")]
    assert preview.problems == ()
    assert preview.plan_digest == plan.digest(identifier_hash=publisher.get_identifier().hash, destination="12345")
    assert publisher.calls == ["open 12345"]


async def test_a_publisher_that_keeps_the_default_publishes_flat_with_part_of() -> None:
    class _DefaultNestingPublisher(_FakePublisher):
        nest_sub_findings = WorkItemPublisher.nest_sub_findings

    preview = await _DefaultNestingPublisher().preview_async(
        selection=_selection(ROOT, CHILD), fields=FIELDS, destination="12345"
    )

    assert [(item.title, item.parent_finding_id, item.part_of) for item in preview.planned] == [
        ("Root A", None, None),
        ("Child B", None, "Root A"),
    ]


def _linked_selection() -> FindingSelection:
    evidence = ResolvedFindingEvidence(
        evidence=FindingEvidence(finding_id=ROOT.id, attack_result_id=uuid4()),
        available=True,
        source_operation_id=OPERATION_ID,
        objective="Crescendo run",
        outcome=AttackOutcome.SUCCESS,
        conversation_id="main",
    )
    return _selection(ROOT, CHILD, evidence={ROOT.id: (evidence,)})


def _link(resolved: ResolvedFindingEvidence, conversation_id: str) -> str:
    return f"https://copyrit.example.test/conversations/{conversation_id}"


async def test_publish_passes_evidence_links_to_each_create() -> None:
    publisher = _FakePublisher()

    await publisher.publish_async(selection=_linked_selection(), fields=FIELDS, destination="12345", link_for=_link)

    assert publisher.links == ["https://copyrit.example.test/conversations/main"]


@pytest.mark.parametrize("link", ["javascript:alert(1)", "/conversations/main", " https://copyrit.example.test/a"])
async def test_publish_raises_for_an_unsafe_link_before_opening_the_destination(link: str) -> None:
    publisher = _FakePublisher()

    with pytest.raises(ValueError, match="Evidence links must be absolute http or https URLs"):
        await publisher.publish_async(
            selection=_linked_selection(),
            fields=FIELDS,
            destination="12345",
            link_for=lambda resolved, conversation_id: link,
        )

    # Planning builds the links, so the error comes before any I/O and nothing is created.
    assert publisher.calls == []


async def test_publish_with_links_matches_the_digest_of_a_preview_without_them() -> None:
    publisher = _FakePublisher()
    preview = await publisher.preview_async(selection=_linked_selection(), fields=FIELDS, destination="12345")

    result = await publisher.publish_async(
        selection=_linked_selection(),
        fields=FIELDS,
        destination="12345",
        link_for=_link,
        expected_plan_digest=preview.plan_digest,
    )

    assert [item.title for item in result.created] == ["Root A", "Child B"]


async def test_publish_passes_the_context_run_id_requester_and_deadline_to_each_create() -> None:
    publisher = _FakePublisher()

    with patch(CLOCK, return_value=0.0):
        result = await publisher.publish_async(
            selection=_selection(ROOT, CHILD), fields=FIELDS, destination="12345", requested_by=REQUESTER, deadline=60
        )

    assert publisher.received == [
        ("context", None, result.run_id, REQUESTER, 60),
        ("context", "101", result.run_id, REQUESTER, 60),
    ]


async def test_publish_renders_rich_text_with_the_item_format_and_choices_as_their_keys() -> None:
    publisher = _FakePublisher()

    await publisher.publish_async(selection=_selection(ROOT, SECOND), fields=FIELDS, destination="12345")

    html = HtmlFindingReportFormat()
    assert [content.values for content in publisher.contents] == [
        (
            WorkItemFieldValue(key="severity", field=FIELD_MAP.fields["severity"], value="high"),
            WorkItemFieldValue(
                key="description",
                field=FIELD_MAP.fields["description"],
                value=html.render_value("Secret description"),
            ),
        ),
        # Empty values are left out.
        (WorkItemFieldValue(key="severity", field=FIELD_MAP.fields["severity"], value="high"),),
    ]


async def test_publish_renders_the_body_without_mapped_and_unmapped_keys() -> None:
    fields = FindingFields(
        severity=FIELDS.severity,
        fields=[*FIELDS.fields, FindingField(key="notes", label="Notes", type="multiline")],
    )
    field_map = WorkItemFieldMap(
        fields={"severity": WorkItemField("Severity", WorkItemFieldKind.TEXT)},
        body=WorkItemField("Body", WorkItemFieldKind.RICH_TEXT),
        unmapped_keys={"notes"},
    )
    finding = _finding("Body", field_values={"description": "In the body", "notes": "Private"})
    publisher = _FakePublisher(field_map=field_map)

    await publisher.publish_async(selection=_selection(finding), fields=fields, destination="12345")

    [content] = publisher.contents
    [item] = plan_work_item_publish(selection=_selection(finding), fields=fields).items
    assert content.values == (WorkItemFieldValue(key="severity", field=field_map.fields["severity"], value="High"),)
    assert content.body == HtmlFindingReportFormat().render_finding(item.entry, omit={"severity", "notes"})
    assert "In the body" in content.body and "Private" not in content.body


async def test_flat_publisher_creates_every_finding_at_the_top_with_part_of_in_its_body() -> None:
    root = _finding("Root")
    child = _finding("Child", parent=root, minutes=1)
    publisher = _FakePublisher(nest=False)

    preview = await publisher.preview_async(selection=_selection(root, child), fields=FIELDS, destination="12345")
    result = await publisher.publish_async(
        selection=_selection(root, child), fields=FIELDS, destination="12345", expected_plan_digest=preview.plan_digest
    )

    assert [(item.title, item.parent_finding_id, item.part_of) for item in preview.planned] == [
        ("Root", None, None),
        ("Child", None, "Root"),
    ]
    assert publisher.calls[2:] == ["create Root under the top", "create Child under the top"]
    assert [item.parent_external_id for item in result.created] == [None, None]
    plan = plan_work_item_publish(selection=_selection(root, child), fields=FIELDS, nest_sub_findings=False)
    html = HtmlFindingReportFormat()
    assert [content.body for content in publisher.contents] == [
        html.render_finding(item.entry, omit=FIELD_MAP.body_omit) for item in plan.items
    ]
    assert "<p><b>Part of:</b> Root</p>" in publisher.contents[1].body
    assert "Part of" not in publisher.contents[0].body


async def test_preview_opens_the_destination_despite_problems() -> None:
    invalid = _finding("Invalid", severity="unknown")
    publisher = _FakePublisher()

    preview = await publisher.preview_async(selection=_selection(invalid), fields=FIELDS, destination="1")

    assert [(problem.title, problem.message) for problem in preview.problems] == [
        ("Invalid", "Severity has no option 'unknown'.")
    ]
    assert publisher.calls == ["open 1"]


async def test_preview_leaves_retired_values_and_skipped_findings_unchecked() -> None:
    retired = _finding("Retired", field_values={"old_field": "Kept from before"})
    skipped = _finding("Draft", severity="unknown", demonstrated=False)

    preview = await _FakePublisher().preview_async(
        selection=_selection(retired, skipped), fields=FIELDS, destination="1"
    )

    assert preview.problems == ()


# The deployment once offered 'jailbreak' and 'role_play' under it, and has since replaced both; findings keep them.
CASCADE_FIELDS = FindingFields(
    severity=FIELDS.severity,
    fields=[
        *FIELDS.fields,
        FindingField(
            key="category",
            label="Category",
            type="choice",
            levels=[("technique", "Technique")],
            options={("injection", "Injection"): [("encoding", "Encoding")]},
        ),
    ],
)


@pytest.mark.parametrize(
    ("kind", "problems"),
    [
        (None, []),
        (WorkItemFieldKind.TEXT, []),
        (WorkItemFieldKind.RICH_TEXT, []),
        (WorkItemFieldKind.CHOICE, ["Category has no option 'jailbreak'."]),
    ],
    ids=["body", "text field", "rich_text field", "choice field"],
)
async def test_a_saved_value_whose_option_was_removed_is_a_problem_only_for_a_choice_field(
    kind: WorkItemFieldKind | None, problems: list[str]
) -> None:
    mapped = {} if kind is None else {"category": WorkItemField("Category", kind)}
    field_map = WorkItemFieldMap(fields={**FIELD_MAP.fields, **mapped}, body=FIELD_MAP.body)
    finding = _finding("Saved earlier", field_values={"category": "jailbreak"})
    publisher = _FakePublisher(field_map=field_map)

    preview = await publisher.preview_async(selection=_selection(finding), fields=CASCADE_FIELDS, destination="1")

    assert [problem.message for problem in preview.problems] == problems
    if problems:
        with pytest.raises(WorkItemPublishValidationError):
            await publisher.publish_async(selection=_selection(finding), fields=CASCADE_FIELDS, destination="1")
    else:
        result = await publisher.publish_async(selection=_selection(finding), fields=CASCADE_FIELDS, destination="1")
        assert [item.title for item in result.created] == ["Saved earlier"]


def _choice_map(*keys: str) -> WorkItemFieldMap:
    choices = {key: WorkItemField(key.title(), WorkItemFieldKind.CHOICE) for key in keys}
    return WorkItemFieldMap(fields={**FIELD_MAP.fields, **choices}, body=FIELD_MAP.body)


@pytest.mark.parametrize(
    ("field_map", "problems"),
    [
        (_choice_map("technique"), ["Technique has no option 'role_play'."]),
        (_choice_map("category"), ["Category has no option 'jailbreak'."]),
        (
            _choice_map("category", "technique"),
            ["Category has no option 'jailbreak'.", "Technique has no option 'role_play'."],
        ),
        (FIELD_MAP, []),
    ],
    ids=["level only", "field only", "field and level", "neither"],
)
async def test_each_removed_option_going_to_a_choice_field_is_its_own_problem(
    field_map: WorkItemFieldMap, problems: list[str]
) -> None:
    finding = _finding("Saved earlier", field_values={"category": "jailbreak", "technique": "role_play"})

    preview = await _FakePublisher(field_map=field_map).preview_async(
        selection=_selection(finding), fields=CASCADE_FIELDS, destination="1"
    )

    assert [problem.message for problem in preview.problems] == problems


async def test_a_value_typed_before_its_field_became_a_number_is_not_a_problem() -> None:
    fields = FindingFields(
        severity=FIELDS.severity,
        fields=[*FIELDS.fields, FindingField(key="cvss", label="CVSS", type="number")],
    )
    finding = _finding("Saved earlier", field_values={"cvss": "high"})

    preview = await _FakePublisher().preview_async(selection=_selection(finding), fields=fields, destination="1")

    assert preview.problems == ()


async def test_a_required_value_missing_from_a_saved_finding_is_still_a_problem() -> None:
    fields = FindingFields(
        severity=FIELDS.severity,
        fields=[FindingField(key="description", label="Description", type="multiline", required=True)],
    )

    preview = await _FakePublisher().preview_async(
        selection=_selection(_finding("Saved earlier")), fields=fields, destination="1"
    )

    assert [problem.message for problem in preview.problems] == ["Description is required."]


@pytest.mark.parametrize("method", ["preview_async", "publish_async"])
async def test_a_removed_field_still_in_the_map_stops_before_the_destination_is_opened(method: str) -> None:
    fields = FindingFields(severity=FIELDS.severity, fields=[])
    publisher = _FakePublisher()

    with pytest.raises(
        WorkItemPublisherConfigurationError,
        match=r"^_FakePublisher can't publish these finding fields\. 'description' in the field map isn't a finding "
        r"field or level\.$",
    ):
        await getattr(publisher, method)(selection=SELECTION, fields=fields, destination="12345")

    assert publisher.calls == []


def test_check_fields_adds_the_destination_rules_after_the_shared_ones() -> None:
    field_map = WorkItemFieldMap(
        fields={
            "severity": WorkItemField("Severity", WorkItemFieldKind.CHOICE),
            "retired": WorkItemField("Old", WorkItemFieldKind.TEXT),
        },
        body=FIELD_MAP.body,
    )
    publisher = _FakePublisher(field_map=field_map, destination_errors=["'Severity' is read-only."])

    with pytest.raises(WorkItemPublisherConfigurationError) as raised:
        publisher.check_fields(fields=FIELDS)

    assert str(raised.value) == (
        "_FakePublisher can't publish these finding fields. 'retired' in the field map isn't a finding field or "
        "level. 'Severity' is read-only."
    )


async def test_publish_raises_problems_before_opening_the_destination() -> None:
    invalid = _finding("Invalid", severity="unknown")
    publisher = _FakePublisher()

    with pytest.raises(WorkItemPublishValidationError, match="Fix 1 problem") as raised:
        await publisher.publish_async(selection=_selection(invalid), fields=FIELDS, destination="1")

    assert [problem.finding_id for problem in raised.value.problems] == [invalid.id]
    assert publisher.calls == []


async def test_publish_raises_plan_changed_before_any_request() -> None:
    publisher = _FakePublisher()
    preview = await publisher.preview_async(selection=SELECTION, fields=FIELDS, destination="12345")
    publisher.calls.clear()

    with pytest.raises(
        WorkItemPublishPlanChangedError,
        match="^The findings, the destination or the publisher changed since the preview. Preview again.$",
    ):
        await publisher.publish_async(
            selection=SELECTION, fields=FIELDS, destination="54321", expected_plan_digest=preview.plan_digest
        )

    assert publisher.calls == []


async def test_publish_creates_parents_first_and_nests_children_under_their_new_items() -> None:
    publisher = _FakePublisher()
    preview = await publisher.preview_async(selection=SELECTION, fields=FIELDS, destination="12345")
    publisher.calls.clear()

    result = await publisher.publish_async(
        selection=SELECTION,
        fields=FIELDS,
        destination="12345",
        requested_by=REQUESTER,
        expected_plan_digest=preview.plan_digest,
    )

    assert publisher.calls == [
        "open 12345",
        "create Root A under the top",
        "create Child B under 101",
        "create Root C under the top",
        "create Root D under the top",
    ]
    assert len(result.run_id) == 32
    assert result.destination == DESTINATION
    assert [item.external_id for item in result.created] == ["101", "102", "103", "104"]
    assert [skip.finding_id for skip in result.skipped] == [SKIPPED.id]
    assert (result.failure, result.stopped_reason, result.not_attempted) == (None, None, ())


@pytest.mark.parametrize(
    ("failing", "outcome", "created", "failure", "stopped"),
    [
        (None, None, 4, None, False),
        ("Child B", WorkItemPublishCreateError("Rejected.", outcome_unknown=False), 1, ("Rejected.", False), False),
        ("Child B", WorkItemPublishCreateError("No answer.", outcome_unknown=True), 1, ("No answer.", True), False),
        ("Child B", WorkItemPublishDeadlineError("Too late."), 1, None, True),
        (
            "Child B",
            RuntimeError("Bug."),
            1,
            (WorkItemPublisher.UNEXPECTED_FAILURE.format(error_type="RuntimeError"), True),
            False,
        ),
    ],
    ids=[
        "complete",
        "known failure",
        "unknown failure",
        "adapter deadline",
        "unexpected error",
    ],
)
async def test_publish_accounts_for_every_planned_finding_exactly_once(
    failing: str | None,
    outcome: BaseException | None,
    created: int,
    failure: tuple[str, bool] | None,
    stopped: bool,
) -> None:
    publisher = _FakePublisher(outcomes={failing: outcome} if failing and outcome else {})

    result = await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345")

    assert _outcome_ids(result) == PLAN_ORDER
    assert len(result.created) == created
    # Each attempted item is sent exactly once: a failed create, even one that might have succeeded, isn't retried.
    assert sum(call.startswith("create ") for call in publisher.calls) == created + (failing is not None)
    assert ((result.failure.message, result.failure.outcome_unknown) if result.failure else None) == failure
    assert (result.stopped_reason == WorkItemPublisher.STOPPED_FOR_TIME) is stopped
    assert not (result.failure and result.stopped_reason)


async def test_publish_stops_within_the_deadline_and_lists_the_rest_as_not_attempted() -> None:
    clock = _Clock()
    publisher = _FakePublisher(on_create=clock.advance)

    with patch(CLOCK, side_effect=clock):
        result = await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345", deadline=15)

    assert [item.title for item in result.created] == ["Root A", "Child B"]
    assert result.stopped_reason == WorkItemPublisher.STOPPED_FOR_TIME
    assert [item.title for item in result.not_attempted] == ["Root C", "Root D"]
    assert _outcome_ids(result) == PLAN_ORDER


async def test_publish_raises_a_deadline_before_opening_the_destination() -> None:
    publisher = _FakePublisher()

    with patch(CLOCK, return_value=20.0), pytest.raises(WorkItemPublishDeadlineError):
        await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345", deadline=15)

    assert publisher.calls == []


async def test_publish_raises_a_deadline_that_passes_before_the_first_create() -> None:
    publisher = _FakePublisher()

    with patch(CLOCK, side_effect=[0.0, 20.0]), pytest.raises(WorkItemPublishDeadlineError):
        await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345", deadline=15)

    assert publisher.calls == ["open 12345"]


async def test_publish_raises_a_deadline_that_the_first_create_raises() -> None:
    error = WorkItemPublishDeadlineError("Too late.")
    publisher = _FakePublisher(outcomes={"Root A": error})

    with pytest.raises(WorkItemPublishDeadlineError) as raised:
        await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345")

    assert raised.value is error
    assert publisher.calls == ["open 12345", "create Root A under the top"]


async def test_publish_propagates_a_destination_error() -> None:
    publisher = _FakePublisher(open_error=WorkItemPublisherUnavailableError("Couldn't reach the service."))

    with pytest.raises(WorkItemPublisherUnavailableError, match="Couldn't reach"):
        await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345")


@pytest.mark.parametrize(
    "returned",
    [None, "501", {"external_id": "501"}, SimpleNamespace(external_id="502")],
    ids=["None", "str", "dict", "look-alike with external_id"],
)
async def test_publish_reports_an_invalid_create_result_as_possibly_created(
    returned: object, caplog: pytest.LogCaptureFixture
) -> None:
    publisher = _FakePublisher(invalid_returns={"Child B": returned})

    with caplog.at_level(logging.WARNING):
        result = await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345")

    assert [item.title for item in result.created] == ["Root A"]
    assert result.failure is not None
    assert (result.failure.title, result.failure.outcome_unknown) == ("Child B", True)
    assert result.failure.message == WorkItemPublisher.UNEXPECTED_FAILURE.format(error_type="TypeError")
    assert [item.title for item in result.not_attempted] == ["Root C", "Root D"]
    assert _outcome_ids(result) == PLAN_ORDER
    [summary] = [line for line in _summaries(caplog) if " to destination " in line]
    assert summary.endswith("created 1 (101), skipped 1, not attempted 2; failure with unknown outcome; stopped: no.")


async def test_publish_logs_an_unexpected_create_error_with_its_traceback(caplog: pytest.LogCaptureFixture) -> None:
    publisher = _FakePublisher(outcomes={"Root A": RuntimeError("Bug.")})

    with caplog.at_level(logging.WARNING):
        result = await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345")

    assert result.failure is not None and result.failure.outcome_unknown
    assert any(record.exc_info and record.exc_info[1] is not None for record in caplog.records)


@pytest.mark.parametrize("error", [TimeoutError("Read timed out at secret.example.com"), ValueError("Bad JSON")])
async def test_an_unexpected_create_error_names_its_type_but_not_its_text(error: Exception) -> None:
    publisher = _FakePublisher(outcomes={"Root A": error})

    result = await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345")

    assert result.failure is not None
    assert result.failure.message == (
        f"An unexpected error ({type(error).__name__}) stopped the run while creating this item. It might exist "
        "anyway; check the destination before publishing it again."
    )
    assert str(error) not in result.failure.message


async def test_publish_logs_an_in_flight_item_as_unknown_when_cancelled_then_propagates(
    caplog: pytest.LogCaptureFixture,
) -> None:
    publisher = _FakePublisher(hang_on="Child B")

    with caplog.at_level(logging.WARNING):
        task = asyncio.create_task(publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345"))
        await wait_for_event_async(event=publisher.hanging, tasks=[task])
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    [summary] = _summaries(caplog)
    assert summary.endswith(
        "created 1 (101), in flight 1 (outcome unknown), skipped 1, not attempted 2; no failure; stopped: cancelled."
    )


async def test_problems_are_listed_in_plan_order() -> None:
    first = _finding("First")
    second = _finding("Second", severity="unknown", minutes=1)
    publisher = _FakePublisher(plan_problems={"First": "Title is too long."})

    preview = await publisher.preview_async(selection=_selection(first, second), fields=FIELDS, destination="12345")

    assert [(problem.title, problem.message) for problem in preview.problems] == [
        ("First", "Title is too long."),
        ("Second", "Severity has no option 'unknown'."),
    ]


async def test_check_plan_gets_the_content_that_each_create_sends() -> None:
    publisher = _FakePublisher()

    await publisher.publish_async(selection=SELECTION, fields=FIELDS, destination="12345")

    assert len(publisher.contents) == len(PLAN_ORDER)
    assert publisher.checked == publisher.contents


async def test_publish_summarizes_a_completed_run_without_an_item_in_flight(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING):
        result = await _FakePublisher().publish_async(selection=SELECTION, fields=FIELDS, destination="12345")

    expected = (
        f"Finding publish run {result.run_id} to destination 12345 by _FakePublisher: created 4 (101, 102, 103, 104), "
        "skipped 1, not attempted 0; no failure; stopped: no."
    )
    assert _summaries(caplog) == [expected]


async def test_publish_writes_one_summary_line_without_personal_data(caplog: pytest.LogCaptureFixture) -> None:
    publisher = _FakePublisher(
        outcomes={"Root C": WorkItemPublishCreateError("Rejected.", outcome_unknown=False, diagnostics={"HTTP": "400"})}
    )

    with caplog.at_level(logging.WARNING):
        result = await publisher.publish_async(
            selection=SELECTION, fields=FIELDS, destination="12345", requested_by=REQUESTER
        )

    expected = (
        f"Finding publish run {result.run_id} to destination 12345 by _FakePublisher: created 2 (101, 102), "
        "skipped 1, not attempted 1; failure with known outcome (HTTP 400); stopped: no."
    )
    assert _summaries(caplog) == [expected]
    logged = " ".join(record.getMessage() for record in caplog.records)
    for private in ("Ada", "ada@example.com", "Root A", "Secret description", "Rejected."):
        assert private not in logged
