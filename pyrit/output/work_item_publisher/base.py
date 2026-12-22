# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The contract every work-item publisher follows: preview where findings go, then publish and report every outcome."""

import asyncio
import logging
from abc import abstractmethod
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from time import monotonic
from typing import Generic, TypeVar
from uuid import UUID, uuid4

from pyrit.models import (
    Finding,
    FindingFields,
    FindingValuesError,
    Identifiable,
    ResolvedFindingEvidence,
    WorkItemPublishDestination,
    WorkItemPublishedItem,
    WorkItemPublisherInfo,
    WorkItemPublishFailure,
    WorkItemPublishPreview,
    WorkItemPublishProblem,
    WorkItemPublishReference,
    WorkItemPublishRequester,
    WorkItemPublishResult,
)
from pyrit.output.finding_report.format import TextFindingReportFormat
from pyrit.output.finding_report.report import FindingSelection
from pyrit.output.work_item_publisher.errors import (
    WorkItemPublishCreateError,
    WorkItemPublishDeadlineError,
    WorkItemPublisherConfigurationError,
    WorkItemPublishPlanChangedError,
    WorkItemPublishValidationError,
)
from pyrit.output.work_item_publisher.mapping import (
    WorkItemContent,
    WorkItemFieldKind,
    WorkItemFieldMap,
    WorkItemFieldValue,
    _field_sources,
    _options_at,
)
from pyrit.output.work_item_publisher.plan import WorkItemPublishPlan, WorkItemPublishPlanItem, plan_work_item_publish

logger = logging.getLogger(__name__)

ContextT = TypeVar("ContextT")


class WorkItemPublisher(Identifiable, Generic[ContextT]):
    """
    Creates one item per selected finding in a tracker, such as Azure DevOps, Jira, GitHub Issues or Linear.

    ``preview_async`` shows where every finding would go and writes nothing. ``publish_async`` creates the items one
    at a time, parents first, and stops at the first failure. Until it first asks a subclass to create an item,
    errors propagate. From then on, every outcome is in the result and only cancellation escapes, except that running
    out of time before the first item is created raises ``WorkItemPublishDeadlineError``.

    The base class owns the shared steps: the field map's coverage check, planning, value checks, the plan digest,
    rendering, the create loop, outcome accounting and the run summary. It renders each ``RICH_TEXT`` value and the
    body with the subclass's ``item_format`` and passes the finished values to ``_create_item_async``, so a subclass
    writes no markup and doesn't decide what the body leaves out.

    Subclasses implement ``info``, ``item_format``, ``_open_destination_async``, ``_create_item_async`` and
    ``_build_identifier``, and may override ``nest_sub_findings``, ``_check_plan`` and ``_destination_field_errors``.
    Each created item records ``_publish_note``. ``ContextT`` is what ``_open_destination_async`` returns for
    ``_create_item_async``. A publisher keeps no per-call state, so one instance can serve concurrent callers.
    """

    STOPPED_FOR_TIME: str = (
        "Stopped to stay within the time limit. Publish the findings that weren't attempted again. A sub-finding "
        'published again without its parent goes to the top level of the destination, with a "Part of" note.'
    )
    """
    The stopped reason when the deadline passes.

    Only a parent planned in the same run takes a sub-finding under its new item, so a sub-finding published again
    without its parent goes to the top level with a "Part of" note naming the parent. Publication records, a listed
    follow-up, will let a later run nest it under the item an earlier run created.
    """

    PUBLISH_NOTE: str = "Published from PyRIT by {requester}. Run {run_id}, finding {finding_id}."
    """The note each created item records, as ``_publish_note`` fills it in."""

    UNKNOWN_REQUESTER: str = "a PyRIT user"
    """Who ``PUBLISH_NOTE`` names when the publish has no requester with a name or email."""

    UNEXPECTED_FAILURE: str = (
        "An unexpected error ({error_type}) stopped the run while creating this item. It might exist anyway; check the "
        "destination before publishing it again."
    )
    """
    The failure message for an error that ``_create_item_async`` doesn't classify.

    ``{error_type}`` is the exception's type name, such as ``TimeoutError``, so an operator can tell a timeout from a
    bug without the server log. The exception's text is never included, because it may hold the service's message.
    """

    def __init__(self, *, field_map: WorkItemFieldMap) -> None:
        """
        Initialize the publisher with where each finding value goes.

        Args:
            field_map (WorkItemFieldMap): The native field, the body or ``unmapped_keys`` for each finding field and
                level key, including ``severity``.
        """
        self._field_map = field_map

    @property
    def field_map(self) -> WorkItemFieldMap:
        """Where each finding value goes."""
        return self._field_map

    @property
    @abstractmethod
    def info(self) -> WorkItemPublisherInfo:
        """How a surface names this publisher's tracker and asks for its destination."""

    @property
    @abstractmethod
    def item_format(self) -> TextFindingReportFormat:
        """
        The text format the destination's rich text takes, such as HTML or Markdown.

        The destination dictates it, so each publisher class declares it rather than a deployment choosing it.
        """

    @property
    def nest_sub_findings(self) -> bool:
        """
        Whether a sub-finding goes under its planned parent's new item rather than the top of the destination.

        False by default, because trackers differ in how they handle nested items: each finding goes to the top of the
        destination, and a sub-finding's body names its parent in a "Part of" note. A subclass whose destination
        handles nesting may turn it on.
        """
        return False

    def check_fields(self, *, fields: FindingFields) -> None:
        """
        Check that this publisher can represent every active finding field.

        Every field and cascade level, including ``severity``, that isn't mapped or in ``unmapped_keys`` goes into the
        body. Every mapped or unmapped key must be a finding field or level, and each mapped key must fit its native
        field's kind. ``_destination_field_errors`` adds the destination's own rules.

        Args:
            fields (FindingFields): The active finding fields.

        Raises:
            WorkItemPublisherConfigurationError: Listing every key or field that breaks a rule.
        """
        errors = [*self._field_map.coverage_errors(fields), *self._destination_field_errors(fields=fields)]
        if errors:
            raise WorkItemPublisherConfigurationError(
                f"{type(self).__name__} can't publish these finding fields. " + " ".join(errors)
            )

    async def preview_async(
        self,
        *,
        selection: FindingSelection,
        fields: FindingFields,
        destination: str,
        deadline: float | None = None,
    ) -> WorkItemPublishPreview:
        """
        Show where every selected finding would go, without writing anything.

        The destination is opened even when there are problems, so one preview shows everything to fix. Nothing a
        preview returns depends on evidence links, so it takes no link builder.

        Args:
            selection (FindingSelection): The selected findings with their evidence.
            fields (FindingFields): The active finding fields.
            destination (str): Where new items go, as the user wrote it.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish. Defaults to None,
                for no overall limit.

        Returns:
            WorkItemPublishPreview: The destination, the planned findings, the skipped findings, the problems and the
                plan digest that ``publish_async`` checks.

        Raises:
            WorkItemPublisherConfigurationError: If the publisher can't represent the fields.
            WorkItemPublishDestinationError: If the destination is invalid, missing or not one the publisher takes.
            WorkItemPublisherUnavailableError: If the destination's service can't be used.
            WorkItemPublishDeadlineError: If too little time is left.
        """
        self.check_fields(fields=fields)
        plan = plan_work_item_publish(selection=selection, fields=fields, nest_sub_findings=self.nest_sub_findings)
        contents = tuple(self._render_content(item) for item in plan.items)
        problems = self._find_problems(plan=plan, contents=contents, fields=fields)
        opened, _ = await self._open_async(destination=destination, deadline=deadline)
        return WorkItemPublishPreview(
            destination=opened,
            planned=tuple(item.preview for item in plan.items),
            skipped=plan.skipped,
            problems=tuple(problems),
            plan_digest=self._digest(plan=plan, destination=destination),
        )

    async def publish_async(
        self,
        *,
        selection: FindingSelection,
        fields: FindingFields,
        destination: str,
        link_for: Callable[[ResolvedFindingEvidence, str], str] | None = None,
        requested_by: WorkItemPublishRequester | None = None,
        expected_plan_digest: str | None = None,
        deadline: float | None = None,
    ) -> WorkItemPublishResult:
        """
        Create an item for each planned finding, parents first, and report every finding's outcome.

        The run stops at the first failure and writes one WARNING summary line, without names, emails, titles or
        field values. Each item records the run ID and its finding ID, as the subclass decides.

        Args:
            selection (FindingSelection): The selected findings with their evidence.
            fields (FindingFields): The active finding fields.
            destination (str): Where new items go, as the user wrote it.
            link_for (Callable[[ResolvedFindingEvidence, str], str] | None): Builds the link for evidence whose
                conversation can be opened, as ``build_finding_report`` takes it: each link must be an absolute
                ``http`` or ``https`` URL. Defaults to None, for evidence without links. Links don't change the plan
                digest, so a preview's digest still matches.
            requested_by (WorkItemPublishRequester | None): The person the publish is for, passed to each create.
                Defaults to None.
            expected_plan_digest (str | None): The digest that ``preview_async`` returned. Defaults to None, which
                skips the comparison.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish. Defaults to None,
                for no overall limit.

        Returns:
            WorkItemPublishResult: The run ID and every finding's outcome.

        Raises:
            WorkItemPublishPlanChangedError: If the planned or skipped findings, their parents, the destination or the
                publisher changed since the preview that returned ``expected_plan_digest``.
            WorkItemPublishValidationError: If any planned finding has a problem.
            WorkItemPublisherConfigurationError: If the publisher can't represent the fields.
            WorkItemPublishDestinationError: If the destination is invalid, missing or not one the publisher takes.
            WorkItemPublisherUnavailableError: If the destination's service can't be used.
            WorkItemPublishDeadlineError: If the time runs out before the first item is created: when too little time
                is left to open the destination, when the deadline passes before the first create, or when the first
                create raises it. Once an item is created, running out of time stops the run instead: the result's
                ``stopped_reason`` is ``STOPPED_FOR_TIME`` and the rest are in ``not_attempted``.
            ValueError: If ``link_for`` returns a link that ``FindingReportEvidence`` rejects. Planning builds the
                links, so this is raised before the destination is opened and nothing is created.
        """
        self.check_fields(fields=fields)
        plan = plan_work_item_publish(
            selection=selection, fields=fields, link_for=link_for, nest_sub_findings=self.nest_sub_findings
        )
        if expected_plan_digest is not None and expected_plan_digest != self._digest(
            plan=plan, destination=destination
        ):
            raise WorkItemPublishPlanChangedError
        contents = tuple(self._render_content(item) for item in plan.items)
        problems = self._find_problems(plan=plan, contents=contents, fields=fields)
        if problems:
            raise WorkItemPublishValidationError(problems=problems)
        run_id = uuid4().hex
        opened, context = await self._open_async(destination=destination, deadline=deadline)
        run = _PublishRun(run_id=run_id, publisher=type(self).__name__, plan=plan, destination=opened)
        await self._create_items_async(
            run=run, contents=contents, context=context, requested_by=requested_by, deadline=deadline
        )
        return run.result()

    def _destination_field_errors(self, *, fields: FindingFields) -> list[str]:
        """
        List the destination's own rules that the field map breaks, beyond the shared coverage and kinds.

        Finds nothing by default. It runs before the destination is opened, so a subclass checks only rules it knows
        without asking the destination, for example that a ``RICH_TEXT`` key targets an HTML field. Matching option
        keys to a tracker's allowed values is the deployment's configuration.

        Args:
            fields (FindingFields): The active finding fields.

        Returns:
            list[str]: One sentence per problem, or none.
        """
        return []

    def _check_plan(
        self, *, plan: WorkItemPublishPlan, contents: tuple[WorkItemContent, ...], fields: FindingFields
    ) -> list[WorkItemPublishProblem]:
        """
        Report what the destination can't accept, beyond the finding fields' own rules. Finds nothing by default.

        Check ``contents`` rather than rendering the values again, so the check sees exactly what each create sends.

        Args:
            plan (WorkItemPublishPlan): The planned findings.
            contents (tuple[WorkItemContent, ...]): The finished values and body of each planned finding, in plan
                order, as ``_create_item_async`` receives them.
            fields (FindingFields): The active finding fields.

        Returns:
            list[WorkItemPublishProblem]: The problems, in plan order.
        """
        return []

    @abstractmethod
    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[WorkItemPublishDestination, ContextT]:
        """
        Parse and read the destination.

        Args:
            destination (str): The destination as the user wrote it.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish, or None.

        Returns:
            tuple[WorkItemPublishDestination, ContextT]: The destination, and a context for this call that is passed to
                ``_create_item_async``. The context must not hold open resources, because nothing closes it.

        Raises:
            WorkItemPublishDestinationError: If the destination is invalid, missing or not one the publisher takes.
            WorkItemPublisherUnavailableError: If the destination's service can't be used.
            WorkItemPublishDeadlineError: If too little time is left.
        """

    @abstractmethod
    async def _create_item_async(
        self,
        *,
        item: WorkItemPublishPlanItem,
        content: WorkItemContent,
        parent_external_id: str | None,
        context: ContextT,
        run_id: str,
        requested_by: WorkItemPublishRequester | None,
        deadline: float | None,
    ) -> WorkItemPublishedItem:
        """
        Create one item, writing ``_publish_note`` where the destination keeps such notes, such as a history.

        Args:
            item (WorkItemPublishPlanItem): The planned finding. Write its title from ``item.entry.title``.
            content (WorkItemContent): The finished native field values and body, rendered in ``item_format``.
            parent_external_id (str | None): The new item of the finding's parent to create it under, or None for
                the top level of the destination.
            context (ContextT): The context that ``_open_destination_async`` returned.
            run_id (str): The run's ID.
            requested_by (WorkItemPublishRequester | None): The person the publish is for, or None.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish, or None.

        Returns:
            WorkItemPublishedItem: The created item.

        Raises:
            WorkItemPublishDeadlineError: Only before sending anything, if too little time is left.
            WorkItemPublishCreateError: If the item couldn't be created. Set ``outcome_unknown=False`` only when
                nothing was sent or the response proves that nothing was created.
        """

    def _publish_note(
        self, *, item: WorkItemPublishPlanItem, run_id: str, requested_by: WorkItemPublishRequester | None
    ) -> str:
        """
        Write the note that records who the publish is for, the run ID and the finding ID, in ``item_format``.

        The requester is named by name and email, by whichever of them isn't blank, or as ``UNKNOWN_REQUESTER``.

        Args:
            item (WorkItemPublishPlanItem): The planned finding.
            run_id (str): The run's ID.
            requested_by (WorkItemPublishRequester | None): The person the publish is for, or None.

        Returns:
            str: ``PUBLISH_NOTE``, filled in and rendered with ``item_format.render_value``.
        """
        name = _non_blank(requested_by.name) if requested_by else None
        email = _non_blank(requested_by.email) if requested_by else None
        requester = f"{name} ({email})" if name and email else name or email or self.UNKNOWN_REQUESTER
        note = self.PUBLISH_NOTE.format(requester=requester, run_id=run_id, finding_id=item.finding.id)
        return self.item_format.render_value(note)

    def _render_content(self, item: WorkItemPublishPlanItem) -> WorkItemContent:
        entry = item.entry
        display = {value.key: value.value for value in (entry.severity, *entry.fields) if value.key is not None}
        stored = {**item.finding.field_values, "severity": item.finding.severity}
        values = []
        for key, target in self._field_map.fields.items():
            value = stored.get(key, "") if target.kind == WorkItemFieldKind.CHOICE else display.get(key, "")
            if not value.strip():
                continue
            if target.kind == WorkItemFieldKind.RICH_TEXT:
                value = self.item_format.render_value(value)
            values.append(WorkItemFieldValue(key=key, field=target, value=value))
        body = self.item_format.render_finding(entry, omit=self._field_map.body_omit)
        return WorkItemContent(values=tuple(values), body=body)

    def _find_problems(
        self, *, plan: WorkItemPublishPlan, contents: tuple[WorkItemContent, ...], fields: FindingFields
    ) -> list[WorkItemPublishProblem]:
        problems = [
            WorkItemPublishProblem(finding_id=item.finding.id, title=item.finding.title, message=message)
            for item in plan.items
            for message in self._value_problems(finding=item.finding, fields=fields)
        ]
        positions = {item.finding.id: index for index, item in enumerate(plan.items)}
        # A stable sort keeps each finding's value problem before its destination problems.
        return sorted(
            [*problems, *self._check_plan(plan=plan, contents=contents, fields=fields)],
            key=lambda problem: positions.get(problem.finding_id, len(positions)),
        )

    def _value_problems(self, *, finding: Finding, fields: FindingFields) -> list[str]:
        """
        Check a saved finding's values as an edit that keeps them does, then the options its ``CHOICE`` fields need.

        A value saved under an option that has since been removed, or typed before its field became a number, stays
        valid, as on an edit and in the exports, so it may go to the body or a ``TEXT`` or ``RICH_TEXT`` field. A
        ``CHOICE`` field takes only the current option keys, so a value going to one must still be an option.

        Returns:
            list[str]: One message per problem, or none.
        """
        # Stored values that no current field uses are published as retired values, not checked.
        values = {key: value for key, value in finding.field_values.items() if key in fields.field_keys}
        try:
            fields.check_values(
                severity=finding.severity,
                field_values=values,
                previous_severity=finding.severity,
                previous_values=finding.field_values,
            )
        except FindingValuesError as exc:
            return [str(exc), *self._choice_problems(finding=finding, fields=fields)]
        return list(self._choice_problems(finding=finding, fields=fields))

    def _choice_problems(self, *, finding: Finding, fields: FindingFields) -> Iterator[str]:
        """
        Find each value going to a ``CHOICE`` field that isn't one of the current option keys at its level.

        Yields:
            str: A message naming the value and its field or level.
        """
        stored = {**finding.field_values, "severity": finding.severity}
        for key, finding_field, depth in _field_sources(fields):
            target = self._field_map.fields.get(key)
            value = stored.get(key, "")
            if target is None or target.kind != WorkItemFieldKind.CHOICE or not value.strip():
                continue
            if all(option.key != value for option in _options_at(options=finding_field.options, depth=depth)):
                label = finding_field.label if depth == 0 else finding_field.levels[depth - 1][1]
                yield f"{label} has no option {value!r}."

    async def _open_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[WorkItemPublishDestination, ContextT]:
        if _deadline_passed(deadline):
            raise WorkItemPublishDeadlineError("The time limit passed before the destination could be opened.")
        return await self._open_destination_async(destination=destination, deadline=deadline)

    async def _create_items_async(
        self,
        *,
        run: "_PublishRun",
        contents: tuple[WorkItemContent, ...],
        context: ContextT,
        requested_by: WorkItemPublishRequester | None,
        deadline: float | None,
    ) -> None:
        try:
            for item, content in zip(run.plan.items, contents, strict=True):
                if not await self._create_next_async(
                    run=run,
                    item=item,
                    content=content,
                    context=context,
                    requested_by=requested_by,
                    deadline=deadline,
                ):
                    return
        except asyncio.CancelledError:
            run.cancelled = True
            raise
        finally:
            logger.warning(run.summary())

    async def _create_next_async(
        self,
        *,
        run: "_PublishRun",
        item: WorkItemPublishPlanItem,
        content: WorkItemContent,
        context: ContextT,
        requested_by: WorkItemPublishRequester | None,
        deadline: float | None,
    ) -> bool:
        if _deadline_passed(deadline):
            run.stop(reason=self.STOPPED_FOR_TIME)
            if not run.created:
                raise WorkItemPublishDeadlineError("The time limit passed before any item could be created.")
            return False
        parent = None if item.parent_finding_id is None else run.external_ids[item.parent_finding_id]
        # Stays set only if the call is cancelled, when its request may already have reached the destination.
        run.in_flight = item
        try:
            published = await self._create_item_async(
                item=item,
                content=content,
                parent_external_id=parent,
                context=context,
                run_id=run.run_id,
                requested_by=requested_by,
                deadline=deadline,
            )
            # Recording stays guarded: once the create has returned, the item may exist, so nothing may escape.
            run.add(item=item, published=_require_published_item(published))
        except WorkItemPublishDeadlineError:
            # Raised only before sending, so this item wasn't created. Before the first item, the caller gets the error.
            run.stop(reason=self.STOPPED_FOR_TIME)
            if not run.created:
                raise
            return False
        except WorkItemPublishCreateError as exc:
            run.fail(item=item, message=str(exc), outcome_unknown=exc.outcome_unknown, diagnostics=exc.diagnostics)
            return False
        except Exception as exc:
            logger.warning("Finding publish run %s stopped on an unexpected error.", run.run_id, exc_info=True)
            message = self.UNEXPECTED_FAILURE.format(error_type=type(exc).__name__)
            run.fail(item=item, message=message, outcome_unknown=True)
            return False
        return True

    def _digest(self, *, plan: WorkItemPublishPlan, destination: str) -> str:
        return plan.digest(identifier_hash=self.get_identifier().hash, destination=destination)


@dataclass
class _PublishRun:
    """One publish run's progress, kept per call so a shared publisher holds no per-call state."""

    run_id: str
    publisher: str
    plan: WorkItemPublishPlan
    destination: WorkItemPublishDestination
    created: list[WorkItemPublishedItem] = field(default_factory=list)
    external_ids: dict[UUID, str] = field(default_factory=dict)
    failure: WorkItemPublishFailure | None = None
    diagnostics: Mapping[str, str] = field(default_factory=dict)
    stopped_reason: str | None = None
    cancelled: bool = False
    in_flight: WorkItemPublishPlanItem | None = None

    def add(self, *, item: WorkItemPublishPlanItem, published: WorkItemPublishedItem) -> None:
        self.created.append(published)
        self.external_ids[item.finding.id] = published.external_id
        self.in_flight = None

    def stop(self, *, reason: str) -> None:
        self.stopped_reason = reason
        self.in_flight = None

    def fail(
        self,
        *,
        item: WorkItemPublishPlanItem,
        message: str,
        outcome_unknown: bool,
        diagnostics: Mapping[str, str] | None = None,
    ) -> None:
        self.failure = WorkItemPublishFailure(
            finding_id=item.finding.id, title=item.finding.title, message=message, outcome_unknown=outcome_unknown
        )
        self.diagnostics = diagnostics or {}
        self.in_flight = None

    @property
    def not_attempted(self) -> tuple[WorkItemPublishPlanItem, ...]:
        finished = len(self.created) + (1 if self.failure is not None else 0)
        return self.plan.items[finished + (1 if self.in_flight is not None else 0) :]

    def result(self) -> WorkItemPublishResult:
        return WorkItemPublishResult(
            run_id=self.run_id,
            destination=self.destination,
            created=tuple(self.created),
            skipped=self.plan.skipped,
            failure=self.failure,
            stopped_reason=self.stopped_reason,
            not_attempted=tuple(
                WorkItemPublishReference(finding_id=item.finding.id, title=item.finding.title)
                for item in self.not_attempted
            ),
        )

    def summary(self) -> str:
        """
        Describe the run in one line for administrators, without names, emails, titles or field values.

        Returns:
            str: The run ID, publisher, destination ID, created IDs, outcome counts, failure and stop.
        """
        created = f"created {len(self.created)}"
        if self.created:
            created += f" ({', '.join(item.external_id for item in self.created)})"
        if self.in_flight is not None:
            created += ", in flight 1 (outcome unknown)"
        if self.failure is None:
            failure = "no failure"
        else:
            failure = f"failure with {'unknown' if self.failure.outcome_unknown else 'known'} outcome"
            if self.diagnostics:
                failure += f" ({', '.join(f'{key} {value}' for key, value in self.diagnostics.items())})"
        stopped = "cancelled" if self.cancelled else "yes" if self.stopped_reason else "no"
        return (
            f"Finding publish run {self.run_id} to destination {self.destination.id} by {self.publisher}: {created}, "
            f"skipped {len(self.plan.skipped)}, not attempted {len(self.not_attempted)}; {failure}; stopped: {stopped}."
        )


def _non_blank(value: str | None) -> str | None:
    return value.strip() if value and value.strip() else None


def _require_published_item(published: object) -> WorkItemPublishedItem:
    """
    Check what ``_create_item_async`` returned before the run records it.

    Returns:
        WorkItemPublishedItem: The created item.

    Raises:
        TypeError: If the hook returned anything else, so the run records an unknown outcome for the item.
    """
    if not isinstance(published, WorkItemPublishedItem):
        raise TypeError(f"_create_item_async returned {type(published).__name__}, not WorkItemPublishedItem.")
    return published


def _deadline_passed(deadline: float | None) -> bool:
    return deadline is not None and monotonic() >= deadline
