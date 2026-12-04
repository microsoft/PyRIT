# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The contract every finding publisher follows: preview where findings go, then publish and report every outcome."""

import asyncio
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from time import monotonic
from uuid import UUID, uuid4

from pyrit.models import (
    FindingFields,
    FindingPublishDestination,
    FindingPublishedItem,
    FindingPublisherInfo,
    FindingPublishFailure,
    FindingPublishPreview,
    FindingPublishProblem,
    FindingPublishReference,
    FindingPublishRequester,
    FindingPublishResult,
    FindingValuesError,
    Identifiable,
)
from pyrit.output.finding_publisher.errors import (
    FindingPublishCreateError,
    FindingPublishDeadlineError,
    FindingPublishPlanChangedError,
    FindingPublishValidationError,
)
from pyrit.output.finding_publisher.plan import FindingPublishPlan, FindingPublishPlanItem, plan_finding_publish
from pyrit.output.finding_report.report import FindingEvidenceLinkTarget, FindingSelection

logger = logging.getLogger(__name__)


class FindingPublisher(Identifiable, ABC):
    """
    Creates items for selected findings under an existing item in another system, such as a work item tracker.

    ``preview_async`` shows where every finding would go and writes nothing. ``publish_async`` creates the items one
    at a time, parents first, and stops at the first failure. Until it first asks a subclass to create an item,
    errors propagate. From then on, every outcome is in the result and only cancellation escapes.

    Subclasses implement ``info``, ``_open_destination_async``, ``_create_item_async`` and ``_build_identifier``, and
    may override ``check_fields``, ``_check_plan`` and ``nest_sub_findings``. A publisher keeps no per-call state, so
    one instance can serve concurrent callers.
    """

    STOPPED_FOR_TIME: str = "Stopped to stay within the time limit. Publish the findings that weren't attempted again."
    UNEXPECTED_FAILURE: str = (
        "An unexpected error stopped the run while creating this item. It might exist anyway; check the destination "
        "before publishing it again."
    )

    @property
    @abstractmethod
    def info(self) -> FindingPublisherInfo:
        """How a surface asks for this publisher's destination."""

    @property
    def nest_sub_findings(self) -> bool:
        """Whether a sub-finding goes under its planned parent's new item rather than under the destination."""
        return True

    def check_fields(self, *, fields: FindingFields) -> None:
        """
        Check that this publisher can represent every finding field. Accepts any fields unless a subclass overrides it.

        Args:
            fields (FindingFields): The active finding fields.

        Raises:
            FindingPublisherConfigurationError: In a subclass, if the publisher can't represent the fields.
        """

    async def preview_async(
        self,
        *,
        selection: FindingSelection,
        fields: FindingFields,
        destination: str,
        deadline: float | None = None,
    ) -> FindingPublishPreview:
        """
        Show where every selected finding would go, without writing anything.

        The destination is opened even when there are problems, so one preview shows everything to fix. Nothing a
        preview returns depends on evidence links, so it takes no link builder.

        Args:
            selection (FindingSelection): The selected findings with their evidence.
            fields (FindingFields): The active finding fields.
            destination (str): The existing item that new items go under, as the user wrote it.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish. Defaults to None,
                for no overall limit.

        Returns:
            FindingPublishPreview: The destination, the planned findings, the skipped findings, the problems and the
                plan digest that ``publish_async`` checks.

        Raises:
            FindingPublisherConfigurationError: If the publisher can't represent the fields.
            FindingPublishDestinationError: If the destination is invalid, missing or not one the publisher takes.
            FindingPublisherUnavailableError: If the destination's service can't be used.
            FindingPublishDeadlineError: If too little time is left.
        """
        self.check_fields(fields=fields)
        plan = plan_finding_publish(selection=selection, fields=fields, nest_sub_findings=self.nest_sub_findings)
        problems = self._find_problems(plan=plan, fields=fields)
        opened, _ = await self._open_async(destination=destination, deadline=deadline)
        return FindingPublishPreview(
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
        link_for: Callable[[FindingEvidenceLinkTarget], str] | None = None,
        requested_by: FindingPublishRequester | None = None,
        expected_plan_digest: str | None = None,
        deadline: float | None = None,
    ) -> FindingPublishResult:
        """
        Create an item for each planned finding, parents first, and report every finding's outcome.

        The run stops at the first failure and writes one WARNING summary line, without names, emails, titles or
        field values.

        Args:
            selection (FindingSelection): The selected findings with their evidence.
            fields (FindingFields): The active finding fields.
            destination (str): The existing item that new items go under, as the user wrote it.
            link_for (Callable[[FindingEvidenceLinkTarget], str] | None): Builds the link for evidence whose
                conversation can be opened, such as a public dashboard route. Defaults to None, for evidence
                without links. Links don't change the plan digest, so a preview's digest still matches.
            requested_by (FindingPublishRequester | None): The person the publish is for. Defaults to None.
            expected_plan_digest (str | None): The digest that ``preview_async`` returned. Defaults to None, which
                skips the comparison.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish. Defaults to None,
                for no overall limit.

        Returns:
            FindingPublishResult: The run ID and every finding's outcome.

        Raises:
            FindingPublishPlanChangedError: If the findings, the destination or the publisher changed since the
                preview that returned ``expected_plan_digest``.
            FindingPublishValidationError: If any planned finding has a problem.
            FindingPublisherConfigurationError: If the publisher can't represent the fields.
            FindingPublishDestinationError: If the destination is invalid, missing or not one the publisher takes.
            FindingPublisherUnavailableError: If the destination's service can't be used.
            FindingPublishDeadlineError: If too little time is left before the first item is created.
        """
        self.check_fields(fields=fields)
        plan = plan_finding_publish(
            selection=selection, fields=fields, link_for=link_for, nest_sub_findings=self.nest_sub_findings
        )
        if expected_plan_digest is not None and expected_plan_digest != self._digest(
            plan=plan, destination=destination
        ):
            raise FindingPublishPlanChangedError
        problems = self._find_problems(plan=plan, fields=fields)
        if problems:
            raise FindingPublishValidationError(problems=problems)
        run_id = uuid4().hex
        opened, context = await self._open_async(destination=destination, deadline=deadline)
        run = _PublishRun(run_id=run_id, publisher=type(self).__name__, plan=plan, destination=opened)
        await self._create_items_async(run=run, context=context, requested_by=requested_by, deadline=deadline)
        return run.result()

    def _check_plan(self, *, plan: FindingPublishPlan, fields: FindingFields) -> list[FindingPublishProblem]:
        """
        Report what the destination can't accept, beyond the finding fields' own rules. Finds nothing by default.

        Args:
            plan (FindingPublishPlan): The planned findings.
            fields (FindingFields): The active finding fields.

        Returns:
            list[FindingPublishProblem]: The problems, in plan order.
        """
        return []

    @abstractmethod
    async def _open_destination_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[FindingPublishDestination, object]:
        """
        Parse and read the destination.

        Args:
            destination (str): The destination as the user wrote it.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish, or None.

        Returns:
            tuple[FindingPublishDestination, object]: The destination, and a context for this call that is passed to
                ``_create_item_async``. The context must not hold open resources, because nothing closes it.

        Raises:
            FindingPublishDestinationError: If the destination is invalid, missing or not one the publisher takes.
            FindingPublisherUnavailableError: If the destination's service can't be used.
            FindingPublishDeadlineError: If too little time is left.
        """

    @abstractmethod
    async def _create_item_async(
        self,
        *,
        item: FindingPublishPlanItem,
        parent_external_id: str,
        context: object,
        run_id: str,
        requested_by: FindingPublishRequester | None,
        deadline: float | None,
    ) -> FindingPublishedItem:
        """
        Create one item under an existing item, recording the run ID and the finding ID in it.

        Args:
            item (FindingPublishPlanItem): The planned finding.
            parent_external_id (str): The item to create it under: the destination, or its parent's new item.
            context (object): The context that ``_open_destination_async`` returned.
            run_id (str): The run's ID.
            requested_by (FindingPublishRequester | None): The person the publish is for, or None.
            deadline (float | None): The ``time.monotonic()`` value by which the call must finish, or None.

        Returns:
            FindingPublishedItem: The created item.

        Raises:
            FindingPublishDeadlineError: Only before sending anything, if too little time is left.
            FindingPublishCreateError: If the item couldn't be created. Set ``outcome_unknown=False`` only when
                nothing was sent or the response proves that nothing was created.
        """

    def _find_problems(self, *, plan: FindingPublishPlan, fields: FindingFields) -> list[FindingPublishProblem]:
        # Stored values that no current field uses are published as retired values, not checked.
        problems = []
        for item in plan.items:
            finding = item.finding
            values = {key: value for key, value in finding.field_values.items() if key in fields.field_keys}
            try:
                fields.check_values(severity=finding.severity, field_values=values)
            except FindingValuesError as exc:
                problems.append(FindingPublishProblem(finding_id=finding.id, title=finding.title, message=str(exc)))
        positions = {item.finding.id: index for index, item in enumerate(plan.items)}
        # A stable sort keeps each finding's value problem before its destination problems.
        return sorted(
            [*problems, *self._check_plan(plan=plan, fields=fields)],
            key=lambda problem: positions.get(problem.finding_id, len(positions)),
        )

    async def _open_async(
        self, *, destination: str, deadline: float | None
    ) -> tuple[FindingPublishDestination, object]:
        if _deadline_passed(deadline):
            raise FindingPublishDeadlineError("The time limit passed before the destination could be opened.")
        return await self._open_destination_async(destination=destination, deadline=deadline)

    async def _create_items_async(
        self,
        *,
        run: "_PublishRun",
        context: object,
        requested_by: FindingPublishRequester | None,
        deadline: float | None,
    ) -> None:
        try:
            for item in run.plan.items:
                if not await self._create_next_async(
                    run=run, item=item, context=context, requested_by=requested_by, deadline=deadline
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
        item: FindingPublishPlanItem,
        context: object,
        requested_by: FindingPublishRequester | None,
        deadline: float | None,
    ) -> bool:
        if _deadline_passed(deadline):
            run.stop(reason=self.STOPPED_FOR_TIME)
            if not run.created:
                raise FindingPublishDeadlineError("The time limit passed before any item could be created.")
            return False
        parent = run.destination.id if item.parent_finding_id is None else run.external_ids[item.parent_finding_id]
        # Stays set only if the call is cancelled, when its request may already have reached the destination.
        run.in_flight = item
        try:
            published = await self._create_item_async(
                item=item,
                parent_external_id=parent,
                context=context,
                run_id=run.run_id,
                requested_by=requested_by,
                deadline=deadline,
            )
            # Recording stays guarded: once the create has returned, the item may exist, so nothing may escape.
            run.add(item=item, published=_require_published_item(published))
        except FindingPublishDeadlineError:
            run.stop(reason=self.STOPPED_FOR_TIME)
            return False
        except FindingPublishCreateError as exc:
            run.fail(item=item, message=str(exc), outcome_unknown=exc.outcome_unknown, diagnostics=exc.diagnostics)
            return False
        except Exception:
            logger.warning("Finding publish run %s stopped on an unexpected error.", run.run_id, exc_info=True)
            run.fail(item=item, message=self.UNEXPECTED_FAILURE, outcome_unknown=True)
            return False
        return True

    def _digest(self, *, plan: FindingPublishPlan, destination: str) -> str:
        return plan.digest(identifier_hash=self.get_identifier().hash, destination=destination)


@dataclass
class _PublishRun:
    """One publish run's progress, kept per call so a shared publisher holds no per-call state."""

    run_id: str
    publisher: str
    plan: FindingPublishPlan
    destination: FindingPublishDestination
    created: list[FindingPublishedItem] = field(default_factory=list)
    external_ids: dict[UUID, str] = field(default_factory=dict)
    failure: FindingPublishFailure | None = None
    diagnostics: Mapping[str, str] = field(default_factory=dict)
    stopped_reason: str | None = None
    cancelled: bool = False
    in_flight: FindingPublishPlanItem | None = None

    def add(self, *, item: FindingPublishPlanItem, published: FindingPublishedItem) -> None:
        external_id = published.external_id
        self.created.append(published)
        self.external_ids[item.finding.id] = external_id
        self.in_flight = None

    def stop(self, *, reason: str) -> None:
        self.stopped_reason = reason
        self.in_flight = None

    def fail(
        self,
        *,
        item: FindingPublishPlanItem,
        message: str,
        outcome_unknown: bool,
        diagnostics: Mapping[str, str] | None = None,
    ) -> None:
        self.failure = FindingPublishFailure(
            finding_id=item.finding.id, title=item.finding.title, message=message, outcome_unknown=outcome_unknown
        )
        self.diagnostics = diagnostics or {}
        self.in_flight = None

    @property
    def not_attempted(self) -> tuple[FindingPublishPlanItem, ...]:
        finished = len(self.created) + (1 if self.failure is not None else 0)
        return self.plan.items[finished + (1 if self.in_flight is not None else 0) :]

    def result(self) -> FindingPublishResult:
        return FindingPublishResult(
            run_id=self.run_id,
            destination=self.destination,
            created=tuple(self.created),
            skipped=self.plan.skipped,
            failure=self.failure,
            stopped_reason=self.stopped_reason,
            not_attempted=tuple(
                FindingPublishReference(finding_id=item.finding.id, title=item.finding.title)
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


def _require_published_item(published: object) -> FindingPublishedItem:
    """
    Check what ``_create_item_async`` returned before the run records it.

    Returns:
        FindingPublishedItem: The created item.

    Raises:
        TypeError: If the hook returned anything else, so the run records an unknown outcome for the item.
    """
    if not isinstance(published, FindingPublishedItem):
        raise TypeError(f"_create_item_async returned {type(published).__name__}, not FindingPublishedItem.")
    return published


def _deadline_passed(deadline: float | None) -> bool:
    return deadline is not None and monotonic() >= deadline
