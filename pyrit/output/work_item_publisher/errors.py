# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Errors that work-item publishers raise."""

from collections.abc import Mapping, Sequence

from pyrit.models import WorkItemPublishProblem


class WorkItemPublishError(Exception):
    """
    Base class of finding publishing errors.

    ``diagnostics`` hold what helps an administrator read a log, such as an HTTP status, the service's error code, its
    rate-limit headers or a transport error's type. They never hold names, emails, titles, field values, credentials
    or the service's message text.
    """

    def __init__(self, message: str, *, diagnostics: Mapping[str, str] | None = None) -> None:
        """
        Initialize the error.

        Args:
            message (str): What happened, for the operator.
            diagnostics (Mapping[str, str] | None): Details for logs only. Defaults to None.
        """
        super().__init__(message)
        self.diagnostics: Mapping[str, str] = dict(diagnostics or {})


class WorkItemPublishPlanChangedError(WorkItemPublishError):
    """
    Raised when the findings, the destination or the publisher changed since the preview, so nothing is published.

    The plan digest covers the planned findings with their parents, the skipped findings, the destination as written
    and the publisher's identifier, so a change to any of them gives a different digest.
    """

    def __init__(self) -> None:
        """Initialize the error with its message."""
        super().__init__("The findings, the destination or the publisher changed since the preview. Preview again.")


class WorkItemPublishValidationError(WorkItemPublishError):
    """Raised when a publish finds problems, before it writes anything."""

    def __init__(self, *, problems: Sequence[WorkItemPublishProblem]) -> None:
        """
        Initialize the error with the problems to fix.

        Args:
            problems (Sequence[WorkItemPublishProblem]): Each problem, in plan order.
        """
        count = len(problems)
        super().__init__(f"Fix {count} {'problem' if count == 1 else 'problems'} before publishing.")
        self.problems: tuple[WorkItemPublishProblem, ...] = tuple(problems)


class WorkItemPublishDestinationError(WorkItemPublishError, ValueError):
    """Raised when the destination can't be parsed, doesn't exist or isn't visible, or isn't one the publisher takes."""


class WorkItemPublisherUnavailableError(WorkItemPublishError):
    """Raised before any item is created when the service rejects the credentials, has no token or can't be reached."""


class WorkItemPublishDeadlineError(WorkItemPublishError):
    """
    Raised when the deadline passed, or too little time is left to send another request.

    ``publish_async`` raises it whenever the time runs out before the first item is created, whether the deadline
    passed before the first create or the first create raised it. Once an item is created, the run stops instead: the
    result's ``stopped_reason`` says why and the rest are in ``not_attempted``. ``preview_async`` raises it too.
    """


class WorkItemPublishCreateError(WorkItemPublishError):
    """
    Raised by ``WorkItemPublisher._create_item_async`` when an item couldn't be created.

    ``outcome_unknown`` is True when the item might exist anyway. The base class records the error as the run's
    failure, so it never escapes ``publish_async``.
    """

    def __init__(self, message: str, *, outcome_unknown: bool, diagnostics: Mapping[str, str] | None = None) -> None:
        """
        Initialize the error.

        Args:
            message (str): What happened, for the operator.
            outcome_unknown (bool): Whether the item might exist anyway.
            diagnostics (Mapping[str, str] | None): Details for logs only. Defaults to None.
        """
        super().__init__(message, diagnostics=diagnostics)
        self.outcome_unknown = outcome_unknown


class WorkItemPublisherConfigurationError(WorkItemPublishError):
    """Raised when a publisher can't represent the active finding fields, such as a field its map doesn't cover."""
