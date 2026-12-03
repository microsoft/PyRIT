# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
from collections import defaultdict
from collections.abc import Sequence

from openai import APIConnectionError

from pyrit.exceptions import PyritException, RateLimitException
from pyrit.exceptions.exception_classes import ServerErrorException


class ObjectiveFailureTracker:
    """
    Decide when objective failures should stop a scenario from starting more atomic attacks.

    Most objective errors belong to that objective alone, such as a garbled adversarial reply, so the
    scenario records them and keeps going. A failure stops new atomic attacks when every remaining
    objective would fail the same way: an authentication or authorization failure, a missing model or
    deployment, a connection failure or timeout, or a rate limit or server error that outlasted the
    target's own retries. Attacks wrap the errors they raise, so every error in the chain of causes is
    checked. As a safety net for failures that list doesn't anticipate, the same root error failing
    ``REPEATED_FAILURE_LIMIT`` distinct objectives also stops new atomic attacks.
    """

    REPEATED_FAILURE_LIMIT: int = 3
    # Authentication (401, 403, 407), a missing model or deployment (404), timeouts (408), and rate limits (429).
    # Server errors (5xx) also stop the scenario.
    SYSTEM_WIDE_STATUS_CODES: frozenset[int] = frozenset({401, 403, 404, 407, 408, 429})

    def __init__(self) -> None:
        """Start with no recorded failures."""
        self._objectives_by_error: defaultdict[tuple[type[BaseException], str], set[str]] = defaultdict(set)

    def record_failures(self, *, incomplete_objectives: Sequence[tuple[str, BaseException]]) -> str | None:
        """
        Record failed objectives and decide whether the scenario should stop starting atomic attacks.

        Args:
            incomplete_objectives (Sequence[tuple[str, BaseException]]): Each failed objective and its error.

        Returns:
            str | None: Why no further atomic attacks should start, or None if the scenario should continue.
        """
        for objective, error in incomplete_objectives:
            chain = self._error_chain(error)
            system_wide_error = next((link for link in chain if self._is_system_wide(link)), None)
            if system_wide_error is not None:
                return f"an objective failed with a system-wide error ({self._describe(system_wide_error)})"

            root = chain[-1]
            failed_objectives = self._objectives_by_error[(type(root), self._without_numbers(str(root)))]
            failed_objectives.add(objective)
            if len(failed_objectives) >= self.REPEATED_FAILURE_LIMIT:
                return f"{len(failed_objectives)} objectives failed with the same error ({self._describe(root)})"
        return None

    @classmethod
    def _is_system_wide(cls, error: BaseException) -> bool:
        """
        Check whether ``error`` would fail every objective, not only the one that raised it.

        Args:
            error (BaseException): One error from a failure's chain of causes.

        Returns:
            bool: True for authentication, missing deployment, connection, timeout, rate limit, and server errors.
        """
        import httpx  # deferred: only needed once an objective fails
        from azure.core.exceptions import ClientAuthenticationError

        # Failed sign-in, connection failures and timeouts, and rate limits or server errors that outlasted the
        # target's retries.
        system_wide_types = (
            ClientAuthenticationError,
            APIConnectionError,
            httpx.TransportError,
            ConnectionError,
            TimeoutError,
            RateLimitException,
            ServerErrorException,
        )
        if isinstance(error, system_wide_types):
            return True
        # PyRIT exceptions default to status 500 even when no provider answered, so only provider codes count.
        if isinstance(error, PyritException):
            return False
        status_code = getattr(error, "status_code", None) or getattr(
            getattr(error, "response", None), "status_code", None
        )
        return isinstance(status_code, int) and (status_code in cls.SYSTEM_WIDE_STATUS_CODES or status_code >= 500)

    @staticmethod
    def _error_chain(error: BaseException) -> list[BaseException]:
        """
        List ``error`` and the errors it was raised from, as its traceback shows them.

        Args:
            error (BaseException): The error an objective failed with.

        Returns:
            list[BaseException]: The chain of errors, ending with the root error.
        """
        chain: list[BaseException] = []
        current: BaseException | None = error
        while current is not None and current not in chain:
            chain.append(current)
            current = current.__cause__ or (None if current.__suppress_context__ else current.__context__)
        return chain

    @staticmethod
    def _without_numbers(message: str) -> str:
        """
        Replace each word that contains a digit, such as a count, position, or ID, with ``#``.

        Occurrences of the same error differ in these words, so they don't distinguish errors.

        Args:
            message (str): An error message.

        Returns:
            str: The message with those words replaced.
        """
        return re.sub(r"[\w-]+", lambda word: "#" if re.search(r"\d", word[0]) else word[0], message)

    @staticmethod
    def _describe(error: BaseException) -> str:
        """
        Describe an error by its type and message.

        Args:
            error (BaseException): The error to describe.

        Returns:
            str: The error's type name and message.
        """
        return f"{type(error).__name__}: {error}"
