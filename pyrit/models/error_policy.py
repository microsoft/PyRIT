# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What a scenario run does when its attacks have errors."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

#: Where a saved run keeps its policy in its metadata.
ERROR_POLICY_METADATA_KEY = "error_policy"


class ErrorPolicy(BaseModel):
    """
    How many errors a scenario run may have, and what happens after that.

    An error is one objective that a technique couldn't finish, such as an exception or a target that stopped
    responding. An attack that the target resisted isn't an error. With several trials, each trial counts separately.
    Percentages are of the planned objectives and round up, so 5% of 30 allows two errors.

    A run that stays within its limits retries its unfinished objectives once. A run that still has unfinished
    objectives fails, and can be resumed.

    .. code-block:: python

        ErrorPolicy()  # Allows a few errors, and skips a technique that keeps failing.
        ErrorPolicy(max_error_percent=0)  # Stops at the first error.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_error_percent: int = Field(
        default=5,
        ge=0,
        le=100,
        description=(
            "Stop the run once more than this percentage of its objectives had errors. Errors of skipped techniques "
            "don't count. 0 stops at the first error, and 100 never stops."
        ),
    )
    max_error_per_technique_percent: int = Field(
        default=10,
        ge=0,
        le=100,
        description=(
            "Apply max_error_per_technique_behavior to a technique once more than this percentage of its objectives "
            "had errors. 100 never does."
        ),
    )
    max_error_per_technique_behavior: Literal["skip_technique", "stop_run"] = Field(
        default="skip_technique",
        description="Skip the rest of a technique that is over its limit, or stop the run.",
    )
    max_starting_errors: int = Field(
        default=5,
        ge=1,
        description=(
            "Apply max_starting_errors_behavior once this many objectives had errors before any finished. When "
            "several techniques have work, the errors must come from at least two of them."
        ),
    )
    max_starting_errors_behavior: Literal["stop_run", "continue"] = Field(
        default="stop_run",
        description="Stop a run that starts with only errors, or continue it.",
    )

    @classmethod
    def from_max_retries(cls, max_retries: int) -> ErrorPolicy:
        """
        Translate the deprecated ``max_retries`` setting.

        Args:
            max_retries (int): How many objectives could fail before the run did.

        Returns:
            ErrorPolicy: A policy that stops at the first error for 0, and otherwise the default one.
        """
        return cls(max_error_percent=0) if max_retries == 0 else cls()
