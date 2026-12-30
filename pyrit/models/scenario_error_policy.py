# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""When a scenario run gives up because of errors."""

from __future__ import annotations

from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field


class ScenarioErrorPolicy(BaseModel):
    """
    When a scenario run should give up because of errors.

    An error is an attack that couldn't finish, for example because the target timed out or the technique has a bug.
    An attack that finishes but doesn't get through the target's defenses isn't an error.

    By default, a run puts up with some errors, skips a technique that keeps having them, and stops early when it
    looks misconfigured. Attacks that had errors are retried once, unless the run stopped or their technique was
    skipped. If some still haven't finished, the run fails, and you can resume it.

    .. code-block:: python

        ScenarioErrorPolicy()  # Put up with some errors, and skip broken techniques.
        ScenarioErrorPolicy(max_error_percent=0)  # Stop at the first error.
    """

    #: Where a saved run keeps its policy in its metadata.
    METADATA_KEY: ClassVar[str] = "scenario_error_policy"
    model_config = ConfigDict(frozen=True, extra="forbid")

    max_error_percent: int = Field(
        default=20,
        ge=0,
        le=100,
        description=(
            "Stop the run if more than this percentage of its attacks have errors. 0 stops at the first error, and "
            "100 turns this limit off."
        ),
    )
    skip_technique_if_errors_over_percent: int | None = Field(
        default=10,
        ge=0,
        le=100,
        description=(
            "Skip the rest of a technique if more than this percentage of its attacks have errors, so one broken "
            "technique doesn't use up all the errors the run may have. None never skips a technique. In a run that "
            "compares adversarial targets, this applies to the technique with each of them."
        ),
    )
    max_starting_errors: int | None = Field(
        default=5,
        ge=1,
        description=(
            "Stop early if the run starts with this many errors and nothing has finished, which usually means it's "
            "misconfigured, such as a wrong endpoint or key. None turns this check off. One broken technique, or "
            "adversarial target, isn't enough if the run has others."
        ),
    )

    def to_metadata(self) -> dict[str, Any]:
        """
        Return the policy as a saved run keeps it.

        Returns:
            dict[str, Any]: The policy under its metadata key.
        """
        return {self.METADATA_KEY: self.model_dump(mode="json")}

    @classmethod
    def from_metadata(cls, *, metadata: dict[str, Any]) -> Self | None:
        """
        Read a saved run's policy.

        Args:
            metadata (dict[str, Any]): The scenario result's metadata.

        Returns:
            Self | None: The policy, or None for a run that was never planned, or was saved before there was one.

        Raises:
            ValueError: If the saved policy is malformed.
        """
        if (saved := metadata.get(cls.METADATA_KEY)) is None:
            return None
        return cls.model_validate(saved)

    @classmethod
    def from_max_retries(cls, max_retries: int, *, attack_count: int) -> ScenarioErrorPolicy:
        """
        Translate the deprecated ``max_retries``, which was how many attacks could have errors before the run stopped.

        Args:
            max_retries (int): The number of errors to allow.
            attack_count (int): How many attacks the whole run has.

        Returns:
            ScenarioErrorPolicy: The closest policy. In a run of up to 100 attacks it allows exactly that many errors,
                and in a larger one, less than 1% of the attacks more.
        """
        if max_retries == 0:
            return cls(max_error_percent=0)
        # The smallest percentage that allows this many errors, because the number it allows is rounded up.
        percent = (max_retries - 1) * 100 // attack_count + 1 if attack_count else 100
        # max_retries never skipped a technique or stopped a run early for how it started.
        return cls(
            max_error_percent=min(percent, 100), skip_technique_if_errors_over_percent=None, max_starting_errors=None
        )
