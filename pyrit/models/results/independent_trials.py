# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Typed evidence for a fixed population of independent trials."""

from typing import Any, ClassVar, Self

from pydantic import BaseModel, Field, model_validator

from pyrit.models.analytics import OutcomeStatistics
from pyrit.models.results.attack_result import AttackOutcome


class IndependentTrial(BaseModel):
    """One trial's outcome and optional persisted evidence references."""

    outcome: AttackOutcome
    trial_index: int | None = Field(default=None, strict=True, ge=1)
    attack_result_id: str | None = None
    conversation_id: str | None = None
    outcome_reason: str | None = None
    score_id: str | None = None
    score_value: bool | float | str | None = None
    score_rationale: str | None = None


class IndependentTrialSummary(BaseModel):
    """
    Canonical trial evidence stored in attack metadata.

    Legacy cached counts and rates are ignored when reading: outcomes are the source
    of truth, and analytics supplies derived statistics when writing.
    """

    METADATA_KEY: ClassVar[str] = "independent_trials"

    num_trials: int = Field(strict=True, ge=1)
    trials: list[IndependentTrial]

    @model_validator(mode="after")
    def _validate_trials(self) -> Self:
        """
        Require one recorded outcome for every configured trial.

        Returns:
            Self: The validated summary.

        Raises:
            ValueError: If the count or supplied trial positions are inconsistent.
        """
        if len(self.trials) != self.num_trials:
            raise ValueError("num_trials must match the recorded trials.")
        indexes = [trial.trial_index for trial in self.trials]
        if any(index is not None for index in indexes) and indexes != list(range(1, self.num_trials + 1)):
            raise ValueError("Trial indexes must cover the configured trials in order.")
        return self

    @classmethod
    def from_metadata(cls, *, metadata: dict[str, Any]) -> Self | None:
        """
        Parse saved trial evidence, including legacy summaries without evidence references.

        Returns:
            Self | None: Validated trials, or None when this is not an independent-trial result.

        Raises:
            ValueError: If independent-trial metadata is malformed.
        """
        if cls.METADATA_KEY not in metadata:
            return None
        return cls.model_validate(metadata[cls.METADATA_KEY])

    def to_metadata(self, *, statistics: OutcomeStatistics, attack_success_rate: float | None) -> dict[str, Any]:
        """
        Serialize evidence with analytics-supplied metrics using the existing storage shape.

        Returns:
            dict[str, Any]: An attack metadata fragment with trial evidence and derived metrics.
        """
        return {
            self.METADATA_KEY: {
                **self.model_dump(mode="json"),
                "successful_trials": statistics.successes,
                "valid_trials": statistics.total_decided,
                "attack_success_rate": attack_success_rate,
            }
        }
