# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What PyRIT observed about whether a target can be used."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class TargetHealthStatus(StrEnum):
    """Whether a target can be used."""

    #: The target answered a request.
    HEALTHY = "healthy"

    #: The provider rejected the credentials, has no such model or deployment, or couldn't be reached.
    UNHEALTHY = "unhealthy"

    #: A health check couldn't tell, for example because the provider rate limited it or the target can't be probed.
    INCONCLUSIVE = "inconclusive"


class TargetHealthProblem(StrEnum):
    """Why a target is unhealthy."""

    #: The provider rejected the target's credentials (HTTP 401 or 403).
    CREDENTIALS_REJECTED = "credentials_rejected"

    #: The provider has no such model or deployment at the target's endpoint (HTTP 404).
    NOT_FOUND = "not_found"

    #: The connection to the target's endpoint couldn't be made.
    UNREACHABLE = "unreachable"


class TargetHealthSource(StrEnum):
    """What showed a target's health."""

    #: A request sent through the target, or through a copy built from it.
    REQUEST = "request"

    #: A health check's test request.
    PROBE = "probe"


class TargetHealth(BaseModel):
    """
    What PyRIT observed about whether a target can be used.

    Only an unhealthy target stops a run. An inconclusive result never does.
    """

    model_config = ConfigDict(frozen=True)

    status: TargetHealthStatus
    problem: TargetHealthProblem | None = Field(
        default=None,
        description=(
            "Why the target is unhealthy. Null when it isn't, and for a round robin whose inner targets are "
            "unhealthy for different reasons."
        ),
    )
    reason: str = Field(description="Why the target has its status, in one sentence.")
    status_code: int | None = Field(default=None, description="The provider's HTTP status, when there was one.")
    source: TargetHealthSource | None = Field(
        default=None,
        description=(
            "What showed it: a request through the target, or a health check's test request. Null when a check "
            "sent nothing, such as for a target that isn't probed, and for a round robin's combined result."
        ),
    )
    observed_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))

    @model_validator(mode="after")
    def _validate_problem(self) -> TargetHealth:
        if self.problem is not None and self.status is not TargetHealthStatus.UNHEALTHY:
            raise ValueError("Only an unhealthy target has a problem.")
        return self
