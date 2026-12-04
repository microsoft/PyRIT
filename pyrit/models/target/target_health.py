# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The result of checking whether a target can be used."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class TargetHealthStatus(StrEnum):
    """Whether a health check showed a target can be used."""

    #: The target answered a test request.
    HEALTHY = "healthy"

    #: The provider rejected the credentials, has no such model or deployment, or couldn't be reached.
    UNHEALTHY = "unhealthy"

    #: The check couldn't tell, for example because the provider rate limited it or the target can't be probed.
    INCONCLUSIVE = "inconclusive"


class TargetHealth(BaseModel):
    """
    The result of checking whether a target can be used.

    Only an unhealthy result stops a run. An inconclusive one never does.
    """

    model_config = ConfigDict(frozen=True)

    status: TargetHealthStatus
    reason: str = Field(description="Why the check reached its status, in one sentence.")
    status_code: int | None = Field(default=None, description="The provider's HTTP status, when the check got one.")
    checked_at: datetime = Field(default_factory=lambda: datetime.now(tz=UTC))
