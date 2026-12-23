# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

CoPyRITPendingCallStatus = Literal["pending", "executing", "succeeded", "failed", "unknown", "dismissed", "superseded"]


class CoPyRITPendingCall(BaseModel):
    """
    A registered operation Co-PyRIT's agent called, held for the conversation owner's decision.

    ``sequence`` is the conversation sequence of the call's saved result. ``executing`` means approved without a
    recorded outcome; ``unknown`` means the outcome can't be confirmed, so the call is never retried.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: UUID
    conversation_id: UUID
    tool_call_id: str
    sequence: int
    operation: str
    arguments: dict[str, Any]
    review: dict[str, Any] = Field(default_factory=dict)
    status: CoPyRITPendingCallStatus = "pending"
    result: dict[str, Any] | None = None
    detail: str | None = None
    revises_proposal_id: UUID | None = None
    superseded_by: UUID | None = None
    decided_by: str | None = None
    created_at: AwareDatetime = Field(default_factory=lambda: datetime.now(UTC))
    decided_at: AwareDatetime | None = None

    @property
    def pending(self) -> bool:
        """Whether the owner can still approve, revise, or dismiss the call."""
        return self.status in ("pending", "failed")
