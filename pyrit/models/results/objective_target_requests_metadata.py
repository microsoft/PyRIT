# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field


class ObjectiveTargetRequestsMetadata(BaseModel):
    """The number of requests an attack sent to the objective target, stored in ``AttackResult.metadata``."""

    METADATA_KEY: ClassVar[str] = "pyrit_objective_target_requests"
    model_config = ConfigDict(frozen=True, extra="forbid")

    requests: int = Field(strict=True, ge=0)

    def to_metadata(self) -> dict[str, Any]:
        """Return the metadata fragment for an attack result."""
        return {self.METADATA_KEY: self.model_dump(mode="json")}

    @classmethod
    def from_metadata(cls, *, metadata: dict[str, Any]) -> Self | None:
        """
        Read the recorded request count.

        Args:
            metadata (dict[str, Any]): The attack result metadata.

        Returns:
            Self | None: The recorded count, or None if absent.

        Raises:
            ValueError: If the stored count is malformed.
        """
        if cls.METADATA_KEY not in metadata:
            return None
        return cls.model_validate(metadata[cls.METADATA_KEY])
