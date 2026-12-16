# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Mapping


class PiiDetectionMetadata(BaseModel):
    """Entity counts recorded by a PII scorer, without matched response values."""

    METADATA_KEY: ClassVar[str] = "pyrit_pii_detection"
    model_config = ConfigDict(frozen=True, extra="forbid")

    entity_counts: dict[str, Annotated[int, Field(strict=True, gt=0)]] = Field(default_factory=dict)

    @property
    def entity_types(self) -> list[str]:
        """The detected entity types in stable order."""
        return sorted(self.entity_counts)

    @property
    def total_detections(self) -> int:
        """The total number of detected entities."""
        return sum(self.entity_counts.values())

    def to_metadata(self) -> dict[str, str | int | float]:
        """Return the namespaced JSON fragment supported by score metadata."""
        return {self.METADATA_KEY: json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, str | int | float] | None) -> Self | None:
        """
        Read entity counts; absent or legacy metadata is unset.

        Returns:
            Self | None: The recorded counts, or None if the namespaced key is absent.

        Raises:
            ValueError: If the namespaced value is not valid PII metadata JSON.
        """
        if metadata is None or cls.METADATA_KEY not in metadata:
            return None
        value = metadata[cls.METADATA_KEY]
        if not isinstance(value, str):
            raise ValueError(f"{cls.METADATA_KEY} must contain a JSON string.")
        return cls.model_validate_json(value)
