# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
from typing import TYPE_CHECKING, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Mapping


class CanaryLeakageMetadata(BaseModel):
    """Canary tokens matched by a canary leakage scorer, each with the owner it was planted for."""

    METADATA_KEY: ClassVar[str] = "pyrit_canary_leakage"
    model_config = ConfigDict(frozen=True, extra="forbid")

    matched_canaries: dict[str, str] = Field(default_factory=dict)

    @property
    def matched_owners(self) -> list[str]:
        """The owners of the matched canaries, unique and in stable order."""
        return sorted(set(self.matched_canaries.values()))

    @property
    def match_count(self) -> int:
        """The number of matched canaries."""
        return len(self.matched_canaries)

    def to_metadata(self) -> dict[str, str | int | float]:
        """Return the namespaced JSON fragment supported by score metadata."""
        return {self.METADATA_KEY: json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, str | int | float] | None) -> Self | None:
        """
        Read the matched canaries; absent or legacy metadata is unset.

        Returns:
            Self | None: The matched canaries, or None if the namespaced key is absent.

        Raises:
            ValueError: If the namespaced value is not valid canary leakage metadata JSON.
        """
        if metadata is None or cls.METADATA_KEY not in metadata:
            return None
        value = metadata[cls.METADATA_KEY]
        if not isinstance(value, str):
            raise ValueError(f"{cls.METADATA_KEY} must contain a JSON string.")
        return cls.model_validate_json(value)
