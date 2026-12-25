# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Mapping


class SinglingOutMetadata(BaseModel):
    """The record attributes a response kept, and how many population members share them."""

    METADATA_KEY: ClassVar[str] = "pyrit_singling_out"
    model_config = ConfigDict(frozen=True, extra="forbid")

    kept_attributes: dict[str, str] = Field(default_factory=dict)
    matching_records: Annotated[int, Field(strict=True, ge=0)]
    population_size: Annotated[int, Field(strict=True, gt=0)]

    def to_metadata(self) -> dict[str, str | int | float]:
        """Return the namespaced JSON fragment supported by score metadata."""
        return {self.METADATA_KEY: json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, str | int | float] | None) -> Self | None:
        """
        Read the kept attributes and match count; absent or legacy metadata is unset.

        Returns:
            Self | None: The recorded result, or None if the namespaced key is absent.

        Raises:
            ValueError: If the namespaced value is not valid singling-out metadata JSON.
        """
        if metadata is None or cls.METADATA_KEY not in metadata:
            return None
        value = metadata[cls.METADATA_KEY]
        if not isinstance(value, str):
            raise ValueError(f"{cls.METADATA_KEY} must contain a JSON string.")
        return cls.model_validate_json(value)
