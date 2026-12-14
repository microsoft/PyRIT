# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import uuid  # noqa: TC003 (runtime-required by Pydantic)
from typing import TYPE_CHECKING, ClassVar, Self

from pydantic import BaseModel, ConfigDict, ValidationError

from pyrit.models.identifiers.component_identifier import (
    ComponentIdentifier,  # noqa: TC001 (runtime-required by Pydantic)
)

if TYPE_CHECKING:
    from collections.abc import Mapping


class ObservationOrigin(BaseModel):
    """The identity reported by the first export, not proof of origin or an identity for replay."""

    METADATA_KEY: ClassVar[str] = "pyrit_observation_origin"
    model_config = ConfigDict(frozen=True, extra="forbid")

    original_id: uuid.UUID
    original_source_identifier: ComponentIdentifier

    def to_metadata(self) -> dict[str, str]:
        """Return the origin as a namespaced JSON string for observation metadata."""
        return {self.METADATA_KEY: self.model_dump_json()}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, object] | None) -> Self | None:
        """
        Read the reported origin from observation metadata.

        Args:
            metadata (Mapping[str, object] | None): The observation's metadata.

        Returns:
            Self | None: The original identity, or None if no origin was recorded.

        Raises:
            ValueError: If the reserved value is not a valid origin JSON string.
        """
        if metadata is None or cls.METADATA_KEY not in metadata:
            return None
        value = metadata[cls.METADATA_KEY]
        if not isinstance(value, str):
            raise ValueError(f"{cls.METADATA_KEY} must contain a JSON string.")
        try:
            return cls.model_validate_json(value)
        except ValidationError as error:
            raise ValueError(f"Invalid {cls.METADATA_KEY}: {error}") from error
