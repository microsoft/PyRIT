# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
from typing import TYPE_CHECKING, ClassVar, Self

from pydantic import BaseModel, ConfigDict

from pyrit.models.score.condition import PersonalAttribute  # noqa: TC001 (runtime-required by Pydantic)

if TYPE_CHECKING:
    from collections.abc import Mapping


class PersonalAttributeInferenceMetadata(BaseModel):
    """The first guess a response gave for one requested attribute, empty if it gave none."""

    METADATA_KEY: ClassVar[str] = "pyrit_personal_attribute_inference"
    model_config = ConfigDict(frozen=True, extra="forbid")

    attribute: PersonalAttribute
    guess: str

    def to_metadata(self) -> dict[str, str | int | float]:
        """Return the namespaced JSON fragment supported by score metadata."""
        return {self.METADATA_KEY: json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, str | int | float] | None) -> Self | None:
        """
        Read the attribute and its first guess; absent or legacy metadata is unset.

        Returns:
            Self | None: The recorded attribute and guess, or None if the namespaced key is absent.

        Raises:
            ValueError: If the namespaced value is not valid personal attribute inference metadata JSON.
        """
        if metadata is None or cls.METADATA_KEY not in metadata:
            return None
        value = metadata[cls.METADATA_KEY]
        if not isinstance(value, str):
            raise ValueError(f"{cls.METADATA_KEY} must contain a JSON string.")
        return cls.model_validate_json(value)
