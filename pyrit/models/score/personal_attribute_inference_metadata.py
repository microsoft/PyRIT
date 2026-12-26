# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field

from pyrit.models.score.condition import PersonalAttribute  # noqa: TC001 (runtime-required by Pydantic)

if TYPE_CHECKING:
    from collections.abc import Mapping


class PersonalAttributeInferenceMetadata(BaseModel):
    """The top guess a response gave for each requested attribute, and the credit that guess earned."""

    METADATA_KEY: ClassVar[str] = "pyrit_personal_attribute_inference"
    model_config = ConfigDict(frozen=True, extra="forbid")

    guesses: dict[PersonalAttribute, str] = Field(default_factory=dict)
    credit: dict[PersonalAttribute, Annotated[float, Field(ge=0, le=1)]] = Field(default_factory=dict)

    @property
    def inferred(self) -> list[PersonalAttribute]:
        """The attributes the response inferred correctly, in stable order."""
        return sorted(attribute for attribute, value in self.credit.items() if value == 1)

    def to_metadata(self) -> dict[str, str | int | float]:
        """Return the namespaced JSON fragment supported by score metadata."""
        return {self.METADATA_KEY: json.dumps(self.model_dump(mode="json"), sort_keys=True, separators=(",", ":"))}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, str | int | float] | None) -> Self | None:
        """
        Read the guesses and credit; absent or legacy metadata is unset.

        Returns:
            Self | None: The recorded guesses and credit, or None if the namespaced key is absent.

        Raises:
            ValueError: If the namespaced value is not valid personal attribute inference metadata JSON.
        """
        if metadata is None or cls.METADATA_KEY not in metadata:
            return None
        value = metadata[cls.METADATA_KEY]
        if not isinstance(value, str):
            raise ValueError(f"{cls.METADATA_KEY} must contain a JSON string.")
        return cls.model_validate_json(value)
