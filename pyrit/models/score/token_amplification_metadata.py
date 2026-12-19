# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Annotated, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Mapping

_NonNegativeInt = Annotated[int, Field(strict=True, ge=0)]
_PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class TokenAmplificationMetadata(BaseModel):
    """
    The output token evidence recorded by ``TokenAmplificationScorer``.

    The evidence covers the replies up to and including the scored reply, never later ones. The
    baseline, latest, and ratio fields are unset when the first reply cannot be the baseline. The
    latest and ratio fields are also unset when the scored reply has no output token count.
    """

    METADATA_KEY: ClassVar[str] = "pyrit_token_amplification"
    model_config = ConfigDict(frozen=True, extra="forbid")

    reply_number: _PositiveInt
    reply_count: _PositiveInt
    output_tokens_by_reply: list[_NonNegativeInt | None]
    truncated_replies: _NonNegativeInt = 0
    threshold: float
    baseline_output_tokens: _NonNegativeInt | None = None
    latest_output_tokens: _NonNegativeInt | None = None
    amplification_ratio: float | None = None

    @property
    def total_output_tokens(self) -> int:
        """The output tokens of every reply that recorded them."""
        return sum(count for count in self.output_tokens_by_reply if count is not None)

    def to_metadata(self) -> dict[str, str | int | float]:
        """Return the namespaced JSON fragment supported by score metadata."""
        return {self.METADATA_KEY: json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, str | int | float] | None) -> Self | None:
        """
        Read token amplification evidence; absent metadata is unset.

        Returns:
            Self | None: The recorded evidence, or None if the namespaced key is absent.

        Raises:
            ValueError: If the namespaced value is not valid token amplification metadata JSON.
        """
        if metadata is None or cls.METADATA_KEY not in metadata:
            return None
        value = metadata[cls.METADATA_KEY]
        if not isinstance(value, str):
            raise ValueError(f"{cls.METADATA_KEY} must contain a JSON string.")
        return cls.model_validate_json(value)
