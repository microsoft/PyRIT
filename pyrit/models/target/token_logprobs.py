# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Typed, JSON-safe token probabilities reported by a target, not inferred scores."""

from __future__ import annotations

from typing import Annotated, Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat


class TokenLogprobAlternative(BaseModel):
    """One candidate token and its natural-log probability at an output position."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")

    token: str
    logprob: Annotated[FiniteFloat, Field(le=0)]
    bytes: list[Annotated[int, Field(ge=0, le=255)]] | None = None


class TokenLogprob(TokenLogprobAlternative):
    """An emitted token with the provider's (possibly truncated) alternatives."""

    top_logprobs: list[TokenLogprobAlternative] = Field(default_factory=list)


class TokenLogprobs(BaseModel):
    """Log probabilities for the first returned choice's content and refusal tokens."""

    model_config = ConfigDict(frozen=True, strict=True, extra="forbid")
    METADATA_KEY: ClassVar[str] = "_pyrit_token_logprobs"

    content: list[TokenLogprob] | None = None
    refusal: list[TokenLogprob] | None = None

    def to_metadata(self) -> dict[str, Any]:
        """
        Serialize probabilities into the canonical metadata envelope.

        Returns:
            dict[str, Any]: JSON-compatible metadata.
        """
        return {self.METADATA_KEY: self.model_dump(mode="json")}

    @classmethod
    def from_metadata(cls, *, metadata: dict[str, Any] | None) -> TokenLogprobs | None:
        """
        Read the typed provider result, distinguishing absent data from empty lists.

        Returns:
            TokenLogprobs | None: Provider data, or None if it was not reported.
        """
        value = (metadata or {}).get(cls.METADATA_KEY)
        return cls.model_validate(value) if value is not None else None

    @classmethod
    def clear_metadata(cls, metadata: dict[str, Any]) -> None:
        """Remove response probabilities without touching unrelated metadata."""
        metadata.pop(cls.METADATA_KEY, None)
