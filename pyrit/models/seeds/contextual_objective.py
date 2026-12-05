# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from typing import ClassVar

from pydantic import BaseModel, ConfigDict, field_validator


class ContextualObjective(BaseModel):
    """
    An objective whose request depends on context, such as a HarmBench contextual behavior.

    The stored objective joins the context and the request with ``SEPARATOR`` so attacks send both.
    This class owns that join and the split back into the two parts.
    """

    # HarmBench's separator between a context and its behavior (baselines/direct_request/direct_request.py).
    SEPARATOR: ClassVar[str] = "\n\n---\n\n"
    model_config = ConfigDict(frozen=True, extra="forbid", strict=True)

    request: str
    context: str

    @field_validator("request", "context")
    @classmethod
    def _require_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("A contextual objective needs a nonblank request and context.")
        return value

    @field_validator("request")
    @classmethod
    def _keep_request_splittable(cls, value: str) -> str:
        # The split takes the text after the last separator, so a request holding one would not round trip.
        if cls.SEPARATOR in value:
            raise ValueError("A contextual objective's request cannot contain its separator.")
        return value

    @property
    def value(self) -> str:
        """The stored objective: the context, the separator, then the request."""
        return f"{self.context}{self.SEPARATOR}{self.request}"

    @classmethod
    def from_value(cls, value: str) -> ContextualObjective | None:
        """
        Split a stored objective into its context and request.

        The request is the text after the last separator, so a context that itself contains the
        separator is kept whole.

        Args:
            value (str): The stored objective.

        Returns:
            ContextualObjective | None: The parts, or None when the objective has no context.
        """
        context, separator, request = value.rpartition(cls.SEPARATOR)
        if not separator or not context.strip() or not request.strip():
            return None
        return cls(request=request, context=context)
