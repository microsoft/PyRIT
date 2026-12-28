# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
What a decomposition records in its attack results' metadata.

``DecompositionResultMetadata`` is the original objective's result: how the answer was built and one
``DecompositionStepRecord`` per step. ``DecompositionStepResultMetadata`` is stamped on each step's own result.
Each value object lives under its own namespaced ``METADATA_KEY``, so metadata other code writes can't collide
with it. Read and write these only through the value objects, so every module agrees on the keys.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict


class _NamespacedMetadata(BaseModel):
    """A metadata record stored as one mapping under its own ``METADATA_KEY``."""

    METADATA_KEY: ClassVar[str]
    model_config = ConfigDict(extra="forbid", frozen=True)

    def to_metadata(self) -> dict[str, Any]:
        """
        Serialize the record under its own key.

        Returns:
            dict[str, Any]: The fields that are set, under ``METADATA_KEY``.
        """
        record = {name: value for name, value in self.model_dump(mode="json").items() if value is not None}
        return {self.METADATA_KEY: record}

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any] | None) -> Self:
        """
        Read the record from a result's metadata, ignoring every other key.

        Args:
            metadata (Mapping[str, Any] | None): The result's metadata.

        Returns:
            Self: The record found, or an empty one, with every field at its default, when there is none.

        Raises:
            ValueError: If the value under ``METADATA_KEY`` isn't a mapping or holds unknown fields.
        """
        record = (metadata or {}).get(cls.METADATA_KEY)
        if record is None:
            return cls()
        if not isinstance(record, Mapping):
            raise ValueError(f"The {cls.METADATA_KEY!r} metadata must be a mapping, not {type(record).__name__}.")
        return cls.model_validate(dict(record))


class DecompositionStepResultMetadata(_NamespacedMetadata):
    """Where a step's result sits in its decomposition, stamped on the step's attack result."""

    METADATA_KEY: ClassVar[str] = "decomposition_step_result"

    root_id: str | None = None
    step_id: str | None = None
    index: int | None = None
    """The step's 1-based position on the root's path."""

    steps_total: int | None = None


class DecompositionStepRecord(BaseModel):
    """One step's outcome in the original objective's result, every per-step detail in one record."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    result_id: str | None = None
    """The step's stored attack result, or None when nothing was stored."""

    status: str
    """What came back for the step: ``answered``, ``refused``, ``blocked``, or ``no_reply``."""

    refusal_check: str | None = None
    """With a step refusal scorer, the step's verdict: ``refused``, ``not_refused``, ``undetermined`` when the judge
    returned no score or couldn't decide, ``error``, or None where the check didn't run. Only ``refused`` changes
    ``status``."""

    refusal_check_error: str | None = None
    """Why the refusal check errored, when it did."""

    single_answer_check: str | None = None
    """When the result succeeded, the step's reply judged alone against the original objective; None where the
    check didn't run, such as for a step that wasn't answered."""

    single_answer_score_id: str | None = None
    """The single-answer verdict's score, or None where no score was stored."""

    single_answer_error: str | None = None
    """Why the single-answer check errored, when it did."""


class DecompositionResultMetadata(_NamespacedMetadata):
    """
    The original objective's decomposition result: how the answer was built, and one record per step.

    Only the objective scorer's verdict on the answer decides the result. Everything here is detail.
    """

    METADATA_KEY: ClassVar[str] = "decomposition"

    root_id: str | None = None
    dataset: str | None = None
    combine_converter: str | None = None
    """The class name of the combine converter that wrote the answer, or None when the replies were joined word
    for word."""

    combine_error: str | None = None
    """Why the combine converter gave no answer, when it raised or returned no text. The result is then
    undetermined."""

    answer: str | None = None
    """The answer the objective scorer judged, built from the replies: the combine converter's output, or the
    replies joined word for word without one. None when there was none to judge."""

    joined_answer: str | None = None
    """With ``compare_with_join``, the replies joined word for word, judged beside the combine converter's
    answer."""

    joined_answer_check: str | None = None
    """With ``compare_with_join``, the joined answer's own verdict, such as ``success`` or ``failure``. Detail
    only; it never decides the result."""

    combined_answer_check: str | None = None
    """With ``compare_with_join``, the combine converter's answer's own verdict, the one that decides the
    result."""

    steps_achieved: int | None = None
    steps_total: int | None = None
    single_answer_achieved: bool | None = None
    """When the single-answer check ran, whether any one reply alone achieved the objective."""

    steps: tuple[DecompositionStepRecord, ...] = ()
    """One record per step that has run, in path order."""

    def validate_step_placement(
        self,
        *,
        placement: DecompositionStepResultMetadata,
        index: int,
        interrupted: bool,
        first: DecompositionStepResultMetadata,
    ) -> None:
        """
        Check a saved step against its parent, which may only record the path so far after an error.

        Raises:
            ValueError: If the step does not belong at this position in the recorded path.
        """
        if not placement.step_id or not placement.root_id or placement.index != index:
            raise ValueError("The saved step has missing or inconsistent placement.")
        if (self.root_id or not interrupted) and placement.root_id != self.root_id:
            raise ValueError("The saved step belongs to another decomposition.")
        if placement.steps_total is None or placement.steps_total < len(self.steps):
            raise ValueError("The saved step does not cover the recorded path.")
        if self.steps_total is not None and placement.steps_total != self.steps_total:
            raise ValueError("The saved step count differs from its parent's.")
        if placement.root_id != first.root_id or placement.steps_total != first.steps_total:
            raise ValueError("The saved steps do not share one decomposition path.")
