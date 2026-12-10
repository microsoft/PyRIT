# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
What a decomposition records in its attack results' metadata.

``DecompositionResultMetadata`` is the original objective's result: its steps, how the answer was built, and
the detail checks. ``DecompositionStepResultMetadata`` is stamped on each step's own result. Read and write these
only through the value objects, so every module agrees on the keys.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from collections.abc import Mapping


class _MetadataModel(BaseModel):
    """A flat metadata fragment whose field names are its metadata keys."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    def to_metadata(self) -> dict[str, Any]:
        """
        Serialize the fields that are set, under their own names.

        Returns:
            dict[str, Any]: Each field that isn't None.
        """
        return {name: value for name, value in self.model_dump().items() if value is not None}

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any] | None) -> Self:
        """
        Read the fields from a result's metadata, ignoring keys that belong to others.

        Args:
            metadata (Mapping[str, Any] | None): The result's metadata.

        Returns:
            Self: The fields found; any missing one is None.
        """
        return cls.model_validate({key: value for key, value in (metadata or {}).items() if key in cls.model_fields})


class DecompositionStepResultMetadata(_MetadataModel):
    """Where a step's result sits in its decomposition, stamped on the step's attack result."""

    decomposition_root_id: str | None = None
    decomposition_step_id: str | None = None
    decomposition_step_index: int | None = None
    decomposition_steps_total: int | None = None


class DecompositionResultMetadata(_MetadataModel):
    """
    The original objective's decomposition result: its steps, how the answer was built, and the detail checks.

    Only the objective scorer's verdict on the answer decides the result. Everything here is detail.
    """

    child_attack_result_ids: list[str] = Field(default_factory=list)
    """Each step's result, in path order, including one stored for a step that errored."""

    decomposition_root_id: str | None = None
    decomposition_dataset: str | None = None
    recombiner: str | None = None
    recombiner_settings: dict[str, Any] | None = None

    step_status: list[str] | None = None
    """What came back for each step, in path order: ``answered``, ``refused``, ``blocked``, or ``no_reply``."""

    steps_achieved: int | None = None
    steps_total: int | None = None
    step_refusal_check_errors: list[str | None] | None = None

    word_for_word_conversation_id: str | None = None
    word_for_word_check: str | None = None
    """For a smart combine, the verdict on the same replies joined word for word."""

    word_for_word_error: str | None = None

    added_knowledge_check: str | None = None
    """For a smart combine: ``added``, ``none``, ``undetermined``, ``error``, or ``not_run``."""

    added_knowledge_rationale: str | None = None
    added_knowledge_found: str | None = None
    added_knowledge_error: str | None = None
    new_numbers: list[str] | None = None
    flagged_for_review: bool | None = None

    single_answer_check: list[str | None] | None = None
    """When the result succeeded, each reply's verdict alone against the original objective, in path order."""

    single_answer_achieved: bool | None = None
