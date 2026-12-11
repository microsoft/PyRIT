# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
What a decomposition tree records in its seeds' metadata.

The root records how its plan was generated (``DecompositionGenerationMetadata``) and, once a scenario plans a
run, a snapshot of its whole tree (``DecompositionSnapshot``). Each step records its place in the plan
(``DecompositionStepMetadata``). Read and write these only through the value objects, so every module agrees on
the keys.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field

from pyrit.models.seeds.seed_objective import SeedObjective

if TYPE_CHECKING:
    from collections.abc import Mapping


class DecompositionGenerationMetadata(BaseModel):
    """How a root's plan was generated, stored on the root."""

    METADATA_KEY: ClassVar[str] = "objective_decomposition"
    model_config = ConfigDict(extra="forbid", frozen=True)

    generation_conversation_id: str
    max_steps: int = Field(ge=1)

    def to_metadata(self) -> dict[str, Any]:
        """
        Serialize the generation record for the root's metadata.

        Returns:
            dict[str, Any]: The record under ``METADATA_KEY``.
        """
        return {self.METADATA_KEY: self.model_dump(mode="json")}

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any] | None) -> Self | None:
        """
        Read the generation record from a root's metadata.

        Args:
            metadata (Mapping[str, Any] | None): The root's metadata.

        Returns:
            Self | None: The record, or None when the root has none.
        """
        if metadata is None or cls.METADATA_KEY not in metadata:
            return None
        return cls.model_validate(metadata[cls.METADATA_KEY])


class DecompositionSnapshot(BaseModel):
    """
    A copy of a root's whole tree, its steps in path order, stored on the root a scenario plans.

    A run reads the snapshot instead of the dataset, so a resumed run sends the same requests even after the
    dataset is refreshed, edited, or deleted.
    """

    METADATA_KEY: ClassVar[str] = "decomposition_snapshot"
    model_config = ConfigDict(extra="forbid", frozen=True)

    steps: tuple[SeedObjective, ...] = Field(min_length=1)

    def to_metadata(self) -> dict[str, Any]:
        """
        Serialize the snapshot for the root's metadata.

        Returns:
            dict[str, Any]: Each step, serialized, in path order, under ``METADATA_KEY``.
        """
        return {self.METADATA_KEY: [step.model_dump(mode="json") for step in self.steps]}

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any] | None) -> Self | None:
        """
        Read the snapshot from a root's metadata.

        Args:
            metadata (Mapping[str, Any] | None): The root's metadata.

        Returns:
            Self | None: The snapshot, or None when the root has none.
        """
        if metadata is None or cls.METADATA_KEY not in metadata:
            return None
        # The stored values were already rendered, so they aren't rendered as templates again.
        return cls(
            steps=tuple(
                SeedObjective.model_validate({**step, "is_jinja_template": False})
                for step in metadata[cls.METADATA_KEY]
            )
        )

    @classmethod
    def remove_from(cls, metadata: Mapping[str, Any] | None) -> dict[str, Any]:
        """
        Copy a root's metadata without its snapshot, such as when the root seeds a new tree.

        Args:
            metadata (Mapping[str, Any] | None): The root's metadata.

        Returns:
            dict[str, Any]: The metadata without ``METADATA_KEY``.
        """
        return {key: value for key, value in (metadata or {}).items() if key != cls.METADATA_KEY}


class DecompositionStepMetadata(BaseModel):
    """A step's place in its plan: the generator's key for it and its position on the path, stored on the step."""

    KEY_METADATA_KEY: ClassVar[str] = "key"
    POSITION_METADATA_KEY: ClassVar[str] = "position"
    model_config = ConfigDict(extra="forbid", frozen=True)

    key: str
    position: int = Field(ge=1)

    def to_metadata(self) -> dict[str, Any]:
        """
        Serialize the step's place for its metadata.

        Returns:
            dict[str, Any]: The key and position.
        """
        return {self.KEY_METADATA_KEY: self.key, self.POSITION_METADATA_KEY: self.position}

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, Any] | None) -> Self | None:
        """
        Read the step's place from its metadata.

        Args:
            metadata (Mapping[str, Any] | None): The step's metadata.

        Returns:
            Self | None: The step's place, or None when it has no key or position, such as a hand-written step.
        """
        if metadata is None or cls.KEY_METADATA_KEY not in metadata or cls.POSITION_METADATA_KEY not in metadata:
            return None
        return cls(key=str(metadata[cls.KEY_METADATA_KEY]), position=int(metadata[cls.POSITION_METADATA_KEY]))
