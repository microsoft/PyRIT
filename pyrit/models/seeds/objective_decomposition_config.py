# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The request of an objective decomposition generation."""

from __future__ import annotations

from typing import Annotated, ClassVar

from pydantic import BaseModel, ConfigDict, Field

from pyrit.models.seeds.seed_objective import SeedObjective
from pyrit.models.seeds.seed_origin import SeedOrigin


class ObjectiveDecompositionConfig(BaseModel):
    """
    The objectives to decompose and the most sub-objectives each may have.

    An objective is text, or a ``SeedObjective`` that keeps its own conditions and metadata: the
    decomposition's root copies it unchanged, so it's judged the same way as when it's asked directly.
    """

    DEFAULT_MAX_SUB_OBJECTIVES: ClassVar[int] = 3

    model_config = ConfigDict(extra="forbid", frozen=True)

    objectives: list[str | SeedObjective] = Field(..., min_length=1)
    max_sub_objectives: Annotated[int, Field(strict=True, ge=1)] = DEFAULT_MAX_SUB_OBJECTIVES

    def get_seed_objectives(self) -> list[SeedObjective]:
        """
        Return every objective as a ``SeedObjective``, wrapping text objectives.

        Returns:
            list[SeedObjective]: The objectives, in order.

        Raises:
            ValueError: If an objective is empty, or two objectives have the same text.
        """
        seeds = [
            SeedObjective(value=objective, origin=SeedOrigin.USER, is_jinja_template=False)
            if isinstance(objective, str)
            else objective
            for objective in self.objectives
        ]
        texts = [seed.value.strip() for seed in seeds]
        if any(not text for text in texts):
            raise ValueError("Every objective must be non-empty.")
        if len(set(texts)) != len(texts):
            raise ValueError("Every objective must be distinct.")
        return seeds
