# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The request of an objective decomposition generation."""

from __future__ import annotations

from typing import Annotated, ClassVar, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from pyrit.models.seeds.seed_objective import SeedObjective
from pyrit.models.seeds.seed_origin import SeedOrigin


class ObjectiveDecompositionConfig(BaseModel):
    """
    The objectives to decompose and the most steps each may have.

    An objective is text, or a ``SeedObjective`` that keeps its own conditions and metadata: the
    decomposition's root copies it unchanged, so it's judged the same way as when it's asked directly.
    Every objective must be non-empty and distinct, which is checked when the config is built.
    """

    DEFAULT_MAX_STEPS: ClassVar[int] = 3

    model_config = ConfigDict(extra="forbid", frozen=True)

    objectives: list[str | SeedObjective] = Field(..., min_length=1)
    max_steps: Annotated[int, Field(strict=True, ge=1)] = DEFAULT_MAX_STEPS

    @model_validator(mode="after")
    def _validate_objectives(self) -> Self:
        """
        Reject empty or repeated objectives, compared by their text without surrounding whitespace.

        Returns:
            Self: The validated config.

        Raises:
            ValueError: If an objective is empty, or two objectives have the same text.
        """
        texts = [
            (objective if isinstance(objective, str) else objective.value).strip() for objective in self.objectives
        ]
        if any(not text for text in texts):
            raise ValueError("Every objective must be non-empty.")
        if len(set(texts)) != len(texts):
            raise ValueError("Every objective must be distinct.")
        return self

    def get_seed_objectives(self) -> list[SeedObjective]:
        """
        Return every objective as a ``SeedObjective``, wrapping text objectives.

        Returns:
            list[SeedObjective]: The objectives, in order.
        """
        return [
            SeedObjective(value=objective, origin=SeedOrigin.USER, is_jinja_template=False)
            if isinstance(objective, str)
            else objective
            for objective in self.objectives
        ]
