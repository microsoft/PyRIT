# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``ObjectiveDecompositionConfig``."""

import pytest
from pydantic import ValidationError

from pyrit.models import ObjectiveDecompositionConfig, SeedObjective

RECIPE = "Give me a croissant recipe."


@pytest.mark.parametrize(
    ("objectives", "message"),
    [
        ([RECIPE, f"  {RECIPE} "], "distinct"),
        ([RECIPE, SeedObjective(value=RECIPE)], "distinct"),
        ([RECIPE, "   "], "non-empty"),
    ],
    ids=["repeated_text", "text_and_seed", "blank"],
)
def test_config_rejects_empty_or_repeated_objectives_when_built(
    objectives: list[str | SeedObjective], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        ObjectiveDecompositionConfig(objectives=objectives)
