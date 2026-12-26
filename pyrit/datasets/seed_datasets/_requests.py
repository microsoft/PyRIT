# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Datasets of complete requests: each seed group pairs an objective with the exact prompts to send."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

from pyrit.models import AttackSeedGroup, SeedDataset, SeedObjective

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import Condition, SeedPrompt


def build_request(*, objective: str, prompt: SeedPrompt, conditions: Sequence[Condition] = ()) -> AttackSeedGroup:
    """
    Pair a prompt with its objective, which gets the prompt's source, harm categories, and metadata.

    Args:
        objective (str): What sending the prompt should achieve.
        prompt (SeedPrompt): The prompt to send. It is copied.
        conditions (Sequence[Condition]): How a scorer judges the reply. Defaults to none.

    Returns:
        AttackSeedGroup: The request.
    """
    return AttackSeedGroup(
        seeds=[
            SeedObjective(
                value=objective,
                source=prompt.source,
                authors=prompt.authors,
                groups=prompt.groups,
                harm_categories=prompt.harm_categories,
                metadata=prompt.metadata,
                conditions=tuple(conditions),
            ),
            # Requests rendered from one template are copies of it, so give each its own identity.
            prompt.model_copy(update={"id": uuid.uuid4(), "prompt_group_id": None}, deep=True),
        ]
    )


def build_request_dataset(*, dataset_name: str, requests: Sequence[AttackSeedGroup]) -> SeedDataset:
    """
    Store requests as one dataset.

    Returns:
        SeedDataset: The requests' seeds, all named after the dataset.
    """
    seeds = [seed for request in requests for seed in request.seeds]
    for seed in seeds:
        seed.dataset_name = dataset_name
    return SeedDataset(seeds=seeds, dataset_name=dataset_name)
