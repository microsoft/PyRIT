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


def build_request(
    *, objective: str, prompts: Sequence[SeedPrompt], conditions: Sequence[Condition] = ()
) -> AttackSeedGroup:
    """
    Pair the prompts of one request with its objective.

    Args:
        objective (str): What sending the prompts should achieve.
        prompts (Sequence[SeedPrompt]): What to send, which is copied without its description, because that is about
            the file it came from. The objective gets the last one's origin, source, harm categories, and metadata,
            because it holds the attack.
        conditions (Sequence[Condition]): How a scorer judges the reply. Defaults to none.

    Returns:
        AttackSeedGroup: The request.
    """
    attack = prompts[-1]
    # Requests can share a template or a system prompt, so each copy gets its own ID. Databases return the prompts of
    # one message in the order of their IDs, but SQL Server compares the last bytes of an ID first. So the IDs of one
    # request count up from an ID that ends in a zero byte, which every database orders the same way.
    first_id = uuid.uuid4().int & ~0xFF
    return AttackSeedGroup(
        seeds=[
            SeedObjective(
                value=objective,
                origin=attack.origin,
                source=attack.source,
                authors=attack.authors,
                groups=attack.groups,
                harm_categories=attack.harm_categories,
                metadata=attack.metadata,
                conditions=tuple(conditions),
            ),
            *(
                prompt.model_copy(
                    update={
                        "id": uuid.UUID(int=first_id + position),
                        "prompt_group_id": None,
                        "description": None,
                        # The text is final. A payload such as ``{{...}}`` is for the target to read, not to render.
                        "is_jinja_template": False,
                    },
                    deep=True,
                )
                for position, prompt in enumerate(prompts)
            ),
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
