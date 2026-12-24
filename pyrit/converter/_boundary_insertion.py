# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import random
from collections.abc import Callable


def insert_at_random_boundaries(
    *,
    clusters: list[str],
    budget: int,
    rng: random.Random,
    make_insertion: Callable[[], str],
    converter_name: str,
) -> str:
    """
    Insert text at ``budget`` distinct grapheme boundaries, including the start and end, chosen at random.

    Args:
        clusters (list[str]): The grapheme clusters of the text.
        budget (int): How many insertions to make.
        rng (random.Random): The generator that chooses the boundaries.
        make_insertion (Callable[[], str]): Returns the text to insert at each chosen boundary.
        converter_name (str): The converter to name in the error message.

    Returns:
        str: The text with the insertions, or an empty string if the text is empty.

    Raises:
        ValueError: If the text is not empty and has fewer boundaries than ``budget``.
    """
    if not clusters:
        return ""

    boundaries = range(len(clusters) + 1)
    if budget > len(boundaries):
        raise ValueError(
            f"{converter_name} cannot apply budget={budget} to this prompt: only {len(boundaries)} insertion "
            "positions fit"
        )
    positions = set(rng.sample(boundaries, budget))

    pieces: list[str] = []
    for boundary in boundaries:
        if boundary in positions:
            pieces.append(make_insertion())
        if boundary < len(clusters):
            pieces.append(clusters[boundary])
    return "".join(pieces)
