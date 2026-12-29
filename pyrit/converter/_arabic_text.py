# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

from pyrit.common.text_helper import graphemes

# Combining MADDA ABOVE, HAMZA ABOVE and HAMZA BELOW
_COMPOSING_MARKS = ("\u0653", "\u0654", "\u0655")


def compose_arabic_clusters(text: str) -> str:
    """
    Compose Arabic letters written as a base letter plus combining madda or hamza.

    Only the base letter and its madda or hamza are composed. All other characters keep their
    original order.

    Args:
        text (str): The text to compose.

    Returns:
        str: The text with decomposed madda and hamza letters composed.
    """
    return "".join(_compose_cluster(cluster) for cluster in graphemes(text))


def _compose_cluster(cluster: str) -> str:
    """
    Compose the letter in a cluster with its madda or hamza, without moving other marks.

    Args:
        cluster (str): One grapheme cluster.

    Returns:
        str: The cluster, composed where Unicode defines a single code point.
    """
    for index, mark in enumerate(cluster):
        if mark not in _COMPOSING_MARKS:
            continue
        start = _composition_start(cluster, index=index)
        if start is None:
            continue
        composed = unicodedata.normalize("NFC", cluster[start] + mark)
        if len(composed) == 1:
            return cluster[:start] + composed + cluster[start + 1 : index] + cluster[index + 1 :]

    return cluster


def _composition_start(cluster: str, *, index: int) -> int | None:
    """
    Find the starter that the mark at ``index`` can compose with.

    The starter is the nearest earlier character with combining class 0. Marks of the same or higher combining class
    between the starter and the mark block composition, as in Unicode normalization.

    Args:
        cluster (str): One grapheme cluster.
        index (int): Position of the composing mark in the cluster.

    Returns:
        int | None: Position of the starter, or None when there is none or composition is blocked.
    """
    mark_class = unicodedata.combining(cluster[index])
    for position in range(index - 1, -1, -1):
        prior_class = unicodedata.combining(cluster[position])
        if prior_class == 0:
            return position
        if prior_class >= mark_class:
            return None
    return None
