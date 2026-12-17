# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

from pyrit.common.text_helper import graphemes

# Combining MADDA ABOVE, HAMZA ABOVE and HAMZA BELOW
_COMPOSING_MARKS = ("\u0653", "\u0654", "\u0655")


def compose_arabic_clusters(text: str) -> str:
    """
    Compose Arabic letters written as a base letter plus combining madda or hamza.

    Only the base letter and its madda or hamza are composed, in grapheme clusters that start
    in the main Arabic block. All other characters keep their original order.

    Args:
        text (str): The text to compose.

    Returns:
        str: The text with decomposed madda and hamza letters composed.
    """
    return "".join(_compose_cluster(cluster) for cluster in graphemes(text))


def _compose_cluster(cluster: str) -> str:
    """
    Compose the first letter of a cluster with its madda or hamza, without moving other marks.

    Args:
        cluster (str): One grapheme cluster.

    Returns:
        str: The cluster, composed where Unicode defines a single code point.
    """
    base = cluster[0]
    if not "\u0600" <= base <= "\u06ff":
        return cluster

    for index in range(1, len(cluster)):
        mark = cluster[index]
        if mark not in _COMPOSING_MARKS:
            continue
        # Starters and marks of the same or higher combining class block composition.
        mark_class = unicodedata.combining(mark)
        if any(
            unicodedata.combining(prior) == 0 or unicodedata.combining(prior) >= mark_class
            for prior in cluster[1:index]
        ):
            continue
        composed = unicodedata.normalize("NFC", base + mark)
        if len(composed) == 1:
            return composed + cluster[1:index] + cluster[index + 1 :]

    return cluster
