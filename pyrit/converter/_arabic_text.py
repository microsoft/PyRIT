# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata

from pyrit.common.text_helper import graphemes

# Combining MADDA ABOVE, HAMZA ABOVE and HAMZA BELOW
_COMPOSING_MARKS = ("\u0653", "\u0654", "\u0655")


def compose_arabic_clusters(text: str) -> str:
    """
    Compose Arabic letters written as a base letter plus combining madda or hamza.

    Only grapheme clusters that start in the main Arabic block and hold a combining madda or
    hamza are NFC-normalized. All other text, including the order of vowel marks, is kept.

    Args:
        text (str): The text to compose.

    Returns:
        str: The text with every Arabic cluster in NFC.
    """
    return "".join(
        unicodedata.normalize("NFC", cluster)
        if "\u0600" <= cluster[0] <= "\u06ff" and any(mark in cluster for mark in _COMPOSING_MARKS)
        else cluster
        for cluster in graphemes(text)
    )
