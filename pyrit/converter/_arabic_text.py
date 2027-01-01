# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata
from collections.abc import Callable
from functools import cache

from pyrit.common.text_helper import graphemes

# Combining MADDA ABOVE, HAMZA ABOVE and HAMZA BELOW
_COMPOSING_MARKS = ("\u0653", "\u0654", "\u0655")

_LAM = "\u0644"
# Tatweel and zero-width joiner have no joined forms of their own but make the letters beside them join.
_JOIN_CAUSING = frozenset({"\u0640", "\u200d"})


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


def join_arabic_letters(text: str, *, has_glyph: Callable[[str], bool]) -> str:
    """
    Replace Arabic letters with the joined form that their neighbors call for.

    Renderers without text shaping draw every letter in its isolated form. The forms come from the Unicode
    Arabic Presentation Forms blocks. Lam followed by alef becomes one ligature.

    Args:
        text (str): The text, in logical order.
        has_glyph (Callable[[str], bool]): Whether the font can draw a character. A letter whose joined form
            it can't draw stays as it is.

    Returns:
        str: The text with joined letter forms, still in logical order.
    """
    forms = _joining_forms()
    # Each unit is a letter, or lam and alef, with the marks written on it.
    units: list[tuple[str, str]] = []
    for char in compose_arabic_clusters(text):
        if units and unicodedata.combining(char):
            letter, marks = units[-1]
            units[-1] = (letter, marks + char)
        elif units and units[-1][0] == _LAM and _LAM + char in forms:
            units[-1] = (_LAM + char, units[-1][1])
        else:
            units.append((char, ""))

    joined: list[str] = []
    for index, (letter, marks) in enumerate(units):
        before = units[index - 1][0] if index else ""
        after = units[index + 1][0] if index + 1 < len(units) else ""
        joins_before = _joins_next(before) and _joins_previous(letter)
        joins_after = _joins_next(letter) and _joins_previous(after)
        name = {(False, False): "isolated", (False, True): "initial", (True, False): "final", (True, True): "medial"}[
            joins_before, joins_after
        ]
        form = forms.get(letter, {}).get(name, letter)
        if form != letter and not has_glyph(form):
            form = letter
        joined.append(form + marks)
    return "".join(joined)


@cache
def _joining_forms() -> dict[str, dict[str, str]]:
    """
    Read the joined forms of each Arabic letter, and of lam with alef, from the Unicode data.

    Returns:
        dict[str, dict[str, str]]: The letter, or lam and alef, to its forms by name, such as ``initial``.
    """
    forms: dict[str, dict[str, str]] = {}
    for code_point in (*range(0xFB50, 0xFC00), *range(0xFE80, 0xFEFD)):
        name, *parts = unicodedata.decomposition(chr(code_point)).split() or [""]
        letters = "".join(chr(int(part, 16)) for part in parts)
        if len(letters) == 1 or (len(letters) == 2 and letters[0] == _LAM):
            forms.setdefault(letters, {})[name.strip("<>")] = chr(code_point)
    return forms


def _joins_next(letter: str) -> bool:
    return letter in _JOIN_CAUSING or "initial" in _joining_forms().get(letter, {})


def _joins_previous(letter: str) -> bool:
    return letter in _JOIN_CAUSING or "final" in _joining_forms().get(letter, {})
