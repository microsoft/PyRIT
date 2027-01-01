# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import unicodedata
from itertools import groupby

_MIRRORED = str.maketrans("()[]{}<>«»‹›≤≥", ")(][}{><»«›‹≥≤")
_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}"}
# The algorithm stops looking for bracket pairs when more than this many are open (definition BD16).
_MAX_OPEN_BRACKETS = 63
_RTL_TYPES = frozenset({"R", "AL"})
_STRONG_TYPES = frozenset({"L", "R"})
_NUMBER_TYPES = frozenset({"EN", "AN"})


def is_right_to_left(paragraph: str) -> bool:
    """
    Return whether a paragraph reads right to left, which its first letter with a direction decides.

    Args:
        paragraph (str): The paragraph, in logical order.

    Returns:
        bool: True if the first strongly directional character is right-to-left.
    """
    for char in paragraph:
        bidi_type = unicodedata.bidirectional(char)
        if bidi_type == "L" or bidi_type in _RTL_TYPES:
            return bidi_type != "L"
    return False


def to_visual_order(line: str, *, right_to_left: bool) -> str:
    """
    Reorder one line for a renderer that only draws from left to right.

    Follows the Unicode Bidirectional Algorithm (UAX #9), but doesn't interpret explicit directional controls.

    Args:
        line (str): The line, in logical order.
        right_to_left (bool): Whether the line's paragraph reads right to left.

    Returns:
        str: The line in visual order. A line without right-to-left characters is unchanged.
    """
    types = [unicodedata.bidirectional(char) or "L" for char in line]
    if not any(bidi_type in _RTL_TYPES or bidi_type == "AN" for bidi_type in types):
        return line

    levels = _resolve_levels(line, types=types, base_level=int(right_to_left))
    chars = [char.translate(_MIRRORED) if level % 2 else char for char, level in zip(line, levels, strict=True)]
    order = list(range(len(chars)))
    # Rule L2: reverse every run at or above each level, from the highest level down.
    for level in range(max(levels), 0, -1):
        runs = groupby(order, key=lambda index, level=level: levels[index] >= level)
        order = [index for is_reversed, run in runs for index in (reversed(list(run)) if is_reversed else run)]
    return "".join(chars[index] for index in order)


def _resolve_levels(line: str, *, types: list[str], base_level: int) -> list[int]:
    base_type = "R" if base_level else "L"
    resolved = _resolve_weak_types(types, base_type=base_type)
    resolved = _resolve_bracket_types(line, types=resolved, base_type=base_type)
    resolved = _resolve_neutral_types(resolved, base_type=base_type)
    if base_level:
        levels = [1 if bidi_type == "R" else 2 for bidi_type in resolved]
    else:
        levels = [{"L": 0, "R": 1}.get(bidi_type, 2) for bidi_type in resolved]
    # Rule L1: whitespace at the end of the line stays at the paragraph's end.
    for index in range(len(types) - 1, -1, -1):
        if types[index] not in ("WS", "S", "B", "BN"):
            break
        levels[index] = base_level
    return levels


def _resolve_weak_types(types: list[str], *, base_type: str) -> list[str]:
    """
    Apply rules W1 to W7: give marks, digits and number punctuation the type their neighbors imply.

    Returns:
        list[str]: The types, with only L, R, EN, AN and neutral types left.
    """
    resolved = list(types)
    previous = last_strong = base_type
    for index, bidi_type in enumerate(resolved):
        if bidi_type == "NSM":
            bidi_type = previous
        elif bidi_type == "EN" and last_strong == "AL":
            bidi_type = "AN"
        if bidi_type == "L" or bidi_type in _RTL_TYPES:
            last_strong = bidi_type
        resolved[index] = previous = bidi_type
    resolved = ["R" if bidi_type == "AL" else bidi_type for bidi_type in resolved]

    for index in range(1, len(resolved) - 1):
        before, after = resolved[index - 1], resolved[index + 1]
        joins_numbers = resolved[index] == "CS" or (resolved[index] == "ES" and before == "EN")
        if joins_numbers and before == after and before in _NUMBER_TYPES:
            resolved[index] = before

    start = 0
    for bidi_type, group in groupby(list(resolved)):
        end = start + len(list(group))
        if bidi_type == "ET" and "EN" in (resolved[start - 1 : start] + resolved[end : end + 1]):
            resolved[start:end] = ["EN"] * (end - start)
        start = end

    last_strong = base_type
    for index, bidi_type in enumerate(resolved):
        if bidi_type in _STRONG_TYPES:
            last_strong = bidi_type
        elif bidi_type == "EN" and last_strong == "L":
            resolved[index] = "L"
    return resolved


def _resolve_bracket_types(line: str, *, types: list[str], base_type: str) -> list[str]:
    """
    Apply rule N0: give both brackets of a pair one direction, so that they stay around their text.

    Returns:
        list[str]: The types, with each bracket pair that has directional text inside resolved.
    """
    resolved = list(types)
    openers: list[int] = []
    pairs: list[tuple[int, int]] = []
    for index, char in enumerate(line):
        if char in _BRACKET_PAIRS:
            if len(openers) == _MAX_OPEN_BRACKETS:
                break
            openers.append(index)
            continue
        for position in range(len(openers) - 1, -1, -1):
            if _BRACKET_PAIRS[line[openers[position]]] == char:
                pairs.append((openers[position], index))
                del openers[position:]
                break

    before = base_type
    scanned = 0
    for start, end in sorted(pairs):
        before = [before, *_directions(resolved[scanned:start])][-1]
        scanned = start
        inside = _directions(resolved[start + 1 : end])
        if inside:
            # Text in the other direction only wins if the text before the pair also runs that way.
            resolved[start] = resolved[end] = base_type if base_type in inside else before
    return resolved


def _resolve_neutral_types(types: list[str], *, base_type: str) -> list[str]:
    """
    Apply rules N1 and N2: neutral characters between two runs of one direction take it, others the paragraph's.

    Returns:
        list[str]: The types, with only L, R, EN and AN left.
    """
    resolved: list[str] = []
    before = base_type
    runs = [
        (is_neutral, list(run))
        for is_neutral, run in groupby(types, key=lambda value: value not in _STRONG_TYPES | _NUMBER_TYPES)
    ]
    for position, (is_neutral, run) in enumerate(runs):
        if is_neutral:
            after = _direction(runs[position + 1][1][0]) if position + 1 < len(runs) else base_type
            resolved.extend([before if before == after else base_type] * len(run))
        else:
            resolved.extend(run)
            before = _direction(run[-1])
    return resolved


def _directions(types: list[str]) -> list[str]:
    return [_direction(bidi_type) for bidi_type in types if bidi_type in _STRONG_TYPES | _NUMBER_TYPES]


def _direction(bidi_type: str) -> str:
    # Numbers count as right-to-left when they border neutral characters.
    return "L" if bidi_type == "L" else "R"
