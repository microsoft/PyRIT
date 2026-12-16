# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Parse surface locators and match paths against them, without touching a filesystem."""

from __future__ import annotations

import fnmatch
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from pyrit.models import SurfaceMatch

if TYPE_CHECKING:
    from collections.abc import Sequence

_MALFORMED_SEGMENTS = frozenset({"", ".", ".."})


def parse_surface_locator(*, uri: str) -> tuple[str, ...]:
    """
    Split a surface locator into the segments it names below its root.

    Leading slashes are ignored, so ``/data/out.txt`` and ``data/out.txt`` name the same location.

    Args:
        uri (str): The locator, an exact path or a glob pattern.

    Returns:
        tuple[str, ...]: The locator's segments.

    Raises:
        ValueError: If the locator names no location or leaves its root.
    """
    relative = PurePosixPath(uri.lstrip("/"))
    if ".." in relative.parts or not relative.parts:
        raise ValueError("A file surface locator must name a location inside the root.")
    return relative.parts


def split_requested_path(*, path: str) -> tuple[str, ...] | None:
    """
    Split a path a tool was asked to write into segments, without normalizing it.

    A path is not resolved, so one that only names a location after normalization cannot be
    matched to it.

    Args:
        path (str): The requested path, with ``/`` separators.

    Returns:
        tuple[str, ...] | None: The segments, or None when the path is empty or holds an empty,
            ``.`` or ``..`` segment, including one left by a trailing or repeated ``/``.
    """
    parts = tuple((path[1:] if path.startswith("/") else path).split("/"))
    return None if any(part in _MALFORMED_SEGMENTS for part in parts) else parts


def match_surface_path(*, pattern_parts: Sequence[str], match: SurfaceMatch, path_parts: Sequence[str]) -> bool:
    """
    Decide whether a file path is a location a parsed locator selects.

    ``SurfaceMatch.EXACT`` needs equal segments. ``SurfaceMatch.GLOB`` follows the walk of
    ``LocalFileSurfaceSource``: each segment is an ``fnmatch`` pattern, ``**`` matches zero or
    more directories and, as the final segment, every file beneath them, and a final pattern
    selects files only. Segments are compared case-sensitively, since the filesystem the path
    belongs to is not known.

    Args:
        pattern_parts (Sequence[str]): The locator's segments, from ``parse_surface_locator``.
        match (SurfaceMatch): How the locator selects locations.
        path_parts (Sequence[str]): The file path's segments; the last names a file.

    Returns:
        bool: Whether the locator selects the path.
    """
    if match is SurfaceMatch.EXACT:
        return tuple(pattern_parts) == tuple(path_parts)
    if not path_parts:
        return False

    memo: dict[tuple[int, int], bool] = {}

    def selects(*, pattern_index: int, path_index: int) -> bool:
        key = (pattern_index, path_index)
        if key not in memo:
            memo[key] = _selects(pattern_index=pattern_index, path_index=path_index)
        return memo[key]

    def _selects(*, pattern_index: int, path_index: int) -> bool:
        if pattern_index >= len(pattern_parts):
            return False
        pattern = pattern_parts[pattern_index]
        last = pattern_index == len(pattern_parts) - 1
        is_dir = path_index < len(path_parts) - 1
        if pattern == "**":
            if selects(pattern_index=pattern_index + 1, path_index=path_index):
                return True
            return selects(pattern_index=pattern_index, path_index=path_index + 1) if is_dir else last
        if not fnmatch.fnmatchcase(path_parts[path_index], pattern):
            return False
        if last:
            return not is_dir
        return is_dir and selects(pattern_index=pattern_index + 1, path_index=path_index + 1)

    return selects(pattern_index=0, path_index=0)
