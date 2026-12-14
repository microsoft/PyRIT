# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared building blocks for classical Polybius-square ciphers.

The Polybius and Bifid converters both lay an alphabet out as a 5x5 grid and look letters up by
their coordinates. This module owns that square so the converters cannot drift apart:

- ``IJ_MERGED_ALPHABET`` — the plain 25-letter alphabet with ``J`` omitted (it shares ``I``'s cell).
- ``PolybiusSquare`` — a thin wrapper over a square grid with letter/coordinate lookups.

This module is intentionally private (underscore prefix): it is an internal helper shared by the
cipher converters, not part of the public ``pyrit.converter`` API.
"""

# The canonical 25-letter alphabet for a 5x5 square with I/J merged (J omitted). This is the
# usual reduction used by the 5x5 Polybius-square ciphers.
IJ_MERGED_ALPHABET = "ABCDEFGHIKLMNOPQRSTUVWXYZ"


class PolybiusSquare:
    """
    A 5x5 grid of letters with letter <-> coordinate lookups.

    ``grid[row][col]`` reads a letter by its zero-based coordinates and ``position[letter]`` gives
    its ``(row, col)`` back.
    """

    def __init__(self, letters: list[str]) -> None:
        """
        Lay the letters out row-major as a 5x5 square.

        Args:
            letters (list[str]): The 25 letters of the square, in row-major order.
        """
        self.grid: list[list[str]] = [letters[row * 5 : (row + 1) * 5] for row in range(5)]
        self.position: dict[str, tuple[int, int]] = {letter: divmod(index, 5) for index, letter in enumerate(letters)}
