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
    A square grid of symbols with letter <-> coordinate lookups.

    Wraps a flat ordering of symbols laid out row-major into a ``side`` x ``side`` grid.
    ``grid[row][col]`` reads a symbol by its zero-based coordinates and ``position[symbol]`` gives
    its ``(row, col)`` back.
    """

    def __init__(self, letters: list[str], *, side: int = 5) -> None:
        """
        Initialize the square from an ordered list of symbols.

        Args:
            letters (list[str]): The ordered symbols, length ``side * side``.
            side (int): The grid side length. Defaults to 5.

        Raises:
            ValueError: If ``len(letters)`` is not ``side * side``.
        """
        if len(letters) != side * side:
            raise ValueError(f"PolybiusSquare expects {side * side} symbols, got {len(letters)}.")
        self.side = side
        self._letters = list(letters)
        self.grid: list[list[str]] = [self._letters[row * side : (row + 1) * side] for row in range(side)]
        self.position: dict[str, tuple[int, int]] = {
            char: (index // side, index % side) for index, char in enumerate(self._letters)
        }
