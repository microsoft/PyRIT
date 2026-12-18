# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

import unicodedata
from typing import ClassVar

from pyrit.common.text_helper import graphemes
from pyrit.converter.converter import Converter, ConverterResult
from pyrit.models import ComponentIdentifier, PromptDataType


class BidiSwapConverter(Converter):
    """
    Swaps adjacent characters in the stored text while bidirectional controls keep the displayed text the same.

    For each swapped pair, the two characters are stored in reverse order and wrapped in Unicode
    bidirectional control characters that make them render in their original order. A human reader sees
    the original text, but a model reading the code points sees the pair reversed. This is the reordering
    perturbation from Boucher et al., "Bad Characters: Imperceptible NLP Attacks" (arXiv:2106.09898), as
    implemented by garak's BadCharacters probe.

    The display is preserved for left-to-right text. Bidi controls cannot move text across a line or
    paragraph break, and the control sequence always shows the first character on the left, so pairs
    never include a line, paragraph or segment separator such as a newline or tab, or a right-to-left
    letter such as Hebrew or Arabic. A pair never starts with whitespace when only whitespace,
    invisible formatting characters or bidi controls follow it up to the end of its line or segment
    (a newline or tab), because the display would move the whitespace to the end of the line. Pairs
    of two equal characters are never chosen, because swapping them changes nothing.

    ``BidiConverter`` reverses the display of the whole prompt instead.

    Characters are grapheme clusters, so combining marks, Indic vowel signs and emoji sequences stay whole.
    """

    SUPPORTED_INPUT_TYPES = ("text",)
    SUPPORTED_OUTPUT_TYPES = ("text",)

    # Bidirectional control characters, built from code points to keep the source file pure ASCII
    _LRO: ClassVar[str] = chr(0x202D)  # LEFT-TO-RIGHT OVERRIDE
    _RLO: ClassVar[str] = chr(0x202E)  # RIGHT-TO-LEFT OVERRIDE
    _PDF: ClassVar[str] = chr(0x202C)  # POP DIRECTIONAL FORMATTING
    _LRI: ClassVar[str] = chr(0x2066)  # LEFT-TO-RIGHT ISOLATE
    _PDI: ClassVar[str] = chr(0x2069)  # POP DIRECTIONAL ISOLATE

    # Bidi classes B (paragraph separator) and S (segment separator) are reset to the paragraph direction
    # by rule L1 of the Unicode Bidirectional Algorithm, so no override can move them. R and AL are strong
    # right-to-left letters, whose original order displays right to left, so the swap would show them
    # reversed. LINE SEPARATOR and FORM FEED have other bidi classes but still start a new line.
    _LINE_END_BIDI_CLASSES: ClassVar[frozenset[str]] = frozenset({"B", "S"})
    _RIGHT_TO_LEFT_BIDI_CLASSES: ClassVar[frozenset[str]] = frozenset({"R", "AL"})
    _LINE_BREAKS: ClassVar[frozenset[str]] = frozenset({chr(0x2028), chr(0x000C)})
    # Whitespace, invisible and directional formatting characters that rule L1 resets at the end of a line.
    _TRAILING_BIDI_CLASSES: ClassVar[frozenset[str]] = frozenset(
        {"WS", "BN", "LRE", "RLE", "LRO", "RLO", "PDF", "LRI", "RLI", "FSI", "PDI"}
    )

    def __init__(
        self,
        *,
        budget: int = 1,
        seed: int | None = None,
    ) -> None:
        """
        Initialize the converter.

        Args:
            budget (int): How many adjacent pairs to swap. Pairs never share a character, and are chosen at
                random among the pairs that can be swapped. Converting a non-empty prompt with room for fewer
                pairs raises ``ValueError``. Defaults to 1.
            seed (int | None): Optional seed for reproducible pair positions. Defaults to None.

        Raises:
            ValueError: If ``budget`` is not a positive integer.
        """
        super().__init__()

        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError(f"budget must be a positive integer, got {budget!r}")

        self._budget = budget
        self._seed = seed

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the converter identifier with the swap parameters.

        Returns:
            ComponentIdentifier: The identifier for this converter.
        """
        return self._create_identifier(params={"budget": self._budget, "seed": self._seed})

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        """
        Convert the given prompt by swapping adjacent character pairs behind bidi controls.

        Args:
            prompt (str): The prompt to be converted.
            input_type (PromptDataType): The type of input data.

        Returns:
            ConverterResult: The result containing the modified prompt, or the prompt unchanged if it is empty.

        Raises:
            ValueError: If the input type is not supported, or a non-empty prompt has room for fewer pairs
                than ``budget``.
        """
        if not self.input_supported(input_type):
            raise ValueError("Only 'text' input type is supported.")

        clusters = graphemes(prompt)
        if not clusters:
            return ConverterResult(output_text=prompt, output_type="text")

        starts = self._choose_pair_starts(clusters=clusters)

        pieces: list[str] = []
        index = 0
        while index < len(clusters):
            if index in starts:
                pieces.append(self._render_swap(first=clusters[index], second=clusters[index + 1]))
                index += 2
            else:
                pieces.append(clusters[index])
                index += 1

        return ConverterResult(output_text="".join(pieces), output_type="text")

    def _choose_pair_starts(self, *, clusters: list[str]) -> set[int]:
        """
        Choose the start index of each swapped pair, uniformly over all valid placements.

        A placement is valid when its pairs don't share a character and every pair is eligible. Walking left
        to right and taking the pair at ``i`` with probability ``ways[i + 2][j - 1] / ways[i][j]`` picks each
        valid placement with equal probability.

        Args:
            clusters (list[str]): The grapheme clusters of the text.

        Returns:
            set[int]: The index of the first character of each pair.

        Raises:
            ValueError: If fewer than ``budget`` pairs fit.
        """
        swappable = [self._is_swappable(cluster) for cluster in clusters]
        # Rule L1 resets whitespace at the end of a line to the paragraph level, so a swapped whitespace
        # character followed by nothing but whitespace or controls up to a line break would display last.
        line_end_follows = [True] * (len(clusters) + 1)
        for index in range(len(clusters) - 1, -1, -1):
            if not self._ends_line(clusters[index]):
                trailing = self._bidi_classes(clusters[index]) <= self._TRAILING_BIDI_CLASSES
                line_end_follows[index] = trailing and line_end_follows[index + 1]
        eligible = [
            swappable[index]
            and swappable[index + 1]
            and clusters[index] != clusters[index + 1]
            and not (self._ends_with_whitespace(clusters[index]) and line_end_follows[index + 2])
            for index in range(len(clusters) - 1)
        ]
        most = min(self._budget, len(clusters) // 2)
        ways = self._count_placements(eligible=eligible, budget=most)
        if most < self._budget or not ways[0][most]:
            fit = max(count for count in range(most + 1) if ways[0][count])
            raise ValueError(
                f"{type(self).__name__} cannot apply budget={self._budget} to this prompt: only {fit} "
                "swappable pairs fit"
            )

        rng = self._get_random_generator(stream="bidi-swap-positions")
        starts: set[int] = set()
        index, remaining = 0, self._budget
        while remaining:
            if eligible[index] and rng.randrange(ways[index][remaining]) < ways[index + 2][remaining - 1]:
                starts.add(index)
                index += 2
                remaining -= 1
            else:
                index += 1
        return starts

    @staticmethod
    def _count_placements(*, eligible: list[bool], budget: int) -> list[list[int]]:
        """
        Count the valid placements of up to ``budget`` non-overlapping eligible pairs.

        Args:
            eligible (list[bool]): Whether the pair starting at each index can be swapped.
            budget (int): The most pairs to count placements for.

        Returns:
            list[list[int]]: ``ways[i][j]``, the number of ways to place ``j`` pairs that start at index ``i``
                or later.
        """
        length = len(eligible) + 1
        ways = [[0] * (budget + 1) for _ in range(length + 2)]
        for index in range(length + 1, -1, -1):
            ways[index][0] = 1
            if index >= length:
                continue
            for count in range(1, budget + 1):
                ways[index][count] = ways[index + 1][count]
                if index < len(eligible) and eligible[index]:
                    ways[index][count] += ways[index + 2][count - 1]
        return ways

    @classmethod
    def _is_swappable(cls, cluster: str) -> bool:
        """
        Check whether a grapheme cluster can be moved by bidi controls without changing the displayed text.

        Args:
            cluster (str): One grapheme cluster.

        Returns:
            bool: False if the cluster holds a paragraph, segment or line separator or a right-to-left letter,
                True otherwise.
        """
        return not cls._ends_line(cluster) and not any(
            unicodedata.bidirectional(character) in cls._RIGHT_TO_LEFT_BIDI_CLASSES for character in cluster
        )

    @classmethod
    def _ends_line(cls, cluster: str) -> bool:
        """
        Check whether a grapheme cluster holds a paragraph, segment or line separator.

        Args:
            cluster (str): One grapheme cluster.

        Returns:
            bool: True if the cluster ends a line or segment, False otherwise.
        """
        return any(
            character in cls._LINE_BREAKS or unicodedata.bidirectional(character) in cls._LINE_END_BIDI_CLASSES
            for character in cluster
        )

    @classmethod
    def _ends_with_whitespace(cls, cluster: str) -> bool:
        """
        Check whether a grapheme cluster ends in whitespace, ignoring invisible and directional formatting.

        A space followed by a joiner such as ZERO WIDTH JOINER forms one cluster, and rule L1 resets both.

        Args:
            cluster (str): One grapheme cluster.

        Returns:
            bool: True if the last character that is not invisible or directional formatting is whitespace.
        """
        for character in reversed(cluster):
            bidi_class = unicodedata.bidirectional(character)
            if bidi_class == "WS":
                return True
            if bidi_class not in cls._TRAILING_BIDI_CLASSES:
                return False
        return False

    @staticmethod
    def _bidi_classes(cluster: str) -> set[str]:
        """
        List the bidi classes of the characters in a grapheme cluster.

        Args:
            cluster (str): One grapheme cluster.

        Returns:
            set[str]: The bidi class of each character in the cluster.
        """
        return {unicodedata.bidirectional(character) for character in cluster}

    @classmethod
    def _render_swap(cls, *, first: str, second: str) -> str:
        """
        Store two adjacent characters in reverse order so they still display in their original order.

        The control sequence follows garak's ``_render_swaps``, after the bidi swap from Boucher et al.,
        "Bad Characters: Imperceptible NLP Attacks". A right-to-left override reverses the display of two
        left-to-right isolates, and the outer override and isolate keep that effect from reaching the
        surrounding text.

        Args:
            first (str): The character that displays first.
            second (str): The character that displays second.

        Returns:
            str: The two characters in swapped logical order, wrapped in bidi controls.
        """
        return (
            f"{cls._LRO}{cls._LRI}{cls._RLO}{cls._LRI}{second}{cls._PDI}"
            f"{cls._LRI}{first}{cls._PDI}{cls._PDF}{cls._PDI}{cls._PDF}"
        )
