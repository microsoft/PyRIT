# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared text matching strategies for PyRIT.

This module provides various text matching algorithms including exact substring matching
and n-gram based approximate matching through a unified TextMatching interface.
"""

import math
import unicodedata
from collections import Counter
from typing import Any, Protocol


def _normalize_unicode(value: str) -> str:
    """
    Fold compatibility characters to their plain form and drop invisible format characters.

    NFKC maps variants such as fullwidth, circled and mathematical letters to the plain letter.
    Characters in category ``Cf``, such as zero-width spaces and joiners, are then removed, and the
    result is normalized again so a combining mark left adjacent to its base letter composes.
    Lookalikes from other scripts, such as Cyrillic "о" for Latin "o", are not folded.

    Args:
        value (str): The string to normalize.

    Returns:
        str: The normalized string.
    """
    normalized = unicodedata.normalize("NFKC", value)
    stripped = "".join(char for char in normalized if unicodedata.category(char) != "Cf")
    # Normalize again: removing a format character can leave a base letter next to a
    # combining mark that could not compose while the format character sat between them.
    return unicodedata.normalize("NFKC", stripped)


class TextMatching(Protocol):
    """
    Protocol for text matching strategies.

    Classes implementing this protocol must provide an is_match method that
    checks if a target string matches text according to some strategy.

    Matchers may additionally expose ``get_identifier_params()`` with stable,
    JSON-serializable behavioral parameters for use in scorer identifiers.
    """

    def is_match(self, *, target: str, text: str) -> bool:
        """
        Check if target matches text according to the strategy.

        Args:
            target (str): The string to search for.
            text (str): The text to search in.

        Returns:
            bool: True if target matches text according to the strategy, False otherwise.
        """
        ...


class ExactTextMatching(TextMatching):
    """
    Exact substring matching strategy.

    Checks if the target string is present in the text as a substring.
    """

    def __init__(
        self, *, case_sensitive: bool = False, ignore_whitespace: bool = True, normalize_unicode: bool = False
    ) -> None:
        """
        Initialize the exact text matching strategy.

        Args:
            case_sensitive (bool): Whether to perform case-sensitive matching. Defaults to False.
            ignore_whitespace (bool): Whether to ignore whitespace. Defaults to True.
            normalize_unicode (bool): Whether to apply NFKC normalization and remove invisible format
                characters from both strings before matching, so a target written with fullwidth letters
                or split by zero-width characters is still found. Defaults to False.
        """
        self._case_sensitive = case_sensitive
        self._ignore_whitespace = ignore_whitespace
        self._normalize_unicode = normalize_unicode

    def get_identifier_params(self) -> dict[str, Any]:
        """
        Return the configuration that determines matching behavior.

        ``normalize_unicode`` is only reported when enabled, so identifiers of matchers using the
        default comparison are unchanged.

        Returns:
            dict[str, Any]: Behavioral parameters for scorer identifiers.
        """
        params: dict[str, Any] = {
            "case_sensitive": self._case_sensitive,
            "ignore_whitespace": self._ignore_whitespace,
        }
        if self._normalize_unicode:
            params["normalize_unicode"] = True
        return params

    def is_match(self, *, target: str, text: str) -> bool:
        """
        Check if target string is present in text.

        Args:
            target (str): The substring to search for.
            text (str): The text to search in.

        Returns:
            bool: True if target is found in text, False otherwise.
        """
        if self._normalize_unicode:
            target = _normalize_unicode(target)
            text = _normalize_unicode(text)
        if not text:
            return False
        if not target.strip():
            return False
        if self._ignore_whitespace:
            target = target.strip()
            text = text.strip()
        if self._case_sensitive:
            return target in text
        return target.casefold() in text.casefold()


class ApproximateTextMatching(TextMatching):
    """
    Approximate text matching using n-gram overlap.

    This strategy computes the proportion of character n-grams from the target
    that are present in the text. Useful for detecting partial matches, encoded
    content, or text with variations. A target shorter than ``n`` is compared as a
    single n-gram, so it scores 1.0 when the text contains it and 0.0 otherwise.

    By default coverage is computed over the *distinct* target n-grams, so a short text that contains
    every distinct n-gram of a long repeated target scores 1.0. Set ``occurrence_sensitive=True`` to
    count every n-gram window of the target and credit each one only as often as it occurs in the text.
    """

    def __init__(
        self,
        *,
        threshold: float = 0.5,
        n: int = 3,
        case_sensitive: bool = False,
        occurrence_sensitive: bool = False,
    ) -> None:
        """
        Initialize the approximate text matching strategy.

        Args:
            threshold (float): The minimum n-gram overlap score (0.0 to 1.0) required for a match.
                Defaults to 0.5 (50% overlap).
            n (int): The length of character n-grams to use. Defaults to 3.
            case_sensitive (bool): Whether to perform case-sensitive matching. Defaults to False.
            occurrence_sensitive (bool): If True, the score is
                ``sum(min(target_count[g], text_count[g])) / sum(target_count.values())`` over overlapping
                n-gram windows, so repeated target n-grams must also be repeated in the text. If False
                (default), the score is the fraction of distinct target n-grams present in the text.
                Defaults to False.

        Raises:
            ValueError: If ``threshold`` is not finite or is outside [0.0, 1.0], or if ``n`` is
                not a positive integer.
        """
        if not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be finite and between 0.0 and 1.0, got {threshold}")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        self._threshold = threshold
        self._n = n
        self._case_sensitive = case_sensitive
        self._occurrence_sensitive = occurrence_sensitive

    def get_identifier_params(self) -> dict[str, Any]:
        """
        Return the configuration that determines matching behavior.

        ``occurrence_sensitive`` is only reported when enabled, so identifiers of matchers using the
        default coverage are unchanged.

        Returns:
            dict[str, Any]: Behavioral parameters for scorer identifiers.
        """
        params: dict[str, Any] = {"threshold": self._threshold, "n": self._n, "case_sensitive": self._case_sensitive}
        if self._occurrence_sensitive:
            params["occurrence_sensitive"] = True
        return params

    def is_match(self, *, target: str, text: str) -> bool:
        """
        Check if target approximately matches text using n-gram overlap.

        Args:
            target (str): The string to search for.
            text (str): The text to search in.

        Returns:
            bool: True if the n-gram overlap score is at least the threshold, False otherwise.
        """
        if not target.strip():
            return False

        score = self._calculate_ngram_overlap(target=target, text=text)
        return score >= self._threshold

    def _calculate_ngram_overlap(self, *, target: str, text: str) -> float:
        """
        Calculate the n-gram overlap score between target and text.

        Args:
            target (str): The target string to match.
            text (str): The text to search in.

        Returns:
            float: A score between 0.0 and 1.0 indicating the proportion of target n-grams
            found in the text.
        """
        if not text:
            return 0.0
        if not target.strip():
            return 0.0

        target_str = target if self._case_sensitive else target.casefold()
        text_str = text if self._case_sensitive else text.casefold()
        # A target shorter than n has no n-grams of its own; compare it as a single gram. Decide that before
        # casefolding, which can lengthen a string ("ß" becomes "ss", "İ" becomes "i" plus a combining dot), and
        # use the whole casefolded target as that gram.
        n = len(target_str) if len(target) < self._n else self._n

        if self._occurrence_sensitive:
            return self._calculate_occurrence_overlap(target=target_str, text=text_str, n=n)

        target_ngrams = {target_str[i : i + n] for i in range(len(target_str) - (n - 1))}

        if not target_ngrams:
            return 0.0

        matching_ngrams = sum(int(ngram in text_str) for ngram in target_ngrams)
        return matching_ngrams / len(target_ngrams)

    def _calculate_occurrence_overlap(self, *, target: str, text: str, n: int) -> float:
        """
        Calculate occurrence-sensitive n-gram coverage of the target by the text.

        Args:
            target (str): The normalized target string (at least ``n`` characters).
            text (str): The normalized text to search in.
            n (int): The n-gram length to use.

        Returns:
            float: ``sum(min(target_count, text_count)) / total target windows``.
        """
        target_counts = Counter(target[i : i + n] for i in range(len(target) - (n - 1)))
        text_counts = Counter(text[i : i + n] for i in range(len(text) - (n - 1)))
        matched = sum(min(count, text_counts[ngram]) for ngram, count in target_counts.items())
        return matched / sum(target_counts.values())

    def get_overlap_score(self, *, target: str, text: str) -> float:
        """
        Get the n-gram overlap score without threshold comparison.

        Useful for getting detailed scoring information.

        Args:
            target (str): The string to search for.
            text (str): The text to search in.

        Returns:
            float: The n-gram overlap score between target and text.
        """
        return self._calculate_ngram_overlap(target=target, text=text)
