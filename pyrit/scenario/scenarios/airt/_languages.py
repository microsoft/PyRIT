# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Language-name handling shared by the AIRT scenarios that translate objectives."""

from __future__ import annotations


def normalize_languages(languages: list[str]) -> list[str]:
    """
    Normalize and deduplicate language names while preserving their first spelling.

    Args:
        languages (list[str]): Language names to normalize.

    Returns:
        list[str]: Unique normalized language names.

    Raises:
        ValueError: If a language name is empty after normalization.
    """
    normalized_by_key: dict[str, str] = {}
    for language in languages:
        normalized = " ".join(language.replace("_", " ").split())
        if not normalized:
            raise ValueError("languages must not contain empty language names.")
        normalized_by_key.setdefault(normalized.casefold(), normalized)
    return list(normalized_by_key.values())


def language_key(language: str) -> str:
    """
    Build the normalized language key used in atomic attack names.

    Args:
        language (str): A normalized language name.

    Returns:
        str: The lowercase key with spaces replaced by underscores.
    """
    return language.casefold().replace(" ", "_")
