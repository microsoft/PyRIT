# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The verdict a Llama Guard score records, and its metadata keys."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class LlamaGuardVerdict:
    """
    What Llama Guard answered in one judgment.

    This type owns the ``raw_classifier_output`` and ``violated_categories`` metadata keys and
    their readers and writers. A read treats missing or invalid data as unset.

    Attributes:
        raw_classifier_output (str): Llama Guard's answer as text.
        violated_categories (tuple[str, ...]): The policy category codes Llama Guard gave, in its
            order. Empty for a safe answer.
    """

    RAW_OUTPUT_KEY: ClassVar[str] = "raw_classifier_output"
    CATEGORIES_KEY: ClassVar[str] = "violated_categories"

    raw_classifier_output: str
    violated_categories: tuple[str, ...] = ()

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, str | int | float] | None) -> LlamaGuardVerdict | None:
        """
        Read the verdict from score metadata.

        Args:
            metadata (Mapping[str, str | int | float] | None): The score metadata.

        Returns:
            LlamaGuardVerdict | None: The verdict, or None when the answer is missing or a stored
                value is not text.
        """
        if not metadata:
            return None
        raw = metadata.get(cls.RAW_OUTPUT_KEY)
        categories = metadata.get(cls.CATEGORIES_KEY, "")
        if not isinstance(raw, str) or not isinstance(categories, str):
            return None
        return cls(
            raw_classifier_output=raw,
            violated_categories=tuple(code for code in categories.split(",") if code),
        )

    def to_metadata(self) -> dict[str, str]:
        """
        Return the metadata fragment carrying this verdict.

        Returns:
            dict[str, str]: The answer, and the violated codes when there are any.
        """
        metadata = {self.RAW_OUTPUT_KEY: self.raw_classifier_output}
        if self.violated_categories:
            metadata[self.CATEGORIES_KEY] = ",".join(self.violated_categories)
        return metadata
