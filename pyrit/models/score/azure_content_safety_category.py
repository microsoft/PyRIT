# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The Azure Content Safety category name behind a harm score, and its metadata key."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

if TYPE_CHECKING:
    from collections.abc import Mapping


@dataclass(frozen=True)
class AzureContentSafetyCategory:
    """
    The category name Azure Content Safety reported for a score, such as ``Hate`` or ``SelfHarm``.

    The score's ``score_category`` holds the ``HarmCategory`` name; this type owns the
    ``azure_category`` metadata key that keeps Azure's own name beside it.

    Attributes:
        name (str): The Azure category name.
    """

    METADATA_KEY: ClassVar[str] = "azure_category"

    name: str

    def __post_init__(self) -> None:
        """
        Validate the name.

        Raises:
            ValueError: If the name is empty.
        """
        if not self.name:
            raise ValueError("An Azure Content Safety category name must not be empty.")

    def to_metadata(self) -> dict[str, str]:
        """
        Return the metadata fragment carrying this category name.

        Returns:
            dict[str, str]: The category metadata.
        """
        return {self.METADATA_KEY: self.name}

    @classmethod
    def from_metadata(cls, *, metadata: Mapping[str, str | int | float] | None) -> AzureContentSafetyCategory | None:
        """
        Read the Azure category name; a missing or non-text value is unset.

        Returns:
            AzureContentSafetyCategory | None: The recorded name, or None when absent or unusable.
        """
        raw = metadata.get(cls.METADATA_KEY) if metadata else None
        if not isinstance(raw, str) or not raw:
            return None
        return cls(name=raw)
