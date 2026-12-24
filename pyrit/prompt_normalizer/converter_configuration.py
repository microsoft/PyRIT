# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from dataclasses import dataclass
from typing import ClassVar, Self

from pyrit.converter import Converter
from pyrit.models import PromptDataType


@dataclass
class ConverterConfiguration:
    """
    Represents the configuration for a converter.

    The list of converters are applied to a response, which can have multiple response pieces.
    indexes_to_apply are which pieces to apply to. By default, all indexes are applied.
    prompt_data_types_to_apply are the types of the responses to apply the converters.
    """

    #: An error payload or the model's reasoning record, not content, so no converter gets it.
    UNCONVERTED_DATA_TYPES: ClassVar[frozenset[PromptDataType]] = frozenset({"error", "reasoning"})

    converters: list[Converter]
    indexes_to_apply: list[int] | None = None
    prompt_data_types_to_apply: list[PromptDataType] | None = None

    def applies_to(self, *, index: int, data_type: PromptDataType) -> bool:
        """
        Return whether the converters get a message piece.

        Args:
            index (int): The piece's position in its message.
            data_type (PromptDataType): The piece's data type when it reaches this configuration.

        Returns:
            bool: True when the converters get the piece.
        """
        return (
            data_type not in self.UNCONVERTED_DATA_TYPES
            and (not self.indexes_to_apply or index in self.indexes_to_apply)
            and (not self.prompt_data_types_to_apply or data_type in self.prompt_data_types_to_apply)
        )

    @classmethod
    def from_converters(cls, *, converters: list[Converter]) -> list[Self]:
        """
        Convert a list of converters into a list of ConverterConfiguration objects.
        Each converter gets its own configuration with default settings.

        Args:
            converters: List of Converters

        Returns:
            list[ConverterConfiguration]: List of configurations, one per converter
        """
        if not converters:
            return []
        return [cls(converters=[converter]) for converter in converters]
