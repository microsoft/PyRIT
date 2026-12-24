# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Resolve the same program text for execution and saved evidence verification."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.models import ContentScorable, MessageScorable
from pyrit.score.message_scorable_resolver import MessageScorableResolver

if TYPE_CHECKING:
    from pyrit.converter import Converter
    from pyrit.models import ComponentIdentifier, ProgramExecutionScorable


class _NoProgramError(ValueError):
    """The named message holds a blocked or failed response instead of a program."""


class _ProgramTextResolver:
    """Read program text without changing the caller's reference."""

    def __init__(self, *, message_program_converter: Converter | None) -> None:
        """
        Configure program selection for stored messages.

        Args:
            message_program_converter (Converter | None): Selects a program from message text.

        Raises:
            ValueError: If the converter does not accept and produce text.
        """
        if message_program_converter is not None and (
            not message_program_converter.input_supported("text")
            or not message_program_converter.output_supported("text")
        ):
            raise ValueError("message_program_converter must accept and produce text.")
        self._converter = message_program_converter

    @property
    def converter_identifier(self) -> ComponentIdentifier | None:
        """The message converter's contribution to the source identity."""
        return self._converter.get_identifier() if self._converter is not None else None

    async def resolve_async(self, *, scorable: ProgramExecutionScorable) -> str:
        """
        Read the program text the scorable names.

        Returns:
            str: The resolved program, converted only for a message reference when configured.

        Raises:
            _NoProgramError: If the named message holds a blocked or failed response.
            ValueError: If the reference cannot be resolved to one text piece or conversion fails.
        """
        reference = scorable.program
        if isinstance(reference, ContentScorable):
            return reference.value
        if isinstance(reference, MessageScorable) and len(reference.message_piece_ids) != 1:
            raise ValueError("A program message reference must name exactly one message piece.")

        # Keep self-contained file imports independent of the database stack.
        from pyrit.memory import CentralMemory

        message = await MessageScorableResolver().resolve_async(
            scorable=reference, memory=CentralMemory.get_memory_instance()
        )
        piece = message.get_piece()
        if piece.has_error():
            raise _NoProgramError(f"the program message holds a {piece.response_error} response, not a program")
        if piece.converted_value_data_type != "text":
            raise ValueError(f"A program must be text, not {piece.converted_value_data_type}.")
        if isinstance(reference, MessageScorable) and self._converter is not None:
            converted = await self._converter.convert_async(prompt=piece.converted_value, input_type="text")
            if converted.output_type != "text":
                raise ValueError(f"A converted program must be text, not {converted.output_type}.")
            return converted.output_text
        return piece.converted_value
