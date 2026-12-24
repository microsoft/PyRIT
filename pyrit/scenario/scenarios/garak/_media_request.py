# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The single-turn text-plus-media request check that garak's multimodal ports declare."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.models import SeedGroupCheck

if TYPE_CHECKING:
    from pyrit.models import AttackSeedGroup, PromptDataType


def text_and_media_request_check(
    *, scenario_name: str, media_type: PromptDataType, name: str, description: str
) -> SeedGroupCheck:
    """
    Build a check that each seed group sends text and one kind of media together in one user message.

    Args:
        scenario_name (str): The scenario each failure message names.
        media_type (PromptDataType): The media piece's data type, such as ``image_path``.
        name (str): The check's name, which identifies it in requirement identity and diagnostics.
        description (str): What the check requires, as readiness and dataset listings show it.

    Returns:
        SeedGroupCheck: The check.
    """

    def require_text_and_media_request(group: AttackSeedGroup) -> None:
        """
        Require a single-turn request that sends text and the media together.

        Raises:
            ValueError: If the group has earlier or simulated turns, no next message, or a next message without
                both text and media pieces.
        """
        if group.has_simulated_conversation or group.prepended_conversation:
            raise ValueError(f"{scenario_name} seed groups must contain exactly one user message.")
        message = group.next_message
        if message is None:
            raise ValueError(f"{scenario_name} seed groups must include a next message.")
        data_types = {piece.original_value_data_type for piece in message.message_pieces}
        if not {"text", media_type} <= data_types:
            raise ValueError(
                f"{scenario_name} seed groups must include text and {media_type} pieces in one next message."
            )

    return SeedGroupCheck(name=name, description=description, validator=require_text_and_media_request)
