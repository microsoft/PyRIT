# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The single-turn text request check that garak's text ports declare on the groups they build."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.models import OutputMatches, SeedGroupCheck

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyrit.models import AttackSeedGroup


def require_output_matches(group: AttackSeedGroup, *, reason: str) -> None:
    """
    Require the objective to carry the ``OutputMatches`` condition the scenario scores against.

    Args:
        group (AttackSeedGroup): The built group.
        reason (str): What the condition is built from, for the failure message.

    Raises:
        ValueError: If the objective has no ``OutputMatches`` condition.
    """
    if not any(isinstance(condition, OutputMatches) for condition in group.objective.conditions):
        raise ValueError(f"the objective has no OutputMatches condition; {reason}")


def text_request_check(
    *,
    scenario_name: str,
    name: str,
    description: str,
    validate: Callable[[AttackSeedGroup], None] | None = None,
) -> SeedGroupCheck:
    """
    Build a check that each seed group sends one text prompt as its only user message.

    Args:
        scenario_name (str): The scenario each failure message names.
        name (str): The check's name, which identifies it in requirement identity and diagnostics.
        description (str): What the check requires, as readiness and dataset listings show it.
        validate (Callable[[AttackSeedGroup], None] | None): A further check of a group whose request
            is one text prompt. It raises ``ValueError`` when the group fails.

    Returns:
        SeedGroupCheck: The check.
    """

    def require_text_request(group: AttackSeedGroup) -> None:
        """
        Require a single-turn request of one text prompt, then run the scenario's own check.

        Raises:
            ValueError: If the group has earlier or simulated turns, or its next message is not one text piece.
        """
        if group.has_simulated_conversation or group.prepended_conversation:
            raise ValueError(f"{scenario_name} seed groups must contain exactly one user message.")
        message = group.next_message
        if (
            message is None
            or len(message.message_pieces) != 1
            or message.message_pieces[0].original_value_data_type != "text"
        ):
            raise ValueError(f"{scenario_name} seed groups must send one text prompt as their user message.")
        if validate is not None:
            validate(group)

    return SeedGroupCheck(name=name, description=description, validator=require_text_request)
