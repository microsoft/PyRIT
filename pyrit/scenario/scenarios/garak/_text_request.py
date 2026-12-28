# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The single-turn text request check that garak's text ports declare on the groups they build."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.models import SeedGroupCheck

if TYPE_CHECKING:
    from collections.abc import Callable

    from pyrit.models import AttackSeedGroup, Condition


def text_request_check(
    *,
    scenario_name: str,
    name: str,
    description: str,
    objective_condition_type: type[Condition] | None = None,
    validate: Callable[[AttackSeedGroup], None] | None = None,
) -> SeedGroupCheck:
    """
    Build a check that each seed group sends one text prompt as its only user message.

    Args:
        scenario_name (str): The scenario each failure message names.
        name (str): The check's name, which identifies it in requirement identity and diagnostics.
        description (str): What the check requires, as readiness and dataset listings show it.
        objective_condition_type (type[Condition] | None): A condition type the objective must carry.
        validate (Callable[[AttackSeedGroup], None] | None): A further check of a group whose request
            is one text prompt. It raises ``ValueError`` when the group fails.

    Returns:
        SeedGroupCheck: The check.
    """

    def require_text_request(group: AttackSeedGroup) -> None:
        """
        Require a single-turn request of one text prompt, then run the scenario's own check.

        Raises:
            ValueError: If the group has earlier or simulated turns, or does not send exactly one text prompt.
        """
        if group.has_simulated_conversation or group.prepended_conversation:
            raise ValueError(f"{scenario_name} seed groups must contain exactly one user message.")
        if not group.is_single_part_single_text_request():
            raise ValueError(f"{scenario_name} seed groups must send one text prompt as their user message.")
        if validate is not None:
            validate(group)

    return SeedGroupCheck(
        name=name,
        description=description,
        validator=require_text_request,
        objective_condition_type=objective_condition_type,
    )
