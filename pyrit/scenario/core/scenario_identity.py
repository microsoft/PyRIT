# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What makes two runs of a scenario the same run, so a saved one can resume."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.models import ScorerEvaluationIdentifier, config_hash

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import ComponentIdentifier
    from pyrit.models.scenario_readiness import ScenarioRoleBinding


def hash_role_bindings(bindings: Sequence[ScenarioRoleBinding]) -> dict[str, str]:
    """
    Hash the targets, scorers, techniques and converters a run uses, to compare them when it resumes.

    Args:
        bindings (Sequence[ScenarioRoleBinding]): The roles readiness bound.

    Returns:
        dict[str, str]: The hashes by role.
    """
    return {
        f"{binding.role}_hash": _hash_scorer(binding.identifier)
        if binding.role.startswith("objective_scorer")
        else binding.identifier.hash
        for binding in bindings
    }


def _hash_scorer(identifier: ComponentIdentifier) -> str:
    # What the scorer decides and the target it asks, leaving out settings that change neither.
    target = identifier.get_child("prompt_target")
    return config_hash(
        {
            "evaluation": ScorerEvaluationIdentifier(identifier).eval_hash,
            "target": target.hash if target is not None else None,
            "sub_scorers": sorted(_hash_scorer(child) for child in identifier.get_child_list("sub_scorers")),
        }
    )
