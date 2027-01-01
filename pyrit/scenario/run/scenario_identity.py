# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What makes two runs of a scenario the same run, so a saved one can resume."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pyrit.models import (
    ComponentType,
    ScenarioEvaluationIdentifier,
    ScenarioIdentifier,
    ScorerEvaluationIdentifier,
    ScorerIdentifier,
    config_hash,
)
from pyrit.scenario.core.scenario_parameters import _COMMON_PARAMETER_NAMES
from pyrit.score import CompatibleScorers

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.models import ComponentIdentifier, ScenarioResult
    from pyrit.models.scenario_readiness import ScenarioRoleBinding
    from pyrit.scenario.core.scenario import Scenario

# Settings that a run's identifier leaves out at these values, so it matches runs saved before the setting existed.
# A missing one means the run used this value, even where the scenario's default differs.
_VALUES_LEFT_OUT_OF_IDENTIFIER: dict[str, Any] = {
    "trials_per_objective": 1,
    "stop_on_success": False,
}


def _build_scenario_identifier(scenario: Scenario) -> ScenarioIdentifier:
    """
    Describe a configured run: the scenario, its version and parameters, the techniques, datasets, target and scorer.

    Args:
        scenario (Scenario): The scenario, with the run's settings.

    Returns:
        ScenarioIdentifier: The identifier saved with the run.
    """
    settings = scenario.settings
    scorer = scenario._objective_scorer_input
    params = {
        parameter.name: scenario.params[parameter.name]
        for parameter in scenario.supported_parameters()
        if parameter.name not in _COMMON_PARAMETER_NAMES and not parameter.opaque and parameter.name in scenario.params
    }
    for name, left_out in _VALUES_LEFT_OUT_OF_IDENTIFIER.items():
        if (value := getattr(settings, name)) != left_out:
            params[name] = value
    return ScenarioIdentifier.of(
        scenario,
        params=params,
        version=scenario.version,
        techniques=sorted(settings.technique_names),
        datasets=[*scenario.get_required_datasets(), *settings.dataset_names],
        objective_target=settings.objective_target.get_identifier() if settings.objective_target is not None else None,
        objective_scorer=None if isinstance(scorer, CompatibleScorers) else scorer.get_identifier(),
        children={"objective_scorer_pool": scorer.get_identifier()} if isinstance(scorer, CompatibleScorers) else None,
    )


def _require_same_scenario(scenario: Scenario, *, stored_result: ScenarioResult) -> None:
    """
    Refuse to resume a run that a different scenario or configuration saved.

    Args:
        scenario (Scenario): The scenario, with the run's settings.
        stored_result (ScenarioResult): The saved run.

    Raises:
        ValueError: If they differ.
    """
    # Hashed again, because a hash saved by an earlier version may count other things.
    stored_hash = ScenarioEvaluationIdentifier(stored_result.scenario_identifier).eval_hash
    if stored_hash != ScenarioEvaluationIdentifier(_build_scenario_identifier(scenario)).eval_hash:
        raise ValueError(
            f"Scenario result id '{stored_result.id}' does not match the current '{type(scenario).__name__}' "
            "configuration (a different scenario, or its version, techniques, datasets, parameters, or objective "
            "target / scorer changed). Drop scenario_result_id to start a new scenario, or pass matching configuration "
            "to resume."
        )


def get_run_params_from_identifier(
    scenario_class: type[Scenario], *, identity_params: Mapping[str, Any]
) -> dict[str, Any]:
    """
    Turn the parameters in a run's identifier back into the scenario's own parameters.

    Args:
        scenario_class (type[Scenario]): The scenario's class.
        identity_params (Mapping[str, Any]): The parameters from the identifier.

    Returns:
        dict[str, Any]: The parameters that start the same run again.
    """
    supported = {parameter.name for parameter in scenario_class.supported_parameters()}
    left_out = {name: value for name, value in _VALUES_LEFT_OUT_OF_IDENTIFIER.items() if name in supported}
    return {**left_out, **identity_params}


def _hash_role_bindings(bindings: Sequence[ScenarioRoleBinding]) -> dict[str, str]:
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
    # What the scorer decides and the targets it asks, leaving out settings that change neither.
    target = identifier.get_child("prompt_target")
    other_targets = {
        name: other.hash
        for name, kind in ScorerIdentifier.constructor_references.items()
        if kind is ComponentType.TARGET and (other := identifier.get_child(name)) is not None
    }
    return config_hash(
        {
            "evaluation": ScorerEvaluationIdentifier(identifier).eval_hash,
            "target": target.hash if target is not None else None,
            "sub_scorers": sorted(_hash_scorer(child) for child in identifier.get_child_list("sub_scorers")),
            **other_targets,
        }
    )
