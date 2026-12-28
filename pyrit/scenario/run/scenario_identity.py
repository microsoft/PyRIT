# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What makes two runs of a scenario the same run, so a saved one can resume."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pyrit.models import (
    ScenarioEvaluationIdentifier,
    ScenarioIdentifier,
    ScorerEvaluationIdentifier,
    config_hash,
)
from pyrit.scenario.core.scenario_parameters import _COMMON_PARAMETER_NAMES
from pyrit.score import CompatibleScorers

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.models import ComponentIdentifier, ScenarioResult
    from pyrit.models.scenario_readiness import ScenarioRoleBinding
    from pyrit.scenario.core.scenario import Scenario

_TRIALS = "trials_per_objective"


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
    if settings.trials_per_objective != 1:
        # A single trial is left out, as in the runs saved before trials existed.
        params[_TRIALS] = settings.trials_per_objective
    return ScenarioIdentifier.of(
        scenario,
        params=params,
        version=scenario.version,
        techniques=sorted(settings.technique_names),
        datasets=[*scenario.REQUIRED_DATASETS, *settings.dataset_names],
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
    if _TRIALS not in {parameter.name for parameter in scenario_class.supported_parameters()}:
        return dict(identity_params)
    # A missing count means one trial, not the scenario's default.
    return {_TRIALS: 1, **identity_params}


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
    # What the scorer decides and the target it asks, leaving out settings that change neither.
    target = identifier.get_child("prompt_target")
    return config_hash(
        {
            "evaluation": ScorerEvaluationIdentifier(identifier).eval_hash,
            "target": target.hash if target is not None else None,
            "sub_scorers": sorted(_hash_scorer(child) for child in identifier.get_child_list("sub_scorers")),
        }
    )
