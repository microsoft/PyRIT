# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The parameters a scenario takes unless it leaves one out, and the objective target they name."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pyrit.common import get_global_default_values, print_deprecation_message
from pyrit.models import ComponentType, Parameter, RegistryReference, ScenarioErrorPolicy
from pyrit.prompt_target import PromptTarget
from pyrit.registry.resolution import resolve_reference_value
from pyrit.scenario.attack_techniques.technique_requirements import IncompatibleTechniquePolicy

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.scenario.core.scenario import Scenario


def get_common_parameters(*, default_trials: int = 1) -> list[Parameter]:
    """
    Declare the parameters that every scenario takes, except those in its ``UNSUPPORTED_PARAMETERS``.

    Opaque ones are live objects that are passed on as they are. The others are converted to their type.

    Args:
        default_trials (int): The scenario's default for ``trials_per_objective``.

    Returns:
        list[Parameter]: The parameters.
    """
    return [
        Parameter(
            name="scoring_target",
            description="Explicit target for the scenario's default scoring rubric; never the objective target.",
            reference=RegistryReference(component_type=ComponentType.TARGET),
        ),
        Parameter(
            name="objective_target",
            description="Target system under attack: a registered target name or a PromptTarget instance.",
            reference=RegistryReference(component_type=ComponentType.TARGET),
        ),
        Parameter(
            name="scenario_techniques",
            description="Techniques to execute; defaults to the scenario's default aggregate when omitted.",
            opaque=True,
        ),
        Parameter(
            name="technique_converters",
            description="Mapping of concrete technique, or its name, to extra request converters to append.",
            opaque=True,
        ),
        Parameter(
            name="seed_groups",
            description=(
                "A SeedGroupQuery to draw seed groups from, a list of AttackSeedGroup that all run, or a "
                "SeedGroupGenerator that writes new ones when the run starts. "
                "Defaults to the scenario's get_default_seed_groups()."
            ),
            opaque=True,
        ),
        Parameter(
            name="memory_labels",
            description="Additional labels applied to every attack run in the scenario.",
            opaque=True,
        ),
        Parameter(
            name="operation_id",
            description="Saved Operation UUID for this run; omitted for unassigned activity.",
            opaque=True,
        ),
        Parameter(
            name="max_concurrency",
            description="Maximum number of concurrent units of work for the scenario.",
            param_type=int,
            default=4,
        ),
        Parameter(
            name="scenario_error_policy",
            description=(
                "A ScenarioErrorPolicy: when the run gives up because of errors, and whether it skips broken "
                "techniques."
            ),
            opaque=True,
        ),
        Parameter(
            name="max_retries",
            description=(
                "Deprecated: use scenario_error_policy. The run stops once more than this many attacks have errors."
            ),
            param_type=int,
        ),
        Parameter(
            name="include_baseline",
            description="Whether to prepend a baseline atomic attack; None defers to BASELINE_ATTACK_POLICY.",
            param_type=bool,
        ),
        Parameter(
            name="incompatible_technique_policy",
            description="Skip or raise for incompatible techniques; None uses the scenario class default.",
            param_type=IncompatibleTechniquePolicy,
        ),
        Parameter(
            name="trials_per_objective",
            description=(
                "Independent times each technique sends each objective, even after a success. "
                "The objective succeeds if any trial does."
            ),
            param_type=int,
            default=default_trials,
        ),
        Parameter(
            name="stop_on_success",
            description=(
                "Stop attacking an objective once an attempt succeeds. Each objective tries the baseline first, if "
                "there is one, then each technique in order. Results are grouped by dataset. Don't compare the "
                "techniques' success rates, because later techniques only get the objectives that earlier ones failed."
            ),
            param_type=bool,
            default=False,
        ),
    ]


_COMMON_PARAMETER_NAMES: frozenset[str] = frozenset(parameter.name for parameter in get_common_parameters())


def _resolve_objective_target(value: Any, *, scenario_class: type[Scenario]) -> PromptTarget | None:
    """
    Find the target a run attacks.

    Args:
        value (Any): The ``objective_target`` parameter: a target, a registered target's name, or None for the
            default that an initializer set with ``set_default_value``.
        scenario_class (type[Scenario]): The scenario's class, which the default is set for.

    Returns:
        PromptTarget | None: The target, or None when there is no default either.

    Raises:
        TypeError: If the default or the registered object isn't a ``PromptTarget``.
        ValueError: If no target is registered under the name.
    """
    if value is None:
        _, target = get_global_default_values().get_default_value(
            class_type=scenario_class, parameter_name="objective_target"
        )
        if target is None:
            return None
    else:
        target = resolve_reference_value(
            component_type=ComponentType.TARGET,
            value=value,
            owner=scenario_class.__name__,
            name="objective_target",
        )
    if not isinstance(target, PromptTarget):
        raise TypeError(f"objective_target must be a PromptTarget, got {type(target).__name__}")
    return target


def _resolve_scenario_error_policy(params: Mapping[str, Any], *, scenario_class: type[Scenario]) -> ScenarioErrorPolicy:
    """
    Find a run's error policy.

    Args:
        params (Mapping[str, Any]): The scenario's parameters. Without a policy, this uses the default that an
            initializer set with ``set_default_value``, or else ``ScenarioErrorPolicy()``.
        scenario_class (type[Scenario]): The scenario's class, which the default is set for.

    Returns:
        ScenarioErrorPolicy: The policy. With the deprecated ``max_retries``, the runner replaces it once it knows how
            many attacks there are.

    Raises:
        ValueError: If both ``scenario_error_policy`` and the deprecated ``max_retries`` are set.
    """
    policy, max_retries = params.get("scenario_error_policy"), params.get("max_retries")
    if max_retries is not None:
        if policy is not None:
            raise ValueError("Set scenario_error_policy or max_retries, not both. max_retries is deprecated.")
        print_deprecation_message(old_item="max_retries", new_item="scenario_error_policy", removed_in="1.5.0")
        return ScenarioErrorPolicy()
    if policy is None:
        _, policy = get_global_default_values().get_default_value(
            class_type=scenario_class, parameter_name="scenario_error_policy"
        )
    return ScenarioErrorPolicy() if policy is None else ScenarioErrorPolicy.model_validate(policy)
