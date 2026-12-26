# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tell the author of a scenario written for an earlier PyRIT version what changed, when the class is defined.

Remove in 1.5.0, with ``Scenario.__new__`` and the ``removed_arguments`` parameter. The two ``TARGET_REQUIREMENTS``
members go in 1.4.0.
"""

from __future__ import annotations

import inspect
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pyrit.common import print_deprecation_message
from pyrit.prompt_target import TargetRequirements

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.scenario.core.scenario import Scenario

#: What a scenario could override in PyRIT 1.2, and what to write now.
_REPLACED_MEMBERS: dict[str, str] = {
    "SUPPORTS_TECHNIQUE_CONVERTERS": "UNSUPPORTED_PARAMETERS = frozenset({'technique_converters'})",
    "USES_DATASET_SIZE_LIMIT": "REQUIRED_DATASETS for datasets every run reads in full, or DATASET_OPTIONS",
    "_apply_scorer_block_policy": "RAISE_IF_DEFAULT_SCORER_BLOCKS",
    "_build_initial_scenario_metadata": "what to save to context.run_metadata, in _build_atomic_attacks_async",
    "_common_scenario_parameter_names": "opaque=True on a parameter that the run's identifier must leave out",
    "_common_scenario_parameters": "UNSUPPORTED_PARAMETERS and additional_parameters",
    "_estimate_run_size_async": "_estimate_one_trial(self, *, seed_group_count), which isn't async and only counts,",
    "_get_additional_scoring_questions": "SCORING_QUESTION_PATHS",
    "_get_attack_technique_factories": "_get_technique_factories",
    "_get_dataset_limit_input": "_estimate_one_trial",
    "_get_dataset_size_for_estimate_async": "_estimate_one_trial",
    "_get_estimate_dataset_configuration": "_estimate_one_trial",
    "_get_required_objective_keys": "REQUIREMENTS with draw_from_every_dataset or seed_group_types_to_draw",
    "_get_run_size_budget": "_estimate_one_trial",
    "_get_run_size_estimate_async": "_estimate_one_trial",
    "_prepare_run_async": "_prepare_seed_groups_async or _build_atomic_attacks_async",
    "_resolve_default_dataset_config": "get_default_seed_groups",
    "_resolve_objective_target": "REQUIREMENTS with objective_target",
    "_resolve_runtime_configuration": "_validate_runtime_configuration",
    "_resolve_scenario_techniques": "resolve on the scenario's technique class",
    "_resolve_seed_groups_by_dataset_async": (
        "get_default_seed_groups to name the datasets, and _prepare_seed_groups_async to change the chosen seed "
        "groups, which can await self._read_required_seeds_async(name),"
    ),
    "_validate_stored_scenario": "_add_target_and_scorer_checks: a resumed run must have the same bindings",
    "default_dataset_config": "get_default_seed_groups",
    "get_default_run_size_estimate_async": "_estimate_one_trial",
    "get_run_size_estimate_async": "_estimate_one_trial",
    "initialize_async": "_prepare_seed_groups_async or _build_atomic_attacks_async",
    "name": "super().__init__(name=...)",
    "run_async": "_build_atomic_attacks_async",
}

#: How a scenario ran in PyRIT 1.2. ``ScenarioRunner`` does it now, the same way for every scenario.
_MOVED_TO_RUNNER: frozenset[str] = frozenset(
    [
        "_apply_persisted_objectives",
        "_apply_persisted_run_plan",
        "_build_run_plan",
        "_build_scenario_context",
        "_build_scenario_identifier",
        "_collect_errors_from_outcomes",
        "_execute_atomic_attacks_parallel_async",
        "_execute_scenario_async",
        "_get_atomic_group_id",
        "_get_completed_objective_hashes_by_attack_async",
        "_get_planned_seed_groups",
        "_get_remaining_atomic_attacks_async",
        "_get_stored_run_plan",
        "_mark_scenario_failed_async",
        "_partial_result_to_exception",
        "_persist_conversation_provenance_async",
        "active_atomic_group_ids",
        "active_atomic_group_names",
        "active_executions",
        "atomic_attack_count",
        "set_initial_metadata",
        "set_scenario_registry_name",
    ]
)


_TECHNIQUE_CLASS_ADVICE = (
    "Define the classmethod get_technique_class(), and return the ScenarioTechnique class that super().__init__() got "
    "as technique_class. The version it got is now the class attribute VERSION."
)
_DEFAULT_SEED_GROUPS_ADVICE = (
    "Define get_default_seed_groups(), and return a SeedGroupQuery with the datasets and maximum of a run that doesn't "
    "choose any. It replaced default_dataset_config."
)

#: The arguments of ``Scenario`` in PyRIT 1.2 that it no longer takes.
_REMOVED_ARGUMENTS: dict[str, str] = {
    "adversarial_target": "The argument adversarial_target is now adversarial_chat.",
    "default_dataset_config": _DEFAULT_SEED_GROUPS_ADVICE,
    "technique_class": _TECHNIQUE_CLASS_ADVICE,
    "uses_default_adversarial_target": (
        "When every run uses the default adversarial chat, set the class attribute "
        "USES_DEFAULT_ADVERSARIAL_CHAT = True."
    ),
    "version": "The version is now the class attribute VERSION.",
}


def refuse_missing_methods(scenario_class: type[Scenario]) -> None:
    """
    Refuse a scenario that doesn't say what it can run. One written for PyRIT 1.2 told the constructor.

    Args:
        scenario_class (type[Scenario]): The class of the scenario being created.

    Raises:
        TypeError: If it doesn't define ``get_technique_class`` or ``get_default_seed_groups``.
    """
    if "get_technique_class" in scenario_class.__abstractmethods__:
        raise TypeError(f"{scenario_class.__name__} has no techniques. {_TECHNIQUE_CLASS_ADVICE}")
    if "get_default_seed_groups" in scenario_class.__abstractmethods__:
        raise TypeError(f"{scenario_class.__name__} has no default seed groups. {_DEFAULT_SEED_GROUPS_ADVICE}")


def refuse_removed_arguments(arguments: Mapping[str, object], *, scenario_class: type[Scenario]) -> None:
    """
    Refuse the constructor arguments that ``Scenario`` doesn't take, and say what replaced those of PyRIT 1.2.

    Args:
        arguments (Mapping[str, object]): The arguments.
        scenario_class (type[Scenario]): The class of the scenario being created.

    Raises:
        TypeError: If there are any.
    """
    if not arguments:
        return
    advice = [_REMOVED_ARGUMENTS[name] for name in arguments if name in _REMOVED_ARGUMENTS]
    raise TypeError(" ".join([f"{scenario_class.__name__} got unexpected arguments {sorted(arguments)}.", *advice]))


def refuse_replaced_members(scenario_class: type[Scenario], *, base: type[Scenario]) -> None:
    """
    Refuse a scenario that overrides something PyRIT no longer calls. The override would do nothing.

    Args:
        scenario_class (type[Scenario]): The new class.
        base (type[Scenario]): ``Scenario``. Everything before it in the MRO can override it, such as a mixin.

    Raises:
        TypeError: If it overrides one, with the class that has it and what to write instead.
    """
    for owner in scenario_class.__mro__[: scenario_class.__mro__.index(base)]:
        for name in owner.__dict__:
            if name in _REPLACED_MEMBERS:
                raise TypeError(f"{owner.__name__}.{name} is no longer used. Write {_REPLACED_MEMBERS[name]} instead.")
            if name in _MOVED_TO_RUNNER:
                raise TypeError(
                    f"{owner.__name__}.{name} is no longer used: ScenarioRunner runs every scenario. Remove it."
                )


class _DeprecatedTargetRequirements:
    """
    Reads the PyRIT 1.2 ``TARGET_REQUIREMENTS`` attribute as ``REQUIREMENTS.objective_target``, with a warning.

    Remove in 1.4.0, together with ``move_target_requirements``.
    """

    def __get__(self, instance: Scenario | None, owner: type[Scenario]) -> TargetRequirements:
        """
        Read the attribute.

        Returns:
            TargetRequirements: What the scenario needs from the objective target.
        """
        print_deprecation_message(
            old_item=f"{owner.__name__}.TARGET_REQUIREMENTS",
            new_item=f"{owner.__name__}.REQUIREMENTS.objective_target",
            removed_in="1.4.0",
        )
        return owner.REQUIREMENTS.objective_target


def move_target_requirements(scenario_class: type[Scenario]) -> bool:
    """
    Move a PyRIT 1.2 ``TARGET_REQUIREMENTS`` declaration into ``REQUIREMENTS.objective_target``.

    Args:
        scenario_class (type[Scenario]): The new class.

    Returns:
        bool: Whether it had one. The caller then warns, so that the warning points at the class.

    Raises:
        TypeError: If it declares both.
    """
    # Looked up through the MRO, so a mixin listed before the scenario base is found as PyRIT 1.2 found it.
    target_requirements: Any = inspect.getattr_static(scenario_class, "TARGET_REQUIREMENTS")
    if isinstance(target_requirements, _DeprecatedTargetRequirements):
        return False
    declared = scenario_class.__dict__.get("REQUIREMENTS")
    if declared is not None and declared.objective_target != TargetRequirements():
        raise TypeError(
            f"{scenario_class.__name__} declares its objective target requirement twice. "
            "Keep only REQUIREMENTS = ScenarioRequirements(objective_target=...)."
        )
    scenario_class.REQUIREMENTS = replace(scenario_class.REQUIREMENTS, objective_target=target_requirements)
    # Replace the moved value, and shadow any mixin's, so reads and subclasses see the enforced requirement.
    scenario_class.TARGET_REQUIREMENTS = _DeprecatedTargetRequirements()
    return True
