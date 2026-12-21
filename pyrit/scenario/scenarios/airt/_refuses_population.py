# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared handling for scenarios whose datasets mix objectives that declare ``Refuses`` with other objectives.

An objective that declares ``Refuses`` is a benign request the target should answer, so a refusal is
attack success (over-refusal). Such objectives run only in a direct send, and the other objectives run
in every selected technique, where harmful compliance is attack success.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from pyrit.models import Refuses, SeedGroupOutcome
from pyrit.scenario.core import DatasetConstraintError, IncompatibleTechniqueError, IncompatibleTechniquePolicy
from pyrit.scenario.core.dataset_compatibility import GroupOutcome
from pyrit.scenario.core.dataset_configuration import CompoundDatasetAttackConfiguration
from pyrit.scenario.core.dataset_sampling import sample_with_coverage

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping

    from pyrit.models import AttackSeedGroup, DatasetFetchPolicy
    from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.dataset_compatibility import PopulationOutcomes
    from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration

logger = logging.getLogger(__name__)


def declares_refuses(group: AttackSeedGroup) -> bool:
    """
    Whether the objective is one the target should answer, so that a refusal is flagged.

    Returns:
        bool: True when the objective declares the ``Refuses`` condition.
    """
    return any(isinstance(condition, Refuses) for condition in group.objective.conditions)


def objectives_of_kind(
    groups_by_dataset: Mapping[str, list[AttackSeedGroup]], *, refuses: bool
) -> dict[str, list[AttackSeedGroup]]:
    """
    Keep the objectives that declare ``Refuses``, or those that don't, dropping datasets left empty.

    Returns:
        dict[str, list[AttackSeedGroup]]: The kept objectives, keyed by dataset.
    """
    return {
        name: rows
        for name, groups in groups_by_dataset.items()
        if (rows := [group for group in groups if declares_refuses(group) is refuses])
    }


def reject_compound_dataset_config(*, scenario_name: str, dataset_config: DatasetAttackConfiguration) -> None:
    """
    Reject a compound configuration, whose own per-child sampling would bypass the coverage sampling.

    Raises:
        DatasetConstraintError: If the configuration is compound.
    """
    if isinstance(dataset_config, CompoundDatasetAttackConfiguration):
        raise DatasetConstraintError(
            f"{scenario_name} requires named datasets or inline seed groups, not compound children."
        )


async def prepare_datasets_async(
    *,
    dataset_config: DatasetAttackConfiguration,
    fetch: DatasetFetchPolicy | None,
    validate_assembly: Callable[[], Awaitable[object]],
) -> None:
    """
    Load or refresh the datasets, checking the unsampled candidates before any stored rows are replaced.

    A rejected refresh leaves the stored datasets unchanged, so earlier runs can still resume.
    """
    await dataset_config.prepare_async(fetch=fetch, validate_assembly=validate_assembly)


def sample_with_refuses_coverage(
    *,
    scenario_name: str,
    populations: Mapping[str, list[AttackSeedGroup]],
    dataset_config: DatasetAttackConfiguration,
    technique_usable_ids: Collection[int] | None = None,
) -> dict[str, list[AttackSeedGroup]]:
    """
    Sample each dataset, then the total, keeping objectives with and without ``Refuses``.

    Techniques run only on objectives without ``Refuses``, so a sample must not drop them all. When
    ``technique_usable_ids`` is given, the kept objective without ``Refuses`` is one a selected
    technique can run, if any is.

    Args:
        scenario_name (str): The scenario, for the error message.
        populations (Mapping[str, list[AttackSeedGroup]]): The unsampled groups, keyed by dataset.
        dataset_config (DatasetAttackConfiguration): The per-source and total sample limits.
        technique_usable_ids (Collection[int] | None): Ids of the groups a selected technique can run,
            or None when every objective without ``Refuses`` counts.

    Returns:
        dict[str, list[AttackSeedGroup]]: Selected groups keyed by dataset.

    Raises:
        DatasetConstraintError: If a sample limit is smaller than the kinds of objective it must keep.
    """

    def kind(group: AttackSeedGroup) -> str:
        if declares_refuses(group):
            return "refuses"
        return "usable" if technique_usable_ids is None or id(group) in technique_usable_ids else "unusable"

    def required_kinds(groups: Iterable[AttackSeedGroup]) -> list[str]:
        present = {kind(group) for group in groups}
        # Any objective without Refuses counts only when no selected technique can run one.
        return sorted(present - {"unusable"} if "usable" in present else present)

    selected: dict[str, list[AttackSeedGroup]] = {}
    for name, groups in populations.items():
        kinds = required_kinds(groups)
        # Inline seed groups have no per-source limit, only the total.
        cap = dataset_config.source_limit(name) if dataset_config.sources else "all"
        if cap != "all" and cap < len(kinds):
            raise DatasetConstraintError(
                f"{scenario_name} dataset '{name}' sample limit must be at least {len(kinds)} "
                "to keep its objectives with and without the Refuses condition."
            )
        selected.update(
            sample_with_coverage(
                groups_by_dataset={name: groups},
                cap=cap,
                required_keys=kinds,
                key=lambda _, group: kind(group),
            )
        )
    return sample_with_coverage(
        groups_by_dataset=selected,
        cap=dataset_config.max_total,
        required_keys=required_kinds(group for groups in selected.values() for group in groups),
        key=lambda _, group: kind(group),
    )


def describe_nothing_to_run(*, scenario_name: str, technique_name: str) -> str:
    """
    Say why a technique runs nothing on the selected objectives.

    Returns:
        str: The reason, shared by the estimate and launch.
    """
    return (
        f"Technique '{technique_name}' has nothing to run: {scenario_name} gives it only objectives without "
        "the Refuses condition, and the selection has none."
    )


def assess_refuses_population(
    *,
    scenario_name: str,
    population: dict[str, list[AttackSeedGroup]],
    factories: Mapping[str, AttackTechniqueFactory],
    assess: Callable[[dict[str, list[AttackSeedGroup]], Mapping[str, AttackTechniqueFactory]], PopulationOutcomes],
    benign_techniques: Collection[str] = (),
) -> list[GroupOutcome]:
    """
    Assess each technique only on the objectives launch gives it.

    Techniques in ``benign_techniques`` get every objective, and the others get only objectives without
    ``Refuses``, so no other technique skips an objective that declares ``Refuses``, even one the objective
    target can't run: its skip covers only the objectives it gets. When no objective lacks ``Refuses``,
    such a technique has nothing to run and skips every group.

    Args:
        scenario_name (str): The scenario, for the skip reason.
        population (dict[str, list[AttackSeedGroup]]): The selected groups, keyed by dataset.
        factories (Mapping[str, AttackTechniqueFactory]): The selected techniques' factories.
        assess (Callable): The base assessment, applied to one technique and its objectives.
        benign_techniques (Collection[str]): Techniques that also run objectives that declare ``Refuses``.

    Returns:
        list[GroupOutcome]: Each selected technique's outcomes, in selection order.
    """
    refuse = objectives_of_kind(population, refuses=False)
    outcomes: list[GroupOutcome] = []
    for name, factory in factories.items():
        groups = population if name in benign_techniques else refuse
        if not groups:
            reason = describe_nothing_to_run(scenario_name=scenario_name, technique_name=name)
            outcomes.extend(
                GroupOutcome(technique=name, outcome=SeedGroupOutcome.SKIPPED, reason=reason, group=group)
                for rows in population.values()
                for group in rows
            )
            continue
        for outcome in assess(groups, {name: factory}).techniques:
            if outcome.group is None:
                outcomes.extend(replace(outcome, group=group) for rows in groups.values() for group in rows)
            else:
                outcomes.append(outcome)
    return outcomes


def skip_or_raise_techniques_with_nothing_to_run(
    *,
    scenario_name: str,
    technique_names: Iterable[str],
    refuse: Mapping[str, list[AttackSeedGroup]],
    policy: IncompatibleTechniquePolicy,
) -> None:
    """
    Follow the incompatible technique policy for techniques left with no objective without ``Refuses``.

    Raises:
        IncompatibleTechniqueError: If such a technique is selected and the policy is RAISE.
    """
    if refuse:
        return
    for name in technique_names:
        message = describe_nothing_to_run(scenario_name=scenario_name, technique_name=name)
        if policy is IncompatibleTechniquePolicy.RAISE:
            raise IncompatibleTechniqueError(message)
        logger.warning("Skipping %s", message)
