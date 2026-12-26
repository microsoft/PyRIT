# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
    from pyrit.scenario.core.scenario_context import ScenarioContext


class TechniqueResolutionError(ValueError):
    """
    Raised when a selected scenario technique has no registered factory.

    Subclasses ``ValueError`` so existing ``except ValueError`` handlers keep working,
    mirroring ``DatasetConstraintError``.
    """


def merge_technique_factories(
    *,
    registered: Mapping[str, AttackTechniqueFactory],
    technique_class: type[ScenarioTechnique] | None,
    extra_factories: Mapping[str, AttackTechniqueFactory] | None = None,
) -> dict[str, AttackTechniqueFactory]:
    """
    Merge the factories a scenario's techniques build from, so readiness, launch checks and builds agree.

    The factories a technique class was built from win over registered ones with the same name, so a
    scenario keeps the factories its technique catalog was built from when the registry changes later.
    ``extra_factories``, such as a scenario's own or a run-local factory, win over both.

    Args:
        registered (Mapping[str, AttackTechniqueFactory]): The registered factories, by name.
        technique_class (type[ScenarioTechnique] | None): The scenario's technique class, if any.
        extra_factories (Mapping[str, AttackTechniqueFactory] | None): Factories that win over both.

    Returns:
        dict[str, AttackTechniqueFactory]: The factories keyed by technique name.
    """
    class_factories = cast("Mapping[str, AttackTechniqueFactory]", getattr(technique_class, "_factory_sources", {}))
    return {**registered, **class_factories, **(extra_factories or {})}


def resolve_technique_factories(
    *,
    context: ScenarioContext,
    extra_factories: dict[str, AttackTechniqueFactory] | None = None,
) -> dict[str, AttackTechniqueFactory]:
    """
    Get the factories of a run's selected techniques.

    Args:
        context (ScenarioContext): What the scenario builds its attacks from.
        extra_factories (dict[str, AttackTechniqueFactory] | None): More factories, which win over the context's.

    Returns:
        dict[str, AttackTechniqueFactory]: The factories by technique name, in the order selected.

    Raises:
        TechniqueResolutionError: If a selected technique has none.
    """
    factories = {**context.technique_factories, **(extra_factories or {})}
    missing = list(dict.fromkeys(t.value for t in context.scenario_techniques if t.value not in factories))
    if missing:
        raise TechniqueResolutionError(
            "The following selected attack techniques have no registered factory: "
            f"{', '.join(missing)}. Register them before starting the run, for example with "
            "await TechniqueInitializer().initialize_async() from pyrit.setup.initializers.techniques, or pass them "
            "in extra_factories."
        )
    return {technique.value: factories[technique.value] for technique in context.scenario_techniques}
