# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Turn the attacks a scenario built into one attack per objective, which stops at the first success."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.executor.attack import SequenceCompletionPolicy, SequentialAttack
from pyrit.models import ScenarioRunPlanGroupKind
from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack, name_objective_attacks
from pyrit.scenario.attack_techniques.attack_technique import AttackTechnique
from pyrit.scenario.attack_techniques.technique_requirements import OBJECTIVE_ONLY

if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.core.scenario_context import ScenarioContext


def join_objective_attempts(attacks: Sequence[AtomicAttack], *, context: ScenarioContext) -> list[AtomicAttack]:
    """
    Join the attacks on each objective into one attack, which tries them in order until one succeeds.

    Results are grouped by dataset.

    Args:
        attacks (Sequence[AtomicAttack]): What the scenario built, in the order to try them.
        context (ScenarioContext): What the scenario built them from.

    Returns:
        list[AtomicAttack]: One attack per objective, or ``attacks`` when no objective has more than one attempt.

    Raises:
        ValueError: If an attack's seed group isn't one of the run's, or an objective has both an attack and a control.
    """
    # A build can copy a seed group or leave its prompts out, but the objective keeps its ID.
    planned = {id(group): group for group in context.seed_groups}
    by_objective_id: dict[uuid.UUID | None, list[AttackSeedGroup]] = {}
    for group in context.seed_groups:
        by_objective_id.setdefault(group.objective.id, []).append(group)
    attempts: dict[int, list[tuple[AtomicAttack, AttackSeedGroup]]] = {}
    for attack in attacks:
        for group in attack.seed_groups:
            # A seed group listed twice has the same ID twice, so its copies take turns.
            source = planned.get(id(group)) or min(
                by_objective_id.get(group.objective.id, ()),
                key=lambda candidate: len(attempts.get(id(candidate), ())),
                default=None,
            )
            if source is None:
                raise ValueError(
                    f"stop_on_success can't tell which objective '{attack.atomic_attack_name}' attacks. Build it from "
                    "a seed group in context.seed_groups_by_dataset, or add stop_on_success to UNSUPPORTED_PARAMETERS."
                )
            attempts.setdefault(id(source), []).append((attack, group))
    if all(len(tried) == 1 for tried in attempts.values()):
        return list(attacks)
    return [
        _build_sequence(tried, name=name, dataset_name=dataset_name, seed_group=group, context=context)
        for dataset_name, groups in context.seed_groups_by_dataset.items()
        for name, group in name_objective_attacks(prefix=dataset_name, seed_groups=groups)
        if (tried := attempts.pop(id(group), None))
    ]


def _build_sequence(
    attempts: Sequence[tuple[AtomicAttack, AttackSeedGroup]],
    *,
    name: str,
    dataset_name: str,
    seed_group: AttackSeedGroup,
    context: ScenarioContext,
) -> AtomicAttack:
    first, _ = attempts[0]
    kinds = {attack.group_kind for attack, _ in attempts}
    is_control = ScenarioRunPlanGroupKind.CONTROL in kinds
    # A baseline can be one of the attempts at a control. An attack can't, because reports keep the two apart.
    if is_control and ScenarioRunPlanGroupKind.ATTACK in kinds:
        names = ", ".join(f"'{attack.atomic_attack_name}'" for attack, _ in attempts)
        raise ValueError(
            f"stop_on_success can't join attacks and controls on the same objective: {names}. "
            "Add stop_on_success to UNSUPPORTED_PARAMETERS."
        )
    return AtomicAttack(
        atomic_attack_name=name,
        display_group=dataset_name,
        attack_technique=AttackTechnique(
            attack=SequentialAttack(
                objective_target=context.objective_target,
                child_attacks=[attack.to_sequential_child(seed_group=group) for attack, group in attempts],
                completion_policy=SequenceCompletionPolicy.FIRST_SUCCESS,
            ),
            requirements=OBJECTIVE_ONLY,
            adversarial_prompts=seed_group.adversarial_prompts,
        ),
        seed_groups=[seed_group],
        group_kind=ScenarioRunPlanGroupKind.CONTROL if is_control else ScenarioRunPlanGroupKind.ATTACK,
        memory_labels=dict(context.memory_labels),
        # With several scorers, the run chooses one for the whole dataset, so every attempt has the same choice.
        objective_scorer_selection=first.objective_scorer_selection,
    )
