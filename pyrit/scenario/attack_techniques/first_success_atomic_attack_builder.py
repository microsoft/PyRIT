# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Build one atomic attack per objective, which tries the baseline and then each technique until one succeeds.

``matrix_atomic_attack_builder`` is the other way to combine techniques and seed groups: it sends each seed group with
every technique. Both build from the same ``ScenarioContext``, and each has an estimate to go with its build, so a
scenario switches by calling the other module's pair in ``_build_atomic_attacks_async`` and ``_estimate_one_trial``.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING

from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.executor.attack import (
    AttackScoringConfig,
    PromptSendingAttack,
    SequenceCompletionPolicy,
    SequentialAttack,
)
from pyrit.models import (
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeFactor,
    SeedGroupRequirements,
)
from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack, name_objective_attacks
from pyrit.scenario.attack_techniques.attack_technique import AttackTechnique
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import MatrixAtomicAttackBuilder
from pyrit.scenario.attack_techniques.technique_requirements import TechniqueRequirements
from pyrit.scenario.attack_techniques.technique_resolution import resolve_technique_factories
from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
from pyrit.score import CompatibleScorers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.executor.attack import SequentialChildAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import ScorerSelection

logger = logging.getLogger(__name__)

#: The technique name that the baseline's attempt records inside a sequence.
_BASELINE_TECHNIQUE_NAME = "baseline"

#: A sequence runs from the objective; its attempts prepare the rest of the group.
_OBJECTIVE_ONLY_SEQUENCE = TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True))


async def build_first_success_atomic_attacks_async(*, context: ScenarioContext) -> list[AtomicAttack]:
    """
    Build one attack per objective, which tries the baseline and then each technique until one succeeds.

    The techniques are tried in the order they were selected. Results are grouped by dataset.

    Args:
        context (ScenarioContext): What the scenario builds its attacks from.

    Returns:
        list[AtomicAttack]: The attacks, or none when no selected technique can run any objective, so that the run is
            refused.
    """
    # A factory can read attack templates from disk.
    return await run_legacy_sync_async(_build_first_success_atomic_attacks, context=context)


def estimate_first_success_atomic_attacks(
    *, seed_group_count: int, technique_count: int, include_baseline: bool
) -> ScenarioRunSizeEstimate:
    """
    Estimate what ``build_first_success_atomic_attacks_async`` builds: one attack per objective.

    Args:
        seed_group_count (int): The most seed groups the run keeps.
        technique_count (int): The selected techniques.
        include_baseline (bool): Whether the run has a baseline.

    Returns:
        ScenarioRunSizeEstimate: The estimate for one trial, with the most attempts per objective in its note.
    """
    attempts = technique_count + int(include_baseline)
    order = "the baseline, then each technique" if include_baseline else "each technique"
    return ScenarioRunSizeEstimate(
        total_attack_count=seed_group_count,
        components=[
            ScenarioRunSizeComponent(
                label="Objectives (stop on success)",
                count=seed_group_count,
                factors=[ScenarioRunSizeFactor(label="selected seed-group estimate", count=seed_group_count)]
                if seed_group_count
                else [],
                note=f"Each objective tries up to {attempts} attempts in order: {order}.",
            )
        ],
        effective_parameters={"stop_on_success": True, "max_attempts_per_objective": attempts},
        note=(
            f"Counts one unit per objective. Each unit runs up to {attempts} attempts and stops at the "
            "first success; attempts and retries are not counted separately."
        ),
    )


def _build_first_success_atomic_attacks(*, context: ScenarioContext) -> list[AtomicAttack]:
    """
    Do the work of ``build_first_success_atomic_attacks_async``, which calls this in a thread.

    Returns:
        list[AtomicAttack]: The attacks.
    """
    attacks: list[AtomicAttack] = []
    has_technique = not context.scenario_techniques
    for dataset_name, seed_groups in context.seed_groups_by_dataset.items():
        judge = context.objective_scorer_selector.select_for_dataset(dataset_name, seed_groups=seed_groups)
        assert judge is not None  # The run's scorers are all true/false ones, which are always checked.
        # One scorer decides when an objective is achieved, so a technique it can't judge is skipped or raises.
        only_judge = ObjectiveScorerSelector(
            lambda judge=judge: CompatibleScorers(candidates=[judge.candidate]),
            requirements=context.requirements.objective_scorer,
            requirements_by_dataset=context.requirements.objective_scorer_by_dataset,
        )
        cells = MatrixAtomicAttackBuilder(context=replace(context, objective_scorer_selector=only_judge)).build(
            technique_factories=resolve_technique_factories(context=context),
            dataset_groups={dataset_name: seed_groups},
            technique_converters=context.technique_converters,
        )
        has_technique = has_technique or bool(cells)
        attacks.extend(_build_sequences(cells, context=context, dataset_name=dataset_name, judge=judge))
    return attacks if has_technique else []


def _build_sequences(
    cells: Sequence[AtomicAttack], *, context: ScenarioContext, dataset_name: str, judge: ScorerSelection
) -> list[AtomicAttack]:
    """
    Turn a dataset's technique attacks into one attack per objective that tries them in order.

    Args:
        cells (Sequence[AtomicAttack]): The attacks of each technique, in technique order.
        context (ScenarioContext): What the run sends, and where.
        dataset_name (str): The dataset.
        judge (ScorerSelection): What decides that an objective is achieved.

    Returns:
        list[AtomicAttack]: One attack for each objective that has something to try.
    """
    # A technique tries each objective once, also when identical seed groups give it several attacks. Computing a
    # logical ID hashes the seeds, so this is done once for each attack.
    cells_by_objective: dict[str, dict[str | None, AtomicAttack]] = {}
    for cell in cells:
        for logical_id in {seed_group.logical_id for seed_group in cell.seed_groups}:
            cells_by_objective.setdefault(logical_id, {}).setdefault(cell.technique_name, cell)
    baseline = AttackTechnique(
        attack=PromptSendingAttack(
            objective_target=context.objective_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=judge.scorer),
        )
    )
    attacks: list[AtomicAttack] = []
    seed_groups = context.seed_groups_by_dataset[dataset_name]
    for name, seed_group in name_objective_attacks(prefix=dataset_name, seed_groups=seed_groups):
        children: list[SequentialChildAttack] = []
        if context.include_baseline:
            children.append(
                baseline.to_sequential_child(
                    seed_group=seed_group, objective_scorer=judge.scorer, technique_name=_BASELINE_TECHNIQUE_NAME
                )
            )
        children.extend(
            cell.attack_technique.to_sequential_child(
                seed_group=seed_group,
                adversarial_chat=cell.adversarial_chat,
                objective_scorer=cell.objective_scorer,
                technique_name=cell.technique_name,
            )
            for cell in cells_by_objective.get(seed_group.logical_id, {}).values()
        )
        if not children:
            continue
        sequence = SequentialAttack(
            objective_target=context.objective_target,
            child_attacks=children,
            completion_policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        )
        attacks.append(
            AtomicAttack(
                atomic_attack_name=name,
                display_group=dataset_name,
                # Each attempt prepares the dataset's prompts and simulated conversation for itself, so the
                # sequence runs from the objective alone.
                attack_technique=AttackTechnique(
                    attack=sequence,
                    requirements=_OBJECTIVE_ONLY_SEQUENCE,
                    adversarial_prompts=seed_group.adversarial_prompts,
                ),
                seed_groups=[seed_group],
                objective_scorer=judge.scorer,
                memory_labels=dict(context.memory_labels),
                objective_scorer_selection=(
                    judge if isinstance(context.objective_scorer_selector.scorer_or_pool, CompatibleScorers) else None
                ),
            )
        )
    if skipped := len(seed_groups) - len(attacks):
        logger.warning(f"Dataset '{dataset_name}': skipped {skipped} objective(s) that no selected technique can run.")
    return attacks
