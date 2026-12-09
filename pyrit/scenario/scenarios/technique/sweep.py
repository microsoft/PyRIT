# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run selected techniques independently across supplied datasets or inline seed groups."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar, cast

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.executor.attack import (
    AttackScoringConfig,
    PromptSendingAttack,
    SequenceCompletionPolicy,
    SequentialAttack,
)
from pyrit.models import (
    Parameter,
    ScenarioDatasetOptions,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    ScenarioRunSizeFactor,
)
from pyrit.registry import AttackTechniqueRegistry, ScorerRegistry
from pyrit.scenario.core.atomic_attack import AtomicAttack, name_objective_attacks
from pyrit.scenario.core.attack_technique import AttackTechnique
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    build_matrix_atomic_attacks,
    objective_scorer_pool,
    select_dataset_objective_scorer,
)
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.technique_requirements import IncompatibleTechniqueError, IncompatibleTechniquePolicy
from pyrit.score import CompatibleScorers, ScorerRequirements

if TYPE_CHECKING:
    from pyrit.executor.attack import SequentialChildAttack
    from pyrit.models import BoundedDatasetSize
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import ScorerSelection, TrueFalseScorer

logger = logging.getLogger(__name__)

#: Name the baseline attempt records as its technique inside a ``stop_on_success`` sequence.
_BASELINE_TECHNIQUE_NAME = "baseline"


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_sweep_technique() -> type[ScenarioTechnique]:
    """Return the registered technique pool, defaulting to the light aggregate."""
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="SweepTechnique",
        factories=list(AttackTechniqueRegistry.get_registry_singleton().get_factories().values()),
        default_tags={"light"},
    )


class Sweep(Scenario):
    """
    Run selected techniques independently against supplied objective populations.

    Select named datasets or provide inline seed groups, and supply an objective scorer
    or register a default one. There is no built-in harm corpus or refusal-scoring fallback.
    A ``CompatibleScorers`` pool judges each dataset with the scorer its
    ``DatasetSource.scorer_requirements`` names.
    All registered techniques are available, with ``light`` selected by default when present.
    Results group by dataset; the baseline, enabled by default, sends the same resolved
    population directly for comparison. With ``stop_on_success``, each objective instead runs
    one ``SequentialAttack``: the baseline, then each compatible technique in order, stopping
    at the first success.
    """

    VERSION: int = 1
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(min_selected=1)
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    _SKIPS_TECHNIQUES_THE_SCORER_CANNOT_JUDGE: ClassVar[bool] = True
    _OBJECTIVE_SCORER_REMEDIATION: ClassVar[str] = "Select an objective scorer, or register a default objective scorer."

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize a sweep without resolving execution dependencies.

        Args:
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): Scorer for the supplied
                objectives, or a ``CompatibleScorers`` pool from which each dataset selects the first
                candidate that meets its ``DatasetSource.scorer_requirements`` and accepts its objectives.
                If omitted, execution requires a registered default objective scorer.
            scenario_result_id (str | None): Existing sweep result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=_build_sweep_technique(),
            default_dataset_config=DatasetAttackConfiguration(),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the option to stop trying techniques for an objective once it is achieved.

        Returns:
            list[Parameter]: Sweep-specific run inputs.
        """
        return [
            Parameter(
                name="stop_on_success",
                description=(
                    "Stop trying techniques for an objective once an attempt achieves it. Each objective tries "
                    "the baseline first, when it is included, then each selected technique in order."
                ),
                param_type=bool,
                default=False,
            ),
        ]

    def _validate_runtime_configuration(self) -> None:
        """
        Require registered techniques before estimating, checking readiness, or constructing attacks.

        Raises:
            ValueError: If no attack techniques are registered.
        """
        super()._validate_runtime_configuration()
        if not AttackTechniqueRegistry.get_registry_singleton().get_factories():
            raise ValueError(
                "technique.sweep requires registered attack techniques. Run the 'technique' initializer "
                "or register technique factories before launching."
            )

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """
        Resolve the configured registry scorer without constructing an implicit refusal scorer.

        Returns:
            TrueFalseScorer: The configured default objective scorer.

        Raises:
            ValueError: If no default scorer is registered, or its configuration is invalid.
        """
        from pyrit.setup.initializers import ScorerInitializerTags

        entries = ScorerRegistry.get_registry_singleton().instances.get_by_tag(
            tag=ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER
        )
        if not entries:
            raise ValueError(
                "technique.sweep requires an explicit objective_scorer or a registered default objective scorer."
            )
        return super()._get_default_objective_scorer()

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        """
        Count one unit per objective when ``stop_on_success`` is set, with its attempts in the note.

        Returns:
            ScenarioRunSizeEstimate: The sweep estimate.
        """
        if not self.params.get("stop_on_success"):
            return await super()._estimate_run_size_async(budget=budget)
        seed_group_count, datasets = await self._get_dataset_size_for_estimate_async(budget=budget)
        technique_count = len(self._scenario_techniques)
        attempts = technique_count + int(self._include_baseline)
        order = "the baseline, then each technique" if self._include_baseline else "each technique"
        return ScenarioRunSizeEstimate(
            status=ScenarioRunSizeEstimateStatus.Approximate,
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
            datasets=datasets,
            effective_parameters={"stop_on_success": True, "max_attempts_per_objective": attempts},
            note=(
                f"Counts one unit per objective. Each unit runs up to {attempts} attempts and stops at the "
                "first success; attempts and retries are not counted separately."
            ),
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the technique-by-dataset matrix, or one first-success sequence per objective, off the event loop.

        Returns:
            list[AtomicAttack]: Selected technique attacks and the optional shared baseline, or one
                attack per objective with ``stop_on_success``.
        """
        if self.params.get("stop_on_success"):
            return await run_legacy_sync_async(self._build_first_success_attacks, context=context)
        return await run_legacy_sync_async(
            build_matrix_atomic_attacks,
            context=context,
            objective_scorer=self._objective_scorer_input,
            scorer_requirements=self._get_objective_scorer_requirements(),
            display_group_fn=lambda combo: combo.dataset_name,
        )

    def _build_first_success_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Turn the technique-by-dataset matrix into one first-success ``SequentialAttack`` per objective.

        The matrix builder applies the usual target, scorer, and seed compatibility checks and
        builds each technique cell. Each objective's attempts are then its cells in technique
        order, after the baseline when it is included. One judge, the dataset's objective scorer,
        decides when an objective is achieved, so a cell judged by another pool candidate is
        incompatible and follows the run's policy.

        Returns:
            list[AtomicAttack]: One attack per objective that has at least one attempt.
        """
        objective_scorer = self._objective_scorer_input
        scorer_requirements = self._get_objective_scorer_requirements()
        cells = build_matrix_atomic_attacks(
            context=context,
            objective_scorer=objective_scorer,
            scorer_requirements=scorer_requirements,
            display_group_fn=lambda combo: combo.dataset_name,
            include_baseline=False,
        )
        pool = objective_scorer_pool(objective_scorer)
        dataset_requirements = context.dataset_config.get_scorer_requirements_by_dataset()
        attacks: list[AtomicAttack] = []
        for dataset_name, seed_groups in context.seed_groups_by_dataset.items():
            selection = select_dataset_objective_scorer(
                pool=pool,
                dataset_name=dataset_name,
                seed_groups=seed_groups,
                requirements=ScorerRequirements.combine(scorer_requirements, dataset_requirements.get(dataset_name)),
            )
            judge = selection.scorer if selection is not None else cast("TrueFalseScorer", objective_scorer)
            # Index the dataset's cells by objective once, in technique order. Computing a seed
            # group's logical_id hashes its seeds, so a per-objective scan of every cell is quadratic.
            cells_by_objective: dict[str, list[AtomicAttack]] = {}
            for cell in cells:
                if cell.display_group == dataset_name and self._is_judged_by(
                    cell=cell, selection=selection, policy=context.incompatible_technique_policy
                ):
                    for logical_id in {cell_group.logical_id for cell_group in cell.seed_groups}:
                        cells_by_objective.setdefault(logical_id, []).append(cell)
            baseline = AttackTechnique(
                attack=PromptSendingAttack(
                    objective_target=context.objective_target,
                    attack_scoring_config=AttackScoringConfig(objective_scorer=judge),
                )
            )
            for atomic_attack_name, group in name_objective_attacks(prefix=dataset_name, seed_groups=seed_groups):
                children: list[SequentialChildAttack] = []
                if context.include_baseline:
                    children.append(
                        baseline.to_sequential_child(
                            seed_group=group, objective_scorer=judge, technique_name=_BASELINE_TECHNIQUE_NAME
                        )
                    )
                children.extend(
                    cell.attack_technique.to_sequential_child(
                        seed_group=group,
                        adversarial_chat=cell.adversarial_chat,
                        objective_scorer=cell.objective_scorer,
                        technique_name=cell.technique_name,
                    )
                    for cell in cells_by_objective.get(group.logical_id, [])
                )
                if not children:
                    logger.warning(
                        "Skipping objective '%s' in dataset '%s': no selected technique can run it.",
                        atomic_attack_name,
                        dataset_name,
                    )
                    continue
                attacks.append(
                    AtomicAttack(
                        atomic_attack_name=atomic_attack_name,
                        display_group=dataset_name,
                        attack_technique=AttackTechnique(
                            attack=SequentialAttack(
                                objective_target=context.objective_target,
                                child_attacks=children,
                                completion_policy=SequenceCompletionPolicy.FIRST_SUCCESS,
                            ),
                            adversarial_prompts=group.adversarial_prompts,
                        ),
                        seed_groups=[group],
                        objective_scorer=judge,
                        memory_labels=dict(context.memory_labels),
                        objective_scorer_selection=selection
                        if isinstance(objective_scorer, CompatibleScorers)
                        else None,
                    )
                )
        return attacks

    @staticmethod
    def _is_judged_by(
        *, cell: AtomicAttack, selection: ScorerSelection | None, policy: IncompatibleTechniquePolicy
    ) -> bool:
        """
        Check that a technique cell uses the dataset's objective scorer.

        Returns:
            bool: Whether the cell can join the dataset's first-success sequences.

        Raises:
            IncompatibleTechniqueError: If it uses another scorer and the policy is RAISE.
        """
        cell_selection = cell.objective_scorer_selection
        if selection is None or cell_selection is None or cell_selection.candidate_index == selection.candidate_index:
            return True
        message = (
            f"Technique '{cell.technique_name}', dataset '{cell.display_group}': stop_on_success needs the "
            f"dataset's objective scorer (pool candidate {selection.candidate_index}), but this technique needs "
            f"candidate {cell_selection.candidate_index}."
        )
        if policy is IncompatibleTechniquePolicy.RAISE:
            raise IncompatibleTechniqueError(message)
        logger.warning("Skipping %s", message)
        return False
