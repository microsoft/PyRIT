# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run selected techniques independently across supplied datasets or inline seed groups."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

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
    ScenarioRunSizeFactor,
    SeedGroupQuery,
    SeedGroupRequirements,
)
from pyrit.registry import AttackTechniqueRegistry, ScorerRegistry
from pyrit.scenario.core.atomic_attack import AtomicAttack, name_objective_attacks
from pyrit.scenario.core.attack_technique import AttackTechnique
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    MatrixAtomicAttackBuilder,
    build_matrix_atomic_attacks_async,
    resolve_technique_factories,
)
from pyrit.scenario.core.objective_scorer_selector import ObjectiveScorerSelector
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.technique_requirements import TechniqueRequirements
from pyrit.score import CompatibleScorers

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.executor.attack import SequentialChildAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import ScorerSelection, TrueFalseScorer

logger = logging.getLogger(__name__)

#: Name the baseline attempt records as its technique inside a ``stop_on_success`` sequence.
_BASELINE_TECHNIQUE_NAME = "baseline"

#: A ``stop_on_success`` sequence runs from the objective; its attempts prepare the rest of the group.
_OBJECTIVE_ONLY_SEQUENCE = TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True))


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
    All registered techniques are available, with ``light`` selected by default when present.
    Results group by dataset; the baseline, enabled by default, sends the same resolved
    population directly for comparison.
    """

    VERSION: int = 1
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(min_selected=1)
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True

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
                candidate that accepts its objectives.
                If omitted, execution requires a registered default objective scorer.
            scenario_result_id (str | None): Existing sweep result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=_build_sweep_technique(),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return a query without datasets, so a run needs one chosen."""
        return SeedGroupQuery(max_seed_groups=5)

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
                    "the baseline first, when it is included, then each selected technique in order. An attempt "
                    "that raises an error is recorded and the next one starts, unless it fails before its error "
                    "result is stored, which leaves the objective incomplete at once. A retry or resume sends "
                    "only the objective's unfinished attempts."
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
        if not AttackTechniqueRegistry.get_registry_singleton().get_factories():
            raise ValueError(
                "technique.sweep requires registered attack techniques. Run the 'technique' initializer "
                "or register technique factories before launching."
            )

    def _get_default_objective_scorer(self) -> TrueFalseScorer | CompatibleScorers:
        """
        Resolve the configured registry scorer without constructing an implicit refusal scorer.

        Returns:
            TrueFalseScorer | CompatibleScorers: The configured default objective scorer or pool.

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

    def _estimate_run_size(self, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
        """
        Count one unit per objective when ``stop_on_success`` is set, with its attempts in the note.

        Returns:
            ScenarioRunSizeEstimate: The sweep estimate.
        """
        if not self.params.get("stop_on_success"):
            return super()._estimate_run_size(seed_group_count=seed_group_count)
        attempts = len(self.settings.techniques) + int(self.settings.include_baseline)
        order = "the baseline, then each technique" if self.settings.include_baseline else "each technique"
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

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the technique-by-dataset matrix, or one first-success sequence per objective, off the event loop.

        Returns:
            list[AtomicAttack]: Selected technique attacks and the optional shared baseline, or one
                attack per objective with ``stop_on_success``.
        """
        if self.params.get("stop_on_success"):
            return await run_legacy_sync_async(self._build_first_success_attacks, context=context)
        return await build_matrix_atomic_attacks_async(
            context=context,
            display_group_fn=lambda combo: combo.dataset_name,
        )

    def _build_first_success_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one attack per objective, which tries the baseline and then each technique until one succeeds.

        Returns:
            list[AtomicAttack]: The attacks, or none when no selected technique can run any objective, so that the run
                is refused.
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
            attacks.extend(self._build_sequences(cells, context=context, dataset_name=dataset_name, judge=judge))
        return attacks if has_technique else []

    def _build_sequences(
        self, cells: Sequence[AtomicAttack], *, context: ScenarioContext, dataset_name: str, judge: ScorerSelection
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
                        judge if isinstance(context.objective_scorer_selector.scorer, CompatibleScorers) else None
                    ),
                )
            )
        if skipped := len(seed_groups) - len(attacks):
            logger.warning(
                f"Dataset '{dataset_name}': skipped {skipped} objective(s) that no selected technique can run."
            )
        return attacks
