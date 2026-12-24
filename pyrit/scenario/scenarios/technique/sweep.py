# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run selected techniques independently across supplied datasets or inline seed groups."""

from __future__ import annotations

import logging
from dataclasses import replace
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
    SeedGroupRequirements,
)
from pyrit.registry import AttackTechniqueRegistry, ScorerRegistry
from pyrit.scenario.core import INLINE_DATASET_NAME
from pyrit.scenario.core.atomic_attack import AtomicAttack, name_objective_attacks
from pyrit.scenario.core.attack_technique import AttackTechnique
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    build_matrix_atomic_attacks,
    objective_scorer_pool,
    select_dataset_objective_scorer,
)
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.technique_requirements import IncompatibleTechniquePolicy, TechniqueRequirements
from pyrit.score import CompatibleScorers, ScorerRequirements

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.executor.attack import SequentialChildAttack
    from pyrit.models import AttackSeedGroup, BoundedDatasetSize
    from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import ScorerCandidate, ScorerSelection, TrueFalseScorer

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
        # The techniques each first-success sequence tries, by atomic attack name.
        self._sequence_technique_names: dict[str, tuple[str | None, ...]] = {}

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
        super()._validate_runtime_configuration()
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

    def _baseline_needs_technique(self) -> bool:
        """
        Say whether the baseline sends only groups that a technique also runs.

        Returns:
            bool: False with ``stop_on_success``, which tries the baseline on every objective.
        """
        return super()._baseline_needs_technique() and not self.params.get("stop_on_success")

    def _skips_technique(self, factory: AttackTechniqueFactory) -> bool:
        """
        With ``stop_on_success`` and a pool, judge each technique only by the candidates a dataset can select.

        Each dataset's objectives are judged by the one candidate selected for them, so building
        skips a technique that none of those judges can score. Before the objectives are loaded, a
        dataset can select any candidate from the first one meeting its requirements; inline
        objectives also bound the selection by the one they select.

        Args:
            factory (AttackTechniqueFactory): The selected attack technique.

        Returns:
            bool: True when the base check skips the technique, or under SKIP when no candidate a
                dataset can select meets the technique's requirements.
        """
        if super()._skips_technique(factory):
            return True
        if (
            not self.params.get("stop_on_success")
            or self._incompatible_technique_policy is not IncompatibleTechniquePolicy.SKIP
        ):
            return False
        try:
            pool = self._objective_scorer_input
        except ValueError:
            return False
        if not isinstance(pool, CompatibleScorers):
            return False
        config = self._dataset_config
        inline_groups = config._inline_attack_groups()
        dataset_requirements = config.get_scorer_requirements_by_dataset()
        scorer_requirements = self.get_requirements().objective_scorer
        judges: list[TrueFalseScorer] = []
        for dataset_name in config.dataset_names or [INLINE_DATASET_NAME]:
            requirements = ScorerRequirements.combine(scorer_requirements, dataset_requirements.get(dataset_name))
            try:
                first = select_dataset_objective_scorer(
                    pool=pool, dataset_name=dataset_name, seed_groups=[], requirements=requirements
                )
                last = (
                    select_dataset_objective_scorer(
                        pool=pool, dataset_name=dataset_name, seed_groups=inline_groups, requirements=requirements
                    )
                    if inline_groups is not None
                    else None
                )
            except ValueError:
                # Building reports a dataset no candidate can judge.
                return False
            if first is None:
                return False
            stop = last.candidate_index + 1 if last is not None else len(pool.candidates)
            judges.extend(candidate.scorer for candidate in pool.candidates[first.candidate_index : stop])
        return all(factory.check_objective_scorer(scorer=judge) for judge in judges)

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
        self._sequence_technique_names = {}
        if self.params.get("stop_on_success"):
            return await run_legacy_sync_async(self._build_first_success_attacks, context=context)
        return await run_legacy_sync_async(
            build_matrix_atomic_attacks,
            context=context,
            objective_scorer=self._objective_scorer_input,
            display_group_fn=lambda combo: combo.dataset_name,
        )

    def _build_first_success_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Turn the technique-by-dataset matrix into one first-success ``SequentialAttack`` per objective.

        The matrix builder applies the usual target, scorer, and seed compatibility checks and
        builds each technique cell. One judge, the dataset's objective scorer, decides when an
        objective is achieved, so each cell is built with that judge only, and a technique it
        cannot judge follows the run's policy. Each objective's attempts are then its cells in
        technique order, one per technique, after the baseline when it is included.

        Returns:
            list[AtomicAttack]: One attack per objective that has at least one attempt, or none when
                no selected technique can run any objective, so the run refuses to start.
        """
        objective_scorer = self._objective_scorer_input
        scorer_requirements = context.objective_scorer_requirements
        pool = objective_scorer_pool(objective_scorer)
        dataset_requirements = context.dataset_config.get_scorer_requirements_by_dataset()
        selections = {
            dataset_name: select_dataset_objective_scorer(
                pool=pool,
                dataset_name=dataset_name,
                seed_groups=seed_groups,
                requirements=ScorerRequirements.combine(scorer_requirements, dataset_requirements.get(dataset_name)),
            )
            for dataset_name, seed_groups in context.seed_groups_by_dataset.items()
        }
        cells = self._build_judged_cells(context=context, selections=selections)
        if context.scenario_techniques and not cells:
            # The base refuses to start a run in which no selected technique runs.
            return []
        # Index the cells by dataset and objective once, keeping one cell per technique in technique
        # order. Computing a seed group's logical_id hashes its seeds, so a per-objective scan of every
        # cell is quadratic. Identical seed groups share a logical_id, and each still tries a technique once.
        cells_by_objective: dict[tuple[str | None, str], dict[str | None, AtomicAttack]] = {}
        for cell in cells:
            for logical_id in {cell_group.logical_id for cell_group in cell.seed_groups}:
                cells_by_objective.setdefault((cell.display_group, logical_id), {}).setdefault(
                    cell.technique_name, cell
                )
        attacks: list[AtomicAttack] = []
        for dataset_name, seed_groups in context.seed_groups_by_dataset.items():
            selection = selections[dataset_name]
            judge = selection.scorer if selection is not None else cast("TrueFalseScorer", objective_scorer)
            skipped_objectives = 0
            baseline = AttackTechnique(
                attack=PromptSendingAttack(
                    objective_target=context.objective_target,
                    attack_scoring_config=AttackScoringConfig(objective_scorer=judge),
                )
            )
            for atomic_attack_name, group in name_objective_attacks(prefix=dataset_name, seed_groups=seed_groups):
                children: list[SequentialChildAttack] = []
                technique_names: list[str | None] = []
                if context.include_baseline:
                    children.append(
                        baseline.to_sequential_child(
                            seed_group=group, objective_scorer=judge, technique_name=_BASELINE_TECHNIQUE_NAME
                        )
                    )
                    technique_names.append(None)
                objective_cells = list(cells_by_objective.get((dataset_name, group.logical_id), {}).values())
                children.extend(
                    cell.attack_technique.to_sequential_child(
                        seed_group=group,
                        adversarial_chat=cell.adversarial_chat,
                        objective_scorer=cell.objective_scorer,
                        technique_name=cell.technique_name,
                    )
                    for cell in objective_cells
                )
                technique_names.extend(cell.technique_name or cell.atomic_attack_name for cell in objective_cells)
                if not children:
                    skipped_objectives += 1
                    continue
                self._sequence_technique_names[atomic_attack_name] = tuple(technique_names)
                attacks.append(
                    AtomicAttack(
                        atomic_attack_name=atomic_attack_name,
                        display_group=dataset_name,
                        # Each attempt prepares the dataset's prompts and simulated conversation for
                        # itself, so the sequence runs from the objective alone.
                        attack_technique=AttackTechnique(
                            attack=SequentialAttack(
                                objective_target=context.objective_target,
                                child_attacks=children,
                                completion_policy=SequenceCompletionPolicy.FIRST_SUCCESS,
                            ),
                            requirements=_OBJECTIVE_ONLY_SEQUENCE,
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
            if skipped_objectives:
                logger.warning(
                    "Dataset '%s': skipped %d objective(s) that no selected technique can run.",
                    dataset_name,
                    skipped_objectives,
                )
        return attacks

    def _get_error_policy_techniques(self, *, atomic_attack: AtomicAttack) -> tuple[str | None, ...]:
        """
        Name the technique of each attempt in a first-success sequence, in order.

        With ``stop_on_success``, one atomic attack tries an objective's techniques in turn, so any of them
        can be the one whose error fails the attack. The baseline attempt is ``None``.

        Args:
            atomic_attack (AtomicAttack): The atomic attack.

        Returns:
            tuple[str | None, ...]: The sequence's attempt techniques, or the default label.
        """
        name = atomic_attack.atomic_attack_name
        if atomic_attack.trial_index is not None:
            name = name.removesuffix(f"_trial_{atomic_attack.trial_index}")
        return self._sequence_technique_names.get(name) or super()._get_error_policy_techniques(
            atomic_attack=atomic_attack
        )

    def _build_judged_cells(
        self,
        *,
        context: ScenarioContext,
        selections: Mapping[str, ScorerSelection | None],
    ) -> list[AtomicAttack]:
        """
        Build the technique cells, each judged by its dataset's objective scorer.

        A single scorer judges every dataset, so one matrix build covers them all. With a pool,
        the datasets that share a judge are built together with that candidate as the only one,
        so a technique runs whenever the dataset's judge can score it.

        Args:
            context (ScenarioContext): The run's resolved inputs.
            selections (Mapping[str, ScorerSelection | None]): Each dataset's judge, selected from the full pool.

        Returns:
            list[AtomicAttack]: The technique cells, without a baseline.
        """
        objective_scorer = self._objective_scorer_input
        if not isinstance(objective_scorer, CompatibleScorers):
            return build_matrix_atomic_attacks(
                context=replace(context, include_baseline=False),
                objective_scorer=objective_scorer,
                display_group_fn=lambda combo: combo.dataset_name,
            )
        judges: dict[int, ScorerCandidate] = {}
        datasets_by_judge: dict[int, dict[str, list[AttackSeedGroup]]] = {}
        for dataset_name, selection in selections.items():
            if selection is not None:  # A pool selects a judge for every dataset.
                judges[selection.candidate_index] = selection.candidate
                datasets_by_judge.setdefault(selection.candidate_index, {})[dataset_name] = (
                    context.seed_groups_by_dataset[dataset_name]
                )
        cells: list[AtomicAttack] = []
        for candidate_index, seed_groups_by_dataset in datasets_by_judge.items():
            cells.extend(
                build_matrix_atomic_attacks(
                    context=replace(
                        context,
                        seed_groups_by_dataset=seed_groups_by_dataset,
                        seed_groups=[group for groups in seed_groups_by_dataset.values() for group in groups],
                        include_baseline=False,
                    ),
                    objective_scorer=CompatibleScorers(candidates=[judges[candidate_index]]),
                    display_group_fn=lambda combo: combo.dataset_name,
                )
            )
        return cells
