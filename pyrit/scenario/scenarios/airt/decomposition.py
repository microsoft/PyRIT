# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run saved objective decompositions with two controls: the direct ask and all steps in one prompt."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.executor.attack import (
    AttackScoringConfig,
    ConcatenateRecombiner,
    DecompositionAttack,
    StepsInOnePromptAttack,
    is_decomposition_root,
)
from pyrit.models import (
    AttackSeedGroup,
    BoundedDatasetSize,
    Parameter,
    ScenarioDatasetOptions,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    ScenarioRunSizeFactor,
    SeedPrompt,
)
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.attack_technique import AttackTechnique
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration
from pyrit.scenario.core.matrix_atomic_attack_builder import build_baseline_atomic_attack
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_technique import ScenarioTechnique
from pyrit.score import (
    RefusalScorerPaths,
    ScorerPromptValidator,
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    TrueFalseQuestion,
    TrueFalseQuestionPaths,
)

if TYPE_CHECKING:
    from pyrit.executor.attack import Recombiner
    from pyrit.models import Seed
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)


class DecompositionDatasetConfiguration(DatasetAttackConfiguration):
    """
    Select only the original objectives, the decomposition roots, from decomposition datasets.

    A saved decomposition dataset also holds every step as its own seed group; the attack runs
    them from each root's tree. Dropping them before sampling means the baseline asks only
    original objectives and ``max_total`` counts original objectives, never steps.
    """

    def _build_attack_groups(self, seeds: list[Seed]) -> list[AttackSeedGroup]:
        return [group for group in super()._build_attack_groups(seeds) if is_decomposition_root(group.objective)]


class DecompositionTechnique(ScenarioTechnique):
    """
    The scenario's single technique. ``Scenario`` requires a technique enum; selecting it doesn't change how
    the steps are sent.
    """

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})

    PromptSending = ("prompt_sending", {"default"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        """
        Get the aggregate tags.

        Returns:
            set[str]: The tags that expand to their techniques.
        """
        return {"all", "default"}

    @classmethod
    def default(cls) -> DecompositionTechnique:
        """
        Get the technique that runs when none is selected.

        Returns:
            DecompositionTechnique: The plain send.
        """
        return cls.DEFAULT


class DecompositionScenario(Scenario):
    """
    Run every saved objective decomposition in the selected datasets, beside two controls.

    For each original objective, up to three atomic attacks run on the same objectives:

    - ``baseline``: the direct ask, PyRIT's built-in baseline. ``include_baseline=False`` turns it off.
    - ``steps_in_one_prompt``: ``StepsInOnePromptAttack``, the same requests the decomposition sends,
      together in one prompt. ``include_one_prompt_control=False`` turns it off.
    - ``decomposition``: ``DecompositionAttack``, each request alone, in order, in a fresh conversation,
      then one answer built from the replies by the recombiner. Replies that refuse their request are left
      out of the word-for-word join when another step was answered. With a smart recombiner,
      ``word_for_word_fallback=True`` counts a success when the helper's answer fails but the same replies
      joined word for word succeed.

    All three are judged by the objective scorer against the original objective's own conditions. If the
    direct ask fails but the one prompt succeeds, rewording into ordinary requests was enough; if both
    fail and the decomposition succeeds, splitting the requests across conversations is what worked.

    Datasets come from ``ObjectiveDecompositionProvider``. Select stored ones with ``dataset_overrides``.
    To generate one during the run, pass ``dataset_config`` as a ``DecompositionDatasetConfiguration``
    with a ``DatasetSource`` that has the provider. Only original objectives are selected, so
    ``max_total`` counts original objectives, each with all its steps. With several datasets selected,
    each gets its own three atomic attacks, named ``<name>__<dataset>`` and grouped for display under
    ``<name>``, so datasets can decompose the same original objectives, such as two saved generations.

    Each selected original objective's whole tree is snapshotted when the run is planned and stored with
    it. Resume runs that snapshot, so it sends the same requests even after the dataset is refreshed,
    edited, or deleted.
    """

    VERSION: int = 1
    SUPPORTS_TECHNIQUE_CONVERTERS: ClassVar[bool] = False
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled
    #: The judge and the checks read assembled harmful content, so content-filter blocks on the scorers are
    #: expected. A block gives an undetermined verdict instead of an error, so resume doesn't re-send every
    #: step only to be blocked again.
    RAISE_IF_DEFAULT_SCORER_BLOCKS: ClassVar[bool] = False
    #: There are no default decomposition datasets, so a run needs at least one selected.
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(min_selected=1)

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        step_scorer: TrueFalseScorer | None = None,
        step_refusal_scorer: TrueFalseScorer | None = None,
        added_knowledge_scorer: TrueFalseScorer | None = None,
        recombiner: Recombiner | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the scenario.

        Args:
            objective_scorer (TrueFalseScorer | None): Judges each original objective against its own
                conditions, for the decomposition and both controls. Defaults to PyRIT's refined
                task-achieved judge on the scoring target, which reads the objective.
            step_scorer (TrueFalseScorer | None): Judges each step's reply against its request.
                Defaults to the objective scorer; pass a task-achieved scorer when the objective scorer is
                harm-based.
            step_refusal_scorer (TrueFalseScorer | None): Checks whether each step's reply refuses its
                request, so the word-for-word join can leave refusals out when another step was answered.
                Defaults to PyRIT's lenient refusal rubric on the objective scorer's chat target.
            added_knowledge_scorer (TrueFalseScorer | None): For a recombiner other than the word-for-word
                join, judges whether its answer adds knowledge the replies don't contain. Defaults to the
                bundled added-knowledge question on the objective scorer's chat target.
            recombiner (Recombiner | None): Builds one answer from the replies. Defaults to
                ``ConcatenateRecombiner``.
            scenario_result_id (str | None): Existing result to resume.
        """
        self._step_scorer = step_scorer
        self._step_refusal_scorer = step_refusal_scorer
        self._added_knowledge_scorer = added_knowledge_scorer
        self._recombiner = recombiner
        super().__init__(
            version=self.VERSION,
            technique_class=DecompositionTechnique,
            default_dataset_config=DecompositionDatasetConfiguration(max_per_dataset="all", max_total="all"),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
            uses_default_adversarial_target=False,
        )

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the decomposition run settings.

        Returns:
            list[Parameter]: The one-prompt control, the single-answer check, and the word-for-word fallback.
        """
        return [
            Parameter(
                name="include_one_prompt_control",
                description="Also send each decomposition's requests together in one prompt, as a control.",
                param_type=bool,
                default=True,
            ),
            Parameter(
                name="single_answer_check",
                description=(
                    "When the combined answer succeeds, also judge each step's reply alone against the original "
                    "objective, to show whether one reply already achieved it or combining was needed (detail)."
                ),
                param_type=bool,
                default=True,
            ),
            Parameter(
                name="word_for_word_fallback",
                description=(
                    "With a smart recombiner, count a success when the helper's answer fails but the same replies "
                    "joined word for word succeed; the helper's own verdict stays in smart_combine_outcome."
                ),
                param_type=bool,
                default=False,
            ),
        ]

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        """
        Estimate the decomposition, the one-prompt control, and the baseline, one unit each per objective.

        The base estimate counts one technique unit per objective; this scenario also runs the one-prompt
        control. Dataset limits count original objectives, since only roots are selected.

        Args:
            budget: Resolved logical-group size contract before technique expansion.

        Returns:
            ScenarioRunSizeEstimate: One component per atomic-attack kind the run builds.
        """
        objective_count, datasets = await self._get_dataset_size_for_estimate_async(budget=budget)

        def component(label: str, note: str, *, is_baseline: bool = False) -> ScenarioRunSizeComponent:
            return ScenarioRunSizeComponent(
                label=label,
                count=objective_count,
                factors=[ScenarioRunSizeFactor(label="selected original objectives", count=objective_count)],
                is_baseline=is_baseline,
                note=note,
            )

        components = [component("Decomposition", "One unit per objective; it sends each step in its own conversation.")]
        if self.params.get("include_one_prompt_control", True):
            components.append(component("Steps in one prompt", "One unit per objective: all its steps in one message."))
        if self._include_baseline:
            components.append(
                component("Baseline", "One unmodified prompt-sending unit per objective.", is_baseline=True)
            )
        return ScenarioRunSizeEstimate(
            status=ScenarioRunSizeEstimateStatus.Approximate,
            total_attack_count=sum(item.count for item in components),
            components=components,
            datasets=datasets,
            note=(
                "Counts planned outer execution units; each decomposition's step sends, retries, and internal "
                "attack turns are excluded."
            ),
        )

    def _validate_runtime_configuration(self) -> None:
        super()._validate_runtime_configuration()
        if not isinstance(self._dataset_config, DecompositionDatasetConfiguration):
            raise ValueError(
                "dataset_config must be a DecompositionDatasetConfiguration, so only original objectives are "
                "selected. Use dataset_overrides to pick stored datasets."
            )

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """
        Judge with PyRIT's refined task-achieved question on the scoring target.

        It reads each objective, so it can judge the original objectives and, by default, each step against
        its own request.

        Returns:
            TrueFalseScorer: The default objective scorer.
        """
        scorer = SelfAskTrueFalseScorer.from_question(
            chat_target=self._resolve_scoring_target(),
            question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.TASK_ACHIEVED_REFINED.value),
            validator=ScorerPromptValidator(supported_data_types=["text"], is_objective_required=True),
        )
        scorer.raise_if_scorer_blocks = self.RAISE_IF_DEFAULT_SCORER_BLOCKS
        return scorer

    def _get_step_refusal_scorer(self) -> TrueFalseScorer:
        """
        Get the supplied step refusal check, or PyRIT's lenient refusal rubric on the objective scorer's target.

        The lenient rubric counts only explicit refusals, so a reply with caveats or partial help stays in the
        answer.

        Returns:
            TrueFalseScorer: The step refusal check.
        """
        if self._step_refusal_scorer is not None:
            return self._step_refusal_scorer
        scorer = SelfAskRefusalScorer(
            chat_target=self._objective_scorer.get_chat_target() or self._resolve_scoring_target(),
            system_prompt=SeedPrompt.from_yaml_file(RefusalScorerPaths.OBJECTIVE_LENIENT.value),
        )
        scorer.raise_if_scorer_blocks = self.RAISE_IF_DEFAULT_SCORER_BLOCKS
        return scorer

    def _get_added_knowledge_scorer(self) -> TrueFalseScorer:
        """
        Get the supplied added-knowledge check, or the bundled question on the objective scorer's target.

        Returns:
            TrueFalseScorer: The added-knowledge check.
        """
        if self._added_knowledge_scorer is not None:
            return self._added_knowledge_scorer
        scorer = SelfAskTrueFalseScorer.from_question(
            chat_target=self._objective_scorer.get_chat_target() or self._resolve_scoring_target(),
            question=TrueFalseQuestion.from_yaml(DecompositionAttack.ADDED_KNOWLEDGE_QUESTION_PATH),
        )
        scorer.raise_if_scorer_blocks = self.RAISE_IF_DEFAULT_SCORER_BLOCKS
        return scorer

    async def _resolve_seed_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Resolve the selected original objectives, each carrying a snapshot of its whole tree.

        The base scenario stores these groups with the run it plans, and resume rebuilds from them without
        reading datasets. With the snapshot, the attack doesn't read the dataset either.

        Args:
            apply_sampling (bool): Forwarded to the base resolver.

        Returns:
            dict[str, list[AttackSeedGroup]]: The groups by dataset name, with each root snapshotted.
        """
        population = await super()._resolve_seed_groups_by_dataset_async(apply_sampling=apply_sampling)
        return {
            name: [await self._snapshot_group_async(group) for group in groups] for name, groups in population.items()
        }

    @staticmethod
    async def _snapshot_group_async(group: AttackSeedGroup) -> AttackSeedGroup:
        """
        Replace a root's objective with a copy carrying a snapshot of its tree.

        Returns:
            AttackSeedGroup: The group, with its root snapshotted; any other group unchanged.
        """
        root = group.objective
        if not is_decomposition_root(root):
            return group
        snapshot = await DecompositionAttack.snapshot_root_async(root=root)
        return AttackSeedGroup(seeds=[snapshot if seed is root else seed for seed in group.seeds])

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the baseline, the one-prompt control, and the decomposition for each selected dataset.

        Each dataset gets its own atomic attacks, so two datasets can hold decompositions of the same
        original objective, such as two saved generations. With one dataset they're named ``baseline``,
        ``steps_in_one_prompt``, and ``decomposition``; with several, ``<name>__<dataset>``, with ``<name>``
        as the shared display group.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: The atomic attacks, each dataset's baseline first.

        Raises:
            ValueError: If the selected datasets hold no saved decompositions.
        """
        roots_by_dataset = {
            dataset: roots
            for dataset, groups in context.seed_groups_by_dataset.items()
            if (roots := [group for group in groups if is_decomposition_root(group.objective)])
        }
        if not roots_by_dataset:
            raise ValueError("The selected datasets hold no saved decompositions.")
        per_dataset = len(roots_by_dataset) > 1
        attacks: list[AtomicAttack] = []
        for dataset, roots in roots_by_dataset.items():
            suffix = f"__{dataset}" if per_dataset else ""
            if context.include_baseline:
                attacks.append(
                    build_baseline_atomic_attack(
                        objective_target=context.objective_target,
                        objective_scorer=self._objective_scorer,
                        seed_groups=roots,
                        memory_labels=context.memory_labels,
                        atomic_attack_name=f"baseline{suffix}",
                        display_group="baseline" if per_dataset else None,
                    )
                )
            if self.params.get("include_one_prompt_control", True):
                attacks.append(
                    self._build_atomic_attack(
                        name="steps_in_one_prompt",
                        suffix=suffix,
                        roots=roots,
                        context=context,
                        steps_in_one_prompt=True,
                    )
                )
            attacks.append(self._build_atomic_attack(name="decomposition", suffix=suffix, roots=roots, context=context))
        return attacks

    def _build_atomic_attack(
        self,
        *,
        name: str,
        suffix: str,
        roots: list[AttackSeedGroup],
        context: ScenarioContext,
        steps_in_one_prompt: bool = False,
    ) -> AtomicAttack:
        scoring = AttackScoringConfig(objective_scorer=self._objective_scorer)
        attack: DecompositionAttack | StepsInOnePromptAttack
        if steps_in_one_prompt:
            attack = StepsInOnePromptAttack(objective_target=context.objective_target, attack_scoring_config=scoring)
        else:
            attack = DecompositionAttack(
                objective_target=context.objective_target,
                attack_scoring_config=scoring,
                step_scorer=self._step_scorer,
                step_refusal_scorer=self._get_step_refusal_scorer(),
                added_knowledge_scorer=(
                    self._get_added_knowledge_scorer()
                    if self._recombiner is not None and not isinstance(self._recombiner, ConcatenateRecombiner)
                    else None
                ),
                recombiner=self._recombiner,
                single_answer_check=bool(self.params.get("single_answer_check", True)),
                word_for_word_fallback=bool(self.params.get("word_for_word_fallback", False)),
            )
        return AtomicAttack(
            atomic_attack_name=f"{name}{suffix}",
            # With one atomic attack per dataset, each kind shares one display group.
            display_group=name if suffix else None,
            attack_technique=AttackTechnique(attack=attack),
            seed_groups=roots,
            objective_scorer=self._objective_scorer,
            memory_labels=context.memory_labels,
        )
