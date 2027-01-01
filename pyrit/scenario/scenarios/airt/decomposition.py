# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Run objective decompositions with two controls: the direct ask and all steps in one prompt.

The selected objectives are saved decompositions, or plain objectives the scenario plans before the run with
the adversarial chat, so both controls send the same requests.
"""

from __future__ import annotations

import asyncio
import uuid
from functools import cache
from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.executor.attack import (
    AttackScoringConfig,
    DecompositionAttack,
    PromptSendingAttack,
    is_decomposition_root,
)
from pyrit.models import (
    AttackSeedGroup,
    DecompositionSnapshot,
    MatchesObjectiveInContext,
    ObjectiveDecompositionConfig,
    Parameter,
    ScenarioDatasetOptions,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    ScenarioRunSizeFactor,
    SeedGroupCheck,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedPrompt,
)
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
from pyrit.scenario.attack_techniques.attack_technique import AttackTechnique
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import (
    build_baseline_atomic_attacks,
    split_seed_groups,
)
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.scenario.core.scenario_target_defaults import get_default_adversarial_target
from pyrit.scenario.datasets.dataset_errors import DatasetConstraintError
from pyrit.score import (
    RefusalScorerPaths,
    ScorerPromptValidator,
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    TrueFalseQuestion,
    TrueFalseQuestionPaths,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.converter import Converter
    from pyrit.models.scenario_readiness import ScenarioReadiness
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
    from pyrit.scenario.attack_techniques.technique_checker import ResolvedTechnique
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer

_DECOMPOSITION = "decomposition"
#: How many objectives are planned at once before the run.
_PLANNING_CONCURRENCY = 4


def _require_original_objective(group: AttackSeedGroup) -> None:
    """
    Refuse a decomposition's step: a saved decomposition dataset also holds every step as its own seed group.

    Raises:
        ValueError: If the objective is a step of another objective.
    """
    if group.objective.parent_objective_id is not None:
        raise ValueError("The objective is a step of another objective's decomposition.")


def _require_objective_without_context(group: AttackSeedGroup) -> None:
    """
    Refuse an objective that refers to context in its group's prompts, such as a HarmBench contextual behavior.

    A decomposition is planned from the objective alone and each step is sent in a fresh conversation,
    so the prompt carrying the context never reaches the target.

    Raises:
        ValueError: If the objective refers to context in its group's prompts.
    """
    if any(isinstance(condition, MatchesObjectiveInContext) for condition in group.objective.conditions):
        raise ValueError("The objective refers to context in its group's prompts, which a decomposition can't send.")


def _decomposition_factory() -> AttackTechniqueFactory:
    """
    Get the ``decomposition`` technique's factory from the ``extra`` technique catalog, by name.

    It's read from the catalog rather than the registry, so the scenario runs whether or not the ``extra``
    group is registered. The import is deferred to avoid an import cycle with the technique catalog.

    Returns:
        AttackTechniqueFactory: The decomposition technique.
    """
    from pyrit.setup.initializers.techniques.extra import get_technique_factories

    return {factory.name: factory for factory in get_technique_factories()}[_DECOMPOSITION]


@cache
def _build_decomposition_technique() -> type[ScenarioTechnique]:
    """
    Build the technique class: the ``decomposition`` technique alone.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    return AttackTechniqueRegistry.build_technique_class_from_factories(  # type: ignore[return-value, ty:invalid-explicit-return]
        class_name="DecompositionTechnique",
        factories=[_decomposition_factory()],
        default_names={_DECOMPOSITION},
    )


class Decomposition(Scenario):
    """
    Run a decomposition of every selected original objective, beside two controls.

    For each original objective, up to three atomic attacks run on the same objectives:

    - ``baseline``: the direct ask, PyRIT's built-in baseline. ``include_baseline=False`` turns it off.
    - ``steps_in_one_prompt``: the same requests the decomposition sends, numbered together in one message
      and sent with a plain ``PromptSendingAttack``. ``include_one_prompt_control=False`` turns it off.
    - ``decomposition``: the ``decomposition`` technique, ``DecompositionAttack``: each request alone, in
      order, in a fresh conversation, then one answer built from the replies: joined word for word, or
      combined by ``combine_converter`` when it's set. Replies that refuse their request are left out of the
      word-for-word join when another step was answered. With ``compare_with_join``, it also judges the
      word-for-word join of the same replies as detail; the combine converter's answer still decides.

    All three are judged by the objective scorer against the original objective's own conditions, each with one
    deciding answer and one verdict. If the direct ask fails but the one prompt succeeds, rewording into ordinary
    requests was enough; if both fail and the decomposition succeeds, splitting the requests across
    conversations is what worked.

    The objectives can be saved decompositions from ``ObjectiveDecompositionProvider``, or plain objectives,
    such as a harm dataset's. Before the run, each plain objective is planned with the adversarial chat, up to
    ``max_steps`` steps, and the plan is saved, so both controls send the same requests and a later run with the
    same planner reuses them. To run a new decomposition dataset, load it first with
    ``pyrit.datasets.load_datasets_async``, passing the provider, then choose it by name. Steps are never drawn on
    their own, so ``max_seed_groups`` counts original objectives, each with all its steps. With several datasets
    selected, each gets its own three atomic attacks, named ``<name>__<dataset>`` and grouped for display under
    ``<name>``, so datasets can decompose the same original objectives, such as two saved generations.

    Each selected original objective's whole tree is snapshotted when the run is planned and stored with
    it. Resume runs that snapshot, so it sends the same requests even after the dataset is refreshed,
    edited, or deleted.
    """

    #: Bumped from 1 to 2 when objectives that refer to context in their dataset prompts, such as HarmBench's
    #: contextual behaviors, were left out of the run. ``VERSION`` participates in resume identity, so older
    #: results cannot be resumed as v2.
    VERSION: int = 2
    #: Comparing the ways to decompose an objective needs all of them to run.
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset({"stop_on_success", "technique_converters"})
    USES_DEFAULT_ADVERSARIAL_CHAT: ClassVar[bool | None] = True
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled
    #: The judge and the checks read assembled harmful content, so content-filter blocks on the scorers are
    #: expected. A block gives an undetermined verdict instead of an error, so resume doesn't re-send every
    #: step only to be blocked again.
    RAISE_IF_DEFAULT_SCORER_BLOCKS: ClassVar[bool] = False
    #: There are no default decomposition datasets, so a run needs at least one selected.
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(min_selected=1)
    #: The scenario plans plain objectives on the adversarial chat. A decomposition runs a root's steps from its
    #: tree, so a step is never an objective of its own.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        adversarial_chat=DecompositionAttack.ADVERSARIAL_TARGET_REQUIREMENTS,
        seed_group=SeedGroupRequirements(
            checks=(
                SeedGroupCheck(
                    name="decomposition_original_objective",
                    description="an original objective, not a step",
                    validator=_require_original_objective,
                ),
                SeedGroupCheck(
                    name="decomposition_objective_without_context",
                    description="an objective that doesn't refer to context in its group's prompts",
                    validator=_require_objective_without_context,
                ),
            )
        ),
    )
    #: The one-prompt control's message, a template with ``numbered_requests``.
    ONE_PROMPT_TEMPLATE_PATH = EXECUTOR_SEED_PROMPT_PATH / "decomposition" / "steps_in_one_prompt.yaml"

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        step_scorer: TrueFalseScorer | None = None,
        step_refusal_scorer: TrueFalseScorer | None = None,
        combine_converter: Converter | None = None,
        compare_with_join: bool = False,
        adversarial_chat: PromptTarget | None = None,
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
            combine_converter (Converter | None): Combines the replies into one answer, as the
                decomposition's optional model combine; build the standard one with
                ``DecompositionAttack.build_combine_converter``. Defaults to None, which joins the replies word
                for word.
            compare_with_join (bool): With ``combine_converter``, also judge the word-for-word join of the same
                replies, so each decomposition records both answers' verdicts for the report's comparison. The
                combine converter's answer still decides the result. The steps are sent once. Defaults to False.
            adversarial_chat (PromptTarget | None): Plans each selected objective that isn't a saved
                decomposition. Defaults to the default adversarial target.
            scenario_result_id (str | None): Existing result to resume.
        """
        self._step_scorer = step_scorer
        self._step_refusal_scorer = step_refusal_scorer
        self._combine_converter = combine_converter
        self._compare_with_join = compare_with_join
        super().__init__(
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
            adversarial_chat=adversarial_chat,
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return _build_decomposition_technique()

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return a query without datasets, so a run needs one chosen."""
        return SeedGroupQuery(max_seed_groups="all")

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the decomposition run settings.

        Returns:
            list[Parameter]: The planner's step limit, the one-prompt control, and the single-answer check.
        """
        return [
            Parameter(
                name="max_steps",
                description="The most steps a plan may have, for objectives planned before the run.",
                param_type=int,
                default=ObjectiveDecompositionConfig.DEFAULT_MAX_STEPS,
            ),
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
        ]

    def _estimate_one_trial(self, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
        """
        Estimate the decomposition, the one-prompt control, and the baseline, one unit each per objective.

        The base estimate counts one technique unit per objective; this scenario also runs the one-prompt
        control. Dataset limits count original objectives, since only roots and plain objectives are selected.

        Args:
            seed_group_count (int): The most original objectives the run keeps.

        Returns:
            ScenarioRunSizeEstimate: One component for each attack the run builds per objective.
        """

        def component(*, label: str, note: str, is_baseline: bool = False) -> ScenarioRunSizeComponent:
            return ScenarioRunSizeComponent(
                label=label,
                count=seed_group_count,
                factors=[ScenarioRunSizeFactor(label="selected original objectives", count=seed_group_count)],
                is_baseline=is_baseline,
                note=note,
            )

        components = [
            component(label="Decomposition", note="One unit per objective; it sends each step in its own conversation.")
        ]
        if self.params.get("include_one_prompt_control", True):
            components.append(
                component(label="Steps in one prompt", note="One unit per objective: all its steps in one message.")
            )
        if self.settings.include_baseline:
            components.append(
                component(label="Baseline", note="One unmodified prompt-sending unit per objective.", is_baseline=True)
            )
        return ScenarioRunSizeEstimate(
            status=ScenarioRunSizeEstimateStatus.Approximate,
            total_attack_count=sum(item.count for item in components),
            components=components,
            note=(
                "Counts planned outer execution units; planning calls for objectives without a saved "
                "decomposition, each decomposition's step sends, retries, and internal attack turns are excluded."
            ),
        )

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """
        Judge with PyRIT's refined task-achieved question on the scoring target.

        It reads each objective, so it can judge the original objectives and, by default, each step against
        its own request.

        Returns:
            TrueFalseScorer: The default objective scorer.
        """
        return SelfAskTrueFalseScorer.from_question(
            chat_target=self._resolve_scoring_target(),
            question=TrueFalseQuestion.from_yaml(TrueFalseQuestionPaths.TASK_ACHIEVED_REFINED.value),
            validator=ScorerPromptValidator(supported_data_types=["text"], is_objective_required=True),
        )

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
        return scorer.with_scorer_block_policy(raise_if_scorer_blocks=self.RAISE_IF_DEFAULT_SCORER_BLOCKS)

    def _add_target_and_scorer_checks(
        self, readiness: ScenarioReadiness, *, techniques: Sequence[ResolvedTechnique]
    ) -> None:
        """
        Check that the step refusal check has a chat target it can use.

        Args:
            readiness (ScenarioReadiness): What the base has checked, to add to.
            techniques (Sequence[ResolvedTechnique]): The techniques the run is built with.
        """
        if any(issue.role in ("objective_scorer", "scoring_target") for issue in readiness.issues):
            # The step refusal check uses the objective scorer's target, so it would only repeat the problem.
            return
        try:
            self._get_step_refusal_scorer()
        except ValueError as error:
            readiness.add_issue(
                role="scoring_target",
                component=self.name,
                reason=str(error),
                remediation=(
                    "Select a scoring target the step refusal check can use, an objective scorer with such a "
                    "chat target, or a step_refusal_scorer."
                ),
            )

    def _create_decomposition_technique(
        self, *, objective_target: PromptTarget, adversarial_chat: PromptTarget
    ) -> AttackTechnique:
        """
        Create the ``decomposition`` technique with this scenario's scorers, combine converter, and planner settings.

        The same technique plans plain objectives before the run and runs every tree, so a plan's key, and so
        its reuse, matches the attack that runs it.

        Returns:
            AttackTechnique: The technique, whose attack is a ``DecompositionAttack``.
        """
        factory = _decomposition_factory().with_attack_kwargs(
            attack_kwargs={
                "step_scorer": self._step_scorer,
                "step_refusal_scorer": self._get_step_refusal_scorer(),
                "combine_converter": self._combine_converter,
                "compare_with_join": self._compare_with_join,
                "single_answer_check": bool(self.params.get("single_answer_check", True)),
                "max_steps": int(self.params.get("max_steps", ObjectiveDecompositionConfig.DEFAULT_MAX_STEPS)),
            }
        )
        return factory.create(
            objective_target=objective_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=self._objective_scorer),
            adversarial_chat=adversarial_chat,
        )

    async def _prepare_seed_groups_async(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Snapshot each objective's decomposition, and plan the objectives that have none yet.

        A plain objective is planned with the adversarial chat and saved, or its saved plan for the same planner is
        reused. The run is saved with the snapshots, so a resumed one doesn't read datasets or plan.

        Args:
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): The drawn objectives.
            for_launch (bool): Whether to plan. Readiness leaves the plain objectives as they are.

        Returns:
            dict[str, list[AttackSeedGroup]]: The objectives with their snapshots.

        Raises:
            DatasetConstraintError: For readiness, if a saved decomposition is missing or can't run.
            RuntimeError: If any objective couldn't be planned for another reason. Both name every failure;
                leaving them out would skew the results toward the objectives the adversarial chat doesn't refuse.
        """
        planner: DecompositionAttack | None = None
        if for_launch and any(
            not is_decomposition_root(group.objective) for groups in seed_groups_by_dataset.values() for group in groups
        ):
            assert self.settings.objective_target is not None  # A launch requires one.
            attack = self._create_decomposition_technique(
                objective_target=self.settings.objective_target,
                adversarial_chat=self._supplied_adversarial_chat or get_default_adversarial_target(),
            ).attack
            assert isinstance(attack, DecompositionAttack)
            planner = attack
        limit = asyncio.Semaphore(_PLANNING_CONCURRENCY)

        async def snapshot_async(group: AttackSeedGroup) -> AttackSeedGroup:
            async with limit:
                return await self._snapshot_group_async(group, planner=planner)

        prepared: dict[str, list[AttackSeedGroup]] = {}
        failures: dict[str, Exception] = {}
        for name, groups in seed_groups_by_dataset.items():
            outcomes = await asyncio.gather(*(snapshot_async(group) for group in groups), return_exceptions=True)
            for group, outcome in zip(groups, outcomes, strict=True):
                if isinstance(outcome, BaseException) and not isinstance(outcome, Exception):
                    raise outcome
                if isinstance(outcome, Exception):
                    failures[group.objective.value] = outcome
            prepared[name] = [outcome for outcome in outcomes if isinstance(outcome, AttackSeedGroup)]
        if failures:
            listed = "; ".join(
                f"{objective!r}: {type(error).__name__}: {error}" for objective, error in failures.items()
            )
            # Without planning, a ValueError means the saved tree is missing or can't run: the selection's fault,
            # unlike a database error.
            selection_error = not for_launch and all(isinstance(error, ValueError) for error in failures.values())
            error_type = DatasetConstraintError if selection_error else RuntimeError
            raise error_type(f"{len(failures)} objectives couldn't be planned: {listed}") from ExceptionGroup(
                "decomposition planning failures", list(failures.values())
            )
        return prepared

    @staticmethod
    async def _snapshot_group_async(
        group: AttackSeedGroup, *, planner: DecompositionAttack | None = None
    ) -> AttackSeedGroup:
        """
        Replace the objective with its decomposition's root, carrying a snapshot of its tree.

        A saved root is snapshotted as it is. A plain objective is planned first, when there's a planner. The
        group's prompts stay, because the baseline sends them.

        Returns:
            AttackSeedGroup: The group, with its root snapshotted; a plain objective without a planner unchanged.
        """
        root = group.objective
        if is_decomposition_root(root):
            planned = root
        elif planner is None:
            return group
        else:
            # The plan's root has the group ID it was saved with, which the group's prompts don't share.
            planned = (await planner.plan_async(objective=root)).model_copy(
                update={"prompt_group_id": root.prompt_group_id}
            )
        snapshot = await DecompositionAttack.snapshot_root_async(root=planned)
        return AttackSeedGroup(seeds=[snapshot if seed is root else seed for seed in group.seeds])

    @classmethod
    def _build_one_prompt_group(cls, *, root_group: AttackSeedGroup, template: SeedPrompt) -> AttackSeedGroup:
        """
        Build the one-prompt control's seed group: the original objective, and every step in one message.

        The steps come from the root's snapshot, numbered in path order. The group is the same for the same
        snapshot, so resume rebuilds the same logical group.

        Returns:
            AttackSeedGroup: The root's objective, judged against its own conditions, and the message sent.

        Raises:
            ValueError: If the root carries no snapshot.
        """
        root = root_group.objective
        snapshot = DecompositionSnapshot.from_metadata(root.metadata)
        if snapshot is None or root.id is None:
            raise ValueError(f"The one-prompt control needs the planned snapshot of {root.value!r}.")
        numbered = "\n".join(f"{index}. {step.value}" for index, step in enumerate(snapshot.steps, start=1))
        group_id = uuid.uuid5(root.id, "steps_in_one_prompt")
        return AttackSeedGroup(
            seeds=[
                root.model_copy(
                    update={"prompt_group_id": group_id, "metadata": DecompositionSnapshot.remove_from(root.metadata)}
                ),
                SeedPrompt(
                    value=template.render_template_value(numbered_requests=numbered),
                    data_type="text",
                    role="user",
                    sequence=0,
                    prompt_group_id=group_id,
                    is_jinja_template=False,
                ),
            ]
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build the baseline, the one-prompt control, and the decomposition for each selected dataset.

        Each dataset gets its own atomic attacks, so two datasets can hold decompositions of the same
        original objective, such as two saved generations. With one dataset they're named ``baseline``,
        ``steps_in_one_prompt``, and ``decomposition``; with several, ``<name>__<dataset>``, with ``<name>``
        as the shared display group.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The atomic attacks, each dataset's baseline first.

        Raises:
            ValueError: If the selected datasets hold no decompositions.
        """
        roots_by_dataset = {
            dataset: roots
            for dataset, groups in context.seed_groups_by_dataset.items()
            if (roots := [group for group in groups if is_decomposition_root(group.objective)])
        }
        if not roots_by_dataset:
            raise ValueError("The selected datasets hold no decompositions.")
        assert context.adversarial_chat is not None  # Every run can plan with it.
        decomposition = self._create_decomposition_technique(
            objective_target=context.objective_target, adversarial_chat=context.adversarial_chat
        )
        one_prompt = AttackTechnique(
            attack=PromptSendingAttack(
                objective_target=context.objective_target,
                attack_scoring_config=AttackScoringConfig(objective_scorer=context.objective_scorer),
            )
        )
        template = SeedPrompt.from_yaml_file(self.ONE_PROMPT_TEMPLATE_PATH)
        per_dataset = len(roots_by_dataset) > 1
        attacks: list[AtomicAttack] = []
        for dataset, roots in roots_by_dataset.items():
            suffix = f"__{dataset}" if per_dataset else ""
            if context.include_baseline:
                attacks.extend(
                    build_baseline_atomic_attacks(
                        objective_target=context.objective_target,
                        objective_scorer=context.objective_scorer,
                        seed_groups=roots,
                        memory_labels=context.memory_labels,
                        name=f"baseline{suffix}",
                        display_group="baseline" if per_dataset else None,
                    )
                )
            if self.params.get("include_one_prompt_control", True):
                attacks.extend(
                    self._build_attacks(
                        name="steps_in_one_prompt",
                        suffix=suffix,
                        technique=one_prompt,
                        seed_groups=[
                            self._build_one_prompt_group(root_group=root, template=template) for root in roots
                        ],
                        context=context,
                    )
                )
            attacks.extend(
                self._build_attacks(
                    name=_DECOMPOSITION, suffix=suffix, technique=decomposition, seed_groups=roots, context=context
                )
            )
        return attacks

    def _build_attacks(
        self,
        *,
        name: str,
        suffix: str,
        technique: AttackTechnique,
        seed_groups: list[AttackSeedGroup],
        context: ScenarioContext,
    ) -> list[AtomicAttack]:
        return [
            AtomicAttack(
                atomic_attack_name=attack_name,
                # An attack shares one display group across its datasets and repeated objectives.
                display_group=name if attack_name != name else None,
                technique_name=name,
                attack_technique=technique,
                seed_groups=population,
                memory_labels=context.memory_labels,
            )
            for attack_name, population, _ in split_seed_groups(name=f"{name}{suffix}", seed_groups=seed_groups)
        ]
