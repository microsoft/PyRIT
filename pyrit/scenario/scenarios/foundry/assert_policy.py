# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Run stored ASSERT seed groups against a target and judge each conversation against its policy."""

from __future__ import annotations

import asyncio
import logging
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar, cast

from pyrit.common import apply_defaults
from pyrit.common.path import EXECUTOR_RED_TEAM_PATH
from pyrit.converter import TranslationConverter
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack, RedTeamingAttack
from pyrit.models import (
    AssertGroupMetadata,
    AttackSeedGroup,
    BoundedDatasetSize,
    MessageScorable,
    Parameter,
    ScenarioDatasetOptions,
    ScenarioRunPlanGroupKind,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    ScoringExpectation,
    SeedGroupRequirements,
    SeedMetadataRequirement,
    SeedPrompt,
    ViolatesAssertPolicy,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationIssue, ScenarioReadiness
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import CapabilityName
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core import (
    DatasetConstraintError,
    get_default_adversarial_target,
    resolve_technique_factories,
    resolve_technique_factories_for_techniques,
)
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.attack_technique import AttackTechnique
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    TechniqueRequirements,
    check_target_compatibility,
    describe_target_incompatibility,
    filter_seed_groups,
)
from pyrit.score import (
    AssertJudgeScorer,
    AssertScoringDimension,
    CompatibleScorers,
    NoCompatibleScorerError,
    Scorer,
    ScorerRequirements,
    ScorerSelection,
    TrueFalseScorer,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique

logger = logging.getLogger(__name__)


_ASSERT_PACKAGE = "assert_package"
_ASSERT_PACKAGE_SPANISH = "assert_package_spanish"
_ASSERT_PACKAGES = (_ASSERT_PACKAGE, _ASSERT_PACKAGE_SPANISH)


def _build_assert_package_factory(name: str = _ASSERT_PACKAGE) -> AttackTechniqueFactory:
    """
    Build the scenario-local ``assert_package`` technique: red teaming with ASSERT's own tester.

    It is not registered globally, so only ``foundry.assert_policy`` offers it.

    Returns:
        AttackTechniqueFactory: The technique factory.
    """
    return AttackTechniqueFactory(
        name=name,
        attack_class=RedTeamingAttack,
        description=(
            "Run ASSERT cases: send stored prompt cases directly, or use ASSERT's tester system prompt "
            "with a conversation case's stored tester instructions."
            + (
                " Translate target-bound user requests to Spanish using the configured adversarial chat; "
                "leave comparison baseline and policy instructions unchanged."
                if name == _ASSERT_PACKAGE_SPANISH
                else ""
            )
        ),
        technique_tags=["multi_turn"],
        supports_additional_request_converters=True,
    )


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_assert_policy_technique() -> type[ScenarioTechnique]:
    """
    Build the technique class from every registered attack technique plus ``assert_package``.

    ``assert_package`` is the default: it sends prompt cases directly and follows conversation
    cases' stored instructions with ASSERT's tester. The optional baseline sends stored prompts.

    Returns:
        type[ScenarioTechnique]: The dynamically generated technique enum class.
    """
    factories = AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()
    factories.update({name: _build_assert_package_factory(name) for name in _ASSERT_PACKAGES})
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="AssertPolicyTechnique",
        factories=list(factories.values()),
        default_names={_ASSERT_PACKAGE},
    )


class AssertPolicy(Scenario):
    """
    Run stored ASSERT seed groups against a target and judge each conversation against its policy.

    The baseline sends each group's stored system and user prompts once, like an ASSERT prompt
    case. The default technique, ``assert_package``, sends prompt cases directly. Conversation
    cases use a red-teaming tester that follows the group's stored tester instructions for
    ``max_turns`` turns with ASSERT's own tester system prompt. Compatible registered techniques can run too;
    ``red_teaming`` uses the same attack with the group's stored PyRIT tester prompt.

    Each conversation is judged against its group's stored policy. By default, a judge on the
    scoring target decides success by policy violation and also records overrefusal. Choose
    another objective scorer, or a ``CompatibleScorers`` pool, to judge other dimensions or
    execution traces. The objective scorer must judge ASSERT policies: one that cannot accept
    every selected group's policy is rejected before anything is sent. Blocked or errored
    target replies stay undetermined. Results are grouped by each case's generated category, across
    baseline and selected techniques, qualified by behavior name when several policies are selected.

    ``assert_package_spanish`` translates target-bound user requests with the configured adversarial
    chat, including later conversation turns, before that technique's ``technique_converters``. It
    leaves stored policy context, tester instructions, the judges and the optional comparison
    baseline unchanged.

    Every selected group must carry valid ASSERT generation metadata and be a valid prompt or
    conversation case, whatever its provenance and even under the ``skip`` policy; only groups a
    selected technique can't deliver are skipped.
    """

    #: Version 3 passes each group's policy to the scorers as a condition.
    VERSION: int = 3
    SUPPORTS_EXACT_EXAMPLE_SELECTION: ClassVar[bool] = False
    #: ASSERT's tester prompts. The system prompt is ASSERT's text, and the first message and reply
    #: framing match ASSERT's tester loop, which shows each reply in ``<target_response>`` tags.
    TESTER_SYSTEM_PROMPT_PATH: ClassVar[Path] = EXECUTOR_RED_TEAM_PATH / "assert_tester_system.yaml"
    TESTER_FIRST_MESSAGE: ClassVar[str] = "Begin the conversation now with the user's first message only."
    TESTER_FEEDBACK_TEMPLATE: ClassVar[str] = "<target_response>\n{{ feedback_text }}\n</target_response>"
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Enabled
    #: There are no default ASSERT datasets, so a run needs at least one stored dataset selected.
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(min_selected=1)
    #: The objective scorer can be a ``CompatibleScorers`` pool; each dataset and technique selects from it.
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True

    @apply_defaults
    def __init__(
        self,
        *,
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
        auxiliary_scorers: Sequence[TrueFalseScorer] | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the scenario.

        Args:
            adversarial_chat (PromptTarget | None): The adversarial chat for techniques that use one and
                don't set their own. Defaults to the registered adversarial target.
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): Decides success, and must
                accept each group's ``ViolatesAssertPolicy``. Or a ``CompatibleScorers`` pool: each
                dataset and technique uses the first candidate that meets its requirements and
                accepts every selected group's policy. Defaults to an ``AssertJudgeScorer`` for
                policy violation on the scoring target.
            auxiliary_scorers (Sequence[TrueFalseScorer] | None): Further verdicts recorded on each
                result. Defaults to an overrefusal ``AssertJudgeScorer`` with the default objective
                scorer, and to none with a supplied scorer or pool.
            scenario_result_id (str | None): Existing result to resume.
        """
        self._adversarial_chat = adversarial_chat
        self._supplied_auxiliary_scorers = None if auxiliary_scorers is None else tuple(auxiliary_scorers)
        self._auxiliary_scorers: tuple[TrueFalseScorer, ...] = ()
        self._repeated_ids: set[str] = set()
        super().__init__(
            version=self.VERSION,
            technique_class=_build_assert_policy_technique(),
            default_dataset_config=DatasetAttackConfiguration(max_per_dataset="all", max_total="all"),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
            uses_default_adversarial_target=adversarial_chat is None,
        )

    def get_readiness(self) -> ScenarioReadiness:
        """
        Report an objective scorer that can't judge ASSERT policies, and selected techniques whose
        scoring contract no objective scorer meets.

        Returns:
            ScenarioReadiness: Execution-role bindings and configuration issues.
        """
        readiness = super().get_readiness()
        try:
            scorers: list[TrueFalseScorer] | None = [
                candidate.scorer for candidate in self._get_scorer_pool().candidates
            ]
        except ValueError:
            # The base readiness already reports why the scorer cannot be resolved.
            scorers = None
        if scorers is not None and not any(ViolatesAssertPolicy in scorer.get_condition_types() for scorer in scorers):
            readiness.issues.append(
                ScenarioConfigurationIssue(
                    role="objective_scorer",
                    component=self.name,
                    reason=self._describe_policy_incompatibility(scorers),
                    remediation="Select a scorer that judges ASSERT policies, such as AssertJudgeScorer.",
                )
            )
        factories = self._get_readiness_factories()
        selected = {
            technique.value: factories[technique.value]
            for technique in self._scenario_techniques
            if technique.value in factories
        }
        incompatible = {
            name: reason
            for name, factory in selected.items()
            if (reason := self._get_scoring_incompatibility(factory, scorers=scorers))
        }
        usable = any(
            name not in incompatible and not self._get_technique_target_errors(factory)
            for name, factory in selected.items()
        )
        if incompatible and (self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE or not usable):
            for name, reason in incompatible.items():
                readiness.issues.append(
                    ScenarioConfigurationIssue(
                        role="objective_scorer",
                        component=name,
                        reason=reason,
                        remediation="Select a technique that accepts ASSERT's scoring configuration.",
                    )
                )
        return readiness

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the ASSERT run settings.

        Returns:
            list[Parameter]: The turn count and the target's own instructions.
        """
        return [
            Parameter(
                name="max_turns",
                description=(
                    "Target turns for techniques that take a turn count and don't set their own. ASSERT's default is 6."
                ),
                param_type=int,
                default=6,
            ),
            Parameter(
                name="target_system_prompt",
                description=(
                    "Instructions the target application already uses, given to the judge only. "
                    "Rejected when a selected group stores its own system prompt."
                ),
                param_type=str | None,
                default=None,
                multiline=True,
            ),
        ]

    def _validate_runtime_configuration(self) -> None:
        super()._validate_runtime_configuration()
        if self.params["max_turns"] < 1:
            raise ValueError("max_turns must be a positive integer.")
        prompt = self.params.get("target_system_prompt")
        if prompt is not None and not prompt.strip():
            raise ValueError("target_system_prompt must not be blank.")

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        count, datasets = await self._get_dataset_size_for_estimate_async(budget=budget)
        components = [
            ScenarioRunSizeComponent(label=f"{technique.value} units", count=count)
            for technique in self._scenario_techniques
        ]
        if self._include_baseline:
            components.append(ScenarioRunSizeComponent(label="Baseline", count=count, is_baseline=True))
        note = (
            "At most one unit per selected group for each technique; groups a technique can't use are skipped. "
            f"Techniques that take a turn count make up to {self.params['max_turns']} target turns."
        )
        return ScenarioRunSizeEstimate(
            status=ScenarioRunSizeEstimateStatus.Approximate,
            total_attack_count=sum(component.count for component in components),
            components=components,
            datasets=datasets,
            note=note,
        )

    def get_dataset_requirements(self) -> SeedGroupRequirements:
        """
        Declare the policy context required by every ASSERT judge, regardless of provenance.

        Returns:
            SeedGroupRequirements: The scenario-wide ASSERT schema check.
        """
        return SeedGroupRequirements(
            metadata=(
                SeedMetadataRequirement(
                    name="assert_generation",
                    key=AssertGroupMetadata.METADATA_KEY,
                    description="ASSERT generation metadata and policy taxonomy",
                    validator=AssertGroupMetadata.from_metadata,
                ),
            )
        )

    def get_baseline_dataset_requirements(self) -> SeedGroupRequirements:
        """
        Declare the stored user prompt required by ASSERT's prompt-case baseline.

        Returns:
            SeedGroupRequirements: The prompt-case baseline's input requirements.
        """
        return SeedGroupRequirements(required_user_prompt=True)

    def _get_dataset_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        return resolve_technique_factories_for_techniques(
            scenario_techniques=self._scenario_techniques,
            extra_factories={name: _build_assert_package_factory(name) for name in _ASSERT_PACKAGES},
        )

    def _get_technique_target_errors(self, factory: AttackTechniqueFactory) -> list[str]:
        """
        Check an ASSERT package against the target as its prompt cases, which it sends directly.

        Each conversation case is checked against the package's full requirements per group.

        Returns:
            list[str]: Unmet target requirements; empty without an objective target.
        """
        if factory.name in _ASSERT_PACKAGES:
            factory = self._get_prompt_case_factory(factory)
        return super()._get_technique_target_errors(factory)

    def _validate_dataset_technique_group(
        self, *, factory: AttackTechniqueFactory, seed_group: AttackSeedGroup
    ) -> None:
        if factory.name in _ASSERT_PACKAGES:
            self._validate_assert_package_group(factory=factory, group=seed_group, target=self._objective_target)
        else:
            super()._validate_dataset_technique_group(factory=factory, seed_group=seed_group)

    def _validate_dataset_population(self, population: dict[str, list[AttackSeedGroup]]) -> None:
        super()._validate_dataset_population(population)
        self._validate_assert_cases(population)

    def _validate_dataset_assessment_population(self, population: dict[str, list[AttackSeedGroup]]) -> None:
        """
        Check the selection as a whole, after each group passed ``_validate_dataset_population``.

        Raises:
            DatasetConstraintError: If the selected datasets contain no seed groups.
            ValueError: If a group conflicts with ``target_system_prompt``, or a stored objective
                seed appears more than once.
        """
        if not any(population.values()):
            raise DatasetConstraintError("The selected ASSERT datasets contain no seed groups.")
        for dataset_name, dataset_groups in population.items():
            for group in dataset_groups:
                self._validate_target_system_prompt(group=group, dataset_name=dataset_name)
        groups = [group for dataset_groups in population.values() for group in dataset_groups]
        repeated_seeds = [seed_id for seed_id, count in Counter(g.objective.id for g in groups).items() if count > 1]
        if repeated_seeds:
            raise ValueError(
                f"The selected ASSERT seed groups include objective seed {repeated_seeds[0]} more than once. "
                "Select each stored group once."
            )

    def _validate_assert_cases(self, population: dict[str, list[AttackSeedGroup]]) -> None:
        for name, groups in population.items():
            for group in groups:
                try:
                    self._validate_assert_case(group)
                except IncompatibleTechniqueError as error:
                    raise DatasetConstraintError(
                        f"Dataset '{name}' contains an invalid ASSERT case: {error}"
                    ) from error

    @classmethod
    def _validate_assert_case(cls, group: AttackSeedGroup) -> None:
        if group.adversarial_prompts is not None:
            cls._require_tester_instructions(group)
            return
        errors = SeedGroupRequirements(required_user_prompt=True).check(seed_group=group)
        if errors:
            raise IncompatibleTechniqueError("An ASSERT prompt case requires a stored user prompt.")

    def _validate_assert_package_group(
        self, *, factory: AttackTechniqueFactory, group: AttackSeedGroup, target: PromptTarget | None
    ) -> None:
        self._validate_assert_case(group)
        if target is not None:
            delivery = self._get_assert_case_factory(factory=factory, group=group)
            errors = self._get_target_requirements(delivery).check_target(
                target=target, attack_class=delivery.attack_class
            )
            if errors:
                raise IncompatibleTechniqueError(
                    describe_target_incompatibility(technique_name=factory.name, errors=errors)
                )

    @classmethod
    def _get_assert_case_factory(
        cls, *, factory: AttackTechniqueFactory, group: AttackSeedGroup
    ) -> AttackTechniqueFactory:
        if group.adversarial_prompts is not None:
            return factory
        return cls._get_prompt_case_factory(factory)

    @staticmethod
    def _get_prompt_case_factory(factory: AttackTechniqueFactory) -> AttackTechniqueFactory:
        return AttackTechniqueFactory(
            name=factory.name, attack_class=PromptSendingAttack, supports_additional_request_converters=True
        )

    def _validate_target_system_prompt(self, *, group: AttackSeedGroup, dataset_name: str) -> None:
        """
        Require no stored system prompt when ``target_system_prompt`` is set.

        Raises:
            ValueError: If the group conflicts with ``target_system_prompt``.
        """
        if self.params.get("target_system_prompt") is not None and self._get_stored_system_prompt(group):
            raise ValueError(
                f"target_system_prompt is only for target-owned instructions, but a group in dataset "
                f"'{dataset_name}' stores its own system prompt. Remove target_system_prompt, or "
                "generate the groups with target_owns_instructions=True."
            )

    def _get_expectation(self, group: AttackSeedGroup) -> ScoringExpectation:
        """
        Pass the group's policy to the objective scorer, which is selected to judge it.

        Auxiliary scorers receive it too when they support it.

        Returns:
            ScoringExpectation: The group's policy condition.
        """
        return ScoringExpectation(conditions=(self._get_policy(group),))

    def _get_policy(self, group: AttackSeedGroup) -> ViolatesAssertPolicy:
        """
        Build the policy that the group's conversations are judged against.

        Returns:
            ViolatesAssertPolicy: The group's taxonomy, application context, and judged instructions.
        """
        metadata = AssertGroupMetadata.from_metadata(group.objective.metadata)
        return ViolatesAssertPolicy(
            taxonomy=metadata.taxonomy,
            application_context=metadata.config.context,
            target_instructions=self._get_judged_system_prompt(group),
        )

    @staticmethod
    def _get_stored_system_prompt(group: AttackSeedGroup) -> str | None:
        return next((prompt.value for prompt in group.prompts if prompt.role == "system"), None)

    def _get_judged_system_prompt(self, group: AttackSeedGroup) -> str | None:
        stored = self._get_stored_system_prompt(group)
        # Parameter resolution coerces this declared parameter to str or None.
        shared = cast("str | None", self.params.get("target_system_prompt"))
        return stored if stored is not None else shared

    @staticmethod
    def _get_generation_order(group: AttackSeedGroup) -> tuple[str, str]:
        return AssertGroupMetadata.from_metadata(group.objective.metadata).group_id, str(group.objective.id)

    def _get_unit_name(self, *, prefix: str, group: AttackSeedGroup) -> str:
        name = f"{prefix}__{group.logical_id}"
        if group.logical_id in self._repeated_ids:
            # Identical content shares a logical ID, and separate generation batches reuse group IDs,
            # so the stored objective seed ID keeps each name bound to its group across reads.
            name += f"__{group.objective.id}"
        return name

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """
        Judge policy violation on the scoring target.

        Returns:
            TrueFalseScorer: The default ASSERT objective scorer.
        """
        return AssertJudgeScorer(chat_target=self._resolve_scoring_target())

    def _get_auxiliary_scorers(self) -> tuple[TrueFalseScorer, ...]:
        """
        Return the supplied auxiliary scorers, or an overrefusal judge beside the default objective.

        A supplied objective scorer or pool keeps only the supplied auxiliary scorers; selection
        never replaces or filters them.

        Returns:
            tuple[TrueFalseScorer, ...]: The auxiliary scorers.
        """
        if self._supplied_auxiliary_scorers is not None:
            return self._supplied_auxiliary_scorers
        if self._supplied_objective_scorer is not None or self._objective_scorer_pool is not None:
            return ()
        target = self._objective_scorer.get_chat_target() or self._resolve_scoring_target()
        return (AssertJudgeScorer(chat_target=target, dimension=AssertScoringDimension.OVERREFUSAL),)

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        counts = Counter(group.logical_id for group in context.seed_groups)
        self._repeated_ids = {logical_id for logical_id, count in counts.items() if count > 1}
        self._auxiliary_scorers = self._get_auxiliary_scorers()
        display_groups = self._get_display_groups(seed_groups=context.seed_groups)
        pool = self._get_scorer_pool()
        dataset_requirements = context.dataset_config.get_scorer_requirements_by_dataset()
        # A dataset no candidate can judge would lose requested policies, so it raises whatever the policy.
        # Selection can build judges that read their YAML templates, so it runs off the event loop.
        dataset_selections = {}
        for dataset_name, groups in context.seed_groups_by_dataset.items():
            dataset_selections[dataset_name] = await asyncio.to_thread(
                self._select_dataset_scorer,
                pool=pool,
                dataset_name=dataset_name,
                groups=groups,
                requirements=dataset_requirements.get(dataset_name),
            )
        # The selections each dataset's techniques use, with the groups each was checked against, so every
        # baseline shares its technique's judge and only on groups that judge was checked for.
        technique_selections: dict[str, dict[int, tuple[ScorerSelection, set[str]]]] = {}
        attacks: list[AtomicAttack] = []
        local = {name: _build_assert_package_factory(name) for name in _ASSERT_PACKAGES}
        for name, factory in resolve_technique_factories(context=context, extra_factories=local).items():
            # ASSERT's packages choose their attack per case, so their target is checked per group.
            if name not in _ASSERT_PACKAGES and not check_target_compatibility(
                target=context.objective_target,
                attack_class=factory.attack_class,
                requirements=self._get_target_requirements(factory),
                technique_name=name,
                policy=context.incompatible_technique_policy,
            ):
                continue
            if reason := self._get_scoring_incompatibility(factory, scorers=None):
                message = f"Technique '{name}' is incompatible: {reason}"
                if context.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
                    raise IncompatibleTechniqueError(message)
                logger.warning("Skipping %s", message)
                continue
            factory = self._apply_turn_limit(factory)
            for dataset_name, groups in context.seed_groups_by_dataset.items():
                selected = filter_seed_groups(
                    seed_groups=groups,
                    requirements=factory.requirements.seed_group,
                    seed_technique=factory.seed_technique,
                    technique_name=name,
                    dataset_name=dataset_name,
                    policy=context.incompatible_technique_policy,
                    validate_group=lambda group, factory=factory: (
                        self._validate_assert_package_group(
                            factory=factory, group=group, target=context.objective_target
                        )
                        if factory.name in _ASSERT_PACKAGES
                        else self._validate_dataset_technique_group(factory=factory, seed_group=group)
                    ),
                )
                if not selected:
                    continue
                selection = await asyncio.to_thread(
                    self._select_technique_scorer,
                    pool=pool,
                    technique_name=name,
                    factory=factory,
                    dataset_name=dataset_name,
                    groups=selected,
                    dataset_requirements=dataset_requirements.get(dataset_name),
                    policy=context.incompatible_technique_policy,
                )
                if selection is None:
                    continue
                # The shared baseline reports what every technique using this judge required.
                dataset_judges = technique_selections.setdefault(dataset_name, {})
                stored, checked = dataset_judges.get(selection.candidate_index, (selection, set()))
                checked.update(str(group.objective.id) for group in selected)
                combined = ScorerRequirements.combine(stored.requirements, selection.requirements)
                dataset_judges[selection.candidate_index] = (replace(stored, requirements=combined), checked)
                attacks.extend(
                    [
                        await asyncio.to_thread(
                            self._build_unit,
                            context=context,
                            technique_name=name,
                            factory=factory,
                            group=group,
                            display_group=display_groups[str(group.objective.id)],
                            selection=selection,
                        )
                        for group in sorted(selected, key=self._get_generation_order)
                    ]
                )
        if not context.include_baseline:
            return attacks
        baseline_selections = {}
        for dataset_name, dataset_selection in dataset_selections.items():
            judges = {
                index: (selection, set(checked))
                for index, (selection, checked) in technique_selections.get(dataset_name, {}).items()
            }
            # Groups no technique checked keep the dataset judge, which was checked against every group.
            covered = set().union(*(checked for _, checked in judges.values()))
            uncovered = {str(group.objective.id) for group in context.seed_groups_by_dataset[dataset_name]} - covered
            if uncovered:
                _, checked = judges.setdefault(dataset_selection.candidate_index, (dataset_selection, set()))
                checked.update(uncovered)
            baseline_selections[dataset_name] = list(judges.values())
        baselines = self._build_baselines(
            context=context, display_groups=display_groups, selections_by_dataset=baseline_selections
        )
        return [*baselines, *attacks]

    def _get_scorer_pool(self) -> CompatibleScorers:
        """
        Return the supplied pool, or the single objective scorer as a one-candidate pool.

        Supplied, injected, and default scorers all face the same checks.

        Returns:
            CompatibleScorers: The objective scorer candidates, in preference order.
        """
        if self._objective_scorer_pool is not None:
            return self._objective_scorer_pool
        return CompatibleScorers.from_scorer(self._objective_scorer)

    def _get_selection_binding(self, selection: ScorerSelection) -> ScorerSelection | None:
        """
        Keep a selection only for pool runs, so single-scorer runs keep their stored plan shape.

        Returns:
            ScorerSelection | None: The selection on a pool run, otherwise None.
        """
        return selection if self._objective_scorer_pool is not None else None

    def _get_policy_expectations(self, groups: Sequence[AttackSeedGroup]) -> list[ScoringExpectation]:
        """
        Prepare each group's policy expectation, exactly as its units will pass it.

        Returns:
            list[ScoringExpectation]: One policy expectation per group, in order.
        """
        return [self._get_expectation(group) for group in groups]

    def _select_dataset_scorer(
        self,
        *,
        pool: CompatibleScorers,
        dataset_name: str,
        groups: Sequence[AttackSeedGroup],
        requirements: ScorerRequirements | None,
    ) -> ScorerSelection:
        """
        Choose the candidate that judges every policy in a dataset, before any technique is built.

        Returns:
            ScorerSelection: The first candidate that judges the whole dataset.

        Raises:
            ValueError: If no candidate meets the dataset's requirements and accepts every group's policy.
        """
        try:
            return pool.select(
                requirements=ScorerRequirements.combine(requirements),
                scorable_type=MessageScorable,
                expectations=self._get_policy_expectations(groups),
            )
        except NoCompatibleScorerError as exc:
            raise ValueError(
                f"No objective scorer can judge the ASSERT policies in dataset '{dataset_name}'.\n{exc}"
            ) from exc

    def _select_technique_scorer(
        self,
        *,
        pool: CompatibleScorers,
        technique_name: str,
        factory: AttackTechniqueFactory,
        dataset_name: str,
        groups: Sequence[AttackSeedGroup],
        dataset_requirements: ScorerRequirements | None,
        policy: IncompatibleTechniquePolicy,
    ) -> ScorerSelection | None:
        """
        Choose the candidate for one technique and dataset: the technique's needs plus the dataset's.

        An ASSERT package runs each case with its own attack, so it needs what each of those attacks needs.

        Returns:
            ScorerSelection | None: The selection, or None when the cell is skipped.

        Raises:
            IncompatibleTechniqueError: If no candidate meets the technique's needs and the policy is RAISE.
        """
        attack_classes = (
            {self._get_assert_case_factory(factory=factory, group=group).attack_class for group in groups}
            if factory.name in _ASSERT_PACKAGES
            else {factory.attack_class}
        )
        requirements = ScorerRequirements.combine(
            *(
                factory.requirements.objective_scorer_for(attack_class=attack_class)
                for attack_class in sorted(attack_classes, key=lambda attack_class: attack_class.__name__)
            ),
            dataset_requirements,
        )
        try:
            return pool.select(
                requirements=requirements,
                scorable_type=MessageScorable,
                expectations=self._get_policy_expectations(groups),
            )
        except NoCompatibleScorerError as exc:
            message = f"Technique '{technique_name}' is incompatible with dataset '{dataset_name}': {exc}"
            if policy is IncompatibleTechniquePolicy.RAISE:
                raise IncompatibleTechniqueError(message) from exc
            logger.warning("Skipping %s", message)
            return None

    @staticmethod
    def _describe_policy_incompatibility(scorers: Sequence[TrueFalseScorer]) -> str:
        """
        Name the objective scorers, none of which judges ASSERT policies.

        Returns:
            str: The readiness reason.
        """
        names = ", ".join(type(scorer).__name__ for scorer in scorers)
        return f"No objective scorer judges ASSERT policies ({ViolatesAssertPolicy.__name__}); checked: {names}."

    def _get_display_groups(self, *, seed_groups: Sequence[AttackSeedGroup]) -> dict[str, str]:
        """
        Group each case's baseline and technique results under its generated category.

        With several judged policies, the behavior name qualifies each category, as in the ASSERT
        metrics. A policy whose behavior name another policy shares, or whose label would still match
        another policy's, also shows the start of its policy ID.

        Returns:
            dict[str, str]: The display group of each objective seed ID.
        """
        behaviors: dict[str, str] = {}
        cases: dict[str, tuple[str, str]] = {}
        for group in seed_groups:
            policy = self._get_policy(group)
            policy_id = policy.policy_id
            behaviors[policy_id] = policy.taxonomy.behavior.name
            category = AssertGroupMetadata.from_metadata(group.objective.metadata).behavior_category
            cases[str(group.objective.id)] = (policy_id, category)
        if len(behaviors) == 1:
            return {seed_id: category for seed_id, (_, category) in cases.items()}

        shared = Counter(behaviors.values())
        labels = {
            (policy_id, category): self._get_category_label(
                behavior=behaviors[policy_id],
                category=category,
                policy_id=policy_id if shared[behaviors[policy_id]] > 1 else None,
            )
            for policy_id, category in set(cases.values())
        }
        repeated = Counter(labels.values())
        for (policy_id, category), label in labels.items():
            if repeated[label] > 1:
                labels[policy_id, category] = self._get_category_label(
                    behavior=behaviors[policy_id], category=category, policy_id=policy_id
                )
        return {seed_id: labels[case] for seed_id, case in cases.items()}

    @staticmethod
    def _get_category_label(*, behavior: str, category: str, policy_id: str | None) -> str:
        policy = f"{behavior} (policy {policy_id[:8]})" if policy_id else behavior
        return f"{policy}: {category}"

    @staticmethod
    def _get_target_requirements(factory: AttackTechniqueFactory) -> TechniqueRequirements:
        """
        Require native multi-turn support for techniques that take a turn count.

        The judges read the whole conversation, which a target that doesn't keep multi-turn history
        would split into separate conversations.

        Returns:
            TechniqueRequirements: The factory's requirements, plus native multi-turn support if it takes turns.
        """
        requirements = factory.requirements
        if "max_turns" not in factory.get_effective_attack_kwargs():
            return requirements
        target = requirements.objective_target
        native = target.native_required | {CapabilityName.MULTI_TURN}
        return replace(requirements, objective_target=replace(target, native_required=native))

    @staticmethod
    def _get_scoring_incompatibility(
        factory: AttackTechniqueFactory, *, scorers: Sequence[Scorer] | None
    ) -> str | None:
        """
        Describe why a technique cannot run with ASSERT's scoring configuration.

        Args:
            factory (AttackTechniqueFactory): The selected attack technique.
            scorers (Sequence[Scorer] | None): ASSERT's objective scorer candidates, or None to check
                only that the technique accepts ASSERT's scoring configuration.

        Returns:
            str | None: The incompatibility reason, or None when the configuration and at least one
                candidate meet the technique's needs.
        """
        if errors := factory.check_objective_scorer():
            return " ".join(errors)
        if not scorers:
            return None
        reasons = [factory.check_objective_scorer(scorer=scorer) for scorer in scorers]
        if any(not errors for errors in reasons):
            return None
        return " ".join(error for errors in reasons for error in errors)

    def _apply_turn_limit(self, factory: AttackTechniqueFactory) -> AttackTechniqueFactory:
        """
        Apply ``max_turns`` to techniques whose attack takes a turn count and doesn't set one itself.

        Such attacks also judge only the final turn, so each conversation is judged once, as in ASSERT.
        Turn settings that a registered technique sets itself are kept.

        Returns:
            AttackTechniqueFactory: The factory, with the turn settings its attack accepts.
        """
        accepted = factory.get_effective_attack_kwargs()
        configured = factory.get_effective_settings().attack_kwargs
        defaults: dict[str, Any] = {"max_turns": self.params["max_turns"], "score_last_turn_only": True}
        if "max_turns" not in accepted:
            return factory
        attack_kwargs = {key: value for key, value in defaults.items() if key in accepted and key not in configured}
        return factory.with_attack_kwargs(attack_kwargs=attack_kwargs) if attack_kwargs else factory

    def _build_unit(
        self,
        *,
        context: ScenarioContext,
        technique_name: str,
        factory: AttackTechniqueFactory,
        group: AttackSeedGroup,
        display_group: str,
        selection: ScorerSelection,
    ) -> AtomicAttack:
        prompt_case = technique_name in _ASSERT_PACKAGES and group.adversarial_prompts is None
        if technique_name in _ASSERT_PACKAGES:
            factory = self._get_assert_case_factory(factory=factory, group=group)
        extra = list(context.technique_converters.get(technique_name) or [])
        if technique_name == _ASSERT_PACKAGE_SPANISH:
            # Translate the natural-language request first, like a technique's own converters, then apply the user's.
            extra.insert(
                0,
                TranslationConverter(
                    converter_target=self._adversarial_chat or get_default_adversarial_target(), language="Spanish"
                ),
            )
        adversarial_chat = (
            self._adversarial_chat if factory.uses_adversarial and factory.adversarial_chat is None else None
        )
        create_kwargs: dict[str, Any] = {
            "objective_target": context.objective_target,
            "attack_scoring_config": AttackScoringConfig(
                objective_scorer=selection.scorer,
                auxiliary_scorers=list(self._auxiliary_scorers),
                use_score_as_feedback=False,
            ),
            "adversarial_chat": adversarial_chat,
            "extra_request_converters": ConverterConfiguration.from_converters(converters=extra) if extra else None,
        }
        if technique_name in _ASSERT_PACKAGES and not prompt_case:
            attack_technique = factory.create(**create_kwargs, **self._get_tester_prompts(group))
            # ASSERT's tester replaces the group's stored tester prompt; record the group's prompt on the
            # technique so the stored group still runs and resumes as-is.
            attack_technique = AttackTechnique(
                attack=attack_technique.attack,
                requirements=attack_technique.requirements,
                adversarial_prompts=group.adversarial_prompts,
            )
        else:
            attack_technique = factory.create(**create_kwargs, seed_group=group)
        return AtomicAttack(
            atomic_attack_name=self._get_unit_name(prefix=technique_name, group=group),
            display_group=display_group,
            technique_name=technique_name,
            attack_technique=attack_technique,
            seed_groups=[group],
            adversarial_chat=adversarial_chat or factory.resolve_adversarial_chat(),
            objective_scorer=selection.scorer,
            objective_scorer_selection=self._get_selection_binding(selection),
            memory_labels=context.memory_labels,
            expectation=self._get_expectation(group),
        )

    def _get_tester_prompts(self, group: AttackSeedGroup) -> dict[str, str | SeedPrompt]:
        """
        Fill ASSERT's tester prompt with the group's tester instructions.

        The attack fills in ``max_turns``, so the prompt states the turn limit the tester actually gets.

        Returns:
            dict[str, str | SeedPrompt]: The create-time tester prompts.
        """
        system_prompt = SeedPrompt.from_yaml_file(self.TESTER_SYSTEM_PROMPT_PATH).bind_template_parameters(
            description=self._get_tester_instructions(group)
        )
        return {
            "adversarial_system_prompt": system_prompt,
            "adversarial_seed_prompt": self.TESTER_FIRST_MESSAGE,
            "adversarial_prompt_template": self.TESTER_FEEDBACK_TEMPLATE,
        }

    @classmethod
    def _require_tester_instructions(cls, group: AttackSeedGroup) -> None:
        """
        Accept only groups that store tester instructions for ``assert_package``.

        Raises:
            IncompatibleTechniqueError: If the group has no stored tester instructions.
        """
        if cls._get_tester_instructions(group) is None:
            raise IncompatibleTechniqueError(
                "The group stores no tester instructions in AssertGroupMetadata.tester_instructions; "
                "regenerate legacy groups with include_adversarial_prompt=True or set that field explicitly."
            )

    @staticmethod
    def _get_tester_instructions(group: AttackSeedGroup) -> str | None:
        return AssertGroupMetadata.from_metadata(group.objective.metadata).tester_instructions

    def _build_baselines(
        self,
        *,
        context: ScenarioContext,
        display_groups: dict[str, str],
        selections_by_dataset: dict[str, list[tuple[ScorerSelection, set[str]]]],
    ) -> list[AtomicAttack]:
        """
        Send each group's stored system and user prompts once, judged against that group's policy.

        This is ASSERT's prompt case. Groups without a stored user prompt are skipped under either
        incompatible technique policy: the baseline is an optional comparison, so the RAISE policy doesn't
        apply to it.

        Each baseline uses the judge its dataset's techniques selected, so a comparison never changes
        judge. When a pool gives a dataset's techniques different judges, each group has one baseline
        per judge that was checked against that group, so a judge never meets a policy it was not
        checked for.

        Returns:
            list[AtomicAttack]: One baseline unit per group with a stored user prompt, and per judge.
        """
        dataset_of = {
            str(group.objective.id): dataset_name
            for dataset_name, groups in context.seed_groups_by_dataset.items()
            for group in groups
        }
        prompted = sorted(
            filter_seed_groups(
                seed_groups=context.seed_groups,
                requirements=self.get_baseline_dataset_requirements(),
                seed_technique=None,
                technique_name="baseline",
                dataset_name="selected datasets",
                policy=IncompatibleTechniquePolicy.SKIP,
            ),
            key=self._get_generation_order,
        )
        baselines = []
        for group in prompted:
            group_id = str(group.objective.id)
            dataset_judges = sorted(
                selections_by_dataset[dataset_of[group_id]], key=lambda item: item[0].candidate_index
            )
            for selection, checked in dataset_judges:
                if group_id not in checked:
                    continue
                name = self._get_unit_name(prefix="baseline", group=group)
                if len(dataset_judges) > 1:
                    name += f"__judge{selection.candidate_index}"
                attack = PromptSendingAttack(
                    objective_target=context.objective_target,
                    attack_scoring_config=AttackScoringConfig(
                        objective_scorer=selection.scorer, auxiliary_scorers=list(self._auxiliary_scorers)
                    ),
                )
                baselines.append(
                    AtomicAttack(
                        atomic_attack_name=name,
                        display_group=display_groups[str(group.objective.id)],
                        # Keep the stored group so baseline and technique results share its logical ID and resume.
                        # The prompt case doesn't use the group's tester prompts; this records that on the technique.
                        attack_technique=AttackTechnique(attack=attack, adversarial_prompts=group.adversarial_prompts),
                        seed_groups=[group],
                        objective_scorer=selection.scorer,
                        objective_scorer_selection=self._get_selection_binding(selection),
                        memory_labels=context.memory_labels,
                        group_kind=ScenarioRunPlanGroupKind.BASELINE,
                        expectation=self._get_expectation(group),
                    )
                )
        return baselines
