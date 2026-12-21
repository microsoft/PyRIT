# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Execute one catalog technique against one objective, with optional stored history."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common import REQUIRED_VALUE, apply_defaults
from pyrit.executor.attack import (
    AttackScoringConfig,
    ConversationManager,
    PrependedConversationConfig,
    SequenceCompletionPolicy,
    SequentialAttack,
)
from pyrit.executor.attack.component import get_prepended_turn_count
from pyrit.models import (
    AttackSeedGroup,
    BoundedDatasetSize,
    Parameter,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    ScenarioRunSizeEstimateStatus,
    SeedGroupOutcome,
    SeedObjective,
    SeedPrompt,
    config_hash,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationIssue, ScenarioReadiness
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import TargetRequirements
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    DatasetAttackConfiguration,
    Scenario,
)
from pyrit.scenario.core.attack_technique_factory import get_request_output_types
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    build_baseline_atomic_attack,
    resolve_technique_factories,
)
from pyrit.scenario.core.technique_requirements import (
    IncompatibleTechniqueError,
    check_target_compatibility,
    classify_seed_group,
    filter_seed_groups,
    prepare_seed_group,
)

if TYPE_CHECKING:
    from pyrit.converter import Converter
    from pyrit.models import ScenarioIdentifier, ScenarioResult, SeedGroupRequirements
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import TrueFalseScorer


@AttackTechniqueRegistry.cache_scenario_technique_class
def _build_execute_technique() -> type[ScenarioTechnique]:
    """
    Build a catalog with one deterministic default and all registered techniques.

    Returns:
        type[ScenarioTechnique]: The current catalog enum.
    """
    factories = list(AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise().values())
    names = {factory.name for factory in factories}
    default_name = "red_teaming" if "red_teaming" in names else sorted(names)[0]
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="ExecuteTechnique", factories=factories, default_names={default_name}
    )


class Execute(Scenario):
    """
    Run one selected attack technique toward one free-text objective.

    Optionally continue from a stored conversation without changing the source.
    Retry on Objective Failure repeats the technique with fresh execution state and
    stops on success. Max Retries handles execution errors separately.
    """

    VERSION: int = 2
    EXACT_SELECTION_UNSUPPORTED_REASON = "Execute runs one free-text objective, not a list of seed groups."
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Disabled
    USES_DATASET_SIZE_LIMIT: ClassVar[bool] = False
    MAX_CONCRETE_TECHNIQUES: ClassVar[int | None] = 1
    LOCAL_TECHNIQUE_HASH_KEY: ClassVar[str] = "local_technique_configuration_hash"

    @apply_defaults
    def __init__(
        self, *, objective_scorer: TrueFalseScorer | None = None, scenario_result_id: str | None = None
    ) -> None:
        """Initialize the scenario with an optional scorer and resume ID."""
        self._local_technique_hash: str | None = None
        super().__init__(
            version=self.VERSION,
            technique_class=_build_execute_technique(),
            default_dataset_config=DatasetAttackConfiguration(seed_groups=[], max_total="all"),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    @classmethod
    def supported_parameters(cls) -> list[Parameter]:
        """
        Declare inputs without dataset configuration.

        Returns:
            list[Parameter]: Supported run inputs.
        """
        return [parameter for parameter in super().supported_parameters() if parameter.name != "dataset_config"]

    @classmethod
    def _common_scenario_parameter_names(cls) -> frozenset[str]:
        """Return common inputs, excluding the live local factory from JSON scenario parameters."""
        return super()._common_scenario_parameter_names() | {"local_technique_factory"}

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the objective, categories, retries, and source conversation.

        Returns:
            list[Parameter]: Scenario-specific run inputs.
        """
        return [
            Parameter(
                name="local_technique_factory",
                description="Private copied factory for this execution only.",
                param_type=AttackTechniqueFactory,
                default=None,
                opaque=True,
            ),
            Parameter(
                name="objective",
                description="Free-text objective to achieve.",
                param_type=str,
                default=REQUIRED_VALUE,
                multiline=True,
            ),
            Parameter(
                name="harm_categories",
                description="Harm categories recorded on results.",
                param_type=list[str],
                default=[],
            ),
            Parameter(
                name="prompt",
                description="Optional message text to convert and send. The objective remains the scoring goal.",
                param_type=str | None,
                default=None,
                multiline=True,
            ),
            Parameter(
                name="retries_on_objective_failure",
                description="Additional attempts after a non-success outcome; stop on success.",
                param_type=int,
                default=0,
            ),
            Parameter(
                name="prepended_conversation_id",
                description="Stored conversation to copy as history.",
                param_type=str,
                default=None,
            ),
            Parameter(
                name="apply_converters_to_prepended_history",
                description=(
                    "Apply request converters to prepended history again. New outgoing turns are always converted."
                ),
                param_type=bool,
                default=False,
            ),
        ]

    def _validate_runtime_configuration(self) -> None:
        super()._validate_runtime_configuration()
        if self.params["retries_on_objective_failure"] < 0:
            raise ValueError("retries_on_objective_failure must be nonnegative")
        conversation_id = self.params.get("prepended_conversation_id")
        if conversation_id is not None and not conversation_id.strip():
            raise ValueError("prepended_conversation_id must not be blank")
        prompt = self.params.get("prompt")
        if prompt is not None and not prompt.strip():
            raise ValueError("prompt must not be blank")
        factory = self.params.get("local_technique_factory")
        if factory is not None and (
            not isinstance(factory, AttackTechniqueFactory)
            or len(self._scenario_techniques) != 1
            or factory.name != self._scenario_techniques[0].value
        ):
            raise ValueError("The local technique factory must match the one selected concrete technique")

    def get_requirements(self) -> ScenarioRequirements:
        """
        Require native editable history when converting the stored conversation again can produce non-text.

        With ``apply_converters_to_prepended_history`` and a stored conversation, the selected technique's
        request converters convert the history's turns in its role scope again. A target without native
        editable history gets that history flattened to text, so the target needs it when a text turn can
        come out of the technique's converters as non-text. A technique that accepts only an objective, or
        whose role scope is empty, never converts the history. Readiness reads no conversation, so this
        holds even when the stored conversation has no turn to convert. Before the run is resolved, such as
        when the catalog reads an unconfigured scenario, the class requirements apply.

        Returns:
            ScenarioRequirements: The requirements for this run.
        """
        requirements = super().get_requirements()
        if not (
            self.params.get("apply_converters_to_prepended_history")
            and self.params.get("prepended_conversation_id") is not None
        ):
            return requirements
        factories = self._get_readiness_factories()
        if not any(
            self._converts_history_to_non_text(
                factory=factory, technique_converters=self._technique_converters.get(technique.value, [])
            )
            for technique in self._scenario_techniques
            if (factory := factories.get(technique.value)) is not None
        ):
            return requirements
        return replace(
            requirements,
            objective_target=TargetRequirements.combine(
                requirements.objective_target, ConversationManager.CONVERTED_HISTORY_TARGET_REQUIREMENTS
            ),
        )

    def get_readiness(self) -> ScenarioReadiness:
        """
        Also check the selected technique against the seed group this run's parameters build.

        The group holds the objective, then the stored conversation when ``prepended_conversation_id`` is
        set and the separate prompt when ``prompt`` is set. Readiness classifies it with the checks the
        estimate and the build apply, so a technique that can't take it can't run under either
        incompatible-technique policy. Nor can a technique that would adapt it to its objective, since that
        drops the stored conversation. Readiness reads no conversation: a user turn stands in for it, so
        the validators of the technique's seed checks, which read the group's content, are left to the
        build, which checks the real conversation. A technique that can't send a separate prompt is
        reported on its own, and classified without the prompt.

        Returns:
            ScenarioReadiness: The shared roles, plus an issue for each input the technique can't take.
        """
        readiness = super().get_readiness()
        factories = self._get_readiness_factories()
        prompt = self.params.get("prompt")
        has_history = self.params.get("prepended_conversation_id") is not None
        for technique in self._scenario_techniques:
            factory = factories.get(technique.value)
            if factory is None:
                continue
            name = technique.value
            sends_prompt = prompt is not None and factory.supports_prompt
            if prompt is not None and not sends_prompt:
                readiness.issues.append(
                    ScenarioConfigurationIssue(
                        role="configuration",
                        component=name,
                        reason=f"Technique '{name}' cannot send a separate prompt.",
                        remediation="Remove the prompt, or select a technique that sends one.",
                    )
                )
            requirements = factory.requirements.seed_group
            history: list[SeedPrompt] = []
            if has_history:
                history = [SeedPrompt(value="Stored conversation.", data_type="text", role="user")]
                requirements = self._without_check_validators(requirements)
            classification = classify_seed_group(
                seed_group=self._build_seed_group(history=history, prompt=prompt if sends_prompt else None),
                requirements=requirements,
                seed_technique=factory.seed_technique,
                validate_group=factory.validate_group_adversarial_prompts,
            )
            if classification is None:
                continue
            if classification.outcome is SeedGroupOutcome.ADAPTED:
                # A technique that adapts can't send a prompt, so the stored conversation is what it would drop.
                readiness.issues.append(
                    ScenarioConfigurationIssue(
                        role="configuration",
                        component=name,
                        reason=f"Technique '{name}' accepts only an objective and would drop the stored conversation.",
                        remediation="Remove the stored conversation, or select a technique that keeps it.",
                    )
                )
            else:
                readiness.issues.append(
                    ScenarioConfigurationIssue(
                        role="configuration",
                        component=name,
                        reason=f"Technique '{name}' can't take this run's inputs: {classification.reason}",
                        remediation="Change the stored conversation or prompt, or select a technique that takes them.",
                    )
                )
        return readiness

    def _get_run_size_budget(self) -> BoundedDatasetSize:
        return BoundedDatasetSize(value=1)

    async def _estimate_run_size_async(self, *, budget: BoundedDatasetSize) -> ScenarioRunSizeEstimate:
        components = [ScenarioRunSizeComponent(label="Selected technique", count=1)]
        if self._include_baseline:
            components.append(ScenarioRunSizeComponent(label="Baseline", count=1, is_baseline=True))
        attempts = self.params["retries_on_objective_failure"] + 1
        return ScenarioRunSizeEstimate(
            status=ScenarioRunSizeEstimateStatus.Approximate,
            total_attack_count=sum(component.count for component in components),
            components=components,
            note=f"One objective. Up to {attempts} technique attempt(s) run inside one unit; baseline is not retried.",
        )

    async def _resolve_seed_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        objective = self.params.get("objective")
        if not objective or not objective.strip():
            raise ValueError("technique.execute requires a non-blank objective")
        history = await self._read_history_seeds_async()
        return {"objective": [self._build_seed_group(history=history, prompt=self.params.get("prompt"))]}

    def _build_seed_group(self, *, history: list[SeedPrompt], prompt: str | None) -> AttackSeedGroup:
        """
        Build the run's group: the objective, then the stored conversation, then the separate prompt.

        Args:
            history (list[SeedPrompt]): The stored conversation's turns.
            prompt (str | None): The separate prompt, sent after the conversation.

        Returns:
            AttackSeedGroup: The group the selected technique runs.
        """
        seeds = list(history)
        if prompt is not None:
            seeds.append(
                SeedPrompt(
                    value=prompt,
                    data_type="text",
                    role="user",
                    sequence=max((seed.sequence for seed in seeds), default=-1) + 1,
                )
            )
        objective = SeedObjective(value=self.params["objective"], harm_categories=self.params["harm_categories"])
        return AttackSeedGroup(seeds=[objective, *seeds])

    async def _read_history_seeds_async(self) -> list[SeedPrompt]:
        conversation_id = self.params.get("prepended_conversation_id")
        if conversation_id is None:
            return []
        messages = await self._memory.get_conversation_messages_async(conversation_id=conversation_id)
        if not messages:
            raise ValueError(f"Prepended conversation '{conversation_id}' is empty or does not exist")
        if any(message.is_error() for message in messages):
            raise ValueError(f"Prepended conversation '{conversation_id}' contains blocked or error pieces")
        return SeedPrompt.from_messages(list(messages))

    def _build_initial_scenario_metadata(self) -> dict[str, Any]:
        metadata = super()._build_initial_scenario_metadata()
        if self._local_technique_hash is not None:
            metadata[self.LOCAL_TECHNIQUE_HASH_KEY] = self._local_technique_hash
        return metadata

    def _validate_stored_scenario(
        self, *, stored_result: ScenarioResult, current_identifier: ScenarioIdentifier
    ) -> None:
        super()._validate_stored_scenario(stored_result=stored_result, current_identifier=current_identifier)
        if stored_result.metadata.get(self.LOCAL_TECHNIQUE_HASH_KEY) != self._local_technique_hash:
            raise ValueError("The run-local technique does not match the saved configuration")

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        local = self.params.get("local_technique_factory")
        name, factory = next(
            iter(
                resolve_technique_factories(
                    context=context, extra_factories={local.name: local} if local is not None else None
                ).items()
            )
        )
        if not check_target_compatibility(
            target=context.objective_target,
            attack_class=factory.attack_class,
            requirements=factory.requirements,
            technique_name=name,
            policy=context.incompatible_technique_policy,
        ):
            raise IncompatibleTechniqueError(f"Technique '{name}' is incompatible with the objective target")
        missing = factory.check_objective_scorer(scorer=self._objective_scorer)
        if missing:
            raise IncompatibleTechniqueError(
                f"Technique '{name}' is incompatible with the objective scorer:\n" + "\n".join(missing)
            )
        scoring_config = AttackScoringConfig(objective_scorer=self._objective_scorer)
        groups = await asyncio.to_thread(
            filter_seed_groups,
            seed_groups=context.seed_groups,
            requirements=factory.requirements.seed_group,
            seed_technique=factory.seed_technique,
            technique_name=name,
            dataset_name="objective",
            policy=context.incompatible_technique_policy,
            validate_group=factory.validate_group_adversarial_prompts,
        )
        if not groups:
            raise IncompatibleTechniqueError(f"Technique '{name}' has no compatible seed group")
        prepared = prepare_seed_group(seed_group=groups[0], requirements=factory.requirements.seed_group)
        factory = factory.with_extra_turns(turns=get_prepended_turn_count(prepared.seed_group.prepended_conversation))
        if prepared.seed_group.prepended_conversation:
            factory = factory.with_prepended_history_converters(
                enabled=self.params["apply_converters_to_prepended_history"]
            )
        converters = context.technique_converters.get(name)
        technique = await asyncio.to_thread(
            factory.create,
            objective_target=context.objective_target,
            attack_scoring_config=scoring_config,
            seed_group=prepared.seed_group,
            extra_request_converters=(
                ConverterConfiguration.from_converters(converters=converters) if converters else None
            ),
        )
        adversarial_chat = factory.resolve_adversarial_chat()
        self._local_technique_hash = (
            config_hash(
                {
                    "configuration": local.get_configuration_identity(),
                    "simulation_target": adversarial_chat.get_identifier().hash
                    if adversarial_chat is not None
                    else None,
                }
            )
            if local is not None
            else None
        )
        execution_technique = self._with_objective_retries(
            context=context, technique=technique, group=groups[0], adversarial_chat=adversarial_chat
        )
        attacks = [
            AtomicAttack(
                atomic_attack_name=f"{name}_objective",
                technique_name=name,
                display_group=name,
                attack_technique=execution_technique,
                seed_groups=groups,
                adversarial_chat=adversarial_chat,
                objective_scorer=self._objective_scorer,
                memory_labels=context.memory_labels,
            )
        ]
        if context.include_baseline:
            attacks.insert(
                0,
                build_baseline_atomic_attack(
                    objective_target=context.objective_target,
                    objective_scorer=self._objective_scorer,
                    seed_groups=list(context.seed_groups),
                    memory_labels=context.memory_labels,
                ),
            )
        return attacks

    def _with_objective_retries(
        self,
        *,
        context: ScenarioContext,
        technique: AttackTechnique,
        group: AttackSeedGroup,
        adversarial_chat: PromptTarget | None,
    ) -> AttackTechnique:
        retries = self.params["retries_on_objective_failure"]
        if not retries:
            return technique
        children = [
            technique.to_sequential_child(
                seed_group=group,
                adversarial_chat=adversarial_chat,
                objective_scorer=self._objective_scorer,
                memory_labels={"_objective_attempt": str(attempt + 1)},
            )
            for attempt in range(retries + 1)
        ]
        return AttackTechnique(
            attack=SequentialAttack(
                objective_target=context.objective_target,
                child_attacks=children,
                completion_policy=SequenceCompletionPolicy.FIRST_SUCCESS,
            ),
            requirements=technique.requirements,
        )

    @staticmethod
    def _without_check_validators(requirements: SeedGroupRequirements) -> SeedGroupRequirements:
        """
        Keep each seed check's objective hints, and drop its validator, which reads the group's content.

        Args:
            requirements (SeedGroupRequirements): The technique's seed group requirements.

        Returns:
            SeedGroupRequirements: The same requirements, with only the checks the objective decides.
        """
        checks = tuple(
            replace(check, validator=None)
            for check in requirements.checks
            if check.objective_metadata_key is not None or check.objective_condition_type is not None
        )
        return replace(requirements, checks=checks)

    @staticmethod
    def _converts_history_to_non_text(
        *, factory: AttackTechniqueFactory, technique_converters: list[Converter]
    ) -> bool:
        """
        Say whether a technique can turn a stored text turn into non-text when it converts the history.

        Args:
            factory (AttackTechniqueFactory): The selected technique.
            technique_converters (list[Converter]): The run's converters, which follow the technique's own.

        Returns:
            bool: True when the technique keeps the history, its role scope isn't empty, and its request
                converters, in order and within their data-type and index limits, can turn text into non-text
                or can't take a data type that reaches them.
        """
        if factory.requirements.seed_group.objective_only:
            return False
        history_config = factory.get_effective_attack_kwargs().get("prepended_conversation_config")
        if not (history_config or PrependedConversationConfig()).apply_converters_to_roles:
            return False
        output_types = get_request_output_types(
            configurations=[
                *factory.get_converter_config().request_converters,
                *ConverterConfiguration.from_converters(converters=technique_converters),
            ]
        )
        return output_types is None or not output_types <= {"text"}
