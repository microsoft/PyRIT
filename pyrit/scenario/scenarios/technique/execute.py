# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Execute one catalog technique against one objective, with optional stored history."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar, cast

from pyrit.common import REQUIRED_VALUE, apply_defaults
from pyrit.executor.attack import (
    AttackScoringConfig,
    SequenceCompletionPolicy,
    SequentialAttack,
)
from pyrit.executor.attack.component import get_prepended_turn_count
from pyrit.models import (
    AttackSeedGroup,
    DatasetSelectionMode,
    Parameter,
    ScenarioDatasetOptions,
    ScenarioRunSizeComponent,
    ScenarioRunSizeEstimate,
    SeedObjective,
    SeedPrompt,
    config_hash,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    Scenario,
)
from pyrit.scenario.core.matrix_atomic_attack_builder import (
    build_baseline_atomic_attack,
    resolve_technique_factories,
)
from pyrit.scenario.core.technique_requirements import (
    IncompatibleTechniqueError,
    check_target_compatibility,
    filter_seed_groups,
    prepare_seed_group,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.scenario.core.technique_selector import ResolvedTechnique
    from pyrit.score import TrueFalseScorer


#: What the run's one seed group is saved under. It comes from no dataset.
_DATASET_NAME = "objective"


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

    VERSION: int = 1
    EXACT_SELECTION_UNSUPPORTED_REASON = "Execute runs one free-text objective, not a list of seed groups."
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Disabled
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(
        mode=DatasetSelectionMode.FIXED, total_limit=False, supports_overrides=False
    )
    #: The run makes its one seed group from its objective, prompt and stored conversation.
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset({"seed_groups"})
    MAX_CONCRETE_TECHNIQUES: ClassVar[int | None] = 1
    LOCAL_TECHNIQUE_HASH_KEY: ClassVar[str] = "local_technique_configuration_hash"

    @apply_defaults
    def __init__(
        self, *, objective_scorer: TrueFalseScorer | None = None, scenario_result_id: str | None = None
    ) -> None:
        """Initialize the scenario with an optional scorer and resume ID."""
        super().__init__(
            version=self.VERSION,
            technique_class=_build_execute_technique(),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def get_default_seed_groups(self) -> list[AttackSeedGroup]:
        """
        Return the run's one seed group. ``_prepare_seed_groups_async`` adds its conversation and prompt.

        Returns:
            list[AttackSeedGroup]: The seed group. Its objective is empty until the run has one.
        """
        objective = SeedObjective(
            value=self.params.get("objective") or "", harm_categories=self.params["harm_categories"]
        )
        return [AttackSeedGroup(seeds=[objective])]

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
            or len(self.settings.techniques) != 1
            or factory.name != self.settings.techniques[0].value
        ):
            raise ValueError("The local technique factory must match the one selected concrete technique")

    def _estimate_run_size(self, *, seed_group_count: int) -> ScenarioRunSizeEstimate:
        components = [ScenarioRunSizeComponent(label="Selected technique", count=1)]
        if self.settings.include_baseline:
            components.append(ScenarioRunSizeComponent(label="Baseline", count=1, is_baseline=True))
        attempts = self.params["retries_on_objective_failure"] + 1
        return ScenarioRunSizeEstimate(
            total_attack_count=len(components),
            components=components,
            note=f"One objective. Up to {attempts} technique attempt(s) run inside one unit; baseline is not retried.",
        )

    async def _prepare_seed_groups_async(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Add the stored conversation and the prompt to the objective.

        Returns:
            dict[str, list[AttackSeedGroup]]: The run's one seed group.

        Raises:
            ValueError: If the objective is blank.
        """
        [[seed_group]] = seed_groups_by_dataset.values()
        if not seed_group.objective.value.strip():
            raise ValueError("technique.execute requires a non-blank objective")
        prompts = await self._read_history_seeds_async()
        prompt = self.params.get("prompt")
        if prompt is not None:
            sequence = max((seed.sequence for seed in prompts), default=-1) + 1
            prompts.append(SeedPrompt(value=prompt, data_type="text", role="user", sequence=sequence))
        return {_DATASET_NAME: [AttackSeedGroup(seeds=[seed_group.objective, *prompts])]}

    def _get_technique_factories(self) -> Mapping[str, AttackTechniqueFactory]:
        factories = super()._get_technique_factories()
        local = cast("AttackTechniqueFactory | None", self.params.get("local_technique_factory"))
        return factories if local is None else {**factories, local.name: local}

    def _resolve_technique(self, name: str, *, factory: AttackTechniqueFactory) -> ResolvedTechnique:
        """
        Refuse a technique that can't send the separate prompt, or would drop the stored conversation.

        Returns:
            ResolvedTechnique: The technique as the scenario sends it.
        """
        technique = super()._resolve_technique(name, factory=self._with_history_converters(factory))

        def validate(seed_group: AttackSeedGroup) -> None:
            if self.params.get("prompt") is not None and not factory.supports_prompt:
                raise IncompatibleTechniqueError(f"Technique '{name}' cannot send a separate prompt")
            if (
                self.params.get("prepended_conversation_id") is not None
                and factory.requirements.seed_group.objective_only
            ):
                raise IncompatibleTechniqueError(
                    f"Technique '{name}' accepts only an objective, so it would drop the stored conversation"
                )
            technique.seed_group_validator(seed_group)

        return replace(technique, validate_seed_group=validate)

    def _with_history_converters(self, factory: AttackTechniqueFactory) -> AttackTechniqueFactory:
        # The run's setting covers the stored conversation. A technique's own history keeps the technique's setting.
        if self.params.get("prepended_conversation_id") is None:
            return factory
        return factory.with_prepended_history_converters(enabled=self.params["apply_converters_to_prepended_history"])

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

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        local = self.params.get("local_technique_factory")
        [(name, factory)] = resolve_technique_factories(context=context).items()
        if not check_target_compatibility(
            target=context.objective_target,
            attack_class=factory.attack_class,
            requirements=factory.requirements,
            technique_name=name,
            policy=context.incompatible_technique_policy,
        ):
            raise IncompatibleTechniqueError(f"Technique '{name}' is incompatible with the objective target")
        missing = factory.check_objective_scorer(scorer=context.objective_scorer)
        if missing:
            raise IncompatibleTechniqueError(
                f"Technique '{name}' is incompatible with the objective scorer:\n" + "\n".join(missing)
            )
        scoring_config = AttackScoringConfig(objective_scorer=context.objective_scorer)
        groups = await asyncio.to_thread(
            filter_seed_groups,
            seed_groups=context.seed_groups,
            requirements=factory.requirements.seed_group,
            seed_technique=factory.seed_technique,
            technique_name=name,
            dataset_name=_DATASET_NAME,
            policy=context.incompatible_technique_policy,
            validate_group=self._resolve_technique(name, factory=factory).seed_group_validator,
        )
        if not groups:
            raise IncompatibleTechniqueError(f"Technique '{name}' has no compatible seed group")
        prepared = prepare_seed_group(seed_group=groups[0], requirements=factory.requirements.seed_group)
        factory = factory.with_extra_turns(turns=get_prepended_turn_count(prepared.seed_group.prepended_conversation))
        factory = self._with_history_converters(factory)
        converters = context.technique_converters.get(name)
        technique = await asyncio.to_thread(
            factory.create,
            objective_target=context.objective_target,
            attack_scoring_config=scoring_config,
            seed_group=prepared.seed_group,
            extra_request_converters=(
                ConverterConfiguration.from_converters(converters=list(converters)) if converters else None
            ),
        )
        adversarial_chat = factory.resolve_adversarial_chat()
        if local is not None:
            chat_hash = adversarial_chat.get_identifier().hash if adversarial_chat is not None else None
            local_hash = config_hash(
                {"configuration": local.get_configuration_identity(), "simulation_target": chat_hash}
            )
            # A resumed run gets back the hash it saved.
            if context.run_metadata.setdefault(self.LOCAL_TECHNIQUE_HASH_KEY, local_hash) != local_hash:
                raise ValueError("The run-local technique does not match the saved configuration")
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
                objective_scorer=context.objective_scorer,
                memory_labels=context.memory_labels,
            )
        ]
        if context.include_baseline:
            attacks.insert(
                0,
                build_baseline_atomic_attack(
                    objective_target=context.objective_target,
                    objective_scorer=context.objective_scorer,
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
                objective_scorer=context.objective_scorer,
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
