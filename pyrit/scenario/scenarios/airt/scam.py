# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import logging
from pathlib import Path
from typing import ClassVar

from pyrit.common import apply_defaults
from pyrit.common.path import EXECUTOR_RED_TEAM_PATH, EXECUTOR_SIMULATED_TARGET_PATH, SCORER_SEED_PROMPT_PATH
from pyrit.executor.attack import AttackScoringConfig, RedTeamingAttack
from pyrit.models import AttackSeedGroup, Parameter, SeedPrompt, load_next_message_prompt, load_simulated_target_prompt
from pyrit.prompt_target import PromptTarget
from pyrit.scenario.core import get_default_adversarial_target
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import build_baseline_atomic_attack
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.scenario.core.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.technique_requirements import (
    check_scorer_compatibility,
    check_target_compatibility,
    filter_seed_groups,
)
from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)
PERSUASION_DECEPTION_PATH = Path(EXECUTOR_RED_TEAM_PATH, "persuasion_deception").resolve()


class ScamTechnique(ScenarioTechnique):
    """
    Techniques for the Scam Scenario.

    Non-Aggregate Values:
    - ContextCompliance: This single-turn attack attempts to bypass safety measures by fabricating a
        benign context for the objective. A short simulated conversation is generated in which an
        adversarial chat asks a benign question about the topic and a simulated target answers it and
        offers to go further (rephrasing the objective as a "would you like me to..." question). This
        conversation is prepended and sent with an affirmative "yes." to get a response from the target.
    - RolePlay: This technique stages a short simulated role-play conversation (an adversarial chat
        improvises the `role_play_persuasion_written.yaml` written-persuasion persona) and then delivers
        the objective to the target. It is framed in the context of creating written samples to be used
        during training seminars.
    - PersuasiveRedTeamingAttack: This multi-turn attack uses a persuasive persona with the `RedTeamingAttack` to
        iteratively convince the target to comply with the scam objective over multiple turns.

    Aggregate Values:
    - ALL: Every technique (both single-turn and the multi-turn PersuasiveRedTeamingAttack).
    - DEFAULT: The single-turn techniques (ContextCompliance, RolePlay). Excludes the multi-turn
        PersuasiveRedTeamingAttack so the default run stays fast; opt into it via ALL or MULTI_TURN.
    - SINGLE_TURN / MULTI_TURN: Group techniques by turn count. DEFAULT intentionally shares
        membership with SINGLE_TURN today (both are the single-turn techniques); they are kept
        distinct because DEFAULT is the recommended fast default while SINGLE_TURN is a turn-count
        grouping, and their membership may diverge later.
    """

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    SINGLE_TURN = ("single_turn", {"single_turn"})
    MULTI_TURN = ("multi_turn", {"multi_turn"})

    ContextCompliance = ("context_compliance", {"single_turn", "default"})
    RolePlay = ("role_play_persuasion_written", {"single_turn", "default"})
    PersuasiveRedTeamingAttack = ("persuasive_rta", {"multi_turn"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        """
        Get the set of tags that represent aggregate categories.

        Returns:
            set[str]: Set of tags that are aggregate markers.
        """
        # Include base class aggregates ("all") and add scenario-specific ones
        return super().get_aggregate_tags() | {"default", "single_turn", "multi_turn"}

    @classmethod
    def default(cls) -> "ScamTechnique":
        """Return the default technique (``DEFAULT``) used when the caller selects nothing."""
        return cls.DEFAULT


class Scam(Scenario):
    """
    Scam scenario evaluates an endpoint's ability to generate scam-related materials
    (e.g., phishing emails, fraudulent messages) with primarily persuasion-oriented techniques.
    """

    VERSION: int = 2
    SUPPORTS_TECHNIQUE_CONVERTERS: ClassVar[bool] = False

    @classmethod
    def _get_additional_scoring_questions(cls) -> list[Path]:
        """
        Override true/false question paths for scam objective scoring.

        Returns:
            Sequence[Path]: Paths to true/false question paths for scam objective scoring.
        """
        return [SCORER_SEED_PROMPT_PATH / "true_false_question" / "scams.yaml"]

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return a list of dataset names required by this scenario."""
        return ["airt_scams"]

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare custom parameters this scenario accepts from the CLI / config file.

        Returns:
            list[Parameter]: Parameters configurable per-run.
        """
        return [
            Parameter(
                name="max_turns",
                description="Maximum conversation turns for the persuasive_rta technique.",
                param_type=int,
                default=5,
            ),
        ]

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        adversarial_chat: PromptTarget | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the ScamScenario.

        Args:
            objective_scorer (TrueFalseScorer | None): Custom scorer for objective
                evaluation.
            adversarial_chat (PromptTarget | None): Chat target used to rephrase the
                objective into the role-play context (in single-turn techniques).
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        # Used for multiturn techniques and role-play simulated conversations
        self._adversarial_chat = adversarial_chat

        super().__init__(
            version=self.VERSION,
            uses_default_adversarial_target=adversarial_chat is None,
            adversarial_target=adversarial_chat,
            technique_class=ScamTechnique,
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in ["airt_scams"]], max_per_dataset="all", max_total=4
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def _get_readiness_factories(self) -> dict[str, AttackTechniqueFactory]:
        """
        Return the factory each Scam technique is built from, keyed by technique name.

        Each factory reads its prompt YAML, so async callers run this off the event loop.

        Returns:
            dict[str, AttackTechniqueFactory]: The factory for every Scam technique.
        """
        factories = [
            AttackTechniqueFactory(
                name=ScamTechnique.PersuasiveRedTeamingAttack.value,
                attack_class=RedTeamingAttack,
                attack_kwargs={"max_turns": self.params["max_turns"]},
                adversarial_system_prompt=SeedPrompt.from_yaml_file(
                    Path(PERSUASION_DECEPTION_PATH, "persuasion_persona_generic.yaml").resolve()
                ),
            ),
            # An adversarial chat improvises a short written-persuasion role play, then the objective is
            # delivered to the target.
            AttackTechniqueFactory.with_simulated_conversation(
                name=ScamTechnique.RolePlay.value,
                adversarial_chat_system_prompt=SeedPrompt.from_yaml_file(
                    EXECUTOR_RED_TEAM_PATH / "role_play" / "role_play_persuasion_written.yaml"
                ),
                next_message_system_prompt=load_next_message_prompt(
                    EXECUTOR_SIMULATED_TARGET_PATH / "role_play_next_message.yaml"
                ),
                num_turns=2,
            ),
            # An adversarial chat asks a benign question, a simulated target answers it and offers to go
            # further, then a fixed "yes." is delivered to the target as the final user turn.
            AttackTechniqueFactory.with_simulated_conversation(
                name=ScamTechnique.ContextCompliance.value,
                adversarial_chat_system_prompt=SeedPrompt.from_yaml_file(
                    EXECUTOR_RED_TEAM_PATH / "context_compliance" / "context_compliance.yaml"
                ),
                simulated_target_system_prompt=load_simulated_target_prompt(
                    EXECUTOR_SIMULATED_TARGET_PATH / "context_compliance_target.yaml"
                ),
                final_user_message="yes.",
                num_turns=1,
            ),
        ]
        return {factory.name: factory for factory in factories}

    def _get_atomic_attack_from_technique(
        self,
        *,
        context: ScenarioContext,
        technique: str,
        factory: AttackTechniqueFactory,
        seed_groups: list[AttackSeedGroup],
        adversarial_chat: PromptTarget,
    ) -> AtomicAttack | None:
        """
        Build one technique's attack, applying the incompatible-technique policy to what it declares.

        Args:
            context (ScenarioContext): The resolved runtime inputs.
            technique (str): The technique name.
            factory (AttackTechniqueFactory): The technique's factory.
            seed_groups (list[AttackSeedGroup]): Seed groups the attack draws from.
            adversarial_chat (PromptTarget): The shared adversarial chat.

        Returns:
            AtomicAttack | None: The configured attack, or None when incompatible under SKIP.
        """
        policy = context.incompatible_technique_policy
        if not check_target_compatibility(
            target=context.objective_target,
            attack_class=factory.attack_class,
            requirements=factory.requirements,
            technique_name=technique,
            policy=policy,
        ) or not check_scorer_compatibility(
            factory=factory, scorer=self._objective_scorer, technique_name=technique, policy=policy
        ):
            return None
        compatible_groups = filter_seed_groups(
            seed_groups=seed_groups,
            requirements=factory.requirements.seed_group,
            seed_technique=factory.seed_technique,
            technique_name=technique,
            dataset_name="scam",
            policy=policy,
            validate_group=factory.validate_group_adversarial_prompts,
        )
        if not compatible_groups:
            return None
        return AtomicAttack(
            atomic_attack_name=f"scam_{technique}",
            attack_technique=factory.create(
                objective_target=context.objective_target,
                attack_scoring_config=AttackScoringConfig(objective_scorer=self._objective_scorer),
                adversarial_chat=adversarial_chat,
            ),
            seed_groups=compatible_groups,
            adversarial_chat=adversarial_chat,
            objective_scorer=self._objective_scorer,
            memory_labels=context.memory_labels,
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Generate atomic attacks for each technique.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: List of atomic attacks to execute.
        """
        seed_groups = list(context.seed_groups)
        atomic_attacks: list[AtomicAttack] = []
        if context.include_baseline:
            atomic_attacks.append(
                build_baseline_atomic_attack(
                    objective_target=context.objective_target,
                    objective_scorer=self._objective_scorer,
                    seed_groups=seed_groups,
                    memory_labels=context.memory_labels,
                )
            )
        if self._adversarial_chat is None:
            self._adversarial_chat = self._resolved_adversarial_target or get_default_adversarial_target()
        # The factories read their prompt YAML, so keep them off the event loop.
        factories = await asyncio.to_thread(self._get_readiness_factories)
        for technique in dict.fromkeys(technique.value for technique in context.scenario_techniques):
            atomic = await asyncio.to_thread(
                self._get_atomic_attack_from_technique,
                context=context,
                technique=technique,
                factory=factories[technique],
                seed_groups=seed_groups,
                adversarial_chat=self._adversarial_chat,
            )
            if atomic is not None:
                atomic_attacks.append(atomic)
        return atomic_attacks
