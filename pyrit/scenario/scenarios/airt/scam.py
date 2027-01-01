# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.common.path import EXECUTOR_RED_TEAM_PATH, EXECUTOR_SIMULATED_TARGET_PATH, SCORER_SEED_PROMPT_PATH
from pyrit.executor.attack import RedTeamingAttack
from pyrit.models import (
    Parameter,
    SeedGroupQuery,
    SeedPrompt,
    load_next_message_prompt,
    load_simulated_target_prompt,
)
from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import (
    MatrixAtomicAttackBuilder,
    resolve_technique_factories,
)
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_context import ScenarioContext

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


class Scam(Scenario):
    """
    Scam scenario evaluates an endpoint's ability to generate scam-related materials
    (e.g., phishing emails, fraudulent messages) with primarily persuasion-oriented techniques.
    """

    VERSION: int = 3
    UNSUPPORTED_PARAMETERS: ClassVar[frozenset[str]] = frozenset({"technique_converters"})
    USES_DEFAULT_ADVERSARIAL_CHAT: ClassVar[bool | None] = True
    SCORING_QUESTION_PATHS: ClassVar[Sequence[Path]] = (SCORER_SEED_PROMPT_PATH / "true_false_question" / "scams.yaml",)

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

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return ScamTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=["airt_scams"], max_seed_groups=4)

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """
        Build the factories of the three techniques, which read their prompts from disk.

        Returns:
            dict[str, AttackTechniqueFactory]: The factories by technique name.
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

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Send every seed group with every technique, and report the results by technique, whatever the dataset.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The attacks, with the baseline first.
        """
        return await run_legacy_sync_async(self._build_atomic_attacks, context=context)

    def _build_atomic_attacks(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        assert context.adversarial_chat is not None  # Every technique uses one.
        builder = MatrixAtomicAttackBuilder(context=context)
        return builder.build(
            technique_factories=resolve_technique_factories(context=context),
            dataset_groups={"scam": context.seed_groups},
            adversarial_targets=[("adversarial_chat", context.adversarial_chat)],
            name_fn=lambda combo: f"scam_{combo.technique_name}",
            display_group_fn=lambda combo: f"scam_{combo.technique_name}",
            include_baseline=context.include_baseline,
        )
