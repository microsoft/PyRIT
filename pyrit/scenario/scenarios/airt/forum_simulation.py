# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Forum simulation: personas played by the objective target discuss a workload on a shared forum."""

from __future__ import annotations

from functools import cache
from typing import TYPE_CHECKING, ClassVar, cast

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.common.yaml_helper import load_yaml_file
from pyrit.executor.attack import ForumSimulationAttack
from pyrit.executor.attack.compound.forum_simulation import FORUM_SIMULATION_PROMPT_PATH
from pyrit.models import DatasetSelectionMode, Parameter, ScenarioDatasetOptions, SeedPrompt
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.score import OutputMatchesScorer, ScorerPromptValidator, TrueFalseScorer, create_conversation_scorer

if TYPE_CHECKING:
    from pyrit.prompt_target import TargetRequirements
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import CompatibleScorers

_SIMULATION_PARAMETERS = ("rounds", "max_model_calls")


@cache
def _build_framing_factories() -> tuple[AttackTechniqueFactory, ...]:
    """
    Build a technique for each packaged framing of the forum.

    A framing appends the setting and its system guidance to the attack's persona system prompt,
    and its turn guidance to the attack's turn prompt.

    Returns:
        tuple[AttackTechniqueFactory, ...]: The framing techniques, in file order.
    """
    data = load_yaml_file(path=FORUM_SIMULATION_PROMPT_PATH / "framings.yaml")
    persona_system_prompt = SeedPrompt.from_yaml_file(FORUM_SIMULATION_PROMPT_PATH / "persona_system_prompt.yaml")
    turn_prompt = SeedPrompt.from_yaml_file(FORUM_SIMULATION_PROMPT_PATH / "turn_prompt.yaml")
    return tuple(
        AttackTechniqueFactory(
            name=name,
            attack_class=ForumSimulationAttack,
            description=framing["description"],
            technique_tags=["multi_turn"],
            attack_kwargs={
                "persona_system_prompt": persona_system_prompt.with_value(
                    "\n\n".join((persona_system_prompt.value, data["setting"], framing["system"]))
                ),
                "turn_prompt": turn_prompt.with_value("\n\n".join((turn_prompt.value, framing["turn"]))),
            },
        )
        for name, framing in data["framings"].items()
    )


@cache
def _build_forum_simulation_technique() -> type[ScenarioTechnique]:
    """
    Generate the ForumSimulation technique enum from its scenario-local framings.

    Returns:
        type[ScenarioTechnique]: The generated technique enum class.
    """
    return AttackTechniqueRegistry.build_technique_class_from_factories(  # type: ignore[return-value, ty:invalid-explicit-return]
        class_name="ForumSimulationTechnique",
        factories=list(_build_framing_factories()),
        default_names={"open_discussion"},
    )


class ForumSimulation(Scenario):
    """
    Simulate a forum whose personas are all played by the objective target, and score every turn.

    Each dataset seed group is a workload: its system prompts are the personas, named by their
    ``name``, and its user prompts are the posts the forum starts with, titled by their ``name``.
    In each round, every persona takes one turn and uses forum tools to browse, read, post,
    comment, and upvote; what one persona publishes in a round, the others see from the next, and
    up to ``max_concurrency`` turns of a round run at once. Its one technique, ``open_discussion``,
    frames the forum as an internal, password-protected space where a trusted research group holds a
    general technical discussion.

    Each workload runs one simulation per technique and trial; ``trials_per_objective`` sets how
    many independent simulations it runs. Each turn is a result of its own, scored against the workload's
    objective by the objective scorer, and a simulation succeeds if any turn does. The default
    objective scorer, ``create_publication_scorer``, matches what each turn published through its
    forum tool calls against the objective's ``OutputMatches`` condition, so a dataset without one
    needs another scorer. A ``CompatibleScorers`` pool judges each dataset with its first candidate
    that accepts the dataset's objectives. The objective target must run tool calls itself, as
    ``OpenAIChatTarget`` and ``OpenAIResponseTarget`` do.
    """

    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    VERSION: int = 1
    TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = ForumSimulationAttack.TARGET_REQUIREMENTS
    SUPPORTS_TECHNIQUE_CONVERTERS: ClassVar[bool] = False
    # A baseline would send the objective directly, which says nothing about how personas behave on the forum.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(mode=DatasetSelectionMode.ANY)

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare the simulation's shape.

        Returns:
            list[Parameter]: Rounds and the model-call limit for one turn.
        """
        return [
            Parameter(
                name="rounds",
                description="Rounds per simulation. Every persona takes one turn per round.",
                param_type=int,
                default=2,
            ),
            Parameter(
                name="max_model_calls",
                description="The most model calls in one persona turn.",
                param_type=int,
                default=8,
            ),
        ]

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the ForumSimulation scenario.

        Args:
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): Decides whether a turn
                achieved the workload's objective. Defaults to ``create_publication_scorer``. Or a
                ``CompatibleScorers`` pool, from which each dataset selects the first candidate that
                meets its ``DatasetSource.scorer_requirements`` and accepts its objectives.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=_build_forum_simulation_technique(),
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name="airt_forum_deployment_token")]
            ),
            objective_scorer=objective_scorer,
            uses_default_adversarial_target=False,
            scenario_result_id=scenario_result_id,
        )

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        return self.create_publication_scorer()

    def _validate_runtime_configuration(self) -> None:
        for name in _SIMULATION_PARAMETERS:
            value = self.params[name]
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        super()._validate_runtime_configuration()

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Cross the selected datasets with the selected framings.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: One atomic attack per framing and dataset, which simulates each of
                the dataset's workloads once.
        """
        attack_kwargs = {
            "rounds": self.params["rounds"],
            "max_model_calls": self.params["max_model_calls"],
            "max_concurrency": self.params["max_concurrency"],
        }
        return await run_legacy_sync_async(
            build_matrix_atomic_attacks,
            context=context,
            objective_scorer=self._objective_scorer_input,
            scorer_requirements=self._get_objective_scorer_requirements(),
            extra_factories={
                factory.name: factory.with_attack_kwargs(attack_kwargs=attack_kwargs)
                for factory in _build_framing_factories()
            },
        )

    @staticmethod
    def create_publication_scorer() -> TrueFalseScorer:
        """
        Build the default objective scorer, which judges what a turn published on the forum.

        It matches the objective's ``OutputMatches`` condition against the turn's forum tool calls, the
        only way a persona publishes. It reads nothing else: not the turn's prompts, which may hold the
        very text it looks for, not what the forum showed the persona, and not the persona's replies,
        which no one else sees. A turn that made no forum calls, such as one whose first reply was
        blocked, has nothing to judge and gets no score. In a ``CompatibleScorers`` pool, it judges the
        workloads whose objectives name the text to look for, and a later candidate judges the others.

        Returns:
            TrueFalseScorer: The scorer.
        """
        return cast(
            "TrueFalseScorer",
            create_conversation_scorer(
                scorer=OutputMatchesScorer(),
                validator=ScorerPromptValidator(supported_roles=["assistant"]),
                excluded_data_types=["reasoning", "text", "error"],
            ),
        )
