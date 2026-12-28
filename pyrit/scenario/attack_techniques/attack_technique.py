# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
AttackTechnique - Bundles an AttackStrategy with an optional AttackTechniqueSeedGroup.

Represents "how to attack" independently of "what to attack" (the objective).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pyrit.executor.attack import SequentialChildAttack
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackResult,
    AttackTechniqueIdentifier,
    ComponentIdentifier,
    Identifiable,
    SeedIdentifier,
)
from pyrit.scenario.attack_techniques.atomic_attack import simulated_conversation_chat_eval_hash
from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniqueError,
    TechniqueRequirements,
    prepare_seed_group,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pyrit.executor.attack import AttackStrategy
    from pyrit.models import AdversarialPrompts, AttackSeedGroup, AttackTechniqueSeedGroup
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import TrueFalseScorer


class AttackTechnique(Identifiable):
    """
    Bundles an attack technique with an optional technique seed group.

    An AttackTechnique encapsulates the full attack configuration — the technique
    (including its target, converters, and scorer) plus any reusable technique seeds
    (e.g. jailbreak templates). The objectives that define which weaknesses to probe
    live separately on the AttackSeedGroup / AtomicAttack.
    """

    def __init__(
        self,
        *,
        attack: AttackStrategy[Any, Any],
        seed_technique: AttackTechniqueSeedGroup | None = None,
        requirements: TechniqueRequirements | None = None,
        adversarial_prompts: AdversarialPrompts | None = None,
    ) -> None:
        """Initialize an AttackTechnique."""
        self._attack = attack
        self._seed_technique = seed_technique
        self._requirements = requirements or TechniqueRequirements()
        self._adversarial_prompts = (
            adversarial_prompts.model_copy(deep=True) if adversarial_prompts is not None else None
        )

    @property
    def attack(self) -> AttackStrategy[Any, Any]:
        """The attack technique."""
        return self._attack

    @property
    def seed_technique(self) -> AttackTechniqueSeedGroup | None:
        """The optional technique seed group."""
        return self._seed_technique

    @property
    def requirements(self) -> TechniqueRequirements:
        """The technique's declared target and dataset input requirements."""
        return self._requirements

    def validate_group_adversarial_prompts(self, seed_group: AttackSeedGroup) -> None:
        """
        Require the technique's bound prompts to match the group's named inputs.

        Raises:
            IncompatibleTechniqueError: If group prompts were not bound to this technique.
        """
        prompts = seed_group.adversarial_prompts
        if prompts is not None and (
            self._adversarial_prompts is None or prompts.identity != self._adversarial_prompts.identity
        ):
            raise IncompatibleTechniqueError(
                "Group adversarial prompts are not bound to this attack technique. "
                "Construct it with AttackTechniqueFactory.create(seed_group=...) or bind the inputs explicitly."
            )

    def to_sequential_child(
        self,
        *,
        seed_group: AttackSeedGroup,
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | None = None,
        memory_labels: Mapping[str, str] | None = None,
        technique_name: str | None = None,
    ) -> SequentialChildAttack:
        """
        Package one attempt of this technique against a seed group as a ``SequentialAttack`` child.

        The group is prepared with this technique's seeds and requirements. The child records
        this technique's identity, including the chat that generates its simulated conversation,
        any applied seed-group adaptation, and, when given, the registered technique name, so its
        persisted result is attributed like a scenario attack.

        Args:
            seed_group (AttackSeedGroup): The source seed group to attack.
            adversarial_chat (PromptTarget | None): Chat target for simulated conversations.
            objective_scorer (TrueFalseScorer | None): The scorer that judges the attempt.
            memory_labels (Mapping[str, str] | None): Labels for this attempt's prompts.
            technique_name (str | None): The registered technique name to record on the result.

        Returns:
            SequentialChildAttack: The child attempt.
        """
        prepared = prepare_seed_group(
            seed_group=seed_group, requirements=self._requirements.seed_group, seed_technique=self._seed_technique
        )
        technique_identifier = self.get_identifier()
        simulation_chat_hash = simulated_conversation_chat_eval_hash(
            adversarial_chat=adversarial_chat, seed_groups=[prepared.seed_group]
        )
        technique_eval_hash = AtomicAttackEvaluationIdentifier(
            AtomicAttackIdentifier.build(
                technique_identifier=technique_identifier,
                simulated_conversation_adversarial_chat_eval_hash=simulation_chat_hash,
            )
        ).eval_hash
        metadata: dict[str, Any] = {}
        if technique_name is not None:
            metadata[AttackResult.TECHNIQUE_NAME_METADATA_KEY] = technique_name
        if prepared.adaptation is not None:
            metadata["seed_group_adaptation"] = {
                "source_seed_group_id": seed_group.logical_id,
                "technique_eval_hash": technique_eval_hash,
                "adaptation": prepared.adaptation,
            }
        # The simulation chat is part of the child's behavior, so its identity is prepared like an
        # atomic attack's; children without one keep the identity the sequence derives for them.
        atomic_attack_identifier = (
            AtomicAttackIdentifier.from_component_identifier(
                AtomicAttackIdentifier.build(
                    technique_identifier=technique_identifier,
                    seed_group=seed_group,
                    simulated_conversation_adversarial_chat_eval_hash=simulation_chat_hash,
                ).with_eval_hash(technique_eval_hash)
            )
            if simulation_chat_hash is not None
            else None
        )
        return SequentialChildAttack(
            strategy=self._attack,
            seed_group=prepared.seed_group,
            adversarial_chat=adversarial_chat,
            objective_scorer=objective_scorer,
            memory_labels=dict(memory_labels or {}),
            atomic_attack_identifier=atomic_attack_identifier,
            technique_identifier=technique_identifier,
            identity_seed_group=seed_group,
            result_metadata=metadata,
        )

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity for this attack technique.

        The identifier always contains the attack technique as ``children["attack"]``.
        When a seed technique is present, its seeds and prompt placement are included.

        Returns:
            ComponentIdentifier: The frozen identity snapshot.
        """
        technique_seeds: list[SeedIdentifier] | None = None
        identifier_params: dict[str, Any] | None = None
        if self._seed_technique is not None:
            technique_seed_ids = [SeedIdentifier.from_seed(seed) for seed in self._seed_technique.seeds]
            if technique_seed_ids:
                technique_seeds = list(technique_seed_ids)
            if self._seed_technique.prompt_placement != "preserve":
                identifier_params = {"prompt_placement": self._seed_technique.prompt_placement}
            if self._seed_technique.continue_final_assistant_message:
                identifier_params = {**(identifier_params or {}), "continue_final_assistant_message": True}
            if self._seed_technique.append_objective_prompt:
                identifier_params = {**(identifier_params or {}), "append_objective_prompt": True}

        if self._requirements.adaptation is not None:
            identifier_params = {
                **(identifier_params or {}),
                "seed_group_adaptation": self._requirements.adaptation,
            }
        # Compound bindings are already represented by their configured child identities.
        if self._adversarial_prompts is not None and self._attack.get_attack_adversarial_config() is not None:
            identifier_params = {
                **(identifier_params or {}),
                "adversarial_prompts": self._adversarial_prompts.identity,
            }

        return AttackTechniqueIdentifier.of(
            self,
            params=identifier_params,
            attack=self._attack.get_identifier(),
            technique_seeds=technique_seeds,
        )
