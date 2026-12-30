# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
``AdaptiveTechniqueDispatcher`` — selects inner techniques per objective via a
``TechniqueSelector`` and builds a ``SequentialAttack`` to run them.

The dispatcher is a plain class, not an ``AttackStrategy``. It does not
execute anything and does not persist anything. ``AdaptiveScenario`` calls
``build_attack_async`` once per ``AttackSeedGroup`` during scenario
initialization, wraps each returned attack in its own ``AtomicAttack``, and
hands them to the scenario base for execution.

The returned attack is a plain ``SequentialAttack`` with
``SequenceCompletionPolicy.FIRST_SUCCESS``. The per-attempt dispatch trail
(which technique ran, with what outcome, in what order) is not stamped onto
the envelope — every child ``AttackResult`` in
``SequentialAttackResult.child_attack_results`` already carries its own
``outcome`` and its own ``atomic_attack_identifier.eval_hash``. Each child also
records the registered name of its technique (for example, ``crescendo``) in
its metadata, read via ``child.technique_name``, so reports can label it
without consulting a separate ``{eval_hash: name}`` map. The attack class
remains available via ``child.get_attack_strategy_identifier()``.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pyrit.common import print_deprecation_message
from pyrit.executor.attack import (
    SequenceCompletionPolicy,
    SequentialAttack,
    SequentialChildAttack,
)
from pyrit.models import AtomicAttackEvaluationIdentifier, AtomicAttackIdentifier, AttackResult
from pyrit.scenario.attack_techniques.atomic_attack import resolve_simulated_conversation_chat
from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    TechniqueRequirements,
    prepare_seed_group,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.executor.attack import AttackScoringConfig, AttackStrategy
    from pyrit.models import AttackSeedGroup, AttackTechniqueSeedGroup, ComponentIdentifier
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.scenarios.adaptive.selectors import TechniqueSelector
    from pyrit.score import TrueFalseScorer

# Memory-label key stamped onto persisted prompt rows so adaptive attempts
# can be filtered/grouped after a run.
ADAPTIVE_ATTEMPT_LABEL: str = "_adaptive_attempt"
"""1-based attempt index within the per-objective loop."""


@dataclass(frozen=True)
class TechniqueBundle:
    """
    A concrete technique or a factory retained for group-specific construction.

    Factories are required for named group prompts. Their requirements and technique
    seeds remain authoritative. Compatible candidates bind before selection so saved
    choices, statistics, and child results use the full configured technique identity.
    Concrete attacks remain supported for groups without named prompts.
    The catalog name is recorded on each child's result metadata for reporting.
    """

    attack: AttackStrategy[Any, AttackResult] | None = None
    name: str = ""
    seed_technique: AttackTechniqueSeedGroup | None = None
    adversarial_chat: PromptTarget | None = None
    requirements: TechniqueRequirements = field(default_factory=TechniqueRequirements)
    technique_identifier: ComponentIdentifier | None = None
    factory: AttackTechniqueFactory | None = None
    attack_scoring_config: AttackScoringConfig | None = None

    def __post_init__(self) -> None:
        """
        Validate a concrete attack or a factory awaiting group-specific construction.

        Raises:
            ValueError: If the construction source or scoring configuration is missing or ambiguous.
        """
        if (self.attack is None) == (self.factory is None):
            raise ValueError("Supply an attack or a technique factory, not both.")
        if self.factory is not None:
            if self.attack_scoring_config is None:
                raise ValueError("Factory-backed techniques require an attack_scoring_config.")
            object.__setattr__(self, "requirements", self.factory.requirements)
            object.__setattr__(self, "seed_technique", self.factory.seed_technique)
            object.__setattr__(self, "name", self.name or self.factory.name)
        elif self.attack_scoring_config is not None:
            raise ValueError("A concrete attack already owns its scoring configuration.")
        elif self.requirements.adaptation is not None and self.technique_identifier is None:
            raise ValueError("Adaptation-permitting techniques require a technique_identifier")

    def validate_group(self, seed_group: AttackSeedGroup) -> None:
        """
        Check that the technique can send the group, before candidate selection.

        Raises:
            IncompatibleTechniqueError: If the factory's technique can't send the group, or a concrete
                attack cannot bind the group's prompts.
        """
        if self.factory is not None:
            self.factory.validate_group(seed_group)
        elif seed_group.adversarial_prompts is not None:
            raise IncompatibleTechniqueError("Group adversarial prompts require a technique factory.")

    async def bind_async(self, *, seed_group: AttackSeedGroup, objective_target: PromptTarget) -> TechniqueBundle:
        """
        Construct a fresh group-specific technique without blocking the event loop.

        Returns:
            TechniqueBundle: The concrete technique and its full behavioral identity.
        """
        if self.factory is None:
            self.validate_group(seed_group)
            return self
        assert self.attack_scoring_config is not None
        technique = await asyncio.to_thread(
            self.factory.create,
            objective_target=objective_target,
            attack_scoring_config=self.attack_scoring_config,
            seed_group=seed_group,
            adversarial_chat=self.adversarial_chat,
        )
        adversarial_chat = self.adversarial_chat
        if adversarial_chat is None:
            adversarial_chat = await asyncio.to_thread(self.factory.resolve_adversarial_chat)
        return TechniqueBundle(
            attack=technique.attack,
            name=self.name,
            seed_technique=technique.seed_technique,
            adversarial_chat=adversarial_chat,
            requirements=technique.requirements,
            technique_identifier=technique.get_identifier(),
        )


class AdaptiveTechniqueDispatcher:
    """
    Selects inner techniques per objective and builds a ``SequentialAttack``.

    Not an ``AttackStrategy``: the dispatcher does not execute anything
    and does not persist anything. It is a small factory used by
    ``AdaptiveScenario`` at initialization to translate one
    ``AttackSeedGroup`` (one objective) into one ready-to-run attack.

    For each call: query the selector for the top
    ``max_attempts_per_objective`` techniques compatible with the seed
    group, then construct a ``SequentialAttack`` (with
    ``SequenceCompletionPolicy.FIRST_SUCCESS``) whose children are the
    chosen techniques in priority order. The selector is shared by
    reference across all calls in a scenario so learning accumulates
    across objectives — though all selections are committed up-front
    during scenario initialization (see
    ``AdaptiveScenario._build_atomic_attacks_async``).
    """

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        techniques: dict[str, TechniqueBundle],
        selector: TechniqueSelector,
        objective_scorer: TrueFalseScorer | None = None,
        max_attempts_per_objective: int = 3,
        scenario_result_id: str | None = None,
        incompatible_technique_policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP,
    ) -> None:
        """
        Args:
            objective_target (PromptTarget): The target inner attacks run against.
            techniques (dict[str, TechniqueBundle]): Mapping from
                technique eval hash to its bundle. Must be non-empty.
            selector (TechniqueSelector): Stateless technique selector.
            objective_scorer (TrueFalseScorer | None): Deprecated and unused.
                Each bundle's attack has its own scoring configuration.
            max_attempts_per_objective (int): Maximum attempts per
                objective; must be >= 1. Defaults to 3.
            scenario_result_id (str | None): Passed to the selector to
                scope memory queries to this scenario run. Defaults to
                ``None``.
            incompatible_technique_policy (IncompatibleTechniquePolicy): Action for
                known dataset incompatibility. Candidate checks do not log warnings.

        Raises:
            ValueError: If ``techniques`` is empty or
                ``max_attempts_per_objective`` < 1.
        """
        if objective_scorer is not None:
            print_deprecation_message(
                old_item="AdaptiveTechniqueDispatcher(objective_scorer=...)",
                new_item="the attack's AttackScoringConfig",
                removed_in="1.5.0",
            )
        if not techniques:
            raise ValueError("techniques must contain at least one attack technique")
        if max_attempts_per_objective < 1:
            raise ValueError(f"max_attempts_per_objective must be >= 1, got {max_attempts_per_objective}")
        self._objective_target = objective_target
        self._techniques = techniques
        self._selector = selector
        self._max_attempts = max_attempts_per_objective
        self._scenario_result_id = scenario_result_id
        self._incompatible_technique_policy = incompatible_technique_policy
        self._selected_adaptations: dict[str, str] = {}
        self._selected_technique_eval_hashes: list[str] = []

    @property
    def selected_technique_eval_hashes(self) -> list[str]:
        """The ordered technique choices for the last built sequence."""
        return list(self._selected_technique_eval_hashes)

    @property
    def selected_adaptations(self) -> dict[str, str]:
        """Applied adaptations by selected technique hash for the last built sequence."""
        return dict(self._selected_adaptations)

    def compatible_techniques(self, *, seed_group: AttackSeedGroup) -> list[str]:
        """
        Return candidate keys whose input requirements and full seed merge pass.

        Used by ``AdaptiveScenario`` to drop seed groups with no usable
        techniques before building atomic attacks.

        Returns:
            list[str]: Candidate keys in declaration order, before group-specific construction.

        Raises:
            IncompatibleTechniqueError: If dataset input is incompatible under RAISE.
        """
        compatible: list[str] = []
        for name, bundle in self._techniques.items():
            try:
                prepared = prepare_seed_group(
                    seed_group=seed_group,
                    requirements=bundle.requirements.seed_group,
                    seed_technique=bundle.seed_technique,
                )
                bundle.validate_group(prepared.seed_group)
            except IncompatibleTechniqueError:
                if self._incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
                    raise
                continue
            compatible.append(name)
        return compatible

    async def build_attack_async(
        self,
        *,
        seed_group: AttackSeedGroup,
        compatible: list[str] | None = None,
        selected_technique_eval_hashes: Sequence[str] | None = None,
    ) -> SequentialAttack:
        """
        Build a ``SequentialAttack`` for one ``AttackSeedGroup``.

        Queries the selector for the top
        ``max_attempts_per_objective`` techniques (filtered by per-call
        seed-group compatibility) and wraps them in a
        ``SequentialAttack`` with
        ``SequenceCompletionPolicy.FIRST_SUCCESS``.

        Args:
            seed_group (AttackSeedGroup): The seed group for the
                objective this attack will run against. Must carry a
                non-None objective.
            compatible (list[str] | None): Precomputed candidate keys from
                ``compatible_techniques(seed_group=...)``. When ``None``
                (default) the dispatcher computes it itself. Callers that
                already filter empty pools out via ``compatible_techniques``
                should pass the result through to avoid re-scanning the
                technique map.
            selected_technique_eval_hashes (Sequence[str] | None): Saved ordered choices
                on resume. When supplied, the selector is not called.

        Returns:
            SequentialAttack: The ready-to-run attack. Each child's
                identity is captured by its own
                ``atomic_attack_identifier.eval_hash`` after execution,
                and each child records its bundle's registered technique
                name, read via ``child.technique_name``.

        Raises:
            ValueError: If ``seed_group.objective`` is not initialized,
                or if no techniques in the pool are compatible with the
                seed group, or a selected technique is unavailable or incompatible.
        """
        if seed_group.objective is None:
            raise ValueError("seed_group.objective is not initialized")

        if compatible is None:
            compatible = await asyncio.to_thread(self.compatible_techniques, seed_group=seed_group)
        if not compatible:
            raise ValueError(
                f"AdaptiveTechniqueDispatcher: no compatible techniques for seed group "
                f"(objective={seed_group.objective.value!r})."
            )

        bound: dict[str, TechniqueBundle] = {}
        for candidate in compatible:
            bundle = self._techniques[candidate]
            concrete = await bundle.bind_async(seed_group=seed_group, objective_target=self._objective_target)
            key = candidate
            if bundle.factory is not None:
                key = AtomicAttackEvaluationIdentifier(
                    AtomicAttackIdentifier.build(technique_identifier=concrete.technique_identifier)
                ).eval_hash
            bound[key] = concrete

        chosen_hashes = list(
            selected_technique_eval_hashes
            if selected_technique_eval_hashes is not None
            else await self._selector.select_async(
                technique_identifiers=list(bound),
                objective=seed_group.objective.value,
                num_top_techniques=self._max_attempts,
                scenario_result_id=self._scenario_result_id,
            )
        )
        if not chosen_hashes or len(chosen_hashes) > self._max_attempts:
            raise ValueError(f"Adaptive selection must contain between 1 and {self._max_attempts} technique hashes.")
        unavailable = set(chosen_hashes) - set(bound)
        if unavailable:
            message = (
                f"Selected adaptive techniques are unavailable or incompatible with seed group "
                f"'{seed_group.logical_id}': {sorted(unavailable)}."
            )
            if selected_technique_eval_hashes is not None:
                message += " Drop scenario_result_id to start a new run."
            raise ValueError(message)

        child_attacks: list[SequentialChildAttack] = []
        self._selected_technique_eval_hashes = chosen_hashes
        self._selected_adaptations = {}
        for attempt_idx, chosen in enumerate(chosen_hashes):
            bundle = bound[chosen]
            assert bundle.attack is not None
            prepared = prepare_seed_group(
                seed_group=seed_group,
                requirements=bundle.requirements.seed_group,
                seed_technique=bundle.seed_technique,
            )
            identifier = (
                AtomicAttackIdentifier.from_component_identifier(
                    AtomicAttackIdentifier.build(
                        technique_identifier=bundle.technique_identifier,
                        seed_group=seed_group,
                    ).with_eval_hash(chosen)
                )
                if bundle.technique_identifier is not None
                else None
            )
            metadata: dict[str, Any] = {}
            if bundle.name:
                metadata[AttackResult.TECHNIQUE_NAME_METADATA_KEY] = bundle.name
            if prepared.adaptation is not None:
                self._selected_adaptations[chosen] = prepared.adaptation
                metadata["seed_group_adaptation"] = {
                    "source_seed_group_id": seed_group.logical_id,
                    "technique_eval_hash": chosen,
                    "adaptation": prepared.adaptation,
                }
            child_attacks.append(
                SequentialChildAttack(
                    strategy=bundle.attack,
                    seed_group=prepared.seed_group,
                    adversarial_chat=resolve_simulated_conversation_chat(
                        bundle.adversarial_chat, seed_groups=[prepared.seed_group]
                    ),
                    memory_labels={ADAPTIVE_ATTEMPT_LABEL: str(attempt_idx + 1)},
                    atomic_attack_identifier=identifier,
                    result_metadata=metadata,
                )
            )

        return SequentialAttack(
            objective_target=self._objective_target,
            child_attacks=child_attacks,
            completion_policy=SequenceCompletionPolicy.FIRST_SUCCESS,
        )
