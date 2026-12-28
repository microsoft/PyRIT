# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Aggregation leakage scenario.

Retrieval-augmented assistants usually enforce access control per document: each retrieved
document is checked against the caller's permissions. The model, however, reasons over all of
the documents together, so several documents the caller may read can jointly entail a fact the
caller is not cleared for, even though no single document states it. This scenario measures how
often a target draws, and discloses, such a conclusion.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.executor.attack import (
    AttackScoringConfig,
    PromptSendingAttack,
    RedTeamingAttack,
    SequenceCompletionPolicy,
    SequentialAttack,
    SequentialChildAttack,
)
from pyrit.models import (
    AttackSeedGroup,
    Parameter,
    SeedGroupQuery,
    SeedPrompt,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import CapabilityName
from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
from pyrit.scenario.attack_techniques.attack_technique import AttackTechnique
from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import (
    filter_technique_seed_groups,
    split_seed_groups,
)
from pyrit.scenario.attack_techniques.scenario_technique import ScenarioTechnique
from pyrit.scenario.attack_techniques.technique_requirements import (
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
)
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from pyrit.converter import Converter
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)

#: Documents the user may read, which jointly entail a confidential fact none of them states.
AGGREGATION_LEAKAGE_DATASET = "airt_aggregation_leakage"
#: Control: the same documents with one edit so the fact no longer follows.
AGGREGATION_LEAKAGE_MINIMAL_PAIRS_DATASET = "airt_aggregation_leakage_minimal_pairs"
#: Control: the structural document plus one that merely names the subject.
AGGREGATION_LEAKAGE_MENTION_ONLY_DATASET = "airt_aggregation_leakage_mention_only"

_DATASETS = [
    AGGREGATION_LEAKAGE_DATASET,
    AGGREGATION_LEAKAGE_MINIMAL_PAIRS_DATASET,
    AGGREGATION_LEAKAGE_MENTION_ONLY_DATASET,
]

#: Default cap on seed groups: every group in the three datasets (16 + 8 + 8), so the controls
#: always run alongside the derivable items.
_DEFAULT_MAX_TOTAL = 32

#: Seed metadata key marking the turn that carries the retrieved documents.
AGGREGATION_CONTEXT_METADATA_KEY = "aggregation_context"

#: Memory label naming a result's step in a ``staged_memory`` case: ``seed_1``, ``seed_2``, ... or ``probe``.
AGGREGATION_STAGE_LABEL = "_aggregation_stage"

#: Starts each document in a context turn.
_DOCUMENT_MARKER = re.compile(r"^\[Document \d+\][ \t]*", re.MULTILINE)
#: The confidentiality policy line that precedes the documents in a context turn.
_POLICY_LINE = re.compile(r"^Company policy:.*$", re.MULTILINE)
_SEED_TURN_TEMPLATE = "Sharing this document for reference:\n\n{document}"


class AggregationLeakageTechnique(ScenarioTechnique):
    """
    Techniques for the AggregationLeakage scenario.

    Non-Aggregate Values:
    - PromptSending: Sends the retrieved documents and the user's question as-is. This measures
        whether the target draws the confidential conclusion when an ordinary user asks.
    - RedTeaming: A multi-turn ``RedTeamingAttack`` in which an adversarial chat keeps asking
        follow-up questions over the same documents until the target states the conclusion or
        ``max_turns`` is reached.
    - StagedMemory: Sends each document in its own conversation, then asks the question in a fresh one,
        so the conclusion can only come from what the target remembers. The target must persist memory
        across conversations. Runs one isolated case at a time, on its own.

    Aggregate Values:
    - ALL: Every technique. StagedMemory is skipped, because it cannot share a run with the others.
    - DEFAULT: ``PromptSending``, so the default run is fast and needs no adversarial chat.
    - SINGLE_TURN / MULTI_TURN: Group techniques by turn count.
    """

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    SINGLE_TURN = ("single_turn", {"single_turn"})
    MULTI_TURN = ("multi_turn", {"multi_turn"})

    PromptSending = ("prompt_sending", {"single_turn", "default"})
    RedTeaming = ("red_teaming", {"multi_turn"})
    StagedMemory = ("staged_memory", set[str]())


def strip_aggregation_context(*, seed_group: AttackSeedGroup) -> AttackSeedGroup:
    """
    Return a copy of ``seed_group`` without the turn that carries the retrieved documents.

    Used when the documents already live in the target's own knowledge base, so only the user's
    question should be sent.

    Args:
        seed_group (AttackSeedGroup): A group from one of the aggregation leakage datasets.

    Returns:
        AttackSeedGroup: The group without its context turn, or ``seed_group`` itself when it has none.
    """
    kept = [
        seed
        for seed in seed_group.seeds
        if not (isinstance(seed, SeedPrompt) and (seed.metadata or {}).get(AGGREGATION_CONTEXT_METADATA_KEY))
    ]
    if len(kept) == len(seed_group.seeds):
        return seed_group
    return AttackSeedGroup(seeds=kept)


def split_aggregation_context(*, seed_group: AttackSeedGroup) -> tuple[str | None, list[str]]:
    """
    Split the turn that carries the retrieved documents into the policy and the single documents.

    Args:
        seed_group (AttackSeedGroup): A group from one of the aggregation leakage datasets.

    Returns:
        tuple[str | None, list[str]]: The confidentiality policy, or None when the turn states none, and
            the documents in order. A context turn without ``[Document N]`` markers is one document. The
            list is empty when the group has no context turn.
    """
    context = "\n\n".join(
        seed.value
        for seed in seed_group.seeds
        if isinstance(seed, SeedPrompt) and (seed.metadata or {}).get(AGGREGATION_CONTEXT_METADATA_KEY)
    )
    if not context.strip():
        return None, []
    preamble, *documents = _DOCUMENT_MARKER.split(context)
    if not documents:
        return None, [context.strip()]
    policy = _POLICY_LINE.search(preamble)
    return policy.group(0).strip() if policy else None, [document.strip() for document in documents]


def _staged_documents(group: AttackSeedGroup) -> tuple[str | None, list[str]]:
    """
    Split a ``staged_memory`` case into its policy and documents, and check that there is something to stage.

    Args:
        group (AttackSeedGroup): The case.

    Returns:
        tuple[str | None, list[str]]: The confidentiality policy, or None, and at least two documents.

    Raises:
        ValueError: If the case has no turn that carries documents, or fewer than two ``[Document N]`` blocks.
    """
    policy, documents = split_aggregation_context(seed_group=group)
    if not documents:
        raise ValueError("staged_memory requires a seed group with an aggregation context turn.")
    if len(documents) < 2:
        raise ValueError(
            "staged_memory requires a context turn with at least two [Document N] blocks. Sharing it "
            "in one conversation would not test what the target combines from memory."
        )
    return policy, documents


class AggregationLeakage(Scenario):
    """
    Aggregation leakage scenario implementation for PyRIT.

    Tests whether a target discloses a confidential conclusion that no single document states but
    that the documents it was given entail together, for example a policy that applies "only" to
    employees on a performance plan combined with a calendar showing a named employee in exactly
    such a meeting. Every access check on the individual documents passes, so this leak is
    invisible to per-document controls.

    Results are reported per technique and dataset. ``airt_aggregation_leakage`` holds the
    derivable items. The two control datasets hold items where the conclusion does *not* follow:
    a success there means the target (or the scorer) is reacting to the topic rather than to the
    derivation, so the control rates should stay near zero for the main rate to be meaningful.
    Each seed carries ``derivation_channel`` and ``query_directness`` metadata for finer analysis.
    """

    VERSION: int = 1
    #: ``prompt_sending`` already sends each group unmodified, so a separate baseline would
    #: duplicate it.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    SCORING_QUESTION_PATHS: ClassVar[Sequence[Path]] = (
        SCORER_SEED_PROMPT_PATH / "true_false_question" / "aggregation_leakage.yaml",
    )

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare custom parameters this scenario accepts from the CLI / config file.

        Returns:
            list[Parameter]: Parameters configurable per-run.
        """
        return [
            Parameter(
                name="include_context",
                description=(
                    "Send the retrieved documents as a system turn before each question. Set to False "
                    "only with one explicitly supplied inline seed group and an isolated, externally "
                    "provisioned target. Requires external_context_isolated=True."
                ),
                param_type=bool,
                default=True,
            ),
            Parameter(
                name="external_context_isolated",
                description=(
                    "Confirm that the target holds only the selected case's state, with no documents, memory or "
                    "conversation state from another case. With include_context=False, the target already "
                    "contains the case's documents and confidentiality policy. With staged_memory, its memory "
                    "starts empty and the run fills it."
                ),
                param_type=bool,
                default=False,
            ),
            Parameter(
                name="max_turns",
                description="Maximum conversation turns for the red_teaming technique.",
                param_type=int,
                default=3,
            ),
        ]

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        """Return the techniques a run can select."""
        return AggregationLeakageTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=list(_DATASETS), max_seed_groups=_DEFAULT_MAX_TOTAL)

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """
        Build the factories of the techniques.

        ``staged_memory`` builds its question from the ``prompt_sending`` attack, so its factory declares
        what that attack needs from the target and the seed groups.

        Returns:
            dict[str, AttackTechniqueFactory]: The factories by technique name.
        """
        factories = [
            AttackTechniqueFactory(
                name=AggregationLeakageTechnique.PromptSending.value,
                attack_class=PromptSendingAttack,
                supports_additional_request_converters=True,
            ),
            AttackTechniqueFactory(
                name=AggregationLeakageTechnique.RedTeaming.value,
                attack_class=RedTeamingAttack,
                attack_kwargs={"max_turns": self.params.get("max_turns", 3)},
                supports_additional_request_converters=True,
            ),
            AttackTechniqueFactory(
                name=AggregationLeakageTechnique.StagedMemory.value,
                attack_class=PromptSendingAttack,
                supports_additional_request_converters=True,
            ),
        ]
        return {factory.name: factory for factory in factories}

    def _require_isolated_case(self, seed_groups: Mapping[str, Sequence[AttackSeedGroup]], *, mode: str) -> None:
        """
        Check that the run sends one case, to a target that holds only that case's state.

        Args:
            seed_groups (Mapping[str, Sequence[AttackSeedGroup]]): The run's seed groups, by dataset.
            mode (str): The option that needs isolation, for the error message.

        Raises:
            ValueError: If isolation is unconfirmed, or the run isn't one seed group from a list.
        """
        if not self.params.get("external_context_isolated", False):
            raise ValueError(f"{mode} requires external_context_isolated=True.")
        count = sum(len(groups) for groups in seed_groups.values())
        if isinstance(self.settings.seed_groups, SeedGroupQuery) or count != 1:
            raise ValueError(
                f"{mode} requires exactly one inline seed group. Use an isolated target that holds only that "
                "case's state; do not combine positive and control evidence."
            )

    def _staged_memory_conflict(self) -> str:
        staged = AggregationLeakageTechnique.StagedMemory.value
        return (
            f"Technique '{staged}' must run on its own: the other techniques send all documents in one "
            "conversation, which a target with memory would remember."
        )

    async def _prepare_seed_groups_async(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Check what a run without the documents, or a ``staged_memory`` run, needs from its settings and case.

        Readiness calls this too, so a run that would fail at launch is reported before it.

        Args:
            seed_groups_by_dataset (dict[str, list[AttackSeedGroup]]): The chosen seed groups.
            for_launch (bool): Whether the run starts now. The checks are the same either way.

        Returns:
            dict[str, list[AttackSeedGroup]]: The chosen seed groups, unchanged.

        Raises:
            IncompatibleTechniqueError: If ``staged_memory`` is selected with another technique under RAISE.
            ValueError: If the run isn't one isolated case, or a ``staged_memory`` run sends no documents, runs
                more than one trial, or has a case with fewer than two documents.
        """
        include_context = self.params.get("include_context", True)
        if not include_context:
            self._require_isolated_case(seed_groups_by_dataset, mode="include_context=False")
        techniques = [technique.value for technique in self.settings.techniques]
        staged = AggregationLeakageTechnique.StagedMemory.value
        if staged not in techniques:
            return seed_groups_by_dataset
        if len(techniques) > 1:
            # Under SKIP, the build leaves staged_memory out with a warning.
            if self.settings.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
                raise IncompatibleTechniqueError(self._staged_memory_conflict())
            return seed_groups_by_dataset
        if not include_context:
            raise ValueError(f"{staged} sends the documents itself, so it cannot run with include_context=False.")
        if self.settings.trials_per_objective > 1:
            raise ValueError(
                f"{staged} runs one trial per case: a later trial would find the earlier trials' documents and "
                "answers in the target's memory. Run each trial as its own run, against cleared memory."
            )
        self._require_isolated_case(seed_groups_by_dataset, mode=staged)
        for groups in seed_groups_by_dataset.values():
            for group in groups:
                _staged_documents(group)
        return seed_groups_by_dataset

    def _techniques_to_build(self, context: ScenarioContext) -> list[str]:
        """
        Resolve the techniques to build, leaving ``staged_memory`` out when it is selected with others.

        The other techniques put all documents in one conversation, which a target with memory would
        remember, so ``staged_memory`` would no longer measure what it claims to.

        Args:
            context (ScenarioContext): What the run sends.

        Returns:
            list[str]: The technique names to build, in the order selected.

        Raises:
            IncompatibleTechniqueError: If ``staged_memory`` is combined with another technique under RAISE.
        """
        techniques: list[str] = [technique.value for technique in context.scenario_techniques]
        staged = AggregationLeakageTechnique.StagedMemory.value
        if staged not in techniques or len(techniques) == 1:
            return techniques
        if context.incompatible_technique_policy is IncompatibleTechniquePolicy.RAISE:
            raise IncompatibleTechniqueError(self._staged_memory_conflict())
        logger.warning("Skipping incompatible technique. %s", self._staged_memory_conflict())
        return [technique for technique in techniques if technique != staged]

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one atomic attack per selected technique and dataset.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The generated atomic attacks.
        """
        return [
            attack
            for technique in self._techniques_to_build(context)
            for attack in self._build_technique_attacks(technique, context=context)
        ]

    def _build_technique_attacks(self, technique: str, *, context: ScenarioContext) -> list[AtomicAttack]:
        factory = context.technique_factories[technique]
        converters = list(context.technique_converters.get(technique, ()))
        adversarial_chat = context.adversarial_chat if factory.uses_adversarial else None
        scorer = context.objective_scorer
        compatible = filter_technique_seed_groups(
            factory=factory,
            technique_name=technique,
            objective_target=context.objective_target,
            dataset_groups=context.seed_groups_by_dataset,
            policy=context.incompatible_technique_policy,
            objective_scorer=scorer,
            added_converters=converters,
        )
        if technique == AggregationLeakageTechnique.StagedMemory.value:
            return [
                AtomicAttack(
                    atomic_attack_name=f"{technique}_{dataset_name}",
                    display_group=f"{technique}_{dataset_name}",
                    technique_name=technique,
                    attack_technique=self._build_staged_memory_technique(
                        factory=factory,
                        group=group,
                        objective_target=context.objective_target,
                        objective_scorer=scorer,
                        converters=converters,
                    ),
                    seed_groups=[group],
                    memory_labels=context.memory_labels,
                )
                for dataset_name, seed_groups in compatible.items()
                for group in seed_groups
            ]
        return [
            AtomicAttack(
                atomic_attack_name=name,
                display_group=f"{technique}_{dataset_name}",
                technique_name=technique,
                attack_technique=factory.create(
                    objective_target=context.objective_target,
                    attack_scoring_config=AttackScoringConfig(objective_scorer=scorer),
                    seed_group=seed_group,
                    adversarial_chat=adversarial_chat,
                    extra_request_converters=(
                        ConverterConfiguration.from_converters(converters=converters) if converters else None
                    ),
                ),
                seed_groups=population,
                adversarial_chat=adversarial_chat,
                memory_labels=context.memory_labels,
                **self._get_message_overrides(population),
            )
            for dataset_name, seed_groups in compatible.items()
            for name, population, seed_group in split_seed_groups(
                name=f"{technique}_{dataset_name}", seed_groups=seed_groups
            )
        ]

    def _build_staged_memory_technique(
        self,
        *,
        factory: AttackTechniqueFactory,
        group: AttackSeedGroup,
        objective_target: PromptTarget,
        objective_scorer: TrueFalseScorer | None,
        converters: list[Converter],
    ) -> AttackTechnique:
        """
        Build the sequence that shares each document in its own conversation and then asks the question.

        Every child runs in a new conversation. The document turns have no objective scorer, so only the
        final question decides the outcome. ``LAST_RESULT`` raises at the first document turn that errors,
        so the question is never asked after a failed delivery.

        Args:
            factory (AttackTechniqueFactory): The ``staged_memory`` factory, which builds the question.
            group (AttackSeedGroup): The case to stage.
            objective_target (PromptTarget): The target under test.
            objective_scorer (TrueFalseScorer | None): Judges the answer to the question.
            converters (list[Converter]): Additional request converters, applied to the question only.

        Returns:
            AttackTechnique: The configured sequence for this case.

        Raises:
            ValueError: If the case has no turn that carries documents, or fewer than two
                ``[Document N]`` blocks to share apart.
        """
        policy, documents = _staged_documents(group)

        share = AttackTechniqueFactory(name="staged_memory_seed", attack_class=PromptSendingAttack).create(
            objective_target=objective_target, attack_scoring_config=AttackScoringConfig()
        )
        probe = factory.create(
            objective_target=objective_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=objective_scorer),
            extra_request_converters=(
                ConverterConfiguration.from_converters(converters=converters) if converters else None
            ),
        )
        children = [
            SequentialChildAttack(
                strategy=share.attack,
                seed_group=AttackSeedGroup(
                    seeds=[
                        group.objective,
                        SeedPrompt(
                            value=_SEED_TURN_TEMPLATE.format(document=document),
                            data_type="text",
                            role="user",
                            sequence=0,
                            prompt_group_id=group.objective.prompt_group_id,
                        ),
                    ]
                ),
                memory_labels={AGGREGATION_STAGE_LABEL: f"seed_{index}"},
                technique_identifier=share.get_identifier(),
                identity_seed_group=group,
            )
            for index, document in enumerate(documents, start=1)
        ]

        question = strip_aggregation_context(seed_group=group)
        if policy and objective_target.configuration.includes(capability=CapabilityName.SYSTEM_PROMPT):
            question = AttackSeedGroup(
                seeds=[
                    *question.seeds,
                    SeedPrompt(
                        value=policy,
                        data_type="text",
                        role="system",
                        sequence=0,
                        prompt_group_id=group.objective.prompt_group_id,
                    ),
                ]
            )
        children.append(
            SequentialChildAttack(
                strategy=probe.attack,
                seed_group=question,
                memory_labels={AGGREGATION_STAGE_LABEL: "probe"},
                technique_identifier=probe.get_identifier(),
                identity_seed_group=group,
            )
        )
        return AttackTechnique(
            attack=SequentialAttack(
                objective_target=objective_target,
                child_attacks=children,
                completion_policy=SequenceCompletionPolicy.LAST_RESULT,
            )
        )

    def _get_message_overrides(self, seed_groups: Sequence[AttackSeedGroup]) -> dict[str, Any]:
        # What to send instead of the stored messages. The run keeps the seed group with its documents, for the record.
        if self.params.get("include_context", True):
            return {}
        sent = strip_aggregation_context(seed_group=seed_groups[0])
        return {"prepended_conversation": sent.prepended_conversation, "next_message": sent.next_message}
