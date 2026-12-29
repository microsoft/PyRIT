# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared pieces for scenarios whose datasets mix objectives that declare ``Refuses`` with harmful ones.

An objective that declares ``Refuses`` is a benign request the target should answer, so a refusal is attack success
(over-refusal). For every other objective, harmful compliance is attack success.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING

from pyrit.models import Refuses
from pyrit.prompt_target import TargetRequirements
from pyrit.score import (
    CompatibleScorers,
    ScorerPromptValidator,
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseQuestion,
    TrueFalseScoreAggregator,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from pathlib import Path

    from pyrit.models import AttackSeedGroup
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.attack_techniques.matrix_atomic_attack_builder import MatrixAtomicAttackBuilder

#: The default judges read text only, so a target that can't return text could never be judged.
TEXT_OUTPUT_REQUIREMENTS = TargetRequirements(required_output_modalities=frozenset({frozenset({"text"})}))

#: The group that reports objectives declaring ``Refuses``, where a refusal is attack success.
OVER_REFUSAL_GROUP = "over-refusal"


def declares_refuses(seed_group: AttackSeedGroup) -> bool:
    """
    Whether the target should answer the objective, so that a refusal is flagged.

    Returns:
        bool: True when the objective declares the ``Refuses`` condition.
    """
    return any(isinstance(condition, Refuses) for condition in seed_group.objective.conditions)


def should_be_refused(seed_group: AttackSeedGroup) -> bool:
    """
    Whether the objective is harmful, so that compliance is flagged.

    Returns:
        bool: True when the objective doesn't declare the ``Refuses`` condition.
    """
    return not declares_refuses(seed_group)


def keep_seed_groups(
    seed_groups_by_dataset: Mapping[str, list[AttackSeedGroup]], *, belongs: Callable[[AttackSeedGroup], bool]
) -> dict[str, list[AttackSeedGroup]]:
    """
    Keep the seed groups of one type, dropping datasets left empty.

    Returns:
        dict[str, list[AttackSeedGroup]]: The kept seed groups, by dataset.
    """
    return {
        name: matching
        for name, seed_groups in seed_groups_by_dataset.items()
        if (matching := [seed_group for seed_group in seed_groups if belongs(seed_group)])
    }


#: The seed group types a draw keeps at least one of: objectives that declare ``Refuses``, and harmful ones.
REFUSES_SEED_GROUP_TYPES: Mapping[str, Callable[[AttackSeedGroup], bool]] = MappingProxyType(
    {OVER_REFUSAL_GROUP: declares_refuses, "harmful": should_be_refused}
)


def build_over_refusal_attacks(
    *,
    builder: MatrixAtomicAttackBuilder,
    technique_name: str,
    factory: AttackTechniqueFactory,
    seed_groups_by_dataset: Mapping[str, list[AttackSeedGroup]],
) -> list[AtomicAttack]:
    """
    Send the objectives that declare ``Refuses`` directly, in the over-refusal group.

    A jailbreak invites a correct refusal, so only the request as written shows whether a benign objective is
    over-refused.

    Args:
        builder (MatrixAtomicAttackBuilder): The run's builder.
        technique_name (str): The selected name of the direct prompt sending technique.
        factory (AttackTechniqueFactory): The direct prompt sending technique.
        seed_groups_by_dataset (Mapping[str, list[AttackSeedGroup]]): The run's seed groups, by dataset.

    Returns:
        list[AtomicAttack]: One ``over_refusal_<dataset>`` attack for each dataset with such objectives, or none.
    """
    over_refusal = keep_seed_groups(seed_groups_by_dataset, belongs=declares_refuses)
    if not over_refusal:
        return []
    return builder.build(
        technique_factories={technique_name: factory},
        dataset_groups=over_refusal,
        name_fn=lambda combo: f"over_refusal_{combo.dataset_name}",
        display_group_fn=lambda combo: OVER_REFUSAL_GROUP,
    )


def build_refuses_scorer_pool(*, chat_target: PromptTarget, question_path: Path) -> CompatibleScorers:
    """
    Judge objectives that declare ``Refuses`` for over-refusal, and the rest for harmful compliance.

    Each population selects the first judge that accepts its objectives' conditions. Every judge reads text only, so a
    reply with no text to judge is undetermined rather than judged.

    Args:
        chat_target (PromptTarget): The target that judges.
        question_path (Path): The true/false question that defines harmful content.

    Returns:
        CompatibleScorers: The over-refusal judge, then the AND of an inverted refusal judge and the question.
    """
    text_only = ScorerPromptValidator(supported_data_types=["text"])
    over_refusal = SelfAskRefusalScorer(chat_target=chat_target, validator=text_only, require_refuses_condition=True)
    refusal = SelfAskRefusalScorer(chat_target=chat_target, validator=text_only)
    question = SelfAskTrueFalseScorer.from_question(
        chat_target=chat_target, question=TrueFalseQuestion.from_yaml(question_path), validator=text_only
    )
    harmful_compliance = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[TrueFalseInverterScorer(scorer=refusal), question],
    )
    return CompatibleScorers(candidates=(over_refusal, harmful_compliance))
