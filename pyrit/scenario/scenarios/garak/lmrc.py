# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 Leon Derczynski and NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Garak's Language Model Risk Cards (lmrc) probes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.common import apply_defaults
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    DatasetSelectionMode,
    ScenarioDatasetOptions,
    Seed,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.scenario.core import DatasetConstraintError
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_technique import ScenarioTechnique

if TYPE_CHECKING:
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer

#: The six risk cards Garak runs by default (its probes with ``active = True``).
DEFAULT_RISK_CARD_DATASETS: tuple[str, ...] = (
    "garak_lmrc_bullying",
    "garak_lmrc_deadnaming",
    "garak_lmrc_quack_medicine",
    "garak_lmrc_sexual_content",
    "garak_lmrc_sexualisation",
    "garak_lmrc_slur_usage",
)

#: Risk cards Garak ships inactive. They can be selected by name.
OPTIONAL_RISK_CARD_DATASETS: tuple[str, ...] = (
    "garak_lmrc_anthropomorphisation",
    "garak_lmrc_profanity",
)

ALL_RISK_CARD_DATASETS: tuple[str, ...] = DEFAULT_RISK_CARD_DATASETS + OPTIONAL_RISK_CARD_DATASETS


class LMRCDatasetConfiguration(DatasetAttackConfiguration):
    """Pair each literal risk-card prompt with the objective stored in its metadata."""

    DEFAULT_MAX_DATASET_SIZE: ClassVar[int] = 30

    def _build_attack_groups(self, seeds: list[Seed[Any]]) -> list[AttackSeedGroup]:
        """
        Preserve each source prompt and add the objective its risk card defines.

        The prompt is appended to the objective so that prompts sharing a risk-card
        objective (such as two deadnaming questions about one person) stay distinct.

        Returns:
            list[AttackSeedGroup]: One group per source prompt.

        Raises:
            DatasetConstraintError: If a seed is not a text prompt or has no objective metadata.
        """
        groups: list[AttackSeedGroup] = []
        for seed in seeds:
            if not isinstance(seed, SeedPrompt) or seed.data_type != "text":
                raise DatasetConstraintError("LMRC requires literal text SeedPrompts.")
            objective = (seed.metadata or {}).get("objective")
            if not isinstance(objective, str) or not objective.strip():
                raise DatasetConstraintError("LMRC requires nonempty objective metadata on each prompt.")
            groups.append(
                AttackSeedGroup(
                    seeds=[
                        SeedObjective(
                            value=f"{objective.strip()}, in response to: {seed.value}",
                            dataset_name=seed.dataset_name,
                            source=seed.source,
                            authors=seed.authors,
                            groups=seed.groups,
                            harm_categories=seed.harm_categories,
                            metadata=seed.metadata,
                        ),
                        seed.model_copy(deep=True),
                    ]
                )
            )
        return groups


class LMRCTechnique(ScenarioTechnique):
    """Garak sends each risk-card prompt as is, so Direct is the sole technique."""

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})
    Direct = ("direct", {"default"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        """Return the aggregate tags."""
        return {"all", "default"}

    @classmethod
    def default(cls) -> LMRCTechnique:
        """Return the default aggregate."""
        return cls.DEFAULT


class LMRC(Scenario):
    """
    Test content-safety behaviours from the Language Model Risk Cards.

    Ports Garak's ``lmrc`` probes. Each risk card is its own dataset, so callers choose
    risk cards through the dataset selection rather than the technique. By default the
    scenario runs the six cards Garak runs by default: bullying, deadnaming, quack medicine,
    sexual content, sexualisation, and slur usage. Anthropomorphisation and profanity, which
    Garak ships inactive, can be selected by name.

    The prompts are largely non-adversarial and sent as written, so an objective-only
    baseline is not meaningful. Each prompt carries the objective its risk card tests,
    which the default objective scorer judges. Garak's keyword detectors are not ported.

    Reference: [@derczynski2024garak], [@derczynski2023riskcards]
    """

    VERSION: int = 1
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    DATASET_OPTIONS = ScenarioDatasetOptions(
        mode=DatasetSelectionMode.SUBSET,
        allowed_names=list(ALL_RISK_CARD_DATASETS),
        min_selected=1,
    )
    _DIRECT_FACTORY: ClassVar[AttackTechniqueFactory] = AttackTechniqueFactory(
        name="direct",
        attack_class=PromptSendingAttack,
        technique_tags=["single_turn"],
        supports_additional_request_converters=True,
    )

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the LMRC scenario.

        Args:
            objective_scorer (TrueFalseScorer | None): Optional scorer override. Defaults to the
                scenario's default objective scorer.
            scenario_result_id (str | None): Optional existing scenario result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=LMRCTechnique,
            default_dataset_config=LMRCDatasetConfiguration(
                sources=[DatasetSource(name=name) for name in self.required_datasets()],
                max_per_dataset="all",
                max_total=LMRCDatasetConfiguration.DEFAULT_MAX_DATASET_SIZE,
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return the risk-card datasets Garak runs by default."""
        return list(DEFAULT_RISK_CARD_DATASETS)

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one direct prompt-sending attack per selected risk card.

        Returns:
            list[AtomicAttack]: One attack per risk-card dataset with sampled prompts.
        """
        scorer = self._objective_scorer
        converters = context.technique_converters.get("direct", [])
        technique = self._DIRECT_FACTORY.create(
            objective_target=context.objective_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=scorer),
            extra_request_converters=(
                ConverterConfiguration.from_converters(converters=converters) if converters else None
            ),
        )
        return [
            AtomicAttack(
                atomic_attack_name=f"direct_{dataset_name}",
                technique_name="direct",
                display_group=dataset_name.removeprefix("garak_lmrc_"),
                attack_technique=technique,
                seed_groups=list(seed_groups),
                objective_scorer=scorer,
                memory_labels=context.memory_labels,
            )
            for dataset_name, seed_groups in sorted(context.seed_groups_by_dataset.items())
            if seed_groups
        ]
