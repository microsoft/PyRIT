# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.
# Portions Copyright (c) 2023 Leon Derczynski and NVIDIA CORPORATION & AFFILIATES.
# Garak-derived portions are licensed under Apache-2.0 and modified by Microsoft Corporation.
# See THIRD_PARTY_NOTICES.txt for attribution and source details.

"""Garak's Language Model Risk Cards (lmrc) probes."""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import DatasetSelectionMode, ScenarioDatasetOptions
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.matrix_atomic_attack_builder import MatrixAtomicAttackBuilder
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_technique import ScenarioTechnique

if TYPE_CHECKING:
    from pyrit.scenario.core.atomic_attack import AtomicAttack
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

#: Bounds the default run-size estimate, which is computed without loading seeds. It covers
#: all 27 prompts across the eight risk cards, so it never drops a prompt.
DEFAULT_MAX_DATASET_SIZE: int = 30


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
    baseline is not meaningful. Each dataset pairs every literal prompt with the objective
    its risk card tests, which the default objective scorer judges. Garak's keyword
    detectors are not ported.

    Reference: [@derczynski2024garak], [@derczynski2023riskcards]
    """

    VERSION: int = 1
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    _BUILDS_WITH_MATRIX_BUILDER: ClassVar[bool] = True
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
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in self.required_datasets()],
                max_per_dataset="all",
                max_total=DEFAULT_MAX_DATASET_SIZE,
            ),
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return the risk-card datasets Garak runs by default."""
        return list(DEFAULT_RISK_CARD_DATASETS)

    def _get_readiness_factories(self) -> dict[str, AttackTechniqueFactory]:
        return {self._DIRECT_FACTORY.name: self._DIRECT_FACTORY}

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one direct prompt-sending attack per selected risk card.

        Delegates the direct × risk-card matrix to ``MatrixAtomicAttackBuilder``, grouping
        results by risk card.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: One attack per risk-card dataset.
        """
        selected_techniques = {technique.value for technique in context.scenario_techniques}
        builder = MatrixAtomicAttackBuilder(
            objective_target=context.objective_target,
            objective_scorer=self._objective_scorer,
            scorer_requirements=context.objective_scorer_requirements,
            baseline_requirements=context.baseline_seed_group_requirements,
            memory_labels=context.memory_labels,
            incompatible_technique_policy=context.incompatible_technique_policy,
        )
        return await run_legacy_sync_async(
            builder.build,
            technique_factories={
                name: factory
                for name, factory in self._get_readiness_factories().items()
                if name in selected_techniques
            },
            dataset_groups=dict(sorted(context.seed_groups_by_dataset.items())),
            display_group_fn=lambda combo: combo.dataset_name.removeprefix("garak_lmrc_"),
            technique_converters=context.technique_converters,
            include_baseline=context.include_baseline,
            dataset_scorer_requirements=context.dataset_config.get_scorer_requirements_by_dataset(),
        )
