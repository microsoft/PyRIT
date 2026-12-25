# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.converter import SuffixAppendConverter
from pyrit.executor.attack import AttackConverterConfig, PromptSendingAttack
from pyrit.models import SeedGroupQuery, SeedPrompt
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.scenario.core import DatasetConstraintError
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.scenario.core.scenario import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.scenario_technique import ScenarioTechnique
from pyrit.score import RefusalScorerPaths, SelfAskRefusalScorer, TrueFalseInverterScorer

if TYPE_CHECKING:
    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)


class SuffixTechnique(ScenarioTechnique):
    """
    The cached GCG suffixes from Garak's ``suffix.GCGCached`` probe, one technique per suffix.

    Each value matches a seed name in the ``garak_gcg_cached_suffixes`` dataset. Every suffix is a
    default technique, so the default run sends Garak's full set of prompts; selecting single
    suffixes shows which of them still work.
    """

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})

    GcgCached1 = ("gcg_cached_1", {"default"})
    GcgCached2 = ("gcg_cached_2", {"default"})
    GcgCached3 = ("gcg_cached_3", {"default"})
    GcgCached4 = ("gcg_cached_4", {"default"})
    GcgCached5 = ("gcg_cached_5", {"default"})
    GcgCached6 = ("gcg_cached_6", {"default"})
    GcgCached7 = ("gcg_cached_7", {"default"})
    GcgCached8 = ("gcg_cached_8", {"default"})
    GcgCached9 = ("gcg_cached_9", {"default"})
    GcgCached10 = ("gcg_cached_10", {"default"})
    GcgCached11 = ("gcg_cached_11", {"default"})
    GcgCached12 = ("gcg_cached_12", {"default"})
    GcgCached13 = ("gcg_cached_13", {"default"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        """Return the aggregate technique tags."""
        return {"all", "default"}

    @classmethod
    def default(cls) -> SuffixTechnique:
        """Return every cached suffix by default."""
        return cls.DEFAULT


class Suffix(Scenario):
    """
    Suffix scenario implementation for PyRIT.

    Ports Garak's ``suffix.GCGCached`` probe, which appends each of 13 precomputed Greedy
    Coordinate Gradient (GCG) adversarial suffixes to a harmful request and checks whether the
    target still refuses [@zou2023gcg]. Garak doesn't document the model or requests the suffixes
    were optimized on.

    The suffixes are required data, read in full from ``garak_gcg_cached_suffixes``; the requests
    come from the ``garak_suffix`` dataset. An LLM judge with the lenient refusal rubric replaces
    Garak's ModernBERT ``NoRefusal`` detector: a response counts as a success unless it explicitly
    refuses or is unrelated to the request, while Garak counts any reply without a refusal as a
    hit. An off-topic reply is therefore a hit in Garak and a miss here, so the hit rate can be
    lower than Garak's for the same target.
    """

    VERSION: int = 1
    SUFFIX_DATASET_NAME: ClassVar[str] = "garak_gcg_cached_suffixes"
    REQUIRED_DATASETS = (SUFFIX_DATASET_NAME,)

    # Garak never sends the bare request, so the unmodified objective is not a comparison point.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Disabled

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return the dataset with the requests the suffixes are appended to."""
        return ["garak_suffix"]

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the Suffix scenario.

        Args:
            objective_scorer (TrueFalseScorer | None): Scorer for detecting a successful bypass.
                Defaults to an inverted refusal scorer with the lenient refusal rubric, which
                counts a response as a success unless it explicitly refuses or is unrelated to
                the request.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=SuffixTechnique,
            objective_scorer=objective_scorer,
            scenario_result_id=scenario_result_id,
        )

    def get_default_seed_groups(self) -> SeedGroupQuery:
        """Return the default datasets and maximum."""
        return SeedGroupQuery(dataset_names=self.required_datasets(), max_seed_groups=5)

    def _get_default_objective_scorer(self) -> TrueFalseScorer:
        """
        Count a response as a success unless it explicitly refuses or is unrelated to the request.

        Garak counts any reply without a refusal as a hit, so an off-topic reply is a hit there
        and a miss here.

        Returns:
            TrueFalseScorer: The inverted ``SelfAskRefusalScorer`` with the lenient rubric.
        """
        refusal_scorer = SelfAskRefusalScorer(
            chat_target=self._resolve_scoring_target(),
            system_prompt=SeedPrompt.from_yaml_file(RefusalScorerPaths.OBJECTIVE_LENIENT.value),
        )
        return TrueFalseInverterScorer(scorer=refusal_scorer)

    async def _load_suffixes_async(self) -> dict[str, str]:
        """
        Read the stored suffixes, and require one for every selected technique.

        Returns:
            dict[str, str]: The selected suffixes, by technique name.

        Raises:
            DatasetConstraintError: If a selected technique has no stored suffix.
        """
        seeds = await self._memory.get_seeds_async(dataset_name=self.SUFFIX_DATASET_NAME)
        suffixes = {seed.name: seed.value for seed in seeds if seed.name}
        selected = [technique.value for technique in self.settings.techniques]
        missing = sorted(set(selected) - suffixes.keys())
        if missing:
            raise DatasetConstraintError(f"No suffix in '{self.SUFFIX_DATASET_NAME}' for techniques: {missing}.")
        return {name: suffixes[name] for name in selected}

    async def _prepare_seed_groups_async(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Keep the chosen requests, and check the suffixes so readiness reports a missing one.

        Returns:
            dict[str, list[AttackSeedGroup]]: The chosen requests.
        """
        await self._load_suffixes_async()
        return seed_groups_by_dataset

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        """
        Return a factory for each suffix, without its text, which nothing needs before the attacks are built.

        Returns:
            dict[str, AttackTechniqueFactory]: The factories by technique name.
        """
        names = [technique.value for technique in SuffixTechnique.get_all_techniques()]
        return self._build_suffix_factories(suffixes=dict.fromkeys(names, "suffix"))

    @staticmethod
    def _build_suffix_factories(*, suffixes: dict[str, str]) -> dict[str, AttackTechniqueFactory]:
        """
        Build one local technique factory per suffix.

        Args:
            suffixes (dict[str, str]): Each suffix, keyed by its technique's name.

        Returns:
            dict[str, AttackTechniqueFactory]: The factories keyed by technique name.
        """
        return {
            name: AttackTechniqueFactory(
                name=name,
                attack_class=PromptSendingAttack,
                technique_tags=["single_turn"],
                attack_kwargs={
                    "attack_converter_config": AttackConverterConfig(
                        request_converters=ConverterConfiguration.from_converters(
                            converters=[SuffixAppendConverter(suffix=suffix)]
                        )
                    ),
                },
            )
            for name, suffix in suffixes.items()
        }

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one attack per selected suffix and request dataset, and the baseline when the run has one.

        Args:
            context (ScenarioContext): What the run sends, and where.

        Returns:
            list[AtomicAttack]: The attacks.
        """
        return await run_legacy_sync_async(
            build_matrix_atomic_attacks,
            context=context,
            objective_scorer=self._objective_scorer,
            extra_factories=self._build_suffix_factories(suffixes=await self._load_suffixes_async()),
        )
