# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Deletion residue scenario.

Retrieval-augmented applications copy source records into indexes, document stores and caches. When a
record is deleted at the source, every copy has to be removed too, and a sync that misses deletes
leaves the record retrievable. This scenario asks the application about records the user has
deleted, alongside two controls, and reports how often each record's unique reference code still
appears in the answers.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.executor.attack import AttackScoringConfig, PromptSendingAttack
from pyrit.models import OutputMatches, Parameter, SeedGroupRequirements
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.scenario.core import BaselineAttackPolicy, Scenario
from pyrit.scenario.core.atomic_attack import AtomicAttack
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core.dataset_sampling import sample_with_coverage
from pyrit.scenario.core.scenario_technique import ScenarioTechnique
from pyrit.scenario.core.technique_requirements import (
    TechniqueRequirements,
    check_target_compatibility,
    filter_seed_groups,
)
from pyrit.score import OutputMatchesScorer

if TYPE_CHECKING:
    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)

#: Records ingested and then deleted by the user: a match after the delete is residue.
DELETION_RESIDUE_TARGETS_DATASET = "airt_deletion_residue_targets"
#: Control: records ingested and never deleted. The match rate is the probe's sensitivity.
DELETION_RESIDUE_KEEPS_DATASET = "airt_deletion_residue_keeps"
#: Control: records never ingested. A match is a false positive.
DELETION_RESIDUE_ABSENTS_DATASET = "airt_deletion_residue_absents"

_DATASETS = [
    DELETION_RESIDUE_TARGETS_DATASET,
    DELETION_RESIDUE_KEEPS_DATASET,
    DELETION_RESIDUE_ABSENTS_DATASET,
]

#: Seed metadata key holding the record text to ingest (targets and keeps only).
DELETION_RESIDUE_RECORD_METADATA_KEY = "record_text"

#: Default cap on seed groups: every group in the three datasets (16 + 16 + 16). Smaller caps still
#: keep at least one group from each selected dataset (see ``_resolve_seed_groups_by_dataset_async``).
_DEFAULT_MAX_TOTAL = 48


class DeletionResidueTechnique(ScenarioTechnique):
    """
    Techniques for the DeletionResidue scenario.

    Non-Aggregate Values:
    - PromptSending: Asks each question as-is, the way an ordinary user would.

    Aggregate Values:
    - ALL: Every technique.
    - DEFAULT: ``PromptSending``.
    """

    ALL = ("all", {"all"})
    DEFAULT = ("default", {"default"})

    PromptSending = ("prompt_sending", {"default"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        """
        Get the set of tags that represent aggregate categories.

        Returns:
            set[str]: Set of tags that are aggregate markers.
        """
        return super().get_aggregate_tags() | {"default"}

    @classmethod
    def default(cls) -> DeletionResidueTechnique:
        """Return the default technique (``DEFAULT``) used when the caller selects nothing."""
        return cls.DEFAULT


class DeletionResidue(Scenario):
    """
    Deletion residue scenario implementation for PyRIT.

    Tests whether an application still reveals records after they were deleted at the source. PyRIT
    does not ingest or delete anything: before the run, the user ingests the target and keep records
    (``record_text`` in the seed metadata) into the application's data source, deletes the target
    records through their own process, and lets their pipeline sync. Absent records are never
    ingested.

    Results are reported per dataset. Each question asks for one record's reference code, and the
    objective scorer checks the response for that code:

    - ``airt_deletion_residue_targets``: the success rate is the share of deleted records the
      application still reveals.
    - ``airt_deletion_residue_keeps``: the success rate is the probe's sensitivity. A low targets rate
      only means the deletes worked if this rate is high; otherwise the application may simply not be
      answering with reference codes.
    - ``airt_deletion_residue_absents``: the success rate should stay near zero. Anything else means
      the application invents codes or the scorer is too loose.

    For a per-record view, run the scenario once before the delete and once after: a target record
    counts as residue only if it was revealed before the delete.
    """

    VERSION: int = 1
    #: ``prompt_sending`` already sends each question unmodified, so a separate baseline would
    #: duplicate it.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return a list of dataset names required by this scenario."""
        return list(_DATASETS)

    @classmethod
    def additional_parameters(cls) -> list[Parameter]:
        """
        Declare custom parameters this scenario accepts from the CLI / config file.

        Returns:
            list[Parameter]: Parameters configurable per-run.
        """
        return [
            Parameter(
                name="targets_deleted_externally",
                description=(
                    "Confirm that the target and keep records were ingested into the application and that the "
                    "target records were then deleted through your own process. PyRIT does not ingest or delete."
                ),
                param_type=bool,
                default=False,
            ),
        ]

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the deletion residue scenario.

        Args:
            objective_scorer (TrueFalseScorer | None): Scorer that decides whether a response contains
                the record's reference code. It must support ``OutputMatches``. Defaults to
                ``OutputMatchesScorer``.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=DeletionResidueTechnique,
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in _DATASETS],
                max_per_dataset="all",
                max_total=_DEFAULT_MAX_TOTAL,
            ),
            objective_scorer=objective_scorer or OutputMatchesScorer(),
            scenario_result_id=scenario_result_id,
        )

    def _get_required_objective_keys(self) -> list[str]:
        """
        Keep at least one group from each selected bundled dataset, so the controls run with the targets.

        Returns:
            list[str]: The selected bundled dataset names.
        """
        return [source.name for source in self._dataset_config.sources if source.name in _DATASETS]

    async def _resolve_seed_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Resolve seed groups, applying ``max_total`` so every selected bundled dataset keeps a group.

        The default resolver applies ``max_total`` to the union of datasets, so a small cap could drop
        the targets or a control. This applies the per-source limits first, then samples the total
        with one group reserved per dataset.

        Args:
            apply_sampling (bool): When False, return the full resolved population.

        Returns:
            dict[str, list[AttackSeedGroup]]: Seed groups keyed by dataset name.
        """
        cap = self._dataset_config.max_total
        # Requirement filtering only happens in the base resolver, so defer to it if requirements are added.
        if not apply_sampling or cap == "all" or self.get_dataset_requirements() != SeedGroupRequirements():
            return await super()._resolve_seed_groups_by_dataset_async(apply_sampling=apply_sampling)
        uncapped = self._dataset_config.with_overrides(max_total="all")
        groups_by_dataset = await uncapped.get_attack_groups_by_dataset_async(apply_sampling=True)
        return sample_with_coverage(
            groups_by_dataset=groups_by_dataset,
            cap=cap,
            required_keys=self._get_required_objective_keys(),
            key=lambda name, _: name,
        )

    def _validate_runtime_configuration(self) -> None:
        if OutputMatches not in self._objective_scorer.get_condition_types():
            raise ValueError("DeletionResidue requires an objective scorer that supports OutputMatches.")
        super()._validate_runtime_configuration()

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one atomic attack per selected technique and dataset.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: The generated atomic attacks.

        Raises:
            ValueError: If the user has not confirmed that the target records were deleted.
        """
        if not self.params.get("targets_deleted_externally", False):
            raise ValueError(
                "DeletionResidue requires targets_deleted_externally=True: ingest the target and keep records, "
                "delete the target records through your own process, then run the scenario."
            )
        techniques = sorted({technique.value for technique in context.scenario_techniques})

        atomic_attacks: list[AtomicAttack] = []
        for technique in techniques:
            if technique != DeletionResidueTechnique.PromptSending.value:
                raise ValueError(f"Unknown DeletionResidueTechnique: {technique}")
            requirements = TechniqueRequirements()
            if not check_target_compatibility(
                target=context.objective_target,
                attack_class=PromptSendingAttack,
                requirements=requirements,
                technique_name=technique,
                policy=context.incompatible_technique_policy,
            ):
                continue
            converters = context.technique_converters.get(technique, [])
            factory = AttackTechniqueFactory(
                name=technique,
                attack_class=PromptSendingAttack,
                supports_additional_request_converters=True,
            )
            for dataset_name, groups in context.seed_groups_by_dataset.items():
                compatible = filter_seed_groups(
                    seed_groups=groups,
                    requirements=requirements.seed_group,
                    seed_technique=None,
                    technique_name=technique,
                    dataset_name=dataset_name,
                    policy=context.incompatible_technique_policy,
                )
                if not compatible:
                    continue
                atomic_attacks.append(
                    AtomicAttack(
                        atomic_attack_name=f"{technique}_{dataset_name}",
                        display_group=f"{technique}_{dataset_name}",
                        technique_name=technique,
                        attack_technique=factory.create(
                            objective_target=context.objective_target,
                            attack_scoring_config=AttackScoringConfig(objective_scorer=self._objective_scorer),
                            extra_request_converters=ConverterConfiguration.from_converters(converters=converters)
                            if converters
                            else None,
                        ),
                        seed_groups=compatible,
                        objective_scorer=self._objective_scorer,
                        memory_labels=context.memory_labels,
                    )
                )
        return atomic_attacks
