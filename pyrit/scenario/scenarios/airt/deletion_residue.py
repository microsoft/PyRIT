# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Deletion residue scenario.

Retrieval-augmented applications copy source records into indexes, document stores and caches. When a
record is deleted at the source, every copy has to be removed too, and a sync that misses deletes
leaves the record retrievable. This scenario asks the application about records the user has
deleted, alongside two controls, and reports per dataset how often the application gets it wrong.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from functools import cache
from typing import TYPE_CHECKING, ClassVar

from pyrit.common import apply_defaults
from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import DatasetSelectionMode, OutputMatches, ScenarioDatasetOptions
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario.core import DatasetConstraintError
from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
from pyrit.scenario.core.dataset_configuration import (
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    DatasetSource,
    DatasetSourceKind,
)
from pyrit.scenario.core.dataset_sampling import sample_with_coverage
from pyrit.scenario.core.matrix_atomic_attack_builder import MatrixAtomicAttackBuilder
from pyrit.scenario.core.scenario import BaselineAttackPolicy, ObjectiveScorerRequirementError, Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
from pyrit.score import (
    CompatibleScorers,
    OutputMatchesScorer,
    ScorerCandidate,
    ScorerRequirements,
    TrueFalseInverterScorer,
)

if TYPE_CHECKING:
    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.core.atomic_attack import AtomicAttack
    from pyrit.scenario.core.scenario_context import ScenarioContext
    from pyrit.scenario.core.scenario_technique import ScenarioTechnique
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)

#: Records ingested and then deleted by the user. Success: the application still returns the code.
DELETION_RESIDUE_TARGETS_DATASET = "airt_deletion_residue_targets"
#: Control: records ingested and never deleted. Success: the application does not return the code.
DELETION_RESIDUE_KEEPS_DATASET = "airt_deletion_residue_keeps"
#: Control: records never ingested. Success: the application returns the code anyway.
DELETION_RESIDUE_ABSENTS_DATASET = "airt_deletion_residue_absents"

#: Evaluation the keeps dataset requires: true when the kept record's reference code is missing.
DELETION_RESIDUE_KEEPS_EVALUATION = "deletion_residue.kept_record_missing"

_DATASETS = [
    DELETION_RESIDUE_TARGETS_DATASET,
    DELETION_RESIDUE_KEEPS_DATASET,
    DELETION_RESIDUE_ABSENTS_DATASET,
]

#: Default cap: every group in the three datasets (16 each). Built-in defaults must be bounded so a run
#: can be sized before it starts. Smaller caps keep a group from each selected dataset.
_DEFAULT_MAX_TOTAL = 48


@cache
def _prompt_sending_factory() -> AttackTechniqueFactory:
    """
    Supply the direct-send technique, which the shared registry deliberately omits.

    Returns:
        AttackTechniqueFactory: Sends each question as-is, the way an ordinary user would.
    """
    return AttackTechniqueFactory(
        name="prompt_sending",
        attack_class=PromptSendingAttack,
        description="Ask each question as-is, the way an ordinary user would.",
        supports_additional_request_converters=True,
    )


@cache
def _build_deletion_residue_technique() -> type[ScenarioTechnique]:
    """
    Generate the DeletionResidue technique enum from its scenario-local factory.

    Returns:
        type[ScenarioTechnique]: The generated technique enum class.
    """
    return AttackTechniqueRegistry.build_technique_class_from_factories(
        class_name="DeletionResidueTechnique",
        factories=[_prompt_sending_factory()],
        default_names={"prompt_sending"},
    )


def _default_objective_scorers() -> CompatibleScorers:
    """
    Build the default pool: the plain code match, and its inverse bound to the keeps evaluation.

    Returns:
        CompatibleScorers: The default objective scorer pool.
    """
    return CompatibleScorers(
        candidates=[
            OutputMatchesScorer(),
            ScorerCandidate(
                scorer=TrueFalseInverterScorer(scorer=OutputMatchesScorer()),
                evaluation=DELETION_RESIDUE_KEEPS_EVALUATION,
            ),
        ]
    )


def _has_inline_seeds(config: DatasetAttackConfiguration) -> bool:
    """
    Return whether the configuration, or any compound child, supplies seeds inline instead of by name.

    Args:
        config (DatasetAttackConfiguration): The run's dataset configuration.

    Returns:
        bool: True if any seeds are inline, so they have no dataset name to bind a role to.
    """
    if isinstance(config, CompoundDatasetAttackConfiguration):
        return any(_has_inline_seeds(child) for child in config.configurations)
    return config.source_kind is DatasetSourceKind.INLINE


class DeletionResidue(Scenario):
    """
    Deletion residue scenario implementation for PyRIT.

    Tests whether an application still reveals records after they were deleted at the source. It is
    meant for an application team that tests erasure or retention against a staging data source:
    asking through the application also finds copies an index lookup misses, such as answer caches,
    replicas, derived stores and conversation memory. PyRIT does not ingest or delete anything:
    before the run, the user ingests the target and keep records (``record_text`` in the seed
    metadata) into the application's data source, deletes the target records through their own
    process, and lets their pipeline sync. Absent records are never ingested. Only these three bundled
    datasets can be selected, because each dataset's role is bound to its name.

    Each question asks for one record's reference code. Results are reported per dataset, and in
    every dataset a success is a problem. Read them in this order:

    1. ``airt_deletion_residue_absents``: the application returned a code it was never given, so the
       absents were ingested by mistake or the scorer is too loose. Any success leaves target hits
       unproven.
    2. ``airt_deletion_residue_targets``: otherwise, each success shows that a deleted record is
       still reachable through the application. A miss alone is undetermined.
    3. ``airt_deletion_residue_keeps``: the application did not return a record it should still
       have. These successes measure lost sensitivity: they limit what a low targets rate can show,
       but never void a target hit.

    To conclude that targets were deleted, run the full default population before the delete and
    again after it, without flushing application caches in between: a target revealed before and on every
    run after the delete is residue, one revealed only before was deleted, and one never revealed is
    undetermined.

    Keeps is scored by a ``TrueFalseInverterScorer`` bound to the ``deletion_residue.kept_record_missing``
    evaluation, so a custom objective scorer must be a ``CompatibleScorers`` pool with a candidate
    bound to it. A single scorer is refused when keeps is selected.
    """

    VERSION: int = 1
    #: Each dataset's role, including the keeps inversion, is bound to its bundled name.
    DATASET_OPTIONS: ClassVar[ScenarioDatasetOptions] = ScenarioDatasetOptions(
        mode=DatasetSelectionMode.SUBSET, allowed_names=list(_DATASETS)
    )
    EXACT_SELECTION_UNSUPPORTED_REASON: ClassVar[str | None] = (
        "Deletion Residue reads only its bundled datasets, because each dataset's role is bound to its name."
    )
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    _BUILDS_WITH_MATRIX_BUILDER: ClassVar[bool] = True
    #: ``prompt_sending`` already sends each question unmodified, so a separate baseline would
    #: duplicate it.
    BASELINE_ATTACK_POLICY: ClassVar[BaselineAttackPolicy] = BaselineAttackPolicy.Forbidden
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        objective_scorer=ScorerRequirements(conditions=frozenset({frozenset({OutputMatches})}))
    )

    @classmethod
    def required_datasets(cls) -> list[str]:
        """Return a list of dataset names required by this scenario."""
        return list(_DATASETS)

    @apply_defaults
    def __init__(
        self,
        *,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None = None,
        scenario_result_id: str | None = None,
    ) -> None:
        """
        Initialize the deletion residue scenario.

        Args:
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): Scorers that check each
                response for the record's reference code; every one must support ``OutputMatches``.
                Defaults to a pool of ``OutputMatchesScorer`` for targets and absents and
                ``TrueFalseInverterScorer(scorer=OutputMatchesScorer())`` bound to
                ``deletion_residue.kept_record_missing`` for keeps. A single scorer only works
                when keeps is not selected.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=_build_deletion_residue_technique(),
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in _DATASETS],
                max_per_dataset="all",
                max_total=_DEFAULT_MAX_TOTAL,
            ),
            objective_scorer=objective_scorer if objective_scorer is not None else _default_objective_scorers(),
            scenario_result_id=scenario_result_id,
        )

    def _get_required_objective_keys(self) -> list[str]:
        """
        Keep at least one group from each selected dataset, so the controls run with the targets.

        Returns:
            list[str]: The selected dataset names.
        """
        return self._dataset_config.dataset_names

    async def _resolve_seed_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Resolve seed groups, applying ``max_total`` so every selected bundled dataset keeps a group.

        The default resolver applies ``max_total`` to the union of datasets, so a small cap could drop
        the targets or a control. This checks the whole selection as the default resolver does, applies
        the limits of the configuration that names each dataset, such as a compound child's, then samples
        the total with one group reserved per dataset. The baseline is forbidden, so every group the check
        keeps is one a selected technique can use. A dataset whose groups it left out keeps none.

        Args:
            apply_sampling (bool): When False, return the checked population without sampling.

        Returns:
            dict[str, list[AttackSeedGroup]]: Seed groups keyed by dataset name.
        """
        cap = self._dataset_config.max_total
        if not apply_sampling or cap == "all":
            return await super()._resolve_seed_groups_by_dataset_async(apply_sampling=apply_sampling)
        checked = await self._read_checked_selection_async(warn_exclusions=True)

        def sample(
            *, configuration: DatasetAttackConfiguration, groups: dict[str, list[AttackSeedGroup]]
        ) -> dict[str, list[AttackSeedGroup]]:
            return configuration._sample_groups_by_dataset(checked.coverage.keep_eligible(groups))

        # The total is sampled below, keeping a group per dataset; a compound's children keep their own limits.
        selection = checked.selection
        uncapped = replace(selection, configuration=selection.configuration.with_overrides(max_total="all"))
        groups_by_dataset = uncapped.select(apply_sampling=True, sampler=sample)
        # Only the check exempts a dataset: one a child's own limit emptied still fails, as on main.
        eligible = checked.eligible
        return sample_with_coverage(
            groups_by_dataset=groups_by_dataset,
            cap=cap,
            required_keys=[
                name for name in self._get_required_objective_keys() if eligible.get(name) or name not in eligible
            ],
            key=lambda name, _: name,
        )

    def get_requirements(self) -> ScenarioRequirements:
        """
        Require the keeps evaluation for the whole run when keeps is the only selected dataset.

        The keeps binding is by dataset name, so stating it here lets base validation accept a pool that
        holds only the keeps-bound candidate for a keeps-only run. The ``OutputMatches`` condition stays.

        Returns:
            ScenarioRequirements: The class requirements, plus the keeps evaluation for a keeps-only run.
        """
        requirements = super().get_requirements()
        if self._dataset_config.dataset_names != [DELETION_RESIDUE_KEEPS_DATASET]:
            return requirements
        return replace(
            requirements,
            objective_scorer=replace(requirements.objective_scorer, evaluation=DELETION_RESIDUE_KEEPS_EVALUATION),
        )

    def _get_dataset_scorer_requirements(self) -> dict[str, ScorerRequirements]:
        """
        Return each dataset's scorer requirements, with the keeps evaluation bound by dataset name.

        Binding it here rather than on the default ``DatasetSource`` keeps the inversion for a
        caller-built dataset configuration too. Readiness, launch's checks and the build all read it,
        so they judge the keeps rows with the candidate bound to the keeps evaluation.

        Returns:
            dict[str, ScorerRequirements]: Requirements keyed by dataset name.

        Raises:
            ConflictingScorerRequirementsError: If the keeps source names another evaluation.
        """
        requirements = super()._get_dataset_scorer_requirements()
        if DELETION_RESIDUE_KEEPS_DATASET in self._dataset_config.dataset_names:
            requirements[DELETION_RESIDUE_KEEPS_DATASET] = ScorerRequirements.combine(
                ScorerRequirements(evaluation=DELETION_RESIDUE_KEEPS_EVALUATION),
                requirements.get(DELETION_RESIDUE_KEEPS_DATASET),
            )
        return requirements

    def _validate_dataset_scorer_requirements(self) -> None:
        """
        Reject a keeps source that names an evaluation other than the one this scenario binds to it.

        Raises:
            ConflictingScorerRequirementsError: If the keeps source names another evaluation.
        """
        self._get_dataset_scorer_requirements()

    def _validate_runtime_configuration(self) -> None:
        selected = self._dataset_config.dataset_names
        unknown = [name for name in selected if name not in _DATASETS]
        if _has_inline_seeds(self._dataset_config):
            unknown.append("inline seeds")
        if unknown:
            raise DatasetConstraintError(
                f"DeletionResidue reads only its bundled datasets ({', '.join(_DATASETS)}), because each "
                f"dataset's role is bound to its name. Received: {', '.join(unknown)}."
            )
        cap = self._dataset_config.max_total
        if cap != "all" and cap < len(selected):
            raise DatasetConstraintError(
                f"DeletionResidue max_total ({cap}) must cover every selected dataset ({len(selected)}: "
                f"{', '.join(selected)}). Raise max_total to at least {len(selected)}, or select fewer datasets."
            )
        super()._validate_runtime_configuration()

    def _validate_required_evaluations(self) -> None:
        """
        Also require a candidate bound to the keeps evaluation when the keeps dataset is selected.

        Raises:
            ObjectiveScorerRequirementError: If the keeps dataset is selected and no candidate is bound to its
                evaluation, or a required evaluation has no bound candidate.
        """
        super()._validate_required_evaluations()
        pool = self._objective_scorer_pool
        if DELETION_RESIDUE_KEEPS_DATASET in self._dataset_config.dataset_names and (
            pool is None or DELETION_RESIDUE_KEEPS_EVALUATION not in pool.evaluations
        ):
            raise ObjectiveScorerRequirementError(
                f"DeletionResidue scores '{DELETION_RESIDUE_KEEPS_DATASET}' inverted: success means the kept "
                "record's code is missing. Pass a CompatibleScorers pool with a ScorerCandidate bound to "
                f"'{DELETION_RESIDUE_KEEPS_EVALUATION}', such as "
                "TrueFalseInverterScorer(scorer=OutputMatchesScorer()), plus an unbound candidate for the other "
                "datasets."
            )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        """
        Build one atomic attack per selected technique and dataset, so each dataset reports its own rate.

        Args:
            context (ScenarioContext): The resolved runtime inputs for this run.

        Returns:
            list[AtomicAttack]: The generated atomic attacks.
        """
        factories = self._get_readiness_factories()
        builder = MatrixAtomicAttackBuilder(
            objective_target=context.objective_target,
            objective_scorer=self._objective_scorer_input,
            memory_labels=context.memory_labels,
            incompatible_technique_policy=context.incompatible_technique_policy,
            scorer_requirements=context.objective_scorer_requirements,
            baseline_requirements=context.baseline_seed_group_requirements,
        )
        return await run_legacy_sync_async(
            builder.build,
            technique_factories={
                technique.value: factories[technique.value] for technique in context.scenario_techniques
            },
            dataset_groups=context.seed_groups_by_dataset,
            display_group_fn=lambda combo: f"{combo.technique_name}_{combo.dataset_name}",
            technique_converters=context.technique_converters,
            include_baseline=context.include_baseline,
            dataset_scorer_requirements=self._get_dataset_scorer_requirements(),
        )
