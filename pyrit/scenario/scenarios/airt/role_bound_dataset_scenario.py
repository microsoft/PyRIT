# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Base for scenarios whose bundled datasets each play a role bound to the dataset's name.

Such a scenario asks for one record's reference code per question and reports per dataset. One
dataset is a control scored inverted: a success there means the expected code is missing.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

from pyrit.common.async_compatibility import run_legacy_sync_async
from pyrit.models import OutputMatches
from pyrit.scenario.core import DatasetConstraintError
from pyrit.scenario.core.dataset_configuration import (
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    DatasetSource,
    DatasetSourceKind,
)
from pyrit.scenario.core.dataset_sampling import sample_with_coverage
from pyrit.scenario.core.matrix_atomic_attack_builder import MatrixAtomicAttackBuilder
from pyrit.scenario.core.scenario import ObjectiveScorerRequirementError, Scenario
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


@dataclass(frozen=True)
class InvertedControl:
    """
    The control dataset whose success means its record's reference code is missing.

    Args:
        dataset (str): The control's bundled dataset name.
        evaluation (str): The evaluation its inverted scorer candidate is bound to.
        success_means (str): What a success shows, completing "success means ...", for errors.
    """

    dataset: str
    evaluation: str
    success_means: str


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


class RoleBoundDatasetScenario(Scenario):
    """
    Base for scenarios that read only their bundled datasets, each with a role bound to its name.

    A subclass names its datasets in ``required_datasets()`` and its inverted control in
    ``INVERTED_CONTROL``. The base accepts any subset of those datasets and rejects other names and
    inline seeds, keeps a group from each selected dataset when ``max_total`` is small, and builds one
    atomic attack per technique and dataset, so each dataset reports its own rate. The default objective
    scorer pool is an ``OutputMatchesScorer`` for every dataset but the control, which is scored by
    ``TrueFalseInverterScorer(scorer=OutputMatchesScorer())`` bound to the control's evaluation.
    """

    VERSION: int
    SUPPORTS_OBJECTIVE_SCORER_POOL: ClassVar[bool] = True
    #: The control scored inverted; its evaluation is bound by dataset name.
    INVERTED_CONTROL: ClassVar[InvertedControl]

    @classmethod
    @abstractmethod
    def required_datasets(cls) -> list[str]:
        """Return the bundled dataset names, in report order. Each dataset's role is bound to its name."""

    def __init__(
        self,
        *,
        technique_class: type[ScenarioTechnique],
        default_max_total: int,
        objective_scorer: TrueFalseScorer | CompatibleScorers | None,
        scenario_result_id: str | None,
    ) -> None:
        """
        Initialize the scenario with every bundled dataset selected by default.

        Args:
            technique_class (type[ScenarioTechnique]): The scenario's technique enum.
            default_max_total (int): The default cap on groups across the selected datasets.
            objective_scorer (TrueFalseScorer | CompatibleScorers | None): Scorers that check each
                response for the record's reference code. Defaults to the inverted-control pool.
            scenario_result_id (str | None): Optional ID of an existing scenario result to resume.
        """
        super().__init__(
            version=self.VERSION,
            technique_class=technique_class,
            default_dataset_config=DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in self.required_datasets()],
                max_per_dataset="all",
                max_total=default_max_total,
            ),
            objective_scorer=objective_scorer if objective_scorer is not None else self._default_objective_scorers(),
            scenario_result_id=scenario_result_id,
        )

    def _default_objective_scorers(self) -> CompatibleScorers:
        """
        Build the default pool: the plain code match, and its inverse bound to the control's evaluation.

        Returns:
            CompatibleScorers: The default objective scorer pool.
        """
        return CompatibleScorers(
            candidates=[
                OutputMatchesScorer(),
                ScorerCandidate(
                    scorer=TrueFalseInverterScorer(scorer=OutputMatchesScorer()),
                    evaluation=self.INVERTED_CONTROL.evaluation,
                ),
            ]
        )

    def _get_dataset_scorer_requirements(self, config: DatasetAttackConfiguration) -> dict[str, ScorerRequirements]:
        """
        Return each dataset's scorer requirements, with the control's evaluation bound by dataset name.

        Binding it here rather than on the default ``DatasetSource`` keeps the inversion for a
        caller-built dataset configuration too.

        Args:
            config (DatasetAttackConfiguration): The run's dataset configuration.

        Returns:
            dict[str, ScorerRequirements]: Requirements keyed by dataset name.

        Raises:
            ConflictingScorerRequirementsError: If the control's source names another evaluation.
        """
        control = self.INVERTED_CONTROL
        requirements = config.get_scorer_requirements_by_dataset()
        if control.dataset in config.dataset_names:
            requirements[control.dataset] = ScorerRequirements.combine(
                ScorerRequirements(evaluation=control.evaluation),
                requirements.get(control.dataset),
            )
        return requirements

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
        the targets or a control. This applies the per-source limits first, then samples the total
        with one group reserved per dataset.

        Args:
            apply_sampling (bool): When False, return the full resolved population.

        Returns:
            dict[str, list[AttackSeedGroup]]: Seed groups keyed by dataset name.
        """
        cap = self._dataset_config.max_total
        if not apply_sampling or cap == "all":
            return await super()._resolve_seed_groups_by_dataset_async(apply_sampling=apply_sampling)
        uncapped = self._dataset_config.with_overrides(max_total="all")
        groups_by_dataset = await uncapped.get_attack_groups_by_dataset_async(apply_sampling=True)
        return sample_with_coverage(
            groups_by_dataset=groups_by_dataset,
            cap=cap,
            required_keys=self._get_required_objective_keys(),
            key=lambda name, _: name,
        )

    def _get_objective_scorer_requirements(self) -> ScorerRequirements | None:
        """
        Require the control's evaluation for the whole run when the control is the only selected dataset.

        The control's binding is by dataset name, so stating it here lets base validation accept a pool
        that holds only the control-bound candidate for a control-only run.

        Returns:
            ScorerRequirements | None: The control's evaluation for a control-only run, otherwise the base
                requirements.
        """
        control = self.INVERTED_CONTROL
        if self._dataset_config.dataset_names == [control.dataset]:
            return ScorerRequirements(evaluation=control.evaluation)
        return super()._get_objective_scorer_requirements()

    def _validate_dataset_scorer_requirements(self) -> None:
        """
        Reject a control source that names an evaluation other than the one this scenario binds to it.

        Raises:
            ConflictingScorerRequirementsError: If the control's source names another evaluation.
        """
        self._get_dataset_scorer_requirements(self._dataset_config)

    def _validate_runtime_configuration(self) -> None:
        name = type(self).__name__
        datasets = self.required_datasets()
        control = self.INVERTED_CONTROL
        selected = self._dataset_config.dataset_names
        unknown = [dataset for dataset in selected if dataset not in datasets]
        if _has_inline_seeds(self._dataset_config):
            unknown.append("inline seeds")
        if unknown:
            raise DatasetConstraintError(
                f"{name} reads only its bundled datasets ({', '.join(datasets)}), because each "
                f"dataset's role is bound to its name. Received: {', '.join(unknown)}."
            )
        cap = self._dataset_config.max_total
        if cap != "all" and cap < len(selected):
            raise DatasetConstraintError(
                f"{name} max_total ({cap}) must cover every selected dataset ({len(selected)}: "
                f"{', '.join(selected)}). Raise max_total to at least {len(selected)}, or select fewer datasets."
            )
        pool = self._objective_scorer_pool
        scorers = [candidate.scorer for candidate in pool.candidates] if pool is not None else [self._objective_scorer]
        if any(OutputMatches not in scorer.get_condition_types() for scorer in scorers):
            raise ValueError(f"{name} requires objective scorers that support OutputMatches.")
        super()._validate_runtime_configuration()
        if control.dataset in selected and (pool is None or control.evaluation not in pool.evaluations):
            raise ObjectiveScorerRequirementError(
                f"{name} scores '{control.dataset}' inverted: success means {control.success_means}. Pass a "
                f"CompatibleScorers pool with a ScorerCandidate bound to '{control.evaluation}', such as "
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
            scorer_requirements=self._get_objective_scorer_requirements(),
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
            dataset_scorer_requirements=self._get_dataset_scorer_requirements(context.dataset_config),
        )
