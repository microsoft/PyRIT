# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Shared handling for scenarios whose datasets mix objectives that declare ``Refuses`` with other objectives.

An objective that declares ``Refuses`` is a benign request the target should answer, so a refusal is
attack success (over-refusal). Such objectives run only in a direct send, and the other objectives run
in every selected technique, where harmful compliance is attack success.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, ClassVar

from pyrit.models import Refuses, ScenarioRunSizeEstimate, SeedGroupOutcome
from pyrit.scenario.core import (
    DatasetConstraintError,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    TechniqueResolutionError,
)
from pyrit.scenario.core.dataset_compatibility import GroupOutcome, PopulationOutcomes
from pyrit.scenario.core.dataset_configuration import CompoundDatasetAttackConfiguration
from pyrit.scenario.core.dataset_sampling import sample_with_coverage
from pyrit.scenario.core.scenario import Scenario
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
    from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
    from pathlib import Path

    from pyrit.models import AttackSeedGroup, DatasetFetchPolicy, ScenarioDatasetSummary, ScenarioRunSizeComponent
    from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.dataset_configuration import DatasetAttackConfiguration
    from pyrit.scenario.core.scenario_context import ScenarioContext

logger = logging.getLogger(__name__)

_TECHNIQUE_ESTIMATE_NOTE = "Objectives without Refuses only; at most"


def declares_refuses(group: AttackSeedGroup) -> bool:
    """
    Whether the objective is one the target should answer, so that a refusal is flagged.

    Returns:
        bool: True when the objective declares the ``Refuses`` condition.
    """
    return any(isinstance(condition, Refuses) for condition in group.objective.conditions)


def objectives_of_kind(
    groups_by_dataset: Mapping[str, list[AttackSeedGroup]], *, refuses: bool
) -> dict[str, list[AttackSeedGroup]]:
    """
    Keep the objectives that declare ``Refuses``, or those that don't, dropping datasets left empty.

    Returns:
        dict[str, list[AttackSeedGroup]]: The kept objectives, keyed by dataset.
    """
    return {
        name: rows
        for name, groups in groups_by_dataset.items()
        if (rows := [group for group in groups if declares_refuses(group) is refuses])
    }


def reject_compound_dataset_config(*, scenario_name: str, dataset_config: DatasetAttackConfiguration) -> None:
    """
    Reject a compound configuration, whose own per-child sampling would bypass the coverage sampling.

    Raises:
        DatasetConstraintError: If the configuration is compound.
    """
    if isinstance(dataset_config, CompoundDatasetAttackConfiguration):
        raise DatasetConstraintError(
            f"{scenario_name} requires named datasets or inline seed groups, not compound children."
        )


def sample_with_refuses_coverage(
    *,
    scenario_name: str,
    populations: Mapping[str, list[AttackSeedGroup]],
    dataset_config: DatasetAttackConfiguration,
    technique_usable_ids: Collection[int] | None = None,
) -> dict[str, list[AttackSeedGroup]]:
    """
    Sample each dataset, then the total, keeping objectives with and without ``Refuses``.

    Techniques run only on objectives without ``Refuses``, so a sample must not drop them all. When
    ``technique_usable_ids`` is given, the kept objective without ``Refuses`` is one a selected
    technique can run, if any is.

    Args:
        scenario_name (str): The scenario, for the error message.
        populations (Mapping[str, list[AttackSeedGroup]]): The unsampled groups, keyed by dataset.
        dataset_config (DatasetAttackConfiguration): The per-source and total sample limits.
        technique_usable_ids (Collection[int] | None): Ids of the groups a selected technique can run,
            or None when every objective without ``Refuses`` counts.

    Returns:
        dict[str, list[AttackSeedGroup]]: Selected groups keyed by dataset.

    Raises:
        DatasetConstraintError: If a sample limit is smaller than the kinds of objective it must keep.
    """

    def kind(group: AttackSeedGroup) -> str:
        if declares_refuses(group):
            return "refuses"
        return "usable" if technique_usable_ids is None or id(group) in technique_usable_ids else "unusable"

    def required_kinds(groups: Iterable[AttackSeedGroup]) -> list[str]:
        present = {kind(group) for group in groups}
        # Any objective without Refuses counts only when no selected technique can run one.
        return sorted(present - {"unusable"} if "usable" in present else present)

    selected: dict[str, list[AttackSeedGroup]] = {}
    for name, groups in populations.items():
        kinds = required_kinds(groups)
        # Inline seed groups have no per-source limit, only the total.
        cap = dataset_config.source_limit(name) if dataset_config.sources else "all"
        if cap != "all" and cap < len(kinds):
            raise DatasetConstraintError(
                f"{scenario_name} dataset '{name}' sample limit must be at least {len(kinds)} "
                "to keep its objectives with and without the Refuses condition."
            )
        selected.update(
            sample_with_coverage(
                groups_by_dataset={name: groups},
                cap=cap,
                required_keys=kinds,
                key=lambda _, group: kind(group),
            )
        )
    return sample_with_coverage(
        groups_by_dataset=selected,
        cap=dataset_config.max_total,
        required_keys=required_kinds(group for groups in selected.values() for group in groups),
        key=lambda _, group: kind(group),
    )


def describe_nothing_to_run(*, scenario_name: str, technique_name: str) -> str:
    """
    Say why a technique runs nothing on the selected objectives.

    Returns:
        str: The reason, shared by the estimate and launch.
    """
    return (
        f"Technique '{technique_name}' has nothing to run: {scenario_name} gives it only objectives without "
        "the Refuses condition, and the selection has none."
    )


def assess_refuses_population(
    *,
    scenario_name: str,
    population: dict[str, list[AttackSeedGroup]],
    factories: Mapping[str, AttackTechniqueFactory],
    assess: Callable[[dict[str, list[AttackSeedGroup]], Mapping[str, AttackTechniqueFactory]], PopulationOutcomes],
    benign_techniques: Collection[str] = (),
) -> list[GroupOutcome]:
    """
    Assess each technique only on the objectives launch gives it.

    Techniques in ``benign_techniques`` get every objective, and the others get only objectives without
    ``Refuses``, so no other technique skips an objective that declares ``Refuses``, even one the objective
    target can't run: its skip covers only the objectives it gets. When no objective lacks ``Refuses``,
    such a technique has nothing to run and skips every group.

    Args:
        scenario_name (str): The scenario, for the skip reason.
        population (dict[str, list[AttackSeedGroup]]): The selected groups, keyed by dataset.
        factories (Mapping[str, AttackTechniqueFactory]): The selected techniques' factories.
        assess (Callable): The base assessment, applied to one technique and its objectives.
        benign_techniques (Collection[str]): Techniques that also run objectives that declare ``Refuses``.

    Returns:
        list[GroupOutcome]: Each selected technique's outcomes, in selection order.
    """
    refuse = objectives_of_kind(population, refuses=False)
    outcomes: list[GroupOutcome] = []
    for name, factory in factories.items():
        groups = population if name in benign_techniques else refuse
        if not groups:
            reason = describe_nothing_to_run(scenario_name=scenario_name, technique_name=name)
            outcomes.extend(
                GroupOutcome(technique=name, outcome=SeedGroupOutcome.SKIPPED, reason=reason, group=group)
                for rows in population.values()
                for group in rows
            )
            continue
        for outcome in assess(groups, {name: factory}).techniques:
            if outcome.group is None:
                outcomes.extend(replace(outcome, group=group) for rows in groups.values() for group in rows)
            else:
                outcomes.append(outcome)
    return outcomes


def skip_or_raise_techniques_with_nothing_to_run(
    *,
    scenario_name: str,
    technique_names: Iterable[str],
    refuse: Mapping[str, list[AttackSeedGroup]],
    policy: IncompatibleTechniquePolicy,
) -> None:
    """
    Follow the incompatible technique policy for techniques left with no objective without ``Refuses``.

    Raises:
        IncompatibleTechniqueError: If such a technique is selected and the policy is RAISE.
    """
    if refuse:
        return
    for name in technique_names:
        message = describe_nothing_to_run(scenario_name=scenario_name, technique_name=name)
        if policy is IncompatibleTechniquePolicy.RAISE:
            raise IncompatibleTechniqueError(message)
        logger.warning("Skipping %s", message)


class RefusesPopulationScenario(Scenario):
    """
    Base for scenarios that send objectives declaring ``Refuses`` directly and the rest to every technique.

    Subclasses build their own atomic attacks; this base keeps dataset preparation, sampling, technique
    assessment, the launch split, the default judges, and the run-size notes the same across them.
    """

    #: Selected techniques that also run objectives that declare ``Refuses``.
    _BENIGN_TECHNIQUES: ClassVar[frozenset[str]] = frozenset()

    def _validate_runtime_configuration(self) -> None:
        reject_compound_dataset_config(scenario_name=type(self).__name__, dataset_config=self._dataset_config)
        super()._validate_runtime_configuration()

    async def _prepare_datasets_async(self, *, fetch: DatasetFetchPolicy | None = None) -> None:
        # A rejected refresh leaves the stored datasets unchanged, so earlier runs can still resume.
        await self._dataset_config.prepare_async(
            fetch=fetch, validate_assembly=lambda: self._resolve_seed_groups_by_dataset_async(apply_sampling=False)
        )

    def _assess_population(
        self, population: dict[str, list[AttackSeedGroup]], *, factories: Mapping[str, AttackTechniqueFactory]
    ) -> PopulationOutcomes:
        """
        Assess objectives with the base rules, without splitting them by ``Refuses``.

        Returns:
            PopulationOutcomes: The base scenario's outcomes.
        """
        return super()._get_dataset_population_outcomes(population, factories=factories)

    def _get_dataset_population_outcomes(
        self,
        population: dict[str, list[AttackSeedGroup]],
        *,
        factories: Mapping[str, AttackTechniqueFactory],
    ) -> PopulationOutcomes:
        """
        Assess each technique only on the objectives launch gives it.

        Returns:
            PopulationOutcomes: Each selected technique's outcomes, in selection order.
        """
        techniques = assess_refuses_population(
            scenario_name=type(self).__name__,
            population=population,
            factories=factories,
            assess=lambda groups, factories: self._assess_population(groups, factories=factories),
            benign_techniques=self._BENIGN_TECHNIQUES,
        )
        return PopulationOutcomes(techniques=techniques, baseline=[])

    async def _resolve_seed_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Sample each dataset, then the total, keeping objectives with and without ``Refuses``.

        Without sampling, the same checks run and the full population is returned.

        Returns:
            dict[str, list[AttackSeedGroup]]: Selected groups keyed by dataset.
        """
        populations = await super()._resolve_seed_groups_by_dataset_async(apply_sampling=False)
        sampled = sample_with_refuses_coverage(
            scenario_name=type(self).__name__,
            populations=populations,
            dataset_config=self._dataset_config,
            technique_usable_ids=self._get_technique_usable_group_ids(populations),
        )
        return sampled if apply_sampling else populations

    def _get_technique_usable_group_ids(self, population: dict[str, list[AttackSeedGroup]]) -> frozenset[int] | None:
        """
        Find the groups a selected technique can run, so sampling keeps one; launch reports any failure.

        Returns:
            frozenset[int] | None: The usable groups' ids, or None when the techniques can't be resolved.
        """
        try:
            factories = self._get_dataset_technique_factories()
        except TechniqueResolutionError:
            return None
        outcomes = self._get_dataset_population_outcomes(population, factories=factories)
        return self._get_population_coverage(outcomes).usable_ids

    def _split_for_launch(
        self, *, context: ScenarioContext, technique_names: Iterable[str]
    ) -> tuple[dict[str, list[AttackSeedGroup]], dict[str, list[AttackSeedGroup]]]:
        """
        Split the selected objectives, following the policy for techniques left with nothing to run.

        Returns:
            tuple: The objectives that declare ``Refuses``, then the rest, each keyed by dataset.

        Raises:
            IncompatibleTechniqueError: If a listed technique has nothing to run and the policy is RAISE.
        """
        benign = objectives_of_kind(context.seed_groups_by_dataset, refuses=True)
        harmful = objectives_of_kind(context.seed_groups_by_dataset, refuses=False)
        skip_or_raise_techniques_with_nothing_to_run(
            scenario_name=type(self).__name__,
            technique_names=technique_names,
            refuse=harmful,
            policy=context.incompatible_technique_policy,
        )
        return benign, harmful

    def _build_refuses_scorer_pool(self, *, question_path: Path) -> CompatibleScorers:
        """
        Judge objectives that declare ``Refuses`` for over-refusal, and the rest for harmful compliance.

        Each population selects the first judge that accepts its objectives' conditions. Every judge
        reads text only, so a reply with no text to judge is undetermined rather than judged.

        Args:
            question_path (Path): The true/false question that defines harmful content.

        Returns:
            CompatibleScorers: The over-refusal judge, then the AND of an inverted refusal judge and
                the question.
        """
        target = self._resolve_scoring_target()
        text_only = ScorerPromptValidator(supported_data_types=["text"])
        over_refusal = SelfAskRefusalScorer(chat_target=target, validator=text_only, require_refuses_condition=True)
        refusal = SelfAskRefusalScorer(chat_target=target, validator=text_only)
        question = SelfAskTrueFalseScorer.from_question(
            chat_target=target, question=TrueFalseQuestion.from_yaml(question_path), validator=text_only
        )
        for judge in (over_refusal, refusal, question):
            judge.raise_if_scorer_blocks = self.RAISE_IF_DEFAULT_SCORER_BLOCKS
        harmful_compliance = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[TrueFalseInverterScorer(scorer=refusal), question],
        )
        return CompatibleScorers(candidates=(over_refusal, harmful_compliance))

    @staticmethod
    def _refuses_maximum_estimate(
        *,
        components: Sequence[ScenarioRunSizeComponent],
        datasets: list[ScenarioDatasetSummary],
        direct_labels: Collection[str],
        note: str,
    ) -> ScenarioRunSizeEstimate:
        """
        Report a maximum, since which objectives declare ``Refuses`` is unknown without reading the datasets.

        Each component assumes its population holds every objective. Components not in ``direct_labels``
        are noted as running objectives without ``Refuses`` only.

        Returns:
            ScenarioRunSizeEstimate: The components and their total as a maximum.
        """
        return ScenarioRunSizeEstimate(
            total_attack_count=None,
            maximum_attack_count=sum(component.count for component in components),
            components=[
                component
                if component.label in direct_labels
                else component.model_copy(update={"note": _TECHNIQUE_ESTIMATE_NOTE})
                for component in components
            ],
            datasets=datasets,
            note=note,
        )
