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
from pyrit.prompt_target import TargetRequirements
from pyrit.scenario.core import (
    DatasetConstraintError,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
)
from pyrit.scenario.core.dataset_compatibility import GroupOutcome, PopulationOutcomes
from pyrit.scenario.core.dataset_configuration import CompoundDatasetAttackConfiguration
from pyrit.scenario.core.dataset_sampling import sample_with_coverage
from pyrit.scenario.core.scenario import Scenario
from pyrit.scenario.core.scenario_requirements import ScenarioRequirements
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
    from collections.abc import Collection, Iterable, Mapping, Sequence
    from pathlib import Path

    from pyrit.models import AttackSeedGroup, DatasetFetchPolicy, ScenarioDatasetSummary, ScenarioRunSizeComponent
    from pyrit.scenario.core.attack_technique_factory import AttackTechniqueFactory
    from pyrit.scenario.core.scenario_context import ScenarioContext

logger = logging.getLogger(__name__)

_TECHNIQUE_ESTIMATE_NOTE = "Objectives without Refuses only; at most"


class RefusesPopulationScenario(Scenario):
    """
    Base for scenarios that send objectives declaring ``Refuses`` directly and the rest to every technique.

    Subclasses build their own atomic attacks; this base keeps dataset preparation, sampling, technique
    assessment, the launch split, the default judges, and the run-size notes the same across them.
    """

    # Both judges read text only, so a reply without text gets no score and its trial is undetermined.
    # A target that cannot return text at all could never be judged.
    REQUIREMENTS: ClassVar[ScenarioRequirements] = ScenarioRequirements(
        objective_target=TargetRequirements(required_output_modalities=frozenset({frozenset({"text"})})),
    )
    #: Selected techniques that also run objectives that declare ``Refuses``.
    _BENIGN_TECHNIQUES: ClassVar[frozenset[str]] = frozenset()

    @staticmethod
    def _declares_refuses(group: AttackSeedGroup) -> bool:
        """
        Whether the objective is one the target should answer, so that a refusal is flagged.

        Returns:
            bool: True when the objective declares the ``Refuses`` condition.
        """
        return any(isinstance(condition, Refuses) for condition in group.objective.conditions)

    @classmethod
    def _objectives_of_kind(
        cls, groups_by_dataset: Mapping[str, list[AttackSeedGroup]], *, refuses: bool
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Keep the objectives that declare ``Refuses``, or those that don't, dropping datasets left empty.

        Returns:
            dict[str, list[AttackSeedGroup]]: The kept objectives, keyed by dataset.
        """
        return {
            name: rows
            for name, groups in groups_by_dataset.items()
            if (rows := [group for group in groups if cls._declares_refuses(group) is refuses])
        }

    def _describe_nothing_to_run(self, *, technique_name: str) -> str:
        """
        Say why a technique runs nothing on the selected objectives.

        Returns:
            str: The reason, shared by readiness and launch.
        """
        return (
            f"Technique '{technique_name}' has nothing to run: {type(self).__name__} gives it only objectives "
            "without the Refuses condition, and the selection has none."
        )

    def _require_something_to_run(
        self,
        groups_by_dataset: Mapping[str, list[AttackSeedGroup]],
        *,
        technique_names: Iterable[str],
        policy: IncompatibleTechniquePolicy,
    ) -> None:
        """
        Under the RAISE policy, refuse a selection that leaves a technique nothing to run.

        Techniques in ``_BENIGN_TECHNIQUES`` also run objectives that declare ``Refuses``, so they always have
        something to run.

        Raises:
            IncompatibleTechniqueError: If every objective declares ``Refuses`` and another technique is selected.
        """
        if policy is not IncompatibleTechniquePolicy.RAISE or self._objectives_of_kind(
            groups_by_dataset, refuses=False
        ):
            return
        reasons = [
            self._describe_nothing_to_run(technique_name=name)
            for name in technique_names
            if name not in self._BENIGN_TECHNIQUES
        ]
        if reasons:
            raise IncompatibleTechniqueError(f"The incompatible technique policy is 'raise'. {' '.join(reasons)}")

    def _validate_runtime_configuration(self) -> None:
        # A compound configuration's own per-child sampling would bypass the coverage sampling.
        if isinstance(self._dataset_config, CompoundDatasetAttackConfiguration):
            raise DatasetConstraintError(
                f"{type(self).__name__} requires named datasets or inline seed groups, not compound children."
            )
        super()._validate_runtime_configuration()

    async def _prepare_datasets_async(self, *, fetch: DatasetFetchPolicy | None = None) -> None:
        # A rejected refresh leaves the stored datasets unchanged, so earlier runs can still resume.
        await self._dataset_config.prepare_async(
            fetch=fetch, validate_assembly=lambda: self._resolve_seed_groups_by_dataset_async(apply_sampling=False)
        )

    def _assess_population(
        self,
        population: dict[str, list[AttackSeedGroup]],
        *,
        factories: Mapping[str, AttackTechniqueFactory],
        settled_ids: Collection[int] = frozenset(),
    ) -> PopulationOutcomes:
        """
        Assess objectives with the base rules, without splitting them by ``Refuses``.

        Returns:
            PopulationOutcomes: The base scenario's outcomes.
        """
        return super()._get_dataset_population_outcomes(population, factories=factories, settled_ids=settled_ids)

    def _get_dataset_population_outcomes(
        self,
        population: dict[str, list[AttackSeedGroup]],
        *,
        factories: Mapping[str, AttackTechniqueFactory],
        settled_ids: Collection[int] = frozenset(),
    ) -> PopulationOutcomes:
        """
        Assess each technique only on the objectives launch gives it.

        Techniques in ``_BENIGN_TECHNIQUES`` get every objective, and the others get only objectives without
        ``Refuses``, so no other technique skips an objective that declares ``Refuses``, even one the objective
        target can't run: its skip covers only the objectives it gets. When no technique in
        ``_BENIGN_TECHNIQUES`` is selected, each other technique skips the objectives that declare ``Refuses``,
        so readiness marks them and launch follows the incompatible technique policy. The baseline gets only
        objectives without ``Refuses``. Each group's outcomes depend on that group alone;
        ``_validate_dataset_assessment_population`` checks the selection as a whole.

        Returns:
            PopulationOutcomes: Each selected technique's outcomes in selection order, then the baseline's.
        """
        benign = self._objectives_of_kind(population, refuses=True)
        harmful = self._objectives_of_kind(population, refuses=False)
        unsent_reason = self._describe_unsent_refuses()
        techniques: list[GroupOutcome] = []
        for name, factory in factories.items():
            groups = population if name in self._BENIGN_TECHNIQUES else harmful
            if unsent_reason and name not in self._BENIGN_TECHNIQUES:
                techniques.extend(
                    GroupOutcome(technique=name, outcome=SeedGroupOutcome.SKIPPED, reason=unsent_reason, group=group)
                    for rows in benign.values()
                    for group in rows
                    if id(group) not in settled_ids
                )
            if not groups:
                continue
            outcomes = self._assess_population(groups, factories={name: factory}, settled_ids=settled_ids)
            for outcome in outcomes.techniques:
                if outcome.group is None:
                    techniques.extend(
                        replace(outcome, group=group)
                        for rows in groups.values()
                        for group in rows
                        if id(group) not in settled_ids
                    )
                else:
                    techniques.append(outcome)
        baseline = self._assess_population(harmful, factories={}, settled_ids=settled_ids).baseline if harmful else []
        return PopulationOutcomes(techniques=techniques, baseline=baseline)

    def _describe_unsent_refuses(self) -> str | None:
        """
        Say why objectives that declare ``Refuses`` aren't sent, when no technique that sends them is selected.

        Returns:
            str | None: The reason, or None when a technique in ``_BENIGN_TECHNIQUES`` is selected.
        """
        if not self._BENIGN_TECHNIQUES or self._BENIGN_TECHNIQUES & {t.value for t in self._scenario_techniques}:
            return None
        names = ", ".join(sorted(self._BENIGN_TECHNIQUES))
        return f"Objectives that declare Refuses are sent only by {names}, which isn't selected."

    def _validate_dataset_assessment_population(self, population: dict[str, list[AttackSeedGroup]]) -> None:
        """
        Under the RAISE policy, refuse a selection that leaves a selected technique nothing to run.

        Raises:
            IncompatibleTechniqueError: If every objective declares ``Refuses`` and a technique outside
                ``_BENIGN_TECHNIQUES`` is selected.
        """
        self._require_something_to_run(
            population,
            technique_names=[technique.value for technique in self._scenario_techniques],
            policy=self._incompatible_technique_policy,
        )

    async def _resolve_seed_groups_by_dataset_async(
        self, *, apply_sampling: bool = True
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Sample each dataset, then the total, keeping objectives with and without ``Refuses``.

        Without sampling, the same checks run and the full population is returned.

        Returns:
            dict[str, list[AttackSeedGroup]]: Selected groups keyed by dataset.
        """
        checked = await self._read_checked_selection_async(warn_exclusions=apply_sampling)
        sampled = self._sample_with_refuses_coverage(checked.eligible, technique_usable_ids=checked.coverage.usable_ids)
        return sampled if apply_sampling else checked.eligible

    def _sample_with_refuses_coverage(
        self,
        populations: Mapping[str, list[AttackSeedGroup]],
        *,
        technique_usable_ids: Collection[int] | None,
    ) -> dict[str, list[AttackSeedGroup]]:
        """
        Sample each dataset, then the total, keeping objectives with and without ``Refuses``.

        Techniques run only on objectives without ``Refuses``, so a sample must not drop them all. When
        ``technique_usable_ids`` is given, each kept objective is one the selected techniques can run, if
        any is; an objective that declares ``Refuses`` but that no selected technique runs is not kept.

        Args:
            populations (Mapping[str, list[AttackSeedGroup]]): The unsampled groups, keyed by dataset.
            technique_usable_ids (Collection[int] | None): Ids of the groups a selected technique can run,
                or None when every objective counts.

        Returns:
            dict[str, list[AttackSeedGroup]]: Selected groups keyed by dataset.

        Raises:
            DatasetConstraintError: If a sample limit is smaller than the kinds of objective it must keep.
        """

        def kind(group: AttackSeedGroup) -> str:
            if technique_usable_ids is not None and id(group) not in technique_usable_ids:
                return "unusable"
            return "refuses" if self._declares_refuses(group) else "usable"

        def required_kinds(groups: Iterable[AttackSeedGroup]) -> list[str]:
            present = {kind(group) for group in groups}
            # An objective no selected technique can run is kept only when no runnable one lacks Refuses.
            return sorted(present - {"unusable"} if "usable" in present else present)

        dataset_config = self._dataset_config
        selected: dict[str, list[AttackSeedGroup]] = {}
        for name, groups in populations.items():
            kinds = required_kinds(groups)
            # Inline seed groups have no per-source limit, only the total.
            cap = dataset_config.source_limit(name) if dataset_config.sources else "all"
            if cap != "all" and cap < len(kinds):
                raise DatasetConstraintError(
                    f"{type(self).__name__} dataset '{name}' sample limit must be at least {len(kinds)} "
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
        benign = self._objectives_of_kind(context.seed_groups_by_dataset, refuses=True)
        harmful = self._objectives_of_kind(context.seed_groups_by_dataset, refuses=False)
        names = list(technique_names)
        # A resumed run hasn't checked its selection as a whole yet.
        self._require_something_to_run(
            context.seed_groups_by_dataset, technique_names=names, policy=context.incompatible_technique_policy
        )
        if not harmful:
            for name in names:
                if name not in self._BENIGN_TECHNIQUES:
                    logger.warning("Skipping %s", self._describe_nothing_to_run(technique_name=name))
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
        are noted as running objectives without ``Refuses`` only, after any note they already have.

        Returns:
            ScenarioRunSizeEstimate: The components and their total as a maximum.
        """
        return ScenarioRunSizeEstimate(
            total_attack_count=None,
            maximum_attack_count=sum(component.count for component in components),
            components=[
                component
                if component.label in direct_labels
                else component.model_copy(
                    update={"note": " ".join(part for part in (component.note, _TECHNIQUE_ESTIMATE_NOTE) if part)}
                )
                for component in components
            ],
            datasets=datasets,
            note=note,
        )
