# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Choose which objective scorer judges each dataset and technique."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

from pyrit.models import MessageScorable, ScorerCapabilityName
from pyrit.scenario.attack_techniques.technique_requirements import _prepare_seed_group
from pyrit.score import (
    CompatibleScorers,
    NoCompatibleScorerError,
    ScorerRequirements,
    TrueFalseScorer,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pyrit.models import AttackSeedGroup, ScoringExpectation
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.score import Scorer, ScorerSelection


class ObjectiveScorerSelector:
    """
    Says which objective scorer judges each dataset and technique.

    ``context.objective_scorer_selector`` is the run's. A scenario only makes one to judge with other scorers than the
    run's, such as a pool of its own.

    A run has one scorer, or a pool to choose from. One true/false scorer counts as a pool of one, so it faces the
    same checks. Scorers of other types aren't checked, and a run that uses one gets None for every selection.
    """

    def __init__(
        self,
        get_scorer: Callable[[], Scorer | CompatibleScorers],
        *,
        requirements: ScorerRequirements,
        requirements_by_dataset: Mapping[str, ScorerRequirements] | None = None,
        one_scorer_per_dataset: bool = False,
    ) -> None:
        """
        Prepare the choice for one run.

        Args:
            get_scorer (Callable[[], Scorer | CompatibleScorers]): Returns the scorer or pool. It is called each time
                one is needed and not before, because building a default scorer needs a target that some questions about
                a run don't.
            requirements (ScorerRequirements): What the scenario needs from every scorer it uses, usually
                ``context.requirements.objective_scorer``.
            requirements_by_dataset (Mapping[str, ScorerRequirements] | None): What some datasets need besides,
                usually ``context.requirements.objective_scorer_by_dataset``.
            one_scorer_per_dataset (bool): Whether each dataset's scorer must judge every technique.
        """
        self._get_scorer = get_scorer
        self._requirements = requirements
        self._requirements_by_dataset = requirements_by_dataset or {}
        self._one_scorer_per_dataset = one_scorer_per_dataset
        self._has_no_scorer = False

    @property
    def scorer_or_pool(self) -> Scorer | CompatibleScorers:
        """The run's scorer or pool. Raises ``ValueError`` when there is none and no default can be built."""
        return self._get_scorer()

    @property
    def _pool(self) -> CompatibleScorers | None:
        """The scorers to choose from. None when they aren't checked, or when the run's scorer can't be built."""
        if self._has_no_scorer:
            return None
        try:
            scorer = self.scorer_or_pool
        except ValueError:
            # Every seed group asks, and trying to build one can be slow.
            self._has_no_scorer = True
            return None
        if isinstance(scorer, CompatibleScorers):
            return scorer
        if scorer.capabilities.includes(capability=ScorerCapabilityName.TRUE_FALSE):
            return CompatibleScorers.from_scorer(cast("TrueFalseScorer", scorer))
        return None

    @property
    def limits_techniques(self) -> bool:
        """Whether each dataset has one scorer out of several, so a technique that needs another one can't run."""
        return self._one_scorer_per_dataset and self._pool is not None and len(self._pool.candidates) > 1

    def select_for_dataset(
        self, dataset_name: str, *, seed_groups: Sequence[AttackSeedGroup] = ()
    ) -> ScorerSelection | None:
        """
        Choose the first scorer that can judge a dataset's objectives.

        Args:
            dataset_name (str): The dataset.
            seed_groups (Sequence[AttackSeedGroup]): Its seed groups. Without them, only what the scenario and the
                dataset need from a scorer is checked.

        Returns:
            ScorerSelection | None: The choice.

        Raises:
            ValueError: If no scorer can judge them all.
        """
        if self._pool is None:
            return None
        try:
            return self._pool.select(
                requirements=self._get_requirements(dataset_name),
                scorable_type=MessageScorable,
                expectations=[group.scoring_expectation for group in seed_groups],
            )
        except NoCompatibleScorerError as error:
            raise ValueError(f"No objective scorer can judge dataset '{dataset_name}'.\n{error}") from error

    def select_for_technique(
        self,
        factory: AttackTechniqueFactory,
        *,
        dataset_name: str,
        seed_groups: Sequence[AttackSeedGroup] = (),
        dataset_seed_groups: Sequence[AttackSeedGroup] = (),
    ) -> ScorerSelection | None:
        """
        Choose the first scorer that can judge what a technique does with a dataset.

        Args:
            factory (AttackTechniqueFactory): The technique.
            dataset_name (str): The dataset.
            seed_groups (Sequence[AttackSeedGroup]): Its seed groups that the technique runs, as they are stored.
                Without them, only requirements are checked.
            dataset_seed_groups (Sequence[AttackSeedGroup]): All of the dataset's seed groups, which decide its scorer
                when it has only one. Without them, any scorer might be the one.

        Returns:
            ScorerSelection | None: The choice.

        Raises:
            NoCompatibleScorerError: If no scorer can judge them all.
        """
        if self._pool is None:
            return None
        pool, only = self._pool, None
        if self.limits_techniques and dataset_seed_groups:
            only = pool.select(
                requirements=self._get_requirements(dataset_name),
                scorable_type=MessageScorable,
                expectations=[group.scoring_expectation for group in dataset_seed_groups],
            )
            pool = CompatibleScorers(candidates=[only.candidate])
        selection = pool.select(
            requirements=ScorerRequirements.combine(
                self._get_requirements(dataset_name),
                factory.requirements.objective_scorer_for(attack_class=factory.attack_class),
            ),
            # The scorer also judges messages: the baseline's replies, and a decomposition's steps.
            scorable_type=(MessageScorable, factory.attack_class.OBJECTIVE_SCORABLE_TYPE),
            expectations=[_get_sent_expectation(factory, seed_group=group) for group in seed_groups],
        )
        return selection if only is None else replace(selection, candidate_index=only.candidate_index)

    def get_scorers_for_dataset(self, dataset_name: str) -> list[TrueFalseScorer]:
        """
        List the scorers that may judge a dataset, before looking at its seed groups.

        Args:
            dataset_name (str): The dataset.

        Returns:
            list[TrueFalseScorer]: The scorers. Empty when none may, or when they aren't checked.
        """
        if self._pool is None:
            return []
        requirements = self._get_requirements(dataset_name)
        return [
            candidate.scorer
            for candidate in self._pool.candidates
            if candidate.evaluation == requirements.evaluation and not requirements.check(scorer=candidate.scorer)
        ]

    def _get_requirements(self, dataset_name: str) -> ScorerRequirements:
        return ScorerRequirements.combine(self._requirements, self._requirements_by_dataset.get(dataset_name))


def _get_sent_expectation(factory: AttackTechniqueFactory, *, seed_group: AttackSeedGroup) -> ScoringExpectation | None:
    # What the objective expects can change when the technique merges its own seeds in.
    prepared = _prepare_seed_group(
        seed_group=seed_group,
        requirements=factory.requirements.seed_group,
        seed_technique=factory.seed_technique,
        validate_group=None,
        for_execution=False,
    )
    return prepared.seed_group.scoring_expectation
