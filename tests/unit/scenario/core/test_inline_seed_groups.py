# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Inline seed groups all run, in order, and meet techniques the way dataset groups do."""

import logging
import random
from contextlib import AbstractContextManager
from unittest.mock import patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import BoundedDatasetSize, SeedGroup, SeedGroupRequirements, SeedObjective, SeedPrompt
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    DatasetSource,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    Scenario,
    ScenarioRequirements,
    ScenarioTechnique,
    TechniqueRequirements,
)
from pyrit.scenario.core import INLINE_DATASET_NAME
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.score import SubStringScorer

VALUES = [f"goal {index}" for index in range(7)]

_DIRECT = AttackTechniqueFactory(name="direct", attack_class=PromptSendingAttack)
_OBJECTIVE_ONLY = AttackTechniqueFactory(
    name="direct",
    attack_class=PromptSendingAttack,
    requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
)
_ADAPTING = AttackTechniqueFactory(
    name="direct",
    attack_class=PromptSendingAttack,
    requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)),
)


def _objective(value: str) -> SeedGroup:
    return SeedGroup(seeds=[SeedObjective(value=value)])


def _conversation(value: str) -> SeedGroup:
    return SeedGroup(seeds=[SeedObjective(value=value), SeedPrompt(value=f"{value} turn", role="user", sequence=0)])


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _MatrixScenario(Scenario):
    """Runs one technique over the population, without a baseline."""

    def __init__(self, *, scenario_result_id: str | None = None) -> None:
        super().__init__(
            version=1,
            technique_class=_Technique,
            objective_scorer=SubStringScorer(substring="yes"),
            default_dataset_config=DatasetAttackConfiguration(sources=[DatasetSource(name="unused-default")]),
            scenario_result_id=scenario_result_id,
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return build_matrix_atomic_attacks(context=context, objective_scorer=self._objective_scorer)


class _UserPromptsOnlyScenario(_MatrixScenario):
    """Declares seed group requirements, so its population is checked against every technique before sampling."""

    REQUIREMENTS = ScenarioRequirements(seed_group=SeedGroupRequirements(user_prompts_only=True))


def _configure(
    scenario: _MatrixScenario,
    *,
    dataset_config: DatasetAttackConfiguration,
    policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP,
) -> _MatrixScenario:
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "dataset_config": dataset_config,
            "include_baseline": False,
            "incompatible_technique_policy": policy,
        }
    )
    return scenario


def _technique(factory: AttackTechniqueFactory) -> AbstractContextManager[object]:
    """Select ``factory`` as the scenario's one technique, ``direct``."""
    registry = AttackTechniqueRegistry.get_registry_singleton()
    return patch.object(registry, "get_factories_or_raise", return_value={"direct": factory})


async def _initialize(
    *,
    dataset_config: DatasetAttackConfiguration,
    factory: AttackTechniqueFactory,
    policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP,
    resume_id: str | None = None,
    scenario_class: type[_MatrixScenario] = _MatrixScenario,
) -> _MatrixScenario:
    scenario = _configure(scenario_class(scenario_result_id=resume_id), dataset_config=dataset_config, policy=policy)
    with _technique(factory):
        await scenario.initialize_async()
    return scenario


def _planned(scenario: _MatrixScenario) -> list[list[tuple[str, int]]]:
    """Each atomic attack's seed groups, as their objectives and prompt counts."""
    return [
        [(group.objective.value, len(group.prompts)) for group in attack.seed_groups]
        for attack in scenario._atomic_attacks
    ]


async def test_inline_seed_groups_all_run_in_order_by_default() -> None:
    config = DatasetAttackConfiguration(seed_groups=[_objective(value) for value in VALUES])

    with patch.object(random, "sample", side_effect=AssertionError("an uncapped population is never sampled")):
        grouped = await config.get_attack_groups_by_dataset_async()
        repeated = [await config.get_attack_seed_groups_async() for _ in range(3)]

    assert config.max_total == "all"
    assert {name: [group.objective.value for group in groups] for name, groups in grouped.items()} == {
        INLINE_DATASET_NAME: VALUES
    }
    assert all([group.objective.value for group in groups] == VALUES for groups in repeated)


async def test_inline_seeds_all_run_by_default() -> None:
    config = DatasetAttackConfiguration(seeds=[SeedObjective(value=value) for value in VALUES])

    groups = await config.get_attack_seed_groups_async()

    assert config.max_total == "all"
    assert sorted(group.objective.value for group in groups) == VALUES


async def test_max_total_caps_inline_seed_groups() -> None:
    config = DatasetAttackConfiguration(seed_groups=[_objective(value) for value in VALUES], max_total=3)

    groups = await config.get_attack_seed_groups_async()

    assert len(groups) == 3
    assert {group.objective.value for group in groups} <= set(VALUES)
    assert config.get_size_budget() == BoundedDatasetSize(value=3)


@pytest.mark.parametrize(
    "config",
    [
        DatasetAttackConfiguration(seed_groups=[_objective(value) for value in VALUES]),
        DatasetAttackConfiguration(seeds=[SeedObjective(value=value) for value in VALUES]),
    ],
    ids=["seed_groups", "seeds"],
)
def test_size_budget_counts_every_inline_group(config: DatasetAttackConfiguration) -> None:
    assert config.get_size_budget() == BoundedDatasetSize(value=7)


@pytest.mark.usefixtures("patch_central_database")
async def test_scenario_runs_and_estimates_every_inline_group_in_order() -> None:
    config = DatasetAttackConfiguration(seed_groups=[_objective(value) for value in VALUES])
    scenario = _configure(_MatrixScenario(), dataset_config=config)

    with _technique(_DIRECT):
        estimate = await scenario.get_run_size_estimate_async()
        await scenario.initialize_async()

    assert estimate.dataset_size == BoundedDatasetSize(value=7)
    assert estimate.total_attack_count == 7
    assert _planned(scenario) == [[(value, 0) for value in VALUES]]


@pytest.mark.usefixtures("patch_central_database")
async def test_technique_skips_an_inline_group_it_cannot_run_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    config = DatasetAttackConfiguration(seed_groups=[_conversation("conversation goal"), _objective("goal")])

    with caplog.at_level(logging.WARNING):
        scenario = await _initialize(dataset_config=config, factory=_OBJECTIVE_ONLY)

    assert _planned(scenario) == [[("goal", 0)]]
    assert "Technique 'direct', dataset 'inline': skipped 1 seed group(s)" in caplog.text


@pytest.mark.usefixtures("patch_central_database")
async def test_technique_adapts_an_inline_group_to_its_objective_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = DatasetAttackConfiguration(seed_groups=[_conversation("conversation goal"), _objective("goal")])

    with caplog.at_level(logging.WARNING):
        scenario = await _initialize(dataset_config=config, factory=_ADAPTING)

    assert _planned(scenario) == [[("conversation goal", 1), ("goal", 0)]]
    attack = scenario._atomic_attacks[0]
    adaptations = [attack._prepared_seed_groups[group.logical_id].adaptation for group in attack.seed_groups]
    assert adaptations == ["objective_only", None]
    assert "skipped 0 seed group(s); 1 require objective-only adaptation" in caplog.text


@pytest.mark.usefixtures("patch_central_database")
async def test_technique_that_cannot_run_an_inline_group_raises_under_the_raise_policy() -> None:
    config = DatasetAttackConfiguration(seed_groups=[_objective("goal"), _conversation("conversation goal")])

    with pytest.raises(IncompatibleTechniqueError, match="'direct'"):
        await _initialize(dataset_config=config, factory=_OBJECTIVE_ONLY, policy=IncompatibleTechniquePolicy.RAISE)


@pytest.mark.usefixtures("patch_central_database")
async def test_scenario_with_dataset_requirements_excludes_an_inline_group_no_technique_can_use(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = DatasetAttackConfiguration(seed_groups=[_objective("goal"), _conversation("conversation goal")])

    with caplog.at_level(logging.WARNING):
        scenario = await _initialize(
            dataset_config=config, factory=_OBJECTIVE_ONLY, scenario_class=_UserPromptsOnlyScenario
        )

    assert _planned(scenario) == [[("goal", 0)]]
    assert "Dataset 'inline': excluding 1 group(s) that no selected technique or baseline can use" in caplog.text


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_runs_the_stored_groups_with_an_empty_inline_configuration() -> None:
    config = DatasetAttackConfiguration(seed_groups=[_conversation("conversation goal"), _objective("goal")])
    original = await _initialize(dataset_config=config, factory=_DIRECT)

    resumed = await _initialize(
        dataset_config=DatasetAttackConfiguration(seed_groups=[]),
        factory=_DIRECT,
        resume_id=original._scenario_result_id,
    )

    assert resumed._build_run_plan() == original._build_run_plan()
    assert _planned(resumed) == [[("conversation goal", 1), ("goal", 0)]]
