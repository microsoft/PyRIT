# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""An exact configuration runs exactly the seed groups passed to it, next to stored examples."""

import random
from collections.abc import Sequence
from unittest.mock import patch
from uuid import uuid4

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import MemoryInterface, SeedEntry
from pyrit.models import (
    BoundedDatasetSize,
    DatasetExampleReference,
    DatasetExampleSelectionError,
    DatasetExampleSelectionIssue,
    SeedGroup,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
    SeedRecord,
)
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    ExactExampleDatasetConfiguration,
    IncompatibleTechniquePolicy,
    Scenario,
    ScenarioTechnique,
    TechniqueRequirements,
)
from pyrit.scenario.core import INLINE_DATASET_NAME
from pyrit.scenario.core.matrix_atomic_attack_builder import build_matrix_atomic_attacks
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.score import SubStringScorer

DATASET = "exact-stored"
OTHER = "exact-other"
NAMED = f"dataset:named:{DATASET}"
OBJECTIVE_ONLY_REASON = (
    "Technique accepts only an objective; dataset prompts and simulated conversations are not accepted."
)
ADAPTATION_REASON = (
    "Technique would run this group only after objective_only adaptation, which drops its dataset prompts."
)

_OBJECTIVE_ONLY = AttackTechniqueFactory(
    name="objective_only",
    attack_class=PromptSendingAttack,
    requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
)
_ADAPTING = AttackTechniqueFactory(
    name="adapting",
    attack_class=PromptSendingAttack,
    requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)),
)


def _objective(value: str, *, dataset_name: str | None = None) -> SeedGroup:
    return SeedGroup(seeds=[SeedObjective(value=value, dataset_name=dataset_name)])


def _conversation(value: str) -> SeedGroup:
    return SeedGroup(seeds=[SeedObjective(value=value), SeedPrompt(value=f"{value} turn", role="user", sequence=0)])


async def _stored_example(
    memory: MemoryInterface, *, value: str, with_turn: bool = False
) -> tuple[DatasetExampleReference, Sequence[SeedRecord]]:
    """Store one example and return its reference and records, as a resolved selection holds them."""
    group = uuid4()
    common = {"dataset_name": DATASET, "added_by": "test", "prompt_group_id": group}
    seeds = [SeedObjective(value=value, **common)]
    if with_turn:
        seeds.append(SeedPrompt(value=f"{value} turn", role="user", sequence=0, **common))
    async with await memory.get_session_async() as session:
        session.add_all(SeedEntry(entry=seed) for seed in seeds)
        await session.commit()
    records = await memory.get_seed_examples_by_ids_async(dataset_name=DATASET, example_ids=[group])
    return DatasetExampleReference(selection_key=NAMED, example_id=group, fingerprint="ab" * 32), records[group]


async def test_inline_seed_groups_all_run_in_order_without_sampling() -> None:
    values = [f"goal {index}" for index in range(7)]
    config = ExactExampleDatasetConfiguration(seed_groups=[_objective(value) for value in values])

    with patch.object(random, "sample", side_effect=AssertionError("an exact population is never sampled")):
        grouped = await config.get_attack_groups_by_dataset_async()
        repeated = [await config.get_attack_seed_groups_async() for _ in range(3)]

    assert {name: [group.objective.value for group in groups] for name, groups in grouped.items()} == {
        INLINE_DATASET_NAME: values
    }
    assert all([group.objective.value for group in groups] == values for groups in repeated)
    assert config.get_size_budget() == BoundedDatasetSize(value=7)
    assert not config.has_sampling_limits


@pytest.mark.usefixtures("patch_central_database")
async def test_stored_examples_run_before_inline_groups_keyed_by_first_seen_dataset(
    sqlite_instance: MemoryInterface,
) -> None:
    stored = await _stored_example(sqlite_instance, value="stored goal")
    config = ExactExampleDatasetConfiguration(
        examples=[stored],
        seed_groups=[_objective("typed goal"), _objective("other goal", dataset_name=OTHER), _objective("typed 2")],
    )

    grouped = await config.get_attack_groups_by_dataset_async()

    assert {name: [group.objective.value for group in groups] for name, groups in grouped.items()} == {
        DATASET: ["stored goal"],
        INLINE_DATASET_NAME: ["typed goal", "typed 2"],
        OTHER: ["other goal"],
    }
    assert list(grouped) == [DATASET, INLINE_DATASET_NAME, OTHER]
    assert config.get_size_budget() == BoundedDatasetSize(value=4)


@pytest.mark.parametrize("kwargs", [{}, {"examples": (), "seed_groups": []}], ids=["omitted", "empty"])
def test_construction_without_examples_or_seed_groups_raises(kwargs: dict[str, Sequence[object]]) -> None:
    with pytest.raises(ValueError, match="for_resume"):
        ExactExampleDatasetConfiguration(**kwargs)


def test_seed_group_without_an_objective_is_unsupported() -> None:
    no_objective = SeedGroup(seeds=[SeedPrompt(value="SECRET_TURN_TEXT", role="user")])

    with pytest.raises(DatasetExampleSelectionError, match="Seed group 1") as caught:
        ExactExampleDatasetConfiguration(seed_groups=[_objective("goal"), no_objective])

    assert caught.value.code == "unsupported"
    assert "SECRET_TURN_TEXT" not in str(caught.value)


def test_seed_group_passed_twice_is_duplicate() -> None:
    group = _objective("goal")

    with pytest.raises(DatasetExampleSelectionError, match="Seed groups 0 and 2") as caught:
        ExactExampleDatasetConfiguration(seed_groups=[group, _objective("other"), group])

    assert caught.value.code == "duplicate"


@pytest.mark.usefixtures("patch_central_database")
async def test_seed_group_holding_a_stored_example_seed_is_duplicate(sqlite_instance: MemoryInterface) -> None:
    reference, members = await _stored_example(sqlite_instance, value="stored goal")
    copy = SeedGroup(seeds=[SeedObjective(id=members[0].id, value="stored goal", dataset_name=DATASET)])

    with pytest.raises(DatasetExampleSelectionError, match="Seed group 0") as caught:
        ExactExampleDatasetConfiguration(examples=[(reference, members)], seed_groups=[copy])

    assert caught.value.code == "duplicate"
    assert caught.value.selection_key == NAMED
    assert caught.value.example_id == reference.example_id


@pytest.mark.usefixtures("patch_central_database")
async def test_technique_check_reports_every_conflict(sqlite_instance: MemoryInterface) -> None:
    reference, members = await _stored_example(sqlite_instance, value="stored goal", with_turn=True)
    config = ExactExampleDatasetConfiguration(
        examples=[(reference, members)], seed_groups=[_conversation("SECRET_TYPED_GOAL"), _objective("fits")]
    )

    with pytest.raises(DatasetExampleSelectionError, match="4 technique conflicts") as caught:
        config.validate_technique_factories({"objective_only": _OBJECTIVE_ONLY, "adapting": _ADAPTING})

    stored = {"selection_key": NAMED, "example_id": reference.example_id}
    assert caught.value.issues == (
        DatasetExampleSelectionIssue(technique="objective_only", reason=OBJECTIVE_ONLY_REASON, **stored),
        DatasetExampleSelectionIssue(technique="objective_only", reason=OBJECTIVE_ONLY_REASON, seed_group_index=0),
        DatasetExampleSelectionIssue(technique="adapting", reason=ADAPTATION_REASON, **stored),
        DatasetExampleSelectionIssue(technique="adapting", reason=ADAPTATION_REASON, seed_group_index=0),
    )
    assert caught.value.code == "unsupported"
    assert (caught.value.selection_key, caught.value.example_id) == (NAMED, reference.example_id)
    assert all(issue.describe() in str(caught.value) for issue in caught.value.issues)
    assert "SECRET_TYPED_GOAL" not in str(caught.value)


@pytest.mark.usefixtures("patch_central_database")
async def test_single_stored_conflict_keeps_the_message_of_a_stored_example(sqlite_instance: MemoryInterface) -> None:
    reference, members = await _stored_example(sqlite_instance, value="stored goal", with_turn=True)
    config = ExactExampleDatasetConfiguration(examples=[(reference, members)])

    with pytest.raises(DatasetExampleSelectionError) as caught:
        config.validate_technique_factories({"objective_only": _OBJECTIVE_ONLY})

    assert str(caught.value) == (
        f"unsupported: selection_key={NAMED!r} example_id={reference.example_id} "
        f"Technique 'objective_only' cannot run this example unchanged: {OBJECTIVE_ONLY_REASON}"
    )
    assert caught.value.issues == (
        DatasetExampleSelectionIssue(
            technique="objective_only",
            reason=OBJECTIVE_ONLY_REASON,
            selection_key=NAMED,
            example_id=reference.example_id,
        ),
    )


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
            default_dataset_config=DatasetAttackConfiguration(dataset_names=["unused-default"]),
            scenario_result_id=scenario_result_id,
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return build_matrix_atomic_attacks(context=context, objective_scorer=self._objective_scorer)


class _FailingMatrixScenario(_MatrixScenario):
    """Fails after its technique checks have run."""

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        await super()._build_atomic_attacks_async(context=context)
        raise RuntimeError("build failed after the checks")


class _UserPromptsOnlyScenario(_MatrixScenario):
    """Declares a scenario-wide input contract, so its population is checked before attacks are built."""

    def get_dataset_requirements(self) -> SeedGroupRequirements:
        return SeedGroupRequirements(user_prompts_only=True)


async def _initialize(
    *,
    dataset_config: ExactExampleDatasetConfiguration,
    factory: AttackTechniqueFactory,
    resume_id: str | None = None,
    scenario_class: type[_MatrixScenario] = _MatrixScenario,
) -> _MatrixScenario:
    scenario = scenario_class(scenario_result_id=resume_id)
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "dataset_config": dataset_config,
            "include_baseline": False,
            "incompatible_technique_policy": IncompatibleTechniquePolicy.SKIP,
        }
    )
    registry = AttackTechniqueRegistry.get_registry_singleton()
    with patch.object(registry, "get_factories_or_raise", return_value={"direct": factory}):
        await scenario.initialize_async()
    return scenario


def _planned(scenario: _MatrixScenario) -> list[list[tuple[str, int]]]:
    """Each atomic attack's seed groups, as their objectives and prompt counts."""
    return [
        [(group.objective.value, len(group.prompts)) for group in attack.seed_groups]
        for attack in scenario._atomic_attacks
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_compatible_seed_groups_run_unchanged_under_the_skip_policy() -> None:
    direct = AttackTechniqueFactory(name="direct", attack_class=PromptSendingAttack)
    config = ExactExampleDatasetConfiguration(seed_groups=[_conversation("conversation goal"), _objective("goal")])

    scenario = await _initialize(dataset_config=config, factory=direct)

    assert _planned(scenario) == [[("conversation goal", 1), ("goal", 0)]]


@pytest.mark.usefixtures("patch_central_database")
async def test_scenario_refuses_a_technique_that_would_skip_a_seed_group_under_the_skip_policy() -> None:
    config = ExactExampleDatasetConfiguration(seed_groups=[_objective("goal"), _conversation("SECRET_TYPED_GOAL")])

    with pytest.raises(DatasetExampleSelectionError) as caught:
        await _initialize(dataset_config=config, factory=_OBJECTIVE_ONLY)

    assert str(caught.value) == (
        f"unsupported: seed_group_index=1 Technique 'direct' cannot run this example unchanged: {OBJECTIVE_ONLY_REASON}"
    )
    assert caught.value.issues == (
        DatasetExampleSelectionIssue(technique="direct", reason=OBJECTIVE_ONLY_REASON, seed_group_index=1),
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_scenario_with_dataset_requirements_reports_a_group_no_technique_can_run() -> None:
    """The scenario's coverage check would otherwise leave the group out before attacks are built."""
    config = ExactExampleDatasetConfiguration(seed_groups=[_objective("goal"), _conversation("conversation goal")])

    with pytest.raises(DatasetExampleSelectionError) as caught:
        await _initialize(dataset_config=config, factory=_OBJECTIVE_ONLY, scenario_class=_UserPromptsOnlyScenario)

    assert caught.value.issues == (
        DatasetExampleSelectionIssue(technique="direct", reason=OBJECTIVE_ONLY_REASON, seed_group_index=1),
    )


def test_compound_configuration_refuses_an_exact_child() -> None:
    exact = ExactExampleDatasetConfiguration(seed_groups=[_objective("goal")])

    with pytest.raises(DatasetExampleSelectionError, match="Pass the ExactExampleDatasetConfiguration") as caught:
        CompoundDatasetAttackConfiguration(
            configurations=[DatasetAttackConfiguration(seed_groups=[_objective("sampled goal")]), exact]
        )

    assert caught.value.code == "conflicting_mode"


@pytest.mark.usefixtures("patch_central_database")
async def test_conflicts_are_raised_from_a_later_build_failure() -> None:
    config = ExactExampleDatasetConfiguration(seed_groups=[_conversation("conversation goal")])

    with pytest.raises(DatasetExampleSelectionError) as caught:
        await _initialize(dataset_config=config, factory=_OBJECTIVE_ONLY, scenario_class=_FailingMatrixScenario)

    assert [issue.seed_group_index for issue in caught.value.issues] == [0]
    assert isinstance(caught.value.__cause__, RuntimeError)


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_runs_the_seed_groups_stored_with_the_run() -> None:
    direct = AttackTechniqueFactory(name="direct", attack_class=PromptSendingAttack)
    config = ExactExampleDatasetConfiguration(seed_groups=[_conversation("conversation goal"), _objective("goal")])
    original = await _initialize(dataset_config=config, factory=direct)

    resumed = await _initialize(
        dataset_config=ExactExampleDatasetConfiguration.for_resume(),
        factory=direct,
        resume_id=original._scenario_result_id,
    )

    assert resumed._build_run_plan() == original._build_run_plan()
    assert _planned(resumed) == [[("conversation goal", 1), ("goal", 0)]]
