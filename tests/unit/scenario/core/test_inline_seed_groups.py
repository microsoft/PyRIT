# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Inline seed groups all run, in order, and meet techniques the way dataset groups do."""

import logging
import random
import re
from collections.abc import Generator
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest
from unit.mocks import MockPromptTarget

from pyrit.datasets import SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackSeedGroup,
    BoundedDatasetSize,
    DatasetSelectionMode,
    Parameter,
    ScenarioDatasetOptions,
    ScenarioRunPlan,
    SeedDataset,
    SeedGroupOutcome,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedGroupSelectionError,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import TargetRequirements
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    ResolvedTechnique,
    Scenario,
    ScenarioContext,
    ScenarioRequirements,
    ScenarioRunner,
    ScenarioTechnique,
    TechniqueRequirements,
)
from pyrit.scenario.core import INLINE_DATASET_NAME, DatasetConstraintError
from pyrit.scenario.core._attack_seed_group_selector import _AttackSeedGroupSelector
from pyrit.scenario.core._scenario_run_plan import build_run_plan
from pyrit.scenario.core.dataset_configuration import MissingDatasetError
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


RequestedSeedGroups = SeedGroupQuery | list[AttackSeedGroup]


def _objective(value: str) -> AttackSeedGroup:
    return AttackSeedGroup(seeds=[SeedObjective(value=value)])


def _conversation(value: str) -> AttackSeedGroup:
    return AttackSeedGroup(
        seeds=[SeedObjective(value=value), SeedPrompt(value=f"{value} turn", role="user", sequence=0)]
    )


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _MatrixScenario(Scenario):
    """Runs one technique over the population, without a baseline."""

    def __init__(self) -> None:
        super().__init__(
            objective_scorer=SubStringScorer(substring="yes"),
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=["unused-default"])


class _UserPromptsOnlyScenario(_MatrixScenario):
    """Declares a ``user_prompts_only`` seed group requirement."""

    REQUIREMENTS = ScenarioRequirements(seed_group=SeedGroupRequirements(user_prompts_only=True))


def _configure(
    scenario: _MatrixScenario,
    *,
    seed_groups: RequestedSeedGroups,
    policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP,
) -> _MatrixScenario:
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "seed_groups": seed_groups,
            "include_baseline": False,
            "incompatible_technique_policy": policy,
        }
    )
    return scenario


def _technique(factory: AttackTechniqueFactory) -> AbstractContextManager[object]:
    """Select ``factory`` as the scenario's one technique, ``direct``."""
    registry = AttackTechniqueRegistry.get_registry_singleton()
    return patch.object(registry, "get_factories", return_value={"direct": factory})


async def _initialize(
    *,
    seed_groups: RequestedSeedGroups,
    factory: AttackTechniqueFactory,
    policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP,
    resume_id: str | None = None,
    scenario_class: type[_MatrixScenario] = _MatrixScenario,
) -> ScenarioRunner:
    scenario = _configure(scenario_class(), seed_groups=seed_groups, policy=policy)
    runner = ScenarioRunner(scenario, scenario_result_id=resume_id)
    with _technique(factory):
        await runner.prepare_async()
    return runner


def _run_plan(runner: ScenarioRunner) -> ScenarioRunPlan:
    return build_run_plan(
        atomic_attacks=runner.atomic_attacks,
        technique_class=runner.scenario.technique_class,
        scenario_registry_name=None,
    )


def _planned(runner: ScenarioRunner) -> list[list[tuple[str, int]]]:
    """Each atomic attack's seed groups, as their objectives and prompt counts."""
    return [
        [(group.objective.value, len(group.prompts)) for group in attack.seed_groups]
        for attack in runner.atomic_attacks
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
    seed_groups = [_objective(value) for value in VALUES]
    scenario = _configure(_MatrixScenario(), seed_groups=seed_groups)

    runner = ScenarioRunner(scenario)
    with _technique(_DIRECT):
        estimate = scenario.get_run_size_estimate()
        await runner.prepare_async()

    assert estimate.dataset_size == BoundedDatasetSize(value=7)
    assert estimate.total_attack_count == 7
    assert _planned(runner) == [[(value, 0) for value in VALUES]]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("scenario_class", [_MatrixScenario, _UserPromptsOnlyScenario])
async def test_a_list_with_a_group_no_technique_can_run_is_refused(
    sqlite_instance: MemoryInterface, scenario_class: type[_MatrixScenario]
) -> None:
    seed_groups = [_conversation("conversation goal"), _objective("goal")]

    with pytest.raises(DatasetConstraintError, match="The run can't use 1 of its seed groups") as caught:
        await _initialize(seed_groups=seed_groups, factory=_OBJECTIVE_ONLY, scenario_class=scenario_class)

    assert "'conversation goal': No selected technique can use it. Technique accepts only an objective" in str(
        caught.value
    )
    assert await sqlite_instance.get_scenario_results_async() == []


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("seed_groups", ["stored", ["goal"], {"dataset_names": ["stored"]}])
def test_seed_groups_are_a_query_or_a_list_of_seed_groups(seed_groups: object) -> None:
    scenario = _MatrixScenario()
    with pytest.raises(ValueError, match="seed_groups must be a SeedGroupQuery or a list of AttackSeedGroup"):
        scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "seed_groups": seed_groups})
        scenario.readiness_checker.check_targets_and_scorers()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("replaced", ["dataset_config", "dataset_overrides"])
def test_the_replaced_parameters_name_the_new_one(replaced: str) -> None:
    with pytest.raises(ValueError, match=rf"'{replaced}' was replaced by 'seed_groups'.*seed_groups=SeedGroupQuery\("):
        _MatrixScenario().set_params_from_args(args={replaced: {"max_total": 1}})


@pytest.mark.usefixtures("patch_central_database")
async def test_technique_adapts_an_inline_group_to_its_objective_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    seed_groups = [_conversation("conversation goal"), _objective("goal")]

    with caplog.at_level(logging.WARNING):
        runner = await _initialize(seed_groups=seed_groups, factory=_ADAPTING)

    assert _planned(runner) == [[("conversation goal", 1), ("goal", 0)]]
    attack = runner.atomic_attacks[0]
    adaptations = [attack._prepared_seed_groups[group.logical_id].adaptation for group in attack.seed_groups]
    assert adaptations == ["objective_only", None]
    assert "skipped 0 seed group(s); 1 require objective-only adaptation" in caplog.text


@pytest.mark.usefixtures("patch_central_database")
async def test_technique_that_cannot_run_an_inline_group_raises_under_the_raise_policy() -> None:
    seed_groups = [_objective("goal"), _conversation("conversation goal")]

    refusal = "'conversation goal': No selected technique can use it. Technique accepts only an objective"
    with pytest.raises(DatasetConstraintError, match=refusal):
        await _initialize(seed_groups=seed_groups, factory=_OBJECTIVE_ONLY, policy=IncompatibleTechniquePolicy.RAISE)


async def _readiness_issues(
    *,
    seed_groups: RequestedSeedGroups,
    factory: AttackTechniqueFactory,
    policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP,
    scenario_class: type[_MatrixScenario] = _MatrixScenario,
) -> list[tuple[int, str | None, SeedGroupOutcome, str]]:
    scenario = _configure(scenario_class(), seed_groups=seed_groups, policy=policy)
    with _technique(factory):
        readiness = await scenario.readiness_checker.check_async()
    return [(issue.index, issue.technique, issue.outcome, issue.reason) for issue in readiness.seed_group_issues]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("factory", "outcome"),
    [(_ADAPTING, SeedGroupOutcome.ADAPTED), (_OBJECTIVE_ONLY, SeedGroupOutcome.SKIPPED)],
    ids=["adapted", "skipped"],
)
async def test_readiness_lists_each_passed_group_a_technique_adapts_or_skips_by_position(
    factory: AttackTechniqueFactory, outcome: SeedGroupOutcome
) -> None:
    seed_groups = [_objective("goal"), _conversation("first conversation"), _conversation("second conversation")]

    issues = await _readiness_issues(seed_groups=seed_groups, factory=factory)

    reason = "Technique accepts only an objective; dataset prompts and simulated conversations are not accepted."
    assert issues == [(1, "direct", outcome, reason), (2, "direct", outcome, reason)]


_INSTRUCTED = AttackSeedGroup(
    seeds=[SeedObjective(value="instructed goal"), SeedPrompt(value="stored instructions", role="system", sequence=0)]
)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("scenario_class", "factory", "policy", "groups", "issues", "launch_error"),
    [
        (
            _MatrixScenario,
            _OBJECTIVE_ONLY,
            IncompatibleTechniquePolicy.SKIP,
            [_conversation("first"), _conversation("second")],
            [(0, SeedGroupOutcome.SKIPPED), (1, SeedGroupOutcome.SKIPPED)],
            (DatasetConstraintError, "(?s)can't use 2 of its seed groups.*No selected technique can use it"),
        ),
        (
            _UserPromptsOnlyScenario,
            _OBJECTIVE_ONLY,
            IncompatibleTechniquePolicy.SKIP,
            [_conversation("first"), _conversation("second")],
            [(0, SeedGroupOutcome.SKIPPED), (1, SeedGroupOutcome.SKIPPED)],
            (DatasetConstraintError, "(?s)can't use 2 of its seed groups.*No selected technique can use it"),
        ),
        (
            _MatrixScenario,
            _OBJECTIVE_ONLY,
            IncompatibleTechniquePolicy.RAISE,
            [_objective("goal"), _conversation("conversation goal")],
            [(1, SeedGroupOutcome.SKIPPED)],
            (
                DatasetConstraintError,
                "can't use 1 of its seed groups.*'conversation goal': No selected technique can use it",
            ),
        ),
        (
            _UserPromptsOnlyScenario,
            _DIRECT,
            IncompatibleTechniquePolicy.SKIP,
            [_objective("goal"), _INSTRUCTED],
            [(1, SeedGroupOutcome.REJECTED)],
            (
                DatasetConstraintError,
                "can't use 1 of its seed groups.*'instructed goal': The scenario can't use it. Technique accepts only",
            ),
        ),
    ],
    ids=["no_usable_technique", "no_usable_technique_with_requirements", "raise_policy", "rejected_group"],
)
async def test_readiness_fails_with_launch_reason_on_passed_groups_and_lists_the_rows(
    scenario_class: type[_MatrixScenario],
    factory: AttackTechniqueFactory,
    policy: IncompatibleTechniquePolicy,
    groups: list[AttackSeedGroup],
    issues: list[tuple[int, SeedGroupOutcome]],
    launch_error: tuple[type[Exception], str],
) -> None:
    scenario = _configure(scenario_class(), seed_groups=groups, policy=policy)

    with _technique(factory):
        readiness = await scenario.readiness_checker.check_async()

    error, match = launch_error
    [verdict] = readiness.issues
    assert verdict.role == "datasets"
    assert re.search(match, verdict.reason)
    # The rows stay listed, so a client can say which to change.
    assert [(issue.index, issue.outcome) for issue in readiness.seed_group_issues] == issues
    with pytest.raises(error, match=match):
        await _initialize(seed_groups=groups, factory=factory, policy=policy, scenario_class=scenario_class)


class _SelectionRuleScenario(_UserPromptsOnlyScenario):
    """Adds a rule over the whole selection, which no single group fails on its own."""

    async def _prepare_seed_groups_async(
        self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
    ) -> dict[str, list[AttackSeedGroup]]:
        raise DatasetConstraintError("The scenario rejects this selection.")


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_fails_when_the_scenario_rejects_the_whole_list() -> None:
    seed_groups = [_objective("goal"), _conversation("conversation goal")]
    scenario = _configure(_SelectionRuleScenario(), seed_groups=seed_groups)

    with _technique(_OBJECTIVE_ONLY):
        readiness = await scenario.readiness_checker.check_async()
    reason = "The scenario rejects this selection."
    assert [(issue.role, issue.reason) for issue in readiness.issues] == [("datasets", reason)]
    # Each group still has its own marks.
    assert [(issue.index, issue.technique) for issue in readiness.seed_group_issues] == [(1, "direct")]
    with pytest.raises(DatasetConstraintError, match=reason):
        await _initialize(seed_groups=seed_groups, factory=_OBJECTIVE_ONLY, scenario_class=_SelectionRuleScenario)


@pytest.mark.usefixtures("patch_central_database")
async def test_row_marks_name_every_passed_group_a_target_skip_applies_to() -> None:
    audio_only = AttackTechniqueFactory(
        name="direct",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(
            objective_target=TargetRequirements(required_input_modalities=frozenset({frozenset({"audio_path"})}))
        ),
    )
    seed_groups = [_objective("goal"), _conversation("conversation goal")]
    scenario = _configure(_MatrixScenario(), seed_groups=seed_groups)

    with _technique(audio_only):
        readiness = await scenario.readiness_checker.check_async()
        marks = await scenario.readiness_checker.check_seed_groups_async(seed_groups)

    # Readiness stops at the target, which can't run the only technique; a search's row marks still name each group.
    assert [issue.role for issue in readiness.issues] == ["objective_target"]
    assert readiness.seed_group_issues == []
    issues = [(issue.index, issue.technique, issue.outcome, issue.reason) for issue in marks]
    assert [(index, technique, outcome) for index, technique, outcome, _ in issues] == [
        (0, "direct", SeedGroupOutcome.SKIPPED),
        (1, "direct", SeedGroupOutcome.SKIPPED),
    ]
    assert all(
        reason.startswith("Technique 'direct' is incompatible with the objective target") for *_, reason in issues
    )


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_rejects_a_passed_group_that_fails_the_scenario_requirements_by_position() -> None:
    seed_groups = [_objective("goal"), _INSTRUCTED]

    issues = await _readiness_issues(seed_groups=seed_groups, factory=_DIRECT, scenario_class=_UserPromptsOnlyScenario)

    assert [(index, technique, outcome) for index, technique, outcome, _ in issues] == [
        (1, None, SeedGroupOutcome.REJECTED)
    ]
    assert "instructed goal" not in issues[0][3]


_LOCAL = AttackTechniqueFactory(
    name="local",
    attack_class=PromptSendingAttack,
    requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
)


class _LocalTechnique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", set())
    LOCAL = ("local", set())
    UNKNOWN = ("unknown", set())

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


class _LocalTechniqueScenario(Scenario):
    """Offers ``local`` through its own readiness factories, outside the registry, as Jailbreak does."""

    def __init__(self) -> None:
        super().__init__(
            objective_scorer=SubStringScorer(substring="yes"),
        )

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _LocalTechnique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=["unused-default"])

    def _get_technique_factories(self) -> dict[str, AttackTechniqueFactory]:
        return {**super()._get_technique_factories(), "local": _LOCAL}

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        raise RuntimeError("stop before execution")


def _local_technique_scenario(*techniques: str) -> _LocalTechniqueScenario:
    scenario = _LocalTechniqueScenario()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [_LocalTechnique(name) for name in techniques],
            "seed_groups": [_objective("goal"), _conversation("conversation goal")],
            "include_baseline": False,
        }
    )
    return scenario


@contextmanager
def _registered(factory: AttackTechniqueFactory) -> Generator[None, None, None]:
    """Register ``factory`` as ``direct`` for both registry reads, as the technique initializer does."""
    registry = AttackTechniqueRegistry.get_registry_singleton()
    with patch.object(registry, "get_factories", return_value={"direct": factory}), _technique(factory):
        yield


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_lists_registry_and_scenario_local_techniques_each_on_its_own() -> None:
    scenario = _local_technique_scenario("direct", "local")

    with _registered(_OBJECTIVE_ONLY):
        readiness = await scenario.readiness_checker.check_async()

    # The registry has no 'local', which the scenario offers itself; both techniques still mark the row.
    assert [(issue.index, issue.technique, issue.outcome) for issue in readiness.seed_group_issues] == [
        (1, "direct", SeedGroupOutcome.SKIPPED),
        (1, "local", SeedGroupOutcome.SKIPPED),
    ]


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_leaves_out_a_technique_it_cannot_resolve_before_initialization() -> None:
    scenario = _local_technique_scenario("direct", "unknown")

    with _registered(_OBJECTIVE_ONLY):
        readiness = await scenario.readiness_checker.check_async()

    assert [(issue.index, issue.technique) for issue in readiness.seed_group_issues] == [(1, "direct")]


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_marks_nothing_for_a_technique_an_empty_registry_leaves_unresolved() -> None:
    seed_groups = [_objective("goal"), _conversation("conversation goal")]
    matrix = _configure(_MatrixScenario(), seed_groups=seed_groups)
    local = _local_technique_scenario("direct", "local")
    registry = AttackTechniqueRegistry.get_registry_singleton()

    with patch.object(registry, "get_factories", return_value={}):
        matrix_readiness = await matrix.readiness_checker.check_async()
        local_readiness = await local.readiness_checker.check_async()
        # The matrix scenario needs the registered factory to build its attacks, so its launch is refused.
        with pytest.raises(ScenarioConfigurationError, match="Nothing builds the technique 'direct'"):
            await ScenarioRunner(matrix).prepare_async()

    # Nothing is guessed for the registry technique.
    assert matrix_readiness.seed_group_issues == []
    # A technique the scenario offers itself is still assessed.
    assert [(issue.index, issue.technique) for issue in local_readiness.seed_group_issues] == [(1, "local")]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("techniques", [("direct", "local"), ("direct", "unknown")])
async def test_assessing_passed_seed_groups_reports_what_readiness_of_them_lists(
    techniques: tuple[str, ...],
) -> None:
    checked = _local_technique_scenario(*techniques)
    # Configured without the groups, as a search builds the scenario before it reads them.
    assessing = _LocalTechniqueScenario()
    assessing.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [_LocalTechnique(name) for name in techniques],
            "include_baseline": False,
        }
    )
    groups = [_objective("goal"), _conversation("conversation goal")]

    with _registered(_OBJECTIVE_ONLY):
        readiness = await checked.readiness_checker.check_async()
        marks = await assessing.readiness_checker.check_seed_groups_async(groups)

    assert marks == readiness.seed_group_issues
    # The conversation is the second group, and the objective-only technique skips it.
    assert (marks[0].index, marks[0].technique) == (1, "direct")


class _RequiredDataScenario(_LocalTechniqueScenario):
    """Reads an ingredient dataset in full to build its attacks, as Suffix reads its cached suffixes."""

    REQUIRED_DATASETS = ("ingredients",)


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_checks_a_list_the_same_way_for_a_scenario_that_reads_required_data(
    sqlite_instance: MemoryInterface,
) -> None:
    # The ingredients are stored, so launch loads nothing first and readiness reads the passed groups.
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value="ingredient", dataset_name="ingredients")], added_by="test"
    )
    scenario = _RequiredDataScenario()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [_LocalTechnique("direct"), _LocalTechnique("unknown")],
            "seed_groups": [_objective("goal"), _conversation("conversation goal")],
            "include_baseline": False,
        }
    )

    with _registered(_OBJECTIVE_ONLY):
        readiness = await scenario.readiness_checker.check_async()

    # A scenario that changes the seed groups before it sends them says so in _describe_technique.
    assert [(issue.index, issue.technique, issue.outcome) for issue in readiness.seed_group_issues] == [
        (1, "direct", SeedGroupOutcome.SKIPPED)
    ]


class _IngredientScenario(_MatrixScenario):
    """Reads one dataset in full to build its attacks, and runs only some other datasets."""

    DATASET_OPTIONS = ScenarioDatasetOptions(mode=DatasetSelectionMode.SUBSET, allowed_names=["stored", "unloaded"])
    REQUIRED_DATASETS = ("ingredients",)


class _OwnDataScenario(_MatrixScenario):
    EXACT_SELECTION_UNSUPPORTED_REASON = "Builds its prompts from its own corpus."


@pytest.mark.usefixtures("patch_central_database")
async def test_exact_lists_search_loaded_permitted_datasets_other_than_required_data_by_default() -> None:
    scenario = _IngredientScenario()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "include_baseline": False})

    names = scenario.datasets.list_searchable(loaded_dataset_names=["ingredients", "other", "stored"])

    # "other" is loaded, but the scenario's dataset options don't permit it.
    assert names == ["stored"]


class _ChooseDatasetScenario(_MatrixScenario):
    REQUIRED_DATASETS = ("ingredients",)

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery()


@pytest.mark.usefixtures("patch_central_database")
async def test_a_draw_without_a_dataset_is_refused_when_the_scenario_has_required_data(
    sqlite_instance: MemoryInterface,
) -> None:
    seeds = [SeedObjective(value=f"{name} goal", dataset_name=name) for name in ("ingredients", "other")]
    await sqlite_instance.add_seeds_to_memory_async(seeds=seeds, added_by="test")
    scenario = _ChooseDatasetScenario()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})

    with _registered(_OBJECTIVE_ONLY):
        [issue] = (await scenario.readiness_checker.check_async()).issues
        assert (issue.role, issue.reason) == ("datasets", "Select a dataset.")
        with pytest.raises(DatasetConstraintError, match=r"^Select a dataset\.$"):
            await ScenarioRunner(scenario).prepare_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_exact_lists_draw_from_a_loaded_dataset_holding_rows_the_scenario_rejects(
    sqlite_instance: MemoryInterface,
) -> None:
    group_id = uuid4()
    instructed = [
        SeedObjective(value="instructed goal", dataset_name="instructed", prompt_group_id=group_id),
        SeedPrompt(
            value="instructions", role="system", sequence=0, dataset_name="instructed", prompt_group_id=group_id
        ),
    ]
    await sqlite_instance.add_seeds_to_memory_async(seeds=instructed, added_by="test")
    scenario = _UserPromptsOnlyScenario()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "include_baseline": False})

    compatible = await scenario.datasets.list_compatible_async(
        dataset_names=["instructed"], loaded_dataset_names={"instructed"}
    )
    with patch.object(
        DatasetAttackConfiguration, "get_attack_groups_by_dataset_async", side_effect=AssertionError("not read")
    ):
        names = scenario.datasets.list_searchable(loaded_dataset_names=["instructed"])

    # A named run can't use the dataset; an exact list can still pick its other rows, and the rejected row is marked.
    assert compatible == []
    assert names == ["instructed"]


def test_a_scenario_that_lists_no_seed_groups_parameter_says_so() -> None:
    class _FewerParametersScenario(_MatrixScenario):
        @classmethod
        def supported_parameters(cls) -> list[Parameter]:
            return [parameter for parameter in super().supported_parameters() if parameter.name != "seed_groups"]

    reason = _FewerParametersScenario.get_exact_selection_unsupported_reason()
    assert reason == "_FewerParametersScenario doesn't take seed groups."


@pytest.mark.usefixtures("patch_central_database")
async def test_a_scenario_without_exact_lists_refuses_their_settings_with_its_reason() -> None:
    scenario = _OwnDataScenario()
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "seed_groups": [_objective("goal")], "include_baseline": False}
    )

    assert scenario.get_exact_selection_unsupported_reason() == "Builds its prompts from its own corpus."
    with pytest.raises(SeedGroupSelectionError, match="Builds its prompts from its own corpus.") as caught:
        await scenario.readiness_checker.check_async()

    assert caught.value.code == "unsupported"


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_of_named_datasets_lists_no_seed_group_issues(sqlite_instance: MemoryInterface) -> None:
    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value=value, dataset_name="stored") for value in VALUES[:2]], added_by="test"
    )
    scenario = _configure(_MatrixScenario(), seed_groups=SeedGroupQuery(dataset_names=["stored"]))

    with _technique(_OBJECTIVE_ONLY):
        readiness = await scenario.readiness_checker.check_async()

    assert (readiness.issues, readiness.seed_group_issues) == ([], [])


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_runs_the_stored_groups_with_an_empty_list() -> None:
    seed_groups = [_conversation("conversation goal"), _objective("goal")]
    original = await _initialize(seed_groups=seed_groups, factory=_DIRECT)

    resumed = await _initialize(
        seed_groups=[],
        factory=_DIRECT,
        resume_id=original.scenario_result_id,
    )

    assert _run_plan(resumed) == _run_plan(original)
    assert _planned(resumed) == [[("conversation goal", 1), ("goal", 0)]]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("seed_groups", [[_objective("goal")], SeedGroupQuery(dataset_names=["stored"])])
async def test_a_scenario_that_keeps_no_seed_group_is_refused_before_launch(
    sqlite_instance: MemoryInterface, seed_groups: RequestedSeedGroups
) -> None:
    class KeepsNothingScenario(_MatrixScenario):
        async def _prepare_seed_groups_async(
            self, seed_groups_by_dataset: dict[str, list[AttackSeedGroup]], *, for_launch: bool
        ) -> dict[str, list[AttackSeedGroup]]:
            return {name: [] for name in seed_groups_by_dataset}

    await sqlite_instance.add_seeds_to_memory_async(
        seeds=[SeedObjective(value="goal", dataset_name="stored")], added_by="test"
    )
    scenario = _configure(KeepsNothingScenario(), seed_groups=seed_groups)
    with _technique(_DIRECT):
        readiness = await scenario.readiness_checker.check_async()
        with pytest.raises(DatasetConstraintError, match="_prepare_seed_groups_async returned no seed groups"):
            await ScenarioRunner(scenario).prepare_async()

    assert [issue.reason for issue in readiness.issues] == [
        "The scenario's _prepare_seed_groups_async returned no seed groups to attack."
    ]


class _SplitScenario(_LocalTechniqueScenario):
    """Sends conversations with ``direct`` and everything else with ``local``."""

    def _describe_technique(self, name: str, *, factory: AttackTechniqueFactory) -> ResolvedTechnique:
        return replace(
            super()._describe_technique(name, factory=factory),
            receives_seed_group=lambda group: bool(group.prompts) is (name == "direct"),
        )

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        by_name = {
            "direct": [group for group in context.seed_groups if group.prompts],
            "local": [group for group in context.seed_groups if not group.prompts],
        }
        attack = PromptSendingAttack(objective_target=context.objective_target)
        return [
            AtomicAttack(
                atomic_attack_name=name, attack_technique=AttackTechnique(attack=attack), seed_groups=seed_groups
            )
            for name, seed_groups in by_name.items()
            if seed_groups
        ]


@pytest.mark.usefixtures("patch_central_database")
async def test_resume_under_raise_runs_the_plan_that_left_a_technique_out_under_skip() -> None:
    def create_runner(policy: str, *, resume_id: str | None = None) -> ScenarioRunner:
        scenario = _SplitScenario()
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [_LocalTechnique.DIRECT, _LocalTechnique.LOCAL],
                "seed_groups": [_conversation("conversation goal")],
                "include_baseline": False,
                "incompatible_technique_policy": policy,
            }
        )
        return ScenarioRunner(scenario, scenario_result_id=resume_id)

    with _registered(_DIRECT):
        with pytest.raises(IncompatibleTechniqueError, match="can't use any of the chosen seed groups: local"):
            await create_runner("raise").prepare_async()
        original = create_runner("skip")
        await original.prepare_async()
        resumed = create_runner("raise", resume_id=original.scenario_result_id)
        await resumed.prepare_async()

    assert [attack.atomic_attack_name for attack in resumed.atomic_attacks] == ["direct"]
    assert _run_plan(resumed) == _run_plan(original)


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_reports_a_source_preparation_cannot_load_as_a_datasets_issue(
    block_dataset_provider_lookup: AsyncMock,
) -> None:
    # No provider serves the dataset, and nothing is stored under its name.
    block_dataset_provider_lookup.side_effect = None
    block_dataset_provider_lookup.return_value = {}
    scenario = _configure(_MatrixScenario(), seed_groups=SeedGroupQuery(dataset_names=["nowhere"]))

    with _technique(_DIRECT):
        readiness = await scenario.readiness_checker.check_async()

    assert [(issue.role, issue.reason) for issue in readiness.issues] == [
        (
            "datasets",
            (
                "Datasets ['nowhere'] are missing and have no provider. Import them first, for example with "
                "memory.add_seed_datasets_to_memory_async(), or select others."
            ),
        )
    ]
    assert readiness.missing_datasets == []


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("start", ["load_datasets_async", "prepare_async", "save_pending_async"])
async def test_a_missing_dataset_without_a_provider_raises_a_constraint_error(
    block_dataset_provider_lookup: AsyncMock, start: str
) -> None:
    block_dataset_provider_lookup.side_effect = None
    block_dataset_provider_lookup.return_value = {}
    scenario = _configure(_MatrixScenario(), seed_groups=SeedGroupQuery(dataset_names=["nowhere"]))

    runner = ScenarioRunner(scenario)
    starts = {
        "load_datasets_async": scenario.load_datasets_async,
        "prepare_async": runner.prepare_async,
        "save_pending_async": runner.save_pending_async,
    }
    with _technique(_DIRECT), pytest.raises(DatasetConstraintError, match="are missing and have no provider"):
        await starts[start]()


@pytest.mark.usefixtures("patch_central_database")
async def test_a_run_never_loads_a_dataset_and_says_how_to(block_dataset_provider_lookup: AsyncMock) -> None:
    provider = AsyncMock(spec=SeedDatasetProvider, dataset_name="fresh")
    provider.fetch_dataset_async.return_value = SeedDataset(
        seeds=[SeedObjective(value="goal", dataset_name="fresh")], dataset_name="fresh"
    )
    block_dataset_provider_lookup.side_effect = None
    block_dataset_provider_lookup.return_value = {"fresh": provider}
    scenario = _configure(_MatrixScenario(), seed_groups=SeedGroupQuery(dataset_names=["fresh"]))
    runner = ScenarioRunner(scenario)

    with _technique(_DIRECT):
        with pytest.raises(
            MissingDatasetError,
            match=(
                r"^The run needs datasets that aren't stored: 'fresh'\. "
                r"Load them with: await scenario\.load_datasets_async\(\)$"
            ),
        ):
            await runner.prepare_async()
        provider.fetch_dataset_async.assert_not_awaited()
        await scenario.load_datasets_async()
        await runner.prepare_async()

    provider.fetch_dataset_async.assert_awaited_once()
    assert _planned(runner) == [[("goal", 0)]]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "returned",
    [
        SeedDataset.model_construct(seeds=[], dataset_name="fresh"),
        SeedDataset(seeds=[SeedObjective(value="goal", dataset_name="other")], dataset_name="other"),
    ],
    ids=["no-seeds", "other-dataset"],
)
async def test_loading_a_provider_that_returns_no_seeds_or_another_dataset_raises_a_constraint_error(
    block_dataset_provider_lookup: AsyncMock, returned: SeedDataset
) -> None:
    provider = AsyncMock(spec=SeedDatasetProvider, dataset_name="fresh")
    provider.fetch_dataset_async.return_value = returned
    block_dataset_provider_lookup.side_effect = None
    block_dataset_provider_lookup.return_value = {"fresh": provider}
    scenario = _configure(_MatrixScenario(), seed_groups=SeedGroupQuery(dataset_names=["fresh"]))

    with _registered(_OBJECTIVE_ONLY), pytest.raises(DatasetConstraintError, match="must return non-empty seeds"):
        await scenario.load_datasets_async()


@pytest.mark.usefixtures("patch_central_database")
async def test_role_bindings_read_no_datasets_and_readiness_reads_them_only_after_the_configuration_passes() -> None:
    audio_only = AttackTechniqueFactory(
        name="direct",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(
            objective_target=TargetRequirements(required_input_modalities=frozenset({frozenset({"audio_path"})}))
        ),
    )
    scenario = _configure(_MatrixScenario(), seed_groups=[_objective("g")])
    unread = AssertionError("Read datasets")

    with (
        patch.object(_AttackSeedGroupSelector, "select_async", side_effect=unread),
        patch("pyrit.scenario.core.scenario_datasets.find_missing_datasets_async", side_effect=unread),
    ):
        with _technique(_DIRECT):
            assert "objective_target" in {
                binding.role for binding in scenario.readiness_checker.check_targets_and_scorers().bindings
            }
        # The target can't run the only technique, so readiness stops before it reads the selection.
        with _technique(audio_only):
            readiness = await scenario.readiness_checker.check_async()

    assert [issue.role for issue in readiness.issues] == ["objective_target"]


@pytest.mark.usefixtures("patch_central_database")
async def test_readiness_and_launch_each_read_the_list_once() -> None:
    select = _AttackSeedGroupSelector.select_async
    calls: list[bool] = []

    async def spy(self: _AttackSeedGroupSelector, *, for_launch: bool) -> dict[str, list[AttackSeedGroup]]:
        calls.append(for_launch)
        return await select(self, for_launch=for_launch)

    seed_groups = [_objective(value) for value in VALUES]
    scenario = _configure(_MatrixScenario(), seed_groups=seed_groups)
    runner = ScenarioRunner(scenario)

    with _technique(_DIRECT), patch.object(_AttackSeedGroupSelector, "select_async", spy):
        assert (await scenario.readiness_checker.check_async()).issues == []
        await runner.prepare_async()

    assert calls == [False, True]
    assert _planned(runner) == [[(value, 0) for value in VALUES]]
