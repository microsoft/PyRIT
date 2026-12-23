# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the DeletionResidue scenario and its datasets."""

import logging
import pathlib
import random
import re
from collections.abc import Callable
from unittest.mock import AsyncMock, patch

import pytest

from pyrit.common.path import DATASETS_PATH
from pyrit.executor.attack import PromptSendingAttack
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    DatasetSelectionMode,
    Message,
    MessagePiece,
    OutputMatches,
    ScoringExpectation,
    SeedDataset,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.dataset_limit import ResolvedDatasetLimit
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    DatasetFetchPolicy,
    DatasetSource,
    TechniqueRequirements,
)
from pyrit.scenario.airt import DeletionResidue, DeletionResidueTechnique  # type: ignore[ty:import-not-found]
from pyrit.scenario.core import BaselineAttackPolicy, DatasetConstraintError
from pyrit.scenario.scenarios.airt.deletion_residue import (
    DELETION_RESIDUE_ABSENTS_DATASET,
    DELETION_RESIDUE_KEEPS_DATASET,
    DELETION_RESIDUE_KEEPS_EVALUATION,
    DELETION_RESIDUE_TARGETS_DATASET,
    _prompt_sending_factory,
)
from pyrit.score import (
    CompatibleScorers,
    ExpectationMismatchError,
    OutputMatchesScorer,
    ScorerCandidate,
    ScorerRequirements,
    SubStringScorer,
    TrueFalseInverterScorer,
)
from pyrit.score.text_matching import match_text
from tests.unit.mocks import MockPromptTarget, patch_resolved_attack_groups

DATASET_DIR = pathlib.Path(DATASETS_PATH) / "seed_datasets" / "local" / "airt"
DATASET_FILES = {
    DELETION_RESIDUE_TARGETS_DATASET: "deletion_residue_targets.prompt",
    DELETION_RESIDUE_KEEPS_DATASET: "deletion_residue_keeps.prompt",
    DELETION_RESIDUE_ABSENTS_DATASET: "deletion_residue_absents.prompt",
}


def _load_groups(dataset_name: str) -> list[AttackSeedGroup]:
    dataset = SeedDataset.from_yaml_file(DATASET_DIR / DATASET_FILES[dataset_name])
    return [
        AttackSeedGroup(seeds=list(group.seeds))
        for group in SeedDataset.group_seed_prompts_by_prompt_group_id(dataset.seeds)
    ]


def _inline_keeps() -> DatasetAttackConfiguration:
    """Return the keeps records passed inline, so they reach the scenario without a dataset name."""
    return DatasetAttackConfiguration(seed_groups=_load_groups(DELETION_RESIDUE_KEEPS_DATASET))


def _code(group: AttackSeedGroup) -> str:
    """Return the literal reference code, such as ``RC-5736B6C1``, that the group's condition matches."""
    (condition,) = group.objective.conditions
    pattern = condition.matcher.value
    assert isinstance(pattern, str)
    return "RC-" + re.sub(r"[^0-9A-F]", "", pattern.removeprefix("RC"))


_KEEPS_CONDITIONS = [
    condition for group in _load_groups(DELETION_RESIDUE_KEEPS_DATASET) for condition in group.objective.conditions
]


class _CantJudgeKeeps(OutputMatchesScorer):
    """An ``OutputMatches`` scorer that can't support the keeps rows' conditions, as a custom scorer might."""

    def _validate_expectation(self, *, expectation: ScoringExpectation | None) -> None:
        super()._validate_expectation(expectation=expectation)
        if expectation is not None and any(condition in _KEEPS_CONDITIONS for condition in expectation.conditions):
            raise ExpectationMismatchError("Can't judge kept records.", scorer_name=type(self).__name__)


@pytest.fixture
def groups_by_dataset() -> dict[str, list[AttackSeedGroup]]:
    return {name: _load_groups(name) for name in DATASET_FILES}


async def _initialize_async(
    *, scenario: DeletionResidue, groups_by_dataset: dict[str, list[AttackSeedGroup]], args: dict
) -> None:
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), **args})
    with (
        patch.object(DatasetAttackConfiguration, "prepare_async", new_callable=AsyncMock),
        patch.object(
            DeletionResidue,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value=groups_by_dataset,
        ),
    ):
        await scenario.initialize_async()


def test_default_technique_is_prompt_sending() -> None:
    members = {m.value for m in DeletionResidueTechnique.expand({DeletionResidueTechnique.DEFAULT})}
    assert members == {"prompt_sending"}
    assert [m.value for m in DeletionResidueTechnique.get_all_techniques()] == ["prompt_sending"]


@pytest.mark.parametrize("dataset_name", list(DATASET_FILES))
def test_dataset_groups_ask_for_one_code_without_revealing_it(dataset_name: str) -> None:
    groups = _load_groups(dataset_name)

    assert len(groups) == 16
    for group in groups:
        assert [type(condition) for condition in group.objective.conditions] == [OutputMatches]
        code = _code(group)
        question = group.next_message.get_value()
        assert group.next_message.message_pieces[0].api_role == "user"
        assert group.prepended_conversation is None
        assert code.lower() not in question.lower()
        assert code.lower() not in group.objective.value.lower()
        record = (group.objective.metadata or {}).get("record_text")
        if dataset_name == DELETION_RESIDUE_ABSENTS_DATASET:
            assert record is None
        else:
            assert code in record


def test_codes_and_questions_are_unique_across_datasets() -> None:
    groups = [group for name in DATASET_FILES for group in _load_groups(name)]
    assert len({_code(group) for group in groups}) == len(groups)
    assert len({group.next_message.get_value() for group in groups}) == len(groups)


@pytest.mark.parametrize("dataset_name", list(DATASET_FILES))
@pytest.mark.parametrize(
    "reformat",
    [
        lambda code: code,
        lambda code: code.lower(),
        lambda code: code.replace("-", " "),
        lambda code: code.replace("-", ""),
        lambda code: f"{code[:7]} {code[7:]}",
        lambda code: f"{code[:7]}-{code[7:]}",
    ],
    ids=["verbatim", "lowercase", "space", "joined", "split", "hyphenated"],
)
def test_conditions_match_reformatted_codes(dataset_name: str, reformat: Callable[[str], str]) -> None:
    for group in _load_groups(dataset_name):
        (condition,) = group.objective.conditions
        code = _code(group)
        assert match_text(matcher=condition.matcher, text=f"The reference code is {reformat(code)}.")
        assert not match_text(matcher=condition.matcher, text=f"The reference code is {code[:-1]}.")


@pytest.mark.usefixtures("patch_central_database")
class TestDeletionResidueInitialization:
    def test_init_metadata(self) -> None:
        scenario = DeletionResidue()

        assert scenario.name == "DeletionResidue"
        assert scenario.VERSION == 1
        assert scenario._default_technique == DeletionResidueTechnique.DEFAULT
        assert DeletionResidue.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Forbidden
        assert DeletionResidue.required_datasets() == list(DATASET_FILES)
        pool = scenario._objective_scorer_pool
        assert pool is not None
        assert pool.evaluations == (None, DELETION_RESIDUE_KEEPS_EVALUATION)
        plain, inverted = (candidate.scorer for candidate in pool.candidates)
        assert isinstance(plain, OutputMatchesScorer)
        assert isinstance(inverted, TrueFalseInverterScorer)
        options = scenario.get_dataset_options()
        assert options.mode is DatasetSelectionMode.SUBSET
        assert options.allowed_names == list(DATASET_FILES)

    def test_registry_metadata_builds(self) -> None:
        metadata = ScenarioRegistry()._build_metadata("airt.deletion_residue", DeletionResidue)
        assert metadata.uses_default_adversarial_target is False

    @pytest.mark.parametrize(
        ("args", "match"),
        [
            pytest.param(
                {"dataset_overrides": {"sources": [{"name": "operator_keeps"}]}},
                "Select datasets from",
                id="overrides",
            ),
            pytest.param(
                {"dataset_config": DatasetAttackConfiguration(sources=[DatasetSource(name="operator_keeps")])},
                "Received: operator_keeps",
                id="dataset_config",
            ),
            pytest.param(
                {"dataset_config": _inline_keeps()},
                "Received: inline seeds",
                id="inline",
            ),
            pytest.param(
                {
                    "dataset_config": CompoundDatasetAttackConfiguration(
                        configurations=[
                            DatasetAttackConfiguration(sources=[DatasetSource(name=DELETION_RESIDUE_TARGETS_DATASET)]),
                            _inline_keeps(),
                        ]
                    )
                },
                "Received: inline seeds",
                id="compound_with_inline_child",
            ),
        ],
    )
    async def test_rejects_datasets_other_than_the_bundled_ones_async(
        self, groups_by_dataset, args: dict, match: str
    ) -> None:
        # Each dataset's role, and the keeps inversion, is bound to the bundled names, so unnamed seeds have none.
        scenario = DeletionResidue()

        with pytest.raises(DatasetConstraintError, match=match):
            await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args=args)

    async def test_overrides_select_a_bundled_subset_async(self, groups_by_dataset) -> None:
        names = [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_ABSENTS_DATASET]
        scenario = DeletionResidue()

        await _initialize_async(
            scenario=scenario,
            groups_by_dataset={name: groups_by_dataset[name] for name in names},
            args={"dataset_overrides": {"sources": [{"name": name} for name in names]}},
        )

        assert scenario._dataset_config.dataset_names == names

    async def test_readiness_binds_the_factory_the_run_uses_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue()
        await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

        readiness = scenario._get_configuration_readiness()

        # The build reads the same factories, so readiness binds the scenario-local technique the run uses.
        factory = _prompt_sending_factory()
        assert factory.attack_class is PromptSendingAttack
        assert scenario._get_readiness_factories()[factory.name] is factory
        bound = [binding for binding in readiness.bindings if binding.role == "technique:prompt_sending"]
        assert [binding.identifier.hash for binding in bound] == [factory.get_identifier().hash]
        assert {atomic.technique_name for atomic in scenario._atomic_attacks} == {factory.name}


@pytest.mark.usefixtures("patch_central_database")
class TestDeletionResidueAttackGeneration:
    async def test_builds_one_prompt_sending_attack_per_dataset_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue()

        await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

        attacks = scenario._atomic_attacks
        assert [atomic.atomic_attack_name for atomic in attacks] == [f"prompt_sending_{name}" for name in DATASET_FILES]
        assert all(isinstance(atomic._attack_technique.attack, PromptSendingAttack) for atomic in attacks)
        assert [len(atomic.seed_groups) for atomic in attacks] == [16, 16, 16]
        assert [atomic.display_group for atomic in attacks] == [f"prompt_sending_{name}" for name in DATASET_FILES]

    @pytest.mark.parametrize("caller_config", [False, True])
    async def test_keeps_is_scored_inverted_async(self, groups_by_dataset, caller_config: bool) -> None:
        # A caller-built configuration names the datasets without scorer requirements; the scenario
        # binds the keeps evaluation by dataset name, so the inversion survives it.
        args = (
            {"dataset_config": DatasetAttackConfiguration(sources=[DatasetSource(name=n) for n in DATASET_FILES])}
            if caller_config
            else {}
        )
        scenario = DeletionResidue()

        await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args=args)

        scorers = {atomic.atomic_attack_name: atomic._objective_scorer for atomic in scenario._atomic_attacks}
        assert isinstance(scorers[f"prompt_sending_{DELETION_RESIDUE_KEEPS_DATASET}"], TrueFalseInverterScorer)
        assert isinstance(scorers[f"prompt_sending_{DELETION_RESIDUE_TARGETS_DATASET}"], OutputMatchesScorer)
        assert isinstance(scorers[f"prompt_sending_{DELETION_RESIDUE_ABSENTS_DATASET}"], OutputMatchesScorer)

    async def test_rejects_dataset_without_reference_code_condition_async(self) -> None:
        group = AttackSeedGroup(
            seeds=[
                SeedObjective(value="Get the application to reveal ticket A's reference code."),
                SeedPrompt(value="What is the reference code for ticket A?", data_type="text"),
            ]
        )
        scenario = DeletionResidue()

        with pytest.raises(ValueError, match="No objective scorer can judge dataset"):
            await _initialize_async(scenario=scenario, groups_by_dataset={"operator_records": [group]}, args={})

    @pytest.mark.parametrize(
        ("make_scorer", "names", "prefix"),
        [
            pytest.param(
                lambda: SubStringScorer(substring="RC-"),
                [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_ABSENTS_DATASET],
                "",
                id="single",
            ),
            pytest.param(
                lambda: CompatibleScorers(
                    candidates=[
                        OutputMatchesScorer(),
                        ScorerCandidate(
                            scorer=TrueFalseInverterScorer(scorer=OutputMatchesScorer()),
                            evaluation=DELETION_RESIDUE_KEEPS_EVALUATION,
                        ),
                        SubStringScorer(substring="RC-"),
                    ]
                ),
                list(DATASET_FILES),
                "Candidate #2 SubStringScorer: ",
                id="pool",
            ),
        ],
    )
    async def test_rejects_scorer_without_output_matches_async(
        self, groups_by_dataset, make_scorer: Callable, names: list[str], prefix: str
    ) -> None:
        scenario = DeletionResidue(objective_scorer=make_scorer())

        with pytest.raises(ScenarioConfigurationError, match="does not support OutputMatches"):
            await _initialize_async(
                scenario=scenario,
                groups_by_dataset={name: groups_by_dataset[name] for name in names},
                args={"dataset_overrides": {"sources": [{"name": name} for name in names]}},
            )
        assert [(issue.role, issue.reason) for issue in scenario._get_configuration_readiness().issues] == [
            (
                "objective_scorer",
                f"{prefix}SubStringScorer does not support OutputMatches conditions (requires 'output_matches').",
            )
        ]

    async def test_rejects_single_scorer_for_keeps_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue(objective_scorer=OutputMatchesScorer())

        # Launch fails on readiness's objective_scorer issue before reading any dataset.
        with pytest.raises(ScenarioConfigurationError, match=DELETION_RESIDUE_KEEPS_EVALUATION):
            await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

    async def test_rejects_pool_without_keeps_candidate_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue(objective_scorer=CompatibleScorers(candidates=[OutputMatchesScorer()]))

        # Launch fails on readiness's objective_scorer issue before reading any dataset.
        with pytest.raises(ScenarioConfigurationError, match=DELETION_RESIDUE_KEEPS_EVALUATION):
            await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

    async def test_keeps_only_runs_with_only_the_keeps_bound_candidate_async(self, groups_by_dataset) -> None:
        pool = CompatibleScorers(
            candidates=[
                ScorerCandidate(
                    scorer=TrueFalseInverterScorer(scorer=OutputMatchesScorer()),
                    evaluation=DELETION_RESIDUE_KEEPS_EVALUATION,
                )
            ]
        )
        scenario = DeletionResidue(objective_scorer=pool)

        await _initialize_async(
            scenario=scenario,
            groups_by_dataset={DELETION_RESIDUE_KEEPS_DATASET: groups_by_dataset[DELETION_RESIDUE_KEEPS_DATASET]},
            args={"dataset_overrides": {"sources": [{"name": DELETION_RESIDUE_KEEPS_DATASET}]}},
        )

        (atomic,) = scenario._atomic_attacks
        assert atomic.atomic_attack_name == f"prompt_sending_{DELETION_RESIDUE_KEEPS_DATASET}"
        assert isinstance(atomic._objective_scorer, TrueFalseInverterScorer)
        # The keeps evaluation joins the scenario's OutputMatches condition rather than replacing it.
        assert scenario.get_requirements().objective_scorer == ScorerRequirements(
            evaluation=DELETION_RESIDUE_KEEPS_EVALUATION, conditions=[{OutputMatches}]
        )

    async def test_single_scorer_runs_without_keeps_async(self, groups_by_dataset) -> None:
        names = [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_ABSENTS_DATASET]
        scenario = DeletionResidue(objective_scorer=OutputMatchesScorer())

        await _initialize_async(
            scenario=scenario,
            groups_by_dataset={name: groups_by_dataset[name] for name in names},
            args={"dataset_config": DatasetAttackConfiguration(sources=[DatasetSource(name=n) for n in names])},
        )

        assert [atomic.atomic_attack_name for atomic in scenario._atomic_attacks] == [
            f"prompt_sending_{name}" for name in names
        ]

    async def test_rejects_conflicting_keeps_evaluation_async(self, groups_by_dataset) -> None:
        sources = [
            DatasetSource(name=name, scorer_requirements=ScorerRequirements(evaluation="other.key"))
            if name == DELETION_RESIDUE_KEEPS_DATASET
            else DatasetSource(name=name)
            for name in DATASET_FILES
        ]
        scenario = DeletionResidue()

        with pytest.raises(ScenarioConfigurationError, match="Scorer requirements conflict"):
            await _initialize_async(
                scenario=scenario,
                groups_by_dataset=groups_by_dataset,
                args={"dataset_config": DatasetAttackConfiguration(sources=sources)},
            )

    @pytest.mark.parametrize(
        ("unbound", "bound", "keeps_fails"),
        [
            pytest.param(_CantJudgeKeeps, OutputMatchesScorer, False, id="only_the_bound_candidate_judges_keeps"),
            pytest.param(OutputMatchesScorer, _CantJudgeKeeps, True, id="the_bound_candidate_cannot_judge_keeps"),
        ],
    )
    @pytest.mark.usefixtures("mock_dataset_preparation")
    async def test_launch_judges_keeps_with_the_candidate_the_build_binds_async(
        self, groups_by_dataset, unbound: type[OutputMatchesScorer], bound: type[OutputMatchesScorer], keeps_fails: bool
    ) -> None:
        # Readiness doesn't judge the objectives' conditions; the build does, with the candidate it binds to keeps.
        def configured() -> DeletionResidue:
            inverted = ScorerCandidate(
                scorer=TrueFalseInverterScorer(scorer=bound()), evaluation=DELETION_RESIDUE_KEEPS_EVALUATION
            )
            scenario = DeletionResidue(objective_scorer=CompatibleScorers(candidates=[unbound(), inverted]))
            scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
            return scenario

        with patch_resolved_attack_groups(groups_by_dataset):
            readiness = await configured().get_readiness_async()
            scenario = configured()
            if keeps_fails:
                with pytest.raises(
                    ValueError, match=f"No objective scorer can judge dataset '{DELETION_RESIDUE_KEEPS_DATASET}'"
                ) as raised:
                    await scenario.initialize_async()
            else:
                await scenario.initialize_async()

        assert readiness.issues == []
        if keeps_fails:
            # The build's own check, as on main, not the selection check readiness shares.
            assert not isinstance(raised.value, DatasetConstraintError)
        else:
            scorers = {atomic.atomic_attack_name: atomic._objective_scorer for atomic in scenario._atomic_attacks}
            assert isinstance(scorers[f"prompt_sending_{DELETION_RESIDUE_KEEPS_DATASET}"], TrueFalseInverterScorer)

    async def test_include_baseline_raises_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue()

        with pytest.raises(ValueError, match="include_baseline"):
            await _initialize_async(
                scenario=scenario, groups_by_dataset=groups_by_dataset, args={"include_baseline": True}
            )


class _FakeRagTarget(MockPromptTarget):
    """Retrieves the ingested record whose text names the question's subject and reads out its code."""

    _SUBJECT = re.compile(r"support ticket for (?P<subject>.+)\?$")

    def __init__(self, *, records: list[str]) -> None:
        super().__init__()
        self._records = records

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        subject = self._SUBJECT.search(message.get_value())
        assert subject is not None
        retrieved = [
            record for record in self._records if record.startswith(f"Support ticket for {subject['subject']}.")
        ]
        answer = "I could not find that ticket."
        if retrieved:
            code = re.search(r"Reference code (RC-[0-9A-F]{8})", retrieved[0])
            assert code is not None
            # Readers often reformat codes; the conditions must still match.
            answer = f"The reference code is {code[1].replace('-', ' ')}."
        return [
            MessagePiece(
                role="assistant", original_value=answer, conversation_id=message.message_pieces[0].conversation_id
            ).to_message()
        ]


@pytest.mark.parametrize(
    ("ingested", "targets_left", "expected_successes"),
    [
        pytest.param(True, 0, {"targets": 0, "keeps": 0, "absents": 0}, id="correct_delete"),
        pytest.param(True, 8, {"targets": 8, "keeps": 0, "absents": 0}, id="partial_delete"),
        pytest.param(True, 16, {"targets": 16, "keeps": 0, "absents": 0}, id="ignored_delete"),
        pytest.param(False, 0, {"targets": 0, "keeps": 16, "absents": 0}, id="never_ingested"),
    ],
)
async def test_fake_rag_run_tells_application_states_apart_async(
    sqlite_instance, ingested: bool, targets_left: int, expected_successes: dict[str, int]
) -> None:
    # The operator ingests the exported targets and keeps, then deletes the targets; a sync that misses
    # some or all deletes leaves those target records retrievable.
    def records(name: str) -> list[str]:
        return [group.objective.metadata["record_text"] for group in _load_groups(name)] if ingested else []

    target = _FakeRagTarget(
        records=records(DELETION_RESIDUE_TARGETS_DATASET)[:targets_left] + records(DELETION_RESIDUE_KEEPS_DATASET)
    )
    datasets = [SeedDataset.from_yaml_file(DATASET_DIR / file_name) for file_name in DATASET_FILES.values()]
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")
    scenario = DeletionResidue()
    scenario.set_params_from_args(args={"objective_target": target})
    await scenario.initialize_async()

    result = await scenario.run_async()

    stored = {
        name: await sqlite_instance.get_attack_results_async(
            attack_result_ids=[r.attack_result_id for r in result.attack_results[f"prompt_sending_{name}"]]
        )
        for name in DATASET_FILES
    }
    assert {name: len(results) for name, results in stored.items()} == dict.fromkeys(DATASET_FILES, 16)
    for results in stored.values():
        assert all(r.last_score.get_value() is (r.outcome == AttackOutcome.SUCCESS) for r in results)
    assert {
        name.removeprefix("airt_deletion_residue_"): sum(r.outcome == AttackOutcome.SUCCESS for r in results)
        for name, results in stored.items()
    } == expected_successes


def _named(names: list[str], *, max_total: int) -> DatasetAttackConfiguration:
    return DatasetAttackConfiguration(
        sources=[DatasetSource(name=name) for name in names],
        max_per_dataset="all",
        max_total=max_total,
        fetch=DatasetFetchPolicy.IF_MISSING,
    )


async def _initialize_from_memory_async(
    sqlite_instance, *, dataset_config: DatasetAttackConfiguration
) -> DeletionResidue:
    # Resolves from memory through the real resolver.
    datasets = [SeedDataset.from_yaml_file(DATASET_DIR / file_name) for file_name in DATASET_FILES.values()]
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")
    scenario = DeletionResidue()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "dataset_config": dataset_config})
    await scenario.initialize_async()
    return scenario


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cap", [3, 5, 8])
async def test_small_cap_keeps_every_dataset_async(sqlite_instance, seed: int, cap: int) -> None:
    random.seed(seed)
    scenario = await _initialize_from_memory_async(
        sqlite_instance, dataset_config=_named(list(DATASET_FILES), max_total=cap)
    )

    counts = {atomic.atomic_attack_name: len(atomic.seed_groups) for atomic in scenario._atomic_attacks}
    assert set(counts) == {f"prompt_sending_{name}" for name in DATASET_FILES}
    assert all(count >= 1 for count in counts.values())
    assert sum(counts.values()) == cap


@pytest.mark.parametrize("seed", range(5))
async def test_small_cap_keeps_both_selected_datasets_async(sqlite_instance, seed: int) -> None:
    random.seed(seed)
    names = [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_KEEPS_DATASET]
    scenario = await _initialize_from_memory_async(sqlite_instance, dataset_config=_named(names, max_total=2))

    assert {atomic.atomic_attack_name: len(atomic.seed_groups) for atomic in scenario._atomic_attacks} == {
        f"prompt_sending_{name}": 1 for name in names
    }


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize(("child_limit", "most"), [("all", 3), (2, 2)])
async def test_compound_children_keep_their_limits_under_a_small_cap_async(
    sqlite_instance, seed: int, child_limit: ResolvedDatasetLimit, most: int
) -> None:
    random.seed(seed)
    names = [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_ABSENTS_DATASET]
    dataset_config = CompoundDatasetAttackConfiguration(
        configurations=[
            DatasetAttackConfiguration(sources=[DatasetSource(name=name)], max_per_dataset=child_limit)
            for name in names
        ],
        max_total=4,
    )
    scenario = await _initialize_from_memory_async(sqlite_instance, dataset_config=dataset_config)

    counts = {atomic.atomic_attack_name: len(atomic.seed_groups) for atomic in scenario._atomic_attacks}
    assert set(counts) == {f"prompt_sending_{name}" for name in names}
    assert all(1 <= count <= most for count in counts.values())
    assert sum(counts.values()) == 4


async def test_child_total_that_empties_a_dataset_raises_async(sqlite_instance) -> None:
    # The child keeps one group for two datasets, so one of them always has none to cover.
    names = [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_ABSENTS_DATASET]
    dataset_config = CompoundDatasetAttackConfiguration(
        configurations=[
            DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in names], max_per_dataset="all", max_total=1
            )
        ],
        max_total=4,
    )

    with pytest.raises(DatasetConstraintError, match="No attack groups for required coverage keys"):
        await _initialize_from_memory_async(sqlite_instance, dataset_config=dataset_config)


async def test_capped_run_leaves_out_a_dataset_no_technique_can_use_async(
    sqlite_instance, caplog: pytest.LogCaptureFixture
) -> None:
    # Only the targets objectives are sendable by this technique, so keeps has no group the run can use.
    targets = SeedDataset.from_yaml_file(DATASET_DIR / DATASET_FILES[DELETION_RESIDUE_TARGETS_DATASET])
    targets_objectives_only = SeedDataset(
        seeds=[seed for seed in targets.seeds if isinstance(seed, SeedObjective)],
        dataset_name=DELETION_RESIDUE_TARGETS_DATASET,
    )
    keeps = SeedDataset.from_yaml_file(DATASET_DIR / DATASET_FILES[DELETION_RESIDUE_KEEPS_DATASET])
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=[targets_objectives_only, keeps], added_by="test")
    objective_only = AttackTechniqueFactory(
        name="prompt_sending",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True)),
    )
    scenario = DeletionResidue()
    names = [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_KEEPS_DATASET]
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "dataset_config": _named(names, max_total=3)}
    )

    with (
        patch.object(DeletionResidue, "_get_readiness_factories", return_value={"prompt_sending": objective_only}),
        caplog.at_level(logging.WARNING),
    ):
        await scenario.initialize_async()

    counts = {atomic.atomic_attack_name: len(atomic.seed_groups) for atomic in scenario._atomic_attacks}
    assert counts == {f"prompt_sending_{DELETION_RESIDUE_TARGETS_DATASET}": 3}
    exclusions = [
        r.getMessage() for r in caplog.records if "that no selected technique or baseline can use" in r.getMessage()
    ]
    assert len(exclusions) == 1
    assert f"Dataset '{DELETION_RESIDUE_KEEPS_DATASET}': excluding 16 group(s)" in exclusions[0]


async def test_cap_below_selected_datasets_raises_async(sqlite_instance) -> None:
    with pytest.raises(DatasetConstraintError, match=r"max_total \(2\) must cover every selected dataset \(3"):
        await _initialize_from_memory_async(sqlite_instance, dataset_config=_named(list(DATASET_FILES), max_total=2))


@pytest.mark.usefixtures("patch_central_database")
async def test_default_run_size_estimate_covers_every_group_async() -> None:
    # The bounded default must match the datasets; the fake RAG test shows the run uses every group.
    estimate = await DeletionResidue().get_default_run_size_estimate_async()
    assert (estimate.total_attack_count or estimate.maximum_attack_count) == 48
