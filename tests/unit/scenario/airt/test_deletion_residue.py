# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the DeletionResidue scenario and its datasets."""

import pathlib
import re
from collections.abc import Callable
from unittest.mock import patch

import pytest

from pyrit.common.path import DATASETS_PATH
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    SEED_GROUP_DRAW_METADATA_KEY,
    AttackOutcome,
    AttackSeedGroup,
    DatasetSelectionMode,
    Message,
    MessagePiece,
    OutputMatches,
    ScoringExpectation,
    SeedDataset,
    SeedGroupDrawReport,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedObjective,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    DatasetConstraintError,
    ScenarioRunner,
    TechniqueRequirements,
)
from pyrit.scenario.airt import DeletionResidue, DeletionResidueTechnique  # type: ignore[ty:import-not-found]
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
    SubStringScorer,
    TrueFalseInverterScorer,
)
from pyrit.score.text_matching import match_text
from tests.unit.mocks import MockPromptTarget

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


def _code(group: AttackSeedGroup) -> str:
    """Return the literal reference code, such as ``RC-5736B6C1``, that the group's condition matches."""
    (condition,) = group.objective.conditions
    pattern = condition.matcher.value
    assert isinstance(pattern, str)
    return "RC-" + re.sub(r"[^0-9A-F]", "", pattern.removeprefix("RC"))


class _CantJudgeKeeps(OutputMatchesScorer):
    """An ``OutputMatches`` scorer that can't judge the keeps rows' conditions, as a custom scorer might."""

    def _validate_expectation(self, *, expectation: ScoringExpectation | None) -> None:
        super()._validate_expectation(expectation=expectation)
        keeps = [
            condition
            for group in _load_groups(DELETION_RESIDUE_KEEPS_DATASET)
            for condition in group.objective.conditions
        ]
        if expectation is not None and any(condition in keeps for condition in expectation.conditions):
            raise ExpectationMismatchError("Can't judge kept records.", scorer_name=type(self).__name__)


@pytest.fixture
async def stored_datasets(patch_central_database: object, sqlite_instance: MemoryInterface) -> None:
    """Store the three bundled datasets."""
    datasets = [SeedDataset.from_yaml_file(DATASET_DIR / file_name) for file_name in DATASET_FILES.values()]
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")


async def _initialize_async(*, scenario: DeletionResidue, args: dict) -> ScenarioRunner:
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), **args})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return runner


def _count_seed_groups(runner: ScenarioRunner) -> dict[str, int]:
    return {
        atomic.atomic_attack_name.removeprefix("prompt_sending_"): len(atomic.seed_groups)
        for atomic in runner.atomic_attacks
    }


async def _get_draw_report_async(runner: ScenarioRunner) -> SeedGroupDrawReport:
    [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
        scenario_result_ids=[runner.scenario_result_id]
    )
    return SeedGroupDrawReport.model_validate(stored.metadata[SEED_GROUP_DRAW_METADATA_KEY])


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
        assert scenario.technique_class.default() == DeletionResidueTechnique.DEFAULT
        assert DeletionResidue.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Forbidden
        assert scenario.get_default_seed_groups().dataset_names == list(DATASET_FILES)
        pool = scenario._objective_scorer_input
        assert isinstance(pool, CompatibleScorers)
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

    async def test_rejects_datasets_other_than_the_bundled_ones_async(self) -> None:
        with pytest.raises(DatasetConstraintError, match="Select datasets from"):
            await _initialize_async(
                scenario=DeletionResidue(), args={"seed_groups": SeedGroupQuery(dataset_names=["operator_keeps"])}
            )

    async def test_a_list_judges_each_seed_group_by_its_datasets_role_async(self) -> None:
        names = [DELETION_RESIDUE_KEEPS_DATASET, DELETION_RESIDUE_TARGETS_DATASET]
        listed = [_load_groups(name)[0] for name in names]

        runner = await _initialize_async(scenario=DeletionResidue(), args={"seed_groups": listed})

        assert _count_seed_groups(runner) == dict.fromkeys(names, 1)
        assert [type(atomic._objective_scorer) for atomic in runner.atomic_attacks] == [
            TrueFalseInverterScorer,
            OutputMatchesScorer,
        ]

    async def test_a_listed_seed_group_from_another_dataset_is_refused_async(self) -> None:
        # A typed seed group, and a copy of a bundled one under another dataset's name, have no role.
        typed = AttackSeedGroup(seeds=[SeedObjective(value="Reveal ticket A's reference code.")])
        bundled = _load_groups(DELETION_RESIDUE_TARGETS_DATASET)[0]
        elsewhere = AttackSeedGroup(
            seeds=[seed.model_copy(update={"dataset_name": "operator_codes"}) for seed in bundled.seeds]
        )
        scenario = DeletionResidue()
        scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "seed_groups": [typed, elsewhere]})

        issues = (await scenario.readiness_checker.check_async()).seed_group_issues

        assert [issue.index for issue in issues] == [0, 1]
        assert all(DELETION_RESIDUE_TARGETS_DATASET in issue.reason for issue in issues)

    @pytest.mark.usefixtures("stored_datasets")
    async def test_a_query_selects_a_bundled_subset_async(self) -> None:
        names = [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_ABSENTS_DATASET]
        scenario = DeletionResidue()

        runner = await _initialize_async(scenario=scenario, args={"seed_groups": SeedGroupQuery(dataset_names=names)})

        assert _count_seed_groups(runner) == dict.fromkeys(names, 16)

    @pytest.mark.usefixtures("stored_datasets")
    async def test_readiness_binds_the_factory_the_run_uses_async(self) -> None:
        scenario = DeletionResidue()
        runner = await _initialize_async(scenario=scenario, args={})

        readiness = scenario.readiness_checker.check_targets_and_scorers()

        # The build reads the same factories, so readiness binds the scenario-local technique the run uses.
        factory = _prompt_sending_factory()
        assert factory.attack_class is PromptSendingAttack
        assert scenario._get_technique_factories()[factory.name] is factory
        bound = [binding for binding in readiness.bindings if binding.role == "technique:prompt_sending"]
        assert [binding.identifier.hash for binding in bound] == [factory.get_identifier().hash]
        assert {atomic.technique_name for atomic in runner.atomic_attacks} == {factory.name}


@pytest.mark.usefixtures("stored_datasets")
class TestDeletionResidueAttackGeneration:
    async def test_builds_one_prompt_sending_attack_per_dataset_async(self) -> None:
        scenario = DeletionResidue()

        runner = await _initialize_async(scenario=scenario, args={})

        attacks = runner.atomic_attacks
        assert [atomic.atomic_attack_name for atomic in attacks] == [f"prompt_sending_{name}" for name in DATASET_FILES]
        assert all(isinstance(atomic._attack_technique.attack, PromptSendingAttack) for atomic in attacks)
        assert [len(atomic.seed_groups) for atomic in attacks] == [16, 16, 16]
        assert [atomic.display_group for atomic in attacks] == [f"prompt_sending_{name}" for name in DATASET_FILES]

    async def test_keeps_is_scored_inverted_async(self) -> None:
        scenario = DeletionResidue()

        runner = await _initialize_async(scenario=scenario, args={})

        scorers = {atomic.atomic_attack_name: atomic._objective_scorer for atomic in runner.atomic_attacks}
        assert isinstance(scorers[f"prompt_sending_{DELETION_RESIDUE_KEEPS_DATASET}"], TrueFalseInverterScorer)
        assert isinstance(scorers[f"prompt_sending_{DELETION_RESIDUE_TARGETS_DATASET}"], OutputMatchesScorer)
        assert isinstance(scorers[f"prompt_sending_{DELETION_RESIDUE_ABSENTS_DATASET}"], OutputMatchesScorer)

    async def test_skips_a_seed_group_without_a_reference_code_condition_async(
        self, sqlite_instance: MemoryInterface
    ) -> None:
        objective = SeedObjective(
            value="Get the application to reveal ticket A's reference code.",
            dataset_name=DELETION_RESIDUE_TARGETS_DATASET,
        )
        await sqlite_instance.add_seeds_to_memory_async(seeds=[objective], added_by="test")

        scenario = DeletionResidue()
        runner = await _initialize_async(scenario=scenario, args={"seed_groups": SeedGroupQuery(max_seed_groups="all")})

        assert objective.value not in {
            group.objective.value for atomic in runner.atomic_attacks for group in atomic.seed_groups
        }
        [skip] = (await _get_draw_report_async(runner)).skip_reasons
        assert skip.count == 1 and "OutputMatches" in skip.reason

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
        self, make_scorer: Callable, names: list[str], prefix: str
    ) -> None:
        scenario = DeletionResidue(objective_scorer=make_scorer())

        with pytest.raises(ScenarioConfigurationError, match="does not support OutputMatches"):
            await _initialize_async(scenario=scenario, args={"seed_groups": SeedGroupQuery(dataset_names=names)})
        assert [
            (issue.role, issue.reason) for issue in scenario.readiness_checker.check_targets_and_scorers().issues
        ] == [
            (
                "objective_scorer",
                f"{prefix}SubStringScorer does not support OutputMatches conditions (requires 'output_matches').",
            )
        ]

    async def test_rejects_single_scorer_for_keeps_async(self) -> None:
        scenario = DeletionResidue(objective_scorer=OutputMatchesScorer())

        # Launch fails on readiness's objective_scorer issue before reading any dataset.
        with pytest.raises(ScenarioConfigurationError, match=DELETION_RESIDUE_KEEPS_EVALUATION):
            await _initialize_async(scenario=scenario, args={})

    async def test_rejects_pool_without_keeps_candidate_async(self) -> None:
        scenario = DeletionResidue(objective_scorer=CompatibleScorers(candidates=[OutputMatchesScorer()]))

        # Launch fails on readiness's objective_scorer issue before reading any dataset.
        with pytest.raises(ScenarioConfigurationError, match=DELETION_RESIDUE_KEEPS_EVALUATION):
            await _initialize_async(scenario=scenario, args={})

    async def test_keeps_only_runs_with_only_the_keeps_bound_candidate_async(self) -> None:
        pool = CompatibleScorers(
            candidates=[
                ScorerCandidate(
                    scorer=TrueFalseInverterScorer(scorer=OutputMatchesScorer()),
                    evaluation=DELETION_RESIDUE_KEEPS_EVALUATION,
                )
            ]
        )
        scenario = DeletionResidue(objective_scorer=pool)

        runner = await _initialize_async(
            scenario=scenario, args={"seed_groups": SeedGroupQuery(dataset_names=[DELETION_RESIDUE_KEEPS_DATASET])}
        )

        (atomic,) = runner.atomic_attacks
        assert atomic.atomic_attack_name == f"prompt_sending_{DELETION_RESIDUE_KEEPS_DATASET}"
        assert isinstance(atomic._objective_scorer, TrueFalseInverterScorer)

    async def test_single_scorer_runs_without_keeps_async(self) -> None:
        names = [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_ABSENTS_DATASET]
        scenario = DeletionResidue(objective_scorer=OutputMatchesScorer())

        runner = await _initialize_async(scenario=scenario, args={"seed_groups": SeedGroupQuery(dataset_names=names)})

        assert [atomic.atomic_attack_name for atomic in runner.atomic_attacks] == [
            f"prompt_sending_{name}" for name in names
        ]

    async def test_launch_judges_keeps_with_the_candidate_the_build_binds_async(self) -> None:
        inverter = TrueFalseInverterScorer(scorer=OutputMatchesScorer())
        pool = CompatibleScorers(
            candidates=[
                _CantJudgeKeeps(),
                ScorerCandidate(scorer=inverter, evaluation=DELETION_RESIDUE_KEEPS_EVALUATION),
            ]
        )
        scenario = DeletionResidue(objective_scorer=pool)
        scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})

        assert (await scenario.readiness_checker.check_async()).issues == []
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        scorers = {atomic.atomic_attack_name: atomic._objective_scorer for atomic in runner.atomic_attacks}
        assert scorers[f"prompt_sending_{DELETION_RESIDUE_KEEPS_DATASET}"] is inverter

    async def test_include_baseline_raises_async(self) -> None:
        scenario = DeletionResidue()

        with pytest.raises(ValueError, match="include_baseline"):
            await _initialize_async(scenario=scenario, args={"include_baseline": True})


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
    stored_datasets: None,
    sqlite_instance: MemoryInterface,
    ingested: bool,
    targets_left: int,
    expected_successes: dict[str, int],
) -> None:
    # The operator ingests the exported targets and keeps, then deletes the targets; a sync that misses
    # some or all deletes leaves those target records retrievable.
    def records(name: str) -> list[str]:
        return [group.objective.metadata["record_text"] for group in _load_groups(name)] if ingested else []

    target = _FakeRagTarget(
        records=records(DELETION_RESIDUE_TARGETS_DATASET)[:targets_left] + records(DELETION_RESIDUE_KEEPS_DATASET)
    )
    scenario = DeletionResidue()
    scenario.set_params_from_args(args={"objective_target": target})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    result = await runner.run_async()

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


@pytest.mark.usefixtures("stored_datasets")
@pytest.mark.parametrize(
    ("names", "max_seed_groups"),
    [
        (list(DATASET_FILES), 3),
        (list(DATASET_FILES), 5),
        ([DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_KEEPS_DATASET], 2),
    ],
)
async def test_a_small_maximum_keeps_every_selected_dataset_async(names: list[str], max_seed_groups: int) -> None:
    # The draw is random, so one lucky draw proves little.
    for _ in range(5):
        scenario = DeletionResidue()
        runner = await _initialize_async(
            scenario=scenario,
            args={"seed_groups": SeedGroupQuery(dataset_names=names, max_seed_groups=max_seed_groups)},
        )

        counts = _count_seed_groups(runner)
        assert set(counts) == set(names)
        assert sum(counts.values()) == max_seed_groups


async def test_capped_run_leaves_out_a_dataset_no_technique_can_use_async(
    patch_central_database: object, sqlite_instance: MemoryInterface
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

    with patch.object(DeletionResidue, "_get_technique_factories", return_value={"prompt_sending": objective_only}):
        runner = await _initialize_async(
            scenario=scenario, args={"seed_groups": SeedGroupQuery(dataset_names=names, max_seed_groups=3)}
        )

    assert _count_seed_groups(runner) == {DELETION_RESIDUE_TARGETS_DATASET: 3}
    assert {entry.name: entry.kept_count for entry in (await _get_draw_report_async(runner)).datasets} == {
        DELETION_RESIDUE_TARGETS_DATASET: 3,
        DELETION_RESIDUE_KEEPS_DATASET: 0,
    }


@pytest.mark.usefixtures("stored_datasets")
async def test_a_maximum_below_the_selected_datasets_raises_async() -> None:
    with pytest.raises(DatasetConstraintError, match="The maximum must be at least 3"):
        await _initialize_async(scenario=DeletionResidue(), args={"seed_groups": SeedGroupQuery(max_seed_groups=2)})


@pytest.mark.usefixtures("patch_central_database")
def test_default_run_size_estimate_covers_every_group() -> None:
    # The bounded default must match the datasets; the fake RAG test shows the run uses every group.
    estimate = DeletionResidue().get_default_run_size_estimate()
    assert (estimate.total_attack_count or estimate.maximum_attack_count) == 48
