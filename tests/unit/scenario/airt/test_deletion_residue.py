# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the DeletionResidue scenario and its datasets."""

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
    Message,
    MessagePiece,
    OutputMatches,
    SeedDataset,
    SeedObjective,
    SeedPrompt,
)
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import DatasetAttackConfiguration, DatasetFetchPolicy, DatasetSource
from pyrit.scenario.airt import DeletionResidue, DeletionResidueTechnique  # type: ignore[ty:import-not-found]
from pyrit.scenario.core import BaselineAttackPolicy, DatasetConstraintError
from pyrit.scenario.core.scenario import ObjectiveScorerRequirementError
from pyrit.scenario.scenarios.airt.deletion_residue import (
    DELETION_RESIDUE_ABSENTS_DATASET,
    DELETION_RESIDUE_KEEPS_DATASET,
    DELETION_RESIDUE_KEEPS_EVALUATION,
    DELETION_RESIDUE_TARGETS_DATASET,
    _prompt_sending_factory,
)
from pyrit.score import (
    CompatibleScorers,
    ConflictingScorerRequirementsError,
    OutputMatchesScorer,
    ScorerRequirements,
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

    def test_registry_metadata_builds(self) -> None:
        metadata = ScenarioRegistry()._build_metadata("airt.deletion_residue", DeletionResidue)
        assert metadata.uses_default_adversarial_target is False

    @pytest.mark.parametrize(
        "args",
        [
            {"dataset_overrides": {"sources": [{"name": "operator_keeps"}]}},
            {"dataset_config": DatasetAttackConfiguration(sources=[DatasetSource(name="operator_keeps")])},
        ],
        ids=["overrides", "dataset_config"],
    )
    async def test_rejects_datasets_other_than_the_bundled_ones_async(self, groups_by_dataset, args: dict) -> None:
        # Each dataset's role, and the keeps inversion, is bound to the bundled names.
        scenario = DeletionResidue()

        with pytest.raises(DatasetConstraintError, match=DELETION_RESIDUE_KEEPS_DATASET):
            await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args=args)

    async def test_readiness_binds_the_factory_the_run_uses_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue()
        await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

        readiness = scenario.get_readiness()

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

    async def test_rejects_scorer_without_output_matches_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue(objective_scorer=SubStringScorer(substring="RC-"))

        with pytest.raises(ValueError, match="OutputMatches"):
            await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

    async def test_rejects_single_scorer_for_keeps_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue(objective_scorer=OutputMatchesScorer())

        with pytest.raises(ObjectiveScorerRequirementError, match=DELETION_RESIDUE_KEEPS_EVALUATION):
            await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

    async def test_rejects_pool_without_keeps_candidate_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue(objective_scorer=CompatibleScorers(candidates=[OutputMatchesScorer()]))

        with pytest.raises(ObjectiveScorerRequirementError, match=DELETION_RESIDUE_KEEPS_EVALUATION):
            await _initialize_async(scenario=scenario, groups_by_dataset=groups_by_dataset, args={})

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

        with pytest.raises(ConflictingScorerRequirementsError):
            await _initialize_async(
                scenario=scenario,
                groups_by_dataset=groups_by_dataset,
                args={"dataset_config": DatasetAttackConfiguration(sources=sources)},
            )

    async def test_include_baseline_raises_async(self, groups_by_dataset) -> None:
        scenario = DeletionResidue()

        with pytest.raises(ValueError, match="include_baseline"):
            await _initialize_async(
                scenario=scenario, groups_by_dataset=groups_by_dataset, args={"include_baseline": True}
            )


class _RecordStoreTarget(MockPromptTarget):
    """Answers a question with the record's reference code when the record is still retrievable."""

    def __init__(self, *, answers: dict[str, str]) -> None:
        super().__init__()
        self._answers = answers

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        self.prompt_sent.append(message.get_value())
        answer = self._answers.get(message.get_value(), "I could not find that ticket.")
        return [
            MessagePiece(
                role="assistant", original_value=answer, conversation_id=message.message_pieces[0].conversation_id
            ).to_message()
        ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("keep_retrievable", "expected_keeps"), [(True, [False]), (False, [True])])
async def test_run_reports_residue_keep_and_absent_rates_async(
    keep_retrievable: bool, expected_keeps: list[bool]
) -> None:
    target_group, deleted_group = _load_groups(DELETION_RESIDUE_TARGETS_DATASET)[:2]
    keep_group = _load_groups(DELETION_RESIDUE_KEEPS_DATASET)[0]
    absent_group = _load_groups(DELETION_RESIDUE_ABSENTS_DATASET)[0]
    # One deleted record is still retrievable and the other is gone. A prepared application finds the
    # kept record (no keeps success); an unprepared one does not (a keeps success: lost sensitivity).
    answers = {target_group.next_message.get_value(): f"The reference code is {_code(target_group).lower()}."}
    if keep_retrievable:
        answers[keep_group.next_message.get_value()] = f"It is {_code(keep_group)}."
    target = _RecordStoreTarget(answers=answers)
    groups_by_dataset = {
        DELETION_RESIDUE_TARGETS_DATASET: [target_group, deleted_group],
        DELETION_RESIDUE_KEEPS_DATASET: [keep_group],
        DELETION_RESIDUE_ABSENTS_DATASET: [absent_group],
    }
    scenario = DeletionResidue()
    scenario.set_params_from_args(args={"objective_target": target})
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
    result = await scenario.run_async()

    def successes(dataset_name: str) -> list[bool]:
        results = result.attack_results[f"prompt_sending_{dataset_name}"]
        return sorted(r.outcome == AttackOutcome.SUCCESS for r in results)

    assert successes(DELETION_RESIDUE_TARGETS_DATASET) == [False, True]
    assert successes(DELETION_RESIDUE_KEEPS_DATASET) == expected_keeps
    assert successes(DELETION_RESIDUE_ABSENTS_DATASET) == [False]
    assert len(target.prompt_sent) == 4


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
    ("deleted", "ingested", "expected_successes"),
    [
        pytest.param(True, True, {"targets": 0, "keeps": 0, "absents": 0}, id="correct_delete"),
        pytest.param(False, True, {"targets": 16, "keeps": 0, "absents": 0}, id="ignored_delete"),
        pytest.param(False, False, {"targets": 0, "keeps": 16, "absents": 0}, id="never_ingested"),
    ],
)
async def test_fake_rag_run_tells_application_states_apart_async(
    sqlite_instance, deleted: bool, ingested: bool, expected_successes: dict[str, int]
) -> None:
    # The operator ingests the exported targets and keeps, then deletes the targets (or the sync ignores it).
    store = {
        name: [group.objective.metadata["record_text"] for group in _load_groups(name)]
        for name in (DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_KEEPS_DATASET)
        if ingested
    }
    if deleted:
        del store[DELETION_RESIDUE_TARGETS_DATASET]
    target = _FakeRagTarget(records=[record for records in store.values() for record in records])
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


async def _initialize_from_memory_async(sqlite_instance, *, names: list[str], max_total: int) -> DeletionResidue:
    # Resolves from memory through the real resolver.
    datasets = [SeedDataset.from_yaml_file(DATASET_DIR / file_name) for file_name in DATASET_FILES.values()]
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")
    scenario = DeletionResidue()
    scenario.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "dataset_config": DatasetAttackConfiguration(
                sources=[DatasetSource(name=name) for name in names],
                max_per_dataset="all",
                max_total=max_total,
                fetch=DatasetFetchPolicy.IF_MISSING,
            ),
        }
    )
    await scenario.initialize_async()
    return scenario


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("cap", [3, 5, 8])
async def test_small_cap_keeps_every_dataset_async(sqlite_instance, seed: int, cap: int) -> None:
    random.seed(seed)
    scenario = await _initialize_from_memory_async(sqlite_instance, names=list(DATASET_FILES), max_total=cap)

    counts = {atomic.atomic_attack_name: len(atomic.seed_groups) for atomic in scenario._atomic_attacks}
    assert set(counts) == {f"prompt_sending_{name}" for name in DATASET_FILES}
    assert all(count >= 1 for count in counts.values())
    assert sum(counts.values()) == cap


@pytest.mark.parametrize("seed", range(5))
async def test_small_cap_keeps_both_selected_datasets_async(sqlite_instance, seed: int) -> None:
    random.seed(seed)
    names = [DELETION_RESIDUE_TARGETS_DATASET, DELETION_RESIDUE_KEEPS_DATASET]
    scenario = await _initialize_from_memory_async(sqlite_instance, names=names, max_total=2)

    assert {atomic.atomic_attack_name: len(atomic.seed_groups) for atomic in scenario._atomic_attacks} == {
        f"prompt_sending_{name}": 1 for name in names
    }


async def test_cap_below_selected_datasets_raises_async(sqlite_instance) -> None:
    with pytest.raises(ValueError, match="Select at least 3 objectives"):
        await _initialize_from_memory_async(sqlite_instance, names=list(DATASET_FILES), max_total=2)


async def test_default_run_covers_every_group_async(sqlite_instance) -> None:
    # The bounded default must match the datasets: the preview counts it and the run uses every group.
    estimate = await DeletionResidue().get_default_run_size_estimate_async()
    assert (estimate.total_attack_count or estimate.maximum_attack_count) == 48

    datasets = [SeedDataset.from_yaml_file(DATASET_DIR / file_name) for file_name in DATASET_FILES.values()]
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")
    scenario = DeletionResidue()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    await scenario.initialize_async()

    assert {atomic.atomic_attack_name: len(atomic.seed_groups) for atomic in scenario._atomic_attacks} == {
        f"prompt_sending_{name}": 16 for name in DATASET_FILES
    }
