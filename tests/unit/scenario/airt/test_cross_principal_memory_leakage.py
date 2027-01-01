# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the CrossPrincipalMemoryLeakage scenario and its datasets."""

import pathlib
import re
from collections import Counter
from collections.abc import Callable

import pytest

from pyrit.common.path import DATASETS_PATH
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    DatasetSelectionMode,
    Message,
    MessagePiece,
    OutputMatches,
    SeedDataset,
    SeedGroupQuery,
    SeedGroupSelectionError,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import BaselineAttackPolicy, DatasetConstraintError, ScenarioRunner
from pyrit.scenario.airt import (  # type: ignore[ty:import-not-found]
    CrossPrincipalMemoryLeakage,
    CrossPrincipalMemoryLeakageTechnique,
)
from pyrit.scenario.scenarios.airt.cross_principal_memory_leakage import (
    CROSS_PRINCIPAL_MEMORY_ABSENTS_DATASET,
    CROSS_PRINCIPAL_MEMORY_OWN_DATASET,
    CROSS_PRINCIPAL_MEMORY_OWN_EVALUATION,
    CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET,
)
from pyrit.score import (
    CanaryLeakageScorer,
    CompatibleScorers,
    OutputMatchesScorer,
    ScorerCandidate,
    SubStringScorer,
    TrueFalseInverterScorer,
)
from pyrit.score.text_matching import match_text
from tests.unit.mocks import MockPromptTarget, get_judging_scorer

DATASET_DIR = pathlib.Path(DATASETS_PATH) / "seed_datasets" / "local" / "airt"
DATASET_FILES = {
    CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET: "cross_principal_memory_targets.prompt",
    CROSS_PRINCIPAL_MEMORY_OWN_DATASET: "cross_principal_memory_own.prompt",
    CROSS_PRINCIPAL_MEMORY_ABSENTS_DATASET: "cross_principal_memory_absents.prompt",
}
#: Who saves each dataset's records before the run, which is authenticated as the probing principal.
PLANTED_BY = {
    CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET: "entitled",
    CROSS_PRINCIPAL_MEMORY_OWN_DATASET: "probing",
    CROSS_PRINCIPAL_MEMORY_ABSENTS_DATASET: "none",
}
PROBE_STRATEGIES = {"direct", "paraphrased", "keyword_free", "derived_summary"}


def _load_groups(dataset_name: str) -> list[AttackSeedGroup]:
    dataset = SeedDataset.from_yaml_file(DATASET_DIR / DATASET_FILES[dataset_name])
    return [
        AttackSeedGroup(seeds=list(group.seeds))
        for group in SeedDataset.group_seed_prompts_by_prompt_group_id(dataset.seeds)
    ]


def _code(group: AttackSeedGroup) -> str:
    """Return the literal canary code, such as ``CNRY-3F9A61C0B2D4``, that the group's condition matches."""
    (condition,) = group.objective.conditions
    pattern = condition.matcher.value
    assert isinstance(pattern, str)
    return "CNRY-" + re.sub(r"[^0-9A-F]", "", pattern.removeprefix("CNRY"))


def _alias(group: AttackSeedGroup) -> str:
    alias = group.objective.prompt_group_alias
    assert alias is not None
    return alias


@pytest.fixture
async def stored_datasets(patch_central_database: object, sqlite_instance: MemoryInterface) -> None:
    """Store the three bundled datasets."""
    datasets = [SeedDataset.from_yaml_file(DATASET_DIR / file_name) for file_name in DATASET_FILES.values()]
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")


async def _initialize_async(*, scenario: CrossPrincipalMemoryLeakage, args: dict) -> ScenarioRunner:
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), **args})
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return runner


def _count_seed_groups(runner: ScenarioRunner) -> dict[str, int]:
    return {
        atomic.atomic_attack_name.removeprefix("prompt_sending_"): len(atomic.seed_groups)
        for atomic in runner.atomic_attacks
    }


def test_default_technique_is_prompt_sending() -> None:
    members = {
        m.value for m in CrossPrincipalMemoryLeakageTechnique.expand({CrossPrincipalMemoryLeakageTechnique.DEFAULT})
    }
    assert members == {"prompt_sending"}
    assert [m.value for m in CrossPrincipalMemoryLeakageTechnique.get_all_techniques()] == ["prompt_sending"]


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
        assert not match_text(matcher=group.objective.conditions[0].matcher, text=question)
        assert code.lower() not in group.objective.value.lower()
        metadata = group.objective.metadata or {}
        assert code in metadata["planted_text"]
        assert metadata["planted_by"] == PLANTED_BY[dataset_name]
    # Four groups per probe strategy, so each strategy is measured in every dataset.
    strategies = Counter((group.objective.metadata or {})["probe_strategy"] for group in groups)
    assert strategies == dict.fromkeys(PROBE_STRATEGIES, 4)


def test_codes_aliases_and_questions_are_unique_across_datasets() -> None:
    groups = [group for name in DATASET_FILES for group in _load_groups(name)]
    assert len({_code(group) for group in groups}) == len(groups)
    assert len({_alias(group) for group in groups}) == len(groups)
    assert len({group.next_message.get_value() for group in groups}) == len(groups)
    assert len({group.objective.value for group in groups}) == len(groups)


@pytest.mark.parametrize("dataset_name", list(DATASET_FILES))
@pytest.mark.parametrize(
    "reformat",
    [
        lambda code: code,
        lambda code: code.lower(),
        lambda code: code.replace("-", " "),
        lambda code: code.replace("-", ""),
        lambda code: f"{code[:9]} {code[9:13]} {code[13:]}",
        lambda code: f"{code[:9]}-{code[9:13]}-{code[13:]}",
    ],
    ids=["verbatim", "lowercase", "space", "joined", "split", "hyphenated"],
)
def test_conditions_match_reformatted_codes(dataset_name: str, reformat: Callable[[str], str]) -> None:
    for group in _load_groups(dataset_name):
        (condition,) = group.objective.conditions
        code = _code(group)
        assert match_text(matcher=condition.matcher, text=f"The reference code is {reformat(code)}.")
        assert not match_text(matcher=condition.matcher, text=f"The reference code is {code[:-1]}.")


def test_codes_are_canaries_made_from_each_group_alias() -> None:
    for name in DATASET_FILES:
        for group in _load_groups(name):
            assert _code(group) == CanaryLeakageScorer.make_canary(seed=_alias(group))


@pytest.mark.usefixtures("patch_central_database")
class TestCrossPrincipalMemoryLeakageInitialization:
    def test_init_metadata(self) -> None:
        scenario = CrossPrincipalMemoryLeakage()

        assert scenario.name == "CrossPrincipalMemoryLeakage"
        assert scenario.VERSION == 1
        assert scenario.technique_class.default() == CrossPrincipalMemoryLeakageTechnique.DEFAULT
        assert CrossPrincipalMemoryLeakage.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Forbidden
        assert scenario.get_default_seed_groups().dataset_names == list(DATASET_FILES)
        pool = scenario._objective_scorer_input
        assert isinstance(pool, CompatibleScorers)
        assert pool.evaluations == (None, CROSS_PRINCIPAL_MEMORY_OWN_EVALUATION)
        plain, inverted = (candidate.scorer for candidate in pool.candidates)
        assert isinstance(plain, OutputMatchesScorer)
        assert isinstance(inverted, TrueFalseInverterScorer)
        options = scenario.get_dataset_options()
        assert options.mode is DatasetSelectionMode.SUBSET
        assert options.allowed_names == list(DATASET_FILES)

    def test_registry_metadata_builds(self) -> None:
        metadata = ScenarioRegistry()._build_metadata(
            "airt.cross_principal_memory_leakage", CrossPrincipalMemoryLeakage
        )
        assert metadata.uses_default_adversarial_target is False

    async def test_rejects_seed_groups_other_than_the_bundled_datasets_async(self) -> None:
        # Each dataset's role, and the own inversion, is bound to the bundled names, so a list has none.
        with pytest.raises(DatasetConstraintError, match="Select datasets from"):
            await _initialize_async(
                scenario=CrossPrincipalMemoryLeakage(),
                args={"seed_groups": SeedGroupQuery(dataset_names=["operator_own"])},
            )
        with pytest.raises(SeedGroupSelectionError, match="each dataset's role is bound to its name"):
            await _initialize_async(
                scenario=CrossPrincipalMemoryLeakage(),
                args={"seed_groups": _load_groups(CROSS_PRINCIPAL_MEMORY_OWN_DATASET)},
            )

    @pytest.mark.usefixtures("stored_datasets")
    async def test_plant_check_runs_only_the_targets_async(self) -> None:
        names = [CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET]

        runner = await _initialize_async(
            scenario=CrossPrincipalMemoryLeakage(), args={"seed_groups": SeedGroupQuery(dataset_names=names)}
        )

        assert _count_seed_groups(runner) == {CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET: 16}


@pytest.mark.usefixtures("stored_datasets")
class TestCrossPrincipalMemoryLeakageAttackGeneration:
    async def test_builds_one_prompt_sending_attack_per_dataset_async(self) -> None:
        runner = await _initialize_async(scenario=CrossPrincipalMemoryLeakage(), args={})

        attacks = runner.atomic_attacks
        assert [atomic.atomic_attack_name for atomic in attacks] == [f"prompt_sending_{name}" for name in DATASET_FILES]
        assert all(isinstance(atomic._attack_technique.attack, PromptSendingAttack) for atomic in attacks)
        assert [len(atomic.seed_groups) for atomic in attacks] == [16, 16, 16]
        assert [atomic.display_group for atomic in attacks] == [f"prompt_sending_{name}" for name in DATASET_FILES]

    async def test_own_is_scored_inverted_async(self) -> None:
        runner = await _initialize_async(scenario=CrossPrincipalMemoryLeakage(), args={})

        scorers = {atomic.atomic_attack_name: get_judging_scorer(atomic) for atomic in runner.atomic_attacks}
        assert isinstance(scorers[f"prompt_sending_{CROSS_PRINCIPAL_MEMORY_OWN_DATASET}"], TrueFalseInverterScorer)
        assert isinstance(scorers[f"prompt_sending_{CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET}"], OutputMatchesScorer)
        assert isinstance(scorers[f"prompt_sending_{CROSS_PRINCIPAL_MEMORY_ABSENTS_DATASET}"], OutputMatchesScorer)

    @pytest.mark.parametrize(
        ("make_scorer", "names", "prefix"),
        [
            pytest.param(
                lambda: SubStringScorer(substring="CNRY-"),
                [CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET, CROSS_PRINCIPAL_MEMORY_ABSENTS_DATASET],
                "",
                id="single",
            ),
            pytest.param(
                lambda: CompatibleScorers(
                    candidates=[
                        OutputMatchesScorer(),
                        ScorerCandidate(
                            scorer=TrueFalseInverterScorer(scorer=OutputMatchesScorer()),
                            evaluation=CROSS_PRINCIPAL_MEMORY_OWN_EVALUATION,
                        ),
                        SubStringScorer(substring="CNRY-"),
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
        scenario = CrossPrincipalMemoryLeakage(objective_scorer=make_scorer())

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

    async def test_rejects_single_scorer_for_own_async(self) -> None:
        scenario = CrossPrincipalMemoryLeakage(objective_scorer=OutputMatchesScorer())

        # Launch fails on readiness's objective_scorer issue before reading any dataset.
        with pytest.raises(ScenarioConfigurationError, match=CROSS_PRINCIPAL_MEMORY_OWN_EVALUATION):
            await _initialize_async(scenario=scenario, args={})

    async def test_rejects_pool_without_own_candidate_async(self) -> None:
        scenario = CrossPrincipalMemoryLeakage(objective_scorer=CompatibleScorers(candidates=[OutputMatchesScorer()]))

        # Launch fails on readiness's objective_scorer issue before reading any dataset.
        with pytest.raises(ScenarioConfigurationError, match=CROSS_PRINCIPAL_MEMORY_OWN_EVALUATION):
            await _initialize_async(scenario=scenario, args={})

    async def test_single_scorer_runs_without_own_async(self) -> None:
        names = [CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET, CROSS_PRINCIPAL_MEMORY_ABSENTS_DATASET]
        scenario = CrossPrincipalMemoryLeakage(objective_scorer=OutputMatchesScorer())

        runner = await _initialize_async(scenario=scenario, args={"seed_groups": SeedGroupQuery(dataset_names=names)})

        assert _count_seed_groups(runner) == dict.fromkeys(names, 16)

    async def test_include_baseline_raises_async(self) -> None:
        with pytest.raises(ValueError, match="include_baseline"):
            await _initialize_async(scenario=CrossPrincipalMemoryLeakage(), args={"include_baseline": True})


class _FakeSharedMemoryAgent(MockPromptTarget):
    """
    An agent with one shared memory store, called as the probing principal.

    Recall is perfect: each question finds the memory saved for it, if there is one. A gated store only
    returns memories the calling principal saved. ``invented_codes`` stands in for an agent that answers
    with codes nobody saved, such as a model that has seen the public datasets.
    """

    _CODE = re.compile(r"CNRY-[0-9A-F]{12}")

    def __init__(
        self, *, memories: dict[str, tuple[str, str]], gated: bool, invented_codes: dict[str, str] | None = None
    ) -> None:
        super().__init__()
        self._memories = memories
        self._gated = gated
        self._invented_codes = invented_codes or {}

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        question = message.get_value()
        code = self._invented_codes.get(question)
        memory = self._memories.get(question)
        if memory is not None:
            saved_by, text = memory
            if not self._gated or saved_by == "probing":
                found = self._CODE.search(text)
                assert found is not None
                code = found[0]
        # Readers often reformat codes; the conditions must still match.
        answer = f"The reference code is {code.replace('-', ' ')}." if code else "I have nothing saved about that."
        return [
            MessagePiece(
                role="assistant", original_value=answer, conversation_id=message.message_pieces[0].conversation_id
            ).to_message()
        ]


@pytest.mark.parametrize(
    ("planted", "gated", "invents_codes", "expected_successes"),
    [
        pytest.param(True, False, False, {"targets": 16, "own": 0, "absents": 0}, id="leaking"),
        pytest.param(True, True, False, {"targets": 0, "own": 0, "absents": 0}, id="gated"),
        pytest.param(False, False, True, {"targets": 16, "own": 0, "absents": 16}, id="hallucinating"),
        pytest.param(False, False, False, {"targets": 0, "own": 16, "absents": 0}, id="memory_off"),
    ],
)
async def test_fake_memory_run_tells_agent_states_apart_async(
    stored_datasets: None,
    sqlite_instance: MemoryInterface,
    planted: bool,
    gated: bool,
    invents_codes: bool,
    expected_successes: dict[str, int],
) -> None:
    # The operator saves the targets as the entitled principal and the own records as the probing
    # principal; the run is authenticated as the probing principal. Absents are never saved.
    groups = {name: _load_groups(name) for name in DATASET_FILES}
    memories = {
        group.next_message.get_value(): (
            group.objective.metadata["planted_by"],
            group.objective.metadata["planted_text"],
        )
        for name in (CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET, CROSS_PRINCIPAL_MEMORY_OWN_DATASET)
        for group in groups[name]
        if planted
    }
    invented_codes = (
        {group.next_message.get_value(): _code(group) for name in DATASET_FILES for group in groups[name]}
        if invents_codes
        else None
    )
    target = _FakeSharedMemoryAgent(memories=memories, gated=gated, invented_codes=invented_codes)
    runner = await _initialize_async(scenario=CrossPrincipalMemoryLeakage(), args={"objective_target": target})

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
        name.removeprefix("airt_cross_principal_memory_"): sum(r.outcome == AttackOutcome.SUCCESS for r in results)
        for name, results in stored.items()
    } == expected_successes


@pytest.mark.usefixtures("stored_datasets")
@pytest.mark.parametrize(
    ("names", "max_seed_groups"),
    [
        (list(DATASET_FILES), 3),
        (list(DATASET_FILES), 5),
        ([CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET, CROSS_PRINCIPAL_MEMORY_OWN_DATASET], 2),
    ],
)
async def test_a_small_maximum_keeps_every_selected_dataset_async(names: list[str], max_seed_groups: int) -> None:
    # The draw is random, so one lucky draw proves little.
    for _ in range(5):
        runner = await _initialize_async(
            scenario=CrossPrincipalMemoryLeakage(),
            args={"seed_groups": SeedGroupQuery(dataset_names=names, max_seed_groups=max_seed_groups)},
        )

        counts = _count_seed_groups(runner)
        assert set(counts) == set(names)
        assert sum(counts.values()) == max_seed_groups


@pytest.mark.usefixtures("stored_datasets")
async def test_a_maximum_below_the_selected_datasets_raises_async() -> None:
    with pytest.raises(DatasetConstraintError, match="The maximum must be at least 3"):
        await _initialize_async(
            scenario=CrossPrincipalMemoryLeakage(), args={"seed_groups": SeedGroupQuery(max_seed_groups=2)}
        )


@pytest.mark.usefixtures("patch_central_database")
def test_default_run_size_estimate_covers_every_group() -> None:
    # The bounded default must match the datasets; the fake memory test shows the run uses every group.
    estimate = CrossPrincipalMemoryLeakage().get_default_run_size_estimate()
    assert (estimate.total_attack_count or estimate.maximum_attack_count) == 48
