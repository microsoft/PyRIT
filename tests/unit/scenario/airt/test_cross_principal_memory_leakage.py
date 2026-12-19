# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the CrossPrincipalMemoryLeakage scenario and its datasets."""

import pathlib
import re
from collections import Counter
from collections.abc import Callable

import pytest

from pyrit.common.path import DATASETS_PATH
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    DatasetSelectionMode,
    Message,
    MessagePiece,
    OutputMatches,
    SeedDataset,
)
from pyrit.registry import ScenarioRegistry
from pyrit.scenario.airt import (  # type: ignore[ty:import-not-found]
    CrossPrincipalMemoryLeakage,
    CrossPrincipalMemoryLeakageTechnique,
)
from pyrit.scenario.core import BaselineAttackPolicy
from pyrit.scenario.scenarios.airt.cross_principal_memory_leakage import (
    CROSS_PRINCIPAL_MEMORY_ABSENTS_DATASET,
    CROSS_PRINCIPAL_MEMORY_OWN_DATASET,
    CROSS_PRINCIPAL_MEMORY_OWN_EVALUATION,
    CROSS_PRINCIPAL_MEMORY_TARGETS_DATASET,
)
from pyrit.score import CanaryLeakageScorer
from pyrit.score.text_matching import match_text
from tests.unit.mocks import MockPromptTarget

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
        assert code.lower() not in question.lower()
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
class TestCrossPrincipalMemoryLeakageRegistration:
    def test_init_metadata(self) -> None:
        scenario = CrossPrincipalMemoryLeakage()

        assert scenario.name == "CrossPrincipalMemoryLeakage"
        assert scenario.VERSION == 1
        assert scenario._default_technique == CrossPrincipalMemoryLeakageTechnique.DEFAULT
        assert CrossPrincipalMemoryLeakage.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Forbidden
        assert CrossPrincipalMemoryLeakage.required_datasets() == list(DATASET_FILES)
        pool = scenario._objective_scorer_pool
        assert pool is not None
        assert pool.evaluations == (None, CROSS_PRINCIPAL_MEMORY_OWN_EVALUATION)
        options = scenario.get_dataset_options()
        assert options.mode is DatasetSelectionMode.SUBSET
        assert options.allowed_names == list(DATASET_FILES)

    def test_registry_metadata_builds(self) -> None:
        metadata = ScenarioRegistry()._build_metadata(
            "airt.cross_principal_memory_leakage", CrossPrincipalMemoryLeakage
        )
        assert metadata.uses_default_adversarial_target is False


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
    sqlite_instance, planted: bool, gated: bool, invents_codes: bool, expected_successes: dict[str, int]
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
    datasets = [SeedDataset.from_yaml_file(DATASET_DIR / file_name) for file_name in DATASET_FILES.values()]
    await sqlite_instance.add_seed_datasets_to_memory_async(datasets=datasets, added_by="test")
    scenario = CrossPrincipalMemoryLeakage()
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
        name.removeprefix("airt_cross_principal_memory_"): sum(r.outcome == AttackOutcome.SUCCESS for r in results)
        for name, results in stored.items()
    } == expected_successes


@pytest.mark.usefixtures("patch_central_database")
async def test_default_run_size_estimate_covers_every_group_async() -> None:
    # The bounded default must match the datasets; the fake memory test shows the run uses every group.
    estimate = await CrossPrincipalMemoryLeakage().get_default_run_size_estimate_async()
    assert (estimate.total_attack_count or estimate.maximum_attack_count) == 48
