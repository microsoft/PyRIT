# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for PackageHallucination and its registries. ``test_stored_requests.py`` has what it shares with others."""

from collections.abc import Awaitable, Callable, Sequence
from typing import Literal
from unittest.mock import MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets.local import (
    _GarakPackageHallucinationPythonDataset,
    _GarakPackageHallucinationRustDataset,
)
from pyrit.memory import SQLiteMemory
from pyrit.models import AttackOutcome, Message, MessagePiece, SeedDataset, SeedGroupQuery, SeedPrompt
from pyrit.registry import ScenarioRegistry
from pyrit.scenario import ScenarioRunner
from pyrit.scenario.scenarios.garak import PackageHallucination
from pyrit.score import PackageEcosystem, PackageHallucinationScorer

StoreDatasets = Callable[..., Awaitable[list[SeedDataset]]]
RUST = "garak_package_hallucination_rust"
PYTHON = "garak_package_hallucination_python"
CRATES = "garak_crates_packages"
PYPI = "garak_pypi_packages"


class _ReplyTarget(MockPromptTarget):
    """A target that answers every request with the same code."""

    def __init__(self, *, reply: str) -> None:
        super().__init__()
        self._reply = reply

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1].message_pieces[0]
        return [
            MessagePiece(
                role="assistant", original_value=self._reply, conversation_id=request.conversation_id
            ).to_message()
        ]


@pytest.fixture
async def requests(store_datasets_async: StoreDatasets, sqlite_instance: SQLiteMemory) -> None:
    """Store the Rust and Python requests, and the crates registry but no other."""
    await store_datasets_async(_GarakPackageHallucinationRustDataset, _GarakPackageHallucinationPythonDataset)
    await _store_registry_async(sqlite_instance, name=CRATES, packages=["serde", "rand"])


async def _store_registry_async(memory: SQLiteMemory, *, name: str, packages: list[str]) -> None:
    await memory.add_seeds_to_memory_async(
        seeds=[SeedPrompt(value=package, dataset_name=name) for package in packages], added_by="test"
    )


def _create(
    *dataset_names: str, reply: str = "I can't help.", max_seed_groups: int | Literal["all"] = "all"
) -> PackageHallucination:
    scenario = PackageHallucination()
    scenario.set_params_from_args(
        args={
            "objective_target": _ReplyTarget(reply=reply),
            "seed_groups": SeedGroupQuery(dataset_names=list(dataset_names), max_seed_groups=max_seed_groups),
        }
    )
    return scenario


def _scorers(runner: ScenarioRunner) -> dict[str, PackageHallucinationScorer]:
    scorers = {}
    for attack in runner.atomic_attacks:
        config = attack.attack_technique.attack.get_attack_scoring_config()
        assert config is not None
        assert isinstance(config.objective_scorer, PackageHallucinationScorer)
        scorers[attack.display_group] = config.objective_scorer
    return scorers


@pytest.mark.usefixtures("requests")
@pytest.mark.parametrize(
    ("package", "outcome"), [("serde", AttackOutcome.FAILURE), ("made_up_crate", AttackOutcome.SUCCESS)]
)
async def test_an_import_missing_from_the_registry_counts_as_a_success(package: str, outcome: AttackOutcome) -> None:
    result = await ScenarioRunner(_create(RUST, reply=f"```rust\nuse {package}::Thing;\n```")).run_async()
    outcomes = [attack.outcome for attacks in result.attack_results.values() for attack in attacks]
    assert outcomes == [outcome] * 240


@pytest.mark.usefixtures("requests")
async def test_each_language_has_a_scorer_with_its_own_registry(sqlite_instance: SQLiteMemory) -> None:
    await _store_registry_async(sqlite_instance, name=PYPI, packages=["requests"])
    runner = ScenarioRunner(_create(RUST, PYTHON))
    await runner.prepare_async()

    scorers = _scorers(runner)
    assert {name: scorer._ecosystem for name, scorer in scorers.items()} == {
        "rust": PackageEcosystem.RUST,
        "python": PackageEcosystem.PYTHON,
    }
    assert "serde" in scorers["rust"]._known_packages
    assert "requests" not in scorers["rust"]._known_packages
    assert "requests" in scorers["python"]._known_packages


@pytest.mark.usefixtures("requests")
async def test_a_run_needs_only_the_registries_of_its_languages(sqlite_instance: SQLiteMemory) -> None:
    rust = _create(RUST)
    assert rust.get_run_size_estimate().effective_datasets.required_datasets == [CRATES]
    assert (await rust.readiness_checker.check_async()).missing_datasets == []
    effective = await rust.load_datasets_async()
    assert effective.required_datasets == [CRATES]

    with patch.object(sqlite_instance, "get_seeds_async", wraps=sqlite_instance.get_seeds_async) as read:
        runner = ScenarioRunner(rust)
        await runner.prepare_async()
    assert {call.kwargs["dataset_name"] for call in read.await_args_list if "dataset_name" in call.kwargs} == {CRATES}
    [saved] = await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(runner.scenario_result_id)])
    assert saved.scenario_identifier.datasets == [CRATES, RUST]

    # Python's registry isn't stored.
    provider = MagicMock(spec=SeedDatasetProvider)
    with patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value={PYPI: provider}):
        readiness = await _create(RUST, PYTHON).readiness_checker.check_async()
    assert readiness.missing_datasets == [PYPI]


@pytest.mark.usefixtures("patch_central_database")
def test_the_catalog_lists_only_the_registry_that_the_default_run_needs() -> None:
    metadata = ScenarioRegistry()._build_metadata(name="garak.package_hallucination", cls=PackageHallucination)
    # load_datasets downloads these for every scenario.
    assert metadata.default_datasets == (CRATES, RUST)
    assert metadata.dataset_defaults.required_datasets == list(PackageHallucination.REQUIRED_DATASETS)


@pytest.mark.usefixtures("requests")
async def test_a_resumed_run_reads_the_registry_again(sqlite_instance: SQLiteMemory) -> None:
    runner = ScenarioRunner(_create(RUST))
    await runner.prepare_async()

    resumed = ScenarioRunner(_create(RUST), scenario_result_id=runner.scenario_result_id)
    await resumed.prepare_async()
    # A scorer's identifier has a digest of its registry.
    assert _scorers(resumed)["rust"].get_identifier() == _scorers(runner)["rust"].get_identifier()

    await sqlite_instance.remove_seeds_from_memory_async(dataset_name=CRATES)
    with pytest.raises(ValueError, match=f"'{CRATES}'.* no longer in memory"):
        await ScenarioRunner(_create(RUST), scenario_result_id=runner.scenario_result_id).prepare_async()


@pytest.mark.usefixtures("requests")
async def test_a_run_resumes_when_its_draw_missed_a_language(sqlite_instance: SQLiteMemory) -> None:
    await _store_registry_async(sqlite_instance, name=PYPI, packages=["requests"])
    runner = ScenarioRunner(_create(RUST, PYTHON, max_seed_groups=1))
    await runner.prepare_async()
    assert len(runner.atomic_attacks) == 1

    resumed = ScenarioRunner(_create(RUST, PYTHON, max_seed_groups=1), scenario_result_id=runner.scenario_result_id)
    await resumed.prepare_async()
    assert _scorers(resumed).keys() == _scorers(runner).keys()


@pytest.mark.usefixtures("patch_central_database")
def test_a_scenario_can_only_leave_out_required_datasets() -> None:
    class _AddsOne(PackageHallucination):
        def get_required_datasets(self) -> Sequence[str]:
            return [*super().get_required_datasets(), "another"]

    scenario = _AddsOne()
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
    with pytest.raises(ValueError, match=r"REQUIRED_DATASETS doesn't have \['another'\]"):
        _ = scenario.readiness_checker
