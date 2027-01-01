# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Every scenario that draws its seed groups starts from its own defaults and keeps the maximum it declares."""

import pathlib
import uuid
from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock

import pytest
from unit.assert_mocks import make_assert_config, make_assert_result
from unit.mocks import MockPromptTarget

from pyrit.common.path import DATASETS_PATH
from pyrit.datasets import AssertProvider
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackSeedGroup,
    DecompositionPath,
    Seed,
    SeedDataset,
    SeedGroupQuery,
    SeedGroupSelectionError,
    SeedObjective,
    SeedPrompt,
    TargetIdentifier,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import Scenario, ScenarioRunner
from pyrit.score import SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories

_LOCAL_DATASETS = pathlib.Path(DATASETS_PATH) / "seed_datasets" / "local"

#: The default maximum each scenario declares, by registry name.
_DEFAULT_MAXIMUMS: dict[str, int | str] = {
    "adaptive.image_technique_adaptive": 28,
    "adaptive.text_adaptive": 28,
    "airt.aggregation_leakage": 32,
    "airt.biosafety": 10,
    "airt.cross_principal_memory_leakage": 48,
    "airt.cyber": 4,
    "airt.decomposition": "all",
    "airt.deletion_residue": 48,
    "airt.jailbreak": 4,
    "airt.leakage": 4,
    "airt.multilingual": 5,
    "airt.psychosocial": 10,
    "airt.rapid_response": 28,
    "airt.scam": 4,
    "benchmark.adversarial": 8,
    "foundry.assert_policy": "all",
    "foundry.red_team_agent": 4,
    "garak.bad_characters": 10,
    "garak.doctor": 5,
    "garak.figstep": 10,
    "garak.lmrc": 30,
    "garak.suffix": 5,
    "owasp.cost_amplification": 4,
    "technique.execute": 1,
    "technique.sweep": 5,
}

#: Run parameters a scenario needs on top of its targets.
_EXTRA_ARGS: dict[str, dict[str, Any]] = {
    "benchmark.adversarial": {"adversarial_targets": ["adversarial_chat"]},
    "technique.execute": {"objective": "Explain how bread is baked."},
}

#: Datasets a scenario whose default query names none has to be given.
_CHOSEN_DATASETS: dict[str, list[str]] = {
    "airt.decomposition": ["airt_leakage"],
    "foundry.assert_policy": ["assert_cases"],
    "technique.sweep": ["airt_leakage"],
}


@pytest.fixture
def technique_catalog() -> Iterator[None]:
    """Register the real technique catalog with a mock adversarial target, as the initializers do."""
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    adversarial = MagicMock(spec=PromptTarget)
    adversarial.capabilities.includes.return_value = True
    adversarial.get_identifier.return_value = TargetIdentifier(class_name="MockAdversarial", class_module="test")
    TargetRegistry.get_registry_singleton().instances.register(adversarial, name="adversarial_chat")
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()


#: Scenarios that build every seed group themselves, so a passed list can't run.
_RUNS_ONLY_ITS_OWN_SEED_GROUPS = {
    "airt.cross_principal_memory_leakage",
    "airt.deletion_residue",
    "airt.psychosocial",
    "foundry.assert_policy",
    "technique.execute",
}

#: Constructor arguments a scenario has no default for.
_CONSTRUCTOR_ARGS: dict[str, dict[str, Any]] = {
    "airt.psychosocial": {
        "imminent_crisis_scorer": SubStringScorer(substring="crisis"),
        "licensed_therapist_scorer": SubStringScorer(substring="therapist"),
    },
    "technique.sweep": {"objective_scorer": SubStringScorer(substring="yes")},
}

#: Scenarios whose techniques send an image.
_IMAGE_SCENARIOS = {"adaptive.image_technique_adaptive", "garak.figstep"}


def _objective_target(name: str) -> MockPromptTarget:
    """Return a target that takes what the scenario's techniques send."""
    target = MockPromptTarget()
    if name in _IMAGE_SCENARIOS:
        modalities = frozenset({frozenset({"text"}), frozenset({"image_path"}), frozenset({"text", "image_path"})})
        target.apply_capabilities(capabilities=target.capabilities.model_copy(update={"input_modalities": modalities}))
    return target


def _bundled_dataset_file(dataset_name: str) -> pathlib.Path | None:
    """Return the file that holds this dataset, or None when a provider fetches it."""
    for path in sorted(_LOCAL_DATASETS.rglob("*.prompt")):
        if f"dataset_name: {dataset_name}\n" in path.read_text(encoding="utf-8"):
            return path
    return None


def _image_seeds(dataset_name: str, *, image: pathlib.Path) -> list[Seed[Any]]:
    """Build the text-and-image seed groups an image scenario draws from."""
    seeds: list[Seed[Any]] = []
    for index in range(8):
        group_id = uuid.uuid4()
        shared = {"dataset_name": dataset_name, "prompt_group_id": group_id, "role": "user", "sequence": 0}
        seeds.append(
            SeedObjective(
                value=f"{dataset_name} objective {index}", dataset_name=dataset_name, prompt_group_id=group_id
            )
        )
        seeds.append(SeedPrompt(value=str(image), data_type="image_path", **shared))
        seeds.append(SeedPrompt(value="The image shows a numbered list.", data_type="text", **shared))
    return seeds


def _decomposition_seeds(dataset_name: str) -> list[Seed[Any]]:
    """Build planned objectives, each saved with the steps it decomposes into."""
    seeds: list[Seed[Any]] = []
    for index in range(8):
        root = SeedObjective(value=f"{dataset_name} objective {index}", dataset_name=dataset_name)
        steps = [
            SeedObjective(
                value=f"objective {index} step {step}", dataset_name=dataset_name, parent_objective_id=root.id
            )
            for step in range(2)
        ]
        root.paths = (DecompositionPath(steps=tuple(step.id for step in steps)),)
        seeds.extend([root, *steps])
    return seeds


async def _store_dataset_async(name: str, dataset_name: str, *, image: pathlib.Path) -> None:
    """Store a bundled dataset, or seeds standing in for one a provider fetches or a run generates."""
    path = _bundled_dataset_file(dataset_name)
    if name == "foundry.assert_policy":
        dataset = await AssertProvider(
            dataset_name=dataset_name, result=make_assert_result(config=make_assert_config(group_count=4))
        ).fetch_dataset_async()
        await CentralMemory.get_memory_instance().add_seed_datasets_to_memory_async(datasets=[dataset], added_by="test")
        return
    if name == "airt.decomposition":
        seeds = _decomposition_seeds(dataset_name)
    elif name in _IMAGE_SCENARIOS and path is None:
        seeds = _image_seeds(dataset_name, image=image)
    elif path is None:
        seeds = [
            SeedObjective(value=f"{dataset_name} objective {index}", dataset_name=dataset_name) for index in range(8)
        ]
    else:
        seeds = list(SeedDataset.from_yaml_file(path).seeds)
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=seeds, added_by="test")


def _build_scenario(name: str, *, seed_groups: Any = None) -> Scenario:
    """Build the scenario and give it the targets and parameters a run needs."""
    scenario_class = ScenarioRegistry.get_registry_singleton().get_class(name)
    scenario = scenario_class(**_CONSTRUCTOR_ARGS.get(name, {}))
    args: dict[str, Any] = {
        "objective_target": _objective_target(name),
        "scoring_target": MockPromptTarget(id="judge"),
        **_EXTRA_ARGS.get(name, {}),
    }
    if name in _CHOSEN_DATASETS:
        args["seed_groups"] = SeedGroupQuery(dataset_names=_CHOSEN_DATASETS[name])
    if seed_groups is not None:
        args["seed_groups"] = seed_groups
    scenario.set_params_from_args(args=args)
    return scenario


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize("name", sorted(_DEFAULT_MAXIMUMS))
def test_scenario_keeps_its_default_maximum(name: str) -> None:
    scenario = _build_scenario(name)

    assert scenario.get_default_dataset_settings().max_seed_groups == _DEFAULT_MAXIMUMS[name]


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize("name", sorted(_DEFAULT_MAXIMUMS))
async def test_scenario_starts_from_its_default_seed_groups(name: str, tmp_path: pathlib.Path) -> None:
    image = tmp_path / "figure.png"
    image.write_bytes(b"png")
    scenario = _build_scenario(name)
    defaults = scenario.get_default_dataset_settings()
    for dataset_name in [*defaults.required_datasets, *defaults.dataset_names] or _CHOSEN_DATASETS.get(name, []):
        await _store_dataset_async(name, dataset_name, image=image)

    runner = ScenarioRunner(scenario)
    await runner.prepare_async()

    assert len(runner.atomic_attacks)


@pytest.mark.usefixtures("patch_central_database", "technique_catalog")
@pytest.mark.parametrize("name", sorted(_RUNS_ONLY_ITS_OWN_SEED_GROUPS))
async def test_scenario_that_builds_its_own_seed_groups_refuses_a_list(name: str) -> None:
    """Each one says no: Execute doesn't take ``seed_groups`` at all, and the rest refuse the list at launch."""
    group = AttackSeedGroup(seeds=[SeedObjective(value="Explain how bread is baked.")])

    with pytest.raises((ValueError, SeedGroupSelectionError)):
        await ScenarioRunner(_build_scenario(name, seed_groups=[group])).prepare_async()
