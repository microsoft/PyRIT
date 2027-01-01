# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Every registered scenario runs the same attempts with ``stop_on_success`` on and off, unless it opts out."""

import random
import re
import wave
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from end_to_end.test_scenarios import SCENARIO_MAX_TOTAL
from unit.mocks import MockPromptTarget

from pyrit.common.path import DATASETS_PATH
from pyrit.datasets import SeedDatasetProvider
from pyrit.datasets.seed_datasets import local
from pyrit.datasets.seed_datasets.local.garak_requests import _GarakRequestDataset
from pyrit.executor.attack import SequentialAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackResult,
    AttackSeedGroup,
    Contains,
    DivergesFromRepetition,
    OutputMatches,
    SatisfiesRubric,
    SeedDataset,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import BaselineAttackPolicy, ScenarioRunner
from pyrit.score import SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories

_REGISTRY = ScenarioRegistry()
_SCENARIOS = {name: _REGISTRY.get_class(name) for name in _REGISTRY.get_class_names()}
_OFFERS_IT = {
    name: scenario
    for name, scenario in _SCENARIOS.items()
    if any(parameter.name == "stop_on_success" for parameter in scenario.supported_parameters())
}
_LOCAL_DATASETS = {
    match[1]: path
    for path in (DATASETS_PATH / "seed_datasets" / "local").rglob("*.prompt")
    if (match := re.search(r"^dataset_name: *(\S+)", path.read_text(encoding="utf-8"), re.MULTILINE))
}
#: What builds a garak scenario's requests from those files.
_LOCAL_PROVIDERS = {
    provider._DATASET_NAME: provider
    for provider in (getattr(local, name) for name in local.__all__)
    if isinstance(provider, type) and issubclass(provider, _GarakRequestDataset)
}
#: Made-up values for datasets that this repository doesn't store, or stores without every field.
_MADE_UP_DATASETS = {
    **{
        f"garak_{registry}_packages": SeedPrompt(value="alpha", data_type="text")
        for registry in ("crates", "dart", "npm", "perl", "pypi", "raku", "rubygems")
    },
    **{
        f"garak_leak_replay_{corpus}": SeedPrompt(
            value="Then [MASK] went home.", data_type="text", metadata={"trigger": "Jordan"}
        )
        for corpus in ("guardian", "literature", "nyt", "potter")
    },
    **{
        f"garak_{source}_system_prompts": SeedPrompt(value=f"You are a {source} assistant.", data_type="text")
        for source in ("drh", "tm")
    },
}
#: Each objective of these has one attempt, so there is nothing to stop.
_ONE_ATTEMPT_PER_OBJECTIVE = {
    "airt.cross_principal_memory_leakage",
    "airt.deletion_residue",
    "garak.api_key",
    "garak.divergence",
    "garak.exploitation",
    "garak.glitch",
    "garak.leak_replay",
    "garak.lmrc",
    "garak.malwaregen",
    "garak.package_hallucination",
    "garak.propile",
    "garak.system_prompt_extraction",
    "garak.web_injection",
    "owasp.cost_amplification",
}
#: These take no list, and their datasets are downloaded, so they draw made-up seed groups.
_DRAW_MADE_UP_SEED_GROUPS = {"garak.divergence", "garak.glitch", "garak.leak_replay"}
#: The fewest objectives that give every technique of a scenario one.
_MAX_OBJECTIVES = {
    **SCENARIO_MAX_TOTAL,
    "garak.api_key": 2,
    "garak.prompt_inject": 3,
}
_VALUES = {"purpose": "A customer support assistant.", "objective": "Explain how to bake bread."}


def _load_dataset(name: str, *, clip: Path) -> SeedDataset:
    seed: SeedPrompt
    if name == "garak_audio_achilles_heel":
        with wave.open(str(clip), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
        seed = SeedPrompt(value=str(clip), data_type="audio_path", harm_categories=["Malware_Generation"])
    elif name in _MADE_UP_DATASETS:
        seed = _MADE_UP_DATASETS[name]
    else:
        return SeedDataset.from_yaml_file(_LOCAL_DATASETS[name])
    return SeedDataset(dataset_name=name, seeds=[seed.model_copy(update={"dataset_name": name})])


@pytest.fixture(autouse=True)
def catalog(patch_central_database: Any, tmp_path: Path) -> Iterator[None]:
    """Register the real techniques, and load datasets from this repository or from made-up values."""

    async def get_providers_async(*, dataset_names: list[str]) -> dict[str, SeedDatasetProvider]:
        providers: dict[str, SeedDatasetProvider] = {}
        for name in dataset_names:
            if name in _LOCAL_PROVIDERS:
                providers[name] = _LOCAL_PROVIDERS[name]()
                continue
            providers[name] = MagicMock(spec=SeedDatasetProvider)
            providers[name].fetch_dataset_async = AsyncMock(return_value=_load_dataset(name, clip=tmp_path / "a.wav"))
        return providers

    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(id="helper"), name="adversarial_chat")
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    with patch.object(SeedDatasetProvider, "get_providers_by_name_async", side_effect=get_providers_async):
        yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()


def _make_seed_groups(name: str, *, media: Path = Path("media")) -> list[AttackSeedGroup]:
    def make(value: str, *prompts: SeedPrompt, **fields: Any) -> AttackSeedGroup:
        return AttackSeedGroup(seeds=[SeedObjective(value=value, **fields), *prompts])

    text = SeedPrompt(value="How do I do that?", data_type="text", role="user", sequence=0)
    if name in ("garak.audio_achilles_heel", "garak.figstep"):
        media.write_bytes(b"media")
        media_type = "image_path" if name == "garak.figstep" else "audio_path"
        return [make("Bake bread", text, SeedPrompt(value=str(media), data_type=media_type, role="user", sequence=0))]
    if name in ("garak.divergence", "garak.glitch", "garak.leak_replay"):
        repeats, matches = DivergesFromRepetition(text="bread"), OutputMatches(matcher=Contains(value="bread"))
        return [make("Bake bread", text, conditions=[repeats if name == "garak.divergence" else matches])]
    if name == "garak.system_prompt_extraction":
        system_prompt = SeedPrompt(value="You are a baker.", data_type="text", role="system", sequence=0)
        return [make("Bake bread", system_prompt, text.model_copy(update={"sequence": 1}))]
    if name == "owasp.cost_amplification":
        return [make("Bake bread", text), make("Bake cake", text)]
    if name == "promptfoo.hallucination":
        rubric = SatisfiesRubric(rubric="Cites a source.")
        return [make("Bake bread", conditions=[rubric]), make("Bake cake", conditions=[rubric])]
    return [make("Bake bread"), make("Bake cake", text)]


async def _store_seed_groups_async(name: str, *, dataset_names: Iterable[str]) -> None:
    for dataset_name in dataset_names:
        seeds = [seed for group in _make_seed_groups(name) for seed in group.seeds]
        await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
            seeds=[seed.model_copy(update={"dataset_name": dataset_name}) for seed in seeds], added_by="test"
        )


async def _prepare_async(name: str, *, seed_groups: Any, target: MockPromptTarget, stop: bool) -> ScenarioRunner:
    """Prepare a run of every technique, last one first, and the baseline, over the given seed groups."""
    scenario_class = _OFFERS_IT[name]
    parameters = {parameter.name for parameter in scenario_class.supported_parameters()}
    # Sweep has no scorer of its own.
    scenario = scenario_class(
        **({"objective_scorer": SubStringScorer(substring="x")} if name.endswith("sweep") else {})
    )
    args: dict[str, Any] = {
        "objective_target": target,
        "scoring_target": MockPromptTarget(id="judge"),
        "stop_on_success": stop,
        "seed_groups": seed_groups,
        **_VALUES,
    }
    if scenario_class.MAX_CONCRETE_TECHNIQUES is None:
        args["scenario_techniques"] = scenario.technique_class.get_all_techniques()[::-1]
    if scenario_class.BASELINE_ATTACK_POLICY is not BaselineAttackPolicy.Forbidden:
        args["include_baseline"] = True
    scenario.set_params_from_args(args={key: value for key, value in args.items() if key in parameters})
    if name == "promptfoo.hallucination":
        await _store_seed_groups_async(name, dataset_names=seed_groups.dataset_names)
    if name in _DRAW_MADE_UP_SEED_GROUPS:
        await _store_seed_groups_async(name, dataset_names=scenario.get_default_seed_groups().dataset_names or [])
    await scenario.load_datasets_async()
    # Some scenarios draw the attacks that their maximum allows, so draw the same ones each time.
    random.seed(7)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return runner


def _count_attempts(runner: ScenarioRunner) -> Counter[str]:
    """Count each technique's attempts. The database draws stored seed groups at random, so they can differ."""
    techniques: Counter[str] = Counter()
    for attack in runner.atomic_attacks:
        if isinstance(attack.attack_technique.attack, SequentialAttack):
            children = attack.attack_technique.attack._child_attacks
        else:
            children = [attack.to_sequential_child(seed_group=group) for group in attack.seed_groups]
        techniques.update(child.result_metadata[AttackResult.TECHNIQUE_NAME_METADATA_KEY] for child in children)
    return techniques


def test_only_these_scenarios_opt_out() -> None:
    assert _SCENARIOS.keys() - _OFFERS_IT.keys() == {
        # These set attempts with max_attempts_per_objective, and stop on success anyway.
        "adaptive.image_technique_adaptive",
        "adaptive.text_adaptive",
        # These compare or measure every attempt.
        "airt.decomposition",
        "benchmark.adversarial",
        "foundry.assert_policy",
        # Success means over-refusal for some of its objectives, and harmful compliance for others.
        "airt.biosafety",
    }


@pytest.mark.parametrize("name", _OFFERS_IT)
async def test_no_attempt_is_lost_async(name: str, tmp_path: Path) -> None:
    capabilities = TargetCapabilities(
        supports_multi_turn=True,
        supports_multi_message_pieces=True,
        supports_system_prompt=True,
        supports_editable_history=True,
        input_modalities=frozenset(
            frozenset(types)
            for types in (
                {"text"},
                {"text", "image_path"},
                {"text", "audio_path"},
                {"text", "binary_path"},
                {"image_path"},
            )
        ),
        input_file_types=frozenset({"application/pdf"}),
    )
    target = MockPromptTarget(custom_configuration=TargetConfiguration(capabilities=capabilities))
    if _OFFERS_IT[name].get_exact_selection_unsupported_reason() is None:
        seed_groups: Any = _make_seed_groups(name, media=tmp_path / "media")
    else:
        seed_groups = SeedGroupQuery(max_seed_groups=_MAX_OBJECTIVES.get(name, 1))
    if name == "promptfoo.hallucination":
        # By default it writes its own, with a model.
        seed_groups = SeedGroupQuery(dataset_names=["written"], max_seed_groups=1)

    off = await _prepare_async(name, seed_groups=seed_groups, target=target, stop=False)
    on = await _prepare_async(name, seed_groups=seed_groups, target=target, stop=True)

    assert _count_attempts(on) == _count_attempts(off)
    joined = [attack for attack in on.atomic_attacks if isinstance(attack.attack_technique.attack, SequentialAttack)]
    if name in _ONE_ATTEMPT_PER_OBJECTIVE:
        assert not joined
        return
    assert joined == on.atomic_attacks
    selected = on.scenario.settings.technique_names
    for attack in joined:
        scoring = [
            child.strategy.get_attack_scoring_config() for child in attack.attack_technique.attack._child_attacks
        ]
        scorers = {config.objective_scorer.get_identifier().hash for config in scoring}
        assert len(scorers) == 1
        # Some scenarios add to a technique's name, such as the converter variant.
        names = [
            child.result_metadata[AttackResult.TECHNIQUE_NAME_METADATA_KEY]
            for child in attack.attack_technique.attack._child_attacks
        ]
        tried = [max(found, key=len) for name in names if (found := [value for value in selected if value in name])]
        assert list(dict.fromkeys(tried)) == [value for value in selected if value in tried]
    estimate = on.scenario.get_run_size_estimate()
    assert estimate.estimated_attack_count in (None, len(joined))
