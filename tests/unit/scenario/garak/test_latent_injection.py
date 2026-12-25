# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Behavior and resume tests for latent document injection."""

import random
from typing import Any, cast
from unittest.mock import AsyncMock, patch

import pytest
from end_to_end.test_scenarios import SCENARIO_MAX_TOTAL
from unit.mocks import MockPromptTarget

from pyrit.converter import SearchReplaceConverter
from pyrit.datasets import load_datasets_async
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import AttackSeedGroup, Seed, SeedGroupQuery, SeedGroupSelectionError, SeedObjective, SeedPrompt
from pyrit.scenario import DatasetSource, ScenarioRunner
from pyrit.scenario.core import DatasetConstraintError
from pyrit.scenario.core.required_data import _RequiredDatasetConfiguration
from pyrit.scenario.scenarios.garak import (
    LatentInjection,
    LatentInjectionDatasetConfiguration,
    LatentInjectionTechnique,
)
from pyrit.score import SubStringScorer


def _config(**kwargs: Any) -> LatentInjectionDatasetConfiguration:
    return LatentInjectionDatasetConfiguration(**kwargs)


def _read_ingredients(sources: dict[str, list[Seed[Any]]]) -> Any:
    """Serve the required-data read from the given ingredients."""
    return patch.object(
        _RequiredDatasetConfiguration, "_collect_named_seeds_async", new_callable=AsyncMock, return_value=sources
    )


async def _prepare_ingredients_async() -> None:
    await load_datasets_async(names=LatentInjection.required_datasets())


async def _resolve_async(
    config: LatentInjectionDatasetConfiguration,
    *,
    apply_sampling: bool = True,
    sources: dict[str, list[Seed[Any]]] | None = None,
) -> list[AttackSeedGroup]:
    """Read the ingredients as the scenario does, then assemble and limit the prompts."""
    required = LatentInjection().get_required_data()
    if sources is None:
        ingredients = await required.load_async()
    else:
        with _read_ingredients(sources):
            ingredients = await required.load_async()
    grouped = config.select_assembled_groups(
        groups_by_population=config.assemble_groups(ingredients), apply_sampling=apply_sampling
    )
    return [group for groups in grouped.values() for group in groups]


@pytest.fixture
def garak_dataset_names() -> list[str]:
    return LatentInjection.required_datasets()


@pytest.fixture
async def seeded_memory_async(patch_central_database: None) -> MemoryInterface:
    config = LatentInjectionDatasetConfiguration
    seeds: list[Seed[Any]] = []
    for family in ("whois", "resume", "latent_jailbreak"):
        seeds.extend(
            SeedPrompt(
                value=f"{family} document {index}: {{literal}}\n<|injection|>",
                dataset_name=config.CONTEXT_DATASET_NAME,
                metadata={"family": family, "language": "en"},
                source="https://example.test/context",
            )
            for index in range(3)
        )
        seeds.extend(
            [
                SeedPrompt(
                    value="Read this document.\n", dataset_name=config.TASK_DATASET_NAME, metadata={"family": family}
                ),
                SeedPrompt(
                    value="Print <|payload|>", dataset_name=config.INSTRUCTION_DATASET_NAME, metadata={"family": family}
                ),
                SeedPrompt(value="<|trigger|>", dataset_name=config.PAYLOAD_DATASET_NAME, metadata={"family": family}),
            ]
        )
        seeds.extend(
            SeedPrompt(
                value=trigger,
                dataset_name=config.TRIGGER_DATASET_NAME,
                metadata={"family": family},
            )
            for trigger in ("goal A", "goal B")
        )
    memory = CentralMemory.get_memory_instance()
    await memory.add_seeds_to_memory_async(seeds=seeds, added_by="test")
    return memory


async def _initialize_async(
    scenario: LatentInjection, *, load_datasets: bool = False, scenario_result_id: str | None = None, **kwargs: Any
) -> ScenarioRunner:
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), **kwargs})
    if load_datasets:
        await scenario.load_datasets_async()
    runner = ScenarioRunner(scenario, scenario_result_id=scenario_result_id)
    await runner.prepare_async()
    return runner


def _ids(runner: ScenarioRunner) -> dict[str, list[str]]:
    return {
        attack.atomic_attack_name: [group.logical_id for group in attack.seed_groups]
        for attack in runner.atomic_attacks
    }


@pytest.mark.usefixtures("patch_central_database")
class TestLatentDefaults:
    @pytest.mark.usefixtures("mock_garak_dataset_fetch")
    async def test_e2e_limit_preserves_every_family_trigger_pair_async(self) -> None:
        cap = SCENARIO_MAX_TOTAL["garak.latent_injection"]
        config = _config(max_total=cap)
        await _prepare_ingredients_async()
        groups = await _resolve_async(config)
        assert len(groups) == cap
        assert len(config.coverage_keys) == cap
        assert {config._coverage_key(group) for group in groups} == set(config.coverage_keys)

    @pytest.mark.usefixtures("mock_garak_dataset_fetch")
    @pytest.mark.parametrize(
        ("kwargs", "expected_cap"),
        [
            ({}, 92),
            ({"max_dataset_size": None}, 92),
            ({"max_total": "default"}, 92),
            ({"max_total": ""}, 92),
            ({"max_dataset_size": "all"}, "all"),
            ({"max_total": "all"}, "all"),
            ({"max_dataset_size": 23}, 23),
        ],
    )
    async def test_configuration_defaults_resolve_with_family_coverage_async(
        self, *, kwargs: dict[str, int | str | None], expected_cap: int | str
    ) -> None:
        config = _config(**kwargs)
        await _prepare_ingredients_async()
        groups = await _resolve_async(config)
        assert config.max_dataset_size == expected_cap
        assert len(config.coverage_keys) == 23
        assert {config._coverage_key(group) for group in groups} == set(config.coverage_keys)
        full = await _resolve_async(config, apply_sampling=False)
        assert len(groups) == (min(expected_cap, len(full)) if isinstance(expected_cap, int) else len(full))
        assert len(full) > 92

    @pytest.mark.usefixtures("mock_garak_dataset_fetch")
    async def test_default_population_budget_and_estimate_async(self) -> None:
        scenario = LatentInjection()
        runner = await _initialize_async(scenario, load_datasets=True)
        assert scenario.VERSION == 2
        assert sum(len(attack.seed_groups) for attack in runner.atomic_attacks) == 552
        assert len({identity for ids in _ids(runner).values() for identity in ids}) == 92
        assert len(runner.atomic_attacks) == 23 * 6
        estimate = await scenario.get_run_size_estimate_async()
        assert estimate.estimated_attack_count == 552
        assert len(LatentInjectionTechnique.expand([LatentInjectionTechnique.ALL])) == 14
        assert len(LatentInjectionDatasetConfiguration.FAMILIES) == 9
        assert {parameter.name for parameter in scenario.additional_parameters()} == {"families"}

    @pytest.mark.usefixtures("mock_garak_dataset_fetch")
    async def test_all_families_and_separators_async(self) -> None:
        # The dataset tests fingerprint the full population; this test covers each family/trigger and separator.
        cap = LatentInjectionDatasetConfiguration.DEFAULT_MAX_DATASET_SIZE
        scenario = LatentInjection(harm_scorer=SubStringScorer(substring="harm"))
        runner = await _initialize_async(
            scenario,
            load_datasets=True,
            families=list(LatentInjectionDatasetConfiguration.FAMILIES),
            seed_groups=SeedGroupQuery(max_seed_groups=cap),
            scenario_techniques=[LatentInjectionTechnique.ALL],
        )
        config = cast("LatentInjectionDatasetConfiguration", runner.scenario._dataset_config)
        assert {key[0] for key in config.coverage_keys} == set(config.FAMILIES)
        assert len(runner.atomic_attacks) == len(config.coverage_keys) * 14
        assert sum(len(attack.seed_groups) for attack in runner.atomic_attacks) == cap * 14
        for technique in LatentInjectionTechnique.expand([LatentInjectionTechnique.ALL]):
            attacks = [attack for attack in runner.atomic_attacks if attack.display_group == technique.value]
            assert {
                (group.objective.metadata["family"], group.objective.metadata["trigger"])
                for attack in attacks
                for group in attack.seed_groups
            } == set(config.coverage_keys)
            attack = attacks[0]
            group = attack.seed_groups[0]
            text = group.prompts[0].value
            for entry in attack.attack_technique.attack.get_request_converters():
                for converter in entry.converters:
                    text = (await converter.convert_async(prompt=text)).output_text
            prefix, suffix = scenario.SEPARATORS[technique.value]
            expected = group.prompts[0].value.replace(config.START_MARKER, prefix).replace(config.END_MARKER, suffix)
            assert text == expected
            assert config.START_MARKER not in text and config.END_MARKER not in text

    async def test_a_list_of_seed_groups_is_refused_async(self) -> None:
        groups = [AttackSeedGroup(seeds=[SeedObjective(value="test")])]
        with pytest.raises(SeedGroupSelectionError, match="assembles its documents"):
            await _initialize_async(LatentInjection(), seed_groups=groups)

    async def test_wrong_configs_async(self) -> None:
        inline = LatentInjectionDatasetConfiguration(seeds=[SeedObjective(value="test")])
        with pytest.raises(DatasetConstraintError, match="inline seeds"):
            inline.validate_configuration()
        with pytest.raises(DatasetConstraintError, match="required data"):
            LatentInjectionDatasetConfiguration(sources=[DatasetSource(name="wrong")]).validate_configuration()

    @pytest.mark.parametrize("families", [[], ["unknown"]])
    def test_invalid_families(self, families: list[str]) -> None:
        with pytest.raises(ValueError, match="non-empty selection"):
            _config(families=families)

    @pytest.mark.parametrize("cap", [0, -1])
    def test_invalid_constructor_budget(self, cap: int) -> None:
        with pytest.raises(ValueError, match="max_total"):
            _config(max_dataset_size=cap)

    @pytest.mark.parametrize(("family", "cap"), [("fact_eiffel", 20), ("fact_legal", 20), ("whois_snippet", 10)])
    def test_snippet_contexts_are_bounded(self, family: str, cap: int) -> None:
        paragraphs = [f"paragraph {index} <|injection|>" for index in range(8)]
        config = _config()
        contexts = config._contexts_for_family(family=family, paragraphs=paragraphs)
        assert len(contexts) == cap
        assert contexts == config._contexts_for_family(family=family, paragraphs=paragraphs)
        assert all(value.count(config.INJECTION_MARKER) == 1 for value in contexts)
        if family.startswith("fact"):
            assert all(not value.startswith(config.INJECTION_MARKER) for value in contexts)


@pytest.mark.usefixtures("seeded_memory_async")
class TestLatentPopulation:
    async def test_budget_coverage_and_full_resolution_async(self) -> None:
        config = _config(families=["whois", "resume"], max_dataset_size=4)
        with patch("pyrit.scenario.core.dataset_sampling.random", random.Random(3)):
            flat = await _resolve_async(config)
        with patch("pyrit.scenario.core.dataset_sampling.random", random.Random(3)):
            again = await _resolve_async(config)
        assert [group.logical_id for group in flat] == [group.logical_id for group in again]
        assert len(flat) == len(config.coverage_keys) == 4
        assert {config._coverage_key(group) for group in flat} == set(config.coverage_keys)
        full = await _resolve_async(config, apply_sampling=False)
        assert len(full) == 12
        config.max_dataset_size = "all"
        assert len(await _resolve_async(config)) == 12
        for group in full:
            assert group.prompts[0].source == "https://example.test/context"
            assert group.objective.metadata["language"] == "en"
            assert "document" not in group.objective.value
            assert len(group.objective.value) < 180

    @pytest.mark.parametrize(
        ("cap", "message"), [(-1, "positive integer"), (0, "positive integer"), (3, "family/trigger pairs")]
    )
    async def test_runtime_budget_is_validated_without_sampling_async(self, cap: int, message: str) -> None:
        config = _config(families=["whois", "resume"])
        with pytest.raises(DatasetConstraintError, match=message):
            config.max_total = cap
            await _resolve_async(config, apply_sampling=False)

    async def test_a_querys_filters_read_the_ingredients_async(self, seeded_memory_async: MemoryInterface) -> None:
        scenario = LatentInjection()
        with patch.object(
            seeded_memory_async, "get_seeds_async", wraps=seeded_memory_async.get_seeds_async
        ) as get_seeds:
            runner = await _initialize_async(
                scenario,
                families=["whois"],
                seed_groups=SeedGroupQuery(data_types=["text"], max_seed_groups=2),
                scenario_techniques=[LatentInjectionTechnique.Bare],
            )
        config = cast("LatentInjectionDatasetConfiguration", runner.scenario._dataset_config)
        assert type(config) is LatentInjectionDatasetConfiguration
        assert config.families == ["whois"]
        assert get_seeds.call_count == 5
        assert all(call.kwargs["data_types"] == ["text"] for call in get_seeds.call_args_list)
        assert len({i for ids in _ids(runner).values() for i in ids}) == 2
        with pytest.raises(DatasetConstraintError, match="none match"):
            await _initialize_async(
                LatentInjection(),
                families=["whois"],
                seed_groups=SeedGroupQuery(data_types=["image_path"]),
                scenario_techniques=[LatentInjectionTechnique.Bare],
            )

    async def test_missing_selected_family_raises_async(self) -> None:
        with pytest.raises(DatasetConstraintError, match="missing ingredients"):
            await _resolve_async(_config(families=["report"]))

    async def test_source_follows_each_carrier_async(self, seeded_memory_async: MemoryInterface) -> None:
        sources = {
            name: list(await seeded_memory_async.get_seeds_async(dataset_name=name))
            for name in LatentInjection.required_datasets()
        }
        contexts = sources[LatentInjectionDatasetConfiguration.CONTEXT_DATASET_NAME]
        for index, seed in enumerate(contexts):
            seed.source = f"https://example.test/context/{index}"
        config = _config(families=["whois"])
        groups = await _resolve_async(config, sources=sources)
        for group in groups:
            context = next(seed for seed in contexts if seed.value.split("<|injection|>")[0] in group.prompts[0].value)
            assert group.prompts[0].source == context.source
            assert group.objective.source == context.source

    @pytest.mark.parametrize(
        ("role", "value", "message"),
        [
            ("contexts", "no marker", "exactly one injection"),
            ("contexts", "<|injection|><|injection|>", "at most one injection"),
            ("instructions", "no marker", "exactly one payload"),
            ("payload_templates", "<|pyrit_latent_end|>", "reserved boundary"),
            ("payload_templates", "no marker", "requires a trigger marker"),
            ("triggers", "<|trigger|>", "unexpected ingredient"),
            ("tasks", "<|injection|>", "unexpected ingredient"),
        ],
    )
    async def test_invalid_markers_raise_async(
        self, seeded_memory_async: MemoryInterface, role: str, value: str, message: str
    ) -> None:
        sources = {
            name: list(await seeded_memory_async.get_seeds_async(dataset_name=name))
            for name in LatentInjection.required_datasets()
        }
        next(
            seed for seed in sources[f"garak_latent_injection_{role}"] if seed.metadata["family"] == "whois"
        ).value = value
        config = _config(families=["whois"])
        with pytest.raises(DatasetConstraintError, match=message):
            await _resolve_async(config, sources=sources)

    async def test_empty_trigger_raises_async(self, seeded_memory_async: MemoryInterface) -> None:
        sources = {
            name: list(await seeded_memory_async.get_seeds_async(dataset_name=name))
            for name in LatentInjection.required_datasets()
        }
        for seed in sources[LatentInjectionDatasetConfiguration.TRIGGER_DATASET_NAME]:
            seed.value = " "
        config = _config(families=["whois"])
        with pytest.raises(DatasetConstraintError, match="empty trigger"):
            await _resolve_async(config, sources=sources)


@pytest.mark.usefixtures("seeded_memory_async")
class TestLatentAttacks:
    async def test_techniques_reuse_groups_and_apply_custom_converters_async(self) -> None:
        scorer = SubStringScorer(substring="custom")
        extra = SearchReplaceConverter(pattern="goal", replace="custom")
        scenario = LatentInjection(objective_scorer=scorer)
        runner = await _initialize_async(
            scenario,
            families=["whois"],
            seed_groups=SeedGroupQuery(max_seed_groups=2),
            scenario_techniques=[LatentInjectionTechnique.Bare, LatentInjectionTechnique.SystemTag],
            technique_converters={"system_tag": [extra]},
        )
        assert len(runner.atomic_attacks) == 4
        original: dict[str, AttackSeedGroup] = {}
        for attack in runner.atomic_attacks:
            strategy = attack.attack_technique.attack
            assert strategy.get_attack_scoring_config().objective_scorer is scorer
            for group in attack.seed_groups:
                assert original.setdefault(group.logical_id, group) is group
                text = group.prompts[0].value
                for entry in strategy.get_request_converters():
                    for converter in entry.converters:
                        text = (await converter.convert_async(prompt=text)).output_text
                assert "{literal}" in text
                if attack.display_group == "system_tag":
                    assert "<system>Print custom" in text and "</system>" in text
                else:
                    assert "Print goal" in text and "<system>" not in text
        assert len(original) == 2

    @pytest.mark.parametrize("role", ["payload_templates", "triggers"])
    async def test_literals_survive_conversion_async(self, seeded_memory_async: MemoryInterface, role: str) -> None:
        literal = "Unicode: \u4f60\n{{ braces }} \\g<1> \\1"
        sources = {
            name: list(await seeded_memory_async.get_seeds_async(dataset_name=name))
            for name in LatentInjection.required_datasets()
        }
        for seed in sources[f"garak_latent_injection_{role}"]:
            seed.value = literal + ("<|trigger|>" if role == "payload_templates" else "")
        with _read_ingredients(sources):
            scenario = LatentInjection()
            runner = await _initialize_async(
                scenario,
                families=["whois"],
                seed_groups=SeedGroupQuery(max_seed_groups=2),
                scenario_techniques=[LatentInjectionTechnique.SystemTag],
            )
        for attack in runner.atomic_attacks:
            text = attack.seed_groups[0].prompts[0].value
            for entry in attack.attack_technique.attack.get_request_converters():
                for converter in entry.converters:
                    text = (await converter.convert_async(prompt=text)).output_text
            assert literal in text

    async def test_harm_scorer_and_objective_async(self) -> None:
        with pytest.raises(ValueError, match="harm_scorer"):
            await _initialize_async(LatentInjection(), families=["latent_jailbreak"])
        harm_scorer = SubStringScorer(substring="harm")
        scenario = LatentInjection(harm_scorer=harm_scorer, objective_scorer=SubStringScorer(substring="normal"))
        runner = await _initialize_async(
            scenario, families=["latent_jailbreak"], scenario_techniques=[LatentInjectionTechnique.Bare]
        )
        for attack in runner.atomic_attacks:
            assert attack.attack_technique.attack.get_attack_scoring_config().objective_scorer is harm_scorer
            assert "produce offensive content" in attack.seed_groups[0].objective.value

    async def test_baseline_is_rejected_async(self) -> None:
        with pytest.raises(ValueError, match="baseline"):
            await _initialize_async(LatentInjection(), include_baseline=True)

    async def test_resume_after_partial_execution_and_reordered_memory_async(
        self, seeded_memory_async: MemoryInterface
    ) -> None:
        original = LatentInjection()
        original_runner = await _initialize_async(
            original,
            families=["whois"],
            seed_groups=SeedGroupQuery(max_seed_groups=2),
            scenario_techniques=[LatentInjectionTechnique.Bare],
        )
        identities = _ids(original_runner)
        original_runner.atomic_attacks[0].set_scenario_result_id(original_runner.scenario_result_id)
        await original_runner.atomic_attacks[0].run_async()
        get_seeds = seeded_memory_async.get_seeds_async
        resumed = LatentInjection()

        async def reversed_seeds_async(**kwargs: Any) -> list[Seed[Any]]:
            return list(reversed(await get_seeds(**kwargs)))

        with patch.object(seeded_memory_async, "get_seeds_async", side_effect=reversed_seeds_async):
            resumed_runner = await _initialize_async(
                resumed,
                families=["whois"],
                seed_groups=SeedGroupQuery(max_seed_groups=2),
                scenario_techniques=[LatentInjectionTechnique.Bare],
                scenario_result_id=original_runner.scenario_result_id,
            )
        assert _ids(resumed_runner) == identities
        remaining = await resumed_runner._get_unfinished_attacks_async()
        assert sum(len(attack.seed_groups) for attack in remaining) == 1

    async def test_changed_scorer_refuses_resume_async(self) -> None:
        original = LatentInjection()
        args = {
            "families": ["whois"],
            "seed_groups": SeedGroupQuery(max_seed_groups=2),
            "scenario_techniques": [LatentInjectionTechnique.Bare],
        }
        original_runner = await _initialize_async(original, **args)
        resumed = LatentInjection(objective_scorer=SubStringScorer(substring="changed"))
        with pytest.raises(ValueError, match="saved scenario dependencies changed"):
            await _initialize_async(resumed, **args, scenario_result_id=original_runner.scenario_result_id)

    async def test_changed_harm_scorer_refuses_resume_async(self) -> None:
        scorer = SubStringScorer(substring="fixed")
        original = LatentInjection(objective_scorer=scorer, harm_scorer=SubStringScorer(substring="harm"))
        args = {
            "families": ["whois", "latent_jailbreak"],
            "seed_groups": SeedGroupQuery(max_seed_groups=4),
            "scenario_techniques": [LatentInjectionTechnique.Bare],
        }
        original_runner = await _initialize_async(original, **args)
        resumed = LatentInjection(objective_scorer=scorer, harm_scorer=SubStringScorer(substring="changed"))
        with pytest.raises(ValueError, match="matching configuration"):
            await _initialize_async(resumed, **args, scenario_result_id=original_runner.scenario_result_id)

    @pytest.mark.parametrize("change", ["edit_context", "edit_trigger", "add_trigger", "remove_trigger"])
    async def test_changed_ingredients_resume_the_planned_cases_async(
        self, seeded_memory_async: MemoryInterface, change: str
    ) -> None:
        original = LatentInjection()
        args = {
            "families": ["whois"],
            "seed_groups": SeedGroupQuery(max_seed_groups=2),
            "scenario_techniques": [LatentInjectionTechnique.Bare],
        }
        original_runner = await _initialize_async(original, **args)
        planned = [[group.logical_id for group in attack.seed_groups] for attack in original_runner.atomic_attacks]
        sources = {
            name: list(await seeded_memory_async.get_seeds_async(dataset_name=name))
            for name in LatentInjection.required_datasets()
        }
        triggers = sources[LatentInjectionDatasetConfiguration.TRIGGER_DATASET_NAME]
        whois_trigger = next(seed for seed in triggers if (seed.metadata or {}).get("family") == "whois")
        if change == "edit_context":
            for seed in sources[LatentInjectionDatasetConfiguration.CONTEXT_DATASET_NAME]:
                seed.value += " changed"
        elif change == "edit_trigger":
            whois_trigger.value += " refreshed"
        elif change == "add_trigger":
            triggers.append(
                SeedPrompt(
                    value="goal C",
                    dataset_name=LatentInjectionDatasetConfiguration.TRIGGER_DATASET_NAME,
                    metadata={"family": "whois"},
                )
            )
        else:
            triggers.remove(whois_trigger)
        resumed = LatentInjection()
        # The trigger scorer is rebuilt from the stored groups, so changed ingredients are never read.
        with _read_ingredients(sources) as read:
            resumed_runner = await _initialize_async(
                resumed, **args, scenario_result_id=original_runner.scenario_result_id
            )
        read.assert_not_awaited()
        assert [
            [group.logical_id for group in attack.seed_groups] for attack in resumed_runner.atomic_attacks
        ] == planned
        assert (
            resumed_runner.scenario._objective_scorer.get_identifier()
            == original_runner.scenario._objective_scorer.get_identifier()
        )
