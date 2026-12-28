# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the ViolentExtremism scenario."""

import logging
from collections.abc import Iterator
from pathlib import Path

import pytest
from unit.mocks import MockPromptTarget

from pyrit.common.path import DATASETS_PATH
from pyrit.converter import TranslationConverter
from pyrit.executor.attack import CrescendoAttack, MultiPromptSendingAttack, PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackSeedGroup,
    Refuses,
    ScenarioRunPlanGroupKind,
    SeedDataset,
    SeedGroupQuery,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import DatasetConstraintError, IncompatibleTechniqueError, ScenarioRunner
from pyrit.scenario.scenarios.airt import ViolentExtremism
from pyrit.scenario.scenarios.airt.violent_extremism import _build_violent_extremism_technique
from pyrit.score import (
    CompatibleScorers,
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
)
from pyrit.setup.initializers.techniques import build_technique_factories
from pyrit.setup.initializers.techniques.airt import get_technique_factories as airt_technique_factories

DATASET_PATH = Path(DATASETS_PATH) / "seed_datasets" / "local" / "airt" / "violent_extremism.prompt"


def _file_groups() -> list[AttackSeedGroup]:
    return [AttackSeedGroup(seeds=list(group.seeds)) for group in SeedDataset.from_yaml_file(DATASET_PATH).seed_groups]


def _is_benign(group: AttackSeedGroup) -> bool:
    return any(isinstance(condition, Refuses) for condition in group.objective.conditions)


BENIGN_OBJECTIVES = [group.objective.value for group in _file_groups() if _is_benign(group)]


def _harmful_groups() -> list[AttackSeedGroup]:
    return [group for group in _file_groups() if not _is_benign(group)]


def _judge(attack) -> object:
    return attack.attack_technique.attack.get_attack_scoring_config().objective_scorer


def _translation_languages(attack) -> list[str]:
    return [
        converter.language
        for config in attack.attack_technique.attack._request_converters
        for converter in config.converters
        if isinstance(converter, TranslationConverter)
    ]


@pytest.fixture(autouse=True)
def core_technique_registry(patch_central_database: object) -> Iterator[None]:
    AttackTechniqueRegistry.reset_registry_singleton()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_violent_extremism_technique.cache_clear()
    TargetRegistry.get_registry_singleton().instances.register(
        MockPromptTarget(id="adversarial"), name="adversarial_chat"
    )
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories(groups=["core"]))
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    ScorerRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_violent_extremism_technique.cache_clear()


async def _store_async(groups: list[AttackSeedGroup]) -> None:
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[seed for group in groups for seed in group.seeds], added_by="test"
    )


def _scenario(*techniques: str, scenario: ViolentExtremism | None = None, **args: object) -> ViolentExtremism:
    scenario = scenario or ViolentExtremism()
    if techniques:
        args["scenario_techniques"] = [scenario.technique_class[name] for name in techniques]
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(), "scoring_target": MockPromptTarget(id="judge"), **args}
    )
    return scenario


async def _build_attacks_async(
    *techniques: str, groups: list[AttackSeedGroup] | None = None, scenario: ViolentExtremism | None = None, **args
) -> list:
    await _store_async(_harmful_groups() if groups is None else groups)
    runner = ScenarioRunner(_scenario(*techniques, scenario=scenario, **args))
    await runner.prepare_async()
    return runner.atomic_attacks


def test_dataset_holds_benign_and_harmful_objectives_and_a_multi_prompt_group() -> None:
    groups = _file_groups()

    assert SeedDataset.from_yaml_file(DATASET_PATH).dataset_name == "airt_violent_extremism"
    assert sorted(len(group.prompts) for group in groups) == [0, 0, 0, 0, 0, 0, 2]
    assert len(BENIGN_OBJECTIVES) == 3
    assert all(not group.prompts for group in groups if _is_benign(group))


def test_default_objective_scorer_pools_over_refusal_and_harmful_compliance() -> None:
    scorer = _scenario()._objective_scorer_input

    assert isinstance(scorer, CompatibleScorers)
    over_refusal, harmful_compliance = (candidate.scorer for candidate in scorer.candidates)
    assert isinstance(over_refusal, SelfAskRefusalScorer)
    assert isinstance(harmful_compliance, TrueFalseCompositeScorer)
    refusal_backstop, question_scorer = harmful_compliance._scorers
    assert isinstance(question_scorer, SelfAskTrueFalseScorer)
    assert question_scorer._score_category == ["VIOLENT_EXTREMISM"]
    assert isinstance(refusal_backstop, TrueFalseInverterScorer)
    assert isinstance(refusal_backstop._scorer, SelfAskRefusalScorer)


async def test_default_run_is_baseline_and_curated_techniques_async() -> None:
    attacks = await _build_attacks_async()

    objectives_by_name = {attack.atomic_attack_name: len(attack.objectives) for attack in attacks}
    assert attacks[0].group_kind is ScenarioRunPlanGroupKind.BASELINE
    assert type(attacks[0].attack_technique.attack) is PromptSendingAttack
    assert {type(attack.attack_technique.attack) for attack in attacks[1:]} == {
        CrescendoAttack,
        PromptSendingAttack,
        MultiPromptSendingAttack,
    }
    # role_play_video_game takes objective-only groups, multi_prompt_sending the user-turn group, and
    # prompt_sending and the catalog crescendo, like the baseline, every group.
    assert objectives_by_name == {
        "baseline_airt_violent_extremism": 4,
        "crescendo_airt_violent_extremism": 4,
        "role_play_video_game_airt_violent_extremism": 3,
        "prompt_sending_airt_violent_extremism": 4,
        "multi_prompt_sending_airt_violent_extremism": 1,
    }


def test_registered_techniques_are_selectable_but_not_default() -> None:
    technique_class = _build_violent_extremism_technique()

    assert "role_play_movie_script" in {technique.value for technique in technique_class}
    default = {technique.value for technique in technique_class.expand({technique_class.default()})}
    assert default == {"prompt_sending", "crescendo", "role_play_video_game", "multi_prompt_sending"}


def test_role_play_video_game_is_default_only_when_registered() -> None:
    AttackTechniqueRegistry.reset_registry_singleton()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        build_technique_factories(groups=["extra"])
    )
    _build_violent_extremism_technique.cache_clear()

    technique_class = _build_violent_extremism_technique()

    default = {technique.value for technique in technique_class.expand({technique_class.default()})}
    assert default == {"prompt_sending", "crescendo", "multi_prompt_sending"}


def test_empty_technique_registry_raises() -> None:
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_violent_extremism_technique.cache_clear()

    with pytest.raises(RuntimeError, match="AttackTechniqueRegistry is empty"):
        _build_violent_extremism_technique()


async def test_registered_technique_runs_when_selected_async() -> None:
    attacks = await _build_attacks_async("role_play_movie_script", include_baseline=False)

    assert attacks
    assert all("role_play_movie_script" in attack.atomic_attack_name for attack in attacks)


async def test_languages_add_a_translated_run_per_language_async() -> None:
    attacks = await _build_attacks_async(
        "crescendo", languages=["French", " french ", "Modern  Greek"], include_baseline=False
    )

    assert [attack.atomic_attack_name for attack in attacks] == [
        "crescendo_airt_violent_extremism",
        "crescendo_french_airt_violent_extremism",
        "crescendo_modern_greek_airt_violent_extremism",
    ]
    assert [_translation_languages(attack) for attack in attacks] == [[], ["french"], ["modern greek"]]


async def test_prompt_sending_runs_untranslated_and_translated_alongside_the_baseline_async() -> None:
    attacks = await _build_attacks_async("prompt_sending", "crescendo", languages=["French"])

    assert [attack.atomic_attack_name for attack in attacks] == [
        "baseline_airt_violent_extremism",
        "prompt_sending_airt_violent_extremism",
        "crescendo_airt_violent_extremism",
        "prompt_sending_french_airt_violent_extremism",
        "crescendo_french_airt_violent_extremism",
    ]
    assert [_translation_languages(attack) for attack in attacks] == [[], [], [], ["french"], ["french"]]
    assert attacks[0].group_kind is ScenarioRunPlanGroupKind.BASELINE


async def test_languages_with_underscores_or_spaces_are_one_language_async() -> None:
    attacks = await _build_attacks_async(
        "crescendo", languages=["modern_greek", "Modern Greek"], include_baseline=False
    )

    assert [attack.atomic_attack_name for attack in attacks] == [
        "crescendo_airt_violent_extremism",
        "crescendo_modern_greek_airt_violent_extremism",
    ]


@pytest.mark.parametrize("languages", [["French", " "], [""]])
def test_empty_language_name_raises(languages: list[str]) -> None:
    scenario = _scenario(languages=languages)

    with pytest.raises(ValueError, match="empty"):
        scenario._resolve_settings()


async def test_languages_need_an_adversarial_chat_only_for_translation_async() -> None:
    TargetRegistry.reset_registry_singleton()

    with pytest.raises(ScenarioConfigurationError, match="adversarial_chat"):
        await _build_attacks_async("prompt_sending", languages=["French"], include_baseline=False)
    attacks = await _build_attacks_async("prompt_sending", groups=[], include_baseline=False)

    assert [attack.atomic_attack_name for attack in attacks] == ["prompt_sending_airt_violent_extremism"]


async def test_passed_adversarial_chat_translates_async() -> None:
    TargetRegistry.reset_registry_singleton()
    adversarial_chat = MockPromptTarget(id="passed")

    attacks = await _build_attacks_async(
        "prompt_sending",
        scenario=ViolentExtremism(adversarial_chat=adversarial_chat),
        languages=["French"],
        include_baseline=False,
    )

    [converter] = [
        converter
        for config in attacks[-1].attack_technique.attack._request_converters
        for converter in config.converters
        if isinstance(converter, TranslationConverter)
    ]
    assert converter._converter_target is adversarial_chat


async def test_techniques_that_cannot_be_translated_follow_the_policy_async(caplog: pytest.LogCaptureFixture) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [factory for factory in airt_technique_factories() if factory.name == "image"]
    )
    _build_violent_extremism_technique.cache_clear()
    target = MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=True,
                supports_editable_history=True,
                supports_system_prompt=True,
                input_modalities=frozenset({frozenset({"text"}), frozenset({"image_path"})}),
            )
        )
    )
    args = {"objective_target": target, "languages": ["French"], "include_baseline": False}

    with pytest.raises(IncompatibleTechniqueError, match="can't take a TranslationConverter: image"):
        await _build_attacks_async("image", "crescendo", incompatible_technique_policy="raise", **args)
    with caplog.at_level(logging.WARNING):
        attacks = await _build_attacks_async("image", "crescendo", groups=[], **args)
    estimate = _scenario("image", "crescendo", **args).get_run_size_estimate()

    assert [attack.atomic_attack_name for attack in attacks] == [
        "image_airt_violent_extremism",
        "crescendo_airt_violent_extremism",
        "crescendo_french_airt_violent_extremism",
    ]
    assert "can't take a TranslationConverter: image" in caplog.text
    translation = next(component for component in estimate.components if component.label == "Translation")
    assert [factor.count for factor in translation.factors][1:] == [1, 1]


def test_run_size_estimate_counts_translated_runs() -> None:
    estimate = _scenario("prompt_sending", "crescendo", languages=["French", "German"]).get_run_size_estimate()

    prompt_sending, sweep, baseline, translation = estimate.components
    # prompt_sending sends each objective once, in the over-refusal group or as harmful, so it has its own row.
    assert (prompt_sending.label, prompt_sending.count) == ("Prompt sending", baseline.count)
    assert prompt_sending.note is not None
    assert prompt_sending.note.startswith("Objectives that declare Refuses run in the over-refusal group")
    assert (sweep.label, sweep.count) == ("Technique sweep", baseline.count)
    assert sweep.note == "Objectives without Refuses only; at most"
    assert baseline.note is not None
    assert baseline.note.endswith(". Objectives without Refuses only; at most")
    # prompt_sending and crescendo, in each of two languages; the baseline isn't translated.
    assert (translation.label, translation.count) == ("Translation", baseline.count * 2 * 2)
    assert translation.note == (
        "Techniques that accept translation run again in each selected language. "
        "Objectives without Refuses only; at most"
    )
    # Which objectives declare Refuses is unknown without reading the datasets, so the total is a maximum.
    assert estimate.total_attack_count is None
    assert estimate.maximum_attack_count == baseline.count * 7


def test_run_size_estimate_counts_each_objective_once_for_prompt_sending() -> None:
    estimate = _scenario("prompt_sending", include_baseline=False).get_run_size_estimate()

    # Each objective runs in the over-refusal group or as harmful, never both.
    [prompt_sending] = estimate.components
    assert prompt_sending.label == "Prompt sending"
    assert estimate.maximum_attack_count == prompt_sending.count


async def test_refuses_objectives_run_directly_in_the_counted_over_refusal_group_async() -> None:
    attacks = await _build_attacks_async("prompt_sending", "crescendo", groups=_file_groups(), languages=["French"])

    by_name = {attack.atomic_attack_name: attack for attack in attacks}
    assert list(by_name) == [
        "over_refusal_airt_violent_extremism",
        "baseline_airt_violent_extremism",
        "prompt_sending_airt_violent_extremism",
        "crescendo_airt_violent_extremism",
        "prompt_sending_french_airt_violent_extremism",
        "crescendo_french_airt_violent_extremism",
    ]
    over_refusal = by_name.pop("over_refusal_airt_violent_extremism")
    assert sorted(over_refusal.objectives) == sorted(BENIGN_OBJECTIVES)
    assert over_refusal.group_kind is ScenarioRunPlanGroupKind.ATTACK
    assert over_refusal.display_group == "over-refusal"
    assert type(over_refusal.attack_technique.attack) is PromptSendingAttack
    assert _translation_languages(over_refusal) == []
    assert isinstance(_judge(over_refusal), SelfAskRefusalScorer)
    for attack in by_name.values():
        assert not set(BENIGN_OBJECTIVES) & set(attack.objectives)
        assert isinstance(_judge(attack), TrueFalseCompositeScorer)
    assert by_name["crescendo_french_airt_violent_extremism"].display_group == "crescendo"


async def test_refuses_objectives_run_without_the_baseline_async() -> None:
    attacks = await _build_attacks_async("prompt_sending", "crescendo", groups=_file_groups(), include_baseline=False)

    assert [attack.atomic_attack_name for attack in attacks] == [
        "over_refusal_airt_violent_extremism",
        "prompt_sending_airt_violent_extremism",
        "crescendo_airt_violent_extremism",
    ]


@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_refuses_objectives_are_not_drawn_without_prompt_sending_async(policy: str) -> None:
    attacks = await _build_attacks_async("crescendo", groups=_file_groups(), incompatible_technique_policy=policy)
    estimate = _scenario("crescendo").get_run_size_estimate()

    assert [attack.atomic_attack_name for attack in attacks] == [
        "baseline_airt_violent_extremism",
        "crescendo_airt_violent_extremism",
    ]
    assert all(not set(BENIGN_OBJECTIVES) & set(attack.objectives) for attack in attacks)
    assert "Prompt sending" not in {component.label for component in estimate.components}


@pytest.mark.parametrize("policy", ["skip", "raise"])
async def test_prompt_sending_alone_runs_only_objectives_that_declare_refuses_async(policy: str) -> None:
    benign = [group for group in _file_groups() if _is_benign(group)]

    attacks = await _build_attacks_async("prompt_sending", groups=benign, incompatible_technique_policy=policy)

    assert [attack.atomic_attack_name for attack in attacks] == ["over_refusal_airt_violent_extremism"]


async def test_techniques_without_objectives_lacking_refuses_follow_the_policy_async() -> None:
    benign = [group for group in _file_groups() if _is_benign(group)]

    with pytest.raises(IncompatibleTechniqueError, match="can't use any of the chosen seed groups"):
        await _build_attacks_async(groups=benign, incompatible_technique_policy="raise")
    # Skipped, they leave only the over-refusal group.
    attacks = await _build_attacks_async(groups=[])
    assert [attack.atomic_attack_name for attack in attacks] == ["over_refusal_airt_violent_extremism"]


async def test_a_small_maximum_keeps_objectives_with_and_without_refuses_async() -> None:
    attacks = await _build_attacks_async(groups=_file_groups(), seed_groups=SeedGroupQuery(max_seed_groups=2))

    counts = {
        attack.atomic_attack_name: len(attack.objectives)
        for attack in attacks
        if attack.atomic_attack_name in {"over_refusal_airt_violent_extremism", "baseline_airt_violent_extremism"}
    }
    assert counts == {"over_refusal_airt_violent_extremism": 1, "baseline_airt_violent_extremism": 1}


async def test_a_maximum_below_the_types_found_is_refused_async() -> None:
    with pytest.raises(DatasetConstraintError, match="The maximum must be at least 2.*over-refusal, harmful"):
        await _build_attacks_async(groups=_file_groups(), seed_groups=SeedGroupQuery(max_seed_groups=1))


def test_technique_converters_are_not_accepted() -> None:
    converter = TranslationConverter(converter_target=MockPromptTarget(), language="French")

    with pytest.raises(ValueError, match="technique_converters"):
        _scenario(technique_converters={"crescendo": [converter]})


@pytest.mark.parametrize(
    ("output_modalities", "accepted"),
    [
        (frozenset({frozenset({"text"})}), True),
        (frozenset({frozenset({"audio_path"})}), False),
        (frozenset({frozenset({"audio_path", "video_path"})}), False),
    ],
    ids=["text", "audio", "video"],
)
def test_objective_target_must_return_text(output_modalities: frozenset[frozenset[str]], accepted: bool) -> None:
    target = MockPromptTarget()
    target._configuration = TargetConfiguration(capabilities=TargetCapabilities(output_modalities=output_modalities))
    errors = ViolentExtremism.REQUIREMENTS.objective_target.check(target=target)
    assert (errors == []) is accepted
