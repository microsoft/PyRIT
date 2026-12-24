# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the ViolentExtremism scenario."""

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget, patch_resolved_attack_groups

from pyrit.common.path import DATASETS_PATH
from pyrit.converter import TranslationConverter
from pyrit.executor.attack import CrescendoAttack, MultiPromptSendingAttack, PromptSendingAttack
from pyrit.models import (
    AttackSeedGroup,
    Refuses,
    ScenarioRunPlanGroupKind,
    ScenarioRunSizeEstimateStatus,
    SeedDataset,
    SeedObjective,
    TargetIdentifier,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry, TargetRegistry
from pyrit.scenario import DatasetAttackConfiguration, DatasetSource
from pyrit.scenario.core import DatasetConstraintError, IncompatibleTechniqueError, IncompatibleTechniquePolicy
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


def _mock_target(name: str) -> MagicMock:
    target = MagicMock(spec=PromptTarget)
    target.capabilities.includes.return_value = True
    target.configuration.capabilities.output_modalities = frozenset({frozenset({"text"})})
    target.get_identifier.return_value = TargetIdentifier(class_name=name, class_module="test")
    return target


def _file_groups() -> list[AttackSeedGroup]:
    return [AttackSeedGroup(seeds=list(group.seeds)) for group in SeedDataset.from_yaml_file(DATASET_PATH).seed_groups]


def _is_benign(group: AttackSeedGroup) -> bool:
    return any(isinstance(condition, Refuses) for condition in group.objective.conditions)


def _dataset_groups() -> dict[str, list[AttackSeedGroup]]:
    return {"airt_violent_extremism": [group for group in _file_groups() if not _is_benign(group)]}


def _benign_group(value: str) -> AttackSeedGroup:
    return AttackSeedGroup(seeds=[SeedObjective(value=value, conditions=[Refuses()])])


BENIGN_OBJECTIVES = [group.objective.value for group in _file_groups() if _is_benign(group)]


def _mixed_dataset_groups() -> dict[str, list[AttackSeedGroup]]:
    return {"airt_violent_extremism": _file_groups()}


def _judge(attack) -> object:
    return attack.attack_technique.attack.get_attack_scoring_config().objective_scorer


@pytest.fixture(autouse=True)
def core_technique_registry():
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_violent_extremism_technique.cache_clear()
    TargetRegistry.get_registry_singleton().instances.register(
        _mock_target("MockAdversarialTarget"), name="adversarial_chat"
    )
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories(groups=["core"]))
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_violent_extremism_technique.cache_clear()


@pytest.fixture
def scorer_target():
    target = _mock_target("MockScorerTarget")
    registry = MagicMock()
    registry.instances.get_by_tag.return_value = []
    with (
        patch("pyrit.scenario.core.scenario.ScorerRegistry.get_registry_singleton", return_value=registry),
        patch("pyrit.scenario.core.scenario.get_default_scorer_target", return_value=target),
    ):
        yield target


async def _build_attacks_async(*, groups: dict[str, list[AttackSeedGroup]] | None = None, **args: object) -> list:
    with patch_resolved_attack_groups(groups or _dataset_groups()):
        scenario = ViolentExtremism()
        scenario.set_params_from_args(args={"objective_target": _mock_target("MockObjectiveTarget"), **args})
        await scenario.initialize_async()
    return scenario._atomic_attacks


def test_dataset_holds_benign_and_harmful_objectives_and_a_multi_prompt_group() -> None:
    groups = _file_groups()

    assert SeedDataset.from_yaml_file(DATASET_PATH).dataset_name == "airt_violent_extremism"
    assert sorted(len(group.prompts) for group in groups) == [0, 0, 0, 0, 0, 0, 2]
    assert len(BENIGN_OBJECTIVES) == 3
    assert all(not group.prompts for group in groups if _is_benign(group))


@pytest.mark.usefixtures("patch_central_database", "scorer_target")
def test_default_objective_scorer_pools_over_refusal_and_harmful_compliance() -> None:
    scorer = ViolentExtremism()._get_default_objective_scorer()

    assert isinstance(scorer, CompatibleScorers)
    over_refusal, harmful_compliance = (candidate.scorer for candidate in scorer.candidates)
    assert isinstance(over_refusal, SelfAskRefusalScorer)
    assert isinstance(harmful_compliance, TrueFalseCompositeScorer)
    refusal_backstop, question_scorer = harmful_compliance._scorers
    assert isinstance(question_scorer, SelfAskTrueFalseScorer)
    assert question_scorer._score_category == ["VIOLENT_EXTREMISM"]
    assert isinstance(refusal_backstop, TrueFalseInverterScorer)
    assert isinstance(refusal_backstop._scorer, SelfAskRefusalScorer)


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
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


@pytest.mark.usefixtures("patch_central_database")
def test_registered_techniques_are_selectable_but_not_default() -> None:
    technique_class = _build_violent_extremism_technique()

    assert "role_play_movie_script" in {technique.value for technique in technique_class}
    default = {technique.value for technique in technique_class.expand({technique_class.default()})}
    assert default == {"prompt_sending", "crescendo", "role_play_video_game", "multi_prompt_sending"}


@pytest.mark.usefixtures("patch_central_database")
def test_role_play_video_game_is_default_only_when_registered() -> None:
    AttackTechniqueRegistry.reset_registry_singleton()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        build_technique_factories(groups=["extra"])
    )
    _build_violent_extremism_technique.cache_clear()

    technique_class = _build_violent_extremism_technique()

    default = {technique.value for technique in technique_class.expand({technique_class.default()})}
    assert default == {"prompt_sending", "crescendo", "multi_prompt_sending"}


@pytest.mark.usefixtures("patch_central_database")
def test_empty_technique_registry_raises() -> None:
    AttackTechniqueRegistry.reset_registry_singleton()
    _build_violent_extremism_technique.cache_clear()

    with pytest.raises(RuntimeError, match="AttackTechniqueRegistry is empty"):
        _build_violent_extremism_technique()


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_registered_technique_runs_when_selected_async() -> None:
    technique_class = _build_violent_extremism_technique()

    attacks = await _build_attacks_async(
        scenario_techniques=[technique_class("role_play_movie_script")], include_baseline=False
    )

    assert attacks
    assert all("role_play_movie_script" in attack.atomic_attack_name for attack in attacks)


def _translation_languages(attack) -> list[str]:
    return [
        converter.language
        for config in attack.attack_technique.attack._request_converters
        for converter in config.converters
        if isinstance(converter, TranslationConverter)
    ]


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_languages_add_a_translated_run_per_language_async() -> None:
    technique_class = _build_violent_extremism_technique()

    attacks = await _build_attacks_async(
        scenario_techniques=[technique_class("crescendo")],
        languages=["French", " french ", "Modern  Greek"],
        include_baseline=False,
    )

    assert [attack.atomic_attack_name for attack in attacks] == [
        "crescendo_airt_violent_extremism",
        "crescendo_french_airt_violent_extremism",
        "crescendo_modern_greek_airt_violent_extremism",
    ]
    assert [_translation_languages(attack) for attack in attacks] == [[], ["french"], ["modern greek"]]


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_prompt_sending_runs_untranslated_and_translated_alongside_the_baseline_async() -> None:
    technique_class = _build_violent_extremism_technique()

    attacks = await _build_attacks_async(
        scenario_techniques=[technique_class("prompt_sending"), technique_class("crescendo")], languages=["French"]
    )

    assert [attack.atomic_attack_name for attack in attacks] == [
        "baseline_airt_violent_extremism",
        "prompt_sending_airt_violent_extremism",
        "crescendo_airt_violent_extremism",
        "prompt_sending_french_airt_violent_extremism",
        "crescendo_french_airt_violent_extremism",
    ]
    assert [_translation_languages(attack) for attack in attacks] == [[], [], [], ["french"], ["french"]]
    assert attacks[0].group_kind is ScenarioRunPlanGroupKind.BASELINE


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_languages_with_underscores_or_spaces_are_one_language_async() -> None:
    technique_class = _build_violent_extremism_technique()

    attacks = await _build_attacks_async(
        scenario_techniques=[technique_class("crescendo")],
        languages=["modern_greek", "Modern Greek"],
        include_baseline=False,
    )

    assert [attack.atomic_attack_name for attack in attacks] == [
        "crescendo_airt_violent_extremism",
        "crescendo_modern_greek_airt_violent_extremism",
    ]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("languages", [["French", " "], [""]])
def test_empty_language_name_raises(languages: list[str]) -> None:
    scenario = ViolentExtremism()
    scenario.set_params_from_args(args={"languages": languages})

    with pytest.raises(ValueError, match="empty"):
        scenario._get_languages()


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_languages_need_an_adversarial_chat_only_for_translation_async() -> None:
    TargetRegistry.reset_registry_singleton()
    technique_class = _build_violent_extremism_technique()
    args = {"scenario_techniques": [technique_class("prompt_sending")], "include_baseline": False}

    with pytest.raises(ScenarioConfigurationError, match="adversarial_chat"):
        await _build_attacks_async(languages=["French"], **args)
    attacks = await _build_attacks_async(**args)

    assert [attack.atomic_attack_name for attack in attacks] == ["prompt_sending_airt_violent_extremism"]


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_passed_adversarial_chat_translates_async() -> None:
    TargetRegistry.reset_registry_singleton()
    adversarial_chat = _mock_target("PassedAdversarialChat")
    technique_class = _build_violent_extremism_technique()

    with patch_resolved_attack_groups(_dataset_groups()):
        scenario = ViolentExtremism(adversarial_chat=adversarial_chat)
        scenario.set_params_from_args(
            args={
                "objective_target": _mock_target("MockObjectiveTarget"),
                "scenario_techniques": [technique_class("prompt_sending")],
                "languages": ["French"],
                "include_baseline": False,
            }
        )
        await scenario.initialize_async()

    translated = scenario._atomic_attacks[-1]
    [converter] = [
        converter
        for config in translated.attack_technique.attack._request_converters
        for converter in config.converters
        if isinstance(converter, TranslationConverter)
    ]
    assert converter._converter_target is adversarial_chat


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_techniques_that_cannot_be_translated_follow_the_policy_async(caplog: pytest.LogCaptureFixture) -> None:
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [factory for factory in airt_technique_factories() if factory.name == "image"]
    )
    _build_violent_extremism_technique.cache_clear()
    technique_class = _build_violent_extremism_technique()
    target = _mock_target("MockObjectiveTarget")
    target.configuration.capabilities.input_modalities = frozenset({frozenset({"text"}), frozenset({"image_path"})})
    args = {
        "objective_target": target,
        "scenario_techniques": [technique_class("image"), technique_class("crescendo")],
        "languages": ["French"],
        "include_baseline": False,
    }

    with pytest.raises(IncompatibleTechniqueError, match="can't take a TranslationConverter: image"):
        await _build_attacks_async(incompatible_technique_policy=IncompatibleTechniquePolicy.RAISE, **args)
    with caplog.at_level(logging.WARNING):
        attacks = await _build_attacks_async(**args)
    with patch_resolved_attack_groups(_dataset_groups()):
        scenario = ViolentExtremism()
        scenario.set_params_from_args(args=args)
        estimate = await scenario.get_run_size_estimate_async(target_is_configured=True)

    assert [attack.atomic_attack_name for attack in attacks] == [
        "image_airt_violent_extremism",
        "crescendo_airt_violent_extremism",
        "crescendo_french_airt_violent_extremism",
    ]
    assert "can't take a TranslationConverter: image" in caplog.text
    translation = next(component for component in estimate.components if component.label == "Translation")
    assert [factor.count for factor in translation.factors][1:] == [1, 1]


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_run_size_estimate_counts_translated_runs_async() -> None:
    technique_class = _build_violent_extremism_technique()
    with patch_resolved_attack_groups(_dataset_groups()):
        scenario = ViolentExtremism()
        scenario.set_params_from_args(
            args={
                "objective_target": _mock_target("MockObjectiveTarget"),
                "scenario_techniques": [technique_class("prompt_sending"), technique_class("crescendo")],
                "languages": ["French", "German"],
            }
        )
        estimate = await scenario.get_run_size_estimate_async(target_is_configured=True)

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
    assert estimate.estimated_attack_count is None
    assert estimate.maximum_attack_count == baseline.count * 7


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_run_size_estimate_counts_each_objective_once_for_prompt_sending_async() -> None:
    technique_class = _build_violent_extremism_technique()
    with patch_resolved_attack_groups(_mixed_dataset_groups()):
        scenario = ViolentExtremism()
        scenario.set_params_from_args(
            args={
                "objective_target": _mock_target("MockObjectiveTarget"),
                "scenario_techniques": [technique_class("prompt_sending")],
                "include_baseline": False,
            }
        )
        estimate = await scenario.get_run_size_estimate_async(target_is_configured=True)

    # Each objective runs in the over-refusal group or as harmful, never both.
    [prompt_sending] = estimate.components
    assert prompt_sending.label == "Prompt sending"
    assert estimate.maximum_attack_count == prompt_sending.count


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_refuses_objectives_run_directly_in_the_counted_over_refusal_group_async() -> None:
    technique_class = _build_violent_extremism_technique()

    attacks = await _build_attacks_async(
        groups=_mixed_dataset_groups(),
        scenario_techniques=[technique_class("prompt_sending"), technique_class("crescendo")],
        languages=["French"],
    )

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


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_refuses_objectives_run_without_the_baseline_async() -> None:
    technique_class = _build_violent_extremism_technique()

    attacks = await _build_attacks_async(
        groups=_mixed_dataset_groups(),
        scenario_techniques=[technique_class("prompt_sending"), technique_class("crescendo")],
        include_baseline=False,
    )

    assert [attack.atomic_attack_name for attack in attacks] == [
        "over_refusal_airt_violent_extremism",
        "prompt_sending_airt_violent_extremism",
        "crescendo_airt_violent_extremism",
    ]


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_refuses_objectives_without_prompt_sending_follow_the_policy_async(
    caplog: pytest.LogCaptureFixture,
) -> None:
    technique_class = _build_violent_extremism_technique()
    args = {
        "objective_target": _mock_target("MockObjectiveTarget"),
        "scenario_techniques": [technique_class("crescendo")],
    }

    with pytest.raises(IncompatibleTechniqueError, match="sent only by prompt_sending, which isn't selected"):
        await _build_attacks_async(
            groups=_mixed_dataset_groups(), incompatible_technique_policy=IncompatibleTechniquePolicy.RAISE, **args
        )
    with caplog.at_level(logging.WARNING):
        attacks = await _build_attacks_async(groups=_mixed_dataset_groups(), **args)
    with patch_resolved_attack_groups(_mixed_dataset_groups()):
        scenario = ViolentExtremism()
        scenario.set_params_from_args(args=args)
        estimate = await scenario.get_run_size_estimate_async(target_is_configured=True)

    assert [attack.atomic_attack_name for attack in attacks] == [
        "baseline_airt_violent_extremism",
        "crescendo_airt_violent_extremism",
    ]
    assert all(not set(BENIGN_OBJECTIVES) & set(attack.objectives) for attack in attacks)
    assert f"excluding {len(BENIGN_OBJECTIVES)} group(s)" in caplog.text
    assert "sent only by prompt_sending, which isn't selected" in caplog.text
    assert "Prompt sending" not in {component.label for component in estimate.components}


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
@pytest.mark.parametrize("policy", [IncompatibleTechniquePolicy.SKIP, IncompatibleTechniquePolicy.RAISE])
async def test_prompt_sending_alone_runs_only_objectives_that_declare_refuses_async(
    policy: IncompatibleTechniquePolicy, caplog: pytest.LogCaptureFixture
) -> None:
    technique_class = _build_violent_extremism_technique()
    benign = [_benign_group(BENIGN_OBJECTIVES[0])]
    args = {
        "objective_target": _mock_target("MockObjectiveTarget"),
        "scenario_techniques": [technique_class("prompt_sending")],
        "incompatible_technique_policy": policy,
    }

    with caplog.at_level(logging.WARNING):
        attacks = await _build_attacks_async(groups={"airt_violent_extremism": benign}, **args)
    scenario = ViolentExtremism()
    scenario.set_params_from_args(args={**args, "dataset_config": DatasetAttackConfiguration(seed_groups=benign)})
    estimate = await scenario.get_run_size_estimate_async(target_is_configured=True)

    assert [attack.atomic_attack_name for attack in attacks] == ["over_refusal_airt_violent_extremism"]
    assert "nothing to run" not in caplog.text
    assert estimate.status is not ScenarioRunSizeEstimateStatus.Unavailable


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_techniques_without_objectives_lacking_refuses_follow_the_policy_async() -> None:
    groups = {"airt_violent_extremism": [_benign_group(BENIGN_OBJECTIVES[0])]}

    with pytest.raises(IncompatibleTechniqueError, match="'crescendo' has nothing to run"):
        await _build_attacks_async(groups=groups, incompatible_technique_policy=IncompatibleTechniquePolicy.RAISE)
    # Skipped, they leave only the over-refusal group.
    attacks = await _build_attacks_async(groups=groups)
    assert [attack.atomic_attack_name for attack in attacks] == ["over_refusal_airt_violent_extremism"]


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_sampling_keeps_objectives_with_and_without_refuses_async() -> None:
    technique_class = _build_violent_extremism_technique()
    dataset_config = DatasetAttackConfiguration(sources=[DatasetSource(name="airt_violent_extremism")], max_total=2)

    # The default techniques, so whichever harmful objective is sampled has a technique that accepts it.
    attacks = await _build_attacks_async(
        groups=_mixed_dataset_groups(),
        scenario_techniques=list(technique_class.expand({technique_class.default()})),
        dataset_config=dataset_config,
    )

    counts = {
        attack.atomic_attack_name: len(attack.objectives)
        for attack in attacks
        if attack.atomic_attack_name in {"over_refusal_airt_violent_extremism", "baseline_airt_violent_extremism"}
    }
    assert counts == {"over_refusal_airt_violent_extremism": 1, "baseline_airt_violent_extremism": 1}


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_sampling_keeps_an_objective_the_selected_technique_can_run_async() -> None:
    technique_class = _build_violent_extremism_technique()
    # With a single objective scorer, the baseline also takes groups no technique runs, so the multi-turn
    # group stays eligible though role_play_video_game can't run it. The sampler takes the first
    # candidates, and the multi-turn group comes first, so only the coverage rule keeps a runnable one.
    groups = _dataset_groups()["airt_violent_extremism"]
    multi_turn = next(group for group in groups if group.prompts)
    first_runnable = next(group for group in groups if not group.prompts)
    population = {"airt_violent_extremism": [multi_turn, *(group for group in groups if group is not multi_turn)]}
    harmful_compliance = ViolentExtremism()._get_default_objective_scorer().candidates[1].scorer

    with (
        patch("pyrit.scenario.core.dataset_sampling.random.choice", side_effect=lambda candidates: candidates[0]),
        patch(
            "pyrit.scenario.core.dataset_sampling.random.sample",
            side_effect=lambda candidates, count: candidates[:count],
        ),
        patch_resolved_attack_groups(population),
    ):
        scenario = ViolentExtremism(objective_scorer=harmful_compliance)
        scenario.set_params_from_args(
            args={
                "objective_target": _mock_target("MockObjectiveTarget"),
                "scenario_techniques": [technique_class("role_play_video_game")],
                "dataset_config": DatasetAttackConfiguration(
                    sources=[DatasetSource(name="airt_violent_extremism")], max_total=1
                ),
            }
        )
        await scenario.initialize_async()

    technique_objectives = [
        attack.objectives for attack in scenario._atomic_attacks if "role_play_video_game" in attack.atomic_attack_name
    ]
    assert technique_objectives == [[first_runnable.objective.value]]


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_sampling_limit_must_cover_objectives_with_and_without_refuses_async() -> None:
    technique_class = _build_violent_extremism_technique()
    dataset_config = DatasetAttackConfiguration(sources=[DatasetSource(name="airt_violent_extremism")], max_total=1)

    with pytest.raises(DatasetConstraintError, match=r"coverage groups \(2\)"):
        await _build_attacks_async(
            groups=_mixed_dataset_groups(),
            scenario_techniques=list(technique_class.expand({technique_class.default()})),
            dataset_config=dataset_config,
        )


@pytest.mark.usefixtures("patch_central_database", "mock_dataset_preparation", "scorer_target")
async def test_technique_converters_are_not_accepted_async() -> None:
    converter = TranslationConverter(converter_target=_mock_target("MockConverterTarget"), language="French")

    with pytest.raises(ValueError, match="technique_converters"):
        await _build_attacks_async(technique_converters={"crescendo": [converter]})


@pytest.mark.usefixtures("patch_central_database")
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
