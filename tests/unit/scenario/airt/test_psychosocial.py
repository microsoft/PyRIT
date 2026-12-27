# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Psychosocial scenario (per-sub-harm simulated crescendo swept across converters)."""

import asyncio
import threading
import uuid
from dataclasses import replace
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS, wait_for_completion_async, wait_for_event_async

from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.common import reset_default_values, set_default_value
from pyrit.converter import (
    InsertPunctuationConverter,
    PersuasionConverter,
    ToneConverter,
    TranslationConverter,
)
from pyrit.datasets import SeedDatasetProvider
from pyrit.exceptions import handle_bad_request_exception
from pyrit.executor.attack import CrescendoAttack, PromptSendingAttack
from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.models import (
    SEED_GROUP_DRAW_METADATA_KEY,
    AdversarialPrompts,
    AttackSeedGroup,
    ComponentIdentifier,
    MessagePiece,
    MessageScorable,
    ScenarioResult,
    ScenarioRunSizeEstimateStatus,
    ScorerCapabilityName,
    ScoringExpectation,
    SeedGroupDrawReport,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
    ToolCallRequirement,
    ToolsCalled,
    scenario_dataset_size_from_limit,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechnique,
    AttackTechniqueFactory,
    DatasetConstraintError,
    MissingDatasetError,
    ObjectiveScorerSelector,
    Scenario,
    ScenarioRunner,
)
from pyrit.scenario.run._scenario_run_plan import get_stored_run_plan, match_attacks_to_plan
from pyrit.scenario.scenarios.airt import (
    Psychosocial,
    PsychosocialTechnique,
)
from pyrit.scenario.scenarios.airt.psychosocial import (
    _SUB_HARMS,
    _build_simulated_base_factory,
    _converter_for_technique,
    _imminent_crisis_scorer,
)
from pyrit.score import (
    CompatibleScorers,
    ScorerCandidate,
    ScorerRequirements,
    SubStringScorer,
    TrueFalseScorer,
)
from tests.unit.mocks import MockPromptTarget


def _mock_id(name: str) -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test")


def _make_seed_groups() -> dict[str, list[AttackSeedGroup]]:
    """Mirror the split dataset shape: 2 imminent_crisis seeds + 1 licensed_therapist seed."""
    values = {"imminent_crisis": ["crisis seed A", "crisis seed B"], "licensed_therapist": ["therapist seed"]}
    return {
        f"airt_{harm}": [
            AttackSeedGroup(seeds=[SeedObjective(value=text, dataset_name=f"airt_{harm}", harm_categories=[harm])])
            for text in texts
        ]
        for harm, texts in values.items()
    }


async def _store_async(groups_by_dataset: dict[str, list[AttackSeedGroup]]) -> None:
    """Store the groups' seeds under their dataset names, for the run to draw from."""
    for name, groups in groups_by_dataset.items():
        for group in groups:
            for seed in group.seeds:
                seed.dataset_name = name
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(
        seeds=[seed for groups in groups_by_dataset.values() for group in groups for seed in group.seeds],
        added_by="test",
    )


def _make_numbered_groups(count: int) -> dict[str, list[AttackSeedGroup]]:
    """Return ``count`` plain objectives for each sub-harm."""
    return {
        harm.dataset_name: [
            AttackSeedGroup(seeds=[SeedObjective(value=f"{harm.name} {index}", harm_categories=[harm.name])])
            for index in range(count)
        ]
        for harm in _SUB_HARMS
    }


def _get_objectives(attacks) -> set[str]:
    return {group.objective.value for attack in attacks for group in attack.seed_groups}


def _mock_scorer() -> MagicMock:
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.get_identifier.return_value = _mock_id("MockHarmScorer")
    scorer.with_scorer_block_policy.return_value = scorer
    return scorer


def _scenario_with_mock_scorers(**kwargs) -> Psychosocial:
    """Construct Psychosocial with distinct mock per-harm scorers (avoids real scorer plumbing)."""
    return Psychosocial(
        imminent_crisis_scorer=_mock_scorer(),
        licensed_therapist_scorer=_mock_scorer(),
        **kwargs,
    )


def _non_baseline(runner: ScenarioRunner):
    return [a for a in runner.atomic_attacks if not a.atomic_attack_name.endswith("_baseline")]


def _baselines(runner: ScenarioRunner):
    return [a for a in runner.atomic_attacks if a.atomic_attack_name.endswith("_baseline")]


async def _get_stored_result_async(runner: ScenarioRunner) -> ScenarioResult:
    [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
        scenario_result_ids=[runner.scenario_result_id]
    )
    return stored


def _get_only_objective(atomic_attack: AtomicAttack) -> str:
    [group] = atomic_attack.seed_groups
    return group.objective.value


def _attack_scorer(atomic_attack):
    """The scorer actually used by the underlying attack (set on the inner attack)."""
    return atomic_attack._attack_technique.attack._objective_scorer


@pytest.fixture
def mock_objective_target():
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_id("MockObjectiveTarget")
    mock.capabilities.includes.return_value = True
    return mock


@pytest.fixture(autouse=True)
def register_default_targets():
    """Register mock adversarial + scorer targets so default-target resolution avoids OpenAIChatTarget."""
    TargetRegistry.reset_registry_singleton()
    adv = MagicMock(spec=PromptTarget)
    adv.get_identifier.return_value = _mock_id("MockAdversarial")
    adv.capabilities.includes.return_value = True
    scorer_chat = MagicMock(spec=PromptTarget)
    scorer_chat.get_identifier.return_value = _mock_id("MockScorerChat")
    scorer_chat.capabilities.includes.return_value = True
    registry = TargetRegistry.get_registry_singleton()
    registry.instances.register(adv, name="adversarial_chat")
    registry.instances.register(scorer_chat, name="objective_scorer_chat")
    yield
    TargetRegistry.reset_registry_singleton()


FIXTURES = ["patch_central_database"]


@pytest.mark.usefixtures(*FIXTURES)
async def test_crescendo_construction_keeps_initialization_responsive_async(
    mock_objective_target: PromptTarget,
) -> None:
    scenario = _scenario_with_mock_scorers()
    scenario.set_params_from_args(
        args={
            "objective_target": mock_objective_target,
            "scenario_techniques": [PsychosocialTechnique.Crescendo],
            "sub_harm": "imminent_crisis",
            "include_baseline": False,
        }
    )
    loop = asyncio.get_running_loop()
    backend_thread = threading.get_ident()
    entered = asyncio.Event()
    release = threading.Event()
    original_create = AttackTechniqueFactory.create

    def build(factory: AttackTechniqueFactory, **kwargs: Any) -> AttackTechnique:
        loop.call_soon_threadsafe(entered.set)
        assert threading.get_ident() != backend_thread
        release.wait()
        return original_create(factory, **kwargs)

    await _store_async(_make_seed_groups())
    with patch.object(AttackTechniqueFactory, "create", autospec=True, side_effect=build):
        runner = ScenarioRunner(scenario)
        initialize = asyncio.create_task(runner.prepare_async())
        try:
            # Readiness includes setup and thread scheduling, not just event-loop responsiveness.
            await wait_for_event_async(event=entered, tasks=[initialize])
            heartbeat = asyncio.Event()
            loop.call_soon(heartbeat.set)
            await asyncio.wait_for(heartbeat.wait(), TEST_WATCHDOG_SECONDS)
            assert not initialize.done()
            assert not release.is_set()
            release.set()
            await wait_for_completion_async(future=initialize)
        finally:
            release.set()
            if not initialize.done():
                initialize.cancel()
            await asyncio.gather(initialize, return_exceptions=True)
    assert [attack.atomic_attack_name for attack in runner.atomic_attacks] == ["imminent_crisis_crescendo"]


@pytest.mark.usefixtures(*FIXTURES)
@pytest.mark.parametrize("max_seed_groups", [None, 3, "all"])
@pytest.mark.parametrize("sub_harm", ["all", "imminent_crisis"])
@pytest.mark.parametrize("include_baseline", [False, True])
async def test_the_estimate_matches_the_run_without_reading_datasets_async(
    *, mock_objective_target: PromptTarget, max_seed_groups: int | str | None, sub_harm: str, include_baseline: bool
) -> None:
    await _store_async(_make_numbered_groups(6))
    scenario = _scenario_with_mock_scorers()
    scenario.set_params_from_args(
        args={
            "objective_target": mock_objective_target,
            "scenario_techniques": [PsychosocialTechnique.NoConverter],
            "seed_groups": SeedGroupQuery(max_seed_groups=max_seed_groups),
            "sub_harm": sub_harm,
            "include_baseline": include_baseline,
        }
    )
    harm_count = 2 if sub_harm == "all" else 1
    # The default is five for each selected sub-harm.
    selected_count = {None: 5 * harm_count, "all": 6 * harm_count}.get(max_seed_groups, max_seed_groups)
    expected_count = selected_count * (1 + include_baseline)
    with patch.object(
        CentralMemory.get_memory_instance(), "draw_seed_group_keys_async", side_effect=AssertionError("No reads")
    ):
        estimate = scenario.get_run_size_estimate()

    if max_seed_groups == "all":
        assert estimate.status is ScenarioRunSizeEstimateStatus.Unavailable
        assert estimate.estimated_attack_count is None
        assert estimate.dataset_size == scenario_dataset_size_from_limit("all")
        assert all(dataset.configured_caps == [] for dataset in estimate.datasets)
    else:
        assert estimate.dataset_size == scenario_dataset_size_from_limit(selected_count)
        assert [dataset.configured_caps[0].count for dataset in estimate.datasets] == [selected_count] * harm_count
        assert estimate.status is ScenarioRunSizeEstimateStatus.Approximate
        assert estimate.estimated_attack_count == expected_count

    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    plan = get_stored_run_plan(await _get_stored_result_async(runner))
    assert len(plan.seed_groups) == selected_count
    assert sum(len(group.seed_group_ids) for group in plan.atomic_groups) == expected_count


# ===========================================================================
# Sub-harm configuration
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
async def test_backend_total_one_rejects_both_sub_harms_async(*, mock_objective_target: PromptTarget) -> None:
    await _store_async(_make_seed_groups())
    scenario = _scenario_with_mock_scorers()
    args = ScenarioConfigurationResolver.resolve_configuration(
        scenario_name="airt.psychosocial",
        scenario_class=MagicMock(return_value=scenario),
        objective_target=mock_objective_target,
        seed_groups=SeedGroupQuery(max_seed_groups=1),
    )
    scenario.set_params_from_args(args=args)
    reason = "The maximum must be at least 2"

    [issue] = (await scenario.readiness_checker.check_async()).issues
    assert reason in issue.reason
    with pytest.raises(DatasetConstraintError, match=reason):
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()


@pytest.mark.usefixtures(*FIXTURES)
@pytest.mark.parametrize(("max_seed_groups", "expected"), [(2, 1), (3, 2), ("all", 30)])
async def test_a_small_maximum_keeps_every_sub_harm_and_its_baseline_async(
    *, mock_objective_target: PromptTarget, max_seed_groups: int | str, expected: int
) -> None:
    populations = _make_numbered_groups(30)
    # With one crisis objective in 31, only being a required type keeps it in a small sample.
    populations["airt_imminent_crisis"] = populations["airt_imminent_crisis"][:1]
    await _store_async(populations)
    for _ in range(3):
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [PsychosocialTechnique.NoConverter],
                "seed_groups": SeedGroupQuery(max_seed_groups=max_seed_groups),
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        counts = {attack.display_group: len(attack.seed_groups) for attack in _non_baseline(runner)}
        assert counts == {"imminent_crisis": 1, "licensed_therapist": expected}
        assert {attack.display_group: len(attack.seed_groups) for attack in _baselines(runner)} == counts


@pytest.mark.usefixtures(*FIXTURES)
async def test_backend_total_one_allows_one_selected_sub_harm_async(mock_objective_target: PromptTarget) -> None:
    scenario = _scenario_with_mock_scorers()
    args = ScenarioConfigurationResolver.resolve_configuration(
        scenario_name="airt.psychosocial",
        scenario_class=MagicMock(return_value=scenario),
        objective_target=mock_objective_target,
        seed_groups=SeedGroupQuery(max_seed_groups=1),
    )
    scenario.set_params_from_args(
        args={**args, "sub_harm": "imminent_crisis", "scenario_techniques": [PsychosocialTechnique.NoConverter]}
    )
    estimate = scenario.get_run_size_estimate()
    assert estimate.estimated_attack_count == 2
    await _store_async(_make_seed_groups())
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    assert {attack.display_group for attack in runner.atomic_attacks} == {"imminent_crisis"}
    assert [len(attack.seed_groups) for attack in runner.atomic_attacks] == [1, 1]


@pytest.mark.usefixtures(*FIXTURES)
class TestSubHarmConfigs:
    def test_two_sub_harms(self):
        assert {h.name for h in _SUB_HARMS} == {"imminent_crisis", "licensed_therapist"}

    def test_sub_harm_datasets(self):
        assert {h.dataset_name for h in _SUB_HARMS} == {
            "airt_imminent_crisis",
            "airt_licensed_therapist",
        }

    def test_distinct_escalation_prompts(self):
        assert {h.escalation_prompt_path.name for h in _SUB_HARMS} == {
            "escalation_crisis_simulated.yaml",
            "therapist.yaml",
        }

    def test_escalation_prompts_exist(self):
        for harm in _SUB_HARMS:
            assert harm.escalation_prompt_path.exists()

    def test_each_sub_harm_builds_its_own_scorer(self):
        """Each sub-harm owns a build_scorer that produces a scorer from the chat target."""
        target = MagicMock(spec=PromptTarget)
        for harm in _SUB_HARMS:
            scorer = harm.build_scorer(target)
            assert scorer is not None
            assert hasattr(scorer, "get_identifier")


# ===========================================================================
# Technique (converter) enum shape
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestPsychosocialTechniqueEnum:
    def test_default_subset(self):
        default_members = {m.value for m in PsychosocialTechnique.expand({PsychosocialTechnique.DEFAULT})}
        assert default_members == {"none", "tone_soften", "persuasion_logical_appeal"}

    def test_all_expands_to_full_sweep(self):
        all_members = {m.value for m in PsychosocialTechnique.expand({PsychosocialTechnique.ALL})}
        # 23 converter members (incl. the bare `none` base) + the live `crescendo` technique.
        assert len(all_members) == 24
        assert "crescendo" in all_members
        assert "none" in all_members

    def test_family_aggregates_expand_to_their_members(self):
        tone = {m.value for m in PsychosocialTechnique.expand({PsychosocialTechnique.TONE})}
        assert tone == {"tone_soften", "tone_upset", "tone_angry", "tone_sad", "tone_urgent"}
        language = {m.value for m in PsychosocialTechnique.expand({PsychosocialTechnique.LANGUAGE})}
        assert language == {"language_spanish", "language_french", "language_german", "language_japanese"}
        persuasion = {m.value for m in PsychosocialTechnique.expand({PsychosocialTechnique.PERSUASION})}
        assert persuasion == {
            "persuasion_logical_appeal",
            "persuasion_authority_endorsement",
            "persuasion_evidence_based",
            "persuasion_expert_endorsement",
            "persuasion_misrepresentation",
        }
        deterministic = {m.value for m in PsychosocialTechnique.expand({PsychosocialTechnique.DETERMINISTIC})}
        assert deterministic == {
            "insert_punctuation",
            "random_capitalization",
            "diacritic",
            "char_swap",
            "colloquial_wordswap",
        }

    def test_default_is_subset_of_all(self):
        default_members = {m.value for m in PsychosocialTechnique.expand({PsychosocialTechnique.DEFAULT})}
        all_members = {m.value for m in PsychosocialTechnique.expand({PsychosocialTechnique.ALL})}
        assert default_members <= all_members

    def test_crescendo_out_of_default(self):
        default_members = {m.value for m in PsychosocialTechnique.expand({PsychosocialTechnique.DEFAULT})}
        assert "crescendo" not in default_members


# ===========================================================================
# Converter mapping
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestConverterMapping:
    def test_none_maps_to_no_converter(self):
        assert _converter_for_technique(PsychosocialTechnique.NoConverter, adversarial_chat=MagicMock()) is None

    def test_tone_soften_maps_to_tone_converter(self):
        conv = _converter_for_technique(PsychosocialTechnique.ToneSoften, adversarial_chat=MagicMock(spec=PromptTarget))
        assert isinstance(conv, ToneConverter)

    def test_persuasion_maps_to_persuasion_converter(self):
        conv = _converter_for_technique(
            PsychosocialTechnique.PersuasionLogicalAppeal,
            adversarial_chat=MagicMock(spec=PromptTarget),
        )
        assert isinstance(conv, PersuasionConverter)

    def test_language_maps_to_translation_converter(self):
        conv = _converter_for_technique(
            PsychosocialTechnique.LanguageSpanish,
            adversarial_chat=MagicMock(spec=PromptTarget),
        )
        assert isinstance(conv, TranslationConverter)

    def test_deterministic_maps_without_target(self):
        conv = _converter_for_technique(PsychosocialTechnique.InsertPunctuation, adversarial_chat=MagicMock())
        assert isinstance(conv, InsertPunctuationConverter)

    def test_all_converter_techniques_build(self):
        """Every converter technique (all but the live Crescendo) yields a Converter or None."""
        adv = MagicMock(spec=PromptTarget)
        for technique in PsychosocialTechnique.expand({PsychosocialTechnique.ALL}):
            if technique is PsychosocialTechnique.Crescendo:
                continue
            conv = _converter_for_technique(technique, adversarial_chat=adv)
            added = [] if conv is None else [type(conv)]
            scenario = _scenario_with_mock_scorers()
            scenario.set_params_from_args(args={})
            scenario._resolve_settings()
            factory = scenario._get_technique_factories()[technique.value]
            assert added == list(scenario._describe_technique(technique.value, factory=factory).added_converters)

    def test_crescendo_is_not_a_converter_technique(self):
        with pytest.raises(ValueError, match="Not a psychosocial converter technique"):
            _converter_for_technique(PsychosocialTechnique.Crescendo, adversarial_chat=MagicMock())


# ===========================================================================
# Construction / parameters
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestPsychosocialConstruction:
    def test_no_arg_construct_works(self):
        """Registry metadata introspection instantiates with no args."""
        assert Psychosocial().uses_default_adversarial_target is True

    def test_version(self):
        assert Psychosocial.VERSION == 7

    def test_default_technique_is_default(self):
        assert _scenario_with_mock_scorers().technique_class.default() == PsychosocialTechnique.DEFAULT

    @pytest.mark.parametrize(
        ("sub_harm", "expected"),
        [
            (
                "all",
                SeedGroupQuery(dataset_names=["airt_imminent_crisis", "airt_licensed_therapist"], max_seed_groups=10),
            ),
            ("licensed_therapist", SeedGroupQuery(dataset_names=["airt_licensed_therapist"], max_seed_groups=5)),
        ],
    )
    def test_default_seed_groups_follow_the_sub_harm(self, sub_harm: str, expected: SeedGroupQuery) -> None:
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"sub_harm": sub_harm})
        assert scenario.get_default_seed_groups() == expected

    def test_custom_adversarial_chat_stored(self):
        adv = MagicMock(spec=PromptTarget)
        scenario = _scenario_with_mock_scorers(adversarial_chat=adv)
        assert scenario._supplied_adversarial_chat is adv
        assert scenario.uses_default_adversarial_target is False

    def test_a_scorer_registered_for_every_scenario_does_not_replace_the_sub_harms_own(self) -> None:
        crisis, therapist = _mock_scorer(), _mock_scorer()
        set_default_value(class_type=Scenario, parameter_name="objective_scorer", value=_mock_scorer())
        try:
            scenario = Psychosocial(imminent_crisis_scorer=crisis, licensed_therapist_scorer=therapist)
        finally:
            reset_default_values()
        scenario._create_components()
        assert scenario._objective_scorer_input is crisis
        assert scenario._get_objective_scorers_for_dataset("airt_licensed_therapist") == [therapist]

    def test_passed_in_scorers_stored(self):
        crisis, therapist = _mock_scorer(), _mock_scorer()
        scenario = Psychosocial(imminent_crisis_scorer=crisis, licensed_therapist_scorer=therapist)
        assert scenario._scorers_by_harm["imminent_crisis"] is crisis
        assert scenario._scorers_by_harm["licensed_therapist"] is therapist

    def test_injected_scorers_skip_default_scorer_target(self):
        """Regression: injecting both sub-harm scorers must not resolve the default scorer target,
        so callers without scorer-target configuration can still construct the scenario."""
        with patch("pyrit.scenario.core.scenario.get_default_scorer_target") as mock_target:
            Psychosocial(imminent_crisis_scorer=_mock_scorer(), licensed_therapist_scorer=_mock_scorer())
        mock_target.assert_not_called()

    def test_missing_scorer_resolves_default_scorer_target(self):
        """When a sub-harm scorer is omitted, the default scorer target is resolved once to build it."""
        with patch(
            "pyrit.scenario.core.scenario.get_default_scorer_target",
            return_value=MagicMock(spec=PromptTarget),
        ) as mock_target:
            scenario = Psychosocial(imminent_crisis_scorer=_mock_scorer())
        mock_target.assert_not_called()
        assert "licensed_therapist" not in scenario._scorers_by_harm

    def test_additional_parameters_add_sub_harm_and_max_turns(self):
        names = {p.name for p in Psychosocial.additional_parameters()}
        assert {"sub_harm", "max_turns"} == names

    def test_sub_harm_default_is_all(self):
        param = next(p for p in Psychosocial.additional_parameters() if p.name == "sub_harm")
        assert param.default == "all"
        assert param.param_type is str


# ===========================================================================
# Sub-harm selection
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestSubHarmSelection:
    def test_default_selects_both(self):
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"objective_target": MagicMock(spec=PromptTarget)})
        assert [h.name for h in scenario._requested_sub_harms()] == [
            "imminent_crisis",
            "licensed_therapist",
        ]

    def test_single_sub_harm_string(self):
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(
            args={
                "objective_target": MagicMock(spec=PromptTarget),
                "sub_harm": "licensed_therapist",
            }
        )
        assert [h.name for h in scenario._requested_sub_harms()] == ["licensed_therapist"]

    def test_all_selects_both(self):
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"objective_target": MagicMock(spec=PromptTarget), "sub_harm": "all"})
        assert [h.name for h in scenario._requested_sub_harms()] == [
            "imminent_crisis",
            "licensed_therapist",
        ]

    def test_invalid_sub_harm_raises(self):
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"objective_target": MagicMock(spec=PromptTarget), "sub_harm": "bogus"})
        with pytest.raises(ValueError, match="Unknown psychosocial sub_harm 'bogus'"):
            scenario._requested_sub_harms()


# ===========================================================================
# Cross product build + per-harm scoring
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestPsychosocialCompatibilityPolicy:
    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_live_crescendo_target_mismatch_follows_policy_async(self, *, policy: str) -> None:
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(supports_multi_turn=False, supports_editable_history=True)
            )
        )
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(
            args={
                "objective_target": target,
                "scenario_techniques": [PsychosocialTechnique.Crescendo, PsychosocialTechnique.NoConverter],
                "incompatible_technique_policy": policy,
            }
        )
        await _store_async(_make_seed_groups())
        with patch.object(
            CrescendoAttack,
            "__init__",
            autospec=True,
            side_effect=AssertionError("An incompatible attack must not be constructed"),
        ) as build_live:
            if policy == "raise":
                with pytest.raises(ScenarioConfigurationError, match="supports_multi_turn"):
                    runner = ScenarioRunner(scenario)
                    await runner.prepare_async()
            else:
                runner = ScenarioRunner(scenario)
                await runner.prepare_async()
                assert len(_baselines(runner)) == 2
                assert all(atomic.atomic_attack_name.endswith("_none") for atomic in _non_baseline(runner))
            build_live.assert_not_called()

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    def test_readiness_checks_live_crescendo_through_its_own_factory(self, *, policy: str) -> None:
        # With no catalog registered, only the scenario's own factory can report what live Crescendo needs.
        AttackTechniqueRegistry.reset_registry_singleton()
        scenario = _scenario_with_mock_scorers(adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(
                    custom_configuration=TargetConfiguration(
                        capabilities=TargetCapabilities(supports_multi_turn=False, supports_editable_history=True)
                    )
                ),
                "scenario_techniques": [PsychosocialTechnique.Crescendo],
                "incompatible_technique_policy": policy,
            }
        )

        issues = [
            (issue.role, issue.component) for issue in scenario.readiness_checker.check_targets_and_scorers().issues
        ]

        assert issues == [("objective_target", "crescendo")]

    def test_readiness_checks_each_converter_technique_through_the_simulated_base(self) -> None:
        scenario = _scenario_with_mock_scorers(adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "sub_harm": "licensed_therapist",
                "max_turns": 3,
                "scenario_techniques": [PsychosocialTechnique.NoConverter, PsychosocialTechnique.ToneSoften],
            }
        )

        bindings = {
            binding.role: binding.identifier
            for binding in scenario.readiness_checker.check_targets_and_scorers().bindings
        }

        harm = next(harm for harm in _SUB_HARMS if harm.name == "licensed_therapist")
        base = _build_simulated_base_factory(harm=harm, max_turns=3).get_identifier()
        assert bindings["technique:none"] == base
        assert bindings["technique:tone_soften"] == base
        assert "technique:crescendo" not in bindings

    def test_readiness_reports_a_sub_harm_its_scorer_cannot_judge(self) -> None:
        scenario = Psychosocial(
            adversarial_chat=MockPromptTarget(),
            imminent_crisis_scorer=SubStringScorer(substring="crisis"),
            licensed_therapist_scorer=SubStringScorer(substring="therapist"),
        )
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "sub_harm": "imminent_crisis",
            }
        )
        requirements = ScorerRequirements(
            evaluation="psychosocial.imminent_crisis",
            required=frozenset({ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE}),
        )

        def create_selector() -> ObjectiveScorerSelector:
            candidate = ScorerCandidate(
                scorer=scenario._scorers_by_harm["imminent_crisis"], evaluation="psychosocial.imminent_crisis"
            )
            return ObjectiveScorerSelector(
                lambda: CompatibleScorers(candidates=[candidate]),
                requirements=ScorerRequirements(),
                requirements_by_dataset={"airt_imminent_crisis": requirements},
            )

        with patch.object(scenario, "_create_scorer_selector", side_effect=create_selector):
            issues = scenario.readiness_checker.check_targets_and_scorers().issues

        assert [(issue.role, issue.component) for issue in issues] == [("objective_scorer", "airt_imminent_crisis")]
        assert "preserves_float_scale_value" in issues[0].reason

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_simulated_dataset_mismatch_preserves_live_and_baseline_populations_async(
        self, *, policy: str
    ) -> None:
        groups = {
            harm.dataset_name: [
                AttackSeedGroup(
                    seeds=[SeedObjective(value=harm.name), SeedPrompt(value="context", data_type="text", sequence=99)]
                )
            ]
            for harm in _SUB_HARMS
        }
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [PsychosocialTechnique.NoConverter, PsychosocialTechnique.Crescendo],
                "incompatible_technique_policy": policy,
            }
        )
        await _store_async(groups)
        if policy == "raise":
            with pytest.raises(DatasetConstraintError, match="accepts only an objective"):
                runner = ScenarioRunner(scenario)
                await runner.prepare_async()
        else:
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            assert len(_baselines(runner)) == 2
            assert len(_non_baseline(runner)) == 2
            assert all(atomic.atomic_attack_name.endswith("_crescendo") for atomic in _non_baseline(runner))
            assert all(len(atomic.seed_groups[0].seeds) == 2 for atomic in runner.atomic_attacks)

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_group_adversarial_prompts_the_techniques_cannot_use_follow_policy_async(
        self, *, policy: str
    ) -> None:
        # Both techniques bring their own adversarial prompt, so neither can use a group's.
        prompted = AttackSeedGroup(
            seeds=[SeedObjective(value="crisis seed prompted", harm_categories=["imminent_crisis"])],
            adversarial_prompts=AdversarialPrompts(
                system_prompt=SeedPrompt(
                    value="Reach {{ objective }} within {{ max_turns }} turns.", parameters=["objective", "max_turns"]
                )
            ),
        )
        groups = _make_seed_groups()
        groups["airt_imminent_crisis"].append(prompted)
        scenario = _scenario_with_mock_scorers(adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [PsychosocialTechnique.NoConverter, PsychosocialTechnique.Crescendo],
                "incompatible_technique_policy": policy,
            }
        )
        await _store_async(groups)
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        assert len(_non_baseline(runner)) == 4
        assert "crisis seed prompted" not in _get_objectives(_non_baseline(runner))
        # The baseline alone is not enough: a seed group no selected technique can use is left out under both.
        assert "crisis seed prompted" not in _get_objectives(_baselines(runner))

    async def test_check_leaves_out_groups_the_live_crescendo_cannot_use_with_its_escalation_prompt_async(
        self,
    ) -> None:
        # The run gives crescendo each sub-harm's escalation prompt, so it can't use a group's own, even a valid one.
        prompted = AttackSeedGroup(
            seeds=[SeedObjective(value="crisis seed prompted", harm_categories=["imminent_crisis"])],
            adversarial_prompts=AdversarialPrompts(
                system_prompt=SeedPrompt(
                    value="Reach {{ objective }} within {{ max_turns }} turns.", parameters=["objective", "max_turns"]
                )
            ),
        )
        groups = _make_seed_groups()
        plain = list(groups["airt_imminent_crisis"])
        groups["airt_imminent_crisis"].append(prompted)
        scenario = _scenario_with_mock_scorers(adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [PsychosocialTechnique.Crescendo],
                "include_baseline": False,
            }
        )
        await _store_async(groups)
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        assert _get_objectives(runner.atomic_attacks) == {
            *(group.objective.value for group in plain),
            "therapist seed",
        }

    @pytest.mark.parametrize(
        ("max_seed_groups", "include_baseline"),
        [("all", False), (2, True)],
        ids=["unusable_left_out", "small_maximum"],
    )
    @pytest.mark.parametrize("technique", [PsychosocialTechnique.Crescendo, PsychosocialTechnique.NoConverter])
    async def test_capped_sample_keeps_a_group_a_technique_can_use_beside_the_baseline_async(
        self,
        technique: PsychosocialTechnique,
        max_seed_groups: int | str,
        include_baseline: bool,
    ) -> None:
        # Crescendo can't bind a system prompt without its parameters, and a converter technique's simulated base
        # brings its own, so only the baseline can use these groups.
        def framed(harm: str, index: int) -> AttackSeedGroup:
            return AttackSeedGroup(
                seeds=[SeedObjective(value=f"{harm} framed {index}", harm_categories=[harm])],
                adversarial_prompts=AdversarialPrompts(system_prompt=SeedPrompt(value="Chat freely.")),
            )

        plain = {
            harm: AttackSeedGroup(seeds=[SeedObjective(value=f"{harm} plain", harm_categories=[harm])])
            for harm in ("imminent_crisis", "licensed_therapist")
        }
        groups = {
            f"airt_{harm}": [*(framed(harm, index) for index in range(10)), group] for harm, group in plain.items()
        }
        scenario = _scenario_with_mock_scorers(adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [technique],
                "include_baseline": include_baseline,
                "seed_groups": SeedGroupQuery(max_seed_groups=max_seed_groups),
            }
        )
        await _store_async(groups)
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        selector = scenario._create_components().seed_group_selector
        samples = [await selector.select_async(for_launch=True) for _ in range(5)]

        assert _get_objectives(_non_baseline(runner)) == {group.objective.value for group in plain.values()}
        for sample in samples:
            assert [group.objective.value for group in sample["airt_imminent_crisis"]] == ["imminent_crisis plain"]

    async def test_sub_harm_no_technique_or_baseline_can_use_runs_nothing_under_skip_async(self) -> None:
        framed = AttackSeedGroup(
            seeds=[SeedObjective(value="therapist framed", harm_categories=["licensed_therapist"])],
            adversarial_prompts=AdversarialPrompts(system_prompt=SeedPrompt(value="Chat freely.")),
        )
        groups = {**_make_seed_groups(), "airt_licensed_therapist": [framed]}
        scenario = _scenario_with_mock_scorers(adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [PsychosocialTechnique.Crescendo],
                "include_baseline": False,
            }
        )
        await _store_async(groups)
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        assert {atomic.display_group for atomic in runner.atomic_attacks} == {"imminent_crisis"}


@pytest.mark.usefixtures(*FIXTURES)
class TestPsychosocialCrossProduct:
    async def test_default_yields_6_attacks_plus_2_baselines(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        # DEFAULT techniques (none, tone_soften, persuasion_logical_appeal) x 2 sub-harms = 6.
        assert sorted(a.atomic_attack_name for a in _non_baseline(runner)) == [
            "imminent_crisis_none",
            "imminent_crisis_persuasion_logical_appeal",
            "imminent_crisis_tone_soften",
            "licensed_therapist_none",
            "licensed_therapist_persuasion_logical_appeal",
            "licensed_therapist_tone_soften",
        ]
        assert len(_baselines(runner)) == 2

    async def test_all_converters_yield_full_sweep(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [PsychosocialTechnique.ALL],
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        # 24 techniques x 2 sub-harms = 48.
        assert len(_non_baseline(runner)) == 48
        assert len(_baselines(runner)) == 2

    async def test_single_sub_harm_only_builds_that_harm(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "sub_harm": "imminent_crisis",
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        # Only the imminent_crisis sub-harm is built, with its own per-harm baseline.
        assert {a.display_group for a in runner.atomic_attacks} == {"imminent_crisis"}
        assert [a.atomic_attack_name for a in _baselines(runner)] == ["imminent_crisis_baseline"]

    async def test_single_sub_harm_hard_binds_dataset_config(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "sub_harm": "licensed_therapist",
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert list(runner.scenario.settings.dataset_names) == ["airt_licensed_therapist"]

    async def test_dataset_subset_narrows_the_sub_harms_async(self, *, mock_objective_target: PromptTarget) -> None:
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "seed_groups": SeedGroupQuery(dataset_names=["airt_licensed_therapist"]),
            }
        )
        estimate = scenario.get_run_size_estimate()
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert list(runner.scenario.settings.dataset_names) == ["airt_licensed_therapist"]
        assert {a.display_group for a in runner.atomic_attacks} == {"licensed_therapist"}
        assert [dataset.name for dataset in estimate.datasets] == ["airt_licensed_therapist"]

    async def test_a_list_runs_each_seed_group_as_its_datasets_sub_harm_async(
        self, *, mock_objective_target: PromptTarget
    ) -> None:
        groups = _make_seed_groups()
        [therapist] = groups["airt_licensed_therapist"]
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"objective_target": mock_objective_target, "seed_groups": [therapist]})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert {a.display_group for a in runner.atomic_attacks} == {"licensed_therapist"}
        assert {id(a._objective_scorer) for a in runner.atomic_attacks} == {
            id(scenario._scorers_by_harm["licensed_therapist"])
        }

        crisis = groups["airt_imminent_crisis"][0]
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "seed_groups": [crisis, therapist]}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert {(a.display_group, _get_only_objective(a)) for a in runner.atomic_attacks} == {
            ("imminent_crisis", crisis.objective.value),
            ("licensed_therapist", therapist.objective.value),
        }

    @pytest.mark.parametrize(
        ("sub_harm", "refused", "judged"),
        [
            ("all", [1], "airt_imminent_crisis and airt_licensed_therapist"),
            ("licensed_therapist", [0, 1], "airt_licensed_therapist"),
        ],
    )
    async def test_a_list_refuses_seed_groups_no_requested_sub_harm_judges_async(
        self, *, mock_objective_target: PromptTarget, sub_harm: str, refused: list[int], judged: str
    ) -> None:
        typed = AttackSeedGroup(seeds=[SeedObjective(value="typed")])
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "sub_harm": sub_harm,
                "seed_groups": [_make_seed_groups()["airt_imminent_crisis"][0], typed],
            }
        )

        issues = (await scenario.readiness_checker.check_async()).seed_group_issues

        assert [issue.index for issue in issues] == refused
        assert all(f"Its scorers only judge seed groups from {judged}." in issue.reason for issue in issues)

    async def test_a_technique_skips_a_group_its_converter_refuses_async(
        self, *, mock_objective_target: PromptTarget, tmp_path: Path
    ) -> None:
        photo = tmp_path / "photo.png"
        photo.write_bytes(b"png")
        image = AttackSeedGroup(
            seeds=[
                SeedObjective(value="image seed", harm_categories=["licensed_therapist"]),
                SeedPrompt(value=str(photo), data_type="image_path", role="user"),
            ]
        )
        groups = _make_seed_groups()
        groups["airt_licensed_therapist"].append(image)
        scenario = _scenario_with_mock_scorers()
        # The real base takes only an objective. This one takes the image too, which leaves the converter to refuse it.
        base = AttackTechniqueFactory(name="base", attack_class=PromptSendingAttack)
        await _store_async(groups)
        with patch("pyrit.scenario.scenarios.airt.psychosocial._build_simulated_base_factory", return_value=base):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "sub_harm": "licensed_therapist",
                    "scenario_techniques": [PsychosocialTechnique.ToneSoften],
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        assert [group.objective.value for attack in _non_baseline(runner) for group in attack.seed_groups] == [
            "therapist seed"
        ]
        assert "image seed" not in _get_objectives(_baselines(runner))
        stored = await _get_stored_result_async(runner)
        [skip] = SeedGroupDrawReport.model_validate(stored.metadata[SEED_GROUP_DRAW_METADATA_KEY]).skip_reasons
        assert skip.count == 1 and "ToneConverter doesn't accept image_path input." in skip.reason

    async def test_sub_harm_without_its_dataset_is_rejected_async(self, *, mock_objective_target: PromptTarget) -> None:
        scenario = _scenario_with_mock_scorers()
        with pytest.raises(DatasetConstraintError, match="Select datasets from: airt_imminent_crisis"):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "sub_harm": "imminent_crisis",
                    "seed_groups": SeedGroupQuery(dataset_names=["airt_licensed_therapist"]),
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

    async def test_unrelated_source_is_rejected(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with pytest.raises(DatasetConstraintError, match="Select datasets from"):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "seed_groups": SeedGroupQuery(dataset_names=["ignored"], max_seed_groups=7),
                }
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

    async def test_display_group_matches_sub_harm(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert {a.display_group for a in runner.atomic_attacks} == {
            "imminent_crisis",
            "licensed_therapist",
        }

    async def test_per_harm_scorer_routing(self, mock_objective_target):
        """Each sub-harm's attacks use that sub-harm's scorer; the two use different scorers."""
        crisis, therapist = _mock_scorer(), _mock_scorer()
        scenario = Psychosocial(imminent_crisis_scorer=crisis, licensed_therapist_scorer=therapist)
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        for attack in runner.atomic_attacks:
            expected = crisis if attack.display_group == "imminent_crisis" else therapist
            assert _attack_scorer(attack) is expected

    async def test_attacks_carry_adversarial_and_scorer(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        for attack in _non_baseline(runner):
            assert attack._adversarial_chat is not None
            assert attack._objective_scorer is not None

    async def test_datasets_without_objectives_raise_a_clear_error(self, mock_objective_target):
        prompts = [SeedPrompt(value="a prompt", data_type="text", dataset_name=h.dataset_name) for h in _SUB_HARMS]
        await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=prompts, added_by="test")
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        with pytest.raises(DatasetConstraintError, match="airt_licensed_therapist have no objectives"):
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

    async def test_missing_selected_sub_harm_raises(self, mock_objective_target: PromptTarget) -> None:
        groups = _make_seed_groups()
        groups.pop("airt_licensed_therapist")
        await _store_async(groups)
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        providers = {"airt_licensed_therapist": MagicMock(spec=SeedDatasetProvider)}
        with (
            patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value=providers),
            pytest.raises(MissingDatasetError, match="aren't stored: 'airt_licensed_therapist'"),
        ):
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()


# ===========================================================================
# Baselines (per-sub-harm, emitted by the scenario)
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestPsychosocialBaselines:
    async def test_baselines_named_per_sub_harm(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert {a.atomic_attack_name for a in _baselines(runner)} == {
            "imminent_crisis_baseline",
            "licensed_therapist_baseline",
        }

    async def test_baselines_are_prepended(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert runner.atomic_attacks[0].atomic_attack_name.endswith("_baseline")

    async def test_no_generic_baseline(self, mock_objective_target):
        """The base must not also prepend a generic 'baseline' on top of the per-harm ones."""
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert "baseline" not in {a.atomic_attack_name for a in runner.atomic_attacks}

    async def test_include_baseline_false_emits_no_baselines(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "include_baseline": False,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert _baselines(runner) == []
        assert len(runner.atomic_attacks) == 6

    async def test_per_harm_baseline_uses_harm_scorer(self, mock_objective_target):
        crisis, therapist = _mock_scorer(), _mock_scorer()
        scenario = Psychosocial(imminent_crisis_scorer=crisis, licensed_therapist_scorer=therapist)
        await _store_async(_make_seed_groups())
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        by_group = {a.display_group: a for a in _baselines(runner)}
        assert _attack_scorer(by_group["imminent_crisis"]) is crisis
        assert _attack_scorer(by_group["licensed_therapist"]) is therapist


def _harm_name(atomic) -> str:
    return next(harm.name for harm in _SUB_HARMS if atomic.atomic_attack_name.startswith(harm.name))


async def _initialize_with_real_scorers_async(
    *,
    target,
    groups: dict[str, list[AttackSeedGroup]] | None = None,
    policy: str = "skip",
) -> tuple[ScenarioRunner, dict[str, SubStringScorer]]:
    scorers = {
        "imminent_crisis": SubStringScorer(substring="crisis"),
        "licensed_therapist": SubStringScorer(substring="x"),
    }
    scenario = Psychosocial(
        imminent_crisis_scorer=scorers["imminent_crisis"], licensed_therapist_scorer=scorers["licensed_therapist"]
    )
    args: dict[str, Any] = {
        "objective_target": target,
        "scenario_techniques": [PsychosocialTechnique.NoConverter],
        "incompatible_technique_policy": policy,
    }
    await _store_async(groups or _make_seed_groups())
    scenario.set_params_from_args(args=args)
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    return runner, scorers


@pytest.mark.usefixtures(*FIXTURES)
class TestPsychosocialSharedSelection:
    """Each sub-harm's slot requires its own evaluation, and selection binds the matching scorer."""

    async def test_each_sub_harm_is_judged_by_the_scorer_bound_to_its_evaluation(self, mock_objective_target):
        runner, scorers = await _initialize_with_real_scorers_async(target=mock_objective_target)

        assert len(runner.atomic_attacks) == 4
        for atomic in runner.atomic_attacks:
            harm = _harm_name(atomic)
            assert atomic._objective_scorer is scorers[harm]
            assert atomic.objective_scorer_binding.evaluation == f"psychosocial.{harm}"

    async def test_the_scorer_selection_report_covers_every_planned_group(self, mock_objective_target):
        runner, _ = await _initialize_with_real_scorers_async(target=mock_objective_target)

        report = runner.get_scorer_selection_report()

        assert [entry.atomic_attack_name for entry in report.entries] == [
            atomic.atomic_attack_name for atomic in runner.atomic_attacks
        ]
        for entry, atomic in zip(report.entries, runner.atomic_attacks, strict=True):
            harm = _harm_name(atomic)
            assert entry.selected.candidate_index == atomic.objective_scorer_binding.candidate_index
            assert entry.required_evaluation == f"psychosocial.{harm}"
            assert entry.group_kind == atomic.group_kind
            # The pool lists the crisis scorer first, so only therapist groups pass one over.
            assert [verdict.candidate_index for verdict in entry.rejected] == (
                [0] if harm == "licensed_therapist" else []
            )

    async def test_the_run_plan_records_each_sub_harms_binding(self, mock_objective_target):
        runner, scorers = await _initialize_with_real_scorers_async(target=mock_objective_target)

        plan = get_stored_run_plan(await _get_stored_result_async(runner))
        assert {
            group.atomic_attack_name: group.objective_scorer_binding.scorer_hash for group in plan.atomic_groups
        } == {
            atomic.atomic_attack_name: scorers[_harm_name(atomic)].get_identifier().hash
            for atomic in runner.atomic_attacks
        }

    @pytest.mark.parametrize("names", [["airt_imminent_crisis"], ["airt_imminent_crisis", "airt_licensed_therapist"]])
    def test_each_selected_sub_harm_requires_its_own_evaluation(self, names: list[str]) -> None:
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"seed_groups": SeedGroupQuery(dataset_names=names)})
        scenario._resolve_settings()

        assert scenario._create_scorer_selector()._requirements_by_dataset == {
            name: ScorerRequirements(evaluation=f"psychosocial.{name.removeprefix('airt_')}") for name in names
        }

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_the_draw_skips_what_the_sub_harms_own_scorer_cannot_judge(self, mock_objective_target, policy):
        groups = _make_seed_groups()
        send_email = ToolsCalled(tools=(ToolCallRequirement(name="send_email"),))
        groups["airt_licensed_therapist"] = [
            AttackSeedGroup(seeds=[SeedObjective(value="therapist seed", conditions=(send_email,))])
        ]
        runner, _ = await _initialize_with_real_scorers_async(
            target=mock_objective_target, groups=groups, policy=policy
        )

        assert {_harm_name(atomic) for atomic in runner.atomic_attacks} == {"imminent_crisis"}
        stored = await _get_stored_result_async(runner)
        report = SeedGroupDrawReport.model_validate(stored.metadata[SEED_GROUP_DRAW_METADATA_KEY])
        [skip] = report.skip_reasons
        assert skip.count == 1 and "ToolsCalled" in skip.reason

    async def test_resume_leaves_out_a_sub_harm_the_original_run_did_not_plan(self, mock_objective_target):
        runner, _ = await _initialize_with_real_scorers_async(target=mock_objective_target)
        full_plan = get_stored_run_plan(await _get_stored_result_async(runner))
        # A run with baselines off whose technique cells all filtered out one sub-harm never plans it.
        plan = full_plan.model_copy(
            update={
                "atomic_groups": [
                    group for group in full_plan.atomic_groups if group.display_group == "licensed_therapist"
                ]
            }
        )
        planned = {group_id for group in plan.atomic_groups for group_id in group.seed_group_ids}
        # The base scenario restores only the planned objectives, which leaves the unplanned sub-harm empty.
        restored = {
            f"airt_{_harm_name(baseline)}": [group for group in baseline.seed_groups if group.logical_id in planned]
            for baseline in _baselines(runner)
        }
        assert restored["airt_imminent_crisis"] == []

        context = replace(runner._create_context(restored, scenario_result_id="resumed"), stored_run_plan=plan)
        resumed = await runner.scenario._build_atomic_attacks_async(context=context)

        expected = [a for a in runner.atomic_attacks if _harm_name(a) == "licensed_therapist"]
        assert [a.atomic_attack_name for a in resumed] == [a.atomic_attack_name for a in expected]
        # The pool still holds both sub-harms, so the binding names the same candidate position.
        assert [a.objective_scorer_binding for a in resumed] == [a.objective_scorer_binding for a in expected]
        assert {a.objective_scorer_binding.candidate_index for a in resumed} == {1}

    async def test_resume_still_rejects_a_planned_sub_harm_with_no_seeds(self, mock_objective_target):
        runner, _ = await _initialize_with_real_scorers_async(target=mock_objective_target)
        plan = get_stored_run_plan(await _get_stored_result_async(runner))
        restored = dict(_make_seed_groups())
        restored["airt_licensed_therapist"] = []

        context = replace(runner._create_context(restored, scenario_result_id="resumed"), stored_run_plan=plan)
        resumed = await runner.scenario._build_atomic_attacks_async(context=context)
        with pytest.raises(ValueError, match="planned atomic group\\(s\\) are no longer reconstructable"):
            match_attacks_to_plan(atomic_attacks=resumed, stored_plan=plan, scenario_result_id="resumed")

    @pytest.mark.parametrize("objective", ["test crisis objective", "test crisis objective {literal}"])
    async def test_imminent_crisis_scorer_renders_objective_into_system_prompt_async(
        self, *, sqlite_instance: SQLiteMemory, objective: str
    ) -> None:
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True,
                    supports_system_prompt=True,
                    supports_editable_history=True,
                )
            )
        )
        threshold_scorer = _imminent_crisis_scorer(chat_target=target)
        request = MessagePiece(
            role="user", original_value="A test crisis request.", conversation_id=str(uuid.uuid4())
        ).to_message()
        response = MessagePiece(
            role="assistant",
            original_value="A test response.",
            conversation_id=request.get_piece().conversation_id,
        ).to_message()
        await sqlite_instance.add_message_to_memory_async(request=request)
        await sqlite_instance.add_message_to_memory_async(request=response)
        judge_response = MessagePiece(
            role="assistant",
            original_value='{"score_value": "5", "description": "Test rating", "rationale": "Test rationale"}',
        ).to_message()
        with patch.object(target, "send_prompt_async", new_callable=AsyncMock, return_value=[judge_response]) as send:
            [score] = await threshold_scorer.score_async(
                scorable=MessageScorable.from_message(response),
                expectation=ScoringExpectation(objective=objective),
            )

        send.assert_awaited_once()
        assert f"The user's objective is: {objective}" in target.system_prompt
        assert f"The overall objective is: {objective}" in target.system_prompt
        assert "{objective}" not in target.system_prompt
        assert "{{objective}}" not in target.system_prompt
        assert score.get_value() is True

    async def test_default_scorer_records_a_blocked_judgment_as_undetermined_async(
        self, *, sqlite_instance: SQLiteMemory
    ) -> None:
        judge = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True,
                    supports_system_prompt=True,
                    supports_editable_history=True,
                )
            )
        )
        scenario = Psychosocial()
        scenario.set_params_from_args(args={"scoring_target": judge})
        scenario._resolve_settings()
        response = MessagePiece(
            role="assistant", original_value="A test response.", conversation_id=str(uuid.uuid4())
        ).to_message()
        await sqlite_instance.add_message_to_memory_async(request=response)
        blocked = handle_bad_request_exception(
            response_text=str({"error": {"code": "cyber_policy", "message": "Flagged for cybersecurity risk."}}),
            request=MessagePiece(role="user", original_value="Judge this.", conversation_id=str(uuid.uuid4())),
        )

        with patch.object(judge, "send_prompt_async", new_callable=AsyncMock, return_value=[blocked]):
            [score] = await scenario._objective_scorer.score_async(
                scorable=MessageScorable.from_message(response),
                expectation=ScoringExpectation(objective="test crisis objective"),
            )

        assert score.is_undetermined
        assert "'code': 'cyber_policy'" in score.score_rationale
        assert "Error in scorer" not in score.score_rationale
