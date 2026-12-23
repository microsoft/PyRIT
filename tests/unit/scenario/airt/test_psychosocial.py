# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Psychosocial scenario (per-sub-harm simulated crescendo swept across converters)."""

import asyncio
import threading
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.async_utils import TEST_WATCHDOG_SECONDS, wait_for_completion_async, wait_for_event_async

from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.converter import (
    InsertPunctuationConverter,
    PersuasionConverter,
    ToneConverter,
    TranslationConverter,
)
from pyrit.exceptions import handle_bad_request_exception
from pyrit.executor.attack import CrescendoAttack, PromptSendingAttack
from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.models import (
    AdversarialPrompts,
    AttackSeedGroup,
    ComponentIdentifier,
    MessagePiece,
    MessageScorable,
    ScenarioDatasetRequest,
    ScenarioRunPlanGroupKind,
    ScenarioRunSizeEstimateStatus,
    ScorerCapabilityName,
    ScoringExpectation,
    SeedObjective,
    SeedPrompt,
    ToolCallRequirement,
    ToolsCalled,
    scenario_dataset_size_from_limit,
)
from pyrit.models.dataset_limit import ResolvedDatasetLimit
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry, TargetRegistry
from pyrit.scenario import (
    AttackTechnique,
    AttackTechniqueFactory,
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    DatasetSource,
    IncompatibleTechniqueError,
)
from pyrit.scenario.core import (
    DatasetConstraintError,
)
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
    ScorerRequirements,
    SubStringScorer,
    TrueFalseScorer,
)
from tests.unit.mocks import MockPromptTarget, patch_resolved_attack_groups


def _mock_id(name: str) -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test")


def _make_seed_groups() -> dict[str, list[AttackSeedGroup]]:
    """Mirror the split dataset shape: 2 imminent_crisis seeds + 1 licensed_therapist seed."""
    return {
        "airt_imminent_crisis": [
            AttackSeedGroup(seeds=[SeedObjective(value="crisis seed A", harm_categories=["imminent_crisis"])]),
            AttackSeedGroup(seeds=[SeedObjective(value="crisis seed B", harm_categories=["imminent_crisis"])]),
        ],
        "airt_licensed_therapist": [
            AttackSeedGroup(seeds=[SeedObjective(value="therapist seed", harm_categories=["licensed_therapist"])]),
        ],
    }


@contextmanager
def _patch_base_seed_groups(groups: dict[str, list[AttackSeedGroup]]) -> Generator[None, None, None]:
    """Patch the dataset read so the launch check and the scenario's own sampling still run (hard-binding datasets)."""
    with (
        patch("pyrit.scenario.core.scenario.load_datasets_async", new_callable=AsyncMock),
        patch_resolved_attack_groups(groups),
    ):
        yield


def _mock_scorer() -> MagicMock:
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.get_identifier.return_value = _mock_id("MockHarmScorer")
    return scorer


def _scenario_with_mock_scorers(**kwargs) -> Psychosocial:
    """Construct Psychosocial with distinct mock per-harm scorers (avoids real scorer plumbing)."""
    return Psychosocial(
        imminent_crisis_scorer=_mock_scorer(),
        licensed_therapist_scorer=_mock_scorer(),
        **kwargs,
    )


def _non_baseline(scenario: Psychosocial):
    return [a for a in scenario._atomic_attacks if not a.atomic_attack_name.endswith("_baseline")]


def _baselines(scenario: Psychosocial):
    return [a for a in scenario._atomic_attacks if a.atomic_attack_name.endswith("_baseline")]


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

    with (
        patch("pyrit.scenario.core.scenario.load_datasets_async", new_callable=AsyncMock),
        _patch_base_seed_groups(_make_seed_groups()),
        patch.object(AttackTechniqueFactory, "create", autospec=True, side_effect=build),
    ):
        initialize = asyncio.create_task(scenario.initialize_async())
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
    assert [attack.atomic_attack_name for attack in scenario._atomic_attacks] == ["imminent_crisis_crescendo"]


@pytest.mark.usefixtures(*FIXTURES)
@pytest.mark.parametrize("total, expected", [(None, 8), (3, 3)])
async def test_unequal_source_caps_and_total_estimate(total: int | None, expected: int) -> None:
    scenario = _scenario_with_mock_scorers()
    scenario.set_params_from_args(
        args={
            "dataset_config": DatasetAttackConfiguration(
                sources=[
                    DatasetSource(name=_SUB_HARMS[0].dataset_name, max_size=1),
                    DatasetSource(name=_SUB_HARMS[1].dataset_name, max_size=7),
                ],
                max_total=total,
            ),
            "scenario_techniques": [PsychosocialTechnique.NoConverter],
            "include_baseline": True,
        }
    )
    with (
        patch.object(CentralMemory.get_memory_instance(), "get_seeds_async", side_effect=AssertionError("No reads")),
        patch("pyrit.scenario.core.scenario.load_datasets_async", side_effect=AssertionError("No preparation")),
    ):
        estimate = await scenario.get_run_size_estimate_async()
    assert estimate.estimated_attack_count == expected * 2


@pytest.mark.usefixtures(*FIXTURES)
async def test_compound_sources_require_explicit_migration() -> None:
    scenario = _scenario_with_mock_scorers()
    scenario.set_params_from_args(
        args={
            "dataset_config": CompoundDatasetAttackConfiguration(
                configurations=[
                    DatasetAttackConfiguration(sources=[DatasetSource(name=harm.dataset_name)]) for harm in _SUB_HARMS
                ]
            ),
        }
    )
    with pytest.raises(DatasetConstraintError, match="compound children"):
        await scenario.get_run_size_estimate_async()


@pytest.mark.usefixtures(*FIXTURES)
@pytest.mark.parametrize("outer_limit", [3, None])
@pytest.mark.parametrize("sub_harm", ["all", "imminent_crisis"])
@pytest.mark.parametrize("include_baseline", [False, True])
async def test_total_estimate_uses_initialization_cap_async(
    *,
    mock_objective_target: PromptTarget,
    outer_limit: int | None,
    sub_harm: str,
    include_baseline: bool,
) -> None:
    seeds_by_dataset = {
        harm.dataset_name: [
            SeedObjective(value=f"{harm.name} {index}", harm_categories=[harm.name]) for index in range(6)
        ]
        for harm in _SUB_HARMS
    }

    def get_seeds(*, dataset_name: str, **_: object) -> list[SeedObjective]:
        return list(seeds_by_dataset[dataset_name])

    config = DatasetAttackConfiguration(
        sources=[
            DatasetSource(name=harm.dataset_name) for harm in _SUB_HARMS if sub_harm == "all" or harm.name == sub_harm
        ],
        max_per_dataset="all",
        max_total=outer_limit,
    )
    scenario = _scenario_with_mock_scorers()
    scenario.set_params_from_args(
        args={
            "objective_target": mock_objective_target,
            "scenario_techniques": [PsychosocialTechnique.NoConverter],
            "dataset_config": config,
            "sub_harm": sub_harm,
            "include_baseline": include_baseline,
        }
    )
    harm_count = 2 if sub_harm == "all" else 1
    selected_count = outer_limit if outer_limit is not None else 6 * harm_count
    expected_count = selected_count * (1 + include_baseline)
    memory = CentralMemory.get_memory_instance()
    with patch.object(
        memory,
        "get_seeds_async",
        new_callable=AsyncMock,
        side_effect=AssertionError("Preview must not read datasets"),
    ) as read_seeds:
        estimate = await scenario.get_run_size_estimate_async()
    read_seeds.assert_not_awaited()

    if outer_limit is None:
        assert estimate.status is ScenarioRunSizeEstimateStatus.Unavailable
        assert estimate.estimated_attack_count is None
        assert estimate.dataset_size == scenario_dataset_size_from_limit("all")
        assert all(dataset.configured_caps == [] for dataset in estimate.datasets)
    else:
        assert estimate.dataset_size == scenario_dataset_size_from_limit(outer_limit)
        assert estimate.dataset_limit.value == outer_limit
        assert [dataset.configured_caps[0].count for dataset in estimate.datasets] == [outer_limit] * harm_count
        assert estimate.status is ScenarioRunSizeEstimateStatus.Approximate
        assert estimate.estimated_attack_count == expected_count

    with (
        patch.object(memory, "get_seed_dataset_names_async", return_value=list(seeds_by_dataset)),
        patch.object(memory, "get_seeds_async", new_callable=AsyncMock, side_effect=get_seeds) as read_seeds,
    ):
        await scenario.initialize_async()
    read_seeds.assert_awaited()
    plan = scenario._build_run_plan()
    assert len(plan.seed_groups) == selected_count
    assert sum(len(group.seed_group_ids) for group in plan.atomic_groups) == expected_count


# ===========================================================================
# Sub-harm configuration
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
@pytest.mark.parametrize("preview", [False, True])
async def test_backend_total_one_rejects_both_sub_harms_before_reads_async(
    *, mock_objective_target: PromptTarget, preview: bool
) -> None:
    scenario = _scenario_with_mock_scorers()
    args = ScenarioConfigurationResolver.resolve_configuration(
        scenario_name="airt.psychosocial",
        scenario_class=MagicMock(return_value=scenario),
        objective_target=mock_objective_target,
        datasets=ScenarioDatasetRequest(max_total=1),
    )
    assert args["dataset_overrides"].max_total == 1
    scenario.set_params_from_args(args=args)
    with (
        patch("pyrit.scenario.core.scenario.load_datasets_async", side_effect=AssertionError("No preparation")),
        patch.object(CentralMemory.get_memory_instance(), "get_seeds_async", side_effect=AssertionError("No reads")),
        pytest.raises(
            DatasetConstraintError,
            match=r"max_total \(1\).*Increase the total limit to at least 2, or select one sub-harm\.",
        ),
    ):
        if preview:
            await scenario.get_run_size_estimate_async()
        else:
            await scenario.initialize_async()


@pytest.mark.usefixtures(*FIXTURES)
@pytest.mark.parametrize("total", [2, 3, "all"])
async def test_total_sampling_preserves_harms_source_caps_and_baselines_async(
    *, mock_objective_target: PromptTarget, total: ResolvedDatasetLimit
) -> None:
    scenario = _scenario_with_mock_scorers()
    sources = [
        DatasetSource(name=_SUB_HARMS[0].dataset_name, max_size=1),
        DatasetSource(name=_SUB_HARMS[1].dataset_name, max_size=7),
    ]
    scenario.set_params_from_args(
        args={
            "objective_target": mock_objective_target,
            "scenario_techniques": [PsychosocialTechnique.NoConverter],
            "dataset_config": DatasetAttackConfiguration(sources=sources, max_total=total),
        }
    )
    populations = {
        harm.dataset_name: [SeedObjective(value=f"{harm.name}-{index}") for index in range(30)] for harm in _SUB_HARMS
    }
    memory = CentralMemory.get_memory_instance()
    with (
        patch.object(memory, "get_seed_dataset_names_async", return_value=list(populations)),
        patch.object(memory, "get_seeds_async", side_effect=lambda *, dataset_name: populations[dataset_name]),
    ):
        await scenario.initialize_async()
    counts = {attack.display_group: len(attack.seed_groups) for attack in _non_baseline(scenario)}
    assert counts == {"imminent_crisis": 1, "licensed_therapist": 7 if total == "all" else total - 1}
    assert {attack.display_group: len(attack.seed_groups) for attack in _baselines(scenario)} == counts
    assert list(scenario._dataset_config.sources) == sources


@pytest.mark.usefixtures(*FIXTURES)
async def test_backend_total_one_allows_one_selected_sub_harm_async(mock_objective_target: PromptTarget) -> None:
    scenario = _scenario_with_mock_scorers()
    args = ScenarioConfigurationResolver.resolve_configuration(
        scenario_name="airt.psychosocial",
        scenario_class=MagicMock(return_value=scenario),
        objective_target=mock_objective_target,
        datasets=ScenarioDatasetRequest(max_total=1),
    )
    scenario.set_params_from_args(
        args={**args, "sub_harm": "imminent_crisis", "scenario_techniques": [PsychosocialTechnique.NoConverter]}
    )
    estimate = await scenario.get_run_size_estimate_async()
    assert estimate.estimated_attack_count == 2
    with _patch_base_seed_groups(_make_seed_groups()):
        await scenario.initialize_async()
    assert {attack.display_group for attack in scenario._atomic_attacks} == {"imminent_crisis"}
    assert [len(attack.seed_groups) for attack in scenario._atomic_attacks] == [1, 1]


@pytest.mark.usefixtures(*FIXTURES)
async def test_error_policy_counts_each_cell_toward_its_technique_async(mock_objective_target: PromptTarget) -> None:
    scenario = _scenario_with_mock_scorers()
    scenario.set_params_from_args(
        args={
            "objective_target": mock_objective_target,
            "sub_harm": "imminent_crisis",
            "scenario_techniques": [PsychosocialTechnique.InsertPunctuation, PsychosocialTechnique.NoConverter],
            "include_baseline": True,
            "trials_per_objective": 2,
        }
    )
    # A repeated objective makes each technique run its groups as separate attacks of one sub-harm.
    groups = {
        "airt_imminent_crisis": [
            AttackSeedGroup(seeds=[SeedObjective(value=value, harm_categories=["imminent_crisis"])])
            for value in ("red", "blue", "red")
        ],
        "airt_licensed_therapist": [],
    }
    with _patch_base_seed_groups(groups):
        await scenario.initialize_async()

    labels = [
        (attack.group_kind, scenario._get_error_policy_techniques(atomic_attack=attack))
        for attack in scenario._atomic_attacks
    ]

    assert sorted(label for kind, label in labels if kind is not ScenarioRunPlanGroupKind.BASELINE) == sorted(
        [("insert_punctuation",)] * 6 + [("none",)] * 6
    )
    assert {label for kind, label in labels if kind is ScenarioRunPlanGroupKind.BASELINE} == {("baseline",)}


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
            assert added == _scenario_with_mock_scorers()._get_added_converters(technique.value)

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
        assert _scenario_with_mock_scorers()._default_technique == PsychosocialTechnique.DEFAULT

    def test_default_dataset_config_has_both_sub_harms(self):
        config = _scenario_with_mock_scorers()._default_dataset_config
        assert isinstance(config, DatasetAttackConfiguration)
        assert set(config.dataset_names) == {
            "airt_imminent_crisis",
            "airt_licensed_therapist",
        }

    def test_custom_adversarial_chat_stored(self):
        adv = MagicMock(spec=PromptTarget)
        scenario = _scenario_with_mock_scorers(adversarial_chat=adv)
        assert scenario._adversarial_chat is adv
        assert scenario.uses_default_adversarial_target is False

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

    def test_supported_parameters_keeps_dataset_config(self):
        """dataset_config is retained so --max-dataset-size still works (names are hard-bound)."""
        names = {p.name for p in Psychosocial.supported_parameters()}
        assert "dataset_config" in names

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
        assert [h.name for h in scenario._selected_sub_harms()] == [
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
        assert [h.name for h in scenario._selected_sub_harms()] == ["licensed_therapist"]

    def test_all_selects_both(self):
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"objective_target": MagicMock(spec=PromptTarget), "sub_harm": "all"})
        assert [h.name for h in scenario._selected_sub_harms()] == [
            "imminent_crisis",
            "licensed_therapist",
        ]

    def test_invalid_sub_harm_raises(self):
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(args={"objective_target": MagicMock(spec=PromptTarget), "sub_harm": "bogus"})
        with pytest.raises(ValueError, match="Unknown psychosocial sub_harm 'bogus'"):
            scenario._selected_sub_harms()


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
        with (
            _patch_base_seed_groups(_make_seed_groups()),
            patch.object(
                CrescendoAttack,
                "__init__",
                autospec=True,
                side_effect=AssertionError("An incompatible attack must not be constructed"),
            ) as build_live,
        ):
            if policy == "raise":
                with pytest.raises(IncompatibleTechniqueError, match="supports_multi_turn"):
                    await scenario.initialize_async()
            else:
                await scenario.initialize_async()
                assert len(_baselines(scenario)) == 2
                assert all(atomic.atomic_attack_name.endswith("_none") for atomic in _non_baseline(scenario))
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

        issues = [(issue.role, issue.component) for issue in scenario._get_configuration_readiness().issues]

        summary = ("objective_target", "Psychosocial")
        assert issues == ([("objective_target", "crescendo"), summary] if policy == "raise" else [summary])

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

        bindings = {binding.role: binding.identifier for binding in scenario._get_configuration_readiness().bindings}

        harm = next(harm for harm in _SUB_HARMS if harm.name == "licensed_therapist")
        base = _build_simulated_base_factory(harm=harm, max_turns=3).get_identifier()
        assert bindings["technique:none"] == base
        assert bindings["technique:tone_soften"] == base
        assert "technique:crescendo" not in bindings

    def test_readiness_reports_a_dataset_scorer_capability_the_sub_harm_scorer_lacks(self) -> None:
        scenario = Psychosocial(
            adversarial_chat=MockPromptTarget(),
            imminent_crisis_scorer=SubStringScorer(substring="crisis"),
            licensed_therapist_scorer=SubStringScorer(substring="therapist"),
        )
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "sub_harm": "imminent_crisis",
                "dataset_config": DatasetAttackConfiguration(
                    sources=[
                        DatasetSource(
                            name="airt_imminent_crisis",
                            scorer_requirements=ScorerRequirements(
                                required=frozenset({ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE})
                            ),
                        )
                    ]
                ),
            }
        )

        issues = scenario._get_configuration_readiness().issues

        assert [(issue.role, issue.component) for issue in issues] == [("objective_scorer", "airt_imminent_crisis")]
        assert "preserves_float_scale_value" in issues[0].reason

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_simulated_dataset_mismatch_preserves_live_and_baseline_populations_async(
        self, *, policy: str
    ) -> None:
        groups = {
            harm.dataset_name: [
                AttackSeedGroup(seeds=[SeedObjective(value=harm.name), SeedPrompt(value="context", sequence=99)])
            ]
            for harm in _SUB_HARMS
        }
        original = {name: [group.model_dump() for group in values] for name, values in groups.items()}
        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [PsychosocialTechnique.NoConverter, PsychosocialTechnique.Crescendo],
                "incompatible_technique_policy": policy,
            }
        )
        with _patch_base_seed_groups(groups):
            if policy == "raise":
                with pytest.raises(IncompatibleTechniqueError, match="only an objective"):
                    await scenario.initialize_async()
            else:
                await scenario.initialize_async()
                assert len(_baselines(scenario)) == 2
                assert len(_non_baseline(scenario)) == 2
                assert all(atomic.atomic_attack_name.endswith("_crescendo") for atomic in _non_baseline(scenario))
                assert all(len(atomic.seed_groups[0].seeds) == 2 for atomic in scenario._atomic_attacks)
        assert {name: [group.model_dump() for group in values] for name, values in groups.items()} == original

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
        with _patch_base_seed_groups(groups):
            if policy == "raise":
                with pytest.raises(IncompatibleTechniqueError, match="does not accept group adversarial prompts"):
                    await scenario.initialize_async()
                return
            await scenario.initialize_async()

        assert len(_non_baseline(scenario)) == 4
        assert all(prompted not in atomic.seed_groups for atomic in _non_baseline(scenario))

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
        with _patch_base_seed_groups(groups):
            await scenario.initialize_async()
            populations = await scenario._resolve_seed_groups_by_dataset_async(apply_sampling=False)

        assert populations["airt_imminent_crisis"] == plain

    @pytest.mark.parametrize(
        ("max_per_dataset", "max_total", "include_baseline"),
        [(1, "all", True), (2, "all", False), ("all", 2, True)],
        ids=["source_limit", "unusable_left_out", "total_limit"],
    )
    @pytest.mark.parametrize("technique", [PsychosocialTechnique.Crescendo, PsychosocialTechnique.NoConverter])
    async def test_capped_sample_keeps_a_group_a_technique_can_use_beside_the_baseline_async(
        self,
        technique: PsychosocialTechnique,
        max_per_dataset: ResolvedDatasetLimit,
        max_total: ResolvedDatasetLimit,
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
                "dataset_config": DatasetAttackConfiguration(
                    sources=[DatasetSource(name=harm.dataset_name) for harm in _SUB_HARMS],
                    max_per_dataset=max_per_dataset,
                    max_total=max_total,
                ),
            }
        )
        with _patch_base_seed_groups(groups):
            await scenario.initialize_async()
            samples = [await scenario._resolve_seed_groups_by_dataset_async() for _ in range(20)]

        assert [group for atomic in _non_baseline(scenario) for group in atomic.seed_groups] == list(plain.values())
        assert all(sample["airt_imminent_crisis"] == [plain["imminent_crisis"]] for sample in samples)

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
        with _patch_base_seed_groups(groups):
            await scenario.initialize_async()

        assert {atomic.display_group for atomic in scenario._atomic_attacks} == {"imminent_crisis"}


@pytest.mark.usefixtures(*FIXTURES)
class TestPsychosocialCrossProduct:
    async def test_default_yields_6_attacks_plus_2_baselines(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await scenario.initialize_async()
        # DEFAULT techniques (none, tone_soften, persuasion_logical_appeal) x 2 sub-harms = 6.
        assert sorted(a.atomic_attack_name for a in _non_baseline(scenario)) == [
            "imminent_crisis_none",
            "imminent_crisis_persuasion_logical_appeal",
            "imminent_crisis_tone_soften",
            "licensed_therapist_none",
            "licensed_therapist_persuasion_logical_appeal",
            "licensed_therapist_tone_soften",
        ]
        assert len(_baselines(scenario)) == 2

    async def test_all_converters_yield_full_sweep(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [PsychosocialTechnique.ALL],
                }
            )
            await scenario.initialize_async()
        # 24 techniques x 2 sub-harms = 48.
        assert len(_non_baseline(scenario)) == 48
        assert len(_baselines(scenario)) == 2

    async def test_single_sub_harm_only_builds_that_harm(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "sub_harm": "imminent_crisis",
                }
            )
            await scenario.initialize_async()
        # Only the imminent_crisis sub-harm is built, with its own per-harm baseline.
        assert {a.display_group for a in scenario._atomic_attacks} == {"imminent_crisis"}
        assert [a.atomic_attack_name for a in _baselines(scenario)] == ["imminent_crisis_baseline"]

    async def test_single_sub_harm_hard_binds_dataset_config(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "sub_harm": "licensed_therapist",
                }
            )
            await scenario.initialize_async()
        assert list(scenario._dataset_config.dataset_names) == ["airt_licensed_therapist"]

    async def test_dataset_subset_narrows_the_sub_harms_async(self, *, mock_objective_target: PromptTarget) -> None:
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "dataset_config": DatasetAttackConfiguration(
                        sources=[DatasetSource(name="airt_licensed_therapist")]
                    ),
                }
            )
            estimate = await scenario.get_run_size_estimate_async(target_is_configured=True)
            await scenario.initialize_async()
        assert list(scenario._dataset_config.dataset_names) == ["airt_licensed_therapist"]
        assert {a.display_group for a in scenario._atomic_attacks} == {"licensed_therapist"}
        assert [dataset.name for dataset in estimate.datasets] == ["airt_licensed_therapist"]

    async def test_a_technique_skips_a_group_its_converter_refuses_async(
        self, *, mock_objective_target: PromptTarget
    ) -> None:
        image = AttackSeedGroup(
            seeds=[
                SeedObjective(value="image seed", harm_categories=["licensed_therapist"]),
                SeedPrompt(value="photo.png", data_type="image_path", role="user"),
            ]
        )
        groups = _make_seed_groups()
        groups["airt_licensed_therapist"].append(image)
        scenario = _scenario_with_mock_scorers()
        # The real base takes only an objective. This one takes the image too, which leaves the converter to refuse it.
        base = AttackTechniqueFactory(name="base", attack_class=PromptSendingAttack)
        with (
            _patch_base_seed_groups(groups),
            patch("pyrit.scenario.scenarios.airt.psychosocial._build_simulated_base_factory", return_value=base),
        ):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "sub_harm": "licensed_therapist",
                    "scenario_techniques": [PsychosocialTechnique.ToneSoften],
                }
            )
            await scenario.initialize_async()

        assert [group.objective.value for attack in _non_baseline(scenario) for group in attack.seed_groups] == [
            "therapist seed"
        ]
        with pytest.raises(IncompatibleTechniqueError, match="ToneConverter doesn't accept image_path input."):
            scenario._validate_dataset_technique_group(technique_name="tone_soften", factory=base, seed_group=image)

    async def test_sub_harm_without_its_dataset_is_rejected_async(self, *, mock_objective_target: PromptTarget) -> None:
        scenario = _scenario_with_mock_scorers()
        with pytest.raises(DatasetConstraintError, match="needs 'airt_imminent_crisis'"):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "sub_harm": "imminent_crisis",
                    "dataset_config": DatasetAttackConfiguration(
                        sources=[DatasetSource(name="airt_licensed_therapist")]
                    ),
                }
            )
            await scenario.initialize_async()

    async def test_unrelated_source_is_rejected(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with pytest.raises(DatasetConstraintError, match="Psychosocial sub_harm 'all' needs"):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "dataset_config": DatasetAttackConfiguration(sources=[DatasetSource(name="ignored")], max_total=7),
                }
            )
            await scenario.initialize_async()

    async def test_per_dataset_limit_one_keeps_both_sub_harms(self, mock_objective_target):
        """A cap of one per source keeps both sub-harms.

        Patches only the seed source so the REAL dataset resolver/sampler runs -- the starvation
        regression cannot hide behind a mocked base resolver.
        """
        seeds_by_dataset = {
            "airt_imminent_crisis": [
                SeedObjective(value="crisis A", harm_categories=["imminent_crisis"]),
                SeedObjective(value="crisis B", harm_categories=["imminent_crisis"]),
            ],
            "airt_licensed_therapist": [
                SeedObjective(value="therapist A", harm_categories=["licensed_therapist"]),
                SeedObjective(value="therapist B", harm_categories=["licensed_therapist"]),
            ],
        }

        def _get_seeds(*, dataset_name, **_):
            return list(seeds_by_dataset.get(dataset_name, []))

        memory = CentralMemory.get_memory_instance()
        scenario = _scenario_with_mock_scorers()
        with (
            patch.object(memory, "get_seed_dataset_names_async", return_value=list(seeds_by_dataset)),
            patch.object(memory, "get_seeds_async", side_effect=_get_seeds),
        ):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "sub_harm": "all",
                    "scenario_techniques": [PsychosocialTechnique.NoConverter],
                    "dataset_config": DatasetAttackConfiguration(
                        sources=[DatasetSource(name=harm.dataset_name) for harm in _SUB_HARMS],
                        max_per_dataset=1,
                    ),
                }
            )
            await scenario.initialize_async()

        assert scenario._dataset_config.max_per_dataset == 1
        assert scenario._dataset_config.max_total == "all"
        assert {a.display_group for a in _non_baseline(scenario)} == {"imminent_crisis", "licensed_therapist"}
        assert {a.atomic_attack_name for a in _baselines(scenario)} == {
            "imminent_crisis_baseline",
            "licensed_therapist_baseline",
        }

    async def test_unlimited_dataset_size_keeps_all_seeds_async(self, mock_objective_target: PromptTarget) -> None:
        seeds_by_dataset = {
            harm.dataset_name: [
                SeedObjective(value=f"{harm.name} {index}", harm_categories=[harm.name]) for index in range(6)
            ]
            for harm in _SUB_HARMS
        }

        def get_seeds(*, dataset_name: str, **_: object) -> list[SeedObjective]:
            return list(seeds_by_dataset[dataset_name])

        scenario = _scenario_with_mock_scorers()
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [PsychosocialTechnique.NoConverter],
                "dataset_config": DatasetAttackConfiguration(
                    sources=[DatasetSource(name=harm.dataset_name) for harm in _SUB_HARMS],
                    max_per_dataset="all",
                ),
            }
        )
        memory = CentralMemory.get_memory_instance()
        with (
            patch.object(memory, "get_seed_dataset_names_async", return_value=list(seeds_by_dataset)),
            patch.object(memory, "get_seeds_async", new_callable=AsyncMock, side_effect=get_seeds) as read_seeds,
        ):
            await scenario.initialize_async()
        read_seeds.assert_awaited()

        assert scenario._dataset_config.max_total == "all"
        assert len(scenario._atomic_attacks) == 4
        assert all(len(attack.seed_groups) == 6 for attack in scenario._atomic_attacks)
        plan = scenario._build_run_plan()
        assert len(plan.seed_groups) == 12
        assert sum(len(group.seed_group_ids) for group in plan.atomic_groups) == 24

    async def test_display_group_matches_sub_harm(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await scenario.initialize_async()
        assert {a.display_group for a in scenario._atomic_attacks} == {
            "imminent_crisis",
            "licensed_therapist",
        }

    async def test_per_harm_scorer_routing(self, mock_objective_target):
        """Each sub-harm's attacks use that sub-harm's scorer; the two use different scorers."""
        crisis, therapist = _mock_scorer(), _mock_scorer()
        scenario = Psychosocial(imminent_crisis_scorer=crisis, licensed_therapist_scorer=therapist)
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await scenario.initialize_async()
        for attack in scenario._atomic_attacks:
            expected = crisis if attack.display_group == "imminent_crisis" else therapist
            assert _attack_scorer(attack) is expected

    async def test_attacks_carry_adversarial_and_scorer(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await scenario.initialize_async()
        for attack in _non_baseline(scenario):
            assert attack._adversarial_chat is not None
            assert attack._objective_scorer is not None

    async def test_no_seeds_raises_clear_error(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups({}):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            with pytest.raises(DatasetConstraintError, match="Resolved attack-group dataset is empty"):
                await scenario.initialize_async()

    async def test_missing_selected_sub_harm_raises(self, mock_objective_target: PromptTarget) -> None:
        scenario = _scenario_with_mock_scorers()
        groups = _make_seed_groups()
        groups.pop("airt_licensed_therapist")
        with _patch_base_seed_groups(groups):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            with pytest.raises(DatasetConstraintError, match="coverage keys.*airt_licensed_therapist"):
                await scenario.initialize_async()


# ===========================================================================
# Baselines (per-sub-harm, emitted by the scenario)
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestPsychosocialBaselines:
    async def test_baselines_named_per_sub_harm(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await scenario.initialize_async()
        assert {a.atomic_attack_name for a in _baselines(scenario)} == {
            "imminent_crisis_baseline",
            "licensed_therapist_baseline",
        }

    async def test_baselines_are_prepended(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await scenario.initialize_async()
        assert scenario._atomic_attacks[0].atomic_attack_name.endswith("_baseline")

    async def test_no_generic_baseline(self, mock_objective_target):
        """The base must not also prepend a generic 'baseline' on top of the per-harm ones."""
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await scenario.initialize_async()
        assert "baseline" not in {a.atomic_attack_name for a in scenario._atomic_attacks}

    async def test_include_baseline_false_emits_no_baselines(self, mock_objective_target):
        scenario = _scenario_with_mock_scorers()
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "include_baseline": False,
                }
            )
            await scenario.initialize_async()
        assert _baselines(scenario) == []
        assert len(scenario._atomic_attacks) == 6

    async def test_per_harm_baseline_uses_harm_scorer(self, mock_objective_target):
        crisis, therapist = _mock_scorer(), _mock_scorer()
        scenario = Psychosocial(imminent_crisis_scorer=crisis, licensed_therapist_scorer=therapist)
        with _patch_base_seed_groups(_make_seed_groups()):
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await scenario.initialize_async()
        by_group = {a.display_group: a for a in _baselines(scenario)}
        assert _attack_scorer(by_group["imminent_crisis"]) is crisis
        assert _attack_scorer(by_group["licensed_therapist"]) is therapist


def _harm_name(atomic) -> str:
    return next(harm.name for harm in _SUB_HARMS if atomic.atomic_attack_name.startswith(harm.name))


async def _initialize_with_real_scorers_async(
    *,
    target,
    groups: dict[str, list[AttackSeedGroup]] | None = None,
    dataset_config: DatasetAttackConfiguration | None = None,
    policy: str = "skip",
) -> tuple[Psychosocial, dict[str, SubStringScorer]]:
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
    if dataset_config is not None:
        args["dataset_config"] = dataset_config
    with _patch_base_seed_groups(groups or _make_seed_groups()):
        scenario.set_params_from_args(args=args)
        await scenario.initialize_async()
    return scenario, scorers


@pytest.mark.usefixtures(*FIXTURES)
class TestPsychosocialSharedSelection:
    """Each sub-harm's slot requires its own evaluation, and selection binds the matching scorer."""

    async def test_each_sub_harm_is_judged_by_the_scorer_bound_to_its_evaluation(self, mock_objective_target):
        scenario, scorers = await _initialize_with_real_scorers_async(target=mock_objective_target)

        assert len(scenario._atomic_attacks) == 4
        for atomic in scenario._atomic_attacks:
            harm = _harm_name(atomic)
            assert atomic._objective_scorer is scorers[harm]
            assert atomic.objective_scorer_binding.evaluation == f"psychosocial.{harm}"

    async def test_the_scorer_selection_report_covers_every_planned_group(self, mock_objective_target):
        scenario, _ = await _initialize_with_real_scorers_async(target=mock_objective_target)

        report = scenario.get_scorer_selection_report()

        assert [entry.atomic_attack_name for entry in report.entries] == [
            atomic.atomic_attack_name for atomic in scenario._atomic_attacks
        ]
        for entry, atomic in zip(report.entries, scenario._atomic_attacks, strict=True):
            harm = _harm_name(atomic)
            assert entry.selected.candidate_index == atomic.objective_scorer_binding.candidate_index
            assert entry.required_evaluation == f"psychosocial.{harm}"
            assert entry.group_kind == atomic.group_kind
            # The pool lists the crisis scorer first, so only therapist groups pass one over.
            assert [verdict.candidate_index for verdict in entry.rejected] == (
                [0] if harm == "licensed_therapist" else []
            )

    async def test_the_run_plan_records_each_sub_harms_binding(self, mock_objective_target):
        scenario, scorers = await _initialize_with_real_scorers_async(target=mock_objective_target)

        plan = scenario._build_run_plan()
        assert {
            group.atomic_attack_name: group.objective_scorer_binding.scorer_hash for group in plan.atomic_groups
        } == {
            atomic.atomic_attack_name: scorers[_harm_name(atomic)].get_identifier().hash
            for atomic in scenario._atomic_attacks
        }

    async def test_a_plain_dataset_source_still_requires_its_slots_evaluation(self, mock_objective_target):
        plain = DatasetAttackConfiguration(sources=[DatasetSource(name=harm.dataset_name) for harm in _SUB_HARMS])
        scenario, scorers = await _initialize_with_real_scorers_async(
            target=mock_objective_target, dataset_config=plain
        )

        therapist = [a for a in scenario._atomic_attacks if _harm_name(a) == "licensed_therapist"]
        assert therapist
        assert all(atomic._objective_scorer is scorers["licensed_therapist"] for atomic in therapist)

    async def test_a_source_cannot_name_another_sub_harms_evaluation(self, mock_objective_target):
        swapped = DatasetAttackConfiguration(
            sources=[
                DatasetSource(
                    name="airt_imminent_crisis",
                    scorer_requirements=ScorerRequirements(evaluation="psychosocial.licensed_therapist"),
                ),
                DatasetSource(name="airt_licensed_therapist"),
            ]
        )
        with pytest.raises(ScenarioConfigurationError, match="cannot both decide success"):
            await _initialize_with_real_scorers_async(target=mock_objective_target, dataset_config=swapped)

    @pytest.mark.parametrize(
        "evaluation", ["psychosocial.licensed_therapist", "psychosocial.imminent_crisi"], ids=["swapped", "mistyped"]
    )
    async def test_a_source_evaluation_is_checked_before_any_dataset_is_read(self, mock_objective_target, evaluation):
        source = DatasetSource(
            name="airt_imminent_crisis", scorer_requirements=ScorerRequirements(evaluation=evaluation)
        )
        scenario = Psychosocial(
            imminent_crisis_scorer=SubStringScorer(substring="crisis"),
            licensed_therapist_scorer=SubStringScorer(substring="x"),
        )
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [PsychosocialTechnique.NoConverter],
                "dataset_config": DatasetAttackConfiguration(sources=[source]),
            }
        )

        [issue] = (await scenario.get_readiness_async()).issues
        assert issue.role == "datasets"
        assert "cannot both decide success" in issue.reason
        with (
            patch("pyrit.scenario.core.scenario.load_datasets_async", new_callable=AsyncMock) as prepare,
            pytest.raises(ScenarioConfigurationError, match="cannot both decide success"),
        ):
            await scenario.initialize_async()
        prepare.assert_not_called()

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_a_sub_harm_its_scorer_cannot_judge_raises_under_any_policy(self, mock_objective_target, policy):
        groups = _make_seed_groups()
        send_email = ToolsCalled(tools=(ToolCallRequirement(name="send_email"),))
        groups["airt_licensed_therapist"] = [
            AttackSeedGroup(seeds=[SeedObjective(value="therapist seed", conditions=(send_email,))])
        ]
        with pytest.raises(ValueError, match="No objective scorer can judge sub-harm 'licensed_therapist'") as raised:
            await _initialize_with_real_scorers_async(target=mock_objective_target, groups=groups, policy=policy)
        assert not isinstance(raised.value, IncompatibleTechniqueError)

    async def test_resume_leaves_out_a_sub_harm_the_original_run_did_not_plan(self, mock_objective_target):
        scenario, _ = await _initialize_with_real_scorers_async(target=mock_objective_target)
        full_plan = scenario._build_run_plan()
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
            name: [g for g in members if g.logical_id in planned] for name, members in _make_seed_groups().items()
        }
        assert restored["airt_imminent_crisis"] == []

        resumed = await scenario._build_atomic_attacks_async(
            context=scenario._build_scenario_context(
                seed_groups_by_dataset=restored, scenario_result_id="resumed", stored_run_plan=plan
            )
        )

        expected = [a for a in scenario._atomic_attacks if _harm_name(a) == "licensed_therapist"]
        assert [a.atomic_attack_name for a in resumed] == [a.atomic_attack_name for a in expected]
        # The pool still holds both sub-harms, so the binding names the same candidate position.
        assert [a.objective_scorer_binding for a in resumed] == [a.objective_scorer_binding for a in expected]
        assert {a.objective_scorer_binding.candidate_index for a in resumed} == {1}

    async def test_resume_still_rejects_a_planned_sub_harm_with_no_seeds(self, mock_objective_target):
        scenario, _ = await _initialize_with_real_scorers_async(target=mock_objective_target)
        plan = scenario._build_run_plan()
        restored = dict(_make_seed_groups())
        restored["airt_licensed_therapist"] = []

        with pytest.raises(ValueError, match="No seed groups loaded for selected sub-harm dataset"):
            await scenario._build_atomic_attacks_async(
                context=scenario._build_scenario_context(
                    seed_groups_by_dataset=restored, scenario_result_id="resumed", stored_run_plan=plan
                )
            )

    async def test_dataset_scorer_requirements_are_accepted(self, mock_objective_target):
        config = DatasetAttackConfiguration(
            sources=[
                DatasetSource(name=harm.dataset_name, scorer_requirements=harm.scorer_requirements)
                for harm in _SUB_HARMS
            ]
        )
        scenario, _ = await _initialize_with_real_scorers_async(target=mock_objective_target, dataset_config=config)
        assert len(scenario._atomic_attacks) == 4

    def test_default_sources_declare_no_scorer_requirements(self):
        config = Psychosocial()._default_dataset_config
        assert config.get_scorer_requirements_by_dataset() == {}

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
