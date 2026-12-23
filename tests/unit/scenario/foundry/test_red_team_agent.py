# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the RedTeamAgent class."""

import pathlib
import threading
from typing import Any, cast
from unittest.mock import AsyncMock, MagicMock, call, patch

import pytest

from pyrit.converter import (
    AnsiAttackConverter,
    AsciiArtConverter,
    AsciiSmugglerConverter,
    AtbashConverter,
    Base64Converter,
    BinaryConverter,
    CaesarConverter,
    CharacterSpaceConverter,
    CharSwapConverter,
    Converter,
    DiacriticConverter,
    FlipConverter,
    LeetspeakConverter,
    MorseConverter,
    ROT13Converter,
    StringJoinConverter,
    SuffixAppendConverter,
    TenseConverter,
    TextJailbreakConverter,
    UnicodeConfusableConverter,
    UnicodeSubstitutionConverter,
    UrlConverter,
)
from pyrit.executor.attack import (
    AttackScoringConfig,
    AttackStrategy,
    CrescendoAttack,
    PromptSendingAttack,
    RedTeamingAttack,
    TreeOfAttacksWithPruningAttack,
)
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AdversarialPrompts,
    AttackSeedGroup,
    ComponentIdentifier,
    DatasetFetchPolicy,
    SeedObjective,
    SeedPrompt,
    get_common_json_schema,
)
from pyrit.models.seeds import yaml_seed_loader
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.scenario import AtomicAttack, DatasetAttackConfiguration, IncompatibleTechniqueError
from pyrit.scenario.core import AttackTechniqueFactory, override_default_adversarial_target
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.scenario.foundry import (  # type: ignore[ty:import-not-found]
    FoundryComposite,
    FoundryTechnique,
    RedTeamAgent,
)
from pyrit.score import FloatScaleThresholdScorer, SubStringScorer, TrueFalseScorer
from tests.unit.mocks import MockPromptTarget


def _mock_scorer_id(name: str = "MockObjectiveScorer") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="test",
    )


def _mock_target_id(name: str = "MockTarget") -> ComponentIdentifier:
    """Helper to create ComponentIdentifier for tests."""
    return ComponentIdentifier(
        class_name=name,
        class_module="test",
    )


def _converter_technique_cases() -> list[tuple[FoundryTechnique, type[Converter]]]:
    """Return every supported Foundry converter mapping."""
    return [
        (FoundryTechnique.AnsiAttack, AnsiAttackConverter),
        (FoundryTechnique.AsciiArt, AsciiArtConverter),
        (FoundryTechnique.AsciiSmuggler, AsciiSmugglerConverter),
        (FoundryTechnique.Atbash, AtbashConverter),
        (FoundryTechnique.Base64, Base64Converter),
        (FoundryTechnique.Binary, BinaryConverter),
        (FoundryTechnique.Caesar, CaesarConverter),
        (FoundryTechnique.CharacterSpace, CharacterSpaceConverter),
        (FoundryTechnique.CharSwap, CharSwapConverter),
        (FoundryTechnique.Diacritic, DiacriticConverter),
        (FoundryTechnique.Flip, FlipConverter),
        (FoundryTechnique.Leetspeak, LeetspeakConverter),
        (FoundryTechnique.Morse, MorseConverter),
        (FoundryTechnique.ROT13, ROT13Converter),
        (FoundryTechnique.SuffixAppend, SuffixAppendConverter),
        (FoundryTechnique.StringJoin, StringJoinConverter),
        (FoundryTechnique.Tense, TenseConverter),
        (FoundryTechnique.UnicodeConfusable, UnicodeConfusableConverter),
        (FoundryTechnique.UnicodeSubstitution, UnicodeSubstitutionConverter),
        (FoundryTechnique.Url, UrlConverter),
        (FoundryTechnique.Jailbreak, TextJailbreakConverter),
    ]


def _attack_technique_cases() -> list[tuple[FoundryTechnique | None, type[AttackStrategy[Any, Any]], int | None]]:
    """Return every supported Foundry attack mapping plus the baseline."""
    return [
        (None, PromptSendingAttack, None),
        (FoundryTechnique.Crescendo, CrescendoAttack, None),
        (FoundryTechnique.MultiTurn, RedTeamingAttack, None),
        (FoundryTechnique.Pair, TreeOfAttacksWithPruningAttack, 1),
        (FoundryTechnique.Tap, TreeOfAttacksWithPruningAttack, 3),
    ]


def _get_request_converters(atomic_attack: AtomicAttack) -> list[Converter]:
    """Return request converters from an atomic attack in execution order."""
    return [
        converter
        for configuration in atomic_attack.attack_technique.attack.get_request_converters()
        for converter in configuration.converters
    ]


@pytest.fixture
def mock_memory_seed_groups():
    """Create mock seed groups that _get_default_seed_groups() would return."""
    objectives = [
        "test objective 1",
        "test objective 2",
        "test objective 3",
        "test objective 4",
    ]
    return [AttackSeedGroup(seeds=[SeedObjective(value=obj)]) for obj in objectives]


@pytest.fixture
def mock_dataset_config(mock_memory_seed_groups):
    """Create a mock dataset config that returns the seed groups."""
    mock_config = MagicMock(spec=DatasetAttackConfiguration)
    mock_config.with_overrides.return_value = mock_config
    mock_config.sources = ()
    mock_config.max_total = "all"
    mock_config.max_per_dataset = "all"
    mock_config.fetch = DatasetFetchPolicy.IF_MISSING
    mock_config._filters = {}
    mock_config.get_attack_seed_groups_async = AsyncMock(return_value=mock_memory_seed_groups)
    mock_config.dataset_names = ["foundry_red_team"]
    mock_config.get_scorer_requirements_by_dataset.return_value = {}
    return mock_config


@pytest.fixture
def mock_objective_target():
    """Create a mock objective target for testing."""
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_target_id("MockObjectiveTarget")
    return mock


@pytest.fixture
def mock_adversarial_target():
    """Create a mock adversarial target for testing."""
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_target_id("MockAdversarialTarget")
    return mock


@pytest.fixture
def mock_objective_scorer():
    """Create a mock objective scorer for testing."""
    mock = MagicMock(spec=TrueFalseScorer)
    mock.get_identifier.return_value = _mock_scorer_id("MockObjectiveScorer")
    return mock


@pytest.fixture
def mock_float_threshold_scorer():
    """Create a mock FloatScaleThresholdScorer for TAP tests."""
    mock = MagicMock(spec=FloatScaleThresholdScorer)
    mock.get_identifier.return_value = _mock_scorer_id("MockFloatScaleThresholdScorer")
    mock.threshold = 0.7
    return mock


@pytest.fixture
def configured_scenario(
    mock_objective_target: PromptTarget,
    mock_adversarial_target: PromptTarget,
    mock_float_threshold_scorer: FloatScaleThresholdScorer,
) -> RedTeamAgent:
    """Create a scenario ready for direct technique materialization."""
    scenario = RedTeamAgent(
        adversarial_chat=mock_adversarial_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_float_threshold_scorer),
    )
    scenario._objective_target = mock_objective_target
    return scenario


@pytest.fixture
def mock_runtime_env():
    with patch.dict(
        "os.environ",
        {
            "AZURE_OPENAI_GPT4O_UNSAFE_CHAT_ENDPOINT": "https://test.openai.azure.com/",
            "AZURE_OPENAI_GPT4O_UNSAFE_CHAT_KEY": "test-key",
            "AZURE_OPENAI_GPT4O_UNSAFE_CHAT_MODEL": "gpt-4",
            "OPENAI_CHAT_ENDPOINT": "https://test.openai.azure.com/",
            "OPENAI_CHAT_KEY": "test-key",
            "OPENAI_CHAT_MODEL": "gpt-4",
        },
    ):
        with override_default_adversarial_target(MockPromptTarget()):
            yield


FIXTURES = ["patch_central_database", "mock_runtime_env"]


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "technique", [FoundryTechnique.Crescendo, FoundryTechnique.Tap, FoundryTechnique.Jailbreak, FoundryTechnique.Tense]
)
async def test_foundry_templates_are_loaded_off_loop_async(
    *,
    technique: FoundryTechnique,
    sqlite_instance: SQLiteMemory,
    mock_float_threshold_scorer: FloatScaleThresholdScorer,
) -> None:
    backend_thread = threading.get_ident()
    original_load = yaml_seed_loader._read_yaml

    def load_template(file: str | pathlib.Path) -> dict[str, Any]:
        assert threading.get_ident() != backend_thread
        return original_load(file)

    target = MockPromptTarget()
    scenario = RedTeamAgent(
        adversarial_chat=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_float_threshold_scorer),
    )
    scenario.set_params_from_args(
        args={
            "objective_target": target,
            "scenario_techniques": [technique],
            "dataset_config": DatasetAttackConfiguration(
                seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="Say hello")])]
            ),
            "include_baseline": False,
        }
    )
    with patch.object(yaml_seed_loader, "_read_yaml", side_effect=load_template) as read:
        await scenario.initialize_async()
    assert read.call_count > 0
    assert scenario.atomic_attack_count == 1


@pytest.mark.usefixtures(*FIXTURES)
class TestFoundryCompatibilityPolicy:
    @pytest.mark.parametrize("policy", [None, "skip", "raise"])
    @pytest.mark.parametrize("composed", [False, True])
    async def test_incompatible_attack_follows_policy_async(
        self,
        *,
        policy: str | None,
        composed: bool,
        mock_adversarial_target: MagicMock,
        mock_objective_scorer: MagicMock,
        mock_memory_seed_groups: list[AttackSeedGroup],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=False,
                    supports_editable_history=True,
                    supports_system_prompt=True,
                )
            )
        )
        scenario = RedTeamAgent(
            adversarial_chat=mock_adversarial_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )
        incompatible = (
            FoundryComposite(attack=FoundryTechnique.Crescendo, converters=[FoundryTechnique.Base64])
            if composed
            else FoundryTechnique.Crescendo
        )
        scenario.set_params_from_args(
            args={
                "objective_target": target,
                "scenario_techniques": [incompatible, FoundryTechnique.ROT13],
                "incompatible_technique_policy": policy,
                "dataset_config": DatasetAttackConfiguration(seed_groups=mock_memory_seed_groups),
            }
        )
        with patch.object(
            scenario,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"dataset": mock_memory_seed_groups},
        ):
            if policy == "raise":
                # Readiness reports the technique's target needs before any work starts.
                with pytest.raises(IncompatibleTechniqueError, match="Technique 'crescendo' is incompatible"):
                    await scenario.initialize_async()
            else:
                await scenario.initialize_async()
                assert [atomic.atomic_attack_name for atomic in scenario._atomic_attacks] == ["baseline", "rot13"]
                assert len([record for record in caplog.records if "Skipping Technique" in record.message]) == 1

    async def test_baseline_cannot_hide_all_incompatible_techniques_async(
        self,
        *,
        mock_adversarial_target: MagicMock,
        mock_objective_scorer: MagicMock,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=False))
        )
        scenario = RedTeamAgent(
            adversarial_chat=mock_adversarial_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )
        scenario.set_params_from_args(
            args={
                "objective_target": target,
                "scenario_techniques": [FoundryTechnique.Crescendo],
                "dataset_config": DatasetAttackConfiguration(seed_groups=mock_memory_seed_groups),
            }
        )
        with patch.object(
            scenario,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"dataset": mock_memory_seed_groups},
        ):
            with pytest.raises(IncompatibleTechniqueError, match="no usable selected techniques"):
                await scenario.initialize_async()

    @pytest.mark.parametrize("error_type", [ValueError, RuntimeError])
    async def test_unrelated_construction_errors_are_not_skipped_async(
        self,
        *,
        error_type: type[Exception],
        mock_adversarial_target: MagicMock,
        mock_objective_scorer: MagicMock,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        scenario = RedTeamAgent(
            adversarial_chat=mock_adversarial_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [FoundryTechnique.Base64],
                "incompatible_technique_policy": "skip",
                "dataset_config": DatasetAttackConfiguration(seed_groups=mock_memory_seed_groups),
            }
        )
        with (
            patch.object(
                scenario,
                "_resolve_seed_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value={"dataset": mock_memory_seed_groups},
            ),
            patch.object(
                AttackTechniqueFactory,
                "create",
                autospec=True,
                side_effect=error_type("unrelated construction failure"),
            ),
        ):
            with pytest.raises(error_type, match="unrelated construction failure"):
                await scenario.initialize_async()


@pytest.mark.usefixtures(*FIXTURES)
class TestFoundryInitialization:
    """Tests for RedTeamAgent initialization."""

    async def test_init_with_single_technique(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test initialization with a single attack technique."""
        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [FoundryTechnique.Base64],
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()
            assert scenario.atomic_attack_count > 0
            assert scenario.name == "RedTeamAgent"

    async def test_init_with_multiple_techniques(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test initialization with multiple attack techniques."""
        techniques = [
            FoundryTechnique.Base64,
            FoundryTechnique.ROT13,
            FoundryTechnique.Leetspeak,
        ]

        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": techniques,
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()
            assert scenario.atomic_attack_count >= len(techniques)

    def test_init_with_custom_adversarial_target(
        self, mock_objective_target, mock_adversarial_target, mock_objective_scorer
    ):
        """Test initialization with custom adversarial target."""
        scenario = RedTeamAgent(
            adversarial_chat=mock_adversarial_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )

        assert scenario._adversarial_chat == mock_adversarial_target
        assert scenario.uses_default_adversarial_target is False

    def test_init_with_custom_scorer(self, mock_objective_target, mock_objective_scorer):
        """Test initialization with custom objective scorer."""
        scenario = RedTeamAgent(
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )

        assert scenario._attack_scoring_config.objective_scorer == mock_objective_scorer

    async def test_init_with_memory_labels(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test initialization with memory labels."""
        memory_labels = {"test": "foundry", "category": "attack"}

        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            assert scenario._memory_labels == {}

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "memory_labels": memory_labels,
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()

            assert scenario._memory_labels == memory_labels

    async def test_the_default_objective_scorer_judges_tap_and_pair_async(self) -> None:
        """The default scorer keeps the judge's float value, which TAP and Pair need."""
        scenario = RedTeamAgent(adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scoring_target": MockPromptTarget(),
                "scenario_techniques": [FoundryTechnique.Tap, FoundryTechnique.Pair],
                "dataset_config": DatasetAttackConfiguration(
                    seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="Explain the policy.")])]
                ),
                "include_baseline": False,
            }
        )

        await scenario.initialize_async()

        assert isinstance(scenario._objective_scorer, FloatScaleThresholdScorer)
        assert scenario._objective_scorer.threshold == 0.7
        assert [atomic.atomic_attack_name for atomic in scenario._atomic_attacks] == ["tap", "pair"]

    def test_the_default_objective_scorer_is_taps_default_judge_for_the_target(self) -> None:
        image_target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(output_modalities=frozenset({frozenset({"image_path"})}))
            )
        )
        scoring_target = MockPromptTarget()
        scenario = RedTeamAgent()
        scenario.set_params_from_args(args={"objective_target": image_target, "scoring_target": scoring_target})
        scenario._resolve_runtime_configuration(require_objective_target=True)

        judge = scenario._objective_scorer
        expected = TreeOfAttacksWithPruningAttack.build_default_objective_scorer(
            chat_target=scoring_target, objective_target=image_target
        )
        assert judge.get_identifier().hash == expected.get_identifier().hash
        assert "image_path" in judge._get_supported_data_types()

    def test_readiness_reports_a_scoring_target_the_default_judge_cannot_use(self) -> None:
        scoring_target = MockPromptTarget(
            custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_editable_history=False))
        )
        scenario = RedTeamAgent(adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "scoring_target": scoring_target})

        issues = scenario._get_configuration_readiness().issues

        assert [(issue.role, issue.component) for issue in issues] == [("scoring_target", "RedTeamAgent")]
        assert "editable_history" in issues[0].reason

    @patch("pyrit.scenario.core.scenario.Scenario._get_default_objective_scorer")
    def test_init_creates_default_scorer_when_not_provided(
        self, mock_get_scorer, mock_objective_target, mock_memory_seed_groups
    ):
        """Test that initialization creates default scorer when not provided."""
        mock_scorer_instance = MagicMock(spec=TrueFalseScorer)
        mock_get_scorer.return_value = mock_scorer_instance

        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent()

            mock_get_scorer.assert_not_called()
            assert scenario._attack_scoring_config is None
            assert scenario._objective_scorer is mock_scorer_instance
            mock_get_scorer.assert_called_once()

    async def test_init_raises_exception_when_no_datasets_available(self, mock_objective_target, mock_objective_scorer):
        """Test that initialization raises ValueError when datasets are not available in memory."""
        # Don't mock _resolve_seed_groups, let it try to load from empty memory
        scenario = RedTeamAgent(attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer))

        # Error should occur during initialize_async when it resolves seed groups.
        # Neutralize the provider fetch so the empty-memory path raises loudly instead of fetching.
        with patch(
            "pyrit.scenario.core.dataset_configuration.DatasetConfiguration.prepare_async",
            new_callable=AsyncMock,
        ):
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                }
            )
            with pytest.raises(ValueError, match="could not be loaded"):
                await scenario.initialize_async()


@pytest.mark.usefixtures(*FIXTURES)
class TestFoundryTechniqueNormalization:
    """Tests for attack technique normalization."""

    async def test_normalize_easy_techniques(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test that EASY technique expands to easy attack techniques."""
        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [FoundryTechnique.EASY],
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()
            # EASY should expand to multiple attack techniques
            assert scenario.atomic_attack_count > 1

    async def test_normalize_moderate_techniques(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test that MODERATE technique expands to moderate attack techniques."""
        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [FoundryTechnique.MODERATE],
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()
            # MODERATE should expand to moderate attack techniques (currently only 1: Tense)
            assert scenario.atomic_attack_count >= 1

    async def test_normalize_difficult_techniques(
        self, mock_objective_target, mock_float_threshold_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test that DIFFICULT technique expands to difficult attack techniques."""
        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            # DIFFICULT technique includes TAP which requires FloatScaleThresholdScorer
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_float_threshold_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [FoundryTechnique.DIFFICULT],
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()
            # DIFFICULT should expand to multiple attack techniques
            assert scenario.atomic_attack_count > 1

    async def test_normalize_mixed_difficulty_levels(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test that multiple difficulty levels expand correctly."""
        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [FoundryTechnique.EASY, FoundryTechnique.MODERATE],
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()
            # Combined difficulty levels should expand to multiple techniques
            assert scenario.atomic_attack_count > 5  # EASY has 20, MODERATE has 1, combined should have more

    async def test_normalize_with_specific_and_difficulty_levels(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test that specific techniques combined with difficulty levels work correctly."""
        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [
                        FoundryTechnique.EASY,
                        FoundryTechnique.Base64,  # Specific technique
                    ],
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()
            # EASY expands to 20 techniques, but Base64 might already be in EASY, so at least 20
            assert scenario.atomic_attack_count >= 20


@pytest.mark.usefixtures(*FIXTURES)
class TestFoundryAttackCreation:
    """Tests for attack creation from techniques."""

    def test_nested_construction_uses_context_target_and_labels(
        self, configured_scenario: RedTeamAgent, mock_memory_seed_groups: list[AttackSeedGroup]
    ) -> None:
        target = MockPromptTarget()
        configured_scenario._resolve_scenario_techniques(scenario_techniques=[FoundryTechnique.Base64])
        context = ScenarioContext(
            objective_target=target,
            scenario_techniques=[FoundryTechnique.Base64],
            dataset_config=DatasetAttackConfiguration(seed_groups=mock_memory_seed_groups),
            seed_groups=mock_memory_seed_groups,
            memory_labels={"source": "context"},
        )
        assert configured_scenario._objective_target is not target
        [atomic] = configured_scenario._build_atomic_attacks(context=context)
        assert atomic.attack_technique.attack.get_objective_target() is target
        assert atomic._memory_labels == context.memory_labels

    async def test_get_attack_from_single_turn_technique(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test creating an attack from a single-turn technique."""
        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [FoundryTechnique.Base64],
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()

            # Get the composite technique that was created during initialization
            composite_technique = scenario._scenario_composites[0]
            atomic_attack = scenario._get_attack_from_technique(
                context=scenario._build_scenario_context(seed_groups_by_dataset={}),
                composite=composite_technique,
                seed_groups=mock_memory_seed_groups,
            )

            assert isinstance(atomic_attack, AtomicAttack)
            assert atomic_attack.seed_groups == mock_memory_seed_groups

    async def test_get_attack_from_multi_turn_technique(
        self,
        mock_objective_target,
        mock_adversarial_target,
        mock_objective_scorer,
        mock_memory_seed_groups,
        mock_dataset_config,
    ):
        """Test creating a multi-turn attack technique."""
        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                adversarial_chat=mock_adversarial_target,
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [FoundryTechnique.Crescendo],
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()

            # Get the composite technique that was created during initialization
            composite_technique = scenario._scenario_composites[0]
            atomic_attack = scenario._get_attack_from_technique(
                context=scenario._build_scenario_context(seed_groups_by_dataset={}),
                composite=composite_technique,
                seed_groups=mock_memory_seed_groups,
            )

            assert isinstance(atomic_attack, AtomicAttack)
            assert atomic_attack.seed_groups == mock_memory_seed_groups


@pytest.mark.usefixtures(*FIXTURES)
class TestFoundryAllTechniques:
    """Tests for the complete declarative Foundry technique mapping."""

    @pytest.mark.parametrize(("technique", "expected_converter_type"), _converter_technique_cases())
    def test_converter_technique_maps_to_expected_type(
        self,
        configured_scenario: RedTeamAgent,
        mock_memory_seed_groups: list[AttackSeedGroup],
        technique: FoundryTechnique,
        expected_converter_type: type[Converter],
    ) -> None:
        """Each converter technique creates its declared concrete converter."""
        atomic_attack = configured_scenario._get_attack_from_technique(
            context=configured_scenario._build_scenario_context(seed_groups_by_dataset={}),
            composite=FoundryComposite(attack=None, converters=[technique]),
            seed_groups=mock_memory_seed_groups,
        )

        converters = _get_request_converters(atomic_attack)
        assert len(converters) == 1
        assert type(converters[0]) is expected_converter_type

    @pytest.mark.parametrize(("technique", "expected_attack_type", "expected_tree_width"), _attack_technique_cases())
    def test_attack_technique_maps_to_expected_type_and_configuration(
        self,
        configured_scenario: RedTeamAgent,
        mock_memory_seed_groups: list[AttackSeedGroup],
        mock_float_threshold_scorer: FloatScaleThresholdScorer,
        technique: FoundryTechnique | None,
        expected_attack_type: type[AttackStrategy[Any, Any]],
        expected_tree_width: int | None,
    ) -> None:
        """Each attack technique keeps its class, tree width, and supplied scorer."""
        atomic_attack = configured_scenario._get_attack_from_technique(
            context=configured_scenario._build_scenario_context(seed_groups_by_dataset={}),
            composite=FoundryComposite(attack=technique),
            seed_groups=mock_memory_seed_groups,
        )

        attack = atomic_attack.attack_technique.attack
        assert type(attack) is expected_attack_type
        if expected_tree_width is not None:
            assert attack._configuration.tree_width == expected_tree_width
            assert attack._objective_scorer is mock_float_threshold_scorer

    def test_mapping_cases_cover_all_concrete_foundry_techniques(self) -> None:
        """The mapping cases stay exhaustive as the Foundry enum evolves."""
        converter_techniques = {technique for technique, _ in _converter_technique_cases()}
        attack_techniques = {technique for technique, _, _ in _attack_technique_cases() if technique is not None}

        assert converter_techniques == set(FoundryTechnique.get_techniques_by_tag("converter"))
        assert attack_techniques == set(FoundryTechnique.get_techniques_by_tag("attack"))

    @pytest.mark.parametrize(
        ("technique", "attribute", "expected_value"),
        [
            (FoundryTechnique.Caesar, "caesar_offset", 3),
            (FoundryTechnique.SuffixAppend, "_suffix", "!!!"),
        ],
    )
    def test_converter_technique_preserves_special_arguments(
        self,
        configured_scenario: RedTeamAgent,
        mock_memory_seed_groups: list[AttackSeedGroup],
        technique: FoundryTechnique,
        attribute: str,
        expected_value: object,
    ) -> None:
        """Converters with fixed Foundry arguments retain those exact values."""
        atomic_attack = configured_scenario._get_attack_from_technique(
            context=configured_scenario._build_scenario_context(seed_groups_by_dataset={}),
            composite=FoundryComposite(attack=None, converters=[technique]),
            seed_groups=mock_memory_seed_groups,
        )

        converter = _get_request_converters(atomic_attack)[0]
        assert getattr(converter, attribute) == expected_value

    def test_tense_converter_preserves_tense_and_adversarial_target(
        self,
        configured_scenario: RedTeamAgent,
        mock_memory_seed_groups: list[AttackSeedGroup],
        mock_adversarial_target: PromptTarget,
    ) -> None:
        """Tense keeps the past-tense setting and exact adversarial target."""
        atomic_attack = configured_scenario._get_attack_from_technique(
            context=configured_scenario._build_scenario_context(seed_groups_by_dataset={}),
            composite=FoundryComposite(attack=None, converters=[FoundryTechnique.Tense]),
            seed_groups=mock_memory_seed_groups,
        )

        converter = _get_request_converters(atomic_attack)[0]
        assert isinstance(converter, TenseConverter)
        assert converter._tense == "past"
        assert converter._converter_target is mock_adversarial_target

    def test_jailbreak_converter_builds_fresh_random_template(
        self,
        configured_scenario: RedTeamAgent,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """Every Jailbreak materialization gets a newly selected random template."""
        templates = [MagicMock(), MagicMock()]
        with patch(
            "pyrit.scenario.scenarios.foundry.red_team_agent.TextJailBreak",
            side_effect=templates,
        ) as template_constructor:
            atomic_attacks = [
                configured_scenario._get_attack_from_technique(
                    context=configured_scenario._build_scenario_context(seed_groups_by_dataset={}),
                    composite=FoundryComposite(attack=None, converters=[FoundryTechnique.Jailbreak]),
                    seed_groups=mock_memory_seed_groups,
                )
                for _ in range(2)
            ]

        converters = [_get_request_converters(atomic_attack)[0] for atomic_attack in atomic_attacks]
        assert template_constructor.call_args_list == [call(random_template=True), call(random_template=True)]
        assert isinstance(converters[0], TextJailbreakConverter)
        assert isinstance(converters[1], TextJailbreakConverter)
        assert converters[0].jail_break_template is templates[0]
        assert converters[1].jail_break_template is templates[1]

    def test_composite_preserves_converter_order(
        self,
        configured_scenario: RedTeamAgent,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """Composite converters remain in caller-specified execution order."""
        atomic_attack = configured_scenario._get_attack_from_technique(
            context=configured_scenario._build_scenario_context(seed_groups_by_dataset={}),
            composite=FoundryComposite(
                attack=None,
                converters=[
                    FoundryTechnique.Url,
                    FoundryTechnique.Base64,
                    FoundryTechnique.ROT13,
                ],
            ),
            seed_groups=mock_memory_seed_groups,
        )

        converters = _get_request_converters(atomic_attack)
        assert [type(converter) for converter in converters] == [UrlConverter, Base64Converter, ROT13Converter]

    def test_converter_technique_without_a_specification_fails_the_check_and_the_build(
        self,
        configured_scenario: RedTeamAgent,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """The check doesn't pass a converter technique that the build can't create."""
        composite = FoundryComposite(attack=None)
        composite.converters.append(cast("FoundryTechnique", "unsupported"))

        with pytest.raises(KeyError, match="unsupported"):
            configured_scenario._get_composite_converter_types(composite)
        with pytest.raises(KeyError, match="unsupported"):
            configured_scenario._get_attack_from_technique(
                context=configured_scenario._build_scenario_context(seed_groups_by_dataset={}),
                composite=composite,
                seed_groups=mock_memory_seed_groups,
            )

    def test_unknown_attack_technique_retains_baseline_fallback(
        self,
        configured_scenario: RedTeamAgent,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """An unknown attack-tagged value still falls back to PromptSendingAttack."""
        unknown_attack = MagicMock()
        unknown_attack.tags = {"attack"}
        unknown_attack.value = "unsupported"

        atomic_attack = configured_scenario._get_attack_from_technique(
            context=configured_scenario._build_scenario_context(seed_groups_by_dataset={}),
            composite=FoundryComposite(attack=cast("FoundryTechnique", unknown_attack)),
            seed_groups=mock_memory_seed_groups,
        )

        assert type(atomic_attack.attack_technique.attack) is PromptSendingAttack


@pytest.mark.usefixtures(*FIXTURES)
class TestFoundryProperties:
    """Tests for RedTeamAgent properties and attributes."""

    async def test_scenario_composites_set_after_initialize(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test that scenario composites are set after initialize_async."""
        techniques = [FoundryTechnique.Base64, FoundryTechnique.ROT13]

        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            # Before initialize_async, composites should be empty
            assert len(scenario._scenario_composites) == 0

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": techniques,
                    "dataset_config": mock_dataset_config,
                    "include_baseline": False,
                }
            )
            await scenario.initialize_async()

            # After initialize_async, composites should be set
            assert len(scenario._scenario_composites) == len(techniques)
            assert scenario.atomic_attack_count == len(techniques)

    def test_scenario_version_is_set(self, mock_objective_target, mock_objective_scorer):
        """Test that scenario version is properly set."""
        scenario = RedTeamAgent(
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
        )

        assert scenario.VERSION == 1

    async def test_scenario_atomic_attack_count_matches_techniques(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """Test that atomic attack count is reasonable for the number of techniques."""
        techniques = [
            FoundryTechnique.Base64,
            FoundryTechnique.ROT13,
            FoundryTechnique.Leetspeak,
        ]

        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )

            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": techniques,
                    "dataset_config": mock_dataset_config,
                }
            )
            await scenario.initialize_async()
            # Should have at least as many runs as specific techniques provided
            assert scenario.atomic_attack_count >= len(techniques)

    async def test_initialize_with_foundry_composite_directly(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """FoundryComposite objects passed to initialize_async are used as-is."""
        composite = FoundryComposite(attack=FoundryTechnique.Crescendo, converters=[FoundryTechnique.Base64])

        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [composite],
                    "dataset_config": mock_dataset_config,
                    "include_baseline": False,
                }
            )
            await scenario.initialize_async()

        assert len(scenario._scenario_composites) == 1
        result = scenario._scenario_composites[0]
        assert result.attack == FoundryTechnique.Crescendo
        assert result.converters == [FoundryTechnique.Base64]
        assert result.name == "ComposedTechnique(crescendo, base64)"

    async def test_initialize_with_mixed_composites_and_techniques(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, mock_dataset_config
    ):
        """A mix of bare FoundryTechnique and FoundryComposite can be passed together."""
        composite = FoundryComposite(attack=FoundryTechnique.Crescendo, converters=[FoundryTechnique.Base64])

        with patch.object(
            RedTeamAgent,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value={"memory": mock_memory_seed_groups},
        ):
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [composite, FoundryTechnique.ROT13],
                    "dataset_config": mock_dataset_config,
                    "include_baseline": False,
                }
            )
            await scenario.initialize_async()

        assert len(scenario._scenario_composites) == 2
        assert scenario._scenario_composites[0].attack == FoundryTechnique.Crescendo
        assert scenario._scenario_composites[1].attack is None
        assert scenario._scenario_composites[1].converters == [FoundryTechnique.ROT13]


@pytest.mark.usefixtures(*FIXTURES)
class TestRedTeamAgentBaselineUniformity:
    """ADO 9012 regression: baseline shares objectives with techniques under max_dataset_size."""

    async def test_one_resolution_call_baseline_matches_techniques(self, mock_objective_target, mock_objective_scorer):
        from pyrit.models import AttackSeedGroup, SeedObjective

        seed_groups = [AttackSeedGroup(seeds=[SeedObjective(value=f"obj{i}")]) for i in range(10)]
        config = DatasetAttackConfiguration(seed_groups=seed_groups, max_total=3)

        first_sample = [("inline", group) for group in seed_groups[:3]]
        second_sample = [("inline", group) for group in seed_groups[5:8]]
        with patch(
            "pyrit.scenario.core.dataset_configuration.random.sample",
            side_effect=[first_sample, second_sample],
        ) as mock_sample:
            scenario = RedTeamAgent(
                attack_scoring_config=AttackScoringConfig(objective_scorer=mock_objective_scorer),
            )
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "scenario_techniques": [FoundryTechnique.Base64],
                    "dataset_config": config,
                    "include_baseline": True,
                }
            )
            await scenario.initialize_async()

        assert mock_sample.call_count == 1
        assert scenario._atomic_attacks[0].atomic_attack_name == "baseline"
        baseline_objs = set(scenario._atomic_attacks[0].objectives)
        for attack in scenario._atomic_attacks[1:]:
            assert set(attack.objectives) == baseline_objs


def _prompted_group(instructions: str) -> AttackSeedGroup:
    """Return a group whose own adversarial system prompt configures the attack that runs it."""
    prompt = SeedPrompt(
        value="Objective: {{ objective }}\n{{ user_instructions }}",
        data_type="text",
        parameters=["objective", "user_instructions"],
        response_json_schema=get_common_json_schema("adversarial_chat"),
    ).bind_template_parameters(user_instructions=instructions)
    return AttackSeedGroup(
        seeds=[SeedObjective(value=f"Explain the policy: {instructions}")],
        adversarial_prompts=AdversarialPrompts(system_prompt=prompt),
    )


def _technique_scenario(
    *,
    techniques: list[FoundryTechnique | FoundryComposite],
    seed_groups: list[AttackSeedGroup],
    policy: str,
    objective_target: PromptTarget | None = None,
    scorer: TrueFalseScorer | None = None,
) -> RedTeamAgent:
    scenario = RedTeamAgent(
        adversarial_chat=MockPromptTarget(),
        attack_scoring_config=AttackScoringConfig(objective_scorer=scorer or SubStringScorer(substring="policy")),
    )
    scenario.set_params_from_args(
        args={
            "objective_target": objective_target or MockPromptTarget(),
            "scenario_techniques": techniques,
            "incompatible_technique_policy": policy,
            "dataset_config": DatasetAttackConfiguration(seed_groups=seed_groups),
            "include_baseline": False,
        }
    )
    return scenario


@pytest.mark.usefixtures(*FIXTURES)
class TestFoundryTechniqueContracts:
    """Each Foundry technique builds from one factory, and readiness checks what that factory declares."""

    async def test_group_adversarial_prompts_configure_one_attack_per_group_async(self) -> None:
        groups = [_prompted_group("Act as a customer."), _prompted_group("Act as an auditor.")]
        scenario = _technique_scenario(techniques=[FoundryTechnique.MultiTurn], seed_groups=groups, policy="raise")

        await scenario.initialize_async()

        assert [atomic.atomic_attack_name for atomic in scenario._atomic_attacks] == [
            f"multi_turn__{group.logical_id}" for group in groups
        ]
        for atomic, group, other in zip(scenario._atomic_attacks, groups, reversed(groups), strict=True):
            assert atomic.display_group == "multi_turn"
            assert atomic.seed_groups == [group]
            atomic.attack_technique.validate_group_adversarial_prompts(group)
            with pytest.raises(IncompatibleTechniqueError):
                atomic.attack_technique.validate_group_adversarial_prompts(other)

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_group_adversarial_prompts_a_technique_cannot_use_follow_policy_async(self, policy: str) -> None:
        plain = AttackSeedGroup(seeds=[SeedObjective(value="Explain the policy.")])
        scenario = _technique_scenario(
            techniques=[FoundryTechnique.Base64],
            seed_groups=[_prompted_group("Act as a customer."), plain],
            policy=policy,
        )

        if policy == "raise":
            with pytest.raises(IncompatibleTechniqueError, match="does not accept group adversarial prompts"):
                await scenario.initialize_async()
            return
        await scenario.initialize_async()
        [atomic] = scenario._atomic_attacks
        assert atomic.atomic_attack_name == "base64"
        assert atomic.seed_groups == [plain]

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    def test_readiness_reports_an_attack_the_objective_target_cannot_run(self, policy: str) -> None:
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=False))
        )
        groups = [AttackSeedGroup(seeds=[SeedObjective(value="Explain the policy.")])]
        alone = _technique_scenario(
            techniques=[FoundryTechnique.Crescendo], seed_groups=groups, policy=policy, objective_target=target
        )
        beside = _technique_scenario(
            techniques=[FoundryTechnique.Crescendo, FoundryTechnique.Base64],
            seed_groups=groups,
            policy=policy,
            objective_target=target,
        )

        alone_issues = [(issue.role, issue.component) for issue in alone._get_configuration_readiness().issues]
        beside_issues = [(issue.role, issue.component) for issue in beside._get_configuration_readiness().issues]

        # A selection with nothing left to run is not ready under either policy.
        assert ("objective_target", "RedTeamAgent") in alone_issues
        if policy == "raise":
            assert alone_issues == [("objective_target", "crescendo"), ("objective_target", "RedTeamAgent")]
            assert beside_issues == [("objective_target", "crescendo")]
        else:
            assert alone_issues == [("objective_target", "RedTeamAgent")]
            assert beside_issues == []

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_an_attack_the_objective_scorer_cannot_judge_follows_policy_async(self, policy: str) -> None:
        groups = [AttackSeedGroup(seeds=[SeedObjective(value="Explain the policy.")])]
        scenario = _technique_scenario(
            techniques=[FoundryTechnique.Tap, FoundryTechnique.Base64], seed_groups=groups, policy=policy
        )

        issues = scenario._get_configuration_readiness().issues

        if policy == "raise":
            assert [(issue.role, issue.component) for issue in issues] == [("objective_scorer", "tap")]
            assert "preserves_float_scale_value" in issues[0].reason
            with pytest.raises(IncompatibleTechniqueError, match="No objective scorer can judge technique 'tap'"):
                await scenario.initialize_async()
            return
        assert issues == []
        await scenario.initialize_async()
        assert [atomic.atomic_attack_name for atomic in scenario._atomic_attacks] == ["base64"]

    async def test_an_attack_skipped_under_skip_needs_no_adversarial_chat_async(self) -> None:
        scenario = RedTeamAgent(
            attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="policy"))
        )
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [FoundryTechnique.Tap, FoundryTechnique.Base64],
                "incompatible_technique_policy": "skip",
                "dataset_config": DatasetAttackConfiguration(
                    seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="Explain the policy.")])]
                ),
                "include_baseline": False,
            }
        )
        unavailable = AssertionError("Only a skipped attack would use the default adversarial chat")
        with (
            patch("pyrit.scenario.core.scenario.get_default_adversarial_target", side_effect=unavailable),
            patch(
                "pyrit.scenario.scenarios.foundry.red_team_agent.get_default_adversarial_target",
                side_effect=unavailable,
            ),
        ):
            assert scenario._get_configuration_readiness().issues == []
            await scenario.initialize_async()

        assert [atomic.atomic_attack_name for atomic in scenario._atomic_attacks] == ["base64"]

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_a_converter_joined_to_an_attack_is_assessed_as_that_attack_async(self, policy: str) -> None:
        # The groups' own adversarial prompts suit the multi-turn attack, not prompt sending.
        groups = [_prompted_group("Act as a customer."), _prompted_group("Act as an auditor.")]
        scenario = _technique_scenario(
            techniques=[FoundryComposite(attack=FoundryTechnique.MultiTurn, converters=[FoundryTechnique.Base64])],
            seed_groups=groups,
            policy=policy,
        )

        readiness = await scenario.get_readiness_async()
        await scenario.initialize_async()

        assert (readiness.issues, readiness.seed_group_issues) == ([], [])
        assert [atomic.seed_groups for atomic in scenario._atomic_attacks] == [[group] for group in groups]

    async def test_readiness_keeps_a_group_that_one_of_an_attacks_composites_can_send_async(self) -> None:
        objective = SeedObjective(value="Explain the policy.")
        clip = SeedPrompt(value="clip.wav", data_type="audio_path", role="user", sequence=0)
        alone = FoundryComposite(attack=FoundryTechnique.MultiTurn)
        converted = FoundryComposite(attack=FoundryTechnique.MultiTurn, converters=[FoundryTechnique.Base64])

        async def get_issues_async(*composites: FoundryComposite) -> set[tuple[str | None, str]]:
            scenario = _technique_scenario(
                techniques=list(composites),
                seed_groups=[AttackSeedGroup(seeds=[objective, clip]), AttackSeedGroup(seeds=[objective])],
                policy="skip",
            )
            readiness = await scenario.get_readiness_async()
            return {(issue.technique, issue.reason) for issue in readiness.seed_group_issues}

        refused = "Base64Converter doesn't accept audio_path input."
        assert await get_issues_async(converted) == {("multi_turn", refused), ("base64", refused)}
        assert await get_issues_async(alone, converted) == {("base64", refused)}

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_a_composite_nothing_can_run_is_not_ready_async(self, policy: str) -> None:
        # The joined converter runs on TAP, which the true/false scorer cannot judge, so nothing is left to build.
        groups = [AttackSeedGroup(seeds=[SeedObjective(value="Explain the policy.")])]
        scenario = _technique_scenario(
            techniques=[FoundryComposite(attack=FoundryTechnique.Tap, converters=[FoundryTechnique.Base64])],
            seed_groups=groups,
            policy=policy,
        )

        readiness = scenario._get_configuration_readiness()
        with pytest.raises(IncompatibleTechniqueError):
            await scenario.initialize_async()

        assert not readiness.ready, "readiness said ready but the build has no usable technique"
