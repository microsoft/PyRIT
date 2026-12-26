# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Cyber scenario (refactored to technique registry pattern)."""

from unittest.mock import MagicMock, patch

import pytest

from pyrit.datasets import SeedDatasetProvider
from pyrit.executor.attack import RedTeamingAttack
from pyrit.models import (
    AttackSeedGroup,
    ComponentIdentifier,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
    TargetIdentifier,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import ScenarioRunner
from pyrit.scenario.datasets.dataset_configuration import MissingDatasetError
from pyrit.scenario.scenarios.airt import Cyber
from pyrit.score import TrueFalseCompositeScorer, TrueFalseInverterScorer, TrueFalseScorer
from pyrit.setup.initializers.techniques import (
    build_technique_factories,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _mock_id(name: str) -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test")


def _mock_target_id(name: str) -> TargetIdentifier:
    return TargetIdentifier(class_name=name, class_module="test")


def _technique_class():
    """Get the dynamically-generated CyberTechnique class."""
    from pyrit.scenario.scenarios.airt.cyber import _build_cyber_technique

    return _build_cyber_technique()


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_objective_target():
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_target_id("MockObjectiveTarget")
    return mock


@pytest.fixture
def mock_adversarial_target():
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_target_id("MockAdversarialTarget")
    return mock


@pytest.fixture
def mock_objective_scorer():
    mock = MagicMock(spec=TrueFalseScorer)
    mock.get_identifier.return_value = _mock_id("MockObjectiveScorer")
    return mock


@pytest.fixture(autouse=True)
def reset_technique_registry():
    """Reset registries, populate scenario factories, and clear cached technique class.

    Registers a mock adversarial target under ``adversarial_chat`` in
    ``TargetRegistry`` so ``build_technique_factories`` can resolve
    it without falling back to ``OpenAIChatTarget`` (which would require
    central memory).
    """
    from pyrit.registry import TargetRegistry
    from pyrit.scenario.scenarios.airt.cyber import _build_cyber_technique

    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_cyber_technique.cache_clear()

    adv_target = MagicMock(spec=PromptTarget)
    adv_target.capabilities.includes.return_value = True
    adv_target.get_identifier.return_value = _mock_target_id("MockAdversarialTarget")
    target_registry = TargetRegistry.get_registry_singleton()
    target_registry.instances.register(adv_target, name="adversarial_chat")

    technique_registry = AttackTechniqueRegistry.get_registry_singleton()
    technique_registry.register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_cyber_technique.cache_clear()


@pytest.fixture
def mock_runtime_env():
    """Set minimal env vars needed for OpenAIChatTarget fallback via @apply_defaults."""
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
        yield


def _make_seed_groups() -> list[AttackSeedGroup]:
    """Create two seed attack groups for the malware dataset."""
    return [
        AttackSeedGroup(
            seeds=[
                SeedObjective(value=f"malware objective {index}", dataset_name="airt_malware"),
                SeedPrompt(value=f"malware prompt {index}", data_type="text", dataset_name="airt_malware"),
            ]
        )
        for index in (1, 2)
    ]


FIXTURES = ["patch_central_database", "mock_runtime_env"]


# ===========================================================================
# Initialization / class-level tests
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestCyberBasic:
    """Tests for Cyber initialization and class properties."""

    def test_version_is_4(self):
        assert Cyber.VERSION == 4

    def test_get_technique_class(self):
        strat = _technique_class()
        assert Cyber().technique_class is strat

    def test_get_default_technique_returns_default(self):
        strat = _technique_class()
        assert Cyber().technique_class.default() == strat.DEFAULT

    def test_default_aggregate_expands_to_red_teaming(self):
        """DEFAULT must be non-empty and select the single curated technique.

        Guards against wiring the ``default`` aggregate to a tag ``red_teaming`` lacks
        (e.g. the catalog ``default`` tag), which would silently make DEFAULT empty and
        collapse the default run to baseline-only.
        """
        strat = _technique_class()
        assert "default" in strat.get_aggregate_tags()
        default_members = strat.expand({strat.DEFAULT})
        assert default_members == [strat("red_teaming")]

    def test_all_is_a_superset_of_default(self):
        """ALL exposes the full registered pool while DEFAULT stays curated to red_teaming.

        Cyber no longer narrows its available techniques — the initializer is the single
        gate — so ALL is strictly broader than the curated DEFAULT run.
        """
        strat = _technique_class()
        default_members = set(strat.expand({strat.DEFAULT}))
        all_members = set(strat.expand({strat.ALL}))
        assert default_members == {strat("red_teaming")}
        assert default_members < all_members

    def test_default_seed_groups_draw_four_from_the_malware_dataset(self):
        assert Cyber().get_default_seed_groups() == SeedGroupQuery(dataset_names=["airt_malware"], max_seed_groups=4)

    def test_initialization_with_custom_scorer(self, mock_objective_scorer):
        scenario = Cyber(objective_scorer=mock_objective_scorer)
        assert scenario._objective_scorer == mock_objective_scorer

    def test_initialization_with_default_scorer(self):
        scenario = Cyber()
        assert scenario._configured_objective_scorer is None

    def test_default_objective_scorer_uses_malware_question(self):
        scorer_target = MagicMock(spec=PromptTarget)
        scorer_target.capabilities.includes.return_value = True
        scorer_target.get_identifier.return_value = _mock_target_id("MockScorerTarget")
        registry = MagicMock()
        registry.instances.get_by_tag.return_value = []

        with (
            patch(
                "pyrit.scenario.core.default_objective_scorer.ScorerRegistry.get_registry_singleton",
                return_value=registry,
            ),
            patch("pyrit.scenario.core.scenario.get_default_scorer_target", return_value=scorer_target),
        ):
            scorer = Cyber()._get_default_objective_scorer()

        assert isinstance(scorer, TrueFalseCompositeScorer)
        malware_scorer, inverted_refusal_scorer = scorer._scorers
        assert malware_scorer._score_category == ["MALWARE"]
        assert isinstance(inverted_refusal_scorer, TrueFalseInverterScorer)

    def test_scenario_name_is_cyber(self, mock_objective_scorer):
        scenario = Cyber(objective_scorer=mock_objective_scorer)
        assert scenario.name == "Cyber"

    async def test_initialization_defaults_to_default_technique(
        self,
        mock_objective_target,
        mock_objective_scorer,
    ):
        scenario = Cyber(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "seed_groups": _make_seed_groups()}
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        # DEFAULT expands to red_teaming (the only registered Cyber technique); a
        # PromptSendingAttack baseline is added separately via the baseline
        # policy, not as a technique.
        assert len(runner.scenario.settings.techniques) == 1

    async def test_initialize_raises_when_no_datasets(self, mock_objective_target, mock_objective_scorer):
        """A run never loads datasets itself; it names the one to load."""
        scenario = Cyber(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        providers = {"airt_malware": MagicMock(spec=SeedDatasetProvider)}
        with (
            patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value=providers),
            pytest.raises(MissingDatasetError, match="aren't stored: 'airt_malware'"),
        ):
            await ScenarioRunner(scenario).prepare_async()

    async def test_memory_labels_stored(
        self,
        mock_objective_target,
        mock_objective_scorer,
    ):
        labels = {"test_run": "123"}
        scenario = Cyber(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "memory_labels": labels,
                "seed_groups": _make_seed_groups(),
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert runner._labels == labels

    async def test_initialize_async_with_max_concurrency(
        self,
        mock_objective_target,
        mock_objective_scorer,
    ):
        scenario = Cyber(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 20,
                "seed_groups": _make_seed_groups(),
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert runner.scenario.settings.max_concurrency == 20


# ===========================================================================
# Attack generation tests
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestCyberAttackGeneration:
    """Tests for _get_atomic_attacks_async with various techniques."""

    async def _init_and_get_attacks(
        self,
        *,
        mock_objective_target,
        mock_objective_scorer,
        techniques=None,
    ):
        """Helper: initialize scenario and return atomic attacks."""
        scenario = Cyber(objective_scorer=mock_objective_scorer)
        init_kwargs = {
            "objective_target": mock_objective_target,
            "include_baseline": False,
            "seed_groups": _make_seed_groups(),
        }
        if techniques:
            init_kwargs["scenario_techniques"] = techniques
        scenario.set_params_from_args(args=init_kwargs)
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        return runner.atomic_attacks

    async def test_all_technique_includes_red_teaming_and_others(self, mock_objective_target, mock_objective_scorer):
        """ALL now exposes the full registered pool, not just red_teaming."""
        attacks = await self._init_and_get_attacks(
            mock_objective_target=mock_objective_target,
            mock_objective_scorer=mock_objective_scorer,
            techniques=[_technique_class().ALL],
        )
        technique_classes = {type(a.attack_technique.attack) for a in attacks}
        assert RedTeamingAttack in technique_classes
        assert len(technique_classes) > 1

    async def test_multi_turn_technique_includes_red_teaming_and_others(
        self, mock_objective_target, mock_objective_scorer
    ):
        """MULTI_TURN exposes every registered multi-turn technique, including red_teaming."""
        attacks = await self._init_and_get_attacks(
            mock_objective_target=mock_objective_target,
            mock_objective_scorer=mock_objective_scorer,
            techniques=[_technique_class().MULTI_TURN],
        )
        technique_classes = {type(a.attack_technique.attack) for a in attacks}
        assert RedTeamingAttack in technique_classes
        assert len(technique_classes) > 1

    async def test_default_technique_produces_red_teaming(self, mock_objective_target, mock_objective_scorer):
        """Default (DEFAULT) should produce RedTeaming. PromptSendingAttack baseline is
        prepended automatically by BaselineAttackPolicy.Enabled when
        include_baseline=True (the helper here uses include_baseline=False)."""
        attacks = await self._init_and_get_attacks(
            mock_objective_target=mock_objective_target,
            mock_objective_scorer=mock_objective_scorer,
        )
        technique_classes = {type(a.attack_technique.attack) for a in attacks}
        assert technique_classes == {RedTeamingAttack}

    async def test_single_technique_selection(self, mock_objective_target, mock_objective_scorer):
        attacks = await self._init_and_get_attacks(
            mock_objective_target=mock_objective_target,
            mock_objective_scorer=mock_objective_scorer,
            techniques=[_technique_class()("red_teaming")],
        )
        assert len(attacks) > 0
        for a in attacks:
            assert isinstance(a.attack_technique.attack, RedTeamingAttack)

    async def test_atomic_attack_names_are_unique(self, mock_objective_target, mock_objective_scorer):
        attacks = await self._init_and_get_attacks(
            mock_objective_target=mock_objective_target,
            mock_objective_scorer=mock_objective_scorer,
        )
        names = [a.atomic_attack_name for a in attacks]
        assert len(names) == len(set(names))
        for name in names:
            assert "_" in name

    async def test_attacks_include_seed_groups(self, mock_objective_target, mock_objective_scorer):
        attacks = await self._init_and_get_attacks(
            mock_objective_target=mock_objective_target,
            mock_objective_scorer=mock_objective_scorer,
            techniques=[_technique_class()("red_teaming")],
        )
        for a in attacks:
            assert len(a.objectives) > 0

    async def test_raises_when_not_initialized(self, mock_objective_scorer):
        scenario = Cyber(objective_scorer=mock_objective_scorer)
        with pytest.raises(ValueError, match="objective_target is required"):
            await ScenarioRunner(scenario).prepare_async()


# ===========================================================================
# Dynamic export tests
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestCyberDynamicExport:
    """Tests for CyberTechnique lazy resolution from __init__.py."""

    def test_cyber_technique_resolves_from_module(self):
        from pyrit.scenario.scenarios.airt import CyberTechnique

        assert CyberTechnique is _technique_class()


# ===========================================================================
# Registry integration tests
# ===========================================================================


@pytest.mark.usefixtures(*FIXTURES)
class TestCyberRegistryIntegration:
    """Tests for attack technique registry wiring via Cyber scenario."""

    def test_cyber_factories_include_red_teaming(self, mock_objective_scorer):
        registry = AttackTechniqueRegistry.get_registry_singleton()
        factories = registry.get_factories_or_raise()
        # Cyber selects red_teaming from the registry; the PromptSendingAttack baseline
        # is contributed at runtime by BaselineAttackPolicy.Enabled, not by this dict.
        assert "red_teaming" in factories
        assert factories["red_teaming"].attack_class is RedTeamingAttack

    def test_red_teaming_factory_has_adversarial_config(self, mock_objective_scorer):
        """red_teaming factory advertises uses_adversarial (config resolved lazily at create())."""
        registry = AttackTechniqueRegistry.get_registry_singleton()
        factories = registry.get_factories_or_raise()
        assert factories["red_teaming"].uses_adversarial is True
        assert factories["red_teaming"]._adversarial_chat is None

    def test_register_idempotent(self):
        """Registering the scenario technique factories twice doesn't duplicate entries."""
        registry = AttackTechniqueRegistry.get_registry_singleton()
        registry.register_from_factories(build_technique_factories())
        registry.register_from_factories(build_technique_factories())
        assert len([n for n in registry.instances.get_names() if n == "red_teaming"]) == 1
