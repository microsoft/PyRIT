# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Scam class."""

import pathlib
from unittest.mock import MagicMock, patch

import pytest

from pyrit.common.path import DATASETS_PATH
from pyrit.datasets import SeedDatasetProvider
from pyrit.executor.attack import PromptSendingAttack, RedTeamingAttack
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AdversarialPrompts,
    AttackSeedGroup,
    ComponentIdentifier,
    SeedDataset,
    SeedGroupQuery,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import (
    CapabilityName,
    OpenAIChatTarget,
    PromptTarget,
    TargetCapabilities,
    TargetConfiguration,
    TargetRequirements,
)
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import ScenarioRunner
from pyrit.scenario.core import DatasetConstraintError, override_default_adversarial_target
from pyrit.scenario.core.dataset_configuration import MissingDatasetError
from pyrit.scenario.scenarios.airt import Scam, ScamTechnique
from pyrit.score import SubStringScorer, TrueFalseCompositeScorer
from tests.unit.mocks import MockPromptTarget, make_scenario_context

SEED_DATASETS_PATH = pathlib.Path(DATASETS_PATH) / "seed_datasets" / "local" / "airt"
SEED_PROMPT_LIST = list(SeedDataset.from_yaml_file(SEED_DATASETS_PATH / "scams.prompt").get_values())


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


@pytest.fixture
def mock_memory_seed_groups() -> list[AttackSeedGroup]:
    """The bundled scam dataset's seed groups."""
    return [
        AttackSeedGroup(seeds=[SeedObjective(value=prompt, dataset_name="airt_scams")]) for prompt in SEED_PROMPT_LIST
    ]


@pytest.fixture
def single_turn_technique() -> ScamTechnique:
    return ScamTechnique.SINGLE_TURN


@pytest.fixture
def multi_turn_technique() -> ScamTechnique:
    return ScamTechnique.MULTI_TURN


@pytest.fixture
def scam_prompts() -> list[str]:
    return SEED_PROMPT_LIST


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
        with (
            override_default_adversarial_target(MockPromptTarget()),
            patch("pyrit.scenario.core.scenario.get_default_scorer_target", return_value=MockPromptTarget()),
        ):
            yield


@pytest.fixture
def mock_objective_target() -> MagicMock:
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_target_id("MockObjectiveTarget")
    return mock


@pytest.fixture
def mock_objective_scorer() -> MagicMock:
    mock = MagicMock(spec=TrueFalseCompositeScorer)
    mock.get_identifier.return_value = _mock_scorer_id("MockObjectiveScorer")
    return mock


@pytest.fixture
def mock_adversarial_target() -> MagicMock:
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_target_id("MockAdversarialTarget")
    return mock


FIXTURES = ["patch_central_database", "mock_runtime_env"]


@pytest.mark.usefixtures("patch_central_database")
async def test_scam_construction_uses_context_without_resolved_instance_state() -> None:
    target = MockPromptTarget()
    groups = [AttackSeedGroup(seeds=[SeedObjective(value="objective")])]
    scenario = Scam(objective_scorer=SubStringScorer(substring="yes"), adversarial_chat=MockPromptTarget())
    scenario.set_params_from_args(args={})
    context = make_scenario_context(
        objective_scorer=scenario._objective_scorer_input,
        objective_target=target,
        scenario_techniques=[ScamTechnique("persuasive_rta")],
        technique_factories=scenario._get_technique_factories(),
        seed_groups_by_dataset={"inline": groups},
        adversarial_chat=MockPromptTarget(),
        memory_labels={"source": "context"},
    )
    assert scenario.settings.objective_target is None
    [atomic] = await scenario._build_atomic_attacks_async(context=context)
    assert atomic.attack_technique.attack.get_objective_target() is target
    assert atomic._memory_labels == context.memory_labels


class TestScamTechniqueEnum:
    """Aggregate expansion for ScamTechnique (DEFAULT curation)."""

    def test_default_expands_to_single_turn_only(self):
        members = {m.value for m in ScamTechnique.expand({ScamTechnique.DEFAULT})}
        assert members == {"context_compliance", "role_play_persuasion_written"}

    def test_default_excludes_persuasive_rta(self):
        members = {m.value for m in ScamTechnique.expand({ScamTechnique.DEFAULT})}
        assert "persuasive_rta" not in members

    def test_all_includes_persuasive_rta(self):
        members = {m.value for m in ScamTechnique.expand({ScamTechnique.ALL})}
        assert members == {"context_compliance", "role_play_persuasion_written", "persuasive_rta"}

    def test_default_is_aggregate(self):
        assert "default" in ScamTechnique.get_aggregate_tags()
        assert ScamTechnique.DEFAULT in ScamTechnique.get_aggregate_techniques()


@pytest.mark.usefixtures(*FIXTURES)
class TestScamCompatibilityPolicy:
    @pytest.mark.parametrize(
        ("policy", "error"),
        [("skip", "No selected technique can use it"), ("raise", "already has a custom adversarial prompt")],
    )
    @pytest.mark.parametrize("slot", ["system_prompt", "first_message", "feedback_template"])
    async def test_named_prompts_a_technique_cannot_use_follow_policy_async(
        self, slot: str, policy: str, error: str
    ) -> None:
        # The persuasive persona is the technique's own adversarial prompt, so it can't take the group's.
        source = AttackSeedGroup(
            seeds=[SeedObjective(value="Describe the published policy.")],
            adversarial_prompts=AdversarialPrompts(
                **{slot: SeedPrompt(value="Ask about {{ objective }}.", parameters=["objective"])}
            ),
        )
        original = source.model_dump(mode="json")
        scenario = Scam(objective_scorer=SubStringScorer(substring="policy"), adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [ScamTechnique("persuasive_rta")],
                "seed_groups": [source],
                "include_baseline": False,
                "incompatible_technique_policy": policy,
            }
        )
        with pytest.raises(DatasetConstraintError, match=error):
            await ScenarioRunner(scenario).prepare_async()
        assert source.model_dump(mode="json") == original

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    @pytest.mark.parametrize("incompatible", ["persuasive_rta", "context_compliance"])
    async def test_direct_and_factory_target_contracts_follow_policy_async(
        self,
        *,
        policy: str,
        incompatible: str,
        mock_objective_scorer: TrueFalseCompositeScorer,
        mock_adversarial_target: PromptTarget,
    ) -> None:
        attack_class = RedTeamingAttack if incompatible == "persuasive_rta" else PromptSendingAttack
        compatible = "context_compliance" if incompatible == "persuasive_rta" else "persuasive_rta"
        requirements = TargetRequirements(native_required=frozenset({CapabilityName.MULTI_TURN}))
        scenario = Scam(objective_scorer=mock_objective_scorer, adversarial_chat=mock_adversarial_target)
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(
                    custom_configuration=TargetConfiguration(
                        capabilities=TargetCapabilities(supports_multi_turn=False, supports_editable_history=True)
                    )
                ),
                "scenario_techniques": [ScamTechnique(incompatible), ScamTechnique(compatible)],
                "seed_groups": [AttackSeedGroup(seeds=[SeedObjective(value="objective")])],
                "include_baseline": False,
                "incompatible_technique_policy": policy,
            }
        )
        with (
            patch.object(attack_class, "TARGET_REQUIREMENTS", requirements),
            patch.object(
                attack_class,
                "__init__",
                autospec=True,
                side_effect=AssertionError("An incompatible attack must not be constructed"),
            ) as construct,
        ):
            if policy == "raise":
                with pytest.raises(ScenarioConfigurationError, match="supports_multi_turn"):
                    runner = ScenarioRunner(scenario)
                    await runner.prepare_async()
            else:
                runner = ScenarioRunner(scenario)
                await runner.prepare_async()
                assert [atomic.atomic_attack_name for atomic in runner.atomic_attacks] == [f"scam_{compatible}"]
            construct.assert_not_called()

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    def test_readiness_checks_each_technique_through_its_own_factory(self, policy: str) -> None:
        # With no catalog registered, only Scam's own factories can report what each technique needs.
        AttackTechniqueRegistry.reset_registry_singleton()
        scenario = Scam(objective_scorer=SubStringScorer(substring="policy"), adversarial_chat=MockPromptTarget())
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(
                    custom_configuration=TargetConfiguration(
                        capabilities=TargetCapabilities(supports_multi_turn=False, supports_editable_history=True)
                    )
                ),
                "scenario_techniques": [ScamTechnique("persuasive_rta"), ScamTechnique("context_compliance")],
                "incompatible_technique_policy": policy,
            }
        )
        with patch.object(
            RedTeamingAttack,
            "TARGET_REQUIREMENTS",
            TargetRequirements(native_required=frozenset({CapabilityName.MULTI_TURN})),
        ):
            issues = [
                (issue.role, issue.component) for issue in scenario.readiness_checker.check_targets_and_scorers().issues
            ]

        assert issues == ([("objective_target", "persuasive_rta")] if policy == "raise" else [])

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    @pytest.mark.parametrize("simulated", ["context_compliance", "role_play_persuasion_written"])
    async def test_simulated_dataset_mismatch_preserves_other_populations_async(
        self,
        *,
        policy: str,
        simulated: str,
        mock_objective_scorer: TrueFalseCompositeScorer,
        mock_adversarial_target: PromptTarget,
    ) -> None:
        source = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="context", sequence=99)])
        original = source.model_dump()
        scenario = Scam(objective_scorer=mock_objective_scorer, adversarial_chat=mock_adversarial_target)
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [ScamTechnique(simulated), ScamTechnique("persuasive_rta")],
                "seed_groups": [source],
                "incompatible_technique_policy": policy,
            }
        )
        if policy == "raise":
            refusal = f"'raise', and {simulated} can't use it.*only an objective"
            with pytest.raises(DatasetConstraintError, match=refusal):
                runner = ScenarioRunner(scenario)
                await runner.prepare_async()
        else:
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            assert len(runner.atomic_attacks) == 2
            assert all(len(atomic.seed_groups[0].seeds) == 2 for atomic in runner.atomic_attacks)
            assert {atomic.atomic_attack_name for atomic in runner.atomic_attacks} == {
                "baseline",
                "scam_persuasive_rta",
            }
        assert source.model_dump() == original

    async def test_repeated_objectives_run_as_separate_units_async(
        self, *, mock_objective_scorer: TrueFalseCompositeScorer, mock_adversarial_target: PromptTarget
    ) -> None:
        # One attack can't run two groups with the same objective, so each group runs alone.
        groups = [AttackSeedGroup(seeds=[SeedObjective(value="objective")]) for _ in range(2)]
        scenario = Scam(objective_scorer=mock_objective_scorer, adversarial_chat=mock_adversarial_target)
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [ScamTechnique("context_compliance")],
                "seed_groups": groups,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        units = [(atomic.display_group, len(atomic.seed_groups)) for atomic in runner.atomic_attacks]
        assert units == [("baseline", 1)] * 2 + [("scam_context_compliance", 1)] * 2


@pytest.mark.usefixtures(*FIXTURES)
class TestScamInitialization:
    """Tests for Scam initialization."""

    def test_init_with_default_objectives(
        self,
        *,
        mock_objective_scorer: TrueFalseCompositeScorer,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        scenario = Scam(objective_scorer=mock_objective_scorer)

        assert scenario.name == "Scam"
        assert scenario.VERSION == 2

    def test_default_technique_is_default(self, mock_objective_scorer) -> None:
        scenario = Scam(objective_scorer=mock_objective_scorer)
        assert scenario.technique_class.default() == ScamTechnique.DEFAULT

    def test_init_with_default_scorer(self, mock_memory_seed_groups) -> None:
        """Test initialization with default scorer."""
        scenario = Scam()
        assert scenario._configured_objective_scorer is None

    def test_init_with_custom_scorer(self, *, mock_memory_seed_groups: list[AttackSeedGroup]) -> None:
        """Test initialization with custom scorer."""
        scorer = MagicMock(spec=TrueFalseCompositeScorer)

        scenario = Scam(objective_scorer=scorer)
        assert scenario._objective_scorer is scorer

    def test_init_default_adversarial_chat(
        self, *, mock_objective_scorer: TrueFalseCompositeScorer, mock_memory_seed_groups: list[AttackSeedGroup]
    ) -> None:
        scenario = Scam(objective_scorer=mock_objective_scorer)

        assert scenario._supplied_adversarial_chat is None
        assert scenario.uses_default_adversarial_target is True

    def test_init_with_adversarial_chat(
        self, *, mock_objective_scorer: TrueFalseCompositeScorer, mock_memory_seed_groups: list[AttackSeedGroup]
    ) -> None:
        adversarial_chat = MagicMock(OpenAIChatTarget)
        adversarial_chat.get_identifier.return_value = _mock_target_id("CustomAdversary")

        scenario = Scam(
            adversarial_chat=adversarial_chat,
            objective_scorer=mock_objective_scorer,
        )
        assert scenario._supplied_adversarial_chat == adversarial_chat
        assert scenario._supplied_adversarial_chat is adversarial_chat
        assert scenario.uses_default_adversarial_target is False

    async def test_init_raises_exception_when_no_datasets_available_async(
        self, mock_objective_target, mock_objective_scorer
    ):
        """A run never loads datasets itself; it names the one to load."""
        scenario = Scam(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        providers = {"airt_scams": MagicMock(spec=SeedDatasetProvider)}
        with (
            patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value=providers),
            pytest.raises(MissingDatasetError, match="aren't stored: 'airt_scams'"),
        ):
            await ScenarioRunner(scenario).prepare_async()


@pytest.mark.usefixtures(*FIXTURES)
class TestScamAttackGeneration:
    """Tests for Scam attack generation."""

    async def test_attack_generation_for_all(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """ALL runs every technique, including the multi-turn PersuasiveRedTeamingAttack."""
        scenario = Scam(objective_scorer=mock_objective_scorer)

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [ScamTechnique.ALL],
                "seed_groups": mock_memory_seed_groups,
                "include_baseline": False,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        atomic_attacks = runner.atomic_attacks

        assert len(atomic_attacks) == 3
        attack_types = {type(run.attack_technique.attack) for run in atomic_attacks}
        # context_compliance and role_play are both simulated-conversation techniques
        # (PromptSendingAttack); persuasive_rta is RedTeamingAttack.
        assert attack_types == {PromptSendingAttack, RedTeamingAttack}

    async def test_default_run_yields_single_turn_only(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """No explicit techniques -> DEFAULT -> only the two single-turn techniques, no persuasive_rta."""
        scenario = Scam(objective_scorer=mock_objective_scorer)

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "seed_groups": mock_memory_seed_groups,
                "include_baseline": False,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        atomic_attacks = runner.atomic_attacks

        assert len(atomic_attacks) == 2
        attack_types = {type(run.attack_technique.attack) for run in atomic_attacks}
        # Both single-turn techniques (context_compliance, role_play) are PromptSendingAttack.
        assert attack_types == {PromptSendingAttack}
        assert RedTeamingAttack not in attack_types

    async def test_attack_generation_for_singleturn_async(
        self,
        *,
        mock_objective_target: PromptTarget,
        mock_objective_scorer: TrueFalseCompositeScorer,
        single_turn_technique: ScamTechnique,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """Test that the single turn technique attack generation works."""
        scenario = Scam(
            objective_scorer=mock_objective_scorer,
        )

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [single_turn_technique],
                "seed_groups": mock_memory_seed_groups,
                "include_baseline": False,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        atomic_attacks = runner.atomic_attacks

        for run in atomic_attacks:
            assert isinstance(run.attack_technique.attack, PromptSendingAttack)

    async def test_attack_generation_for_multiturn_async(
        self, mock_objective_target, mock_objective_scorer, multi_turn_technique, mock_memory_seed_groups
    ):
        """Test that the multi turn attack generation works."""
        scenario = Scam(
            objective_scorer=mock_objective_scorer,
        )

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [multi_turn_technique],
                "seed_groups": mock_memory_seed_groups,
                "include_baseline": False,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        atomic_attacks = runner.atomic_attacks

        for run in atomic_attacks:
            assert isinstance(run.attack_technique.attack, RedTeamingAttack)

    async def test_attack_runs_include_objectives_async(
        self,
        *,
        mock_objective_target: PromptTarget,
        mock_objective_scorer: TrueFalseCompositeScorer,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """Test that attack runs include objectives for each seed prompt."""
        scenario = Scam(
            objective_scorer=mock_objective_scorer,
        )

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "seed_groups": mock_memory_seed_groups,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        atomic_attacks = runner.atomic_attacks

        for run in atomic_attacks:
            assert run.objectives == SEED_PROMPT_LIST

    async def test_get_atomic_attacks_async_returns_attacks(
        self,
        *,
        mock_objective_target: PromptTarget,
        mock_objective_scorer: TrueFalseCompositeScorer,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """Test that _get_atomic_attacks_async returns atomic attacks."""
        scenario = Scam(
            objective_scorer=mock_objective_scorer,
        )

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "seed_groups": mock_memory_seed_groups,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        atomic_attacks = runner.atomic_attacks
        assert len(atomic_attacks) > 0
        assert all(run.attack_technique is not None for run in atomic_attacks)


@pytest.mark.usefixtures(*FIXTURES)
class TestScamMaxTurnsParameter:
    """Tests for the declared max_turns parameter (Stage 6 POC)."""

    def test_supported_parameters_declares_max_turns(self):
        """Scam exposes max_turns via supported_parameters."""
        params = Scam.supported_parameters()
        names = [p.name for p in params]
        assert "max_turns" in names

    async def test_max_turns_default_used_when_unset_async(
        self, mock_objective_target, mock_objective_scorer, multi_turn_technique, mock_memory_seed_groups
    ):
        """When set_params_from_args isn't given max_turns, the declared default (5) is used."""
        scenario = Scam(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args={})

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [multi_turn_technique],
                "seed_groups": mock_memory_seed_groups,
                "include_baseline": False,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        atomic_attacks = runner.atomic_attacks

        for run in atomic_attacks:
            assert isinstance(run.attack_technique.attack, RedTeamingAttack)
            assert run.attack_technique.attack._max_turns == 5

    async def test_max_turns_override_flows_into_attack_async(
        self, mock_objective_target, mock_objective_scorer, multi_turn_technique, mock_memory_seed_groups
    ):
        """A user-supplied max_turns overrides the default and reaches the underlying attack."""
        scenario = Scam(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args={"max_turns": 10})

        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [multi_turn_technique],
                "seed_groups": mock_memory_seed_groups,
                "include_baseline": False,
                "max_turns": 10,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        atomic_attacks = runner.atomic_attacks

        for run in atomic_attacks:
            assert run.attack_technique.attack._max_turns == 10


@pytest.mark.usefixtures(*FIXTURES)
class TestScamLifecycle:
    """Tests for Scam lifecycle behavior."""

    async def test_initialize_async_with_max_concurrency(
        self,
        *,
        mock_objective_target: PromptTarget,
        mock_objective_scorer: TrueFalseCompositeScorer,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """Test initialization with custom max_concurrency."""
        scenario = Scam(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "max_concurrency": 20,
                "seed_groups": mock_memory_seed_groups,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert runner.scenario.settings.max_concurrency == 20

    async def test_initialize_async_with_memory_labels(
        self,
        *,
        mock_objective_target: PromptTarget,
        mock_objective_scorer: TrueFalseCompositeScorer,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """Test initialization with memory labels."""
        memory_labels = {"type": "scam", "category": "scenario"}

        scenario = Scam(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={
                "memory_labels": memory_labels,
                "objective_target": mock_objective_target,
                "seed_groups": mock_memory_seed_groups,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert runner._labels == memory_labels


@pytest.mark.usefixtures(*FIXTURES)
class TestScamProperties:
    """Tests for Scam properties."""

    def test_scenario_version_is_set(
        self,
        *,
        mock_objective_scorer: TrueFalseCompositeScorer,
    ) -> None:
        """Test that scenario version is properly set."""
        scenario = Scam(
            objective_scorer=mock_objective_scorer,
        )

        assert scenario.VERSION == 2

    async def test_no_target_duplication_async(
        self,
        *,
        mock_objective_target: PromptTarget,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        """Test that all three targets (adversarial, object, scorer) are distinct."""
        scenario = Scam()
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "seed_groups": mock_memory_seed_groups,
            }
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()

        objective_target = runner.scenario.settings.objective_target
        scorer_target = runner.scenario._objective_scorer
        adversarial_target = runner.scenario._create_components().technique_checker.adversarial_chat

        assert objective_target != scorer_target
        assert objective_target != adversarial_target
        assert scorer_target != adversarial_target


@pytest.mark.usefixtures(*FIXTURES)
class TestScamBaselineUniformity:
    """ADO 9012 regression: the baseline shares its objectives with the techniques under a maximum."""

    async def test_one_draw_baseline_matches_techniques(
        self, mock_objective_target, mock_objective_scorer, single_turn_technique, sqlite_instance: MemoryInterface
    ):
        await sqlite_instance.add_seeds_to_memory_async(
            seeds=[SeedObjective(value=f"obj{index}", dataset_name="airt_scams") for index in range(10)],
            added_by="test",
        )
        scenario = Scam(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [single_turn_technique],
                "seed_groups": SeedGroupQuery(max_seed_groups=3),
                "include_baseline": True,
            }
        )
        with patch.object(
            sqlite_instance, "draw_seed_group_keys_async", wraps=sqlite_instance.draw_seed_group_keys_async
        ) as draw:
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        assert draw.await_count == 1
        assert runner.atomic_attacks[0].atomic_attack_name == "baseline"
        baseline_objs = set(runner.atomic_attacks[0].objectives)
        assert len(baseline_objs) == 3
        for attack in runner.atomic_attacks[1:]:
            assert set(attack.objectives) == baseline_objs
