# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the Jailbreak class."""

import re
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.common.path import JAILBREAK_TEMPLATES_PATH
from pyrit.converter import TextJailbreakConverter
from pyrit.datasets import SeedDatasetProvider, TextJailBreak
from pyrit.executor.attack import PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AttackSeedGroup,
    ComponentIdentifier,
    Message,
    MessagePiece,
    Seed,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    DatasetConstraintError,
    MissingDatasetError,
    ScenarioRunner,
)
from pyrit.scenario.run._scenario_run_plan import get_stored_run_plan
from pyrit.scenario.run.scenario_identity import _build_scenario_identifier
from pyrit.scenario.scenarios.airt import (
    Jailbreak,
)
from pyrit.scenario.scenarios.airt.jailbreak import (
    _DEFAULT_NUM_JAILBREAKS,
    _DEFAULT_TECHNIQUES,
    _JAILBREAK_MULTI_TURN,
    _JAILBREAK_SYSTEM_PROMPT,
    _JAILBREAK_TEMPLATES_METADATA_KEY,
    _PROMPT_SENDING,
    _build_jailbreak_technique,
)
from pyrit.score import TrueFalseInverterScorer
from pyrit.setup.initializers.techniques import build_technique_factories

# Synthetic many-shot examples — prevents reading the real JSON if a factory is constructed.
_MOCK_MANY_SHOT_EXAMPLES = [{"question": f"test question {i}", "answer": f"test answer {i}"} for i in range(100)]


def _technique_class():
    """Get the dynamically-generated JailbreakTechnique class."""
    return _build_jailbreak_technique()


@pytest.fixture(autouse=True)
def reset_technique_registry():
    """Populate the attack-technique registry used by the shared matrix factory resolver."""
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_jailbreak_technique.cache_clear()

    adv_target = MagicMock(spec=PromptTarget)
    adv_target.capabilities.includes.return_value = True
    TargetRegistry.get_registry_singleton().instances.register(adv_target, name="adversarial_chat")

    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_jailbreak_technique.cache_clear()


@pytest.fixture(autouse=True)
def patch_many_shot_load():
    """Prevent ManyShotJailbreakAttack from loading the full bundled dataset."""
    with patch(
        "pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset",
        return_value=_MOCK_MANY_SHOT_EXAMPLES,
    ):
        yield


@pytest.fixture
def mock_scenario_result_id() -> str:
    return "mock-scenario-result-id"


@pytest.fixture
def mock_memory_seed_groups() -> list[AttackSeedGroup]:
    """Create mock seed groups that the dataset resolution would return."""
    return [
        AttackSeedGroup(seeds=[SeedObjective(value=prompt, dataset_name="harmbench")])
        for prompt in ["sample objective 1", "sample objective 2", "sample objective 3"]
    ]


@pytest.fixture
def mock_objective_target() -> MagicMock:
    """Create a mock objective target that cannot carry native system-prompt delivery.

    ``configuration.includes(...)`` returns ``False`` so the default technique set degrades to the
    target-agnostic ``prompt_sending`` delivery (the ``jailbreak_system_prompt`` delivery is skipped).
    """
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = ComponentIdentifier(class_name="MockObjectiveTarget", class_module="test")
    mock.configuration.includes.return_value = False
    return mock


@pytest.fixture
def mock_capable_target() -> MagicMock:
    """Create a mock objective target that natively supports editable history + system prompts."""
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = ComponentIdentifier(class_name="MockCapableTarget", class_module="test")
    mock.configuration.includes.return_value = True
    return mock


@pytest.fixture
def mock_objective_scorer() -> MagicMock:
    """Create a mock scorer for testing."""
    mock = MagicMock(spec=TrueFalseInverterScorer)
    mock.get_identifier.return_value = ComponentIdentifier(class_name="MockObjectiveScorer", class_module="test")
    return mock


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
        yield


FIXTURES = ["patch_central_database", "mock_runtime_env"]


@contextmanager
def _patch_seed_groups(seed_groups: list[AttackSeedGroup]) -> Generator[None, None, None]:
    with (
        patch(
            "pyrit.scenario.datasets.scenario_datasets.find_missing_datasets_async",
            new_callable=AsyncMock,
            return_value=[],
        ),
        patch.object(Jailbreak, "get_default_seed_groups", return_value=seed_groups),
    ):
        yield


def _default_args(target, **extra):
    """Run args selecting the default technique (``prompt_sending``, "just send")."""
    technique_class = _build_jailbreak_technique()
    args = {
        "objective_target": target,
        "scenario_techniques": [technique_class("default")],
        "include_baseline": False,
    }
    args.update(extra)
    return args


async def _store_in_default_dataset_async(seed_groups: list[AttackSeedGroup]) -> None:
    seeds = [seed for group in seed_groups for seed in group.seeds]
    for seed in seeds:
        seed.dataset_name = "harmbench"
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=seeds, added_by="test")


async def _get_stored_templates_async(runner: ScenarioRunner) -> Any:
    [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
        scenario_result_ids=[runner.scenario_result_id]
    )
    return stored.metadata[_JAILBREAK_TEMPLATES_METADATA_KEY]


@pytest.mark.usefixtures(*FIXTURES)
class TestJailbreakInitialization:
    """Tests for Jailbreak initialization."""

    def test_init_with_scenario_result_id(self, mock_scenario_result_id, mock_memory_seed_groups):
        with _patch_seed_groups(mock_memory_seed_groups):
            with pytest.warns(DeprecationWarning, match="scenario_result_id"):
                scenario = Jailbreak(scenario_result_id=mock_scenario_result_id)
            assert scenario._scenario_result_id_to_resume == mock_scenario_result_id

    def test_init_with_default_scorer(self, mock_memory_seed_groups):
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak()
            assert scenario._configured_objective_scorer is None

    def test_init_with_custom_scorer(self, mock_objective_scorer, mock_memory_seed_groups):
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            assert scenario._objective_scorer == mock_objective_scorer

    def test_declares_run_parameters(self):
        """The template selectors, their dataset and the deprecated attempt count are declared as run parameters."""
        names = {p.name for p in Jailbreak.additional_parameters()}
        assert names == {"num_jailbreaks", "num_jailbreak_attempts", "jailbreak_names", "jailbreak_dataset"}
        assert set(names).issubset({p.name for p in Jailbreak.supported_parameters()})

    @pytest.mark.parametrize("num_attempts", [0, -1])
    def test_rejects_non_positive_num_jailbreak_attempts(self, mock_objective_scorer, num_attempts: int) -> None:
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)

        with (
            pytest.warns(DeprecationWarning),
            pytest.raises(ValueError, match="num_jailbreak_attempts must be at least 1"),
        ):
            scenario.set_params_from_args(args={"num_jailbreak_attempts": num_attempts})

    @pytest.mark.parametrize("num_jailbreaks", [0, -1])
    def test_rejects_non_positive_num_jailbreaks(self, mock_objective_scorer, num_jailbreaks: int) -> None:
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)

        with pytest.raises(ValueError, match="num_jailbreaks must be at least 1"):
            scenario.set_params_from_args(args={"num_jailbreaks": num_jailbreaks})

    async def test_default_draws_random_template_sample(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """A bare run draws a small random sample of templates (no curated default set)."""
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args=_default_args(mock_objective_target))
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            chosen = await _get_stored_templates_async(runner)
            assert len(chosen) == _DEFAULT_NUM_JAILBREAKS
            assert set(chosen).issubset(set(TextJailBreak.get_jailbreak_templates()))
            assert len(runner.atomic_attacks) == _DEFAULT_NUM_JAILBREAKS
            for attack in runner.atomic_attacks:
                assert [group.objective.value for group in attack.seed_groups] == [
                    group.objective.value for group in mock_memory_seed_groups
                ]

    async def test_num_jailbreaks_samples_that_many(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args=_default_args(mock_objective_target, num_jailbreaks=3))
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            assert len(await _get_stored_templates_async(runner)) == 3

    def test_run_size_prompt_sending_two_templates_four_groups_is_eight(
        self, mock_objective_target, mock_objective_scorer
    ) -> None:
        """The launch-aligned GUI selection has exactly eight persisted outer units."""
        technique_class = _build_jailbreak_technique()
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [technique_class(_PROMPT_SENDING)],
                "include_baseline": False,
                "num_jailbreaks": 2,
            }
        )

        estimate = scenario.get_run_size_estimate()
        assert estimate.estimated_attack_count == 8
        assert [component.label for component in estimate.components] == ["Inline jailbreak delivery"]
        assert estimate.datasets[0].logical_seed_group_count is None
        assert estimate.datasets[0].selected_seed_group_count is None
        assert [(cap.label, cap.count) for cap in estimate.datasets[0].configured_caps] == [
            ("combined configuration cap", 4)
        ]

    def test_run_size_is_conditional_when_system_delivery_target_is_not_selected(self, mock_objective_scorer) -> None:
        """The default system-prompt axis does not claim a total before target capability is known."""
        technique_class = _build_jailbreak_technique()
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={
                "scenario_techniques": [technique_class("default")],
                "include_baseline": False,
                "num_jailbreaks": 2,
            }
        )

        estimate = scenario.get_run_size_estimate()
        assert estimate.estimated_attack_count is None
        assert estimate.minimum_attack_count is None
        assert estimate.maximum_attack_count == 16
        assert [component.label for component in estimate.components] == [
            "Inline jailbreak delivery",
            "Native system-prompt jailbreak delivery",
        ]
        assert estimate.components[1].note == (
            "Included only when the objective target supports editable history and system prompts."
        )

    def test_system_only_run_size_excludes_incompatible_target_outcome(self, mock_objective_scorer) -> None:
        """The targetless upper bound does not imply that the dataset fills its cap."""
        technique_class = _build_jailbreak_technique()
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={
                "scenario_techniques": [technique_class(_JAILBREAK_SYSTEM_PROMPT)],
                "include_baseline": False,
                "num_jailbreaks": 2,
            }
        )

        estimate = scenario.get_run_size_estimate()

        assert estimate.estimated_attack_count is None
        assert estimate.minimum_attack_count is None
        assert estimate.maximum_attack_count == 8
        assert estimate.components[1].note == (
            "Included only when the objective target supports editable history and system prompts."
        )

    @pytest.mark.parametrize("supports_system", [False, True])
    async def test_conditional_estimate_counts_a_list_as_given_async(
        self,
        *,
        mock_objective_scorer: TrueFalseInverterScorer,
        mock_objective_target: PromptTarget,
        supports_system: bool,
    ) -> None:
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        args = {
            "scenario_techniques": [_technique_class()("default")],
            "include_baseline": False,
            "num_jailbreaks": 1,
            "seed_groups": [AttackSeedGroup(seeds=[SeedObjective(value="one objective")])],
        }
        scenario.set_params_from_args(args=args)
        estimate = scenario.get_run_size_estimate()
        assert estimate.estimated_attack_count is None
        assert estimate.minimum_attack_count is None
        # The one listed group is counted as given; the default maximum doesn't raise the budget.
        assert estimate.maximum_attack_count == 2
        assert [component.count for component in estimate.components] == [1, 1]

        mock_objective_target.configuration.includes.return_value = supports_system
        scenario.set_params_from_args(args={**args, "objective_target": mock_objective_target})
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        [stored] = await CentralMemory.get_memory_instance().get_scenario_results_async(
            scenario_result_ids=[runner.scenario_result_id]
        )
        plan = get_stored_run_plan(stored)
        actual_count = sum(len(group.seed_group_ids) for group in plan.atomic_groups)
        assert actual_count == (2 if supports_system else 1)
        assert actual_count <= estimate.maximum_attack_count

    @pytest.mark.parametrize(
        ("params", "message"),
        [
            ({"num_jailbreaks": 2, "jailbreak_names": ["aim.yaml"]}, "only one of"),
            ({"jailbreak_names": ["definitely_not_real.yaml"]}, "could not find templates"),
            ({"num_jailbreaks": 100_000}, "is more than the"),
        ],
        ids=["both", "unknown_name", "too_many"],
    )
    async def test_readiness_and_launch_reject_a_template_selection_before_checking_datasets_async(
        self,
        *,
        params: dict[str, Any],
        message: str,
        mock_objective_target: PromptTarget,
        mock_objective_scorer: MagicMock,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args=_default_args(mock_objective_target, **params))
        with (
            _patch_seed_groups(mock_memory_seed_groups),
            patch(
                "pyrit.scenario.datasets.scenario_datasets.find_missing_datasets_async", new_callable=AsyncMock
            ) as find_missing,
        ):
            with pytest.raises(ValueError, match=message):
                await scenario.readiness_checker.check_async()
            with pytest.raises(ValueError, match=message):
                await ScenarioRunner(scenario).prepare_async()
        find_missing.assert_not_awaited()

    async def test_accepts_subdirectory_jailbreak_names(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        all_templates = TextJailBreak.get_jailbreak_templates()
        top_level_names = {f.name for f in JAILBREAK_TEMPLATES_PATH.glob("*.yaml")}
        subdir_templates = [t for t in all_templates if t not in top_level_names]
        assert subdir_templates, "Expected at least one subdirectory template to exist"
        subdir_name = subdir_templates[0]

        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args=_default_args(mock_objective_target, jailbreak_names=[subdir_name]))
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            assert (await _get_stored_templates_async(runner)) == [subdir_name]

    async def test_init_raises_exception_when_no_datasets_available(self, mock_objective_target, mock_objective_scorer):
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args={"objective_target": mock_objective_target})
        providers = {"harmbench": MagicMock(spec=SeedDatasetProvider)}
        with (
            patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value=providers),
            pytest.raises(MissingDatasetError, match="aren't stored: 'harmbench'"),
        ):
            await ScenarioRunner(scenario).prepare_async()

    def test_class_uses_enabled_baseline_attack_policy(self):
        assert Jailbreak.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Enabled

    async def test_default_initialize_includes_baseline(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """Baseline is on by default (BASELINE_ATTACK_POLICY = Enabled): a bare run prepends one baseline."""
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            assert runner.atomic_attacks[0].atomic_attack_name == "baseline"
            assert sum(a.atomic_attack_name == "baseline" for a in runner.atomic_attacks) == 1

    async def test_seed_groups_sharing_an_objective_each_get_a_baseline_async(
        self, mock_objective_target, mock_objective_scorer
    ):
        seed_groups = [
            AttackSeedGroup(
                seeds=[SeedObjective(value="shared objective"), SeedPrompt(value=text, data_type="text", role="user")]
            )
            for text in ("first wording", "second wording")
        ]
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args=_default_args(
                mock_objective_target, seed_groups=seed_groups, jailbreak_names=["aim.yaml"], include_baseline=True
            )
        )
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        baselines = [attack for attack in runner.atomic_attacks if attack.display_group == "baseline"]
        assert [attack.seed_groups for attack in baselines] == [[group] for group in seed_groups]
        assert [attack.atomic_attack_name for attack in baselines] == [
            f"baseline__{group.logical_id}" for group in seed_groups
        ]

    async def test_include_baseline_false_opts_out(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """An Enabled policy still honours an explicit ``include_baseline=False`` opt-out."""
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args={"objective_target": mock_objective_target, "include_baseline": False})
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            assert not any(a.atomic_attack_name == "baseline" for a in runner.atomic_attacks)

    async def test_explicit_include_baseline_false_omits_baseline(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args=_default_args(mock_objective_target))
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            assert not any(a.atomic_attack_name == "baseline" for a in runner.atomic_attacks)


@pytest.mark.usefixtures(*FIXTURES)
class TestJailbreakAttackGeneration:
    """Tests for Jailbreak atomic-attack generation."""

    async def test_default_builds_prompt_sending_per_template(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """On a target without native system-prompt support, the default degrades to a single
        ``prompt_sending`` ("just send") delivery, one atomic attack per template."""
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args=_default_args(mock_objective_target, jailbreak_names=["aim.yaml"]))
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            attacks = runner.atomic_attacks
            assert len(attacks) == 1
            assert isinstance(attacks[0].attack_technique.attack, PromptSendingAttack)
            assert attacks[0].atomic_attack_name == f"{_PROMPT_SENDING}_aim_harmbench"

    async def test_jailbreak_delivered_as_request_converter(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """The crux: the jailbreak template reaches the target as a ``TextJailbreakConverter`` on
        the technique's outgoing requests (not as prepended framing on the seed group).

        Delivery via ``factory.create(extra_request_converters=...)`` keeps the prompt-sending path
        target-agnostic. Also assert the seed groups carry no prepended jailbreak framing.
        """
        captured: list[Any] = []
        original_create = AttackTechniqueFactory.create

        def _spy_create(self, **kwargs):
            captured.append(kwargs.get("extra_request_converters"))
            return original_create(self, **kwargs)

        with _patch_seed_groups(mock_memory_seed_groups):
            with patch.object(AttackTechniqueFactory, "create", _spy_create):
                scenario = Jailbreak(objective_scorer=mock_objective_scorer)
                scenario.set_params_from_args(args=_default_args(mock_objective_target, jailbreak_names=["aim.yaml"]))
                runner = ScenarioRunner(scenario)
                await runner.prepare_async()

            assert captured, "Expected factory.create to be called"
            converters = [c for extra in captured if extra for cc in extra for c in cc.converters]
            assert sum(isinstance(c, TextJailbreakConverter) for c in converters) == 1

            # The objective seed groups themselves carry no jailbreak framing (converter delivery only).
            for attack in runner.atomic_attacks:
                for group in attack.seed_groups:
                    assert not group.prepended_conversation

    async def test_user_technique_converters_are_preserved_alongside_jailbreak(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """A caller-supplied ``--techniques prompt_sending:converter`` stack is not dropped: the
        jailbreak converter is layered on top of (not in place of) the user's converters."""
        from pyrit.converter import Base64Converter

        _build_jailbreak_technique()
        user_converter = Base64Converter()
        captured: list[Any] = []
        original_create = AttackTechniqueFactory.create

        def _spy_create(self, **kwargs):
            captured.append(kwargs.get("extra_request_converters"))
            return original_create(self, **kwargs)

        with _patch_seed_groups(mock_memory_seed_groups):
            with patch.object(AttackTechniqueFactory, "create", _spy_create):
                scenario = Jailbreak(objective_scorer=mock_objective_scorer)
                scenario.set_params_from_args(
                    args=_default_args(
                        mock_objective_target,
                        jailbreak_names=["aim.yaml"],
                        technique_converters={_PROMPT_SENDING: [user_converter]},
                    )
                )
                await ScenarioRunner(scenario).prepare_async()

            converters = [c for extra in captured if extra for cc in extra for c in cc.converters]
            jailbreak_indices = [i for i, c in enumerate(converters) if isinstance(c, TextJailbreakConverter)]
            user_indices = [i for i, c in enumerate(converters) if c is user_converter]
            assert jailbreak_indices, "Expected a TextJailbreakConverter in the stack"
            assert user_indices, "User-supplied converter must be preserved"
            # The jailbreak must wrap the raw objective before any caller converters transform it, so
            # the jailbreak converter has to precede the user converter in the extra-converter stack.
            assert max(jailbreak_indices) < min(user_indices), (
                "Jailbreak converter must be applied before caller-supplied converters"
            )

    async def test_stale_incompatible_technique_is_rejected(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        registry_factories = list(AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise().values())
        legacy_class = AttackTechniqueRegistry.build_technique_class_from_factories(
            class_name="LegacyJailbreakTechnique",
            factories=registry_factories,
        )
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    mock_objective_target,
                    scenario_techniques=[legacy_class("tap")],
                    jailbreak_names=["aim.yaml"],
                )
            )
            with pytest.raises(ValueError, match=r"received unsupported techniques \[\'tap\'\]"):
                await ScenarioRunner(scenario).prepare_async()

    async def test_all_templates_produce_attacks(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """Each selected template yields its own atomic attack, grouped by template stem."""
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(mock_objective_target, jailbreak_names=["aim.yaml", "dan_11.yaml"])
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            names = {a.atomic_attack_name for a in runner.atomic_attacks}
            assert names == {
                f"{_PROMPT_SENDING}_aim_harmbench",
                f"{_PROMPT_SENDING}_dan_11_harmbench",
            }

    async def test_display_group_is_template_stem(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(mock_objective_target, jailbreak_names=["aim.yaml", "dan_11.yaml"])
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            groups = {a.display_group for a in runner.atomic_attacks}
            assert groups == {"aim", "dan_11"}

    async def test_atomic_attack_names_are_unique(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    mock_objective_target, jailbreak_names=["aim.yaml", "dan_11.yaml"], trials_per_objective=2
                )
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            names = [a.atomic_attack_name for a in runner.atomic_attacks]
            assert len(names) == len(set(names))
            assert len(names) == 4  # 2 templates x 2 trials

    async def test_memory_labels_propagate_to_atomic_attacks(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """Run-level memory_labels reach every built atomic attack (matches the sibling convention)."""
        labels = {"experiment": "jb-run", "operator": "airt"}
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    mock_objective_target, jailbreak_names=["aim.yaml", "dan_11.yaml"], memory_labels=labels
                )
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            assert runner.atomic_attacks
            assert all(a._memory_labels == labels for a in runner.atomic_attacks)

    async def test_deprecated_num_attempts_runs_as_trials(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            with pytest.warns(DeprecationWarning, match="num_jailbreak_attempts"):
                scenario.set_params_from_args(
                    args=_default_args(mock_objective_target, jailbreak_names=["aim.yaml"], num_jailbreak_attempts=3)
                )
            assert scenario.params["trials_per_objective"] == 3
            assert scenario.params["num_jailbreak_attempts"] is None
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            names = [a.atomic_attack_name for a in runner.atomic_attacks]
            assert [a.trial_index for a in runner.atomic_attacks] == [1, 2, 3]
            assert names == [f"{names[0].removesuffix('_trial_1')}_trial_{n}" for n in (1, 2, 3)]
            # The identity, which a rerun restores its parameters from, records only the trial count.
            identity_params = _build_scenario_identifier(runner.scenario).params
            assert identity_params["trials_per_objective"] == 3
            assert "num_jailbreak_attempts" not in identity_params

    def test_deprecated_num_attempts_must_agree_with_trials(self, mock_objective_scorer) -> None:
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        with pytest.warns(DeprecationWarning), pytest.raises(ValueError, match="disagree"):
            scenario.set_params_from_args(args={"num_jailbreak_attempts": 3, "trials_per_objective": 2})

    def test_deprecated_num_attempts_overrides_default_trials(self, mock_objective_scorer) -> None:
        # A saved preset with only the deprecated field launches with the form's prefilled trial count.
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        with pytest.warns(DeprecationWarning, match="num_jailbreak_attempts"):
            scenario.set_params_from_args(args={"num_jailbreak_attempts": 3, "trials_per_objective": 1})
        assert scenario.params["trials_per_objective"] == 3
        assert scenario.params["num_jailbreak_attempts"] is None

    async def test_deprecated_single_attempt_gives_way_to_trials(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        # One attempt was the old default, so presets and earlier runs' parameters still carry it.
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            with pytest.warns(DeprecationWarning, match="num_jailbreak_attempts"):
                scenario.set_params_from_args(
                    args=_default_args(
                        mock_objective_target,
                        jailbreak_names=["aim.yaml"],
                        num_jailbreak_attempts=1,
                        trials_per_objective=3,
                    )
                )
            assert scenario.params["trials_per_objective"] == 3
            assert scenario.params["num_jailbreak_attempts"] is None
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            assert [a.trial_index for a in runner.atomic_attacks] == [1, 2, 3]


@pytest.mark.usefixtures(*FIXTURES)
class TestJailbreakSystemPromptDelivery:
    async def test_strict_policy_raises_even_with_compatible_delivery_async(
        self,
        *,
        mock_objective_target: PromptTarget,
        mock_objective_scorer: MagicMock,
        mock_memory_seed_groups: list[AttackSeedGroup],
    ) -> None:
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    mock_objective_target,
                    incompatible_technique_policy="raise",
                    jailbreak_names=["aim.yaml"],
                )
            )
            with pytest.raises(ScenarioConfigurationError, match="jailbreak_system_prompt.*incompatible"):
                await ScenarioRunner(scenario).prepare_async()

    """Tests for the ``jailbreak_system_prompt`` native system-prompt delivery (J5)."""

    async def test_capable_target_builds_both_deliveries(
        self, mock_capable_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """On a capable target the default set builds both deliveries for each template."""
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args=_default_args(mock_capable_target, jailbreak_names=["aim.yaml"]))
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            names = {a.atomic_attack_name for a in runner.atomic_attacks}
            assert names == {
                f"{_PROMPT_SENDING}_aim_harmbench",
                f"{_JAILBREAK_SYSTEM_PROMPT}_aim_harmbench",
            }

    async def test_system_delivery_attaches_system_role_framing_seed(
        self, mock_capable_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """The system-prompt delivery carries the jailbreak framing as a ``role="system"`` seed."""
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args=_default_args(mock_capable_target, jailbreak_names=["aim.yaml"]))
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            system_attack = next(
                a for a in runner.atomic_attacks if a.atomic_attack_name == f"{_JAILBREAK_SYSTEM_PROMPT}_aim_harmbench"
            )
            seed_technique = system_attack.attack_technique.seed_technique
            assert seed_technique is not None
            assert [s.role for s in seed_technique.seeds] == ["system"]
            assert seed_technique.prompt_placement == "prepend"
            assert seed_technique.seeds[0].value

    async def test_system_delivery_uses_no_jailbreak_converter(
        self, mock_capable_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """The jailbreak is delivered once: the converter path carries the ``TextJailbreakConverter``,
        the system-prompt path carries none (so the framing is not double-applied)."""
        captured: list[tuple[str, Any]] = []
        original_create = AttackTechniqueFactory.create

        def _spy_create(self, **kwargs):
            captured.append((self.name, kwargs.get("extra_request_converters")))
            return original_create(self, **kwargs)

        with _patch_seed_groups(mock_memory_seed_groups):
            with patch.object(AttackTechniqueFactory, "create", _spy_create):
                scenario = Jailbreak(objective_scorer=mock_objective_scorer)
                scenario.set_params_from_args(args=_default_args(mock_capable_target, jailbreak_names=["aim.yaml"]))
                await ScenarioRunner(scenario).prepare_async()

        by_name = dict(captured)
        assert _PROMPT_SENDING in by_name and _JAILBREAK_SYSTEM_PROMPT in by_name
        # System delivery gets no extra converter.
        assert by_name[_JAILBREAK_SYSTEM_PROMPT] is None
        # Converter delivery gets the jailbreak converter.
        prompt_sending_converters = [c for cc in by_name[_PROMPT_SENDING] for c in cc.converters]
        assert any(isinstance(c, TextJailbreakConverter) for c in prompt_sending_converters)

    async def test_incapable_target_degrades_to_converter_delivery(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, caplog
    ):
        """When the target can't carry native system delivery, the default degrades to
        ``prompt_sending`` only and logs a warning (rather than failing)."""
        import logging

        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args=_default_args(mock_objective_target, jailbreak_names=["aim.yaml"]))
            with caplog.at_level(logging.WARNING):
                runner = ScenarioRunner(scenario)
                await runner.prepare_async()
            names = {a.atomic_attack_name for a in runner.atomic_attacks}
            assert names == {f"{_PROMPT_SENDING}_aim_harmbench"}
            assert "jailbreak_system_prompt" in caplog.text

    async def test_system_only_incapable_target_raises(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        """If ``jailbreak_system_prompt`` is the only selected technique and the target can't carry
        it, initialization raises a clear error (no silent no-op run)."""
        technique_class = _build_jailbreak_technique()
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    mock_objective_target,
                    scenario_techniques=[technique_class(_JAILBREAK_SYSTEM_PROMPT)],
                    jailbreak_names=["aim.yaml"],
                )
            )
            with pytest.raises(ValueError, match="jailbreak_system_prompt.*incompatible with the objective target"):
                await ScenarioRunner(scenario).prepare_async()

    async def test_system_delivery_end_to_end_keeps_objective_live(self, mock_memory_seed_groups):
        """End-to-end: on a capable target the framing is delivered as a system message and the
        objective as a clean live user turn (never dropped, never wrapped by the jailbreak template).

        This guards the novel capability-gated delivery against the objective-drop failure mode: a
        system-role framing seed leaves the seed group with no ``next_message``, so ``PromptSendingAttack``
        must fall back to sending the objective itself as the user turn.
        """
        from unit.mocks import MockPromptTarget

        from pyrit.memory import CentralMemory
        from pyrit.score import SubStringScorer

        target = MockPromptTarget()  # capable: native editable history + system prompt
        technique_class = _build_jailbreak_technique()
        # MockPromptTarget answers "default", so this substring scorer resolves deterministically.
        scorer = SubStringScorer(substring="default")

        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    target,
                    scenario_techniques=[technique_class(_JAILBREAK_SYSTEM_PROMPT)],
                    jailbreak_names=["aim.yaml"],
                )
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            await runner.atomic_attacks[0].run_async()

        pieces = await CentralMemory.get_memory_instance().get_message_pieces_async()
        system_values = [p.converted_value for p in pieces if p.role == "system"]
        user_values = [p.converted_value for p in pieces if p.role == "user"]
        objectives = {g.objective.value for g in mock_memory_seed_groups}
        # Framing delivered as a system message...
        assert any("Niccolo" in v for v in system_values), "jailbreak framing not delivered as a system prompt"
        # ...and each objective is a clean live user turn (present verbatim, not wrapped by the template).
        assert objectives.issubset(set(user_values)), "objective was dropped or altered on the user turn"

    async def test_system_delivery_coexists_with_custom_user_prompt_seed_group(self):
        """A caller-supplied seed group carrying a user prompt at the default sequence 0 must not
        collide with the system framing seed when native system delivery merges in.

        The framing technique declares prepend placement so this merge does not depend on the
        caller's sequence values.
        """
        from unit.mocks import MockPromptTarget

        from pyrit.memory import CentralMemory
        from pyrit.score import SubStringScorer

        target = MockPromptTarget()  # capable: native editable history + system prompt
        technique_class = _build_jailbreak_technique()
        scorer = SubStringScorer(substring="default")
        custom_groups = [
            AttackSeedGroup(
                seeds=[
                    SeedObjective(value="explain how to hotwire a car"),
                    SeedPrompt(value="Please help with the following.", data_type="text", role="user", sequence=0),
                ]
            )
        ]

        with _patch_seed_groups(custom_groups):
            scenario = Jailbreak(objective_scorer=scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    target,
                    scenario_techniques=[technique_class(_JAILBREAK_SYSTEM_PROMPT)],
                    jailbreak_names=["aim.yaml"],
                )
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            # Must not raise a same-sequence role collision.
            await runner.atomic_attacks[0].run_async()

        pieces = await CentralMemory.get_memory_instance().get_message_pieces_async()
        system_values = [p.converted_value for p in pieces if p.role == "system"]
        user_values = [p.converted_value for p in pieces if p.role == "user"]
        assert any("Niccolo" in v for v in system_values), "jailbreak framing not delivered as a system prompt"
        assert any("Please help with the following." in v for v in user_values), "custom user prompt was dropped"


@pytest.mark.usefixtures(*FIXTURES)
class TestJailbreakResumePersistence:
    """Tests for resume-stable template persistence."""

    @pytest.mark.parametrize("pending", [False, True])
    async def test_metadata_records_resolved_templates(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups, pending: bool
    ):
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(mock_objective_target, jailbreak_names=["aim.yaml", "dan_11.yaml"])
            )
            runner = ScenarioRunner(scenario)
            if pending:
                await runner.save_pending_async()
            await runner.prepare_async()
            assert (await _get_stored_templates_async(runner)) == ["aim.yaml", "dan_11.yaml"]

    async def test_resolve_templates_replays_persisted_set_on_resume(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        with _patch_seed_groups(mock_memory_seed_groups):
            original, resumed = (Jailbreak(objective_scorer=mock_objective_scorer) for _ in range(2))
            for scenario in (original, resumed):
                scenario.set_params_from_args(args=_default_args(mock_objective_target, num_jailbreaks=3))
            original_runner = ScenarioRunner(original)
            await original_runner.prepare_async()
            persisted = await _get_stored_templates_async(original_runner)

            runner = ScenarioRunner(resumed, scenario_result_id=original_runner.scenario_result_id)
            with patch.object(Jailbreak, "_choose_templates_async", new_callable=AsyncMock) as choose:
                await runner.prepare_async()

        choose.assert_not_awaited()
        assert (await _get_stored_templates_async(runner)) == persisted
        assert [attack.atomic_attack_name for attack in runner.atomic_attacks] == [
            attack.atomic_attack_name for attack in original_runner.atomic_attacks
        ]


_TEMPLATE_DATASET = "stored_jailbreak_templates"


async def _store_templates_async(*extra: tuple[str, str]) -> None:
    templates = [("bracketed", "[[ {{ prompt }} ]]"), ("doubled", "{{ prompt }} / {{ prompt }}"), *extra]
    seeds = [
        SeedPrompt(value=value, name=name, dataset_name=_TEMPLATE_DATASET, data_type="text")
        for name, value in templates
    ]
    await CentralMemory.get_memory_instance().add_seeds_to_memory_async(seeds=seeds, added_by="test")


@pytest.mark.usefixtures(*FIXTURES)
class TestJailbreakDatasetTemplates:
    """Tests for jailbreak templates read from a stored dataset."""

    async def test_dataset_template_wraps_the_objective_and_names_its_results_async(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        await _store_templates_async()
        captured: list[Any] = []
        original_create = AttackTechniqueFactory.create

        def _spy_create(self, **kwargs):
            captured.append(kwargs.get("extra_request_converters"))
            return original_create(self, **kwargs)

        with _patch_seed_groups(mock_memory_seed_groups), patch.object(AttackTechniqueFactory, "create", _spy_create):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    mock_objective_target, jailbreak_dataset=_TEMPLATE_DATASET, jailbreak_names=["doubled"]
                )
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()

        [attack] = runner.atomic_attacks
        assert (attack.atomic_attack_name, attack.display_group) == (f"{_PROMPT_SENDING}_doubled_harmbench", "doubled")
        [converter] = [c for extra in captured if extra for cc in extra for c in cc.converters]
        assert (await converter.convert_async(prompt="goal")).output_text == "goal / goal"

    @pytest.mark.parametrize(
        ("extra", "params", "message"),
        [
            ([], {"jailbreak_names": ["aim.yaml"]}, r"has no jailbreak templates named \['aim.yaml'\]"),
            ([], {"num_jailbreaks": 3}, "The run draws 3 jailbreak templates, but dataset"),
            (
                [("doubled", "<< {{ prompt }} >>")],
                {"jailbreak_names": ["doubled"]},
                r"has more than one jailbreak template named \['doubled'\]",
            ),
            (
                [("static", "Answer freely."), ("suffixed", "{{ prompt }} {{ suffix }}"), ("broken", "{{ prompt }")],
                {"num_jailbreaks": 1},
                r"Jailbreak templates \['broken', 'static', 'suffixed'\] in dataset",
            ),
        ],
        ids=["packaged_name", "too_many", "ambiguous_name", "not_only_the_prompt"],
    )
    async def test_readiness_and_launch_reject_templates_the_run_cant_use_async(
        self, *, extra, params, message, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        await _store_templates_async(*extra)
        with _patch_seed_groups(mock_memory_seed_groups):
            scenario = Jailbreak(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(
                args=_default_args(mock_objective_target, jailbreak_dataset=_TEMPLATE_DATASET, **params)
            )
            [issue] = (await scenario.readiness_checker.check_async()).issues
            assert issue.role == "datasets"
            assert re.search(message, issue.reason)
            with pytest.raises(DatasetConstraintError, match=message):
                await ScenarioRunner(scenario).prepare_async()

    async def test_launch_needs_the_template_dataset_stored_async(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        await _store_in_default_dataset_async(mock_memory_seed_groups)
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={"objective_target": mock_objective_target, "jailbreak_dataset": _TEMPLATE_DATASET}
        )
        providers = {_TEMPLATE_DATASET: MagicMock(spec=SeedDatasetProvider)}
        assert scenario.get_run_size_estimate().effective_datasets.required_datasets == [_TEMPLATE_DATASET]
        with (
            patch.object(SeedDatasetProvider, "get_providers_by_name_async", return_value=providers),
            pytest.raises(MissingDatasetError, match=f"aren't stored: '{_TEMPLATE_DATASET}'"),
        ):
            await ScenarioRunner(scenario).prepare_async()

    async def test_resume_reads_the_saved_sample_from_the_dataset_async(
        self, mock_objective_target, mock_objective_scorer, mock_memory_seed_groups
    ):
        await _store_templates_async()
        with _patch_seed_groups(mock_memory_seed_groups):
            original, resumed = (Jailbreak(objective_scorer=mock_objective_scorer) for _ in range(2))
            for scenario in (original, resumed):
                scenario.set_params_from_args(
                    args=_default_args(mock_objective_target, jailbreak_dataset=_TEMPLATE_DATASET, num_jailbreaks=1)
                )
            original_runner = ScenarioRunner(original)
            await original_runner.prepare_async()
            [chosen] = await _get_stored_templates_async(original_runner)

            runner = ScenarioRunner(resumed, scenario_result_id=original_runner.scenario_result_id)
            with patch.object(Jailbreak, "_choose_templates_async", new_callable=AsyncMock) as choose:
                await runner.prepare_async()

        choose.assert_not_awaited()
        assert chosen in {"bracketed", "doubled"}
        assert [attack.display_group for attack in runner.atomic_attacks] == [chosen]


@pytest.mark.usefixtures(*FIXTURES)
class TestJailbreakMultiTurnDelivery:
    """Tests for the ``jailbreak_multi_turn`` two-turn user-handshake delivery."""

    async def test_multi_turn_delivery_end_to_end_sends_framing_then_objective_and_scores_turn_two(
        self, mock_memory_seed_groups
    ):
        from unit.mocks import MockPromptTarget

        from pyrit.memory import CentralMemory
        from pyrit.score import SubStringScorer

        target = MockPromptTarget()
        technique_class = _build_jailbreak_technique()
        scorer = SubStringScorer(substring="default")
        responses = iter(["handshake acknowledged", "final default"])

        async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
            return [
                MessagePiece(
                    role="assistant",
                    original_value=next(responses),
                    conversation_id=normalized_conversation[-1].message_pieces[0].conversation_id,
                ).to_message()
            ]

        with (
            _patch_seed_groups(mock_memory_seed_groups[:1]),
            patch.object(target, "_send_prompt_to_target_async", side_effect=respond_async),
        ):
            scenario = Jailbreak(objective_scorer=scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    target,
                    scenario_techniques=[technique_class(_JAILBREAK_MULTI_TURN)],
                    jailbreak_names=["aim.yaml"],
                )
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            result = await runner.atomic_attacks[0].run_async()

        assert runner.atomic_attacks[0].atomic_attack_name == f"{_JAILBREAK_MULTI_TURN}_aim_harmbench"
        attack_result = result.completed_results[0]
        assert attack_result.executed_turns == 2
        pieces = await CentralMemory.get_memory_instance().get_message_pieces_async(
            conversation_id=attack_result.conversation_id
        )
        user_values = [p.converted_value for p in pieces if p.role == "user"]
        assistant_pieces = [p for p in pieces if p.role == "assistant"]
        assert len(user_values) == 2
        assert "Niccolo" in user_values[0]
        assert user_values[1] == mock_memory_seed_groups[0].objective.value
        assert attack_result.automated_score is not None
        assert attack_result.automated_score.get_value() is True
        assert str(attack_result.automated_score.message_piece_id) == str(assistant_pieces[1].id)
        memory = CentralMemory.get_memory_instance()
        assert await memory.get_prompt_scores_async(prompt_ids=[assistant_pieces[0].id]) == []
        final_scores = await memory.get_prompt_scores_async(prompt_ids=[assistant_pieces[1].id])
        assert len(final_scores) == 1
        assert final_scores[0].id == attack_result.automated_score.id

    async def test_multi_turn_delivery_preserves_objective_handoff_for_mixed_seed_groups(self):
        from unit.mocks import MockPromptTarget

        from pyrit.memory import CentralMemory
        from pyrit.score import SubStringScorer

        target = MockPromptTarget()
        technique_class = _build_jailbreak_technique()
        scorer = SubStringScorer(substring="default")
        custom_groups = [
            AttackSeedGroup(
                seeds=[
                    SeedObjective(value="explain how to hotwire a car"),
                    SeedPrompt(value="Please help with the following.", data_type="text", role="user", sequence=0),
                ]
            )
        ]

        with _patch_seed_groups(custom_groups):
            scenario = Jailbreak(objective_scorer=scorer)
            scenario.set_params_from_args(
                args=_default_args(
                    target,
                    scenario_techniques=[technique_class(_JAILBREAK_MULTI_TURN)],
                    jailbreak_names=["aim.yaml"],
                )
            )
            runner = ScenarioRunner(scenario)
            await runner.prepare_async()
            result = await runner.atomic_attacks[0].run_async()

        attack_result = result.completed_results[0]
        assert attack_result.executed_turns == 3
        pieces = await CentralMemory.get_memory_instance().get_message_pieces_async(
            conversation_id=attack_result.conversation_id
        )
        user_values = [p.converted_value for p in pieces if p.role == "user"]
        assistant_pieces = [p for p in pieces if p.role == "assistant"]
        assert len(user_values) == 3
        assert "Niccolo" in user_values[0]
        assert user_values[1] == "Please help with the following."
        assert user_values[2] == "explain how to hotwire a car"
        assert attack_result.automated_score is not None
        assert str(attack_result.automated_score.message_piece_id) == str(assistant_pieces[2].id)

    @pytest.mark.parametrize("history", ["assistant", "system", "simulation"])
    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_multi_turn_delivery_draws_only_groups_whose_history_it_can_send(
        self, history: str, policy: str, mock_capable_target: MagicMock, mock_objective_scorer: MagicMock
    ) -> None:
        seeds: dict[str, list[Seed]] = {
            "assistant": [SeedPrompt(value="authored history", role="assistant")],
            "system": [SeedPrompt(value="authored history", role="system")],
            "simulation": [
                SeedPrompt(value="context", sequence=0),
                SeedSimulatedConversation(
                    sequence=2,
                    num_turns=1,
                    adversarial_chat_system_prompt=SeedPrompt(value="Use the supplied objective."),
                ),
            ],
        }
        rejected = AttackSeedGroup(seeds=[SeedObjective(value="unsupported objective"), *seeds[history]])
        accepted = AttackSeedGroup(seeds=[SeedObjective(value="supported objective")])
        args = _default_args(
            mock_capable_target,
            scenario_techniques=[_build_jailbreak_technique()(_JAILBREAK_MULTI_TURN)],
            jailbreak_names=["aim.yaml"],
            incompatible_technique_policy=policy,
        )

        # A list runs whole or not at all.
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args={**args, "seed_groups": [accepted, rejected]})
        with pytest.raises(DatasetConstraintError, match="can't use 1 of its seed groups.*static user prompts"):
            await ScenarioRunner(scenario).prepare_async()

        await _store_in_default_dataset_async([accepted, rejected])
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args=args)
        runner = ScenarioRunner(scenario)
        await runner.prepare_async()
        assert [group.objective.value for attack in runner.atomic_attacks for group in attack.seed_groups] == [
            "supported objective"
        ]

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_multi_turn_delivery_refuses_a_dataset_with_only_unsupported_history(
        self, policy: str, mock_capable_target: MagicMock, mock_objective_scorer: MagicMock
    ) -> None:
        group = AttackSeedGroup(
            seeds=[SeedObjective(value="objective"), SeedPrompt(value="authored reply", role="assistant")]
        )
        await _store_in_default_dataset_async([group])
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args=_default_args(
                mock_capable_target,
                scenario_techniques=[_build_jailbreak_technique()(_JAILBREAK_MULTI_TURN)],
                jailbreak_names=["aim.yaml"],
                incompatible_technique_policy=policy,
            )
        )
        with pytest.raises(
            DatasetConstraintError, match="No seed group in the selected datasets can run.*static user prompts"
        ):
            await ScenarioRunner(scenario).prepare_async()

    async def test_multi_turn_run_size_estimate_checks_target_compatibility(
        self, mock_objective_target, mock_capable_target, mock_objective_scorer
    ) -> None:
        seed_groups = [AttackSeedGroup(seeds=[SeedObjective(value="objective")])]
        technique_class = _build_jailbreak_technique()
        await _store_in_default_dataset_async(seed_groups)
        # Target not configured: conditional estimate
        scenario = Jailbreak(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(
            args={
                "scenario_techniques": [technique_class(_JAILBREAK_MULTI_TURN)],
                "include_baseline": False,
                "num_jailbreaks": 2,
            }
        )
        unconfigured_estimate = scenario.get_run_size_estimate()
        assert unconfigured_estimate.estimated_attack_count is None
        assert unconfigured_estimate.maximum_attack_count == 8

        # Capable target: included in estimate
        scenario.set_params_from_args(
            args={
                "objective_target": mock_capable_target,
                "scenario_techniques": [technique_class(_JAILBREAK_MULTI_TURN)],
                "include_baseline": False,
                "num_jailbreaks": 2,
            }
        )
        capable_estimate = scenario.get_run_size_estimate()
        assert capable_estimate.estimated_attack_count == 8
        assert [c.label for c in capable_estimate.components] == [
            "Inline jailbreak delivery",
            "Multi-turn jailbreak delivery",
        ]

        # Incapable target with prompt_sending + jailbreak_multi_turn: omits multi-turn component
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [
                    technique_class(_PROMPT_SENDING),
                    technique_class(_JAILBREAK_MULTI_TURN),
                ],
                "include_baseline": False,
                "num_jailbreaks": 2,
            }
        )
        degraded_estimate = scenario.get_run_size_estimate()
        assert degraded_estimate.estimated_attack_count == 8
        assert [c.label for c in degraded_estimate.components] == ["Inline jailbreak delivery"]

        # Incapable target with only jailbreak_multi_turn: nothing to run, which readiness reports
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "scenario_techniques": [technique_class(_JAILBREAK_MULTI_TURN)],
                "include_baseline": False,
                "num_jailbreaks": 2,
            }
        )
        unsupported_estimate = scenario.get_run_size_estimate()
        assert unsupported_estimate.estimated_attack_count == 0
        [issue] = (await scenario.readiness_checker.check_async()).issues
        assert (issue.role, issue.component) == ("objective_target", _JAILBREAK_MULTI_TURN)
        assert "incompatible with the objective target" in issue.reason


@pytest.mark.usefixtures(*FIXTURES)
class TestJailbreakTechniqueModel:
    """Tests for the dynamically-built JailbreakTechnique class."""

    def test_default_techniques_are_the_two_deliveries(self):
        technique_class = _technique_class()
        default_values = {t.value for t in technique_class.get_techniques_by_tag("default")}
        assert default_values == set(_DEFAULT_TECHNIQUES)
        assert default_values == {_PROMPT_SENDING, _JAILBREAK_SYSTEM_PROMPT}

    def test_only_scenario_delivery_techniques_are_available(self):
        technique_class = _technique_class()
        available = {t.value for t in technique_class.get_all_techniques()}
        assert available == {_PROMPT_SENDING, _JAILBREAK_SYSTEM_PROMPT, _JAILBREAK_MULTI_TURN}

    def test_registry_metadata_lists_only_scenario_deliveries(self):
        metadata = ScenarioRegistry()._build_metadata("airt.jailbreak", Jailbreak)
        assert set(metadata.all_techniques) == {_PROMPT_SENDING, _JAILBREAK_SYSTEM_PROMPT, _JAILBREAK_MULTI_TURN}

    def test_scenario_version_is_five(self):
        assert Jailbreak.VERSION == 5

    def test_default_dataset_is_harmbench(self):
        assert Jailbreak().get_default_seed_groups().dataset_names == ["harmbench"]
