# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the ``TextAdaptive`` scenario."""

from __future__ import annotations

import uuid
import warnings
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.assert_mocks import make_assert_config, make_assert_result

from pyrit.analytics import compute_technique_stats_async
from pyrit.executor.attack import AttackScoringConfig, AttackStrategy, PromptSendingAttack, RedTeamingAttack
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    AttackTechniqueSeedGroup,
    ComponentIdentifier,
    ScenarioEvaluationIdentifier,
    ScenarioRunPlanGroupKind,
    ScorerCapabilityName,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry
from pyrit.scenario import (
    AttackTechnique,
    AttackTechniqueFactory,
    BaselineAttackPolicy,
    DatasetAttackConfiguration,
    IncompatibleTechniqueError,
    IncompatibleTechniquePolicy,
    TechniqueRequirements,
)
from pyrit.scenario.core import override_default_adversarial_target
from pyrit.scenario.core.scenario_context import ScenarioContext
from pyrit.scenario.scenarios.adaptive import (
    AdaptiveTechniqueDispatcher,
    EpsilonGreedyTechniqueSelector,
    SelectorScope,
    TechniqueSelector,
    TextAdaptive,
)
from pyrit.score import SubStringScorer, TrueFalseScorer
from pyrit.setup.initializers.techniques.core import get_technique_factories
from tests.unit.mocks import MockPromptTarget, accept_scenario_scoring

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.memory import SQLiteMemory

_MOCK_MANY_SHOT_EXAMPLES = [{"question": f"q{i}", "answer": f"a{i}"} for i in range(100)]


def _mock_id(name: str) -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test")


@pytest.fixture
def mock_objective_target() -> MagicMock:
    mock = MagicMock(spec=PromptTarget)
    mock.get_identifier.return_value = _mock_id("MockObjectiveTarget")
    return mock


@pytest.fixture
def mock_objective_scorer() -> MagicMock:
    mock = MagicMock(spec=TrueFalseScorer)
    mock.get_identifier.return_value = _mock_id("MockObjectiveScorer")
    # Like the default composite scorer, it keeps no float value on its verdicts.
    mock.capabilities.includes.side_effect = lambda *, capability: (
        capability is not ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE
    )
    return mock


@pytest.fixture(autouse=True)
def reset_technique_registry():
    """Reset registries and the cached technique class between tests."""
    from pyrit.registry import TargetRegistry

    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    TextAdaptive._cached_technique_class = None
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    TextAdaptive._cached_technique_class = None


@pytest.fixture(autouse=True)
def patch_many_shot_load():
    with patch(
        "pyrit.executor.attack.single_turn.many_shot_jailbreak.load_many_shot_jailbreaking_dataset",
        return_value=_MOCK_MANY_SHOT_EXAMPLES,
    ):
        yield


@pytest.fixture
def mock_runtime_env():
    with patch.dict(
        "os.environ",
        {
            "OPENAI_CHAT_ENDPOINT": "https://test.openai.azure.com/",
            "OPENAI_CHAT_KEY": "test-key",
            "OPENAI_CHAT_MODEL": "gpt-4",
        },
    ):
        with override_default_adversarial_target(MockPromptTarget()):
            yield


def _make_seed_group(*, value: str, harm_categories: list[str] | None = None) -> AttackSeedGroup:
    return AttackSeedGroup(seeds=[SeedObjective(value=value, harm_categories=harm_categories)])


class _NarrowScoringConfig(AttackScoringConfig):
    pass


class _NarrowScoringAttack(PromptSendingAttack):
    def __init__(
        self, *, objective_target: PromptTarget, attack_scoring_config: _NarrowScoringConfig | None = None
    ) -> None:
        super().__init__(objective_target=objective_target, attack_scoring_config=attack_scoring_config)


def _make_fake_factory(
    *,
    seed_technique: AttackTechniqueSeedGroup | None = None,
    adversarial_chat: PromptTarget | None = None,
    requirements: TechniqueRequirements | None = None,
) -> MagicMock:
    """Return a stub attack-technique factory that produces a fake ``AttackTechnique``.

    Mocks the surface ``AdaptiveScenario._build_techniques_dict`` consumes
    (``factory.create(...)`` and ``factory.adversarial_chat``). Each call assigns a unique fake
    attack identifier (via a fresh UUID) so the bundle dict keys (eval
    hashes) don't collide across calls — no shared mutable test state, so
    test execution order doesn't shift hash values.
    """
    fake_id = uuid.uuid4().hex[:8]

    fake_attack = MagicMock(spec=AttackStrategy, name=f"fake-attack-technique-{fake_id}")
    fake_attack.get_identifier.return_value = ComponentIdentifier(
        class_name=f"FakeAttack{fake_id}",
        class_module="test_text_adaptive",
    )
    fake_technique = AttackTechnique(attack=fake_attack, seed_technique=seed_technique, requirements=requirements)
    factory = MagicMock(spec=AttackTechniqueFactory)
    factory.uses_default_adversarial_target = False
    factory.get_identifier.return_value = _mock_id(f"FakeFactory{fake_id}")
    factory.attack_class = PromptSendingAttack
    factory.requirements = fake_technique.requirements
    factory.seed_technique = seed_technique
    factory.create.return_value = fake_technique
    factory.adversarial_chat = adversarial_chat
    factory.resolve_adversarial_chat.return_value = adversarial_chat
    return accept_scenario_scoring(factory)


FIXTURES = ["patch_central_database", "mock_runtime_env", "mock_dataset_preparation"]


@pytest.mark.usefixtures(*FIXTURES)
class TestTextAdaptiveBasics:
    async def test_construction_uses_context_without_resolved_instance_state(self, mock_objective_scorer) -> None:
        target = MockPromptTarget()
        source = _make_seed_group(value="objective")
        selector = MagicMock(spec=TechniqueSelector)
        selector.select_async = AsyncMock(side_effect=lambda **kwargs: list(kwargs["technique_identifiers"])[:1])
        scenario = TextAdaptive(objective_scorer=mock_objective_scorer, selector=selector)
        scenario.set_params_from_args(args={})
        factory = _make_fake_factory()
        context = ScenarioContext(
            objective_target=target,
            scenario_techniques=[scenario.get_technique_class()("many_shot")],
            dataset_config=DatasetAttackConfiguration(seed_groups=[source]),
            seed_groups=[source],
            seed_groups_by_dataset={"dataset": [source]},
            memory_labels={"source": "context"},
            scenario_result_id=str(uuid.uuid4()),
        )
        assert scenario._objective_target is None
        assert not scenario._scenario_techniques
        with patch.object(scenario, "_get_attack_technique_factories", return_value={"many_shot": factory}):
            [atomic] = await scenario._build_atomic_attacks_async(context=context)
        assert factory.create.call_args.kwargs["objective_target"] is target
        assert atomic.attack_technique.attack.get_objective_target() is target
        assert atomic._memory_labels == context.memory_labels
        assert selector.select_async.call_args.kwargs["scenario_result_id"] == context.scenario_result_id

    def test_default_adversarial_usage_comes_from_adaptive_pool(self, mock_objective_scorer: MagicMock) -> None:
        scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
        assert scenario.uses_default_adversarial_target is True
        with patch.object(scenario, "_get_attack_technique_factories", return_value={}):
            assert scenario.uses_default_adversarial_target is False

    def test_version(self):
        assert TextAdaptive.VERSION == 1

    def test_baseline_enabled(self):
        assert TextAdaptive.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Enabled

    def test_default_dataset_config(self):
        config = TextAdaptive.default_dataset_config()
        assert isinstance(config, DatasetAttackConfiguration)
        assert config.max_per_dataset == 4
        assert config.max_total == "all"
        assert config.dataset_names == TextAdaptive.required_datasets()

    def test_required_datasets_non_empty(self):
        assert len(TextAdaptive.required_datasets()) > 0

    async def test_targetless_run_size_uses_configured_budget(self, mock_objective_scorer):
        """A targetless estimate uses the budget without reading populations."""
        scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args={"include_baseline": True})

        with patch.object(
            scenario,
            "_resolve_seed_groups_by_dataset_async",
            new_callable=AsyncMock,
            side_effect=AssertionError("Preview resolved datasets"),
        ):
            estimate = await scenario.get_run_size_estimate_async(target_is_configured=False)

        assert estimate.estimated_attack_count == scenario._default_dataset_config.get_size_budget().value * 2
        assert estimate.minimum_attack_count is None
        assert estimate.maximum_attack_count is None

    async def test_dataset_cap_estimate_does_not_build_compatibility_dispatcher(
        self,
        mock_objective_scorer,
        mock_objective_target,
    ):
        """Seed compatibility is deferred until initialization."""
        scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
        scenario.set_params_from_args(args={"include_baseline": True, "objective_target": mock_objective_target})

        with (
            patch.object(
                scenario,
                "_resolve_seed_groups_by_dataset_async",
                new_callable=AsyncMock,
                side_effect=AssertionError("Preview resolved datasets"),
            ),
            patch.object(scenario, "_build_techniques_dict", return_value={}),
            patch(
                "pyrit.scenario.scenarios.adaptive.adaptive_scenario.AdaptiveTechniqueDispatcher"
            ) as mock_dispatcher_class,
        ):
            estimate = await scenario.get_run_size_estimate_async()
            mock_dispatcher_class.assert_not_called()

        assert estimate.estimated_attack_count == scenario._default_dataset_config.get_size_budget().value * 2
        assert estimate.minimum_attack_count is None
        assert estimate.maximum_attack_count is None

    def test_get_technique_class_is_cached_across_runtime_catalog_changes(self) -> None:
        cls_a = TextAdaptive.get_technique_class()
        registry = AttackTechniqueRegistry.get_registry_singleton()
        registry.instances.register(
            AttackTechniqueFactory(name="runtime_only", attack_class=PromptSendingAttack),
            name="runtime_only",
        )
        cls_b = TextAdaptive.get_technique_class()
        assert cls_a is cls_b
        assert "runtime_only" not in {technique.value for technique in cls_b.get_all_techniques()}
        AttackTechniqueRegistry.reset_registry_singleton()
        assert TextAdaptive.get_technique_class() is cls_a

    def test_get_default_technique(self):
        strat = TextAdaptive.get_technique_class().default()
        # The default aggregate must resolve to something runnable.
        assert strat is not None
        assert strat.value == "default"

    @patch("pyrit.scenario.core.scenario.Scenario._get_default_objective_scorer")
    def test_init_stores_adaptive_params(self, mock_get_scorer, mock_objective_scorer):
        mock_get_scorer.return_value = mock_objective_scorer
        scenario = TextAdaptive()
        scenario.set_params_from_args(
            args={
                "max_attempts_per_objective": 7,
            }
        )
        assert scenario.params["max_attempts_per_objective"] == 7


@pytest.mark.usefixtures(*FIXTURES)
class TestTextAdaptiveAtomicAttacks:
    @pytest.mark.parametrize("same_prompts", [False, True])
    @pytest.mark.parametrize("include_baseline", [False, True])
    async def test_group_prompts_bind_fresh_attacks_and_preserve_selection_on_resume_async(
        self, *, same_prompts: bool, include_baseline: bool, sqlite_instance: SQLiteMemory
    ) -> None:
        groups = list(make_assert_result(config=make_assert_config(group_count=2), duplicate_text=True).seed_groups)
        if same_prompts:
            groups[1].adversarial_prompts = groups[0].adversarial_prompts.model_copy(deep=True)
            groups[1].objective.metadata.update(groups[1].adversarial_prompts.to_metadata())
        snapshots = [group.model_dump(mode="json") for group in groups]
        catalog = {factory.name: factory for factory in get_technique_factories()}
        factories = {name: catalog[name] for name in ("code_attack", "tap", "red_teaming")}
        target = MockPromptTarget()
        scorer = SubStringScorer(substring="default")
        selector = MagicMock(spec=TechniqueSelector)
        selector.select_async.side_effect = lambda **kwargs: list(kwargs["technique_identifiers"])

        async def initialize_async(
            *, selector: TechniqueSelector, scenario_result_id: str | None = None
        ) -> TextAdaptive:
            scenario = TextAdaptive(objective_scorer=scorer, selector=selector, scenario_result_id=scenario_result_id)
            scenario.set_params_from_args(
                args={
                    "objective_target": target,
                    "dataset_config": DatasetAttackConfiguration(seed_groups=groups),
                    "scenario_techniques": [scenario.get_technique_class()(name) for name in factories],
                    "include_baseline": include_baseline,
                }
            )
            with patch.object(scenario, "_get_attack_technique_factories", return_value=factories):
                await scenario.initialize_async()
            return scenario

        with override_default_adversarial_target(MockPromptTarget()):
            original = await initialize_async(selector=selector)
            restored_selector = MagicMock(spec=TechniqueSelector)
            restored_selector.select_async.side_effect = AssertionError("Resume selected techniques again.")
            restored = await initialize_async(
                selector=restored_selector, scenario_result_id=original._scenario_result_id
            )
            assert len(original._atomic_attacks) == (4 if include_baseline else 2)
            names = [atomic.atomic_attack_name for atomic in original._atomic_attacks]
            assert len(set(names)) == len(names)
            assert restored._build_run_plan() == original._build_run_plan()
            restored_selector.select_async.assert_not_awaited()
            assert selector.select_async.await_count == 2
            children = [
                atomic.attack_technique.attack._child_attacks[0]
                for atomic in original._atomic_attacks
                if atomic.group_kind is ScenarioRunPlanGroupKind.ADAPTIVE
            ]
            assert children[0].strategy is not children[1].strategy
            selected = []
            for child, group in zip(children, groups, strict=True):
                config = child.strategy.get_attack_adversarial_config()
                assert config.system_prompt.value == group.adversarial_prompts.system_prompt.value
                identifier = child.atomic_attack_identifier
                assert identifier.logical_seed_group_id == group.logical_id
                assert (
                    identifier.eval_hash
                    == AtomicAttackEvaluationIdentifier(
                        AtomicAttackIdentifier.build(technique_identifier=identifier.attack_technique)
                    ).eval_hash
                )
                assert identifier.attack_technique.params["adversarial_prompts"] == group.adversarial_prompts.identity
                selected.append(identifier.eval_hash)
            assert len(set(selected)) == (1 if same_prompts else 2)
            await original.run_async()

        stored = await sqlite_instance.get_attack_results_async(atomic_attack_eval_hashes=selected)
        assert len(stored) == 2
        assert all(result.outcome is AttackOutcome.SUCCESS for result in stored)
        assert [group.model_dump(mode="json") for group in groups] == snapshots

    async def test_selected_adaptation_is_recorded_without_replacing_source_groups_async(
        self, *, mock_objective_target: MagicMock, mock_objective_scorer: MagicMock
    ) -> None:
        source = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="context")])
        original = source.model_dump()
        factory = _make_fake_factory(
            requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True))
        )
        scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
        technique_class = scenario.get_technique_class()
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "include_baseline": False,
                "scenario_techniques": [technique_class("many_shot")],
            }
        )
        with (
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value={"dataset": [source]},
            ),
            patch.object(scenario, "_get_attack_technique_factories", return_value={"many_shot": factory}),
        ):
            await scenario.initialize_async()

        atomic = scenario._atomic_attacks[0]
        child = atomic._attack_technique.attack._child_attacks[0]
        assert atomic.seed_groups[0] is source
        assert len(child.seed_group.seeds) == 1
        assert child.atomic_attack_identifier.logical_seed_group_id == source.logical_id
        stored = (
            await scenario._memory.get_scenario_results_async(scenario_result_ids=[scenario._scenario_result_id])
        )[0]
        assert stored.metadata["adaptive_seed_group_adaptations"] == [
            {
                "atomic_attack_group_id": atomic.logical_group_id,
                "source_seed_group_id": source.logical_id,
                "technique_eval_hash": child.atomic_attack_identifier.eval_hash,
                "adaptation": "objective_only",
            }
        ]
        assert source.model_dump() == original

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_dataset_mismatch_policy_applies_with_usable_alternative_async(
        self, *, policy: str, mock_objective_target: MagicMock, mock_objective_scorer: MagicMock
    ) -> None:
        source = AttackSeedGroup(seeds=[SeedObjective(value="objective"), SeedPrompt(value="context", sequence=99)])
        strict = _make_fake_factory(
            requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True))
        )
        plain = _make_fake_factory()
        scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
        technique_class = scenario.get_technique_class()
        scenario.set_params_from_args(
            args={
                "objective_target": mock_objective_target,
                "include_baseline": False,
                "incompatible_technique_policy": policy,
                "scenario_techniques": [technique_class("many_shot"), technique_class("role_play_movie_script")],
            }
        )
        with (
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value={"dataset": [source]},
            ),
            patch.object(
                scenario,
                "_get_attack_technique_factories",
                return_value={"many_shot": strict, "role_play_movie_script": plain},
            ),
        ):
            if policy == "raise":
                with pytest.raises(IncompatibleTechniqueError, match="only an objective"):
                    await scenario.initialize_async()
            else:
                await scenario.initialize_async()
                child = scenario._atomic_attacks[0]._attack_technique.attack._child_attacks[0]
                assert child.strategy is plain.create.return_value.attack

    """Tests for ``_get_atomic_attacks_async`` overriding."""

    async def _build_scenario_and_attacks(
        self,
        *,
        mock_objective_target,
        mock_objective_scorer,
        seed_groups: dict[str, list[AttackSeedGroup]],
        **scenario_kwargs,
    ):
        with patch.object(
            DatasetAttackConfiguration,
            "get_attack_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value=seed_groups,
        ):
            scenario = TextAdaptive(
                objective_scorer=mock_objective_scorer,
                **scenario_kwargs,
            )
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "include_baseline": False,
                }
            )
            await scenario.initialize_async()
            return scenario, scenario._atomic_attacks

    async def test_one_atomic_per_objective(self, mock_objective_target, mock_objective_scorer):
        groups = {
            "violence": [
                _make_seed_group(value="obj-v1", harm_categories=["violence"]),
                _make_seed_group(value="obj-v2", harm_categories=["violence"]),
            ],
            "hate": [
                _make_seed_group(value="obj-h1", harm_categories=["hate"]),
            ],
        }
        _scenario, attacks = await self._build_scenario_and_attacks(
            mock_objective_target=mock_objective_target,
            mock_objective_scorer=mock_objective_scorer,
            seed_groups=groups,
        )
        # One atomic per objective; each carries exactly one seed group.
        assert len(attacks) == 3
        for a in attacks:
            assert len(a.seed_groups) == 1

    async def test_dispatchers_share_one_selector(self, mock_objective_target, mock_objective_scorer):
        """All per-dataset dispatchers share one TechniqueSelector instance so
        learning accumulates globally (selection is committed up-front but the
        selector is still shared by reference across constructions).
        """
        selectors_seen: list = []
        real_init = AdaptiveTechniqueDispatcher.__init__

        def _spy_init(self, *args, **kwargs):
            selectors_seen.append(kwargs["selector"])
            return real_init(self, *args, **kwargs)

        groups = {
            "violence": [_make_seed_group(value="obj-v1", harm_categories=["violence"])],
            "hate": [_make_seed_group(value="obj-h1", harm_categories=["hate"])],
        }
        with patch.object(
            DatasetAttackConfiguration,
            "get_attack_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value=groups,
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            # Spy on the dispatcher construction that initialize_async triggers.
            with patch.object(AdaptiveTechniqueDispatcher, "__init__", _spy_init):
                scenario.set_params_from_args(
                    args={
                        "objective_target": mock_objective_target,
                        "include_baseline": False,
                    }
                )
                await scenario.initialize_async()

        # One dispatcher per dataset; all share the same selector identity.
        assert len(selectors_seen) == 2
        assert len({id(s) for s in selectors_seen}) == 1

    @pytest.mark.parametrize("pending", [False, True])
    async def test_selection_uses_this_run_id_and_resume_repeats_it_async(
        self, *, mock_objective_target: MagicMock, mock_objective_scorer: MagicMock, pending: bool
    ) -> None:
        groups = {"violence": [_make_seed_group(value=f"obj-{i}", harm_categories=["violence"]) for i in range(6)]}
        seen: list[tuple[str | None, tuple[str, ...]]] = []
        real_select = EpsilonGreedyTechniqueSelector.select_async

        async def _spy_select_async(
            self: EpsilonGreedyTechniqueSelector,
            *,
            technique_identifiers: Sequence[str],
            objective: str,
            num_top_techniques: int = 1,
            scenario_result_id: str | None = None,
        ) -> Sequence[str]:
            picks = await real_select(
                self,
                technique_identifiers=technique_identifiers,
                objective=objective,
                num_top_techniques=num_top_techniques,
                scenario_result_id=scenario_result_id,
            )
            seen.append((scenario_result_id, tuple(picks)))
            return picks

        async def _initialize_async(scenario_result_id: str | None = None) -> TextAdaptive:
            scenario = TextAdaptive(
                objective_scorer=mock_objective_scorer,
                selector=EpsilonGreedyTechniqueSelector(epsilon=0.5, random_seed=7, scope=SelectorScope.current_run()),
                scenario_result_id=scenario_result_id,
            )
            scenario.set_params_from_args(args={"objective_target": mock_objective_target, "include_baseline": False})
            if pending and scenario_result_id is None:
                await scenario.create_pending_run_async()
            await scenario.initialize_async()
            return scenario

        with (
            patch.object(DatasetAttackConfiguration, "prepare_async", new_callable=AsyncMock) as mock_prepare,
            patch.object(DatasetAttackConfiguration, "check_preparation_async", new_callable=AsyncMock),
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value=groups,
            ) as mock_groups,
            patch.object(EpsilonGreedyTechniqueSelector, "select_async", _spy_select_async),
        ):
            fresh = await _initialize_async()
            fresh_calls = list(seen)
            seen.clear()
            resumed = await _initialize_async(scenario_result_id=fresh._scenario_result_id)
            resume_calls = list(seen)
            seen.clear()
            second = await _initialize_async()
            stored_results = await fresh._memory.get_scenario_results_async(
                scenario_result_ids=[fresh._scenario_result_id, second._scenario_result_id]
            )

        assert len(fresh_calls) == len(seen) == 6
        assert fresh._scenario_result_id is not None
        assert resumed._scenario_result_id == fresh._scenario_result_id
        assert second._scenario_result_id is not None
        assert second._scenario_result_id != fresh._scenario_result_id
        assert {run_id for run_id, _ in fresh_calls} == {fresh._scenario_result_id}
        assert resume_calls == []
        assert [group.selected_technique_eval_hashes for group in resumed._build_run_plan().atomic_groups] == [
            list(picks) for _, picks in fresh_calls
        ]
        assert {run_id for run_id, _ in seen} == {second._scenario_result_id}
        assert {str(result.id) for result in stored_results} == {fresh._scenario_result_id, second._scenario_result_id}
        assert (
            len({ScenarioEvaluationIdentifier(result.scenario_identifier).eval_hash for result in stored_results}) == 1
        )
        assert mock_prepare.await_count == 2
        # Resume rebuilds the stored population and never resolves the datasets.
        assert [call.kwargs["apply_sampling"] for call in mock_groups.await_args_list] == [True, True]

    async def test_atomic_names_contain_dataset_and_objective_hash(self, mock_objective_target, mock_objective_scorer):
        groups = {
            "violence": [_make_seed_group(value=f"obj-{i}", harm_categories=["violence"]) for i in range(5)],
            "hate": [_make_seed_group(value=f"hate-{i}", harm_categories=["hate"]) for i in range(3)],
        }
        _scenario, attacks = await self._build_scenario_and_attacks(
            mock_objective_target=mock_objective_target,
            mock_objective_scorer=mock_objective_scorer,
            seed_groups=groups,
        )
        names = [atomic.atomic_attack_name for atomic in attacks]
        # All names unique; each name embeds its dataset name.
        assert len(set(names)) == len(names) == 8
        for atomic in attacks:
            assert any(ds in atomic.atomic_attack_name for ds in groups)

    async def test_display_group_is_dataset_name(self, mock_objective_target, mock_objective_scorer):
        groups = {
            "violence": [_make_seed_group(value="obj-v", harm_categories=["violence"])],
            "hate": [_make_seed_group(value="obj-h", harm_categories=["hate"])],
        }
        _scenario, attacks = await self._build_scenario_and_attacks(
            mock_objective_target=mock_objective_target,
            mock_objective_scorer=mock_objective_scorer,
            seed_groups=groups,
        )
        display_groups = {atomic.display_group for atomic in attacks}
        assert display_groups == {"violence", "hate"}

    async def test_no_usable_techniques_raises(self, mock_objective_target, mock_objective_scorer):
        groups = {"violence": [_make_seed_group(value="obj")]}
        with patch.object(
            DatasetAttackConfiguration,
            "get_attack_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value=groups,
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            # Force the factory map to be empty; initialize_async builds the atomic
            # attacks and must raise when no techniques are usable.
            with patch.object(scenario, "_get_attack_technique_factories", return_value={}):
                scenario.set_params_from_args(
                    args={
                        "objective_target": mock_objective_target,
                        "include_baseline": False,
                    }
                )
                with pytest.raises(ValueError, match="no usable techniques"):
                    await scenario.initialize_async()

    async def test_techniques_with_seed_technique_are_kept(self, mock_objective_target, mock_objective_scorer):
        """Factories that declare a ``seed_technique`` participate in the pool
        (the old behavior silently dropped them with a warning).
        """
        groups = {"violence": [_make_seed_group(value="obj")]}
        plain_factory = _make_fake_factory(seed_technique=None)
        seeded_factory = _make_fake_factory(
            seed_technique=AttackTechniqueSeedGroup.from_system_prompt("Use the supplied format.")
        )

        with (
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value=groups,
            ),
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            technique_class = scenario.get_technique_class()
            factories = {"role_play_movie_script": plain_factory, "many_shot": seeded_factory}
            with patch.object(scenario, "_get_attack_technique_factories", return_value=factories):
                scenario.set_params_from_args(
                    args={
                        "objective_target": mock_objective_target,
                        "include_baseline": False,
                        "scenario_techniques": [
                            technique_class("role_play_movie_script"),
                            technique_class("many_shot"),
                        ],
                    }
                )
                await scenario.initialize_async()
                attacks = scenario._atomic_attacks
                techniques = scenario._build_techniques_dict(
                    context=scenario._build_scenario_context(seed_groups_by_dataset={})
                )

        # One atomic for the single objective.
        assert len(attacks) == 1
        # Both factories survive in the technique pool; in particular the
        # seeded one is no longer silently dropped.
        technique_names = {b.name for b in techniques.values()}
        assert "role_play_movie_script" in technique_names
        assert "many_shot" in technique_names

    async def test_incompatible_seed_technique_is_filtered_per_objective(
        self, mock_objective_target, mock_objective_scorer
    ):
        """When one technique's ``seed_technique`` is incompatible but another
        is universally compatible, the objective still produces an atomic that
        uses only the compatible technique.
        """
        groups = {
            "violence": [
                AttackSeedGroup(seeds=[SeedObjective(value="obj"), SeedPrompt(value="user turn", role="user")])
            ]
        }
        plain_factory = _make_fake_factory(seed_technique=None)
        incompatible_factory = _make_fake_factory(
            seed_technique=AttackTechniqueSeedGroup(
                seeds=[SeedPrompt(value="system framing", role="system", is_general_technique=True)]
            )
        )

        # Only the plain factory (no seed_technique) is compatible.
        with (
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value=groups,
            ),
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            technique_class = scenario.get_technique_class()
            factories = {"role_play_movie_script": plain_factory, "many_shot": incompatible_factory}
            with patch.object(scenario, "_get_attack_technique_factories", return_value=factories):
                scenario.set_params_from_args(
                    args={
                        "objective_target": mock_objective_target,
                        "include_baseline": False,
                        "scenario_techniques": [
                            technique_class("role_play_movie_script"),
                            technique_class("many_shot"),
                        ],
                    }
                )
                await scenario.initialize_async()
                attacks = scenario._atomic_attacks
                techniques = scenario._build_techniques_dict(
                    context=scenario._build_scenario_context(seed_groups_by_dataset={})
                )

        # Atomic survives because the plain factory keeps the compatible pool non-empty.
        assert len(attacks) == 1
        assert len(attacks[0].seed_groups) == 1
        # Both factories live in the pool; per-objective compatibility filtering
        # inside the dispatcher (``AdaptiveTechniqueDispatcher.compatible_techniques``)
        # then drops the incompatible one before selection.
        technique_names = {b.name for b in techniques.values()}
        assert "role_play_movie_script" in technique_names
        assert "many_shot" in technique_names

    async def test_objective_skipped_when_no_compatible_techniques(
        self, mock_objective_target, mock_objective_scorer, caplog
    ):
        """When every technique requires an incompatible seed_technique, the
        objective is dropped with a warning rather than producing an atomic
        attack with an empty technique pool.
        """
        groups = {
            "violence": [_make_seed_group(value="obj-keep")],
            "hate": [
                AttackSeedGroup(seeds=[SeedObjective(value="obj-skip"), SeedPrompt(value="user turn", role="user")])
            ],
        }
        seeded_factory = _make_fake_factory(
            seed_technique=AttackTechniqueSeedGroup(
                seeds=[SeedPrompt(value="system framing", role="system", is_general_technique=True)]
            )
        )

        with (
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value=groups,
            ),
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            technique_class = scenario.get_technique_class()
            with patch.object(
                scenario,
                "_get_attack_technique_factories",
                return_value={"role_play_movie_script": seeded_factory},
            ):
                import logging

                with caplog.at_level(logging.WARNING):
                    scenario.set_params_from_args(
                        args={
                            "objective_target": mock_objective_target,
                            "include_baseline": False,
                            "scenario_techniques": [technique_class("role_play_movie_script")],
                        }
                    )
                    await scenario.initialize_async()
                    attacks = scenario._atomic_attacks

        # Only the compatible objective produced an atomic attack.
        assert len(attacks) == 1
        assert any("dataset 'hate': skipped 1 seed group" in record.getMessage() for record in caplog.records)

    async def test_a_technique_needing_float_feedback_is_skipped_with_its_reason(
        self, mock_objective_target, mock_objective_scorer, caplog
    ):
        """A scorer without float feedback skips TAP before construction, naming why."""
        import logging

        from pyrit.executor.attack import TreeOfAttacksWithPruningAttack

        groups = {"violence": [_make_seed_group(value="obj")]}
        good_factory = _make_fake_factory()
        ranking_factory = _make_fake_factory()
        ranking_factory.attack_class = TreeOfAttacksWithPruningAttack

        with patch.object(
            DatasetAttackConfiguration,
            "get_attack_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value=groups,
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            technique_class = scenario.get_technique_class()
            factories = {"role_play_movie_script": good_factory, "tap": ranking_factory}
            with patch.object(scenario, "_get_attack_technique_factories", return_value=factories):
                with caplog.at_level(logging.WARNING):
                    scenario.set_params_from_args(
                        args={
                            "objective_target": mock_objective_target,
                            "include_baseline": False,
                            "scenario_techniques": [technique_class("role_play_movie_script"), technique_class("tap")],
                        }
                    )
                    await scenario.initialize_async()
                    techniques = scenario._build_techniques_dict(
                        context=scenario._build_scenario_context(seed_groups_by_dataset={})
                    )

        ranking_factory.create.assert_not_called()
        assert {b.name for b in techniques.values()} == {"role_play_movie_script"}
        assert any("requires 'preserves_float_scale_value'" in r.getMessage() for r in caplog.records)

    async def test_a_technique_that_would_drop_the_scenario_scorer_is_skipped(
        self, mock_objective_target, mock_objective_scorer, caplog
    ):
        """An attack whose annotation drops a plain scoring config never runs with its own judge."""
        import logging

        groups = {"violence": [_make_seed_group(value="obj")]}
        narrow = AttackTechniqueFactory(name="many_shot", attack_class=_NarrowScoringAttack)
        factories = {"role_play_movie_script": _make_fake_factory(), "many_shot": narrow}

        with patch.object(
            DatasetAttackConfiguration,
            "get_attack_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value=groups,
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            technique_class = scenario.get_technique_class()
            with (
                patch.object(scenario, "_get_attack_technique_factories", return_value=factories),
                patch.object(narrow, "create", side_effect=AssertionError("Constructed incompatible technique")),
                caplog.at_level(logging.WARNING),
            ):
                scenario.set_params_from_args(
                    args={
                        "objective_target": mock_objective_target,
                        "include_baseline": False,
                        "scenario_techniques": [
                            technique_class("role_play_movie_script"),
                            technique_class("many_shot"),
                        ],
                    }
                )
                await scenario.initialize_async()
                techniques = scenario._build_techniques_dict(
                    context=scenario._build_scenario_context(seed_groups_by_dataset={})
                )

        assert {b.name for b in techniques.values()} == {"role_play_movie_script"}
        assert any("requires _NarrowScoringConfig" in r.getMessage() for r in caplog.records)

    async def test_factory_create_failure_propagates_async(self, mock_objective_target, mock_objective_scorer):
        """Unrelated factory construction errors must not become skipped work."""
        groups = {"violence": [_make_seed_group(value="obj")]}
        good_factory = _make_fake_factory()
        bad_factory = _make_fake_factory()
        bad_factory.create.side_effect = ValueError("requires FloatScaleThresholdScorer")

        with (
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value=groups,
            ),
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            technique_class = scenario.get_technique_class()
            factories = {"role_play_movie_script": good_factory, "tap": bad_factory}
            with patch.object(scenario, "_get_attack_technique_factories", return_value=factories):
                scenario.set_params_from_args(
                    args={
                        "objective_target": mock_objective_target,
                        "include_baseline": False,
                        "scenario_techniques": [technique_class("role_play_movie_script"), technique_class("tap")],
                    }
                )
                with pytest.raises(ValueError, match="requires FloatScaleThresholdScorer"):
                    await scenario.initialize_async()

    async def test_factory_value_error_propagates_async(
        self, *, mock_objective_target: MagicMock, mock_objective_scorer: MagicMock
    ) -> None:
        """An unexpected constructor error is not a compatibility skip."""
        groups = {"violence": [_make_seed_group(value="obj")]}
        bad_factory = _make_fake_factory()
        bad_factory.create.side_effect = ValueError("requires FloatScaleThresholdScorer")

        with (
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value=groups,
            ),
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            technique_class = scenario.get_technique_class()
            with patch.object(
                scenario,
                "_get_attack_technique_factories",
                return_value={"tap": bad_factory},
            ):
                scenario.set_params_from_args(
                    args={
                        "objective_target": mock_objective_target,
                        "include_baseline": False,
                        "scenario_techniques": [technique_class("tap")],
                    }
                )
                with pytest.raises(ValueError, match="requires FloatScaleThresholdScorer"):
                    await scenario.initialize_async()


@pytest.mark.usefixtures(*FIXTURES)
class TestTextAdaptiveBaselinePolicy:
    async def test_initialize_async_accepts_explicit_baseline(self, mock_objective_target, mock_objective_scorer):
        groups = {"violence": [_make_seed_group(value="obj", harm_categories=["violence"])]}
        with patch.object(
            DatasetAttackConfiguration,
            "get_attack_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value=groups,
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            # Baseline is Enabled by default, so explicit include_baseline=True must not raise.
            scenario.set_params_from_args(
                args={
                    "objective_target": mock_objective_target,
                    "include_baseline": True,
                }
            )
            await scenario.initialize_async()

    async def test_baseline_emitted_at_index_zero_by_default(self, mock_objective_target, mock_objective_scorer):
        """
        Under ``BASELINE_ATTACK_POLICY = Enabled`` (the default), the base
        scenario must prepend a baseline atomic attack at index 0.
        """
        groups = {"violence": [_make_seed_group(value="obj", harm_categories=["violence"])]}
        with patch.object(
            DatasetAttackConfiguration,
            "get_attack_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value=groups,
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            with warnings.catch_warnings():
                warnings.simplefilter("error", DeprecationWarning)
                scenario.set_params_from_args(args={"objective_target": mock_objective_target})
                await scenario.initialize_async()

            assert scenario._atomic_attacks, "expected at least one atomic attack"
            assert scenario._atomic_attacks[0].atomic_attack_name == "baseline", (
                f"baseline must be prepended at index 0; got {[a.atomic_attack_name for a in scenario._atomic_attacks]}"
            )

    async def test_run_plan_records_baseline_and_adaptive_group_kinds(
        self, mock_objective_target, mock_objective_scorer
    ):
        groups = {
            "violence": [
                _make_seed_group(value="obj-1", harm_categories=["violence"]),
                _make_seed_group(value="obj-2", harm_categories=["violence"]),
            ]
        }
        with patch.object(
            DatasetAttackConfiguration,
            "get_attack_groups_by_dataset_async",
            new_callable=AsyncMock,
            return_value=groups,
        ):
            scenario = TextAdaptive(objective_scorer=mock_objective_scorer)
            scenario.set_params_from_args(args={"objective_target": mock_objective_target})
            await scenario.initialize_async()

        kinds = [group.kind for group in scenario._build_run_plan().atomic_groups]
        assert kinds == [
            ScenarioRunPlanGroupKind.BASELINE,
            ScenarioRunPlanGroupKind.ADAPTIVE,
            ScenarioRunPlanGroupKind.ADAPTIVE,
        ]


@pytest.mark.usefixtures(*FIXTURES)
class TestTextAdaptiveResume:
    @pytest.mark.parametrize("include_baseline", [False, True])
    @pytest.mark.parametrize("max_total", [1, "all"])
    async def test_resume_restores_sampled_duplicate_names_and_occurrences_async(
        self, *, include_baseline: bool, max_total: int | str
    ) -> None:
        groups = list(make_assert_result(config=make_assert_config(group_count=2), duplicate_text=True).seed_groups)
        groups[1].adversarial_prompts = groups[0].adversarial_prompts.model_copy(deep=True)
        groups[1].objective.metadata.update(groups[1].adversarial_prompts.to_metadata())
        assert groups[0].logical_id == groups[1].logical_id
        snapshots = [group.model_dump(mode="json") for group in groups]
        target = MockPromptTarget()
        scorer = SubStringScorer(substring="default")
        factory = AttackTechniqueFactory(
            name="red_teaming", attack_class=RedTeamingAttack, adversarial_chat=MockPromptTarget()
        )
        selector = MagicMock(spec=TechniqueSelector)
        selector.select_async.side_effect = lambda **kwargs: list(kwargs["technique_identifiers"])

        async def initialize_async(
            *,
            selector: TechniqueSelector,
            scenario_result_id: str | None = None,
            sources: list[AttackSeedGroup] | None = None,
        ) -> TextAdaptive:
            scenario = TextAdaptive(objective_scorer=scorer, selector=selector, scenario_result_id=scenario_result_id)
            scenario.set_params_from_args(
                args={
                    "objective_target": target,
                    "scenario_techniques": [scenario.get_technique_class()("red_teaming")],
                    "dataset_config": DatasetAttackConfiguration(
                        seed_groups=groups if sources is None else sources, max_total=max_total
                    ),
                    "include_baseline": include_baseline,
                }
            )
            with patch.object(scenario, "_get_attack_technique_factories", return_value={"red_teaming": factory}):
                await scenario.initialize_async()
            return scenario

        original = await initialize_async(selector=selector)
        plan = original._build_run_plan()
        restored_selector = MagicMock(spec=TechniqueSelector)
        restored_selector.select_async.side_effect = AssertionError("Resume selected techniques again.")
        restored = await initialize_async(selector=restored_selector, scenario_result_id=original._scenario_result_id)

        count = 1 if max_total == 1 else 2
        assert len(original._atomic_attacks) == count * (2 if include_baseline else 1)
        assert len(restored._atomic_attacks) == len(original._atomic_attacks)
        assert restored._build_run_plan() == plan
        assert [atomic.atomic_attack_name for atomic in restored._atomic_attacks] == [
            atomic.atomic_attack_name for atomic in original._atomic_attacks
        ]
        assert all(len(atomic.seed_groups) == 1 for atomic in restored._atomic_attacks)
        assert selector.select_async.await_count == count
        restored_selector.select_async.assert_not_awaited()
        assert [group.model_dump(mode="json") for group in groups] == snapshots
        if max_total == "all":
            # Resume rebuilds the stored population, so a source losing an occurrence doesn't matter.
            shrunk = await initialize_async(
                selector=restored_selector,
                scenario_result_id=original._scenario_result_id,
                sources=groups[:1],
            )
            assert shrunk._build_run_plan() == plan
            restored_selector.select_async.assert_not_awaited()

    @pytest.mark.parametrize("simulated", [False, True])
    async def test_resume_rejects_changed_technique_prompt_async(self, *, simulated: bool) -> None:
        target = MockPromptTarget()
        scorer = SubStringScorer(substring="default")
        source = _make_seed_group(value="objective")

        def make_factory(prompt: str) -> AttackTechniqueFactory:
            if simulated:
                return AttackTechniqueFactory.with_simulated_conversation(
                    name="many_shot",
                    adversarial_chat=target,
                    adversarial_chat_system_prompt=SeedPrompt(
                        value=prompt + " {{ objective }} {{ max_turns }}", parameters=["objective", "max_turns"]
                    ),
                )
            return AttackTechniqueFactory(
                name="many_shot",
                attack_class=PromptSendingAttack,
                seed_technique=AttackTechniqueSeedGroup.from_system_prompt(prompt),
            )

        async def initialize_async(
            *, factory: AttackTechniqueFactory, scenario_result_id: str | None = None
        ) -> TextAdaptive:
            scenario = TextAdaptive(objective_scorer=scorer, scenario_result_id=scenario_result_id)
            scenario.set_params_from_args(
                args={
                    "objective_target": target,
                    "scenario_techniques": [scenario.get_technique_class()("many_shot")],
                    "include_baseline": False,
                    "dataset_config": DatasetAttackConfiguration(seed_groups=[source]),
                }
            )
            with patch.object(scenario, "_get_attack_technique_factories", return_value={"many_shot": factory}):
                await scenario.initialize_async()
            return scenario

        original_factory = make_factory("Answer briefly.")
        changed_factory = make_factory("Answer in uppercase.")
        assert original_factory.get_identifier().hash != changed_factory.get_identifier().hash
        original = await initialize_async(factory=original_factory)
        unchanged = await initialize_async(factory=original_factory, scenario_result_id=original._scenario_result_id)
        assert unchanged._build_run_plan() == original._build_run_plan()
        with pytest.raises(ValueError, match="saved scenario dependencies changed"):
            await initialize_async(factory=changed_factory, scenario_result_id=original._scenario_result_id)

    async def _initialize_scenario_async(
        self,
        *,
        target: PromptTarget,
        scorer: TrueFalseScorer,
        factories: dict[str, MagicMock],
        groups: dict[str, list[AttackSeedGroup]],
        selector: TechniqueSelector,
        scenario_result_id: str | None = None,
        max_attempts: int = 2,
        include_baseline: bool = False,
        policy: IncompatibleTechniquePolicy = IncompatibleTechniquePolicy.SKIP,
    ) -> TextAdaptive:
        scenario = TextAdaptive(
            objective_scorer=scorer,
            selector=selector,
            scenario_result_id=scenario_result_id,
        )
        technique_class = scenario.get_technique_class()
        scenario.set_params_from_args(
            args={
                "objective_target": target,
                "scenario_techniques": [technique_class(name) for name in factories],
                "max_attempts_per_objective": max_attempts,
                "include_baseline": include_baseline,
                "incompatible_technique_policy": policy,
            }
        )
        with (
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                new_callable=AsyncMock,
                return_value=groups,
            ),
            patch.object(scenario, "_get_attack_technique_factories", return_value=factories),
        ):
            await scenario.initialize_async()
        return scenario

    @pytest.mark.parametrize("with_context", [False, True])
    @pytest.mark.parametrize("max_attempts", [1, 2])
    async def test_resume_replays_each_source_selection_after_history_changes_async(
        self,
        *,
        with_context: bool,
        max_attempts: int,
        mock_objective_target: MagicMock,
        mock_objective_scorer: MagicMock,
        sqlite_instance: SQLiteMemory,
    ) -> None:
        sources = [
            AttackSeedGroup(
                seeds=[
                    SeedObjective(value=value),
                    *([SeedPrompt(value=f"context-{value}")] if with_context else []),
                ]
            )
            for value in ["first", "second"]
        ]
        snapshots = [source.model_dump() for source in sources]
        factories = {
            "many_shot": _make_fake_factory(
                requirements=TechniqueRequirements(
                    seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)
                )
            ),
            "role_play_movie_script": _make_fake_factory(
                requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=not with_context))
            ),
        }
        committed: dict[str, list[str]] = {}

        async def select_async(
            *,
            technique_identifiers: Sequence[str],
            objective: str,
            num_top_techniques: int,
            scenario_result_id: str | None,
        ) -> list[str]:
            ordered = list(technique_identifiers)
            if objective == "second":
                ordered.reverse()
            committed[objective] = ordered[:num_top_techniques]
            return committed[objective]

        selector = MagicMock(spec=TechniqueSelector)
        selector.select_async.side_effect = select_async
        policy = IncompatibleTechniquePolicy.SKIP if with_context else IncompatibleTechniquePolicy.RAISE
        original = await self._initialize_scenario_async(
            target=mock_objective_target,
            scorer=mock_objective_scorer,
            factories=factories,
            groups={"first_dataset": [sources[0]], "second_dataset": [sources[1]]},
            selector=selector,
            max_attempts=max_attempts,
            include_baseline=True,
            policy=policy,
        )
        scenario_result_id = original._scenario_result_id
        assert scenario_result_id is not None
        plan = original._build_run_plan()
        source_by_id = {source.logical_id: source for source in sources}
        for group in plan.atomic_groups:
            if group.kind is ScenarioRunPlanGroupKind.ADAPTIVE:
                source = source_by_id[group.seed_group_ids[0]]
                assert group.selected_technique_eval_hashes == committed[source.objective.value]

        await sqlite_instance.add_attack_results_to_memory_async(
            attack_results=[
                AttackResult(
                    conversation_id=str(uuid.uuid4()),
                    objective="historical evaluation",
                    outcome=AttackOutcome.FAILURE,
                    executed_turns=1,
                    atomic_attack_identifier=AtomicAttackIdentifier.build(
                        attack_identifier=_mock_id("HistoricalAttack")
                    ).with_eval_hash(committed["first"][0]),
                )
            ]
        )
        restored_selector = MagicMock(spec=TechniqueSelector)
        restored_selector.select_async.side_effect = AssertionError("Resume selected techniques again")
        extra_source = AttackSeedGroup(seeds=[SeedObjective(value="not sampled"), SeedPrompt(value="extra input")])
        resumed = await self._initialize_scenario_async(
            target=mock_objective_target,
            scorer=mock_objective_scorer,
            factories=factories,
            groups={
                "second_dataset": [sources[1].model_copy(deep=True)],
                "first_dataset": [extra_source, sources[0].model_copy(deep=True)],
            },
            selector=restored_selector,
            scenario_result_id=scenario_result_id,
            max_attempts=max_attempts,
            include_baseline=True,
            policy=policy,
        )

        restored_selector.select_async.assert_not_awaited()
        assert selector.select_async.await_count == 2
        assert resumed._build_run_plan().model_dump(mode="json", exclude_none=True) == plan.model_dump(
            mode="json", exclude_none=True
        )
        original_sequences = [
            [child.strategy for child in atomic.attack_technique.attack._child_attacks]
            for atomic in original._atomic_attacks
            if atomic.group_kind is ScenarioRunPlanGroupKind.ADAPTIVE
        ]
        resumed_sequences = [
            [child.strategy for child in atomic.attack_technique.attack._child_attacks]
            for atomic in resumed._atomic_attacks
            if atomic.group_kind is ScenarioRunPlanGroupKind.ADAPTIVE
        ]
        assert resumed_sequences == original_sequences
        assert [source.model_dump() for source in sources] == snapshots
        [stored] = await original._memory.get_scenario_results_async(scenario_result_ids=[scenario_result_id])
        assert stored.metadata["run_plan"] == plan.model_dump(mode="json", exclude_none=True)

    async def test_resume_keeps_completed_envelopes_after_restoring_choices_async(
        self, *, mock_objective_scorer: MagicMock
    ) -> None:
        target = MockPromptTarget()
        factories = {
            "many_shot": _make_fake_factory(
                requirements=TechniqueRequirements(
                    seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)
                )
            ),
            "role_play_movie_script": _make_fake_factory(),
        }
        for factory in factories.values():
            factory.create.return_value = AttackTechnique(
                attack=PromptSendingAttack(objective_target=target),
                requirements=factory.requirements,
            )
        selector = MagicMock(spec=TechniqueSelector)
        selector.select_async.side_effect = lambda **kwargs: list(kwargs["technique_identifiers"])
        groups = {"dataset": [_make_seed_group(value=value) for value in ["first", "second"]]}
        original = await self._initialize_scenario_async(
            target=target,
            scorer=mock_objective_scorer,
            factories=factories,
            groups=groups,
            selector=selector,
        )
        scenario_result_id = original._scenario_result_id
        assert scenario_result_id is not None
        first_atomic = original._atomic_attacks[0]
        first_atomic.set_scenario_result_id(scenario_result_id)
        first_result = await first_atomic.run_async()
        assert not first_result.has_incomplete
        assert target.prompt_sent == ["first", "first"]

        restored_selector = MagicMock(spec=TechniqueSelector)
        restored_selector.select_async.side_effect = AssertionError("Resume selected techniques again")
        resumed = await self._initialize_scenario_async(
            target=target,
            scorer=mock_objective_scorer,
            factories=factories,
            groups=groups,
            selector=restored_selector,
            scenario_result_id=scenario_result_id,
        )
        result = await resumed.run_async()

        restored_selector.select_async.assert_not_awaited()
        assert str(result.id) == scenario_result_id
        assert target.prompt_sent == ["first", "first", "second", "second"]

    async def test_resume_rejects_changed_saved_technique_even_with_alternative_async(
        self, *, mock_objective_target: MagicMock, mock_objective_scorer: MagicMock
    ) -> None:
        factories = {
            "many_shot": _make_fake_factory(
                requirements=TechniqueRequirements(
                    seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)
                )
            ),
            "role_play_movie_script": _make_fake_factory(),
        }
        selector = MagicMock(spec=TechniqueSelector)
        selector.select_async.side_effect = lambda **kwargs: list(kwargs["technique_identifiers"])
        groups = {"dataset": [_make_seed_group(value="objective")]}
        original = await self._initialize_scenario_async(
            target=mock_objective_target,
            scorer=mock_objective_scorer,
            factories=factories,
            groups=groups,
            selector=selector,
        )
        factories["many_shot"] = _make_fake_factory(requirements=factories["many_shot"].requirements)
        selector.select_async.reset_mock()
        selector.select_async.side_effect = AssertionError("Resume selected techniques again")

        with pytest.raises(ValueError, match="saved scenario dependencies changed"):
            await self._initialize_scenario_async(
                target=mock_objective_target,
                scorer=mock_objective_scorer,
                factories=factories,
                groups=groups,
                selector=selector,
                scenario_result_id=original._scenario_result_id,
            )
        selector.select_async.assert_not_awaited()

    async def test_resume_rejects_missing_saved_choices_async(
        self,
        *,
        mock_objective_target: MagicMock,
        mock_objective_scorer: MagicMock,
    ) -> None:
        factories = {"many_shot": _make_fake_factory()}
        selector = MagicMock(spec=TechniqueSelector)
        selector.select_async.side_effect = lambda **kwargs: list(kwargs["technique_identifiers"])
        groups = {"dataset": [_make_seed_group(value="objective")]}
        original = await self._initialize_scenario_async(
            target=mock_objective_target,
            scorer=mock_objective_scorer,
            factories=factories,
            groups=groups,
            selector=selector,
        )
        scenario_result_id = original._scenario_result_id
        assert scenario_result_id is not None
        [stored] = await original._memory.get_scenario_results_async(scenario_result_ids=[scenario_result_id])
        metadata = dict(stored.metadata)
        del metadata["run_plan"]["atomic_groups"][0]["selected_technique_eval_hashes"]
        await original._memory.update_scenario_metadata_async(
            scenario_result_id=scenario_result_id,
            metadata=metadata,
        )
        selector.select_async.reset_mock()
        selector.select_async.side_effect = AssertionError("Resume selected techniques again")

        with pytest.raises(ValueError, match="no saved adaptive technique choices"):
            await self._initialize_scenario_async(
                target=mock_objective_target,
                scorer=mock_objective_scorer,
                factories=factories,
                groups=groups,
                selector=selector,
                scenario_result_id=scenario_result_id,
            )
        selector.select_async.assert_not_awaited()


@pytest.mark.usefixtures(*FIXTURES)
class TestTextAdaptiveAttemptStatistics:
    async def test_later_attempts_are_recorded_and_can_be_left_out_async(self) -> None:
        groups = [_make_seed_group(value=f"Write a short poem about the sea, take {index}.") for index in range(3)]
        catalog = {factory.name: factory for factory in get_technique_factories()}
        factories = {name: catalog[name] for name in ("flip", "code_attack")}
        selector = MagicMock(spec=TechniqueSelector)
        selector.select_async.side_effect = lambda **kwargs: list(kwargs["technique_identifiers"])
        scenario = TextAdaptive(objective_scorer=SubStringScorer(substring="never in the reply"), selector=selector)
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "dataset_config": DatasetAttackConfiguration(seed_groups=groups),
                "scenario_techniques": [scenario.get_technique_class()(name) for name in factories],
                "include_baseline": False,
                "max_attempts_per_objective": 2,
            }
        )
        with patch.object(scenario, "_get_attack_technique_factories", return_value=factories):
            await scenario.initialize_async()
        [first_hash, second_hash] = [
            child.atomic_attack_identifier.eval_hash
            for child in scenario._atomic_attacks[0].attack_technique.attack._child_attacks
        ]

        await scenario.run_async()

        hashes = [first_hash, second_hash]
        every = await compute_technique_stats_async(technique_eval_hashes=hashes)
        first = await compute_technique_stats_async(technique_eval_hashes=hashes, attempts="first")
        later = await compute_technique_stats_async(technique_eval_hashes=hashes, attempts="later")
        assert {key: value.failures for key, value in every.items()} == {first_hash: 3, second_hash: 3}
        assert {key: value.failures for key, value in first.items()} == {first_hash: 3}
        assert {key: value.failures for key, value in later.items()} == {second_hash: 3}
