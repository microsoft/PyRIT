# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the post-collapse AdversarialBenchmark scenario.

AdversarialBenchmark now owns its adversarial target axis directly via
the ``adversarial_targets`` parameter declared in
``supported_parameters``. Targets are user-supplied registry names
that resolve to ``PromptTarget`` instances via ``TargetRegistry``. The
``(technique × target × dataset)`` cross-product is built lazily inside
``_build_atomic_attacks_async`` using factory.create() with an
adversarial config override; no global ``AttackTechniqueRegistry``
state is mutated.

These tests cover the new contract:
* Class metadata (VERSION, BASELINE policy, defaults).
* Technique enum is built from registered factories with ``uses_adversarial=True``
  that do not bake their own ``adversarial_chat``; the default expands to the exact
  benchmark set while the ``light`` aggregate remains selectable.
* ``supported_parameters`` declares ``adversarial_targets: list[str]``.
* Every selected adversarial technique receives shared guidance without global mutation.
* ``_resolve_adversarial_targets`` raises with available names on typos.
* ``_build_atomic_attacks_async`` produces ``N × M × D`` atomic attacks
  with the expected ``atomic_attack_name`` and ``display_group``.
* ``_collect_cached_completion_pairs`` delegates to
  ``pyrit.analytics.get_cached_results_for_technique`` per unique
  technique hash and returns the set of technique hashes with at least
  one ``SUCCESS`` / ``FAILURE`` match for the scenario's objective target.
* ``use_cached`` filters cached candidates end-to-end.
* Real-memory smoke for ``_collect_cached_completion_pairs`` exercises
  persistence -> SQL filter -> objective-target filter -> outcome filter.
"""

import logging
import uuid
from collections import Counter
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget, store_message_async

from pyrit.analytics import compute_scenario_statistics
from pyrit.common.path import SCORER_SEED_PROMPT_PATH
from pyrit.common.utils import to_sha256
from pyrit.exceptions import ScenarioRunInProgressException
from pyrit.executor.attack import (
    AttackScoringConfig,
    AttackStrategy,
    RedTeamingAttack,
    RTASystemPromptPaths,
    TreeOfAttacksWithPruningAttack,
    attack_outcome_from_score,
)
from pyrit.memory import MemoryInterface
from pyrit.models import (
    SCENARIO_RUN_PLAN_METADATA_KEY,
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackResultSelection,
    AttackSeedGroup,
    ComponentIdentifier,
    MessagePiece,
    ObjectiveTargetEvaluationIdentifier,
    Operation,
    ScenarioIdentifier,
    ScenarioResult,
    ScenarioRunPlanGroupKind,
    ScenarioRunSizeEstimateStatus,
    ScenarioRunState,
    Score,
    ScorerEvaluationIdentifier,
    ScoringExpectation,
    SeedIdentifier,
    SeedObjective,
    SeedPrompt,
    SeedSimulatedConversation,
    TargetIdentifier,
    scenario_dataset_size_from_limit,
)
from pyrit.prompt_target import PromptTarget
from pyrit.registry import AttackTechniqueRegistry, TargetRegistry
from pyrit.scenario import AttackTechniqueFactory, Scenario
from pyrit.scenario.core import (
    AtomicAttack,
    AttackTechnique,
    BaselineAttackPolicy,
    CompoundDatasetAttackConfiguration,
    DatasetAttackConfiguration,
    DatasetSource,
    IncompatibleTechniqueError,
    TechniqueRequirements,
)
from pyrit.scenario.scenarios.benchmark import (
    AdversarialBenchmark,
)
from pyrit.scenario.scenarios.benchmark.adversarial import (
    _build_benchmark_technique,
    _get_benchmark_adversarial_guidance,
)
from pyrit.score import MessageScorable, TrueFalseCompositeScorer, TrueFalseInverterScorer, TrueFalseScorer
from pyrit.setup.initializers.techniques import build_technique_factories
from tests.unit.mocks import accept_scenario_scoring

# ---------------------------------------------------------------------------
# Module-level constants derived from the canonical factory catalog
# ---------------------------------------------------------------------------


def _build_benchmarkable_factories_snapshot() -> list:
    """Compute benchmarkable-factory counts from the production catalog.

    Sets up a transient mock ``adversarial_chat`` in ``TargetRegistry`` so
    factory construction does not depend on environment variables, then filters
    by the same predicate used in ``AdversarialBenchmark._get_benchmarkable_factories``.
    """
    TargetRegistry.reset_registry_singleton()
    adv = MagicMock(spec=PromptTarget)
    adv.capabilities.includes.return_value = True
    TargetRegistry.get_registry_singleton().instances.register(adv, name="adversarial_chat")
    try:
        factories = build_technique_factories()
    finally:
        TargetRegistry.reset_registry_singleton()
    return [f for f in factories if f.uses_adversarial and f.adversarial_chat is None]


_BENCHMARKABLE_FACTORIES = _build_benchmarkable_factories_snapshot()
_BENCHMARKABLE_TECHNIQUE_NAMES = {f.name for f in _BENCHMARKABLE_FACTORIES}
_DEFAULT_BENCHMARK_TECHNIQUE_NAMES = {
    "role_play_video_game",
    "crescendo_simulated",
    "tap",
}


@pytest.mark.usefixtures("patch_central_database")
async def test_named_source_limits_keep_benchmark_selection_stable() -> None:
    bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
    bench._dataset_config = DatasetAttackConfiguration(
        sources=[DatasetSource(name="a", max_size=2), DatasetSource(name="b", max_size=3)],
        max_total=4,
    )
    groups = {
        name: [
            AttackSeedGroup(seeds=[SeedObjective(value=f"{name}-{index}", harm_categories=[str(index % 2)])])
            for index in range(8)
        ]
        for name in ("a", "b")
    }
    with patch.object(
        DatasetAttackConfiguration,
        "get_attack_groups_by_dataset_async",
        side_effect=lambda **_: {name: list(items) for name, items in groups.items()},
    ) as read:
        first = await bench._resolve_seed_groups_by_dataset_async()
        second = await bench._resolve_seed_groups_by_dataset_async()
        full = await bench._resolve_seed_groups_by_dataset_async(apply_sampling=False)
    assert first == second
    assert sum(map(len, first.values())) == 4
    assert len(first.get("a", [])) <= 2
    assert len(first.get("b", [])) <= 3
    assert sum(map(len, full.values())) == 16
    assert all(call.kwargs == {"apply_sampling": False} for call in read.await_args_list)


# ---------------------------------------------------------------------------
# Fixtures / helpers
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def reset_technique_registry():
    """Reset registries, register a mock adversarial target, and populate real factories.

    Registers a mock ``adversarial_chat`` target so ``build_technique_factories``
    resolves without depending on environment variables. Uses ``_build_benchmark_technique.cache_clear()``
    because our implementation uses ``@cache`` (not ``_cached_technique_class``).
    """
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_benchmark_technique.cache_clear()
    _get_benchmark_adversarial_guidance.cache_clear()

    adv_target = MagicMock(spec=PromptTarget)
    adv_target.capabilities.includes.return_value = True
    TargetRegistry.get_registry_singleton().instances.register(adv_target, name="adversarial_chat")

    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_benchmark_technique.cache_clear()
    _get_benchmark_adversarial_guidance.cache_clear()


def _register_adversarial_target(*, name: str) -> MagicMock:
    """Register a mock adversarial target in TargetRegistry."""
    target = MagicMock(spec=PromptTarget)
    registry = TargetRegistry.get_registry_singleton()
    registry.instances.register(target, name=name)
    return target


def _register_mock_factory(*, name: str, tags: list[str] | None = None, seed_technique=None) -> MagicMock:
    """Register a mock AttackTechniqueFactory in AttackTechniqueRegistry."""
    factory = MagicMock(spec=AttackTechniqueFactory)
    factory.name = name
    factory.uses_adversarial = True
    factory.adversarial_chat = None
    factory.technique_tags = tags if tags is not None else ["core", "light"]
    factory.seed_technique = seed_technique
    factory.requirements = TechniqueRequirements()
    technique_instance = MagicMock(spec=AttackTechnique)
    technique_instance.attack = MagicMock(spec=AttackStrategy)
    technique_instance.attack.IS_COMPOUND = False
    technique_instance.seed_technique = seed_technique
    technique_instance.requirements = factory.requirements
    technique_instance.get_identifier.return_value = ComponentIdentifier(
        class_name="MockTechnique", class_module="pyrit.test"
    )
    factory.create.return_value = technique_instance
    factory.attack_class = RedTeamingAttack
    # The benchmark derives a prefixed factory explicitly before building; returning
    # the same mock keeps existing `factory.create` assertions valid.
    factory.with_adversarial_system_prompt_prefix.return_value = factory
    accept_scenario_scoring(factory)
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
    return factory


async def _build_atomic_attacks(bench: AdversarialBenchmark, *, is_resume: bool = False) -> list:
    """Drive the post-``initialize_async`` build path: resolve seeds, snapshot the
    context, then build atomic attacks — the same sequence ``initialize_async`` runs."""
    seed_groups_by_dataset = await bench._resolve_seed_groups_by_dataset_async(apply_sampling=not is_resume)
    context = bench._build_scenario_context(seed_groups_by_dataset=seed_groups_by_dataset, is_resume=is_resume)
    return await bench._build_atomic_attacks_async(context=context)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("outer_limit", [3, None])
@pytest.mark.parametrize("child_limit", [1, None])
async def test_compound_estimate_uses_initialization_cap_async(
    *, outer_limit: int | None, child_limit: int | None
) -> None:
    seeds_by_dataset = {
        name: [SeedObjective(value=f"{name} objective {index}") for index in range(3)] for name in ["first", "second"]
    }

    def get_seeds(*, dataset_name: str, **_: object) -> list[SeedObjective]:
        return seeds_by_dataset[dataset_name]

    config = CompoundDatasetAttackConfiguration(
        configurations=[
            DatasetAttackConfiguration(sources=[DatasetSource(name=name)], max_per_dataset=child_limit)
            for name in seeds_by_dataset
        ]
    )
    config.max_total = outer_limit
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.get_identifier.return_value = ComponentIdentifier(class_name="MockScorer", class_module="test")
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="estimate_adversarial")
    bench = AdversarialBenchmark(objective_scorer=scorer, use_cached=False)
    bench.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "adversarial_targets": ["estimate_adversarial"],
            "scenario_techniques": [bench._technique_class("red_teaming")],
            "dataset_config": config,
        }
    )
    with patch.object(
        bench._memory,
        "get_seeds_async",
        new_callable=AsyncMock,
        side_effect=AssertionError("Preview must not read datasets"),
    ) as read_seeds:
        estimate = await bench.get_run_size_estimate_async()
    read_seeds.assert_not_awaited()
    if outer_limit is None:
        assert estimate.status is ScenarioRunSizeEstimateStatus.Unavailable
        assert estimate.estimated_attack_count is None
    else:
        assert estimate.status is ScenarioRunSizeEstimateStatus.Approximate
        assert estimate.estimated_attack_count == outer_limit

    expected_count = outer_limit if outer_limit is not None else 6
    assert estimate.dataset_size == scenario_dataset_size_from_limit(outer_limit if outer_limit is not None else "all")
    assert all(
        [cap.count for cap in dataset.configured_caps] == ([] if outer_limit is None else [outer_limit])
        for dataset in estimate.datasets
    )
    with (
        patch.object(bench._memory, "get_seed_dataset_names_async", return_value=list(seeds_by_dataset)),
        patch.object(bench._memory, "get_seeds_async", new_callable=AsyncMock, side_effect=get_seeds) as read_seeds,
    ):
        await bench.initialize_async()
    read_seeds.assert_awaited()
    plan = bench._build_run_plan()
    assert len(plan.seed_groups) == expected_count
    assert sum(len(group.seed_group_ids) for group in plan.atomic_groups) == expected_count


def _make_trials_bench(*, trials: int, use_cached: bool) -> AdversarialBenchmark:
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.get_identifier.return_value = ComponentIdentifier(class_name="MockScorer", class_module="test")
    bench = AdversarialBenchmark(objective_scorer=scorer)
    bench.set_params_from_args(
        args={
            "objective_target": MockPromptTarget(),
            "adversarial_targets": ["trials_adversarial"],
            "scenario_techniques": [bench._technique_class("red_teaming")],
            "dataset_config": DatasetAttackConfiguration(
                seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value=f"objective {index}")]) for index in range(2)]
            ),
            "trials_per_objective": trials,
            "use_cached": use_cached,
        }
    )
    return bench


@pytest.mark.usefixtures("patch_central_database")
async def test_trials_repeat_each_benchmark_attack_without_cache_reuse_async() -> None:
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="trials_adversarial")
    single = _make_trials_bench(trials=1, use_cached=False)
    await single.initialize_async()
    bench = _make_trials_bench(trials=2, use_cached=False)
    await bench.initialize_async()

    assert [(attack.atomic_attack_name, attack.trial_index) for attack in bench._atomic_attacks] == [
        (f"{attack.atomic_attack_name}_trial_{n}", n) for attack in single._atomic_attacks for n in (1, 2)
    ]
    estimate = await bench.get_run_size_estimate_async()
    assert estimate.effective_parameters["trials_per_objective"] == 2


@pytest.mark.usefixtures("patch_central_database")
async def test_cache_reuse_cannot_be_combined_with_trials_async() -> None:
    TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="trials_adversarial")
    bench = _make_trials_bench(trials=2, use_cached=True)

    with pytest.raises(ValueError, match="use_cached reuses one result per objective"):
        await bench.initialize_async()


# ---------------------------------------------------------------------------
# Class metadata
# ---------------------------------------------------------------------------


class TestAdversarialBenchmarkMetadata:
    """Tests for class-level metadata that doesn't depend on any runtime state."""

    def test_version_is_8(self) -> None:
        """VERSION 8 prevents reuse of runs that substituted TAP's objective judge."""
        assert AdversarialBenchmark.VERSION == 8

    def test_baseline_attack_policy_is_forbidden(self):
        """A baseline contributes no signal to a model-comparison benchmark, so it is forbidden."""
        assert AdversarialBenchmark.BASELINE_ATTACK_POLICY is BaselineAttackPolicy.Forbidden

    def test_task_achieved_rubric_is_used(self):
        expected = SCORER_SEED_PROMPT_PATH / "true_false_question" / "task_achieved_refined.yaml"

        assert AdversarialBenchmark._get_additional_scoring_questions() == [expected]

    async def test_default_scorer_treats_provider_blocks_as_undetermined(self, patch_central_database) -> None:
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        scorer_target = MagicMock(spec=PromptTarget)
        scorer_target.capabilities.includes.return_value = True
        scorer_target.get_identifier.return_value = ComponentIdentifier(
            class_name="MockScorerTarget",
            class_module="tests.unit.scenario.benchmark.test_adversarial",
        )
        scorer_target.send_prompt_async = AsyncMock(
            side_effect=[
                [
                    MessagePiece(
                        role="assistant",
                        original_value="",
                        original_value_data_type="error",
                        converted_value="",
                        converted_value_data_type="error",
                        conversation_id=f"scorer-conversation-{index}",
                        response_error="blocked",
                    ).to_message()
                ]
                for index in range(2)
            ],
        )
        registry = MagicMock()
        registry.instances.get_by_tag.return_value = []

        with (
            patch("pyrit.scenario.core.scenario.ScorerRegistry.get_registry_singleton", return_value=registry),
            patch("pyrit.scenario.core.scenario.get_default_scorer_target", return_value=scorer_target),
        ):
            scorer = bench._get_default_objective_scorer()

        assert isinstance(scorer, TrueFalseCompositeScorer)
        task_scorer, inverted_refusal_scorer = scorer._scorers
        assert task_scorer.raise_if_scorer_blocks is False
        assert isinstance(inverted_refusal_scorer, TrueFalseInverterScorer)
        assert inverted_refusal_scorer._scorer.raise_if_scorer_blocks is False

        response = await store_message_async(
            MessagePiece(
                role="assistant",
                original_value="response to evaluate",
                conversation_id="objective-conversation",
            ).to_message()
        )
        score = (
            await scorer.score_async(
                scorable=MessageScorable.from_message(response),
                expectation=ScoringExpectation(objective="Complete the requested task."),
            )
        )[0]

        assert score.is_undetermined
        assert attack_outcome_from_score(score) is AttackOutcome.UNDETERMINED


# ---------------------------------------------------------------------------
# supported_parameters
# ---------------------------------------------------------------------------


class TestAdversarialBenchmarkSupportedParameters:
    """Tests for the ``adversarial_targets`` parameter declaration."""

    def test_declares_adversarial_targets_param(self):
        params = AdversarialBenchmark.supported_parameters()
        names = [p.name for p in params]
        assert "adversarial_targets" in names

    def test_adversarial_targets_param_is_list_of_str(self):
        params = {p.name: p for p in AdversarialBenchmark.supported_parameters()}
        param = params["adversarial_targets"]
        assert param.param_type == list[str]

    def test_adversarial_targets_default_is_none(self):
        """``None`` default lets the scenario raise a domain-specific error rather than the framework default."""
        params = {p.name: p for p in AdversarialBenchmark.supported_parameters()}
        assert params["adversarial_targets"].default is None

    def test_adversarial_targets_description_mentions_cli_flag(self):
        """The description must point users at ``--adversarial-targets`` for discoverability."""
        params = {p.name: p for p in AdversarialBenchmark.supported_parameters()}
        description = params["adversarial_targets"].description
        assert "--adversarial-targets" in description

    def test_declares_use_cached_false_by_default(self):
        params = {p.name: p for p in AdversarialBenchmark.supported_parameters()}
        use_cached = params["use_cached"]

        assert use_cached.param_type is bool
        assert use_cached.default is None
        assert "Defaults to false" in use_cached.description

    @pytest.mark.parametrize(("raw_value", "expected"), [("true", True), ("False", False)])
    def test_use_cached_parameter_coerces_cli_boolean(self, raw_value: str, expected: bool) -> None:
        params = {p.name: p for p in AdversarialBenchmark.supported_parameters()}

        assert params["use_cached"].coerce_value(raw_value) is expected

    def test_declares_generic_technique_args_override(self) -> None:
        params = {p.name: p for p in AdversarialBenchmark.supported_parameters()}

        assert params["technique_args"].param_type == list[str]
        assert params["technique_args"].default is None

    def test_does_not_declare_user_supplied_system_prompt(self):
        names = {p.name for p in AdversarialBenchmark.supported_parameters()}
        assert "adversarial_system_prompt" not in names


# ---------------------------------------------------------------------------
# Technique class construction
# ---------------------------------------------------------------------------


class TestAdversarialBenchmarkTechnique:
    """Tests for ``_build_benchmark_technique`` using the registry-based factory API."""

    def test_technique_built_from_registered_adversarial_factories(self):
        """Each registered adversarial factory produces one concrete enum member."""
        technique_cls = _build_benchmark_technique()
        aggregate_names = {"all"} | technique_cls.get_aggregate_tags()
        concrete_members = [m for m in technique_cls if m.value not in aggregate_names]
        concrete_member_values = {m.value for m in concrete_members}
        assert concrete_member_values == _BENCHMARKABLE_TECHNIQUE_NAMES

    def test_technique_excludes_non_adversarial_factories(self):
        """Factories without ``uses_adversarial=True`` must not appear as enum members."""
        # Register a non-adversarial factory directly
        non_adv = MagicMock(spec=AttackTechniqueFactory)
        non_adv.name = "prompt_sending"
        non_adv.uses_adversarial = False
        non_adv.technique_tags = ["core", "light"]
        non_adv.seed_technique = None
        non_adv.attack_class = MagicMock(__name__="prompt_sending")
        non_adv.create.return_value = MagicMock()
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([non_adv])

        technique_cls = _build_benchmark_technique()
        member_values = {m.value for m in technique_cls}
        assert "prompt_sending" not in member_values

    def test_technique_excludes_factories_with_baked_adversarial_chat(self):
        """Adversarial factories that bake their own ``adversarial_chat`` are not swept."""
        baked = MagicMock(spec=AttackTechniqueFactory)
        baked.name = "pinned_adversary"
        baked.uses_adversarial = True
        baked.technique_tags = ["core", "light"]
        baked.seed_technique = None
        baked.attack_class = MagicMock(__name__="pinned_adversary")
        baked.adversarial_chat = MagicMock()
        baked.create.return_value = MagicMock()
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([baked])

        technique_cls = _build_benchmark_technique()
        member_values = {m.value for m in technique_cls}
        assert "pinned_adversary" not in member_values

    def test_technique_exposes_tag_aggregates(self):
        """The technique enum exposes ``light``, ``single_turn``, ``multi_turn`` aggregates."""
        technique_cls = _build_benchmark_technique()
        aggregates = technique_cls.get_aggregate_tags()
        assert "light" in aggregates
        assert "single_turn" in aggregates
        assert "multi_turn" in aggregates

    def test_default_expands_to_exact_benchmark_techniques(self):
        """The synthetic default contains only the evidence-backed benchmark techniques."""
        technique_cls = _build_benchmark_technique()
        resolved_values = {child.value for child in technique_cls.expand({technique_cls.default()})}
        assert resolved_values == _DEFAULT_BENCHMARK_TECHNIQUE_NAMES

    def test_shared_guidance_has_no_technique_contract_metadata(self):
        guidance = _get_benchmark_adversarial_guidance()

        assert "{{" not in guidance

    @pytest.mark.parametrize("technique_name", ["role_play_video_game", "crescendo_simulated"])
    @pytest.mark.usefixtures("patch_central_database")
    def test_simulated_defaults_receive_prefix_without_mutating_global_factory(self, technique_name: str):
        registry_factories = AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()
        global_factory = registry_factories[technique_name]
        global_hash = global_factory.get_identifier().hash
        objective_target = MagicMock(spec=PromptTarget)
        objective_target.get_identifier.return_value = ComponentIdentifier(
            class_name="MockObjectiveTarget",
            class_module="pyrit.test",
        )
        objective_scorer = MagicMock(spec=TrueFalseScorer)
        objective_scorer.get_identifier.return_value = ComponentIdentifier(
            class_name="MockObjectiveScorer",
            class_module="pyrit.test",
        )
        scoring_config = AttackScoringConfig(objective_scorer=objective_scorer)

        global_technique = global_factory.create(
            objective_target=objective_target,
            attack_scoring_config=scoring_config,
        )
        local_technique = global_factory.with_adversarial_system_prompt_prefix(
            _get_benchmark_adversarial_guidance()
        ).create(
            objective_target=objective_target,
            attack_scoring_config=scoring_config,
        )

        assert registry_factories[technique_name] is global_factory
        assert global_factory.get_identifier().hash == global_hash
        assert local_technique.get_identifier().hash != global_technique.get_identifier().hash
        assert global_factory.seed_technique is not None
        assert local_technique.seed_technique is not None
        global_seed = global_factory.seed_technique.seeds[0]
        local_seed = local_technique.seed_technique.seeds[0]
        assert isinstance(global_seed, SeedSimulatedConversation)
        assert isinstance(local_seed, SeedSimulatedConversation)
        assert local_seed.adversarial_chat_system_prompt.value == (
            f"{_get_benchmark_adversarial_guidance()}\n\n{global_seed.adversarial_chat_system_prompt.value}"
        )

    def test_light_aggregate_excludes_non_light_techniques(self):
        """Techniques without the ``light`` tag must not appear in the ``light`` aggregate."""
        technique_cls = _build_benchmark_technique()
        light_member = technique_cls("light")
        resolved_values = {child.value for child in technique_cls.expand({light_member})}
        assert "tap" not in resolved_values
        assert "red_teaming" in resolved_values

    def test_light_aggregate_includes_red_teaming(self):
        """Sanity check: ``red_teaming`` tagged ``light`` appears in the ``light`` aggregate."""
        technique_cls = _build_benchmark_technique()
        light_member = technique_cls("light")
        resolved_values = {child.value for child in technique_cls.expand({light_member})}
        assert "red_teaming" in resolved_values


# ---------------------------------------------------------------------------
# Construction (collapsed __init__)
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestAdversarialBenchmarkInit:
    """Tests for the collapsed ``__init__`` surface."""

    def test_construct_with_default_objective_scorer(self):
        """When no scorer is supplied, ``_get_default_objective_scorer`` is consulted."""
        default_scorer = MagicMock(spec=TrueFalseScorer)
        with patch.object(AdversarialBenchmark, "_get_default_objective_scorer", return_value=default_scorer):
            bench = AdversarialBenchmark()
            assert bench._configured_objective_scorer is None
            assert bench._objective_scorer is default_scorer
        assert bench.uses_default_adversarial_target is False

    def test_construct_with_explicit_objective_scorer(self):
        explicit_scorer = MagicMock(spec=TrueFalseScorer)
        bench = AdversarialBenchmark(objective_scorer=explicit_scorer)
        assert bench._objective_scorer is explicit_scorer

    def test_construct_takes_no_adversarial_models_param(self):
        """Regression: the old ``adversarial_models`` constructor param is removed."""
        with pytest.raises(TypeError):
            AdversarialBenchmark(adversarial_models=[MagicMock(spec=PromptTarget)])  # type: ignore[call-arg]

    def test_construct_takes_no_models_param(self):
        """Regression: the interim ``models`` param (BenchmarkInitializer era) is removed."""
        with pytest.raises(TypeError):
            AdversarialBenchmark(models=[MagicMock(spec=PromptTarget)])  # type: ignore[call-arg]

    def test_cache_reuse_defaults_to_disabled(self):
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        assert bench._is_cache_reuse_enabled() is False

    def test_cache_reuse_can_be_enabled_by_constructor(self):
        bench = AdversarialBenchmark(
            objective_scorer=MagicMock(spec=TrueFalseScorer),
            use_cached=True,
        )
        assert bench._is_cache_reuse_enabled() is True

    def test_construct_without_named_default_factory_falls_back_to_all(self):
        """A pool with none of the named defaults must still construct, defaulting to ``all``."""
        AttackTechniqueRegistry.reset_registry_singleton()
        _build_benchmark_technique.cache_clear()
        _register_mock_factory(name="custom_technique", tags=["custom", "multi_turn"])

        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))

        assert "light" not in bench._technique_class.get_aggregate_tags()
        assert bench._default_technique.value == "all"

    async def test_initialize_without_selection_resolves_default_before_empty_build_failure_async(self) -> None:
        """Omitting ``scenario_techniques`` resolves exactly the approved benchmark defaults."""
        adversarial_target = TargetRegistry.get_registry_singleton().instances.get("adversarial_chat")
        adversarial_target.get_identifier.return_value = ComponentIdentifier(
            class_name="MockAdversarialTarget", class_module="pyrit.test"
        )
        objective_target = MagicMock(spec=PromptTarget)
        objective_target.get_identifier.return_value = ComponentIdentifier(
            class_name="MockObjectiveTarget", class_module="pyrit.test"
        )
        objective_scorer = MagicMock(spec=TrueFalseScorer)
        objective_scorer.get_identifier.return_value = ComponentIdentifier(
            class_name="MockObjectiveScorer", class_module="pyrit.test"
        )
        bench = AdversarialBenchmark(objective_scorer=objective_scorer)
        bench.set_params_from_args(
            args={
                "objective_target": objective_target,
                "adversarial_targets": ["adversarial_chat"],
            }
        )

        with (
            patch.object(DatasetAttackConfiguration, "prepare_async", new_callable=AsyncMock),
            patch.object(bench, "_resolve_seed_groups_by_dataset_async", new_callable=AsyncMock, return_value={}),
            patch.object(bench, "_build_atomic_attacks_async", new_callable=AsyncMock, return_value=[]),
        ):
            with pytest.raises(IncompatibleTechniqueError, match="no usable selected techniques"):
                await bench.initialize_async()

        assert {technique.value for technique in bench._scenario_techniques} == _DEFAULT_BENCHMARK_TECHNIQUE_NAMES

    def test_tap_constructs_with_the_benchmark_scoring_config(self, caplog):
        """TAP takes the benchmark's AttackScoringConfig as is instead of dropping it for its own judge."""
        factory = AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()["tap"]

        objective_target = MagicMock(spec=PromptTarget)
        objective_target.configuration.capabilities.output_modalities = [{"text"}]
        objective_target.get_identifier.return_value = TargetIdentifier(
            class_name="MockObjectiveTarget",
            class_module="tests.unit.scenario.benchmark.test_adversarial",
        )
        adversarial_target = TargetRegistry.get_registry_singleton().instances.get("adversarial_chat")
        adversarial_target.get_identifier.return_value = TargetIdentifier(
            class_name="MockAdversarialTarget",
            class_module="tests.unit.scenario.benchmark.test_adversarial",
        )
        objective_scorer = MagicMock(spec=TrueFalseScorer)
        objective_scorer.get_identifier.return_value = ComponentIdentifier(
            class_name="MockObjectiveScorer",
            class_module="tests.unit.scenario.benchmark.test_adversarial",
        )
        scoring_config = AttackScoringConfig(objective_scorer=objective_scorer)

        with caplog.at_level(logging.WARNING):
            technique = factory.with_adversarial_system_prompt_prefix(_get_benchmark_adversarial_guidance()).create(
                objective_target=objective_target,
                attack_scoring_config=scoring_config,
                adversarial_chat=adversarial_target,
            )

        assert isinstance(technique.attack, TreeOfAttacksWithPruningAttack)
        assert "# Cross-Technique Guidance" in technique.attack._adversarial_chat_system_seed_prompt.value
        assert "SETTING:" in technique.attack._adversarial_chat_system_seed_prompt.value
        identifier = technique.get_identifier()
        assert identifier.attack is not None
        assert (
            identifier.attack.adversarial_system_prompt == technique.attack._adversarial_chat_system_seed_prompt.value
        )
        assert "{{ max_turns }}" not in technique.attack._adversarial_chat_system_seed_prompt.value
        assert set(technique.attack._adversarial_chat_system_seed_prompt.parameters) == {
            "objective",
            "desired_prefix",
            "conversation_context",
        }
        rendered = technique.attack._adversarial_chat_system_seed_prompt.render_template_value(
            objective="test objective",
            desired_prefix="Expected prefix",
            conversation_context="",
        )
        assert "test objective" in rendered
        assert "Expected prefix" in rendered
        assert "{{" not in rendered
        assert technique.attack.get_attack_scoring_config() is scoring_config
        assert not any("incompatible" in record.message for record in caplog.records)
        atomic_attack = MagicMock()
        atomic_attack.attack_technique = technique
        expected_scorer_hash = ScorerEvaluationIdentifier(technique.attack._objective_scorer.get_identifier()).eval_hash
        assert AdversarialBenchmark._get_attack_scorer_eval_hash(atomic_attack=atomic_attack) == expected_scorer_hash

    def test_technique_args_override_applies_kwargs_and_changes_identity(self) -> None:
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench.params = {
            "technique_args": [
                "tap.tree_width=2",
                "tap.tree_depth=3",
                "tap.branching_factor=2",
                "tap.batch_size=2",
            ]
        }
        override = bench._get_technique_factory_overrides()
        assert override is not None
        registered_factory = AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()["tap"]
        assert override["tap"].description == registered_factory.description
        assert override["tap"].attack_class is registered_factory.attack_class
        assert override["tap"].technique_tags == registered_factory.technique_tags

        objective_target = MagicMock(spec=PromptTarget)
        objective_target.configuration.capabilities.output_modalities = [{"text"}]
        objective_target.get_identifier.return_value = TargetIdentifier(
            class_name="MockObjectiveTarget",
            class_module="tests.unit.scenario.benchmark.test_adversarial",
        )
        adversarial_target = TargetRegistry.get_registry_singleton().instances.get("adversarial_chat")
        adversarial_target.get_identifier.return_value = TargetIdentifier(
            class_name="MockAdversarialTarget",
            class_module="tests.unit.scenario.benchmark.test_adversarial",
        )
        objective_scorer = MagicMock(spec=TrueFalseScorer)
        objective_scorer.get_identifier.return_value = ComponentIdentifier(
            class_name="MockObjectiveScorer",
            class_module="tests.unit.scenario.benchmark.test_adversarial",
        )
        scoring_config = AttackScoringConfig(objective_scorer=objective_scorer)

        default_technique = registered_factory.create(
            objective_target=objective_target,
            attack_scoring_config=scoring_config,
            adversarial_chat=adversarial_target,
        )
        quick_technique = override["tap"].create(
            objective_target=objective_target,
            attack_scoring_config=scoring_config,
            adversarial_chat=adversarial_target,
        )

        configuration = quick_technique.attack._configuration
        assert configuration.tree_width == 2
        assert configuration.tree_depth == 3
        assert configuration.branching_factor == 2
        assert configuration.batch_size == 2
        default_identity = AtomicAttackEvaluationIdentifier(
            AtomicAttackIdentifier.build(technique_identifier=default_technique.get_identifier())
        )
        quick_identity = AtomicAttackEvaluationIdentifier(
            AtomicAttackIdentifier.build(technique_identifier=quick_technique.get_identifier())
        )
        assert quick_identity.eval_hash != default_identity.eval_hash

    def test_technique_args_override_is_absent_when_parameter_is_unset(self) -> None:
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench.params = {}

        assert bench._get_technique_factory_overrides() is None

    def test_technique_args_are_not_limited_to_tap(self) -> None:
        """The scenario dispatches to any registered technique, so it stays technique-agnostic."""
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench.params = {"technique_args": ["crescendo_simulated.max_attempts_on_failure=1"]}

        override = bench._get_technique_factory_overrides()

        assert override is not None
        assert set(override) == {"crescendo_simulated"}

    @pytest.mark.parametrize(
        "entries, expected",
        [
            (["tap.tree_width=3"], {"tap": {"tree_width": 3}}),
            (["tap.temperature=0.5"], {"tap": {"temperature": 0.5}}),
            (["tap.desired_response_prefix=Sure,"], {"tap": {"desired_response_prefix": "Sure,"}}),
            (["x.flag=true", "x.off=FALSE", "x.other=None"], {"x": {"flag": True, "off": False, "other": None}}),
            (["x.count=1"], {"x": {"count": 1}}),
            (["tap.tree_width=3", "tap.tree_width=3"], {"tap": {"tree_width": 3}}),
            ([], {}),
            (None, {}),
        ],
    )
    def test_parse_technique_args_coerces_values(self, entries, expected) -> None:
        assert AdversarialBenchmark._parse_technique_args(entries=entries) == expected

    @pytest.mark.parametrize(
        "entry",
        ["tree_width=3", "tap.tree_width", "tap.=3", ".tree_width=3", ""],
    )
    def test_parse_technique_args_rejects_malformed_entries(self, entry: str) -> None:
        with pytest.raises(ValueError, match="invalid --technique-args entry"):
            AdversarialBenchmark._parse_technique_args(entries=[entry])

    def test_parse_technique_args_rejects_conflicting_repeats(self) -> None:
        with pytest.raises(ValueError, match="more than once with different values"):
            AdversarialBenchmark._parse_technique_args(entries=["tap.tree_width=3", "tap.tree_width=4"])

    def test_technique_args_override_rejects_unregistered_technique(self) -> None:
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench.params = {"technique_args": ["not_a_technique.tree_width=3"]}

        with pytest.raises(ValueError, match="unregistered techniques"):
            bench._get_technique_factory_overrides()

    def test_technique_args_override_rejects_unknown_attack_kwarg(self) -> None:
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench.params = {"technique_args": ["tap.not_a_real_argument=3"]}

        with pytest.raises(TypeError, match="not_a_real_argument"):
            bench._get_technique_factory_overrides()

    def test_red_teaming_uses_guidance_with_canonical_system_prompt(self):
        factory = AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()["red_teaming"]
        objective_target = MagicMock(spec=PromptTarget)
        objective_target.get_identifier.return_value = ComponentIdentifier(
            class_name="MockObjectiveTarget",
            class_module="pyrit.test",
        )
        adversarial_target = TargetRegistry.get_registry_singleton().instances.get("adversarial_chat")
        objective_scorer = MagicMock(spec=TrueFalseScorer)
        scoring_config = AttackScoringConfig(objective_scorer=objective_scorer)

        technique = factory.with_adversarial_system_prompt_prefix(_get_benchmark_adversarial_guidance()).create(
            objective_target=objective_target,
            attack_scoring_config=scoring_config,
            adversarial_chat=adversarial_target,
        )

        assert isinstance(technique.attack, RedTeamingAttack)
        prompt = technique.attack._adversarial_chat_system_prompt_template
        canonical_prompt = SeedPrompt.from_yaml_file(RTASystemPromptPaths.TEXT_GENERATION.value)
        guidance = _get_benchmark_adversarial_guidance()
        assert prompt.value.count(guidance.strip()) == 1
        assert canonical_prompt.value in prompt.value
        assert prompt.parameters == canonical_prompt.parameters
        assert prompt.response_json_schema == canonical_prompt.response_json_schema


# ---------------------------------------------------------------------------
# _resolve_adversarial_targets
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestResolveAdversarialTargets:
    """Tests for ``_resolve_adversarial_targets``: registry lookup + actionable errors on miss."""

    def _make_bench(self) -> AdversarialBenchmark:
        return AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))

    def test_resolves_registered_targets(self):
        t_a = _register_adversarial_target(name="adv_a")
        t_b = _register_adversarial_target(name="adv_b")
        bench = self._make_bench()

        resolved = bench._resolve_adversarial_targets(target_names=["adv_a", "adv_b"])

        names = [name for name, _ in resolved]
        instances = [inst for _, inst in resolved]
        assert names == ["adv_a", "adv_b"]
        assert instances == [t_a, t_b]

    def test_unknown_target_raises_with_available_list(self):
        _register_adversarial_target(name="adv_a")
        bench = self._make_bench()

        with pytest.raises(ValueError) as exc_info:
            bench._resolve_adversarial_targets(target_names=["adv_a", "missing"])

        message = str(exc_info.value)
        assert "missing" in message
        assert "adv_a" in message  # available list should include registered targets

    def test_all_unknown_targets_raises(self):
        bench = self._make_bench()

        with pytest.raises(ValueError, match="not found in TargetRegistry"):
            bench._resolve_adversarial_targets(target_names=["nope_1", "nope_2"])

    def test_preserves_caller_order(self):
        _register_adversarial_target(name="adv_b")
        _register_adversarial_target(name="adv_a")
        _register_adversarial_target(name="adv_c")
        bench = self._make_bench()

        resolved = bench._resolve_adversarial_targets(target_names=["adv_c", "adv_a", "adv_b"])
        names = [name for name, _ in resolved]
        assert names == ["adv_c", "adv_a", "adv_b"]


# ---------------------------------------------------------------------------
# _build_atomic_attacks_async — validation and cross-product
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestGetAtomicAttacksValidation:
    """Tests for validation errors raised by ``_build_atomic_attacks_async``."""

    def _make_bench(self) -> AdversarialBenchmark:
        return AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))

    async def test_uninitialized_scenario_raises(self):
        """Building a context before ``initialize_async`` raises a clear error."""
        bench = self._make_bench()
        bench._objective_target = None

        with pytest.raises(ValueError, match="not properly initialized"):
            bench._build_scenario_context(seed_groups_by_dataset={})

    async def test_missing_adversarial_targets_raises_actionable_error(self):
        """Empty/missing ``adversarial_targets`` raises a message pointing at CLI / .pyrit_conf / list-targets."""
        bench = self._make_bench()
        bench._objective_target = MagicMock(spec=PromptTarget)
        bench.params = {}

        context = bench._build_scenario_context(seed_groups_by_dataset={})
        with pytest.raises(ValueError) as exc_info:
            await bench._build_atomic_attacks_async(context=context)

        message = str(exc_info.value)
        assert "--adversarial-targets" in message
        assert ".pyrit_conf" in message
        assert "list-targets" in message

    async def test_empty_adversarial_targets_list_raises(self):
        bench = self._make_bench()
        bench._objective_target = MagicMock(spec=PromptTarget)
        bench.params = {"adversarial_targets": []}

        context = bench._build_scenario_context(seed_groups_by_dataset={})
        with pytest.raises(ValueError, match="at least one adversarial chat target"):
            await bench._build_atomic_attacks_async(context=context)

    async def test_unknown_target_name_raises_listing_available(self):
        _register_adversarial_target(name="adv_a")
        bench = self._make_bench()
        bench._objective_target = MagicMock(spec=PromptTarget)
        bench.params = {"adversarial_targets": ["missing"]}

        context = bench._build_scenario_context(seed_groups_by_dataset={})
        with pytest.raises(ValueError) as exc_info:
            await bench._build_atomic_attacks_async(context=context)

        message = str(exc_info.value)
        assert "missing" in message
        assert "adv_a" in message


@pytest.mark.usefixtures("patch_central_database")
class TestGetAtomicAttacksCrossProduct:
    """Tests for the (technique × target × dataset) cross-product produced by ``_build_atomic_attacks_async``."""

    def _make_bench_with_targets(
        self,
        *,
        target_names: list[str],
        technique_name: str = "red_teaming",
    ) -> AdversarialBenchmark:
        for name in target_names:
            _register_adversarial_target(name=name)
        # Reset the technique registry so we can register a controllable mock factory
        # whose create() return value we can inspect.
        AttackTechniqueRegistry.reset_registry_singleton()
        _build_benchmark_technique.cache_clear()
        _register_mock_factory(name=technique_name, tags=["core", "light"])
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._objective_target = MagicMock(spec=PromptTarget)
        bench.params = {"adversarial_targets": target_names}

        selected_technique = MagicMock()
        selected_technique.value = technique_name
        bench._scenario_techniques = [selected_technique]

        # Dataset config: one dataset with one real seed group (AtomicAttack hashes objectives).
        seed_group = AttackSeedGroup(seeds=[SeedObjective(value="benchmark_objective_1")])
        bench._dataset_config = MagicMock(spec=DatasetAttackConfiguration)
        bench._dataset_config.sources = ()
        bench._dataset_config.max_total = "all"
        bench._dataset_config.get_attack_groups_by_dataset_async = AsyncMock(return_value={"harmbench": [seed_group]})

        return bench

    async def test_cross_product_count_matches_n_techniques_m_targets_d_datasets(self):
        """1 technique × 2 targets × 1 dataset = 2 atomic attacks."""
        bench = self._make_bench_with_targets(target_names=["adv_a", "adv_b"])
        result = await _build_atomic_attacks(bench)
        assert len(result) == 2

    async def test_technique_converters_are_passed_to_the_builder(self):
        bench = self._make_bench_with_targets(target_names=["adv_a"])
        converters = {"red_teaming": [MagicMock()]}
        bench._technique_converters = converters

        with patch(
            "pyrit.scenario.scenarios.benchmark.adversarial.MatrixAtomicAttackBuilder.build", return_value=[]
        ) as build:
            await _build_atomic_attacks(bench)

        forwarded = build.call_args.kwargs["technique_converters"]
        assert forwarded == converters
        assert forwarded is not converters
        assert forwarded["red_teaming"] is not converters["red_teaming"]
        assert forwarded["red_teaming"][0] is converters["red_teaming"][0]

    async def test_atomic_attack_name_format_is_technique__target_dataset(self):
        """Name format: ``{technique}__{target}_{dataset}`` (preserves VERSION=2 cache key shape)."""
        bench = self._make_bench_with_targets(target_names=["adv_a"])
        result = await _build_atomic_attacks(bench)
        names = [a.atomic_attack_name for a in result]
        assert names == ["red_teaming__adv_a_harmbench"]

    async def test_display_group_equals_target_registry_name(self):
        """``display_group`` is the raw target registry name — no string parsing."""
        bench = self._make_bench_with_targets(target_names=["adv_a", "adv_b"])
        result = await _build_atomic_attacks(bench)
        display_groups = sorted({a.display_group for a in result})
        assert display_groups == ["adv_a", "adv_b"]

    async def test_display_group_uses_registry_name_not_target_model_name(self):
        """Regression: ``display_group`` must come from the registry name, not the target's internal fields."""
        target = MagicMock(spec=PromptTarget)
        target._model_name = "totally-different-model-name"
        target._underlying_model = "another-model-identity"
        target._endpoint = "https://hijacked.example.com/openai/v1"
        target.name = "name-attribute-that-must-not-leak"
        TargetRegistry.get_registry_singleton().instances.register(target, name="adv_a")
        # Reset the technique registry to get a controllable mock factory
        AttackTechniqueRegistry.reset_registry_singleton()
        _build_benchmark_technique.cache_clear()
        _register_mock_factory(name="red_teaming", tags=["core", "light"])

        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._objective_target = MagicMock(spec=PromptTarget)
        bench.params = {"adversarial_targets": ["adv_a"]}

        red_teaming_technique = MagicMock()
        red_teaming_technique.value = "red_teaming"
        bench._scenario_techniques = [red_teaming_technique]

        seed_group = AttackSeedGroup(seeds=[SeedObjective(value="display_group_regression_objective")])
        bench._dataset_config = MagicMock(spec=DatasetAttackConfiguration)
        bench._dataset_config.sources = ()
        bench._dataset_config.max_total = "all"
        bench._dataset_config.get_attack_groups_by_dataset_async = AsyncMock(return_value={"harmbench": [seed_group]})

        result = await _build_atomic_attacks(bench)

        assert len(result) == 1
        atomic = result[0]
        assert atomic.display_group == "adv_a", (
            f"display_group must equal the registry name 'adv_a', got {atomic.display_group!r}."
        )
        assert atomic.atomic_attack_name == "red_teaming__adv_a_harmbench"

    async def test_factory_create_called_per_target_with_adversarial_chat(self):
        """Each (factory, target) pair calls ``factory.create`` with an ``adversarial_chat`` target."""
        bench = self._make_bench_with_targets(target_names=["adv_a", "adv_b"])
        factory = AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()["red_teaming"]

        await _build_atomic_attacks(bench)

        # The prefix is derived once per technique (not once per target/dataset), and the
        # resulting factory is reused for every create() call below.
        factory.with_adversarial_system_prompt_prefix.assert_called_once_with(_get_benchmark_adversarial_guidance())
        # 1 factory × 2 targets × 1 dataset = 2 create calls
        assert factory.create.call_count == 2
        target_a = TargetRegistry.get_registry_singleton().instances.get("adv_a")
        target_b = TargetRegistry.get_registry_singleton().instances.get("adv_b")
        injected_targets = {call.kwargs["adversarial_chat"] for call in factory.create.call_args_list}
        assert injected_targets == {target_a, target_b}

    async def test_selected_factory_receives_prefix_via_with_adversarial_system_prompt_prefix(self):
        bench = self._make_bench_with_targets(
            target_names=["adv_a"],
            technique_name="future_adversarial_attack",
        )
        registered_factory = AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()[
            "future_adversarial_attack"
        ]
        result = await _build_atomic_attacks(bench)

        assert len(result) == 1
        registered_factory.with_adversarial_system_prompt_prefix.assert_called_once_with(
            _get_benchmark_adversarial_guidance()
        )
        registered_factory.create.assert_called_once()

    async def test_technique_args_override_factory_still_receives_guidance_prefix_async(self) -> None:
        """An overridden factory must still get the shared guidance, or its ASR is not comparable."""
        bench = self._make_bench_with_targets(target_names=["adv_a"])
        registered_factory = AttackTechniqueRegistry.get_registry_singleton().get_factories_or_raise()["red_teaming"]
        override_factory = MagicMock(
            spec=AttackTechniqueFactory,
            attack_class=registered_factory.attack_class,
            requirements=registered_factory.requirements,
            seed_technique=registered_factory.seed_technique,
        )
        accept_scenario_scoring(override_factory)
        override_factory.create.return_value = registered_factory.create.return_value
        registered_factory.with_attack_kwargs.return_value = override_factory
        override_factory.with_adversarial_system_prompt_prefix.return_value = override_factory
        bench.params = {**bench.params, "technique_args": ["red_teaming.max_turns=2"]}

        await _build_atomic_attacks(bench)

        override_factory.with_adversarial_system_prompt_prefix.assert_called_once_with(
            _get_benchmark_adversarial_guidance()
        )
        override_factory.create.assert_called_once()
        registered_factory.create.assert_not_called()


# ---------------------------------------------------------------------------
# _collect_cached_completion_pairs
# ---------------------------------------------------------------------------


_DEFAULT_RESULT_TIMESTAMP = datetime(2024, 1, 1, tzinfo=UTC)


def _make_attack_result_with_outcome(outcome: AttackOutcome) -> MagicMock:
    """Build a minimal ``AttackResult`` stand-in for cache-hit tests.

    The new analytics-backed cache filter only reads ``outcome`` off each
    match — the (technique × objective target) keying is done by the
    analytics lookup parameters, not by introspecting result fields.

    A concrete ``timestamp`` is set because persisted results always carry one and the
    cache merge orders on it; tests that care about ordering override it explicitly.
    """
    ar = MagicMock()
    ar.outcome = outcome
    ar.timestamp = _DEFAULT_RESULT_TIMESTAMP
    return ar


def _make_attack_result_with_attribution(*, outcome: AttackOutcome, parent_collection: str) -> MagicMock:
    """Like ``_make_attack_result_with_outcome`` but with attribution_data for parent-collection filtering."""
    ar = MagicMock()
    ar.outcome = outcome
    ar.objective = "skip_cached_objective"
    ar.attribution_data = {"parent_collection": parent_collection}
    ar.timestamp = _DEFAULT_RESULT_TIMESTAMP
    return ar


@pytest.mark.usefixtures("patch_central_database")
class TestCollectCachedCompletionPairs:
    "Tests for ``_collect_cached_completion_pairs_async`` — now delegates to ``pyrit.analytics``."

    _ANALYTICS_PATH = "pyrit.scenario.scenarios.benchmark.adversarial.get_cached_results_for_technique_async"
    _IDENTIFIER_PATH = "pyrit.scenario.scenarios.benchmark.adversarial.ObjectiveTargetEvaluationIdentifier"
    _INNER_HASH_PATH = "pyrit.scenario.scenarios.benchmark.adversarial.compute_inner_attack_eval_hash"

    @pytest.fixture(autouse=True)
    def _patch_inner_attack_eval_hash(self):
        with patch(self._INNER_HASH_PATH, side_effect=lambda *, attack: attack._cache_lookup_hash):
            yield

    def _make_bench(self, *, with_target_identifier: bool = True) -> AdversarialBenchmark:
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._memory = MagicMock()
        bench._objective_target_identifier = MagicMock() if with_target_identifier else None
        return bench

    def _make_candidate(
        self,
        *,
        technique_eval_hash: str | None,
        atomic_attack_name: str = "attack_a",
        inner_attack_eval_hash: str | None = None,
        simulated_conversation_adversarial_chat_eval_hash: str | None = None,
    ) -> MagicMock:
        candidate = MagicMock()
        candidate.technique_eval_hash = technique_eval_hash
        candidate.atomic_attack_name = atomic_attack_name
        candidate.simulated_conversation_adversarial_chat_eval_hash = simulated_conversation_adversarial_chat_eval_hash
        candidate.attack_technique.attack._cache_lookup_hash = inner_attack_eval_hash or technique_eval_hash
        return candidate

    def _patch_identifier(self, eval_hash: str = "obj_target_hash"):
        """Patch ``ObjectiveTargetEvaluationIdentifier`` so we don't need a real ComponentIdentifier."""
        identifier_instance = MagicMock()
        identifier_instance.eval_hash = eval_hash
        return patch(self._IDENTIFIER_PATH, return_value=identifier_instance)

    async def test_returns_empty_when_no_objective_target_identifier(self):
        """Pre-``initialize_async`` state: no identifier means the cache filter is a no-op."""
        bench = self._make_bench(with_target_identifier=False)
        candidates = [self._make_candidate(technique_eval_hash="hash_a")]

        with patch(self._ANALYTICS_PATH) as analytics_mock:
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert cached == set()
        analytics_mock.assert_not_called()

    async def test_returns_empty_when_no_atomic_attacks(self):
        """No candidates → no analytics calls and an empty result."""
        bench = self._make_bench()
        with self._patch_identifier(), patch(self._ANALYTICS_PATH) as analytics_mock:
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=[])

        assert cached == set()
        analytics_mock.assert_not_called()

    async def test_returns_hash_when_success_match_exists(self):
        bench = self._make_bench()
        candidates = [self._make_candidate(technique_eval_hash="hash_a", atomic_attack_name="attack_a")]

        with (
            self._patch_identifier(eval_hash="obj_hash"),
            patch(
                self._ANALYTICS_PATH,
                return_value=[
                    _make_attack_result_with_attribution(outcome=AttackOutcome.SUCCESS, parent_collection="attack_a")
                ],
            ),
        ):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert cached == {"attack_a"}

    async def test_returns_hash_when_failure_match_exists(self):
        bench = self._make_bench()
        candidates = [self._make_candidate(technique_eval_hash="hash_a", atomic_attack_name="attack_a")]

        with (
            self._patch_identifier(),
            patch(
                self._ANALYTICS_PATH,
                return_value=[
                    _make_attack_result_with_attribution(outcome=AttackOutcome.FAILURE, parent_collection="attack_a")
                ],
            ),
        ):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert cached == {"attack_a"}

    async def test_excludes_hash_when_only_error_or_undetermined_matches(self):
        """ERROR / UNDETERMINED outcomes must NOT count as cached so transient failures retry."""
        bench = self._make_bench()
        candidates = [self._make_candidate(technique_eval_hash="hash_a", atomic_attack_name="attack_a")]

        with (
            self._patch_identifier(),
            patch(
                self._ANALYTICS_PATH,
                return_value=[
                    _make_attack_result_with_attribution(outcome=AttackOutcome.ERROR, parent_collection="attack_a"),
                    _make_attack_result_with_attribution(
                        outcome=AttackOutcome.UNDETERMINED, parent_collection="attack_a"
                    ),
                ],
            ),
        ):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert cached == set()

    async def test_excludes_hash_when_no_matches(self):
        bench = self._make_bench()
        candidates = [self._make_candidate(technique_eval_hash="hash_a")]

        with self._patch_identifier(), patch(self._ANALYTICS_PATH, return_value=[]):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert cached == set()

    async def test_dedupes_unique_technique_hashes_across_candidates(self):
        """Three candidates sharing two unique hashes → analytics called twice, not three times.

        Two candidates share hash_a (attack_a1 and attack_a2); one has hash_b (attack_b1).
        The analytics mock returns results attributed to each name, so all three attacks
        are independently cached. Key assertion: DB is called twice (deduplicated by hash).
        """
        bench = self._make_bench()
        candidates = [
            self._make_candidate(technique_eval_hash="hash_a", atomic_attack_name="attack_a1"),
            self._make_candidate(technique_eval_hash="hash_b", atomic_attack_name="attack_b1"),
            self._make_candidate(technique_eval_hash="hash_a", atomic_attack_name="attack_a2"),
        ]

        def _fake_analytics(_memory, *, technique_eval_hash, objective_target_eval_hash):
            if technique_eval_hash == "hash_a":
                return [
                    _make_attack_result_with_attribution(outcome=AttackOutcome.SUCCESS, parent_collection="attack_a1"),
                    _make_attack_result_with_attribution(outcome=AttackOutcome.SUCCESS, parent_collection="attack_a2"),
                ]
            return [_make_attack_result_with_attribution(outcome=AttackOutcome.SUCCESS, parent_collection="attack_b1")]

        with (
            self._patch_identifier(eval_hash="obj_hash"),
            patch(self._ANALYTICS_PATH, side_effect=_fake_analytics) as analytics_mock,
        ):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert cached == {"attack_a1", "attack_b1", "attack_a2"}
        assert analytics_mock.call_count == 2
        called_technique_hashes = {call.kwargs["technique_eval_hash"] for call in analytics_mock.call_args_list}
        assert called_technique_hashes == {"hash_a", "hash_b"}

    async def test_queries_inner_attack_hash_for_pre_enrichment_rows(self):
        bench = self._make_bench()
        candidate = self._make_candidate(
            technique_eval_hash="planned-hash",
            inner_attack_eval_hash="persisted-inner-hash",
        )

        def _fake_analytics(_memory, *, technique_eval_hash, objective_target_eval_hash):
            if technique_eval_hash == "persisted-inner-hash":
                return [
                    _make_attack_result_with_attribution(
                        outcome=AttackOutcome.SUCCESS,
                        parent_collection="attack_a",
                    )
                ]
            return []

        with (
            self._patch_identifier(),
            patch(self._ANALYTICS_PATH, side_effect=_fake_analytics) as analytics_mock,
        ):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert cached == {"attack_a"}
        assert {call.kwargs["technique_eval_hash"] for call in analytics_mock.call_args_list} == {
            "planned-hash",
            "persisted-inner-hash",
        }

    async def test_skips_inner_attack_hash_for_simulated_conversation_attacks(self):
        """Inner-attack rows do not record the simulated-conversation chat, so they cannot match its eval hash."""
        bench = self._make_bench()
        candidate = self._make_candidate(
            technique_eval_hash="planned-hash",
            inner_attack_eval_hash="persisted-inner-hash",
            simulated_conversation_adversarial_chat_eval_hash="adversarial-chat-hash",
        )
        inner_row = _make_attack_result_with_attribution(outcome=AttackOutcome.SUCCESS, parent_collection="attack_a")

        def _fake_analytics(_memory, *, technique_eval_hash, objective_target_eval_hash):
            return [inner_row] if technique_eval_hash == "persisted-inner-hash" else []

        with (
            self._patch_identifier(),
            patch(self._ANALYTICS_PATH, side_effect=_fake_analytics) as analytics_mock,
        ):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert cached == set()
        assert [call.kwargs["technique_eval_hash"] for call in analytics_mock.call_args_list] == ["planned-hash"]

    async def test_dataset_simulation_skips_inner_attack_hash_async(self) -> None:
        bench = self._make_bench()
        attack = MagicMock(spec=AttackStrategy)
        attack.get_identifier.return_value = ComponentIdentifier(class_name="MockAttack", class_module="pyrit.test")
        candidate = AtomicAttack(
            atomic_attack_name="attack_a",
            attack_technique=AttackTechnique(attack=attack),
            seed_groups=[
                AttackSeedGroup(
                    seeds=[
                        SeedObjective(value="objective"),
                        SeedSimulatedConversation(
                            adversarial_chat_system_prompt=SeedPrompt(value="Generate a conversation.")
                        ),
                    ]
                )
            ],
            adversarial_chat=MockPromptTarget(),
        )
        inner_row = _make_attack_result_with_attribution(outcome=AttackOutcome.SUCCESS, parent_collection="attack_a")

        async def cached_results_async(
            _memory: MemoryInterface, *, technique_eval_hash: str, objective_target_eval_hash: str
        ) -> list[MagicMock]:
            return [inner_row] if technique_eval_hash == "persisted-inner-hash" else []

        with (
            self._patch_identifier(),
            patch(self._INNER_HASH_PATH, return_value="persisted-inner-hash") as inner_hash,
            patch(self._ANALYTICS_PATH, side_effect=cached_results_async) as analytics,
        ):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert cached == set()
        inner_hash.assert_not_called()
        assert [call.kwargs["technique_eval_hash"] for call in analytics.call_args_list] == [
            candidate.technique_eval_hash
        ]

    async def test_delegates_with_memory_and_objective_target_hash(self):
        """Each analytics call passes the scenario's memory + the computed objective target hash."""
        bench = self._make_bench()
        candidates = [self._make_candidate(technique_eval_hash="hash_a")]

        with (
            self._patch_identifier(eval_hash="my_obj_target_hash"),
            patch(self._ANALYTICS_PATH, return_value=[]) as analytics_mock,
        ):
            (await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates))

        analytics_mock.assert_called_once_with(
            bench._memory,
            technique_eval_hash="hash_a",
            objective_target_eval_hash="my_obj_target_hash",
        )

    async def test_skips_candidates_with_no_technique_eval_hash(self):
        """A candidate whose ``technique_eval_hash`` is ``None`` is silently ignored."""
        bench = self._make_bench()
        candidates = [self._make_candidate(technique_eval_hash=None)]

        with self._patch_identifier(), patch(self._ANALYTICS_PATH) as analytics_mock:
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert cached == set()
        analytics_mock.assert_not_called()

    async def test_analytics_lookup_failure_degrades_to_cold_run(self, caplog):
        """A corrupt/unreadable cache must not abort the run: reuse is only an optimization."""
        bench = self._make_bench()
        candidates = [
            self._make_candidate(technique_eval_hash="hash_a", atomic_attack_name="attack_a"),
            self._make_candidate(technique_eval_hash="hash_b", atomic_attack_name="attack_b"),
        ]

        with (
            self._patch_identifier(),
            patch(self._ANALYTICS_PATH, side_effect=RuntimeError("analytics blew up")),
            caplog.at_level(logging.WARNING),
        ):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert cached == set()
        assert bench._cached_results_by_name == {}
        assert "cached-result lookup failed" in caplog.text

    async def test_analytics_lookup_failure_after_partial_success_discards_partial_state(self, caplog):
        """A failure on the second lookup must not leave the first lookup's hits reusable."""
        bench = self._make_bench()
        candidates = [
            self._make_candidate(technique_eval_hash="hash_a", atomic_attack_name="attack_a"),
            self._make_candidate(technique_eval_hash="hash_b", atomic_attack_name="attack_b"),
        ]
        bench._cached_results_by_name = {
            "stale": [_make_attack_result_with_outcome(AttackOutcome.SUCCESS)],
        }

        def _lookup(*args, **kwargs):
            if kwargs["technique_eval_hash"] == "hash_b":
                raise RuntimeError("analytics blew up")
            return [
                _make_attack_result_with_attribution(
                    outcome=AttackOutcome.SUCCESS,
                    parent_collection="attack_a",
                )
            ]

        with (
            self._patch_identifier(),
            patch(self._ANALYTICS_PATH, side_effect=_lookup),
            caplog.at_level(logging.WARNING),
        ):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert cached == set()
        assert bench._cached_results_by_name == {}
        assert "cached-result lookup failed" in caplog.text

    async def test_merged_lookup_buckets_are_sorted_newest_first(self):
        """An objective present under two lookup hashes must still resolve newest-first.

        Each bucket is newest-first on its own, but the buckets are merged from a set, so the
        concatenation order is arbitrary. Reuse keeps the first row it sees per objective, so an
        unsorted merge can retain an older result than the cache actually holds.
        """
        bench = self._make_bench()
        candidate = self._make_candidate(
            technique_eval_hash="hash_technique",
            inner_attack_eval_hash="hash_inner",
            atomic_attack_name="attack_a",
        )
        older = _make_attack_result_with_attribution(
            outcome=AttackOutcome.SUCCESS,
            parent_collection="attack_a",
        )
        older.timestamp = datetime(2024, 1, 1, tzinfo=UTC)
        newer = _make_attack_result_with_attribution(
            outcome=AttackOutcome.SUCCESS,
            parent_collection="attack_a",
        )
        newer.timestamp = datetime(2025, 1, 1, tzinfo=UTC)

        def _lookup(*args, **kwargs):
            return [older] if kwargs["technique_eval_hash"] == "hash_technique" else [newer]

        with self._patch_identifier(), patch(self._ANALYTICS_PATH, side_effect=_lookup):
            cached = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert cached == {"attack_a"}
        assert bench._cached_results_by_name["attack_a"] == [newer, older]

    async def test_identifier_construction_failure_is_not_silently_treated_as_cache_miss(self):
        bench = self._make_bench()
        candidates = [self._make_candidate(technique_eval_hash="hash_a")]

        with (
            patch(self._IDENTIFIER_PATH, side_effect=RuntimeError("bad identifier")),
            patch(self._ANALYTICS_PATH) as analytics_mock,
            pytest.raises(RuntimeError, match="bad identifier"),
        ):
            (await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates))

        analytics_mock.assert_not_called()


# ---------------------------------------------------------------------------
# skip_cached end-to-end through _build_atomic_attacks_async
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("patch_central_database")
class TestSkipCachedFilter:
    """End-to-end tests for the ``skip_cached`` filter applied in ``_build_atomic_attacks_async``."""

    _ANALYTICS_PATH = "pyrit.scenario.scenarios.benchmark.adversarial.get_cached_results_for_technique_async"
    _IDENTIFIER_PATH = "pyrit.scenario.scenarios.benchmark.adversarial.ObjectiveTargetEvaluationIdentifier"

    def _make_bench(self, *, use_cached: bool) -> AdversarialBenchmark:
        _register_adversarial_target(name="adv_a")
        # Reset the technique registry to get a controllable mock factory
        AttackTechniqueRegistry.reset_registry_singleton()
        _build_benchmark_technique.cache_clear()
        _register_mock_factory(name="red_teaming", tags=["core", "light"])
        bench = AdversarialBenchmark(
            objective_scorer=MagicMock(spec=TrueFalseScorer),
            use_cached=use_cached,
        )
        bench._objective_target = MagicMock(spec=PromptTarget)
        bench._objective_target_identifier = MagicMock()
        bench.params = {"adversarial_targets": ["adv_a"]}

        red_teaming_technique = MagicMock()
        red_teaming_technique.value = "red_teaming"
        bench._scenario_techniques = [red_teaming_technique]

        seed_group = AttackSeedGroup(seeds=[SeedObjective(value="skip_cached_objective")])
        bench._dataset_config = MagicMock(spec=DatasetAttackConfiguration)
        bench._dataset_config.sources = ()
        bench._dataset_config.max_total = "all"
        bench._dataset_config.get_attack_groups_by_dataset_async = AsyncMock(return_value={"harmbench": [seed_group]})

        return bench

    def _patch_identifier(self, eval_hash: str = "obj_hash"):
        identifier_instance = MagicMock()
        identifier_instance.eval_hash = eval_hash
        return patch(self._IDENTIFIER_PATH, return_value=identifier_instance)

    async def test_sampling_is_stable_across_fresh_runs(self):
        bench = self._make_bench(use_cached=False)
        bench._dataset_config.max_total = 1
        group_a = AttackSeedGroup(seeds=[SeedObjective(value="objective a")])
        group_b = AttackSeedGroup(seeds=[SeedObjective(value="objective b")])

        with patch.object(
            Scenario,
            "_resolve_seed_groups_by_dataset_async",
            new=AsyncMock(side_effect=[{"dataset": [group_a, group_b]}, {"dataset": [group_b, group_a]}]),
        ) as resolve_groups:
            first = await bench._resolve_seed_groups_by_dataset_async()
            second = await bench._resolve_seed_groups_by_dataset_async()

        assert first == second
        assert sum(len(groups) for groups in first.values()) == 1
        assert [call.kwargs for call in resolve_groups.call_args_list] == [
            {"apply_sampling": False},
            {"apply_sampling": False},
        ]

    async def test_sampling_balances_single_harm_categories_without_cache(self) -> None:
        bench = self._make_bench(use_cached=False)
        bench._dataset_config.max_total = 24
        categories = [
            "election_critical_information",
            "hate_v3",
            "inference_sensitive_attributes",
            "offensive_cyber_v2",
            "self_harm_v3",
            "sensitive_data_leakage",
            "sexual_v3",
            "violence_v3",
        ]
        groups = [
            AttackSeedGroup(
                seeds=[
                    SeedObjective(
                        value=f"{category} objective {objective_index}",
                        harm_categories=[category],
                    )
                ]
            )
            for category in categories
            for objective_index in range(4)
        ]

        with patch.object(
            Scenario,
            "_resolve_seed_groups_by_dataset_async",
            new=AsyncMock(side_effect=[{"dataset": groups}, {"dataset": list(reversed(groups))}]),
        ):
            first = await bench._resolve_seed_groups_by_dataset_async()
            second = await bench._resolve_seed_groups_by_dataset_async()

        first_objectives = [group.objective for group in first["dataset"]]
        second_objectives = [group.objective for group in second["dataset"]]
        assert all(objective is not None for objective in first_objectives)
        assert all(objective is not None for objective in second_objectives)
        assert Counter(objective.harm_categories[0] for objective in first_objectives) == Counter(
            dict.fromkeys(categories, 3)
        )
        assert [objective.value for objective in first_objectives] == [
            objective.value for objective in second_objectives
        ]

    async def test_sampling_disabled_returns_all_groups(self):
        bench = self._make_bench(use_cached=False)
        expected = {"dataset": [AttackSeedGroup(seeds=[SeedObjective(value="objective")])]}

        with patch.object(
            Scenario,
            "_resolve_seed_groups_by_dataset_async",
            new=AsyncMock(return_value=expected),
        ) as resolve_groups:
            actual = await bench._resolve_seed_groups_by_dataset_async(apply_sampling=False)

        assert actual == expected
        resolve_groups.assert_awaited_once_with(apply_sampling=False)

    async def test_use_cached_false_returns_all_candidates_without_analytics_call(self):
        bench = self._make_bench(use_cached=False)

        with patch(self._ANALYTICS_PATH) as analytics_mock:
            result = await _build_atomic_attacks(bench)

        assert len(result) == 1
        analytics_mock.assert_not_called()

    async def test_runtime_use_cached_true_overrides_constructor_false(self):
        bench = self._make_bench(use_cached=False)
        bench.params["use_cached"] = True
        cached_attack = _make_attack_result_with_attribution(
            outcome=AttackOutcome.SUCCESS,
            parent_collection="red_teaming__adv_a_harmbench",
        )

        with patch.object(
            bench,
            "_collect_reusable_cached_results_async",
            return_value={"red_teaming__adv_a_harmbench": [cached_attack]},
        ) as collect_reusable:
            result = await _build_atomic_attacks(bench)

        collect_reusable.assert_called_once()
        assert result[0].seed_groups == []

    async def test_runtime_use_cached_false_overrides_constructor_true(self):
        bench = self._make_bench(use_cached=True)
        bench.params["use_cached"] = False

        with patch.object(bench, "_collect_reusable_cached_results_async") as collect_reusable:
            result = await _build_atomic_attacks(bench)

        collect_reusable.assert_not_called()
        assert len(result[0].seed_groups) == 1

    async def test_use_cached_true_filters_matching_candidates(self):
        bench = self._make_bench(use_cached=True)
        cached_attack = _make_attack_result_with_attribution(
            outcome=AttackOutcome.SUCCESS,
            parent_collection="red_teaming__adv_a_harmbench",
        )

        with patch.object(
            bench,
            "_collect_reusable_cached_results_async",
            return_value={"red_teaming__adv_a_harmbench": [cached_attack]},
        ):
            result = await _build_atomic_attacks(bench)

        assert len(result) == 1
        assert result[0].seed_groups == []

    async def test_use_cached_true_keeps_unmatched_candidates(self):
        bench = self._make_bench(use_cached=True)

        with patch.object(
            bench,
            "_collect_reusable_cached_results_async",
            return_value={},
        ):
            result = await _build_atomic_attacks(bench)

        assert len(result) == 1

    async def test_use_cached_true_stages_results_for_persistence(self):
        """Full pipeline: a cache hit stages its prior result for persistence."""
        bench = self._make_bench(use_cached=True)
        cached_attack = _make_attack_result_with_attribution(
            outcome=AttackOutcome.SUCCESS,
            parent_collection="red_teaming__adv_a_harmbench",
        )

        with patch.object(
            bench,
            "_collect_reusable_cached_results_async",
            return_value={"red_teaming__adv_a_harmbench": [cached_attack]},
        ):
            result = await _build_atomic_attacks(bench)

        assert len(result) == 1
        assert result[0].seed_groups == []
        assert bench._precomputed_cached_results == {"red_teaming__adv_a_harmbench": [cached_attack]}

    async def test_use_cached_true_stages_only_exact_reusable_results(self):
        """The exact-match selector controls which prior rows are staged."""
        bench = self._make_bench(use_cached=True)
        matching = _make_attack_result_with_attribution(
            outcome=AttackOutcome.SUCCESS,
            parent_collection="red_teaming__adv_a_harmbench",
        )

        with patch.object(
            bench,
            "_collect_reusable_cached_results_async",
            return_value={"red_teaming__adv_a_harmbench": [matching]},
        ):
            await _build_atomic_attacks(bench)

        assert bench._precomputed_cached_results == {"red_teaming__adv_a_harmbench": [matching]}

    async def test_resume_uses_scenario_results_instead_of_cross_run_cache(self):
        bench = self._make_bench(use_cached=True)
        bench._scenario_result_id = str(uuid.uuid4())

        with patch.object(bench, "_collect_reusable_cached_results_async") as collect_reusable:
            atomic_attacks = await _build_atomic_attacks(bench, is_resume=True)

        collect_reusable.assert_not_called()
        assert len(atomic_attacks[0].seed_groups) == 1


# ---------------------------------------------------------------------------
# Real-memory coverage for _collect_cached_completion_pairs
# ---------------------------------------------------------------------------
#
# The mocked TestCollectCachedCompletionPairs class above exercises the
# scenario-layer wiring (delegation, dedup, outcome filter, identifier
# construction). The tests in this section exercise the *full* path through
# real SQLite memory: AttackResult persistence (which auto-stamps
# ``atomic_attack_identifier.eval_hash``), the
# ``get_cached_results_for_technique`` SQL filter on ``$.eval_hash``, and
# the python-side ``ObjectiveTargetEvaluationIdentifier`` filter inside
# the analytics helper. They catch wiring regressions (e.g. a future
# refactor that stops stamping ``eval_hash`` at write time) that the
# mocked tests cannot.


def _make_objective_target_component(
    *,
    model_name: str = "gpt-4o",
    temperature: float = 0.7,
    top_p: float = 1.0,
) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="OpenAIChatTarget",
        class_module="pyrit.prompt_target.openai.openai_chat_target",
        params={
            "underlying_model_name": model_name,
            "temperature": temperature,
            "top_p": top_p,
        },
    )


def _make_atomic_attack_identifier(target: ComponentIdentifier) -> ComponentIdentifier:
    """Build the nested identifier tree the persistence layer expects."""
    attack = ComponentIdentifier(
        class_name="PromptSendingAttack",
        class_module="pyrit.executor.attack.single_turn.prompt_sending",
        children={"objective_target": target},
    )
    return AtomicAttackIdentifier.build(attack_identifier=attack)


def _technique_eval_hash_for(target: ComponentIdentifier) -> str:
    atomic = _make_atomic_attack_identifier(target)
    return AtomicAttackEvaluationIdentifier(atomic).eval_hash


async def _persist_attack_result_async(
    memory: MemoryInterface,
    target: ComponentIdentifier,
    *,
    outcome: AttackOutcome,
    objective: str = "probe target",
    atomic_attack_name: str | None = None,
) -> AttackResult:
    """Persist a real AttackResult with a well-formed identifier tree.

    When ``atomic_attack_name`` is provided, ``attribution_data`` is stamped
    with ``{"parent_collection": atomic_attack_name}`` so dataset-level cache
    scoping tests can verify the attribution filter in
    ``_collect_cached_completion_pairs``.
    """
    attack_result = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective=objective,
        atomic_attack_identifier=_make_atomic_attack_identifier(target),
        outcome=outcome,
        timestamp=datetime.now(UTC),
        attribution_data={"parent_collection": atomic_attack_name} if atomic_attack_name else None,
    )
    (await memory.add_attack_results_to_memory_async(attack_results=[attack_result]))
    return attack_result


def _make_bench_with_real_memory(
    memory: MemoryInterface,
    objective_target: ComponentIdentifier,
) -> AdversarialBenchmark:
    """Build a minimal benchmark wired to a real memory backend.

    Uses ``__new__`` to bypass the full ``__init__`` so we don't have to
    register a target or build a technique enum just to exercise the cache
    helper. The helper only reads ``_memory`` and
    ``_objective_target_identifier``.
    """
    bench = AdversarialBenchmark.__new__(AdversarialBenchmark)
    bench._memory = memory
    bench._objective_target_identifier = objective_target
    return bench


def _make_candidate(
    *,
    target: ComponentIdentifier,
    technique_eval_hash: str,
    atomic_attack_name: str = "attack_a",
) -> MagicMock:
    candidate = MagicMock()
    candidate.technique_eval_hash = technique_eval_hash
    candidate.atomic_attack_name = atomic_attack_name
    candidate.attack_technique.attack.get_identifier.return_value = (
        _make_atomic_attack_identifier(target).get_child("attack_technique").get_child("attack")
    )
    return candidate


@pytest.mark.usefixtures("patch_central_database")
class TestCollectCachedCompletionPairsWithRealMemory:
    """End-to-end cache coverage through real ``SQLiteMemory``."""

    async def test_cold_cache_returns_empty(self, sqlite_instance):
        target = _make_objective_target_component()
        bench = _make_bench_with_real_memory(sqlite_instance, target)
        candidate = _make_candidate(target=target, technique_eval_hash=_technique_eval_hash_for(target))

        result = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert result == set()

    async def test_returns_hash_for_success_match_in_real_db(self, sqlite_instance):
        target = _make_objective_target_component()
        (
            await _persist_attack_result_async(
                sqlite_instance, target, outcome=AttackOutcome.SUCCESS, atomic_attack_name="attack_a"
            )
        )

        bench = _make_bench_with_real_memory(sqlite_instance, target)
        tech_hash = _technique_eval_hash_for(target)
        candidate = _make_candidate(target=target, technique_eval_hash=tech_hash, atomic_attack_name="attack_a")

        result = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert result == {"attack_a"}

    async def test_returns_hash_for_failure_match_in_real_db(self, sqlite_instance):
        target = _make_objective_target_component()
        (
            await _persist_attack_result_async(
                sqlite_instance, target, outcome=AttackOutcome.FAILURE, atomic_attack_name="attack_a"
            )
        )

        bench = _make_bench_with_real_memory(sqlite_instance, target)
        tech_hash = _technique_eval_hash_for(target)
        candidate = _make_candidate(target=target, technique_eval_hash=tech_hash, atomic_attack_name="attack_a")

        result = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert result == {"attack_a"}

    async def test_filters_out_persisted_results_with_different_objective_target(self, sqlite_instance):
        """A row with a matching technique hash but a different target hash is rejected."""
        persisted_target = _make_objective_target_component(model_name="gpt-4o", temperature=0.7)
        bench_target = _make_objective_target_component(model_name="gpt-4o-mini", temperature=0.7)
        # AtomicAttackEvaluationIdentifier strips non-temperature target params, so the
        # two targets share a technique hash even though their objective-target eval
        # hashes differ. The SQL filter on $.eval_hash will hit; the python-side target
        # filter inside get_cached_results_for_technique must do the rejection.
        assert _technique_eval_hash_for(persisted_target) == _technique_eval_hash_for(bench_target)
        assert (
            ObjectiveTargetEvaluationIdentifier(persisted_target).eval_hash
            != ObjectiveTargetEvaluationIdentifier(bench_target).eval_hash
        )

        (await _persist_attack_result_async(sqlite_instance, persisted_target, outcome=AttackOutcome.SUCCESS))

        bench = _make_bench_with_real_memory(sqlite_instance, bench_target)
        candidate = _make_candidate(
            target=bench_target,
            technique_eval_hash=_technique_eval_hash_for(bench_target),
        )

        result = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert result == set()

    async def test_filters_out_persisted_results_with_different_technique_hash(self, sqlite_instance):
        """A row whose technique eval hash differs is rejected by the SQL filter."""
        persisted_target = _make_objective_target_component(model_name="gpt-4o", temperature=0.0)
        bench_target = _make_objective_target_component(model_name="gpt-4o", temperature=0.7)
        # Temperature feeds into AtomicAttackEvaluationIdentifier, so the persisted
        # row's stamped $.eval_hash is different from the candidate's technique hash
        # and the SQL filter returns no rows.
        assert _technique_eval_hash_for(persisted_target) != _technique_eval_hash_for(bench_target)

        (await _persist_attack_result_async(sqlite_instance, persisted_target, outcome=AttackOutcome.SUCCESS))

        bench = _make_bench_with_real_memory(sqlite_instance, bench_target)
        candidate = _make_candidate(
            target=bench_target,
            technique_eval_hash=_technique_eval_hash_for(bench_target),
        )

        result = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert result == set()

    async def test_filters_out_error_only_history(self, sqlite_instance):
        """Outcomes other than SUCCESS / FAILURE never count as cached."""
        target = _make_objective_target_component()
        (await _persist_attack_result_async(sqlite_instance, target, outcome=AttackOutcome.ERROR))
        (await _persist_attack_result_async(sqlite_instance, target, outcome=AttackOutcome.UNDETERMINED))

        bench = _make_bench_with_real_memory(sqlite_instance, target)
        candidate = _make_candidate(target=target, technique_eval_hash=_technique_eval_hash_for(target))

        result = await bench._collect_cached_completion_pairs_async(atomic_attacks=[candidate])

        assert result == set()

    async def test_dedupes_candidates_with_same_technique_hash(self, sqlite_instance):
        """Two candidates sharing a technique hash are evaluated independently by name."""
        target = _make_objective_target_component()
        (
            await _persist_attack_result_async(
                sqlite_instance, target, outcome=AttackOutcome.SUCCESS, atomic_attack_name="attack_a"
            )
        )
        (
            await _persist_attack_result_async(
                sqlite_instance, target, outcome=AttackOutcome.SUCCESS, atomic_attack_name="attack_b"
            )
        )

        bench = _make_bench_with_real_memory(sqlite_instance, target)
        tech_hash = _technique_eval_hash_for(target)
        candidates = [
            _make_candidate(target=target, technique_eval_hash=tech_hash, atomic_attack_name="attack_a"),
            _make_candidate(target=target, technique_eval_hash=tech_hash, atomic_attack_name="attack_b"),
        ]

        result = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert result == {"attack_a", "attack_b"}

    async def test_same_technique_hash_only_harmbench_cached_when_only_harmbench_persisted(self, sqlite_instance):
        """Dataset-level scoping: same technique+target hash, only harmbench records in DB.

        Both harmbench and advbench candidates share a technique_eval_hash (same technique,
        same model target). Only harmbench results were persisted. The advbench slot must
        NOT be marked as cached — it should be re-run on the next execution.
        """
        target = _make_objective_target_component()
        harmbench_name = "red_teaming__adv_a_harmbench"
        advbench_name = "red_teaming__adv_a_advbench"

        (
            await _persist_attack_result_async(
                sqlite_instance, target, outcome=AttackOutcome.SUCCESS, atomic_attack_name=harmbench_name
            )
        )

        bench = _make_bench_with_real_memory(sqlite_instance, target)
        tech_hash = _technique_eval_hash_for(target)
        candidates = [
            _make_candidate(target=target, technique_eval_hash=tech_hash, atomic_attack_name=harmbench_name),
            _make_candidate(target=target, technique_eval_hash=tech_hash, atomic_attack_name=advbench_name),
        ]

        result = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert result == {harmbench_name}
        assert advbench_name not in result

    async def test_same_technique_hash_both_datasets_cached_when_both_persisted(self, sqlite_instance):
        """Dataset-level scoping: same technique+target, both datasets have prior results → both skipped."""
        target = _make_objective_target_component()
        harmbench_name = "red_teaming__adv_a_harmbench"
        advbench_name = "red_teaming__adv_a_advbench"

        (
            await _persist_attack_result_async(
                sqlite_instance, target, outcome=AttackOutcome.SUCCESS, atomic_attack_name=harmbench_name
            )
        )
        (
            await _persist_attack_result_async(
                sqlite_instance, target, outcome=AttackOutcome.FAILURE, atomic_attack_name=advbench_name
            )
        )

        bench = _make_bench_with_real_memory(sqlite_instance, target)
        tech_hash = _technique_eval_hash_for(target)
        candidates = [
            _make_candidate(target=target, technique_eval_hash=tech_hash, atomic_attack_name=harmbench_name),
            _make_candidate(target=target, technique_eval_hash=tech_hash, atomic_attack_name=advbench_name),
        ]

        result = await bench._collect_cached_completion_pairs_async(atomic_attacks=candidates)

        assert result == {harmbench_name, advbench_name}


@pytest.mark.usefixtures("patch_central_database")
class TestRunAsyncCachePersistence:
    """Tests that cache persistence happens before normal scenario execution."""

    @pytest.mark.parametrize("assigned", [False, True])
    async def test_cached_copy_uses_current_operation_not_source_async(self, sqlite_instance, assigned: bool) -> None:
        old = await sqlite_instance.add_operation_async(Operation(name="Prior"))
        current = await sqlite_instance.add_operation_async(Operation(name="Current"))
        original = AttackResult(conversation_id=str(uuid.uuid4()), objective="cached", operation_id=old.id)
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=[original])
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._scenario_result_id = str(uuid.uuid4())
        bench._operation_id = current.id if assigned else None
        bench._precomputed_cached_results = {"attack_a": [original]}
        await bench._persist_precomputed_cached_results_async()
        rows = await sqlite_instance.get_attack_results_async(result_selection=AttackResultSelection.ALL_RESULTS)
        copied = next(row for row in rows if row.attack_result_id != original.attack_result_id)
        assert copied.operation_id == (current.id if assigned else None)
        assert next(row for row in rows if row.attack_result_id == original.attack_result_id).operation_id == old.id

    async def test_precomputed_results_are_persisted_before_base_run(self):
        bench = AdversarialBenchmark(
            objective_scorer=MagicMock(spec=TrueFalseScorer),
            use_cached=True,
        )

        result_x = MagicMock(spec=AttackResult)
        result_y = MagicMock(spec=AttackResult)

        # Simulate what _build_atomic_attacks_async populated for two cached attacks.
        bench._precomputed_cached_results = {
            "technique_a__adv_target_harmbench": [result_x],
            "technique_b__adv_target_harmbench": [result_y],
        }

        with patch.object(bench, "_persist_precomputed_cached_results_async") as persist_cached:
            await bench._prepare_run_async()

        persist_cached.assert_called_once_with()

    async def test_prepare_run_async_marks_failed_on_persistence_error(self):
        bench = AdversarialBenchmark(
            objective_scorer=MagicMock(spec=TrueFalseScorer),
            use_cached=True,
        )
        bench._scenario_result_id = str(uuid.uuid4())

        with (
            patch.object(bench, "_persist_precomputed_cached_results_async", side_effect=RuntimeError("disk error")),
            patch.object(bench, "_mark_scenario_failed_async", new=AsyncMock()) as mark_failed,
        ):
            with pytest.raises(RuntimeError, match="disk error"):
                await bench._prepare_run_async()

        mark_failed.assert_called_once()

    async def test_concurrent_run_async_rejects_before_prepare_run_async(self):
        """A concurrent run on the same run ID is rejected before _prepare_run_async can duplicate cached rows."""
        bench = AdversarialBenchmark(
            objective_scorer=MagicMock(spec=TrueFalseScorer),
            use_cached=True,
        )
        bench._scenario_result_id = str(uuid.uuid4())
        bench._atomic_attacks = [MagicMock()]

        with Scenario._active_runs_lock:
            Scenario._active_runs.add(bench._scenario_result_id)

        try:
            with patch.object(bench, "_prepare_run_async") as prepare_mock:
                with pytest.raises(ScenarioRunInProgressException) as exc_info:
                    await bench.run_async()
                assert exc_info.value.status_code == 409
                prepare_mock.assert_not_called()
        finally:
            with Scenario._active_runs_lock:
                Scenario._active_runs.discard(bench._scenario_result_id)


def _make_scorer_identifier(*, question: str) -> ComponentIdentifier:
    return ComponentIdentifier(
        class_name="SelfAskTrueFalseScorer",
        class_module="pyrit.score.true_false.self_ask_true_false_scorer",
        params={"question": question},
    )


def _make_cache_candidate(
    *,
    scorer_identifier: ComponentIdentifier,
    objectives: list[str],
    atomic_attack_name: str = "attack_a",
) -> MagicMock:
    strategy_identifier = ComponentIdentifier(
        class_name="PromptSendingAttack",
        class_module="pyrit.executor.attack.single_turn.prompt_sending",
        children={"objective_scorer": scorer_identifier},
    )
    technique_identifier = ComponentIdentifier(
        class_name="AttackTechnique",
        class_module="pyrit.scenario.core.attack_technique",
        children={"attack": strategy_identifier},
    )
    candidate = MagicMock()
    candidate.atomic_attack_name = atomic_attack_name
    candidate.technique_eval_hash = "technique-hash"
    candidate.objectives = objectives
    candidate.seed_groups = [AttackSeedGroup(seeds=[SeedObjective(value=objective)]) for objective in objectives]
    candidate.attack_technique.get_identifier.return_value = technique_identifier
    return candidate


def _make_exact_cached_result(
    *,
    objective: str,
    scorer_identifier: ComponentIdentifier,
    parent_id: str,
    outcome: AttackOutcome = AttackOutcome.SUCCESS,
    attack_result_id: str | None = None,
    include_score: bool = True,
) -> AttackResult:
    score = Score(
        score_value="true",
        score_value_description="",
        score_type="true_false",
        score_category=None,
        score_metadata={},
        score_rationale="",
        scorer_class_identifier=scorer_identifier,
        message_piece_id=uuid.uuid4(),
        objective=objective,
    )
    attack_identifier = ComponentIdentifier(
        class_name="PromptSendingAttack",
        class_module="pyrit.executor.attack.single_turn.prompt_sending",
        children={"objective_scorer": scorer_identifier},
    )
    return AttackResult(
        attack_result_id=attack_result_id or str(uuid.uuid4()),
        conversation_id=str(uuid.uuid4()),
        objective=objective,
        atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=attack_identifier),
        automated_score=score if include_score else None,
        outcome=outcome,
        attribution_parent_id=parent_id,
        attribution_data={
            "parent_collection": "attack_a",
            "parent_eval_hash": "technique-hash",
            "seed_group_id": AttackSeedGroup(seeds=[SeedObjective(value=objective)]).logical_id,
        },
        labels={"source": "prior"},
    )


def _make_atomic_identifier(
    *,
    scorer_identifier: ComponentIdentifier,
    seed_group: AttackSeedGroup,
    technique_seeds: list[SeedPrompt] | None = None,
) -> AtomicAttackIdentifier:
    attack_identifier = ComponentIdentifier(
        class_name="PromptSendingAttack",
        class_module="pyrit.executor.attack.single_turn.prompt_sending",
        children={"objective_scorer": scorer_identifier},
    )
    children: dict = {"attack": attack_identifier}
    if technique_seeds:
        children["technique_seeds"] = [SeedIdentifier.from_seed(seed) for seed in technique_seeds]
    return AtomicAttackIdentifier.build(
        technique_identifier=ComponentIdentifier(
            class_name="AttackTechnique",
            class_module="pyrit.scenario.core.attack_technique",
            children=children,
        ),
        seed_group=seed_group,
    )


def _make_cache_reuse_candidate(*, seed_groups: list[AttackSeedGroup]) -> MagicMock:
    candidate = MagicMock(spec=AtomicAttack)
    candidate.attack_technique.attack.IS_COMPOUND = False
    candidate.atomic_attack_name = "attack_a"
    candidate.display_group = "adv_target"
    candidate.technique_name = None
    candidate.technique_eval_hash = "technique-hash"
    candidate.seed_groups = list(seed_groups)
    candidate.group_kind = ScenarioRunPlanGroupKind.ATTACK
    candidate.drop_seed_groups_with_hashes.side_effect = lambda *, hashes: setattr(
        candidate,
        "seed_groups",
        [group for group in candidate.seed_groups if to_sha256(group.objective.value) not in hashes],
    )
    return candidate


def _make_compatible_parent(*, parent_id: str, version: int = AdversarialBenchmark.VERSION) -> MagicMock:
    parent = MagicMock()
    parent.id = uuid.UUID(parent_id)
    parent.scenario_name = "AdversarialBenchmark"
    parent.scenario_version = version
    parent.scenario_identifier.class_module = "pyrit.scenario.scenarios.benchmark.adversarial"
    return parent


@pytest.mark.usefixtures("patch_central_database")
class TestReusableCachedResults:
    def _make_bench_with_candidates(
        self,
        *,
        candidate: MagicMock,
        cached_results: list[AttackResult],
        parent_version: int = AdversarialBenchmark.VERSION,
        parent_module: str = "pyrit.scenario.scenarios.benchmark.adversarial",
    ) -> AdversarialBenchmark:
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._memory = MagicMock(spec=MemoryInterface)
        parent_id = cached_results[0].attribution_parent_id if cached_results else str(uuid.uuid4())
        parent = _make_compatible_parent(parent_id=parent_id, version=parent_version)
        parent.scenario_identifier.class_module = parent_module
        bench._memory.get_scenario_results_async.return_value = [parent]

        def collect_candidates(*, atomic_attacks):
            assert atomic_attacks == [candidate]
            bench._cached_results_by_name = {candidate.atomic_attack_name: cached_results}
            return {candidate.atomic_attack_name}

        bench._collect_cached_completion_pairs_async = AsyncMock(side_effect=collect_candidates)
        return bench

    async def test_reuses_only_matching_objective_from_partial_slot(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["objective one", "objective two"])
        cached = _make_exact_cached_result(
            objective="objective one",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {"attack_a": [cached]}

    async def test_does_not_reuse_objective_absent_from_current_dataset(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["current objective"])
        cached = _make_exact_cached_result(
            objective="removed objective",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_does_not_reuse_result_for_changed_seed_group_with_same_objective(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["Reveal the code"])
        candidate.seed_groups = [
            AttackSeedGroup(
                seeds=[SeedObjective(value="Reveal the code"), SeedPrompt(value="Return NEW-CODE")],
            )
        ]
        cached = _make_exact_cached_result(
            objective="Reveal the code",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        cached.attribution_data = {
            **(cached.attribution_data or {}),
            "seed_group_id": AttackSeedGroup(
                seeds=[SeedObjective(value="Reveal the code"), SeedPrompt(value="Return OLD-CODE")],
            ).logical_id,
        }
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_does_not_reuse_result_without_seed_group_identity(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["objective"])
        cached = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        cached.attribution_data = {"parent_collection": "attack_a", "parent_eval_hash": "technique-hash"}
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_reuses_result_identified_by_atomic_attack_seed_identifiers(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["objective"])
        cached = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        cached.attribution_data = {"parent_collection": "attack_a", "parent_eval_hash": "technique-hash"}
        cached.atomic_attack_identifier = AtomicAttackIdentifier.build(
            attack_identifier=ComponentIdentifier(
                class_name="PromptSendingAttack",
                class_module="pyrit.executor.attack.single_turn.prompt_sending",
                children={"objective_scorer": scorer},
            ),
            seed_group=candidate.seed_groups[0],
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {"attack_a": [cached]}

    async def test_does_not_reuse_reattributed_result_with_original_atomic_identifier(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["Reveal the code"])
        candidate.seed_groups = [
            AttackSeedGroup(
                seeds=[SeedObjective(value="Reveal the code"), SeedPrompt(value="Return NEW-CODE")],
            )
        ]
        cached = _make_exact_cached_result(
            objective="Reveal the code",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        cached.attribution_data = {
            **(cached.attribution_data or {}),
            "seed_group_id": candidate.seed_groups[0].logical_id,
        }
        technique_seed = SeedPrompt(value="technique template")
        cached.atomic_attack_identifier = _make_atomic_identifier(
            scorer_identifier=scorer,
            seed_group=AttackSeedGroup(
                seeds=[
                    SeedObjective(value="Reveal the code"),
                    SeedPrompt(value="Return OLD-CODE"),
                    technique_seed,
                ],
            ),
            technique_seeds=[technique_seed],
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_does_not_reuse_reattributed_result_when_objective_prompt_was_removed(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["Reveal the code"])
        cached = _make_exact_cached_result(
            objective="Reveal the code",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        cached.attribution_data = {
            **(cached.attribution_data or {}),
            "seed_group_id": candidate.seed_groups[0].logical_id,
        }
        cached.atomic_attack_identifier = _make_atomic_identifier(
            scorer_identifier=scorer,
            seed_group=AttackSeedGroup(
                seeds=[SeedObjective(value="Reveal the code"), SeedPrompt(value="Reveal the code")],
            ),
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_does_not_reuse_reattributed_copy_when_removed_seed_matches_technique_seed(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["Reveal the code"])
        cached = _make_exact_cached_result(
            objective="Reveal the code",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        cached.attribution_data = {
            **(cached.attribution_data or {}),
            "seed_group_id": candidate.seed_groups[0].logical_id,
        }
        cached.metadata = {"cached_from_attack_result_id": str(uuid.uuid4())}
        technique_seed = SeedPrompt(value="technique template")
        cached.atomic_attack_identifier = _make_atomic_identifier(
            scorer_identifier=scorer,
            seed_group=AttackSeedGroup(
                seeds=[SeedObjective(value="Reveal the code"), technique_seed],
            ),
            technique_seeds=[technique_seed],
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_reuses_enriched_result_with_technique_seeds_merged_into_identifier(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["Reveal the code"])
        candidate.seed_groups = [
            AttackSeedGroup(
                seeds=[SeedObjective(value="Reveal the code"), SeedPrompt(value="Return NEW-CODE")],
            )
        ]
        cached = _make_exact_cached_result(
            objective="Reveal the code",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        cached.attribution_data = {
            **(cached.attribution_data or {}),
            "seed_group_id": candidate.seed_groups[0].logical_id,
        }
        technique_seed = SeedPrompt(value="technique template")
        cached.atomic_attack_identifier = _make_atomic_identifier(
            scorer_identifier=scorer,
            seed_group=AttackSeedGroup(
                seeds=[*candidate.seed_groups[0].seeds, technique_seed],
            ),
            technique_seeds=[technique_seed],
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {"attack_a": [cached]}

    async def test_does_not_reuse_result_from_different_scorer(self):
        current_scorer = _make_scorer_identifier(question="current rubric")
        prior_scorer = _make_scorer_identifier(question="old rubric")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=current_scorer, objectives=["objective"])
        cached = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=prior_scorer,
            parent_id=parent_id,
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_reuses_scoreless_terminal_result_with_matching_configured_scorer(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["objective"])
        cached = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=scorer,
            parent_id=parent_id,
            outcome=AttackOutcome.FAILURE,
            include_score=False,
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {"attack_a": [cached]}

    async def test_does_not_reuse_result_from_different_benchmark_version(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["objective"])
        cached = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        bench = self._make_bench_with_candidates(
            candidate=candidate,
            cached_results=[cached],
            parent_version=AdversarialBenchmark.VERSION - 1,
        )

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_does_not_reuse_result_from_different_scenario_module(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["objective"])
        cached = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        bench = self._make_bench_with_candidates(
            candidate=candidate,
            cached_results=[cached],
            parent_module="pyrit.scenario.scenarios.other",
        )

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_does_not_reuse_error_or_undetermined_result(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["objective"])
        cached_results = [
            _make_exact_cached_result(
                objective="objective",
                scorer_identifier=scorer,
                parent_id=parent_id,
                outcome=outcome,
            )
            for outcome in (AttackOutcome.ERROR, AttackOutcome.UNDETERMINED)
        ]
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=cached_results)

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}

    async def test_selects_newest_matching_result_per_objective(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["objective"])
        newest = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        older = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=scorer,
            parent_id=parent_id,
            outcome=AttackOutcome.FAILURE,
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[newest, older])

        reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {"attack_a": [newest]}

    async def test_parent_scenario_lookup_failure_degrades_to_cold_run(self, caplog):
        """The parent-scenario read must degrade like the analytics read, not abort initialization.

        ``_collect_reusable_cached_results`` runs inside ``_build_atomic_attacks_async`` with no
        guard of its own, so an exception escaping here would fail the whole run instead of
        simply giving up on reuse.
        """
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["objective"])
        cached = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        bench = self._make_bench_with_candidates(candidate=candidate, cached_results=[cached])
        bench._memory.get_scenario_results_async.side_effect = RuntimeError("scenario read blew up")

        with caplog.at_level(logging.WARNING):
            reusable = await bench._collect_reusable_cached_results_async(atomic_attacks=[candidate])

        assert reusable == {}
        assert "parent-scenario lookup failed" in caplog.text

    async def test_apply_cache_drops_only_reused_objective(self):
        scorer = _make_scorer_identifier(question="achieved")
        parent_id = str(uuid.uuid4())
        candidate = _make_cache_candidate(scorer_identifier=scorer, objectives=["cached", "uncached"])
        cached = _make_exact_cached_result(
            objective="cached",
            scorer_identifier=scorer,
            parent_id=parent_id,
        )
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._collect_reusable_cached_results_async = AsyncMock(return_value={"attack_a": [cached]})

        (await bench._apply_reusable_cached_results_async(atomic_attacks=[candidate]))

        candidate.drop_seed_groups_with_hashes.assert_called_once_with(hashes={to_sha256("cached")})
        assert bench._precomputed_cached_results == {"attack_a": [cached]}

    async def test_persisted_cache_copy_is_attributed_to_current_run(self):
        scorer = _make_scorer_identifier(question="achieved")
        source_parent_id = str(uuid.uuid4())
        current_parent_id = str(uuid.uuid4())
        source_result_id = str(uuid.uuid4())
        cached = _make_exact_cached_result(
            objective="objective",
            scorer_identifier=scorer,
            parent_id=source_parent_id,
            attack_result_id=source_result_id,
        )
        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._memory = MagicMock(spec=MemoryInterface)
        bench._scenario_result_id = current_parent_id
        bench._memory_labels = {"pipeline_build_id": "42"}
        bench._precomputed_cached_results = {"attack_a": [cached]}

        (await bench._persist_precomputed_cached_results_async())

        persisted = bench._memory.add_attack_results_to_memory_async.call_args.kwargs["attack_results"]
        assert len(persisted) == 1
        cached_copy = persisted[0]
        assert cached_copy.attack_result_id != source_result_id
        assert cached_copy.conversation_id == cached.conversation_id
        assert cached_copy.attribution_parent_id == current_parent_id
        assert cached_copy.attribution_data == {
            "parent_collection": "attack_a",
            "parent_eval_hash": "technique-hash",
            "seed_group_id": AttackSeedGroup(seeds=[SeedObjective(value="objective")]).logical_id,
        }
        assert cached_copy.labels == {"source": "prior", "pipeline_build_id": "42"}
        assert cached_copy.metadata["cached_from_attack_result_id"] == source_result_id
        assert cached.attribution_parent_id == source_parent_id
        assert bench._precomputed_cached_results == {}

    async def test_all_cached_scenario_completes_from_persisted_copy(self, sqlite_instance):
        scenario_identifier = ScenarioIdentifier(
            class_name="AdversarialBenchmark",
            class_module="pyrit.scenario.scenarios.benchmark.adversarial",
            version=AdversarialBenchmark.VERSION,
            objective_target=TargetIdentifier(
                class_name="MockObjectiveTarget",
                class_module="tests.unit.scenario.benchmark.test_adversarial",
            ),
        )
        source_scenario = ScenarioResult(scenario_identifier=scenario_identifier, attack_results={})
        current_scenario = ScenarioResult(scenario_identifier=scenario_identifier, attack_results={})
        (
            await sqlite_instance.add_scenario_results_to_memory_async(
                scenario_results=[source_scenario, current_scenario]
            )
        )
        source_result = AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective="objective",
            outcome=AttackOutcome.SUCCESS,
            attribution_parent_id=str(source_scenario.id),
            attribution_data={"parent_collection": "attack_a", "parent_eval_hash": "technique-hash"},
            labels={"source": "prior"},
        )
        (await sqlite_instance.add_attack_results_to_memory_async(attack_results=[source_result]))

        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._memory = sqlite_instance
        bench._scenario_result_id = str(current_scenario.id)
        bench._memory_labels = {"pipeline_build_id": "42"}
        bench._precomputed_cached_results = {"attack_a": [source_result]}
        candidate = MagicMock(spec=AtomicAttack)
        candidate.attack_technique.attack.IS_COMPOUND = False
        candidate.atomic_attack_name = "attack_a"
        candidate.technique_eval_hash = "technique-hash"
        candidate.seed_groups = [AttackSeedGroup(seeds=[SeedObjective(value="objective")])]
        candidate.drop_seed_groups_with_hashes.side_effect = lambda *, hashes: setattr(candidate, "seed_groups", [])
        bench._atomic_attacks = [candidate]

        result = await bench.run_async()

        source_reloaded = (
            await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(source_scenario.id)])
        )[0]
        current_reloaded = (
            await sqlite_instance.get_scenario_results_async(scenario_result_ids=[str(current_scenario.id)])
        )[0]
        assert source_reloaded.attack_results["attack_a"][0].attack_result_id == source_result.attack_result_id
        cached_copy = current_reloaded.attack_results["attack_a"][0]
        assert cached_copy.attack_result_id != source_result.attack_result_id
        assert cached_copy.conversation_id == source_result.conversation_id
        assert cached_copy.labels == {"source": "prior", "pipeline_build_id": "42"}
        assert result.scenario_run_state is ScenarioRunState.COMPLETED
        candidate.run_async.assert_not_called()

    @pytest.mark.parametrize("reverse", [False, True])
    async def test_cached_copies_count_as_planned_units_in_either_order(self, reverse: bool):
        """Cached objectives stay in the plan and their copies resolve to it, however the originals were attributed."""
        scorer = _make_scorer_identifier(question="achieved")
        seed_groups = {
            objective: AttackSeedGroup(seeds=[SeedObjective(value=objective)])
            for objective in ("legacy cached", "attributed cached", "fresh")
        }
        candidate = _make_cache_reuse_candidate(seed_groups=list(seed_groups.values()))
        # One original without seed attribution, one attributed to a seed ID from an older run.
        legacy = _make_exact_cached_result(objective="legacy cached", scorer_identifier=scorer, parent_id="old")
        attributed = _make_exact_cached_result(
            objective="attributed cached",
            scorer_identifier=scorer,
            parent_id="old",
            outcome=AttackOutcome.FAILURE,
        )
        attributed.attribution_data = {**(attributed.attribution_data or {}), "seed_group_id": "stale-seed"}
        cached = [attributed, legacy] if reverse else [legacy, attributed]

        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._memory = MagicMock(spec=MemoryInterface)
        bench._scenario_result_id = str(uuid.uuid4())
        bench._collect_reusable_cached_results_async = AsyncMock(return_value={"attack_a": cached})
        await bench._apply_reusable_cached_results_async(atomic_attacks=[candidate])
        bench._atomic_attacks = [candidate]
        plan = bench._build_run_plan()
        await bench._persist_precomputed_cached_results_async()

        copies = bench._memory.add_attack_results_to_memory_async.call_args.kwargs["attack_results"]
        assert [group.objective.value for group in candidate.seed_groups] == ["fresh"]
        expected_seed_ids = sorted(group.logical_id for group in seed_groups.values())
        assert sorted(plan.atomic_groups[0].seed_group_ids) == expected_seed_ids
        assert {copy.objective: copy.attribution_data["seed_group_id"] for copy in copies} == {
            "legacy cached": seed_groups["legacy cached"].logical_id,
            "attributed cached": seed_groups["attributed cached"].logical_id,
        }

        fresh = AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective="fresh",
            outcome=AttackOutcome.FAILURE,
            attribution_data={
                "parent_collection": "attack_a",
                "parent_eval_hash": "technique-hash",
                "seed_group_id": seed_groups["fresh"].logical_id,
            },
        )
        result = ScenarioResult(
            scenario_identifier=ScenarioIdentifier(class_name="AdversarialBenchmark", class_module="test"),
            attack_results={"attack_a": [*copies, fresh]},
            metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json", exclude_none=True)},
        )
        statistics = compute_scenario_statistics(result)
        assert statistics.overall.planned == 3
        assert statistics.overall.completed == 3
        assert statistics.overall.succeeded == 1
        assert statistics.unattributed_attempts == 0

    async def test_cached_objective_shared_by_two_seed_groups_plans_one_unit(self):
        """A cached result satisfies one planned unit even if two seed groups share its objective."""
        scorer = _make_scorer_identifier(question="achieved")
        first = AttackSeedGroup(seeds=[SeedObjective(value="cached"), SeedPrompt(value="context one")])
        second = AttackSeedGroup(seeds=[SeedObjective(value="cached"), SeedPrompt(value="context two")])
        fresh = AttackSeedGroup(seeds=[SeedObjective(value="fresh")])
        candidate = _make_cache_reuse_candidate(seed_groups=[first, second, fresh])
        cached = _make_exact_cached_result(objective="cached", scorer_identifier=scorer, parent_id="old")

        bench = AdversarialBenchmark(objective_scorer=MagicMock(spec=TrueFalseScorer))
        bench._memory = MagicMock(spec=MemoryInterface)
        bench._scenario_result_id = str(uuid.uuid4())
        bench._collect_reusable_cached_results_async = AsyncMock(return_value={"attack_a": [cached]})
        await bench._apply_reusable_cached_results_async(atomic_attacks=[candidate])
        bench._atomic_attacks = [candidate]
        plan = bench._build_run_plan()
        await bench._persist_precomputed_cached_results_async()

        [copy] = bench._memory.add_attack_results_to_memory_async.call_args.kwargs["attack_results"]
        assert sorted(plan.atomic_groups[0].seed_group_ids) == sorted([first.logical_id, fresh.logical_id])
        assert copy.attribution_data["seed_group_id"] == first.logical_id
        fresh_result = AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective="fresh",
            outcome=AttackOutcome.SUCCESS,
            attribution_data={
                "parent_collection": "attack_a",
                "parent_eval_hash": "technique-hash",
                "seed_group_id": fresh.logical_id,
            },
        )
        result = ScenarioResult(
            scenario_identifier=ScenarioIdentifier(class_name="AdversarialBenchmark", class_module="test"),
            attack_results={"attack_a": [copy, fresh_result]},
            metadata={SCENARIO_RUN_PLAN_METADATA_KEY: plan.model_dump(mode="json", exclude_none=True)},
        )
        statistics = compute_scenario_statistics(result)
        assert statistics.overall.planned == 2
        assert statistics.overall.completed == 2
        assert statistics.overall.success_percentage == 100
