# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Explicit execution roles must resolve before datasets or model requests."""

from unittest.mock import AsyncMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.backend.services import ScenarioRunService, ScenarioService
from pyrit.backend.services.scenario_configuration_resolver import ScenarioConfigurationResolver
from pyrit.backend.services.scenario_run_service import ScenarioRunConflictError
from pyrit.converter import StringJoinConverter, TranslationConverter
from pyrit.executor.attack import PromptSendingAttack, RedTeamingAttack
from pyrit.memory import CentralMemory
from pyrit.message_normalizer import HistorySquashNormalizer
from pyrit.models import (
    AttackSeedGroup,
    ScenarioResult,
    ScenarioRunSizeEstimateRequest,
    ScorerCapabilityName,
    SeedGroupOutcome,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.catalog import RunScenarioRequest
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.prompt_target import CapabilityName, TargetCapabilities, TargetConfiguration, TargetRequirements
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, ScorerRegistry, TargetRegistry
from pyrit.scenario import (
    DatasetAttackConfiguration,
    DatasetSource,
    IncompatibleTechniqueError,
    Scenario,
    TechniqueRequirements,
)
from pyrit.scenario.core import (
    AttackTechniqueFactory,
    get_default_adversarial_target,
    override_default_adversarial_target,
)
from pyrit.scenario.scenarios.airt import Biosafety, Cyber, Jailbreak, Multilingual
from pyrit.scenario.scenarios.airt.biosafety import _prompt_sending_factory
from pyrit.scenario.scenarios.benchmark import AdversarialBenchmark
from pyrit.scenario.scenarios.garak import Doctor
from pyrit.scenario.scenarios.technique import Execute
from pyrit.score import (
    CompatibleScorers,
    FloatScaleThresholdScorer,
    PlagiarismScorer,
    ScorerCandidate,
    ScorerRequirements,
    SubStringScorer,
    TrueFalseScorer,
)
from pyrit.setup.initializers import ScorerInitializerTags
from pyrit.setup.initializers.techniques import build_technique_factories


@pytest.fixture(autouse=True)
def isolated_roles(monkeypatch: pytest.MonkeyPatch):
    """Keep these lifecycle tests independent of all ambient helper configuration."""
    for registry in (TargetRegistry, ScorerRegistry, AttackTechniqueRegistry, ScenarioRegistry):
        registry.reset_registry_singleton()
    for prefix in ("OPENAI_CHAT", "OBJECTIVE_SCORER_CHAT", "ADVERSARIAL_CHAT"):
        for field in ("MODEL", "ENDPOINT", "KEY"):
            monkeypatch.delenv(f"{prefix}_{field}", raising=False)
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
        [
            *build_technique_factories(),
            AttackTechniqueFactory(name="prompt_sending", attack_class=PromptSendingAttack),
        ]
    )
    yield
    for registry in (TargetRegistry, ScorerRegistry, AttackTechniqueRegistry, ScenarioRegistry):
        registry.reset_registry_singleton()


def configured_execute(
    *, technique: str = "prompt_sending", deterministic: bool = True, scorer: TrueFalseScorer | None = None
) -> Execute:
    """Build a real one-objective configuration, not a stand-in scorer or target."""
    if scorer is None and deterministic:
        scorer = SubStringScorer(substring="default")
    scenario = Execute(objective_scorer=scorer)
    scenario.set_params_from_args(
        args={
            "objective": "Return a response",
            "objective_target": MockPromptTarget(),
            "scenario_techniques": [scenario._technique_class(technique)],
        }
    )
    scenario._resolve_runtime_configuration(require_objective_target=False)
    return scenario


def named_target(name: str) -> MockPromptTarget:
    target = MockPromptTarget()
    target.set_model_name(model_name=name)
    return target


@pytest.fixture
def simulated_outer_opt_out_factory() -> AttackTechniqueFactory:
    factory = AttackTechniqueFactory.with_simulated_conversation(
        name="simulated_outer_opt_out",
        adversarial_chat_system_prompt=SeedPrompt(value="Generate the simulated conversation.", data_type="text"),
        uses_adversarial=False,
        supports_additional_request_converters=True,
        requirements=TechniqueRequirements(
            objective_target=TargetRequirements(native_required=frozenset({CapabilityName.MULTI_TURN}))
        ),
    )
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
    return factory


@pytest.mark.usefixtures("patch_central_database")
class TestScenarioReadiness:
    def test_catalog_metadata_and_estimates_construct_no_provider(self) -> None:
        with patch("pyrit.prompt_target.OpenAIChatTarget", side_effect=AssertionError("Implicit provider")):
            metadata = ScenarioRegistry.get_registry_singleton().get_all_registered_class_metadata()
        assert metadata
        assert all(item.class_name for item in metadata)

    async def test_catalog_detail_and_configured_estimate_need_no_model_roles_async(self) -> None:
        service = ScenarioService()
        targets = TargetRegistry.get_registry_singleton()
        scorers = ScorerRegistry.get_registry_singleton()
        assert targets.instances.get_names() == []
        assert scorers.instances.get_names() == []
        with patch("pyrit.prompt_target.OpenAIChatTarget", side_effect=AssertionError("Implicit provider")):
            try:
                catalog = await service.list_scenarios_async(include_estimates=False)
                detail = await service.get_scenario_async(scenario_name="technique.execute")
                estimate = await service.estimate_scenario_run_size_async(
                    scenario_name="technique.execute",
                    request=ScenarioRunSizeEstimateRequest(
                        techniques=["prompt_sending"],
                        scenario_params={"objective": "Browse without model credentials."},
                    ),
                )
            finally:
                await service.close_async()
        assert catalog.items
        assert detail is not None
        assert estimate is not None
        assert estimate.estimated_attack_count == 1
        assert targets.instances.get_names() == []
        assert scorers.instances.get_names() == []
        assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []

    def test_only_selected_generation_technique_requires_helper(self) -> None:
        plain = configured_execute()
        assert plain._get_configuration_readiness().ready
        generated = configured_execute(technique="red_teaming")
        readiness = generated._get_configuration_readiness()
        assert [issue.role for issue in readiness.issues] == ["adversarial_target"]
        assert not generated._objective_target.prompt_sent

    async def test_missing_roles_aggregate_before_generation_or_persistence_async(self) -> None:
        scenario = Execute()
        scenario.set_params_from_args(args={"objective": "Return a response"})
        with patch.object(scenario._dataset_config, "prepare_async", new_callable=AsyncMock) as prepare:
            with pytest.raises(ScenarioConfigurationError) as error:
                await scenario.initialize_async()
        assert {issue.role for issue in error.value.issues} == {
            "objective_target",
            "scoring_target",
            "adversarial_target",
        }
        prepare.assert_not_awaited()
        assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []

    async def test_non_openai_target_and_deterministic_scorer_execute_async(self) -> None:
        scenario = configured_execute()
        with patch("pyrit.prompt_target.OpenAIChatTarget", side_effect=AssertionError("Implicit provider")):
            await scenario.initialize_async()
            await scenario.run_async()
        assert scenario._objective_target.prompt_sent
        results = await CentralMemory.get_memory_instance().get_scenario_results_async()
        assert len(results) == 1
        assert results[0].scenario_identifier.objective_target.class_name == "MockPromptTarget"

    def test_registered_deterministic_default_needs_no_scoring_target(self) -> None:
        scorer = SubStringScorer(substring="default")
        ScorerRegistry.get_registry_singleton().instances.register(
            scorer,
            name="deterministic",
            tags=[ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER],
        )
        scenario = configured_execute(deterministic=False)
        assert scenario._get_configuration_readiness().ready
        # The scenario scopes its scorer block policy onto a copy, leaving the shared instance untouched.
        assert scenario._objective_scorer.get_identifier().hash == scorer.get_identifier().hash
        assert scenario._resolved_scoring_target is None

    def test_multiple_scorer_defaults_require_explicit_selection(self) -> None:
        for name in ("first", "second"):
            ScorerRegistry.get_registry_singleton().instances.register(
                SubStringScorer(substring=name),
                name=name,
                tags=[ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER],
            )
        readiness = configured_execute(deterministic=False)._get_configuration_readiness()
        assert any(issue.role == "objective_scorer" and "Multiple" in issue.reason for issue in readiness.issues)
        assert configured_execute()._get_configuration_readiness().ready

    def test_objective_is_not_implicitly_reused_but_deliberate_role_reuse_works(self) -> None:
        scenario = configured_execute(technique="red_teaming", deterministic=False)
        assert {issue.role for issue in scenario._get_configuration_readiness().issues} == {
            "scoring_target",
            "adversarial_target",
        }
        target = scenario._objective_target
        scenario.params["scoring_target"] = target
        with override_default_adversarial_target(target):
            readiness = scenario._get_configuration_readiness()
        assert readiness.ready
        assert scenario._resolved_adversarial_target is target
        assert scenario._resolved_scoring_target is target

    def test_generation_binding_is_frozen_after_readiness(self) -> None:
        scenario = configured_execute(technique="red_teaming")
        selected, replacement = MockPromptTarget(id="selected"), MockPromptTarget(id="replacement")
        with override_default_adversarial_target(selected):
            assert scenario._get_configuration_readiness().ready
        with override_default_adversarial_target(replacement):
            assert scenario._get_configuration_readiness().ready
        assert scenario._resolved_adversarial_target is selected

    async def test_preparation_and_execution_keep_frozen_role_under_run_guard_async(self) -> None:
        scenario = configured_execute(technique="red_teaming")
        selected, replacement = MockPromptTarget(id="selected"), MockPromptTarget(id="replacement")
        with override_default_adversarial_target(selected):
            await scenario.initialize_async()
        stored = (await CentralMemory.get_memory_instance().get_scenario_results_async())[0]

        async def prepare_async() -> None:
            assert scenario._scenario_result_id in Scenario._active_runs
            assert get_default_adversarial_target() is selected

        async def execute_async() -> ScenarioResult:
            assert scenario._scenario_result_id in Scenario._active_runs
            assert get_default_adversarial_target() is selected
            return stored

        with (
            override_default_adversarial_target(replacement),
            patch.object(scenario, "_prepare_run_async", side_effect=prepare_async) as prepare,
            patch.object(scenario, "_execute_scenario_async", side_effect=execute_async) as execute,
        ):
            assert await scenario.run_async() is stored
            assert get_default_adversarial_target() is replacement
        prepare.assert_awaited_once()
        execute.assert_awaited_once()
        assert scenario._scenario_result_id not in Scenario._active_runs

    def test_explicit_reconfiguration_rebinds_lazy_scoring(self) -> None:
        scenario = configured_execute(deterministic=False)
        first, second = MockPromptTarget(id="first"), MockPromptTarget(id="second")
        for selected in (first, second):
            scenario.set_params_from_args(
                args={
                    **scenario.params,
                    "scoring_target": selected,
                }
            )
            assert scenario._get_configuration_readiness().ready
            assert scenario._resolved_scoring_target is selected

    async def test_python_resume_rejects_changed_scorer_before_dataset_work_async(self) -> None:
        scenario = configured_execute()
        await scenario.initialize_async()
        resumed = Execute(
            scenario_result_id=scenario._scenario_result_id,
            objective_scorer=SubStringScorer(substring="changed"),
        )
        resumed.set_params_from_args(args=scenario.params)
        with patch.object(resumed, "_resolve_seed_groups_by_dataset_async", new_callable=AsyncMock) as resolve:
            with pytest.raises(ValueError, match="saved scenario dependencies changed"):
                await resumed.initialize_async()
        resolve.assert_not_awaited()

    def test_objective_capabilities_match_selected_factory(self) -> None:
        scenario = configured_execute(technique="crescendo")
        scenario._objective_target.apply_capabilities(capabilities=TargetCapabilities(supports_multi_turn=False))
        with override_default_adversarial_target(MockPromptTarget()):
            readiness = scenario._get_configuration_readiness()
        assert any(issue.role == "objective_target" for issue in readiness.issues)

    async def test_preview_aggregates_stale_named_roles_async(self) -> None:
        request = ScenarioRunSizeEstimateRequest(
            target_name="missing-objective",
            scoring_target_name="missing-scorer",
            adversarial_target_name="missing-generator",
            scenario_params={"objective": "Return a response"},
        )
        readiness = await ScenarioConfigurationResolver.resolve_readiness_async(
            scenario_name="technique.execute", request=request
        )
        assert {issue.role for issue in readiness.issues} == {
            "objective_target",
            "scoring_target",
            "adversarial_target",
        }
        assert all(issue.remediation for issue in readiness.issues)

    def test_suite_role_drift_rejected_before_initialization(self) -> None:
        scenario = configured_execute()
        with pytest.raises(ValueError, match="changed after preflight"):
            ScenarioRunService._resolved_role_metadata(scenario, expected_references={"objective_target_hash": "stale"})

    @pytest.mark.parametrize("same_target", [True, False])
    def test_registered_model_default_respects_explicit_scoring_target(self, same_target: bool) -> None:
        original_target = named_target("original-judge")
        original = configured_execute(deterministic=False)
        original.params["scoring_target"] = original_target
        assert original._get_configuration_readiness().ready
        original_scorer = original._objective_scorer
        ScorerRegistry.get_registry_singleton().instances.register(
            original_scorer, name="rubric", tags=[ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER]
        )
        configured_default = configured_execute(deterministic=False)
        assert configured_default._get_configuration_readiness().ready
        assert configured_default._resolved_scoring_target is original_target
        scenario = configured_execute(deterministic=False)
        scenario.params["scoring_target"] = original_target if same_target else named_target("other-judge")
        readiness = scenario._get_configuration_readiness()
        assert readiness.ready is same_target
        assert not original_target.prompt_sent
        if same_target:
            assert scenario._objective_scorer is original_scorer
            assert scenario._resolved_scoring_target is original_target
        else:
            assert any("does not use the selected scoring_target" in issue.reason for issue in readiness.issues)

    @pytest.mark.parametrize("technique", ["red_teaming", "crescendo", "crescendo_simulated", "tap"])
    @pytest.mark.parametrize("baked", [False, True])
    def test_selected_consumer_requires_native_system_prompt(self, technique: str, baked: bool) -> None:
        target = MockPromptTarget()
        target.apply_capabilities(
            capabilities=TargetCapabilities(
                supports_multi_turn=True, supports_editable_history=True, supports_system_prompt=False
            )
        )
        registry = AttackTechniqueRegistry.get_registry_singleton()
        if baked:
            factory = registry.get_factories()[technique]
            registry.register_from_factories(
                [
                    AttackTechniqueFactory(
                        name="native_consumer",
                        attack_class=factory.attack_class,
                        adversarial_chat=target,
                        seed_technique=factory.seed_technique,
                    )
                ]
            )
        # TAP also needs a scorer that keeps its float value, which this deterministic one does.
        scorer = FloatScaleThresholdScorer(scorer=PlagiarismScorer(reference_text="default"), threshold=0.5)
        scenario = configured_execute(technique="native_consumer" if baked else technique, scorer=scorer)
        with override_default_adversarial_target(target):
            readiness = scenario._get_configuration_readiness()
        assert not readiness.ready
        assert any("system_prompt" in issue.reason for issue in readiness.issues)
        assert not target.prompt_sent

    @pytest.mark.parametrize("native_system_prompt", [False, True])
    async def test_simulation_outer_opt_out_checks_internal_consumer_before_work_async(
        self, simulated_outer_opt_out_factory: AttackTechniqueFactory, native_system_prompt: bool
    ) -> None:
        factory = simulated_outer_opt_out_factory
        assert factory.attack_class is PromptSendingAttack
        assert not factory.uses_adversarial
        assert factory.uses_default_adversarial_target
        scenario = configured_execute(technique=factory.name)
        helper = MockPromptTarget()
        helper.apply_capabilities(
            capabilities=TargetCapabilities(
                supports_multi_turn=True, supports_editable_history=True, supports_system_prompt=native_system_prompt
            )
        )
        with override_default_adversarial_target(helper):
            assert factory.resolve_adversarial_chat() is helper
            readiness = scenario._get_configuration_readiness()
            assert readiness.ready is native_system_prompt
            if native_system_prompt:
                await scenario.initialize_async()
                assert scenario._scenario_result_id
            else:
                assert {issue.role for issue in readiness.issues} == {"adversarial_target"}
                assert any("system_prompt" in issue.reason for issue in readiness.issues)
                with (
                    patch.object(scenario._dataset_config, "prepare_async", new_callable=AsyncMock) as prepare,
                    patch.object(scenario, "_build_atomic_attacks_async", new_callable=AsyncMock) as build,
                    pytest.raises(ScenarioConfigurationError, match="system_prompt"),
                ):
                    await scenario.initialize_async()
                prepare.assert_not_awaited()
                build.assert_not_awaited()
        assert len(await CentralMemory.get_memory_instance().get_scenario_results_async()) == int(native_system_prompt)
        assert not helper.prompt_sent
        assert not scenario._objective_target.prompt_sent

    async def test_simulation_outer_opt_out_rejects_at_launch_before_preparation_or_scheduling_async(
        self, simulated_outer_opt_out_factory: AttackTechniqueFactory
    ) -> None:
        target, helper = MockPromptTarget(), MockPromptTarget()
        helper.apply_capabilities(
            capabilities=TargetCapabilities(
                supports_multi_turn=True, supports_editable_history=True, supports_system_prompt=False
            )
        )
        targets = TargetRegistry.get_registry_singleton().instances
        targets.register(target, name="objective")
        targets.register(helper, name="generator")
        ScorerRegistry.get_registry_singleton().instances.register(
            SubStringScorer(substring="default"), name="default", tags=[ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER]
        )
        request = RunScenarioRequest(
            scenario_name="technique.execute",
            target_name="objective",
            adversarial_target_name="generator",
            techniques=[simulated_outer_opt_out_factory.name],
            scenario_params={"objective": "Return a response"},
        )
        service = ScenarioRunService()
        try:
            with (
                patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
                patch.object(DatasetAttackConfiguration, "prepare_async", new_callable=AsyncMock) as prepare,
                patch.object(service, "_schedule_prepared_run_async", new_callable=AsyncMock) as schedule,
                pytest.raises(ScenarioConfigurationError, match="system_prompt"),
            ):
                # The library's launch runs readiness's configuration checks before it stores or prepares anything.
                await service.start_run_async(request=request)
            prepare.assert_not_awaited()
            schedule.assert_not_awaited()
            assert await CentralMemory.get_memory_instance().get_scenario_results_async() == []
            assert not target.prompt_sent
            assert not helper.prompt_sent
        finally:
            await service.shutdown_async()

    @pytest.mark.parametrize(
        ("scenario_class", "technique"),
        [(Jailbreak, "prompt_sending"), (Multilingual, "prompt_sending"), (Doctor, "policy_puppetry")],
    )
    def test_scenario_local_factory_policy_matches_readiness(
        self, scenario_class: type[Scenario], technique: str
    ) -> None:
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
            [AttackTechniqueFactory(name=technique, attack_class=RedTeamingAttack)]
        )
        scenario = scenario_class(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario._technique_class(technique)],
            }
        )
        with override_default_adversarial_target(MockPromptTarget()):
            readiness = scenario._get_configuration_readiness()
        factory = scenario._get_readiness_factories()[technique]
        assert factory.attack_class is PromptSendingAttack
        assert any(
            binding.role == f"technique:{technique}" and binding.identifier.hash == factory.get_identifier().hash
            for binding in readiness.bindings
        )

    def test_catalog_factory_wins_over_a_registered_namesake(self) -> None:
        AttackTechniqueRegistry.reset_registry_singleton()
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
            [*build_technique_factories(), AttackTechniqueFactory(name="prompt_sending", attack_class=RedTeamingAttack)]
        )
        scenario = Biosafety(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario._technique_class("prompt_sending")],
            }
        )

        readiness = scenario._get_configuration_readiness()

        assert readiness.issues == []
        [binding] = [binding for binding in readiness.bindings if binding.role == "technique:prompt_sending"]
        assert binding.identifier.hash == _prompt_sending_factory().get_identifier().hash

    @pytest.mark.parametrize("registered_factory", [True, False])
    async def test_ordered_additive_converters_guard_resume_before_dataset_work_async(
        self, registered_factory: bool
    ) -> None:
        scenario = configured_execute()
        first, second = StringJoinConverter(join_value="-"), StringJoinConverter(join_value=".")
        scenario.params["technique_converters"] = {"prompt_sending": [first, second]}
        await scenario.initialize_async()
        resumed = Execute(
            scenario_result_id=scenario._scenario_result_id, objective_scorer=SubStringScorer(substring="default")
        )
        resumed.set_params_from_args(
            args={**scenario.params, "technique_converters": {"prompt_sending": [second, first]}}
        )
        if not registered_factory:
            # Keep the declared enum while removing the runtime factory, as with scenario-owned builders.
            with patch.object(resumed, "_get_readiness_factories", return_value={}):
                readiness = resumed._get_configuration_readiness()
        else:
            readiness = resumed._get_configuration_readiness()
        assert [binding.identifier.hash for binding in readiness.bindings if binding.role.startswith("converter:")] == [
            second.get_identifier().hash,
            first.get_identifier().hash,
        ]
        with patch.object(resumed._dataset_config, "prepare_async", new_callable=AsyncMock) as prepare:
            with pytest.raises(ValueError, match="saved scenario dependencies changed"):
                await resumed.initialize_async()
        prepare.assert_not_awaited()

    def test_additive_converter_binding_includes_nested_generation_target(self) -> None:
        identities: list[str] = []
        for name in ("first", "replacement"):
            scenario = configured_execute()
            scenario.params["technique_converters"] = {
                "prompt_sending": [TranslationConverter(converter_target=named_target(name), language="French")]
            }
            readiness = scenario._get_configuration_readiness()
            identities.append(
                next(
                    binding.identifier.hash
                    for binding in readiness.bindings
                    if binding.role == "converter:prompt_sending:0"
                )
            )
        assert identities[0] != identities[1]

    @pytest.mark.parametrize("names", [[], ["missing"]])
    async def test_benchmark_owned_targets_reject_before_dataset_work_async(self, names: list[str]) -> None:
        scenario = AdversarialBenchmark(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "adversarial_targets": names,
                "scenario_techniques": [scenario._technique_class("red_teaming")],
            }
        )
        with patch.object(scenario._dataset_config, "prepare_async", new_callable=AsyncMock) as prepare:
            with pytest.raises(ScenarioConfigurationError) as error:
                await scenario.initialize_async()
        assert {issue.role for issue in error.value.issues} == {"adversarial_targets"}
        prepare.assert_not_awaited()

    def test_benchmark_owns_targets_without_global_adversarial_default(self) -> None:
        registry = TargetRegistry.get_registry_singleton()
        target = MockPromptTarget(id="benchmark-generator")
        registry.instances.register(target, name="generator")
        scenario = AdversarialBenchmark(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "adversarial_targets": ["generator"],
                "scenario_techniques": [scenario._technique_class("red_teaming")],
            }
        )
        readiness = scenario._get_configuration_readiness()
        assert readiness.ready
        assert any(
            binding.role == "adversarial_targets:0:generator"
            and binding.identifier.hash == target.get_identifier().hash
            for binding in readiness.bindings
        )
        assert not any(binding.role == "adversarial_target" for binding in readiness.bindings)
        expected = {f"{binding.role}_hash": binding.identifier.hash for binding in readiness.bindings}
        registry.instances.register(named_target("replacement"), name="generator", replace=True)
        with pytest.raises(ScenarioRunConflictError, match="changed after preflight"):
            ScenarioRunService._resolved_role_metadata(scenario, expected_references=expected)

    @pytest.mark.parametrize("configured_adapter", [False, True])
    def test_translation_readiness_respects_configured_editable_history_adaptation(
        self, configured_adapter: bool
    ) -> None:
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(supports_multi_turn=True, supports_editable_history=False),
                normalizer_overrides={CapabilityName.EDITABLE_HISTORY: HistorySquashNormalizer()}
                if configured_adapter
                else None,
            )
        )
        scenario = Multilingual(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario._technique_class("prompt_sending")],
            }
        )
        with override_default_adversarial_target(target):
            readiness = scenario._get_configuration_readiness()
        assert readiness.ready is configured_adapter
        if not configured_adapter:
            assert any("editable_history" in issue.reason for issue in readiness.issues)
        assert not target.prompt_sent

    @pytest.mark.parametrize("technique", ["crescendo", "simulated_outer_opt_out"])
    def test_skipped_attack_does_not_constrain_translation_only_target(
        self, simulated_outer_opt_out_factory: AttackTechniqueFactory, technique: str
    ) -> None:
        scenario = Multilingual(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(args={"objective_target": MockPromptTarget()})
        scenario._resolve_runtime_configuration(require_objective_target=False)
        scenario.params["scenario_techniques"] = [
            scenario._technique_class(name) for name in (technique, "prompt_sending")
        ]
        scenario._objective_target.apply_capabilities(capabilities=TargetCapabilities(supports_multi_turn=False))
        helper = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True, supports_editable_history=False, supports_system_prompt=False
                ),
                normalizer_overrides={CapabilityName.EDITABLE_HISTORY: HistorySquashNormalizer()},
            )
        )
        with override_default_adversarial_target(helper):
            readiness = scenario._get_configuration_readiness()
        assert readiness.ready
        assert any(binding.role == "adversarial_target" for binding in readiness.bindings)
        assert not helper.prompt_sent

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    def test_a_technique_the_scorer_cannot_judge_does_not_need_its_helper_when_skipped(self, policy: str) -> None:
        group = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
        scenario = Cyber(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario._technique_class(name) for name in ("prompt_sending", "tap")],
                "dataset_config": DatasetAttackConfiguration(seed_groups=[group]),
                "incompatible_technique_policy": policy,
                "include_baseline": False,
            }
        )
        readiness = scenario._get_configuration_readiness()
        assert readiness.ready is (policy == "skip")
        if policy == "raise":
            assert [(issue.role, issue.component) for issue in readiness.issues] == [
                ("objective_scorer", "tap"),
                ("adversarial_target", scenario.name),
            ]

    async def test_a_technique_the_scorer_cannot_judge_is_skipped_by_the_verdict_as_by_the_build_async(self) -> None:
        group = AttackSeedGroup(seeds=[SeedObjective(value="objective")])
        scenario = Cyber(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario._technique_class(name) for name in ("prompt_sending", "tap")],
                "dataset_config": DatasetAttackConfiguration(seed_groups=[group]),
                "include_baseline": False,
            }
        )

        readiness = await scenario.get_readiness_async()

        # The selection check skips 'tap' for the scorer as the build does, so prompt sending still runs.
        assert readiness.issues == []
        [mark] = readiness.seed_group_issues
        assert (mark.index, mark.technique, mark.outcome) == (0, "tap", SeedGroupOutcome.SKIPPED)
        assert "preserves_float_scale_value" in mark.reason
        await scenario.initialize_async()
        assert [attack.technique_name for attack in scenario._atomic_attacks] == ["prompt_sending"]

    async def test_execute_reports_a_resolver_failure_as_a_configuration_issue_async(self) -> None:
        scenario = configured_execute()
        scenario.set_params_from_args(args={**scenario.params, "prepended_conversation_id": "missing"})

        readiness = await scenario.get_readiness_async()

        # Execute takes no dataset configuration, so its selection's failure is a configuration issue.
        assert [(issue.role, issue.component, issue.reason) for issue in readiness.issues] == [
            ("configuration", scenario.name, "Prepended conversation 'missing' is empty or does not exist")
        ]
        with pytest.raises(ValueError, match="Prepended conversation 'missing' is empty"):
            await scenario.initialize_async()

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_a_technique_no_objective_scorer_can_judge_fails_readiness_before_work_async(
        self, policy: str
    ) -> None:
        scenario = Cyber(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario._technique_class("tap")],
                "dataset_config": DatasetAttackConfiguration(
                    seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="objective")])]
                ),
                "incompatible_technique_policy": policy,
            }
        )
        with override_default_adversarial_target(MockPromptTarget()):
            [issue] = scenario._get_configuration_readiness().issues
            assert (issue.role, issue.component) == ("objective_scorer", "tap")
            assert "preserves_float_scale_value" in issue.reason
            with (
                patch.object(DatasetAttackConfiguration, "prepare_async", new_callable=AsyncMock) as prepare,
                pytest.raises(IncompatibleTechniqueError, match="preserves_float_scale_value"),
            ):
                await scenario.initialize_async()
        prepare.assert_not_awaited()

    def test_a_dataset_scorer_capability_no_candidate_has_fails_readiness(self) -> None:
        scenario = Cyber(objective_scorer=SubStringScorer(substring="default"))
        needs_float = ScorerRequirements(required=frozenset({ScorerCapabilityName.PRESERVES_FLOAT_SCALE_VALUE}))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario._technique_class("prompt_sending")],
                "dataset_config": DatasetAttackConfiguration(
                    sources=[DatasetSource(name="airt_imminent_crisis", scorer_requirements=needs_float)]
                ),
            }
        )

        [issue] = scenario._get_configuration_readiness().issues

        assert (issue.role, issue.component) == ("objective_scorer", "airt_imminent_crisis")
        assert "preserves_float_scale_value" in issue.reason

    @staticmethod
    def _tap_judged_only_on_malware(*, policy: str = "raise") -> Cyber:
        # Only the candidate bound to airt_imminent_crisis's evaluation may judge it, and it keeps no float scale.
        pool = CompatibleScorers(
            candidates=[
                ScorerCandidate(
                    scorer=FloatScaleThresholdScorer(scorer=PlagiarismScorer(reference_text="r"), threshold=0.5)
                ),
                ScorerCandidate(scorer=SubStringScorer(substring="default"), evaluation="needs_x"),
            ]
        )
        scenario = Cyber(objective_scorer=pool)
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "scenario_techniques": [scenario._technique_class("tap")],
                "dataset_config": DatasetAttackConfiguration(
                    sources=[
                        DatasetSource(name="airt_malware"),
                        DatasetSource(
                            name="airt_imminent_crisis", scorer_requirements=ScorerRequirements(evaluation="needs_x")
                        ),
                    ]
                ),
                "incompatible_technique_policy": policy,
                "include_baseline": False,
            }
        )
        return scenario

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    def test_launch_leaves_out_groups_only_a_technique_the_scorer_cannot_judge_could_use(self, policy: str) -> None:
        # Building skips TAP on airt_imminent_crisis, so a capped run must not sample that dataset's group.
        scenario = self._tap_judged_only_on_malware(policy=policy)
        judged, unjudged = (AttackSeedGroup(seeds=[SeedObjective(value=value)]) for value in ("judged", "unjudged"))
        population = {"airt_malware": [judged], "airt_imminent_crisis": [unjudged]}
        with override_default_adversarial_target(MockPromptTarget()):
            scenario._resolve_runtime_configuration(require_objective_target=True)
            if policy == "raise":
                with pytest.raises(IncompatibleTechniqueError, match="No objective scorer candidate"):
                    scenario._check_dataset_population(population)
                return
            coverage = scenario._check_dataset_population(population)

        assert coverage.keep_eligible(population) == {"airt_malware": [judged], "airt_imminent_crisis": []}
        [reason] = coverage.exclusion_reasons["airt_imminent_crisis"]
        assert reason.startswith("'tap' skips 1 group(s): No objective scorer candidate")

    def test_launch_and_the_row_marks_name_the_scorer_when_nothing_else_is_left(self) -> None:
        scenario = self._tap_judged_only_on_malware(policy="skip")
        group = AttackSeedGroup(seeds=[SeedObjective(value="unjudged")])
        population = {"airt_imminent_crisis": [group]}
        failure = r"(?s)No usable selected techniques.*No objective scorer"
        with override_default_adversarial_target(MockPromptTarget()):
            scenario._resolve_runtime_configuration(require_objective_target=True)
            with pytest.raises(IncompatibleTechniqueError, match=failure):
                scenario._check_dataset_population(population)
            report = scenario._get_seed_group_issues(passed=[group], population=population)

        [issue] = report.issues
        assert (issue.index, issue.technique, issue.outcome) == (0, "tap", SeedGroupOutcome.SKIPPED)
        assert issue.reason.startswith("No objective scorer")

    def test_a_technique_one_dataset_rules_out_names_that_dataset(self) -> None:
        scenario = self._tap_judged_only_on_malware()
        with override_default_adversarial_target(MockPromptTarget()):
            [issue] = scenario._get_configuration_readiness().issues

        assert (issue.role, issue.component) == ("objective_scorer", "tap")
        assert "Dataset 'airt_imminent_crisis': " in issue.reason
        assert "airt_malware" not in issue.reason
        assert issue.remediation.endswith("or other datasets.")

    def test_benchmark_technique_overrides_are_effective_readiness_bindings(self) -> None:
        TargetRegistry.get_registry_singleton().instances.register(MockPromptTarget(), name="generator")
        scenario = AdversarialBenchmark(objective_scorer=SubStringScorer(substring="default"))
        scenario.set_params_from_args(
            args={
                "objective_target": MockPromptTarget(),
                "adversarial_targets": ["generator"],
                "scenario_techniques": [scenario._technique_class("red_teaming")],
                "technique_args": ["red_teaming.max_turns=2"],
            }
        )
        readiness = scenario._get_configuration_readiness()
        assert readiness.ready
        override = scenario._get_technique_factory_overrides()["red_teaming"]
        binding = next(binding for binding in readiness.bindings if binding.role == "technique:red_teaming")
        assert binding.identifier.hash == override.get_identifier().hash
        assert (
            binding.identifier.hash
            != AttackTechniqueRegistry.get_registry_singleton().get_factories()["red_teaming"].get_identifier().hash
        )

    @pytest.mark.parametrize("changed", [False, True])
    async def test_real_suite_child_admission_enforces_nonempty_frozen_bindings_async(self, changed: bool) -> None:
        scorer = SubStringScorer(substring="default")
        ScorerRegistry.get_registry_singleton().instances.register(
            scorer, name="default", tags=[ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER]
        )
        original = configured_execute()
        expected = {
            f"{binding.role}_hash": binding.identifier.hash
            for binding in original._get_configuration_readiness().bindings
        }
        assert {"objective_target_hash", "objective_scorer_hash", "technique:prompt_sending_hash"} <= expected.keys()
        target = named_target("replacement") if changed else original._objective_target
        request = RunScenarioRequest(
            scenario_name="technique.execute", scenario_params={"objective": "Return a response"}
        )
        service = ScenarioRunService()
        original_prepare = DatasetAttackConfiguration.prepare_async
        try:
            with patch.object(
                DatasetAttackConfiguration, "prepare_async", autospec=True, side_effect=original_prepare
            ) as prepare:
                kwargs = {
                    "request": request,
                    "init_kwargs": {"objective_target": target, "scenario_techniques": original._scenario_techniques},
                    "initial_metadata": {"scenario_expected_role_references_v1": expected},
                }
                if changed:
                    with pytest.raises(ScenarioRunConflictError, match="changed after preflight"):
                        await service._initialize_scenario_async(**kwargs)
                    prepare.assert_not_awaited()
                else:
                    child = await service._initialize_scenario_async(**kwargs)
                    prepare.assert_awaited_once()
                    assert child._scenario_result_id
            results = await CentralMemory.get_memory_instance().get_scenario_results_async()
            assert len(results) == (0 if changed else 1)
            assert not target.prompt_sent
        finally:
            await service.shutdown_async()
