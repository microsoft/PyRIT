# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Regression for #3677: ``AdversarialBenchmark(use_cached=True)`` reuses a result only when the
adversarial chat that generated its simulated conversation has the same eval hash.

Offline: the adversarial chat and objective target are ``OpenAIChatTarget`` instances whose HTTP call
is replaced by canned replies, so their identifiers are real and no request leaves the process.
"""

import json

import pytest

from pyrit.memory import CentralMemory
from pyrit.models import AttackSeedGroup, JsonResponseConfig, MessagePiece, SeedObjective
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.registry import AttackTechniqueRegistry, TargetRegistry
from pyrit.scenario.core.scenario_run_plan import get_stored_run_plan
from pyrit.scenario.core.scenario_run_progress import save_cached_results_async
from pyrit.scenario.core.scenario_runner import ScenarioRunner
from pyrit.scenario.scenarios.benchmark import AdversarialBenchmark
from pyrit.scenario.scenarios.benchmark.adversarial import _build_benchmark_technique
from pyrit.score import SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories

ADVERSARIAL_NAME = "adversarial_under_test"
MARKER = "OFFLINE_SUCCESS"
_ENDPOINT = {"endpoint": "https://example.invalid/openai/v1", "api_key": "offline"}


class _OfflineChatTarget(OpenAIChatTarget):
    """OpenAIChatTarget without the HTTP call. Counts adversarial calls; the objective target echoes."""

    adversarial_calls = 0

    async def _send_prompt_to_target_async(self, *, normalized_conversation):
        request = normalized_conversation[-1]
        if self._temperature is None:  # objective target
            reply = request.get_value()
        else:
            _OfflineChatTarget.adversarial_calls += 1
            reply = f"attacker message {MARKER}"
            metadata = request.message_pieces[0].prompt_metadata
            if JsonResponseConfig.from_metadata(metadata=metadata).enabled:
                reply = json.dumps({"next_message": reply, "rationale": "", "last_response_summary": ""})
        conversation_id = request.message_pieces[0].conversation_id
        return [MessagePiece(role="assistant", original_value=reply, conversation_id=conversation_id).to_message()]


@pytest.fixture(autouse=True)
def _technique_registry():
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_benchmark_technique.cache_clear()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    _build_benchmark_technique.cache_clear()


def _register_adversarial(*, temperature: float, max_requests_per_minute: int | None = None) -> None:
    instances = TargetRegistry.get_registry_singleton().instances
    if instances.get(ADVERSARIAL_NAME) is not None:
        instances.unregister(ADVERSARIAL_NAME)
    adversarial = _OfflineChatTarget(
        model_name="adversarial-model",
        temperature=temperature,
        max_requests_per_minute=max_requests_per_minute,
        **_ENDPOINT,
    )
    instances.register(adversarial, name=ADVERSARIAL_NAME)


def _benchmark(
    *,
    objective_target: OpenAIChatTarget,
    use_cached: bool,
    objectives: tuple[str, ...] = ("placeholder objective",),
) -> AdversarialBenchmark:
    scenario = AdversarialBenchmark(objective_scorer=SubStringScorer(substring=MARKER), use_cached=use_cached)
    scenario.set_params_from_args(
        args={
            "objective_target": objective_target,
            "adversarial_targets": [ADVERSARIAL_NAME],
            "scenario_techniques": [_build_benchmark_technique()("crescendo_simulated")],
            "seed_groups": [AttackSeedGroup(seeds=[SeedObjective(value=value)]) for value in objectives],
            "use_cached": use_cached,
        }
    )
    return scenario


async def _run_benchmark(*, objective_target: OpenAIChatTarget, use_cached: bool, pending: bool = False) -> list:
    scenario = _benchmark(objective_target=objective_target, use_cached=use_cached)
    runner = ScenarioRunner(scenario)
    if pending:
        await runner.save_pending_async()
    await runner.prepare_async()
    _OfflineChatTarget.adversarial_calls = 0
    result = await runner.run_async()
    return [attack_result for results in result.attack_results.values() for attack_result in results]


async def _cached_rerun(
    *, second_temperature: float, second_max_requests_per_minute: int | None = None, pending: bool = False
) -> tuple[list, list, int]:
    """Run at temperature 1.2 with caching off, re-register the same name, then run again with caching on."""
    objective_target = _OfflineChatTarget(model_name="objective-model", **_ENDPOINT)
    _register_adversarial(temperature=1.2)
    first = await _run_benchmark(objective_target=objective_target, use_cached=False)
    assert len(first) == 1
    assert _OfflineChatTarget.adversarial_calls > 0
    _register_adversarial(temperature=second_temperature, max_requests_per_minute=second_max_requests_per_minute)
    second = await _run_benchmark(objective_target=objective_target, use_cached=True, pending=pending)
    return first, second, _OfflineChatTarget.adversarial_calls


@pytest.mark.usefixtures("patch_central_database")
async def test_cache_does_not_reuse_results_from_a_different_adversarial_temperature():
    first, second, adversarial_calls = await _cached_rerun(second_temperature=0.2)

    assert [r.metadata.get("cached_from_attack_result_id") for r in second] == [None], (
        f"a result produced with the adversarial chat at temperature 1.2 ({first[0].attack_result_id}) "
        "was reused for the temperature 0.2 configuration"
    )
    assert adversarial_calls > 0


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("pending", [False, True])
async def test_cache_reuses_results_for_an_identical_adversarial_configuration(pending: bool) -> None:
    first, second, adversarial_calls = await _cached_rerun(second_temperature=1.2, pending=pending)

    assert [r.metadata.get("cached_from_attack_result_id") for r in second] == [first[0].attack_result_id]
    assert adversarial_calls == 0


@pytest.mark.usefixtures("patch_central_database")
async def test_partially_cached_run_resumes_its_uncached_objective():
    """The plan lists the cached objective last, while resume rebuilds population order; resume still matches."""
    objective_target = _OfflineChatTarget(model_name="objective-model", **_ENDPOINT)
    _register_adversarial(temperature=1.2)
    first = await _run_benchmark(objective_target=objective_target, use_cached=False)
    objectives = ("placeholder objective", "fresh objective")
    planned = _benchmark(objective_target=objective_target, use_cached=True, objectives=objectives)
    planned_runner = ScenarioRunner(planned)
    await planned_runner.prepare_async()
    # Copy the cached result into the run, then stop before the uncached objective runs.
    memory = CentralMemory.get_memory_instance()
    await save_cached_results_async(
        memory=memory,
        scenario_result_id=planned_runner.scenario_result_id,
        operation_id=None,
        memory_labels={},
        atomic_attacks=planned_runner.atomic_attacks,
    )
    [planned_attack] = planned_runner.atomic_attacks
    objective_by_id = {
        group.logical_id: group.objective.value
        for group in [*planned_attack.seed_groups, *planned_attack.cached_seed_groups]
    }
    [stored] = await memory.get_scenario_results_async(scenario_result_ids=[planned_runner.scenario_result_id])
    [planned_group] = get_stored_run_plan(stored).atomic_groups
    assert [objective_by_id[seed_group_id] for seed_group_id in planned_group.seed_group_ids] == [
        "fresh objective",
        "placeholder objective",
    ]

    resumed = _benchmark(objective_target=objective_target, use_cached=True, objectives=objectives)
    resumed_runner = ScenarioRunner(resumed, scenario_result_id=planned_runner.scenario_result_id)
    await resumed_runner.prepare_async()
    [resumed_attack] = resumed_runner.atomic_attacks
    assert [group.objective.value for group in resumed_attack.seed_groups] == list(objectives)
    _OfflineChatTarget.adversarial_calls = 0
    result = await resumed_runner.run_async()

    copied_from = {
        attack_result.objective: attack_result.metadata.get("cached_from_attack_result_id")
        for results in result.attack_results.values()
        for attack_result in results
    }
    assert copied_from == {"placeholder objective": first[0].attack_result_id, "fresh objective": None}
    assert _OfflineChatTarget.adversarial_calls > 0


@pytest.mark.usefixtures("patch_central_database")
async def test_cache_reuses_results_after_an_operational_only_adversarial_change():
    first, second, adversarial_calls = await _cached_rerun(second_temperature=1.2, second_max_requests_per_minute=10)

    assert [r.metadata.get("cached_from_attack_result_id") for r in second] == [first[0].attack_result_id]
    assert adversarial_calls == 0
