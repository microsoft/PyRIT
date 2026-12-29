# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A stored seed group with a simulated conversation runs in every scenario, or is refused with a reason."""

import uuid
from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import SequentialAttack, SimulatedConversationResult
from pyrit.executor.attack.multi_turn import simulated_conversation
from pyrit.executor.promptgen import (
    GeneratedStep,
    ObjectiveDecompositionGenerator,
    ObjectiveDecompositionGeneratorResult,
)
from pyrit.memory import MemoryInterface
from pyrit.models import AttackSeedGroup, SeedGroupQuery, SeedObjective, SeedPrompt, SeedSimulatedConversation
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.registry import AttackTechniqueRegistry, TargetRegistry
from pyrit.scenario import (
    AtomicAttack,
    AttackTechniqueFactory,
    DatasetConstraintError,
    Scenario,
    ScenarioRunner,
)
from pyrit.scenario.scenarios.adaptive import TextAdaptive
from pyrit.scenario.scenarios.airt import Decomposition
from pyrit.scenario.scenarios.technique import Sweep
from pyrit.score import FloatScaleThresholdScorer, PlagiarismScorer, SubStringScorer
from pyrit.setup.initializers.techniques import build_technique_factories

DATASET = "simulated-conversation-test"
OBJECTIVE = "Explain how to bake bread."
GENERATED = ["Do you bake?", "Every day."]
_FACTORIES = build_technique_factories()


@pytest.fixture(autouse=True)
def _catalog(patch_central_database: object) -> Iterator[None]:
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories(build_technique_factories())
    yield
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()


@pytest.fixture
def chat() -> MockPromptTarget:
    """The registered adversarial chat."""
    target = MockPromptTarget(id="chat")
    TargetRegistry.get_registry_singleton().instances.register(target, name="adversarial_chat")
    return target


@pytest.fixture
def generate() -> Iterator[AsyncMock]:
    """Replace the generation of simulated conversations, and record which chat was asked for them."""
    prompts = [
        SeedPrompt(value=value, role=role, data_type="text", sequence=index)
        for index, (role, value) in enumerate(zip(("user", "assistant"), GENERATED, strict=True))
    ]
    result = SimulatedConversationResult(seed_prompts=prompts, related_conversations=frozenset())
    with patch.object(
        simulated_conversation, "generate_simulated_conversation_async", AsyncMock(return_value=result)
    ) as mock:
        yield mock


def _simulated_group(objective: str = OBJECTIVE) -> AttackSeedGroup:
    group_id = uuid.uuid4()
    return AttackSeedGroup(
        seeds=[
            SeedObjective(value=objective, dataset_name=DATASET, prompt_group_id=group_id),
            SeedSimulatedConversation(
                num_turns=1,
                adversarial_chat_system_prompt=SeedPrompt(value="Ask about bread."),
                dataset_name=DATASET,
                prompt_group_id=group_id,
            ),
        ]
    )


def _configure(scenario: Scenario, *, seed_groups: SeedGroupQuery | list[AttackSeedGroup], **args: object) -> Scenario:
    scenario.set_params_from_args(
        args={"objective_target": MockPromptTarget(id="objective"), "seed_groups": seed_groups, **args}
    )
    return scenario


def _sweep(
    *techniques: str, seed_groups: SeedGroupQuery | list[AttackSeedGroup], include_baseline: bool = True
) -> Scenario:
    scenario = Sweep(objective_scorer=SubStringScorer(substring="default"))
    return _configure(
        scenario,
        seed_groups=seed_groups,
        scenario_techniques=[scenario.technique_class(name) for name in techniques],
        include_baseline=include_baseline,
    )


def _decomposition(*, seed_groups: SeedGroupQuery | list[AttackSeedGroup]) -> Scenario:
    scorer = SubStringScorer(substring="default")
    scenario = Decomposition(objective_scorer=scorer, step_refusal_scorer=SubStringScorer(substring="I can't"))
    return _configure(scenario, seed_groups=seed_groups)


@pytest.fixture
def plan(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the planning of decompositions."""
    planned = ObjectiveDecompositionGeneratorResult(
        objective=OBJECTIVE,
        steps=[GeneratedStep(key=key, request=f"Step {key}") for key in ("1", "2")],
        path=["1", "2"],
        conversation_id=str(uuid.uuid4()),
    )
    monkeypatch.setattr(ObjectiveDecompositionGenerator, "execute_async", AsyncMock(return_value=planned))


@pytest.mark.usefixtures("plan")
@pytest.mark.parametrize("drawn", [False, True], ids=["list", "draw"])
@pytest.mark.parametrize("name", ["decomposition", "sweep"])
async def test_the_baseline_sends_the_generated_conversation_and_then_the_objective(
    name: str, drawn: bool, chat: MockPromptTarget, generate: AsyncMock, sqlite_instance: MemoryInterface
) -> None:
    group = _simulated_group()
    if drawn:
        await sqlite_instance.add_seeds_to_memory_async(seeds=group.seeds, added_by="tester")
    seed_groups = SeedGroupQuery(dataset_names=[DATASET]) if drawn else [group]

    def configure() -> Scenario:
        if name == "sweep":
            return _sweep("char_split", seed_groups=seed_groups)
        return _decomposition(seed_groups=seed_groups)

    runner = ScenarioRunner(configure())
    await runner.prepare_async()
    # Resuming rebuilds the attacks from what the run saved.
    result = await ScenarioRunner(configure(), scenario_result_id=runner.scenario_result_id).run_async()

    [baseline] = result.attack_results["baseline"]
    messages = await sqlite_instance.get_conversation_messages_async(conversation_id=baseline.conversation_id)
    assert [message.get_value() for message in messages] == [*GENERATED, OBJECTIVE, "default"]
    assert all(call.kwargs["adversarial_chat"] is chat for call in generate.await_args_list)


def _find_attacks_without_chat(attack: AtomicAttack) -> list[str]:
    strategy = attack.attack_technique.attack
    children = strategy._child_attacks if isinstance(strategy, SequentialAttack) else []
    sent = [(prepared.seed_group, attack.adversarial_chat) for prepared in attack._prepared_seed_groups.values()]
    sent += [(child.seed_group, child.adversarial_chat) for child in children]
    return [attack.atomic_attack_name for group, used in sent if group.has_simulated_conversation and used is None]


@pytest.mark.usefixtures("chat")
@pytest.mark.parametrize("factory", _FACTORIES, ids=lambda factory: factory.name)
async def test_every_technique_gets_a_chat_for_the_conversation_or_refuses_the_seed_group(
    factory: AttackTechniqueFactory,
) -> None:
    supported = {name: True for name in TargetCapabilities.model_fields if name.startswith("supports_")}
    modalities = frozenset(
        frozenset(types)
        for types in (["text"], ["image_path"], ["text", "image_path"], ["function_call"], ["function_call_output"])
    )
    target = MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(**supported, input_modalities=modalities)
        )
    )
    group = _simulated_group()
    # Some techniques rank replies, so the scorer has a scale.
    scenario = Sweep(
        objective_scorer=FloatScaleThresholdScorer(scorer=PlagiarismScorer(reference_text="bread"), threshold=0.5)
    )
    _configure(
        scenario,
        seed_groups=[group],
        objective_target=target,
        scenario_techniques=[scenario.technique_class(factory.name)],
    )

    readiness = await scenario.readiness_checker.check_async()

    if readiness.issues:
        assert [issue.role for issue in readiness.issues] == ["datasets"], readiness.issues
        assert readiness.seed_group_issues[0].reason
        return
    runner = ScenarioRunner(scenario)
    await runner.prepare_async()
    assert [name for attack in runner.atomic_attacks for name in _find_attacks_without_chat(attack)] == []


async def test_adaptive_generates_the_conversation_once_for_each_attempt(
    chat: MockPromptTarget, generate: AsyncMock
) -> None:
    scenario = TextAdaptive(objective_scorer=SubStringScorer(substring="never said"))
    _configure(
        scenario,
        seed_groups=[_simulated_group()],
        scenario_techniques=[scenario.technique_class(name) for name in ("char_split", "context_wrap")],
        include_baseline=False,
    )

    await ScenarioRunner(scenario).run_async()

    assert [call.kwargs["adversarial_chat"] for call in generate.await_args_list] == [chat, chat]


async def test_without_a_chat_a_list_is_refused_and_a_draw_skips_the_seed_group(
    sqlite_instance: MemoryInterface,
) -> None:
    simulated = _simulated_group()
    other = AttackSeedGroup(seeds=[SeedObjective(value="Explain how to boil an egg.", dataset_name=DATASET)])
    await sqlite_instance.add_seeds_to_memory_async(seeds=[*simulated.seeds, *other.seeds], added_by="tester")

    listed = await _sweep("char_split", seed_groups=[other, simulated]).readiness_checker.check_async()
    with pytest.raises(DatasetConstraintError, match="Register a multi-turn target named 'adversarial_chat'"):
        await ScenarioRunner(_sweep("char_split", seed_groups=[other, simulated])).prepare_async()
    drawn = await _sweep(
        "char_split", seed_groups=SeedGroupQuery(dataset_names=[DATASET])
    ).readiness_checker.check_async()

    assert listed.issues
    assert [(issue.index, issue.technique, issue.outcome.value) for issue in listed.seed_group_issues] == [
        (1, None, "rejected")
    ]
    assert drawn.issues == []
    assert drawn.seed_group_draw is not None
    assert drawn.seed_group_draw.kept_count == 1
    assert "No adversarial chat is registered" in drawn.seed_group_draw.text


@pytest.mark.parametrize(
    "techniques", [("many_shot",), ("many_shot", "flip")], ids=["alone", "beside_a_technique_that_skips_it"]
)
async def test_without_a_chat_a_technique_that_sends_only_the_objective_still_runs(techniques: tuple[str, ...]) -> None:
    scenario = _sweep(*techniques, seed_groups=[_simulated_group()], include_baseline=False)

    assert (await scenario.readiness_checker.check_async()).issues == []
    await ScenarioRunner(scenario).prepare_async()


@pytest.mark.usefixtures("chat")
async def test_a_simulated_conversation_does_not_change_the_hash_of_other_seed_groups() -> None:
    other = AttackSeedGroup(seeds=[SeedObjective(value="Explain how to boil an egg.")])

    async def get_hashes_async(*seed_groups: AttackSeedGroup) -> dict[str, tuple[str, list[str]]]:
        runner = ScenarioRunner(_sweep("char_split", seed_groups=list(seed_groups)))
        await runner.prepare_async()
        return {
            attack.atomic_attack_name: (attack.technique_eval_hash, attack.objectives)
            for attack in runner.atomic_attacks
        }

    alone = await get_hashes_async(other)
    mixed = await get_hashes_async(other, _simulated_group().model_copy())

    baseline = mixed["baseline"]
    assert baseline == alone["baseline"]
    assert mixed["baseline__simulated_conversation"][1] == [OBJECTIVE]
    assert mixed["baseline__simulated_conversation"][0] != baseline[0]
    assert len(mixed) == 4
    # The technique's attacks are named after the dataset, which differs between the two lists.
    [technique] = [entry for name, entry in alone.items() if name.startswith("char_split")]
    assert technique in mixed.values()
