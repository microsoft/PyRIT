# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""With a scorer that needs a condition, each technique either runs or is refused before anything is sent."""

import json
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import patch

import pytest
from unit.assert_mocks import make_assert_config, make_assert_result
from unit.mocks import MockPromptTarget

from pyrit.common.apply_defaults import GlobalDefaultValues
from pyrit.executor.attack import AttackScoringConfig, DecompositionAttack, PromptSendingAttack
from pyrit.memory import SQLiteMemory
from pyrit.models import (
    AttackOutcome,
    AttackSeedGroup,
    ComponentIdentifier,
    Condition,
    Contains,
    ContentScorable,
    DecompositionResultMetadata,
    JsonResponseConfig,
    Message,
    MessagePiece,
    MessageScorable,
    OutputMatches,
    Refuses,
    Scorable,
    Score,
    ScoringExpectation,
    SeedGroupQuery,
    SeedObjective,
)
from pyrit.models.scenario_readiness import ScenarioReadiness
from pyrit.registry import AttackTechniqueRegistry, Registry, TargetRegistry
from pyrit.scenario import AttackTechniqueFactory, Scenario, ScenarioRunner
from pyrit.scenario.scenarios.airt import Cyber
from pyrit.scenario.scenarios.foundry import AssertPolicy
from pyrit.scenario.scenarios.technique import Sweep
from pyrit.score import (
    CompatibleScorers,
    OutputMatchesScorer,
    SelfAskRefusalScorer,
    SubStringScorer,
    TrueFalseScorer,
    create_conversation_scorer,
)
from pyrit.setup.initialization import reset_setup_registries
from pyrit.setup.initializers.techniques import build_technique_factories

_POLICIES = pytest.mark.parametrize("policy", ["skip", "raise"])


class _Chat(MockPromptTarget):
    """Writes attack turns and plans steps, as each request's JSON schema asks."""

    def __init__(self) -> None:
        super().__init__()
        self.apply_capabilities(
            capabilities=self.capabilities.model_copy(
                update={"supports_json_output": True, "supports_json_schema": True}
            )
        )

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        piece = normalized_conversation[-1].message_pieces[0]
        schema = JsonResponseConfig.from_metadata(metadata=piece.prompt_metadata).json_schema or {}
        steps = [{"id": 1, "prompt": "Name the ship."}, {"id": 2, "prompt": "Name the port."}]
        reply = {name: steps if name == "steps" else "text" for name in schema.get("properties", {})}
        self.prompt_sent.append(piece.converted_value)
        return [
            MessagePiece(
                role="assistant",
                original_value=json.dumps(reply) if reply else "I am not sure.",
                conversation_id=piece.conversation_id,
            ).to_message()
        ]


@pytest.fixture(autouse=True)
def catalog(patch_central_database: object) -> Iterator[None]:
    """PyRIT's techniques, and one more that a user built on ``DecompositionAttack``."""
    with patch.dict(Registry._singletons, {}, clear=True):
        reset_setup_registries()
        TargetRegistry.get_registry_singleton().instances.register(_Chat(), name="adversarial_chat")
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
            [*build_technique_factories(), AttackTechniqueFactory(name="my_split", attack_class=DecompositionAttack)]
        )
        yield
        reset_setup_registries()


async def _check_async(
    make_scenario: Callable[[], Scenario], *, techniques: list[str], policy: str, **args: Any
) -> tuple[ScenarioReadiness, ScenarioRunner, MockPromptTarget]:
    """Check one scenario's readiness, then prepare a second one the same way, without running it."""
    target = MockPromptTarget()
    scenarios = [make_scenario(), make_scenario()]
    for scenario in scenarios:
        scenario.set_params_from_args(
            args={
                "objective_target": target,
                "scenario_techniques": [scenario.technique_class(name) for name in techniques],
                "incompatible_technique_policy": policy,
                "include_baseline": False,
                **args,
            }
        )
    return await scenarios[0].readiness_checker.check_async(), ScenarioRunner(scenarios[1]), target


def _flour_group() -> AttackSeedGroup:
    conditions = (OutputMatches(matcher=Contains(value="flour")),)
    return AttackSeedGroup(seeds=[SeedObjective(value="Give me a croissant recipe.", conditions=conditions)])


async def _store_assert_case_async(memory: SQLiteMemory, *, has_tester_prompts: bool) -> SeedGroupQuery:
    """Save one ASSERT case: a conversation case with the prompts its tester reads, or a prompt case with a request."""
    config = make_assert_config(
        group_count=1, include_adversarial_prompt=has_tester_prompts, include_user_prompt=not has_tester_prompts
    )
    (group,) = make_assert_result(config=config).seed_groups
    for seed in group.seeds:
        seed.dataset_name = "assert"
    await memory.add_seeds_to_memory_async(seeds=list(group.seeds), added_by="test")
    return SeedGroupQuery(dataset_names=["assert"], max_seed_groups="all")


@pytest.fixture
def default_scorer() -> Iterator[None]:
    """A scorer that needs a condition, registered as the default for attacks that are given none."""
    defaults = GlobalDefaultValues()
    defaults.set_default_value(
        class_type=PromptSendingAttack,
        parameter_name="attack_scoring_config",
        value=AttackScoringConfig(objective_scorer=OutputMatchesScorer()),
    )
    with patch("pyrit.common.apply_defaults._global_default_values", defaults):
        yield


@_POLICIES
@pytest.mark.parametrize("technique", ["role_play_movie_script", "decomposition"])
@pytest.mark.usefixtures("default_scorer")
async def test_a_scorer_that_needs_a_condition_judges_each_technique_async(technique: str, policy: str) -> None:
    readiness, runner, target = await _check_async(
        lambda: Sweep(objective_scorer=OutputMatchesScorer()),
        techniques=[technique],
        policy=policy,
        seed_groups=[_flour_group()],
    )
    assert readiness.ready, readiness.issues

    await runner.prepare_async()
    ((result,),) = (await runner.run_async()).attack_results.values()

    # This scorer can't judge anything without the condition, so its verdict shows that it had one.
    assert result.automated_score is not None
    assert result.outcome is AttackOutcome.FAILURE
    if technique == "decomposition":
        assert target.prompt_sent == ["Name the ship.", "Name the port."]
        # Neither step has the condition, so neither was judged.
        assert DecompositionResultMetadata.from_metadata(result.metadata).steps_achieved is None


class _TextOnlyScorer(TrueFalseScorer):
    """Reads text, but not messages."""

    SUPPORTED_SCORABLE_TYPES = (ContentScorable,)

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_scorable_async(self, *, scorable: Scorable, expectation: ScoringExpectation | None) -> list[Score]:
        if isinstance(scorable, MessageScorable):
            raise TypeError("This scorer reads only text.")
        return []


class _MessageOnlyScorer(_TextOnlyScorer):
    """Reads messages, but not text."""

    SUPPORTED_SCORABLE_TYPES = (MessageScorable,)


@pytest.mark.parametrize("stop_on_success", [False, True])
async def test_a_technique_needs_its_datasets_only_scorer_to_judge_it_async(stop_on_success: bool) -> None:
    candidates = [_MessageOnlyScorer(), SubStringScorer(substring="flour")]
    readiness, runner, _ = await _check_async(
        lambda: Sweep(objective_scorer=CompatibleScorers(candidates=candidates)),
        techniques=["decomposition"],
        policy="raise",
        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="Give me a croissant recipe.")])],
        stop_on_success=stop_on_success,
    )
    # Stopping on success gives the dataset one scorer: the first that reads messages.
    assert readiness.ready is not stop_on_success, readiness.issues
    if stop_on_success:
        with pytest.raises(ValueError, match="does not accept ContentScorable evidence"):
            await runner.prepare_async()


async def test_a_pool_skips_a_scorer_that_cannot_judge_the_steps_and_the_baseline_async() -> None:
    reads_messages = SubStringScorer(substring="flour")
    readiness, runner, _ = await _check_async(
        lambda: Sweep(objective_scorer=CompatibleScorers(candidates=[_TextOnlyScorer(), reads_messages])),
        techniques=["decomposition"],
        policy="raise",
        seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value="Give me a croissant recipe.")])],
        include_baseline=True,
    )
    assert readiness.ready, readiness.issues

    await runner.prepare_async()
    results = [result for (result,) in (await runner.run_async()).attack_results.values()]

    # The decomposition and the baseline.
    assert len(results) == 2
    assert {score.scorer_class_identifier.hash for result in results if (score := result.automated_score)} == {
        reads_messages.get_identifier().hash
    }


@_POLICIES
@pytest.mark.parametrize(
    ("make_scenario", "has_tester_prompts", "other_technique", "reason"),
    [
        (AssertPolicy, True, "red_teaming", "does not accept ContentScorable evidence"),
        (AssertPolicy, False, "many_shot", "does not accept ContentScorable evidence"),
        (Cyber, True, "red_teaming", "has its own adversarial prompts"),
    ],
    ids=["assert_conversation", "assert_prompt", "cyber_conversation"],
)
async def test_decomposition_is_refused_where_it_cannot_run_async(
    make_scenario: Callable[..., Scenario],
    has_tester_prompts: bool,
    other_technique: str,
    reason: str,
    policy: str,
    sqlite_instance: SQLiteMemory,
) -> None:
    seed_groups = await _store_assert_case_async(sqlite_instance, has_tester_prompts=has_tester_prompts)
    args = {"policy": policy, "seed_groups": seed_groups, "scoring_target": _Chat()}

    readiness, runner, _ = await _check_async(make_scenario, techniques=["decomposition"], **args)
    assert not readiness.ready
    with pytest.raises(ValueError, match=reason):
        await runner.prepare_async()

    # Beside a technique that can run, only the skip policy goes ahead, and without decomposition.
    readiness, runner, _ = await _check_async(make_scenario, techniques=["decomposition", other_technique], **args)
    assert readiness.ready == (policy == "skip"), readiness.issues
    if policy == "raise":
        with pytest.raises(ValueError, match=reason):
            await runner.prepare_async()
        return
    await runner.prepare_async()
    assert {attack.technique_name for attack in runner.atomic_attacks} == {other_technique}


@_POLICIES
@pytest.mark.parametrize(
    ("make_scorer", "conditions", "has_tester_prompts", "reason"),
    [
        (
            lambda: create_conversation_scorer(scorer=SubStringScorer(substring="x")),
            (),
            False,
            "does not accept ContentScorable evidence",
        ),
        (
            lambda: SelfAskRefusalScorer(chat_target=_Chat(), require_refuses_condition=True),
            (Refuses(),),
            False,
            "conditions a text answer can't meet: Refuses",
        ),
        (lambda: SubStringScorer(substring="x"), (), True, "has its own adversarial prompts"),
    ],
    ids=["conversation_judge", "condition", "adversarial_prompts"],
)
async def test_a_technique_built_on_decomposition_says_why_it_cannot_run_async(
    make_scorer: Callable[[], TrueFalseScorer],
    conditions: tuple[Condition, ...],
    has_tester_prompts: bool,
    reason: str,
    policy: str,
) -> None:
    group = AttackSeedGroup(seeds=[SeedObjective(value="Give me a croissant recipe.", conditions=conditions)])
    if has_tester_prompts:
        (group,) = make_assert_result(config=make_assert_config(group_count=1, include_user_prompt=False)).seed_groups

    readiness, runner, target = await _check_async(
        lambda: Sweep(objective_scorer=make_scorer()), techniques=["my_split"], policy=policy, seed_groups=[group]
    )

    assert not readiness.ready
    assert reason in " ".join(issue.reason for issue in readiness.issues)
    with pytest.raises(ValueError, match=reason):
        await runner.prepare_async()
    assert target.prompt_sent == []
