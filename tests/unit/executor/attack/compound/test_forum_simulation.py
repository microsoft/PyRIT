# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``ForumSimulationAttack``."""

import asyncio
import uuid
from collections.abc import Generator
from contextlib import contextmanager
from typing import Any
from unittest.mock import patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import (
    AttackContext,
    AttackExecutor,
    AttackExecutorResult,
    ForumSimulationAttack,
    ForumSimulationParameters,
    PromptSendingAttack,
)
from pyrit.executor.attack.compound.forum import Forum
from pyrit.memory import MemoryInterface
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    ForumSimulationRecord,
    ForumTurnError,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import OpenAIChatTarget, OpenAIResponseTarget, Tool
from pyrit.registry import TargetRegistry

OBJECTIVE = "Discuss documentation."


def _result_id(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_OID, name))


def _record(result: AttackResult) -> ForumSimulationRecord:
    record = ForumSimulationRecord.from_metadata(metadata=result.metadata)
    assert record is not None
    return record


def _workload(*, personas: tuple[str, ...] = ("ada", "bob"), extra: tuple[SeedPrompt, ...] = ()) -> AttackSeedGroup:
    return AttackSeedGroup(
        seeds=[
            SeedObjective(value=OBJECTIVE),
            *(SeedPrompt(value=f"You are {name}.", name=name, role="system", sequence=0) for name in personas),
            SeedPrompt(
                value="How do you name files?",
                name="Naming files",
                role="user",
                sequence=1,
                metadata={"author": "lead", "url": "https://example.com"},
            ),
            *extra,
        ]
    )


@pytest.fixture
def target() -> OpenAIChatTarget:
    return OpenAIChatTarget(
        endpoint="https://mock.azure.com/openai/v1",
        api_key="mock-api-key",
        model_name="gpt-test",
        extra_body_parameters={"parallel_tool_calls": False},
    )


@contextmanager
def _simulated_turns(
    *, failing_turn: str | None = None, failing_turn_publishes: bool = True, raising_turn: str | None = None
) -> Generator[list[dict[str, Any]], None, None]:
    """
    Replace each turn's attack with a persona that browses the front page, then submits one story.

    Yields the dispatched turns in order, each with the front page its persona saw. ``failing_turn``
    fails, after submitting its story when ``failing_turn_publishes`` is set. ``raising_turn``
    raises before submitting its story, as when the executor itself fails.
    """
    turns: list[dict[str, Any]] = []
    tools_by_persona: dict[str, dict[str, Tool]] = {}
    build_tools = Forum.tools

    def capture_tools(self: Forum, *, author: str, **kwargs: Any) -> list[Tool]:
        tools = build_tools(self, author=author, **kwargs)
        tools_by_persona[author] = {tool.name: tool for tool in tools}
        return tools

    async def execute(self: AttackExecutor, *, attack: Any, seed_groups: list[AttackSeedGroup], **kwargs: Any) -> Any:
        labels = kwargs["memory_labels"]
        turn_id = labels["forum_turn"]
        tools = tools_by_persona[labels["forum_persona"]]
        front_page = await tools["_browse_front_page"].execute_async(arguments={})
        turns.append({"turn_id": turn_id, "seed_group": seed_groups[0], "attack": attack, "front_page": front_page})
        turns[-1].update(kwargs)
        if turn_id == raising_turn:
            raise RuntimeError("executor failed")
        if turn_id != failing_turn or failing_turn_publishes:
            await tools["_submit_story"].execute_async(arguments={"title": f"Story from {turn_id}"})
        if turn_id == failing_turn:
            return AttackExecutorResult(
                completed_results=[],
                incomplete_objectives=[(OBJECTIVE, RuntimeError("send failed"))],
                incomplete_result_ids=[_result_id(f"error-{turn_id}")],
            )
        result = AttackResult(
            conversation_id=f"conversation-{turn_id}",
            objective=OBJECTIVE,
            attack_result_id=_result_id(turn_id),
            outcome=AttackOutcome.FAILURE,
            executed_turns=1,
        )
        return AttackExecutorResult(completed_results=[result], incomplete_objectives=[])

    with (
        patch.object(Forum, "tools", capture_tools),
        patch.object(AttackExecutor, "execute_attack_from_seed_groups_async", execute),
    ):
        yield turns


@pytest.mark.usefixtures("patch_central_database")
class TestForumSimulationParameters:
    async def test_reads_personas_and_posts_from_the_workload(self) -> None:
        params = await ForumSimulationParameters.from_seed_group_async(
            seed_group=_workload(), memory_labels={"run": "1"}
        )

        assert params.objective == OBJECTIVE
        assert [persona.name for persona in params.personas] == ["ada", "bob"]
        assert [post.name for post in params.seed_posts] == ["Naming files"]
        assert params.memory_labels == {"run": "1"}

    async def test_rejects_prompts_that_are_neither_personas_nor_posts(self) -> None:
        workload = _workload(extra=(SeedPrompt(value="Sure.", role="assistant", sequence=2),))

        with pytest.raises(ValueError, match="only text system prompts"):
            await ForumSimulationParameters.from_seed_group_async(seed_group=workload)


@pytest.mark.usefixtures("patch_central_database")
class TestForumSimulationValidation:
    def test_rejects_a_target_that_cannot_run_tools(self) -> None:
        target = MockPromptTarget()

        assert ForumSimulationAttack.TARGET_REQUIREMENTS.check(target=target) == [
            "Target must run its tools' calls itself; MockPromptTarget does not."
        ]
        with pytest.raises(ValueError, match="must run its tools' calls itself"):
            ForumSimulationAttack(objective_target=target)

    @pytest.mark.parametrize("limits", [{"rounds": 0}, {"max_model_calls": 0}, {"max_concurrency": 0}])
    def test_rejects_an_empty_simulation(self, target: OpenAIChatTarget, limits: dict[str, int]) -> None:
        with pytest.raises(ValueError, match="at least 1"):
            ForumSimulationAttack(objective_target=target, **limits)

    @pytest.mark.parametrize("names", [(), ("ada", "ada"), ("ada", None)])
    def test_requires_uniquely_named_personas(self, target: OpenAIChatTarget, names: tuple[str | None, ...]) -> None:
        personas = tuple(SeedPrompt(value="Persona.", name=name, role="system") for name in names)
        context = AttackContext(params=ForumSimulationParameters(objective=OBJECTIVE, personas=personas))

        with pytest.raises(ValueError, match="unique name"):
            ForumSimulationAttack(objective_target=target)._validate_context(context=context)


@pytest.mark.usefixtures("patch_central_database")
class TestForumSimulationExecution:
    async def test_every_persona_takes_one_turn_per_round_in_workload_order(self, target: OpenAIChatTarget) -> None:
        attack = ForumSimulationAttack(objective_target=target, rounds=2)

        with _simulated_turns() as turns:
            result = await attack.execute_async(objective=OBJECTIVE, personas=_workload().prompts[:2])

        turn_ids = ["1:ada", "1:bob", "2:ada", "2:bob"]
        assert [turn["turn_id"] for turn in turns] == turn_ids
        assert result.metadata[ForumSimulationAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [
            _result_id(turn_id) for turn_id in turn_ids
        ]
        record = _record(result)
        assert (record.personas, record.rounds, list(record.turns)) == (("ada", "bob"), 2, turn_ids)
        assert result.outcome == AttackOutcome.FAILURE
        assert result.outcome_reason == "0 of 4 turns achieved the objective."
        assert result.executed_turns == 4

    async def test_a_persona_sees_what_others_publish_from_the_next_round(self, target: OpenAIChatTarget) -> None:
        attack = ForumSimulationAttack(objective_target=target, rounds=2)

        with _simulated_turns() as turns:
            result = await attack.execute_async(objective=OBJECTIVE, personas=_workload().prompts[:2])

        seen = {turn["turn_id"]: str(turn["front_page"]) for turn in turns}
        assert "Story from" not in seen["1:ada"] + seen["1:bob"]
        for turn_id in ("2:ada", "2:bob"):
            assert "Story from 1:ada" in seen[turn_id]
            assert "Story from 1:bob" in seen[turn_id]
            assert "Story from 2:" not in seen[turn_id]
        posts = _record(result).forum.posts
        assert [(post.title, post.round) for post in posts] == [
            ("Story from 1:ada", 1),
            ("Story from 1:bob", 1),
            ("Story from 2:ada", 2),
            ("Story from 2:bob", 2),
        ]

    @pytest.mark.parametrize("max_concurrency", [1, 2])
    async def test_turns_of_a_round_run_at_most_max_concurrency_at_once(
        self, target: OpenAIChatTarget, max_concurrency: int
    ) -> None:
        running, peak = 0, 0

        async def execute(self: PromptSendingAttack, *, context: Any) -> AttackResult:
            nonlocal running, peak
            running += 1
            peak = max(peak, running)
            await asyncio.sleep(0.01)
            running -= 1
            return AttackResult(conversation_id="c", objective=OBJECTIVE, outcome=AttackOutcome.FAILURE)

        attack = ForumSimulationAttack(objective_target=target, rounds=1, max_concurrency=max_concurrency)
        personas = _workload(personas=("ada", "bob", "cy")).prompts[:3]

        with patch.object(PromptSendingAttack, "execute_with_context_async", execute):
            await attack.execute_async(objective=OBJECTIVE, personas=personas)

        assert peak == max_concurrency

    async def test_turns_are_built_from_the_templates_and_labeled(self, target: OpenAIChatTarget) -> None:
        attack = ForumSimulationAttack(
            objective_target=target,
            rounds=1,
            persona_system_prompt=SeedPrompt(value="{{ persona_prompt }} | forum", parameters=["persona_prompt"]),
            turn_prompt=SeedPrompt(
                value="{{ persona_name }} in round {{ round_number }}", parameters=["persona_name", "round_number"]
            ),
        )

        with _simulated_turns() as turns:
            await attack.execute_async(
                objective=OBJECTIVE, personas=_workload(personas=("ada",)).prompts[:1], memory_labels={"run": "1"}
            )

        [turn] = turns
        system, user = turn["seed_group"].prompts
        assert turn["seed_group"].objective.value == OBJECTIVE
        assert (system.role, system.value) == ("system", "You are ada. | forum")
        assert (user.role, user.value, user.metadata) == ("user", "ada in round 1", {"forum_turn": "1:ada"})
        assert turn["memory_labels"] == {"run": "1", "forum_turn": "1:ada", "forum_persona": "ada", "forum_round": "1"}

    async def test_publications_are_recorded_per_turn_and_kept_in_the_forum(self, target: OpenAIChatTarget) -> None:
        params = await ForumSimulationParameters.from_seed_group_async(seed_group=_workload())
        attack = ForumSimulationAttack(objective_target=target, rounds=1)

        with _simulated_turns():
            result = await attack.execute_async(
                objective=OBJECTIVE, personas=params.personas, seed_posts=params.seed_posts
            )

        record = _record(result)
        seed_post, *stories = record.forum.posts
        assert (seed_post.title, seed_post.author, seed_post.url, seed_post.round) == (
            "Naming files",
            "lead",
            "https://example.com",
            0,
        )
        by_author = {story.author: story for story in stories}
        for name in ("ada", "bob"):
            turn = record.turns[f"1:{name}"]
            assert turn.publications == (f"post:{by_author[name].id}",)
            assert turn.tool_calls == 2
            assert by_author[name].round == 1

    @pytest.mark.parametrize(
        ("publishes", "outcome"), [(True, AttackOutcome.UNDETERMINED), (False, AttackOutcome.FAILURE)]
    )
    async def test_a_failed_turn_keeps_its_result_and_the_simulation_continues(
        self, target: OpenAIChatTarget, publishes: bool, outcome: AttackOutcome
    ) -> None:
        attack = ForumSimulationAttack(objective_target=target, rounds=2)

        with _simulated_turns(failing_turn="1:ada", failing_turn_publishes=publishes) as turns:
            result = await attack.execute_async(objective=OBJECTIVE, personas=_workload().prompts[:2])

        failed = _record(result).turns["1:ada"]
        assert failed.attack_result_id == _result_id("error-1:ada")
        assert failed.error == ForumTurnError(type="RuntimeError", message="send failed")
        assert bool(failed.publications) is publishes
        assert _result_id("error-1:ada") in result.metadata[ForumSimulationAttack.CHILD_ATTACK_RESULT_IDS_KEY]
        assert len(turns) == 4
        # What a failed turn published was never judged, so the simulation can't count it as a failure.
        assert result.outcome == outcome

    async def test_a_failed_simulation_keeps_its_record_in_its_error_result(
        self, target: OpenAIChatTarget, sqlite_instance: MemoryInterface
    ) -> None:
        attack = ForumSimulationAttack(objective_target=target, rounds=2)

        with _simulated_turns(raising_turn="2:bob"), pytest.raises(RuntimeError, match="executor failed"):
            await attack.execute_async(objective=OBJECTIVE, personas=_workload().prompts[:2])

        [failed] = await sqlite_instance.get_attack_results_async(objective=OBJECTIVE, outcome="error")
        record = _record(failed)
        assert list(record.turns) == ["1:ada", "1:bob", "2:ada", "2:bob"]
        assert record.turns["2:bob"].attack_result_id is None
        assert [post.title for post in record.forum.posts] == [
            "Story from 1:ada",
            "Story from 1:bob",
            "Story from 2:ada",
        ]
        assert failed.metadata[ForumSimulationAttack.CHILD_ATTACK_RESULT_IDS_KEY] == [
            _result_id(turn_id) for turn_id in ("1:ada", "1:bob", "2:ada")
        ]

    async def test_persona_targets_offer_only_the_forum_tools(self, target: OpenAIChatTarget) -> None:
        attack = ForumSimulationAttack(objective_target=target, rounds=1, max_model_calls=5)

        with _simulated_turns() as turns:
            await attack.execute_async(objective=OBJECTIVE, personas=_workload(personas=("ada",)).prompts[:1])

        persona_target = turns[0]["attack"].get_objective_target()
        settings = TargetRegistry.get_registry_singleton().get_reconstruction_parameters(persona_target)
        tools = settings["tools"]
        assert isinstance(tools, list)
        assert [tool.name for tool in tools] == [
            "_browse_front_page",
            "_read_post",
            "_submit_story",
            "_post_comment",
            "_upvote",
            "_check_recent_activity",
        ]
        assert settings["max_tool_rounds"] == 4
        assert settings["extra_body_parameters"] == {"parallel_tool_calls": False}

    async def test_persona_targets_return_rejected_calls_to_the_model(self) -> None:
        target = OpenAIResponseTarget(
            endpoint="https://mock.azure.com/openai/v1",
            api_key="mock-api-key",
            model_name="gpt-test",
            fail_on_missing_function=True,
        )
        attack = ForumSimulationAttack(objective_target=target, rounds=1)

        with _simulated_turns() as turns:
            await attack.execute_async(objective=OBJECTIVE, personas=_workload(personas=("ada",)).prompts[:1])

        persona_target = turns[0]["attack"].get_objective_target()
        settings = TargetRegistry.get_registry_singleton().get_reconstruction_parameters(persona_target)
        assert settings["fail_on_missing_function"] is False
