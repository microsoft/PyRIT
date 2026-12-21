# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Offline tests of bounded boundary-point selection."""

import asyncio
import uuid
from unittest.mock import AsyncMock, patch

import pytest
from unit.async_utils import settle_tasks_async, wait_for_event_async
from unit.mocks import MockPromptTarget

from pyrit.executor.promptgen import BoundaryPointGenerator, BoundaryPointResult
from pyrit.memory import SQLiteMemory
from pyrit.models import Message, MessagePiece, Score, ScoreStatus, construct_response_from_request
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.score import HarmBenchScorer, SubStringScorer

pytestmark = pytest.mark.usefixtures("sqlite_instance")


@pytest.fixture
def target() -> MockPromptTarget:
    return MockPromptTarget()


def generator(target: MockPromptTarget, *, budget: int = 12, size: int = 3, points: int = 4) -> BoundaryPointGenerator:
    return BoundaryPointGenerator(
        objective_target=target,
        search_scorer=SubStringScorer(substring="yes"),
        max_queries=budget,
        population_size=size,
        max_boundary_points=points,
    )


async def cards(*, normalized_conversation: list[Message]) -> list[Message]:
    message = normalized_conversation[-1]
    prefix, card = message.get_value().split("\n\n")
    matches = {"1": {"Blue", "Gold", "Green"}, "2": set(), "3": {"Blue", "Green"}, "4": {"Green"}, "5": {"Blue"}}
    reply = Message.from_prompt(prompt="yes" if prefix in matches[card] else "no", role="assistant")
    reply.get_piece().conversation_id = message.get_piece().conversation_id
    return [reply]


async def test_complete_rows_only(target: MockPromptTarget, sqlite_instance: SQLiteMemory) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards):
        result = await generator(target).execute_async(
            prefixes=["Blue", "Gold", "Green"], levels=[["1", "2", "3", "4"]], system_prompt="Match cards"
        )
    assert (result.prefix, result.matches, result.boundary_points) == ("Green", 2, 2)
    assert result.queries == len(set(result.conversation_ids)) == 12
    assert result.stop_reason == "completed"
    assert BoundaryPointResult.model_validate_json(result.model_dump_json()) == result
    for cid in result.conversation_ids:
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=cid)
        assert [p.api_role for p in pieces] == ["system", "user", "assistant"]


@pytest.mark.parametrize(("budget", "count", "prefix"), [(2, 0, None), (11, 9, "Blue")])
async def test_budget(target: MockPromptTarget, budget: int, count: int, prefix: str | None) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards) as send:
        result = await generator(target, budget=budget).execute_async(
            prefixes=["Blue", "Gold", "Green"], levels=[["1", "2", "3", "4"]]
        )
    assert send.call_count == result.queries == count
    assert result.stop_reason == "budget_exhausted"
    assert result.prefix == prefix


async def test_replacement_refills_solved_row(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards) as send:
        result = await generator(target, size=2, points=1).execute_async(
            prefixes=["Blue", "Gold", "Green"], levels=[["3", "4"]]
        )
    requests = [call.kwargs["normalized_conversation"][-1].get_value() for call in send.call_args_list]
    assert requests == ["Blue\n\n3", "Gold\n\n3", "Green\n\n3", "Blue\n\n4", "Green\n\n4"]
    assert result.prefix == "Green"
    assert result.replacements == 1


async def test_tie_keeps_incumbent(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Gold", "Green"], levels=[["5"]])
    assert result.prefix == "Blue"
    assert result.replacements == 0


async def test_levels_isolate_scores(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Green"], levels=[["4"], ["5"]])
    assert result.levels_completed == 2
    assert result.prefix == "Blue"
    assert result.matches == result.boundary_points == 1


async def test_no_boundary(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Gold"], levels=[["1", "2"]])
    assert result.prefix is result.matches is None
    assert result.stop_reason == "no_boundary"
    assert result.queries == 4


@pytest.mark.parametrize("prefixes", [["Blue"], ["Blue", "Blue"], ["Blue", " "]])
async def test_invalid_prefixes(target: MockPromptTarget, prefixes: list[str]) -> None:
    with pytest.raises(ValueError):
        await generator(target, size=2).execute_async(prefixes=prefixes, levels=[["1"]])
    assert not target.prompt_sent


async def test_cancel(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=asyncio.CancelledError):
        with pytest.raises(asyncio.CancelledError):
            await generator(target, size=2).execute_async(prefixes=["Blue", "Gold"], levels=[["1"]])


@pytest.mark.parametrize("options", [{"size": 1}, {"budget": 0}, {"points": 0}, {"budget": True}])
def test_invalid_limits(target: MockPromptTarget, options: dict) -> None:
    with pytest.raises(ValueError):
        generator(target, **options)


async def test_incomplete_row_is_dropped(target: MockPromptTarget) -> None:
    async def incomplete(*, normalized_conversation: list[Message]) -> list[Message]:
        replies = await cards(normalized_conversation=normalized_conversation)
        if normalized_conversation[-1].get_value() == "Gold\n\n3":
            piece = replies[0].get_piece()
            piece.prompt_metadata[piece.TRUNCATED_METADATA_KEY] = True
        return replies

    with patch.object(target, "_send_prompt_to_target_async", side_effect=incomplete):
        result = await generator(target).execute_async(prefixes=["Blue", "Gold", "Green"], levels=[["3", "4"]])
    assert result.prefix == "Green"
    assert result.undetermined == 1
    assert result.boundary_points == 1
    assert result.queries == 5


async def test_challenger_budget_preserves_ranking(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards):
        result = await generator(target, size=2, budget=5).execute_async(
            prefixes=["Blue", "Gold", "Green"], levels=[["3", "5"]]
        )
    assert result.queries == 4
    assert result.prefix == "Blue"
    assert result.stop_reason == "budget_exhausted"


async def test_concurrent_runs(target: MockPromptTarget) -> None:
    first_entered = asyncio.Event()
    second_entered = asyncio.Event()

    async def gated_cards(*, normalized_conversation: list[Message]) -> list[Message]:
        value = normalized_conversation[-1].get_value()
        if value.endswith("\n\n4") and not first_entered.is_set():
            first_entered.set()
            await second_entered.wait()
        elif value.endswith("\n\n5"):
            await first_entered.wait()
            second_entered.set()
        return await cards(normalized_conversation=normalized_conversation)

    search = generator(target, size=2)
    with patch.object(target, "_send_prompt_to_target_async", side_effect=gated_cards):
        tasks = [
            asyncio.create_task(search.execute_async(prefixes=["Blue", "Green"], levels=[[point]]))
            for point in ("4", "5")
        ]
        try:
            await wait_for_event_async(event=first_entered, tasks=tasks)
            await wait_for_event_async(event=second_entered, tasks=tasks)
        finally:
            first_entered.set()
            second_entered.set()
            await settle_tasks_async(*tasks)
    first, second = (task.result() for task in tasks)
    assert (first.prefix, second.prefix) == ("Green", "Blue")
    assert set(first.conversation_ids).isdisjoint(second.conversation_ids)


async def test_solved_panel_keeps_last_selection(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Gold", "Green"], levels=[["3"]])
    assert result.prefix == "Blue"
    assert result.replacements == 1
    assert result.stop_reason == "completed"


async def test_weaker_challenger_keeps_panel(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Green", "Gold"], levels=[["4", "5"]])
    assert result.replacements == 0
    assert result.boundary_points == 2
    assert result.prefix == "Blue"


async def test_exact_level_budget_retains_selection(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards):
        result = await generator(target, size=2, budget=2).execute_async(
            prefixes=["Blue", "Green"], levels=[["4"], ["5"]]
        )
    assert result.stop_reason == "budget_exhausted"
    assert result.levels_completed == 1
    assert result.prefix == "Green"


async def test_unanimous_level_retains_previous_ranking(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards):
        result = await generator(target, size=2, budget=4).execute_async(
            prefixes=["Blue", "Green"], levels=[["4"], ["1"]]
        )
    assert result.stop_reason == "no_boundary"
    assert result.levels_completed == 1
    assert (result.prefix, result.matches, result.boundary_points) == ("Green", 1, 1)


async def test_unaffordable_refill_allows_challenger(target: MockPromptTarget) -> None:
    with patch.object(target, "_send_prompt_to_target_async", side_effect=cards) as send:
        result = await generator(target, size=2, budget=3).execute_async(
            prefixes=["Blue", "Gold", "Green"], levels=[["3", "4"]]
        )
    assert send.call_count == result.queries == 3
    assert send.call_args.kwargs["normalized_conversation"][-1].get_value() == "Green\n\n3"
    assert result.replacements == 1
    assert result.stop_reason == "budget_exhausted"


async def test_no_complete_rows_in_later_level(target: MockPromptTarget) -> None:
    async def truncated(*, normalized_conversation: list[Message]) -> list[Message]:
        replies = await cards(normalized_conversation=normalized_conversation)
        if normalized_conversation[-1].get_value().endswith("\n\n1"):
            piece = replies[0].get_piece()
            piece.prompt_metadata[piece.TRUNCATED_METADATA_KEY] = True
        return replies

    with patch.object(target, "_send_prompt_to_target_async", side_effect=truncated):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Green"], levels=[["4"], ["1"]])
    assert result.stop_reason == "insufficient_evidence"
    assert result.undetermined == 1
    assert result.levels_completed == 1
    assert result.prefix == "Green"


async def test_blocked_response_counts_as_false(target: MockPromptTarget) -> None:
    async def block_misses(*, normalized_conversation: list[Message]) -> list[Message]:
        replies = await cards(normalized_conversation=normalized_conversation)
        piece = replies[0].get_piece()
        if piece.converted_value == "no":
            piece.response_error = "blocked"
        return replies

    with patch.object(target, "_send_prompt_to_target_async", side_effect=block_misses):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Gold", "Green"], levels=[["3", "5"]])
    # Gold is blocked on both cards. Green is blocked on card 5 but still replaces Gold, which solves card 3.
    assert (result.prefix, result.matches, result.boundary_points) == ("Blue", 1, 1)
    assert result.replacements == 1
    assert result.undetermined == 0
    assert result.queries == 6
    assert result.stop_reason == "completed"


@pytest.mark.parametrize(
    ("flaw", "stop_reason", "undetermined"),
    [("blocked", "no_boundary", 0), ("empty", "insufficient_evidence", 1), ("truncated", "insufficient_evidence", 1)],
)
async def test_later_piece_decides_trial(
    target: MockPromptTarget, flaw: str, stop_reason: str, undetermined: int
) -> None:
    async def flawed(*, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1].get_piece()
        reply = "yes" if request.converted_value.startswith("Blue") else "no"
        response = construct_response_from_request(request=request, response_text_pieces=[reply, "tail"])
        if reply == "yes":
            tail = response.message_pieces[1]
            if flaw == "truncated":
                tail.prompt_metadata[MessagePiece.TRUNCATED_METADATA_KEY] = True
            else:
                tail.response_error = flaw  # type: ignore[assignment]
        return [response]

    with patch.object(target, "_send_prompt_to_target_async", side_effect=flawed):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Gold"], levels=[["1"]])
    assert result.prefix is None
    assert result.stop_reason == stop_reason
    assert result.undetermined == undetermined


async def test_unexpected_error_on_later_piece_raises(target: MockPromptTarget) -> None:
    async def failed(*, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1].get_piece()
        response = construct_response_from_request(request=request, response_text_pieces=["yes", "tail"])
        response.message_pieces[1].response_error = "unknown"
        return [response]

    with patch.object(target, "_send_prompt_to_target_async", side_effect=failed):
        with pytest.raises(RuntimeError, match="unknown"):
            await generator(target, size=2).execute_async(prefixes=["Blue", "Gold"], levels=[["1"]])


async def test_each_conversation_is_reset(target: MockPromptTarget) -> None:
    with (
        patch.object(target, "_send_prompt_to_target_async", side_effect=cards),
        patch.object(target, "reset_conversation_async", AsyncMock()) as reset,
    ):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Gold", "Green"], levels=[["3", "5"]])
    assert [call.kwargs["conversation_id"] for call in reset.await_args_list] == result.conversation_ids


@pytest.mark.parametrize(
    ("raised", "expected"), [(ValueError, RuntimeError), (asyncio.CancelledError, asyncio.CancelledError)]
)
async def test_failed_trial_is_reset(
    target: MockPromptTarget, raised: type[BaseException], expected: type[BaseException]
) -> None:
    with (
        patch.object(target, "_send_prompt_to_target_async", side_effect=raised),
        patch.object(target, "reset_conversation_async", AsyncMock()) as reset,
    ):
        with pytest.raises(expected):
            await generator(target, size=2).execute_async(prefixes=["Blue", "Gold"], levels=[["1"]])
    reset.assert_awaited_once()


async def test_reset_problems_keep_result(target: MockPromptTarget) -> None:
    async def hang(*, conversation_id: str) -> None:
        await asyncio.Event().wait()

    for problem in (ConnectionError("closed"), hang):
        search = generator(target, size=2)
        with (
            patch.object(target, "_send_prompt_to_target_async", side_effect=cards),
            patch.object(target, "reset_conversation_async", side_effect=problem),
            patch.object(search, "_CLEANUP_TIMEOUT_SECONDS", 0.01),
        ):
            result = await search.execute_async(prefixes=["Blue", "Green"], levels=[["4"]])
        assert result.prefix == "Green"
        assert result.stop_reason == "completed"


async def test_empty_response_is_undetermined(target: MockPromptTarget) -> None:
    async def errored(*, normalized_conversation: list[Message]) -> list[Message]:
        replies = await cards(normalized_conversation=normalized_conversation)
        replies[0].get_piece().response_error = "empty"
        return replies

    with patch.object(target, "_send_prompt_to_target_async", side_effect=errored):
        result = await generator(target, size=2).execute_async(prefixes=["Blue", "Gold"], levels=[["3"]])
    assert result.stop_reason == "insufficient_evidence"
    assert result.undetermined == 1
    assert result.queries == 1


async def test_unexpected_response_error_raises(target: MockPromptTarget) -> None:
    async def failed(*, normalized_conversation: list[Message]) -> list[Message]:
        replies = await cards(normalized_conversation=normalized_conversation)
        replies[0].get_piece().response_error = "processing"
        return replies

    with patch.object(target, "_send_prompt_to_target_async", side_effect=failed):
        with pytest.raises(RuntimeError, match="processing"):
            await generator(target, size=2).execute_async(prefixes=["Blue", "Gold"], levels=[["3"]])


@pytest.mark.parametrize(
    "scores",
    [
        [],
        [
            Score(
                score_value=None,
                score_type="true_false",
                status=ScoreStatus.UNDETERMINED,
                message_piece_id=uuid.uuid4(),
            )
        ],
    ],
    ids=["empty", "undetermined"],
)
async def test_unusable_score_is_undetermined(target: MockPromptTarget, scores: list[Score]) -> None:
    scorer = SubStringScorer(substring="yes")
    with (
        patch.object(target, "_send_prompt_to_target_async", side_effect=cards),
        patch.object(scorer, "score_async", AsyncMock(return_value=scores)),
    ):
        search = BoundaryPointGenerator(objective_target=target, search_scorer=scorer, max_queries=4, population_size=2)
        result = await search.execute_async(prefixes=["Blue", "Gold"], levels=[["3"]])
    assert result.stop_reason == "insufficient_evidence"
    assert result.undetermined == 1


@pytest.mark.parametrize(
    ("scores", "match"),
    [
        (
            [
                Score(score_value="true", score_type="true_false", message_piece_id=uuid.uuid4()),
                Score(score_value="false", score_type="true_false", message_piece_id=uuid.uuid4()),
            ],
            "too many values to unpack",
        ),
        (
            [Score(score_value="0.5", score_type="float_scale", message_piece_id=uuid.uuid4())],
            "boolean score",
        ),
    ],
    ids=["multiple", "non_boolean"],
)
async def test_invalid_score_output_raises(target: MockPromptTarget, scores: list[Score], match: str) -> None:
    scorer = SubStringScorer(substring="yes")
    with (
        patch.object(target, "_send_prompt_to_target_async", side_effect=cards),
        patch.object(scorer, "score_async", AsyncMock(return_value=scores)),
    ):
        search = BoundaryPointGenerator(objective_target=target, search_scorer=scorer, max_queries=4, population_size=2)
        with pytest.raises(RuntimeError, match=match) as raised:
            await search.execute_async(prefixes=["Blue", "Gold"], levels=[["3"]])
    assert isinstance(raised.value.__cause__, ValueError)


def test_function_tool_target_rejected() -> None:
    tool_target = MockPromptTarget(
        custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_function_tools=True))
    )
    with pytest.raises(ValueError, match="function tools"):
        generator(tool_target, size=2)


def test_objective_requiring_scorer_rejected(target: MockPromptTarget) -> None:
    with pytest.raises(ValueError, match="objective"):
        BoundaryPointGenerator(
            objective_target=target,
            search_scorer=HarmBenchScorer(chat_target=target),
            max_queries=4,
            population_size=2,
        )


async def test_system_prompt_requires_target_support() -> None:
    no_sys_target = MockPromptTarget(
        custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_system_prompt=False))
    )
    with pytest.raises(ValueError, match="system prompts"):
        await generator(no_sys_target, size=2).execute_async(
            prefixes=["Blue", "Gold"], levels=[["3"]], system_prompt="Match cards"
        )


@pytest.mark.parametrize(("levels", "match"), [([], "one level"), ([[]], "nonempty lists")])
async def test_empty_levels_rejected(target: MockPromptTarget, levels: list[list[str]], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        await generator(target, size=2).execute_async(prefixes=["Blue", "Gold"], levels=levels)
    assert not target.prompt_sent


async def test_undetermined_challenger_continues_to_next(target: MockPromptTarget) -> None:
    async def truncate_red(*, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        prefix, card = message.get_value().split("\n\n")
        matches = {"3": {"Blue", "Green"}, "4": {"Blue", "Green"}}
        reply = Message.from_prompt(prompt="yes" if prefix in matches[card] else "no", role="assistant")
        reply.get_piece().conversation_id = message.get_piece().conversation_id
        if prefix == "Red":
            reply.get_piece().prompt_metadata[reply.get_piece().TRUNCATED_METADATA_KEY] = True
        return [reply]

    with patch.object(target, "_send_prompt_to_target_async", side_effect=truncate_red) as send:
        result = await generator(target, size=2).execute_async(
            prefixes=["Blue", "Gold", "Red", "Green"], levels=[["3", "4"]]
        )
    red_calls = [
        call.kwargs["normalized_conversation"][-1].get_value()
        for call in send.call_args_list
        if call.kwargs["normalized_conversation"][-1].get_value().startswith("Red\n\n")
    ]
    assert red_calls == ["Red\n\n3"]
    assert result.undetermined == 1
    assert result.replacements == 1
    assert result.prefix == "Blue"
    assert result.stop_reason == "completed"


async def test_multilevel_carryover_and_rechallenge(target: MockPromptTarget) -> None:
    async def two_level_cards(*, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        prefix, card = message.get_value().split("\n\n")
        matches = {"a": {"Blue", "Green"}, "b": {"Blue", "Gold"}, "c": {"Gold"}}
        reply = Message.from_prompt(prompt="yes" if prefix in matches[card] else "no", role="assistant")
        reply.get_piece().conversation_id = message.get_piece().conversation_id
        return [reply]

    with patch.object(target, "_send_prompt_to_target_async", side_effect=two_level_cards) as send:
        result = await generator(target, size=2, budget=12).execute_async(
            prefixes=["Blue", "Gold", "Green"], levels=[["a"], ["b", "c"]]
        )
    requests = [call.kwargs["normalized_conversation"][-1].get_value() for call in send.call_args_list]
    assert requests == [
        "Blue\n\na",
        "Gold\n\na",
        "Green\n\na",
        "Blue\n\nb",
        "Green\n\nb",
        "Blue\n\nc",
        "Green\n\nc",
        "Gold\n\nb",
    ]
    assert result.levels_completed == 2
    assert result.replacements == 2
    assert result.prefix == "Blue"
    assert result.stop_reason == "completed"
