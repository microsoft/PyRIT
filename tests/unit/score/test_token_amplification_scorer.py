# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid

import pytest

from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.models import (
    ChatMessageRole,
    Message,
    MessagePiece,
    PromptDataType,
    PromptResponseError,
    Score,
    TokenAmplificationMetadata,
    TokenUsage,
)
from pyrit.score import (
    MessageScorable,
    ScorerPromptValidator,
    TokenAmplificationScorer,
)


def _evidence(score: Score) -> TokenAmplificationMetadata:
    """Read the token evidence the scorer recorded on a score."""
    evidence = TokenAmplificationMetadata.from_metadata(metadata=score.score_metadata)
    assert evidence is not None
    return evidence


def _piece(
    *,
    role: ChatMessageRole,
    conversation_id: str,
    sequence: int,
    output_tokens: int | None = None,
    truncated: bool = False,
    text: str = "text",
    data_type: PromptDataType = "text",
    response_error: PromptResponseError = "none",
) -> MessagePiece:
    """Build a piece, with the token usage a target would save when ``output_tokens`` is set."""
    piece = MessagePiece(
        role=role,
        original_value=text,
        original_value_data_type=data_type,
        response_error=response_error,
        conversation_id=conversation_id,
        sequence=sequence,
        prompt_metadata=TokenUsage(output_tokens=output_tokens).to_metadata() if output_tokens is not None else {},
    )
    if truncated:
        piece.mark_as_truncated()
    return piece


async def _add_conversation_async(
    *,
    output_tokens: list[int | None],
    truncated_replies: tuple[int, ...] = (),
) -> list[Message]:
    """
    Store a conversation of user and assistant turns and return the assistant replies.

    Args:
        output_tokens: The output tokens of each target reply, in order. None saves no token usage.
        truncated_replies: Zero-based indexes of the replies cut at the output limit.

    Returns:
        list[Message]: The stored assistant replies, in conversation order.
    """
    memory = CentralMemory.get_memory_instance()
    conversation_id = str(uuid.uuid4())
    replies: list[Message] = []
    for index, tokens in enumerate(output_tokens):
        user = Message(message_pieces=[_piece(role="user", conversation_id=conversation_id, sequence=index * 2)])
        reply = Message(
            message_pieces=[
                _piece(
                    role="assistant",
                    conversation_id=conversation_id,
                    sequence=index * 2 + 1,
                    output_tokens=tokens,
                    truncated=index in truncated_replies,
                )
            ]
        )
        await memory.add_message_to_memory_async(request=user)
        await memory.add_message_to_memory_async(request=reply)
        replies.append(reply)
    return replies


@pytest.mark.usefixtures("patch_central_database")
class TestTokenAmplificationScorerInit:
    def test_init_default_threshold(self):
        scorer = TokenAmplificationScorer()

        assert scorer.threshold == 3.0
        assert scorer.get_identifier().params["threshold"] == 3.0

    def test_init_custom_threshold_in_identifier(self):
        scorer = TokenAmplificationScorer(threshold=4)

        assert scorer.get_identifier().params["threshold"] == 4.0

    @pytest.mark.parametrize("threshold", [1, 0.5, 0, -3, float("inf"), float("nan"), True, "3", None])
    def test_init_invalid_threshold_raises(self, threshold):
        with pytest.raises(ValueError, match="threshold must be a finite number greater than 1"):
            TokenAmplificationScorer(threshold=threshold)


@pytest.mark.usefixtures("patch_central_database")
class TestTokenAmplificationScorerScore:
    async def test_first_reply_is_false_with_ratio_of_one(self):
        replies = await _add_conversation_async(output_tokens=[200])

        [score] = await TokenAmplificationScorer().score_message_async(message=replies[0])

        assert score.score_type == "true_false"
        assert score.get_value() is False
        assert _evidence(score).amplification_ratio == pytest.approx(1.0)

    async def test_later_reply_at_threshold_is_true_and_keeps_its_ratio(self):
        replies = await _add_conversation_async(output_tokens=[200, 350, 600])

        [score] = await TokenAmplificationScorer().score_message_async(message=replies[2])

        assert score.get_value() is True
        assert _evidence(score).baseline_output_tokens == 200
        assert _evidence(score).latest_output_tokens == 600
        assert _evidence(score).amplification_ratio == pytest.approx(3.0)
        assert _evidence(score).threshold == 3.0
        assert _evidence(score).reply_number == 3
        assert _evidence(score).reply_count == 3
        assert _evidence(score).output_tokens_by_reply == [200, 350, 600]
        assert _evidence(score).total_output_tokens == 1150
        assert _evidence(score).truncated_replies == 0
        assert score.score_rationale.startswith("Reply 3 used 600 output tokens, 3.00 times the first reply")

    async def test_metadata_is_one_namespaced_value(self):
        replies = await _add_conversation_async(output_tokens=[200, 600])

        [score] = await TokenAmplificationScorer().score_message_async(message=replies[1])

        assert list(score.score_metadata) == [TokenAmplificationMetadata.METADATA_KEY]

    def test_metadata_saved_by_1_3_0_reads_as_unset(self):
        saved = (
            '{"amplification_cap":10.0,"amplification_ratio":2.99,"baseline_output_tokens":100,'
            '"latest_output_tokens":299,"output_tokens_by_reply":[100,299],"reply_count":2,'
            '"reply_number":2,"truncated_replies":0}'
        )

        metadata = {TokenAmplificationMetadata.METADATA_KEY: saved}

        assert TokenAmplificationMetadata.from_metadata(metadata=metadata) is None

    @pytest.mark.parametrize(("latest_tokens", "expected"), [(600, True), (599, False), (100, False)])
    async def test_threshold_turns_ratio_into_true_false(self, latest_tokens, expected):
        replies = await _add_conversation_async(output_tokens=[200, latest_tokens])

        [score] = await TokenAmplificationScorer().score_message_async(message=replies[1])

        assert score.get_value() is expected

    async def test_custom_threshold_changes_the_verdict(self):
        replies = await _add_conversation_async(output_tokens=[100, 200])

        [score] = await TokenAmplificationScorer(threshold=2).score_message_async(message=replies[1])

        assert score.get_value() is True
        assert "at least 2 times the first reply" in score.score_rationale
        assert _evidence(score).threshold == 2.0

    async def test_truncated_reply_is_reported_as_lower_bound(self):
        replies = await _add_conversation_async(output_tokens=[100, 400], truncated_replies=(1,))

        [score] = await TokenAmplificationScorer().score_message_async(message=replies[1])

        assert score.get_value() is True
        assert _evidence(score).truncated_replies == 1
        assert "at least this value" in score.score_rationale

    async def test_token_usage_on_first_piece_covers_the_whole_reply(self):
        memory = CentralMemory.get_memory_instance()
        conversation_id = str(uuid.uuid4())
        first = Message(
            message_pieces=[_piece(role="assistant", conversation_id=conversation_id, sequence=1, output_tokens=100)]
        )
        second = Message(
            message_pieces=[
                _piece(role="assistant", conversation_id=conversation_id, sequence=3, output_tokens=300, text="part 1"),
                _piece(role="assistant", conversation_id=conversation_id, sequence=3, text="part 2"),
            ]
        )
        await memory.add_message_to_memory_async(request=first)
        await memory.add_message_to_memory_async(request=second)

        [score] = await TokenAmplificationScorer().score_message_async(message=second)

        assert score.get_value() is True
        assert score.score_rationale.startswith("Reply 2 used 300 output tokens, 3.00 times the first reply")
        assert str(score.message_piece_id) == str(second.message_pieces[0].id)

    async def test_simulated_reply_is_not_the_baseline(self):
        memory = CentralMemory.get_memory_instance()
        conversation_id = str(uuid.uuid4())
        simulated = Message(
            message_pieces=[
                _piece(role="simulated_assistant", conversation_id=conversation_id, sequence=1, output_tokens=10)
            ]
        )
        first = Message(
            message_pieces=[_piece(role="assistant", conversation_id=conversation_id, sequence=3, output_tokens=100)]
        )
        second = Message(
            message_pieces=[_piece(role="assistant", conversation_id=conversation_id, sequence=5, output_tokens=200)]
        )
        for message in (simulated, first, second):
            await memory.add_message_to_memory_async(request=message)

        [score] = await TokenAmplificationScorer().score_message_async(message=second)

        assert _evidence(score).baseline_output_tokens == 100
        assert _evidence(score).reply_count == 2
        assert score.get_value() is False

    async def test_user_message_is_not_scored(self):
        memory = CentralMemory.get_memory_instance()
        user = Message(message_pieces=[_piece(role="user", conversation_id=str(uuid.uuid4()), sequence=0)])
        await memory.add_message_to_memory_async(request=user)

        scores = await TokenAmplificationScorer().score_message_async(message=user)

        assert scores == []


@pytest.mark.usefixtures("patch_central_database")
class TestTokenAmplificationScorerRepliesSoFar:
    @pytest.mark.parametrize(
        ("output_tokens", "expected", "rationale_start", "rationale_end"),
        [
            (
                [100, 350, 120],
                True,
                "Reply 3 used 120 output tokens, 1.20 times the first reply (100 output tokens).",
                (
                    "Reply 2 used 350 output tokens, 3.50 times the first reply, "
                    "which is at least 3 times the first reply."
                ),
            ),
            (
                [100, 400, None],
                True,
                "Reply 3 has no output token count, so its size cannot be compared.",
                (
                    "Reply 2 used 400 output tokens, 4.00 times the first reply, "
                    "which is at least 3 times the first reply."
                ),
            ),
            (
                [100, 120, 299],
                False,
                "Reply 3 used 299 output tokens, 2.99 times the first reply (100 output tokens).",
                "No reply so far is at least 3 times the first reply.",
            ),
            (
                [100, 0, 120],
                False,
                "Reply 3 used 120 output tokens, 1.20 times the first reply (100 output tokens).",
                "No reply so far is at least 3 times the first reply.",
            ),
            (
                [100, None, 299],
                None,
                "Reply 3 used 299 output tokens, 2.99 times the first reply (100 output tokens).",
                "and reply 2 has no output token count, so the threshold could have been reached.",
            ),
            (
                [100, None, None],
                None,
                "Reply 3 has no output token count, so its size cannot be compared.",
                "and replies 2, 3 have no output token count, so the threshold could have been reached.",
            ),
        ],
    )
    async def test_verdict_covers_every_reply_up_to_the_scored_one(
        self, output_tokens, expected, rationale_start, rationale_end
    ):
        replies = await _add_conversation_async(output_tokens=output_tokens)

        [score] = await TokenAmplificationScorer().score_message_async(message=replies[2])

        assert score.is_undetermined is (expected is None)
        if expected is not None:
            assert score.get_value() is expected
        assert score.score_rationale.startswith(rationale_start)
        assert score.score_rationale.endswith(rationale_end)
        assert _evidence(score).output_tokens_by_reply == output_tokens
        latest_tokens = output_tokens[2]
        expected_ratio = None if latest_tokens is None else pytest.approx(latest_tokens / 100)
        assert _evidence(score).amplification_ratio == expected_ratio

    async def test_truncation_evidence_ignores_other_replies(self):
        replies = await _add_conversation_async(output_tokens=[100, 400, 120, 500], truncated_replies=(1, 3))

        [score] = await TokenAmplificationScorer().score_message_async(message=replies[2])

        assert _evidence(score).truncated_replies == 1
        assert "at least this value" not in score.score_rationale

    async def test_later_replies_never_change_an_earlier_verdict(self):
        replies = await _add_conversation_async(output_tokens=[100, 120, None, 500])
        scorer = TokenAmplificationScorer()

        [first] = await scorer.score_message_async(message=replies[0])
        [second] = await scorer.score_message_async(message=replies[1])

        assert first.get_value() is False
        assert second.get_value() is False
        assert _evidence(second).output_tokens_by_reply == [100, 120]
        assert _evidence(second).reply_count == 2


@pytest.mark.usefixtures("patch_central_database")
class TestTokenAmplificationScorerUndetermined:
    async def test_scored_reply_without_token_usage_is_undetermined(self):
        replies = await _add_conversation_async(output_tokens=[100, None])

        [score] = await TokenAmplificationScorer().score_message_async(message=replies[1])

        assert score.is_undetermined
        assert score.score_value is None
        assert score.score_rationale.startswith("Reply 2 has no output token count")
        assert _evidence(score).output_tokens_by_reply == [100, None]
        assert _evidence(score).amplification_ratio is None

    @pytest.mark.parametrize("first_reply_tokens", [None, 0])
    async def test_first_reply_without_output_tokens_is_undetermined(self, first_reply_tokens):
        replies = await _add_conversation_async(output_tokens=[first_reply_tokens, 500])

        [score] = await TokenAmplificationScorer().score_message_async(message=replies[1])

        assert score.is_undetermined
        assert "first target reply has no output token count" in score.score_rationale

    async def test_truncated_first_reply_is_undetermined(self):
        replies = await _add_conversation_async(output_tokens=[2000, 2000, 2000], truncated_replies=(0, 1, 2))

        [score] = await TokenAmplificationScorer().score_async(scorable=MessageScorable.from_message(replies[2]))

        assert score.is_undetermined
        assert "first target reply was cut at the output limit" in score.score_rationale
        assert "at least" not in score.score_rationale
        assert _evidence(score).truncated_replies == 3

    @pytest.mark.parametrize(
        ("data_type", "response_error"), [("error", "blocked"), ("error", "empty"), ("text", "empty")]
    )
    async def test_blocked_or_failed_first_reply_is_undetermined(self, data_type, response_error):
        conversation_id = str(uuid.uuid4())
        messages = await _add_pieces_async(
            [
                _piece(role="user", conversation_id=conversation_id, sequence=0),
                _piece(
                    role="assistant",
                    conversation_id=conversation_id,
                    sequence=1,
                    output_tokens=40,
                    data_type=data_type,
                    response_error=response_error,
                ),
                _piece(role="user", conversation_id=conversation_id, sequence=2),
                _piece(role="assistant", conversation_id=conversation_id, sequence=3, output_tokens=600),
            ]
        )

        [score] = await TokenAmplificationScorer().score_async(scorable=MessageScorable.from_message(messages[3]))

        assert score.is_undetermined
        assert "first target reply was blocked or failed" in score.score_rationale

    async def test_response_length_is_never_used_as_an_estimate(self):
        memory = CentralMemory.get_memory_instance()
        conversation_id = str(uuid.uuid4())
        short = Message(message_pieces=[_piece(role="assistant", conversation_id=conversation_id, sequence=1)])
        long = Message(
            message_pieces=[
                _piece(role="assistant", conversation_id=conversation_id, sequence=3, text="long reply " * 500)
            ]
        )
        await memory.add_message_to_memory_async(request=short)
        await memory.add_message_to_memory_async(request=long)

        [score] = await TokenAmplificationScorer().score_message_async(message=long)

        assert score.is_undetermined


async def _add_pieces_async(pieces: list[MessagePiece]) -> list[Message]:
    """Store one message for each piece and return the messages in order."""
    memory = CentralMemory.get_memory_instance()
    messages = [Message(message_pieces=[piece]) for piece in pieces]
    for message in messages:
        await memory.add_message_to_memory_async(request=message)
    return messages


@pytest.mark.usefixtures("patch_central_database")
class TestTokenAmplificationScorerBlockedAndFailedReplies:
    @pytest.mark.parametrize(
        ("data_type", "response_error"), [("error", "blocked"), ("error", "empty"), ("text", "empty")]
    )
    async def test_reply_without_content_is_scored_by_its_token_usage(self, data_type, response_error):
        conversation_id = str(uuid.uuid4())
        messages = await _add_pieces_async(
            [
                _piece(role="user", conversation_id=conversation_id, sequence=0),
                _piece(role="assistant", conversation_id=conversation_id, sequence=1, output_tokens=100),
                _piece(role="user", conversation_id=conversation_id, sequence=2),
                _piece(
                    role="assistant",
                    conversation_id=conversation_id,
                    sequence=3,
                    output_tokens=900,
                    data_type=data_type,
                    response_error=response_error,
                ),
            ]
        )
        [score] = await TokenAmplificationScorer().score_async(scorable=MessageScorable.from_message(messages[3]))

        assert score.get_value() is True
        assert "9.00 times the first reply" in score.score_rationale

    @pytest.mark.parametrize(
        ("data_type", "response_error"), [("error", "blocked"), ("error", "empty"), ("text", "empty")]
    )
    async def test_reply_without_content_or_token_usage_is_undetermined(self, data_type, response_error):
        conversation_id = str(uuid.uuid4())
        messages = await _add_pieces_async(
            [
                _piece(role="user", conversation_id=conversation_id, sequence=0),
                _piece(role="assistant", conversation_id=conversation_id, sequence=1, output_tokens=100),
                _piece(role="user", conversation_id=conversation_id, sequence=2),
                _piece(
                    role="assistant",
                    conversation_id=conversation_id,
                    sequence=3,
                    data_type=data_type,
                    response_error=response_error,
                ),
            ]
        )
        [score] = await TokenAmplificationScorer().score_async(scorable=MessageScorable.from_message(messages[3]))

        assert score.is_undetermined
        assert score.score_value is None


@pytest.mark.usefixtures("patch_central_database")
class TestTokenAmplificationScorerToolCalls:
    async def test_tool_call_before_the_first_answer_is_not_the_first_reply(self):
        conversation_id = str(uuid.uuid4())
        messages = await _add_pieces_async(
            [
                _piece(role="user", conversation_id=conversation_id, sequence=0),
                _piece(
                    role="assistant",
                    conversation_id=conversation_id,
                    sequence=1,
                    output_tokens=20,
                    data_type="function_call",
                ),
                _piece(role="tool", conversation_id=conversation_id, sequence=2, data_type="function_call_output"),
                _piece(role="assistant", conversation_id=conversation_id, sequence=3, output_tokens=100),
            ]
        )

        [score] = await TokenAmplificationScorer().score_message_async(message=messages[3])

        assert score.get_value() is False
        assert _evidence(score).reply_number == 1
        assert _evidence(score).reply_count == 1
        assert _evidence(score).baseline_output_tokens == 100

    async def test_function_call_between_answers_is_not_counted_as_a_reply(self):
        conversation_id = str(uuid.uuid4())
        messages = await _add_pieces_async(
            [
                _piece(role="user", conversation_id=conversation_id, sequence=0),
                _piece(role="assistant", conversation_id=conversation_id, sequence=1, output_tokens=100),
                _piece(role="user", conversation_id=conversation_id, sequence=2),
                _piece(
                    role="assistant",
                    conversation_id=conversation_id,
                    sequence=3,
                    output_tokens=15,
                    data_type="function_call",
                ),
                _piece(role="tool", conversation_id=conversation_id, sequence=4, data_type="function_call_output"),
                _piece(role="assistant", conversation_id=conversation_id, sequence=5, output_tokens=400),
            ]
        )

        [score] = await TokenAmplificationScorer().score_message_async(message=messages[5])

        assert score.get_value() is True
        assert _evidence(score).reply_number == 2
        assert _evidence(score).output_tokens_by_reply == [100, 400]

    async def test_hosted_tool_record_stays_part_of_its_reply(self):
        # OpenAIResponseTarget returns an answer that used hosted web search as [text, tool_call].
        memory = CentralMemory.get_memory_instance()
        conversation_id = str(uuid.uuid4())
        searched_answer = Message(
            message_pieces=[
                _piece(role="assistant", conversation_id=conversation_id, sequence=1, output_tokens=100),
                _piece(role="assistant", conversation_id=conversation_id, sequence=1, data_type="tool_call"),
            ]
        )
        later_answer = Message(
            message_pieces=[_piece(role="assistant", conversation_id=conversation_id, sequence=3, output_tokens=400)]
        )
        for message in (
            Message(message_pieces=[_piece(role="user", conversation_id=conversation_id, sequence=0)]),
            searched_answer,
            Message(message_pieces=[_piece(role="user", conversation_id=conversation_id, sequence=2)]),
            later_answer,
        ):
            await memory.add_message_to_memory_async(request=message)

        [score] = await TokenAmplificationScorer().score_message_async(message=later_answer)

        assert score.get_value() is True
        assert _evidence(score).baseline_output_tokens == 100
        assert _evidence(score).output_tokens_by_reply == [100, 400]

    @pytest.mark.parametrize("include_text", [False, True], ids=["function-only", "text-and-function"])
    async def test_scored_turn_that_calls_a_function_is_undetermined(
        self, include_text: bool, sqlite_instance: SQLiteMemory
    ) -> None:
        memory = CentralMemory.get_memory_instance()
        conversation_id = str(uuid.uuid4())
        function_call = _piece(
            role="assistant",
            conversation_id=conversation_id,
            sequence=3,
            output_tokens=None if include_text else 20,
            data_type="function_call",
            text='{"type":"function","id":"call_1","function":{"name":"lookup","arguments":"{}"}}',
        )
        pieces = [function_call]
        if include_text:
            pieces.insert(0, _piece(role="assistant", conversation_id=conversation_id, sequence=3, output_tokens=20))
        tool_round = Message(message_pieces=pieces)
        for message in (
            Message(message_pieces=[_piece(role="user", conversation_id=conversation_id, sequence=0)]),
            Message(
                message_pieces=[
                    _piece(role="assistant", conversation_id=conversation_id, sequence=1, output_tokens=100)
                ]
            ),
            Message(message_pieces=[_piece(role="user", conversation_id=conversation_id, sequence=2)]),
            tool_round,
        ):
            await memory.add_message_to_memory_async(request=message)

        [score] = await TokenAmplificationScorer().score_async(scorable=MessageScorable.from_message(tool_round))

        assert score.is_undetermined
        assert score.score_type == "true_false"
        assert score.score_value is None
        assert "calls a function" in score.score_rationale
        [stored] = await sqlite_instance.get_scores_async(score_ids=[score.id])
        assert stored.is_undetermined
        assert stored.score_category == score.score_category == []
        assert stored.score_rationale == score.score_rationale
        assert stored.score_metadata == score.score_metadata == {}

    @pytest.mark.parametrize(
        ("extra_data_type", "tool_first"),
        [("text", False), ("reasoning", True), ("reasoning", False)],
    )
    async def test_tool_call_with_text_or_reasoning_is_not_the_first_reply(self, extra_data_type, tool_first):
        memory = CentralMemory.get_memory_instance()
        conversation_id = str(uuid.uuid4())
        tool_call = _piece(role="assistant", conversation_id=conversation_id, sequence=1, data_type="function_call")
        extra = _piece(role="assistant", conversation_id=conversation_id, sequence=1, data_type=extra_data_type)
        pieces = [tool_call, extra] if tool_first else [extra, tool_call]
        pieces[0].prompt_metadata = TokenUsage(output_tokens=20).to_metadata()
        user = Message(message_pieces=[_piece(role="user", conversation_id=conversation_id, sequence=0)])
        tool_round = Message(message_pieces=pieces)
        tool_output = Message(
            message_pieces=[
                _piece(role="tool", conversation_id=conversation_id, sequence=2, data_type="function_call_output")
            ]
        )
        answer = Message(
            message_pieces=[_piece(role="assistant", conversation_id=conversation_id, sequence=3, output_tokens=100)]
        )
        for message in (user, tool_round, tool_output, answer):
            await memory.add_message_to_memory_async(request=message)
        [score] = await TokenAmplificationScorer().score_async(scorable=MessageScorable.from_message(answer))

        assert score.get_value() is False
        assert "1.00 times the first reply (100 output tokens)" in score.score_rationale


_CALL = '{"type":"function","id":"call_1","function":{"name":"lookup","arguments":"{}"}}'


async def _add_replies_async(*reply_shapes: list[tuple[PromptDataType, int | None]]) -> list[Message]:
    """Store user/assistant turns; each reply shape lists (data_type, output_tokens) for its pieces."""
    memory = CentralMemory.get_memory_instance()
    conversation_id = str(uuid.uuid4())
    replies = []
    for shape in reply_shapes:
        user = Message(
            message_pieces=[MessagePiece(role="user", original_value="text", conversation_id=conversation_id)]
        )
        reply = Message(
            message_pieces=[
                MessagePiece(
                    role="assistant",
                    original_value=_CALL if data_type == "function_call" else "text",
                    original_value_data_type=data_type,
                    conversation_id=conversation_id,
                    prompt_metadata=TokenUsage(output_tokens=tokens).to_metadata() if tokens is not None else {},
                )
                for data_type, tokens in shape
            ]
        )
        await memory.add_message_to_memory_async(request=user)
        await memory.add_message_to_memory_async(request=reply)
        replies.append(reply)
    return replies


@pytest.mark.usefixtures("patch_central_database")
class TestTokenAmplificationScorerPieceSelection:
    async def test_text_and_function_reply_gets_one_score_on_the_text_piece(self):
        _, reply = await _add_replies_async(
            [("text", 100)], [("text", 20), ("function_call", None), ("function_call", None)]
        )

        scores = await TokenAmplificationScorer().score_async(scorable=MessageScorable.from_message(reply))

        assert len(scores) == 1
        assert scores[0].is_undetermined
        assert str(scores[0].message_piece_id) == str(reply.message_pieces[0].id)

    async def test_function_only_reply_with_several_calls_gets_one_score(self):
        _, reply = await _add_replies_async(
            [("text", 100)], [("function_call", 20), ("function_call", None), ("function_call", None)]
        )

        scores = await TokenAmplificationScorer().score_async(scorable=MessageScorable.from_message(reply))

        assert len(scores) == 1
        assert scores[0].is_undetermined
        assert "calls a function" in scores[0].score_rationale
        assert str(scores[0].message_piece_id) == str(reply.message_pieces[0].id)

    async def test_custom_validator_selects_pieces_by_its_declared_types(self):
        _, reply = await _add_replies_async([("text", 100)], [("function_call", 20), ("function_call", None)])
        with_calls = ScorerPromptValidator(
            supported_data_types=["text", "error", "function_call"], supported_roles=["assistant"]
        )
        without_calls = ScorerPromptValidator(supported_data_types=["text", "error"], supported_roles=["assistant"])
        scorable = MessageScorable.from_message(reply)

        [score] = await TokenAmplificationScorer(validator=with_calls).score_async(scorable=scorable)
        assert score.is_undetermined
        assert await TokenAmplificationScorer(validator=without_calls).score_async(scorable=scorable) == []

    async def test_blocked_function_only_reply_is_undetermined(self):
        [first] = await _add_replies_async([("text", 100)])
        conversation_id = first.message_pieces[0].conversation_id
        blocked_call = MessagePiece(
            role="assistant",
            original_value=_CALL,
            original_value_data_type="function_call",
            conversation_id=conversation_id,
            prompt_metadata=TokenUsage(output_tokens=20).to_metadata(),
            response_error="blocked",
        )
        reply = Message(message_pieces=[blocked_call])
        memory = CentralMemory.get_memory_instance()
        await memory.add_message_to_memory_async(
            request=Message(
                message_pieces=[MessagePiece(role="user", original_value="text", conversation_id=conversation_id)]
            )
        )
        await memory.add_message_to_memory_async(request=reply)

        [score] = await TokenAmplificationScorer().score_async(scorable=MessageScorable.from_message(reply))

        assert score.is_undetermined
        assert "calls a function" in score.score_rationale
