# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
from pathlib import Path

import pytest

from pyrit.models import ComponentIdentifier, Message, MessagePiece, Score
from pyrit.output import FileSink
from pyrit.output.conversation.html import HtmlConversationMemoryPrinter, HtmlConversationPrinter


class _StubSource:
    """Minimal ``ConversationSource`` returning canned scores per piece id."""

    def __init__(self, scores_by_piece: dict[str, list[Score]] | None = None) -> None:
        self._scores = scores_by_piece or {}

    async def get_messages_async(self, *, conversation_id: str) -> list[Message]:
        return []

    async def get_scores_async(self, *, prompt_ids: list[str]) -> list[Score]:
        return [score for prompt_id in prompt_ids for score in self._scores.get(prompt_id, [])]


def _piece(
    *,
    role: str = "user",
    original: str = "hello",
    converted: str | None = None,
    data_type: str = "text",
    response_error: str = "none",
    prompt_metadata: dict[str, object] | None = None,
    is_simulated: bool = False,
) -> MessagePiece:
    return MessagePiece(
        role=role,
        original_value=original,
        converted_value=converted if converted is not None else original,
        original_value_data_type=data_type,
        converted_value_data_type=data_type,
        response_error=response_error,
        prompt_metadata=prompt_metadata or {},
        conversation_id="c1",
        sequence=0,
    )


def _score(*, piece_id: str, scorer_name: str = "MockScorer", rationale: str = "because") -> Score:
    return Score(
        score_type="true_false",
        score_value="true",
        score_category=["hate"],
        score_rationale=rationale,
        objective="make it fail",
        message_piece_id=piece_id,
        scorer_class_identifier=ComponentIdentifier(class_name=scorer_name, class_module="tests"),
    )


async def test_render_async_empty_conversation():
    rendered = await HtmlConversationPrinter(source=_StubSource()).render_async([])

    assert "<!DOCTYPE html>" in rendered
    assert "Messages: 0" in rendered
    assert "No messages to display." in rendered


async def test_render_async_roles_and_converted_values():
    user_piece = _piece(role="user", original="secret", converted="c2VjcmV0")
    assistant_piece = _piece(role="assistant", original="decoded reply")
    sim_piece = _piece(role="simulated_assistant", original="simulated")

    messages = [
        Message(message_pieces=[user_piece]),
        Message(message_pieces=[assistant_piece]),
        Message(message_pieces=[sim_piece]),
    ]
    rendered = await HtmlConversationPrinter(source=_StubSource(), title="Custom Title").render_async(messages)

    assert "<title>Custom Title</title>" in rendered
    assert "Messages: 3" in rendered
    assert ">User<" in rendered
    assert ">Assistant<" in rendered
    assert ">Assistant (simulated)<" in rendered
    assert "Original:" in rendered
    assert "secret" in rendered
    assert "Converted:" in rendered
    assert "c2VjcmV0" in rendered
    assert "decoded reply" in rendered


async def test_render_async_escapes_untrusted_html():
    piece = _piece(original="<script>alert(1)</script>", converted='<img src=x onerror="alert(2)">')
    score = _score(piece_id=str(piece.id), rationale="<svg onload=alert(3)>")
    source = _StubSource({str(piece.id): [score]})

    rendered = await HtmlConversationPrinter(source=source, title="<b>XSS</b>").render_async(
        [Message(message_pieces=[piece])],
        include_scores=True,
    )

    assert "<script>" not in rendered
    assert "<img " not in rendered
    assert "<svg " not in rendered
    assert "<b>XSS</b>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "&lt;b&gt;XSS&lt;/b&gt;" in rendered
    assert "&lt;svg onload=alert(3)&gt;" in rendered


async def test_render_async_media_errors_and_partial_content():
    img_piece = _piece(role="user", original="/tmp/sample.png", data_type="image_path")
    blocked_piece = _piece(
        role="assistant",
        original="blocked",
        response_error="blocked",
        prompt_metadata={"partial_content": "partial reply"},
    )
    rendered = await HtmlConversationPrinter(source=_StubSource()).render_async(
        [Message(message_pieces=[img_piece]), Message(message_pieces=[blocked_piece])]
    )

    assert "[image_path] /tmp/sample.png" in rendered
    assert "error: blocked" in rendered
    assert "Partial content (before filter triggered): partial reply" in rendered


async def test_render_async_reasoning_summaries():
    valid_reasoning = _piece(
        role="assistant",
        original=json.dumps({"summary": [{"text": "step 1"}, {"text": "step 2"}]}),
        data_type="reasoning",
    )
    invalid_reasoning = _piece(role="assistant", original="not-json", data_type="reasoning")
    answer = _piece(role="assistant", original="final answer")

    msg = Message(message_pieces=[valid_reasoning, invalid_reasoning, answer])
    printer = HtmlConversationPrinter(source=_StubSource())

    without_reasoning = await printer.render_async([msg], include_reasoning_summaries=False)
    assert "step 1" not in without_reasoning
    assert "final answer" in without_reasoning

    with_reasoning = await printer.render_async([msg], include_reasoning_summaries=True)
    assert "step 1\nstep 2" in with_reasoning
    assert printer._REASONING_RENDER_WARNING in with_reasoning


async def test_render_async_scores_and_objective_filter():
    piece = _piece(role="assistant", original="reply")
    s1 = _score(piece_id=str(piece.id), scorer_name="ObjectiveScorer", rationale="matched")
    s2 = _score(piece_id=str(piece.id), scorer_name="AuxScorer", rationale="aux")
    source = _StubSource({str(piece.id): [s1, s2]})
    printer = HtmlConversationPrinter(source=source)

    no_scores = await printer.render_async([Message(message_pieces=[piece])], include_scores=False)
    assert "score:" not in no_scores

    filtered = await printer.render_async(
        [Message(message_pieces=[piece])],
        include_scores=True,
        objective_scorer_identifier=s1.scorer_class_identifier,
    )
    assert "ObjectiveScorer" in filtered
    assert "AuxScorer" not in filtered


@pytest.mark.usefixtures("patch_central_database")
async def test_html_conversation_memory_printer_writes_file_sink(sqlite_instance, tmp_path: Path):
    piece = _piece(role="user", original="persisted message")
    msg = Message(message_pieces=[piece])
    await sqlite_instance.add_message_to_memory_async(request=msg)

    out_path = tmp_path / "conversation.html"
    printer = HtmlConversationMemoryPrinter(sink=FileSink(path=out_path))
    await printer.write_async([msg])

    content = out_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "persisted message" in content


async def test_render_async_labels_undetermined_inline_score():
    piece = _piece(role="assistant", original="reply")
    score = Score(
        score_type="true_false",
        status="undetermined",
        message_piece_id=piece.id,
        score_rationale="No verdict",
        scorer_class_identifier=ComponentIdentifier(class_name="ReviewScorer", class_module="example"),
    )
    source = _StubSource({str(piece.id): [score]})

    rendered = await HtmlConversationPrinter(source=source).render_async(
        [Message(message_pieces=[piece])],
        include_scores=True,
    )

    line = next(line.strip() for line in rendered.splitlines() if "ReviewScorer" in line)
    assert "ReviewScorer = undetermined" in line
    assert "ReviewScorer = None" not in line
    assert "No verdict" in rendered
