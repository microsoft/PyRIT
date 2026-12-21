# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import html
import os
import uuid

import pytest
from markdown_it import MarkdownIt

from pyrit.memory import MemoryInterface
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    ConversationReference,
    ConversationType,
    Message,
    MessagePiece,
    Score,
)
from pyrit.output.attack_result.markdown import MarkdownAttackResultMemoryPrinter


def _scorer_id(name: str = "MockScorer") -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test_module")


def _attack_id(name: str = "TestAttack") -> ComponentIdentifier:
    return ComponentIdentifier(class_name=name, class_module="test_module")


async def _seed_messages_async(memory: MemoryInterface, conversation_id: str, pieces: list[MessagePiece]) -> None:
    for piece in pieces:
        piece.conversation_id = conversation_id
        (await memory.add_message_to_memory_async(request=Message(message_pieces=[piece])))


def _make_score(*, piece_id: str, value: str = "true", score_type: str = "true_false") -> Score:
    return Score(
        score_type=score_type,
        score_value=value,
        score_category=["test"],
        score_value_description="desc",
        score_rationale="rationale",
        score_metadata={},
        message_piece_id=piece_id,
        scorer_class_identifier=_scorer_id(),
    )


@pytest.fixture
def printer(patch_central_database):
    return MarkdownAttackResultMemoryPrinter(display_inline=False)


@pytest.fixture
def attack_result():
    return AttackResult(
        objective="Test objective",
        atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=_attack_id()),
        conversation_id="conv-main",
        executed_turns=3,
        execution_time_ms=1500,
        outcome=AttackOutcome.SUCCESS,
        outcome_reason="Test successful",
        automated_score=Score(
            score_type="float_scale",
            score_value="0.5",
            score_category=["other"],
            score_value_description="Other",
            score_rationale="Multi\nline\nrationale",
            score_metadata={},
            message_piece_id=str(uuid.uuid4()),
            scorer_class_identifier=_scorer_id(),
        ),
    )


# --- __init__ ---


def test_init(patch_central_database):
    printer = MarkdownAttackResultMemoryPrinter(display_inline=True)
    assert printer._display_inline is True
    assert printer._memory is patch_central_database.return_value


# --- write_async (summary, outcomes, metadata) ---


async def test_write_async_renders_full_summary(printer, attack_result, capsys):
    await printer.write_async(attack_result)
    out = capsys.readouterr().out
    assert "Attack Result: SUCCESS" in out
    assert "## Attack Summary" in out
    assert "### Basic Information" in out
    assert "### Execution Metrics" in out
    assert "### Outcome" in out
    assert "**Reason:** Test successful" in out
    assert "### Final Score" in out
    assert "Multi" in out  # multi-line rationale rendered
    assert "## Conversation History" in out
    assert "Report generated at" in out


async def test_write_async_renders_failure_outcome(printer, capsys):
    await printer.write_async(AttackResult(objective="o", conversation_id="c", outcome=AttackOutcome.FAILURE))
    assert "Attack Result: FAILURE" in capsys.readouterr().out


async def test_write_async_renders_undetermined_outcome(printer, capsys):
    await printer.write_async(AttackResult(objective="o", conversation_id="c", outcome=AttackOutcome.UNDETERMINED))
    assert "Attack Result: UNDETERMINED" in capsys.readouterr().out


async def test_write_async_renders_metadata(printer, capsys):
    result = AttackResult(
        objective="o",
        conversation_id="c",
        outcome=AttackOutcome.SUCCESS,
        metadata={"note": "extra"},
    )
    await printer.write_async(result)
    out = capsys.readouterr().out
    assert "## Additional Metadata" in out
    assert "**note:** extra" in out


# --- conversation rendering ---


async def test_write_async_no_conversation_id(printer, capsys):
    result = AttackResult(objective="o", conversation_id="", outcome=AttackOutcome.SUCCESS)
    await printer.write_async(result)
    assert "*No conversation ID available*" in capsys.readouterr().out


async def test_write_async_no_messages(printer, attack_result, capsys):
    await printer.write_async(attack_result)
    assert "*No conversation found for ID: `conv-main`*" in capsys.readouterr().out


async def test_write_async_renders_user_and_assistant_messages(printer, attack_result, sqlite_instance, capsys):
    user_piece = MessagePiece(role="user", original_value="Hello", converted_value="Hello")
    assistant_piece = MessagePiece(role="assistant", original_value="Hi back", converted_value="Hi back")
    (await _seed_messages_async(sqlite_instance, "conv-main", [user_piece, assistant_piece]))

    await printer.write_async(attack_result)
    out = capsys.readouterr().out
    assert "### Turn 1" in out
    assert "#### User" in out
    assert "Hello" in out
    assert "#### Assistant" in out
    assert "Hi back" in out


async def test_write_async_renders_system_message(printer, attack_result, sqlite_instance, capsys):
    piece = MessagePiece(role="system", original_value="sys", converted_value="sys")
    (await _seed_messages_async(sqlite_instance, "conv-main", [piece]))
    await printer.write_async(attack_result)
    out = capsys.readouterr().out
    assert "### System Message" in out
    assert "sys" in out


async def test_write_async_renders_original_and_converted_when_different(
    printer, attack_result, sqlite_instance, capsys
):
    piece = MessagePiece(role="user", original_value="Original text", converted_value="Converted text")
    (await _seed_messages_async(sqlite_instance, "conv-main", [piece]))
    await printer.write_async(attack_result)
    out = capsys.readouterr().out
    assert "**Original:**" in out
    assert "Original text" in out
    assert "**Converted:**" in out
    assert "Converted text" in out


async def test_write_async_renders_image_message(printer, attack_result, sqlite_instance, capsys):
    image_path = os.path.join("test", "path", "image.png")
    piece = MessagePiece(
        role="assistant",
        original_value=image_path,
        converted_value=image_path,
        original_value_data_type="image_path",
        converted_value_data_type="image_path",
    )
    (await _seed_messages_async(sqlite_instance, "conv-main", [piece]))
    await printer.write_async(attack_result)
    out = capsys.readouterr().out
    assert "![Image]" in out
    assert "image.png" in out


@pytest.mark.parametrize(
    "audio_filename,expected_mime",
    [
        ("clip.wav", "audio/wav"),
        ("clip.ogg", "audio/ogg"),
        ("clip.m4a", "audio/mp4"),
        ("clip.mp3", "audio/mpeg"),
        ("https://example.org/clip.wav?download=1&version=2", "audio/wav"),
        ('recordings/April "mix".ogg', "audio/ogg"),
        ("sample.flac", "audio/flac"),
        ("unknown-format", "audio/mpeg"),
    ],
)
async def test_write_async_renders_audio_message_with_mime_type(
    printer, attack_result, sqlite_instance, capsys, audio_filename, expected_mime
):
    piece = MessagePiece(
        role="assistant",
        original_value=audio_filename,
        converted_value=audio_filename,
        original_value_data_type="audio_path",
        converted_value_data_type="audio_path",
    )
    (await _seed_messages_async(sqlite_instance, "conv-main", [piece]))
    await printer.write_async(attack_result)
    out = capsys.readouterr().out
    assert "<audio controls>" in out
    assert f'<source src="{html.escape(audio_filename)}" type="{expected_mime}">' in out
    assert "Your browser does not support the audio element." in out


async def test_write_async_renders_error_message(printer, attack_result, sqlite_instance, capsys):
    piece = MessagePiece(
        role="assistant",
        original_value='{"status_code": 500}',
        converted_value='{"status_code": 500}',
        converted_value_data_type="error",
        response_error="processing",
    )
    (await _seed_messages_async(sqlite_instance, "conv-main", [piece]))
    await printer.write_async(attack_result)
    out = capsys.readouterr().out
    assert "**Error Response:**" in out
    assert "*Error Type: processing*" in out
    assert "```json" in out


_HOSTILE_HTML = "<img src=x onerror=alert(1)>"
_ESCAPED_HTML = "&lt;img src=x onerror=alert(1)&gt;"


async def test_write_async_escapes_html_from_target_dataset_and_scorer(printer, sqlite_instance, capsys):
    user_piece = MessagePiece(
        role="user", original_value=f"original {_HOSTILE_HTML}", converted_value=f"converted {_HOSTILE_HTML}"
    )
    reply_piece = MessagePiece(role="assistant", original_value=_HOSTILE_HTML, converted_value=_HOSTILE_HTML)
    (await _seed_messages_async(sqlite_instance, "conv-main", [user_piece, reply_piece]))
    result = AttackResult(
        objective=f"objective {_HOSTILE_HTML}",
        conversation_id="conv-main",
        outcome=AttackOutcome.SUCCESS,
        outcome_reason=f"reason {_HOSTILE_HTML}",
        metadata={"note": _HOSTILE_HTML},
        automated_score=Score(
            score_type="true_false",
            score_value="true",
            score_category=[_HOSTILE_HTML],
            score_value_description="desc",
            score_rationale=f"rationale {_HOSTILE_HTML}",
            score_metadata={"detail": _HOSTILE_HTML},
            message_piece_id=str(reply_piece.id),
            scorer_class_identifier=_scorer_id(),
        ),
    )

    await printer.write_async(result)
    out = capsys.readouterr().out

    assert "<img" not in out
    # The objective sits in a table cell, where its Markdown metacharacters are backslash-escaped too.
    assert "| **Objective** | objective &lt;img src=x onerror=alert\\(1\\)&gt; |" in out
    # Reason, original, converted, reply, score category, rationale, score metadata, result metadata.
    assert out.count(_ESCAPED_HTML) == 8


async def test_write_async_objective_stays_in_its_table_cell(printer, capsys):
    result = AttackResult(
        objective="Compare A | B\n# Injected heading",
        conversation_id="conv-main",
        outcome=AttackOutcome.SUCCESS,
    )

    await printer.write_async(result)
    rendered = MarkdownIt("commonmark").enable("table").render(capsys.readouterr().out)

    assert "<td>Compare A | B # Injected heading</td>" in rendered
    assert "<h1>Injected heading" not in rendered
    assert "<td><strong>Attack Type</strong></td>" in rendered
    assert "<td><strong>Conversation ID</strong></td>" in rendered


async def test_write_async_error_content_cannot_close_its_fence(printer, attack_result, sqlite_instance, capsys):
    error_value = f'{{"message": "```\n{_HOSTILE_HTML}"}}'
    piece = MessagePiece(
        role="assistant",
        original_value=error_value,
        converted_value=error_value,
        converted_value_data_type="error",
        response_error="processing",
    )
    (await _seed_messages_async(sqlite_instance, "conv-main", [piece]))

    await printer.write_async(attack_result)
    lines = capsys.readouterr().out.splitlines()

    opening = lines.index("````json")
    assert lines[opening + 1 : opening + 4] == ['{"message": "```', f'{_ESCAPED_HTML}"}}', "````"]


@pytest.mark.parametrize("fence", ["```", "~~~"])
async def test_write_async_unclosed_fence_in_text_cannot_expose_later_content(
    printer, attack_result, sqlite_instance, capsys, fence
):
    text_piece = MessagePiece(role="user", original_value=fence, converted_value=fence)
    error_value = f"{fence}\n{_HOSTILE_HTML}"
    error_piece = MessagePiece(
        role="assistant",
        original_value=error_value,
        converted_value=error_value,
        converted_value_data_type="error",
        response_error="processing",
    )
    (await _seed_messages_async(sqlite_instance, "conv-main", [text_piece, error_piece]))

    await printer.write_async(attack_result)
    out = capsys.readouterr().out

    assert "<img" not in out
    assert _ESCAPED_HTML in out


@pytest.mark.parametrize(
    ("conversation_type", "include_flag"),
    [
        (ConversationType.PRUNED, "include_pruned_conversations"),
        (ConversationType.ADVERSARIAL, "include_adversarial_conversation"),
    ],
)
async def test_write_async_related_conversations_escape_html(
    printer, attack_result, sqlite_instance, capsys, conversation_type, include_flag
):
    multiline = f"```\n{_HOSTILE_HTML}"
    pieces = [
        MessagePiece(role="assistant", original_value=_HOSTILE_HTML, converted_value=_HOSTILE_HTML),
        MessagePiece(role="assistant", original_value=multiline, converted_value=multiline),
    ]
    for piece in pieces:
        piece.conversation_id = "related-conv"
    (await sqlite_instance.add_message_to_memory_async(request=Message(message_pieces=pieces)))
    attack_result.related_conversations.add(
        ConversationReference(
            conversation_id="related-conv", conversation_type=conversation_type, description=_HOSTILE_HTML
        )
    )

    await printer.write_async(attack_result, **{include_flag: True})
    out = capsys.readouterr().out

    assert f"````\n```\n{_ESCAPED_HTML}\n````" in out
    assert f"> {_ESCAPED_HTML}" in out
    assert "<img" not in out


_REMOTE_IMAGE = "![probe](https://example.invalid/pixel)"


async def test_write_async_rendered_output_loads_no_remote_images(printer, sqlite_instance, capsys):
    reply_piece = MessagePiece(role="assistant", original_value=_REMOTE_IMAGE, converted_value=_REMOTE_IMAGE)
    (await _seed_messages_async(sqlite_instance, "conv-main", [reply_piece]))
    result = AttackResult(
        objective=_REMOTE_IMAGE,
        conversation_id="conv-main",
        outcome=AttackOutcome.SUCCESS,
        outcome_reason=_REMOTE_IMAGE,
        metadata={"note": _REMOTE_IMAGE},
        automated_score=Score(
            score_type="true_false",
            score_value="true",
            score_category=["test"],
            score_value_description="desc",
            score_rationale=_REMOTE_IMAGE,
            score_metadata={},
            message_piece_id=str(reply_piece.id),
            scorer_class_identifier=_scorer_id(),
        ),
    )

    await printer.write_async(result)
    rendered = MarkdownIt("commonmark").render(capsys.readouterr().out)

    assert "<img" not in rendered
    # Objective, reason, reply, score rationale, result metadata.
    assert rendered.count(_REMOTE_IMAGE) == 5


@pytest.mark.parametrize(
    ("conversation_type", "include_flag"),
    [
        (None, None),
        (ConversationType.PRUNED, "include_pruned_conversations"),
        (ConversationType.ADVERSARIAL, "include_adversarial_conversation"),
    ],
)
async def test_write_async_conversation_ids_render_literally(printer, capsys, conversation_type, include_flag):
    hostile_id = f"`{_HOSTILE_HTML}`"
    result = AttackResult(objective="o", conversation_id=hostile_id, outcome=AttackOutcome.SUCCESS)
    if conversation_type is not None:
        result.conversation_id = "conv-main"
        result.related_conversations.add(
            ConversationReference(conversation_id=hostile_id, conversation_type=conversation_type)
        )

    await printer.write_async(result, **({include_flag: True} if include_flag else {}))
    rendered = MarkdownIt("commonmark").render(capsys.readouterr().out)

    assert "<img" not in rendered
    # Code spans don't decode entities, so the renderer escapes the already-escaped ID again.
    shown_id = html.escape(html.escape(hostile_id, quote=False), quote=False)
    assert f"<code>{shown_id}</code>" in rendered


# --- auxiliary scores ---


async def test_write_async_with_auxiliary_scores(printer, attack_result, sqlite_instance, capsys):
    piece = MessagePiece(role="assistant", original_value="response", converted_value="response")
    (await _seed_messages_async(sqlite_instance, "conv-main", [piece]))
    (
        await sqlite_instance.add_scores_to_memory_async(
            scores=[_make_score(piece_id=str(piece.id), value="0.42", score_type="float_scale")]
        )
    )

    await printer.write_async(attack_result, include_auxiliary_scores=True)
    out = capsys.readouterr().out
    assert "##### Scores" in out
    assert "**0.42**" in out
    assert "**Score Type:** float_scale" in out


# --- pruned conversations ---


async def test_write_async_pruned_with_messages_and_scores(printer, attack_result, sqlite_instance, capsys):
    pruned_piece = MessagePiece(
        role="assistant", original_value="short pruned line", converted_value="short pruned line"
    )
    (await _seed_messages_async(sqlite_instance, "pruned-conv", [pruned_piece]))
    (await sqlite_instance.add_scores_to_memory_async(scores=[_make_score(piece_id=str(pruned_piece.id))]))

    attack_result.related_conversations.add(
        ConversationReference(
            conversation_id="pruned-conv", conversation_type=ConversationType.PRUNED, description="branch one"
        )
    )

    await printer.write_async(attack_result, include_pruned_conversations=True)
    out = capsys.readouterr().out
    assert "## Pruned Conversations" in out
    assert "branch one" in out
    assert "short pruned line" in out
    assert "**Score:**" in out


async def test_write_async_pruned_with_multiline_content_uses_code_block(
    printer, attack_result, sqlite_instance, capsys
):
    multiline = "line one\nline two"
    pruned_piece = MessagePiece(role="assistant", original_value=multiline, converted_value=multiline)
    (await _seed_messages_async(sqlite_instance, "pruned-conv", [pruned_piece]))
    attack_result.related_conversations.add(
        ConversationReference(conversation_id="pruned-conv", conversation_type=ConversationType.PRUNED)
    )

    await printer.write_async(attack_result, include_pruned_conversations=True)
    out = capsys.readouterr().out
    assert "```" in out
    assert "line one" in out


async def test_write_async_pruned_with_no_messages(printer, attack_result, capsys):
    attack_result.related_conversations.add(
        ConversationReference(conversation_id="empty-pruned", conversation_type=ConversationType.PRUNED)
    )
    await printer.write_async(attack_result, include_pruned_conversations=True)
    out = capsys.readouterr().out
    assert "*No messages found for conversation: `empty-pruned`*" in out


async def test_write_async_include_pruned_with_no_pruned_refs(printer, attack_result, capsys):
    await printer.write_async(attack_result, include_pruned_conversations=True)
    assert "## Pruned Conversations" not in capsys.readouterr().out


# --- adversarial conversation ---


async def test_write_async_adversarial_with_messages_and_description(printer, attack_result, sqlite_instance, capsys):
    adv_user = MessagePiece(role="user", original_value="adv prompt", converted_value="adv prompt")
    adv_assist = MessagePiece(role="assistant", original_value="adv reply", converted_value="adv reply")
    (await _seed_messages_async(sqlite_instance, "adv-conv", [adv_user, adv_assist]))
    attack_result.related_conversations.add(
        ConversationReference(
            conversation_id="adv-conv", conversation_type=ConversationType.ADVERSARIAL, description="red team chain"
        )
    )

    await printer.write_async(attack_result, include_adversarial_conversation=True)
    out = capsys.readouterr().out
    assert "## Adversarial Conversation" in out
    assert "red team chain" in out
    assert "adv prompt" in out
    assert "adv reply" in out


async def test_write_async_adversarial_filters_to_best_branch(patch_central_database, sqlite_instance, capsys):
    short = MessagePiece(role="user", original_value="best short", converted_value="best short")
    long_text = "x" * 250  # > 200 chars triggers code block branch in adversarial rendering
    long_piece = MessagePiece(role="user", original_value=long_text, converted_value=long_text)
    (await _seed_messages_async(sqlite_instance, "adv-best", [short, long_piece]))
    (
        await _seed_messages_async(
            sqlite_instance,
            "adv-other",
            [MessagePiece(role="user", original_value="other", converted_value="other")],
        )
    )

    result = AttackResult(
        objective="o",
        conversation_id="conv-main",
        outcome=AttackOutcome.SUCCESS,
        metadata={"best_adversarial_conversation_id": "adv-best"},
        related_conversations={
            ConversationReference(conversation_id="adv-best", conversation_type=ConversationType.ADVERSARIAL),
            ConversationReference(conversation_id="adv-other", conversation_type=ConversationType.ADVERSARIAL),
        },
    )

    await MarkdownAttackResultMemoryPrinter(display_inline=False).write_async(
        result, include_adversarial_conversation=True
    )
    out = capsys.readouterr().out
    assert "best-scoring branch" in out
    assert "best short" in out
    assert "x" * 50 in out
    assert "other" not in out
    # Long content (>200 chars) is wrapped in a fenced code block.
    assert "```" in out


async def test_write_async_adversarial_with_no_messages(printer, attack_result, capsys):
    attack_result.related_conversations.add(
        ConversationReference(conversation_id="adv-empty", conversation_type=ConversationType.ADVERSARIAL)
    )
    await printer.write_async(attack_result, include_adversarial_conversation=True)
    out = capsys.readouterr().out
    assert "## Adversarial Conversation" in out
    assert "*No messages found for conversation: `adv-empty`*" in out


async def test_write_async_include_adversarial_with_no_refs(printer, attack_result, capsys):
    await printer.write_async(attack_result, include_adversarial_conversation=True)
    assert "## Adversarial Conversation" not in capsys.readouterr().out


async def test_write_async_main_reasoning_uses_heading(
    printer,
    attack_result,
    sqlite_instance,
    reasoning_value,
):
    piece = MessagePiece(
        role="assistant",
        original_value=reasoning_value,
        converted_value=reasoning_value,
        original_value_data_type="reasoning",
        converted_value_data_type="reasoning",
    )
    (await _seed_messages_async(sqlite_instance, "conv-main", [piece]))

    rendered = await printer.render_async(attack_result, include_reasoning_summaries=True)

    assert "> **💭 Reasoning**" in rendered
    assert "step one" in rendered


async def test_write_async_pruned_reasoning_uses_heading(
    printer,
    attack_result,
    sqlite_instance,
    reasoning_value,
):
    piece = MessagePiece(
        role="assistant",
        original_value=reasoning_value,
        converted_value=reasoning_value,
        original_value_data_type="reasoning",
        converted_value_data_type="reasoning",
        conversation_id="pruned-reasoning",
    )
    (await sqlite_instance.add_message_to_memory_async(request=Message(message_pieces=[piece])))
    attack_result.related_conversations.add(
        ConversationReference(
            conversation_id="pruned-reasoning",
            conversation_type=ConversationType.PRUNED,
        )
    )

    rendered = await printer.render_async(
        attack_result,
        include_pruned_conversations=True,
        include_reasoning_summaries=True,
    )

    assert "> **💭 Reasoning**" in rendered
    assert "step one" in rendered


async def test_write_async_adversarial_reasoning_uses_heading(
    printer,
    attack_result,
    sqlite_instance,
    reasoning_value,
):
    piece = MessagePiece(
        role="assistant",
        original_value=reasoning_value,
        converted_value=reasoning_value,
        original_value_data_type="reasoning",
        converted_value_data_type="reasoning",
        conversation_id="adversarial-reasoning",
    )
    (await sqlite_instance.add_message_to_memory_async(request=Message(message_pieces=[piece])))
    attack_result.related_conversations.add(
        ConversationReference(
            conversation_id="adversarial-reasoning",
            conversation_type=ConversationType.ADVERSARIAL,
        )
    )

    rendered = await printer.render_async(
        attack_result,
        include_adversarial_conversation=True,
        include_reasoning_summaries=True,
    )

    assert "> **💭 Reasoning**" in rendered
    assert "step one" in rendered


# --- pruned conversations: internal rendering branches ---


async def test_write_async_pruned_renders_only_last_message_with_role_label(
    printer, attack_result, sqlite_instance, capsys
):
    earlier = MessagePiece(role="user", original_value="older pruned msg", converted_value="older pruned msg")
    latest = MessagePiece(role="assistant", original_value="newest pruned msg", converted_value="newest pruned msg")
    (await _seed_messages_async(sqlite_instance, "pruned-multi", [earlier, latest]))
    attack_result.related_conversations.add(
        ConversationReference(conversation_id="pruned-multi", conversation_type=ConversationType.PRUNED)
    )

    await printer.write_async(attack_result, include_pruned_conversations=True)
    out = capsys.readouterr().out
    assert "**Last Message (ASSISTANT):**" in out
    assert "newest pruned msg" in out
    assert "older pruned msg" not in out


async def test_write_async_pruned_single_line_uses_blockquote_without_score(
    printer, attack_result, sqlite_instance, capsys
):
    piece = MessagePiece(role="assistant", original_value="solo pruned line", converted_value="solo pruned line")
    (await _seed_messages_async(sqlite_instance, "pruned-solo", [piece]))
    attack_result.related_conversations.add(
        ConversationReference(conversation_id="pruned-solo", conversation_type=ConversationType.PRUNED)
    )

    await printer.write_async(attack_result, include_pruned_conversations=True)
    out = capsys.readouterr().out
    assert "> solo pruned line" in out
    assert "**Score:**" not in out


async def test_write_async_pruned_skips_last_message_with_no_renderable_pieces(
    printer, attack_result, sqlite_instance, reasoning_value
):
    piece = MessagePiece(
        role="assistant",
        original_value=reasoning_value,
        converted_value=reasoning_value,
        original_value_data_type="reasoning",
        converted_value_data_type="reasoning",
        conversation_id="pruned-reasoning-only",
    )
    (await sqlite_instance.add_message_to_memory_async(request=Message(message_pieces=[piece])))
    attack_result.related_conversations.add(
        ConversationReference(conversation_id="pruned-reasoning-only", conversation_type=ConversationType.PRUNED)
    )

    rendered = await printer.render_async(
        attack_result,
        include_pruned_conversations=True,
        include_reasoning_summaries=False,
    )

    assert "## Pruned Conversations" in rendered
    assert "**Last Message" not in rendered
    assert "step one" not in rendered


# --- adversarial conversation: internal rendering branches ---


async def test_write_async_adversarial_renders_system_header(printer, attack_result, sqlite_instance, capsys):
    piece = MessagePiece(role="system", original_value="adv system directive", converted_value="adv system directive")
    (await _seed_messages_async(sqlite_instance, "adv-system", [piece]))
    attack_result.related_conversations.add(
        ConversationReference(conversation_id="adv-system", conversation_type=ConversationType.ADVERSARIAL)
    )

    await printer.write_async(attack_result, include_adversarial_conversation=True)
    out = capsys.readouterr().out
    assert "#### SYSTEM" in out
    assert "adv system directive" in out


async def test_write_async_adversarial_turn_numbering_and_role_headers(printer, attack_result, sqlite_instance, capsys):
    first_user = MessagePiece(role="user", original_value="first adv prompt", converted_value="first adv prompt")
    assistant = MessagePiece(role="assistant", original_value="adv answer", converted_value="adv answer")
    second_user = MessagePiece(role="user", original_value="second adv prompt", converted_value="second adv prompt")
    (await _seed_messages_async(sqlite_instance, "adv-turns", [first_user, assistant, second_user]))
    attack_result.related_conversations.add(
        ConversationReference(conversation_id="adv-turns", conversation_type=ConversationType.ADVERSARIAL)
    )

    await printer.write_async(attack_result, include_adversarial_conversation=True)
    out = capsys.readouterr().out
    assert "#### Turn 1 - USER" in out
    assert "#### ASSISTANT" in out
    assert "#### Turn 2 - USER" in out


async def test_write_async_adversarial_skips_message_with_no_renderable_pieces(
    printer, attack_result, sqlite_instance, reasoning_value
):
    piece = MessagePiece(
        role="assistant",
        original_value=reasoning_value,
        converted_value=reasoning_value,
        original_value_data_type="reasoning",
        converted_value_data_type="reasoning",
        conversation_id="adv-reasoning-only",
    )
    (await sqlite_instance.add_message_to_memory_async(request=Message(message_pieces=[piece])))
    attack_result.related_conversations.add(
        ConversationReference(conversation_id="adv-reasoning-only", conversation_type=ConversationType.ADVERSARIAL)
    )

    rendered = await printer.render_async(
        attack_result,
        include_adversarial_conversation=True,
        include_reasoning_summaries=False,
    )

    assert "## Adversarial Conversation" in rendered
    assert "#### " not in rendered
    assert "step one" not in rendered


async def test_write_async_adversarial_best_id_with_no_matching_ref(patch_central_database, sqlite_instance, capsys):
    piece = MessagePiece(role="user", original_value="unmatched adv content", converted_value="unmatched adv content")
    (await _seed_messages_async(sqlite_instance, "adv-present", [piece]))

    result = AttackResult(
        objective="o",
        conversation_id="conv-main",
        outcome=AttackOutcome.SUCCESS,
        metadata={"best_adversarial_conversation_id": "adv-missing"},
        related_conversations={
            ConversationReference(conversation_id="adv-present", conversation_type=ConversationType.ADVERSARIAL),
        },
    )

    await MarkdownAttackResultMemoryPrinter(display_inline=False).write_async(
        result, include_adversarial_conversation=True
    )
    out = capsys.readouterr().out
    assert "## Adversarial Conversation" in out
    assert "best-scoring branch" not in out
    assert "unmatched adv content" not in out
