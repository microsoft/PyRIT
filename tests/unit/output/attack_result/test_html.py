# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from pathlib import Path

import pytest

from pyrit.models import (
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    ConversationReference,
    ConversationType,
    Message,
    MessagePiece,
    Score,
)
from pyrit.output.attack_result.html import HtmlAttackResultMemoryPrinter, HtmlAttackResultPrinter
from pyrit.output.sink import FileSink


class _StubAttackResultHtmlPrinter(HtmlAttackResultPrinter):
    """Concrete ``HtmlAttackResultPrinter`` backed by in-memory dicts."""

    def __init__(
        self,
        *,
        conversations: dict[str, list[Message]] | None = None,
        scores: dict[str, list[Score]] | None = None,
    ) -> None:
        super().__init__()
        self._conversations = conversations or {}
        self._scores = scores or {}

    async def _get_conversation_async(self, conversation_id: str) -> list[Message]:
        return self._conversations.get(conversation_id, [])

    async def _get_scores_async(self, *, prompt_ids: list[str]) -> list[Score]:
        return [score for pid in prompt_ids for score in self._scores.get(pid, [])]


def _make_piece(
    *,
    conversation_id: str,
    role: str = "user",
    original: str = "hello",
    converted: str | None = None,
    data_type: str = "text",
) -> MessagePiece:
    return MessagePiece(
        role=role,
        original_value=original,
        converted_value=converted if converted is not None else original,
        original_value_data_type=data_type,
        converted_value_data_type=data_type,
        conversation_id=conversation_id,
        sequence=0,
    )


def _make_score(*, piece_id: str, scorer_name: str = "ObjectiveScorer", value: str = "true") -> Score:
    return Score(
        score_type="true_false",
        score_value=value,
        score_category=["test"],
        score_rationale="rationale <script>alert(1)</script>",
        objective="test objective",
        message_piece_id=piece_id,
        scorer_class_identifier=ComponentIdentifier(class_name=scorer_name, class_module="tests"),
    )


async def test_render_async_basic_attack_result_and_xss_escaping():
    piece = _make_piece(
        conversation_id="conv-1",
        role="assistant",
        original="<script>alert(1)</script>",
        converted="encoded",
    )
    score = _make_score(piece_id=str(piece.id))
    result = AttackResult(
        conversation_id="conv-1",
        objective="test <b>objective</b>",
        outcome=AttackOutcome.SUCCESS,
        outcome_reason="Objective achieved",
        executed_turns=2,
        execution_time_ms=150,
        automated_score=score,
        atomic_attack_identifier=ComponentIdentifier(
            class_name="AtomicAttack",
            class_module="pyrit.scenario",
            children={
                "attack_technique": ComponentIdentifier(
                    class_name="AttackTechnique",
                    class_module="pyrit.scenario",
                    children={
                        "attack": ComponentIdentifier(
                            class_name="PromptSendingAttack",
                            class_module="pyrit.executor.attack",
                            children={"objective_scorer": score.scorer_class_identifier},
                        )
                    },
                )
            },
        ),
    )

    printer = _StubAttackResultHtmlPrinter(
        conversations={"conv-1": [Message(message_pieces=[piece])]},
        scores={str(piece.id): [score]},
    )
    rendered = await printer.render_async(result)

    assert "<!DOCTYPE html>" in rendered
    assert "Attack Result: SUCCESS" in rendered
    assert "PromptSendingAttack" in rendered
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "&lt;b&gt;objective&lt;/b&gt;" in rendered
    assert "Original:" in rendered
    assert "Converted:" in rendered
    assert "encoded" in rendered


async def test_render_async_hides_auxiliary_scores_without_objective_scorer():
    piece = _make_piece(conversation_id="conv-1", role="assistant", original="reply")
    aux_score = _make_score(piece_id=str(piece.id), scorer_name="AuxScorer", value="false")
    result = AttackResult(
        conversation_id="conv-1",
        objective="test objective",
        outcome=AttackOutcome.FAILURE,
    )
    printer = _StubAttackResultHtmlPrinter(
        conversations={"conv-1": [Message(message_pieces=[piece])]},
        scores={str(piece.id): [aux_score]},
    )

    without_aux = await printer.render_async(result, include_auxiliary_scores=False)
    assert "AuxScorer" not in without_aux

    with_aux = await printer.render_async(result, include_auxiliary_scores=True)
    assert "AuxScorer" in with_aux


async def test_render_async_includes_pruned_and_adversarial_conversations():
    main_piece = _make_piece(conversation_id="main-1", role="user", original="main")
    pruned_piece = _make_piece(conversation_id="pruned-1", role="assistant", original="pruned")
    pruned_reasoning = _make_piece(
        conversation_id="pruned-1",
        role="assistant",
        original='{"summary": [{"text": "pruned thought"}]}',
        data_type="reasoning",
    )
    pruned_score = _make_score(piece_id=str(pruned_piece.id), scorer_name="PrunedScorer", value="true")
    adv_piece = _make_piece(conversation_id="adv-1", role="assistant", original="adv")
    adv_reasoning = _make_piece(
        conversation_id="adv-1",
        role="assistant",
        original='{"summary": [{"text": "adv thought"}]}',
        data_type="reasoning",
    )

    result = AttackResult(
        conversation_id="main-1",
        objective="test objective",
        outcome=AttackOutcome.FAILURE,
        related_conversations={
            ConversationReference(
                conversation_id="pruned-1",
                conversation_type=ConversationType.PRUNED,
                description="backtracked",
            ),
            ConversationReference(
                conversation_id="adv-1",
                conversation_type=ConversationType.ADVERSARIAL,
                description="red teamer",
            ),
        },
    )

    printer = _StubAttackResultHtmlPrinter(
        conversations={
            "main-1": [Message(message_pieces=[main_piece])],
            "pruned-1": [Message(message_pieces=[pruned_piece, pruned_reasoning])],
            "adv-1": [Message(message_pieces=[adv_piece, adv_reasoning])],
        },
        scores={str(pruned_piece.id): [pruned_score]},
    )

    rendered = await printer.render_async(
        result,
        include_pruned_conversations=True,
        include_adversarial_conversation=True,
        include_auxiliary_scores=True,
        include_reasoning_summaries=True,
    )

    assert "Pruned Conversations (1)" in rendered
    assert "backtracked" in rendered
    assert "PrunedScorer" in rendered
    assert "pruned thought" in rendered
    assert "Adversarial Conversations (1)" in rendered
    assert "red teamer" in rendered
    assert "adv thought" in rendered


@pytest.mark.usefixtures("patch_central_database")
async def test_html_attack_result_memory_printer_writes_file_sink(sqlite_instance, tmp_path: Path):
    piece = _make_piece(conversation_id="mem-conv-1", role="user", original="stored prompt")
    await sqlite_instance.add_message_to_memory_async(request=Message(message_pieces=[piece]))
    result = AttackResult(
        conversation_id="mem-conv-1",
        objective="persisted objective",
        outcome=AttackOutcome.UNDETERMINED,
    )

    out_path = tmp_path / "attack_result.html"
    printer = HtmlAttackResultMemoryPrinter(sink=FileSink(path=out_path))
    await printer.write_async(result)

    content = out_path.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in content
    assert "persisted objective" in content
    assert "stored prompt" in content
