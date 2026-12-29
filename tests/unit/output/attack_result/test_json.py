# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json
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
from pyrit.models._json_report_types import MessageInfo, RegularPieceInfo
from pyrit.output import FileSink
from pyrit.output.attack_result.json import JsonAttackResultMemoryPrinter, JsonAttackResultPrinter


class _StubAttackResultJsonPrinter(JsonAttackResultPrinter):
    """Concrete ``JsonAttackResultPrinter`` backed by in-memory dicts."""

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


def _make_piece(*, conversation_id: str, role: str = "user", text: str = "hello") -> MessagePiece:
    return MessagePiece(
        role=role,
        original_value=text,
        conversation_id=conversation_id,
        sequence=0,
    )


def _first_regular_piece(messages: list[MessageInfo]) -> RegularPieceInfo:
    piece = messages[0]["pieces"][0]
    assert piece["data_type"] != "reasoning"
    return piece


def _make_score(*, piece_id: str, scorer_name: str = "ObjectiveScorer", value: str = "true") -> Score:
    return Score(
        score_type="true_false",
        score_value=value,
        score_category=["test"],
        score_rationale="rationale",
        objective="test objective",
        message_piece_id=piece_id,
        scorer_class_identifier=ComponentIdentifier(class_name=scorer_name, class_module="tests"),
    )


def _make_atomic_attack_identifier(*, objective_scorer: ComponentIdentifier) -> ComponentIdentifier:
    return ComponentIdentifier(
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
                        children={"objective_scorer": objective_scorer},
                    )
                },
            )
        },
    )


async def test_render_async_basic_attack_result():
    piece = _make_piece(conversation_id="conv-1", role="assistant", text="reply")
    score = _make_score(piece_id=str(piece.id))
    result = AttackResult(
        conversation_id="conv-1",
        objective="test objective",
        outcome=AttackOutcome.SUCCESS,
        outcome_reason="Objective achieved",
        executed_turns=2,
        execution_time_ms=150,
        automated_score=score,
        metadata={"best_adversarial_conversation_id": "adv-2", "nodes_explored": 3},
        atomic_attack_identifier=ComponentIdentifier(
            class_name="AtomicAttack",
            class_module="pyrit.scenario",
            children={
                "attack_technique": ComponentIdentifier(
                    class_name="AttackTechnique",
                    class_module="pyrit.scenario",
                    children={
                        "attack": ComponentIdentifier(
                            class_name="PromptSendingAttack", class_module="pyrit.executor.attack"
                        )
                    },
                )
            },
        ),
    )

    printer = _StubAttackResultJsonPrinter(
        conversations={"conv-1": [Message(message_pieces=[piece])]},
        scores={str(piece.id): [score]},
    )
    rendered = await printer.render_async(result)
    parsed = json.loads(rendered)

    assert parsed["attack_result_id"] == result.attack_result_id
    assert parsed["objective"] == "test objective"
    assert parsed["outcome"] == "success"
    assert parsed["outcome_reason"] == "Objective achieved"
    assert parsed["executed_turns"] == 2
    assert parsed["execution_time_ms"] == 150
    assert parsed["metadata"]["best_adversarial_conversation_id"] == "adv-2"
    assert parsed["metadata"]["nodes_explored"] == 3
    assert parsed["attack_identifier"]["class_name"] == "PromptSendingAttack"
    assert parsed["last_score"]["scorer"] == "ObjectiveScorer"
    assert len(parsed["messages"]) == 1
    assert parsed["messages"][0]["pieces"][0]["original_value"] == "reply"
    assert "pruned_conversations" not in parsed
    assert "adversarial_conversations" not in parsed


async def test_render_async_forwards_include_options():
    conversations: dict[str, list[Message]] = {}
    scores: dict[str, list[Score]] = {}
    for conversation_id in ("main-1", "pruned-1", "adv-1"):
        reasoning = MessagePiece(
            role="assistant",
            original_value=json.dumps({"summary": [{"text": "thinking"}]}),
            original_value_data_type="reasoning",
            conversation_id=conversation_id,
            sequence=0,
        )
        reply = _make_piece(conversation_id=conversation_id, role="assistant", text=conversation_id)
        conversations[conversation_id] = [Message(message_pieces=[reasoning, reply])]
        scores[str(reply.id)] = [_make_score(piece_id=str(reply.id), scorer_name="AuxScorer")]
    result = AttackResult(
        conversation_id="main-1",
        objective="test objective",
        outcome=AttackOutcome.FAILURE,
        related_conversations={
            ConversationReference(conversation_id="pruned-1", conversation_type=ConversationType.PRUNED),
            ConversationReference(conversation_id="adv-1", conversation_type=ConversationType.ADVERSARIAL),
        },
    )

    rendered = await _StubAttackResultJsonPrinter(conversations=conversations, scores=scores).render_async(
        result,
        include_auxiliary_scores=True,
        include_pruned_conversations=True,
        include_adversarial_conversation=True,
        include_reasoning_summaries=True,
    )
    parsed = json.loads(rendered)

    pruned = parsed["pruned_conversations"][0]
    adversarial = parsed["adversarial_conversations"][0]
    for messages, text in (
        (parsed["messages"], "main-1"),
        (pruned["messages"], "pruned-1"),
        (adversarial["messages"], "adv-1"),
    ):
        reasoning_piece, reply_piece = messages[0]["pieces"]
        assert reasoning_piece["reasoning_summary"] == "thinking"
        assert reply_piece["original_value"] == text
    assert [s["scorer"] for s in parsed["messages"][0]["pieces"][1]["scores"]] == ["AuxScorer"]


async def test_build_async_filters_auxiliary_scores_by_default():
    piece = _make_piece(conversation_id="conv-1", role="assistant", text="reply")
    obj_score = _make_score(piece_id=str(piece.id), scorer_name="ObjectiveScorer")
    aux_score = _make_score(piece_id=str(piece.id), scorer_name="AuxScorer", value="false")
    result = AttackResult(
        conversation_id="conv-1",
        objective="test objective",
        outcome=AttackOutcome.SUCCESS,
        automated_score=obj_score,
        atomic_attack_identifier=_make_atomic_attack_identifier(objective_scorer=obj_score.scorer_class_identifier),
    )

    printer = _StubAttackResultJsonPrinter(
        conversations={"conv-1": [Message(message_pieces=[piece])]},
        scores={str(piece.id): [obj_score, aux_score]},
    )

    without_aux = await printer.build_async(result, include_auxiliary_scores=False)
    assert [s["scorer"] for s in _first_regular_piece(without_aux["messages"])["scores"]] == ["ObjectiveScorer"]

    with_aux = await printer.build_async(result, include_auxiliary_scores=True)
    assert [s["scorer"] for s in _first_regular_piece(with_aux["messages"])["scores"]] == [
        "ObjectiveScorer",
        "AuxScorer",
    ]


async def test_build_async_includes_pruned_and_adversarial_conversations():
    main_piece = _make_piece(conversation_id="main-1", role="user", text="main")
    pruned_piece = _make_piece(conversation_id="pruned-1", role="user", text="pruned")
    adv_piece = _make_piece(conversation_id="adv-1", role="user", text="adv")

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

    printer = _StubAttackResultJsonPrinter(
        conversations={
            "main-1": [Message(message_pieces=[main_piece])],
            "pruned-1": [Message(message_pieces=[pruned_piece])],
            "adv-1": [Message(message_pieces=[adv_piece])],
        }
    )

    payload = await printer.build_async(
        result,
        include_pruned_conversations=True,
        include_adversarial_conversation=True,
    )

    assert len(payload["pruned_conversations"]) == 1
    assert payload["pruned_conversations"][0]["conversation_id"] == "pruned-1"
    assert payload["pruned_conversations"][0]["description"] == "backtracked"
    assert _first_regular_piece(payload["pruned_conversations"][0]["messages"])["original_value"] == "pruned"

    assert len(payload["adversarial_conversations"]) == 1
    assert payload["adversarial_conversations"][0]["conversation_id"] == "adv-1"
    assert payload["adversarial_conversations"][0]["description"] == "red teamer"
    assert _first_regular_piece(payload["adversarial_conversations"][0]["messages"])["original_value"] == "adv"


async def test_build_async_shows_only_objective_scores_on_pruned_and_none_on_adversarial():
    pruned_piece = _make_piece(conversation_id="pruned-1", role="assistant", text="pruned")
    adv_piece = _make_piece(conversation_id="adv-1", role="assistant", text="adv")
    obj_score = _make_score(piece_id=str(pruned_piece.id), scorer_name="ObjectiveScorer", value="false")
    aux_score = _make_score(piece_id=str(pruned_piece.id), scorer_name="AuxScorer")
    adv_score = _make_score(piece_id=str(adv_piece.id), scorer_name="ObjectiveScorer")
    result = AttackResult(
        conversation_id="",
        objective="test objective",
        outcome=AttackOutcome.FAILURE,
        atomic_attack_identifier=_make_atomic_attack_identifier(objective_scorer=obj_score.scorer_class_identifier),
        related_conversations={
            ConversationReference(conversation_id="pruned-1", conversation_type=ConversationType.PRUNED),
            ConversationReference(conversation_id="adv-1", conversation_type=ConversationType.ADVERSARIAL),
        },
    )
    printer = _StubAttackResultJsonPrinter(
        conversations={
            "pruned-1": [Message(message_pieces=[pruned_piece])],
            "adv-1": [Message(message_pieces=[adv_piece])],
        },
        scores={str(pruned_piece.id): [obj_score, aux_score], str(adv_piece.id): [adv_score]},
    )

    payload = await printer.build_async(
        result, include_pruned_conversations=True, include_adversarial_conversation=True
    )

    pruned = _first_regular_piece(payload["pruned_conversations"][0]["messages"])
    assert [s["scorer"] for s in pruned["scores"]] == ["ObjectiveScorer"]
    assert "scores" not in _first_regular_piece(payload["adversarial_conversations"][0]["messages"])


async def test_build_async_orders_related_conversations_by_id():
    result = AttackResult(
        conversation_id="",
        objective="test objective",
        outcome=AttackOutcome.FAILURE,
        related_conversations={
            ConversationReference(
                conversation_id=f"{conversation_type.value}-{number}", conversation_type=conversation_type
            )
            for conversation_type in (ConversationType.PRUNED, ConversationType.ADVERSARIAL)
            for number in range(8)
        },
    )

    payload = await _StubAttackResultJsonPrinter().build_async(
        result, include_pruned_conversations=True, include_adversarial_conversation=True
    )

    pruned_ids = [conversation["conversation_id"] for conversation in payload["pruned_conversations"]]
    adversarial_ids = [conversation["conversation_id"] for conversation in payload["adversarial_conversations"]]
    assert pruned_ids == [f"pruned-{number}" for number in range(8)]
    assert adversarial_ids == [f"adversarial-{number}" for number in range(8)]


@pytest.mark.usefixtures("patch_central_database")
async def test_json_attack_result_memory_printer_writes_file_sink(sqlite_instance, tmp_path: Path):
    piece = _make_piece(conversation_id="mem-conv-1", role="user", text="stored prompt")
    await sqlite_instance.add_message_to_memory_async(request=Message(message_pieces=[piece]))
    result = AttackResult(
        conversation_id="mem-conv-1",
        objective="persisted objective",
        outcome=AttackOutcome.UNDETERMINED,
    )

    out_path = tmp_path / "attack_result.json"
    printer = JsonAttackResultMemoryPrinter(sink=FileSink(path=out_path))
    await printer.write_async(result)

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["objective"] == "persisted objective"
    assert parsed["outcome"] == "undetermined"
    assert parsed["messages"][0]["pieces"][0]["original_value"] == "stored prompt"


async def test_build_async_hides_auxiliary_scores_without_objective_scorer():
    piece = _make_piece(conversation_id="conv-1", role="assistant", text="reply")
    aux_score = _make_score(piece_id=str(piece.id), scorer_name="AuxScorer", value="false")
    result = AttackResult(
        conversation_id="conv-1",
        objective="test objective",
        outcome=AttackOutcome.FAILURE,
    )
    printer = _StubAttackResultJsonPrinter(
        conversations={"conv-1": [Message(message_pieces=[piece])]},
        scores={str(piece.id): [aux_score]},
    )

    without_aux = await printer.build_async(result, include_auxiliary_scores=False)
    assert "scores" not in without_aux["messages"][0]["pieces"][0]

    with_aux = await printer.build_async(result, include_auxiliary_scores=True)
    assert [s["scorer"] for s in _first_regular_piece(with_aux["messages"])["scores"]] == ["AuxScorer"]


@pytest.mark.usefixtures("patch_central_database")
async def test_json_attack_result_memory_printer_shares_custom_score_printer(sqlite_instance):
    class _CustomScorePrinter:
        def build(self, score: Score) -> dict[str, object]:
            return {"custom_scorer": score.scorer_class_identifier.class_name}

    piece = _make_piece(conversation_id="mem-conv-2", role="assistant", text="reply")
    score = _make_score(piece_id=str(piece.id), scorer_name="CustomTarget")
    await sqlite_instance.add_message_to_memory_async(request=Message(message_pieces=[piece]))
    await sqlite_instance.add_scores_to_memory_async(scores=[score])
    result = AttackResult(
        conversation_id="mem-conv-2",
        objective="custom score printer",
        outcome=AttackOutcome.SUCCESS,
        automated_score=score,
    )

    printer = JsonAttackResultMemoryPrinter(score_printer=_CustomScorePrinter())  # type: ignore[arg-type]
    payload = await printer.build_async(result, include_auxiliary_scores=True)

    assert payload["last_score"] == {"custom_scorer": "CustomTarget"}
    assert _first_regular_piece(payload["messages"])["scores"] == [{"custom_scorer": "CustomTarget"}]
