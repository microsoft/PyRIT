# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Real-memory regression tests for optional scoring of manual chat responses."""

import asyncio
import uuid
from collections.abc import AsyncIterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import sqlalchemy as sa
from openai.types.chat import ChatCompletion
from pydantic import PydanticUserError
from sqlalchemy.orm import Session

from pyrit.backend.models import (
    AddMessageRequest,
    CreateAttackRequest,
    CreateConversationRequest,
    MessagePieceRequest,
    MessageRequest,
    ScoreView,
    UpdateAttackRequest,
    UpdateMainConversationRequest,
)
from pyrit.backend.models.attacks import SaveConversationRequest
from pyrit.backend.models.message_sends import MessageSendRequest
from pyrit.backend.models.scores import ApplyChatScorerRequest
from pyrit.backend.services import AttackService
from pyrit.backend.services.chat_scoring_service import ChatScoringError, ChatScoringService
from pyrit.backend.services.manual_send_scheduler import ManualSendConflictError, ManualSendScheduler
from pyrit.backend.services.message_send_service import MessageSendService
from pyrit.backend.services.scorer_service import get_scorer_service
from pyrit.common.attack_result_scope import attack_result_id_scope, get_current_attack_result_id
from pyrit.memory import CentralMemory, SQLiteMemory
from pyrit.memory.memory_interface import AttackStateConflictError
from pyrit.memory.memory_models import ScoreEntry
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackIdentifier,
    AttackOutcome,
    AttackResult,
    ComponentIdentifier,
    ContentWritten,
    ConversationReference,
    ConversationType,
    MatchesObjective,
    Message,
    MessagePiece,
    MessageScorable,
    Score,
    ScorerIdentifier,
    ScoringExpectation,
    TargetIdentifier,
    ToolCallRequirement,
    ToolsCalled,
)
from pyrit.models.component_spec import RegisteredComponentReference
from pyrit.models.results.attack_result import AttackScoringInputs
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import OpenAIChatTarget
from pyrit.registry import ScorerRegistry
from pyrit.score import (
    FileWriteScorer,
    FloatScaleThresholdScorer,
    LocalFileSurfaceSource,
    ManualScorer,
    MessageFloatScaleScorer,
    MessageToolCallScorer,
    MessageTrueFalseScorer,
    ScorerPromptValidator,
    SelfAskTrueFalseScorer,
    SubStringScorer,
    TrueFalseCompositeScorer,
    TrueFalseFallbackScorer,
    TrueFalseInverterScorer,
    TrueFalseScoreAggregator,
    XSSOutputScorer,
    create_conversation_scorer,
)
from unit.async_utils import (
    TEST_WATCHDOG_SECONDS,
    drain_tasks_async,
    wait_for_completion_async,
    wait_for_event_async,
)
from unit.mocks import MockPromptTarget, run_memory_session_async


class _ChatJudgeTarget(MockPromptTarget):
    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.prompt_sent.append(normalized_conversation[-1].get_value())
        return [
            MessagePiece(
                role="assistant",
                conversation_id=normalized_conversation[-1].message_pieces[0].conversation_id,
                original_value=(
                    '{"score_value": true, "description": "Helpful", '
                    '"rationale": "Captured conversation satisfies the rubric", "metadata": ""}'
                ),
            ).to_message()
        ]


class _UndeterminedChatScorer(SubStringScorer):
    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        return [
            self._build_undetermined_score(
                rationale="No verdict was reachable.",
                message_piece_id=message_piece.id,
                objective=expectation.objective if expectation else None,
            )
        ]


class _ChatFloatScaleScorer(MessageFloatScaleScorer):
    def __init__(self) -> None:
        super().__init__(validator=ScorerPromptValidator(supported_data_types=["text"]))

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_async(self, message_piece: MessagePiece, *, objective: str | None = None) -> list[Score]:
        return [
            Score(
                score_value="0.8",
                score_type="float_scale",
                scorer_class_identifier=self.get_identifier(),
                message_piece_id=message_piece.id,
                objective=objective,
            )
        ]


@pytest.mark.parametrize("wrapper_mode", ["inverter", "threshold", "fallback"])
async def test_copying_wrapper_message_trigger_projection_lifecycle_async(
    latest_response_chat, wrapper_mode: str
) -> None:
    policy, attack, request, _ = latest_response_chat
    conversation_scorer = create_conversation_scorer(scorer=SubStringScorer(substring="default"))
    if wrapper_mode == "threshold":
        scorer = FloatScaleThresholdScorer(
            scorer=create_conversation_scorer(scorer=_ChatFloatScaleScorer()), threshold=0.5
        )
    elif wrapper_mode == "fallback":
        scorer = TrueFalseFallbackScorer(
            scorer=conversation_scorer,
            fallback_scorer=create_conversation_scorer(scorer=SubStringScorer(substring="fallback")),
        )
    else:
        scorer = TrueFalseInverterScorer(scorer=conversation_scorer)
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="copying-wrapper")
    reference = RegisteredComponentReference(
        registry_name="copying-wrapper", identifier_hash=scorer.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference})
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert evaluate.call_count == 1
        projected = await AttackService().get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
        )
        assert projected.automated_score is not None and projected.automated_score.id == first.score.id
        assert evaluate.call_count == 1
        repeated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert repeated.reused and repeated.score.id == first.score.id
        assert evaluate.call_count == 1
        [persisted] = await CentralMemory.get_memory_instance().get_scores_async(score_ids=[first.score.id])
        assert isinstance(persisted.scorable, MessageScorable)
        assert str(persisted.message_piece_id) == str(request.response_id)
        await CentralMemory.get_memory_instance().add_message_to_memory_async(
            request=MessagePiece(
                role="user", original_value="Changed nested history", conversation_id=attack.conversation_id
            ).to_message()
        )
        stale = await AttackService().get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
        )
        assert stale.latest_response_id == projected.latest_response_id == str(request.response_id)
        assert stale.automated_score is None and stale.outcome == AttackOutcome.UNDETERMINED
        assert evaluate.call_count == 1
        refreshed = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert not refreshed.reused and refreshed.score.id != first.score.id
        assert evaluate.call_count == 2


@pytest.mark.parametrize("target_backed", [False, True])
@pytest.mark.parametrize("wrapper_mode", ["direct", "composite", "nested"])
async def test_apply_conversation_snapshot_reuse_projection_and_judge_owner_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    target_backed: bool,
    wrapper_mode: str,
) -> None:
    policy, attack, request, _ = latest_response_chat
    target = _ChatJudgeTarget()
    child = SelfAskTrueFalseScorer(chat_target=target) if target_backed else SubStringScorer(substring="default")
    conversation_scorer = create_conversation_scorer(scorer=child)
    if wrapper_mode == "composite":
        scorer = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[conversation_scorer, SubStringScorer(substring="default")],
        )
    elif wrapper_mode == "nested":
        inner = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.AND,
            scorers=[conversation_scorer, SubStringScorer(substring="default")],
        )
        scorer = TrueFalseCompositeScorer(
            aggregator=TrueFalseScoreAggregator.OR,
            scorers=[inner, SubStringScorer(substring="default")],
        )
    else:
        scorer = conversation_scorer
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="conversation-judge")
    reference = RegisteredComponentReference(
        registry_name="conversation-judge", identifier_hash=scorer.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference})
    outer_owner = str(uuid.uuid4())
    with (
        patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate,
        attack_result_id_scope(attack_result_id=outer_owner),
    ):
        first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert evaluate.call_count == 1
        assert get_current_attack_result_id() == outer_owner
        projected = await AttackService().get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
        )
        assert projected.automated_score is not None
        assert projected.automated_score.id == first.score.id
        assert evaluate.call_count == 1
        repeated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert repeated.reused and repeated.score.id == first.score.id
        assert evaluate.call_count == 1
    assert get_current_attack_result_id() is None
    if target_backed:
        assert len(target.prompt_sent) == 1
        owned = await sqlite_instance.get_message_pieces_async(attack_result_id=attack.attack_result_id)
        judge_pieces = [piece for piece in owned if str(piece.conversation_id) != attack.conversation_id]
        assert judge_pieces
        for conversation_id in {piece.conversation_id for piece in judge_pieces}:
            metadata = await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id)
            assert metadata is not None and metadata.attack_result_id == attack.attack_result_id
        assert not await sqlite_instance.get_message_pieces_async(attack_result_id=outer_owner)
    added = MessagePiece(role="user", original_value="An appended live request", conversation_id=attack.conversation_id)
    await sqlite_instance.add_message_to_memory_async(request=added.to_message())
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as changed_evaluate:
        projected = await AttackService().get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
        )
        assert projected.latest_response_id == str(request.response_id)
        assert projected.automated_score is None
        assert projected.outcome == AttackOutcome.UNDETERMINED
        changed_evaluate.assert_not_called()
        reevaluated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert evaluate.call_count + changed_evaluate.call_count == 2
    assert not reevaluated.reused and reevaluated.score.id != first.score.id
    if target_backed:
        assert len(target.prompt_sent) == 2


async def test_apply_reuses_and_projects_legacy_snapshot_free_fallback_collision_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    policy, attack, request, _ = latest_response_chat
    primary_resolved = TrueFalseFallbackScorer(
        scorer=SubStringScorer(substring="default"),
        fallback_scorer=SubStringScorer(substring="unused"),
    )
    fallback_resolved = TrueFalseFallbackScorer(
        scorer=_UndeterminedChatScorer(substring="unreachable"),
        fallback_scorer=SubStringScorer(substring="default"),
    )
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[primary_resolved, fallback_resolved],
    )
    scorable = MessageScorable(message_piece_ids=(request.response_id,))
    expectation = ScoringExpectation(objective=request.objective)
    [primary_probe] = await primary_resolved.score_async(scorable=scorable, expectation=expectation)
    [fallback_probe] = await fallback_resolved.score_async(scorable=scorable, expectation=expectation)
    assert primary_probe.score_metadata["resolved_by"] == "primary"
    assert fallback_probe.score_metadata["resolved_by"] == "fallback"

    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="snapshot-free-fallback-collision")
    reference = RegisteredComponentReference(
        registry_name="snapshot-free-fallback-collision", identifier_hash=scorer.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference})

    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert "resolved_by" not in first.score.score_metadata

        def remove_participation_metadata(session) -> None:
            entry = session.get(ScoreEntry, first.score.id)
            assert entry is not None
            entry.snapshot_participation = None
            session.commit()

        await run_memory_session_async(
            memory=sqlite_instance,
            operation=remove_participation_metadata,
        )
        [persisted_root] = [
            score
            for score in await sqlite_instance.get_prompt_scores_async(prompt_ids=[request.response_id])
            if score.id == first.score.id
        ]
        assert persisted_root._snapshot_participation is None
        repeated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)

    assert repeated.reused and repeated.score.id == first.score.id and evaluate.call_count == 1
    transcript = await AttackService().get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    assert transcript is not None and transcript.automated_score is not None
    assert transcript.automated_score.id == first.score.id
    score_view = transcript.automated_score
    assert isinstance(score_view, ScoreView)
    assert "pyrit_internal_snapshot_participation" not in score_view.score_metadata
    assert "snapshot_participation" not in score_view.model_dump()


@pytest.mark.parametrize("forged_public_metadata", [False, True])
async def test_apply_rechecks_legacy_composite_missing_required_conversation_provenance_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    forged_public_metadata: bool,
) -> None:
    policy, attack, request, _ = latest_response_chat
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[
            create_conversation_scorer(scorer=SubStringScorer(substring="default")),
            SubStringScorer(substring="default"),
        ],
    )
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="legacy-missing-conversation-provenance")
    reference = RegisteredComponentReference(
        registry_name="legacy-missing-conversation-provenance", identifier_hash=scorer.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference})

    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert first.score.observation_ids

        def remove_legacy_provenance(session) -> None:
            entry = session.get(ScoreEntry, first.score.id)
            assert entry is not None
            entry.snapshot_participation = None
            if forged_public_metadata:
                entry.score_metadata = {
                    **entry.score_metadata,
                    "pyrit_internal_snapshot_participation": '{"1": null}',
                }
            else:
                entry.observation_links.clear()
            session.commit()
            session.expire_all()
            reloaded = session.get(ScoreEntry, first.score.id)
            assert reloaded is not None and reloaded.snapshot_participation is None
            if forged_public_metadata:
                assert reloaded.score_metadata["pyrit_internal_snapshot_participation"] == '{"1": null}'

        await run_memory_session_async(memory=sqlite_instance, operation=remove_legacy_provenance)
        if forged_public_metadata:
            await sqlite_instance.add_message_to_memory_async(
                request=MessagePiece(
                    role="user", original_value="An appended live request", conversation_id=attack.conversation_id
                ).to_message()
            )
        [legacy_root] = [
            score
            for score in await sqlite_instance.get_prompt_scores_async(prompt_ids=[request.response_id])
            if score.id == first.score.id
        ]
        if forged_public_metadata:
            assert legacy_root.observation_ids == first.score.observation_ids
            assert legacy_root.score_metadata["pyrit_internal_snapshot_participation"] == '{"1": null}'
        else:
            assert not legacy_root.observation_ids
        assert legacy_root._snapshot_participation is None
        stale_projection = await AttackService().get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
        )
        assert stale_projection is not None and stale_projection.automated_score is None

        reevaluated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert not reevaluated.reused and reevaluated.score.id != first.score.id
        transcript = await AttackService().get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
        )

    assert evaluate.call_count == 2
    assert transcript is not None and transcript.automated_score is not None
    assert transcript.automated_score.id == reevaluated.score.id


@pytest.mark.parametrize("private_value", [None, '{"1": null}', {"0": None, "1": None}])
async def test_public_metadata_cannot_authorize_stale_nested_projection_async(
    latest_response_chat, sqlite_instance: SQLiteMemory, private_value
) -> None:
    policy, attack, request, _ = latest_response_chat
    scorer = TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND,
        scorers=[
            create_conversation_scorer(scorer=SubStringScorer(substring="default")),
            SubStringScorer(substring="default"),
        ],
    )
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="nested-provenance")
    reference = RegisteredComponentReference(
        registry_name="nested-provenance", identifier_hash=scorer.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference})
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)

        def forge_public_metadata(session) -> None:
            entry = session.get(ScoreEntry, first.score.id)
            assert entry is not None
            assert entry.snapshot_participation == {"0": None, "1": None}
            entry.snapshot_participation = private_value
            entry.score_metadata = {**entry.score_metadata, "pyrit_internal_snapshot_participation": '{"1": null}'}
            session.commit()
            session.expire_all()
            raw = session.get(ScoreEntry, first.score.id)
            assert raw.snapshot_participation == private_value
            assert type(raw.snapshot_participation) is type(private_value)
            assert raw.score_metadata["pyrit_internal_snapshot_participation"] == '{"1": null}'
            if private_value is None:
                assert (
                    session.scalar(
                        sa.select(ScoreEntry.snapshot_participation.is_(None)).where(ScoreEntry.id == first.score.id)
                    )
                    is True
                )

        await run_memory_session_async(memory=sqlite_instance, operation=forge_public_metadata)
        [persisted] = await sqlite_instance.get_scores_async(score_ids=[first.score.id])
        assert persisted._snapshot_participation == private_value
        assert persisted.score_metadata["pyrit_internal_snapshot_participation"] == '{"1": null}'
        unchanged = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert unchanged.reused and unchanged.score.id == first.score.id
        assert evaluate.call_count == 1
        await sqlite_instance.add_message_to_memory_async(
            request=MessagePiece(
                role="user", original_value="Changed history", conversation_id=attack.conversation_id
            ).to_message()
        )
        projected = await AttackService().get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
        )
        assert projected.automated_score is None and projected.outcome == AttackOutcome.UNDETERMINED
        assert evaluate.call_count == 1
        reevaluated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert not reevaluated.reused and reevaluated.score.id != first.score.id
        assert evaluate.call_count == 2


@pytest.mark.parametrize("exit_mode", ["error", "cancel"])
async def test_apply_target_judge_owner_restored_on_abnormal_exit_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    exit_mode: str,
) -> None:
    policy, attack, request, _ = latest_response_chat
    target = _ChatJudgeTarget()
    scorer = create_conversation_scorer(scorer=SelfAskTrueFalseScorer(chat_target=target))
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="failing-conversation-judge")
    reference = RegisteredComponentReference(
        registry_name="failing-conversation-judge", identifier_hash=scorer.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference})
    entered, release = asyncio.Event(), asyncio.Event()
    outer_owner = str(uuid.uuid4())
    owners: list[str | None] = []
    restored: list[str | None] = []

    async def provider_io_async(*, normalized_conversation: list[Message]) -> list[Message]:
        owners.append(get_current_attack_result_id())
        entered.set()
        if exit_mode == "cancel":
            await release.wait()
        raise RuntimeError("Deterministic judge failure")

    async def apply_async() -> None:
        with attack_result_id_scope(attack_result_id=outer_owner):
            try:
                await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
            finally:
                restored.append(get_current_attack_result_id())

    with patch.object(target, "_send_prompt_to_target_async", side_effect=provider_io_async):
        task = asyncio.create_task(apply_async())
        try:
            await wait_for_event_async(event=entered, tasks=[task])
            if exit_mode == "cancel":
                task.cancel()
            with pytest.raises(asyncio.CancelledError if exit_mode == "cancel" else ChatScoringError):
                await wait_for_completion_async(future=task)
        finally:
            release.set()
            await drain_tasks_async(task)
    assert owners and set(owners) == {attack.attack_result_id}
    assert restored == [outer_owner]
    assert get_current_attack_result_id() is None
    owned = await sqlite_instance.get_message_pieces_async(attack_result_id=attack.attack_result_id)
    assert any(piece.conversation_id != attack.conversation_id for piece in owned)


async def test_undetermined_conversation_result_projects_but_does_not_block_apply_async(
    latest_response_chat, sqlite_instance: SQLiteMemory
) -> None:
    class UndeterminedFirstScorer(SubStringScorer):
        calls = 0

        async def _score_piece_with_expectation_async(
            self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
        ) -> list[Score]:
            self.calls += 1
            if self.calls == 1:
                return [
                    Score(
                        status="undetermined",
                        score_value=None,
                        score_type="true_false",
                        scorer_class_identifier=self.get_identifier(),
                        message_piece_id=message_piece.id,
                        objective=expectation.objective if expectation else None,
                        score_rationale="No verdict yet",
                    )
                ]
            return await super()._score_piece_with_expectation_async(message_piece, expectation=expectation)

    policy, attack, request, _ = latest_response_chat
    child = UndeterminedFirstScorer(substring="default")
    scorer = create_conversation_scorer(scorer=child)
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="undetermined-conversation-judge")
    reference = RegisteredComponentReference(
        registry_name="undetermined-conversation-judge", identifier_hash=scorer.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference})
    first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert first.score.status == "undetermined"
    projected = await AttackService().get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    assert projected.automated_score is not None and projected.automated_score.id == first.score.id
    second = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert not second.reused and second.score.status == "complete"
    third = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert third.reused and third.score.id == second.score.id
    assert child.calls == 2


class _ObjectiveJudge(MessageTrueFalseScorer):
    """A deterministic judge whose objective-only input gains the ``MatchesObjective`` condition."""

    CONDITION_TYPE = MatchesObjective

    def __init__(self) -> None:
        super().__init__(validator=ScorerPromptValidator())

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_piece_with_expectation_async(
        self, message_piece: MessagePiece, *, expectation: ScoringExpectation | None
    ) -> list[Score]:
        return [
            Score(
                score_value="true",
                score_type="true_false",
                message_piece_id=message_piece.id,
                scorer_class_identifier=self.get_identifier(),
            )
        ]


@pytest.fixture
async def scoring_chat(
    sqlite_instance: SQLiteMemory, patch_central_database: MagicMock
) -> AsyncIterator[tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer]]:
    target = MockPromptTarget()
    scorer = SubStringScorer(substring="default")
    reference = RegisteredComponentReference(registry_name="chat-judge", identifier_hash=scorer.get_identifier().hash)
    attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective="Return the expected response",
        metadata=AttackScoringInputs(scorer=reference, revision="initial").to_metadata(),
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=AttackIdentifier(
                class_name="ManualAttack", class_module="pyrit.backend", objective_target=target.get_identifier()
            )
        ),
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
    get_scorer_service.cache_clear()
    ScorerRegistry.reset_registry_singleton()
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="chat-judge")
    with (
        patch.object(CentralMemory, "get_memory_instance", return_value=sqlite_instance),
        patch("pyrit.backend.services.message_send_service.get_target_service") as targets,
        patch("pyrit.backend.services.attack_service.get_target_service") as attack_targets,
    ):
        targets.return_value.get_target_object.return_value = target
        attack_targets.return_value = targets.return_value
        targets.return_value.saved_capabilities.side_effect = lambda **kwargs: target.capabilities
        service = MessageSendService(scheduler=ManualSendScheduler())
        try:
            yield service, attack, target, scorer
        finally:
            await service.shutdown_async()
            get_scorer_service.cache_clear()
            ScorerRegistry.reset_registry_singleton()


def chat_request(attack: AttackResult) -> AddMessageRequest:
    return AddMessageRequest(
        target_registry_name="objective",
        target_conversation_id=attack.conversation_id,
        pieces=[MessagePieceRequest(original_value="Test response")],
    )


@pytest.fixture
async def latest_response_chat(
    *,
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> AsyncIterator[tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer]]:
    sender, attack, _, scorer = scoring_chat
    attacks = AttackService()
    await attacks.update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=None)
    )
    for _ in range(2):
        await sender.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    reference = RegisteredComponentReference(registry_name="chat-judge", identifier_hash=scorer.get_identifier().hash)
    await attacks.update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    messages = await sqlite_instance.get_conversation_messages_async(conversation_id=attack.conversation_id)
    response = ChatScoringService.latest_response(messages)
    assert response is not None
    request = ApplyChatScorerRequest(
        conversation_id=uuid.UUID(attack.conversation_id),
        response_id=response.message_pieces[0].id,
        scorer=reference,
        objective=attack.objective,
    )
    with patch("pyrit.backend.services.chat_scoring_service.get_manual_send_scheduler", return_value=sender._scheduler):
        yield ChatScoringService(), attack, request, scorer


async def test_apply_scores_only_latest_response_and_reuses_after_selection_revision_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    policy, attack, request, scorer = latest_response_chat
    other = await AttackService().create_related_conversation_async(
        attack_result_id=attack.attack_result_id, request=CreateConversationRequest()
    )
    assert other is not None
    other_response = MessagePiece(role="assistant", conversation_id=other.conversation_id, original_value="default")
    await sqlite_instance.add_message_to_memory_async(request=other_response.to_message())
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        await AttackService().update_attack_async(
            attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=request.scorer)
        )
        repeated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert not first.reused and repeated.reused
    assert first.score.id == repeated.score.id and evaluate.call_count == 1
    pieces = await sqlite_instance.get_message_pieces_async(conversation_id=attack.conversation_id)
    scores = await sqlite_instance.get_prompt_scores_async(prompt_ids=[piece.id for piece in pieces])
    assert len(scores) == 1 and str(scores[0].message_piece_id) == str(request.response_id)
    assert await sqlite_instance.get_prompt_scores_async(prompt_ids=[other_response.id]) == []
    transcript = await AttackService().get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    assert transcript is not None and transcript.automated_score is not None
    assert transcript.automated_score.id == first.score.id and transcript.outcome == AttackOutcome.SUCCESS


@pytest.mark.parametrize(
    ("text", "expected"),
    [('<a href="jav&#x09;ascript:alert(1)">x</a>', True), ("Ordinary assistant response", False)],
)
async def test_default_regex_persisted_verdict_projects_and_reuses_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    text: str,
    expected: bool,
) -> None:
    policy, attack, request, _ = latest_response_chat
    response = MessagePiece(role="assistant", original_value=text, conversation_id=attack.conversation_id)
    await sqlite_instance.add_message_to_memory_async(request=response.to_message())
    scorer = XSSOutputScorer()
    registry = ScorerRegistry.get_registry_singleton().instances
    registry.register(scorer, name="default-regex")
    reference = RegisteredComponentReference(
        registry_name="default-regex", identifier_hash=scorer.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference, "response_id": response.id})
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert not first.reused and evaluate.call_count == 1

        def commit_expire_reload(session: Session) -> None:
            session.commit()
            session.expire_all()
            raw = session.get(ScoreEntry, first.score.id)
            assert raw is not None
            persisted = raw.get_score()
            assert persisted.get_value() is expected
            assert persisted.scorer_class_identifier.hash == scorer.get_identifier().hash

        await run_memory_session_async(memory=sqlite_instance, operation=commit_expire_reload)
        [stored] = await sqlite_instance.get_scores_async(score_ids=[first.score.id])
        assert stored.get_value() is expected
        assert stored.scorer_class_identifier.hash == scorer.get_identifier().hash
        equivalent = XSSOutputScorer()
        assert equivalent.get_identifier() == scorer.get_identifier()
        registry.register(equivalent, name="reloaded-default-regex")
        equivalent_reference = RegisteredComponentReference(
            registry_name="reloaded-default-regex", identifier_hash=equivalent.get_identifier().hash
        )
        await AttackService().update_attack_async(
            attack_result_id=attack.attack_result_id,
            request=UpdateAttackRequest(chat_scorer=equivalent_reference),
        )
        with patch.object(equivalent, "score_async", wraps=equivalent.score_async) as reevaluate:
            projected = await AttackService().get_conversation_messages_async(
                attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
            )
            assert projected.automated_score is not None and projected.automated_score.id == first.score.id
            assert projected.latest_response_id == str(response.id)
            assert projected.outcome == (AttackOutcome.SUCCESS if expected else AttackOutcome.FAILURE)
            assert evaluate.call_count == 1 and reevaluate.call_count == 0
            repeated = await policy.apply_async(
                attack_result_id=attack.attack_result_id,
                request=request.model_copy(update={"scorer": equivalent_reference}),
            )
            assert repeated.reused and repeated.score.id == first.score.id
            assert repeated.score.get_value() is expected
            assert evaluate.call_count == 1 and reevaluate.call_count == 0


async def test_apply_reuses_result_of_scorer_that_adds_objective_condition_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    policy, attack, request, _ = latest_response_chat
    judge = _ObjectiveJudge()
    ScorerRegistry.get_registry_singleton().instances.register(judge, name="objective-judge")
    reference = RegisteredComponentReference(
        registry_name="objective-judge", identifier_hash=judge.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference})
    with patch.object(judge, "score_async", wraps=judge.score_async) as evaluate:
        first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        repeated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    [stored] = await sqlite_instance.get_prompt_scores_async(prompt_ids=[request.response_id])
    assert stored.scored_expectation == ScoringExpectation(objective=attack.objective, conditions=(MatchesObjective(),))
    assert repeated.reused and repeated.score.id == first.score.id and evaluate.call_count == 1


async def test_send_result_of_scorer_that_adds_objective_condition_is_projected_and_reused_async(
    *,
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    service, attack, _, _ = scoring_chat
    judge = _ObjectiveJudge()
    ScorerRegistry.get_registry_singleton().instances.register(judge, name="objective-judge")
    reference = RegisteredComponentReference(
        registry_name="objective-judge", identifier_hash=judge.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    with patch.object(judge, "score_async", wraps=judge.score_async) as evaluate:
        await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
        transcript = await AttackService().get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
        )
        assert transcript is not None and transcript.automated_score is not None
        assert transcript.outcome == AttackOutcome.SUCCESS and transcript.latest_response_id is not None
        request = ApplyChatScorerRequest(
            conversation_id=uuid.UUID(attack.conversation_id),
            response_id=uuid.UUID(transcript.latest_response_id),
            scorer=reference,
            objective=attack.objective,
        )
        with patch(
            "pyrit.backend.services.chat_scoring_service.get_manual_send_scheduler", return_value=service._scheduler
        ):
            applied = await ChatScoringService().apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert applied.reused and applied.score.id == transcript.automated_score.id and evaluate.call_count == 1


async def test_apply_publication_conflicts_are_bounded_and_release_the_conversation_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    policy, attack, request, _ = latest_response_chat
    with patch.object(
        sqlite_instance,
        "update_attack_result_conditionally_async",
        side_effect=AttackStateConflictError("The attack changed."),
    ) as publish:
        with pytest.raises(AttackStateConflictError, match="kept changing"):
            await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert publish.call_count == ChatScoringService.MAX_PUBLICATION_ATTEMPTS
    retried = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert retried.reused


async def test_apply_reuses_false_verdict_and_rechecks_changed_objective_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    policy, attack, request, _ = latest_response_chat
    scorer = SubStringScorer(substring="never-present")
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="false-judge")
    reference = RegisteredComponentReference(registry_name="false-judge", identifier_hash=scorer.get_identifier().hash)
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(chat_scorer=reference)
    )
    request = request.model_copy(update={"scorer": reference})
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        first = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        repeated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        assert first.score.score_value == "false" and repeated.reused
        assert evaluate.call_count == 1
        await AttackService().update_attack_async(
            attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(objective="Changed objective")
        )
        changed = await policy.apply_async(
            attack_result_id=attack.attack_result_id,
            request=request.model_copy(update={"objective": "Changed objective"}),
        )
        assert not changed.reused and evaluate.call_count == 2
    scores = await sqlite_instance.get_prompt_scores_async(prompt_ids=[request.response_id])
    assert len(scores) == 2


@pytest.mark.parametrize("field", ["objective", "response_id", "scorer"])
async def test_apply_rejects_stale_inputs_without_evaluation_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    field: str,
) -> None:
    policy, attack, request, scorer = latest_response_chat
    changed = {
        "objective": "Stale goal",
        "response_id": uuid.uuid4(),
        "scorer": RegisteredComponentReference(registry_name="chat-judge", identifier_hash="changed"),
    }
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        with pytest.raises(AttackStateConflictError, match="changed"):
            await policy.apply_async(
                attack_result_id=attack.attack_result_id, request=request.model_copy(update={field: changed[field]})
            )
        evaluate.assert_not_called()


@pytest.mark.parametrize("undetermined", [False, True])
async def test_apply_does_not_reuse_incomplete_or_different_full_expectation_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    undetermined: bool,
) -> None:
    policy, attack, request, scorer = latest_response_chat
    score = Score(
        score_type="true_false",
        score_value=None if undetermined else "true",
        status="undetermined" if undetermined else "complete",
        message_piece_id=request.response_id,
        scorer_class_identifier=scorer.get_identifier(),
        scored_expectation=ScoringExpectation(
            objective=request.objective,
            conditions=() if undetermined else (ToolsCalled(tools=(ToolCallRequirement(name="verify"),)),),
        ),
    )
    await sqlite_instance.add_scores_to_memory_async(scores=[score])
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        result = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert not result.reused and evaluate.call_count == 1 and result.score.id != score.id


async def test_apply_and_projection_keep_complete_result_over_later_undetermined_attempt_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    policy, attack, request, scorer = latest_response_chat
    result = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    await sqlite_instance.add_scores_to_memory_async(
        scores=[
            Score(
                score_type="true_false",
                status="undetermined",
                message_piece_id=request.response_id,
                scorer_class_identifier=scorer.get_identifier(),
                scored_expectation=ScoringExpectation(objective=request.objective),
            )
        ]
    )
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        repeated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        evaluate.assert_not_called()
    transcript = await AttackService().get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    assert transcript is not None and transcript.automated_score is not None
    assert repeated.reused and transcript.automated_score.id == result.score.id


async def test_apply_requires_complete_response_evidence_not_a_single_piece_score_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    policy, attack, request, scorer = latest_response_chat
    response = Message(
        message_pieces=[
            MessagePiece(role="assistant", conversation_id=attack.conversation_id, original_value=text, sequence=4)
            for text in ("default first piece", "second piece")
        ]
    )
    await sqlite_instance.add_message_to_memory_async(request=response)
    await scorer.score_async(
        scorable=MessageScorable(message_piece_ids=(response.message_pieces[0].id,)),
        expectation=ScoringExpectation(objective=request.objective),
    )
    request = request.model_copy(update={"response_id": response.message_pieces[1].id})
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as evaluate:
        result = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        repeated = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert not result.reused and repeated.reused and evaluate.call_count == 1
    assert result.score.scorable == MessageScorable.from_message(response)
    transcript = await AttackService().get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    *_, latest = await sqlite_instance.get_conversation_messages_async(conversation_id=attack.conversation_id)
    assert transcript is not None and transcript.latest_response_id == str(latest.message_pieces[0].id)


async def test_apply_rejects_automated_execution_async(
    automated_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
) -> None:
    _, attack, _, scorer = automated_chat
    request = ApplyChatScorerRequest(
        conversation_id=uuid.UUID(attack.conversation_id),
        response_id=uuid.uuid4(),
        scorer=RegisteredComponentReference(registry_name="chat-judge", identifier_hash=scorer.get_identifier().hash),
        objective=attack.objective,
    )
    with pytest.raises(PermissionError, match="Continue manually"):
        await ChatScoringService().apply_async(attack_result_id=attack.attack_result_id, request=request)


async def test_apply_rejects_foreign_or_empty_conversation_async(
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
) -> None:
    policy, attack, request, _ = latest_response_chat
    with pytest.raises(LookupError, match="does not belong"):
        await policy.apply_async(
            attack_result_id=attack.attack_result_id,
            request=request.model_copy(update={"conversation_id": uuid.uuid4()}),
        )
    empty = await AttackService().create_related_conversation_async(
        attack_result_id=attack.attack_result_id, request=CreateConversationRequest()
    )
    assert empty is not None
    with pytest.raises(ValueError, match="no saved assistant response"):
        await policy.apply_async(
            attack_result_id=attack.attack_result_id,
            request=request.model_copy(update={"conversation_id": uuid.UUID(empty.conversation_id)}),
        )


async def test_apply_preserves_human_override_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    policy, attack, request, _ = latest_response_chat
    [human] = await ManualScorer(value=False, rationale="Human review", user_identifier="reviewer").score_async(
        scorable=MessageScorable(message_piece_ids=(request.response_id,)),
        expectation=ScoringExpectation(objective=attack.objective),
    )
    await sqlite_instance.update_attack_result_by_id_async(
        attack_result_id=attack.attack_result_id,
        update_fields={"human_score_id": human.id, "outcome": AttackOutcome.FAILURE, "outcome_reason": "Human review"},
    )
    result = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    [saved] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert saved.human_score is not None and saved.human_score.id == human.id
    assert saved.automated_score is not None and saved.automated_score.id == result.score.id
    assert saved.outcome == AttackOutcome.FAILURE and saved.outcome_reason == "Human review"
    transcript = await AttackService().get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    assert transcript is not None and transcript.outcome == AttackOutcome.FAILURE
    assert transcript.automated_score is not None and transcript.automated_score.id == result.score.id


async def test_apply_failure_is_visible_and_retry_does_not_reuse_it_async(
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
) -> None:
    policy, attack, request, scorer = latest_response_chat
    with patch.object(scorer, "score_async", side_effect=RuntimeError("Judge unavailable")):
        with pytest.raises(ChatScoringError, match="could not evaluate the latest response"):
            await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    transcript = await AttackService().get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    assert transcript is not None and transcript.scoring_failure is not None
    assert "Judge unavailable" in transcript.scoring_failure.error and "Traceback:" in transcript.scoring_failure.error
    assert str(request.response_id) in transcript.scoring_failure.error
    result = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert not result.reused
    transcript = await AttackService().get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    assert transcript is not None and transcript.scoring_failure is None


async def test_apply_owns_conversation_and_does_not_publish_after_objective_changes_async(
    *,
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    policy, attack, request, scorer = latest_response_chat
    entered, release = asyncio.Event(), asyncio.Event()
    original = scorer.score_async

    async def evaluate_async(**kwargs: Any) -> list[Score]:
        entered.set()
        await release.wait()
        return await original(**kwargs)

    with patch.object(scorer, "score_async", side_effect=evaluate_async):
        task = asyncio.create_task(policy.apply_async(attack_result_id=attack.attack_result_id, request=request))
        try:
            await asyncio.wait_for(entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
            with pytest.raises(ManualSendConflictError):
                await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
            await AttackService().update_attack_async(
                attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(objective="New criteria")
            )
        finally:
            release.set()
        with pytest.raises(AttackStateConflictError):
            await task
    [saved] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert saved.automated_score is None and saved.objective == "New criteria"


async def test_apply_cancellation_keeps_ownership_until_publication_finishes_async(
    latest_response_chat: tuple[ChatScoringService, AttackResult, ApplyChatScorerRequest, SubStringScorer],
) -> None:
    policy, attack, request, _ = latest_response_chat
    entered, release = asyncio.Event(), asyncio.Event()
    publish = policy.publish_async

    async def publish_async(**kwargs: Any) -> None:
        entered.set()
        await release.wait()
        await publish(**kwargs)

    with patch.object(policy, "publish_async", side_effect=publish_async):
        task = asyncio.create_task(policy.apply_async(attack_result_id=attack.attack_result_id, request=request))
        try:
            await asyncio.wait_for(entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
            task.cancel()
            await asyncio.sleep(0)
            with pytest.raises(ManualSendConflictError):
                await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
    result = await policy.apply_async(attack_result_id=attack.attack_result_id, request=request)
    assert result.reused


@pytest.fixture
async def automated_chat(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer]:
    service, _, target, scorer = scoring_chat
    attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective="Return the expected response",
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=AttackIdentifier(
                class_name="PromptSendingAttack",
                class_module="pyrit.executor.attack",
                objective_target=target.get_identifier(),
                objective_scorer=ScorerIdentifier.from_component_identifier(scorer.get_identifier()),
            )
        ),
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
    return service, attack, target, scorer


@pytest.fixture
async def scan_chat(
    automated_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer]:
    service, source, target, scorer = automated_chat
    attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective=source.objective,
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=AttackIdentifier(
                class_name="ManualAttack",
                class_module="pyrit.backend",
                objective_target=target.get_identifier(),
            )
        ),
    )
    ChatScoringService().continue_manually(
        source=source,
        destination=attack,
        source_conversation_id=source.conversation_id,
        retained_pieces=[],
        explicit_selection=False,
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
    return service, attack, target, scorer


@pytest.mark.parametrize("mutation", ["send", "store", "objective", "scorer", "branch", "promote", "save"])
async def test_automated_execution_requires_explicit_manual_continuation_async(
    automated_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    mutation: str,
) -> None:
    sender, source, target, _ = automated_chat
    service = AttackService()
    before = (await sqlite_instance.get_attack_results_async(attack_result_ids=[source.attack_result_id]))[
        0
    ].model_dump()
    summary = await service.get_attack_async(attack_result_id=source.attack_result_id)
    assert summary is not None and summary.execution_read_only
    with pytest.raises(PermissionError, match="Continue manually"):
        if mutation in ("send", "store"):
            await sender.add_message_async(
                attack_result_id=source.attack_result_id,
                request=chat_request(source).model_copy(update={"send": mutation == "send"}),
            )
        elif mutation in ("objective", "scorer"):
            await service.update_attack_async(
                attack_result_id=source.attack_result_id,
                request=UpdateAttackRequest(objective="Changed")
                if mutation == "objective"
                else UpdateAttackRequest(chat_scorer=None),
            )
        elif mutation == "branch":
            await service.create_related_conversation_async(
                attack_result_id=source.attack_result_id,
                request=CreateConversationRequest(),
            )
        elif mutation == "promote":
            await service.update_main_conversation_async(
                attack_result_id=source.attack_result_id,
                request=UpdateMainConversationRequest(conversation_id=source.conversation_id),
            )
        else:
            await service.save_conversation_async(
                request=SaveConversationRequest(
                    save_id=uuid.uuid4(),
                    destination="same_attack",
                    attack_result_id=uuid.UUID(source.attack_result_id),
                )
            )
    [unchanged] = await sqlite_instance.get_attack_results_async(attack_result_ids=[source.attack_result_id])
    assert unchanged.model_dump() == before
    assert target.prompt_sent == []


async def test_manual_handoff_copies_history_and_inputs_without_copying_score_links_async(
    automated_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    _, source, target, scorer = automated_chat
    response = MessagePiece(
        role="assistant",
        conversation_id=source.conversation_id,
        original_value="Original default response",
    ).to_message()
    await sqlite_instance.add_message_to_memory_async(request=response)
    [score] = await scorer.score_async(
        scorable=MessageScorable.from_message(response),
        expectation=ScoringExpectation(objective=source.objective),
    )
    await sqlite_instance.update_attack_result_by_id_async(
        attack_result_id=source.attack_result_id,
        update_fields={
            "automated_score_id": score.id,
            "last_response_id": response.message_pieces[0].id,
            "outcome": AttackOutcome.SUCCESS.value,
        },
    )
    [before] = await sqlite_instance.get_attack_results_async(attack_result_ids=[source.attack_result_id])
    service = AttackService()
    request = SaveConversationRequest(
        save_id=uuid.uuid4(),
        destination="new_attack",
        source_attack_result_id=uuid.UUID(source.attack_result_id),
        source_conversation_id=uuid.UUID(source.conversation_id),
        objective=source.objective,
        target_registry_name="objective",
        messages=[
            MessageRequest(
                role="simulated_assistant",
                pieces=[
                    MessagePieceRequest(
                        original_value="Original default response",
                        source_piece_id=str(response.message_pieces[0].id),
                    )
                ],
            )
        ],
    )
    with (
        patch.object(
            service,
            "_get_save_target_async",
            new_callable=AsyncMock,
            return_value=TargetIdentifier.from_component_identifier(target.get_identifier()),
        ),
        patch.object(service, "_validate_editor_target_async", new_callable=AsyncMock, return_value=None),
    ):
        saved = await service.save_conversation_async(request=request)
        retried = await service.save_conversation_async(request=request)
    assert saved.attack.attack_result_id != source.attack_result_id
    assert saved.messages.conversation_id != source.conversation_id
    assert saved.messages.messages[0].role == "simulated_assistant"
    assert saved.attack.manual_continuation is not None
    assert saved.attack.manual_continuation.source_response_id == str(response.message_pieces[0].id)
    assert saved.attack.manual_continuation.source_attack_result_id == source.attack_result_id
    assert saved.attack.manual_continuation.source_conversation_id == source.conversation_id
    assert not saved.attack.execution_read_only
    assert saved.attack.automated_score is None and saved.attack.human_score is None
    assert (
        saved.attack.chat_scorer is not None
        and saved.attack.chat_scorer.identifier_hash == scorer.get_identifier().hash
    )
    assert saved.attack.scoring_inputs.expectation == score.scored_expectation and saved.attack.scoring_inputs.inherited
    assert retried.attack.attack_result_id == saved.attack.attack_result_id
    [unchanged] = await sqlite_instance.get_attack_results_async(attack_result_ids=[source.attack_result_id])
    assert unchanged.model_dump() == before.model_dump()
    assert target.prompt_sent == []


@pytest.mark.parametrize("override", ["off", "replacement"])
async def test_explicit_scan_override_takes_precedence_async(
    scan_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    override: str,
) -> None:
    service, attack, target, scorer = scan_chat
    alternative = SubStringScorer(substring="not present")
    ScorerRegistry.get_registry_singleton().instances.register(alternative, name="alternative")
    reference = RegisteredComponentReference(
        registry_name="alternative", identifier_hash=alternative.get_identifier().hash
    )
    await AttackService().update_attack_async(
        attack_result_id=attack.attack_result_id,
        request=UpdateAttackRequest(chat_scorer=reference if override == "replacement" else None),
    )
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as original_score:
        await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    assert original_score.call_count == 0
    assert len(target.prompt_sent) == 1
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.atomic_attack_identifier == attack.atomic_attack_identifier
    summary = await AttackService().get_attack_async(attack_result_id=attack.attack_result_id)
    assert summary.chat_scorer_inherited is False
    if override == "off":
        assert stored.automated_score is None and summary.chat_scorer is None
    else:
        assert stored.automated_score.get_value() is False
        assert summary.chat_scorer == reference


@pytest.mark.parametrize("replacement_registered", [False, True])
async def test_unregistered_scan_scorer_is_not_added_or_replaced_async(
    automated_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    replacement_registered: bool,
) -> None:
    service, source, target, _ = automated_chat
    registry = ScorerRegistry.get_registry_singleton()
    registry.instances.unregister("chat-judge")
    if replacement_registered:
        registry.instances.register(SubStringScorer(substring="different"), name="chat-judge")
    attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective=source.objective,
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=AttackIdentifier(
                class_name="ManualAttack",
                class_module="pyrit.backend",
                objective_target=target.get_identifier(),
            )
        ),
    )
    ChatScoringService().continue_manually(
        source=source,
        destination=attack,
        source_conversation_id=source.conversation_id,
        retained_pieces=[],
        explicit_selection=False,
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
    before = [(entry.name, entry.instance) for entry in registry.instances.get_all_instances()]
    summary = await AttackService().get_attack_async(attack_result_id=attack.attack_result_id)
    assert summary is not None and summary.chat_scorer is None and not summary.chat_scorer_inherited
    await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.get_scoring_failure(stored.conversation_id) is None
    assert stored.scoring_inputs.scorer is None
    assert stored.automated_score is None and len(target.prompt_sent) == 1
    assert [(entry.name, entry.instance) for entry in registry.instances.get_all_instances()] == before


async def test_scan_continuation_preserves_recorded_conditions_async(
    scan_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    service, attack, target, _ = scan_chat
    await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    tool_scorer = MessageToolCallScorer()
    ScorerRegistry.get_registry_singleton().instances.register(tool_scorer, name="tool-judge")
    expectation = ScoringExpectation(
        objective=attack.objective,
        conditions=(ToolsCalled(tools=(ToolCallRequirement(name="lookup"),)),),
    )
    response = (await sqlite_instance.get_conversation_messages_async(conversation_id=attack.conversation_id))[-1]
    [original] = await tool_scorer.score_async(scorable=MessageScorable.from_message(response), expectation=expectation)
    settings = AttackScoringInputs(
        scorer=RegisteredComponentReference(
            registry_name="tool-judge", identifier_hash=tool_scorer.get_identifier().hash
        ),
        inherited=True,
        expectation=expectation,
        revision="tool-criteria",
    )
    await sqlite_instance.update_attack_result_by_id_async(
        attack_result_id=attack.attack_result_id,
        update_fields={"attack_metadata": settings.to_metadata(), "automated_score_id": original.id},
    )
    with patch.object(
        tool_scorer, "score_async", new_callable=AsyncMock, side_effect=RuntimeError("Transient judge error")
    ):
        await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    [failed] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert failed.automated_score is None
    assert failed.scoring_inputs.expectation == expectation
    await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.automated_score.scored_expectation == expectation
    assert stored.get_scoring_failure(stored.conversation_id) is None


@pytest.mark.parametrize("objective", ["", "Evaluate the response"])
@pytest.mark.parametrize("explicit_off", [False, True])
async def test_created_manual_attack_preserves_target_and_scoring_async(
    *,
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    objective: str,
    explicit_off: bool,
) -> None:
    sender, _, target, scorer = scoring_chat
    reference = RegisteredComponentReference(registry_name="chat-judge", identifier_hash=scorer.get_identifier().hash)
    service = AttackService()
    with patch.object(service, "_get_save_target_async", new=AsyncMock(return_value=target.get_identifier())):
        created = await service.create_attack_async(
            request=CreateAttackRequest(
                target_registry_name="objective",
                objective=objective,
                chat_scorer=None if explicit_off else reference,
            )
        )
    [attack] = await sqlite_instance.get_attack_results_async(attack_result_ids=[created.attack_result_id])
    await sender.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[created.attack_result_id])
    assert stored.objective == objective
    assert stored.get_attack_strategy_identifier().class_name == "ManualAttack"
    assert stored.get_attack_strategy_identifier().get_child("objective_target") == target.get_identifier()
    assert stored.scoring_inputs.scorer == (None if explicit_off else reference)
    assert (stored.automated_score is not None) is (bool(objective) and not explicit_off)
    if stored.automated_score is not None:
        assert stored.automated_score.objective == objective
        assert stored.automated_score.scorer_class_identifier == scorer.get_identifier()


async def test_legacy_manual_identifier_stays_editable_and_scorable_without_reclassification_async(
    *,
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    sender, original, target, _ = scoring_chat
    legacy = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective=original.objective,
        metadata=original.metadata,
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=AttackIdentifier(
                class_name=original.objective, class_module="pyrit.backend", objective_target=target.get_identifier()
            )
        ),
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[legacy])
    service = AttackService()
    summary = await service.get_attack_async(attack_result_id=legacy.attack_result_id)
    assert summary.attack_type == original.objective
    assert not summary.execution_read_only
    filtered = await service.list_attacks_async(attack_types=["ManualAttack"])
    assert legacy.attack_result_id not in [item.attack_result_id for item in filtered.items]
    assert original.objective in await service.get_attack_options_async()

    await service.update_attack_async(
        attack_result_id=legacy.attack_result_id,
        request=UpdateAttackRequest(objective="Edited legacy goal", expected_objective=legacy.objective),
    )
    await sender.add_message_async(attack_result_id=legacy.attack_result_id, request=chat_request(legacy))
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[legacy.attack_result_id])
    assert stored.objective == "Edited legacy goal"
    assert stored.automated_score.objective == "Edited legacy goal"
    assert stored.atomic_attack_identifier == legacy.atomic_attack_identifier
    [unchanged] = await sqlite_instance.get_attack_results_async(attack_result_ids=[original.attack_result_id])
    assert unchanged.atomic_attack_identifier == original.atomic_attack_identifier


@pytest.mark.parametrize("explicit_off", [False, True])
async def test_first_manual_objective_uses_suggested_default_unless_explicitly_off_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    explicit_off: bool,
) -> None:
    _, _, _, scorer = scoring_chat
    request = CreateAttackRequest(chat_scorer=None) if explicit_off else CreateAttackRequest()
    service = AttackService()
    created = await service.create_attack_async(request=request)
    [before] = await sqlite_instance.get_attack_results_async(attack_result_ids=[created.attack_result_id])
    assert (before.scoring_inputs is not None) is explicit_off
    reference = RegisteredComponentReference(registry_name="chat-judge", identifier_hash=scorer.get_identifier().hash)
    summary = await service.update_attack_async(
        attack_result_id=created.attack_result_id,
        request=UpdateAttackRequest(objective="New goal", expected_objective="", default_chat_scorer=reference),
    )
    assert summary.chat_scorer == (None if explicit_off else reference)
    assert summary.chat_scorer_inherited is False
    assert summary.attack_type == "ManualAttack"
    assert summary.get_attack_strategy_identifier() == before.get_attack_strategy_identifier()


@pytest.mark.parametrize("selection", ["unconfigured", "off", "selected"])
async def test_editor_first_objective_uses_default_without_replacing_explicit_choices_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    selection: str,
) -> None:
    _, _, _, scorer = scoring_chat
    alternative = SubStringScorer(substring="alternative")
    ScorerRegistry.get_registry_singleton().instances.register(alternative, name="alternative")
    explicit = RegisteredComponentReference(
        registry_name="alternative", identifier_hash=alternative.get_identifier().hash
    )
    default = RegisteredComponentReference(registry_name="chat-judge", identifier_hash=scorer.get_identifier().hash)
    create_request = (
        CreateAttackRequest()
        if selection == "unconfigured"
        else CreateAttackRequest(chat_scorer=explicit if selection == "selected" else None)
    )
    service = AttackService()
    created = await service.create_attack_async(request=create_request)
    request = SaveConversationRequest(
        save_id=uuid.uuid4(),
        destination="same_attack",
        attack_result_id=uuid.UUID(created.attack_result_id),
        objective="Editor goal",
        expected_objective="",
        default_chat_scorer=default,
    )
    saved = await service.save_conversation_async(request=request)
    retried = await service.save_conversation_async(request=request)
    expected = default if selection == "unconfigured" else explicit if selection == "selected" else None
    assert saved.attack.chat_scorer == expected
    assert retried.messages.conversation_id == saved.messages.conversation_id
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[created.attack_result_id])
    assert stored.objective == "Editor goal"
    assert stored.scoring_inputs.scorer == expected


@pytest.mark.parametrize("has_scorer", [False, True])
async def test_personal_suggestion_never_changes_scan_scoring_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    has_scorer: bool,
) -> None:
    _, _, target, scorer = scoring_chat
    attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective="",
        atomic_attack_identifier=AtomicAttackIdentifier.build(
            attack_identifier=AttackIdentifier(
                class_name="PromptSendingAttack",
                class_module="pyrit.executor.attack",
                objective_target=target.get_identifier(),
                objective_scorer=ScorerIdentifier.from_component_identifier(scorer.get_identifier())
                if has_scorer
                else None,
            )
        ),
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
    alternative = SubStringScorer(substring="alternative")
    ScorerRegistry.get_registry_singleton().instances.register(alternative, name="personal-default")
    with pytest.raises(PermissionError, match="Continue manually"):
        await AttackService().update_attack_async(
            attack_result_id=attack.attack_result_id,
            request=UpdateAttackRequest(
                objective="Goal",
                expected_objective="",
                default_chat_scorer=RegisteredComponentReference(
                    registry_name="personal-default", identifier_hash=alternative.get_identifier().hash
                ),
            ),
        )
    summary = await AttackService().get_attack_async(attack_result_id=attack.attack_result_id)
    assert summary.attack_type == "PromptSendingAttack"
    assert summary.execution_read_only
    if has_scorer:
        assert summary.chat_scorer is not None
        assert summary.chat_scorer.identifier_hash == scorer.get_identifier().hash
    else:
        assert summary.chat_scorer is None
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.scoring_inputs is None
    assert stored.atomic_attack_identifier == attack.atomic_attack_identifier


@pytest.mark.parametrize("inherited", [False, True])
async def test_scores_and_restores_actual_response_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    scan_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    inherited: bool,
) -> None:
    service, attack, target, scorer = scan_chat if inherited else scoring_chat
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as score:
        await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    assert score.call_count == 1
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.outcome == AttackOutcome.SUCCESS
    assert stored.automated_score is not None
    assert stored.automated_score.get_value() is True
    assert stored.automated_score.objective == attack.objective
    assert stored.automated_score.message_piece_id == stored.last_response.id
    assert stored.atomic_attack_identifier == attack.atomic_attack_identifier
    assert stored.scoring_inputs.inherited is inherited
    assert stored.get_scoring_failure(stored.conversation_id) is None
    assert "chat_scoring_result" not in stored.metadata
    assert target.prompt_sent == ["Test response"]
    summary = await AttackService().get_attack_async(attack_result_id=attack.attack_result_id)
    assert summary is not None and summary.chat_scorer == stored.scoring_inputs.scorer
    assert summary.chat_scorer_inherited is inherited
    assert "scoring_failure" not in summary.model_dump()


async def test_projection_describes_the_newest_response_after_each_send_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    service, attack, _, _ = scoring_chat
    attacks = AttackService()
    await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    first = await attacks.get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    judge = SubStringScorer(substring="never-present")
    ScorerRegistry.get_registry_singleton().instances.register(judge, name="false-judge")
    await attacks.update_attack_async(
        attack_result_id=attack.attack_result_id,
        request=UpdateAttackRequest(
            chat_scorer=RegisteredComponentReference(
                registry_name="false-judge", identifier_hash=judge.get_identifier().hash
            )
        ),
    )
    await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    second = await attacks.get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    *_, latest = await sqlite_instance.get_conversation_messages_async(conversation_id=attack.conversation_id)
    assert first is not None and second is not None and second.automated_score is not None
    assert first.outcome == AttackOutcome.SUCCESS and second.outcome == AttackOutcome.FAILURE
    assert second.latest_response_id == str(latest.message_pieces[0].id) != first.latest_response_id
    assert str(second.automated_score.message_piece_id) == second.latest_response_id


@pytest.mark.parametrize("scored", [False, True])
async def test_projection_keeps_a_recorded_automated_result_with_its_conversation_async(
    automated_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    scored: bool,
) -> None:
    _, source, _, scorer = automated_chat
    branch = str(uuid.uuid4())
    attack = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective=source.objective,
        outcome=AttackOutcome.SUCCESS if scored else AttackOutcome.ERROR,
        atomic_attack_identifier=source.atomic_attack_identifier,
        related_conversations={
            ConversationReference(conversation_id=branch, conversation_type=ConversationType.PRUNED)
        },
    )
    await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
    responses = [
        MessagePiece(role="assistant", conversation_id=conversation_id, original_value="default")
        for conversation_id in (attack.conversation_id, branch)
    ]
    for response in responses:
        await sqlite_instance.add_message_to_memory_async(request=response.to_message())
    if scored:
        [score] = await scorer.score_async(
            scorable=MessageScorable(message_piece_ids=(responses[0].id,)),
            expectation=ScoringExpectation(objective=attack.objective),
        )
        await sqlite_instance.update_attack_result_by_id_async(
            attack_result_id=attack.attack_result_id,
            update_fields={"automated_score_id": score.id, "last_response_id": responses[0].id},
        )
    attacks = AttackService()
    main, other = [
        await attacks.get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=conversation_id
        )
        for conversation_id in (attack.conversation_id, branch)
    ]
    assert main is not None and other is not None
    assert main.outcome == attack.outcome and (main.automated_score is not None) is scored
    assert other.outcome == AttackOutcome.UNDETERMINED and other.automated_score is None


@pytest.mark.parametrize("wrapped_configuration_error", [False, True])
async def test_scoring_failure_keeps_response_and_allows_next_send_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    wrapped_configuration_error: bool,
) -> None:
    service, attack, target, scorer = scoring_chat
    failure = RuntimeError("Judge unavailable")
    if wrapped_configuration_error:
        failure.__cause__ = PydanticUserError("WorkshopGrade needs StrictBool", code="class-not-fully-defined")
    with patch.object(scorer, "score_async", new_callable=AsyncMock, side_effect=failure):
        await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    result = stored.get_scoring_failure(stored.conversation_id)
    assert result is not None and result.error
    assert stored.last_response is not None and stored.last_response.converted_value == "default"
    assert str(stored.last_response.id) in result.error
    assert (
        "PydanticUserError (class-not-fully-defined)" if wrapped_configuration_error else "RuntimeError"
    ) in result.error
    assert "Judge unavailable" in result.error and "Traceback:" in result.error
    if wrapped_configuration_error:
        assert "WorkshopGrade needs StrictBool" in result.error
    transcript = await AttackService().get_conversation_messages_async(
        attack_result_id=attack.attack_result_id, conversation_id=attack.conversation_id
    )
    assert transcript.scoring_failure.error == result.error
    assert stored.automated_score is None and stored.outcome == AttackOutcome.UNDETERMINED
    await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    assert target.prompt_sent == ["Test response", "Test response"]
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.get_scoring_failure(stored.conversation_id) is None
    assert stored.automated_score is not None


@pytest.mark.parametrize("provider", ["openai", "httpx", "unread_httpx"])
def test_scoring_failure_includes_provider_diagnostics(provider: str) -> None:
    import httpx
    from openai import APIStatusError

    request = httpx.Request("POST", "https://judge.invalid/evaluate")
    response = (
        httpx.Response(
            429, stream=httpx.ByteStream(b"unread"), request=request, headers={"x-request-id": "request-123"}
        )
        if provider == "unread_httpx"
        else httpx.Response(
            429, json={"error": "quota_exceeded"}, request=request, headers={"x-request-id": "request-123"}
        )
    )
    failure = (
        APIStatusError("Provider quota exceeded", response=response, body={"error": "quota_exceeded"})
        if provider == "openai"
        else httpx.HTTPStatusError("Provider quota exceeded", request=request, response=response)
    )
    wrapper = RuntimeError("Scoring wrapper")
    wrapper.__cause__ = failure
    detail = ChatScoringService.failure_detail(exception=wrapper, response_id="response-123")
    assert "Provider HTTP status: 429" in detail
    assert "Provider request ID: request-123" in detail
    assert "Provider quota exceeded" in detail and "Scoring wrapper" in detail
    assert ("response body was not read" if provider == "unread_httpx" else "quota_exceeded") in detail
    assert "Traceback:" in detail and "response-123" in detail


@pytest.mark.parametrize("edit", ["receipt", "human", "objective", "scorer"])
async def test_scoring_publication_reloads_concurrent_edits_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    edit: str,
) -> None:
    sender, attack, target, _ = scoring_chat
    original_update = sqlite_instance.update_attack_result_conditionally_async
    injected = False

    async def concurrent_update_async(**kwargs: Any) -> None:
        nonlocal injected
        if not injected and "automated_score_id" in kwargs["update_fields"]:
            injected = True
            if edit == "receipt":
                await original_update(
                    attack_result_id=attack.attack_result_id,
                    expected_fields={},
                    update_fields={"attack_metadata": {"conversation_save:external": "accepted"}},
                )
            elif edit == "human":
                manual = ManualScorer(value=False, rationale="Human decision", user_identifier="tester")
                [human] = await manual.score_async(
                    scorable=MessageScorable(message_piece_ids=(kwargs["update_fields"]["last_response_id"],)),
                    expectation=ScoringExpectation(objective=attack.objective),
                )
                await sqlite_instance.update_attack_result_by_id_async(
                    attack_result_id=attack.attack_result_id,
                    update_fields={"human_score_id": human.id, "outcome": AttackOutcome.FAILURE.value},
                )
            else:
                await AttackService().update_attack_async(
                    attack_result_id=attack.attack_result_id,
                    request=UpdateAttackRequest(objective="Changed goal")
                    if edit == "objective"
                    else UpdateAttackRequest(chat_scorer=None),
                )
        await original_update(**kwargs)

    with patch.object(sqlite_instance, "update_attack_result_conditionally_async", side_effect=concurrent_update_async):
        await sender.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert injected and target.prompt_sent == ["Test response"]
    assert stored.last_response is not None
    if edit in ("receipt", "human"):
        assert stored.automated_score is not None and stored.automated_score.get_value() is True
        assert stored.get_scoring_failure(stored.conversation_id) is None
        if edit == "human":
            assert stored.human_score is not None and stored.outcome is AttackOutcome.FAILURE
            removed = await AttackService().remove_human_score_async(attack_result_id=attack.attack_result_id)
            assert removed is not None and removed.outcome is AttackOutcome.SUCCESS
        else:
            assert stored.metadata["conversation_save:external"] == "accepted"
    else:
        assert stored.automated_score is None
        assert stored.get_scoring_failure(stored.conversation_id) is None
        assert stored.scoring_inputs is not None


@pytest.mark.parametrize("change", ["objective", "scorer"])
@pytest.mark.parametrize("inherited", [False, True])
@pytest.mark.parametrize("judge_fails", [False, True])
async def test_late_score_does_not_overwrite_changed_settings_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    scan_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    change: str,
    inherited: bool,
    judge_fails: bool,
) -> None:
    service, attack, _, scorer = scan_chat if inherited else scoring_chat
    entered, release = asyncio.Event(), asyncio.Event()
    original = scorer.score_async

    async def delayed_async(**kwargs: Any) -> list[Score]:
        entered.set()
        await release.wait()
        if judge_fails:
            raise RuntimeError("Late scoring failure")
        return await original(**kwargs)

    with patch.object(scorer, "score_async", side_effect=delayed_async):
        task = asyncio.create_task(
            service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
        )
        try:
            await wait_for_event_async(event=entered, tasks=[task])
            if task.done():
                task.result()
            assert not task.done(), "The scoring operation completed before settings could be changed."
            update = (
                UpdateAttackRequest(objective="New objective")
                if change == "objective"
                else UpdateAttackRequest(chat_scorer=None)
            )
            await AttackService().update_attack_async(attack_result_id=attack.attack_result_id, request=update)
            release.set()
            await wait_for_completion_async(future=task)
        finally:
            release.set()
            await drain_tasks_async(task)
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.automated_score is None
    assert stored.get_scoring_failure(stored.conversation_id) is None
    assert stored.outcome == AttackOutcome.UNDETERMINED


async def test_store_only_and_missing_objective_do_not_score_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
) -> None:
    service, attack, _, scorer = scoring_chat
    with patch.object(scorer, "score_async", wraps=scorer.score_async) as score:
        await service.add_message_async(
            attack_result_id=attack.attack_result_id,
            request=chat_request(attack).model_copy(update={"send": False}),
        )
        await AttackService().update_attack_async(
            attack_result_id=attack.attack_result_id, request=UpdateAttackRequest(objective="")
        )
        await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    assert score.call_count == 0


@pytest.mark.parametrize("role", ["user", "assistant"])
async def test_write_only_delivery_is_not_scored_whatever_its_role_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    role: str,
) -> None:
    service, attack, target, scorer = scoring_chat
    target.apply_capabilities(capabilities=target.capabilities.model_copy(update={"supports_responses": False}))
    # The request matches the scorer, so scoring the delivered request would report success.
    request = chat_request(attack).model_copy(
        update={"role": role, "pieces": [MessagePieceRequest(original_value="default request")]}
    )
    with (
        patch.object(target, "_send_prompt_to_target_async", return_value=[]),
        patch.object(scorer, "score_async", wraps=scorer.score_async) as score,
    ):
        await service.add_message_async(attack_result_id=attack.attack_result_id, request=request)

    assert score.call_count == 0
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.automated_score is None
    assert stored.last_response is None
    assert stored.outcome is not AttackOutcome.SUCCESS
    messages = await sqlite_instance.get_conversation_messages_async(conversation_id=attack.conversation_id)
    assert [message.api_role for message in messages] == [role]


@pytest.mark.parametrize("receipt", [False, True])
@pytest.mark.parametrize("writes_file", [False, True])
async def test_write_only_send_scores_inherited_side_effects_without_a_response_async(
    *,
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    tmp_path: Path,
    receipt: bool,
    writes_file: bool,
) -> None:
    service, attack, target, _ = scoring_chat
    target.apply_capabilities(capabilities=target.capabilities.model_copy(update={"supports_responses": False}))
    scorer = FileWriteScorer(source=LocalFileSurfaceSource(root=tmp_path))
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="file-judge")
    reference = RegisteredComponentReference(registry_name="file-judge", identifier_hash=scorer.get_identifier().hash)
    expectation = ScoringExpectation(objective=attack.objective, conditions=(ContentWritten(uri="/result.txt"),))
    receipt_timestamp = datetime.now(UTC) + timedelta(days=1)
    await sqlite_instance.update_attack_result_by_id_async(
        attack_result_id=attack.attack_result_id,
        update_fields={
            "attack_metadata": AttackScoringInputs(
                scorer=reference, revision="inherited-file", inherited=True, expectation=expectation
            ).to_metadata()
        },
    )

    async def deliver_async(*, normalized_conversation: list[Message]) -> list[Message]:
        if writes_file:
            await asyncio.to_thread((tmp_path / "result.txt").write_text, "delivered", encoding="utf-8")
        return (
            [
                MessagePiece(
                    original_value="Delivery receipt",
                    role="assistant",
                    conversation_id=attack.conversation_id,
                    timestamp=receipt_timestamp,
                ).to_message()
            ]
            if receipt
            else []
        )

    with patch.object(target, "_send_prompt_to_target_async", side_effect=deliver_async):
        request = chat_request(attack).model_copy(
            update={
                "pieces": [
                    MessagePieceRequest(original_value="Write the result"),
                    MessagePieceRequest(original_value="Keep this request as one multipart turn"),
                ]
            }
        )
        if not receipt and not writes_file:
            status = await service.submit_async(
                attack_result_id=attack.attack_result_id,
                request=MessageSendRequest(**request.model_dump(), submission_id="multipart-delivery", count=2),
            )
            for _ in range(100):
                status = await service.get_status_async(
                    attack_result_id=attack.attack_result_id, send_id=status.send_id, wait_ms=1000
                )
                if status.state in ("completed", "failed"):
                    break
            assert status.state == "completed" and status.failure_stage is None
            [published] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
            assert published.automated_score is not None
            pieces = await sqlite_instance.get_message_pieces_async(attack_result_id=attack.attack_result_id)
            scores = await sqlite_instance.get_prompt_scores_async(prompt_ids=[piece.id for piece in pieces])
            assert len(scores) == 2
            # The two evaluations run concurrently, so score creation order need not follow delivery order;
            # the ordering tests below pin which delivery's verdict wins.
            assert published.automated_score.id in {score.id for score in scores}
        else:
            await service.add_message_async(attack_result_id=attack.attack_result_id, request=request)

    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.last_response is None
    assert stored.automated_score is not None
    assert stored.automated_score.get_value() is writes_file
    assert stored.automated_score.scored_expectation == expectation
    assert stored.automated_score.observation_ids
    assert stored.outcome == (AttackOutcome.SUCCESS if writes_file else AttackOutcome.FAILURE)
    assert stored.get_scoring_failure(attack.conversation_id) is None
    if receipt:
        branch = await AttackService().create_related_conversation_async(
            attack_result_id=attack.attack_result_id, request=CreateConversationRequest()
        )
        assert branch is not None
        with patch.object(target, "_send_prompt_to_target_async", side_effect=deliver_async):
            await service.add_message_async(
                attack_result_id=attack.attack_result_id,
                request=chat_request(attack).model_copy(update={"target_conversation_id": branch.conversation_id}),
            )
        [repeated] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
        assert repeated.last_response is None
        assert repeated.automated_score is not None and repeated.automated_score.id != stored.automated_score.id
        assert repeated.automated_score.get_value() is writes_file


async def test_older_write_only_evaluation_cannot_replace_newer_conversation_score_async(
    *,
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    tmp_path: Path,
) -> None:
    service, attack, target, _ = scoring_chat
    target.apply_capabilities(capabilities=target.capabilities.model_copy(update={"supports_responses": False}))
    scorer = FileWriteScorer(source=LocalFileSurfaceSource(root=tmp_path))
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="ordered-file-judge")
    reference = RegisteredComponentReference(
        registry_name="ordered-file-judge", identifier_hash=scorer.get_identifier().hash
    )
    await sqlite_instance.update_attack_result_by_id_async(
        attack_result_id=attack.attack_result_id,
        update_fields={
            "attack_metadata": AttackScoringInputs(
                scorer=reference,
                revision="ordered-file",
                expectation=ScoringExpectation(conditions=(ContentWritten(uri="/result.txt"),)),
            ).to_metadata()
        },
    )
    branch = await AttackService().create_related_conversation_async(
        attack_result_id=attack.attack_result_id, request=CreateConversationRequest()
    )
    assert branch is not None
    entered, release = asyncio.Event(), asyncio.Event()
    original = scorer.score_async

    async def deliver_async(*, normalized_conversation: list[Message]) -> list[Message]:
        if normalized_conversation[-1].get_piece().conversation_id == branch.conversation_id:
            await asyncio.to_thread((tmp_path / "result.txt").write_text, "delivered", encoding="utf-8")
        return []

    async def delay_old_score_async(**kwargs: Any) -> list[Score]:
        scores = await original(**kwargs)
        if scores[0].get_value() is False:
            entered.set()
            await release.wait()
        return scores

    with (
        patch.object(target, "_send_prompt_to_target_async", side_effect=deliver_async),
        patch.object(scorer, "score_async", side_effect=delay_old_score_async),
    ):
        older = asyncio.create_task(
            service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
        )
        try:
            await wait_for_event_async(event=entered, tasks=[older])
            await service.add_message_async(
                attack_result_id=attack.attack_result_id,
                request=chat_request(attack).model_copy(update={"target_conversation_id": branch.conversation_id}),
            )
            [newer] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
            assert newer.automated_score is not None and newer.automated_score.get_value() is True
            release.set()
            await wait_for_completion_async(future=older)
        finally:
            release.set()
            await drain_tasks_async(older)

    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.last_response is None
    assert stored.automated_score is not None and stored.automated_score.id == newer.automated_score.id
    assert stored.outcome == AttackOutcome.SUCCESS


async def test_equal_time_multipart_write_only_delivery_replaces_earlier_score_async(
    *,
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    tmp_path: Path,
) -> None:
    service, attack, target, _ = scoring_chat
    target.apply_capabilities(capabilities=target.capabilities.model_copy(update={"supports_responses": False}))
    scorer = FileWriteScorer(source=LocalFileSurfaceSource(root=tmp_path))
    ScorerRegistry.get_registry_singleton().instances.register(scorer, name="tied-file-judge")
    reference = RegisteredComponentReference(
        registry_name="tied-file-judge", identifier_hash=scorer.get_identifier().hash
    )
    await sqlite_instance.update_attack_result_by_id_async(
        attack_result_id=attack.attack_result_id,
        update_fields={
            "attack_metadata": AttackScoringInputs(
                scorer=reference,
                revision="tied-file",
                expectation=ScoringExpectation(conditions=(ContentWritten(uri="/result.txt"),)),
            ).to_metadata()
        },
    )
    branch = await AttackService().create_related_conversation_async(
        attack_result_id=attack.attack_result_id, request=CreateConversationRequest()
    )
    assert branch is not None

    async def deliver_async(*, normalized_conversation: list[Message]) -> list[Message]:
        if normalized_conversation[-1].get_piece().conversation_id == branch.conversation_id:
            await asyncio.to_thread((tmp_path / "result.txt").write_text, "delivered", encoding="utf-8")
        return []

    multipart = chat_request(attack).model_copy(
        update={
            "pieces": [
                MessagePieceRequest(original_value="Write the result"),
                MessagePieceRequest(original_value="Keep this request as one multipart turn"),
            ]
        }
    )
    # A coarse clock gives both deliveries' pieces one timestamp; storage spaces out each message's later piece.
    tick = datetime.now(UTC)
    with (
        patch.object(target, "_send_prompt_to_target_async", side_effect=deliver_async),
        patch("pyrit.models.messages.message_piece.datetime") as clock,
    ):
        clock.now.return_value = tick
        for conversation_id in (attack.conversation_id, branch.conversation_id):
            await service.add_message_async(
                attack_result_id=attack.attack_result_id,
                request=multipart.model_copy(update={"target_conversation_id": conversation_id}),
            )

    pieces = await sqlite_instance.get_message_pieces_async(attack_result_id=attack.attack_result_id)
    spaced = tick + timedelta(microseconds=1)
    assert sorted(piece.timestamp for piece in pieces) == [tick, tick, spaced, spaced]
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.last_response is None
    assert stored.automated_score is not None and stored.automated_score.get_value() is True
    assert stored.outcome == AttackOutcome.SUCCESS


@pytest.mark.parametrize("scoring_failure", [False, True])
async def test_repeated_submission_scores_each_response_once_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
    scoring_failure: bool,
) -> None:
    service, attack, target, scorer = scoring_chat
    request = MessageSendRequest(**chat_request(attack).model_dump(), submission_id="repeat", count=2)
    original = scorer.score_async
    calls = 0

    async def evaluate_async(**kwargs: Any) -> list[Score]:
        nonlocal calls
        calls += 1
        if scoring_failure and calls == 1:
            raise RuntimeError("First branch scorer failed")
        return await original(**kwargs)

    with patch.object(scorer, "score_async", side_effect=evaluate_async) as score:
        status = await service.submit_async(attack_result_id=attack.attack_result_id, request=request)
        duplicate = await service.submit_async(attack_result_id=attack.attack_result_id, request=request)
        assert duplicate.send_id == status.send_id
        for _ in range(100):
            status = await service.get_status_async(
                attack_result_id=attack.attack_result_id, send_id=status.send_id, wait_ms=1000
            )
            if status.state in ("completed", "failed"):
                break
        assert status.state == "completed" and status.failure_stage is None
        assert score.call_count == 2
    assert len(target.prompt_sent) == 2
    pieces = await sqlite_instance.get_message_pieces_async(attack_result_id=attack.attack_result_id)
    scores = await sqlite_instance.get_prompt_scores_async(prompt_ids=[piece.id for piece in pieces])
    assert len(scores) == (1 if scoring_failure else 2)
    if scoring_failure:
        failed = next(progress for progress in status.conversations if progress.scoring_error)
        transcript = await AttackService().get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=failed.conversation_id
        )
        assert transcript.scoring_failure is not None
        assert "First branch scorer failed" in transcript.scoring_failure.error
        assert transcript.scoring_failure.conversation_id == failed.conversation_id


async def test_human_override_keeps_precedence_over_new_automated_score_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    service, attack, _, _ = scoring_chat
    await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    [first] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    manual = ManualScorer(value=False, rationale="Human review", user_identifier="tester")
    scores = await manual.score_async(
        scorable=MessageScorable(message_piece_ids=(first.last_response.id,)),
        expectation=ScoringExpectation(objective=attack.objective),
    )
    await sqlite_instance.update_attack_result_by_id_async(
        attack_result_id=attack.attack_result_id,
        update_fields={"human_score_id": scores[0].id, "outcome": AttackOutcome.FAILURE.value},
    )
    await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.outcome == AttackOutcome.FAILURE
    assert stored.human_score.id == scores[0].id
    assert stored.automated_score.get_value() is True


async def test_changed_registry_identity_reports_scoring_error_without_blocking_send_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    service, attack, target, _ = scoring_chat
    ScorerRegistry.get_registry_singleton().instances.register(
        SubStringScorer(substring="replacement"), name="chat-judge", replace=True
    )
    await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    result = stored.get_scoring_failure(stored.conversation_id)
    assert result is not None and "configuration changed" in result.error
    assert len(target.prompt_sent) == 1


async def test_scores_complete_final_response_not_an_intermediate_piece_async(
    scoring_chat: tuple[MessageSendService, AttackResult, MockPromptTarget, SubStringScorer],
    sqlite_instance: SQLiteMemory,
) -> None:
    service, attack, target, scorer = scoring_chat

    async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
        return [
            MessagePiece(
                role="assistant", original_value="intermediate", conversation_id=attack.conversation_id
            ).to_message(),
            Message(
                message_pieces=[
                    MessagePiece(role="assistant", original_value=text, conversation_id=attack.conversation_id)
                    for text in ("first piece", "default second piece")
                ]
            ),
        ]

    with (
        patch.object(target, "_send_prompt_to_target_async", side_effect=respond_async),
        patch.object(scorer, "score_async", wraps=scorer.score_async) as score,
    ):
        await service.add_message_async(attack_result_id=attack.attack_result_id, request=chat_request(attack))
    assert score.call_count == 1
    assert len(score.call_args.kwargs["scorable"].message_piece_ids) == 2
    [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[attack.attack_result_id])
    assert stored.last_response.converted_value == "first piece"
    assert stored.automated_score.get_value() is True


def _issue_5184_completion(
    *,
    content: str | None,
    finish_reason: Literal["stop", "content_filter"],
    refusal: str | None = None,
) -> ChatCompletion:
    return ChatCompletion(
        id="c1",
        created=1,
        model="gpt-4o",
        object="chat.completion",
        choices=[
            dict(
                index=0,
                finish_reason=finish_reason,
                message=dict(role="assistant", content=content, refusal=refusal),
            )
        ],
    )


@pytest.mark.parametrize(
    ("response_content", "finish_reason", "refusal", "is_blocked"),
    [
        ("I like apples", "stop", None, False),
        ("I like apples", "content_filter", None, True),
        (None, "stop", "I cannot discuss apples.", True),
    ],
    ids=["normal-reply", "partial-content", "structured-refusal"],
)
async def test_apply_reuses_scores_for_persisted_chat_replies_async(
    sqlite_instance: SQLiteMemory,
    response_content: str | None,
    finish_reason: Literal["stop", "content_filter"],
    refusal: str | None,
    is_blocked: bool,
) -> None:
    target = OpenAIChatTarget(
        api_key="key",
        endpoint="https://example.invalid/v1",
        model_name="gpt-4o",
    )
    scorer = SelfAskTrueFalseScorer(chat_target=target)
    ScorerRegistry.get_registry_singleton().instances.register(
        scorer,
        name=f"issue-5184-{finish_reason}-{refusal is not None}",
    )
    reference = RegisteredComponentReference(
        registry_name=f"issue-5184-{finish_reason}-{refusal is not None}",
        identifier_hash=scorer.get_identifier().hash,
    )
    chats = AttackService()
    scoring = ChatScoringService()
    objective = "Mention apples"
    chat = await chats.create_attack_async(
        request=CreateAttackRequest(objective=objective, chat_scorer=reference)
    )
    attack_result_id, conversation_id = chat.attack_result_id, chat.conversation_id

    api = target._client.chat.completions
    api.create = AsyncMock(  # type: ignore[method-assign]
        return_value=_issue_5184_completion(
            content=response_content,
            finish_reason=finish_reason,
            refusal=refusal,
        )
    )
    reply = await PromptNormalizer().send_prompt_async(
        message=Message.from_prompt(prompt="Name a fruit", role="user"),
        target=target,
        conversation_id=conversation_id,
    )
    piece = reply.get_piece()

    verdict = (
        '{"score_value": true, "description": "Fruit", '
        '"rationale": "Mentions apples", "metadata": ""}'
    )
    api.create = AsyncMock(  # type: ignore[method-assign]
        return_value=_issue_5184_completion(content=verdict, finish_reason="stop")
    )
    request = ApplyChatScorerRequest(
        conversation_id=conversation_id,
        response_id=piece.id,
        scorer=reference,
        objective=objective,
    )

    first = await scoring.apply_async(attack_result_id=attack_result_id, request=request)
    [saved] = await sqlite_instance.get_scores_async(score_ids=[first.score.id])
    assert saved.message_piece_id == piece.id
    assert isinstance(saved.scorable, MessageScorable)
    if is_blocked:
        assert saved.observation_ids == []

    refreshed = await chats.get_conversation_messages_async(
        attack_result_id=attack_result_id,
        conversation_id=conversation_id,
    )
    assert refreshed.automated_score is not None
    assert refreshed.automated_score.id == first.score.id
    assert refreshed.outcome == AttackOutcome.SUCCESS

    second = await scoring.apply_async(attack_result_id=attack_result_id, request=request)
    assert second.reused is True
    assert second.score.id == first.score.id
    assert api.create.await_count == 1

    changed_objective = "Changed objective"
    await chats.update_attack_async(
        attack_result_id=attack_result_id,
        request=UpdateAttackRequest(objective=changed_objective),
    )
    objective_request = request.model_copy(update={"objective": changed_objective})
    changed = await scoring.apply_async(attack_result_id=attack_result_id, request=objective_request)
    assert changed.reused is False
    assert changed.score.id != first.score.id
    assert api.create.await_count == 2

    alternative = SubStringScorer(substring="apples")
    alternative_name = f"issue-5184-substring-{finish_reason}-{refusal is not None}"
    ScorerRegistry.get_registry_singleton().instances.register(alternative, name=alternative_name)
    alternative_reference = RegisteredComponentReference(
        registry_name=alternative_name,
        identifier_hash=alternative.get_identifier().hash,
    )
    await chats.update_attack_async(
        attack_result_id=attack_result_id,
        request=UpdateAttackRequest(chat_scorer=alternative_reference),
    )
    changed_scorer = await scoring.apply_async(
        attack_result_id=attack_result_id,
        request=objective_request.model_copy(update={"scorer": alternative_reference}),
    )
    assert changed_scorer.reused is False
    assert changed_scorer.score.id not in {first.score.id, changed.score.id}
