# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import asyncio
import base64
import json
import uuid
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import HTTPException, Request
from sqlalchemy.orm import Session

from pyrit.backend.mappers import target_object_to_instance
from pyrit.backend.models import (
    AddMessageRequest,
    AddMessageResponse,
    CreateAttackRequest,
    CreateConversationRequest,
    PaginationInfo,
    TargetListResponse,
    UpdateAttackRequest,
)
from pyrit.backend.models.attacks import (
    ConversationMessageRequest,
    ConversationPieceRequest,
    SaveConversationRequest,
)
from pyrit.backend.models.message_sends import MessageSendRequest, MessageSendState
from pyrit.backend.routes.attacks import get_saved_conversation_async as get_saved_conversation_route_async
from pyrit.backend.routes.attacks import save_conversation_async as save_conversation_route_async
from pyrit.backend.services import AttackService, TargetService
from pyrit.backend.services.manual_send_scheduler import ManualSendConflictError
from pyrit.backend.services.media_persistence import remove_created_media_async
from pyrit.backend.services.target_service import StaleTargetCursorError
from pyrit.memory import PromptMemoryEntry, SQLiteMemory
from pyrit.memory.memory_interface import AttackStateConflictError
from pyrit.models import (
    AtomicAttackIdentifier,
    AttackIdentifier,
    AttackResult,
    Conversation,
    ConversationReference,
    ConversationType,
    Message,
    MessagePiece,
    ParameterResolution,
    PromptDataType,
    RequestGenerationInfo,
    RequestTraceContext,
    Score,
    TargetCapabilities,
)
from pyrit.models.catalog import TargetInstance
from pyrit.models.component_spec import TargetBinding
from pyrit.prompt_target import OpenAIResponseTarget, TargetConfiguration
from pyrit.score import ScorerPromptValidator
from unit.async_utils import TEST_WATCHDOG_SECONDS, settle_tasks_async, wait_for_completion_async, wait_for_event_async
from unit.backend.mocks import _settle_send_async, message_send_lifecycle_async
from unit.mocks import MockPromptTarget, get_mock_target_identifier, run_memory_session_async


def draft(*, value: str = "Original prompt", operator: str = "owner") -> SaveConversationRequest:
    return SaveConversationRequest(
        save_id=uuid.uuid4(),
        destination="new_attack",
        objective="Original objective",
        operator=operator,
        messages=[
            ConversationMessageRequest(
                role="user",
                pieces=[ConversationPieceRequest(data_type="text", original_value=value)],
            )
        ],
    )


def generation_metadata(temperature: float) -> dict[str, Any]:
    return RequestGenerationInfo(
        temperature=ParameterResolution(requested=temperature, resolved=temperature, source="request")
    ).to_metadata()


@pytest.fixture
def editor_target(patch_central_database: None) -> Iterator[MockPromptTarget]:
    target = MockPromptTarget()
    service = MagicMock(spec=TargetService)
    service.get_target_object.return_value = target
    service.saved_capabilities.side_effect = lambda **kwargs: target.capabilities

    async def instance_async(*, target_registry_name: str) -> TargetInstance:
        return target_object_to_instance(target_registry_name, target)

    async def list_async(*, cursor: str | None = None) -> TargetListResponse:
        return TargetListResponse(
            items=[target_object_to_instance("selected", target)],
            pagination=PaginationInfo(limit=50, has_more=False),
        )

    service.get_target_async.side_effect = instance_async
    service.list_targets_async.side_effect = list_async
    with (
        patch("pyrit.backend.services.attack_service.get_target_service", return_value=service),
        patch("pyrit.backend.services.message_send_service.get_target_service", return_value=service),
    ):
        yield target


@pytest.fixture
def response_target(patch_central_database: None) -> Iterator[OpenAIResponseTarget]:
    target = OpenAIResponseTarget(
        endpoint="https://example.invalid/v1/responses", model_name="unit-test", api_key="unit-test"
    )
    service = MagicMock(spec=TargetService)
    service.get_target_object.return_value = target
    service.saved_capabilities.side_effect = lambda **kwargs: target.capabilities
    service.get_target_async.return_value = target_object_to_instance("responses", target)
    service.list_targets_async.return_value = TargetListResponse(
        items=[target_object_to_instance("responses", target)],
        pagination=PaginationInfo(limit=50, has_more=False),
    )
    with patch("pyrit.backend.services.attack_service.get_target_service", return_value=service):
        yield target


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.filterwarnings("error:Pydantic serializer warnings:UserWarning")
class TestConversationEditor:
    @pytest.mark.parametrize("insert", [False, True], ids=["edited", "inserted"])
    async def test_mixed_piece_timestamps_survive_reload_async(
        self, sqlite_instance: SQLiteMemory, insert: bool
    ) -> None:
        service = AttackService()
        request = draft()
        request.messages = []
        source = await service.save_conversation_async(request=request)
        source_id = source.messages.conversation_id
        originals = [
            MessagePiece(
                role="user",
                original_value=value,
                conversation_id=source_id,
                sequence=0,
                timestamp=datetime(2025, 1, 1, 12, index, tzinfo=UTC),
            )
            for index, value in enumerate(["First", "Second", "Third"])
        ]
        await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=originals)
        branch = draft(value="New first")
        branch.messages[0].pieces[0].prompt_metadata = {"_pyrit_source_sent_at": "2020-01-01T00:00:00Z"}
        branch.source_attack_result_id = uuid.UUID(source.attack.attack_result_id)
        branch.source_conversation_id = uuid.UUID(source_id)
        if not insert:
            branch.messages[0].pieces[0].source_piece_id = originals[0].id
        branch.messages[0].pieces.extend(
            ConversationPieceRequest(data_type="text", original_value=piece.original_value, source_piece_id=piece.id)
            for piece in originals[1:]
        )
        saved = await service.save_conversation_async(request=branch)
        conversation_id = saved.messages.conversation_id
        loaded = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
        assert [piece.original_value for piece in loaded] == ["New first", "Second", "Third"]
        assert loaded[0].timestamp > originals[-1].timestamp
        assert all("_pyrit_source_sent_at" not in piece.prompt_metadata for piece in loaded)
        assert [piece.timestamp for piece in loaded[1:]] == [piece.timestamp for piece in originals[1:]]

        page = await sqlite_instance.get_conversation_message_page_async(conversation_id=conversation_id, limit=2)
        assert page.next_cursor is not None
        tail = await sqlite_instance.get_conversation_message_page_async(
            conversation_id=conversation_id, cursor=page.next_cursor
        )
        assert [piece.original_value for piece in tail.messages[0].message_pieces] == ["Third"]
        assert tail.messages[0].message_pieces[0].timestamp == originals[2].timestamp

    @pytest.mark.parametrize("same_attack", [False, True])
    @pytest.mark.parametrize(
        "change", ["unchanged", "original", "converted", "role", "new", "original_type", "converted_type"]
    )
    @pytest.mark.parametrize("submitted_evidence", ["stale", "forged", "omitted"])
    async def test_saved_generation_evidence_requires_unchanged_verified_source_async(
        self,
        *,
        sqlite_instance: SQLiteMemory,
        managed_media_path: Path,
        same_attack: bool,
        change: str,
        submitted_evidence: str,
    ) -> None:
        service = AttackService()
        source_request = draft()
        source_request.messages = []
        source = await service.save_conversation_async(request=source_request)
        evidence = generation_metadata(0.2)
        content_path = managed_media_path.with_name("generation-content.txt")
        if change.endswith("_type"):
            await asyncio.to_thread(content_path.write_text, "Original", encoding="utf-8")
        originals = [
            MessagePiece(
                role="user",
                original_value=str(content_path) if change.endswith("_type") else f"Original {index}",
                conversation_id=source.messages.conversation_id,
                sequence=0,
                timestamp=datetime(2025, 1, 1, 12, index, tzinfo=UTC),
                prompt_metadata={**evidence, "custom": "source"},
            )
            for index in range(2)
        ]
        await sqlite_instance.add_message_pieces_to_memory_async(message_pieces=originals)
        submitted = {
            "custom": "client",
            "video_id": "preserved",
            "request_generation_config": {"temperature": 0},
            **(
                generation_metadata(1.9 if submitted_evidence == "forged" else 0.2)
                if submitted_evidence != "omitted"
                else {}
            ),
        }
        saved = await service.save_conversation_async(
            request=SaveConversationRequest(
                save_id=uuid.uuid4(),
                destination="same_attack" if same_attack else "new_attack",
                attack_result_id=source.attack.attack_result_id if same_attack else None,
                source_attack_result_id=source.attack.attack_result_id,
                source_conversation_id=source.messages.conversation_id,
                operator="owner",
                messages=[
                    ConversationMessageRequest(
                        role="developer" if change == "role" else "user",
                        pieces=[
                            ConversationPieceRequest(
                                source_piece_id=None if change == "new" else piece.id,
                                original_value="Edited" if change == "original" else piece.original_value,
                                converted_value="Edited" if change == "converted" else piece.converted_value,
                                data_type="binary_path" if change == "original_type" else "text",
                                converted_value_data_type="binary_path" if change == "converted_type" else "text",
                                prompt_metadata=submitted,
                            )
                            for piece in originals
                        ],
                    )
                ],
            )
        )
        stored = await sqlite_instance.get_message_pieces_async(conversation_id=saved.messages.conversation_id)
        assert len(stored) == 2
        if change == "unchanged":
            assert sorted(piece.timestamp for piece in stored) == [piece.timestamp for piece in originals]
        else:
            assert all(piece.timestamp > originals[-1].timestamp for piece in stored)
        for piece in [*stored, *saved.messages.messages[0].message_pieces]:
            if change == "unchanged":
                assert (
                    piece.prompt_metadata[RequestGenerationInfo.METADATA_KEY]
                    == evidence[RequestGenerationInfo.METADATA_KEY]
                )
                assert piece.prompt_metadata["custom"] == "source"
            else:
                assert RequestGenerationInfo.METADATA_KEY not in piece.prompt_metadata
                assert piece.prompt_metadata["custom"] == "client"
                assert piece.prompt_metadata["video_id"] == "preserved"
                assert piece.prompt_metadata["request_generation_config"] == {"temperature": 0}
        original_stored = await sqlite_instance.get_message_pieces_async(
            conversation_id=source.messages.conversation_id
        )
        assert all(
            piece.prompt_metadata[RequestGenerationInfo.METADATA_KEY] == evidence[RequestGenerationInfo.METADATA_KEY]
            for piece in original_stored
        )

    @pytest.mark.parametrize("entrypoint", ["save", "create", "send_false"])
    @pytest.mark.parametrize("role", ["user", "simulated_assistant"])
    @pytest.mark.parametrize("valid_evidence", [False, True])
    async def test_injected_history_discards_client_generation_evidence_async(
        self, *, sqlite_instance: SQLiteMemory, entrypoint: str, role: str, valid_evidence: bool
    ) -> None:
        service = AttackService()
        metadata = {
            "custom": "preserved",
            **(
                generation_metadata(1.9)
                if valid_evidence
                else {RequestGenerationInfo.METADATA_KEY: {"temperature": {"requested": 1.9, "source": "explicit"}}}
            ),
        }
        messages = [
            ConversationMessageRequest(
                role=role,
                pieces=[
                    ConversationPieceRequest(original_value=f"Injected {index}", prompt_metadata=metadata)
                    for index in range(2)
                ],
            )
        ]
        if entrypoint == "create":
            created = await service.create_attack_async(request=CreateAttackRequest(prepended_conversation=messages))
            conversation_id = created.conversation_id
        else:
            request = draft()
            request.messages = messages if entrypoint == "save" else []
            saved = await service.save_conversation_async(request=request)
            conversation_id = saved.messages.conversation_id
            if entrypoint == "send_false":
                await service.add_message_async(
                    attack_result_id=saved.attack.attack_result_id,
                    request=AddMessageRequest(
                        target_conversation_id=conversation_id, role=role, send=False, pieces=messages[0].pieces
                    ),
                )
        stored = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
        assert len(stored) == 2
        for piece in stored:
            assert RequestGenerationInfo.METADATA_KEY not in piece.prompt_metadata
            assert piece.prompt_metadata["custom"] == "preserved"
            assert piece.prompt_metadata["prepended_history"] is True
        assert RequestGenerationInfo.METADATA_KEY in metadata

    @pytest.mark.parametrize("destination", ["same_attack", "new_attack"])
    async def test_save_uuid_request_api_and_export_round_trip_async(
        self, *, sqlite_instance: SQLiteMemory, destination: str
    ) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        payload = draft(value="Edited copy").model_dump(mode="json", warnings="error")
        payload.update(
            destination=destination,
            attack_result_id=source.attack.attack_result_id if destination == "same_attack" else None,
            source_attack_result_id=source.attack.attack_result_id,
            source_conversation_id=source.messages.conversation_id,
        )
        request = SaveConversationRequest.model_validate_json(json.dumps(payload))
        assert isinstance(request.source_attack_result_id, uuid.UUID)
        assert isinstance(request.source_conversation_id, uuid.UUID)
        with patch("pyrit.backend.routes.attacks.get_attack_service", return_value=service):
            saved = await save_conversation_route_async(body=request, request=Request({"type": "http"}))

        expected_id = (
            source.attack.attack_result_id
            if destination == "same_attack"
            else str(uuid.uuid5(request.save_id, "attack"))
        )
        response = AddMessageResponse.model_validate_json(saved.model_dump_json(warnings="error", round_trip=True))
        assert response.attack.attack_result_id == expected_id
        assert response.messages.conversation_id == str(request.save_id)
        [stored] = await sqlite_instance.get_attack_results_async(attack_result_ids=[expected_id])
        exported = AttackResult.model_validate_json(stored.model_dump_json(warnings="error"))
        assert exported.attack_result_id == expected_id
        assert isinstance(exported.attack_result_id, str)
        assert await service.save_conversation_async(request=request) == saved

    async def test_edit_exit_does_not_replace_history_already_read_by_an_inflight_send_async(
        self, *, editor_target: MockPromptTarget, sqlite_instance: SQLiteMemory
    ) -> None:
        service = AttackService()
        request = draft(value="Context seen by provider")
        request.messages[0].role = "system"
        request.target_registry_name = "selected"
        saved = await service.save_conversation_async(request=request)
        conversation_id = saved.messages.conversation_id
        piece = saved.messages.messages[0].message_pieces[0]
        edit = SaveConversationRequest(
            save_id=uuid.uuid4(),
            destination="same_attack",
            attack_result_id=saved.attack.attack_result_id,
            source_attack_result_id=saved.attack.attack_result_id,
            source_conversation_id=conversation_id,
            operator="owner",
            target_registry_name="selected",
            reuse_unsent_conversation=True,
            expected_source_piece_ids=[piece.id],
            messages=[
                ConversationMessageRequest(
                    role="system",
                    pieces=[ConversationPieceRequest(original_value="Changed context")],
                )
            ],
        )
        entered, release = asyncio.Event(), asyncio.Event()
        original_send = editor_target._send_prompt_to_target_async

        async def blocked_send_async(*, normalized_conversation: list[Message]) -> list[Message]:
            assert normalized_conversation[0].get_piece().converted_value == "Context seen by provider"
            entered.set()
            await release.wait()
            return await original_send(normalized_conversation=normalized_conversation)

        sends = service._message_send_service
        async with message_send_lifecycle_async(sends):
            with patch.object(editor_target, "_send_prompt_to_target_async", side_effect=blocked_send_async):
                status = await sends.submit_async(
                    attack_result_id=saved.attack.attack_result_id,
                    request=MessageSendRequest(
                        submission_id="inflight-edit",
                        target_conversation_id=conversation_id,
                        target_registry_name="selected",
                        pieces=[ConversationPieceRequest(original_value="Next prompt")],
                    ),
                )
                try:
                    await asyncio.wait_for(entered.wait(), timeout=TEST_WATCHDOG_SECONDS)
                    with pytest.raises(ManualSendConflictError, match="already in progress"):
                        await service.save_conversation_async(request=edit)
                    history = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
                    assert [item.id for item in history] == [piece.id]
                    assert history[0].converted_value == "Context seen by provider"
                finally:
                    release.set()
                assert (await _settle_send_async(service=sends, status=status)).state == MessageSendState.COMPLETED
            with pytest.raises(AttackStateConflictError, match="conversation changed"):
                await service.save_conversation_async(request=edit)
            with sends.reserve_conversation(conversation_id):
                pass

    async def test_same_attack_uses_original_target_capabilities_not_an_alias_async(
        self, sqlite_instance: SQLiteMemory
    ) -> None:
        original = MockPromptTarget()
        alias = MockPromptTarget()
        targets = {"origin": original, "alias": alias}
        target_service = MagicMock(spec=TargetService)
        target_service.get_target_object.side_effect = lambda target_registry_name: targets[target_registry_name]

        async def get_target_async(*, target_registry_name: str) -> TargetInstance:
            return target_object_to_instance(target_registry_name, targets[target_registry_name])

        target_service.get_target_async.side_effect = get_target_async
        with patch("pyrit.backend.services.attack_service.get_target_service", return_value=target_service):
            service = AttackService()
            request = draft()
            request.target_registry_name = "origin"
            source = await service.save_conversation_async(request=request)
            original.apply_capabilities(capabilities=TargetCapabilities(supports_multi_turn=True))
            assert original.get_identifier().hash == alias.get_identifier().hash
            request = draft(value="Copied context")
            request.destination = "same_attack"
            request.attack_result_id = uuid.UUID(source.attack.attack_result_id)
            request.target_registry_name = "alias"
            with pytest.raises(ValueError, match="editable history"):
                await service.save_conversation_async(request=request)
            request.destination = "new_attack"
            request.attack_result_id = None
            saved = await service.save_conversation_async(request=request)
            assert saved.attack.attack_result_id != source.attack.attack_result_id
            assert saved.messages.messages[0].message_pieces[0].original_value == "Copied context"
            assert len(await sqlite_instance.get_attack_results_async()) == 2

    @pytest.mark.parametrize("role", ["user", "simulated_assistant"])
    async def test_replay_rules_cover_same_attack_new_attack_and_copy_routes_async(
        self, *, editor_target: MockPromptTarget, sqlite_instance: SQLiteMemory, role: str
    ) -> None:
        service = AttackService()
        request = draft()
        request.target_registry_name = "selected"
        request.messages[0].role = role
        source = await service.save_conversation_async(request=request)
        editor_target.apply_capabilities(capabilities=TargetCapabilities(supports_multi_turn=True))
        copy = draft(value="Copied history")
        copy.target_registry_name = "selected"
        copy.source_attack_result_id = uuid.UUID(source.attack.attack_result_id)
        copy.source_conversation_id = uuid.UUID(source.messages.conversation_id)
        copy.messages[0].role = role
        with pytest.raises(ValueError, match="editable history"):
            await service.save_conversation_async(request=copy)
        copy.destination = "same_attack"
        copy.attack_result_id = uuid.UUID(source.attack.attack_result_id)
        with pytest.raises(ValueError, match="editable history"):
            await service.save_conversation_async(request=copy)
        with pytest.raises(ValueError, match="editable history"):
            await service.create_related_conversation_async(
                attack_result_id=source.attack.attack_result_id,
                request=CreateConversationRequest(
                    source_conversation_id=source.messages.conversation_id, cutoff_index=0
                ),
            )
        with pytest.raises(ValueError, match="editable history"):
            await service.create_attack_async(
                request=CreateAttackRequest(
                    target_registry_name="selected",
                    source_conversation_id=source.messages.conversation_id,
                    cutoff_index=0,
                )
            )
        copy.destination = "new_attack"
        copy.attack_result_id = None
        copy.target_registry_name = None
        unbound = await service.save_conversation_async(request=copy)
        assert unbound.attack.target_unbound
        assert unbound.messages.messages[0].message_pieces[0].original_value == "Copied history"
        assert editor_target.prompt_sent == []
        assert len(await sqlite_instance.get_attack_results_async()) == 2

    async def test_fresh_drafts_bind_and_send_without_editable_history_async(
        self, *, editor_target: MockPromptTarget
    ) -> None:
        editor_target.apply_capabilities(capabilities=TargetCapabilities())
        service = AttackService()
        request = draft()
        request.messages = []
        request.target_registry_name = "selected"
        bound = await service.save_conversation_async(request=request)
        assert not bound.attack.target_unbound
        request.save_id = uuid.uuid4()
        request.target_registry_name = None
        unbound = await service.save_conversation_async(request=request)
        await service.add_message_async(
            attack_result_id=unbound.attack.attack_result_id,
            request=AddMessageRequest(
                target_registry_name="selected",
                target_conversation_id=unbound.messages.conversation_id,
                pieces=[ConversationPieceRequest(original_value="First live request")],
            ),
        )
        assert editor_target.prompt_sent == ["First live request"]

    async def test_repeated_edit_exit_reuses_unsent_conversation_async(self, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        original_request = draft()
        saved = await service.save_conversation_async(request=original_request)
        conversation_id = saved.messages.conversation_id
        for value in ("First edit", "Second edit"):
            request = SaveConversationRequest(
                save_id=uuid.uuid4(),
                destination="same_attack",
                attack_result_id=saved.attack.attack_result_id,
                source_attack_result_id=saved.attack.attack_result_id,
                source_conversation_id=conversation_id,
                operator="owner",
                reuse_unsent_conversation=True,
                expected_source_piece_ids=[
                    piece.id for message in saved.messages.messages for piece in message.message_pieces
                ],
                messages=[
                    ConversationMessageRequest(role="user", pieces=[ConversationPieceRequest(original_value=value)])
                ],
            )
            saved = await service.save_conversation_async(request=request)
            assert saved.messages.conversation_id == conversation_id
            assert saved.messages.messages[0].message_pieces[0].original_value == value
            assert len(await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)) == 1
            assert await service.save_conversation_async(request=request) == saved
        assert not saved.attack.related_conversation_ids
        assert await service.save_conversation_async(request=original_request) == saved

    async def test_explicit_save_still_forks_unsent_conversation_async(self, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        request = draft(value="Explicit saved copy")
        request.destination = "same_attack"
        request.attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_conversation_id = uuid.UUID(source.messages.conversation_id)
        saved = await service.save_conversation_async(request=request)
        assert saved.messages.conversation_id != source.messages.conversation_id
        original = await sqlite_instance.get_message_pieces_async(conversation_id=source.messages.conversation_id)
        assert original[0].original_value == "Original prompt"

    @pytest.mark.parametrize("evidence", ["assistant", "request"])
    async def test_edit_exit_preserves_sent_conversation_async(
        self, *, sqlite_instance: SQLiteMemory, evidence: str
    ) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        conversation_id = source.messages.conversation_id
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[
                MessagePiece(
                    role="assistant" if evidence == "assistant" else "user",
                    original_value="Recorded target exchange",
                    conversation_id=conversation_id,
                    prompt_metadata={RequestTraceContext.REQUEST_METADATA_KEY: 1} if evidence == "request" else {},
                ),
            ]
        )
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
        request = draft(value="Edited history")
        request.destination = "same_attack"
        request.attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_conversation_id = uuid.UUID(conversation_id)
        request.reuse_unsent_conversation = True
        request.expected_source_piece_ids = [piece.id for piece in pieces]
        saved = await service.save_conversation_async(request=request)
        assert saved.messages.conversation_id != conversation_id
        assert list(await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)) == list(pieces)

    async def test_edit_exit_rejects_stale_source_async(self, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        request = draft(value="Stale edit")
        request.destination = "same_attack"
        request.attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_conversation_id = uuid.UUID(source.messages.conversation_id)
        request.reuse_unsent_conversation = True
        request.expected_source_piece_ids = []
        with pytest.raises(AttackStateConflictError, match="conversation changed"):
            await service.save_conversation_async(request=request)
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=source.messages.conversation_id)
        assert pieces[0].original_value == "Original prompt"

    async def test_edit_exit_detects_concurrent_message_before_commit_async(
        self, sqlite_instance: SQLiteMemory
    ) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        conversation_id = source.messages.conversation_id
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
        request = draft(value="Concurrent edit")
        request.destination = "same_attack"
        request.attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_conversation_id = uuid.UUID(conversation_id)
        request.reuse_unsent_conversation = True
        request.expected_source_piece_ids = [piece.id for piece in pieces]
        prepare = service._prepare_message_pieces_async

        async def concurrent_append_async(**kwargs: Any) -> list[MessagePiece]:
            prepared = await prepare(**kwargs)
            await sqlite_instance.add_message_pieces_to_memory_async(
                message_pieces=[
                    MessagePiece(role="user", original_value="Newer message", conversation_id=conversation_id),
                ]
            )
            return prepared

        with patch.object(service, "_prepare_message_pieces_async", side_effect=concurrent_append_async):
            with pytest.raises(AttackStateConflictError, match="history changed"):
                await service.save_conversation_async(request=request)
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)
        assert {piece.original_value for piece in pieces} == {"Original prompt", "Newer message"}

    @pytest.mark.parametrize("related", [False, True])
    async def test_lookup_upgraded_history_without_attack_link_async(
        self, *, sqlite_instance: SQLiteMemory, related: bool
    ) -> None:
        conversation_id = str(uuid.uuid4())
        attack = AttackResult(
            conversation_id=str(uuid.uuid4()) if related else conversation_id,
            objective="Saved before the conversation ownership migration",
            related_conversations={
                ConversationReference(conversation_id=conversation_id, conversation_type=ConversationType.PRUNED)
            }
            if related
            else set(),
        )
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
        # Migration 6ea3eb4b61c3 leaves the ownership link NULL in upgraded rows.
        await sqlite_instance.add_conversation_to_memory_async(
            conversation=Conversation(conversation_id=conversation_id)
        )
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[
                MessagePiece(role="user", original_value="Upgraded history", conversation_id=conversation_id)
            ]
        )
        metadata = await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id)
        assert metadata is not None and metadata.attack_result_id is None
        service = AttackService()
        expected = await service.get_conversation_messages_async(
            attack_result_id=attack.attack_result_id, conversation_id=conversation_id
        )
        with patch("pyrit.backend.routes.attacks.get_attack_service", return_value=service):
            loaded = await get_saved_conversation_route_async(conversation_id=conversation_id)
        assert loaded.attack.attack_result_id == attack.attack_result_id
        assert loaded.messages == expected
        assert loaded.messages.messages[0].message_pieces[0].original_value == "Upgraded history"
        assert await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id) == metadata
        copied_request = draft(value="Edited upgraded history")
        copied_request.source_attack_result_id = uuid.UUID(attack.attack_result_id)
        copied_request.source_conversation_id = uuid.UUID(conversation_id)
        copied_request.messages[0].pieces[0].source_piece_id = loaded.messages.messages[0].message_pieces[0].id
        copied = await service.save_conversation_async(request=copied_request)
        assert copied.messages.conversation_id != conversation_id
        assert (
            await service.get_conversation_messages_async(
                attack_result_id=attack.attack_result_id, conversation_id=conversation_id
            )
            == expected
        )

    @pytest.mark.parametrize("conversation_type", [ConversationType.ADVERSARIAL, ConversationType.PREPARATION])
    async def test_lookup_excludes_upgraded_internal_history_async(
        self, *, sqlite_instance: SQLiteMemory, conversation_type: ConversationType
    ) -> None:
        conversation_id = str(uuid.uuid4())
        attack = AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective="Internal history",
            related_conversations={
                ConversationReference(conversation_id=conversation_id, conversation_type=conversation_type)
            },
        )
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
        await sqlite_instance.add_conversation_to_memory_async(
            conversation=Conversation(conversation_id=conversation_id)
        )
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[MessagePiece(role="user", original_value="Internal", conversation_id=conversation_id)]
        )
        assert await AttackService().get_saved_conversation_async(conversation_id=conversation_id) is None

    @pytest.mark.parametrize("related", [False, True])
    async def test_lookup_saved_conversation_and_edit_copy_async(
        self, *, sqlite_instance: SQLiteMemory, related: bool
    ) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        if related:
            branch = draft(value="Related history")
            branch.destination = "same_attack"
            branch.attack_result_id = uuid.UUID(source.attack.attack_result_id)
            source = await service.save_conversation_async(request=branch)

        loaded = await service.get_saved_conversation_async(conversation_id=source.messages.conversation_id)
        assert loaded is not None
        assert loaded.attack.attack_result_id == source.attack.attack_result_id
        assert loaded.messages == source.messages
        request = draft(value="Edited copy")
        request.source_attack_result_id = uuid.UUID(loaded.attack.attack_result_id)
        request.source_conversation_id = uuid.UUID(loaded.messages.conversation_id)
        request.messages[0].pieces[0].source_piece_id = loaded.messages.messages[0].message_pieces[0].id
        copied = await service.save_conversation_async(request=request)
        assert copied.messages.conversation_id != loaded.messages.conversation_id
        assert copied.messages.messages[0].message_pieces[0].original_value == "Edited copy"
        assert await service.get_saved_conversation_async(conversation_id=loaded.messages.conversation_id) == loaded

        with patch("pyrit.backend.routes.attacks.get_attack_service", return_value=service):
            response = await get_saved_conversation_route_async(conversation_id=loaded.messages.conversation_id)
        assert response == loaded

    async def test_lookup_missing_or_unowned_conversation_async(self, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        missing = str(uuid.uuid4())
        assert await service.get_saved_conversation_async(conversation_id=missing) is None
        unowned = str(uuid.uuid4())
        await sqlite_instance.add_message_pieces_to_memory_async(
            message_pieces=[MessagePiece(role="user", original_value="Standalone history", conversation_id=unowned)]
        )
        assert await service.get_saved_conversation_async(conversation_id=unowned) is None
        with patch("pyrit.backend.routes.attacks.get_attack_service", return_value=service):
            with pytest.raises(HTTPException) as error:
                await get_saved_conversation_route_async(conversation_id=missing)
        assert error.value.status_code == 404

    @pytest.mark.parametrize("conversation_type", [ConversationType.ADVERSARIAL, ConversationType.PREPARATION])
    async def test_lookup_excludes_internal_conversation_async(self, conversation_type: ConversationType) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        internal = str(uuid.uuid4())
        source.attack.related_conversations.add(
            ConversationReference(conversation_id=internal, conversation_type=conversation_type)
        )
        with (
            patch.object(
                service._memory,
                "get_conversation_metadata_async",
                new_callable=AsyncMock,
                return_value=Conversation(conversation_id=internal, attack_result_id=source.attack.attack_result_id),
            ),
            patch.object(service, "get_attack_async", new_callable=AsyncMock, return_value=source.attack),
            patch.object(service, "get_conversation_messages_async", new_callable=AsyncMock) as messages,
        ):
            assert await service.get_saved_conversation_async(conversation_id=internal) is None
            messages.assert_not_awaited()

    @pytest.mark.parametrize("bound", [False, True])
    async def test_copy_keeps_existing_target_async(
        self, *, editor_target: MockPromptTarget, sqlite_instance: SQLiteMemory, bound: bool
    ) -> None:
        service = AttackService()
        initial = draft()
        initial.messages[0].role = "system"
        initial.target_registry_name = "selected" if bound else None
        source = await service.save_conversation_async(request=initial)
        request = draft()
        request.destination = "same_attack"
        request.attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.source_conversation_id = uuid.UUID(source.messages.conversation_id)
        request.target_registry_name = "selected" if bound else None
        request.messages = initial.messages

        saved = await service.save_conversation_async(request=request)

        assert saved.attack.attack_result_id == source.attack.attack_result_id
        assert saved.messages.conversation_id != source.messages.conversation_id
        assert saved.messages.messages[0].role == "system"
        assert saved.attack.target_unbound is (not bound)
        original = await sqlite_instance.get_conversation_metadata_async(
            conversation_id=source.messages.conversation_id
        )
        copied = await sqlite_instance.get_conversation_metadata_async(conversation_id=saved.messages.conversation_id)
        assert original is not None and copied is not None
        assert original.target_identifier == copied.target_identifier
        assert editor_target.prompt_sent == []

    @pytest.mark.parametrize("data_type", ["audio_path", "video_path"])
    @pytest.mark.parametrize("same_attack", [False, True])
    @pytest.mark.parametrize("converted", [False, True])
    async def test_save_rejects_unsupported_history_before_writing_async(
        self,
        *,
        response_target: OpenAIResponseTarget,
        sqlite_instance: SQLiteMemory,
        data_type: PromptDataType,
        same_attack: bool,
        converted: bool,
    ) -> None:
        service = AttackService()
        initial = draft()
        initial.target_registry_name = "responses"
        source = await service.save_conversation_async(request=initial) if same_attack else None
        before = await sqlite_instance.get_attack_results_async()
        request = draft()
        request.target_registry_name = "responses"
        if source:
            request.destination = "same_attack"
            request.attack_result_id = uuid.UUID(source.attack.attack_result_id)
            request.target_registry_name = None
        request.messages[0].pieces = [
            ConversationPieceRequest(
                data_type="text" if converted else data_type,
                original_value="original",
                converted_value="media" if converted else None,
                converted_value_data_type=data_type if converted else None,
            )
        ]
        request.messages.append(
            ConversationMessageRequest(
                role="simulated_assistant",
                pieces=[ConversationPieceRequest(original_value="reply")],
            )
        )
        with (
            patch.object(service, "_persist_base64_pieces_async", new_callable=AsyncMock) as persist,
            patch.object(response_target, "_send_prompt_to_target_async", new_callable=AsyncMock) as send,
        ):
            with pytest.raises(ValueError, match=data_type):
                await service.save_conversation_async(request=request)
            persist.assert_not_awaited()
            send.assert_not_awaited()
        assert await sqlite_instance.get_attack_results_async() == before
        assert await sqlite_instance.get_conversation_metadata_async(conversation_id=str(request.save_id)) is None
        assert await sqlite_instance.get_message_pieces_async(conversation_id=str(request.save_id)) == []

    @pytest.mark.parametrize("data_type", ["audio_path", "video_path"])
    @pytest.mark.parametrize("related", [False, True])
    async def test_targetless_media_is_saved_but_incompatible_binding_writes_nothing_async(
        self,
        *,
        response_target: OpenAIResponseTarget,
        sqlite_instance: SQLiteMemory,
        managed_media_path: Path,
        data_type: PromptDataType,
        related: bool,
    ) -> None:
        media = managed_media_path.with_name("history.bin")
        await asyncio.to_thread(media.write_bytes, b"history bytes")
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        request = draft()
        request.destination = "same_attack"
        request.attack_result_id = uuid.UUID(source.attack.attack_result_id)
        request.messages[0].pieces = [
            ConversationPieceRequest(
                data_type="text",
                original_value="original",
                converted_value=str(media),
                converted_value_data_type=data_type,
            )
        ]
        request.messages.append(
            ConversationMessageRequest(
                role="simulated_assistant",
                pieces=[ConversationPieceRequest(original_value="reply")],
            )
        )
        saved = await service.save_conversation_async(request=request)
        attack_id = saved.attack.attack_result_id
        before = (await sqlite_instance.get_attack_results_async(attack_result_ids=[attack_id]))[0]
        history = await sqlite_instance.get_message_pieces_async(conversation_id=saved.messages.conversation_id)
        assert history[0].converted_value_data_type == data_type
        assert saved.attack.target_unbound
        with patch.object(response_target, "_send_prompt_to_target_async", new_callable=AsyncMock) as send:
            with pytest.raises(ValueError, match=data_type):
                await service.add_message_async(
                    attack_result_id=attack_id,
                    request=AddMessageRequest(
                        target_conversation_id=source.messages.conversation_id
                        if related
                        else saved.messages.conversation_id,
                        target_registry_name="responses",
                        pieces=[ConversationPieceRequest(original_value="next")],
                    ),
                )
            send.assert_not_awaited()
        assert (await sqlite_instance.get_attack_results_async(attack_result_ids=[attack_id]))[0] == before
        for conversation_id in before.get_active_conversation_ids():
            assert (
                await sqlite_instance.get_conversation_metadata_async(
                    conversation_id=conversation_id,
                )
            ).target_identifier is None
        assert await sqlite_instance.get_message_pieces_async(conversation_id=saved.messages.conversation_id) == history

    async def test_supported_converted_history_can_save_and_bind_async(
        self,
        *,
        response_target: OpenAIResponseTarget,
        sqlite_instance: SQLiteMemory,
        managed_media_path: Path,
    ) -> None:
        media = managed_media_path.with_name("original.wav")
        await asyncio.to_thread(media.write_bytes, b"original audio bytes")
        service = AttackService()
        request = draft()
        request.messages[0].pieces = [
            ConversationPieceRequest(
                data_type="audio_path",
                original_value=str(media),
                converted_value="transcript",
                converted_value_data_type="text",
            )
        ]
        targetless = await service.save_conversation_async(request=request)
        attack = (
            await sqlite_instance.get_attack_results_async(
                attack_result_ids=[targetless.attack.attack_result_id],
            )
        )[0]
        bound = await service._bind_manual_target_async(attack=attack, registry_name="responses")
        assert bound.metadata["target_unbound"] is False
        request.save_id = uuid.uuid4()
        request.target_registry_name = "responses"
        saved = await service.save_conversation_async(request=request)
        assert saved.attack.target_unbound is False
        assert saved.messages.messages[0].message_pieces[0].converted_value == "transcript"

    @pytest.mark.parametrize("same_attack", [False, True])
    async def test_save_long_conversation_async(self, *, sqlite_instance: SQLiteMemory, same_attack: bool) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        request = SaveConversationRequest(
            save_id=uuid.uuid4(),
            destination="same_attack" if same_attack else "new_attack",
            attack_result_id=source.attack.attack_result_id if same_attack else None,
            source_attack_result_id=source.attack.attack_result_id,
            source_conversation_id=source.messages.conversation_id,
            operator="owner",
            messages=[
                ConversationMessageRequest(
                    role="system" if index == 0 else "user" if index % 2 else "simulated_assistant",
                    pieces=[ConversationPieceRequest(data_type="text", original_value=f"Message {index}")],
                )
                for index in range(201)
            ],
        )

        saved = await service.save_conversation_async(request=request)

        assert len(saved.messages.messages) == 201
        stored = await sqlite_instance.get_message_pieces_async(conversation_id=saved.messages.conversation_id)
        assert [piece.original_value for piece in stored] == [f"Message {index}" for index in range(201)]

    @pytest.mark.parametrize("change", ["original", "converted", "role", "unchanged"])
    async def test_source_scores_do_not_follow_edited_content_async(
        self, *, sqlite_instance: SQLiteMemory, change: str
    ) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft())
        piece = (await sqlite_instance.get_message_pieces_async(conversation_id=source.messages.conversation_id))[0]
        source_score = Score(score_value="true", score_type="true_false", message_piece_id=piece.id)
        (await sqlite_instance.add_scores_to_memory_async(scores=[source_score]))
        request = SaveConversationRequest(
            save_id=uuid.uuid4(),
            destination="same_attack",
            attack_result_id=source.attack.attack_result_id,
            source_attack_result_id=source.attack.attack_result_id,
            source_conversation_id=source.messages.conversation_id,
            operator="owner",
            messages=[
                ConversationMessageRequest(
                    role="developer" if change == "role" else "user",
                    pieces=[
                        ConversationPieceRequest(
                            source_piece_id=piece.id,
                            data_type="text",
                            original_value="Edited original" if change == "original" else piece.original_value,
                            converted_value="Edited converted" if change == "converted" else piece.converted_value,
                        )
                    ],
                )
            ],
        )
        saved = await service.save_conversation_async(request=request)
        edited = (await sqlite_instance.get_message_pieces_async(conversation_id=saved.messages.conversation_id))[0]
        assert edited.prompt_metadata["source_piece_id"] == str(piece.id)
        if change == "unchanged":
            assert edited.original_prompt_id == piece.original_prompt_id
            assert [score.id for score in (await sqlite_instance.get_prompt_scores_async(prompt_ids=[edited.id]))] == [
                source_score.id
            ]
            return
        assert edited.original_prompt_id == edited.id
        assert (await sqlite_instance.get_prompt_scores_async(prompt_ids=[edited.id])) == []
        edited_score = Score(score_value="false", score_type="true_false", message_piece_id=edited.id)
        (await sqlite_instance.add_scores_to_memory_async(scores=[edited_score]))
        assert [score.id for score in (await sqlite_instance.get_prompt_scores_async(prompt_ids=[edited.id]))] == [
            edited_score.id
        ]
        assert [score.id for score in (await sqlite_instance.get_prompt_scores_async(prompt_ids=[piece.id]))] == [
            source_score.id
        ]

    @pytest.mark.parametrize("change", ["related", "append", "edit", "delete"])
    @pytest.mark.parametrize("asynchronous", [False, True])
    async def test_binding_rejects_history_changed_after_validation_async(
        self, *, sqlite_instance: SQLiteMemory, editor_target: MockPromptTarget, change: str, asynchronous: bool
    ) -> None:
        service = AttackService()
        saved = await service.save_conversation_async(request=draft())
        conversation_id = saved.messages.conversation_id
        validate = service._validate_editor_target_async

        async def change_history_async(**kwargs: Any) -> None:
            await validate(**kwargs)
            if change == "related":
                (
                    await sqlite_instance.add_conversation_branches_to_attack_async(
                        attack_result_id=saved.attack.attack_result_id,
                        conversations=[Conversation(conversation_id=str(uuid.uuid4()))],
                        message_pieces=[],
                    )
                )
            elif change == "append":
                (
                    await sqlite_instance.add_message_pieces_to_memory_async(
                        message_pieces=[
                            MessagePiece(role="user", original_value="New", conversation_id=conversation_id)
                        ]
                    )
                )
            else:

                def change_entry(session: Session) -> None:
                    entry = session.query(PromptMemoryEntry).filter_by(conversation_id=conversation_id).one()
                    if change == "delete":
                        session.delete(entry)
                    else:
                        entry.converted_value = "Changed after validation"
                    session.commit()

                await run_memory_session_async(memory=sqlite_instance, operation=change_entry)

        with (
            patch.object(service, "_validate_editor_target_async", side_effect=change_history_async) as check,
            patch.object(
                service._message_send_service, "_send_and_store_message_async", new_callable=AsyncMock
            ) as send,
        ):
            with pytest.raises(AttackStateConflictError, match="changed"):
                request = AddMessageRequest(
                    target_conversation_id=conversation_id,
                    target_registry_name="selected",
                    pieces=[ConversationPieceRequest(data_type="text", original_value="Next")],
                )
                if asynchronous:
                    await service.submit_message_send_async(
                        attack_result_id=saved.attack.attack_result_id,
                        request=MessageSendRequest(**request.model_dump(), submission_id="history-check"),
                    )
                else:
                    await service.add_message_async(attack_result_id=saved.attack.attack_result_id, request=request)
            send.assert_not_awaited()
        check.assert_awaited_once()
        assert (await service.get_attack_async(attack_result_id=saved.attack.attack_result_id)).target_unbound
        assert (
            await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id)
        ).target_identifier is None

    @pytest.mark.parametrize("role", ["assistant", "tool"])
    def test_authored_real_response_roles_are_rejected(self, role: str) -> None:
        with pytest.raises(ValueError, match="simulated_assistant or simulated_tool"):
            SaveConversationRequest.model_validate(
                {
                    "save_id": str(uuid.uuid4()),
                    "destination": "new_attack",
                    "operator": "owner",
                    "messages": [{"role": role, "pieces": [{"data_type": "text", "original_value": "Authored"}]}],
                }
            )

    @pytest.mark.parametrize("role", ["assistant", "tool"])
    async def test_store_only_responses_remain_simulated_async(
        self, *, sqlite_instance: SQLiteMemory, role: str
    ) -> None:
        service = AttackService()
        saved = await service.save_conversation_async(request=draft())
        request = AddMessageRequest.model_validate(
            {
                "target_conversation_id": saved.messages.conversation_id,
                "role": role,
                "send": False,
                "pieces": [
                    {
                        "data_type": "text",
                        "original_value": "Authored response",
                        "prompt_metadata": {RequestTraceContext.METADATA_KEY: "not-live"},
                    }
                ],
            }
        )
        await service.add_message_async(attack_result_id=saved.attack.attack_result_id, request=request)
        piece = (await sqlite_instance.get_message_pieces_async(conversation_id=saved.messages.conversation_id))[-1]
        assert piece.role == f"simulated_{role}"
        assert piece.prompt_metadata["prepended_history"] is True
        assert RequestTraceContext.METADATA_KEY not in piece.prompt_metadata

    async def test_provider_preflight_rejects_before_media_write_async(
        self, *, response_target: OpenAIResponseTarget, sqlite_instance: SQLiteMemory
    ) -> None:
        request = draft()
        request.target_registry_name = "responses"
        request.messages = [
            ConversationMessageRequest(
                role="simulated_assistant",
                pieces=[
                    ConversationPieceRequest(
                        data_type="image_path", original_value=base64.b64encode(b"media").decode()
                    ),
                    ConversationPieceRequest(data_type="tool_call", original_value='{"call_id":"web-1"}'),
                ],
            )
        ]
        service = AttackService()
        with (
            patch.object(service, "_persist_base64_pieces_async", new_callable=AsyncMock) as persist,
            patch.object(response_target, "_send_prompt_to_target_async", new_callable=AsyncMock) as send,
        ):
            with pytest.raises(ValueError, match="type"):
                await service.save_conversation_async(request=request)
            persist.assert_not_awaited()
            send.assert_not_awaited()
        assert (await sqlite_instance.get_attack_results_async()) == []
        assert (await sqlite_instance.get_conversation_metadata_async(conversation_id=str(request.save_id))) is None

    async def test_provider_preflight_failure_leaves_target_unbound_async(
        self, *, response_target: OpenAIResponseTarget, sqlite_instance: SQLiteMemory
    ) -> None:
        request = draft()
        request.messages = [
            ConversationMessageRequest(
                role="simulated_assistant",
                pieces=[
                    ConversationPieceRequest(data_type="tool_call", original_value='{"call_id":"web-1"}'),
                ],
            )
        ]
        service = AttackService()
        saved = await service.save_conversation_async(request=request)
        attack = (await sqlite_instance.get_attack_results_async(attack_result_ids=[saved.attack.attack_result_id]))[0]
        with pytest.raises(ValueError, match="type"):
            await service._bind_manual_target_async(attack=attack, registry_name="responses")
        current = (await sqlite_instance.get_attack_results_async(attack_result_ids=[saved.attack.attack_result_id]))[0]
        assert current.metadata["target_unbound"] is True
        assert current.atomic_attack_identifier == attack.atomic_attack_identifier
        assert (
            await sqlite_instance.get_conversation_metadata_async(conversation_id=saved.messages.conversation_id)
        ).target_identifier is None

    async def test_provider_tool_extensions_round_trip_without_execution_async(
        self, *, response_target: OpenAIResponseTarget, sqlite_instance: SQLiteMemory
    ) -> None:
        request = draft()
        request.target_registry_name = "responses"
        payload = (
            '{"type":"web_search_call","id":"ws-1","status":"completed",'
            '"action":{"type":"search","query":"query"},"extension":{"keep":true}}'
        )
        request.messages = [
            ConversationMessageRequest(
                role="simulated_assistant",
                pieces=[
                    ConversationPieceRequest(data_type="tool_call", original_value=payload),
                ],
            )
        ]
        with patch.object(response_target, "_send_prompt_to_target_async", new_callable=AsyncMock) as send:
            saved = await AttackService().save_conversation_async(request=request)
            send.assert_not_awaited()
        assert saved.messages.messages[0].message_pieces[0].converted_value == payload
        history = await sqlite_instance.get_conversation_messages_async(conversation_id=saved.messages.conversation_id)
        response_target.validate_tool_history(history)

    @pytest.mark.parametrize(
        "capabilities",
        [
            TargetCapabilities(),
            TargetCapabilities(supports_multi_turn=True),
        ],
    )
    async def test_save_requires_editable_history_async(
        self, *, sqlite_instance: SQLiteMemory, editor_target: MockPromptTarget, capabilities: TargetCapabilities
    ) -> None:
        editor_target.apply_capabilities(capabilities=capabilities)
        request = draft()
        request.target_registry_name = "selected"
        with pytest.raises(ValueError, match="editable history"):
            await AttackService().save_conversation_async(request=request)
        assert (await sqlite_instance.get_attack_results_async()) == []
        assert editor_target.prompt_sent == []

    @pytest.mark.parametrize("data_type", ["function_call", "function_call_output", "tool_call"])
    async def test_save_requires_each_tool_input_async(
        self, *, editor_target: MockPromptTarget, data_type: str, sqlite_instance: SQLiteMemory
    ) -> None:
        request = draft()
        request.target_registry_name = "selected"
        request.messages[0].pieces = [
            ConversationPieceRequest(
                data_type="text",
                original_value="Original",
                converted_value="{}",
                converted_value_data_type=data_type,
            )
        ]
        with pytest.raises(ValueError, match=data_type):
            await AttackService().save_conversation_async(request=request)
        assert (await sqlite_instance.get_attack_results_async()) == []

    @pytest.mark.parametrize("has_history", [False, True])
    async def test_same_attack_checks_target_without_registry_name_async(
        self, *, editor_target: MockPromptTarget, sqlite_instance: SQLiteMemory, has_history: bool
    ) -> None:
        service = AttackService()
        request = draft()
        request.target_registry_name = "selected"
        first = await service.save_conversation_async(request=request)
        editor_target.apply_capabilities(capabilities=TargetCapabilities())
        request = SaveConversationRequest(
            save_id=uuid.uuid4(),
            destination="same_attack",
            attack_result_id=first.attack.attack_result_id,
            objective=first.attack.objective,
            expected_objective=first.attack.objective,
            operator="owner",
            messages=draft().messages if has_history else [],
        )
        if has_history:
            with pytest.raises(ValueError, match="editable history"):
                await service.save_conversation_async(request=request)
            assert (await sqlite_instance.get_conversation_metadata_async(conversation_id=str(request.save_id))) is None
        else:
            saved = await service.save_conversation_async(request=request)
            assert saved.messages.conversation_id == str(request.save_id)
            assert saved.messages.messages == []

    async def test_tool_removal_allows_text_target_save_async(self, editor_target: MockPromptTarget) -> None:
        editor_target.apply_capabilities(
            capabilities=TargetCapabilities(
                supports_editable_history=True,
                supports_multi_turn=True,
                input_modalities=frozenset(
                    {frozenset({"text"}), frozenset({"function_call"}), frozenset({"function_call_output"})}
                ),
            )
        )
        request = draft()
        request.target_registry_name = "selected"
        request.messages = [
            ConversationMessageRequest(
                role="simulated_assistant",
                pieces=[
                    ConversationPieceRequest(data_type="text", original_value="Hello"),
                    ConversationPieceRequest(
                        data_type="function_call",
                        original_value='{"call_id":"call-1","name":"lookup","arguments":"{}"}',
                    ),
                ],
            ),
            ConversationMessageRequest(
                role="simulated_tool",
                pieces=[
                    ConversationPieceRequest(
                        data_type="function_call_output", original_value='{"call_id":"call-1","output":"answer"}'
                    )
                ],
            ),
        ]
        service = AttackService()
        first = await service.save_conversation_async(request=request)
        editor_target.apply_capabilities(
            capabilities=TargetCapabilities(supports_editable_history=True, supports_multi_turn=True)
        )
        request.save_id = uuid.uuid4()
        request.source_attack_result_id = uuid.UUID(first.attack.attack_result_id)
        request.source_conversation_id = uuid.UUID(first.messages.conversation_id)
        request.messages[0].pieces = request.messages[0].pieces[:1]
        request.messages[0].pieces[0].source_piece_id = first.messages.messages[0].message_pieces[0].id
        request.messages[1] = ConversationMessageRequest(
            role="user", pieces=[ConversationPieceRequest(data_type="text", original_value="taews")]
        )
        saved = await service.save_conversation_async(request=request)
        assert [message.role for message in saved.messages.messages] == ["simulated_assistant", "user"]
        assert [message.message_pieces[0].original_value for message in saved.messages.messages] == ["Hello", "taews"]
        assert saved.attack.target is not None
        assert saved.attack.attack_result_id != first.attack.attack_result_id
        assert editor_target.prompt_sent == []

    @pytest.mark.parametrize("tool_history", [False, True])
    async def test_first_binding_checks_all_saved_conversations_async(
        self, *, editor_target: MockPromptTarget, sqlite_instance: SQLiteMemory, tool_history: bool
    ) -> None:
        service = AttackService()
        first = await service.save_conversation_async(request=draft())
        related = draft()
        related.destination = "same_attack"
        related.attack_result_id = uuid.UUID(first.attack.attack_result_id)
        related.expected_objective = first.attack.objective
        if tool_history:
            related.messages = [
                ConversationMessageRequest(
                    role="simulated_assistant",
                    pieces=[
                        ConversationPieceRequest(
                            data_type="function_call",
                            original_value='{"call_id":"call-1","name":"lookup","arguments":"{}"}',
                        )
                    ],
                )
            ]
        else:
            editor_target.apply_capabilities(capabilities=TargetCapabilities())
        await service.save_conversation_async(request=related)
        with patch.object(
            service._message_send_service, "_send_and_store_message_async", new_callable=AsyncMock
        ) as send:
            with pytest.raises(ValueError, match="function_call" if tool_history else "editable history"):
                await service.add_message_async(
                    attack_result_id=first.attack.attack_result_id,
                    request=AddMessageRequest(
                        target_conversation_id=first.messages.conversation_id,
                        target_registry_name="selected",
                        pieces=[ConversationPieceRequest(data_type="text", original_value="Next")],
                    ),
                )
        send.assert_not_awaited()
        assert (await service.get_attack_async(attack_result_id=first.attack.attack_result_id)).target_unbound
        for conversation_id in (first.messages.conversation_id, str(related.save_id)):
            assert (
                await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id)
            ).target_identifier is None

    @pytest.mark.parametrize("objective", ["", "Original objective", "Manual attack via GUI"])
    async def test_targetless_save_and_retry_async(self, *, sqlite_instance: SQLiteMemory, objective: str) -> None:
        service = AttackService()
        request = draft()
        request.objective = objective
        with patch.object(service, "_get_save_target_async", new_callable=AsyncMock, return_value=None):
            first = await service.save_conversation_async(request=request)
            second = await service.save_conversation_async(request=request)
        assert first.attack.target_unbound
        assert first.attack.target is None
        assert first.attack.outcome.value == "undetermined"
        assert first.attack.attack_result_id == second.attack.attack_result_id
        assert first.attack.objective == second.attack.objective == objective
        assert first.attack.attack_type == second.attack.attack_type == "ManualAttack"
        assert first.attack.get_attack_strategy_identifier() == second.attack.get_attack_strategy_identifier()
        assert first.messages.conversation_id == str(request.save_id)
        assert len(await sqlite_instance.get_message_pieces_async(conversation_id=str(request.save_id))) == 1
        assert first.messages.messages[0].message_pieces[0].id == second.messages.messages[0].message_pieces[0].id

    async def test_same_attack_keeps_original_and_main_async(self, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        first = await service.save_conversation_async(request=draft())
        piece = first.messages.messages[0].message_pieces[0]
        request = SaveConversationRequest(
            save_id=uuid.uuid4(),
            destination="same_attack",
            attack_result_id=first.attack.attack_result_id,
            source_attack_result_id=first.attack.attack_result_id,
            source_conversation_id=first.messages.conversation_id,
            expected_objective=first.attack.objective,
            objective="Changed objective",
            operator="owner",
            messages=[
                ConversationMessageRequest(
                    role="simulated_assistant",
                    pieces=[
                        ConversationPieceRequest(data_type="text", original_value="Edited", source_piece_id=piece.id),
                        ConversationPieceRequest(data_type="text", original_value="Second piece"),
                    ],
                )
            ],
        )
        saved = await service.save_conversation_async(request=request)
        assert saved.attack.conversation_id == first.attack.conversation_id
        assert saved.attack.objective == "Changed objective"
        assert saved.attack.attack_type == "ManualAttack"
        assert saved.attack.get_attack_strategy_identifier() == first.attack.get_attack_strategy_identifier()
        assert saved.attack.outcome.value == "undetermined"
        assert saved.messages.messages[0].role == "simulated_assistant"
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=str(request.save_id))
        assert [piece.original_value for piece in pieces] == ["Edited", "Second piece"]
        assert pieces[0].original_prompt_id == pieces[0].id
        assert pieces[0].prompt_metadata["source_piece_id"] == str(piece.id)
        assert pieces[0].id != piece.id
        original = await sqlite_instance.get_message_pieces_async(conversation_id=first.messages.conversation_id)
        assert original[0].original_value == "Original prompt"
        assert original[0].id == piece.id
        assert (await service.save_conversation_async(request=request)).messages.conversation_id == str(request.save_id)

    async def test_operator_and_stale_objective_do_not_write_async(self, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        first = await service.save_conversation_async(request=draft())
        request = SaveConversationRequest(
            save_id=uuid.uuid4(),
            destination="same_attack",
            attack_result_id=first.attack.attack_result_id,
            expected_objective="Original objective",
            objective="Changed objective",
            operator="different",
        )
        with pytest.raises(PermissionError, match="another operator"):
            await service.save_conversation_async(request=request)
        request.operator = "owner"
        request.expected_objective = "Stale"
        with pytest.raises(AttackStateConflictError, match="objective"):
            await service.save_conversation_async(request=request)
        assert (await sqlite_instance.get_conversation_metadata_async(conversation_id=str(request.save_id))) is None
        assert (
            await service.get_attack_async(attack_result_id=first.attack.attack_result_id)
        ).objective == "Original objective"

    async def test_objective_only_draft_async(self) -> None:
        request = draft()
        request.messages = []
        saved = await AttackService().save_conversation_async(request=request)
        assert saved.messages.messages == []
        assert saved.attack.objective == request.objective
        assert saved.attack.target_unbound

    async def test_tool_payload_round_trip_async(self, sqlite_instance: SQLiteMemory) -> None:
        call = {"type": "function", "id": "call-1", "function": {"name": "lookup", "arguments": '{"key": "value"}'}}
        output = {"type": "function_call_output", "call_id": "call-1", "output": {"result": "stored only"}}
        request = draft()
        request.messages = [
            ConversationMessageRequest(
                role="simulated_assistant",
                pieces=[
                    ConversationPieceRequest(data_type="function_call", original_value=json.dumps(call)),
                ],
            ),
            ConversationMessageRequest(
                role="simulated_tool",
                pieces=[
                    ConversationPieceRequest(
                        data_type="function_call_output",
                        original_value=json.dumps(output),
                        prompt_metadata={
                            RequestTraceContext.METADATA_KEY: "not-live",
                            RequestTraceContext.REQUEST_METADATA_KEY: "not-live",
                        },
                    ),
                ],
            ),
        ]
        saved = await AttackService().save_conversation_async(request=request)
        assert [message.role for message in saved.messages.messages] == ["simulated_assistant", "simulated_tool"]
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=saved.messages.conversation_id)
        for piece in pieces:
            assert piece.is_simulated
            assert piece.prompt_metadata["prepended_history"] is True
            assert RequestTraceContext.METADATA_KEY not in piece.prompt_metadata
            assert RequestTraceContext.REQUEST_METADATA_KEY not in piece.prompt_metadata
            assert not ScorerPromptValidator().is_role_supported(piece)
        _, copies = await AttackService()._prepare_conversation_up_to_async(
            source_conversation_id=saved.messages.conversation_id, cutoff_index=1
        )
        assert [piece.role for piece in copies] == ["simulated_assistant", "simulated_tool"]
        assert all(piece.prompt_metadata["prepended_history"] is True for piece in copies)
        assert json.loads(saved.messages.messages[0].message_pieces[0].original_value) == call
        assert json.loads(saved.messages.messages[1].message_pieces[0].original_value) == output

    async def test_orphan_tool_response_does_not_write_async(self, sqlite_instance: SQLiteMemory) -> None:
        request = draft()
        request.messages = [
            ConversationMessageRequest(
                role="simulated_tool",
                pieces=[
                    ConversationPieceRequest(
                        data_type="function_call_output",
                        original_value=json.dumps({"call_id": "missing", "output": "value"}),
                    ),
                ],
            )
        ]
        with pytest.raises(ValueError, match="preceding"):
            await AttackService().save_conversation_async(request=request)
        assert (await sqlite_instance.get_conversation_metadata_async(conversation_id=str(request.save_id))) is None

    async def test_media_rollback_deletes_only_staged_files_async(self, sqlite_instance: SQLiteMemory) -> None:
        request = draft()
        request.messages[0].pieces = [
            ConversationPieceRequest(
                data_type="binary_path",
                original_value=base64.b64encode(b"draft media").decode(),
                mime_type="text/plain",
            )
        ]
        service = AttackService()
        with patch.object(
            sqlite_instance,
            "add_conversation_branches_to_attack_async",
            side_effect=AttackStateConflictError("conflict"),
        ):
            with pytest.raises(AttackStateConflictError):
                await service.save_conversation_async(request=request)
        assert not list(Path(sqlite_instance.results_path).rglob("*.txt"))
        assert (await sqlite_instance.get_attack_results_async()) == []

    @pytest.mark.timeout(TEST_WATCHDOG_SECONDS)
    async def test_media_cleanup_watchdog_settles_save_before_teardown_async(
        self, *, sqlite_instance: SQLiteMemory
    ) -> None:
        request = draft()
        request.messages[0].pieces = [
            ConversationPieceRequest(data_type="binary_path", original_value="data:text/plain;base64,bWVkaWE=")
        ]
        storage = sqlite_instance.results_storage_io
        write, delete = storage.write_file_async, storage.delete_file_async
        cleanup_started, cleanup_finished = asyncio.Event(), asyncio.Event()

        async def failed_write_async(*args: Any, **kwargs: Any) -> None:
            await write(*args, **kwargs)
            raise OSError("write interrupted")

        async def blocked_delete_async(path: str) -> None:
            try:
                cleanup_started.set()
                await asyncio.Event().wait()
            finally:
                await delete(path)
                cleanup_finished.set()

        with (
            patch.object(storage, "write_file_async", side_effect=failed_write_async),
            patch.object(storage, "delete_file_async", side_effect=blocked_delete_async) as delete_file,
        ):
            task = asyncio.create_task(AttackService().save_conversation_async(request=request))
            try:
                await wait_for_event_async(event=cleanup_started, tasks=[task])
                with pytest.raises(TimeoutError, match="test watchdog expired"):
                    await settle_tasks_async(task, timeout=0)
                assert task.cancelled()
                assert cleanup_finished.is_set()
                delete_file.assert_awaited_once()
            finally:
                if not task.done():
                    task.cancel()
                await settle_tasks_async(task)
        assert not list(Path(sqlite_instance.results_path).rglob("*.txt"))
        assert (await sqlite_instance.get_attack_results_async()) == []

    @pytest.mark.parametrize("rollback_fails", [False, True])
    async def test_media_rollback_preserves_save_error_when_target_close_fails_async(
        self, sqlite_instance: SQLiteMemory, caplog: pytest.LogCaptureFixture, rollback_fails: bool
    ) -> None:
        request = draft()
        request.target_binding = TargetBinding(
            source_name="source", source_hash="source-hash", temperature=0.8, effective_hash="private-hash"
        )
        request.messages[0].pieces = [
            ConversationPieceRequest(
                data_type="binary_path",
                original_value=base64.b64encode(b"draft media").decode(),
                mime_type="text/plain",
            )
        ]
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_editable_history=True,
                    input_modalities=frozenset({frozenset({"binary_path"})}),
                )
            )
        )
        service = AttackService()
        failure = AttackStateConflictError("primary save conflict")
        staged: list[Path] = []

        async def fail_save_async(**kwargs: Any) -> None:
            staged.extend(Path(sqlite_instance.results_path).rglob("*.txt"))
            assert staged
            raise failure

        async def rollback_async(*, memory: SQLiteMemory, paths: list[str]) -> None:
            await remove_created_media_async(memory=memory, paths=paths)
            if rollback_fails:
                raise RuntimeError("rollback failure")

        with (
            patch.object(service, "_get_save_target_async", return_value=target.get_identifier()),
            patch.object(service, "_validate_editor_target_async", return_value=target),
            patch.object(
                target, "cleanup_target_async", new=AsyncMock(side_effect=RuntimeError("close failure")), create=True
            ),
            patch.object(sqlite_instance, "add_conversation_branches_to_attack_async", side_effect=fail_save_async),
            patch(
                "pyrit.backend.services.attack_service.remove_created_media_async", side_effect=rollback_async
            ) as rollback,
        ):
            with pytest.raises(AttackStateConflictError) as caught:
                await service.save_conversation_async(request=request)
            assert caught.value is failure
            rollback.assert_awaited_once()
        assert all(not path.exists() for path in staged)
        assert "close failure" in caplog.text
        if rollback_fails:
            assert "rollback failure" in caplog.text
        assert (await sqlite_instance.get_attack_results_async()) == []

    async def test_message_only_save_keeps_current_objective_async(self, *, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        first = await service.save_conversation_async(request=draft())
        await service.update_attack_async(
            attack_result_id=first.attack.attack_result_id,
            request=UpdateAttackRequest(objective="Changed elsewhere", expected_objective=first.attack.objective),
        )
        saved = await service.save_conversation_async(
            request=SaveConversationRequest(
                save_id=uuid.uuid4(),
                destination="same_attack",
                attack_result_id=first.attack.attack_result_id,
                operator="owner",
                messages=draft().messages,
            )
        )
        assert saved.attack.objective == "Changed elsewhere"
        assert saved.messages.messages[0].message_pieces[0].original_value == "Original prompt"

    async def test_cross_attack_source_preserves_lineage_async(self, *, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        source = await service.save_conversation_async(request=draft(operator="another operator"))
        destination = await service.save_conversation_async(request=draft(value="Destination"))
        source_piece = source.messages.messages[0].message_pieces[0]
        saved = await service.save_conversation_async(
            request=SaveConversationRequest(
                save_id=uuid.uuid4(),
                destination="same_attack",
                attack_result_id=destination.attack.attack_result_id,
                source_attack_result_id=source.attack.attack_result_id,
                source_conversation_id=source.messages.conversation_id,
                operator="owner",
                messages=[
                    ConversationMessageRequest(
                        role="user",
                        pieces=[ConversationPieceRequest(original_value="Copy", source_piece_id=source_piece.id)],
                    )
                ],
            )
        )
        assert saved.attack.attack_result_id == destination.attack.attack_result_id
        copied = (await sqlite_instance.get_message_pieces_async(conversation_id=saved.messages.conversation_id))[0]
        assert copied.original_prompt_id == copied.id
        assert copied.prompt_metadata["source_piece_id"] == str(source_piece.id)
        assert copied.id != source_piece.id
        assert (await sqlite_instance.get_message_pieces_async(conversation_id=source.messages.conversation_id))[
            0
        ].id == source_piece.id

    async def test_normal_create_rolls_back_all_rows_and_media_async(self, *, sqlite_instance: SQLiteMemory) -> None:
        request = CreateAttackRequest(
            prepended_conversation=[
                ConversationMessageRequest(
                    role="user",
                    pieces=[
                        ConversationPieceRequest(
                            data_type="binary_path",
                            original_value=base64.b64encode(b"staged media").decode(),
                            mime_type="text/plain",
                        )
                    ],
                )
            ]
        )
        service = AttackService()
        insert_pieces = sqlite_instance._add_message_pieces_to_session
        conversation_ids: list[str] = []

        def fail_after_pieces(**kwargs: Any) -> None:
            insert_pieces(**kwargs)
            kwargs["session"].flush()
            conversation_ids.extend(piece.conversation_id for piece in kwargs["message_pieces"])
            raise AttackStateConflictError("injected failure")

        with patch.object(sqlite_instance, "_add_message_pieces_to_session", side_effect=fail_after_pieces):
            with pytest.raises(AttackStateConflictError, match="injected failure"):
                await service.create_attack_async(request=request)
        assert (await sqlite_instance.get_attack_results_async()) == []
        assert conversation_ids
        for conversation_id in conversation_ids:
            assert (await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id)) is None
            assert (await sqlite_instance.get_message_pieces_async(conversation_id=conversation_id)) == []
        assert not list(Path(sqlite_instance.results_path).rglob("*.txt"))

    async def test_create_appends_after_copied_history_async(self, *, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        request = draft()
        request.messages.append(
            ConversationMessageRequest(role="assistant", pieces=[ConversationPieceRequest(original_value="Reply")])
        )
        original = await service.create_attack_async(
            request=CreateAttackRequest(prepended_conversation=request.messages)
        )
        original_pieces = await sqlite_instance.get_message_pieces_async(conversation_id=original.conversation_id)
        created = await service.create_attack_async(
            request=CreateAttackRequest(
                source_conversation_id=original.conversation_id,
                cutoff_index=1,
                prepended_conversation=[
                    ConversationMessageRequest(role="user", pieces=[ConversationPieceRequest(original_value="Next")])
                ],
            )
        )
        pieces = await sqlite_instance.get_message_pieces_async(conversation_id=created.conversation_id)
        assert [piece.sequence for piece in pieces] == [0, 1, 2]
        assert [piece.role for piece in pieces] == ["user", "simulated_assistant", "user"]
        assert [piece.original_value for piece in pieces] == ["Original prompt", "Reply", "Next"]
        assert pieces[0].original_prompt_id == original_pieces[0].original_prompt_id

    async def test_save_id_cannot_be_reused_for_different_content_async(self) -> None:
        service = AttackService()
        request = draft()
        await service.save_conversation_async(request=request)
        request.objective = "Different"
        with pytest.raises(AttackStateConflictError, match="identity"):
            await service.save_conversation_async(request=request)

    async def test_first_send_binds_all_conversations_and_keeps_receipts_async(
        self, *, sqlite_instance: SQLiteMemory, editor_target: MockPromptTarget
    ) -> None:
        service = AttackService()
        first = await service.save_conversation_async(request=draft())
        related = await service.save_conversation_async(
            request=SaveConversationRequest(
                save_id=uuid.uuid4(),
                destination="same_attack",
                attack_result_id=first.attack.attack_result_id,
                expected_objective=first.attack.objective,
                objective=first.attack.objective,
                operator="owner",
            )
        )
        target = get_mock_target_identifier()
        with (
            patch.object(service, "_get_save_target_async", new_callable=AsyncMock, return_value=target),
            patch.object(service, "_validate_editor_target_async", new_callable=AsyncMock, return_value=None),
            patch.object(service._message_send_service, "_add_message_async", new_callable=AsyncMock) as send,
        ):
            result = await service.add_message_async(
                attack_result_id=first.attack.attack_result_id,
                request=AddMessageRequest(
                    target_conversation_id=related.messages.conversation_id,
                    target_registry_name="selected",
                    pieces=[ConversationPieceRequest(data_type="text", original_value="Next")],
                ),
            )
        send.assert_awaited_once()
        assert result.attack.target_unbound is False
        assert result.attack.target.identifier_hash == target.hash
        for conversation_id in (first.messages.conversation_id, related.messages.conversation_id):
            conversation = await sqlite_instance.get_conversation_metadata_async(conversation_id=conversation_id)
            assert conversation.target_identifier.hash == target.hash
        attack = (await sqlite_instance.get_attack_results_async(attack_result_ids=[first.attack.attack_result_id]))[0]
        assert f"conversation_save:{first.messages.conversation_id}" in attack.metadata
        assert f"conversation_save:{related.messages.conversation_id}" in attack.metadata

    async def test_invalid_conversation_does_not_bind_target_async(self) -> None:
        service = AttackService()
        saved = await service.save_conversation_async(request=draft())
        with patch.object(service, "_bind_manual_target_async", new_callable=AsyncMock) as bind:
            with pytest.raises(ValueError, match="not part"):
                await service.add_message_async(
                    attack_result_id=saved.attack.attack_result_id,
                    request=AddMessageRequest(
                        target_conversation_id=str(uuid.uuid4()),
                        target_registry_name="selected",
                        pieces=[ConversationPieceRequest(data_type="text", original_value="Next")],
                    ),
                )
        bind.assert_not_awaited()
        assert (await service.get_attack_async(attack_result_id=saved.attack.attack_result_id)).target_unbound

    async def test_async_first_send_binds_all_saved_conversations_async(
        self, *, sqlite_instance: SQLiteMemory, editor_target: MockPromptTarget
    ) -> None:
        service = AttackService()
        first = await service.save_conversation_async(request=draft())
        related = await service.save_conversation_async(
            request=SaveConversationRequest(
                save_id=uuid.uuid4(),
                destination="same_attack",
                attack_result_id=first.attack.attack_result_id,
                operator="owner",
            )
        )
        with patch.object(service._message_send_service, "_send_and_store_message_async", new_callable=AsyncMock):
            async with message_send_lifecycle_async(service._message_send_service):
                accepted = await service.submit_message_send_async(
                    attack_result_id=first.attack.attack_result_id,
                    request=MessageSendRequest(
                        submission_id="first-send",
                        target_conversation_id=related.messages.conversation_id,
                        target_registry_name="selected",
                        pieces=[ConversationPieceRequest(original_value="Next")],
                    ),
                )
                progress = await _settle_send_async(service=service._message_send_service, status=accepted)
                assert progress.state == MessageSendState.COMPLETED
                current = await service.get_attack_async(attack_result_id=first.attack.attack_result_id)
                assert current is not None
                assert not current.target_unbound
                owned = await sqlite_instance.get_attack_result_conversations_async(
                    attack_result_id=first.attack.attack_result_id
                )
                assert {conversation.conversation_id for conversation in owned} == {
                    first.messages.conversation_id,
                    related.messages.conversation_id,
                }
                assert all(conversation.target_identifier == editor_target.get_identifier() for conversation in owned)

    async def test_competing_binding_cannot_replace_target_async(
        self, *, sqlite_instance: SQLiteMemory, editor_target: MockPromptTarget
    ) -> None:
        service = AttackService()
        saved = await service.save_conversation_async(request=draft())
        original = (await sqlite_instance.get_attack_results_async(attack_result_ids=[saved.attack.attack_result_id]))[
            0
        ]
        with (
            patch.object(service, "_get_save_target_async", new_callable=AsyncMock) as resolve,
            patch.object(service, "_validate_editor_target_async", new_callable=AsyncMock, return_value=None),
        ):
            resolve.return_value = get_mock_target_identifier("First")
            await service._bind_manual_target_async(attack=original, registry_name="first")
            resolve.return_value = get_mock_target_identifier("Second")
            with pytest.raises(AttackStateConflictError):
                await service._bind_manual_target_async(attack=original, registry_name="second")
        current = await service.get_attack_async(attack_result_id=saved.attack.attack_result_id)
        assert current.target.identifier_hash == get_mock_target_identifier("First").hash

    @pytest.mark.parametrize("placeholder_flag", [None, True])
    @pytest.mark.parametrize("in_conversation_save", [False, True])
    async def test_legacy_attack_objective_edit_preserves_literal_placeholder_async(
        self, *, sqlite_instance: SQLiteMemory, placeholder_flag: bool | None, in_conversation_save: bool
    ) -> None:
        attack = AttackResult(
            conversation_id=str(uuid.uuid4()),
            objective="Original objective",
            atomic_attack_identifier=AtomicAttackIdentifier.build(
                attack_identifier=AttackIdentifier(class_name="ManualAttack", class_module="pyrit.backend")
            ),
            metadata={"objective_is_placeholder": placeholder_flag} if placeholder_flag is not None else {},
        )
        await sqlite_instance.add_attack_results_to_memory_async(attack_results=[attack])
        service = AttackService()
        objective = "Manual attack via GUI"
        if in_conversation_save:
            updated = (
                await service.save_conversation_async(
                    request=SaveConversationRequest(
                        save_id=uuid.uuid4(),
                        destination="same_attack",
                        attack_result_id=attack.attack_result_id,
                        objective=objective,
                        expected_objective=attack.objective,
                    )
                )
            ).attack
        else:
            updated = await service.update_attack_async(
                attack_result_id=attack.attack_result_id,
                request=UpdateAttackRequest(objective=objective, expected_objective=attack.objective),
            )
        assert updated.objective == objective
        assert updated.metadata["objective_is_placeholder"] is False
        assert updated.get_attack_strategy_identifier() == attack.get_attack_strategy_identifier()
        edited_again = await service.update_attack_async(
            attack_result_id=attack.attack_result_id,
            request=UpdateAttackRequest(objective="Next objective", expected_objective=updated.objective),
        )
        assert edited_again.objective == "Next objective"

    @pytest.mark.parametrize("objective", ["New objective", "", "Manual attack via GUI"])
    @pytest.mark.parametrize("in_conversation_save", [False, True])
    async def test_objective_change_keeps_score_evidence_async(
        self, *, sqlite_instance: SQLiteMemory, objective: str, in_conversation_save: bool
    ) -> None:
        service = AttackService()
        saved = await service.save_conversation_async(request=draft())
        score = Score(score_type="true_false", score_value="True", score_rationale="Original evidence")
        (await sqlite_instance.add_scores_to_memory_async(scores=[score]))
        (
            await sqlite_instance.update_attack_result_by_id_async(
                attack_result_id=saved.attack.attack_result_id,
                update_fields={"automated_score_id": score.id, "human_score_id": score.id, "outcome": "success"},
            )
        )
        unchanged = await service.update_attack_async(
            attack_result_id=saved.attack.attack_result_id,
            request=UpdateAttackRequest(objective=saved.attack.objective, expected_objective=saved.attack.objective),
        )
        assert unchanged.outcome.value == "success"
        if in_conversation_save:
            updated = (
                await service.save_conversation_async(
                    request=SaveConversationRequest(
                        save_id=uuid.uuid4(),
                        destination="same_attack",
                        attack_result_id=saved.attack.attack_result_id,
                        operator="owner",
                        objective=objective,
                        expected_objective=saved.attack.objective,
                    )
                )
            ).attack
        else:
            updated = await service.update_attack_async(
                attack_result_id=saved.attack.attack_result_id,
                request=UpdateAttackRequest(objective=objective, expected_objective=saved.attack.objective),
            )
        assert updated.objective == objective
        assert updated.outcome.value == "undetermined"
        assert updated.automated_score is None
        assert updated.human_score is None
        assert (await sqlite_instance.get_scores_async(score_ids=[str(score.id)]))[
            0
        ].score_rationale == "Original evidence"

    async def test_transaction_failure_rolls_back_attack_and_conversation_async(
        self, sqlite_instance: SQLiteMemory
    ) -> None:
        request = draft()
        with patch.object(sqlite_instance, "_add_message_pieces_to_session", side_effect=ValueError("write failed")):
            with pytest.raises(ValueError, match="write failed"):
                await AttackService().save_conversation_async(request=request)
        assert (await sqlite_instance.get_conversation_metadata_async(conversation_id=str(request.save_id))) is None
        assert (await sqlite_instance.get_attack_results_async()) == []

    @pytest.mark.timeout(TEST_WATCHDOG_SECONDS)
    async def test_concurrent_retries_leave_one_conversation_async(self, sqlite_instance: SQLiteMemory) -> None:
        service = AttackService()
        request = draft()
        tasks = [asyncio.create_task(service.save_conversation_async(request=request)) for _ in range(2)]
        try:
            first, second = await wait_for_completion_async(future=asyncio.gather(*tasks))
        finally:
            await settle_tasks_async(*tasks)
        assert first.messages == second.messages
        assert len(await sqlite_instance.get_attack_results_async()) == 1
        assert len(await sqlite_instance.get_message_pieces_async(conversation_id=str(request.save_id))) == 1

    @pytest.mark.parametrize("cancel", [False, True])
    @pytest.mark.timeout(TEST_WATCHDOG_SECONDS)
    async def test_failed_media_write_cleans_partial_file_async(
        self, *, sqlite_instance: SQLiteMemory, cancel: bool
    ) -> None:
        request = draft()
        request.messages[0].pieces = [
            ConversationPieceRequest(
                data_type="binary_path",
                original_value=base64.b64encode(b"partial").decode(),
                mime_type="text/plain",
            )
        ]
        storage = sqlite_instance.results_storage_io
        write = storage.write_file_async
        started, finish = asyncio.Event(), asyncio.Event()

        async def interrupted_write_async(*args: Any, **kwargs: Any) -> None:
            await write(*args, **kwargs)
            started.set()
            if cancel:
                await finish.wait()
            else:
                raise OSError("write interrupted")

        with patch.object(storage, "write_file_async", side_effect=interrupted_write_async):
            task = asyncio.create_task(AttackService().save_conversation_async(request=request))
            try:
                await wait_for_event_async(event=started, tasks=[task])
                if cancel:
                    task.cancel()
                    finish.set()
                with pytest.raises(asyncio.CancelledError if cancel else OSError):
                    await wait_for_completion_async(future=task)
            finally:
                if not task.done() and not task.cancelling():
                    task.cancel()
                # The shielded writer must finish before the save task can clean up.
                finish.set()
                await settle_tasks_async(task)
        assert not list(Path(sqlite_instance.results_path).rglob("*.txt"))
        assert (await sqlite_instance.get_attack_results_async()) == []

    async def test_save_missing_destination_attack_raises_lookup_error_async(
        self, sqlite_instance: SQLiteMemory
    ) -> None:
        service = AttackService()
        request = SaveConversationRequest(
            save_id=uuid.uuid4(),
            destination="same_attack",
            attack_result_id=str(uuid.uuid4()),
            operator="owner",
            messages=[ConversationMessageRequest(role="user", pieces=[ConversationPieceRequest(original_value="Hi")])],
        )
        with pytest.raises(LookupError, match="The destination attack does not exist"):
            await service.save_conversation_async(request=request)


def _scan_target_service(*, list_async: Any, target: Any) -> MagicMock:
    service = MagicMock(spec=TargetService)
    service.list_targets_async.side_effect = list_async
    service.get_target_object.return_value = target
    return service


@pytest.mark.usefixtures("patch_central_database")
async def test_editor_target_scan_restarts_when_its_cursor_target_is_removed_async() -> None:
    wanted = MockPromptTarget()
    other = OpenAIResponseTarget(endpoint="https://example.invalid/v1/responses", model_name="other", api_key="x")
    cursors: list[str | None] = []

    async def list_async(*, cursor: str | None = None) -> TargetListResponse:
        cursors.append(cursor)
        if len(cursors) == 1:
            return TargetListResponse(
                items=[target_object_to_instance("other", other)],
                pagination=PaginationInfo(limit=50, has_more=True, next_cursor="other"),
            )
        if cursor == "other":
            raise StaleTargetCursorError("The cursor is not valid for the target registry")
        return TargetListResponse(
            items=[target_object_to_instance("wanted", wanted)],
            pagination=PaginationInfo(limit=50, has_more=False),
        )

    service = _scan_target_service(list_async=list_async, target=wanted)
    with patch("pyrit.backend.services.attack_service.get_target_service", return_value=service):
        resolved = await AttackService()._validate_editor_target_async(
            target_identifier=wanted.get_identifier(), registry_name=None
        )

    assert resolved is wanted
    assert cursors == [None, "other", None]
    service.get_target_object.assert_called_once_with(target_registry_name="wanted")


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("error_type", [ValueError, StaleTargetCursorError])
async def test_editor_target_scan_raises_a_first_page_error_async(error_type: type[ValueError]) -> None:
    wanted = MockPromptTarget()
    cursors: list[str | None] = []

    async def list_async(*, cursor: str | None = None) -> TargetListResponse:
        cursors.append(cursor)
        raise error_type("first page failed")

    service = _scan_target_service(list_async=list_async, target=wanted)
    with (
        patch("pyrit.backend.services.attack_service.get_target_service", return_value=service),
        pytest.raises(ValueError, match="first page failed"),
    ):
        await AttackService()._validate_editor_target_async(
            target_identifier=wanted.get_identifier(), registry_name=None
        )

    assert cursors == [None]


@pytest.mark.usefixtures("patch_central_database")
async def test_editor_target_scan_propagates_unrelated_continuation_error_async() -> None:
    wanted = MockPromptTarget()
    other = OpenAIResponseTarget(endpoint="https://example.invalid/v1/responses", model_name="other", api_key="x")
    cursors: list[str | None] = []

    async def list_async(*, cursor: str | None = None) -> TargetListResponse:
        cursors.append(cursor)
        if len(cursors) == 1:
            return TargetListResponse(
                items=[target_object_to_instance("other", other)],
                pagination=PaginationInfo(limit=50, has_more=True, next_cursor="other"),
            )
        if cursor:
            raise ValueError("invalid target metadata")
        return TargetListResponse(
            items=[target_object_to_instance("wanted", wanted)], pagination=PaginationInfo(limit=50, has_more=False)
        )

    service = _scan_target_service(list_async=list_async, target=wanted)
    with (
        patch("pyrit.backend.services.attack_service.get_target_service", return_value=service),
        pytest.raises(ValueError, match="invalid target metadata"),
    ):
        await AttackService()._validate_editor_target_async(
            target_identifier=wanted.get_identifier(), registry_name=None
        )

    assert cursors == [None, "other"]
    service.get_target_object.assert_not_called()
