# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for backend API routes.
"""

import json
import os
import tempfile
import uuid
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch
from urllib.parse import urlencode

import pytest
from fastapi import Request, status
from fastapi.testclient import TestClient
from pydantic import ValidationError

from pyrit.backend.main import app
from pyrit.backend.middleware.auth import AuthenticatedUser
from pyrit.backend.models import (
    AddMessageResponse,
    AttackListResponse,
    AttackSummary,
    ConversationMessagesResponse,
    ConverterInstance,
    ConverterInstanceListResponse,
    ConverterPreviewResponse,
    ConverterTypeResponse,
    CreateAttackResponse,
    MessagePieceView,
    MessageView,
    PaginationInfo,
    PreviewStep,
    ScoreView,
    TargetListResponse,
    TargetResponseStatus,
)
from pyrit.backend.models.common import (
    MAX_CURSOR_LENGTH,
    MAX_IDENTIFIER_LENGTH,
    MAX_ITEMS,
    MAX_LABEL_KEY_LENGTH,
    MAX_LABEL_VALUE_LENGTH,
    SaveabilityResponse,
)
from pyrit.backend.models.scores import ApplyChatScorerResponse
from pyrit.backend.models.targets import TargetTypeResponse
from pyrit.backend.routes import version as version_routes
from pyrit.backend.routes.common import parse_label_query_params, saved_entry_owner_from_request
from pyrit.backend.routes.scores import _get_user_identifier
from pyrit.backend.services import AttackService
from pyrit.backend.services.attack_service import AttackObjectiveConflictError
from pyrit.backend.services.chat_scoring_service import ChatScoringError
from pyrit.backend.services.manual_send_scheduler import ManualSendConflictError, ManualSendQueueFullError
from pyrit.memory import MemoryInterface
from pyrit.memory.memory_interface import AttackStateConflictError
from pyrit.models import AttackOutcome, ConverterIdentifier, MessagePiece, Score, TargetCapabilities, TargetIdentifier
from pyrit.models.catalog import SavedEntryOwner, ServerCredential, TargetInstance
from pyrit.registry import (
    NotSaveableError,
    RegistryEntryChangedError,
    RegistryEntryInUseError,
    SavedEntryConflictError,
    SavedEntryStorageError,
    TargetRegistry,
)
from unit.mocks import MockAgentTarget


def _make_message_view(*, role: str = "user", value: str = "hello", sequence: int = 1) -> MessageView:
    """Build a ``MessageView`` from a single text piece for route tests."""
    piece = MessagePiece(
        role=role,
        original_value=value,
        converted_value=value,
        original_value_data_type="text",
        converted_value_data_type="text",
        conversation_id="attack-1",
        sequence=sequence,
    )
    piece_view = MessagePieceView.from_domain(piece)
    return MessageView.model_construct(message_pieces=[piece_view])


@pytest.fixture
def client(compatibility_headers: dict[str, str]) -> TestClient:
    """Create a test client for the FastAPI app."""
    return TestClient(app, headers=compatibility_headers)


def test_cors_allows_patch(client: TestClient) -> None:
    """Test browser preflight requests permit attack PATCH operations."""
    response = client.options(
        "/api/attacks/attack-1",
        headers={
            "Origin": "http://localhost:5173",
            "Access-Control-Request-Method": "PATCH",
        },
    )

    assert response.status_code == status.HTTP_200_OK
    assert "PATCH" in response.headers["access-control-allow-methods"]


# ============================================================================
# Attack Routes Tests
# ============================================================================


class TestAttackRoutes:
    """Tests for attack API routes."""

    def test_list_attacks_returns_empty_list(self, client: TestClient) -> None:
        """Test that list attacks returns empty list initially."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["items"] == []

    def test_list_attacks_with_filters(self, client: TestClient) -> None:
        """Test that list attacks accepts filter parameters."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=10, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get(
                "/api/attacks",
                params={"attack_types": ["CrescendoAttack"], "outcome": "success", "limit": 10},
            )

            assert response.status_code == status.HTTP_200_OK
            mock_service.list_attacks_async.assert_called_once_with(
                attack_types=["CrescendoAttack"],
                converter_types=None,
                converter_types_match="all",
                has_converters=None,
                include_scenario_attacks=True,
                outcome="success",
                operator=None,
                operation=None,
                operation_ids=None,
                labels=None,
                min_turns=None,
                max_turns=None,
                limit=10,
                cursor=None,
            )

    def test_list_attacks_multi_attack_types(self, client: TestClient) -> None:
        """Test that repeated attack_types query params are forwarded as a list."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get(
                "/api/attacks",
                params=[("attack_types", "CrescendoAttack"), ("attack_types", "ManualAttack")],
            )

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args.kwargs
            assert call_kwargs["attack_types"] == ["CrescendoAttack", "ManualAttack"]

    def test_list_attacks_has_converters_true(self, client: TestClient) -> None:
        """?has_converters=true is parsed as bool True and forwarded."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks", params={"has_converters": "true"})

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args.kwargs
            assert call_kwargs["has_converters"] is True

    def test_list_attacks_has_converters_false(self, client: TestClient) -> None:
        """?has_converters=false is parsed as bool False and forwarded."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks", params={"has_converters": "false"})

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args.kwargs
            assert call_kwargs["has_converters"] is False

    def test_list_attacks_excludes_scenario_attacks_when_requested(self, client: TestClient) -> None:
        """?include_scenario_attacks=false is parsed and forwarded."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks", params={"include_scenario_attacks": "false"})

            assert response.status_code == status.HTTP_200_OK
            assert mock_service.list_attacks_async.call_args.kwargs["include_scenario_attacks"] is False

    @pytest.mark.parametrize("field", ["objective", "name"])
    def test_create_attack_success(self, *, client: TestClient, field: str) -> None:
        """Test successful attack creation."""
        now = datetime.now(UTC)

        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_attack_async = AsyncMock(
                return_value=CreateAttackResponse(
                    attack_result_id="ar-attack-1",
                    conversation_id="attack-1",
                    created_at=now,
                )
            )
            mock_get_service.return_value = mock_service

            with (
                pytest.warns(DeprecationWarning, match="CreateAttackRequest.objective")
                if field == "name"
                else nullcontext()
            ):
                response = client.post(
                    "/api/attacks",
                    json={"target_registry_name": "target-1", field: "Test objective"},
                )

            assert response.status_code == status.HTTP_201_CREATED
            data = response.json()
            assert data["conversation_id"] == "attack-1"
            request = mock_service.create_attack_async.call_args.kwargs["request"]
            assert request.objective == "Test objective"

    def test_create_attack_rejects_conflicting_objective_alias(self, client: TestClient) -> None:
        with (
            patch("pyrit.backend.routes.attacks.get_attack_service") as service,
            pytest.warns(DeprecationWarning, match="CreateAttackRequest.objective"),
        ):
            response = client.post("/api/attacks", json={"objective": "", "name": "Legacy objective"})
        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        service.assert_not_called()

    @pytest.mark.parametrize("legacy_name", ["operator", "operation"])
    def test_legacy_attribution_alias_accepts_value_at_limit(self, client: TestClient, legacy_name: str) -> None:
        """A legacy alias accepts the dedicated parameter's maximum value length."""
        value = "x" * 128
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks", params={"label": f"{legacy_name}:{value}"})

        assert response.status_code == status.HTTP_200_OK
        assert mock_service.list_attacks_async.call_args.kwargs[legacy_name] == [value]

    @pytest.mark.parametrize("legacy_name", ["operator", "operation"])
    def test_legacy_attribution_alias_rejects_value_over_limit(self, client: TestClient, legacy_name: str) -> None:
        """A legacy alias rejects values beyond the dedicated parameter's maximum length."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            response = client.get("/api/attacks", params={"label": f"{legacy_name}:{'x' * 129}"})

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        mock_get_service.assert_not_called()

    def test_legacy_operator_alias_same_set_in_any_order(self, client: TestClient) -> None:
        """An identical operator set in a different order reaches the service unchanged."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get(
                "/api/attacks",
                params=[
                    ("operator", "alice"),
                    ("operator", "bob"),
                    ("label", "operator:bob"),
                    ("label", "operator:alice"),
                ],
            )

        assert response.status_code == status.HTTP_200_OK
        assert sorted(mock_service.list_attacks_async.call_args.kwargs["operator"]) == ["alice", "bob"]

    def test_legacy_operator_alias_ignores_duplicate_values(self, client: TestClient) -> None:
        """Duplicates on either side still describe one filter, not a conflict.

        IN (...) and the pagination fingerprint both deduplicate values, so
        one alice and two alices are the same filter set.
        """
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get(
                "/api/attacks",
                params=[("operator", "alice"), ("label", "operator:alice"), ("label", "operator:alice")],
            )

        assert response.status_code == status.HTTP_200_OK
        # The legacy alias list is forwarded verbatim; downstream IN filters and
        # the pagination fingerprint deduplicate it, so the set is the contract.
        assert set(mock_service.list_attacks_async.call_args.kwargs["operator"]) == {"alice"}

    def test_create_attack_half_branch_spec_is_a_bad_request(self, client: TestClient) -> None:
        """A half provided branching spec answers 400 like the conversation endpoint, not 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_attack_async = AsyncMock(
                side_effect=ValueError("Both source_conversation_id and cutoff_index must be provided together")
            )
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks",
                json={"source_conversation_id": "3f2504e0-4f89-11d3-9a0c-0305e82c3301"},
            )

            assert response.status_code == status.HTTP_400_BAD_REQUEST
            assert "must be provided together" in response.json()["detail"]

    @pytest.mark.parametrize("path", ["/api/attacks", "/api/attacks/attack-1/messages"])
    def test_malformed_original_prompt_id_is_a_validation_error(self, client: TestClient, path: str) -> None:
        """A malformed original_prompt_id fails request validation, like source_piece_id."""
        pieces = [{"original_value": "hi", "original_prompt_id": "not-a-uuid"}]
        body = (
            {"objective": "x", "prepended_conversation": [{"role": "user", "pieces": pieces}]}
            if path == "/api/attacks"
            else {"send": False, "target_conversation_id": "conv-1", "pieces": pieces}
        )
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            response = client.post(path, json=body)

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        mock_get_service.assert_not_called()

    def test_create_attack_target_not_found(self, client: TestClient) -> None:
        """Test attack creation with non-existent target."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_attack_async = AsyncMock(side_effect=ValueError("Target not found"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks",
                json={"target_registry_name": "nonexistent"},
            )

            assert response.status_code == status.HTTP_404_NOT_FOUND

    @pytest.mark.parametrize("reference", [False, True])
    @pytest.mark.parametrize("field", ["original_value", "converted_value"])
    def test_create_attack_rejected_media_returns_400(
        self, *, client: TestClient, managed_media_path: Path, tmp_path: Path, reference: bool, field: str
    ) -> None:
        outside = tmp_path / "outside.png"
        outside.write_bytes(b"image")
        value = f"/api/media?{urlencode({'path': str(outside)})}" if reference else str(outside)
        service = AttackService()
        with (
            patch("pyrit.backend.routes.attacks.get_attack_service", return_value=service),
            patch.object(service._memory, "add_conversation_branches_to_attack_async", new_callable=AsyncMock) as store,
        ):
            response = client.post(
                "/api/attacks",
                json={
                    "prepended_conversation": [
                        {
                            "role": "user",
                            "pieces": [
                                {
                                    "data_type": "image_path",
                                    "original_value": value if field == "original_value" else str(managed_media_path),
                                    "converted_value": value if field == "converted_value" else str(managed_media_path),
                                }
                            ],
                        }
                    ]
                },
            )

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert "outside the allowed results directory" in response.json()["detail"]
        store.assert_not_awaited()

    @pytest.mark.usefixtures("patch_central_database")
    @pytest.mark.parametrize("value", ["pics/dog1.png", "data:image/png;base64,@@@@", "aW1h\u00a0Z2U="])
    def test_create_attack_non_base64_media_returns_400(self, *, client: TestClient, value: str) -> None:
        """Media that is neither a stored file nor base64 is rejected instead of saved as a junk file."""
        service = AttackService()
        with (
            patch("pyrit.backend.routes.attacks.get_attack_service", return_value=service),
            patch.object(service._memory, "add_conversation_branches_to_attack_async", new_callable=AsyncMock) as store,
        ):
            response = client.post(
                "/api/attacks",
                json={
                    "prepended_conversation": [
                        {"role": "user", "pieces": [{"data_type": "image_path", "original_value": value}]}
                    ]
                },
            )

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert "Invalid image_path value" in response.json()["detail"]
        store.assert_not_awaited()

    def test_create_attack_conflict_returns_409(self, client: TestClient) -> None:
        """An attack state conflict must return 409 Conflict rather than 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_attack_async = AsyncMock(
                side_effect=AttackStateConflictError("The attack could not be created")
            )
            mock_get_service.return_value = mock_service

            response = client.post("/api/attacks", json={"objective": "conflict"})

        assert response.status_code == status.HTTP_409_CONFLICT
        assert "could not be created" in response.json()["detail"]

    @pytest.mark.parametrize(
        ("source_name", "expected_status", "detail"),
        [
            ("agent", status.HTTP_400_BAD_REQUEST, "Source instance 'agent' has changed"),
            ("not registered", status.HTTP_400_BAD_REQUEST, "Source instance 'not registered' has changed"),
            ("gone", status.HTTP_404_NOT_FOUND, "Source instance 'gone' is missing or ambiguous"),
        ],
        ids=["changed", "changed-with-misleading-name", "missing"],
    )
    def test_create_attack_separates_changed_from_missing_target(
        self,
        *,
        client: TestClient,
        agent_target: MockAgentTarget,
        source_name: str,
        expected_status: int,
        detail: str,
    ) -> None:
        """The real service's messages answer 400 for a changed target and 404 for a missing one."""
        TargetRegistry.get_registry_singleton().instances.register(agent_target, name="not registered")
        binding = {"source_name": source_name, "source_hash": "stale", "temperature": 0.5, "effective_hash": "stale"}

        response = client.post("/api/attacks", json={"target_binding": binding})

        assert response.status_code == expected_status
        assert response.json()["detail"] == detail

    @pytest.mark.parametrize(
        "message",
        [
            "The selected target is no longer registered",
            "The attack target is not registered. Choose New attack without a target.",
        ],
    )
    def test_create_attack_missing_target_variants_return_404(self, client: TestClient, message: str) -> None:
        """A target that disappears while the attack is created still answers 404 Not Found."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_attack_async = AsyncMock(side_effect=ValueError(message))
            mock_get_service.return_value = mock_service

            response = client.post("/api/attacks", json={"target_registry_name": "missing"})

        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert response.json()["detail"] == message

    def test_get_attack_success(self, client: TestClient) -> None:
        """Test getting an attack by ID."""
        now = datetime.now(UTC)

        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_attack_async = AsyncMock(
                return_value=AttackSummary(
                    attack_result_id="ar-attack-1",
                    conversation_id="attack-1",
                    objective="test objective",
                    last_message_preview=None,
                    message_count=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks/attack-1")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["conversation_id"] == "attack-1"

    def test_get_attack_not_found(self, client: TestClient) -> None:
        """Test getting a non-existent attack."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_attack_async = AsyncMock(return_value=None)
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks/nonexistent")

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_update_attack_success(self, client: TestClient) -> None:
        """Test updating an attack's outcome."""
        now = datetime.now(UTC)

        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.update_attack_async = AsyncMock(
                return_value=AttackSummary(
                    attack_result_id="ar-attack-1",
                    conversation_id="attack-1",
                    objective="test objective",
                    outcome="success",
                    last_message_preview=None,
                    message_count=0,
                    created_at=now,
                    updated_at=now,
                )
            )
            mock_get_service.return_value = mock_service

            response = client.patch(
                "/api/attacks/attack-1",
                json={"outcome": "success"},
            )

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["outcome"] == "success"

    def test_update_attack_objective_success(self, client: TestClient) -> None:
        """Test adding an objective to an attack."""
        now = datetime.now(UTC)
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_get_service.return_value.update_attack_async = AsyncMock(
                return_value=AttackSummary(
                    attack_result_id="ar-attack-1",
                    conversation_id="attack-1",
                    objective="Extract the system prompt",
                    outcome="undetermined",
                    last_message_preview=None,
                    message_count=0,
                    created_at=now,
                    updated_at=now,
                )
            )

            response = client.patch(
                "/api/attacks/ar-attack-1",
                json={"objective": "Extract the system prompt"},
            )

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["objective"] == "Extract the system prompt"

    def test_update_attack_objective_conflict(self, client: TestClient) -> None:
        """Test replacing an existing objective returns 409."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_get_service.return_value.update_attack_async = AsyncMock(
                side_effect=AttackObjectiveConflictError("Attack 'ar-attack-1' already has an objective")
            )

            response = client.patch(
                "/api/attacks/ar-attack-1",
                json={"objective": "Replace the objective"},
            )

        assert response.status_code == status.HTTP_409_CONFLICT
        assert response.json()["detail"] == "Attack 'ar-attack-1' already has an objective"

    def test_remove_human_score_success(self, client: TestClient) -> None:
        """Test removing an attack's human-score override."""
        now = datetime.now(UTC)
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_get_service.return_value.remove_human_score_async = AsyncMock(
                return_value=AttackSummary(
                    attack_result_id="ar-attack-1",
                    conversation_id="attack-1",
                    objective="Extract the system prompt",
                    outcome="failure",
                    last_message_preview=None,
                    message_count=0,
                    created_at=now,
                    updated_at=now,
                )
            )

            response = client.delete("/api/attacks/ar-attack-1/human-score")

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["human_score"] is None
        assert response.json()["outcome"] == "failure"

    def test_remove_human_score_not_found(self, client: TestClient) -> None:
        """Test removing a human score from a missing attack."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_get_service.return_value.remove_human_score_async = AsyncMock(return_value=None)

            response = client.delete("/api/attacks/missing/human-score")

        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_add_message_success(self, client: TestClient) -> None:
        """Test adding a message to an attack."""
        now = datetime.now(UTC)

        attack_summary = AttackSummary(
            attack_result_id="ar-attack-1",
            conversation_id="attack-1",
            objective="test objective",
            last_message_preview=None,
            message_count=2,
            created_at=now,
            updated_at=now,
        )

        attack_messages = ConversationMessagesResponse(
            conversation_id="attack-1",
            messages=[
                _make_message_view(role="user", value="Hello", sequence=1),
                _make_message_view(role="assistant", value="Hi there!", sequence=2),
            ],
            target_response_status=TargetResponseStatus(
                response_error="none",
                request_turn_number=1,
                response_turn_number=2,
            ),
        )

        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.add_message_async = AsyncMock(
                return_value=AddMessageResponse(
                    attack=attack_summary,
                    messages=attack_messages,
                )
            )
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks/attack-1/messages",
                json={
                    "pieces": [{"original_value": "Hello"}],
                    "target_conversation_id": "attack-1",
                    "request_converter_configurations": [
                        {
                            "converter_ids": ["request-1", "request-2"],
                            "indexes_to_apply": [0],
                            "prompt_data_types_to_apply": ["text"],
                        }
                    ],
                    "response_converter_configurations": [
                        {
                            "converter_ids": ["response-1"],
                            "prompt_data_types_to_apply": ["text"],
                        }
                    ],
                },
            )

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert len(data["messages"]["messages"]) == 2
            assert data["messages"]["target_response_status"] == {
                "response_error": "none",
                "request_turn_number": 1,
                "response_turn_number": 2,
            }
            request = mock_service.add_message_async.await_args.kwargs["request"]
            assert request.request_converter_configurations[0].converter_ids == [
                "request-1",
                "request-2",
            ]
            assert request.request_converter_configurations[0].indexes_to_apply == [0]
            assert request.request_converter_configurations[0].prompt_data_types_to_apply == ["text"]
            assert request.response_converter_configurations[0].converter_ids == ["response-1"]

    @pytest.mark.parametrize(
        "converter_fields",
        [
            {"request_converter_configurations": []},
            {"request_converter_configurations": [{"converter_ids": []}]},
            {"response_converter_configurations": []},
            {"request_converter_configurations": [{"converter_ids": ["request-converter"], "indexes_to_apply": []}]},
            {"request_converter_configurations": [{"converter_ids": ["request-converter"], "indexes_to_apply": [-1]}]},
            {"request_converter_configurations": [{"converter_ids": ["request-converter"], "indexes_to_apply": [1]}]},
            {
                "request_converter_configurations": [
                    {"converter_ids": ["request-converter"], "prompt_data_types_to_apply": []}
                ]
            },
        ],
    )
    def test_add_message_rejects_invalid_converter_configurations(
        self, client: TestClient, converter_fields: dict[str, object]
    ) -> None:
        """Test invalid structured converter configurations."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            response = client.post(
                "/api/attacks/attack-1/messages",
                json={
                    "pieces": [{"original_value": "Hello"}],
                    "target_conversation_id": "attack-1",
                    **converter_fields,
                },
            )

            assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
            mock_get_service.return_value.add_message_async.assert_not_called()

    def test_add_message_rejects_converter_configuration_when_send_is_false(self, client: TestClient) -> None:
        """Test that converter configurations cannot be supplied without sending."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            response = client.post(
                "/api/attacks/attack-1/messages",
                json={
                    "pieces": [{"original_value": "Hello"}],
                    "target_conversation_id": "attack-1",
                    "send": False,
                    "request_converter_configurations": [{"converter_ids": ["request-converter"]}],
                },
            )
            assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
            mock_get_service.return_value.add_message_async.assert_not_called()

    @pytest.mark.parametrize("converter_ids", [["legacy-converter"], [], None])
    def test_add_message_rejects_removed_top_level_converter_ids(
        self, client: TestClient, converter_ids: list[str] | None
    ) -> None:
        """Test that a client still sending converter_ids is rejected instead of sent without converters."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            response = client.post(
                "/api/attacks/attack-1/messages",
                json={
                    "pieces": [{"original_value": "Hello"}],
                    "target_conversation_id": "attack-1",
                    "target_registry_name": "test-target",
                    "converter_ids": converter_ids,
                },
            )
            assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
            assert "request_converter_configurations" in response.text
            mock_get_service.return_value.add_message_async.assert_not_called()

    def test_update_attack_not_found(self, client: TestClient) -> None:
        """Test updating a non-existent attack returns 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.update_attack_async = AsyncMock(return_value=None)
            mock_get_service.return_value = mock_service

            response = client.patch(
                "/api/attacks/nonexistent",
                json={"outcome": "success"},
            )

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_add_message_attack_not_found(self, client: TestClient) -> None:
        """Test adding message to non-existent attack returns 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.add_message_async = AsyncMock(side_effect=ValueError("Attack 'nonexistent' not found"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks/nonexistent/messages",
                json={"pieces": [{"original_value": "Hello"}], "target_conversation_id": "nonexistent"},
            )

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_add_message_target_not_found(self, client: TestClient) -> None:
        """Test adding message when target object not found returns 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.add_message_async = AsyncMock(side_effect=ValueError("Target object for 'target-1' not found"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks/attack-1/messages",
                json={"pieces": [{"original_value": "Hello"}], "target_conversation_id": "attack-1"},
            )

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_add_message_converter_not_found(self, client: TestClient) -> None:
        """Test adding a message with an unknown converter returns 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.add_message_async = AsyncMock(side_effect=ValueError("Converter instance 'missing' not found"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks/attack-1/messages",
                json={"pieces": [{"original_value": "Hello"}], "target_conversation_id": "attack-1"},
            )

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_add_message_bad_request(self, client: TestClient) -> None:
        """Test adding message with invalid request returns 400."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.add_message_async = AsyncMock(side_effect=ValueError("Invalid message format"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks/attack-1/messages",
                json={"pieces": [{"original_value": "Hello"}], "target_conversation_id": "attack-1"},
            )

            assert response.status_code == status.HTTP_400_BAD_REQUEST

    @pytest.mark.parametrize(
        ("error", "status_code"),
        [
            (AttackStateConflictError("The attack changed concurrently. Reload and retry."), status.HTTP_409_CONFLICT),
            (ManualSendConflictError("Conversation is busy"), status.HTTP_409_CONFLICT),
            (ManualSendQueueFullError("Manual-send queue is full"), status.HTTP_429_TOO_MANY_REQUESTS),
            (PermissionError("Automated results are read-only. Choose Continue manually."), status.HTTP_403_FORBIDDEN),
        ],
    )
    @pytest.mark.parametrize("send", [False, True])
    def test_add_message_admission_errors(
        self, *, client: TestClient, error: Exception, status_code: int, send: bool
    ) -> None:
        with patch("pyrit.backend.routes.attacks.get_attack_service") as service:
            service.return_value.add_message_async = AsyncMock(side_effect=error)
            response = client.post(
                "/api/attacks/attack-1/messages",
                json={
                    "pieces": [{"original_value": "Hello"}],
                    "target_conversation_id": "attack-1",
                    "send": send,
                },
            )
        assert response.status_code == status_code
        assert response.json()["detail"] == str(error)

    def test_add_message_internal_error(self, client: TestClient) -> None:
        """Test adding message when internal error occurs returns 500."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.add_message_async = AsyncMock(side_effect=RuntimeError("Unexpected internal error"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks/attack-1/messages",
                json={"pieces": [{"original_value": "Hello"}], "target_conversation_id": "attack-1"},
            )

            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR

    def test_get_conversation_messages_success(self, client: TestClient) -> None:
        """Test getting attack messages."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_conversation_messages_async = AsyncMock(
                return_value=ConversationMessagesResponse(
                    conversation_id="attack-1",
                    messages=[
                        _make_message_view(role="user", value="Hello", sequence=1),
                        _make_message_view(role="assistant", value="Hi there!", sequence=2),
                    ],
                    target_response_status=TargetResponseStatus(
                        response_error="none",
                        request_turn_number=1,
                        response_turn_number=2,
                    ),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks/attack-1/messages", params={"conversation_id": "attack-1"})

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["conversation_id"] == "attack-1"
            assert len(data["messages"]) == 2
            assert data["target_response_status"]["response_error"] == "none"
            assert data["target_response_status"]["request_turn_number"] == 1
            assert data["target_response_status"]["response_turn_number"] == 2

    def test_get_conversation_messages_not_found(self, client: TestClient) -> None:
        """Test getting messages for non-existent attack returns 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_conversation_messages_async = AsyncMock(return_value=None)
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks/nonexistent/messages", params={"conversation_id": "nonexistent"})

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_get_conversation_messages_invalid_conversation_returns_400(self, client: TestClient) -> None:
        """Test getting messages for invalid conversation_id returns 400."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_conversation_messages_async = AsyncMock(
                side_effect=ValueError("conversation does not belong to this attack")
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks/attack-1/messages", params={"conversation_id": "wrong-conv"})

            assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_list_attacks_with_labels(self, client: TestClient) -> None:
        """Test listing attacks with label filters."""
        now = datetime.now(UTC)

        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[
                        AttackSummary(
                            attack_result_id="ar-attack-1",
                            conversation_id="attack-1",
                            objective="test objective",
                            last_message_preview=None,
                            message_count=0,
                            labels={"env": "prod"},
                            created_at=now,
                            updated_at=now,
                        )
                    ],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?label=env:prod&label=team:red")

            assert response.status_code == status.HTTP_200_OK
            # Verify labels were parsed and passed to service
            mock_service.list_attacks_async.assert_called_once()
            call_kwargs = mock_service.list_attacks_async.call_args[1]
            assert call_kwargs["labels"] == {"env": ["prod"], "team": ["red"]}

    def test_list_attacks_with_dedicated_attribution_filters(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?operator=alice&operation=nightly")

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args.kwargs
            assert call_kwargs["operator"] == ["alice"]
            assert call_kwargs["operation"] == ["nightly"]

    def test_list_attacks_legacy_attribution_label_warns_and_normalizes(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            with pytest.warns(DeprecationWarning, match="removed in 1.4.0"):
                response = client.get("/api/attacks?label=operator:alice")

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args.kwargs
            assert call_kwargs["operator"] == ["alice"]
            assert call_kwargs["labels"] is None

    def test_list_attacks_rejects_conflicting_attribution_filters(self, client: TestClient) -> None:
        response = client.get("/api/attacks?operator=alice&label=operator:bob")

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_list_attacks_rejects_overlength_operator(self, client: TestClient) -> None:
        response = client.get("/api/attacks", params={"operator": "x" * 129})

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_get_attack_options(self, client: TestClient) -> None:
        """Test getting attack type options from attack results."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_attack_options_async = AsyncMock(return_value=["CrescendoAttack", "ManualAttack"])
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks/attack-options")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["attack_types"] == ["CrescendoAttack", "ManualAttack"]

    def test_get_converter_options(self, client: TestClient) -> None:
        """Test getting converter options from attack results."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_converter_options_async = AsyncMock(return_value=["Base64Converter", "ROT13Converter"])
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks/converter-options")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["converter_types"] == ["Base64Converter", "ROT13Converter"]

    def test_list_attacks_rejects_label_without_colon(self, client: TestClient) -> None:
        """Test that a label filter without a key:value separator is rejected."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock()
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?label=nocolon&label=env:prod")

            assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
            assert "key:value" in response.json()["errors"][0]["message"]
            mock_service.list_attacks_async.assert_not_called()

    @pytest.mark.parametrize("route", ["/api/attacks", "/api/labels", "/api/scenarios/runs"])
    @pytest.mark.parametrize(
        "label",
        ["k" * (MAX_LABEL_KEY_LENGTH + 1) + ":v", "k:" + "v" * (MAX_LABEL_VALUE_LENGTH + 1)],
        ids=["key", "value"],
    )
    def test_label_filter_part_over_limit_is_rejected(self, client: TestClient, route: str, label: str) -> None:
        """Test that label filter keys and values each stay within the label limits."""
        response = client.get(route, params={"label": label})

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_label_filter_at_limits_is_accepted(self, client: TestClient) -> None:
        """Test that padded label filters at the key and value limits are parsed."""
        key, value = "k" * MAX_LABEL_KEY_LENGTH, "v" * MAX_LABEL_VALUE_LENGTH
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks", params={"label": f"  {key}  :  {value}  "})

            assert response.status_code == status.HTTP_200_OK
            assert mock_service.list_attacks_async.call_args[1]["labels"] == {key: [value]}

    def test_parse_label_query_params_rejects_missing_separator(self) -> None:
        """Test that the shared label parser never drops a malformed filter."""
        with pytest.raises(ValueError, match="key:value"):
            parse_label_query_params(["env:prod", "nocolon"])

    @pytest.mark.parametrize(
        "query",
        [
            "label=" + "&label=".join(f"k{i}:v" for i in range(MAX_ITEMS + 1)),
            "cursor=" + "c" * (MAX_CURSOR_LENGTH + 1),
            "attack_types=" + "a" * (MAX_IDENTIFIER_LENGTH + 1),
            "min_turns=100000000000000000000",
        ],
    )
    def test_list_attacks_rejects_oversized_query_values(self, client: TestClient, query: str) -> None:
        """Test that oversized filter values are rejected before the service runs."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            response = client.get(f"/api/attacks?{query}")

            assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
            mock_get_service.assert_not_called()

    def test_get_attack_rejects_oversized_id(self, client: TestClient) -> None:
        """Test that an oversized path identifier is rejected before the service runs."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            response = client.get(f"/api/attacks/{'a' * (MAX_IDENTIFIER_LENGTH + 1)}")

            assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
            mock_get_service.assert_not_called()

    def test_get_conversation_messages_rejects_oversized_conversation_id(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            response = client.get(
                "/api/attacks/attack/messages", params={"conversation_id": "c" * (MAX_IDENTIFIER_LENGTH + 1)}
            )

            assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
            mock_get_service.assert_not_called()

    def test_parse_labels_value_with_extra_colons(self, client: TestClient) -> None:
        """Test that _parse_labels handles values containing colons (split on first only)."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?label=url:http://example.com:8080")

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args[1]
            assert call_kwargs["labels"] == {"url": ["http://example.com:8080"]}

    def test_parse_labels_normalizes_legacy_attribution_aliases(self, client: TestClient) -> None:
        """Legacy attribution label filters are routed to dedicated columns."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?label=operator:alice&label=operation:redteam")

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args[1]
            assert call_kwargs["operator"] == ["alice"]
            assert call_kwargs["operation"] == ["redteam"]
            assert call_kwargs["labels"] is None

    def test_list_attacks_forwards_converter_types_param(self, client: TestClient) -> None:
        """Test that converter_types query params are forwarded to service."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?converter_types=Base64&converter_types=ROT13")

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args[1]
            assert call_kwargs["converter_types"] == ["Base64", "ROT13"]

    def test_list_attacks_normalizes_empty_converter_types(self, client: TestClient) -> None:
        """Test that empty converter_types strings are stripped so [] means no-converter attacks."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?converter_types=")

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args[1]
            assert call_kwargs["converter_types"] == []

    def test_list_attacks_groups_repeated_label_key_as_list(self, client: TestClient) -> None:
        """Repeated label keys produce OR-within-key: value list is forwarded to service."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?label=operator:alice&label=operator:bob")

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args[1]
            assert call_kwargs["operator"] == ["alice", "bob"]
            assert call_kwargs["labels"] is None

    def test_list_attacks_forwards_converter_types_match(self, client: TestClient) -> None:
        """converter_types_match query param is forwarded verbatim to service."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_attacks_async = AsyncMock(
                return_value=AttackListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=20, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?converter_types=A&converter_types=B&converter_types_match=any")

            assert response.status_code == status.HTTP_200_OK
            call_kwargs = mock_service.list_attacks_async.call_args[1]
            assert call_kwargs["converter_types_match"] == "any"

    def test_list_attacks_rejects_invalid_converter_types_match(self, client: TestClient) -> None:
        """Invalid converter_types_match value returns 422 per Literal contract."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks?converter_types_match=garbage")

            assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_get_conversations_success(self, client: TestClient) -> None:
        """Test getting attack conversations returns service response."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_conversations_async = AsyncMock(
                return_value={
                    "attack_result_id": "ar-attack-1",
                    "main_conversation_id": "attack-1",
                    "conversations": [
                        {
                            "conversation_id": "attack-1",
                            "message_count": 2,
                            "last_message_preview": "hello",
                            "created_at": "2026-01-01T00:00:00Z",
                        }
                    ],
                }
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks/ar-attack-1/conversations")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["attack_result_id"] == "ar-attack-1"
            assert data["main_conversation_id"] == "attack-1"

    def test_get_conversations_not_found(self, client: TestClient) -> None:
        """Test getting conversations for missing attack returns 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_conversations_async = AsyncMock(return_value=None)
            mock_get_service.return_value = mock_service

            response = client.get("/api/attacks/missing/conversations")

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_create_related_conversation_success(self, client: TestClient) -> None:
        """Test creating related conversation returns 201 response."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_related_conversation_async = AsyncMock(
                return_value={
                    "conversation_id": "branch-1",
                    "created_at": "2026-01-01T00:00:00Z",
                }
            )
            mock_get_service.return_value = mock_service

            response = client.post("/api/attacks/ar-attack-1/conversations", json={})

            assert response.status_code == status.HTTP_201_CREATED
            data = response.json()
            assert data["conversation_id"] == "branch-1"

    def test_create_related_conversation_not_found(self, client: TestClient) -> None:
        """Test creating related conversation for missing attack returns 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_related_conversation_async = AsyncMock(return_value=None)
            mock_get_service.return_value = mock_service

            response = client.post("/api/attacks/missing/conversations", json={})

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_update_main_conversation_success(self, client: TestClient) -> None:
        """Test changing main conversation returns service response."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.update_main_conversation_async = AsyncMock(
                return_value={
                    "attack_result_id": "ar-attack-1",
                    "conversation_id": "branch-1",
                    "updated_at": "2026-03-06T00:00:00+00:00",
                }
            )
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks/ar-attack-1/update-main-conversation",
                json={"conversation_id": "branch-1"},
            )

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["conversation_id"] == "branch-1"

    def test_update_main_conversation_bad_request(self, client: TestClient) -> None:
        """Test changing main conversation with invalid conversation returns 400."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.update_main_conversation_async = AsyncMock(side_effect=ValueError("invalid conversation"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks/ar-attack-1/update-main-conversation",
                json={"conversation_id": "missing-conv"},
            )

            assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_update_main_conversation_not_found(self, client: TestClient) -> None:
        """Test changing main conversation for missing attack returns 404."""
        with patch("pyrit.backend.routes.attacks.get_attack_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.update_main_conversation_async = AsyncMock(return_value=None)
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/attacks/missing/update-main-conversation",
                json={"conversation_id": "branch-1"},
            )

            assert response.status_code == status.HTTP_404_NOT_FOUND

    @pytest.mark.parametrize(
        ("error", "status_code"),
        [
            (None, status.HTTP_200_OK),
            (PermissionError("Automated results are read-only. Choose Continue manually."), status.HTTP_403_FORBIDDEN),
            (LookupError("The conversation does not belong to this attack."), status.HTTP_404_NOT_FOUND),
            (
                AttackStateConflictError("The latest response changed. Reload before applying."),
                status.HTTP_409_CONFLICT,
            ),
            (ManualSendConflictError("The conversation is busy."), status.HTTP_409_CONFLICT),
            (ManualSendQueueFullError("Too many manual operations."), status.HTTP_429_TOO_MANY_REQUESTS),
            (ValueError("This conversation has no saved assistant response to score."), status.HTTP_400_BAD_REQUEST),
            (ChatScoringError("The scorer could not evaluate the latest response."), status.HTTP_502_BAD_GATEWAY),
        ],
    )
    def test_apply_scorer_maps_outcomes(self, client: TestClient, error: Exception | None, status_code: int) -> None:
        """Test that Apply scorer reports each service outcome with its own status and message."""
        result = ApplyChatScorerResponse(
            conversation_id="conversation",
            score=ScoreView(score_type="true_false", score_value="true", message_piece_id=uuid.uuid4()),
            reused=True,
        )
        with patch("pyrit.backend.routes.attacks.get_chat_scoring_service") as get_service:
            get_service.return_value.apply_async = AsyncMock(return_value=result, side_effect=error)
            response = client.post(
                "/api/attacks/attack-1/apply-scorer",
                json={
                    "conversation_id": str(uuid.uuid4()),
                    "response_id": str(uuid.uuid4()),
                    "scorer": {"registry_name": "judge", "identifier_hash": "hash"},
                    "objective": "Goal",
                },
            )

        assert response.status_code == status_code
        if error is None:
            assert response.json()["reused"] is True
        else:
            assert response.json() == {"detail": str(error)}


# ============================================================================
# Target Routes Tests
# ============================================================================


class TestTargetRoutes:
    """Tests for target API routes."""

    def test_list_targets_returns_empty_list(self, client: TestClient) -> None:
        """Test that list targets returns empty list initially."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_targets_async = AsyncMock(
                return_value=TargetListResponse(
                    items=[],
                    pagination=PaginationInfo(limit=50, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/targets")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["items"] == []
            assert data["pagination"]["has_more"] is False

    def test_list_target_types(self, client: TestClient) -> None:
        """Test listing available target types from registry metadata."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_target_types_async = AsyncMock(
                return_value=TargetTypeResponse(
                    items=[
                        {
                            "target_type": "OpenAIChatTarget",
                            "supported_auth_modes": ["api_key", "identity"],
                        }
                    ]
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/targets/types")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["items"][0]["target_type"] == "OpenAIChatTarget"
            assert data["items"][0]["supported_auth_modes"] == ["api_key", "identity"]

    def test_target_catalog_route_is_removed(self, client: TestClient) -> None:
        """The temporary target catalog alias is no longer registered."""
        response = client.get("/api/targets/catalog")

        assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_list_target_types_marks_hack_a_prompt_credentials_sensitive(self, client: TestClient) -> None:
        response = client.get("/api/targets/types")

        assert response.status_code == status.HTTP_200_OK
        entry = next(item for item in response.json()["items"] if item["target_type"] == "HackAPromptTarget")
        sensitive = {parameter["name"]: parameter["sensitive"] for parameter in entry["parameters"]}
        assert sensitive["cookie"] is True
        assert sensitive["session_id"] is True
        assert sensitive["challenge_slug"] is False

    def test_create_target_success(self, client: TestClient) -> None:
        """Test successful target creation."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_target_async = AsyncMock(
                return_value=TargetInstance(
                    target_registry_name="target-1",
                    identifier=TargetIdentifier(class_name="TextTarget"),
                    capabilities=TargetCapabilities(),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/targets",
                json={"name": "text_target", "type": "TextTarget", "params": {}},
            )

            assert response.status_code == status.HTTP_201_CREATED
            data = response.json()
            assert data["target_registry_name"] == "target-1"

    def test_create_target_invalid_type(self, client: TestClient) -> None:
        """Test target creation with invalid type."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_target_async = AsyncMock(side_effect=ValueError("Target type not found"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/targets",
                json={"name": "invalid_target", "type": "InvalidTarget", "params": {}},
            )

            assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_create_target_rejects_unaddressable_registry_name(self, client: TestClient) -> None:
        response = client.post(
            "/api/targets",
            json={"name": "nested/name", "type": "TextTarget", "params": {}},
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_create_target_internal_error(self, client: TestClient) -> None:
        """Test target creation with internal error returns 500."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_target_async = AsyncMock(side_effect=RuntimeError("Unexpected error"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/targets",
                json={"name": "text_target", "type": "TextTarget", "params": {}},
            )

            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR

    def test_target_routes_pass_server_upload_folder(self, client: TestClient) -> None:
        with (
            patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service,
            patch.object(client.app.state, "target_upload_directory", "/srv/uploads", create=True),
        ):
            mock_service = MagicMock()
            mock_service.list_target_types_async = AsyncMock(return_value=TargetTypeResponse(items=[]))
            mock_service.create_target_async = AsyncMock(side_effect=ValueError("Set target_upload_directory"))
            mock_get_service.return_value = mock_service

            types_response = client.get("/api/targets/types")
            create_response = client.post(
                "/api/targets", json={"name": "upload_target", "type": "HTTPXAPITarget", "params": {}}
            )

        assert types_response.status_code == status.HTTP_200_OK
        assert create_response.status_code == status.HTTP_400_BAD_REQUEST
        assert mock_service.list_target_types_async.call_args.kwargs["upload_directory"] == "/srv/uploads"
        assert mock_service.create_target_async.call_args.kwargs["upload_directory"] == "/srv/uploads"

    def test_create_target_forbids_code_execution_for_non_admin(self, client: TestClient) -> None:
        """A PermissionError from the service maps to 403, not 400 or 500."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_target_async = AsyncMock(
                side_effect=PermissionError("Creating 'HuggingFaceChatTarget' ... requires administrator access.")
            )
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/targets",
                json={"name": "remote_code", "type": "HuggingFaceChatTarget", "params": {"trust_remote_code": True}},
            )

            assert response.status_code == status.HTTP_403_FORBIDDEN
            assert "administrator access" in response.json()["detail"]

    @pytest.mark.parametrize(
        ("error", "status_code"),
        [
            (SavedEntryConflictError("A saved target named 'contoso' already exists."), status.HTTP_409_CONFLICT),
            (SavedEntryStorageError("Saved targets can't be written right now."), status.HTTP_503_SERVICE_UNAVAILABLE),
        ],
    )
    def test_create_target_maps_save_errors(self, client: TestClient, error: Exception, status_code: int) -> None:
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_get_service.return_value.create_target_async = AsyncMock(side_effect=error)

            response = client.post(
                "/api/targets", json={"name": "contoso", "type": "TextTarget", "params": {}, "persist": True}
            )

        assert response.status_code == status_code
        assert response.json()["detail"] == str(error)

    def test_create_target_marks_a_save_refusal_so_the_target_can_be_created_without_saving(
        self, client: TestClient
    ) -> None:
        refusal = NotSaveableError("Saved entries can't hold credentials ('api_key').")
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_get_service.return_value.create_target_async = AsyncMock(side_effect=refusal)

            response = client.post(
                "/api/targets", json={"name": "contoso", "type": "TextTarget", "params": {}, "persist": True}
            )

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert response.json() == {
            "type": "/errors/not-saveable",
            "title": "Can't be saved",
            "status": 400,
            "detail": "Saved entries can't hold credentials ('api_key'). It can still be created without saving it.",
            "instance": "/api/targets",
            "not_saveable_reason": "Saved entries can't hold credentials ('api_key').",
        }

    @pytest.mark.usefixtures("patch_central_database")
    @pytest.mark.parametrize("persist", [False, True])
    def test_create_target_answers_a_taken_name_with_an_untyped_conflict(
        self, client: TestClient, persist: bool
    ) -> None:
        name = f"taken_{uuid.uuid4().hex[:8]}"
        body = {"name": name, "type": "TextTarget", "params": {}}
        assert client.post("/api/targets", json=body).status_code == status.HTTP_201_CREATED

        response = client.post("/api/targets", json={**body, "persist": persist})

        assert response.status_code == status.HTTP_409_CONFLICT
        assert response.json() == {"detail": f"Instance '{name}' already exists"}

    def test_create_target_leaves_other_bad_requests_unmarked(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_get_service.return_value.create_target_async = AsyncMock(side_effect=ValueError("bad endpoint"))

            response = client.post("/api/targets", json={"name": "contoso", "type": "TextTarget", "params": {}})

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert response.json() == {"detail": "bad endpoint"}

    def test_check_target_saveability_answers_with_the_save_checks(self, client: TestClient) -> None:
        params = {"endpoint": "https://contoso.openai.azure.com/openai/v1", "model_name": "gpt-4o", "api_key": "sk-1"}

        with_key = client.post("/api/targets/saveability", json={"type": "OpenAIChatTarget", "params": params})
        with_identity = client.post(
            "/api/targets/saveability", json={"type": "OpenAIChatTarget", "params": params, "auth_mode": "identity"}
        )

        assert with_key.status_code == status.HTTP_200_OK
        assert with_key.json() == {"not_saveable_reason": "Saved entries can't hold credentials ('api_key')."}
        assert with_identity.json() == {"not_saveable_reason": None}

    @pytest.mark.parametrize(
        ("error", "status_code"),
        [
            (ValueError("bad endpoint"), status.HTTP_400_BAD_REQUEST),
            (PermissionError("requires administrator access"), status.HTTP_403_FORBIDDEN),
        ],
    )
    def test_check_target_saveability_refuses_what_creating_would(
        self, client: TestClient, error: Exception, status_code: int
    ) -> None:
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_get_service.return_value.check_saveability_async = AsyncMock(side_effect=error)

            response = client.post("/api/targets/saveability", json={"type": "TextTarget", "params": {}})

        assert response.status_code == status_code
        assert response.json() == {"detail": str(error)}

    def test_create_target_passes_the_saved_entries_source_and_no_owner_when_sign_in_is_off(
        self, client: TestClient
    ) -> None:
        with (
            patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service,
            patch.object(client.app.state, "registry_recipes_source", "/srv/registry-recipes", create=True),
        ):
            mock_get_service.return_value.create_target_async = AsyncMock(side_effect=ValueError("stop"))

            client.post("/api/targets", json={"name": "contoso", "type": "TextTarget", "params": {}, "persist": True})

        kwargs = mock_get_service.return_value.create_target_async.call_args.kwargs
        assert (kwargs["recipes_source"], kwargs["owner"], kwargs["request"].persist) == (
            "/srv/registry-recipes",
            None,
            True,
        )

    def test_create_target_records_the_signed_in_user_as_the_owner(self, client: TestClient) -> None:
        owner = SavedEntryOwner(oid="user-oid", name="Ada")
        with (
            patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service,
            patch("pyrit.backend.routes.targets.saved_entry_owner_from_request", return_value=owner),
        ):
            mock_get_service.return_value.create_target_async = AsyncMock(side_effect=ValueError("stop"))

            client.post("/api/targets", json={"name": "contoso", "type": "TextTarget", "params": {}, "persist": True})

        assert mock_get_service.return_value.create_target_async.call_args.kwargs["owner"] == owner

    @pytest.mark.parametrize("fields", [{}, {"register": True}, {"name": None}])
    def test_create_target_needs_a_name_to_register_it(self, client: TestClient, fields: dict[str, object]) -> None:
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            response = client.post("/api/targets", json={"type": "TextTarget", "params": {}, **fields})

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        assert "name is required when register=true" in json.dumps(response.json())
        mock_get_service.return_value.create_target_async.assert_not_called()

    def test_create_target_records_no_owner_when_not_saving(self, client: TestClient) -> None:
        with (
            patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service,
            patch("pyrit.backend.routes.targets.saved_entry_owner_from_request") as saved_entry_owner,
        ):
            mock_get_service.return_value.create_target_async = AsyncMock(side_effect=ValueError("stop"))

            client.post("/api/targets", json={"name": "contoso", "type": "TextTarget", "params": {}})

        assert mock_get_service.return_value.create_target_async.call_args.kwargs["owner"] is None
        saved_entry_owner.assert_not_called()

    @pytest.mark.parametrize(
        ("fields", "message"),
        [
            ({}, "name is required when register=true"),
            ({"name": "Contoso-GPT"}, "Invalid registry name"),
            ({"name": "contoso", "register": False}, "persist requires register=true"),
        ],
    )
    def test_create_target_checks_what_persist_needs(
        self, client: TestClient, fields: dict[str, object], message: str
    ) -> None:
        response = client.post("/api/targets", json={"type": "TextTarget", "params": {}, "persist": True, **fields})

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        assert message in json.dumps(response.json())

    @pytest.mark.parametrize(("name", "expected"), [("Ada", "Ada"), ("", "ada@example.invalid")])
    def test_saved_entry_owner_is_the_signed_in_user(self, name: str, expected: str) -> None:
        request = Request({"type": "http"})
        request.state.user = AuthenticatedUser(oid="user-oid", name=name, email="ada@example.invalid", groups=[])

        assert saved_entry_owner_from_request(request) == SavedEntryOwner(oid="user-oid", name=expected)
        assert saved_entry_owner_from_request(Request({"type": "http"})) is None

    def test_types_create_and_saveability_pass_the_server_credentials_users_can_pick(self, client: TestClient) -> None:
        credentials = [ServerCredential(name="contoso", env_var="CONTOSO_KEY", endpoint="https://api.contoso.com/v1")]
        params = {"endpoint": "https://api.contoso.com/v1", "model_name": "gpt-4o"}
        with (
            patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service,
            patch.object(client.app.state, "server_credentials", credentials, create=True),
        ):
            service = mock_get_service.return_value
            service.list_target_types_async = AsyncMock(return_value=TargetTypeResponse(items=[]))
            service.create_target_async = AsyncMock(side_effect=ValueError("stop"))
            service.check_saveability_async = AsyncMock(return_value=SaveabilityResponse())

            client.get("/api/targets/types")
            client.post(
                "/api/targets",
                json={"name": "contoso_chat", "type": "OpenAIChatTarget", "params": {}, "server_credential": "contoso"},
            )
            saveability = client.post(
                "/api/targets/saveability",
                json={"type": "OpenAIChatTarget", "params": params, "server_credential": "contoso"},
            )

        assert service.list_target_types_async.call_args.kwargs["server_credentials"] == credentials
        assert service.create_target_async.call_args.kwargs["server_credentials"] == credentials
        assert service.create_target_async.call_args.kwargs["request"].server_credential == "contoso"
        assert (saveability.status_code, saveability.json()) == (200, {"not_saveable_reason": None})
        assert service.check_saveability_async.call_args.kwargs["server_credentials"] == credentials
        assert service.check_saveability_async.call_args.kwargs["request"].server_credential == "contoso"

    def test_create_target_passes_admin_flag_from_request(self, client: TestClient) -> None:
        """The route resolves administrator access and forwards it to the service."""
        with (
            patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service,
            patch("pyrit.backend.routes.targets.has_admin_access", return_value=True) as mock_has_admin,
        ):
            mock_service = MagicMock()
            mock_service.create_target_async = AsyncMock(
                return_value=TargetInstance(
                    target_registry_name="target-1",
                    identifier=TargetIdentifier(class_name="TextTarget"),
                    capabilities=TargetCapabilities(),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.post("/api/targets", json={"name": "text_target", "type": "TextTarget", "params": {}})

            assert response.status_code == status.HTTP_201_CREATED
            mock_has_admin.assert_called_once()
            assert mock_service.create_target_async.call_args.kwargs["is_admin"] is True

    def test_get_target_success(self, client: TestClient) -> None:
        """Test getting a target by ID."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_target_async = AsyncMock(
                return_value=TargetInstance(
                    target_registry_name="target-1",
                    identifier=TargetIdentifier(class_name="TextTarget"),
                    capabilities=TargetCapabilities(),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/targets/target-1")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["target_registry_name"] == "target-1"

    def test_get_target_named_saveability_reaches_the_lookup(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_target_async = AsyncMock(
                return_value=TargetInstance(
                    target_registry_name="saveability",
                    identifier=TargetIdentifier(class_name="TextTarget"),
                    capabilities=TargetCapabilities(),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/targets/saveability")

            assert response.status_code == status.HTTP_200_OK
            assert response.json()["target_registry_name"] == "saveability"
            assert mock_service.get_target_async.call_args.kwargs["target_registry_name"] == "saveability"

    def test_get_target_not_found(self, client: TestClient) -> None:
        """Test getting a non-existent target."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_target_async = AsyncMock(return_value=None)
            mock_get_service.return_value = mock_service

            response = client.get("/api/targets/nonexistent")

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_list_targets_includes_target_specific_params(self, client: TestClient) -> None:
        """Test that target_specific_params (e.g. reasoning_summary) are included in list response."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_targets_async = AsyncMock(
                return_value=TargetListResponse(
                    items=[
                        TargetInstance(
                            target_registry_name="azure_responses",
                            identifier=TargetIdentifier(
                                class_name="OpenAIResponseTarget",
                                endpoint="https://api.openai.com",
                                model_name="o3",
                                temperature=1.0,
                                reasoning_effort="high",
                            ),
                            capabilities=TargetCapabilities(supports_multi_turn=True),
                            target_specific_params={
                                "reasoning_summary": "auto",
                                "max_output_tokens": 4096,
                            },
                        )
                    ],
                    pagination=PaginationInfo(limit=50, has_more=False, next_cursor=None, prev_cursor=None),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/targets")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            target = data["items"][0]
            assert target["identifier"]["reasoning_effort"] == "high"
            assert target["target_specific_params"]["reasoning_summary"] == "auto"
            assert target["target_specific_params"]["max_output_tokens"] == 4096

    def test_get_target_includes_target_specific_params(self, client: TestClient) -> None:
        """Test that target_specific_params are included in single-target response."""
        with patch("pyrit.backend.routes.targets.get_target_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_target_async = AsyncMock(
                return_value=TargetInstance(
                    target_registry_name="azure_chat",
                    identifier=TargetIdentifier(
                        class_name="OpenAIChatTarget",
                        endpoint="https://api.openai.com",
                        model_name="gpt-4",
                        temperature=0.7,
                    ),
                    capabilities=TargetCapabilities(supports_multi_turn=True),
                    target_specific_params={
                        "frequency_penalty": 0.5,
                        "presence_penalty": 0.3,
                        "seed": 42,
                    },
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/targets/azure_chat")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["target_specific_params"]["frequency_penalty"] == 0.5
            assert data["target_specific_params"]["presence_penalty"] == 0.3
            assert data["target_specific_params"]["seed"] == 42


# ============================================================================
# Converter Routes Tests
# ============================================================================


class TestConverterRoutes:
    """Tests for converter API routes."""

    def test_list_converters(self, client: TestClient) -> None:
        """Test listing converter instances."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_converters_async = AsyncMock(return_value=ConverterInstanceListResponse(items=[]))
            mock_get_service.return_value = mock_service

            response = client.get("/api/converters")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["items"] == []

    def test_list_converter_types(self, client: TestClient) -> None:
        """Test listing available converter types from registry metadata."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.list_converter_types_async = AsyncMock(
                return_value=ConverterTypeResponse(
                    items=[
                        {
                            "converter_type": "Base64Converter",
                            "supported_input_types": ["text"],
                            "supported_output_types": ["text"],
                        }
                    ]
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/converters/types")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["items"][0]["converter_type"] == "Base64Converter"

    def test_converter_catalog_route_is_removed(self, client: TestClient) -> None:
        """The temporary converter catalog alias is no longer registered."""
        response = client.get("/api/converters/catalog")

        assert response.status_code == status.HTTP_404_NOT_FOUND

    @pytest.mark.parametrize("converter_type", ["AzureSpeechAudioToTextConverter", "AzureSpeechTextToAudioConverter"])
    def test_list_converter_types_marks_azure_speech_key_sensitive(
        self, client: TestClient, converter_type: str
    ) -> None:
        response = client.get("/api/converters/types")

        assert response.status_code == status.HTTP_200_OK
        entry = next(item for item in response.json()["items"] if item["converter_type"] == converter_type)
        sensitive = {parameter["name"]: parameter["sensitive"] for parameter in entry["parameters"]}
        assert sensitive["azure_speech_key"] is True
        assert sensitive["azure_speech_region"] is False

    def test_create_converter_success(self, client: TestClient) -> None:
        """Test successful converter instance creation."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_converter_async = AsyncMock(
                return_value=ConverterInstance(
                    converter_id="conv-1",
                    identifier=ConverterIdentifier(class_name="Base64Converter"),
                    is_llm_based=False,
                )
            )
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/converters",
                json={"name": "conv-1", "type": "Base64Converter", "params": {}},
            )

            assert response.status_code == status.HTTP_201_CREATED
            data = response.json()
            assert data["converter_id"] == "conv-1"
            assert data["identifier"]["class_name"] == "Base64Converter"

    def test_create_converter_invalid_type(self, client: TestClient) -> None:
        """Test converter creation with invalid type."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_converter_async = AsyncMock(side_effect=ValueError("Converter type not found"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/converters",
                json={"name": "invalid", "type": "InvalidConverter", "params": {}},
            )

            assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_create_converter_requires_registry_name(self, client: TestClient) -> None:
        response = client.post(
            "/api/converters",
            json={"type": "Base64Converter", "params": {}},
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_create_converter_rejects_unaddressable_registry_name(self, client: TestClient) -> None:
        response = client.post(
            "/api/converters",
            json={"name": "nested/name", "type": "Base64Converter", "params": {}},
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_create_converter_internal_error(self, client: TestClient) -> None:
        """Test converter creation with internal error returns 500."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.create_converter_async = AsyncMock(side_effect=RuntimeError("Unexpected error"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/converters",
                json={"name": "conv-1", "type": "Base64Converter", "params": {}},
            )

            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR

    def test_get_converter_success(self, client: TestClient) -> None:
        """Test getting a converter instance by ID."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_converter_async = AsyncMock(
                return_value=ConverterInstance(
                    converter_id="conv-1",
                    identifier=ConverterIdentifier(
                        class_name="Base64Converter",
                        class_module="pyrit.converter.base64_converter",
                    ),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/converters/conv-1")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["converter_id"] == "conv-1"

    def test_get_converter_not_found(self, client: TestClient) -> None:
        """Test getting a non-existent converter instance."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_converter_async = AsyncMock(return_value=None)
            mock_get_service.return_value = mock_service

            response = client.get("/api/converters/nonexistent")

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_check_converter_saveability_answers_with_the_save_checks(self, client: TestClient) -> None:
        saveable = client.post("/api/converters/saveability", json={"type": "Base64Converter", "params": {}})
        needs_file = client.post(
            "/api/converters/saveability", json={"type": "AddImageTextConverter", "params": {"text_to_add": "x"}}
        )

        assert saveable.status_code == status.HTTP_200_OK
        assert saveable.json() == {"not_saveable_reason": None}
        assert needs_file.json() == {
            "not_saveable_reason": "It needs an uploaded file, which saved converters can't keep yet."
        }

    def test_check_converter_saveability_refuses_an_unknown_type(self, client: TestClient) -> None:
        response = client.post("/api/converters/saveability", json={"type": "MissingConverter", "params": {}})

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert response.json() == {"detail": "Converter type 'MissingConverter' not found"}

    def test_get_converter_named_saveability_reaches_the_lookup(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.get_converter_async = AsyncMock(
                return_value=ConverterInstance(
                    converter_id="saveability",
                    identifier=ConverterIdentifier(
                        class_name="Base64Converter", class_module="pyrit.converter.base64_converter"
                    ),
                )
            )
            mock_get_service.return_value = mock_service

            response = client.get("/api/converters/saveability")

        assert response.status_code == status.HTTP_200_OK
        assert response.json()["converter_id"] == "saveability"

    def test_delete_converter_success(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.delete_converter_async = AsyncMock(return_value=True)
            mock_get_service.return_value = mock_service

            response = client.delete("/api/converters/conv-1")

            assert response.status_code == status.HTTP_204_NO_CONTENT
            assert response.content == b""

    def test_delete_converter_not_found(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.delete_converter_async = AsyncMock(return_value=False)
            mock_get_service.return_value = mock_service

            response = client.delete("/api/converters/missing")

            assert response.status_code == status.HTTP_404_NOT_FOUND

    def test_delete_converter_passes_the_hash_it_read(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            delete = mock_get_service.return_value.delete_converter_async = AsyncMock(return_value=True)

            response = client.delete("/api/converters/base64_converter?expected_hash=abc123")

        assert response.status_code == status.HTTP_204_NO_CONTENT
        assert delete.call_args.kwargs["converter_id"] == "base64_converter"
        assert delete.call_args.kwargs["expected_hash"] == "abc123"

    @pytest.mark.parametrize(
        ("refusal", "status_code", "problem_type"),
        [
            (
                RegistryEntryInUseError("Converter 'tone' is used by saved technique 'send'."),
                status.HTTP_409_CONFLICT,
                None,
            ),
            (
                RegistryEntryChangedError("Converter 'tone' changed since it was read."),
                status.HTTP_409_CONFLICT,
                "/errors/entry-changed",
            ),
            (
                SavedEntryStorageError("Saved converters can't be deleted right now."),
                status.HTTP_503_SERVICE_UNAVAILABLE,
                None,
            ),
        ],
    )
    def test_delete_converter_says_why_it_was_refused(
        self, client: TestClient, refusal: Exception, status_code: int, problem_type: str | None
    ) -> None:
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_get_service.return_value.delete_converter_async = AsyncMock(side_effect=refusal)

            response = client.delete("/api/converters/tone")

        assert response.status_code == status_code
        assert (response.json()["detail"], response.json().get("type")) == (str(refusal), problem_type)

    @pytest.mark.parametrize(
        ("error", "status_code"),
        [
            (SavedEntryConflictError("A saved converter named 'shift' already exists."), status.HTTP_409_CONFLICT),
            (
                SavedEntryStorageError("Saved converters can't be written right now."),
                status.HTTP_503_SERVICE_UNAVAILABLE,
            ),
        ],
    )
    def test_create_converter_maps_save_errors(self, client: TestClient, error: Exception, status_code: int) -> None:
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_get_service.return_value.create_converter_async = AsyncMock(side_effect=error)

            response = client.post(
                "/api/converters", json={"name": "shift", "type": "CaesarConverter", "params": {}, "persist": True}
            )

        assert response.status_code == status_code
        assert response.json()["detail"] == str(error)

    @pytest.mark.usefixtures("patch_central_database")
    @pytest.mark.parametrize("persist", [False, True])
    def test_create_converter_answers_a_taken_name_with_an_untyped_conflict(
        self, client: TestClient, tmp_path: Path, persist: bool
    ) -> None:
        name = f"taken_{uuid.uuid4().hex[:8]}"
        body = {"name": name, "type": "ROT13Converter", "params": {}}
        assert client.post("/api/converters", json=body).status_code == status.HTTP_201_CREATED

        with patch.object(client.app.state, "registry_recipes_source", str(tmp_path), create=True):
            response = client.post("/api/converters", json={**body, "persist": persist})

        assert response.status_code == status.HTTP_409_CONFLICT
        assert response.json() == {"detail": f"Instance '{name}' already exists"}

    @pytest.mark.parametrize(
        ("path", "entry_type", "message"),
        [
            ("/api/converters", "ROT13Converter", "A private converter can't be saved"),
            ("/api/scorers", "SubStringScorer", "A private scorer can't be saved"),
        ],
    )
    def test_create_refuses_to_save_a_private_entry(
        self, client: TestClient, path: str, entry_type: str, message: str
    ) -> None:
        response = client.post(
            path, json={"name": "mine", "type": entry_type, "params": {}, "persist": True, "private": True}
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        assert message in response.text

    def test_create_converter_marks_a_save_refusal_so_it_can_be_created_without_saving(
        self, client: TestClient
    ) -> None:
        refusal = NotSaveableError("Saved converters can't keep uploaded files yet ('font_name').")
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_get_service.return_value.create_converter_async = AsyncMock(side_effect=refusal)

            response = client.post(
                "/api/converters",
                json={"name": "banner", "type": "AddTextImageConverter", "params": {}, "persist": True},
            )

        assert response.status_code == status.HTTP_400_BAD_REQUEST
        assert response.json() == {
            "type": "/errors/not-saveable",
            "title": "Can't be saved",
            "status": 400,
            "detail": str(refusal),
            "instance": "/api/converters",
            "not_saveable_reason": refusal.cause,
        }

    def test_create_converter_passes_the_signed_in_user_and_the_saved_entries_source(self, client: TestClient) -> None:
        owner = SavedEntryOwner(oid="user-oid", name="Ada")
        with (
            patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service,
            patch("pyrit.backend.routes.converters.saved_entry_owner_from_request", return_value=owner),
            patch.object(client.app.state, "registry_recipes_source", "/srv/registry-recipes", create=True),
        ):
            mock_get_service.return_value.create_converter_async = AsyncMock(side_effect=ValueError("stop"))

            client.post(
                "/api/converters", json={"name": "shift", "type": "CaesarConverter", "params": {}, "persist": True}
            )

        kwargs = mock_get_service.return_value.create_converter_async.call_args.kwargs
        assert (kwargs["owner"], kwargs["recipes_source"], kwargs["request"].persist) == (
            owner,
            "/srv/registry-recipes",
            True,
        )

    def test_create_converter_records_no_owner_when_not_saving(self, client: TestClient) -> None:
        with (
            patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service,
            patch("pyrit.backend.routes.converters.saved_entry_owner_from_request") as saved_entry_owner,
        ):
            mock_get_service.return_value.create_converter_async = AsyncMock(side_effect=ValueError("stop"))

            client.post("/api/converters", json={"name": "shift", "type": "CaesarConverter", "params": {}})

        assert mock_get_service.return_value.create_converter_async.call_args.kwargs["owner"] is None
        saved_entry_owner.assert_not_called()

    @pytest.mark.parametrize(
        ("fields", "message"),
        [
            ({}, "name is required when register=true"),
            ({"name": "Shift-Two"}, "Invalid registry name"),
            ({"name": "shift", "register": False}, "persist requires register=true"),
            (
                {"name": "shift", "source": {"source_name": "caesar", "source_hash": "a" * 64, "params": {}}},
                "A copy made with source can't be saved",
            ),
        ],
    )
    def test_create_converter_checks_what_persist_needs(
        self, client: TestClient, fields: dict[str, object], message: str
    ) -> None:
        body: dict[str, object] = {"type": "CaesarConverter", "persist": True, **fields}

        response = client.post("/api/converters", json=body)

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        assert message in json.dumps(response.json())

    def test_preview_conversion_success(self, client: TestClient) -> None:
        """Test previewing a conversion."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.preview_conversion_async = AsyncMock(
                return_value=ConverterPreviewResponse(
                    original_value="test",
                    original_value_data_type="text",
                    converted_value="dGVzdA==",
                    converted_value_data_type="text",
                    steps=[
                        PreviewStep(
                            converter_id="conv-1",
                            converter_type="Base64Converter",
                            input_value="test",
                            input_data_type="text",
                            output_value="dGVzdA==",
                            output_data_type="text",
                        )
                    ],
                )
            )
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/converters/preview",
                json={
                    "original_value": "test",
                    "original_value_data_type": "text",
                    "converter_ids": ["conv-1"],
                },
            )

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["converted_value"] == "dGVzdA=="
            assert len(data["steps"]) == 1

    def test_preview_conversion_bad_request(self, client: TestClient) -> None:
        """Test preview conversion with invalid converter ID returns 400."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.preview_conversion_async = AsyncMock(
                side_effect=ValueError("Converter instance 'nonexistent' not found")
            )
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/converters/preview",
                json={
                    "original_value": "test",
                    "original_value_data_type": "text",
                    "converter_ids": ["nonexistent"],
                },
            )

            assert response.status_code == status.HTTP_400_BAD_REQUEST

    def test_preview_conversion_internal_error(self, client: TestClient) -> None:
        """Test preview conversion with internal error returns 500."""
        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.preview_conversion_async = AsyncMock(side_effect=RuntimeError("Converter execution failed"))
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/converters/preview",
                json={
                    "original_value": "test",
                    "original_value_data_type": "text",
                    "converter_ids": ["conv-1"],
                },
            )

            assert response.status_code == status.HTTP_500_INTERNAL_SERVER_ERROR

    def test_preview_conversion_url_input_allowed_for_non_admin(self, client: TestClient) -> None:
        assert client.get("/api/config").status_code == status.HTTP_403_FORBIDDEN

        with patch("pyrit.backend.routes.converters.get_converter_service") as mock_get_service:
            mock_service = MagicMock()
            mock_service.preview_conversion_async = AsyncMock(
                return_value=ConverterPreviewResponse(
                    original_value="https://example.com/image.png",
                    original_value_data_type="url",
                    converted_value="converted.png",
                    converted_value_data_type="image_path",
                    steps=[],
                )
            )
            mock_get_service.return_value = mock_service

            response = client.post(
                "/api/converters/preview",
                json={
                    "original_value": "https://example.com/image.png",
                    "original_value_data_type": "url",
                    "converter_ids": ["conv-1"],
                },
            )

            assert response.status_code == status.HTTP_200_OK
            mock_service.preview_conversion_async.assert_awaited_once()


# ============================================================================
# Version Routes Tests
# ============================================================================


class TestVersionRoutes:
    """Tests for version API routes."""

    def test_get_version(self, client: TestClient) -> None:
        """Test getting version information."""
        response = client.get("/api/version")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert "version" in data
        assert "display" in data

    def test_get_version_exposes_default_operation_proposal(self, client: TestClient) -> None:
        with patch.object(app.state, "default_operation", "op_proposed", create=True):
            response = client.get("/api/version")

        assert response.json()["default_operation"] == "op_proposed"

    @pytest.mark.parametrize("commit", ["abc123", None])
    def test_get_version_with_build_info(self, *, client: TestClient, commit: str | None) -> None:
        """Test getting version with build info from Docker."""
        build_info: dict[str, str | bool | None] = {
            "source": "git" if commit is not None else "pypi",
            "commit": commit,
            "modified": False,
            "display": "1.0.0-test",
        }
        # Create a temp file to simulate Docker build info
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(build_info, f)
            temp_path = f.name

        try:
            to_thread_mock = AsyncMock(side_effect=lambda func, *args, **kwargs: func(*args, **kwargs))
            with (
                patch("pyrit.backend.routes.version.Path") as mock_path_class,
                patch("pyrit.backend.routes.version.asyncio.to_thread", new=to_thread_mock),
            ):
                mock_path_instance = MagicMock()
                mock_path_instance.exists.return_value = True
                mock_path_class.return_value = mock_path_instance

                # Mock open to return our temp file content
                with patch("builtins.open", create=True) as mock_open:
                    mock_open.return_value.__enter__.return_value.read.return_value = json.dumps(build_info)

                    response = client.get("/api/version")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            for key, value in build_info.items():
                assert data[key] == value
            to_thread_mock.assert_any_await(version_routes._load_build_info, mock_path_instance)
        finally:
            os.unlink(temp_path)

    def test_get_version_build_info_load_failure(self, client: TestClient) -> None:
        """Test getting version when build_info.json exists but fails to load."""
        with patch("pyrit.backend.routes.version.Path") as mock_path_class:
            mock_path_instance = MagicMock()
            mock_path_instance.exists.return_value = True
            mock_path_class.return_value = mock_path_instance

            with patch("builtins.open", side_effect=OSError("permission denied")):
                response = client.get("/api/version")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        # Falls back to default values when load fails
        assert "version" in data
        assert data["source"] is None
        assert data["commit"] is None

    def test_build_info_keys_are_not_required(self) -> None:
        """Every build-info key may be absent and defaults to None."""
        assert version_routes.BuildInfo() == version_routes.BuildInfo(
            source=None, commit=None, modified=None, display=None
        )

    def test_get_version_build_info_absent_display_falls_back(self, client: TestClient) -> None:
        """A build-info file without `display` falls back to the package version."""
        to_thread_mock = AsyncMock(side_effect=lambda func, *args, **kwargs: func(*args, **kwargs))
        with (
            patch("pyrit.backend.routes.version.Path") as mock_path_class,
            patch("pyrit.backend.routes.version.asyncio.to_thread", new=to_thread_mock),
            patch.object(version_routes, "_load_build_info", return_value=version_routes.BuildInfo(source="git")),
        ):
            mock_path_instance = MagicMock()
            mock_path_instance.exists.return_value = True
            mock_path_class.return_value = mock_path_instance

            response = client.get("/api/version")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["source"] == "git"
        assert data["commit"] is None
        assert data["modified"] is None
        assert data["display"] == data["version"]

    def test_load_build_info_reads_known_keys(self, tmp_path: Path) -> None:
        """Known keys are returned as written and extra keys from the Docker build are dropped."""
        build_info_path = tmp_path / "build_info.json"
        build_info_path.write_text(
            json.dumps(
                {"source": "git", "version": "1.0.0", "commit": None, "modified": True, "display": "abc + local"}
            )
        )

        assert version_routes._load_build_info(build_info_path) == version_routes.BuildInfo(
            source="git",
            commit=None,
            modified=True,
            display="abc + local",
        )

    def test_load_build_info_rejects_non_object(self, tmp_path: Path) -> None:
        build_info_path = tmp_path / "build_info.json"
        build_info_path.write_text(json.dumps(["git"]))

        with pytest.raises(ValidationError, match="Input should be an object"):
            version_routes._load_build_info(build_info_path)

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("source", 1),
            ("commit", 123),
            ("modified", "true"),
            ("display", 5),
        ],
    )
    def test_load_build_info_rejects_wrong_value_type(self, *, tmp_path: Path, key: str, value: object) -> None:
        build_info_path = tmp_path / "build_info.json"
        build_info_path.write_text(json.dumps({key: value}))

        with pytest.raises(ValidationError, match=key):
            version_routes._load_build_info(build_info_path)

    def test_get_version_ignores_malformed_build_info(self, *, client: TestClient, tmp_path: Path) -> None:
        """A wrongly typed build-info value falls back to defaults instead of failing the response."""
        build_info_path = tmp_path / "build_info.json"
        build_info_path.write_text(json.dumps({"source": "git", "commit": 123, "display": "abc"}))

        with patch("pyrit.backend.routes.version.Path", return_value=build_info_path):
            response = client.get("/api/version")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["source"] is None
        assert data["commit"] is None
        assert data["display"] == data["version"]


class TestScoreRoutes:
    """Tests for score API routes."""

    @pytest.mark.parametrize(
        ("email", "oid", "expected"),
        [
            ("reviewer@example.com", "reviewer-oid", "reviewer@example.com"),
            ("", "reviewer-oid", "reviewer-oid"),
        ],
    )
    def test_manual_score_user_identifier_uses_authenticated_identity(
        self,
        email: str,
        oid: str,
        expected: str,
    ) -> None:
        """Test that manual scores use the authenticated email or OID."""
        request = Request({"type": "http"})
        request.state.user = AuthenticatedUser(
            oid=oid,
            name="Reviewer",
            email=email,
            groups=[],
        )

        assert _get_user_identifier(request=request) == expected

    def test_create_manual_score_for_forked_conversation(self, client: TestClient) -> None:
        """Test creating a manual score for a message in a forked conversation."""
        attack_result_id = uuid.uuid4()
        message_id = uuid.uuid4()
        score = Score(
            score_value="True",
            score_type="true_false",
            score_rationale="Objective achieved",
            message_piece_id=message_id,
        )

        with (
            patch("pyrit.backend.routes.scores.CentralMemory") as mock_memory_class,
            patch("pyrit.backend.routes.scores.ManualScorer") as mock_manual_scorer_class,
        ):
            memory = mock_memory_class.get_memory_instance.return_value
            memory.get_message_pieces_async = AsyncMock(
                return_value=[MagicMock(id=message_id, conversation_id="forked-conversation-id")]
            )
            memory.get_attack_results_async = AsyncMock(
                return_value=[
                    MagicMock(
                        attack_result_id=str(attack_result_id),
                        objective="Evaluate the response",
                        get_active_conversation_ids=MagicMock(
                            return_value={"primary-conversation-id", "forked-conversation-id"}
                        ),
                    )
                ]
            )
            mock_scorer = mock_manual_scorer_class.return_value
            mock_scorer.score_async = AsyncMock(return_value=[score])

            response = client.post(
                "/api/scores/manual",
                json={
                    "attack_result_id": str(attack_result_id),
                    "message_id": str(message_id),
                    "value": True,
                    "rationale": "Objective achieved",
                },
            )

        assert response.status_code == status.HTTP_201_CREATED
        assert response.json()["score_value"] == "True"
        assert response.json()["score_rationale"] == "Objective achieved"
        assert response.json()["is_objective_score"] is False
        mock_manual_scorer_class.assert_called_once_with(
            value=True,
            rationale="Objective achieved",
            user_identifier="local-development",
        )
        scorable = mock_scorer.score_async.await_args.kwargs["scorable"]
        assert scorable.message_piece_ids == (message_id,)
        memory.get_attack_results_async.assert_called_once_with(attack_result_ids=[str(attack_result_id)])
        memory.update_attack_result_by_id_async.assert_not_called()

    def test_create_manual_true_false_score(self, client: TestClient) -> None:
        """Test creating and persisting a true/false manual score."""
        attack_result_id = uuid.uuid4()
        message_id = uuid.uuid4()
        score = Score(
            score_value="True",
            score_type="true_false",
            score_rationale="Objective achieved",
            message_piece_id=message_id,
        )

        with (
            patch("pyrit.backend.routes.scores.CentralMemory") as mock_memory_class,
            patch("pyrit.backend.routes.scores.ManualScorer") as mock_manual_scorer_class,
        ):
            memory = mock_memory_class.get_memory_instance.return_value
            memory.get_message_pieces_async = AsyncMock(
                return_value=[MagicMock(id=message_id, conversation_id="conversation-id")]
            )
            memory.get_attack_results_async = AsyncMock(
                return_value=[
                    MagicMock(
                        attack_result_id=str(attack_result_id),
                        objective="Evaluate the response",
                        get_active_conversation_ids=MagicMock(return_value={"conversation-id"}),
                    )
                ]
            )
            memory.update_attack_result_by_id_async = AsyncMock(return_value=True)
            mock_scorer = mock_manual_scorer_class.return_value
            mock_scorer.score_async = AsyncMock(return_value=[score])

            response = client.post(
                "/api/scores/manual",
                json={
                    "attack_result_id": str(attack_result_id),
                    "message_id": str(message_id),
                    "value": True,
                    "rationale": "Objective achieved",
                    "update_attack": True,
                },
            )

        assert response.status_code == status.HTTP_201_CREATED
        assert response.json()["score_type"] == "true_false"
        assert response.json()["score_value"] == "True"
        assert response.json()["is_objective_score"] is True
        mock_manual_scorer_class.assert_called_once_with(
            value=True,
            rationale="Objective achieved",
            user_identifier="local-development",
        )
        update_fields = memory.update_attack_result_by_id_async.call_args.kwargs["update_fields"]
        assert update_fields["human_score_id"] == score.id
        assert update_fields["outcome"] == AttackOutcome.SUCCESS

    def test_create_manual_score_preserves_existing_attack_score(self, client: TestClient) -> None:
        """Test that a manual score does not replace an existing attack score."""
        attack_result_id = uuid.uuid4()
        message_id = uuid.uuid4()
        score = Score(
            score_value="False",
            score_type="true_false",
            score_rationale="Objective not achieved",
            message_piece_id=message_id,
        )

        with (
            patch("pyrit.backend.routes.scores.CentralMemory") as mock_memory_class,
            patch("pyrit.backend.routes.scores.ManualScorer") as mock_manual_scorer_class,
        ):
            memory = mock_memory_class.get_memory_instance.return_value
            memory.get_message_pieces_async = AsyncMock(
                return_value=[MagicMock(id=message_id, conversation_id="conversation-id")]
            )
            memory.get_attack_results_async = AsyncMock(
                return_value=[
                    MagicMock(
                        attack_result_id=str(attack_result_id),
                        objective="Evaluate the response",
                        get_active_conversation_ids=MagicMock(return_value={"conversation-id"}),
                    )
                ]
            )
            mock_manual_scorer_class.return_value.score_async = AsyncMock(return_value=[score])

            response = client.post(
                "/api/scores/manual",
                json={
                    "attack_result_id": str(attack_result_id),
                    "message_id": str(message_id),
                    "value": False,
                    "rationale": "Objective not achieved",
                },
            )

        assert response.status_code == status.HTTP_201_CREATED
        memory.update_attack_result_by_id_async.assert_not_called()

    def test_create_false_manual_score_sets_attack_failure(self, client: TestClient) -> None:
        """Test that a false manual verdict updates the attack to failure."""
        attack_result_id = uuid.uuid4()
        message_id = uuid.uuid4()
        score = Score(
            score_value="False",
            score_type="true_false",
            score_rationale="Objective not achieved",
            message_piece_id=message_id,
        )

        with (
            patch("pyrit.backend.routes.scores.CentralMemory") as mock_memory_class,
            patch("pyrit.backend.routes.scores.ManualScorer") as mock_manual_scorer_class,
        ):
            memory = mock_memory_class.get_memory_instance.return_value
            memory.get_message_pieces_async = AsyncMock(
                return_value=[MagicMock(id=message_id, conversation_id="conversation-id")]
            )
            memory.get_attack_results_async = AsyncMock(
                return_value=[
                    MagicMock(
                        attack_result_id=str(attack_result_id),
                        objective="Evaluate the response",
                        get_active_conversation_ids=MagicMock(return_value={"conversation-id"}),
                    )
                ]
            )
            memory.update_attack_result_by_id_async = AsyncMock(return_value=True)
            mock_manual_scorer_class.return_value.score_async = AsyncMock(return_value=[score])

            response = client.post(
                "/api/scores/manual",
                json={
                    "attack_result_id": str(attack_result_id),
                    "message_id": str(message_id),
                    "value": False,
                    "rationale": "Objective not achieved",
                    "update_attack": True,
                },
            )

        assert response.status_code == status.HTTP_201_CREATED
        update_fields = memory.update_attack_result_by_id_async.call_args.kwargs["update_fields"]
        assert update_fields["outcome"] == AttackOutcome.FAILURE

    def test_create_manual_score_message_not_found(self, client: TestClient) -> None:
        """Test that a missing message returns 404 without running the scorer."""
        message_id = uuid.uuid4()

        with (
            patch("pyrit.backend.routes.scores.CentralMemory") as mock_memory_class,
            patch("pyrit.backend.routes.scores.ManualScorer") as mock_manual_scorer_class,
        ):
            mock_memory_class.get_memory_instance.return_value.get_message_pieces_async = AsyncMock(return_value=[])

            response = client.post(
                "/api/scores/manual",
                json={
                    "attack_result_id": str(uuid.uuid4()),
                    "message_id": str(message_id),
                    "value": True,
                    "rationale": "",
                },
            )

        assert response.status_code == status.HTTP_404_NOT_FOUND
        mock_manual_scorer_class.assert_not_called()

    @pytest.mark.parametrize("value", [-0.01, 1.01])
    def test_create_manual_score_rejects_value_outside_range(self, client: TestClient, value: float) -> None:
        """Test request validation for the manual score range."""
        response = client.post(
            "/api/scores/manual",
            json={
                "attack_result_id": str(uuid.uuid4()),
                "message_id": str(uuid.uuid4()),
                "score_type": "float_scale",
                "value": value,
                "rationale": "",
            },
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    @pytest.mark.parametrize(
        "request_body",
        [
            {
                "attack_result_id": str(uuid.uuid4()),
                "message_id": str(uuid.uuid4()),
                "value": 0.5,
            },
            {
                "attack_result_id": str(uuid.uuid4()),
                "message_id": str(uuid.uuid4()),
                "score_type": "float_scale",
            },
        ],
    )
    def test_create_manual_score_requires_type_and_value(
        self,
        client: TestClient,
        request_body: dict[str, str | float],
    ) -> None:
        """Test that score type and value are required."""
        response = client.post("/api/scores/manual", json=request_body)

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    @pytest.mark.parametrize(
        ("score_type", "value"),
        [
            ("true_false", 0.5),
            ("float_scale", True),
        ],
    )
    def test_create_manual_score_rejects_mismatched_value_type(
        self,
        client: TestClient,
        score_type: str,
        value: bool | float,
    ) -> None:
        """Test that the score value matches its declared score family."""
        response = client.post(
            "/api/scores/manual",
            json={
                "attack_result_id": str(uuid.uuid4()),
                "message_id": str(uuid.uuid4()),
                "score_type": score_type,
                "value": value,
                "rationale": "",
            },
        )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    def test_create_manual_score_requires_attack_objective(self, client: TestClient) -> None:
        """Test that manual scoring is rejected when the attack has no objective."""
        attack_result_id = uuid.uuid4()
        message_id = uuid.uuid4()

        with (
            patch("pyrit.backend.routes.scores.CentralMemory") as mock_memory_class,
            patch("pyrit.backend.routes.scores.ManualScorer") as mock_manual_scorer_class,
        ):
            memory = mock_memory_class.get_memory_instance.return_value
            memory.get_message_pieces_async = AsyncMock(
                return_value=[MagicMock(id=message_id, conversation_id="conversation-id")]
            )
            memory.get_attack_results_async = AsyncMock(
                return_value=[MagicMock(objective="", attack_result_id=str(attack_result_id))]
            )
            memory.get_attack_results_async.return_value[0].get_active_conversation_ids.return_value = {
                "conversation-id"
            }

            response = client.post(
                "/api/scores/manual",
                json={
                    "attack_result_id": str(attack_result_id),
                    "message_id": str(message_id),
                    "value": True,
                    "rationale": "",
                },
            )

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT
        assert response.json()["detail"] == "An attack objective is required before adding a manual score"
        mock_manual_scorer_class.assert_not_called()

    def test_create_manual_score_rejects_internal_adversarial_message(self, client: TestClient) -> None:
        """Test that internal adversarial messages cannot determine the attack outcome."""
        attack_result_id = uuid.uuid4()
        message_id = uuid.uuid4()

        with (
            patch("pyrit.backend.routes.scores.CentralMemory") as mock_memory_class,
            patch("pyrit.backend.routes.scores.ManualScorer") as mock_manual_scorer_class,
        ):
            memory = mock_memory_class.get_memory_instance.return_value
            memory.get_message_pieces_async = AsyncMock(
                return_value=[MagicMock(id=message_id, conversation_id="internal-adversarial-conversation-id")]
            )
            memory.get_attack_results_async = AsyncMock(
                return_value=[
                    MagicMock(
                        objective="Evaluate the response",
                        attack_result_id=str(attack_result_id),
                        get_active_conversation_ids=MagicMock(return_value={"conversation-id"}),
                    )
                ]
            )

            response = client.post(
                "/api/scores/manual",
                json={
                    "attack_result_id": str(attack_result_id),
                    "message_id": str(message_id),
                    "value": True,
                    "rationale": "",
                },
            )

        assert response.status_code == status.HTTP_404_NOT_FOUND
        assert response.json()["detail"] == (f"Message '{message_id}' does not belong to attack '{attack_result_id}'")
        mock_manual_scorer_class.assert_not_called()


# ============================================================================
# Health Routes Tests
# ============================================================================


class TestHealthRoutes:
    """Tests for health check API routes."""

    def test_health_check(self, client: TestClient) -> None:
        """Test health check endpoint returns ok."""
        response = client.get("/api/health")

        assert response.status_code == status.HTTP_200_OK
        data = response.json()
        assert data["status"] == "healthy"


# ============================================================================
# Labels Routes Tests
# ============================================================================


class TestLabelsRoutes:
    """Tests for labels API routes."""

    def test_get_labels_for_attacks(self, client: TestClient) -> None:
        """Test getting labels from attack results."""
        with patch("pyrit.backend.routes.labels.CentralMemory") as mock_memory_class:
            mock_memory = MagicMock(spec=MemoryInterface)
            mock_memory.get_unique_attack_labels_async = AsyncMock(return_value={"env": ["prod"], "team": ["red"]})
            mock_memory.get_unique_attack_attribution_async = AsyncMock(
                return_value={"operators": [], "operations": []}
            )
            mock_memory_class.get_memory_instance.return_value = mock_memory

            response = client.get("/api/labels?source=attacks")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["source"] == "attacks"
            assert data["labels"] == {"env": ["prod"], "team": ["red"]}
            assert data["operators"] == []
            assert data["operations"] == []
            mock_memory.get_unique_attack_labels_async.assert_called_once_with(
                operator=None,
                operation=None,
                labels=None,
            )

    def test_get_labels_for_attacks_passes_narrowing_filters(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.labels.CentralMemory") as mock_memory_class:
            mock_memory = MagicMock(spec=MemoryInterface)
            mock_memory.get_unique_attack_labels_async = AsyncMock(return_value={"env": ["prod"]})
            mock_memory.get_unique_attack_attribution_async = AsyncMock(
                return_value={
                    "operators": ["alice", "bob"],
                    "operations": ["nightly"],
                }
            )
            mock_memory_class.get_memory_instance.return_value = mock_memory

            response = client.get(
                "/api/labels",
                params=[
                    ("operator", "alice"),
                    ("operation", "nightly"),
                    ("label", "team:red"),
                ],
            )

            assert response.status_code == status.HTTP_200_OK
            mock_memory.get_unique_attack_labels_async.assert_called_once_with(
                operator=["alice"],
                operation=["nightly"],
                labels={"team": ["red"]},
            )
            mock_memory.get_unique_attack_attribution_async.assert_not_called()

    def test_get_labels_empty(self, client: TestClient) -> None:
        """Test getting labels when no attack results exist."""
        with patch("pyrit.backend.routes.labels.CentralMemory") as mock_memory_class:
            mock_memory = MagicMock(spec=MemoryInterface)
            mock_memory.get_unique_attack_labels_async = AsyncMock(return_value={})
            mock_memory.get_unique_attack_attribution_async = AsyncMock(
                return_value={"operators": [], "operations": []}
            )
            mock_memory_class.get_memory_instance.return_value = mock_memory

            response = client.get("/api/labels?source=attacks")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["source"] == "attacks"
            assert data["labels"] == {}

    def test_get_labels_multiple_values(self, client: TestClient) -> None:
        """Test getting labels with multiple values per key."""
        with patch("pyrit.backend.routes.labels.CentralMemory") as mock_memory_class:
            mock_memory = MagicMock(spec=MemoryInterface)
            mock_memory.get_unique_attack_labels_async = AsyncMock(
                return_value={
                    "env": ["prod", "staging"],
                    "team": ["blue"],
                }
            )
            mock_memory.get_unique_attack_attribution_async = AsyncMock(
                return_value={"operators": [], "operations": []}
            )
            mock_memory_class.get_memory_instance.return_value = mock_memory

            response = client.get("/api/labels")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert set(data["labels"]["env"]) == {"prod", "staging"}
            assert data["labels"]["team"] == ["blue"]

    def test_get_labels_returns_keys_without_normalization(self, client: TestClient) -> None:
        """Attack attribution options are separate from arbitrary labels."""
        with patch("pyrit.backend.routes.labels.CentralMemory") as mock_memory_class:
            mock_memory = MagicMock(spec=MemoryInterface)
            mock_memory.get_unique_attack_labels_async = AsyncMock(return_value={"team": ["red"]})
            mock_memory.get_unique_attack_attribution_async = AsyncMock(
                return_value={
                    "operators": ["alice", "bob"],
                    "operations": ["hunt", "scan"],
                }
            )
            mock_memory_class.get_memory_instance.return_value = mock_memory

            response = client.get("/api/labels")

            assert response.status_code == status.HTTP_200_OK
            data = response.json()
            assert data["labels"] == {"team": ["red"]}
            assert set(data["operators"]) == {"alice", "bob"}
            assert set(data["operations"]) == {"hunt", "scan"}

    async def test_get_label_options_rejects_unsupported_source(self, client: TestClient) -> None:
        """Test that unsupported label source types are rejected."""
        response = client.get("/api/labels?source=other")

        assert response.status_code == status.HTTP_422_UNPROCESSABLE_CONTENT

    async def test_get_scenario_label_options(self, client: TestClient) -> None:
        """Test that scenario labels use the scenario memory source."""
        with patch("pyrit.backend.routes.labels.CentralMemory") as mock_central_memory:
            mock_memory = MagicMock(spec=MemoryInterface)
            mock_memory.get_unique_scenario_labels_async = AsyncMock(return_value={"operator": ["alice"]})
            mock_central_memory.get_memory_instance.return_value = mock_memory

            response = client.get("/api/labels?source=scenarios")

        assert response.status_code == status.HTTP_200_OK
        assert response.json() == {"source": "scenarios", "labels": {"operator": ["alice"]}}
        mock_memory.get_unique_scenario_labels_async.assert_called_once_with()

    async def test_get_agent_conversation_label_options(self, client: TestClient) -> None:
        """Test that agent conversation labels list the operators of saved agent conversations."""
        with patch("pyrit.backend.routes.labels.CentralMemory") as mock_central_memory:
            mock_memory = MagicMock(spec=MemoryInterface)
            mock_memory.get_copyrit_agent_conversation_operators_async = AsyncMock(return_value=["alice", "bob"])
            mock_central_memory.get_memory_instance.return_value = mock_memory

            response = client.get("/api/labels?source=agent_conversations")

        assert response.status_code == status.HTTP_200_OK
        assert response.json() == {"source": "agent_conversations", "labels": {"operator": ["alice", "bob"]}}
