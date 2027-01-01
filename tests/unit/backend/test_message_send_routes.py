# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Asynchronous submission and read-only status contracts."""

from collections.abc import Iterator
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from pyrit.backend.main import app
from pyrit.backend.models.common import MAX_IDENTIFIER_LENGTH
from pyrit.backend.models.message_sends import MessageSendStatus
from pyrit.backend.services import AttackService
from pyrit.backend.services.manual_send_scheduler import ManualSendConflictError, ManualSendQueueFullError
from pyrit.backend.services.media_persistence import InvalidMediaValueError
from pyrit.backend.services.message_send_service import MessageSendNotFoundError, MessageSendService
from pyrit.memory.memory_interface import AttackStateConflictError


@pytest.fixture
def sender() -> MagicMock:
    service = MagicMock(spec=MessageSendService)
    progress = MessageSendStatus(send_id="send", attack_result_id="attack", conversation_id="conversation")
    service.submit_async.return_value = progress
    service.get_status_async.return_value = progress
    return service


@pytest.fixture
def client(*, sender: MagicMock, compatibility_headers: dict[str, str]) -> Iterator[TestClient]:
    attacks = MagicMock(spec=AttackService)
    attacks.submit_message_send_async = sender.submit_async
    with (
        patch("pyrit.backend.routes.message_sends.get_message_send_service", return_value=sender),
        patch("pyrit.backend.routes.message_sends.get_attack_service", return_value=attacks),
    ):
        yield TestClient(app, headers=compatibility_headers)


@pytest.fixture
def payload() -> dict[str, object]:
    return {
        "pieces": [{"original_value": "one message"}],
        "submission_id": "submission",
        "target_conversation_id": "conversation",
        "target_registry_name": "target",
    }


def test_submission_returns_accepted_handle(
    *, client: TestClient, sender: MagicMock, payload: dict[str, object]
) -> None:
    response = client.post("/api/attacks/attack/message-sends", json=payload)
    assert response.status_code == 202
    assert response.json() == {
        "send_id": "send",
        "attack_result_id": "attack",
        "conversation_id": "conversation",
        "request_turn_number": None,
        "target_invoked": False,
        "state": "queued",
        "error": None,
        "failure_stage": None,
        "scoring_error": None,
        "is_scoring": False,
        "count": 1,
        "conversations": [],
    }
    sender.submit_async.assert_awaited_once()
    admitted = sender.submit_async.call_args.kwargs["request"]
    assert admitted.count == 1
    assert admitted.request_converter_mode == "shared"


@pytest.mark.parametrize("count", [1, 2, 10])
@pytest.mark.parametrize("mode", ["shared", "per_branch"])
def test_repeat_options_are_admitted(
    *, client: TestClient, sender: MagicMock, payload: dict[str, object], count: int, mode: str
) -> None:
    response = client.post(
        "/api/attacks/attack/message-sends", json={**payload, "count": count, "request_converter_mode": mode}
    )
    assert response.status_code == 202
    admitted = sender.submit_async.call_args.kwargs["request"]
    assert admitted.count == count
    assert admitted.request_converter_mode == mode


@pytest.mark.parametrize(
    ("override", "value"),
    [
        *[("count", value) for value in [0, -1, 11, True, 1.5, "2", None]],
        ("request_converter_mode", "unknown"),
        ("request_converter_configurations", []),
        ("unrecognized_option", True),
        ("submission_id", ""),
        ("submission_id", " "),
        ("submission_id", "s" * 129),
        ("target_registry_name", ""),
        ("target_conversation_id", " "),
        ("pieces", []),
        ("send", False),
    ],
)
def test_invalid_fields_are_not_admitted(
    *, client: TestClient, sender: MagicMock, payload: dict[str, object], override: str, value: object
) -> None:
    payload[override] = value
    assert client.post("/api/attacks/attack/message-sends", json=payload).status_code == 422
    sender.submit_async.assert_not_awaited()


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ValueError("Attack not found"), 404),
        (ValueError("The destination attack does not exist"), 404),
        (LookupError("The destination attack does not exist"), 404),
        (ValueError("Target mismatch"), 400),
        (InvalidMediaValueError("Invalid image_path value: expected base64 data"), 400),
        (ManualSendConflictError("Conversation busy"), 409),
        (AttackStateConflictError("History changed"), 409),
        (ManualSendQueueFullError("Queue full"), 429),
        (PermissionError("Automated results are read-only. Choose Continue manually."), 403),
        (RuntimeError("sensitive failure"), 500),
    ],
)
def test_admission_errors(
    *, client: TestClient, sender: MagicMock, payload: dict[str, object], error: Exception, status: int
) -> None:
    sender.submit_async.side_effect = error
    response = client.post("/api/attacks/attack/message-sends", json=payload)
    assert response.status_code == status
    assert "sensitive failure" not in response.text
    if status != 500:
        assert response.json()["detail"] == str(error)


@pytest.mark.parametrize("wait_ms", [0, 1000])
@pytest.mark.parametrize("target_invoked", [False, True])
def test_status_read_does_not_submit(
    *, client: TestClient, sender: MagicMock, wait_ms: int, target_invoked: bool
) -> None:
    sender.get_status_async.return_value.target_invoked = target_invoked
    response = client.get(f"/api/attacks/attack/message-sends/send?wait_ms={wait_ms}")
    assert response.status_code == 200
    assert response.json()["target_invoked"] is target_invoked
    sender.get_status_async.assert_awaited_once_with(attack_result_id="attack", send_id="send", wait_ms=wait_ms)
    sender.submit_async.assert_not_awaited()


@pytest.mark.parametrize("wait_ms", [-1, 1001])
def test_status_wait_is_bounded(*, client: TestClient, sender: MagicMock, wait_ms: int) -> None:
    assert client.get(f"/api/attacks/attack/message-sends/send?wait_ms={wait_ms}").status_code == 422
    sender.get_status_async.assert_not_awaited()


def test_missing_handle_is_not_recreated(*, client: TestClient, sender: MagicMock) -> None:
    sender.get_status_async.side_effect = MessageSendNotFoundError("Status unavailable; do not resend")
    response = client.get("/api/attacks/attack/message-sends/lost")
    assert response.status_code == 404
    assert "do not resend" in response.json()["detail"]
    sender.submit_async.assert_not_awaited()


def test_oversized_identifiers_are_rejected_before_the_services(
    *, client: TestClient, sender: MagicMock, payload: dict[str, object]
) -> None:
    oversized = "a" * (MAX_IDENTIFIER_LENGTH + 1)

    assert client.post(f"/api/attacks/{oversized}/message-sends", json=payload).status_code == 422
    assert client.get(f"/api/attacks/attack/message-sends/{oversized}").status_code == 422
    sender.submit_async.assert_not_awaited()
    sender.get_status_async.assert_not_awaited()
