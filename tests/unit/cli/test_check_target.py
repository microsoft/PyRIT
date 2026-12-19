# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The ``check-target`` verb, which checks through the backend whether a target can be used."""

from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from pyrit.cli import pyrit_scan
from pyrit.cli.api_client import PyRITApiClient
from pyrit.models import (
    TargetCapabilities,
    TargetHealth,
    TargetHealthProblem,
    TargetHealthSource,
    TargetHealthStatus,
    TargetIdentifier,
)
from pyrit.models.catalog import TargetInstance

_OBSERVED_AT = datetime(2026, 12, 18, 9, 0, tzinfo=UTC)
# The local time the CLI shows, so the expected text holds in every time zone.
_CHECKED_AT = _OBSERVED_AT.astimezone().strftime("%Y-%m-%d %H:%M")


def _target(*, health: TargetHealth | None, allow_credential_updates: bool = False) -> TargetInstance:
    return TargetInstance(
        target_registry_name="mine",
        identifier=TargetIdentifier(class_name="OpenAIChatTarget", class_module="pyrit.prompt_target"),
        capabilities=TargetCapabilities(),
        allow_credential_updates=allow_credential_updates,
        health=health,
    )


async def _check_target_async(*, target: TargetInstance | None) -> tuple[int, MagicMock]:
    client = MagicMock(spec=PyRITApiClient)
    client.check_target_health_async = AsyncMock(return_value=target)
    parsed_args = pyrit_scan._build_parser().parse_args(["check-target", "mine"])
    exit_code = await pyrit_scan._dispatch_with_client_async(client=client, parsed_args=parsed_args)
    return exit_code, client


@pytest.mark.parametrize(
    ("status", "exit_code"),
    [(TargetHealthStatus.HEALTHY, 0), (TargetHealthStatus.INCONCLUSIVE, 0), (TargetHealthStatus.UNHEALTHY, 1)],
)
async def test_check_target_prints_the_result_and_fails_only_when_unhealthy(
    status: TargetHealthStatus, exit_code: int, capsys: pytest.CaptureFixture[str]
) -> None:
    health = TargetHealth(status=status, reason="Because.", observed_at=_OBSERVED_AT)

    result, client = await _check_target_async(target=_target(health=health))

    assert result == exit_code
    assert f"Target 'mine' is {status.value} (checked {_CHECKED_AT}). Because." in capsys.readouterr().out
    assert client.check_target_health_async.call_args.kwargs == {"target_registry_name": "mine"}


async def test_check_target_says_how_to_replace_credentials_a_request_showed_were_rejected(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # A target that isn't sent test requests is checked through what its requests showed.
    health = TargetHealth(
        status=TargetHealthStatus.UNHEALTHY,
        problem=TargetHealthProblem.CREDENTIALS_REJECTED,
        reason="The provider rejected the target's credentials: HTTP 401.",
        status_code=401,
        source=TargetHealthSource.REQUEST,
    )

    result, _ = await _check_target_async(target=_target(health=health, allow_credential_updates=True))

    assert result == 1
    assert "Update its credentials with 'pyrit_scan set-target-credential mine'." in capsys.readouterr().out


async def test_check_target_reports_a_missing_target(capsys: pytest.CaptureFixture[str]) -> None:
    result, _ = await _check_target_async(target=None)

    assert result == 1
    assert "Target 'mine' not found" in capsys.readouterr().out


async def _send_through_the_client_async(
    *, operation: Callable[[PyRITApiClient], Awaitable[TargetInstance | None]], status_code: int = 200
) -> tuple[httpx.Request, TargetInstance | None]:
    requests: list[httpx.Request] = []

    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        body = _target(health=TargetHealth(status=TargetHealthStatus.HEALTHY, reason="Answered."))
        return httpx.Response(status_code, json=body.model_dump(mode="json"))

    client = PyRITApiClient(base_url="http://localhost:8000")
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(record), base_url="http://localhost:8000", timeout=60.0
    ) as transport:
        client._client = transport
        target = await operation(client)
    return requests[0], target


def _check(client: PyRITApiClient) -> Awaitable[TargetInstance | None]:
    return client.check_target_health_async(target_registry_name="my/target")


@pytest.mark.parametrize(("status_code", "found"), [(200, True), (404, False)])
async def test_client_posts_to_the_check_health_route(status_code: int, found: bool) -> None:
    request, target = await _send_through_the_client_async(operation=_check, status_code=status_code)

    assert (request.method, request.url.raw_path) == ("POST", b"/api/targets/my%2Ftarget/check-health")
    assert (target is not None) is found


async def test_client_waits_for_a_check_that_outlasts_the_read_timeout() -> None:
    # A target paced to one request a minute waits that minute before its test request, as long as the default
    # read timeout, so the client waits for the server's answer instead.
    request, _ = await _send_through_the_client_async(operation=_check)

    assert request.extensions["timeout"] == {"connect": 10.0, "read": None, "write": 30.0, "pool": 10.0}


async def test_client_keeps_the_read_timeout_for_requests_other_than_the_check() -> None:
    request, _ = await _send_through_the_client_async(
        operation=lambda client: client.get_target_async(target_registry_name="my/target")
    )

    assert request.extensions["timeout"] == {"connect": 60.0, "read": 60.0, "write": 60.0, "pool": 60.0}
