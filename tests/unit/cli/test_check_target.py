# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The ``check-target`` verb, which checks a target with one test request through the backend."""

from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest

from pyrit.cli import pyrit_scan
from pyrit.cli.api_client import PyRITApiClient
from pyrit.models import TargetCapabilities, TargetHealth, TargetHealthStatus, TargetIdentifier
from pyrit.models.catalog import TargetInstance


def _target(*, health: TargetHealth | None) -> TargetInstance:
    return TargetInstance(
        target_registry_name="mine",
        identifier=TargetIdentifier(class_name="OpenAIChatTarget", class_module="pyrit.prompt_target"),
        capabilities=TargetCapabilities(),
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
    result, client = await _check_target_async(target=_target(health=TargetHealth(status=status, reason="Because.")))

    assert result == exit_code
    assert f"Target 'mine' is {status.value}. Because." in capsys.readouterr().out
    assert client.check_target_health_async.call_args.kwargs == {"target_registry_name": "mine"}


async def test_check_target_reports_a_missing_target(capsys: pytest.CaptureFixture[str]) -> None:
    result, _ = await _check_target_async(target=None)

    assert result == 1
    assert "Target 'mine' not found" in capsys.readouterr().out


async def _check_through_the_client_async(*, status_code: int) -> tuple[httpx.Request, TargetInstance | None]:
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
        target = await client.check_target_health_async(target_registry_name="my/target")
    return requests[0], target


@pytest.mark.parametrize(("status_code", "found"), [(200, True), (404, False)])
async def test_client_posts_to_the_check_health_route(status_code: int, found: bool) -> None:
    request, target = await _check_through_the_client_async(status_code=status_code)

    assert (request.method, request.url.raw_path) == ("POST", b"/api/targets/my%2Ftarget/check-health")
    assert (target is not None) is found


async def test_client_waits_for_a_check_that_outlasts_the_read_timeout() -> None:
    # A target paced to one request a minute waits that minute before its test request, as long as the default
    # read timeout, so the client waits for the server's answer instead.
    request, _ = await _check_through_the_client_async(status_code=200)

    assert request.extensions["timeout"] == {"connect": 10.0, "read": None, "write": 30.0, "pool": 10.0}
