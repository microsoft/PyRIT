# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Backend target health checks: when registering a target created through the API, and on request."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import openai
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pyrit.auth import caller_principal_scope
from pyrit.backend.mappers import target_object_to_instance
from pyrit.backend.models import CreateTargetRequest
from pyrit.backend.routes.targets import router
from pyrit.backend.services import TargetService
from pyrit.exceptions import TargetUnhealthyError
from pyrit.models import Message, MessagePiece, TargetHealthProblem, TargetHealthStatus
from pyrit.models.catalog import TargetInstance
from pyrit.prompt_target import check_target_health_async
from pyrit.registry import TargetRegistry
from unit.mocks import MockPromptTarget

_REQUEST = httpx.Request("POST", "https://api.example.test/v1/chat/completions")


class _AnsweringTarget(MockPromptTarget):
    """A target that answers, and takes health check test requests."""

    _SUPPORTS_HEALTH_PROBE = True


class _RejectingTarget(_AnsweringTarget):
    """A target whose provider rejects its credentials."""

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.prompt_sent.append(normalized_conversation[-1].get_value())
        raise openai.AuthenticationError("rejected", response=httpx.Response(401, request=_REQUEST), body=None)


class _UnprobedRejectingTarget(_RejectingTarget):
    """A target whose provider rejects its credentials, and whose class isn't sent test requests."""

    _SUPPORTS_HEALTH_PROBE = False


class _RateLimitedTarget(_AnsweringTarget):
    """A target whose provider is rate limiting requests."""

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.prompt_sent.append(normalized_conversation[-1].get_value())
        raise openai.RateLimitError("slow down", response=httpx.Response(429, request=_REQUEST), body=None)


@pytest.fixture
def service(patch_central_database: None) -> Iterator[TargetService]:
    TargetRegistry.reset_registry_singleton()
    service = TargetService()
    for target_class in (_RejectingTarget, _RateLimitedTarget, _AnsweringTarget, MockPromptTarget):
        service._registry.register_class(target_class)
    yield service
    TargetRegistry.reset_registry_singleton()


def _post_target(service: TargetService, *, target_type: str) -> tuple[int, dict[str, Any]]:
    app = FastAPI()
    app.include_router(router, prefix="/api")
    with (
        patch("pyrit.backend.routes.targets.get_target_service", return_value=service),
        patch("pyrit.backend.routes.targets.has_admin_access", return_value=False),
    ):
        response = TestClient(app).post("/api/targets", json={"name": "created", "type": target_type, "params": {}})
    return response.status_code, response.json()


@pytest.mark.usefixtures("target_health_checks_on")
class TestRegistrationHealth:
    @pytest.mark.parametrize("persist", [False, True], ids=["temporary", "saved"])
    async def test_unhealthy_target_is_refused_without_registering_or_saving_it(
        self, service: TargetService, tmp_path: Path, persist: bool
    ) -> None:
        request = CreateTargetRequest(name="rejected", type="_RejectingTarget", persist=persist)

        with pytest.raises(TargetUnhealthyError, match="HTTP 401") as error:
            await service.create_target_async(request=request, recipes_source=str(tmp_path), check_health=True)

        [(_, health)] = error.value.unhealthy_targets
        assert health.problem is TargetHealthProblem.CREDENTIALS_REJECTED
        assert service.get_target_object(target_registry_name="rejected") is None
        assert not (tmp_path / "targets").exists()

    @pytest.mark.parametrize(
        ("target_type", "status"),
        [("_AnsweringTarget", TargetHealthStatus.HEALTHY), ("_RateLimitedTarget", TargetHealthStatus.INCONCLUSIVE)],
    )
    async def test_target_that_isnt_unhealthy_is_registered_with_its_health(
        self, service: TargetService, target_type: str, status: TargetHealthStatus
    ) -> None:
        created = await service.create_target_async(
            request=CreateTargetRequest(name="checked", type=target_type), check_health=True
        )

        assert isinstance(created, TargetInstance)
        assert created.health is not None
        assert created.health.status is status
        assert service.get_target_object(target_registry_name="checked") is not None

    async def test_invalid_request_sends_no_test_request(self, service: TargetService) -> None:
        request = CreateTargetRequest(name="rejected", type="_RejectingTarget", allow_credential_updates=True)

        with (
            patch("pyrit.backend.services.target_service.ensure_targets_healthy_async") as ensure_healthy,
            pytest.raises(ValueError, match="can't update its credentials"),
        ):
            await service.create_target_async(request=request, check_health=True)

        ensure_healthy.assert_not_awaited()

    async def test_target_is_not_checked_unless_asked(self, service: TargetService) -> None:
        created = await service.create_target_async(
            request=CreateTargetRequest(name="restored", type="_AnsweringTarget")
        )

        target = service.get_target_object(target_registry_name="restored")
        assert isinstance(created, TargetInstance)
        assert created.health is None
        assert isinstance(target, _AnsweringTarget)
        assert target.prompt_sent == []

    def test_create_route_refuses_an_unhealthy_target_with_the_reason(self, service: TargetService) -> None:
        status_code, body = _post_target(service, target_type="_RejectingTarget")

        assert status_code == 400
        assert "wasn't created" in body["detail"]
        assert "HTTP 401" in body["detail"]
        assert service.get_target_object(target_registry_name="created") is None

    def test_create_route_reports_the_health_of_a_created_target(self, service: TargetService) -> None:
        status_code, body = _post_target(service, target_type="_AnsweringTarget")

        assert status_code == 201
        assert body["health"]["status"] == "healthy"
        assert service.get_target_object(target_registry_name="created") is not None

    async def test_custom_target_is_sent_no_test_request(self, service: TargetService) -> None:
        created = await service.create_target_async(
            request=CreateTargetRequest(name="custom", type="MockPromptTarget"), check_health=True
        )

        target = service.get_target_object(target_registry_name="custom")
        assert isinstance(created, TargetInstance)
        assert created.health is None
        assert isinstance(target, MockPromptTarget)
        assert target.prompt_sent == []


@pytest.mark.usefixtures("target_health_checks_on")
class TestPrivateTargetHealth:
    async def test_private_target_that_cant_be_used_is_refused(self, service: TargetService) -> None:
        request = CreateTargetRequest(name="mine", type="_RejectingTarget", private=True)

        with caller_principal_scope("alice"):
            with pytest.raises(TargetUnhealthyError, match="HTTP 401"):
                await service.create_target_async(request=request, check_health=True)
            assert service.get_target_object(target_registry_name="mine") is None

    async def test_only_the_owner_can_check_a_private_target(self, service: TargetService) -> None:
        with caller_principal_scope("alice"):
            created = await service.create_target_async(
                request=CreateTargetRequest(name="mine", type="_AnsweringTarget", private=True), check_health=True
            )
            target = service.get_target_object(target_registry_name="mine")

        with caller_principal_scope("bob"):
            checked_by_bob = await service.check_health_async(target_registry_name="mine")
        with caller_principal_scope("alice"):
            checked_by_alice = await service.check_health_async(target_registry_name="mine")

        assert isinstance(created, TargetInstance)
        assert created.private
        assert created.health is not None
        assert created.health.status is TargetHealthStatus.HEALTHY
        assert checked_by_bob is None
        assert checked_by_alice is not None
        assert isinstance(target, _AnsweringTarget)
        assert len(target.prompt_sent) == 2


async def test_registration_sends_no_check_when_checks_are_off(service: TargetService) -> None:
    created = await service.create_target_async(
        request=CreateTargetRequest(name="rejected", type="_RejectingTarget"), check_health=True
    )

    target = service.get_target_object(target_registry_name="rejected")
    assert isinstance(created, TargetInstance)
    assert created.health is None
    assert isinstance(target, _RejectingTarget)
    assert target.prompt_sent == []


async def test_check_health_async_checks_even_when_checks_are_off(service: TargetService) -> None:
    service._registry.instances.register(_RejectingTarget(), name="rejected")

    checked = await service.check_health_async(target_registry_name="rejected")

    assert checked is not None
    assert checked.health is not None
    assert checked.health.status is TargetHealthStatus.UNHEALTHY


async def test_check_health_async_reports_why_a_target_isnt_probed(service: TargetService) -> None:
    service._registry.instances.register(MockPromptTarget(), name="unprobed")

    checked = await service.check_health_async(target_registry_name="unprobed")

    assert checked is not None
    assert checked.health is not None
    assert checked.health.status is TargetHealthStatus.INCONCLUSIVE
    assert "isn't sent test requests" in checked.health.reason


async def test_check_health_async_reports_what_a_request_showed_for_a_target_that_isnt_probed(
    service: TargetService,
) -> None:
    service._registry.instances.register(_UnprobedRejectingTarget(), name="unprobed")
    target = service.get_target_object(target_registry_name="unprobed")
    assert isinstance(target, _UnprobedRejectingTarget)
    with pytest.raises(openai.AuthenticationError):
        await target.send_prompt_async(message=MessagePiece(role="user", original_value="Hello").to_message())

    checked = await service.check_health_async(target_registry_name="unprobed")

    assert checked is not None
    assert checked.health is not None
    assert (checked.health.status, checked.health.problem) == (
        TargetHealthStatus.UNHEALTHY,
        TargetHealthProblem.CREDENTIALS_REJECTED,
    )
    assert target.prompt_sent == ["Hello"]


async def test_check_health_async_returns_none_for_an_unknown_target(service: TargetService) -> None:
    assert await service.check_health_async(target_registry_name="missing") is None


@pytest.mark.parametrize(("name", "status_code"), [("healthy", 200), ("missing", 404)])
def test_check_health_route(service: TargetService, name: str, status_code: int) -> None:
    service._registry.instances.register(_AnsweringTarget(), name="healthy")
    app = FastAPI()
    app.include_router(router, prefix="/api")

    with patch("pyrit.backend.routes.targets.get_target_service", return_value=service):
        response = TestClient(app).post(f"/api/targets/{name}/check-health")

    assert response.status_code == status_code
    if status_code == 200:
        assert response.json()["health"]["status"] == "healthy"


@pytest.mark.usefixtures("patch_central_database")
async def test_mapper_reports_the_latest_health_for_the_current_credentials() -> None:
    target = _RejectingTarget()
    unchecked = target_object_to_instance("rejected", target)

    health = await check_target_health_async(target=target)

    assert unchecked.health is None
    assert target_object_to_instance("rejected", target).health == health
