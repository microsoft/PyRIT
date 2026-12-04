# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Backend target health checks: on registration through the API, and on request."""

from collections.abc import Iterator
from unittest.mock import patch

import httpx
import openai
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from pyrit.backend.mappers import target_object_to_instance
from pyrit.backend.models import CreateTargetRequest
from pyrit.backend.routes.targets import router
from pyrit.backend.services import TargetService
from pyrit.models import Message, TargetHealthStatus
from pyrit.models.catalog import TargetInstance
from pyrit.prompt_target import check_target_health_async
from pyrit.registry import TargetRegistry
from unit.mocks import MockPromptTarget

_REQUEST = httpx.Request("POST", "https://api.example.test/v1/chat/completions")


class _RejectingTarget(MockPromptTarget):
    """A target whose provider rejects its credentials."""

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        self.prompt_sent.append(normalized_conversation[-1].get_value())
        raise openai.AuthenticationError("rejected", response=httpx.Response(401, request=_REQUEST), body=None)


@pytest.fixture
def service(patch_central_database: None) -> Iterator[TargetService]:
    TargetRegistry.reset_registry_singleton()
    service = TargetService()
    service._registry.register_class(_RejectingTarget)
    service._registry.register_class(MockPromptTarget)
    yield service
    TargetRegistry.reset_registry_singleton()


@pytest.mark.usefixtures("target_health_checks_on")
class TestRegistrationHealth:
    async def test_unhealthy_target_is_registered_with_its_health(self, service: TargetService) -> None:
        created = await service.create_target_async(
            request=CreateTargetRequest(name="rejected", type="_RejectingTarget"), check_health=True
        )

        assert isinstance(created, TargetInstance)
        assert created.health is not None
        assert created.health.status is TargetHealthStatus.UNHEALTHY
        assert created.credentials_rejected is True
        assert service.get_target_object(target_registry_name="rejected") is not None

    async def test_target_is_not_checked_unless_asked(self, service: TargetService) -> None:
        created = await service.create_target_async(
            request=CreateTargetRequest(name="restored", type="MockPromptTarget")
        )

        target = service.get_target_object(target_registry_name="restored")
        assert isinstance(created, TargetInstance)
        assert created.health is None
        assert isinstance(target, MockPromptTarget)
        assert target.prompt_sent == []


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


async def test_check_health_async_returns_none_for_an_unknown_target(service: TargetService) -> None:
    assert await service.check_health_async(target_registry_name="missing") is None


@pytest.mark.parametrize(("name", "status_code"), [("healthy", 200), ("missing", 404)])
def test_check_health_route(service: TargetService, name: str, status_code: int) -> None:
    service._registry.instances.register(MockPromptTarget(), name="healthy")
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
