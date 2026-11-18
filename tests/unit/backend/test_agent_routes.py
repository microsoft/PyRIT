# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for the agent API routes.
"""

from collections.abc import Iterator
from importlib.machinery import ModuleSpec
from types import ModuleType
from unittest.mock import patch

import pytest
from fastapi import status
from fastapi.testclient import TestClient

from pyrit.backend.main import app
from pyrit.backend.services.agent_targets import AgentTargetService
from pyrit.prompt_target import GitHubCopilotTarget, OpenAIChatTarget, OpenAIResponseTarget, TextTarget
from pyrit.registry import TargetRegistry


@pytest.fixture(autouse=True)
def reset_registry() -> Iterator[None]:
    TargetRegistry.reset_registry_singleton()
    yield
    TargetRegistry.reset_registry_singleton()


@pytest.fixture
def client(compatibility_headers: dict[str, str]) -> TestClient:
    return TestClient(app, headers=compatibility_headers)


@pytest.mark.usefixtures("patch_central_database")
class TestAgentStatusRoute:
    def test_reports_eligible_and_excluded_targets_while_conversations_cannot_run(self, client: TestClient) -> None:
        registry = TargetRegistry.get_registry_singleton()
        with patch.dict("sys.modules", {"copilot": ModuleType("copilot")}):
            copilot = GitHubCopilotTarget(model_name="gpt-5-mini", github_token="test-only-token")
        registry.instances.register(copilot, name="copilot")
        registry.instances.register(
            OpenAIChatTarget(model_name="gpt-4o", endpoint="https://example.test/v1", api_key="test-only-key"),
            name="chat",
        )
        registry.instances.register(
            OpenAIResponseTarget(model_name="gpt-5", endpoint="https://example.test/v1", api_key="test-only-key"),
            name="responses",
        )
        registry.instances.register(TextTarget(), name="printer")

        with patch("pyrit.backend.routes.agent.find_spec", return_value=ModuleSpec("copilot", None)):
            response = client.get("/api/agent/status")

        no_tool_loop = AgentTargetService.NO_TOOL_LOOP_REASON
        assert response.status_code == status.HTTP_200_OK
        assert response.json() == {
            "available": False,
            "unavailable_reason": "This Co-PyRIT server can't run agent conversations yet.",
            "eligible_target_names": ["chat", "responses"],
            "excluded_targets": [
                {"name": "copilot", "reason": no_tool_loop},
                {"name": "printer", "reason": no_tool_loop},
            ],
        }

    def test_names_the_missing_copilot_sdk(self, client: TestClient) -> None:
        with patch("pyrit.backend.routes.agent.find_spec", return_value=None) as find_spec:
            response = client.get("/api/agent/status")

        assert response.status_code == status.HTTP_200_OK
        assert find_spec.call_args.args == ("copilot",)
        assert response.json() == {
            "available": False,
            "unavailable_reason": "This Co-PyRIT server doesn't have the GitHub Copilot SDK installed.",
            "eligible_target_names": [],
            "excluded_targets": [],
        }
