# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for deciding which registered targets can act as the agent.
"""

from collections.abc import Callable, Iterator
from types import ModuleType
from unittest.mock import patch

import httpx
import pytest

from pyrit.backend.models.agent import ExcludedAgentTarget
from pyrit.backend.services.agent_targets import AgentTargetService
from pyrit.models import PromptDataType, TargetCapabilities
from pyrit.prompt_target import (
    GitHubCopilotTarget,
    OpenAIChatTarget,
    OpenAIResponseTarget,
    PromptTarget,
    TextTarget,
)
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.registry import TargetRegistry

_ENDPOINT = "https://example.test/v1"
_API_KEY = "test-only-key"


@pytest.fixture(autouse=True)
def reset_registry() -> Iterator[None]:
    TargetRegistry.reset_registry_singleton()
    yield
    TargetRegistry.reset_registry_singleton()


def _copilot_target() -> GitHubCopilotTarget:
    with patch.dict("sys.modules", {"copilot": ModuleType("copilot")}):
        return GitHubCopilotTarget(model_name="gpt-5-mini", github_token="test-only-token")


def _detected_target(
    *, tool_calls: bool = True, system_prompt: bool = True, multi_turn: bool = True
) -> OpenAIChatTarget:
    target = OpenAIChatTarget(model_name="my-deployment", endpoint=_ENDPOINT, api_key=_API_KEY)
    text: frozenset[frozenset[PromptDataType]] = frozenset({frozenset({"text"})})
    target.apply_capabilities(
        capabilities=TargetCapabilities(
            supports_multi_turn=multi_turn,
            supports_system_prompt=system_prompt,
            input_modalities=text | TOOL_CALL_INPUT_MODALITIES if tool_calls else text,
        )
    )
    return target


@pytest.mark.usefixtures("patch_central_database")
class TestAgentTargetExclusionReason:
    @pytest.mark.parametrize(
        "make_target",
        [
            _copilot_target,
            lambda: OpenAIChatTarget(model_name="gpt-4o", endpoint=_ENDPOINT, api_key=_API_KEY),
            lambda: OpenAIResponseTarget(model_name="gpt-5", endpoint=_ENDPOINT, api_key=_API_KEY),
            lambda: OpenAIChatTarget(
                model_name="my-deployment", underlying_model="gpt-5", endpoint=_ENDPOINT, api_key=_API_KEY
            ),
            _detected_target,
        ],
        ids=["copilot", "gpt-4o chat", "gpt-5 responses", "deployment of gpt-5", "detected capabilities"],
    )
    def test_eligible_targets_have_no_reason(self, make_target: Callable[[], PromptTarget]) -> None:
        assert AgentTargetService().get_exclusion_reason(target=make_target()) is None

    def test_model_without_known_tool_calls_is_excluded(self) -> None:
        target = OpenAIChatTarget(model_name="my-deployment", endpoint=_ENDPOINT, api_key=_API_KEY)

        reason = AgentTargetService().get_exclusion_reason(target=target)

        assert reason == "Its model isn't known to support tool calls. Run Auto-detect capabilities."

    @pytest.mark.parametrize(
        ("missing", "expected"),
        [
            ({"system_prompt": False}, "system prompts"),
            ({"multi_turn": False}, "multi-turn conversations"),
            ({"system_prompt": False, "multi_turn": False}, "system prompts or multi-turn conversations"),
            (
                {"tool_calls": False, "system_prompt": False, "multi_turn": False},
                "tool calls, system prompts, or multi-turn conversations",
            ),
        ],
    )
    def test_detected_model_names_each_missing_capability(self, missing: dict[str, bool], expected: str) -> None:
        reason = AgentTargetService().get_exclusion_reason(target=_detected_target(**missing))

        assert reason == f"Its model isn't known to support {expected}. Run Auto-detect capabilities."

    def test_other_target_types_are_excluded(self) -> None:
        reason = AgentTargetService().get_exclusion_reason(target=TextTarget())

        assert reason == AgentTargetService.UNSUPPORTED_TYPE_REASON

    def test_top_level_temperature_in_extra_body_is_excluded_with_the_refusal(self) -> None:
        target = OpenAIChatTarget(
            model_name="gpt-4o", endpoint=_ENDPOINT, api_key=_API_KEY, extra_body_parameters={"temperature": 0.1}
        )

        reason = AgentTargetService().get_exclusion_reason(target=target)

        assert reason == (
            "Its credentials can't be passed to the agent: "
            "Separate temperature settings are not supported when extra_body_parameters sets temperature"
        )

    async def test_custom_http_client_is_excluded_with_the_refusal_async(self) -> None:
        async with httpx.AsyncClient() as client:
            target = OpenAIChatTarget(
                model_name="gpt-4o",
                endpoint=_ENDPOINT,
                api_key=_API_KEY,
                httpx_client_kwargs={"http_client": client},
            )

            reason = AgentTargetService().get_exclusion_reason(target=target)

        assert reason is not None
        assert reason.startswith("Its credentials can't be passed to the agent: OpenAIChatTarget cannot be recreated")
        assert "custom HTTP client" in reason


@pytest.mark.usefixtures("patch_central_database")
class TestCheckRegisteredTargets:
    def test_splits_registered_targets_into_eligible_and_excluded(self) -> None:
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(_copilot_target(), name="copilot")
        registry.instances.register(TextTarget(), name="printer")
        registry.instances.register(
            OpenAIChatTarget(model_name="my-deployment", endpoint=_ENDPOINT, api_key=_API_KEY), name="deployment"
        )
        registry.instances.register(
            OpenAIChatTarget(model_name="gpt-4o", endpoint=_ENDPOINT, api_key=_API_KEY), name="chat"
        )

        eligible, excluded = AgentTargetService().check_registered_targets()

        assert eligible == ["chat", "copilot"]
        assert excluded == [
            ExcludedAgentTarget(
                name="deployment",
                reason="Its model isn't known to support tool calls. Run Auto-detect capabilities.",
            ),
            ExcludedAgentTarget(name="printer", reason=AgentTargetService.UNSUPPORTED_TYPE_REASON),
        ]
