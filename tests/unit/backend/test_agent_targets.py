# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for deciding which registered targets can act as the agent.
"""

from collections.abc import Callable, Iterator, Sequence
from types import ModuleType
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from pyrit.backend.models.agent import ExcludedAgentTarget
from pyrit.backend.services.agent_targets import AgentTargetService
from pyrit.common import forward_init_parameters
from pyrit.models import PromptDataType, TargetCapabilities
from pyrit.prompt_target import (
    ClaudeChatTarget,
    GitHubCopilotTarget,
    OpenAIChatTarget,
    OpenAICompletionTarget,
    OpenAIResponseTarget,
    PromptTarget,
    TargetConfiguration,
    TextTarget,
    Tool,
    ToolProvider,
)
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.registry import TargetRegistry
from unit.mocks import MockPromptTarget

_ENDPOINT = "https://example.test/v1"
_API_KEY = "test-only-key"
_TEXT: frozenset[frozenset[PromptDataType]] = frozenset({frozenset({"text"})})


@pytest.fixture(autouse=True)
def reset_registry() -> Iterator[None]:
    TargetRegistry.reset_registry_singleton()
    yield
    TargetRegistry.reset_registry_singleton()


class _ToolLoopTarget(MockPromptTarget):
    """Any target class that runs tools locally and takes every setting an agent turn's copy overrides."""

    RUNS_TOOLS_LOCALLY = True

    def __init__(
        self,
        *,
        tools: Sequence[Tool] | None = None,
        tool_providers: Sequence[ToolProvider] | None = None,
        execute_tools: bool = True,
        max_tool_rounds: int = 10,
        extra_body_parameters: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True,
                    supports_system_prompt=True,
                    input_modalities=_TEXT | TOOL_CALL_INPUT_MODALITIES,
                )
            )
        )

    def get_reconstruction_parameters(self) -> dict[str, object]:
        return {}


class _ForwardingToolLoopTarget(_ToolLoopTarget):
    """A subclass that passes the tool loop's parameters on to its base, as ClaudeChatTarget does."""

    @forward_init_parameters
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class _RemoteToolsTarget(_ToolLoopTarget):
    """Takes the tool loop's parameters but returns tool calls to its caller instead of running them."""

    RUNS_TOOLS_LOCALLY = False


class _NoToolProvidersTarget(MockPromptTarget):
    """Runs tools locally but can't be given the agent's tool providers."""

    RUNS_TOOLS_LOCALLY = True

    def __init__(self, *, tools: Sequence[Tool] | None = None, max_tool_rounds: int = 10) -> None:
        super().__init__(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True,
                    supports_system_prompt=True,
                    input_modalities=_TEXT | TOOL_CALL_INPUT_MODALITIES,
                )
            )
        )


def _copilot_target() -> GitHubCopilotTarget:
    with patch.dict("sys.modules", {"copilot": ModuleType("copilot")}):
        return GitHubCopilotTarget(model_name="gpt-5-mini", github_token="test-only-token")


def _detected_target(
    *, tool_calls: bool = True, system_prompt: bool = True, multi_turn: bool = True
) -> OpenAIResponseTarget:
    target = OpenAIResponseTarget(model_name="my-deployment", endpoint=_ENDPOINT, api_key=_API_KEY)
    target.apply_capabilities(
        capabilities=TargetCapabilities(
            supports_multi_turn=multi_turn,
            supports_system_prompt=system_prompt,
            input_modalities=_TEXT | TOOL_CALL_INPUT_MODALITIES if tool_calls else _TEXT,
        )
    )
    return target


@pytest.mark.usefixtures("patch_central_database")
class TestAgentTargetExclusionReason:
    @pytest.mark.parametrize(
        "make_target",
        [
            lambda: OpenAIResponseTarget(model_name="gpt-5", endpoint=_ENDPOINT, api_key=_API_KEY),
            lambda: OpenAIResponseTarget(
                model_name="my-deployment", underlying_model="gpt-5", endpoint=_ENDPOINT, api_key=_API_KEY
            ),
            _detected_target,
            _ToolLoopTarget,
            _ForwardingToolLoopTarget,
            lambda: ClaudeChatTarget(model_name="claude-sonnet-4-6", api_key=_API_KEY),
            lambda: OpenAIChatTarget(model_name="gpt-4o", endpoint=_ENDPOINT, api_key=_API_KEY),
        ],
        ids=[
            "gpt-5 responses",
            "deployment of gpt-5",
            "detected capabilities",
            "any class with the tool loop",
            "a subclass forwarding the tool loop's parameters",
            "a Claude target",
            "openai chat",
        ],
    )
    def test_eligible_targets_have_no_reason(self, make_target: Callable[[], PromptTarget]) -> None:
        assert AgentTargetService.get_exclusion_reason(target=make_target()) is None

    @pytest.mark.parametrize(
        "make_target",
        [
            lambda: OpenAICompletionTarget(model_name="davinci-002", endpoint=_ENDPOINT, api_key=_API_KEY),
            _copilot_target,
            TextTarget,
            _RemoteToolsTarget,
            _NoToolProvidersTarget,
        ],
        ids=["openai completion", "copilot", "text", "returns tool calls to its caller", "no tool providers"],
    )
    def test_targets_without_a_tool_loop_are_excluded(self, make_target: Callable[[], PromptTarget]) -> None:
        reason = AgentTargetService.get_exclusion_reason(target=make_target())

        assert reason == AgentTargetService.NO_TOOL_LOOP_REASON

    @pytest.mark.parametrize(
        ("missing", "expected"),
        [
            ({"tool_calls": False}, "tool calls"),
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
        reason = AgentTargetService.get_exclusion_reason(target=_detected_target(**missing))

        assert reason == f"Its model isn't known to support {expected}. Run Auto-detect capabilities."

    def test_top_level_temperature_in_extra_body_is_excluded_with_the_refusal(self) -> None:
        target = OpenAIResponseTarget(
            model_name="gpt-5", endpoint=_ENDPOINT, api_key=_API_KEY, extra_body_parameters={"temperature": 0.1}
        )

        reason = AgentTargetService.get_exclusion_reason(target=target)

        assert reason == (
            "It can't be copied for the agent: "
            "Separate temperature settings are not supported when extra_body_parameters sets temperature"
        )

    async def test_custom_http_client_is_excluded_with_the_refusal_async(self) -> None:
        async with httpx.AsyncClient() as client:
            target = OpenAIResponseTarget(
                model_name="gpt-5",
                endpoint=_ENDPOINT,
                api_key=_API_KEY,
                httpx_client_kwargs={"http_client": client},
            )

            reason = AgentTargetService.get_exclusion_reason(target=target)

        assert reason is not None
        assert reason.startswith("It can't be copied for the agent: OpenAIResponseTarget cannot be recreated")
        assert "custom HTTP client" in reason


@pytest.mark.usefixtures("patch_central_database")
class TestCheckRegisteredTargets:
    def test_splits_registered_targets_into_eligible_and_excluded(self) -> None:
        registry = TargetRegistry.get_registry_singleton()
        registry.instances.register(
            OpenAIResponseTarget(model_name="gpt-5", endpoint=_ENDPOINT, api_key=_API_KEY), name="responses"
        )
        registry.instances.register(
            OpenAIChatTarget(model_name="gpt-4o", endpoint=_ENDPOINT, api_key=_API_KEY), name="chat"
        )
        registry.instances.register(
            OpenAICompletionTarget(model_name="davinci-002", endpoint=_ENDPOINT, api_key=_API_KEY), name="completion"
        )
        registry.instances.register(_detected_target(tool_calls=False), name="deployment")

        eligible, excluded = AgentTargetService.check_registered_targets()

        assert eligible == ["chat", "responses"]
        assert excluded == [
            ExcludedAgentTarget(name="completion", reason=AgentTargetService.NO_TOOL_LOOP_REASON),
            ExcludedAgentTarget(
                name="deployment",
                reason="Its model isn't known to support tool calls. Run Auto-detect capabilities.",
            ),
        ]
