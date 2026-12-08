# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Tests for deciding which registered targets can act as the agent.
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import nullcontext
from typing import Any

import pytest

from pyrit.backend.services.agent_targets import AgentTargetService
from pyrit.backend.services.agent_tools import AgentToolProvider
from pyrit.models import PromptDataType, TargetCapabilities
from pyrit.prompt_target import (
    ClaudeChatTarget,
    FunctionTool,
    OpenAIChatTarget,
    OpenAICompletionTarget,
    OpenAIResponseTarget,
    PromptTarget,
    TargetConfiguration,
    Tool,
)
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.registry import TargetRegistry
from unit.backend.mocks import MockRestToolset
from unit.mocks import MockAgentTarget, MockPromptTarget

_ENDPOINT = "https://example.test/v1"
_API_KEY = "test-only-key"
_TEXT: frozenset[frozenset[PromptDataType]] = frozenset({frozenset({"text"})})


@pytest.fixture(autouse=True)
def reset_registry() -> Iterator[None]:
    TargetRegistry.reset_registry_singleton()
    yield
    TargetRegistry.reset_registry_singleton()


class _RemoteToolsTarget(MockAgentTarget):
    """Takes the tool loop's parameters but returns tool calls to its caller instead of running them."""

    RUNS_TOOLS_LOCALLY = False


class _NoToolProvidersTarget(MockPromptTarget):
    """Runs tools locally on a model that supports them, but can't be given the agent's tool providers."""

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

    def get_reconstruction_parameters(self) -> dict[str, object]:
        return {}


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


async def _list_targets() -> dict[str, object]:
    return {"items": []}


async def _legacy_function_async(arguments: dict[str, Any]) -> dict[str, Any]:
    return {}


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
            lambda: ClaudeChatTarget(model_name="claude-sonnet-4-6", api_key=_API_KEY),
            lambda: OpenAIChatTarget(model_name="gpt-4o", endpoint=_ENDPOINT, api_key=_API_KEY),
        ],
        ids=["gpt-5 responses", "deployment of gpt-5", "detected capabilities", "a Claude target", "openai chat"],
    )
    def test_eligible_targets_have_no_reason(self, make_target: Callable[[], PromptTarget]) -> None:
        assert AgentTargetService.get_exclusion_reason(target=make_target()) is None

    @pytest.mark.parametrize(
        "make_target",
        [
            lambda: OpenAICompletionTarget(model_name="davinci-002", endpoint=_ENDPOINT, api_key=_API_KEY),
            _RemoteToolsTarget,
        ],
        ids=["openai completion", "returns tool calls to its caller"],
    )
    def test_targets_without_a_tool_loop_are_excluded(self, make_target: Callable[[], PromptTarget]) -> None:
        reason = AgentTargetService.get_exclusion_reason(target=make_target())

        assert reason == AgentTargetService.NO_TOOL_LOOP_REASON

    @pytest.mark.parametrize(
        "missing",
        [{"tool_calls": False}, {"system_prompt": False}, {"multi_turn": False}],
        ids=["tool calls", "system prompts", "multi-turn conversations"],
    )
    def test_a_model_not_known_to_meet_the_agents_requirements_is_excluded(self, missing: dict[str, bool]) -> None:
        reason = AgentTargetService.get_exclusion_reason(target=_detected_target(**missing))

        assert reason == AgentTargetService.MISSING_CAPABILITIES_REASON

    def test_a_target_that_cant_take_the_agents_tool_providers_is_excluded_with_the_refusal(self) -> None:
        reason = AgentTargetService.get_exclusion_reason(target=_NoToolProvidersTarget())

        assert reason is not None
        assert reason.startswith("It can't be copied for the agent: _NoToolProvidersTarget doesn't take")

    def test_top_level_temperature_in_extra_body_is_excluded_with_the_refusal(self) -> None:
        target = OpenAIResponseTarget(
            model_name="gpt-5", endpoint=_ENDPOINT, api_key=_API_KEY, extra_body_parameters={"temperature": 0.1}
        )

        reason = AgentTargetService.get_exclusion_reason(target=target)

        assert reason == (
            "It can't be copied for the agent: "
            "Separate temperature settings are not supported when extra_body_parameters sets temperature"
        )

    @pytest.mark.parametrize(
        "settings",
        [{"n": 2}, {"extra_body_parameters": {"n": 2}}],
        ids=["n", "n in extra_body_parameters"],
    )
    def test_a_chat_target_asking_for_several_completions_is_excluded(self, settings: dict[str, Any]) -> None:
        deprecation = pytest.warns(DeprecationWarning, match="The n argument") if "n" in settings else nullcontext()
        with deprecation:
            target = OpenAIChatTarget(model_name="gpt-4o", endpoint=_ENDPOINT, api_key=_API_KEY, **settings)

        reason = AgentTargetService.get_exclusion_reason(target=target)

        assert reason == "It can't be copied for the agent: Automatic tool execution requires n=1."


@pytest.mark.usefixtures("patch_central_database")
def test_a_turn_copy_keeps_none_of_the_source_targets_own_tools_or_tool_settings() -> None:
    source = OpenAIResponseTarget(
        model_name="gpt-5",
        endpoint=_ENDPOINT,
        api_key=_API_KEY,
        tools=[FunctionTool(function=_list_targets, name="local_lookup")],
        custom_functions={"legacy": _legacy_function_async},
        execute_tools=False,
        fail_on_missing_function=True,
        extra_body_parameters={"tools": [{"type": "web_search"}], "tool_choice": "required", "reasoning": {}},
    )
    provider = AgentToolProvider(toolset=MockRestToolset(), authorization=None)
    registry = TargetRegistry.get_registry_singleton()

    copied = registry.get_reconstruction_parameters(
        AgentTargetService.copy_for_turn(target=source, tool_providers=[provider])
    )

    assert copied["tools"] is None
    assert copied["custom_functions"] is None
    assert copied["execute_tools"] is True
    assert copied["fail_on_missing_function"] is False
    assert copied["tool_providers"] == [provider]
    assert copied["max_tool_rounds"] == AgentTargetService.MAX_TOOL_ROUNDS
    assert copied["extra_body_parameters"] == {"reasoning": {}}
