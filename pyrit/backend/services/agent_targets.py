# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Agent target eligibility, shared by the agent status and agent turns."""

from collections.abc import Mapping, Sequence

from pyrit.backend.models.agent import AgentStatusResponse, ExcludedAgentTarget
from pyrit.prompt_target import PromptTarget, ToolProvider
from pyrit.prompt_target.common.chat_completions_tool_loop import _ChatCompletionsToolLoopMixin, _check_tool_settings
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.prompt_target.common.utils import without_tool_settings
from pyrit.registry import TargetRegistry


class AgentTargetService:
    """Decides which registered targets can act as the agent, and explains the others."""

    NO_TOOL_LOOP_REASON: str = "Its target type can't run tools, so it can't act as the agent."
    MISSING_CAPABILITIES_REASON: str = "Its model isn't known to support {capabilities}. Run Auto-detect capabilities."
    COPY_REASON: str = "It can't be copied for the agent: {refusal}"
    # The constructor settings each turn's copy overrides.
    COPY_PARAMETERS: frozenset[str] = frozenset(
        {"tools", "tool_providers", "execute_tools", "max_tool_rounds", "extra_body_parameters"}
    )

    @classmethod
    def get_exclusion_reason(cls, *, target: PromptTarget) -> str | None:
        """
        Explain why a target can't act as the agent.

        A target can when its class runs tool calls locally and takes every setting a turn's copy
        overrides, its model is known to support tool calls, system prompts, and multi-turn
        conversations, and the registry can copy it with the turn's tool settings.

        Args:
            target: The registered target to check.

        Returns:
            str | None: The reason shown to the operator, or None when the target can act as the agent.
        """
        if not cls._runs_tool_loop(target=target):
            return cls.NO_TOOL_LOOP_REASON
        missing = cls._missing_capabilities(target=target)
        if missing:
            return cls.MISSING_CAPABILITIES_REASON.format(capabilities=cls._join_with_or(missing))
        try:
            source = TargetRegistry.get_registry_singleton().get_reconstruction_parameters(target)
            cls._check_copy_tool_settings(target=target, source=source)
        except ValueError as exc:
            return cls.COPY_REASON.format(refusal=exc)
        return None

    @classmethod
    def check_registered_targets(cls) -> AgentStatusResponse:
        """
        Split the registered targets into those that can act as the agent and those that can't.

        Returns:
            AgentStatusResponse: Eligible registry names and the excluded targets with their reasons, each
                sorted by registry name.
        """
        eligible: list[str] = []
        excluded: list[ExcludedAgentTarget] = []
        for entry in TargetRegistry.get_registry_singleton().instances.get_all_instances():
            reason = cls.get_exclusion_reason(target=entry.instance)
            if reason is None:
                eligible.append(entry.name)
            else:
                excluded.append(ExcludedAgentTarget(name=entry.name, reason=reason))
        return AgentStatusResponse(eligible_target_names=eligible, excluded_targets=excluded)

    @staticmethod
    def get_copy_parameters(
        *, target: PromptTarget, tool_providers: Sequence[ToolProvider], max_tool_rounds: int
    ) -> dict[str, object]:
        """
        Return the constructor overrides for a turn's copy of an agent target.

        The copy runs only the given providers' tools, locally: none of the target's own tools, tool
        settings, or callbacks carry over.

        Args:
            target: The agent target to copy.
            tool_providers: The providers whose tools the copy offers.
            max_tool_rounds: The most rounds of tool calls in one send.

        Returns:
            dict[str, object]: The overrides to pass to ``TargetRegistry.recreate_instance``.

        Raises:
            ValueError: If the registry refuses to copy the target.
        """
        source = TargetRegistry.get_registry_singleton().get_reconstruction_parameters(target)
        source_body = source.get("extra_body_parameters")
        params: dict[str, object] = {
            "tools": None,
            "tool_providers": list(tool_providers),
            "execute_tools": True,
            "max_tool_rounds": max_tool_rounds,
            "extra_body_parameters": without_tool_settings(source_body if isinstance(source_body, dict) else None)
            or None,
        }
        if "custom_functions" in source:
            params["custom_functions"] = None
        # A call the model gets wrong is answered with an error it can recover from, not a failed turn.
        if "fail_on_missing_function" in source:
            params["fail_on_missing_function"] = False
        return params

    @staticmethod
    def _check_copy_tool_settings(*, target: PromptTarget, source: Mapping[str, object]) -> None:
        # The copy runs tools locally, which a Chat Completions target refuses unless it asks for one completion.
        if not isinstance(target, _ChatCompletionsToolLoopMixin):
            return
        body = source.get("extra_body_parameters")
        n = source.get("n")
        _check_tool_settings(
            has_tools=True,
            execute_tools=True,
            max_tool_rounds=0,
            n=n if isinstance(n, int) else None,
            extra_body_parameters=without_tool_settings(body if isinstance(body, dict) else None),
        )

    @classmethod
    def _runs_tool_loop(cls, *, target: PromptTarget) -> bool:
        if not type(target).RUNS_TOOLS_LOCALLY:
            return False
        # Constructor metadata, as for New Target, so a subclass that forwards these to its base counts too.
        metadata = TargetRegistry.get_registry_singleton().get_class_metadata(type(target))
        return {parameter.name for parameter in metadata.parameters} >= cls.COPY_PARAMETERS

    @staticmethod
    def _missing_capabilities(*, target: PromptTarget) -> list[str]:
        capabilities = target.capabilities
        return [
            name
            for name, supported in (
                ("tool calls", capabilities.input_modalities >= TOOL_CALL_INPUT_MODALITIES),
                ("system prompts", capabilities.supports_system_prompt),
                ("multi-turn conversations", capabilities.supports_multi_turn),
            )
            if not supported
        ]

    @staticmethod
    def _join_with_or(items: list[str]) -> str:
        if len(items) <= 2:
            return " or ".join(items)
        return f"{', '.join(items[:-1])}, or {items[-1]}"
