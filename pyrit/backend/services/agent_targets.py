# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Agent target eligibility.

Decides which registered targets can act as the agent: those whose class runs PyRIT's bounded
tool loop. The agent status uses this rule, and agent turns use the same rule.
"""

from pyrit.backend.models.agent import ExcludedAgentTarget
from pyrit.prompt_target import PromptTarget
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.registry import TargetRegistry


class AgentTargetService:
    """Decides which registered targets can act as the agent, and explains the others."""

    NO_TOOL_LOOP_REASON: str = "Its target type can't run tools, so it can't act as the agent."
    MISSING_CAPABILITIES_REASON: str = "Its model isn't known to support {capabilities}. Run Auto-detect capabilities."
    COPY_REASON: str = "It can't be copied for the agent: {refusal}"

    def __init__(self) -> None:
        """Initialize the service with the target registry."""
        self._registry = TargetRegistry.get_registry_singleton()

    def get_exclusion_reason(self, *, target: PromptTarget) -> str | None:
        """
        Explain why a target can't act as the agent.

        A target can when its class runs PyRIT's bounded tool loop, its model is known to support
        tool calls, system prompts, and multi-turn conversations, and the registry can copy it.

        Args:
            target: The registered target to check.

        Returns:
            str | None: The reason shown to the operator, or None when the target can act as the agent.
        """
        if not self._runs_tool_loop(target=target):
            return self.NO_TOOL_LOOP_REASON
        missing = self._missing_capabilities(target=target)
        if missing:
            return self.MISSING_CAPABILITIES_REASON.format(capabilities=self._join_with_or(missing))
        try:
            self._registry.get_reconstruction_parameters(target)
        except ValueError as exc:
            return self.COPY_REASON.format(refusal=exc)
        return None

    def check_registered_targets(self) -> tuple[list[str], list[ExcludedAgentTarget]]:
        """
        Split the registered targets into those that can act as the agent and those that can't.

        Returns:
            tuple[list[str], list[ExcludedAgentTarget]]: Eligible registry names, then the
            excluded targets with their reasons, each sorted by registry name.
        """
        eligible: list[str] = []
        excluded: list[ExcludedAgentTarget] = []
        for entry in self._registry.instances.get_all_instances():
            reason = self.get_exclusion_reason(target=entry.instance)
            if reason is None:
                eligible.append(entry.name)
            else:
                excluded.append(ExcludedAgentTarget(name=entry.name, reason=reason))
        return eligible, excluded

    def _runs_tool_loop(self, *, target: PromptTarget) -> bool:
        """
        Tell whether the target's class runs PyRIT's bounded tool loop.

        Targets with the loop take both ``tools`` and ``max_tool_rounds`` when constructed. The
        registry's constructor metadata is used, as for New Target, so a subclass that passes them
        on to its base, as ``ClaudeChatTarget`` does, counts too.

        Args:
            target: The target to check.

        Returns:
            bool: Whether the target can run the agent's tools.
        """
        parameters = {parameter.name for parameter in self._registry.get_class_metadata(type(target)).parameters}
        return {"tools", "max_tool_rounds"} <= parameters

    @staticmethod
    def _missing_capabilities(*, target: PromptTarget) -> list[str]:
        """
        Name the capabilities the agent needs that the target's model isn't known to have.

        Args:
            target: The target to check.

        Returns:
            list[str]: The missing capabilities, in a fixed order; empty when none are missing.
        """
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
        """
        Join names as prose: "a", "a or b", or "a, b, or c".

        Args:
            items: At least one name.

        Returns:
            str: The joined names.
        """
        if len(items) <= 2:
            return " or ".join(items)
        return f"{', '.join(items[:-1])}, or {items[-1]}"
