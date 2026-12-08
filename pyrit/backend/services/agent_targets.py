# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Agent target eligibility and copies, shared by the agent status and agent turns."""

from collections.abc import Sequence

from pyrit.backend.models.agent import AgentStatusResponse, ExcludedAgentTarget
from pyrit.prompt_target import (
    CapabilityName,
    PromptTarget,
    TargetRequirements,
    ToolProvider,
    copy_target_with_tools,
    get_tool_copy_refusal,
)
from pyrit.prompt_target.common.tool_call_history import TOOL_CALL_INPUT_MODALITIES
from pyrit.registry import TargetRegistry


class AgentTargetService:
    """Decides which registered targets can act as the agent, explains the others, and copies them for turns."""

    MAX_TOOL_ROUNDS: int = 10
    REQUIREMENTS: TargetRequirements = TargetRequirements(
        native_required=frozenset({CapabilityName.MULTI_TURN, CapabilityName.SYSTEM_PROMPT}),
        required_input_modalities=TOOL_CALL_INPUT_MODALITIES,
    )
    NO_TOOL_LOOP_REASON: str = "Its target type can't run tools, so it can't act as the agent."
    MISSING_CAPABILITIES_REASON: str = (
        "Its model isn't known to support tool calls, system prompts, and multi-turn conversations. "
        "Run Auto-detect capabilities."
    )
    COPY_REASON: str = "It can't be copied for the agent: {refusal}"

    @classmethod
    def get_exclusion_reason(cls, *, target: PromptTarget) -> str | None:
        """
        Explain why a target can't act as the agent.

        A target can when its class runs tool calls locally, it meets ``REQUIREMENTS``, and it can be
        copied with the agent's tools by ``copy_for_turn``.

        Args:
            target: The registered target to check.

        Returns:
            str | None: The reason shown to the operator, or None when the target can act as the agent.
        """
        if not type(target).RUNS_TOOLS_LOCALLY:
            return cls.NO_TOOL_LOOP_REASON
        if cls.REQUIREMENTS.check(target=target):
            return cls.MISSING_CAPABILITIES_REASON
        refusal = get_tool_copy_refusal(target=target, max_tool_rounds=cls.MAX_TOOL_ROUNDS)
        return None if refusal is None else cls.COPY_REASON.format(refusal=refusal)

    @classmethod
    def copy_for_turn(cls, *, target: PromptTarget, tool_providers: Sequence[ToolProvider]) -> PromptTarget:
        """
        Copy an agent target for one turn, offering only the given providers' tools.

        Args:
            target: The agent target to copy.
            tool_providers: The providers whose tools the copy runs.

        Returns:
            PromptTarget: The copy, owned by the caller.

        Raises:
            ValueError: If the target can't be copied with tools.
        """
        return copy_target_with_tools(target=target, tool_providers=tool_providers, max_tool_rounds=cls.MAX_TOOL_ROUNDS)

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
