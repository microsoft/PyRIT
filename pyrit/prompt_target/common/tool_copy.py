# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Copies of a target that run only the given tools."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.prompt_target.common.chat_completions_tool_loop import _ChatCompletionsToolLoopMixin, _check_tool_settings
from pyrit.prompt_target.common.utils import without_tool_settings

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.prompt_target.common.prompt_target import PromptTarget
    from pyrit.prompt_target.common.tool_provider import Tool, ToolProvider


def copy_target_with_tools(
    *,
    target: PromptTarget,
    tools: Sequence[Tool] | None = None,
    tool_providers: Sequence[ToolProvider] | None = None,
    max_tool_rounds: int | None = None,
) -> PromptTarget:
    """
    Copy a target so that it runs only the given tools, locally.

    None of the target's own tools carry over: its configured tools and tool providers, the tool
    settings in its ``extra_body_parameters``, and its ``custom_functions`` are cleared, and a call the
    model gets wrong is answered with an error it can recover from (``fail_on_missing_function`` is
    off). Every other setting is copied by ``TargetRegistry.recreate_instance``.

    Args:
        target: The target to copy.
        tools: The tools the copy runs.
        tool_providers: The providers whose tools the copy runs.
        max_tool_rounds: The most rounds of tool calls in one send, or None to keep the target's limit.

    Returns:
        PromptTarget: The copy, owned by the caller.

    Raises:
        ValueError: If the target can't be copied this way. ``get_tool_copy_refusal`` gives the same
            reason without building the copy.
    """
    # Deferred: the registry imports the targets.
    from pyrit.registry import TargetRegistry

    params = _copy_parameters(target=target, max_tool_rounds=max_tool_rounds, has_tools=bool(tools or tool_providers))
    params["tools"] = list(tools) if tools else None
    params["tool_providers"] = list(tool_providers) if tool_providers else None
    return TargetRegistry.get_registry_singleton().recreate_instance(source=target, params=params)


def get_tool_copy_refusal(*, target: PromptTarget, max_tool_rounds: int | None = None) -> str | None:
    """
    Explain why ``copy_target_with_tools`` would refuse to copy a target, without building the copy.

    Args:
        target: The target to copy.
        max_tool_rounds: The limit the copy would get, or None to keep the target's limit.

    Returns:
        str | None: The reason, or None when the target can be copied with tools.
    """
    try:
        _copy_parameters(target=target, max_tool_rounds=max_tool_rounds, has_tools=True)
    except ValueError as error:
        return str(error)
    return None


def _copy_parameters(*, target: PromptTarget, max_tool_rounds: int | None, has_tools: bool) -> dict[str, object]:
    """
    Return the constructor overrides that clear the target's own tools, once the copy is known to be allowed.

    Returns:
        dict[str, object]: The overrides, without the copy's own tools and tool providers.

    Raises:
        ValueError: If the target doesn't run tool calls itself, can't be reconstructed, doesn't take a
            setting the copy overrides, or refuses the copy's tool settings.
    """
    # Deferred: the registry imports the targets.
    from pyrit.registry import TargetRegistry

    if not target.RUNS_TOOLS_LOCALLY:
        raise ValueError(f"{type(target).__name__} doesn't run tool calls itself.")
    registry = TargetRegistry.get_registry_singleton()
    source = registry.get_reconstruction_parameters(target)
    source_body = source.get("extra_body_parameters")
    extra_body_parameters = without_tool_settings(source_body if isinstance(source_body, dict) else None)
    params: dict[str, object] = {
        "tools": None,
        "tool_providers": None,
        "execute_tools": True,
        "extra_body_parameters": extra_body_parameters or None,
    }
    if max_tool_rounds is not None:
        params["max_tool_rounds"] = max_tool_rounds
    if "custom_functions" in source:
        params["custom_functions"] = None
    if "fail_on_missing_function" in source:
        params["fail_on_missing_function"] = False
    accepted = {parameter.name for parameter in registry.get_class_metadata(type(target)).parameters}
    unknown = sorted(set(params) - accepted)
    if unknown:
        raise ValueError(f"{type(target).__name__} doesn't take the tool settings {', '.join(unknown)}.")
    if isinstance(target, _ChatCompletionsToolLoopMixin):
        n = source.get("n")
        _check_tool_settings(
            has_tools=has_tools,
            execute_tools=True,
            max_tool_rounds=target._max_tool_rounds if max_tool_rounds is None else max_tool_rounds,
            n=n if isinstance(n, int) else None,
            extra_body_parameters=extra_body_parameters,
        )
    return params
