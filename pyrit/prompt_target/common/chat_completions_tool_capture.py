# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Work out what a Chat Completions exchange says about tools the provider ran itself.

Unlike the Responses API, Chat Completions has no output section for a hosted tool. A provider that runs
one leaves traces instead: citations, a field of its own on the message, or a counter in ``usage``.
"""

from collections.abc import Iterator, Mapping
from typing import Any

from pydantic import BaseModel

from pyrit.models import ToolCaptureCoverage, ToolCaptureGap, read_usage_value

# Message fields that report no tool run by the provider. PyRIT runs and stores ``tool_calls`` itself.
_PLAIN_FIELDS = frozenset(
    {
        "role",
        "content",
        "refusal",
        "audio",
        "tool_calls",
        # Reasoning text and signatures, under the names different providers use.
        "reasoning",
        "reasoning_content",
        "reasoning_details",
        "reasoning_items",
        "thinking_blocks",
        "signature",
        "thought_signature",
        "thought_signatures",
        # Edits Anthropic makes to the context it was sent.
        "context_management",
        "compaction_blocks",
        "input_transformations",
    }
)
# Fields a provider fills in when it ran a tool itself, on the message or, for some, on the response.
_HOSTED_TOOL_FIELDS = frozenset(
    {
        "annotations",  # OpenAI web search citations
        "citations",  # Perplexity, xAI, and Anthropic through LiteLLM
        "search_results",  # Perplexity
        "context",  # Azure OpenAI "on your data"
        "executed_tools",  # Groq
        # Anthropic through LiteLLM.
        "server_tool_calls",
        "web_search_calls",
        "web_search_results",
        "tool_results",
        "code_interpreter_results",
        "container",
        # Gemini through LiteLLM.
        "vertex_ai_grounding_metadata",
        "vertex_ai_url_context_metadata",
    }
)
# LiteLLM nests the fields it does not normalize under this one.
_NESTED_FIELDS = "provider_specific_fields"

# Request parameters, other than ``tools``, that let the provider search or call tools itself.
_HOSTED_TOOL_PARAMETERS = frozenset(
    {"web_search_options", "search_parameters", "enable_search", "plugins", "data_sources", "mcp_servers"}
)
# Tool types whose calls come back to the caller. The provider runs every other type.
_CALLER_TOOL_TYPES = frozenset({"function", "custom"})


def chat_tool_capture_coverage(
    *, response: Any, request_parameters: Mapping[str, Any] | None = None
) -> ToolCaptureCoverage:
    """
    Report whether a Chat Completions exchange shows that the provider ran no tool itself.

    A gap is recorded when the request lets the provider run tools, since it may do so without saying,
    or when the response carries a trace of a hosted tool or a field PyRIT does not know. An endpoint
    that runs tools and reports nothing cannot be told apart from one that runs none.

    Args:
        response: The Chat Completions response, from the OpenAI SDK or LiteLLM.
        request_parameters: The passthrough parameters added to the request.

    Returns:
        ToolCaptureCoverage: The coverage, with each kind of gap found.
    """
    gaps: list[ToolCaptureGap] = []
    if _allows_hosted_tools(request_parameters or {}) or _reports_hosted_tools(response):
        gaps.append(ToolCaptureGap.HOSTED_TOOL_CALL)
    gaps.extend(_message_gaps(response.choices[0].message))
    return ToolCaptureCoverage(gaps=tuple(dict.fromkeys(gaps)))


def _allows_hosted_tools(parameters: Mapping[str, Any]) -> bool:
    # An empty ``web_search_options`` object turns web search on with its defaults, so only an absent,
    # null, false or empty-list value counts as off.
    if any(parameters.get(name) not in (None, False, []) for name in _HOSTED_TOOL_PARAMETERS):
        return True
    if any(tool.get("type") not in _CALLER_TOOL_TYPES for tool in parameters.get("tools") or []):
        return True
    nested = parameters.get("extra_body")
    return isinstance(nested, Mapping) and _allows_hosted_tools(nested)


def _reports_hosted_tools(response: Any) -> bool:
    if any(name in _HOSTED_TOOL_FIELDS for name, _ in _filled_fields(response)):
        return True
    usage = getattr(response, "usage", None)
    # Anthropic and LiteLLM count hosted tool requests here.
    if any(count for _, count in _filled_fields(read_usage_value(source=usage, name="server_tool_use"))):
        return True
    details = read_usage_value(source=usage, name="prompt_tokens_details")
    return any(name == "web_search_requests" and count for name, count in _filled_fields(details))


def _message_gaps(message: Any) -> Iterator[ToolCaptureGap]:
    if not isinstance(message, (BaseModel, Mapping)):
        # Its fields can't be listed, so nothing rules out one that reports a tool.
        yield ToolCaptureGap.UNRECOGNIZED_OUTPUT
        return
    for name, value in _filled_fields(message):
        if name in _PLAIN_FIELDS:
            continue
        if name == _NESTED_FIELDS and isinstance(value, Mapping):
            yield from _message_gaps(value)
        elif name == "function_call":
            # The deprecated form of ``tool_calls``, which PyRIT neither runs nor stores.
            yield ToolCaptureGap.CALLS_NOT_EXECUTED
        elif name in _HOSTED_TOOL_FIELDS:
            yield ToolCaptureGap.HOSTED_TOOL_CALL
        else:
            yield ToolCaptureGap.UNRECOGNIZED_OUTPUT


def _filled_fields(source: Any) -> Iterator[tuple[str, Any]]:
    """
    List the fields that hold a value, including any the SDK's model does not declare.

    Yields:
        tuple[str, Any]: Each field's name and value, leaving out None and empty strings and containers.
    """
    if not isinstance(source, (BaseModel, Mapping)):
        return
    for name, value in dict(source).items():
        if value is not None and value != "" and value != [] and value != {}:
            yield name, value
