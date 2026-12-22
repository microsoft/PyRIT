# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
``TargetCapabilities`` — a declarative description of what a target supports.

This is canonical *data* (what modalities and behaviors a target natively
handles), so it lives in ``pyrit.models`` next to the other core models rather
than in the ``pyrit.prompt_target`` package. Handling concerns that depend on
the message-normalization machinery (``CapabilityHandlingPolicy``,
``UnsupportedCapabilityBehavior``) and the known-model capability profiles
(``get_known_capabilities``) stay in
``pyrit.prompt_target.common.target_capabilities``.

Capabilities describe a target but are deliberately **not** part of identity:
they are not modeled on the typed identifier projections in
``pyrit.models.identifiers``.
"""

from __future__ import annotations

from enum import StrEnum
from typing import cast

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_serializer, field_validator

from pyrit.models.literals import PromptDataType  # noqa: TC001  (runtime-required by Pydantic field annotations)

# Immutable text-only default shared by input/output modality fields. ``cast`` is used because
# ty infers the literal ``"text"`` as ``str`` (widening), which is not assignable to the invariant
# ``frozenset[frozenset[PromptDataType]]`` element type.
_DEFAULT_TEXT_MODALITIES: frozenset[frozenset[PromptDataType]] = cast(
    "frozenset[frozenset[PromptDataType]]", frozenset({frozenset({"text"})})
)

#: The ``input_file_types`` entry that accepts every file, including types PyRIT cannot name.
ANY_FILE_TYPE = "*/*"


def _file_type_covers(*, accepted: str, file_type: str) -> bool:
    """
    Return whether an accepted file type covers ``file_type``.

    Both are lowercase MIME types. ``*/*`` covers everything and ``text/*`` covers ``text/plain``
    and ``text/*``; a specific type covers only itself.

    Args:
        accepted (str): An accepted MIME type or family.
        file_type (str): The MIME type or family to check.

    Returns:
        bool: Whether ``accepted`` covers ``file_type``.
    """
    if accepted in (ANY_FILE_TYPE, file_type):
        return True
    return accepted.endswith("/*") and file_type.startswith(accepted[:-1])


class CapabilityName(StrEnum):
    """
    Canonical identifiers for target capabilities.

    This keeps capability identity in one place so policy, requirements, and
    normalization code do not duplicate string field names.
    """

    MULTI_TURN = "supports_multi_turn"
    MULTI_MESSAGE_PIECES = "supports_multi_message_pieces"
    JSON_SCHEMA = "supports_json_schema"
    JSON_OUTPUT = "supports_json_output"
    EDITABLE_HISTORY = "supports_editable_history"
    SYSTEM_PROMPT = "supports_system_prompt"
    STREAMING_AUDIO = "supports_streaming_audio"
    PREFILL = "supports_prefill"
    TEMPERATURE = "supports_temperature"
    LOGPROBS = "supports_logprobs"
    GRAMMAR = "supports_grammar"
    WEB_SEARCH = "supports_web_search"
    FUNCTION_TOOLS = "supports_function_tools"
    RESPONSES = "supports_responses"


class TargetCapabilities(BaseModel):
    """
    Describes the capabilities of a PromptTarget so that attacks
    and other components can adapt their behavior accordingly.

    Each target class defines default capabilities via the _DEFAULT_CONFIGURATION
    class attribute. Users can override individual capabilities per instance
    through constructor parameters, which is useful for targets whose
    capabilities depend on deployment configuration (e.g., Playwright, HTTP).

    Immutable (``frozen``) so a single capabilities object can be safely shared
    across targets and reused as a known-model profile.

    This model also serves as the REST wire snapshot of a target's capabilities
    (it is embedded in ``TargetInstance``), so serialization must be lossless: a
    dumped payload validated back in has to rebuild an equal object. The immutable
    ``frozenset[frozenset]`` combination fields are therefore serialized in a
    deterministic form -- a sorted list of sorted lists -- which pydantic parses back
    into the same structure. The flattened ``supported_input_modalities`` /
    ``supported_output_modalities`` computed fields are emitted alongside them for
    API consumers that only need per-piece modality checks.
    """

    model_config = ConfigDict(frozen=True)

    #: Whether the target natively supports multi-turn conversations
    #: (i.e., it accepts and uses conversation history or maintains state
    #: across turns via external mechanisms like WebSocket connections).
    supports_multi_turn: bool = False

    #: Whether the target natively supports multiple message pieces in a single request.
    supports_multi_message_pieces: bool = False

    #: Whether the target natively supports constraining output to a provided JSON schema.
    supports_json_schema: bool = False

    #: Whether the target natively supports JSON output (e.g., via a "json" response
    #: format), which ensures the output is valid JSON.
    supports_json_output: bool = False

    #: Whether the target natively honors caller-supplied changes to conversation
    #: history. Implies multi-turn support. False does not imply server-side state
    #: or rule out a configured adapter or restoration path for a new conversation.
    supports_editable_history: bool = False

    #: Whether the target natively supports system prompts.
    supports_system_prompt: bool = False

    #: Whether the adapter can send the full conversation, including the objective and a
    #: caller-supplied trailing assistant prefix. This describes request support, not a
    #: guarantee that the model continues the prefix as intended or that an attack succeeds.
    #: Deployments that reject this request shape can disable it through custom configuration.
    supports_prefill: bool = False

    #: Whether the target supports the streaming audio API: opening a long-lived
    #: streaming session via ``open_streaming_session`` that pushes user audio chunks,
    #: delivers VAD-committed audio to the attack for converter work, swaps committed
    #: items in place, and drives manual ``response.create`` turns. Required by
    #: ``BargeInAttack``.
    supports_streaming_audio: bool = False

    #: Whether this adapter and model mode support request-local temperature overrides.
    supports_temperature: bool = False

    #: Whether the adapter and endpoint support request-local token log probabilities.
    supports_logprobs: bool = False

    #: Whether this adapter can constrain a single request's output with a request-local grammar.
    supports_grammar: bool = False

    #: Whether web search is configured and available to this target.
    supports_web_search: bool = False

    #: Whether function tools are configured and advertised to this target's model. Targets that
    #: run tools set this from their configured tools, tool providers, and declared function tools.
    supports_function_tools: bool = False

    #: Whether the target replies to the requests it receives. Write-only targets
    #: (e.g., ``TextTarget``) deliver each request without replying, so a send that
    #: returns no response is a successful delivery rather than a missing response.
    supports_responses: bool = True

    #: The input modalities supported by the target, as combinations of data types
    #: (e.g., ``{{"text"}, {"image_path", "text"}}``). Serialized as a sorted list of
    #: sorted lists — see ``_sorted_modality_combinations``.
    input_modalities: frozenset[frozenset[PromptDataType]] = Field(default=_DEFAULT_TEXT_MODALITIES)

    #: The output modalities supported by the target, as combinations of data types.
    #: Serialized as a sorted list of sorted lists — see ``_sorted_modality_combinations``.
    output_modalities: frozenset[frozenset[PromptDataType]] = Field(default=_DEFAULT_TEXT_MODALITIES)

    #: The file types the target accepts as ``binary_path`` input, as MIME types such as
    #: ``application/pdf``. A family such as ``text/*`` accepts every type in it, and ``*/*``
    #: accepts every file, including types PyRIT cannot name (sent as ``application/octet-stream``).
    #: Applies only when ``input_modalities`` include ``binary_path``. Providers decide by MIME type,
    #: and PyRIT derives it from the file extension. Entries are stored lowercase, and an entry
    #: another entry already covers is dropped. Serialized as a sorted list.
    input_file_types: frozenset[str] = Field(default=frozenset({ANY_FILE_TYPE}))

    @field_validator("input_file_types")
    @classmethod
    def _normalize_input_file_types(cls, file_types: frozenset[str]) -> frozenset[str]:
        """
        Validate MIME types, lowercase them, and drop entries another entry covers.

        Args:
            file_types: The declared file types.

        Returns:
            frozenset[str]: The normalized file types.

        Raises:
            ValueError: If an entry is not a MIME type, a ``type/*`` family, or ``*/*``.
        """
        normalized = frozenset(file_type.strip().lower() for file_type in file_types)
        for file_type in normalized:
            kind, separator, subtype = file_type.partition("/")
            if (
                not separator
                or not kind
                or not subtype
                or "/" in subtype
                or ("*" in kind and file_type != ANY_FILE_TYPE)
                or ("*" in subtype and subtype != "*")
            ):
                raise ValueError(
                    f"Invalid file type '{file_type}'. Use a MIME type such as 'application/pdf', "
                    f"a family such as 'text/*', or '{ANY_FILE_TYPE}' for any file."
                )
        return frozenset(
            file_type
            for file_type in normalized
            if not any(
                other != file_type and _file_type_covers(accepted=other, file_type=file_type) for other in normalized
            )
        )

    @field_serializer("input_file_types")
    def _sorted_file_types(self, file_types: frozenset[str]) -> list[str]:
        """
        Serialize the file types in a deterministic order.

        Args:
            file_types: The file types to serialize.

        Returns:
            list[str]: The sorted file types.
        """
        return sorted(file_types)

    @field_serializer("input_modalities", "output_modalities")
    def _sorted_modality_combinations(self, combinations: frozenset[frozenset[PromptDataType]]) -> list[list[str]]:
        """
        Serialize the modality combinations into a deterministic wire form.

        ``frozenset`` has no order, so dumping it directly would emit an
        arbitrary permutation and make the payload unstable across processes —
        which matters because this model is the REST snapshot embedded in
        ``TargetInstance``, and because equal capabilities must produce equal
        payloads. Sorting each combination's data types and then sorting the
        combinations themselves removes that nondeterminism. Pydantic parses
        the result back into the same ``frozenset[frozenset]`` structure, so
        the round trip is lossless.

        Args:
            combinations: The modality combinations to serialize.

        Returns:
            list[list[str]]: The combinations as sorted lists of sorted data types.
        """
        return sorted(sorted(str(data_type) for data_type in combination) for combination in combinations)

    @computed_field(  # type: ignore[prop-decorator]
        description="Sorted unique input modality data types the target accepts (e.g., ['image_path', 'text'])",
    )
    @property
    def supported_input_modalities(self) -> list[str]:
        """
        Flattened, sorted unique input modality data types.

        The internal ``input_modalities`` models modality *combinations*
        (``frozenset[frozenset]``); API consumers use only per-piece modality
        checks, so this flattens the combinations into a sorted unique list.
        This projection is derived, not stored — validating the wire form
        rebuilds the combinations, and this property follows from them.

        Returns:
            list[str]: Sorted unique input modality data types.
        """
        return sorted({str(data_type) for combo in self.input_modalities for data_type in combo})

    @computed_field(  # type: ignore[prop-decorator]
        description="Sorted unique output modality data types the target produces (e.g., ['audio_path', 'text'])",
    )
    @property
    def supported_output_modalities(self) -> list[str]:
        """
        Flattened, sorted unique output modality data types.

        Returns:
            list[str]: Sorted unique output modality data types.
        """
        return sorted({str(data_type) for combo in self.output_modalities for data_type in combo})

    def accepts_input_file_type(self, *, file_type: str) -> bool:
        """
        Return whether ``input_file_types`` covers a file type.

        This does not check that ``binary_path`` input is supported.

        Args:
            file_type: A MIME type such as ``application/pdf``, or a family such as ``text/*``.

        Returns:
            bool: True if an accepted file type covers ``file_type``.
        """
        file_type = file_type.strip().lower()
        return any(_file_type_covers(accepted=accepted, file_type=file_type) for accepted in self.input_file_types)

    def includes(self, *, capability: CapabilityName) -> bool:
        """
        Return whether this target supports the given capability.

        Args:
            capability: The capability to check.

        Returns:
            bool: True if supported, otherwise False.
        """
        return bool(getattr(self, capability.value))
