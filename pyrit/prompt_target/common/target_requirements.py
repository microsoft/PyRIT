# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyrit.models import RequirementSummary
from pyrit.prompt_target.common.target_capabilities import CapabilityName

if TYPE_CHECKING:
    from pyrit.models import PromptDataType, TargetCapabilities
    from pyrit.prompt_target.common.prompt_target import PromptTarget

#: What each capability gives a consumer, as a phrase that completes "a target with ...".
_CAPABILITY_PHRASES: dict[CapabilityName, str] = {
    CapabilityName.MULTI_TURN: "multi-turn conversations",
    CapabilityName.MULTI_MESSAGE_PIECES: "several pieces in one message",
    CapabilityName.JSON_SCHEMA: "JSON schema output",
    CapabilityName.JSON_OUTPUT: "JSON output",
    CapabilityName.EDITABLE_HISTORY: "editable conversation history",
    CapabilityName.SYSTEM_PROMPT: "system prompts",
    CapabilityName.STREAMING_AUDIO: "streaming audio",
    CapabilityName.PREFILL: "assistant prefill",
    CapabilityName.TEMPERATURE: "temperature control",
    CapabilityName.LOGPROBS: "token log probabilities",
    CapabilityName.GRAMMAR: "grammar-constrained output",
    CapabilityName.WEB_SEARCH: "web search",
    CapabilityName.FUNCTION_TOOLS: "function tools",
    CapabilityName.RESPONSES: "replies to its requests",
}


def _describe_modalities(*, direction: str, combo: frozenset[PromptDataType]) -> RequirementSummary:
    """
    Describe one required modality combination, such as text and image input in one message.

    Returns:
        RequirementSummary: The combination's name and description.
    """
    ordered = sorted(combo)
    labels = [
        "file" if data_type == "binary_path" else data_type.removesuffix("_path").replace("_", " ")
        for data_type in ordered
    ]
    if len(labels) == 1:
        description = f"{labels[0]} {direction}"
    else:
        description = f"{', '.join(labels[:-1])} and {labels[-1]} {direction} in one message"
    return RequirementSummary(name=f"{direction}:{'+'.join(ordered)}", description=description)


@dataclass(frozen=True)
class TargetRequirements:
    """
    Declarative description of what a consumer (attack, converter, scorer)
    requires from a target.

    The single source of truth for capability names is the
    ``CapabilityName`` enum; this class is simply a typed wrapper
    around the set of capabilities a consumer needs.

    Two tiers of requirement are supported:

    * ``required`` \u2014 satisfied either by native support on the target or
      by an available configured adapter and an ``ADAPT`` entry in the
      target's ``CapabilityHandlingPolicy``. Use this when the consumer only
      needs the behavior to appear on the wire.
    * ``native_required`` \u2014 must be natively supported. Adaptation is
      rejected. Use this when adaptation would silently change the
      consumer's semantics (e.g. an attack that depends on the target
      remembering prior turns, where history-squash normalization would
      collapse the conversation into a single prompt).

    Modality requirements are also supported:

    * ``required_input_modalities`` — each entry is a frozenset of
      ``PromptDataType`` values the consumer needs the target to
      accept. At least one of the target's input modality combos must be
      a superset of each required combo.
    * ``required_output_modalities`` — same semantics for outputs.
    * ``required_input_file_types`` — MIME types (such as ``application/pdf``)
      the consumer sends as ``binary_path`` files. The target must accept
      ``binary_path`` input, and its ``input_file_types`` must cover each type.
    """

    required: frozenset[CapabilityName] = field(default_factory=frozenset)
    native_required: frozenset[CapabilityName] = field(default_factory=frozenset)
    required_input_modalities: frozenset[frozenset[PromptDataType]] = field(default_factory=frozenset)
    required_output_modalities: frozenset[frozenset[PromptDataType]] = field(default_factory=frozenset)
    required_input_file_types: frozenset[str] = field(default_factory=frozenset)

    @classmethod
    def combine(cls, *requirements: TargetRequirements) -> TargetRequirements:
        """
        Merge the requirements of several consumers that share one target.

        Each field is the union of every consumer's. A capability that must be native leaves
        ``required``, since native support already satisfies it.

        Args:
            *requirements (TargetRequirements): The consumers' requirements.

        Returns:
            TargetRequirements: Requirements a target meets only when it meets every consumer's.

        Raises:
            TypeError: If an item is not exactly ``TargetRequirements``. A subclass validates
                with its own rule, which a field-wise union would drop.
        """
        if any(type(item) is not TargetRequirements for item in requirements):
            raise TypeError("TargetRequirements.combine accepts only TargetRequirements instances, not subclasses.")
        native_required = frozenset().union(*(item.native_required for item in requirements))
        return TargetRequirements(
            required=frozenset().union(*(item.required for item in requirements)) - native_required,
            native_required=native_required,
            required_input_modalities=frozenset().union(*(item.required_input_modalities for item in requirements)),
            required_output_modalities=frozenset().union(*(item.required_output_modalities for item in requirements)),
            required_input_file_types=frozenset().union(*(item.required_input_file_types for item in requirements)),
        )

    def check(self, *, target: PromptTarget) -> list[str]:
        """
        Return requirement failures without raising for a target mismatch.

        Calls the consumer's validation method so subclass rules remain in effect.
        Other exception types propagate.

        Args:
            target (PromptTarget): The target to check.

        Returns:
            list[str]: Validation messages, or an empty list when compatible.
        """
        try:
            self.validate(target=target)
        except ValueError as exc:
            return [str(exc)]
        return []

    def validate(self, *, target: PromptTarget) -> None:
        """
        Validate that ``target`` can satisfy every declared requirement.

        All violations across both tiers are collected and reported in a
        single ``ValueError`` so callers see every missing capability at
        once, not just the first one.

        Args:
            target (PromptTarget): The target to validate against.

        Raises:
            ValueError: If any ``native_required`` capability is not natively
                supported, or if any ``required`` capability is not supported
                natively and cannot be handled by its configured adapters and policy,
                or if the target's modalities do not satisfy
                ``required_input_modalities`` / ``required_output_modalities``,
                or if it does not accept a ``required_input_file_types`` file type.
        """
        errors: list[str] = [
            f"Target must natively support '{capability.value}'; adaptation is not acceptable for this consumer."
            for capability in sorted(self.native_required, key=lambda c: c.value)
            if not target.configuration.includes(capability=capability)
        ]

        for capability in sorted(self.required, key=lambda c: c.value):
            try:
                target.configuration.ensure_can_handle(capability=capability)
            except ValueError as exc:
                errors.append(str(exc))

        errors.extend(
            self._check_modalities(
                required=self.required_input_modalities,
                supported=target.configuration.capabilities.input_modalities,
                direction="input",
            )
        )
        errors.extend(
            self._check_modalities(
                required=self.required_output_modalities,
                supported=target.configuration.capabilities.output_modalities,
                direction="output",
            )
        )
        errors.extend(self._check_file_types(capabilities=target.configuration.capabilities))

        if errors:
            raise ValueError(
                f"Target does not satisfy {len(errors)} required capability(ies):\n"
                + "\n".join(f"  - {e}" for e in errors)
            )

    def describe(self) -> list[RequirementSummary]:
        """
        Name and describe each requirement, for the catalog to show before a run.

        Describing a requirement never compares it with a target; only ``check`` and ``validate`` do.

        Returns:
            list[RequirementSummary]: Natively required capabilities, then other required
                capabilities, input and output modality combinations, and input file types;
                empty when nothing is required.
        """
        summaries = [
            RequirementSummary(
                name=capability.value, description=f"native support for {_CAPABILITY_PHRASES[capability]}"
            )
            for capability in sorted(self.native_required, key=lambda c: c.value)
        ]
        summaries.extend(
            RequirementSummary(name=capability.value, description=_CAPABILITY_PHRASES[capability])
            for capability in sorted(self.required - self.native_required, key=lambda c: c.value)
        )
        for direction, combos in (
            ("input", self.required_input_modalities),
            ("output", self.required_output_modalities),
        ):
            summaries.extend(
                _describe_modalities(direction=direction, combo=combo) for combo in sorted(combos, key=sorted)
            )
        summaries.extend(
            RequirementSummary(name=f"input_file_type:{file_type}", description=f"{file_type} file input")
            for file_type in sorted(self.required_input_file_types)
        )
        return summaries

    @staticmethod
    def _check_modalities(
        *,
        required: frozenset[frozenset[PromptDataType]],
        supported: frozenset[frozenset[PromptDataType]],
        direction: str,
    ) -> list[str]:
        """Return error strings for each required modality combo not covered by *supported*."""
        return [
            f"Target must support {direction} modality {{{', '.join(sorted(combo))}}}; "
            f"supported: {[sorted(s) for s in sorted(supported, key=lambda s: sorted(s))]}."
            for combo in sorted(required, key=lambda c: sorted(c))
            if not any(combo <= sup for sup in supported)
        ]

    def _check_file_types(self, *, capabilities: TargetCapabilities) -> list[str]:
        """Return error strings for each required file type the target does not accept."""
        if not self.required_input_file_types:
            return []
        accepts_files = any("binary_path" in combo for combo in capabilities.input_modalities)
        accepted = sorted(capabilities.input_file_types) if accepts_files else []
        return [
            f"Target must accept {file_type} files; accepted file types: {accepted}."
            for file_type in sorted(self.required_input_file_types)
            if not accepts_files or not capabilities.accepts_input_file_type(file_type=file_type)
        ]


def _build_chat_target_requirements() -> TargetRequirements:
    """
    Build the requirements for a chat-style target (multi-turn with editable history).

    Returns:
        TargetRequirements: The requirements for a chat-style target.
    """
    return TargetRequirements(required=frozenset({CapabilityName.MULTI_TURN, CapabilityName.EDITABLE_HISTORY}))


CHAT_TARGET_REQUIREMENTS: TargetRequirements = _build_chat_target_requirements()
"""
Standard requirements for a chat-style target: must support multi-turn conversations
with an editable history. Consumers validate their target against
these requirements at construction time.
"""
