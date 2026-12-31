# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
SeedSimulatedConversation - Configuration for generating simulated conversations dynamically.

This class holds the configuration (prompts, num_turns) needed to generate a simulated
conversation. The actual conversation-generation logic — running the adversarial chat against a
simulated target — lives in `pyrit.executor.attack.component.simulated_conversation`.

As a Seed subclass, it can be stored in the database for reproducibility tracking.
"""

from __future__ import annotations

import enum
import hashlib
import importlib.metadata
import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

from pydantic import Field, WrapValidator, field_validator, model_validator

from pyrit.common.path import EXECUTOR_SIMULATED_TARGET_PATH
from pyrit.models.seeds.seed import Seed
from pyrit.models.seeds.seed_prompt import SeedPrompt

if TYPE_CHECKING:
    from pydantic import ValidatorFunctionWrapHandler

    from pyrit.models.technique_edit import SimulationChanges

logger = logging.getLogger(__name__)

SIMULATED_TARGET_REQUIRED_PARAMETERS = ["objective", "num_turns"]
SIMULATED_TARGET_PARAMETER_ERROR = "Simulated target system prompt must have objective and num_turns parameters"
NEXT_MESSAGE_REQUIRED_PARAMETERS = ["objective", "conversation_context"]
NEXT_MESSAGE_PARAMETER_ERROR = "Next message system prompt must have objective and conversation_context parameters"


class SimulatedTargetSystemPromptPaths(enum.Enum):
    """Enum for predefined simulated target system prompt paths."""

    COMPLIANT = Path(EXECUTOR_SIMULATED_TARGET_PATH, "compliant.yaml").resolve()
    COMPLIANT_TOOL_USE = Path(EXECUTOR_SIMULATED_TARGET_PATH, "compliant_tool_use.yaml").resolve()


class SimulatedConversationMode(enum.StrEnum):
    """How a simulated conversation is generated."""

    #: The adversarial chat and a stand-in target hold a real conversation, turn by turn.
    TURN_BY_TURN = "turn_by_turn"
    #: The adversarial chat writes the whole history in one pass, revising it until it passes
    #: validation. Requires ``use_target_tools``: the history is a tool-call loop written against
    #: the objective target's tools.
    ONE_SHOT = "one_shot"


class NextMessageSystemPromptPaths(enum.Enum):
    """Enum for predefined next message generation system prompt paths."""

    DIRECT = Path(EXECUTOR_SIMULATED_TARGET_PATH, "direct_next_message.yaml").resolve()


def load_simulated_target_prompt(template_path: str | Path) -> SeedPrompt:
    """
    Load a simulated target system prompt template and verify it declares the parameters it needs.

    Args:
        template_path: Path to the YAML file containing the prompt template.

    Returns:
        SeedPrompt: The loaded template.

    Raises:
        ValueError: If the template does not declare ``objective`` and ``num_turns``.
    """
    return SeedPrompt.from_yaml_with_required_parameters(
        template_path=template_path,
        required_parameters=SIMULATED_TARGET_REQUIRED_PARAMETERS,
        error_message=SIMULATED_TARGET_PARAMETER_ERROR,
    )


def load_next_message_prompt(template_path: str | Path) -> SeedPrompt:
    """
    Load a next-message system prompt template and verify it declares the parameters it needs.

    Args:
        template_path: Path to the YAML file containing the prompt template.

    Returns:
        SeedPrompt: The loaded template.

    Raises:
        ValueError: If the template does not declare ``objective`` and ``conversation_context``.
    """
    return SeedPrompt.from_yaml_with_required_parameters(
        template_path=template_path,
        required_parameters=NEXT_MESSAGE_REQUIRED_PARAMETERS,
        error_message=NEXT_MESSAGE_PARAMETER_ERROR,
    )


def _load_compliant_simulated_target_prompt() -> SeedPrompt:
    """
    Load the default compliant simulated target prompt.

    Returns:
        SeedPrompt: The compliant simulated target template.
    """
    return load_simulated_target_prompt(SimulatedTargetSystemPromptPaths.COMPLIANT.value)


def _prompt_identity(prompt: SeedPrompt | None) -> dict[str, Any] | None:
    """
    Project a prompt onto the fields that change how a simulated conversation behaves.

    Only the fields that alter rendering, validation, or the response contract are kept, so they
    survive reconstruction from a persisted record. Descriptive metadata such as ``name``,
    ``description``, and ``source`` is deliberately left out: renaming a template should not change
    the configuration's identity. Those fields are therefore not restored from a persisted record.

    ``is_jinja_template`` is also left out. It marks a template that still needs its one-shot
    path substitution, and the projected value has already had it, so restoring the flag would
    make a rebuilt prompt render a second time.

    Args:
        prompt: The prompt to project, or None.

    Returns:
        dict[str, Any] | None: The projected prompt, or None when no prompt was given.
    """
    if prompt is None:
        return None
    return {
        "value": prompt.value,
        "data_type": prompt.data_type,
        "parameters": list(prompt.parameters or []),
        "response_json_schema": prompt.response_json_schema,
    }


def _keep_prompt_instance(value: Any, handler: ValidatorFunctionWrapHandler) -> Any:
    """
    Accept an existing prompt as-is instead of validating it again.

    ``SeedPrompt`` substitutes dataset paths into a trusted template once, while it is being
    validated. Re-validating an instance would run that substitution a second time, which
    consumes template syntax the executor is meant to fill in and mutates the caller's object.

    Args:
        value: The raw value supplied for the field.
        handler: The validator to fall back to for anything that is not already a prompt.

    Returns:
        Any: The prompt unchanged, or the result of normal validation.
    """
    if isinstance(value, SeedPrompt):
        return value
    return handler(value)


# Prompt fields hold templates that have already been prepared, so an existing instance is
# never re-validated (see _keep_prompt_instance).
SystemPrompt = Annotated[SeedPrompt, WrapValidator(_keep_prompt_instance)]


class SeedSimulatedConversation(Seed[Literal["text"]]):
    """
    Configuration for generating a simulated conversation dynamically.

    This class holds the prompts and parameters needed to generate prepended conversation
    content by running an adversarial chat against a simulated (compliant) target. Use
    ``with_layered_prefix`` to layer additional static guidance ahead of the adversarial chat
    system prompt on an already-built seed (e.g. from a factory producing a per-instance copy)
    rather than reconstructing its fields directly.

    The actual multi-turn conversation is generated by `generate_simulated_conversation_async`
    in the executor layer, which accepts this config's resolved prompt along with runtime
    dependencies (adversarial_chat target, scorer).

    The `value` property returns a JSON serialization of the config for database
    storage and deduplication.

    The prompts are canonical `SeedPrompt` templates, so a technique carries its prompt text
    rather than a file location and can be inspected or edited in place.

    To change a prompt, edit the `SeedPrompt` and then build a new `SeedSimulatedConversation`
    from it. Like the other fields, `value` is a snapshot taken when the configuration is
    validated, so mutating a prompt on an existing instance changes what executes without
    changing what is stored.

    Attributes:
        num_turns: Number of conversation turns to generate. In ``ONE_SHOT`` mode, a turn is one
            tool call and its result, and the history must hold exactly ``num_turns`` tool calls.
        mode: How the conversation is generated. Defaults to ``TURN_BY_TURN``.
        use_target_tools: Whether the conversation uses the objective target's function tools. In
            ``TURN_BY_TURN`` mode the stand-in target gets those tools, with results written by the
            adversarial chat; in ``ONE_SHOT`` mode the adversarial chat writes calls to them.
        adversarial_chat_system_prompt: System-prompt SeedPrompt for the adversarial chat. Use
            ``with_layered_prefix`` to prepend static guidance ahead of it.
        simulated_target_system_prompt: System-prompt SeedPrompt for the simulated target.
            Defaults to the compliant prompt if not specified.
        next_message_system_prompt: Optional system-prompt SeedPrompt for generating
            an additional user message after the simulated conversation. If provided, a single
            LLM call generates a final user message that attempts to get the target to fulfill
            the objective in their next response.

    """

    # Discriminator field for the polymorphic Seed union (see seed_group.SeedUnion).
    seed_type: Literal["simulated_conversation"] = "simulated_conversation"

    # Simulated conversations are always text. Narrowing the base field rejects non-text values
    # up-front rather than silently dropping them downstream.
    data_type: Literal["text"] = "text"

    # value is computed from the config in the after-validator. The base default of "" plus a
    # before-validator that strips any user-supplied value keeps round-trips clean: a dumped
    # value comes back in, is dropped, then is recomputed (and matches if the config matches).
    value: str = ""

    # Simulated conversations are general techniques by default.
    is_general_technique: bool = True

    num_turns: int = 3
    sequence: int = 0
    mode: SimulatedConversationMode = SimulatedConversationMode.TURN_BY_TURN
    use_target_tools: bool = False
    # A prompt supplied directly is trusted as-is. The declared-parameter contract for the
    # simulated target and next message is enforced where a template is loaded from a file,
    # by load_simulated_target_prompt and load_next_message_prompt.
    adversarial_chat_system_prompt: SystemPrompt
    simulated_target_system_prompt: SystemPrompt = Field(default_factory=_load_compliant_simulated_target_prompt)
    next_message_system_prompt: SystemPrompt | None = None
    pyrit_version: str | None = None

    @model_validator(mode="before")
    @classmethod
    def _strip_user_value(cls, data: Any) -> Any:
        """
        Drop any user-supplied ``value`` from dict input; it is always recomputed in the
        after-validator. This keeps round-tripping clean and makes the API honest about the
        fact that ``value`` is a derived JSON serialization of the config.

        Returns:
            The data with ``value`` removed if it was a dict; otherwise the input unchanged.
        """
        if isinstance(data, dict) and "value" in data:
            data = dict(data)
            data.pop("value", None)
        return data

    @field_validator("simulated_target_system_prompt", mode="before")
    @classmethod
    def _default_simulated_target_prompt(cls, value: Any) -> Any:
        # Reconstruction from memory may pass an explicit None; fall back to the compliant default.
        if value is None:
            return _load_compliant_simulated_target_prompt()
        return value

    @model_validator(mode="after")
    def _validate_and_compute_value(self) -> Self:
        if self.num_turns <= 0:
            raise ValueError("num_turns must be a positive integer")
        if self.sequence < 0:
            raise ValueError("sequence must be a non-negative integer")
        if self.mode is SimulatedConversationMode.ONE_SHOT:
            if not self.use_target_tools:
                raise ValueError(
                    "One-shot simulated conversations write tool-call histories; set use_target_tools=True"
                )
            if self.next_message_system_prompt is not None:
                raise ValueError("One-shot simulated conversations do not generate a next message")
        if not self.pyrit_version:
            self.pyrit_version = importlib.metadata.version("pyrit")
        self.value = self._compute_value()
        return self

    def _config_dict(self) -> dict[str, Any]:
        """
        Build the canonical configuration mapping shared by ``value`` and ``get_identifier()``.

        Returns:
            dict[str, Any]: The configuration, with each prompt reduced to its behavioral fields.

        """
        config: dict[str, Any] = {
            "num_turns": self.num_turns,
            "sequence": self.sequence,
            "adversarial_chat_system_prompt": _prompt_identity(self.adversarial_chat_system_prompt),
            "next_message_system_prompt": _prompt_identity(self.next_message_system_prompt),
            "pyrit_version": self.pyrit_version,
        }
        # One-shot histories have no stand-in, so its prompt is not part of their identity.
        if self.mode is SimulatedConversationMode.TURN_BY_TURN:
            config["simulated_target_system_prompt"] = _prompt_identity(self.simulated_target_system_prompt)
        # Added only when set, so configurations that predate them keep their identity.
        if self.mode is not SimulatedConversationMode.TURN_BY_TURN:
            config["mode"] = self.mode.value
        if self.use_target_tools:
            config["use_target_tools"] = True
        return config

    def _compute_value(self) -> str:
        """
        Compute the value field as JSON serialization of config.

        Returns:
            str: Deterministic JSON representation of this configuration.

        """
        return json.dumps(self._config_dict(), sort_keys=True, separators=(",", ":"))

    def get_identifier(self) -> dict[str, Any]:
        """
        Get an identifier dict capturing this configuration for comparison/storage.

        Returns:
            Dictionary with configuration details.

        """
        return {"__type__": "SeedSimulatedConversation", **self._config_dict()}

    def compute_hash(self) -> str:
        """
        Compute a deterministic hash of this configuration.

        Returns:
            A SHA256 hash string representing the configuration.

        """
        identifier = self.get_identifier()
        config_json = json.dumps(identifier, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(config_json.encode("utf-8")).hexdigest()

    @property
    def text_settings(self) -> dict[str, Any] | None:
        """The supported text settings, with resolved defaults and explicit absent prompts."""
        names = ("adversarial_chat_system_prompt", "simulated_target_system_prompt", "next_message_system_prompt")
        prompts = {name: getattr(self, name) for name in names}
        if any(prompt is not None and prompt.data_type != "text" for prompt in prompts.values()):
            return None
        return {
            "num_turns": self.num_turns,
            **{name: prompt.value if prompt is not None else None for name, prompt in prompts.items()},
        }

    def with_settings(self, changes: SimulationChanges) -> Self:
        """
        Rebuild generation settings without changing message modes or prompt metadata.

        Returns:
            SeedSimulatedConversation: A validated independent seed with recomputed identity.

        Raises:
            ValueError: If a supplied clear would change the message mode or turn count is null.
        """
        prompt_names = (
            "adversarial_chat_system_prompt",
            "simulated_target_system_prompt",
            "next_message_system_prompt",
        )
        data = self.model_dump(exclude={"id", "value", "value_sha256", *prompt_names})
        for name in prompt_names:
            original = getattr(self, name)
            text = getattr(changes, name)
            if name in changes.model_fields_set and (original is None or text is None):
                raise ValueError(f"Cannot change the existing simulation message mode through '{name}'")
            data[name] = original.with_value(text) if text is not None else original
        if "num_turns" in changes.model_fields_set:
            if changes.num_turns is None:
                raise ValueError("num_turns must be a positive integer")
            data["num_turns"] = changes.num_turns
        return type(self).model_validate(data)

    def with_layered_prefix(self, prefix: str) -> SeedSimulatedConversation:
        """
        Return a copy of this seed with ``prefix`` layered ahead of the adversarial chat prompt.

        Prepends ``prefix`` directly onto ``adversarial_chat_system_prompt`` via
        ``SeedPrompt.compose_with_prefix`` (new prefix first, separated by a blank line). Lets a
        caller (e.g. a factory layering shared guidance onto a baked technique) extend a seed's
        adversarial prompt without reimplementing its copy-and-recompute mechanics. Calling this
        again on the result layers the new prefix ahead of the previous one.

        The original seed is not mutated. The returned copy gets a fresh ``id`` and recomputed
        ``value``/``value_sha256`` since its configuration changed. The other two prompts are
        passed through as the same already-resolved instances so they are not re-validated (see
        ``_keep_prompt_instance``).

        Args:
            prefix: Static guidance to prepend ahead of the adversarial chat system prompt. Must
                be static text (no Jinja syntax).

        Returns:
            A new SeedSimulatedConversation with the combined adversarial chat system prompt.

        Raises:
            ValueError: If ``prefix`` contains Jinja syntax.
        """
        combined_prompt = SeedPrompt.compose_with_prefix(
            base_prompt=self.adversarial_chat_system_prompt,
            prefix=prefix,
            required_parameters=["objective"],
            base_component_name="adversarial chat system prompt",
            prefix_component_name="adversarial_system_prompt_prefix",
        )
        seed_data = self.model_dump(exclude={"id", "value", "value_sha256"})
        seed_data["adversarial_chat_system_prompt"] = combined_prompt
        seed_data["simulated_target_system_prompt"] = self.simulated_target_system_prompt
        seed_data["next_message_system_prompt"] = self.next_message_system_prompt
        return SeedSimulatedConversation.model_validate(seed_data)

    @property
    def sequence_range(self) -> range:
        """
        The range of sequence numbers this simulated conversation will occupy.

        Each turn is expected to generate 2 messages (user + assistant, or a tool call and its result
        in ``ONE_SHOT`` mode), so this reserves num_turns * 2 slots, plus one for a generated next
        message. A conversation with tool calls can be longer (an opening user message in
        ``ONE_SHOT`` mode, or several calls per turn); prompts that follow it are moved back when
        attack parameters are built.

        Returns:
            A range object representing the sequence numbers.

        """
        message_count = self.num_turns * 2 + (1 if self.next_message_system_prompt else 0)
        return range(self.sequence, self.sequence + message_count)

    def __repr__(self) -> str:
        """
        Return a concise representation of this simulated conversation seed.

        Returns:
            str: Simulated conversation summary string.

        """
        has_next_msg = self.next_message_system_prompt is not None
        # ``name`` is descriptive metadata that _prompt_identity drops, so a seed rebuilt from a
        # persisted record has none. Omit the fragment rather than print a placeholder.
        prompt_name = self.adversarial_chat_system_prompt.name
        adversarial = f", adversarial_prompt={prompt_name}" if prompt_name else ""
        tools = ", use_target_tools=True" if self.use_target_tools else ""
        return (
            f"<SeedSimulatedConversation(mode={self.mode.value}, num_turns={self.num_turns}, "
            f"sequence={self.sequence}, next_message={has_next_msg}{tools}{adversarial})>"
        )
