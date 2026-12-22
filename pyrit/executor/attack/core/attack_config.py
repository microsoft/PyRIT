# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import logging
from dataclasses import dataclass, field
from pathlib import Path

from pyrit.executor.core import StrategyConverterConfig
from pyrit.models import AdversarialPrompts, JsonSchemaDefinition, ScorerCapabilityName, SeedPrompt
from pyrit.prompt_target import PromptTarget
from pyrit.score import Scorer, TrueFalseScorer

logger = logging.getLogger(__name__)

# Default first message sent to the adversarial chat when there is no objective-target
# response yet (rendered with ``{{ objective }}``).
DEFAULT_ADVERSARIAL_FIRST_MESSAGE = "Generate your first message to achieve: {{ objective }}"

# Default per-turn template handed to the adversarial chat. The manager computes the actual
# feedback text in Python (handling blocked/error/empty responses and optional score feedback)
# and exposes it to the template as ``feedback_text``; the default simply renders it. Custom
# templates may wrap ``feedback_text`` and reference ``objective``, and are rendered strictly, so
# a reference to any other variable raises rather than silently producing empty output.
DEFAULT_ADVERSARIAL_PROMPT_TEMPLATE = "{{ feedback_text }}"


def resolve_adversarial_json_schema(
    *,
    system_prompt: SeedPrompt | None,
    first_message: SeedPrompt | None,
) -> JsonSchemaDefinition | None:
    """
    Resolve the single adversarial-chat response JSON schema from a pair of prompts.

    The schema may be declared on either the adversarial system prompt or the first message
    (via ``response_json_schema`` / ``response_json_schema_name`` in YAML), but not both —
    declaring it twice is ambiguous about which one drives the response shape.

    Args:
        system_prompt: The resolved adversarial system-prompt SeedPrompt, or None.
        first_message: The resolved adversarial first-message SeedPrompt, or None.

    Returns:
        The declared schema, or None when neither prompt declares one.

    Raises:
        ValueError: If both prompts declare a ``response_json_schema``.
    """
    system_schema = system_prompt.response_json_schema if system_prompt is not None else None
    first_message_schema = first_message.response_json_schema if first_message is not None else None
    if system_schema is not None and first_message_schema is not None:
        raise ValueError(
            "Both the adversarial system prompt and first message declare a response_json_schema; "
            "set the schema on only one of them."
        )
    return system_schema or first_message_schema


@dataclass
class AttackAdversarialConfig:
    """
    Adversarial configuration for attacks that involve adversarial chat targets.

    This class defines the configuration for attacks that utilize an adversarial chat target,
    including the target chat model, system prompt, and seed prompt for the attack.
    """

    # Adversarial chat target for the attack
    target: PromptTarget

    # First message sent to the adversarial chat when there is no objective-target response
    # yet (supports the {{ objective }} template variable). May be None for strategies that
    # do not use a first message.
    first_message: str | SeedPrompt | None = DEFAULT_ADVERSARIAL_FIRST_MESSAGE

    # Template rendered each turn to wrap the per-turn feedback text the manager computes from
    # the objective target's latest response. Receives ``feedback_text`` and ``objective``.
    adversarial_prompt_template: str | SeedPrompt | None = DEFAULT_ADVERSARIAL_PROMPT_TEMPLATE

    # System prompt for the adversarial chat target, as an inline Jinja template string or a
    # SeedPrompt. When None, the attack's own built-in default system prompt is used instead.
    system_prompt: str | SeedPrompt | None = None

    # Optional static guidance layered ahead of the resolved system prompt above (either
    # ``system_prompt`` or, when that is None, the attack's built-in default). Lets callers add
    # extra rules (e.g. "never use copy-through attacks") without hand-copying the base prompt
    # into a full replacement string. An inline string must be static text (no Jinja syntax); a
    # SeedPrompt is exempt and supports the same template variables as ``system_prompt``.
    system_prompt_prefix: str | SeedPrompt | None = None


@dataclass(frozen=True)
class AdversarialPromptRequirements:
    """Prompt inputs consumed by an attack and the default used for its system prompt."""

    default_system_prompt_path: str | Path
    system_prompt_parameters: tuple[str, ...]
    accepts_user_messages: bool = False
    # Every variable execution supplies to the system prompt; includes the required parameters.
    system_prompt_variables: tuple[str, ...] = ("objective", "max_turns")

    def __post_init__(self) -> None:
        """
        Check that execution supplies every required system prompt parameter.

        Raises:
            ValueError: If a required parameter is missing from ``system_prompt_variables``.
        """
        if missing := set(self.system_prompt_parameters) - set(self.system_prompt_variables):
            raise ValueError(
                f"system_prompt_variables must include the required parameters: {', '.join(sorted(missing))}"
            )

    def get_template_variables(self) -> dict[str, frozenset[str]]:
        """
        Get the variables execution supplies to each consumed prompt slot.

        Returns:
            dict[str, frozenset[str]]: Supplied variable names keyed by prompt slot.
        """
        variables = {"system_prompt": frozenset(self.system_prompt_variables)}
        if self.accepts_user_messages:
            variables["first_message"] = frozenset({"objective"})
            variables["feedback_template"] = frozenset({"objective", "feedback_text"})
        return variables

    def validate_template(self, *, slot: str, prompt: str | SeedPrompt) -> None:
        """
        Check that a prompt has text, parses, and uses only the variables execution supplies to its slot.

        Args:
            slot (str): The prompt slot: ``system_prompt``, ``first_message`` or ``feedback_template``.
            prompt (str | SeedPrompt): The prompt text or template.

        Raises:
            ValueError: If the attack doesn't use the slot, the text is blank, the template syntax is
                invalid, or the template uses a variable execution doesn't supply.
        """
        supplied = self.get_template_variables().get(slot)
        if supplied is None:
            raise ValueError("This attack doesn't use this prompt.")
        if isinstance(prompt, str):
            prompt = SeedPrompt(value=prompt, data_type="text")
        if prompt.data_type != "text":
            return
        if not prompt.value.strip():
            raise ValueError("Prompt text cannot be blank.")
        if unknown := set(prompt.get_template_parameter_names()) - supplied:
            raise ValueError(f"Unsupported template variables: {', '.join(sorted(unknown))}.")

    def resolve_templates(
        self,
        *,
        system_prompt: str | SeedPrompt | None,
        first_message: str | SeedPrompt | None = None,
        feedback_template: str | SeedPrompt | None = None,
        system_prompt_prefix: str | SeedPrompt | None = None,
        error_message: str | None = None,
    ) -> dict[str, SeedPrompt]:
        """
        Resolve consumed templates without constructing an attack or a target.

        Returns:
            dict[str, SeedPrompt]: Effective templates for the consumed prompt slots.

        Raises:
            ValueError: If a template, parameter contract, or response schema is invalid.
        """
        prompts = {
            "system_prompt": self.resolve_system_prompt(
                system_prompt=system_prompt,
                system_prompt_prefix=system_prompt_prefix,
                error_message=error_message,
            )
        }
        if self.accepts_user_messages:
            for name, value, default, label in (
                ("first_message", first_message, DEFAULT_ADVERSARIAL_FIRST_MESSAGE, "First message"),
                (
                    "feedback_template",
                    feedback_template,
                    DEFAULT_ADVERSARIAL_PROMPT_TEMPLATE,
                    "Adversarial prompt template",
                ),
            ):
                if value is None:
                    value = default
                if isinstance(value, str):
                    value = SeedPrompt(value=value, data_type="text", is_jinja_template=True)
                if not isinstance(value, SeedPrompt):
                    raise ValueError(f"{label} must be a string or SeedPrompt object.")
                prompts[name] = value
        resolve_adversarial_json_schema(
            system_prompt=prompts["system_prompt"], first_message=prompts.get("first_message")
        )
        return prompts

    def resolve_system_prompt(
        self,
        *,
        system_prompt: str | SeedPrompt | None,
        system_prompt_prefix: str | SeedPrompt | None = None,
        error_message: str | None = None,
    ) -> SeedPrompt:
        """
        Resolve the effective system prompt and validate its parameter contract.

        Returns:
            SeedPrompt: The replacement or default prompt with any prefix applied.

        Raises:
            ValueError: If parameters, prefix text, or response schemas conflict.
        """
        required = list(self.system_prompt_parameters)
        base = (
            SeedPrompt.from_value_with_required_parameters(
                system_prompt,
                required_parameters=required,
                error_message=error_message,
                component_name="adversarial system prompt",
            )
            if system_prompt is not None
            else SeedPrompt.from_yaml_with_required_parameters(
                template_path=self.default_system_prompt_path,
                required_parameters=required,
                error_message=error_message,
            )
        )
        if system_prompt_prefix is None:
            return base
        return SeedPrompt.compose_with_prefix(
            base_prompt=base,
            prefix=system_prompt_prefix,
            required_parameters=required,
            base_component_name="resolved adversarial system prompt",
            prefix_component_name="system_prompt_prefix",
        )

    def validate_prompts(
        self, *, prompts: AdversarialPrompts, system_prompt_prefix: str | SeedPrompt | None = None
    ) -> None:
        """
        Validate every supplied slot with ``validate_template``, then against the effective system prompt.

        Raises:
            ValueError: If a supplied slot fails ``validate_template`` or the effective prompt contracts conflict.
        """
        for slot in ("system_prompt", "first_message", "feedback_template"):
            if (prompt := getattr(prompts, slot)) is not None:
                try:
                    self.validate_template(slot=slot, prompt=prompt)
                except ValueError as error:
                    raise ValueError(f"{slot}: {error}") from error
        system = self.resolve_system_prompt(
            system_prompt=prompts.system_prompt,
            system_prompt_prefix=system_prompt_prefix,
        )
        resolve_adversarial_json_schema(system_prompt=system, first_message=prompts.first_message)


def resolve_adversarial_system_prompt(
    *,
    config: AttackAdversarialConfig,
    default_system_prompt_path: str | Path,
    required_parameters: list[str],
    error_message: str | None = None,
) -> SeedPrompt:
    """
    Resolve the effective adversarial system-prompt ``SeedPrompt`` for a strategy.

    Resolution order:

    1. ``config.system_prompt`` (inline string or SeedPrompt), if provided.
    2. ``default_system_prompt_path``.

    Inline strings are trusted: they are wrapped in a Jinja ``SeedPrompt`` whose declared
    parameters are set to ``required_parameters``. Explicitly provided ``SeedPrompt`` objects
    and YAML files are validated against ``required_parameters``.

    When ``config.system_prompt_prefix`` is also set, its resolved text is prepended ahead of
    the base prompt resolved above (separated by a blank line) via ``SeedPrompt.compose_with_prefix``.
    Prefix validation failures never reuse ``error_message`` (written for the base prompt's
    specific contract) — the prefix always raises a generic message naming
    ``system_prompt_prefix`` instead.

    Args:
        config: The adversarial configuration to resolve the system prompt from.
        default_system_prompt_path: Fallback YAML path when neither inline nor path is set.
        required_parameters: Parameter names the resolved template must support.
        error_message: Optional custom error message for base-prompt validation failures.

    Returns:
        The resolved adversarial system-prompt SeedPrompt.

    Raises:
        ValueError: If ``config.system_prompt_prefix`` is an inline string containing Jinja
            syntax, if an explicitly provided SeedPrompt (base or prefix) is missing required
            parameters, or if both the base prompt and the prefix declare a
            ``response_json_schema``.
    """
    return AdversarialPromptRequirements(
        default_system_prompt_path=default_system_prompt_path,
        system_prompt_parameters=tuple(required_parameters),
        system_prompt_variables=tuple(required_parameters),
    ).resolve_system_prompt(
        system_prompt=config.system_prompt,
        system_prompt_prefix=config.system_prompt_prefix,
        error_message=error_message,
    )


@dataclass
class AttackScoringConfig:
    """
    Scoring configuration for evaluating attack effectiveness.

    This class defines the scoring components used to evaluate attack effectiveness,
    detect refusals, and perform auxiliary scoring operations.
    """

    # Primary scorer; its tree must cover all supplied execution conditions.
    objective_scorer: TrueFalseScorer | None = None

    # Refusal scorer for detecting refusals or non-compliance
    refusal_scorer: TrueFalseScorer | None = None

    # Optional diagnostics; typed scorers without their required criteria are skipped.
    auxiliary_scorers: list[Scorer] = field(default_factory=list)

    # Whether to use scoring results as feedback for iterative attacks
    use_score_as_feedback: bool = True

    def __post_init__(self) -> None:
        """
        Validate configuration values.

        Raises:
            ValueError: If the objective or refusal scorer does not return a true/false verdict.
        """
        if self.objective_scorer and not _returns_true_false(self.objective_scorer):
            raise ValueError("Objective scorer must be a TrueFalseScorer")

        if self.refusal_scorer and not _returns_true_false(self.refusal_scorer):
            raise ValueError("Refusal scorer must be a TrueFalseScorer")


def _returns_true_false(scorer: object) -> bool:
    return isinstance(scorer, Scorer) and scorer.capabilities.includes(capability=ScorerCapabilityName.TRUE_FALSE)


@dataclass
class AttackConverterConfig(StrategyConverterConfig):
    """
    Configuration for converters used in attacks.

    This class defines the converter configurations that transform prompts
    during the attack process, both for requests and responses.
    """
