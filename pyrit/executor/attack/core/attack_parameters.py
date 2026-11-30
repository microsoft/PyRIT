# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, TypeVar

from pyrit.exceptions import AdversarialChatResponseBlockedException
from pyrit.executor.attack.core.attack_preparation import AttackPreparationFailure, AttackPreparationFailureKind
from pyrit.models import (
    AttackSeedGroup,
    ConversationReference,
    Message,
    ScoringExpectation,
    SeedGroup,
    SimulatedConversationMode,
)

if TYPE_CHECKING:
    import uuid

    from pyrit.models import SeedUnion, ToolDefinition
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import TrueFalseScorer

AttackParamsT = TypeVar("AttackParamsT", bound="AttackParameters")


@dataclass(frozen=True)
class AttackParameters:
    """
    Immutable parameters for attack execution.

    This class defines the standard contract for attack parameters. All attacks
    at a given level of the hierarchy share the same parameter signature.

    Attacks that don't accept certain parameters should use the `excluding()` factory
    to create a derived params type without those fields. Attacks that need additional
    parameters should extend this class with new fields.
    """

    # Natural-language description of what the attack tries to achieve (required)
    objective: str

    # Optional message to send to the objective target (overrides objective if provided)
    next_message: Message | None = None

    # Conversation that is automatically prepended to the target model
    prepended_conversation: list[Message] | None = None

    # Additional labels that can be applied to the prompts throughout the attack
    memory_labels: dict[str, str] | None = field(default_factory=dict)
    operation_id: uuid.UUID | None = None

    # Harm categories targeted by this attack, derived from the seed group's
    # seeds. Stamped onto the produced AttackResult.
    targeted_harm_categories: list[str] = field(default_factory=list)

    # Conversations used to prepare this attack before its context was created.
    source_conversations: frozenset[ConversationReference] = field(default_factory=frozenset)

    # Per-execution scoring criteria, supplied directly or by seed preparation.
    expectation: ScoringExpectation | None = None

    def __str__(self) -> str:
        """Return a nicely formatted string representation of the attack parameters."""
        lines = [f"{self.__class__.__name__}:"]
        lines.append(f"  objective: {self.objective}")
        if self.expectation is not None:
            lines.append(f"  expectation: {self.expectation}")

        if self.next_message is not None:
            piece_count = len(self.next_message.message_pieces)
            msg_value = self.next_message.get_value()
            # Truncate long messages for display
            if len(msg_value) > 100:
                msg_value = msg_value[:100] + "..."
            lines.append(f"  next_message: ({piece_count} piece(s)) {msg_value}")
        else:
            lines.append("  next_message: None")

        if self.prepended_conversation:
            lines.append(f"  prepended_conversation: {len(self.prepended_conversation)} message(s)")
            for i, msg in enumerate(self.prepended_conversation):
                role = msg.api_role if hasattr(msg, "api_role") else "unknown"
                piece_count = len(msg.message_pieces)
                value = msg.get_value()
                if len(value) > 60:
                    value = value[:60] + "..."
                lines.append(f"    [{i}] {role} ({piece_count} piece(s)): {value}")
        else:
            lines.append("  prepended_conversation: None")

        if self.memory_labels:
            lines.append(f"  memory_labels: {self.memory_labels}")

        return "\n".join(lines)

    @classmethod
    async def from_seed_group_async(
        cls: type[AttackParamsT],
        *,
        seed_group: AttackSeedGroup,
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | None = None,
        objective_target: PromptTarget | None = None,
        **overrides: Any,
    ) -> AttackParamsT:
        """
        Create an AttackParameters instance from a AttackSeedGroup.

        Extracts standard fields from the seed group and applies any overrides.
        If the seed_group has a simulated conversation config,
        generates the simulated conversation using the provided adversarial_chat and scorer.
        A simulated conversation that uses the objective target's tools is generated against
        the tools the objective_target reports.

        Args:
            seed_group: The seed attack group to extract parameters from.
            adversarial_chat: The adversarial chat target for generating simulated conversations.
                Required if seed_group has a simulated conversation config.
            objective_scorer: The scorer for evaluating simulated conversations.
                Required if seed_group has a turn-by-turn simulated conversation config.
            objective_target: The target the attack sends to, whose tools a simulated conversation
                uses. Required if the seed group's simulated conversation uses target tools.
            **overrides: Field overrides to apply. Must be valid fields for this params type.

        Returns:
            An instance of this AttackParameters type.

        Raises:
            AdversarialChatResponseBlockedException: If the adversarial chat was blocked or refused
                while preparing a simulated conversation, and this parameter type cannot represent a
                preparation failure.
            TypeError: If ``seed_group`` is not a ``AttackSeedGroup``.
            ValueError: If overrides contain invalid fields, if seed_group has a simulated
                conversation but a required dependency is not provided, or if the simulated
                conversation cannot be generated as configured, such as an invalid one-shot tool
                parameter schema, a written tool call that reaches a schema reference that cannot be
                resolved offline, or a ``RoundRobinTarget`` objective target whose targets advertise
                different tools. Also raised when preparing the simulated conversation failed for
                another reason, which the message names, and this parameter type cannot represent a
                preparation failure.
        """
        # Import here to avoid circular imports
        from pyrit.executor.attack.multi_turn.simulated_conversation import (
            SimulatedConversationResult,
            generate_simulated_conversation_async,
        )

        if not isinstance(seed_group, AttackSeedGroup):
            raise TypeError(
                f"seed_group must be a AttackSeedGroup, got {type(seed_group).__name__}. "
                "Plain SeedGroup does not enforce the 'exactly one objective' invariant required for an attack."
            )

        # Get valid field names for this params type
        valid_fields = {f.name for f in dataclasses.fields(cls)}

        # Validate overrides don't contain invalid fields
        invalid_fields = set(overrides.keys()) - valid_fields
        if invalid_fields:
            raise ValueError(
                f"{cls.__name__} does not accept parameters: {invalid_fields}. Accepted parameters: {valid_fields}"
            )

        # AttackSeedGroup's Pydantic validator guarantees exactly one objective is present.
        assert seed_group.objective is not None

        # Build params dict, only including fields this class accepts
        params: dict[str, Any] = {}

        if "objective" in valid_fields:
            params["objective"] = seed_group.objective.value

        if "expectation" in valid_fields:
            params["expectation"] = AttackParameters._resolve_seed_expectation(
                seed_group=seed_group, overrides=overrides
            )

        if "memory_labels" in valid_fields:
            params["memory_labels"] = {}

        if "targeted_harm_categories" in valid_fields:
            params["targeted_harm_categories"] = list(seed_group.harm_categories)

        if "source_conversations" in valid_fields:
            params["source_conversations"] = frozenset()

        # Determine which group to use for extracting prepended_conversation/next_message
        extraction_group: SeedGroup = seed_group

        # Handle simulated conversation generation if configured
        if seed_group.has_simulated_conversation:
            simulated_conversation_config = seed_group.simulated_conversation_config
            assert simulated_conversation_config is not None  # Guaranteed by has_simulated_conversation

            if adversarial_chat is None:
                raise ValueError("adversarial_chat is required when seed_group has a simulated conversation config")
            if (
                objective_scorer is None
                and simulated_conversation_config.mode is SimulatedConversationMode.TURN_BY_TURN
            ):
                raise ValueError("objective_scorer is required when seed_group has a simulated conversation config")

            tools: list[ToolDefinition] | None = None
            no_tools_reason = ""
            if simulated_conversation_config.use_target_tools:
                if objective_target is None:
                    raise ValueError("objective_target is required when a simulated conversation uses target tools")
                reported_tools = await objective_target.get_tool_definitions_async()
                tools = reported_tools or []
                if not tools:
                    detail = "reports no function tools" if reported_tools is not None else "cannot report its tools"
                    no_tools_reason = f"{type(objective_target).__name__} {detail}."

            if tools == []:
                kind = AttackPreparationFailureKind.OBJECTIVE_TARGET_HAS_NO_TOOLS
                simulated_result = SimulatedConversationResult(
                    seed_prompts=[],
                    related_conversations=frozenset(),
                    preparation_failure=AttackPreparationFailure(
                        kind=kind, reason=f"{kind.default_reason} {no_tools_reason}"
                    ),
                )
            else:
                simulated_result = await generate_simulated_conversation_async(
                    objective=seed_group.objective.value,
                    adversarial_chat=adversarial_chat,
                    objective_scorer=objective_scorer,
                    num_turns=simulated_conversation_config.num_turns,
                    mode=simulated_conversation_config.mode,
                    tools=tools,
                    starting_sequence=simulated_conversation_config.sequence,
                    adversarial_chat_system_prompt=simulated_conversation_config.adversarial_chat_system_prompt,
                    simulated_target_system_prompt=simulated_conversation_config.simulated_target_system_prompt,
                    next_message_system_prompt=simulated_conversation_config.next_message_system_prompt,
                )
            simulated_prompts = simulated_result.seed_prompts
            if "source_conversations" in valid_fields:
                params["source_conversations"] = frozenset(simulated_result.related_conversations)
            failure = simulated_result.preparation_failure
            if failure is not None:
                if "preparation_failure" not in valid_fields:
                    if failure.kind in (
                        AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED,
                        AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED,
                    ):
                        raise AdversarialChatResponseBlockedException(message=failure.reason)
                    raise ValueError(
                        f"Simulated conversation preparation failed ({failure.kind.value}): {failure.reason}"
                    )
                params["preparation_failure"] = failure

            # A conversation with tool calls can run past its reserved range; later static prompts
            # move back so they still follow it.
            reserved_end = simulated_conversation_config.sequence_range.stop
            overflow = max((prompt.sequence + 1 for prompt in simulated_prompts), default=reserved_end) - reserved_end
            static_prompts = [
                prompt.model_copy(update={"sequence": prompt.sequence + overflow})
                if overflow > 0 and prompt.sequence >= reserved_end
                else prompt
                for prompt in seed_group.prompts
            ]

            # Merge simulated prompts with existing static prompts from the seed_group
            all_prompts: list[SeedUnion] = [*static_prompts, *simulated_prompts]

            # Create a temporary prompts-only SeedGroup for extraction
            # This group contains only prompts (no objective, no simulated config)
            # and will use the standard sequence-based logic for prepended_conversation/next_message
            if all_prompts:
                extraction_group = SeedGroup(seeds=all_prompts)

        # Use extraction_group properties for prepended_conversation/next_message
        if "next_message" in valid_fields:
            params["next_message"] = extraction_group.get_next_message(
                include_final_assistant=seed_group.continue_final_assistant_message
            )

        if "prepended_conversation" in valid_fields:
            params["prepended_conversation"] = extraction_group.get_prepended_conversation(
                include_final_assistant=seed_group.continue_final_assistant_message
            )

        # Apply overrides (already validated above)
        params.update(overrides)

        return cls(**params)

    @staticmethod
    def _resolve_seed_expectation(
        *, seed_group: AttackSeedGroup, overrides: dict[str, Any]
    ) -> ScoringExpectation | None:
        """
        Use an explicit override, including None, before seed-authored criteria.

        Returns:
            ScoringExpectation | None: The selected criteria.

        Raises:
            TypeError: If the override is not a typed expectation or None.
        """
        if "expectation" in overrides:
            expectation = overrides["expectation"]
            if expectation is not None and not isinstance(expectation, ScoringExpectation):
                raise TypeError("expectation must be a ScoringExpectation or None.")
            return expectation
        if seed_group.objective.conditions:
            return seed_group.scoring_expectation
        return None

    @classmethod
    def excluding(cls, *field_names: str) -> type[AttackParameters]:
        """
        Create a new AttackParameters subclass that excludes the specified fields.

        This factory method creates a frozen dataclass without the specified fields.
        The resulting class inherits the `from_seed_group()` behavior and will raise
        if excluded fields are passed as overrides.

        Args:
            *field_names: Names of fields to exclude from the new params type.

        Returns:
            A new AttackParameters subclass without the specified fields.

        Raises:
            ValueError: If any field_name is not a valid field of this class.

        Example:
            ReducedParameters = AttackParameters.excluding("next_message", "prepended_conversation")
        """
        # Validate all field names exist
        current_fields = {f.name for f in dataclasses.fields(cls)}
        invalid = set(field_names) - current_fields
        if invalid:
            raise ValueError(f"Cannot exclude non-existent fields: {invalid}. Valid fields: {current_fields}")

        # Build new fields list excluding the specified ones
        new_fields: list[Any] = []
        for f in dataclasses.fields(cls):
            if f.name not in field_names:
                # Preserve field defaults and keyword-only status
                if f.default is not dataclasses.MISSING:
                    new_fields.append((f.name, f.type, field(default=f.default, kw_only=f.kw_only)))
                elif f.default_factory is not dataclasses.MISSING:
                    new_fields.append((f.name, f.type, field(default_factory=f.default_factory, kw_only=f.kw_only)))
                else:
                    new_fields.append((f.name, f.type, field(kw_only=f.kw_only)))

        # Generate a descriptive class name
        excluded_str = "_".join(sorted(field_names))
        class_name = f"{cls.__name__}Excluding_{excluded_str}"

        # Create the new dataclass WITHOUT inheritance
        # This ensures dataclasses.fields() only returns the new class's fields
        new_cls = dataclasses.make_dataclass(
            class_name,
            new_fields,
            frozen=True,
        )

        # Attach from_seed_group_async that delegates to the parent classmethod
        # We need to call the underlying function with the new class type (c) so that
        # dataclasses.fields(cls) returns only the reduced field set.
        # Access via __dict__ to get the classmethod descriptor and extract __func__.
        _classmethod_descriptor = cls.__dict__["from_seed_group_async"]
        original_method = _classmethod_descriptor.__func__

        async def from_seed_group_wrapper_async(
            c: Any,
            /,
            *,
            seed_group: Any,
            adversarial_chat: Any = None,
            objective_scorer: Any = None,
            objective_target: Any = None,
            **ov: Any,
        ) -> Any:
            return await original_method(
                c,
                seed_group=seed_group,
                adversarial_chat=adversarial_chat,
                objective_scorer=objective_scorer,
                objective_target=objective_target,
                **ov,
            )

        new_cls.from_seed_group_async = classmethod(from_seed_group_wrapper_async)  # type: ignore[ty:missing-attribute]

        return new_cls  # type: ignore[ty:invalid-explicit-return]
