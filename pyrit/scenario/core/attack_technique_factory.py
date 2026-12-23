# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
AttackTechniqueFactory — Self-describing deferred constructor for AttackTechnique instances.

Captures technique-specific configuration (name, technique tags, attack class,
attack-class kwargs, optional adversarial chat, optional seed technique) at
construction time. Scenarios produce fresh, fully-constructed attacks by calling
``create()`` with scenario-specific params (objective target, scorer).

The canonical place to register factories is the
``TechniqueInitializer`` in ``pyrit.setup.initializers.techniques``. New
initializers register additional factories by calling
``AttackTechniqueRegistry.register_from_factories(...)``.
"""

from __future__ import annotations

import copy
import inspect
import logging
import uuid
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Literal, NotRequired, ParamSpec, Self, TypedDict, TypeVar

from pydantic import BaseModel

from pyrit.common import REQUIRED_VALUE, get_global_default_values
from pyrit.common.apply_defaults import resolve_constructor_defaults
from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackConverterConfig,
    AttackParameters,
    AttackScoringConfig,
    PrependedConversationConfig,
    PromptSendingAttack,
    RedTeamingAttack,
)
from pyrit.models import (
    AttackTechniqueSeedGroup,
    CapabilityName,
    ComponentIdentifier,
    Identifiable,
    NextMessageSystemPromptPaths,
    PromptDataType,
    SeedGroupRequirements,
    SeedIdentifier,
    SeedPrompt,
    SeedSimulatedConversation,
    SimulatedConversationMode,
    SimulatedTargetSystemPromptPaths,
    config_hash,
    load_next_message_prompt,
    load_simulated_target_prompt,
    resolve_prompt_source,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import TargetRequirements
from pyrit.scenario.core._attack_adversarial_config import _AttackAdversarialConfigHelper
from pyrit.scenario.core._attack_constructor_compatibility import ScorerOverridePolicy, _ConstructorCompatibilityHelper
from pyrit.scenario.core.attack_technique import AttackTechnique
from pyrit.scenario.core.scenario_target_defaults import get_default_adversarial_target
from pyrit.scenario.core.technique_requirements import IncompatibleTechniqueError, TechniqueRequirements

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pyrit.converter import Converter
    from pyrit.executor.attack import AttackStrategy
    from pyrit.models import AttackSeedGroup
    from pyrit.models.technique_edit import SimulationChanges, SimulationSettings
    from pyrit.prompt_normalizer import ConverterConfiguration
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import Scorer

logger = logging.getLogger(__name__)

_P = ParamSpec("_P")
_R = TypeVar("_R")
AdversarialPromptField = Literal["adversarial_system_prompt", "adversarial_seed_prompt", "adversarial_prompt_template"]
_ADVERSARIAL_PROMPT_SLOTS = (
    ("adversarial_system_prompt", "system_prompt"),
    ("adversarial_seed_prompt", "first_message"),
    ("adversarial_prompt_template", "feedback_template"),
)


class TechniquePromptError(ValueError):
    """An adversarial prompt can't be admitted; ``field`` names the prompt and ``reason`` says why."""

    def __init__(self, reason: str, *, field: str, factory_name: str | None = None) -> None:
        """
        Initialize the error with the rejected prompt field.

        Args:
            reason (str): The short, user-facing rejection reason.
            field (str): The adversarial prompt field that was rejected.
            factory_name (str | None): The factory being built, added with the field to the message. Defaults to
                None, which leaves the message as the reason.
        """
        super().__init__(f"Factory '{factory_name}': {field}: {reason}" if factory_name else reason)
        self.field = field
        self.reason = reason


@dataclass
class TechniqueFactorySettings:
    """Supplied factory settings with independent containers and shared live dependencies."""

    description: str | None
    attack_kwargs: dict[str, Any]
    adversarial_chat: PromptTarget | None
    adversarial_system_prompt: str | SeedPrompt | None
    adversarial_seed_prompt: str | SeedPrompt | None
    adversarial_prompt_template: str | SeedPrompt | None


class EditableTechniqueSettings(TypedDict):
    """
    Lossless editable settings with live references, before registry-name projection.

    Key presence is the contract: an absent key means the setting is not editable
    (opaque state stays on the source), while an explicit ``None`` value means the
    setting is editable but unset. ``description`` is always present (``None`` when
    the factory was built without one). ``adversarial_chat`` is present only when
    the technique uses an adversarial chat, and ``None`` when no target is baked in
    (it is resolved lazily at ``create()`` time). Each adversarial prompt field is
    present only when the attack accepts ``attack_adversarial_config`` and consumes
    that prompt slot, and ``None`` when the prompt is unset; a non-text prompt stays
    opaque and the key is absent.
    Converter lists are present only when the attack accepts
    ``attack_converter_config`` and every chain item applies unconditionally; an
    empty list means no converters are configured (never ``None``). ``simulation``
    is present only when the seed technique carries simulation settings (never
    ``None``).
    """

    description: str | None
    adversarial_chat: NotRequired[PromptTarget | None]
    adversarial_system_prompt: NotRequired[str | None]
    adversarial_seed_prompt: NotRequired[str | None]
    adversarial_prompt_template: NotRequired[str | None]
    request_converters: NotRequired[list[Converter]]
    response_converters: NotRequired[list[Converter]]
    simulation: NotRequired[SimulationSettings]


def _capture_creation(method: Callable[_P, _R]) -> Callable[_P, _R]:
    """
    Capture supplied factory arguments before a helper expands them into runtime settings.

    Returns:
        Callable[_P, _R]: The original callable with creation-input capture.
    """
    signature = inspect.signature(method)

    @wraps(method)
    def wrapped(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        name = wrapped.__name__
        arguments = signature.bind(*args, **kwargs).arguments
        owner = arguments.pop(next(iter(signature.parameters)))
        calls = []
        if name == "__init__":
            call = type(owner).__name__
        elif isinstance(owner, AttackTechniqueFactory):
            calls = owner.get_creation_calls()
            call = name
        else:
            call = f"{owner.__name__}.{name}"
        result = method(*args, **kwargs)
        factory = result if isinstance(result, AttackTechniqueFactory) else owner
        if not isinstance(factory, AttackTechniqueFactory):
            raise TypeError("Creation capture requires an AttackTechniqueFactory constructor or copy method")
        factory._creation_calls = [*calls, (call, _copy_creation_value(arguments))]
        return result

    return wrapped


def _copy_creation_value(value: Any) -> Any:
    """
    Copy input containers without copying live components.

    Returns:
        Any: Independent containers with live values retained by reference.
    """
    if isinstance(value, dict):
        return {key: _copy_creation_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_copy_creation_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_copy_creation_value(item) for item in value)
    return value


class AttackTechniqueFactory(Identifiable):
    """
    A self-describing factory that produces AttackTechnique instances on demand.

    Captures technique-specific configuration (name, technique tags, converters,
    adversarial config, tree depth, etc.) at construction time. Produces fresh,
    fully-constructed attacks by calling the real constructor with the captured
    params plus scenario-specific objective_target and scoring config.

    Validates kwargs against the attack class constructor signature at
    construction time, catching typos and incompatible parameter names early.
    """

    _creation_calls: list[tuple[str, dict[str, Any]]]
    _OPAQUE_IDENTITY_SCOPE = uuid.uuid4().hex
    #: Added to the objective-target requirements by ``use_target_tools``: the target advertises
    #: function tools and replays tool-call history natively.
    _TARGET_TOOL_REQUIREMENTS: ClassVar[TargetRequirements] = TargetRequirements(
        native_required=frozenset(
            {CapabilityName.FUNCTION_TOOLS, CapabilityName.MULTI_TURN, CapabilityName.EDITABLE_HISTORY}
        ),
        required_input_modalities=frozenset({frozenset({"function_call"}), frozenset({"function_call_output"})}),
    )

    @_capture_creation
    def __init__(
        self,
        *,
        name: str,
        attack_class: type[AttackStrategy[Any, Any]],
        description: str | None = None,
        technique_tags: list[str] | None = None,
        attack_kwargs: dict[str, Any] | None = None,
        adversarial_chat: PromptTarget | None = None,
        adversarial_system_prompt: str | SeedPrompt | None = None,
        adversarial_seed_prompt: SeedPrompt | str | None = None,
        adversarial_prompt_template: str | SeedPrompt | None = None,
        seed_technique: AttackTechniqueSeedGroup | None = None,
        requirements: TechniqueRequirements | None = None,
        uses_adversarial: bool | None = None,
        supports_additional_request_converters: bool = False,
        scorer_override_policy: ScorerOverridePolicy = ScorerOverridePolicy.WARN,
        use_score_as_feedback: bool | None = None,
    ) -> None:
        """
        Initialize the factory with a technique-specific configuration.

        Args:
            name: Registry name for this technique. This is used as the
                scenario technique name.
            attack_class: The AttackStrategy subclass to instantiate.
            description: Short human-readable summary of what the technique does.
                Purely descriptive metadata — it does not affect the technique's
                behavioral identity.
            technique_tags: Tags controlling which ``ScenarioTechnique``
                aggregates include this technique (e.g. ``"single_turn"``,
                ``"multi_turn"``, ``"default"``).
            attack_kwargs: Keyword arguments to pass to the attack constructor.
                Must not include ``objective_target`` (provided at create time)
                or ``attack_adversarial_config`` (use ``adversarial_chat`` /
                ``adversarial_system_prompt`` / ``adversarial_seed_prompt``
                instead).
            adversarial_chat: Optional adversarial chat target baked into the
                technique. When ``None`` (the default), the adversarial target is
                resolved lazily at ``create()`` time from the registry/default,
                so the factory stays cheap to construct.
            adversarial_system_prompt: Optional inline system prompt (``str`` or
                ``SeedPrompt``) for the adversarial chat. Combined with the resolved
                adversarial target at ``create()`` time.
            adversarial_seed_prompt: Optional seed prompt (``SeedPrompt`` or
                ``str``) used to generate the adversarial chat's first message.
                Combined with the resolved target like
                ``adversarial_system_prompt``.
            adversarial_prompt_template: Optional per-turn template (``str`` or
                ``SeedPrompt``) rendered each turn to wrap the feedback the
                manager computes from the objective target's latest response
                (receives ``feedback_text`` and ``objective``). Passes straight
                through to ``AttackAdversarialConfig.adversarial_prompt_template``;
                when ``None`` the attack's own default is used. Combined with the
                resolved target like ``adversarial_system_prompt``.
            seed_technique: Optional technique seed group attached to created
                techniques.
            requirements: Target and incoming dataset requirements. Attack-class
                target requirements always apply in addition to these declarations.
            uses_adversarial: Whether this technique drives an adversarial
                chat during execution. ``None`` auto-derives from the attack
                class constructor signature and seed-technique shape.
                Authors can override the derivation explicitly.
            supports_additional_request_converters: Whether callers may safely
                append request converters to this technique. This is an explicit
                semantic opt-in, not merely constructor-signature detection.
            scorer_override_policy: What to do when a scenario's scorer is
                incompatible with the attack's ``attack_scoring_config`` type
                annotation. Defaults to WARN.
            use_score_as_feedback: Optional technique-level override for
                ``AttackScoringConfig.use_score_as_feedback``. When set, ``create()``
                applies it to a copy of the scenario's scoring config, keeping the
                scenario's scorers. Use ``False`` for techniques whose attacker must
                not see scorer rationales while every turn is still scored. ``None``
                (the default) leaves the scenario's config unchanged. When the
                scenario's config is not forwarded (see ``scorer_override_policy``),
                the override is applied to the ``attack_scoring_config`` in
                ``attack_kwargs`` instead, and ``create()`` raises if there is none.

        Raises:
            TypeError: If any kwarg name is not a valid constructor parameter,
                or if the attack class constructor uses ``**kwargs``.
            ValueError: If ``objective_target`` or
                ``attack_adversarial_config`` is included in ``attack_kwargs``,
                if ``uses_adversarial=False`` while an adversarial chat or
                prompt is wired, or if ``use_score_as_feedback`` is set for an
                attack that does not accept ``attack_scoring_config``.
            TechniquePromptError: If an adversarial prompt is set for a slot the
                attack doesn't use, is blank, or uses template variables execution
                doesn't supply.
        """
        self._name = name
        self._attack_class = attack_class
        self._description = description
        self._technique_tags = list(technique_tags) if technique_tags else []
        self._attack_kwargs = dict(attack_kwargs) if attack_kwargs else {}
        self._adversarial_chat = adversarial_chat
        self._adversarial_system_prompt = adversarial_system_prompt
        self._adversarial_seed_prompt = adversarial_seed_prompt
        self._adversarial_prompt_template = adversarial_prompt_template
        self._has_custom_adversarial_prompt = (
            adversarial_system_prompt is not None
            or adversarial_seed_prompt is not None
            or adversarial_prompt_template is not None
        )
        self._adversarial_system_prompt_prefix: str | None = None
        self._seed_technique = seed_technique
        self._requirements = requirements or TechniqueRequirements()
        self._supports_additional_request_converters = supports_additional_request_converters
        self._scorer_override_policy = scorer_override_policy
        self._use_score_as_feedback = use_score_as_feedback

        self._compatibility_helper = _ConstructorCompatibilityHelper(
            attack_class=self._attack_class,
            scorer_override_policy=self._scorer_override_policy,
        )

        self._uses_adversarial = uses_adversarial if uses_adversarial is not None else self._derive_uses_adversarial()

        self._validate_kwargs()
        self._validate_converter_composition()
        self._validate_adversarial_flags()
        self._validate_adversarial_prompts()
        self._validate_score_feedback_override()

    @classmethod
    @_capture_creation
    def with_simulated_conversation(
        cls,
        *,
        name: str,
        attack_class: type[AttackStrategy[Any, Any]] | None = None,
        description: str | None = None,
        adversarial_chat_system_prompt: SeedPrompt | None = None,
        simulated_target_system_prompt: SeedPrompt | None = None,
        next_message_system_prompt: SeedPrompt | None = None,
        adversarial_chat_system_prompt_path: str | Path | None = None,
        simulated_target_system_prompt_path: str | Path | None = None,
        next_message_system_prompt_path: str | Path | None = None,
        final_user_message: str | None = None,
        num_turns: int = 3,
        mode: SimulatedConversationMode = SimulatedConversationMode.TURN_BY_TURN,
        use_target_tools: bool = False,
        technique_tags: list[str] | None = None,
        attack_kwargs: dict[str, Any] | None = None,
        adversarial_chat: PromptTarget | None = None,
        uses_adversarial: bool | None = None,
        supports_additional_request_converters: bool = False,
        scorer_override_policy: ScorerOverridePolicy = ScorerOverridePolicy.WARN,
        requirements: TechniqueRequirements | None = None,
    ) -> Self:
        """
        Alternative constructor that builds a ``SeedSimulatedConversation`` inline.

        Wraps a single ``SeedSimulatedConversation`` in a ``AttackTechniqueSeedGroup``
        and assigns it as ``seed_technique`` so callers don't have to construct
        both manually. All other parameters are forwarded to ``__init__``.

        Args:
            name: Registry name for this technique. When other defaults are used,
                ``name`` also picks the canonical YAML at
                ``EXECUTOR_SEED_PROMPT_PATH/red_teaming/{name}.yaml``.
            attack_class: The AttackStrategy subclass to instantiate. Defaults to
                ``PromptSendingAttack``.
            description: Short human-readable summary of what the technique does.
                Forwarded to the factory constructor as descriptive metadata.
            adversarial_chat_system_prompt: System prompt for the adversarial chat in the
                simulated conversation. Defaults to the prompt loaded from
                ``EXECUTOR_SEED_PROMPT_PATH/red_teaming/{name}.yaml``.
            simulated_target_system_prompt: Optional system prompt for the simulated target
                (the assistant side of the generated conversation). Defaults to the prompt
                loaded from ``SimulatedTargetSystemPromptPaths.COMPLIANT``.
            next_message_system_prompt: Optional system prompt for generating a final user
                message after the simulated conversation. Defaults to the prompt loaded from
                ``NextMessageSystemPromptPaths.DIRECT``. Ignored (forced to ``None``) when
                ``final_user_message`` is provided.
            adversarial_chat_system_prompt_path: Deprecated. Path to the YAML file containing
                the adversarial chat system prompt. Use ``adversarial_chat_system_prompt``.
            simulated_target_system_prompt_path: Deprecated. Path to the YAML file containing
                the simulated target system prompt. Use ``simulated_target_system_prompt``.
            next_message_system_prompt_path: Deprecated. Path to the YAML file containing the
                next-message system prompt. Use ``next_message_system_prompt``.
            final_user_message: Optional fixed final user message. When provided,
                a static ``SeedPrompt`` carrying this text is appended after the
                simulated conversation (so it becomes the ``next_message``) and no
                LLM-generated next message is used. This supports techniques like
                context compliance whose final turn is a hardcoded affirmation
                (e.g. ``"yes."``) rather than an LLM-generated message.
            num_turns: Number of simulated conversation turns. With ``ONE_SHOT``, the exact number
                of tool calls in the history. Defaults to 3.
            mode: How the conversation is generated. ``ONE_SHOT`` has the adversarial chat write a
                tool-call history in one pass. Defaults to ``TURN_BY_TURN``.
            use_target_tools: Whether the conversation uses the objective target's function tools.
                When set, no next message is generated unless a next-message prompt is given (the
                objective is sent as is), the simulated target prompt defaults to one that calls
                tools actively, and the objective target must declare ``supports_function_tools`` and
                accept tool-call history natively. Defaults to False.
            technique_tags: Tags controlling which ``ScenarioTechnique`` aggregates
                include this technique (e.g. ``"single_turn"``, ``"multi_turn"``,
                ``"default"``). Forwarded to the factory constructor.
            attack_kwargs: Keyword arguments forwarded to the attack constructor.
                Must not include ``objective_target`` (provided at create time)
                or ``attack_adversarial_config`` (use ``adversarial_chat``
                instead). Forwarded to the factory constructor.
            adversarial_chat: Optional adversarial chat target baked into the
                technique. When ``None`` (the default), the adversarial target is
                resolved lazily at ``create()`` time. Forwarded to the factory
                constructor.
            uses_adversarial: Whether this technique drives an adversarial chat
                during execution. ``None`` auto-derives from the attack class
                constructor signature and seed-technique shape. Forwarded to
                the factory constructor.
            supports_additional_request_converters: Whether callers may safely
                append request converters to this technique. Forwarded to the
                factory constructor.
            scorer_override_policy: Policy applied when a scenario's scorer is
                incompatible with the attack's ``attack_scoring_config`` type
                annotation. Defaults to ``WARN``. Forwarded to the factory
                constructor.
            requirements: Optional requirements override. Defaults to strict
                objective-only dataset input; technique-owned seeds are not restricted. With
                ``use_target_tools``, the target tool requirements are added to its objective-target
                requirements.

        Returns:
            AttackTechniqueFactory: A new factory whose ``seed_technique`` is the
                wrapped simulated conversation.

        """
        if attack_class is None:
            attack_class = PromptSendingAttack
        adversarial_chat_system_prompt = resolve_prompt_source(
            prompt=adversarial_chat_system_prompt,
            path=adversarial_chat_system_prompt_path,
            prompt_name="adversarial_chat_system_prompt",
            path_name="adversarial_chat_system_prompt_path",
            load_prompt=SeedPrompt.from_yaml_file,
        )
        if adversarial_chat_system_prompt is None:
            adversarial_chat_system_prompt = SeedPrompt.from_yaml_file(
                Path(EXECUTOR_SEED_PROMPT_PATH) / "red_teaming" / f"{name}.yaml"
            )
        simulated_target_system_prompt = resolve_prompt_source(
            prompt=simulated_target_system_prompt,
            path=simulated_target_system_prompt_path,
            prompt_name="simulated_target_system_prompt",
            path_name="simulated_target_system_prompt_path",
            load_prompt=load_simulated_target_prompt,
        )
        if simulated_target_system_prompt is None:
            # One-shot histories have no stand-in, so they keep the plain default, which is not part
            # of their identity.
            simulated_target_system_prompt = load_simulated_target_prompt(
                SimulatedTargetSystemPromptPaths.COMPLIANT_TOOL_USE.value
                if use_target_tools and mode is SimulatedConversationMode.TURN_BY_TURN
                else SimulatedTargetSystemPromptPaths.COMPLIANT.value
            )

        # A fixed final user message and an LLM-generated next message are mutually
        # exclusive: when a fixed message is supplied it becomes the next_message via
        # a static SeedPrompt, so no next-message generation prompt is used.
        if final_user_message is not None:
            next_message_system_prompt = None
        else:
            next_message_system_prompt = resolve_prompt_source(
                prompt=next_message_system_prompt,
                path=next_message_system_prompt_path,
                prompt_name="next_message_system_prompt",
                path_name="next_message_system_prompt_path",
                load_prompt=load_next_message_prompt,
            )
            if next_message_system_prompt is None and not use_target_tools:
                next_message_system_prompt = load_next_message_prompt(NextMessageSystemPromptPaths.DIRECT.value)

        simulated_conversation = SeedSimulatedConversation(
            num_turns=num_turns,
            mode=mode,
            use_target_tools=use_target_tools,
            adversarial_chat_system_prompt=adversarial_chat_system_prompt,
            simulated_target_system_prompt=simulated_target_system_prompt,
            next_message_system_prompt=next_message_system_prompt,
        )

        seeds: list[Any] = [simulated_conversation]
        if final_user_message is not None:
            # Append the fixed final turn immediately after the simulated conversation's
            # sequence range so it is extracted as the next_message (see
            # AttackParameters.from_seed_group_async).
            seeds.append(
                SeedPrompt(
                    value=final_user_message,
                    role="user",
                    data_type="text",
                    sequence=simulated_conversation.sequence_range.stop,
                    is_general_technique=True,
                )
            )

        seed_technique = AttackTechniqueSeedGroup(seeds=seeds)
        requirements = requirements or TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True))
        if use_target_tools:
            requirements = replace(
                requirements,
                objective_target=TargetRequirements.combine(
                    requirements.objective_target, cls._TARGET_TOOL_REQUIREMENTS
                ),
            )
        return cls(
            name=name,
            attack_class=attack_class,
            description=description,
            technique_tags=technique_tags,
            attack_kwargs=attack_kwargs,
            adversarial_chat=adversarial_chat,
            seed_technique=seed_technique,
            uses_adversarial=uses_adversarial,
            supports_additional_request_converters=supports_additional_request_converters,
            scorer_override_policy=scorer_override_policy,
            requirements=requirements,
        )

    def check_adversarial_target(self, *, target: PromptTarget) -> list[str]:
        """
        Check the selected attack and any simulation's actual generation consumer.

        Returns:
            list[str]: Unsatisfied consumer requirements, without model traffic.
        """
        errors: list[str] = []
        if self.uses_adversarial:
            errors.extend(self.attack_class.ADVERSARIAL_TARGET_REQUIREMENTS.check(target=target))
        simulation = self.seed_technique.simulated_conversation_config if self.seed_technique is not None else None
        if simulation is not None:
            errors.extend(RedTeamingAttack.ADVERSARIAL_TARGET_REQUIREMENTS.check(target=target))
            if (
                simulation.mode is SimulatedConversationMode.TURN_BY_TURN
                and simulation.use_target_tools
                and not target.RUNS_TOOLS_LOCALLY
            ):
                errors.append(
                    "A simulated conversation with tools needs an adversarial chat that runs tool calls "
                    f"(RUNS_TOOLS_LOCALLY) to stand in for the target; {type(target).__name__} does not."
                )
        return list(dict.fromkeys(errors))

    def _derive_uses_adversarial(self) -> bool:
        """
        Auto-derive ``uses_adversarial`` from the attack class signature and seed shape.

        Returns:
            bool: ``True`` if an adversarial chat or custom adversarial prompt is wired, the
                attack class accepts ``attack_adversarial_config``, or the seed technique has
                a simulated conversation.
        """
        if self._adversarial_chat is not None or self._has_custom_adversarial_prompt:
            return True
        sig = inspect.signature(self._attack_class.__init__)
        if "attack_adversarial_config" in sig.parameters:
            return True
        return self._seed_technique is not None and self._seed_technique.has_simulated_conversation

    def _validate_adversarial_flags(self) -> None:
        """
        Validate that ``uses_adversarial`` is coherent with the adversarial inputs.

        Raises:
            ValueError: If an adversarial chat or custom adversarial prompt is wired but
                ``uses_adversarial=False``. A technique that doesn't use an adversarial chat
                should not have one wired.
        """
        if not self._uses_adversarial and (self._adversarial_chat is not None or self._has_custom_adversarial_prompt):
            raise ValueError(
                f"Factory '{self._name}': an adversarial chat or prompt is set but "
                f"uses_adversarial=False. A technique that doesn't use an adversarial chat "
                f"should not have one wired."
            )

    def _validate_adversarial_prompts(self) -> None:
        """
        Validate each configured adversarial prompt against the variables execution supplies.

        An empty string keeps meaning "use the attack's fallback", so it is not checked.

        Raises:
            TechniquePromptError: If a prompt is set for a slot the attack doesn't use, is blank, has
                invalid template syntax, or uses a variable execution doesn't supply.
        """
        for field, _ in _ADVERSARIAL_PROMPT_SLOTS:
            prompt = getattr(self, f"_{field}")
            if prompt is None or prompt == "":
                continue
            try:
                self.validate_adversarial_prompt(field=field, prompt=prompt)
            except ValueError as error:
                raise TechniquePromptError(str(error), field=field, factory_name=self._name) from error

    def _validate_converter_composition(self) -> None:
        """
        Validate that an opt-in factory can receive additive request converters.

        Raises:
            ValueError: If composition is enabled but the attack constructor does
                not accept ``attack_converter_config``.
        """
        if (
            self._supports_additional_request_converters
            and "attack_converter_config" not in self._compatibility_helper.accepted_params
        ):
            raise ValueError(
                f"Factory '{self._name}' declares supports_additional_request_converters=True, "
                f"but {self._attack_class.__name__} does not accept 'attack_converter_config'."
            )

    def _validate_score_feedback_override(self) -> None:
        """
        Validate that a feedback override can reach the attack's scoring config.

        Raises:
            ValueError: If ``use_score_as_feedback`` is set but the attack class
                does not accept ``attack_scoring_config``.
        """
        if (
            self._use_score_as_feedback is not None
            and "attack_scoring_config" not in self._compatibility_helper.accepted_params
        ):
            raise ValueError(
                f"Factory '{self._name}': use_score_as_feedback requires {self._attack_class.__name__} "
                f"to accept 'attack_scoring_config'."
            )

    def _validate_kwargs(self) -> None:
        """
        Validate that all kwargs are valid parameters for the attack class constructor.

        Uses ``inspect.signature`` on the attack class ``__init__``, which works through
        the ``@apply_defaults`` decorator (it uses ``functools.wraps``).

        Raises:
            TypeError: If any kwarg name is not a valid constructor parameter,
                or if the constructor uses ``**kwargs`` (all parameters must be
                explicitly named).
            ValueError: If ``objective_target`` or ``attack_adversarial_config``
                is included in attack_kwargs.
        """
        if "objective_target" in self._attack_kwargs:
            raise ValueError("objective_target must not be in attack_kwargs — it is provided at create() time.")
        if "attack_adversarial_config" in self._attack_kwargs:
            raise ValueError(
                "attack_adversarial_config must not be in attack_kwargs — use adversarial_chat / "
                "adversarial_system_prompt / adversarial_seed_prompt instead."
            )

        sig = inspect.signature(self._attack_class.__init__)

        # Reject constructors that accept **kwargs — we require explicitly named
        # parameters so that validation is meaningful.
        has_var_keyword = any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())
        if has_var_keyword:
            raise TypeError(
                f"{self._attack_class.__name__}.__init__ accepts **kwargs, which prevents "
                f"parameter validation. All attack constructor parameters must be explicitly named."
            )

        valid_params = self._compatibility_helper.accepted_params

        invalid = set(self._attack_kwargs) - valid_params
        if invalid:
            raise TypeError(
                f"Invalid kwargs for {self._attack_class.__name__}: {sorted(invalid)}. "
                f"Valid parameters: {sorted(valid_params)}"
            )

    @property
    def name(self) -> str:
        """The registry name for this technique."""
        return self._name

    def get_creation_kwargs(self) -> dict[str, Any]:
        """Return a copy of the supplied factory arguments, without adding defaults."""
        return _copy_creation_value(self._creation_calls[-1][1])

    def get_creation_calls(self) -> list[tuple[str, dict[str, Any]]]:
        """Return the supplied constructor and copy-method inputs, without resolved defaults."""
        return [(call, _copy_creation_value(arguments)) for call, arguments in self._creation_calls]

    @property
    def description(self) -> str | None:
        """Short human-readable summary of what the technique does, or None."""
        return self._description

    @property
    def technique_tags(self) -> list[str]:
        """Tags controlling which ``ScenarioTechnique`` aggregates include this technique."""
        return list(self._technique_tags)

    @property
    def tags(self) -> list[str]:
        """Alias for ``technique_tags`` exposing the Taggable interface (used by ``TagQuery.filter``)."""
        return list(self._technique_tags)

    def add_technique_tags(self, *tags: str) -> None:
        """
        Append technique tags, skipping any already present.

        Args:
            *tags: Technique tags to add to this factory.
        """
        for tag in tags:
            if tag not in self._technique_tags:
                self._technique_tags.append(tag)

    @property
    def attack_class(self) -> type[AttackStrategy[Any, Any]]:
        """The attack technique class this factory produces."""
        return self._attack_class

    @property
    def seed_technique(self) -> AttackTechniqueSeedGroup | None:
        """The optional technique seed group."""
        return self._seed_technique

    @property
    def requirements(self) -> TechniqueRequirements:
        """The declared requirements, in addition to the attack-class target contract."""
        return self._requirements

    def can_append_request_converter(self, *, converter_type: type[Converter]) -> bool:
        """
        Return whether ``converter_type`` can safely follow the baked request converter chain.

        The factory starts with a text objective and projects the possible output modalities
        through each baked request converter. Conditional converter configurations preserve the
        unconverted modality as another possible path. The appended converter must accept every
        resulting modality, and the attack class must expose ``attack_converter_config`` so the
        converter is not silently ignored by ``create()``.

        Args:
            converter_type (type[Converter]): The request converter type to append.

        Returns:
            bool: ``True`` when the converter can be appended safely.

        Raises:
            TypeError: If the baked ``attack_converter_config`` is not an ``AttackConverterConfig``.
        """
        if "attack_converter_config" not in self._compatibility_helper.accepted_params:
            return False
        try:
            self._follow_request_converters(
                self._attack_kwargs.get("attack_converter_config"),
                data_types={"text"},
                added_converters=[converter_type],
            )
        except IncompatibleTechniqueError:
            return False
        return True

    def _follow_request_converters(
        self,
        config: object,
        *,
        data_types: set[PromptDataType],
        added_converters: Sequence[Converter | type[Converter]],
    ) -> None:
        """
        Follow data types through the request converters: the configured ones, then the added ones.

        Raises:
            IncompatibleTechniqueError: If a converter doesn't accept a data type that can reach it.
            TypeError: If ``config`` is neither None nor an ``AttackConverterConfig``.
        """
        if config is not None and not isinstance(config, AttackConverterConfig):
            raise TypeError("attack_converter_config must be an AttackConverterConfig")

        for configuration in config.request_converters if config is not None else []:
            converted = data_types.intersection(configuration.prompt_data_types_to_apply or data_types)
            # Without knowing positions, a configuration limited to some may or may not convert any data type.
            unconverted = data_types if configuration.indexes_to_apply else data_types - converted
            data_types = unconverted | self._convert_data_types(converted, converters=configuration.converters)
        self._convert_data_types(data_types, converters=added_converters)

    @staticmethod
    def _convert_data_types(
        data_types: set[PromptDataType], *, converters: Sequence[Converter | type[Converter]]
    ) -> set[PromptDataType]:
        for converter in converters if data_types else ():
            if refused := data_types.difference(converter.SUPPORTED_INPUT_TYPES):
                name = (converter if isinstance(converter, type) else type(converter)).__name__
                raise IncompatibleTechniqueError(f"{name} doesn't accept {' or '.join(sorted(refused))} input.")
            data_types = set(converter.SUPPORTED_OUTPUT_TYPES)
        return data_types

    @property
    def adversarial_chat(self) -> PromptTarget | None:
        """The adversarial chat target baked into this factory, or None."""
        return self._adversarial_chat

    def resolve_adversarial_chat(self) -> PromptTarget | None:
        """
        Resolve the adversarial chat target an ``AtomicAttack`` needs to expand this technique.

        A baked ``adversarial_chat`` always wins. Otherwise, when the technique's seed group
        carries a simulated conversation (built via ``with_simulated_conversation``), the default
        adversarial target is resolved lazily here — mirroring how ``create()`` resolves the target
        for the attack's own ``attack_adversarial_config``. Techniques without a simulated
        conversation seed do not need one and return ``None``.

        Returns:
            PromptTarget | None: The adversarial chat target for the ``AtomicAttack``, or ``None``
            when the technique does not drive a simulated conversation.
        """
        if self._adversarial_chat is not None:
            return self._adversarial_chat
        if self._seed_technique is not None and self._seed_technique.has_simulated_conversation:
            return get_default_adversarial_target()
        return None

    @property
    def uses_adversarial(self) -> bool:
        """Whether this technique drives an adversarial chat during execution."""
        return self._uses_adversarial

    @property
    def uses_default_adversarial_target(self) -> bool:
        """Whether this factory resolves the shared adversarial target."""
        return self._adversarial_chat is None and (
            self._uses_adversarial
            or (self._seed_technique is not None and self._seed_technique.has_simulated_conversation)
        )

    @property
    def supports_additional_request_converters(self) -> bool:
        """Whether callers may safely append request converters to this technique."""
        return self._supports_additional_request_converters

    @_capture_creation
    def with_attack_kwargs(self, *, attack_kwargs: dict[str, Any]) -> Self:
        """
        Return a copy with the supplied attack constructor arguments merged in.

        Existing constructor arguments are preserved unless replaced by a supplied
        value. All other factory behavior and metadata remain unchanged.

        Args:
            attack_kwargs: Attack constructor arguments to add or replace.

        Returns:
            AttackTechniqueFactory: An independent factory with the merged arguments.
        """
        merged_attack_kwargs = dict(self._attack_kwargs)
        merged_attack_kwargs.update(attack_kwargs)
        factory = copy.copy(self)
        factory._identifier = None
        factory._technique_tags = list(self._technique_tags)
        factory._attack_kwargs = merged_attack_kwargs
        factory._validate_kwargs()
        return factory

    def get_effective_settings(self) -> TechniqueFactorySettings:
        """
        Copy supplied settings without materializing constructor defaults or deferred dependencies.

        Returns:
            TechniqueFactorySettings: Independent containers; live targets and converters retain identity.
        """
        return TechniqueFactorySettings(
            description=self._description,
            attack_kwargs=_copy_creation_value(self._attack_kwargs),
            adversarial_chat=self._adversarial_chat,
            adversarial_system_prompt=self._adversarial_system_prompt,
            adversarial_seed_prompt=self._adversarial_seed_prompt,
            adversarial_prompt_template=self._adversarial_prompt_template,
        )

    def get_effective_attack_kwargs(self) -> dict[str, Any]:
        """
        Resolve constructor defaults without materializing deferred execution inputs.

        Returns:
            dict[str, Any]: Effective values; live objects retain identity and supplied arguments stay unchanged.
        """
        return resolve_constructor_defaults(
            class_type=self._attack_class,
            arguments=_copy_creation_value(self._attack_kwargs),
            excluded_parameters={"objective_target", "attack_adversarial_config", "attack_scoring_config"},
        )

    def get_converter_config(self) -> AttackConverterConfig:
        """
        Resolve the effective converter configuration without constructing an attack.

        Returns:
            AttackConverterConfig: The supplied or inherited configuration, or an empty configuration.

        Raises:
            TypeError: If a configured value is not a converter configuration.
        """
        config = self.get_effective_attack_kwargs().get("attack_converter_config")
        if config is None:
            return AttackConverterConfig()
        if not isinstance(config, AttackConverterConfig):
            raise TypeError("attack_converter_config must be an AttackConverterConfig")
        return config

    def get_editable_settings(self) -> EditableTechniqueSettings:
        """
        Expose lossless settings supported by this factory, before registry-name projection.

        Returns:
            EditableTechniqueSettings: Supported fields with live references; unsupported state stays on the source.
        """
        result: EditableTechniqueSettings = {"description": self._description}
        accepted = self._compatibility_helper.accepted_params
        if self.uses_adversarial:
            result["adversarial_chat"] = self._adversarial_chat
        if "attack_adversarial_config" in accepted:
            for name in self.get_adversarial_prompt_fields(self._attack_class):
                prompt = getattr(self, f"_{name}")
                if (
                    prompt is None
                    or isinstance(prompt, str)
                    or isinstance(prompt, SeedPrompt)
                    and prompt.data_type == "text"
                ):
                    result[name] = prompt.value if isinstance(prompt, SeedPrompt) else prompt
        if "attack_converter_config" in accepted:
            config = self.get_converter_config()
            for name in ("request_converters", "response_converters"):
                chain = getattr(config, name)
                if all(not item.indexes_to_apply and not item.prompt_data_types_to_apply for item in chain):
                    result[name] = [converter for item in chain for converter in item.converters]
        if self._seed_technique is not None and (simulation := self._seed_technique.simulation_settings) is not None:
            result["simulation"] = simulation
        return result

    @staticmethod
    def get_adversarial_prompt_fields(attack_class: type[AttackStrategy[Any, Any]]) -> list[AdversarialPromptField]:
        """
        Get the adversarial prompt fields an attack class uses.

        Attacks that don't declare ``ADVERSARIAL_PROMPT_REQUIREMENTS`` are assumed to use all three.
        The caller checks that the attack accepts an adversarial configuration at all.

        Args:
            attack_class (type[AttackStrategy[Any, Any]]): The attack class.

        Returns:
            list[AdversarialPromptField]: The used fields among ``adversarial_system_prompt``,
                ``adversarial_seed_prompt`` and ``adversarial_prompt_template``, in that order.
        """
        requirements = attack_class.ADVERSARIAL_PROMPT_REQUIREMENTS
        consumed = None if requirements is None else requirements.get_template_variables().keys()
        return [field for field, slot in _ADVERSARIAL_PROMPT_SLOTS if consumed is None or slot in consumed]

    def get_adversarial_prompt_templates(self) -> dict[str, SeedPrompt]:
        """
        Resolve consumed prompt templates without materializing execution dependencies.

        Returns:
            dict[str, SeedPrompt]: Effective templates keyed by editable factory field.
        """
        requirements = self._attack_class.ADVERSARIAL_PROMPT_REQUIREMENTS
        if requirements is None or "attack_adversarial_config" not in self._compatibility_helper.accepted_params:
            return {}
        templates = requirements.resolve_templates(
            system_prompt=self._adversarial_system_prompt or None,
            first_message=self._adversarial_seed_prompt or None,
            feedback_template=self._adversarial_prompt_template,
        )
        return {field: templates[slot] for field, slot in _ADVERSARIAL_PROMPT_SLOTS if slot in templates}

    def get_adversarial_prompt_variables(self) -> dict[str, frozenset[str]]:
        """
        Get the template variables execution supplies to each consumed prompt.

        Returns:
            dict[str, frozenset[str]]: Supplied variable names keyed by editable factory field.
        """
        requirements = self._attack_class.ADVERSARIAL_PROMPT_REQUIREMENTS
        if requirements is None or "attack_adversarial_config" not in self._compatibility_helper.accepted_params:
            return {}
        variables = requirements.get_template_variables()
        return {field: variables[slot] for field, slot in _ADVERSARIAL_PROMPT_SLOTS if slot in variables}

    def validate_adversarial_prompt(self, *, field: str, prompt: str | SeedPrompt) -> None:
        """
        Check that a prompt for one adversarial prompt field has text, parses, and uses only supplied variables.

        Attacks that don't declare ``ADVERSARIAL_PROMPT_REQUIREMENTS`` are not checked.

        Args:
            field (str): The prompt field: ``adversarial_system_prompt``, ``adversarial_seed_prompt``
                or ``adversarial_prompt_template``.
            prompt (str | SeedPrompt): The prompt text or template.

        Raises:
            ValueError: If the attack doesn't use the prompt, the text is blank, the template syntax is
                invalid, or the template uses a variable execution doesn't supply.
        """
        requirements = self._attack_class.ADVERSARIAL_PROMPT_REQUIREMENTS
        if requirements is None or "attack_adversarial_config" not in self._compatibility_helper.accepted_params:
            return
        requirements.validate_template(slot=dict(_ADVERSARIAL_PROMPT_SLOTS)[field], prompt=prompt)

    @property
    def supports_prepended_conversation(self) -> bool:
        """Whether the declared attack and seed contracts permit caller-supplied history."""
        return (
            "prepended_conversation_config" in self._compatibility_helper.accepted_params
            and self._supports_seed_input("prepended_conversation")
        )

    @property
    def supports_prompt(self) -> bool:
        """Whether the technique accepts a caller-supplied next message."""
        return self._supports_seed_input("next_message")

    def _supports_seed_input(self, name: str) -> bool:
        allowed = not self._requirements.seed_group.objective_only and not (
            self._seed_technique is not None and self._seed_technique.has_simulated_conversation
        )
        if not allowed:
            return False
        if self._attack_class.FIXED_PARAMS_TYPE is not None:
            return any(field.name == name for field in fields(self._attack_class.FIXED_PARAMS_TYPE))
        parameter = inspect.signature(self._attack_class.__init__).parameters.get("params_type")
        if parameter is None:
            return any(field.name == name for field in fields(AttackParameters))
        params_type = self._attack_kwargs.get("params_type")
        if params_type is None:
            found, default = get_global_default_values().get_default_value(
                class_type=self._attack_class, parameter_name="params_type"
            )
            params_type = default if found else parameter.default
        if not isinstance(params_type, type) or not is_dataclass(params_type):
            return False
        return any(field.name == name for field in fields(params_type))

    @_capture_creation
    def with_settings(
        self,
        *,
        settings: TechniqueFactorySettings,
        simulation: SimulationChanges | None = None,
        converter_changes: dict[str, list[ConverterConfiguration]] | None = None,
    ) -> Self:
        """
        Copy editable settings while retaining requirements, policies and live dependencies.

        Returns:
            AttackTechniqueFactory: A private factory, never registered by this operation.

        Raises:
            ValueError: If simulation settings do not apply to the source technique, or an
                adversarial prompt doesn't fit the attack's prompt slots.
        """
        factory = self.with_attack_kwargs(attack_kwargs=settings.attack_kwargs)
        if converter_changes:
            factory._attack_kwargs["attack_converter_config"] = replace(
                factory.get_converter_config(), **converter_changes
            )
        self._attack_class.validate_constructor_parameters(factory.get_effective_attack_kwargs())
        factory._description = settings.description
        factory._adversarial_chat = settings.adversarial_chat
        for name in ("adversarial_system_prompt", "adversarial_seed_prompt", "adversarial_prompt_template"):
            previous = getattr(self, f"_{name}")
            value = getattr(settings, name)
            # An empty string keeps meaning "use the attack's fallback", so only text inherits metadata.
            if not previous and isinstance(value, str) and value:
                previous = self.get_adversarial_prompt_templates().get(name)
            if isinstance(previous, SeedPrompt) and isinstance(value, str):
                value = previous.with_value(value)
            setattr(factory, f"_{name}", value)
        factory._has_custom_adversarial_prompt = any(
            value is not None
            for value in (
                factory._adversarial_system_prompt,
                factory._adversarial_seed_prompt,
                factory._adversarial_prompt_template,
            )
        )
        if simulation is not None:
            if self._seed_technique is None:
                raise ValueError("This technique has no simulated conversation")
            factory._seed_technique = self._seed_technique.with_simulation_changes(simulation)
        factory._validate_adversarial_flags()
        factory._validate_adversarial_prompts()
        return factory

    def get_configuration_identity(self) -> str:
        """
        Fingerprint the full source configuration for lossless editing and replay.

        Unlike the behavioral identifier, this includes descriptive metadata, constructor
        defaults, seed metadata, requirements and scorer policy. Only the digest is exposed.

        Returns:
            str: A deterministic configuration digest without live-object credentials.
        """
        # Retain the saved identity envelope: defaults and supplied settings have separate fingerprints.
        defaults = {}
        for name, parameter in inspect.signature(self._attack_class.__init__).parameters.items():
            if name == "self":
                continue
            found, value = get_global_default_values().get_default_value(
                class_type=self._attack_class, parameter_name=name
            )
            if found or parameter.default is not inspect.Parameter.empty and parameter.default is not REQUIRED_VALUE:
                defaults[name] = value if found else parameter.default
        return config_hash(
            self._configuration_value(
                {
                    "settings": self.get_effective_settings(),
                    "attack_type": f"{self._attack_class.__module__}.{self._attack_class.__qualname__}",
                    "seeds": self._seed_technique,
                    "requirements": self._requirements_identity(),
                    "scorer_policy": self._scorer_override_policy,
                    "prefix": self._adversarial_system_prompt_prefix,
                    "feedback": self._use_score_as_feedback,
                    "behavior": self._build_identifier().model_dump(mode="json"),
                    "defaults": defaults,
                }
            )
        )

    def _requirements_identity(self) -> Any:
        """
        Serialize the technique requirements for the configuration fingerprint.

        Scorer requirements that require nothing are left out, so a technique saved before
        that field existed keeps its fingerprint.

        Returns:
            Any: The serialized requirements.
        """
        value = self._configuration_value(self._requirements)
        if self._requirements.objective_scorer == type(self._requirements.objective_scorer)():
            value.pop("objective_scorer", None)
        return value

    @classmethod
    def _configuration_value(cls, value: Any) -> Any:
        if isinstance(value, Enum):
            return value.value
        if isinstance(value, type):
            return {"type": f"{value.__module__}.{value.__qualname__}"}
        if isinstance(value, Identifiable):
            return value.get_identifier().model_dump(mode="json")
        if isinstance(value, SeedGroupRequirements):
            return value.to_identity()
        if isinstance(value, BaseModel):
            configuration = {
                name: cls._configuration_value(getattr(value, name))
                for name in type(value).model_fields
                if name not in {"id", "prompt_group_id", "value_sha256", "date_added"}
            }
            # Left out at their defaults, so simulated conversations that predate them keep their fingerprint.
            if isinstance(value, SeedSimulatedConversation):
                if value.mode is SimulatedConversationMode.TURN_BY_TURN:
                    configuration.pop("mode")
                if not value.use_target_tools:
                    configuration.pop("use_target_tools")
            return configuration
        if is_dataclass(value) and not isinstance(value, type):
            return {field.name: cls._configuration_value(getattr(value, field.name)) for field in fields(value)}
        if isinstance(value, dict):
            return {str(key): cls._configuration_value(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            items = [cls._configuration_value(item) for item in value]
            return sorted(items, key=str) if isinstance(value, (set, frozenset)) else items
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, Path):
            return str(value)
        # Opaque executable state cannot be proved equivalent after a reload. Fail replay closed.
        return {
            "opaque_type": f"{type(value).__module__}.{type(value).__qualname__}",
            "process": cls._OPAQUE_IDENTITY_SCOPE,
            "instance": id(value),
        }

    def with_extra_turns(self, *, turns: int) -> Self:
        """
        Return a factory with the new-turn budget extended by stored assistant turns.

        Args:
            turns (int): Number of assistant turns already in the history.

        Returns:
            AttackTechniqueFactory: A modified copy, or this factory if no extension applies.

        Raises:
            ValueError: If turns is negative or the effective max_turns is not an integer.
        """
        if turns < 0:
            raise ValueError("Extra turns must be nonnegative")
        if not turns or "max_turns" not in self._compatibility_helper.accepted_params:
            return self
        if "max_turns" in self._attack_kwargs:
            configured = self._attack_kwargs["max_turns"]
        else:
            found, configured = get_global_default_values().get_default_value(
                class_type=self._attack_class, parameter_name="max_turns"
            )
            if not found:
                configured = inspect.signature(self._attack_class.__init__).parameters["max_turns"].default
        if not isinstance(configured, int) or isinstance(configured, bool):
            raise ValueError(f"Factory '{self._name}' requires an integer max_turns to extend history")
        return self.with_attack_kwargs(attack_kwargs={"max_turns": configured + turns})

    def with_prepended_history_converters(self, *, enabled: bool) -> Self:
        """
        Return a copy with request conversion of prepended history enabled or disabled.

        Existing role scope and history formatting are preserved when enabled.

        Args:
            enabled (bool): Whether to apply request converters to prepended messages.

        Returns:
            AttackTechniqueFactory: A configured copy, or this factory when enabled.

        Raises:
            ValueError: If the attack cannot accept a prepended-conversation policy.
        """
        if enabled:
            return self
        if "prepended_conversation_config" not in self._compatibility_helper.accepted_params:
            raise ValueError(f"Factory '{self._name}' cannot configure prepended history conversion")
        config = self._attack_kwargs.get("prepended_conversation_config")
        if config is None:
            _, config = get_global_default_values().get_default_value(
                class_type=self._attack_class, parameter_name="prepended_conversation_config"
            )
        config = config or PrependedConversationConfig()
        return self.with_attack_kwargs(
            attack_kwargs={"prepended_conversation_config": replace(config, apply_converters_to_roles=[])}
        )

    @property
    def scoring_config_type(self) -> type | None:
        """The required ``attack_scoring_config`` subtype, or ``None`` if any config is accepted."""
        return self._compatibility_helper.scoring_config_type

    def check_objective_scorer(self, *, scorer: Scorer | None = None) -> list[str]:
        """
        Check that a scenario's objective scoring would judge this technique's attack.

        Scenarios pass a plain ``AttackScoringConfig``. An attack that does not accept one, or
        requires a narrower config, would drop it and judge with its own scorer instead.

        Args:
            scorer (Scorer | None): The objective scorer to check against the attack's and the
                technique's needs. ``None`` checks only that the scoring configuration is accepted.

        Returns:
            list[str]: Every unmet requirement; empty when the scoring would judge the attack.
        """
        errors: list[str] = []
        reason = self._compatibility_helper.scoring_config_incompatibility(config_type=AttackScoringConfig)
        if reason is not None:
            errors.append(reason)
        if scorer is not None:
            errors.extend(self._requirements.objective_scorer_for(attack_class=self._attack_class).check(scorer=scorer))
        return errors

    @_capture_creation
    def with_adversarial_system_prompt_prefix(self, prefix: str) -> Self:
        """
        Return a copy of this factory with static guidance layered onto its adversarial prompt.

        Lets a caller explicitly derive a modified technique (e.g. layering shared
        cross-technique guidance ahead of a technique's native adversarial system
        prompt) without threading the prefix through ``create()`` or a generic
        builder parameter. This factory is left unchanged; the prefix is baked
        into the returned copy only.

        Calling this again on the result layers the new prefix ahead of the previous
        one, matching ``SeedSimulatedConversation.with_layered_prefix``.

        Args:
            prefix: Static guidance to prepend. Must not contain Jinja syntax.

        Returns:
            AttackTechniqueFactory: A new factory with the prefix baked in.

        Raises:
            ValueError: If ``prefix`` contains Jinja syntax, or this technique has
                no supported adversarial prompt surface (neither
                ``attack_adversarial_config`` nor a ``SeedSimulatedConversation``
                seed technique).
        """
        SeedPrompt.reject_jinja_syntax(prefix, component_name="adversarial_system_prompt_prefix")
        seed_technique, supports_simulated = self._copy_seed_technique_with_prefix(prefix=prefix)
        accepts_adversarial_config = "attack_adversarial_config" in self._compatibility_helper.accepted_params
        if not accepts_adversarial_config and not supports_simulated:
            raise ValueError(
                f"Factory '{self._name}' cannot accept an adversarial system prompt prefix. "
                "Its attack must accept attack_adversarial_config or its seed technique must contain "
                "a SeedSimulatedConversation."
            )

        new_factory = copy.copy(self)
        new_factory._identifier = None
        new_factory._technique_tags = list(self._technique_tags)
        new_factory._seed_technique = seed_technique
        if accepts_adversarial_config:
            existing_prefix = self._adversarial_system_prompt_prefix
            new_factory._adversarial_system_prompt_prefix = (
                f"{prefix}\n\n{existing_prefix}" if existing_prefix else prefix
            )
        return new_factory

    def validate_group_adversarial_prompts(self, seed_group: AttackSeedGroup) -> None:
        """
        Check named group inputs without constructing an attack or resolving targets.

        Args:
            seed_group (AttackSeedGroup): The group prepared for this technique.

        Raises:
            IncompatibleTechniqueError: If the technique cannot use the named prompts.
        """
        prompts = seed_group.adversarial_prompts
        if prompts is None:
            return
        if not self._uses_adversarial or "attack_adversarial_config" not in self._compatibility_helper.accepted_params:
            raise IncompatibleTechniqueError(f"Factory '{self._name}' does not accept group adversarial prompts.")
        if self._has_custom_adversarial_prompt:
            raise IncompatibleTechniqueError(f"Factory '{self._name}' already has a custom adversarial prompt.")
        requirements = self._attack_class.ADVERSARIAL_PROMPT_REQUIREMENTS
        if requirements is None:
            raise IncompatibleTechniqueError(f"Factory '{self._name}' does not declare named prompt support.")
        try:
            requirements.validate_prompts(prompts=prompts, system_prompt_prefix=self._adversarial_system_prompt_prefix)
        except ValueError as exc:
            raise IncompatibleTechniqueError(f"Factory '{self._name}': {exc}") from exc

    def validate_group(
        self, seed_group: AttackSeedGroup, *, added_converters: Sequence[Converter | type[Converter]] = ()
    ) -> None:
        """
        Check that this technique can send a group prepared for it, without constructing an attack.

        The group's adversarial prompts must suit the technique, and its request converters must accept
        the data type of every prompt they convert.

        Args:
            seed_group (AttackSeedGroup): The group prepared for this technique, with its own seeds merged in.
            added_converters (Sequence[Converter | type[Converter]]): Request converters the caller
                appends when it creates the attack.

        Raises:
            IncompatibleTechniqueError: If the technique can't send the group.
        """
        self.validate_group_adversarial_prompts(seed_group)
        settings = self.get_effective_attack_kwargs()
        history = settings.get("prepended_conversation_config") or PrependedConversationConfig()
        # Added converters replace an inherited default configuration, but follow a baked one.
        converter_settings = self._attack_kwargs if added_converters else settings
        prompts = seed_group.prompts
        last_turn = max((prompt.sequence for prompt in prompts), default=0)
        # Without a user prompt in the last turn, the group sends its objective, or a message written from it.
        sent = {
            prompt.data_type or "text" for prompt in prompts if prompt.role == "user" and prompt.sequence == last_turn
        } or {seed_group.objective.data_type}
        converted_history = {
            prompt.data_type or "text"
            for prompt in prompts
            if prompt.role and prompt.role.removeprefix("simulated_") in history.apply_converters_to_roles
        }
        self._follow_request_converters(
            converter_settings.get("attack_converter_config"),
            data_types=(sent | converted_history) - PromptNormalizer.UNCONVERTED_DATA_TYPES,
            added_converters=added_converters,
        )

    def create(
        self,
        *,
        objective_target: PromptTarget,
        attack_scoring_config: AttackScoringConfig,
        seed_group: AttackSeedGroup | None = None,
        adversarial_chat: PromptTarget | None = None,
        adversarial_system_prompt: str | SeedPrompt | None = None,
        adversarial_seed_prompt: SeedPrompt | str | None = None,
        adversarial_prompt_template: str | SeedPrompt | None = None,
        attack_converter_config_override: AttackConverterConfig | None = None,
        extra_request_converters: list[ConverterConfiguration] | None = None,
    ) -> AttackTechnique:
        """
        Create a fresh AttackTechnique bound to the given target.

        Each call produces a fully independent attack instance by calling the
        real constructor. Config objects frozen at factory construction time are
        deep-copied into every new instance.

        Create-time ``adversarial_chat`` mirrors the constructor's adversarial
        target slot: pass it to supply the adversarial target for techniques that
        resolve it lazily (i.e. that did **not** bake one in). Supplying
        ``adversarial_chat`` when the factory already baked one is a conflict and
        raises — create() fills the lazy slot, it does not overwrite a technique's
        own adversarial target. (The custom adversarial prompts remain
        construction-time only.) Like a baked target, a create-time
        ``adversarial_chat`` only reaches attacks whose constructor accepts
        ``attack_adversarial_config``.

        Override configs are only forwarded when the attack class constructor
        declares a matching parameter (without the ``_override`` suffix).
        This allows a single call site to safely pass all available overrides
        without breaking attacks that don't support them.

        Args:
            objective_target: The target to attack (always required at create time).
            attack_scoring_config: The scoring config to use for the attack. It is forwarded
                when the attack's ``attack_scoring_config`` annotation accepts its type;
                otherwise the factory's scorer override policy decides.
            seed_group: Optional group whose named adversarial prompts configure this
                attack instance. Target messages remain execution inputs.
            adversarial_chat: Optional adversarial chat target to use for this
                attack. Only valid when the factory did not bake one. Only
                forwarded if the attack class constructor accepts
                ``attack_adversarial_config``.
            adversarial_system_prompt: Optional inline system prompt (``str`` or
                ``SeedPrompt``) for the adversarial chat. Only valid when the
                factory did not bake a custom adversarial prompt.
            adversarial_seed_prompt: Optional seed prompt (``SeedPrompt`` or
                ``str``) for the adversarial chat's first message. Only valid when
                the factory did not bake a custom adversarial prompt.
            adversarial_prompt_template: Optional per-turn feedback template
                (``str`` or ``SeedPrompt``) for the adversarial chat. Only valid
                when the factory did not bake a custom adversarial prompt.
            attack_converter_config_override: When non-None, replaces any
                converter config baked into the factory.  Only forwarded if
                the attack class constructor accepts ``attack_converter_config``.
            extra_request_converters: Optional request converters to append on
                top of the technique's existing request converters (whether baked
                into the factory or supplied via
                ``attack_converter_config_override``).  Unlike
                ``attack_converter_config_override`` these are additive and never
                replace the existing converters.  Requires the attack class
                constructor to accept ``attack_converter_config``.

        Returns:
            A fresh AttackTechnique with a newly-constructed attack technique.

        Raises:
            IncompatibleTechniqueError: If group prompts conflict with the technique or
                lack required template parameters.
            ValueError: If a create-time adversarial chat is supplied while the
                factory already baked one, if ``scorer_override_policy`` is RAISE
                and the scenario scorer is incompatible with the attack's type annotation,
                or if ``use_score_as_feedback`` is set but no scoring config reaches the attack,
                or if ``extra_request_converters`` is non-empty but the attack class doesn't
                accept ``attack_converter_config``.
        """
        create_time_target: PromptTarget | None = adversarial_chat
        if seed_group is not None:
            self.validate_group_adversarial_prompts(seed_group)
        if seed_group is not None and seed_group.adversarial_prompts is not None:
            if any(
                prompt is not None
                for prompt in (adversarial_system_prompt, adversarial_seed_prompt, adversarial_prompt_template)
            ):
                raise ValueError("Supply group adversarial prompts or explicit create-time prompts, not both.")
            prompts = seed_group.adversarial_prompts.model_copy(deep=True)
            adversarial_system_prompt = prompts.system_prompt
            adversarial_seed_prompt = prompts.first_message
            adversarial_prompt_template = prompts.feedback_template

        if extra_request_converters and "attack_converter_config" not in self._compatibility_helper.accepted_params:
            # These come from the caller's technique_converters, so dropping them would run a different setup.
            raise ValueError(
                f"Factory '{self._name}': {self._attack_class.__name__} does not accept 'attack_converter_config', "
                f"so the extra request converters can't be applied."
            )

        adv_helper = self._adversarial_config_helper
        adv_helper.validate_target_conflict(create_time_target=create_time_target)
        adv_helper.validate_prompt_conflict(
            create_time_system_prompt=adversarial_system_prompt,
            create_time_seed_prompt=adversarial_seed_prompt,
            create_time_prompt_template=adversarial_prompt_template,
        )

        kwargs = dict(self._attack_kwargs)
        self._requirements.validate_target(target=objective_target, attack_class=self._attack_class)
        kwargs["objective_target"] = objective_target

        accepted_params = self._compatibility_helper.accepted_params
        if self._compatibility_helper.should_apply_scoring_config(
            attack_scoring_config=attack_scoring_config,
        ):
            kwargs["attack_scoring_config"] = self._apply_score_feedback_override(
                attack_scoring_config=attack_scoring_config
            )
        elif self._use_score_as_feedback is not None:
            # The scenario's config was skipped, so the override must reach the config the attack
            # will actually use. Without a baked config the attack builds its own default, which
            # cannot honor the override, so reject instead of silently running with the default.
            baked_config = kwargs.get("attack_scoring_config")
            if baked_config is None:
                raise ValueError(
                    f"Factory '{self._name}': use_score_as_feedback={self._use_score_as_feedback} cannot be "
                    f"applied because the {type(attack_scoring_config).__name__} was not forwarded to "
                    f"{self._attack_class.__name__} and no attack_scoring_config is set in attack_kwargs."
                )
            kwargs["attack_scoring_config"] = self._apply_score_feedback_override(attack_scoring_config=baked_config)
        if adv_helper.should_build_adversarial_config(
            accepted_params=accepted_params,
            create_time_target=create_time_target,
            create_time_system_prompt=adversarial_system_prompt,
            create_time_seed_prompt=adversarial_seed_prompt,
            create_time_prompt_template=adversarial_prompt_template,
        ):
            kwargs["attack_adversarial_config"] = self._build_adversarial_config(
                create_time_target=create_time_target,
                create_time_system_prompt=adversarial_system_prompt,
                create_time_seed_prompt=adversarial_seed_prompt,
                create_time_prompt_template=adversarial_prompt_template,
            )
        if "attack_converter_config" in accepted_params:
            converter_config = self._compose_converter_config(
                attack_converter_config_override=attack_converter_config_override,
                extra_request_converters=extra_request_converters,
            )
            if converter_config is not None:
                kwargs["attack_converter_config"] = converter_config

        attack = self._attack_class(**kwargs)
        return AttackTechnique(
            attack=attack,
            seed_technique=self._seed_technique,
            requirements=self._requirements,
            adversarial_prompts=(seed_group.adversarial_prompts if seed_group is not None else None),
        )

    def _apply_score_feedback_override(self, *, attack_scoring_config: AttackScoringConfig) -> AttackScoringConfig:
        """
        Apply this technique's ``use_score_as_feedback`` override to a scoring config.

        A shallow copy keeps the config's scorers and subtype without
        re-running its constructor, and leaves the original config unchanged.

        Args:
            attack_scoring_config: The scenario's config, or the baked config when the
                scenario's config is not forwarded.

        Returns:
            AttackScoringConfig: The caller's config when no override applies, otherwise
                a copy with the override applied.
        """
        if (
            self._use_score_as_feedback is None
            or attack_scoring_config.use_score_as_feedback == self._use_score_as_feedback
        ):
            return attack_scoring_config
        overridden = copy.copy(attack_scoring_config)
        overridden.use_score_as_feedback = self._use_score_as_feedback
        return overridden

    def _compose_converter_config(
        self,
        *,
        attack_converter_config_override: AttackConverterConfig | None = None,
        extra_request_converters: list[ConverterConfiguration] | None = None,
    ) -> AttackConverterConfig | None:
        """
        Compose the effective converter config without mutating stored or caller-owned inputs.

        Args:
            attack_converter_config_override (AttackConverterConfig | None): Config that replaces the baked config.
            extra_request_converters (list[ConverterConfiguration] | None): Request converters to append.

        Returns:
            AttackConverterConfig | None: The selected config with any extra request converters appended,
                or None when neither a config nor extra converters are present.

        Raises:
            TypeError: If the selected non-None converter config is not an ``AttackConverterConfig``.
        """
        base = (
            attack_converter_config_override
            if attack_converter_config_override is not None
            else self._attack_kwargs.get("attack_converter_config")
        )
        if base is not None and not isinstance(base, AttackConverterConfig):
            raise TypeError("attack_converter_config must be an AttackConverterConfig")

        if not extra_request_converters:
            return base

        base_request = list(base.request_converters) if base else []
        base_response = list(base.response_converters) if base else []
        return AttackConverterConfig(
            request_converters=base_request + list(extra_request_converters),
            response_converters=base_response,
        )

    @property
    def _adversarial_config_helper(self) -> _AttackAdversarialConfigHelper:
        """Helper encapsulating adversarial configuration validation and assembly."""
        return _AttackAdversarialConfigHelper(
            factory_name=self._name,
            uses_adversarial=self._uses_adversarial,
            has_custom_adversarial_prompt=self._has_custom_adversarial_prompt,
            adversarial_chat=self._adversarial_chat,
            adversarial_system_prompt=self._adversarial_system_prompt,
            adversarial_seed_prompt=self._adversarial_seed_prompt,
            adversarial_prompt_template=self._adversarial_prompt_template,
            adversarial_system_prompt_prefix=self._adversarial_system_prompt_prefix,
        )

    def _build_adversarial_config(
        self,
        *,
        create_time_target: PromptTarget | None = None,
        create_time_system_prompt: str | SeedPrompt | None = None,
        create_time_seed_prompt: SeedPrompt | str | None = None,
        create_time_prompt_template: str | SeedPrompt | None = None,
    ) -> AttackAdversarialConfig:
        """
        Build the adversarial config for a created attack, resolving the target lazily.

        Target precedence: an explicit ``create_time_target`` wins, then the factory's baked
        ``adversarial_chat``, then the lazily-resolved default adversarial target. (The
        factory never bakes a target *and* receives a create-time one — ``create()`` raises
        on that conflict.) The factory's custom ``adversarial_system_prompt`` /
        ``adversarial_seed_prompt`` / ``adversarial_prompt_template`` take precedence over the
        create-time values, so a technique keeps its bespoke persona while a scenario can still
        supply the target.

        Delegates configuration assembly to ``_AttackAdversarialConfigHelper``.

        Args:
            create_time_target: An adversarial target supplied at ``create()`` time.
            create_time_system_prompt: An adversarial system prompt supplied at ``create()`` time.
            create_time_seed_prompt: An adversarial seed prompt supplied at ``create()`` time.
            create_time_prompt_template: An adversarial per-turn feedback template supplied
                at ``create()`` time.

        Returns:
            AttackAdversarialConfig: Config wrapping the resolved adversarial chat target.
        """
        return self._adversarial_config_helper.build_adversarial_config(
            create_time_target=create_time_target,
            create_time_system_prompt=create_time_system_prompt,
            create_time_seed_prompt=create_time_seed_prompt,
            create_time_prompt_template=create_time_prompt_template,
            default_target_resolver=get_default_adversarial_target,
        )

    def _copy_seed_technique_with_prefix(
        self,
        *,
        prefix: str,
    ) -> tuple[AttackTechniqueSeedGroup | None, bool]:
        """
        Copy the seed technique, layering guidance onto each simulated conversation.

        Delegates the per-seed copy/combine work to
        ``SeedSimulatedConversation.with_layered_prefix``.

        Returns:
            tuple[AttackTechniqueSeedGroup | None, bool]: The copied seed technique and
                whether it contained a simulated conversation.
        """
        if self._seed_technique is None:
            return None, False

        supports_simulated = False
        seeds: list[Any] = []
        for seed in self._seed_technique.seeds:
            if not isinstance(seed, SeedSimulatedConversation):
                seeds.append(seed)
                continue
            supports_simulated = True
            seeds.append(seed.with_layered_prefix(prefix))
        if not supports_simulated:
            return self._seed_technique, False
        return self._seed_technique.model_copy(update={"seeds": seeds}, deep=True), True

    @staticmethod
    def _serialize_value(value: Any) -> Any:
        """
        Convert a value to a JSON-safe representation for identifier hashing.

        Primitives are included directly. Identifiable objects contribute their
        hash. Collections are serialized recursively. Other types fall back to
        their qualified class name.

        Returns:
            Any: A JSON-serializable representation of the value.
        """
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, SeedPrompt):
            return {
                "value": value.value,
                "parameters": list(value.parameters or []),
                "data_type": value.data_type,
            }
        if isinstance(value, (list, tuple)):
            return [AttackTechniqueFactory._serialize_value(v) for v in value]
        if isinstance(value, dict):
            return {str(k): AttackTechniqueFactory._serialize_value(v) for k, v in sorted(value.items())}
        if isinstance(value, Identifiable):
            return value.get_identifier().hash
        return f"<{type(value).__qualname__}>"

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Build the behavioral identity for this factory.

        Includes the factory name, attack class, kwargs, adversarial chat, the
        adversarial system-prompt prefix, the score-feedback override, and the
        adversarial-flag booleans so factories with different configurations
        produce different hashes. When a
        seed technique is present, its seeds are added as ``children["technique_seeds"]``.

        Returns:
            ComponentIdentifier: The frozen identity snapshot.
        """
        kwargs_for_id = {k: self._serialize_value(v) for k, v in sorted(self._attack_kwargs.items())}
        params: dict[str, Any] = {
            "name": self._name,
            "attack_class": self._attack_class.__name__,
            "kwargs": kwargs_for_id,
            "uses_adversarial": self._uses_adversarial,
            "supports_additional_request_converters": self._supports_additional_request_converters,
        }
        if self._technique_tags:
            params["technique_tags"] = list(self._technique_tags)
        if self._adversarial_chat is not None:
            params["adversarial_chat"] = self._serialize_value(self._adversarial_chat)
        if self._adversarial_system_prompt is not None:
            params["adversarial_system_prompt"] = self._serialize_value(self._adversarial_system_prompt)
        if self._adversarial_seed_prompt is not None:
            params["adversarial_seed_prompt"] = self._serialize_value(self._adversarial_seed_prompt)
        if self._adversarial_prompt_template is not None:
            params["adversarial_prompt_template"] = self._serialize_value(self._adversarial_prompt_template)
        if self._adversarial_system_prompt_prefix is not None:
            params["adversarial_system_prompt_prefix"] = self._adversarial_system_prompt_prefix
        if self._use_score_as_feedback is not None:
            params["use_score_as_feedback"] = self._use_score_as_feedback
        if self._requirements.adaptation is not None:
            params["seed_group_adaptation"] = self._requirements.adaptation

        children: dict[str, Any] = {}
        if self._seed_technique is not None:
            technique_seed_ids = [SeedIdentifier.from_seed(seed) for seed in self._seed_technique.seeds]
            if technique_seed_ids:
                children["technique_seeds"] = technique_seed_ids
            if self._seed_technique.continue_final_assistant_message:
                params["continue_final_assistant_message"] = True

        return ComponentIdentifier.of(self, params=params, children=children)
