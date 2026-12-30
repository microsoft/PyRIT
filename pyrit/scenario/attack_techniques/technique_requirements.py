# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Shared compatibility checks and input preparation for attack techniques."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from pyrit.executor.attack import RedTeamingAttack
from pyrit.models import (
    AttackSeedGroup,
    MatchesObjectiveInContext,
    Message,
    SeedGroupOutcome,
    SeedGroupRequirements,
    SimulatedConversationMode,
)
from pyrit.prompt_target import TargetRequirements
from pyrit.score import ScorerRequirements

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pyrit.executor.attack import AttackStrategy
    from pyrit.models import AttackTechniqueSeedGroup, ChatMessageRole, PromptDataType, SeedSimulatedConversation
    from pyrit.prompt_normalizer import ConverterConfiguration
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.attack_technique_factory import AttackTechniqueFactory
    from pyrit.score import Scorer

logger = logging.getLogger(__name__)


class IncompatibleTechniquePolicy(StrEnum):
    """Scenario action when a technique cannot use a target or dataset group."""

    SKIP = "skip"
    RAISE = "raise"


class IncompatibleTechniqueError(ValueError):
    """A known target, dataset-input, or seed-composition mismatch."""


@dataclass(frozen=True)
class TechniqueRequirements:
    """
    The objective-target, dataset, and objective-scorer requirements declared by a technique.

    ``objective_scorer`` states algorithm needs only, such as float feedback for ranking.
    Reusable techniques never declare a scenario-specific evaluation.
    """

    objective_target: TargetRequirements = field(default_factory=TargetRequirements)
    seed_group: SeedGroupRequirements = field(default_factory=SeedGroupRequirements)
    objective_scorer: ScorerRequirements = field(default_factory=ScorerRequirements)

    def __post_init__(self) -> None:
        """
        Reject a scenario-specific evaluation or condition set on a reusable technique.

        Raises:
            TypeError: If ``objective_scorer`` is not ``ScorerRequirements``.
            ValueError: If it names an evaluation or condition types.
        """
        if not isinstance(self.objective_scorer, ScorerRequirements):
            raise TypeError("TechniqueRequirements.objective_scorer must be ScorerRequirements.")
        if self.objective_scorer.evaluation is not None:
            raise ValueError(
                "Technique requirements declare algorithm needs, not an evaluation. "
                "Put the evaluation on the scenario or the dataset source."
            )
        if self.objective_scorer.conditions:
            raise ValueError(
                "Technique requirements declare algorithm needs, not the conditions a population carries. "
                "Declare conditions on the scenario."
            )

    def objective_scorer_for(self, *, attack_class: type[AttackStrategy[Any, Any]]) -> ScorerRequirements:
        """
        Combine the attack class's scorer needs with the technique's own.

        Args:
            attack_class (type[AttackStrategy]): The technique's attack class.

        Returns:
            ScorerRequirements: What any objective scorer for this technique must provide.
        """
        return ScorerRequirements.combine(attack_class.OBJECTIVE_SCORER_REQUIREMENTS, self.objective_scorer)

    @property
    def adaptation(self) -> str | None:
        """The permitted execution-input transformation, if any."""
        return "objective_only" if self.seed_group.try_adapt else None

    def check_target(self, *, target: PromptTarget, attack_class: type[AttackStrategy[Any, Any]]) -> list[str]:
        """
        Check both the attack contract and the technique's declared contract.

        Args:
            target (PromptTarget): The objective target.
            attack_class (type[AttackStrategy]): The technique's attack class.

        Returns:
            list[str]: All unmet target requirements, without flattening subclass rules.
        """
        return [
            *attack_class.TARGET_REQUIREMENTS.check(target=target),
            *self.objective_target.check(target=target),
        ]

    def validate_target(self, *, target: PromptTarget, attack_class: type[AttackStrategy[Any, Any]]) -> None:
        """
        Require both target contracts to pass.

        Args:
            target (PromptTarget): The objective target.
            attack_class (type[AttackStrategy]): The technique's attack class.

        Raises:
            IncompatibleTechniqueError: If either target contract cannot be met.
        """
        errors = self.check_target(target=target, attack_class=attack_class)
        if errors:
            raise IncompatibleTechniqueError("\n".join(errors))


#: For a sequence, which runs from the objective. Its attempts prepare the rest of the seed group, including
#: the prompts that carry an objective's context.
OBJECTIVE_ONLY = TechniqueRequirements(
    seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True, adapt_contextual_objectives=True)
)


@dataclass(frozen=True)
class PreparedSeedGroup:
    """An execution copy and the transformation applied to its dataset input."""

    seed_group: AttackSeedGroup
    adaptation: str | None = None


def prepare_seed_group(
    *,
    seed_group: AttackSeedGroup,
    requirements: SeedGroupRequirements,
    seed_technique: AttackTechniqueSeedGroup | None = None,
    validate_group: Callable[[AttackSeedGroup], None] | None = None,
) -> PreparedSeedGroup:
    """
    Check dataset input, apply permitted adaptation, then validate the full merge.

    A group whose objective has a ``MatchesObjectiveInContext`` condition is not reduced to its objective,
    since its prompts carry the context the objective refers to, unless ``adapt_contextual_objectives``
    permits it. Such a group without prompts, as a dataset filter that matches only the objective leaves it,
    is rejected.

    Args:
        seed_group (AttackSeedGroup): The original dataset group.
        requirements (SeedGroupRequirements): Constraints on the dataset input only.
        seed_technique (AttackTechniqueSeedGroup | None): Technique-owned seeds to compose.
        validate_group (Callable | None): Prompt-binding checks on the prepared execution group.

    Returns:
        PreparedSeedGroup: An independent execution copy and any applied adaptation.

    Raises:
        IncompatibleTechniqueError: If input requirements or composition cannot be met.
    """
    return _prepare_seed_group(
        seed_group=seed_group,
        requirements=requirements,
        seed_technique=seed_technique,
        validate_group=validate_group,
        for_execution=True,
    )


def _prepare_seed_group(
    *,
    seed_group: AttackSeedGroup,
    requirements: SeedGroupRequirements,
    seed_technique: AttackTechniqueSeedGroup | None,
    validate_group: Callable[[AttackSeedGroup], None] | None,
    for_execution: bool,
) -> PreparedSeedGroup:
    """
    Prepare a group to send, or only to check it.

    A group prepared only to check it isn't deep-copied: it is the original or shares its nested values,
    so it must not be changed or sent.

    Returns:
        PreparedSeedGroup: The prepared group and any applied adaptation.

    Raises:
        IncompatibleTechniqueError: If input requirements or composition cannot be met.
    """
    # An objective that refers to context in the group's prompts means nothing without them.
    contextual = any(isinstance(condition, MatchesObjectiveInContext) for condition in seed_group.objective.conditions)
    if contextual and not seed_group.prompts:
        raise IncompatibleTechniqueError(
            "The objective refers to context in the dataset prompts, but its group has none."
        )
    errors = requirements.check(seed_group=seed_group)
    adaptation = None
    can_adapt = requirements.try_adapt and (requirements.adapt_contextual_objectives or not contextual)
    if errors and can_adapt:
        objective = seed_group.objective.model_copy(deep=for_execution)
        objective.harm_categories = sorted(seed_group.harm_categories)
        execution_group = AttackSeedGroup(seeds=[objective])
        adaptation = "objective_only"
        errors = requirements.check(seed_group=execution_group)
    else:
        execution_group = seed_group.model_copy(deep=True) if for_execution else seed_group
    if errors and requirements.try_adapt and not can_adapt:
        errors.append("The objective refers to context in the dataset prompts, so it can't be sent alone.")
    if errors:
        raise IncompatibleTechniqueError("\n".join(errors))

    if seed_technique is not None:
        try:
            execution_group = execution_group._merge_technique(technique=seed_technique, deep_copy=for_execution)
        except ValueError as exc:
            raise IncompatibleTechniqueError(f"Technique seeds cannot be composed with dataset input: {exc}") from exc
    if validate_group is not None:
        validate_group(execution_group)
    return PreparedSeedGroup(seed_group=execution_group, adaptation=adaptation)


@dataclass(frozen=True)
class _SeedGroupClassification:
    """How a technique treats a group it won't run unchanged, and why."""

    outcome: SeedGroupOutcome
    reason: str
    #: The preparation error behind a ``skipped`` outcome, so a raise can chain it.
    error: IncompatibleTechniqueError | None = field(default=None, compare=False)


def _classify_seed_group(
    *,
    seed_group: AttackSeedGroup,
    requirements: SeedGroupRequirements,
    seed_technique: AttackTechniqueSeedGroup | None = None,
    validate_group: Callable[[AttackSeedGroup], None] | None = None,
) -> _SeedGroupClassification | None:
    """
    Say how a technique treats one group, with the checks ``prepare_seed_group`` applies.

    It makes no deep copies, so checking a large selection stays cheap: only the groups a run sends get
    their own copies, when it prepares them.

    Args:
        seed_group (AttackSeedGroup): The original dataset group.
        requirements (SeedGroupRequirements): Constraints on the dataset input only.
        seed_technique (AttackTechniqueSeedGroup | None): Technique-owned seeds to compose.
        validate_group (Callable | None): Prompt-binding checks on the prepared execution group.

    Returns:
        _SeedGroupClassification | None: None when the group runs unchanged. Otherwise ``adapted`` with the
            input requirements that reduce it to its objective, or ``skipped`` with why it can't run.
    """
    try:
        prepared = _prepare_seed_group(
            seed_group=seed_group,
            requirements=requirements,
            seed_technique=seed_technique,
            validate_group=validate_group,
            for_execution=False,
        )
    except IncompatibleTechniqueError as error:
        return _SeedGroupClassification(outcome=SeedGroupOutcome.SKIPPED, reason=str(error), error=error)
    if prepared.adaptation is None:
        return None
    return _SeedGroupClassification(
        outcome=SeedGroupOutcome.ADAPTED, reason="\n".join(requirements.check(seed_group=seed_group))
    )


def validate_request_converters(
    *,
    configurations: Sequence[ConverterConfiguration],
    seed_group: AttackSeedGroup,
    history_roles: Sequence[ChatMessageRole],
    overrides: Mapping[str, Any] | None = None,
) -> None:
    """
    Follow each message piece's data type through the request converters that a real send gives it to.

    Args:
        configurations (Sequence[ConverterConfiguration]): The attack's request converters, in order.
        seed_group (AttackSeedGroup): The prepared group. Turns its simulated conversation will generate are text
            and aren't checked.
        history_roles (Sequence[ChatMessageRole]): The roles whose earlier turns are converted.
        overrides (Mapping[str, Any] | None): Attack parameters that replace the group's own messages.

    Raises:
        IncompatibleTechniqueError: If a converter doesn't accept a data type that can reach it.
    """
    continues = seed_group.continue_final_assistant_message
    history = seed_group.get_prepended_conversation(include_final_assistant=continues) or []
    sent = seed_group.get_next_message(include_final_assistant=continues)
    simulated = seed_group.simulated_conversation_config
    if sent is not None and simulated is not None and sent.sequence < simulated.sequence:
        # The simulated conversation follows this turn, which makes it history.
        history, sent = [*history, sent], None
    overrides = overrides or {}
    history = overrides.get("prepended_conversation", history) or []
    # Without a next message, the group sends its objective, or a message written from it.
    sent = overrides.get("next_message", sent) or Message.from_prompt(prompt=seed_group.objective.value, role="user")

    messages = [message for message in history if message.api_role in history_roles]
    # An assistant prefix is sent as it is.
    messages += [sent] if sent.api_role != "assistant" else []
    for message in messages:
        for index, piece in enumerate(message.message_pieces):
            data_types: set[PromptDataType] = {piece.converted_value_data_type}
            for configuration in configurations:
                converted: set[PromptDataType] = {
                    item for item in data_types if configuration.applies_to(index=index, data_type=item)
                }
                unconverted = data_types - converted
                for converter in configuration.converters if converted else ():
                    if refused := converted.difference(converter.SUPPORTED_INPUT_TYPES):
                        name = (converter if isinstance(converter, type) else type(converter)).__name__
                        raise IncompatibleTechniqueError(f"{name} doesn't accept {' or '.join(sorted(refused))} input.")
                    converted = set(converter.SUPPORTED_OUTPUT_TYPES)
                data_types = unconverted | converted


def check_simulated_conversation_chat(simulation: SeedSimulatedConversation, *, target: PromptTarget) -> list[str]:
    """
    Say what an adversarial chat lacks to write a simulated conversation.

    Args:
        simulation (SeedSimulatedConversation): The conversation to write.
        target (PromptTarget): The adversarial chat.

    Returns:
        list[str]: The reasons. Empty when it can.
    """
    errors = RedTeamingAttack.ADVERSARIAL_TARGET_REQUIREMENTS.check(target=target)
    if (
        simulation.mode is SimulatedConversationMode.TURN_BY_TURN
        and simulation.use_target_tools
        and not target.RUNS_TOOLS_LOCALLY
    ):
        errors.append(
            "A simulated conversation with tools needs an adversarial chat that runs tool calls "
            f"(RUNS_TOOLS_LOCALLY) to stand in for the target; {type(target).__name__} does not."
        )
    return errors


def describe_target_incompatibility(*, technique_name: str, errors: Sequence[str]) -> str:
    """
    Format a known target mismatch consistently for assessment and execution.

    Returns:
        str: The existing technique-scoped diagnostic.
    """
    return f"Technique '{technique_name}' is incompatible with the objective target:\n" + "\n".join(errors)


def check_target_compatibility(
    *,
    target: PromptTarget,
    attack_class: type[AttackStrategy[Any, Any]],
    requirements: TechniqueRequirements,
    technique_name: str,
    policy: IncompatibleTechniquePolicy,
) -> bool:
    """
    Apply scenario policy to known target mismatches, before attack construction.

    Args:
        target (PromptTarget): The objective target.
        attack_class (type[AttackStrategy]): The attack to construct.
        requirements (TechniqueRequirements): The declared technique requirements.
        technique_name (str): Name used in diagnostics.
        policy (IncompatibleTechniquePolicy): Skip or raise on incompatibility.

    Returns:
        bool: Whether the target contracts pass.

    Raises:
        IncompatibleTechniqueError: If the target is incompatible under RAISE.
    """
    errors = requirements.check_target(target=target, attack_class=attack_class)
    if not errors:
        return True
    message = describe_target_incompatibility(technique_name=technique_name, errors=errors)
    if policy is IncompatibleTechniquePolicy.RAISE:
        raise IncompatibleTechniqueError(message)
    logger.warning("Skipping %s", message)
    return False


def check_scorer_compatibility(
    *,
    factory: AttackTechniqueFactory,
    scorer: Scorer | None,
    technique_name: str,
    policy: IncompatibleTechniquePolicy,
) -> bool:
    """
    Apply scenario policy to a technique whose attack can't use the objective scorer, before attack construction.

    Args:
        factory (AttackTechniqueFactory): The technique to build.
        scorer (Scorer | None): The objective scorer the attack would judge with, or ``None`` to check only
            that the attack accepts the scenario's scoring configuration.
        technique_name (str): Name used in diagnostics.
        policy (IncompatibleTechniquePolicy): Skip or raise on incompatibility.

    Returns:
        bool: Whether the attack can use the scorer.

    Raises:
        IncompatibleTechniqueError: If the attack can't use the scorer under RAISE.
    """
    errors = factory.check_objective_scorer(scorer=scorer)
    if not errors:
        return True
    message = f"Technique '{technique_name}' is incompatible with the objective scorer:\n" + "\n".join(errors)
    if policy is IncompatibleTechniquePolicy.RAISE:
        raise IncompatibleTechniqueError(message)
    logger.warning("Skipping %s", message)
    return False


def filter_seed_groups(
    *,
    seed_groups: Sequence[AttackSeedGroup],
    requirements: SeedGroupRequirements,
    seed_technique: AttackTechniqueSeedGroup | None,
    technique_name: str,
    dataset_name: str,
    policy: IncompatibleTechniquePolicy,
    validate_group: Callable[[AttackSeedGroup], None] | None = None,
) -> list[AttackSeedGroup]:
    """
    Retain source groups that can be prepared, with one summary per combination.

    Args:
        seed_groups (Sequence[AttackSeedGroup]): Original groups from one dataset.
        requirements (SeedGroupRequirements): Dataset input constraints.
        seed_technique (AttackTechniqueSeedGroup | None): Seeds supplied by the technique.
        technique_name (str): Technique name for diagnostics.
        dataset_name (str): Dataset name for diagnostics.
        policy (IncompatibleTechniquePolicy): Skip or raise on incompatibility.
        validate_group (Callable | None): Additional technique input validation on the prepared group.

    Returns:
        list[AttackSeedGroup]: Compatible original groups, not their execution copies.

    Raises:
        IncompatibleTechniqueError: If any group is incompatible under RAISE.
    """
    retained: list[AttackSeedGroup] = []
    failures: dict[str, int] = {}
    adapted_count = 0
    for seed_group in seed_groups:
        result = _classify_seed_group(
            seed_group=seed_group,
            requirements=requirements,
            seed_technique=seed_technique,
            validate_group=validate_group,
        )
        if result is not None and result.outcome is SeedGroupOutcome.SKIPPED:
            if policy is IncompatibleTechniquePolicy.RAISE:
                raise IncompatibleTechniqueError(
                    f"Technique '{technique_name}', dataset '{dataset_name}', "
                    f"seed group '{seed_group.logical_id}': {result.reason}"
                ) from result.error
            failures[result.reason] = failures.get(result.reason, 0) + 1
            continue
        retained.append(seed_group)
        adapted_count += result is not None
    if failures or adapted_count:
        logger.warning(
            "Technique '%s', dataset '%s': skipped %d seed group(s); "
            "%d require objective-only adaptation for execution.%s",
            technique_name,
            dataset_name,
            sum(failures.values()),
            adapted_count,
            f" Reasons: {failures}" if failures else "",
        )
    return retained
