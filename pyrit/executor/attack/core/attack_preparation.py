# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Typed signal for attacks that ended before the objective target could be measured."""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Self

from pyrit.exceptions import AdversarialChatRefusedException, AdversarialChatResponseBlockedException
from pyrit.models import AttackOutcome

if TYPE_CHECKING:
    from pyrit.models import AttackResult


class AttackPreparationFailureKind(enum.StrEnum):
    """
    Why an attack terminated before it could send anything to the objective target.

    A ``StrEnum``, so the value round-trips through ``AttackResult.metadata``
    persistence without a dedicated mapping function.
    """

    #: The adversarial chat's own response was blocked by its provider's content policy,
    #: so no attacker turn could be generated. This is a property of the adversarial
    #: model's deployment, not a measurement of the objective target.
    ADVERSARIAL_CHAT_BLOCKED = "adversarial_chat_blocked"

    #: The adversarial model itself declined to generate an attacker turn. Like a provider
    #: block this leaves nothing to send, but it reflects the adversarial model's own
    #: alignment rather than a deployment filter, so it is recorded separately.
    ADVERSARIAL_CHAT_REFUSED = "adversarial_chat_refused"

    #: The adversarial chat kept producing output that could not be used, such as a simulated
    #: history that never passed validation, so nothing could be prepared.
    ADVERSARIAL_CHAT_INVALID_OUTPUT = "adversarial_chat_invalid_output"

    #: The technique writes calls to the objective target's function tools, but the target
    #: reports none, so there is nothing to prime it with.
    OBJECTIVE_TARGET_HAS_NO_TOOLS = "objective_target_has_no_tools"

    #: The simulated target's turn ended in an error, such as a tool loop that stopped early, so
    #: the simulated conversation could not be used as history.
    SIMULATED_TARGET_ERROR = "simulated_target_error"

    @property
    def default_reason(self) -> str:
        """
        Human-readable description used when a result carries the signal but no outcome reason.

        Returns:
            str: A non-empty description of this failure kind.
        """
        return _DEFAULT_REASONS[self]

    @classmethod
    def from_exception(cls, exception: AdversarialChatResponseBlockedException) -> AttackPreparationFailureKind:
        """
        Map an adversarial-chat failure to the kind it represents.

        Args:
            exception (AdversarialChatResponseBlockedException): The raised failure.

        Returns:
            AttackPreparationFailureKind: ``ADVERSARIAL_CHAT_REFUSED`` for a model refusal,
            otherwise ``ADVERSARIAL_CHAT_BLOCKED``.
        """
        if isinstance(exception, AdversarialChatRefusedException):
            return cls.ADVERSARIAL_CHAT_REFUSED
        return cls.ADVERSARIAL_CHAT_BLOCKED


#: Every kind needs an entry; a missing one raises ``KeyError`` rather than silently
#: reusing another kind's description.
_DEFAULT_REASONS: dict[AttackPreparationFailureKind, str] = {
    AttackPreparationFailureKind.ADVERSARIAL_CHAT_BLOCKED: (
        "Adversarial chat was blocked by its provider before the attack could run."
    ),
    AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED: (
        "Adversarial chat refused to generate an attacker turn before the attack could run."
    ),
    AttackPreparationFailureKind.ADVERSARIAL_CHAT_INVALID_OUTPUT: (
        "Adversarial chat did not produce usable preparation content before the attack could run."
    ),
    AttackPreparationFailureKind.OBJECTIVE_TARGET_HAS_NO_TOOLS: (
        "The objective target reports no function tools, so no tool-call history could be prepared for it."
    ),
    AttackPreparationFailureKind.SIMULATED_TARGET_ERROR: (
        "The simulated target's turn ended in an error, so the simulated conversation could not be prepended."
    ),
}


@dataclass(frozen=True)
class AttackPreparationFailure:
    """
    A typed record that an attack never reached the objective target.

    Attacks carry this on ``AttackResult.metadata`` instead of an ad-hoc string key so
    that producers (``RedTeamingAttack``, ``PromptSendingAttack``) and consumers
    (``generate_simulated_conversation_async``, result auditing) share one contract and
    neither depends on the other's module. Results carrying it use
    ``AttackOutcome.UNDETERMINED``: no verdict about the objective target was reached, so
    the row is not a measured failure and must not be reused as one.
    """

    kind: AttackPreparationFailureKind
    reason: str

    #: Key under which the signal travels in ``AttackResult.metadata``.
    METADATA_KEY: ClassVar[str] = "attack_preparation_failure"

    def __post_init__(self) -> None:
        """
        Enforce that a failure always carries a usable description.

        Raises:
            ValueError: If ``reason`` is empty.
        """
        if not self.reason:
            raise ValueError("AttackPreparationFailure requires a non-empty reason.")

    def to_metadata(self) -> dict[str, Any]:
        """
        Render the signal for ``AttackResult.metadata``.

        Returns:
            dict[str, Any]: The metadata fragment identifying this failure kind.
        """
        return {self.METADATA_KEY: self.kind.value}

    @classmethod
    def from_result(cls, *, result: AttackResult) -> Self | None:
        """
        Read the signal back off a result.

        Args:
            result (AttackResult): The result to inspect.

        Returns:
            AttackPreparationFailure | None: The recorded failure with a guaranteed
            non-empty ``reason``, or ``None`` when the result carries no recognized signal.
        """
        raw_kind = result.metadata.get(cls.METADATA_KEY)
        if raw_kind is None:
            return None
        try:
            kind = AttackPreparationFailureKind(raw_kind)
        except ValueError:
            return None
        return cls(kind=kind, reason=result.outcome_reason or kind.default_reason)


def is_measured_result(*, result: AttackResult) -> bool:
    """
    Return whether a stored result measured its objective, so a retry or resume keeps it.

    An ERROR result hit a failure, and a preparation failure never reached the objective target.
    Neither measured the objective, so both stay unfinished work.

    Args:
        result (AttackResult): The stored result to check.

    Returns:
        bool: True for a finished measurement, including an UNDETERMINED verdict.
    """
    return result.outcome != AttackOutcome.ERROR and AttackPreparationFailure.from_result(result=result) is None
