# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Count a run's errors against its ``ScenarioErrorPolicy``, and say when to skip a technique or stop."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING, NamedTuple

from pyrit.executor.attack.core.attack_preparation import is_measured_result
from pyrit.models import AttackOutcome, AttackResult, ScenarioRunPlanGroupKind

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import ScenarioErrorPolicy
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack


class _LimitKey(NamedTuple):
    """What one skip limit covers. Either part can be what's broken."""

    #: None for an unnamed attack that combines techniques. Its errors can't be blamed on one technique, so they only
    #: count toward the run.
    technique: str | None
    #: The identifier hash of the adversarial target, or None without one.
    adversarial_target: str | None = None


def count_planned_objectives(atomic_attacks: Sequence[AtomicAttack]) -> Counter[_LimitKey]:
    """
    Count the planned objectives under each skip limit, before any of them finished.

    Args:
        atomic_attacks (Sequence[AtomicAttack]): All of the run's attacks.

    Returns:
        Counter[_LimitKey]: The counts.
    """
    planned: Counter[_LimitKey] = Counter()
    for attack in atomic_attacks:
        planned[_get_limit_key(attack)] += len(attack.seed_groups) + len(attack.cached_seed_groups)
    return planned


class _ErrorLimits:
    """The errors of one call to run, or continue, a scenario run."""

    def __init__(
        self, *, policy: ScenarioErrorPolicy, planned: Counter[_LimitKey], unfinished: Sequence[AtomicAttack]
    ) -> None:
        """
        Start counting from zero.

        Args:
            policy (ScenarioErrorPolicy): The run's policy.
            planned (Counter[_LimitKey]): The whole run's ``count_planned_objectives``.
            unfinished (Sequence[AtomicAttack]): The attacks this call still has to run.
        """
        self._policy = policy
        self._planned = planned
        # Reading a key can hash the whole technique, so read each one once.
        self._keys = {id(attack): _get_limit_key(attack) for attack in unfinished}
        # The first attack under each limit, which names it in messages.
        self._attacks = {self._keys[id(attack)]: attack for attack in reversed(unfinished)}
        self._errors: Counter[_LimitKey] = Counter()
        self._finished_any = False
        self._skip_reasons: dict[_LimitKey, str] = {}
        #: Why the run has to stop, or None.
        self.stop_reason: str | None = None

    @property
    def reasons(self) -> list[str]:
        """What the limits did, as sentences."""
        return [*self._skip_reasons.values(), *([self.stop_reason] if self.stop_reason else [])]

    def is_skipped(self, attack: AtomicAttack) -> bool:
        """
        Say whether the attack's technique went over its limit.

        Args:
            attack (AtomicAttack): One of the unfinished attacks.

        Returns:
            bool: True to start no more of its objectives.
        """
        return self._keys[id(attack)] in self._skip_reasons

    def record_finished(self) -> None:
        """Count an objective that finished, whatever its outcome."""
        self._finished_any = True

    def record_error(self, attack: AtomicAttack) -> None:
        """
        Count an objective that didn't finish, and apply the limits.

        Args:
            attack (AtomicAttack): The attack it belongs to.
        """
        key = self._keys[id(attack)]
        self._errors[key] += 1
        if self.stop_reason is not None:
            return
        self._check_run()
        self._check_technique(key)
        self._check_start()

    def _check_technique(self, key: _LimitKey) -> None:
        percent = self._policy.skip_technique_if_errors_over_percent
        if self.stop_reason is not None or key.technique is None or key in self._skip_reasons or percent is None:
            return
        errors, planned = self._errors[key], self._planned[key]
        if not _is_over_limit(errors, planned=planned, percent=percent):
            return
        self._skip_reasons[key] = (
            f"Skipped technique {self._describe(key)}: {errors} of its {planned} attacks had errors "
            f"(skip_technique_if_errors_over_percent={percent})."
        )

    def _describe(self, key: _LimitKey) -> str:
        attack = self._attacks[key]
        name = f"'{attack.technique_name or attack.atomic_attack_name}'"
        has_other_targets = any(
            other.technique == key.technique and other.adversarial_target != key.adversarial_target
            for other in self._planned
        )
        # A run that compares adversarial targets groups its results by them.
        return f"{name} for '{attack.display_group}'" if has_other_targets else name

    def _check_run(self) -> None:
        percent = self._policy.max_error_percent
        errors, planned = self._errors.total(), self._planned.total()
        if _is_over_limit(errors, planned=planned, percent=percent):
            self.stop_reason = f"Stopped: {errors} of {planned} attacks had errors (max_error_percent={percent})."

    def _check_start(self) -> None:
        if (
            self.stop_reason is not None
            or self._finished_any
            or self._policy.max_starting_errors is None
            or self._errors.total() < self._policy.max_starting_errors
            or self._only_one_part_has_errors()
        ):
            return
        self.stop_reason = (
            f"Stopped: {self._errors.total()} attacks had errors before any finished "
            f"(max_starting_errors={self._policy.max_starting_errors})."
        )

    def _only_one_part_has_errors(self) -> bool:
        # One broken technique, or adversarial target, says little about the run's others. Its own limits cover it.
        broken_techniques = {key.technique for key in self._errors}
        techniques = {key.technique for key in self._attacks}
        broken_targets = {key.adversarial_target for key in self._errors}
        targets = {key.adversarial_target for key in self._attacks} - {None}
        return (len(broken_techniques) == 1 and len(techniques) > 1) or (
            len(broken_targets) == 1 and None not in broken_targets and len(targets) > 1
        )


class _AttackErrorCounter:
    """Reports one attack's objectives to the limits while they run, each once."""

    def __init__(self, *, limits: _ErrorLimits, attack: AtomicAttack) -> None:
        """
        Start counting an attack.

        Args:
            limits (_ErrorLimits): The run's limits.
            attack (AtomicAttack): The attack about to run.
        """
        self._limits = limits
        self._attack = attack
        self._planned = len(attack.seed_groups)
        self._errors = 0
        self._finished = 0
        #: How many objectives the limits kept from starting.
        self.not_started = 0

    def should_start(self) -> bool:
        """
        Say whether the next objective may start. The executor asks before each one.

        Returns:
            bool: False once the run stopped or the attack's technique is skipped.
        """
        if self._limits.stop_reason is None and not self._limits.is_skipped(self._attack):
            return True
        self.not_started += 1
        return False

    def record(self, outcome: object) -> None:
        """
        Count what an objective ended with.

        Args:
            outcome (object): Its result, or the exception it raised.
        """
        if isinstance(outcome, Exception) or (
            isinstance(outcome, AttackResult) and outcome.outcome == AttackOutcome.ERROR
        ):
            self._errors += 1
            self._limits.record_error(self._attack)
        elif isinstance(outcome, AttackResult) and is_measured_result(result=outcome):
            self._finished += 1
            self._limits.record_finished()

    def record_unreported(self, *, errors: int, finished: int) -> None:
        """
        Count what the attack returned beyond what the executor reported.

        Args:
            errors (int): How many objectives it returned with errors.
            finished (int): How many it returned finished.
        """
        if finished > self._finished:
            self._finished = finished
            self._limits.record_finished()
        for _ in range(errors - self._errors):
            self._errors += 1
            self._limits.record_error(self._attack)

    def record_raised(self) -> None:
        """Count the objectives that an attack left behind when it raised as a whole, so it has at least one error."""
        unreported = self._planned - self._errors - self._finished - self.not_started
        for _ in range(max(unreported, 0 if self._errors else 1)):
            self._errors += 1
            self._limits.record_error(self._attack)


def _get_limit_key(attack: AtomicAttack) -> _LimitKey:
    if attack.group_kind is ScenarioRunPlanGroupKind.BASELINE:
        return _LimitKey(technique="baseline")
    technique = attack.technique_name
    if technique is None and not attack.attack_technique.attack.IS_COMPOUND:
        technique = attack.technique_eval_hash
    target = attack.adversarial_chat
    target_hash = None if target is None else target.get_identifier().hash
    return _LimitKey(technique=technique, adversarial_target=target_hash)


def _is_over_limit(errors: int, *, planned: int, percent: int) -> bool:
    # Rounds up, so a small run may still have an error.
    return errors > -(-planned * percent // 100)
