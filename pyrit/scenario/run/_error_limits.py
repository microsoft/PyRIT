# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Count a run's errors against its ``ErrorPolicy``, and say when to skip a technique or stop."""

from __future__ import annotations

from collections import Counter
from typing import TYPE_CHECKING

from pyrit.executor.attack.core.attack_preparation import is_measured_result
from pyrit.models import AttackOutcome, AttackResult, ScenarioRunPlanGroupKind

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import ErrorPolicy
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack

_BASELINE_KEY = "baseline"


def count_planned_objectives(atomic_attacks: Sequence[AtomicAttack]) -> Counter[str | None]:
    """
    Count each technique's planned objectives, before any of them finished.

    Args:
        atomic_attacks (Sequence[AtomicAttack]): All of the run's attacks.

    Returns:
        Counter[str | None]: The counts. None has the attacks that combine several techniques.
    """
    planned: Counter[str | None] = Counter()
    for attack in atomic_attacks:
        planned[_get_technique_key(attack)] += len(attack.seed_groups) + len(attack.cached_seed_groups)
    return planned


class _ErrorLimits:
    """The errors of one call to run, or continue, a scenario run."""

    def __init__(
        self, *, policy: ErrorPolicy, planned: Counter[str | None], unfinished: Sequence[AtomicAttack]
    ) -> None:
        """
        Start counting from zero.

        Args:
            policy (ErrorPolicy): The run's policy.
            planned (Counter[str | None]): The whole run's ``count_planned_objectives``.
            unfinished (Sequence[AtomicAttack]): The attacks this call still has to run.
        """
        self._policy = policy
        self._planned = planned
        # The names are only for messages. Reading a key can hash the whole technique, so read each one once.
        self._keys = {id(attack): _get_technique_key(attack) for attack in unfinished}
        self._names = {
            self._keys[id(attack)]: attack.technique_name or attack.atomic_attack_name
            for attack in reversed(unfinished)
        }
        self._errors: Counter[str | None] = Counter()
        self._finished_any = False
        self._skip_reasons: dict[str | None, str] = {}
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
        # A limit of 0 means the first error stops the run, so no technique is skipped instead.
        if self._policy.max_error_percent > 0:
            self._check_technique(key)
        self._check_run()
        self._check_start()

    def _check_technique(self, key: str | None) -> None:
        if key is None or key in self._skip_reasons:
            return
        percent = self._policy.max_error_per_technique_percent
        if (excess := _describe_excess(self._errors[key], planned=self._planned[key], percent=percent)) is None:
            return
        subject = f"technique '{self._names[key]}'"
        limit = f"max_error_per_technique_percent={percent}"
        if self._policy.max_error_per_technique_behavior == "skip_technique":
            self._skip_reasons[key] = f"Skipped the rest of {subject}: {excess} {limit} allows."
        else:
            self.stop_reason = f"Stopped by {subject}: {excess} {limit} allows."

    def _check_run(self) -> None:
        percent = self._policy.max_error_percent
        errors = sum(count for key, count in self._errors.items() if key not in self._skip_reasons)
        excess = _describe_excess(errors, planned=self._planned.total(), percent=percent)
        if self.stop_reason is None and excess is not None:
            self.stop_reason = f"Stopped: {excess} max_error_percent={percent} allows."

    def _check_start(self) -> None:
        if (
            self.stop_reason is not None
            or self._finished_any
            or self._policy.max_starting_errors_behavior == "continue"
            or self._errors.total() < self._policy.max_starting_errors
            # One broken technique says little about the others. Its own limit covers it.
            or len(self._errors) < min(2, len(self._names))
        ):
            return
        self.stop_reason = (
            f"Stopped: the first {self._errors.total()} objectives had errors, "
            f"which reaches max_starting_errors={self._policy.max_starting_errors}."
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
        """Count the objectives that an attack left behind when it raised as a whole, and at least one."""
        unreported = self._planned - self._errors - self._finished - self.not_started
        for _ in range(max(unreported, 1)):
            self._errors += 1
            self._limits.record_error(self._attack)


def _get_technique_key(attack: AtomicAttack) -> str | None:
    """
    Identify the technique whose limit an attack counts toward.

    Args:
        attack (AtomicAttack): The attack.

    Returns:
        str | None: The key, or None for an unnamed attack that combines techniques. Those errors can't be blamed on
            one technique, so they only count toward the run.
    """
    if attack.group_kind is ScenarioRunPlanGroupKind.BASELINE:
        return _BASELINE_KEY
    if attack.technique_name:
        return attack.technique_name
    if attack.attack_technique.attack.IS_COMPOUND:
        return None
    return attack.technique_eval_hash


def _describe_excess(errors: int, *, planned: int, percent: int) -> str | None:
    allowed = -(-planned * percent // 100)
    if errors <= allowed:
        return None
    return f"{errors} of {planned} objectives had errors, more than the {allowed} that"
