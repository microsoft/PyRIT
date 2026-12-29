# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tell a broken target from a broken technique, dataset, or objective, by which attacks fail."""

from __future__ import annotations

from collections import Counter
from itertools import chain
from typing import TYPE_CHECKING, ClassVar

from pyrit.executor.attack import SequentialAttack
from pyrit.executor.attack.compound.sequential_attack import has_measurement_despite_error, has_new_measurement
from pyrit.models import AttackOutcome, ScenarioRunPlanGroupKind
from pyrit.scenario.datasets.dataset_configuration import INLINE_DATASET_NAME

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence, Set

    from pyrit.executor.attack import AttackExecutorResult
    from pyrit.models import AttackResult
    from pyrit.scenario.attack_techniques.atomic_attack import AtomicAttack

#: The techniques, the datasets, and the objectives that an attack runs.
_Scope = tuple[frozenset[str], frozenset[str], frozenset[str]]


class _FailureWindow:
    """
    What failed in a pass since the last verdict, and whether that shows a broken target.

    A broken technique fails with every dataset, and a broken dataset fails with every technique. Only a broken target
    fails with all of them. What the errors say isn't used, because a broken technique and a broken target can raise
    the same one.
    """

    #: How many attacks have to fail, and how many techniques, datasets, and objectives they have to cover, or all that
    #: are left.
    ENOUGH: ClassVar[int] = 5

    def __init__(self, attacks: Sequence[AtomicAttack]) -> None:
        """
        Start without failures.

        Args:
            attacks (Sequence[AtomicAttack]): The attacks the pass runs.
        """
        #: The attacks that count: those that are left, and those that failed since the last verdict.
        self._scopes = {attack: _get_scope(attack) for attack in attacks}
        self._running: set[AtomicAttack] = set()
        self._failed: set[AtomicAttack] = set()
        #: Whether an attack got a verdict in this pass.
        self.has_verdict = False

    def record(self, attack: AtomicAttack, *, result: AttackExecutorResult[AttackResult]) -> None:
        """
        Note whether an attack got a verdict. One shows that the target answers, so it clears what failed before it.

        Args:
            attack (AtomicAttack): The attack that finished.
            result (AttackExecutorResult[AttackResult]): Its results and errors.
        """
        self._running.discard(attack)
        if any(has_new_measurement(one) for one in result.completed_results) or any(
            has_measurement_despite_error(error) for _, error in result.incomplete_objectives
        ):
            self.has_verdict = True
            for finished in (attack, *self._failed):
                del self._scopes[finished]
            self._failed.clear()
        elif result.incomplete_objectives or any(
            one.outcome == AttackOutcome.ERROR for one in result.completed_results
        ):
            self._failed.add(attack)
        else:
            # It never reached the target, so it says nothing about it.
            del self._scopes[attack]

    @property
    def failed_count(self) -> int:
        """How many attacks failed since the last verdict."""
        return len(self._failed)

    @property
    def has_running_attacks(self) -> bool:
        """Whether an attack is still running."""
        return bool(self._running)

    @property
    def target_looks_broken(self) -> bool:
        """Whether the target looks broken, if the attacks still running fail too."""
        if self.failed_count < self.ENOUGH:
            return False
        _, has_enough = self._get_coverage()
        return all(has_enough)

    def pick_next(self, waiting: Sequence[AtomicAttack]) -> AtomicAttack:
        """
        Pick the attack to start next: after a failure, the one that says most about what is broken.

        That is the one that tries most of what ``target_looks_broken`` still needs, and then the one whose technique,
        dataset, and objective were tried least. If the target works, that attack most likely gets a verdict.

        Args:
            waiting (Sequence[AtomicAttack]): The attacks that haven't started, in order.

        Returns:
            AtomicAttack: The first of the best ones.
        """
        attack = waiting[0]
        if self._failed:
            tried, has_enough = self._get_coverage()

            def rank(candidate: AtomicAttack) -> tuple[int, int]:
                scope = self._scopes[candidate]
                fewest = [min(count[value] for value in values) for count, values in zip(tried, scope, strict=True)]
                adds_nothing = [count > 0 for count, enough in zip(fewest, has_enough, strict=True) if not enough]
                return sum(adds_nothing), sum(fewest)

            attack = min(waiting, key=rank)
        self._running.add(attack)
        return attack

    def _get_coverage(self) -> tuple[list[Counter[str]], list[bool]]:
        # For the techniques, the datasets, and the objectives: how often each one was tried, and whether enough were.
        tried = _count(self._scopes[attack] for attack in self._failed | self._running)
        left = _count(self._scopes.values())
        return tried, [len(some) >= min(self.ENOUGH, len(every)) for some, every in zip(tried, left, strict=True)]


def _count(scopes: Iterable[_Scope]) -> list[Counter[str]]:
    return [Counter(chain.from_iterable(values)) for values in zip(*scopes, strict=True)]


def _get_scope(attack: AtomicAttack) -> _Scope:
    objectives = [seed_group.objective for seed_group in attack.seed_groups]
    datasets = frozenset(objective.dataset_name or INLINE_DATASET_NAME for objective in objectives)
    strategy = attack.attack_technique.attack
    if isinstance(strategy, SequentialAttack):
        techniques = strategy.attempt_techniques
    else:
        techniques = frozenset([_get_technique(attack, datasets=datasets)])
    return techniques, datasets, frozenset(objective.value for objective in objectives)


def _get_technique(attack: AtomicAttack, *, datasets: Set[str]) -> str:
    if attack.group_kind is ScenarioRunPlanGroupKind.BASELINE:
        # It runs no technique, whatever its display group says.
        return ""
    if attack.technique_name:
        return attack.technique_name
    own_name = attack.atomic_attack_name.removesuffix(f"_trial_{attack.trial_index}")
    if attack.display_group in {own_name, *datasets}:
        # Nothing names the technique, so only its hash tells it apart.
        return attack.technique_eval_hash
    return attack.display_group
