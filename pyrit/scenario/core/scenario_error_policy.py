# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""What an atomic attack's execution error does to the rest of a scenario run."""

from __future__ import annotations

from collections import Counter
from enum import StrEnum
from typing import TYPE_CHECKING

from pyrit.exceptions import ComponentRole, TargetUnhealthyError, get_exception_execution_context
from pyrit.executor.attack import SequentialAttack
from pyrit.executor.attack.compound.sequential_attack import (
    SequenceFailureReport,
    get_sequence_failure_report,
    get_sequence_measured_attempts,
    measured_in_run,
)
from pyrit.executor.attack.core.attack_preparation import is_measured_result
from pyrit.models import AttackOutcome, AttackResult, ScenarioRunPlanGroupKind, ScenarioRunPlanScorerBinding
from pyrit.scenario.core.atomic_attack import compute_atomic_group_id

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Iterable, Sequence

    from pyrit.executor.attack import AttackExecutorResult
    from pyrit.models import AttackSeedGroup
    from pyrit.scenario.core.atomic_attack import AtomicAttack

UNNAMED_DATASET = "<unnamed>"

# Roles of the targets and scorers an attack calls. A failure raised inside one of their calls while the attack
# is built (an adversarial chat writing a simulated conversation, or a scorer judging it) reached that
# dependency, unlike a local error in building the attack.
_DEPENDENCY_ROLES = frozenset(
    {
        ComponentRole.OBJECTIVE_TARGET,
        ComponentRole.ADVERSARIAL_CHAT,
        ComponentRole.OBJECTIVE_SCORER,
        ComponentRole.OBJECTIVE_SCORER_TARGET,
        ComponentRole.REFUSAL_SCORER,
        ComponentRole.REFUSAL_SCORER_TARGET,
        ComponentRole.AUXILIARY_SCORER,
        ComponentRole.AUXILIARY_SCORER_TARGET,
        ComponentRole.CONVERTER_TARGET,
    }
)

# Scope keys keep structure apart from names: a technique is (is a baseline, label), so a technique
# named "baseline" isn't the baseline, and an unnamed dataset is None, whatever real datasets are called.
_Technique = tuple[bool, str]
# An atomic attack as the window plans it: its techniques, their labels in attempt order, its datasets, and each
# seed group's objective, ID, and dataset.
_Snapshot = tuple[
    frozenset[_Technique],
    tuple[_Technique, ...],
    frozenset[str | None],
    tuple[tuple[str | None, str, str | None], ...],
]
# The atomic group a trial repeats, by the scheduler's ID for it without the trial suffix, and its seed groups.
_Family = tuple[str, tuple[str, ...]]
# Trials of one atomic group that must fail completely before its other trials count only as repeats.
_FAILED_TRIALS = 2


class ScenarioErrorPolicy(StrEnum):
    """What an atomic attack's execution error does to the rest of a scenario run."""

    CONTINUE = "continue"
    FAIL_FAST = "fail_fast"


def default_technique_label(attack: AtomicAttack) -> str:
    """
    Name the technique an atomic attack's failures count toward.

    Args:
        attack (AtomicAttack): The atomic attack.

    Returns:
        str: ``baseline`` for baselines, else the attack's technique name, else its display group.
    """
    if attack.group_kind is ScenarioRunPlanGroupKind.BASELINE:
        return ScenarioRunPlanGroupKind.BASELINE.value
    return attack.technique_name or attack.display_group


def _dataset_name(group: AttackSeedGroup) -> str | None:
    if group.objective.dataset_name:
        return group.objective.dataset_name
    names = {prompt.dataset_name for prompt in group.prompts if prompt.dataset_name}
    return names.pop() if len(names) == 1 else None


def _technique_labels(techniques: Iterable[_Technique]) -> list[str]:
    keys = set(techniques)
    # A technique named like a baseline is marked, so "baseline" in a message always means the baseline.
    labels = [
        f"{label} (technique)"
        if not is_baseline and (label == ScenarioRunPlanGroupKind.BASELINE.value or (True, label) in keys)
        else label
        for is_baseline, label in keys
    ]
    if len(set(labels)) < len(keys):
        # A technique can also be named like a marked label; then mark every label.
        labels = [f"{label} ({'baseline' if is_baseline else 'technique'})" for is_baseline, label in keys]
    return sorted(labels)


def _dataset_labels(datasets: Iterable[str | None]) -> list[str]:
    keys = set(datasets)
    # A dataset named like the bucket for unnamed seeds is marked, so "<unnamed>" always means that bucket.
    labels = [
        UNNAMED_DATASET if dataset is None else f"{dataset} (named dataset)" if dataset == UNNAMED_DATASET else dataset
        for dataset in keys
    ]
    if len(set(labels)) < len(keys):
        # A dataset can also be named like a marked label; then mark every named dataset.
        labels = [UNNAMED_DATASET if dataset is None else f"{dataset} (named dataset)" for dataset in keys]
    return sorted(labels)


def _failures(result: AttackExecutorResult[AttackResult]) -> list[tuple[str, BaseException]]:
    # The one definition of what fails an attempt: the window, _partial_result_to_exception, and the
    # fail_fast stop all use it, so a stop can't end COMPLETED. Widen it here, never at a caller.
    # Reading has_incomplete first fails a result that breaks the executor's contract (a missing or one-shot
    # field) instead of reading it as no failures. Slicing copies without iterating, so a list whose iterator can
    # be read only once lists its failures every time it's read here.
    raised = result.incomplete_objectives[:] if result.has_incomplete else []
    # A returned ERROR result leaves its objective unfinished like a raised error; a preparation failure doesn't.
    # Returned failures follow the raised ones, in the order of the completed results, so _locate can place both.
    returned = [
        (completed.objective, RuntimeError(completed.outcome_reason or f"Attack returned {completed.outcome.value}"))
        for completed in result.completed_results[:]
        if completed.outcome == AttackOutcome.ERROR
    ]
    return [*raised, *returned]


def _from_a_dependency(error: BaseException) -> bool:
    # A health check refused a target the attack uses, or a target or scorer it calls raised the error.
    if isinstance(error, TargetUnhealthyError):
        return True
    context = get_exception_execution_context(error)
    return context is not None and context.component_role in _DEPENDENCY_ROLES


def _stopped_position(report: SequenceFailureReport) -> frozenset[int]:
    # A sequence's stopping attempt stored no error of its own, so like a failure without a row, it counts only when
    # a sequence nested in it stored one, or a dependency failed it.
    if report.stopped_position is None:
        return frozenset()
    if report.stopped_attempt_recorded_errors or (
        report.stop_error is not None and _from_a_dependency(report.stop_error)
    ):
        return frozenset({report.stopped_position})
    return frozenset()


def _reached_the_attack(*, error: BaseException, stored: bool) -> bool:
    report = get_sequence_failure_report(error=error)
    if report is not None:
        # Each attempt a sequence reports as errored stored its own error, even when the sequence's own ERROR row
        # couldn't be stored; a stopping attempt counts only from a dependency or an error a nested sequence stored.
        return bool(report.errored_positions or _stopped_position(report))
    return stored or _from_a_dependency(error)


def _unit_name(attack: AtomicAttack) -> str:
    # A trial repeats its atomic attack under the attack's name plus a trial suffix.
    name = attack.atomic_attack_name
    return name.removesuffix(f"_trial_{attack.trial_index}") if attack.trial_index is not None else name


def _family(*, attack: AtomicAttack, snapshot: _Snapshot) -> _Family:
    # Same-named atomic groups can differ by configuration, so the family is the group's own ID, minus the trial.
    _, _, _, groups = snapshot
    binding = attack.objective_scorer_binding
    atomic_group_id = compute_atomic_group_id(
        atomic_attack_name=_unit_name(attack),
        technique_eval_hash=attack.technique_eval_hash,
        objective_scorer_binding=binding if isinstance(binding, ScenarioRunPlanScorerBinding) else None,
    )
    return atomic_group_id, tuple(group_id for _, group_id, _ in groups)


def _locate(
    *,
    result: AttackExecutorResult[AttackResult],
    failures: list[tuple[str, BaseException]],
    groups: tuple[tuple[str | None, str, str | None], ...],
) -> list[tuple[str, str | None, BaseException]]:
    # The executor lists the completed inputs and reports incomplete objectives in input order, so when the
    # counts line up, the other inputs are the failed seed groups, provided the inputs ran as snapshotted. Two
    # things confirm that: each completed result names the seed group it ran, and each failure is reported under
    # the objective its group executes with. A text can't place a failure by itself (a technique merge renders a
    # trusted objective again, so texts can repeat or match another group's). A reordered input, a replaced
    # objective (an override at construction or call time, or a parameter builder), or a result that doesn't
    # line up (only a custom run_async returns one) places nothing.
    completed = set(result.input_indices)
    completed_rows = result.completed_results[:]
    errored = [position for position, row in enumerate(completed_rows) if row.outcome == AttackOutcome.ERROR]
    if not (
        completed.issubset(range(len(groups)))
        and len(result.input_indices) == len(completed) == len(completed_rows)
        and len(result.incomplete_objectives) == len(groups) - len(completed)
        and len(failures) == len(result.incomplete_objectives) + len(errored)
    ):
        return []
    ran = {(row.attribution_data or {}).get("seed_group_id") for row in completed_rows} - {None}
    if not ran <= {groups[index][1] for index in completed}:
        return []
    # Raised failures are the inputs that didn't complete; a returned ERROR sits at its own completed input.
    pending = [group for index, group in enumerate(groups) if index not in completed]
    returned = [groups[result.input_indices[position]] for position in errored]
    # A returned ERROR is its own row, so the seed group it names must be the one at its input.
    if any(
        (completed_rows[position].attribution_data or {}).get("seed_group_id") not in (None, group_id)
        for position, (_, group_id, _) in zip(errored, returned, strict=True)
    ):
        return []
    located_groups = [*pending, *returned]
    if any(objective != text for (objective, _), (text, _, _) in zip(failures, located_groups, strict=True)):
        return []
    # A failure without a stored ERROR row never reached the attack (its parameters couldn't be built), so it
    # says nothing about a target unless a target or scorer the attack calls raised while they were built (a
    # simulated conversation, for example), or it was refused because a target it uses is known to be unhealthy.
    # A sequence's failure is read from its report instead: the attempts it reports as errored stored their own
    # errors, and the attempt that stopped it counts only as above. Results that don't list their rows are taken as
    # reaching it.
    rows = result.incomplete_result_ids
    if rows and len(rows) != len(pending):
        return []
    # A returned ERROR result is a stored row, so it reached the attack.
    about_target = [
        position >= len(pending) or _reached_the_attack(error=error, stored=not rows or rows[position] is not None)
        for position, (_, error) in enumerate(failures)
    ]
    # Failures under the same objective can't be told apart, so when only some of them say something about the
    # target, it's unknown which of their groups did, and none of them places anything.
    statuses: dict[str | None, set[bool]] = {}
    for (text, _, _), status in zip(located_groups, about_target, strict=True):
        statuses.setdefault(text, set()).add(status)
    return [
        (group_id, dataset, error)
        for (text, group_id, dataset), (_, error), status in zip(located_groups, failures, about_target, strict=True)
        if status and len(statuses[text]) == 1
    ]


def _coverable_by_cross(cells: set[tuple[frozenset[_Technique], str | None]]) -> bool:
    # A covering technique row plus column must cover every failed cell, so anchor on the narrowest one:
    # either its column is the covering column, or one of its techniques is the covering row.
    anchor_techniques, anchor_value = min(cells, key=lambda cell: len(cell[0]))
    off_column = [techniques for techniques, value in cells if value != anchor_value]
    if not off_column or frozenset.intersection(*off_column):
        return True
    return any(len({value for techniques, value in cells if row not in techniques}) <= 1 for row in anchor_techniques)


class _ProgressWindow:
    """Failures since the last atomic attack that measured something, across one attempt."""

    def __init__(
        self,
        *,
        planned: Sequence[AtomicAttack],
        techniques: Callable[[AtomicAttack], Sequence[str | None]],
        stored_attempts: Collection[tuple[str, str]] = frozenset(),
    ) -> None:
        self._resolve = techniques
        # Names can repeat, so snapshot by identity; holding the attacks keeps their ids unique.
        self._planned = tuple(planned)
        self._groups: dict[int, tuple[AttackSeedGroup, str, str | None]] = {}
        self._snapshots = {id(attack): self._snapshot(attack) for attack in self._planned}
        self._unfinished = Counter(technique for names, _, _, _ in self._snapshots.values() for technique in names)
        self._unfinished_datasets = Counter(
            dataset for _, _, datasets, _ in self._snapshots.values() for dataset in datasets
        )
        # Trials repeat one atomic group's work. Families are counted as they open and close, so checking
        # whether only repeats of failed work are left costs nothing per completion.
        self._families: dict[int, _Family] = (
            {id(attack): _family(attack=attack, snapshot=self._snapshots[id(attack)]) for attack in self._planned}
            if any(attack.trial_index is not None for attack in self._planned)
            else {}
        )
        self._pending_trials = Counter(self._families.values())
        self._open_families = len(self._pending_trials)
        # A sequence reuses the measured attempts stored under its own trial and seed group. When none of a family's
        # trials has one, each of them starts from the first attempt.
        reusing = {
            self._families[id(attack)]
            for attack in self._planned
            if id(attack) in self._families
            and any(
                (attack.atomic_attack_name, group_id) in stored_attempts
                for _, group_id, _ in self._snapshots[id(attack)][3]
            )
        }
        self._fresh_families = set(self._pending_trials) - reusing
        self._objective_count = len(
            {group_id for _, _, _, groups in self._snapshots.values() for _, group_id, _ in groups}
        )
        self.ran = 0
        self.failed_attacks = 0
        self.measured = 0
        # Objectives finished with a verdict, including from attempts stored on an earlier pass: progress for the
        # retry rule, but no evidence that the target answers now, so they don't clear the window.
        self.finished = 0
        self.stopped_with_unstarted: int | None = None
        self.stop_snapshot: tuple[list[str], list[str]] | None = None
        # Set when the window's own bookkeeping raised; its counts can't end a run early then.
        self.faulted = False
        self._clear()

    def _snapshot(self, attack: AtomicAttack) -> _Snapshot:
        is_baseline = attack.group_kind is ScenarioRunPlanGroupKind.BASELINE
        labels = tuple(self._resolve(attack)) or (default_technique_label(attack),)
        # In attempt order for a sequence; None marks a baseline attempt.
        attempts = tuple(
            (True, ScenarioRunPlanGroupKind.BASELINE.value) if label is None else (is_baseline, label)
            for label in labels
        )
        # Each seed group in input order: the objective it executes with, its ID, and its dataset.
        objectives = attack.prepared_objectives
        groups = tuple((objectives[index], *self._project(group)) for index, group in enumerate(attack.seed_groups))
        return frozenset(attempts), attempts, frozenset(dataset for _, _, dataset in groups), groups

    def _project(self, group: AttackSeedGroup) -> tuple[str, str | None]:
        # Techniques share seed groups and an ID hashes every seed, so project each group once; holding
        # the group keeps its id unique.
        if (known := self._groups.get(id(group))) is None:
            known = self._groups[id(group)] = (group, group.logical_id, _dataset_name(group))
        return known[1], known[2]

    def _clear(self) -> None:
        self._units: set[tuple[frozenset[_Technique], str]] = set()
        # Each failed run, trials apart: the last technique's rule and the rule for repeats count these, since
        # repeated trials can be all the work they skip.
        self._runs: set[tuple[frozenset[_Technique], str]] = set()
        self._family_failures: Counter[_Family] = Counter()
        self._open_failed_families = 0
        self._cells: set[tuple[frozenset[_Technique], str | None, str]] = set()
        self._failing: frozenset[_Technique] = frozenset()
        self._common: frozenset[_Technique] | None = None
        # A unit whose failures span several techniques (a sequence's errored attempts, across its trials too) can
        # make a pattern no technique plus column covers on its own, so the window then needs a third unit, as a
        # grid does.
        self._attributed: dict[tuple[frozenset[_Technique], str], set[_Technique]] = {}
        self._wide = False

    def record(self, *, attack: AtomicAttack, result: AttackExecutorResult[AttackResult] | None) -> None:
        self.ran += 1
        planned = self._snapshots.pop(id(attack), None)
        techniques, attempts, datasets, groups = planned or self._snapshot(attack)
        family = self._families.pop(id(attack), None)
        if family is not None:
            self._pending_trials[family] -= 1
            if not self._pending_trials[family]:
                self._open_families -= 1
                if self._family_failures[family] >= _FAILED_TRIALS:
                    self._open_failed_families -= 1
        if planned is not None:
            # Only planned attacks count as unfinished, and each finishes once.
            self._unfinished.subtract(techniques)
            self._unfinished_datasets.subtract(datasets)
        if result is None:
            failed, located = len(groups), [(group_id, dataset, None) for _, group_id, dataset in groups]
            answered = 0
        else:
            completed_results = result.completed_results[:]
            self.finished += sum(1 for completed in completed_results if is_measured_result(result=completed))
            measured = sum(1 for completed in completed_results if measured_in_run(result=completed))
            if measured:
                self.measured += measured
                self._clear()
                return
            failures = _failures(result)
            failed = len(failures)
            located = _locate(result=result, failures=failures, groups=groups)
            # Part of a sequence measured the objective in this run, so the target answers.
            answered = sum(get_sequence_measured_attempts(error=error) for _, error in failures)
        if not failed:
            return
        self.failed_attacks += 1
        if answered:
            self.measured += answered
            self._clear()
            return
        # A failure the window can't place is no evidence; it still counts as a failed attack.
        if not located:
            return
        unit = (techniques, _unit_name(attack))
        self._units.add(unit)
        self._runs.add((techniques, attack.atomic_attack_name))
        self._failing |= techniques
        # A trial whose every seed group failed completely left its family's other trials only what failed, so once
        # two did, those trials are repeats. A sequence reuses the attempts it measured on an earlier pass, so when one
        # is stored for a trial of the family its trials can have different attempts left, and only a failure of every
        # attempt is complete.
        fresh = family in self._fresh_families
        whole = len(located) == len(groups)
        sequence = isinstance(attack.attack_technique.attack, SequentialAttack)
        all_positions = set(range(1, len(attempts) + 1))
        for group_id, dataset, error in located:
            cells = [techniques]
            report = get_sequence_failure_report(error=error)
            failed_attempts = (report.errored_positions | _stopped_position(report)) if report else frozenset()
            if report is not None:
                whole = whole and (fresh or failed_attempts == set(range(1, report.attempt_count + 1)))
            elif sequence:
                # A sequence that raised without a report may have measured attempts before it, so only one a health
                # check refused before it started is known to have failed every attempt.
                whole = whole and fresh and isinstance(error, TargetUnhealthyError)
            positions = failed_attempts if report is not None and report.attempt_count == len(attempts) else frozenset()
            if positions and positions <= all_positions:
                # A sequence that lists its errored attempts is a small grid: each errored attempt failed its own
                # technique, and so did an attempt that stopped it from a dependency. Reused attempts and
                # preparation-only ones prove nothing either way.
                errored = {attempts[position - 1] for position in positions}
                cells = [frozenset({technique}) for technique in errored]
                attributed = self._attributed.setdefault(unit, set())
                attributed |= errored
                self._wide = self._wide or len(attributed) > 1
            for cell in cells:
                self._common = cell if self._common is None else self._common & cell
                self._cells.add((cell, dataset, group_id))
        if whole and family is not None:
            self._family_failures[family] += 1
            if self._family_failures[family] == _FAILED_TRIALS and self._pending_trials[family]:
                self._open_failed_families += 1

    def evidence(self) -> tuple[list[str], list[str]] | None:
        """
        Find failures that no single technique plus a single dataset (or objective) explains, or that leave only
        repeats of failed work.

        Techniques and datasets count while they have atomic attacks queued or running, or failures in the window.
        The second axis is the dataset, or the objective when one dataset is left, and an axis with one value
        needs just that one. A failure counts toward every technique its atomic attack may have run, except that a
        sequence counts each errored attempt, and an attempt a dependency's failure stopped, toward that attempt's
        own technique; failures spread over several techniques like that need a third unit before they can stop
        the run. When one technique has all the work left, failures charged to it alone are enough once two runs
        of its atomic attacks have failed, trials counting separately. When only further trials of atomic groups
        that each had two trials fail completely are left, those runs are enough, or three runs when the
        failures span techniques. A sequence that measured an attempt clears the window like a result.

        Returns:
            tuple[list[str], list[str]] | None: The failing techniques and datasets, or None.
        """
        minimum = 3 if self._wide else 2
        if not self._objective_count or len(self._runs) < minimum:
            return None
        if self._open_families and self._open_failed_families == self._open_families:
            # Only further trials of atomic groups that each had two trials fail completely since the last measured
            # result are left, so stopping skips just those repeats.
            return _technique_labels(self._failing), _dataset_labels({dataset for _, dataset, _ in self._cells})
        unfinished = {technique for technique, count in self._unfinished.items() if count > 0}
        if self._common and len(unfinished) != 1 and len(self._failing | unfinished) >= 2:
            # A technique in every failed cell covers them all, so only the last technique's rule could apply.
            return None
        datasets = {dataset for _, dataset, _ in self._cells}
        by_dataset = len(datasets | {dataset for dataset, count in self._unfinished_datasets.items() if count > 0}) >= 2
        cells = {(techniques, dataset if by_dataset else group_id) for techniques, dataset, group_id in self._cells}
        failing = self._failing
        values = {value for _, value in cells}
        needed_values = 2 if by_dataset else min(2, self._objective_count)
        needed_techniques = min(2, len(failing | unfinished))
        explained = needed_techniques == 2 and (
            bool(self._common) or (needed_values == 2 and _coverable_by_cross(cells))
        )
        # Trials repeat their atomic attack, so across techniques and datasets they count once.
        if (
            len(self._units) >= minimum
            and len(failing) >= needed_techniques
            and len(values) >= needed_values
            and not explained
        ):
            return _technique_labels(failing), _dataset_labels(datasets)
        if len(unfinished) == 1:
            # Only one technique has work left, so stopping can only skip its own attacks. It takes two failed
            # runs of attacks that ran only that technique, plus failures charged to it alone (a sequence charges
            # each errored attempt to that attempt's technique) on enough datasets or objectives.
            own = frozenset(unfinished)
            own_runs = {run for run in self._runs if run[0] == own}
            if len(own_runs) >= 2 and len({value for techniques, value in cells if techniques == own}) >= needed_values:
                return _technique_labels(failing), _dataset_labels(datasets)
        return None

    def stop(self, *, unstarted: int, snapshot: tuple[list[str], list[str]] | None) -> None:
        if self.stopped_with_unstarted is None:
            self.stopped_with_unstarted = unstarted
        if snapshot is not None and self.stop_snapshot is None:
            self.stop_snapshot = snapshot
