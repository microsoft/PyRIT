# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Which failures show a broken target, and which attack runs after one."""

from collections.abc import Callable
from dataclasses import replace
from typing import Any

import pytest
from unit.mocks import MockPromptTarget

from pyrit.converter import SuffixAppendConverter
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackExecutorResult,
    PromptSendingAttack,
    SequenceCompletionPolicy,
    SequentialAttack,
)
from pyrit.executor.attack.core.attack_preparation import AttackPreparationFailure, AttackPreparationFailureKind
from pyrit.models import AttackOutcome, AttackResult, AttackSeedGroup, ScenarioRunPlanGroupKind, SeedObjective
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.scenario import AtomicAttack, AttackTechnique
from pyrit.scenario.run._failure_window import _FailureWindow

pytestmark = pytest.mark.usefixtures("patch_central_database")

_FAILURE = AttackExecutorResult[AttackResult](
    completed_results=[], incomplete_objectives=[("objective", RuntimeError("rejected"))]
)


def _make_result(**fields: Any) -> AttackExecutorResult[AttackResult]:
    return AttackExecutorResult(
        completed_results=[AttackResult(conversation_id="", objective="objective", **fields)], incomplete_objectives=[]
    )


_VERDICT = _make_result(outcome=AttackOutcome.UNDETERMINED)
_RETURNED_ERROR = _make_result(outcome=AttackOutcome.ERROR)
_REFUSAL = _make_result(
    metadata=AttackPreparationFailure(
        kind=AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED, reason="The chat refused."
    ).to_metadata()
)


def _make_strategy(technique: str) -> PromptSendingAttack:
    suffix = ConverterConfiguration.from_converters(converters=[SuffixAppendConverter(suffix=technique)])
    return PromptSendingAttack(
        objective_target=MockPromptTarget(), attack_converter_config=AttackConverterConfig(request_converters=suffix)
    )


def _make_attacks(cells: str, **names: Any) -> list[AtomicAttack]:
    """Make an attack for each cell. ``1a2`` is technique 1 with the objective 2 of dataset a."""
    return [
        AtomicAttack(
            atomic_attack_name=cell,
            attack_technique=AttackTechnique(attack=_make_strategy(technique)),
            seed_groups=[AttackSeedGroup(seeds=[SeedObjective(value=objective, dataset_name=dataset)])],
            **(names or {"technique_name": technique}),
        )
        for cell in cells.split()
        for technique, dataset, objective in [cell]
    ]


def _make_sequences(cells: str, *, policy: SequenceCompletionPolicy, named: bool) -> list[AtomicAttack]:
    """
    Make a sequence for each cell. ``12a3`` tries techniques 1 and 2 with the objective 3 of dataset a.

    Only the name tells the techniques apart, or without names only the strategy.
    """
    strategy = _make_strategy("same")
    sequences = []
    for cell in cells.split():
        *techniques, dataset, objective = cell
        attempts = _make_attacks(" ".join(f"{technique}{dataset}{objective}" for technique in techniques))
        [seed_group] = attempts[0].seed_groups
        children = [attempt.to_sequential_child(seed_group=seed_group) for attempt in attempts]
        sequence = SequentialAttack(
            objective_target=MockPromptTarget(),
            child_attacks=[
                replace(child, strategy=strategy) if named else replace(child, result_metadata={}) for child in children
            ],
            completion_policy=policy,
        )
        sequences.append(
            AtomicAttack(
                atomic_attack_name=cell, attack_technique=AttackTechnique(attack=sequence), seed_groups=[seed_group]
            )
        )
    return sequences


def _run(
    window: _FailureWindow, attacks: list[AtomicAttack], *, result: AttackExecutorResult[AttackResult] = _FAILURE
) -> None:
    for attack in attacks:
        window.pick_next([attack])
        window.record(attack, result=result)


@pytest.mark.parametrize(
    ("failed", "waiting", "broken"),
    [
        pytest.param("1a1 2b2 3c3 4d4 5e5", "1a2 6f6", True, id="five_of_everything"),
        pytest.param("1a1 2b2 3c3 4d4", "1a2", False, id="four_attacks"),
        pytest.param("1a1 1b2 1c3 1d4 1e5 1f6", "2a1", False, id="another_technique_is_left"),
        pytest.param("1a1 2a2 3a3 4a4 5a5 6a6", "1b1", False, id="another_dataset_is_left"),
        pytest.param("1a1 2b1 3c1 4d1 5e1 6f1", "1a2", False, id="another_objective_is_left"),
        pytest.param("1a1 1b2 1c3 1d4 1e5", "1f6", True, id="only_the_failing_technique_is_left"),
    ],
)
def test_target_looks_broken_once_failures_cover_what_is_left(failed: str, waiting: str, broken: bool) -> None:
    # Technique 7 finished first, so it no longer counts.
    finished, failed_attacks, waiting_attacks = map(_make_attacks, ("7a1 7b1", failed, waiting))
    window = _FailureWindow([*finished, *failed_attacks, *waiting_attacks])
    _run(window, finished, result=_VERDICT)

    _run(window, failed_attacks)

    assert window.target_looks_broken is broken


@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize(
    ("policy", "failed", "waiting", "broken"),
    [
        (SequenceCompletionPolicy.FIRST_SUCCESS, "123a1 132b2 213c3 231d4 312e5", "213f6", True),
        (SequenceCompletionPolicy.FIRST_SUCCESS, "123a1 132b2 213c3 231d4 312e5", "124f6", False),
        # A sequence that stops at an error only tried its first technique.
        (SequenceCompletionPolicy.STRICT_ALL, "12a1 13b2 14c3 15d4 16e5", "12f6", True),
        (SequenceCompletionPolicy.STRICT_ALL, "12a1 13b2 14c3 15d4 16e5", "23f6", False),
    ],
)
def test_failed_sequence_covers_the_techniques_it_tried(
    policy: SequenceCompletionPolicy, failed: str, waiting: str, broken: bool, named: bool
) -> None:
    failed_attacks, waiting_attacks = (
        _make_sequences(cells, policy=policy, named=named) for cells in (failed, waiting)
    )
    window = _FailureWindow([*failed_attacks, *waiting_attacks])

    _run(window, failed_attacks)

    assert window.target_looks_broken is broken


@pytest.mark.parametrize(
    ("results", "broken"),
    [
        pytest.param([_FAILURE] * 5, True, id="raised_errors"),
        pytest.param([_RETURNED_ERROR] * 5, True, id="returned_errors"),
        pytest.param([_FAILURE] * 4 + [_VERDICT, _FAILURE], False, id="verdict_in_between"),
        # A refusal never reached the target, so it's neither a failure nor a verdict.
        pytest.param([_FAILURE] * 4 + [_REFUSAL], False, id="refusal_instead_of_a_failure"),
        pytest.param([_FAILURE] * 4 + [_REFUSAL, _FAILURE], True, id="refusal_in_between"),
    ],
)
def test_target_looks_broken_after_five_failures_in_a_row(
    results: list[AttackExecutorResult[AttackResult]], broken: bool
) -> None:
    attacks = _make_attacks("1a1 1b2 1c3 1d4 1e5 1f6 1g7 1h8 1i9 1j0 1k1 1l2")
    window = _FailureWindow(attacks)

    for attack, result in zip(attacks, results, strict=False):
        _run(window, [attack], result=result)

    assert window.target_looks_broken is broken


def test_technique_that_never_reaches_the_target_counts_until_none_of_its_attacks_is_left() -> None:
    refused, failed, waiting = map(_make_attacks, ("2a1 2b2", "1a1 1b2 1c3 1d4 1e5", "1f6"))
    window = _FailureWindow([*refused, *failed, *waiting])
    _run(window, refused[:1], result=_REFUSAL)
    _run(window, failed)
    assert not window.target_looks_broken

    _run(window, refused[1:], result=_REFUSAL)

    assert window.target_looks_broken


@pytest.mark.parametrize(
    ("technique", "get_names"),
    [
        pytest.param("1", lambda dataset: {"display_group": None}, id="nothing"),
        pytest.param("1", lambda dataset: {"display_group": dataset}, id="dataset"),
        pytest.param("1", lambda dataset: {"display_group": f"harm {dataset}", "technique_name": "1"}, id="technique"),
        # As in FigStep, the baseline sends its prompts the same way as the technique that is left.
        pytest.param(
            "2",
            lambda dataset: {"display_group": f"harm {dataset}", "group_kind": ScenarioRunPlanGroupKind.BASELINE},
            id="baseline",
        ),
    ],
)
def test_broken_technique_is_recognized_whatever_names_its_attacks_have(
    technique: str, get_names: Callable[[str], dict[str, Any]]
) -> None:
    broken = [
        attack.for_trial(trial_index=1)
        for dataset in "abcde"
        for attack in _make_attacks(f"{technique}{dataset}{dataset}", **get_names(dataset))
    ]
    window = _FailureWindow([*broken, *_make_attacks("2aa", display_group="a")])

    _run(window, broken)

    assert not window.target_looks_broken


@pytest.mark.parametrize(
    ("failed", "running", "waiting", "picked"),
    [
        pytest.param("", "1a1", "1a2 2b3", "1a2", id="planned_order_without_failures"),
        pytest.param("1a1", "", "1a2 1b1 2b2 3c3", "2b2", id="differs_most"),
        pytest.param("1a1", "2b2", "1a2 2b3 3c3", "3c3", id="differs_from_running_attacks_too"),
        # Five datasets and objectives failed, but only four techniques.
        pytest.param("1a1 2a1 3a1 4a1 1b2 1c3 1d4 1e5", "", "2f6 5a1", "5a1", id="another_technique_is_missing"),
        pytest.param("1a1 1b1 2a1", "", "1a1 2b1", "2b1", id="tried_least"),
    ],
)
def test_pick_next(failed: str, running: str, waiting: str, picked: str) -> None:
    failed_attacks, running_attacks, waiting_attacks = map(_make_attacks, (failed, running, waiting))
    window = _FailureWindow([*failed_attacks, *running_attacks, *waiting_attacks])
    _run(window, failed_attacks)
    for attack in running_attacks:
        window.pick_next([attack])

    assert window.pick_next(waiting_attacks).atomic_attack_name == picked


def test_running_attacks_count_until_they_get_a_verdict() -> None:
    attacks = _make_attacks("1a1 1b2 1c3 1d4 1e5 2a1 1f6")
    window = _FailureWindow(attacks)
    _run(window, attacks[:5])
    assert not window.target_looks_broken

    window.pick_next(attacks[5:])

    assert window.has_running_attacks
    assert window.target_looks_broken

    window.record(attacks[5], result=_VERDICT)

    assert not window.target_looks_broken
