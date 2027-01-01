# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Attack scoring policy for objective and auxiliary scorer roles."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from pyrit.common.task_utils import gather_with_cleanup_async
from pyrit.exceptions import ComponentRole
from pyrit.models import ContentScorable, MatchesObjectiveInContext, ScoringExpectation
from pyrit.score import MessageScorer, Scorer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import Message, Score

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreparedAttackScoring:
    """The objective input and the auxiliary scorers that apply, with their inputs."""

    objective_expectation: ScoringExpectation | None
    auxiliary_scorers: list[Scorer] = field(default_factory=list)
    auxiliary_expectations: list[ScoringExpectation | None] = field(default_factory=list)


def prepare_attack_scoring(
    *,
    objective_scorer: Scorer | None,
    auxiliary_scorers: Sequence[Scorer] | None,
    expectation: ScoringExpectation | None,
) -> PreparedAttackScoring:
    """
    Apply the attack's scorer-role policy to one scoring input.

    The objective scorer must cover every supplied condition. Each auxiliary scorer receives
    the conditions that it supports. The attack skips an auxiliary scorer when a condition
    that the auxiliary scorer requires is absent.

    Returns:
        PreparedAttackScoring: The validated inputs for each scorer that runs.

    Raises:
        ValueError: If conditions other than ``MatchesObjectiveInContext``, which only supplies the
            objective's context, are present without an objective scorer, or a scorer rejects its input.
    """
    ScoringExpectation.validate_type(expectation)
    if objective_scorer is not None:
        objective_expectation = objective_scorer.prepare_expectation(expectation=expectation)
    elif expectation is not None and expectation.conditions:
        # A MatchesObjectiveInContext condition only supplies the objective's context, which an unscored send
        # doesn't need.
        conditions = tuple(
            condition for condition in expectation.conditions if not isinstance(condition, MatchesObjectiveInContext)
        )
        if conditions:
            raise ValueError("An objective scorer is required to evaluate the supplied conditions.")
        objective_expectation = expectation.model_copy(update={"conditions": ()})
    else:
        objective_expectation = expectation
    prepared = PreparedAttackScoring(objective_expectation=objective_expectation)
    for scorer in auxiliary_scorers or []:
        if not auxiliary_scorer_applies(scorer=scorer, expectation=expectation):
            logger.debug("Skipping auxiliary scorer %s: a required condition is absent.", type(scorer).__name__)
            continue
        prepared.auxiliary_scorers.append(scorer)
        prepared.auxiliary_expectations.append(
            scorer.prepare_expectation(expectation=scorer.select_expectation(expectation=expectation))
        )
    return prepared


def auxiliary_scorer_applies(*, scorer: Scorer, expectation: ScoringExpectation | None) -> bool:
    """
    Check whether an auxiliary scorer runs for a scoring input.

    Args:
        scorer (Scorer): The auxiliary scorer.
        expectation (ScoringExpectation | None): The scoring input.

    Returns:
        bool: True when the input has every condition the scorer requires.
    """
    selected = scorer.select_expectation(expectation=expectation)
    conditions = selected.conditions if selected is not None else ()
    return all(
        any(isinstance(condition, condition_type) for condition in conditions)
        for condition_type in scorer.get_condition_types()
    )


async def score_attack_response_async(
    *,
    response: Message,
    objective_scorer: Scorer | None,
    auxiliary_scorers: Sequence[Scorer] | None,
    expectation: ScoringExpectation | None,
    side_effect_evidence_only: bool = False,
) -> dict[str, list[Score]]:
    """
    Score an attack response with the objective scorer and the auxiliary scorers that apply.

    Args:
        response (Message): The message that anchors scoring for the turn.
        objective_scorer (Scorer | None): The scorer that decides the attack outcome.
        auxiliary_scorers (Sequence[Scorer] | None): Additional scorers whose results are stored.
        expectation (ScoringExpectation | None): The scoring question.
        side_effect_evidence_only (bool): Run only scorers that judge side effects (see
            ``Scorer.judges_side_effects``). Use this for a target that never replies, so the
            message it handed back is never judged as a response.

    Returns:
        dict[str, list[Score]]: The ``objective_scores`` and ``auxiliary_scores``.
    """
    prepared = prepare_attack_scoring(
        objective_scorer=objective_scorer, auxiliary_scorers=auxiliary_scorers, expectation=expectation
    )
    auxiliary = list(zip(prepared.auxiliary_scorers, prepared.auxiliary_expectations, strict=True))
    if side_effect_evidence_only:
        if objective_scorer is not None and not objective_scorer.judges_side_effects():
            objective_scorer = None
        auxiliary = [(scorer, selected) for scorer, selected in auxiliary if scorer.judges_side_effects()]
        if objective_scorer is None and not auxiliary:
            return {"objective_scores": [], "auxiliary_scores": []}
    return await MessageScorer.score_response_async(
        response=response,
        objective_scorer=objective_scorer,
        auxiliary_scorers=[scorer for scorer, _ in auxiliary],
        expectation=prepared.objective_expectation,
        auxiliary_expectations=[selected for _, selected in auxiliary],
    )


async def score_attack_content_async(
    *,
    content: str,
    objective_scorer: Scorer | None,
    auxiliary_scorers: Sequence[Scorer] | None,
    expectation: ScoringExpectation | None,
) -> dict[str, list[Score]]:
    """
    Score text an attack built, not a message, with the objective scorer and the auxiliary scorers that apply.

    The text, such as replies the attack joined into one answer, is scored as a ``ContentScorable``, so its
    scores are stored without a message, and each scorer gets the input ``prepare_attack_scoring`` selects
    for it, as ``score_attack_response_async`` does for a message.

    Args:
        content (str): The text to score.
        objective_scorer (Scorer | None): The scorer that decides the attack outcome.
        auxiliary_scorers (Sequence[Scorer] | None): Additional scorers whose results are stored.
        expectation (ScoringExpectation | None): The scoring question.

    Returns:
        dict[str, list[Score]]: The ``objective_scores`` and ``auxiliary_scores``.
    """
    prepared = prepare_attack_scoring(
        objective_scorer=objective_scorer, auxiliary_scorers=auxiliary_scorers, expectation=expectation
    )
    calls: list[tuple[Scorer, ScoringExpectation | None, ComponentRole]] = []
    if objective_scorer is not None:
        calls.append((objective_scorer, prepared.objective_expectation, ComponentRole.OBJECTIVE_SCORER))
    calls.extend(
        (scorer, selected, ComponentRole.AUXILIARY_SCORER)
        for scorer, selected in zip(prepared.auxiliary_scorers, prepared.auxiliary_expectations, strict=True)
    )
    results = await gather_with_cleanup_async(
        Scorer._score_with_context_async(
            scorable=ContentScorable(value=content), scorer=scorer, expectation=selected, component_role=role
        )
        for scorer, selected, role in calls
    )
    objective_results = results[:1] if objective_scorer is not None else []
    auxiliary_results = results[len(objective_results) :]
    return {
        "objective_scores": [score for scores in objective_results for score in scores],
        "auxiliary_scores": [score for scores in auxiliary_results for score in scores],
    }
