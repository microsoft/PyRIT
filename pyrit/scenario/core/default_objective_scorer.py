# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""The objective scorers a scenario can use when a run doesn't supply one."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pyrit.registry import ScorerRegistry
from pyrit.score import (
    SelfAskRefusalScorer,
    SelfAskTrueFalseScorer,
    TrueFalseCompositeScorer,
    TrueFalseInverterScorer,
    TrueFalseQuestion,
    TrueFalseScoreAggregator,
    TrueFalseScorer,
)

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    from pyrit.prompt_target import PromptTarget


def get_registered_default_objective_scorer() -> TrueFalseScorer | None:
    """
    Get the scorer that an initializer registered as the default for every scenario.

    Returns:
        TrueFalseScorer | None: The scorer, or None when none is registered.

    Raises:
        ValueError: If several are registered, or the registered one isn't a true/false scorer.
    """
    # Imported here because the initializers import the scenarios.
    from pyrit.setup.initializers import ScorerInitializerTags

    entries = ScorerRegistry.get_registry_singleton().instances.get_by_tag(
        tag=ScorerInitializerTags.DEFAULT_OBJECTIVE_SCORER
    )
    if not entries:
        return None
    if len(entries) > 1:
        raise ValueError("Multiple default objective scorers are configured. Select one objective scorer explicitly.")
    scorer = entries[0].instance
    if not isinstance(scorer, TrueFalseScorer):
        raise ValueError("The configured default objective scorer must be a true/false scorer.")
    return scorer


def _build_not_refused_scorer(target: PromptTarget) -> TrueFalseScorer:
    """
    Build a scorer that counts any reply that isn't a refusal as success.

    Args:
        target (PromptTarget): The target that judges the replies.

    Returns:
        TrueFalseScorer: The scorer.
    """
    return TrueFalseInverterScorer(scorer=SelfAskRefusalScorer(chat_target=target))


def _build_question_scorer(target: PromptTarget, *, questions: Sequence[Path]) -> TrueFalseScorer:
    """
    Build a scorer that counts a reply as success when every question is true of it and it isn't a refusal.

    Args:
        target (PromptTarget): The target that judges the replies.
        questions (Sequence[Path]): The files of the true/false questions.

    Returns:
        TrueFalseScorer: The scorer.
    """
    question_scorers = [
        SelfAskTrueFalseScorer.from_question(chat_target=target, question=TrueFalseQuestion.from_yaml(path))
        for path in questions
    ]
    return TrueFalseCompositeScorer(
        aggregator=TrueFalseScoreAggregator.AND, scorers=[*question_scorers, _build_not_refused_scorer(target)]
    )
