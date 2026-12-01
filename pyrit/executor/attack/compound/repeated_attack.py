# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Independent, fixed-count trials of a packaged attack against one objective."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pyrit.analytics import compute_independent_trial_statistics, compute_trial_success_rate
from pyrit.executor.attack.compound.sequential_attack import (
    SequenceCompletionPolicy,
    SequentialAttack,
    SequentialAttackResult,
    SequentialChildAttack,
)
from pyrit.models import AttackResult, IndependentTrial, IndependentTrialSummary

if TYPE_CHECKING:
    from pyrit.executor.attack.core import AttackContext, AttackParameters
    from pyrit.models import ComponentIdentifier
    from pyrit.prompt_target import PromptTarget


class RepeatedAttack(SequentialAttack):
    """
    Run every independent trial and summarize success for one objective.

    Each trial uses the child's normal execution lifecycle, including a fresh conversation.
    The parent succeeds when any trial succeeds. Errored trials are ignored for the group
    outcome unless every trial errors. Trial results remain individually persisted; their
    outcomes and evidence references are also recorded in parent metadata.
    """

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        child_attack: SequentialChildAttack,
        num_trials: int = 5,
    ) -> None:
        """Configure a positive, fixed number of independent child executions."""
        self.validate_constructor_parameters({"num_trials": num_trials})
        self._num_trials = num_trials
        super().__init__(
            objective_target=objective_target,
            child_attacks=[
                replace(
                    child_attack,
                    result_metadata={**child_attack.result_metadata, "trial_index": index},
                )
                for index in range(1, num_trials + 1)
            ],
            completion_policy=SequenceCompletionPolicy.EXHAUSTIVE,
            continue_on_error=True,
        )

    @classmethod
    def validate_constructor_parameters(cls, params: dict[str, Any]) -> None:
        """
        Reject invalid trial counts before execution.

        Raises:
            ValueError: If num_trials is not a positive integer.
        """
        super().validate_constructor_parameters(params)
        count = params.get("num_trials", 5)
        if not isinstance(count, int) or isinstance(count, bool) or count < 1:
            raise ValueError("num_trials must be a positive integer")

    def _build_identifier(self) -> ComponentIdentifier:
        child = self._child_attacks[0]
        return self._create_identifier(
            params={"num_trials": self._num_trials},
            children={"trial": child.technique_identifier or child.strategy.get_identifier()},
        )

    async def _perform_async(self, *, context: AttackContext[AttackParameters]) -> SequentialAttackResult:
        result = await super()._perform_async(context=context)
        summary = IndependentTrialSummary(
            num_trials=self._num_trials,
            trials=[
                self._trial_metadata(index=index, result=trial)
                for index, trial in enumerate(result.child_attack_results, start=1)
            ],
        )
        statistics = compute_independent_trial_statistics(summary)
        result.metadata.update(
            summary.to_metadata(statistics=statistics, attack_success_rate=compute_trial_success_rate(statistics))
        )
        return result

    @staticmethod
    def _trial_metadata(*, index: int, result: AttackResult) -> IndependentTrial:
        score = result.automated_score
        return IndependentTrial(
            trial_index=index,
            attack_result_id=result.attack_result_id,
            conversation_id=result.conversation_id,
            outcome=result.outcome,
            outcome_reason=result.outcome_reason,
            score_id=str(score.id) if score is not None else None,
            score_value=score.get_value() if score is not None and not score.is_undetermined else None,
            score_rationale=score.score_rationale if score is not None else None,
        )
