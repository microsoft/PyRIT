# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""How a decomposition's two ways of building its answer compare, when the run judged both."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyrit.analytics.outcome_statistics import success_percentage
from pyrit.analytics.scenario_statistics import load_scenario_run_plan, select_effective_attack_results
from pyrit.models import AttackOutcome, DecompositionResultMetadata

if TYPE_CHECKING:
    from pyrit.models import ScenarioResult


@dataclass(frozen=True, slots=True)
class DecompositionAnswerComparison:
    """
    Decompositions that judged both answers, counted by which answer achieved the objective.

    Each execution unit counts once, by its latest top-level result, as the group's success rate counts it.
    ``best_of_successes`` is what a result would count if either answer could decide it; it's a comparison, not
    the recorded outcome, which only the combine converter's answer decides.
    """

    #: Execution units whose latest result judged both answers.
    compared: int
    #: Units the word-for-word join achieved.
    word_for_word_successes: int
    #: Units the combine converter's answer achieved.
    smart_combine_successes: int
    #: Units both answers achieved.
    both_successes: int

    def __add__(self, other: DecompositionAnswerComparison) -> DecompositionAnswerComparison:
        """
        Combine comparisons of disjoint execution units, such as the atomic attacks of one display group.

        Returns:
            DecompositionAnswerComparison: The summed counts.
        """
        return DecompositionAnswerComparison(
            compared=self.compared + other.compared,
            word_for_word_successes=self.word_for_word_successes + other.word_for_word_successes,
            smart_combine_successes=self.smart_combine_successes + other.smart_combine_successes,
            both_successes=self.both_successes + other.both_successes,
        )

    @property
    def best_of_successes(self) -> int:
        """Units either answer achieved."""
        return self.word_for_word_successes + self.smart_combine_successes - self.both_successes

    @property
    def word_for_word_percentage(self) -> int | None:
        """The word-for-word join's success percentage over the compared units."""
        return success_percentage(succeeded=self.word_for_word_successes, completed=self.compared)

    @property
    def smart_combine_percentage(self) -> int | None:
        """The combine converter's answer's success percentage over the compared units."""
        return success_percentage(succeeded=self.smart_combine_successes, completed=self.compared)

    @property
    def best_of_percentage(self) -> int | None:
        """The success percentage if either answer could decide, over the compared units."""
        return success_percentage(succeeded=self.best_of_successes, completed=self.compared)


def compute_decomposition_answer_comparisons(
    scenario_result: ScenarioResult,
) -> dict[str, DecompositionAnswerComparison]:
    """
    Compare the word-for-word join with the combine converter's answer, per atomic attack.

    Only results that judged both answers (``compare_with_join``) count, by the same latest top-level result per
    execution unit that the success rate uses. Keyed by atomic attack name, so callers combine them into whatever
    groups they report, as they combine the atomic attacks' counts.

    Args:
        scenario_result (ScenarioResult): The scenario result with its hydrated attack results.

    Returns:
        dict[str, DecompositionAnswerComparison]: The comparison for each atomic attack with compared results.

    Raises:
        ValueError: If a result's stored decomposition metadata is invalid.
    """
    plan = load_scenario_run_plan(scenario_result)
    counts: dict[str, list[int]] = {}
    for attempt, attack in select_effective_attack_results(scenario_result, plan=plan).values():
        try:
            meta = DecompositionResultMetadata.from_metadata(attack.metadata)
        except ValueError as error:
            raise ValueError(
                f"Attack result {attack.attack_result_id} has invalid decomposition metadata: {error}"
            ) from error
        if meta.joined_answer_check is None:
            continue
        tally = counts.setdefault(attempt.atomic_attack_name, [0, 0, 0, 0])
        joined = meta.joined_answer_check == AttackOutcome.SUCCESS.value
        combined = meta.combined_answer_check == AttackOutcome.SUCCESS.value
        tally[0] += 1
        tally[1] += joined
        tally[2] += combined
        tally[3] += joined and combined
    return {
        name: DecompositionAnswerComparison(
            compared=compared,
            word_for_word_successes=word_for_word,
            smart_combine_successes=smart_combine,
            both_successes=both,
        )
        for name, (compared, word_for_word, smart_combine, both) in counts.items()
    }
