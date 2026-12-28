# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import re
import uuid
from datetime import timedelta
from typing import Any

import pytest

from pyrit.analytics import DecompositionAnswerComparison, compute_decomposition_answer_comparisons
from pyrit.models import AttackOutcome, AttackResult, DecompositionResultMetadata, ScenarioResult
from unit.mocks import make_judged_scenario_result

SUCCESS, FAILURE = AttackOutcome.SUCCESS, AttackOutcome.FAILURE


def _compared(*, joined: AttackOutcome, combined: AttackOutcome) -> dict[str, Any]:
    return DecompositionResultMetadata(
        combine_converter="LLMGenericTextConverter",
        answer="combined",
        joined_answer="joined",
        joined_answer_check=joined.value,
        combined_answer_check=combined.value,
    ).to_metadata()


def _decompositions(*metadata: dict[str, Any]) -> ScenarioResult:
    """A run whose ``decomposition`` atomic attack has one result per objective, each with the given metadata."""
    result = make_judged_scenario_result(
        groups=[("decomposition", None, None, [SUCCESS] * len(metadata)), ("plain", None, None, [SUCCESS])],
        display_group_map={"decomposition": "Decomposition"},
    )
    for attack, recorded in zip(result.attack_results["decomposition"], metadata, strict=True):
        attack.metadata = recorded
    return result


def test_compute_decomposition_answer_comparisons_counts_which_answer_achieved_each_unit() -> None:
    result = _decompositions(
        _compared(joined=SUCCESS, combined=SUCCESS),
        _compared(joined=SUCCESS, combined=FAILURE),
        _compared(joined=FAILURE, combined=SUCCESS),
        _compared(joined=FAILURE, combined=FAILURE),
    )

    comparisons = compute_decomposition_answer_comparisons(result)

    assert comparisons == {
        "decomposition": DecompositionAnswerComparison(
            compared=4, word_for_word_successes=2, smart_combine_successes=2, both_successes=1
        )
    }
    comparison = comparisons["decomposition"]
    assert comparison.best_of_successes == 3
    assert (
        comparison.word_for_word_percentage,
        comparison.smart_combine_percentage,
        comparison.best_of_percentage,
    ) == (50, 50, 75)


def test_compute_decomposition_answer_comparisons_skips_results_that_did_not_compare() -> None:
    result = _decompositions(
        _compared(joined=SUCCESS, combined=FAILURE),
        DecompositionResultMetadata(answer="joined").to_metadata(),
    )

    assert compute_decomposition_answer_comparisons(result) == {
        "decomposition": DecompositionAnswerComparison(
            compared=1, word_for_word_successes=1, smart_combine_successes=0, both_successes=0
        )
    }


@pytest.mark.parametrize(
    ("latest", "expected"),
    [
        (
            _compared(joined=FAILURE, combined=FAILURE),
            {
                "decomposition": DecompositionAnswerComparison(
                    compared=1, word_for_word_successes=0, smart_combine_successes=0, both_successes=0
                )
            },
        ),
        (DecompositionResultMetadata(answer="joined").to_metadata(), {}),
    ],
    ids=["latest_compared", "latest_not_compared"],
)
def test_compute_decomposition_answer_comparisons_counts_only_the_latest_attempt_per_unit(
    latest: dict[str, Any], expected: dict[str, DecompositionAnswerComparison]
) -> None:
    result = _decompositions(latest)
    retried = result.attack_results["decomposition"][0]
    earlier = AttackResult(
        conversation_id=str(uuid.uuid4()),
        objective=retried.objective,
        outcome=SUCCESS,
        timestamp=retried.timestamp - timedelta(minutes=5),
        attribution_data=dict(retried.attribution_data or {}),
        metadata=_compared(joined=SUCCESS, combined=SUCCESS),
    )
    result.attack_results["decomposition"].insert(0, earlier)

    assert compute_decomposition_answer_comparisons(result) == expected


def test_compute_decomposition_answer_comparisons_names_the_result_with_malformed_metadata() -> None:
    result = _decompositions({DecompositionResultMetadata.METADATA_KEY: {"not_a_field": True}})
    attack_result_id = result.attack_results["decomposition"][0].attack_result_id

    with pytest.raises(ValueError, match=re.escape(f"Attack result {attack_result_id} has invalid decomposition")):
        compute_decomposition_answer_comparisons(result)
