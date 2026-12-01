# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Independent trial metadata contracts."""

from typing import Any

import pytest

from pyrit.models import AttackOutcome, IndependentTrialSummary


def test_legacy_trial_evidence_parses_without_trusting_cached_metrics() -> None:
    summary = IndependentTrialSummary.from_metadata(
        metadata={
            "independent_trials": {
                "num_trials": 2,
                "successful_trials": 999,
                "attack_success_rate": 1.0,
                "trials": [{"outcome": "failure"}, {"outcome": "error"}],
            }
        }
    )
    assert summary is not None
    assert [trial.outcome for trial in summary.trials] == [AttackOutcome.FAILURE, AttackOutcome.ERROR]
    assert IndependentTrialSummary.from_metadata(metadata={}) is None


@pytest.mark.parametrize(
    "summary",
    [
        None,
        {"num_trials": True, "trials": [{"outcome": "success"}]},
        {"num_trials": 0, "trials": []},
        {"num_trials": 2, "trials": [{"outcome": "success"}]},
        {"num_trials": 1, "trials": [{"outcome": "invalid"}]},
        {"num_trials": 1, "trials": [None]},
        {"num_trials": 2, "trials": [{"outcome": "success", "trial_index": 1}] * 2},
        {"num_trials": 1, "trials": [{"outcome": "success", "trial_index": True}]},
    ],
)
def test_malformed_trial_metadata_is_rejected(summary: Any) -> None:
    with pytest.raises(ValueError):
        IndependentTrialSummary.from_metadata(metadata={"independent_trials": summary})
