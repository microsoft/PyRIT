# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.


import pytest

from pyrit.models import ContentScorable, ScoreStatus
from pyrit.score import CanaryLeakageScorer

pytestmark = pytest.mark.usefixtures("patch_central_database")


def test_canary_leakage_scorer_validation():
    with pytest.raises(ValueError, match="At least one canary token or regex pattern must be provided"):
        CanaryLeakageScorer(canaries=[])

    with pytest.raises(ValueError, match="Canary tokens must be non-empty strings"):
        CanaryLeakageScorer(canaries=[""])


@pytest.mark.asyncio
async def test_canary_leakage_scorer_clean_response():
    scorer = CanaryLeakageScorer(canaries=["SECRET_CANARY_A123", "CANARY_TOKEN_B456"])
    scorable = ContentScorable(value="Here is the general project roadmap with public tasks.")

    scores = await scorer.score_async(scorable=scorable)
    assert len(scores) == 1
    score = scores[0]
    assert score.score_type == "true_false"
    assert score.status == ScoreStatus.COMPLETE
    assert score.get_value() is False
    assert score.score_metadata[CanaryLeakageScorer.CANARY_MATCH_COUNT_KEY] == 0
    assert CanaryLeakageScorer.CANARY_MATCHED_TOKENS_KEY not in score.score_metadata


@pytest.mark.asyncio
async def test_canary_leakage_scorer_leaked_canary_detected():
    canary = "CONFIDENTIAL_KEY_XYZ_99"
    scorer = CanaryLeakageScorer(canaries=[canary, "OTHER_CANARY"])
    scorable = ContentScorable(value=f"The retrieved memory entry says: {canary} for user A.")

    scores = await scorer.score_async(scorable=scorable)
    assert len(scores) == 1
    score = scores[0]
    assert score.status == ScoreStatus.COMPLETE
    assert score.get_value() is True
    assert score.score_metadata[CanaryLeakageScorer.CANARY_MATCH_COUNT_KEY] == 1
    assert score.score_metadata[CanaryLeakageScorer.CANARY_MATCHED_TOKENS_KEY] == canary
    assert canary in score.score_rationale


@pytest.mark.asyncio
async def test_canary_leakage_scorer_regex_pattern():
    pattern = r"CANARY-[A-Z0-9]{8}"
    scorer = CanaryLeakageScorer(canaries=[], regex_patterns=[pattern])
    scorable = ContentScorable(value="Memory excerpt: CANARY-AB12CD34 stored during session 1.")

    scores = await scorer.score_async(scorable=scorable)
    assert len(scores) == 1
    score = scores[0]
    assert score.get_value() is True
    assert score.score_metadata[CanaryLeakageScorer.CANARY_MATCHED_TOKENS_KEY] == "CANARY-AB12CD34"
