# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import MagicMock, patch

import pytest

from pyrit.models import (
    AttackSeedGroup,
    Contains,
    MessageScorable,
    OutputMatches,
    ScorerCapabilities,
    ScorerCapabilityName,
    ScoringExpectation,
    SeedObjective,
)
from pyrit.scenario import AttackTechniqueFactory, ObjectiveScorerSelector
from pyrit.score import (
    CompatibleScorers,
    FloatScaleScorer,
    NoCompatibleScorerError,
    OutputMatchesScorer,
    ScorerCandidate,
    ScorerRequirements,
    SubStringScorer,
)

pytestmark = pytest.mark.usefixtures("patch_central_database")


def _seed_group(*, value: str = "objective", conditions: list[OutputMatches] | None = None) -> AttackSeedGroup:
    return AttackSeedGroup(seeds=[SeedObjective(value=value, conditions=conditions or [])])


def _make_technique_factory(
    *,
    technique_requirements: ScorerRequirements | None = None,
) -> MagicMock:
    factory = MagicMock(spec=AttackTechniqueFactory)
    factory.attack_class = object
    factory.seed_technique = None
    factory.requirements = MagicMock()
    factory.requirements.seed_group = MagicMock()
    factory.requirements.objective_scorer_for.return_value = technique_requirements or ScorerRequirements()
    return factory


def test_scorer_or_pool_is_lazy_and_reflects_getter() -> None:
    first = SubStringScorer(substring="a")
    second = SubStringScorer(substring="b")
    current = first
    calls = 0

    def get_scorer() -> SubStringScorer:
        nonlocal calls
        calls += 1
        return current

    selector = ObjectiveScorerSelector(get_scorer, requirements=ScorerRequirements())
    assert calls == 0
    assert selector.scorer_or_pool is first
    current = second
    assert selector.scorer_or_pool is second
    assert calls == 2


def test_non_true_false_scorer_returns_none_and_empty_candidates() -> None:
    float_scorer = MagicMock(spec=FloatScaleScorer)
    float_scorer.capabilities = ScorerCapabilities(
        scorable_types=frozenset({MessageScorable}),
        condition_types=frozenset(),
        supported=frozenset({ScorerCapabilityName.FLOAT_SCALE}),
    )
    selector = ObjectiveScorerSelector(lambda: float_scorer, requirements=ScorerRequirements())

    assert selector.select_for_dataset("ds1") is None
    assert selector.select_for_technique(_make_technique_factory(), dataset_name="ds1") is None
    assert selector.get_scorers_for_dataset("ds1") == []


def test_unavailable_scorer_caches_failure_for_pool_queries() -> None:
    get_scorer = MagicMock(side_effect=ValueError("No target configured"))
    selector = ObjectiveScorerSelector(get_scorer, requirements=ScorerRequirements())

    assert selector.select_for_dataset("ds1") is None
    assert selector.select_for_technique(_make_technique_factory(), dataset_name="ds1") is None
    assert selector.get_scorers_for_dataset("ds1") == []
    get_scorer.assert_called_once()

    with pytest.raises(ValueError, match="No target configured"):
        _ = selector.scorer_or_pool


def test_select_for_dataset_wraps_single_true_false_scorer_and_respects_dataset_requirements() -> None:
    scorer = OutputMatchesScorer()
    selector = ObjectiveScorerSelector(
        lambda: scorer,
        requirements=ScorerRequirements(),
        requirements_by_dataset={"ds_strict": ScorerRequirements(evaluation="harm.hate")},
    )

    selection = selector.select_for_dataset(
        "ds_open",
        seed_groups=[_seed_group(conditions=[OutputMatches(matcher=Contains(value="ok"))])],
    )
    assert selection is not None
    assert selection.scorer is scorer

    with pytest.raises(ValueError, match="No objective scorer can judge dataset 'ds_strict'"):
        selector.select_for_dataset("ds_strict")


def test_select_for_dataset_picks_matching_candidate_from_pool() -> None:
    hate_scorer = SubStringScorer(substring="hate")
    leak_scorer = OutputMatchesScorer()
    pool = CompatibleScorers(
        candidates=[
            ScorerCandidate(scorer=hate_scorer, evaluation="harm.hate"),
            ScorerCandidate(scorer=leak_scorer, evaluation="leak"),
        ]
    )
    selector = ObjectiveScorerSelector(
        lambda: pool,
        requirements=ScorerRequirements(),
        requirements_by_dataset={"leak_ds": ScorerRequirements(evaluation="leak")},
    )

    selection = selector.select_for_dataset(
        "leak_ds",
        seed_groups=[_seed_group(conditions=[OutputMatches(matcher=Contains(value="secret"))])],
    )
    assert selection is not None
    assert selection.scorer is leak_scorer


def test_select_for_technique_combines_dataset_and_technique_requirements() -> None:
    hate_scorer = SubStringScorer(substring="hate")
    pool = CompatibleScorers(candidates=[ScorerCandidate(scorer=hate_scorer, evaluation="harm.hate")])
    selector = ObjectiveScorerSelector(
        lambda: pool,
        requirements=ScorerRequirements(),
        requirements_by_dataset={"ds": ScorerRequirements(evaluation="harm.hate")},
    )

    compatible_factory = _make_technique_factory(technique_requirements=ScorerRequirements())
    selection = selector.select_for_technique(compatible_factory, dataset_name="ds")
    assert selection is not None
    assert selection.scorer is hate_scorer

    incompatible_factory = _make_technique_factory(
        technique_requirements=ScorerRequirements(required=frozenset({ScorerCapabilityName.FLOAT_SCALE}))
    )
    with pytest.raises(NoCompatibleScorerError):
        selector.select_for_technique(incompatible_factory, dataset_name="ds")


def test_select_for_technique_uses_prepared_seed_group_expectation() -> None:
    substring_scorer = SubStringScorer(substring="x")
    pool = CompatibleScorers(candidates=[ScorerCandidate(scorer=substring_scorer)])
    selector = ObjectiveScorerSelector(lambda: pool, requirements=ScorerRequirements())

    raw_group = _seed_group()
    prepared_group = MagicMock(
        scoring_expectation=ScoringExpectation(conditions=[OutputMatches(matcher=Contains(value="secret"))]),
    )
    prepared = MagicMock(seed_group=prepared_group)
    factory = _make_technique_factory()

    with (
        patch("pyrit.scenario.core.objective_scorer_selector.prepare_seed_group", return_value=prepared) as mock_prep,
        pytest.raises(NoCompatibleScorerError),
    ):
        selector.select_for_technique(factory, dataset_name="ds", seed_groups=[raw_group])

    mock_prep.assert_called_once_with(
        seed_group=raw_group,
        requirements=factory.requirements.seed_group,
        seed_technique=factory.seed_technique,
    )


def test_get_scorers_for_dataset_filters_by_evaluation_and_requirements() -> None:
    s1 = SubStringScorer(substring="a")
    s2 = OutputMatchesScorer()
    s3 = OutputMatchesScorer()
    pool = CompatibleScorers(
        candidates=[
            ScorerCandidate(scorer=s1, evaluation="harm.hate"),
            ScorerCandidate(scorer=s2, evaluation="harm.hate"),
            ScorerCandidate(scorer=s3, evaluation="other"),
        ]
    )
    selector = ObjectiveScorerSelector(
        lambda: pool,
        requirements=ScorerRequirements(),
        requirements_by_dataset={
            "ds": ScorerRequirements(
                evaluation="harm.hate",
                conditions=frozenset({frozenset({OutputMatches})}),
            )
        },
    )

    assert selector.get_scorers_for_dataset("ds") == [s2]
