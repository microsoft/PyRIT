# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for the ``ScenarioContext`` frozen dataclass.

``ScenarioContext`` is the immutable bundle ``ScenarioRunner`` builds in
``prepare_async`` and hands to ``_build_atomic_attacks_async``. These tests
pin the field surface, defaults, and immutability that scenario authors rely on.
"""

from unittest.mock import MagicMock

import pytest

from pyrit.prompt_target import PromptTarget
from pyrit.scenario import ObjectiveScorerSelector, ScenarioContext
from pyrit.score import CompatibleScorers, ScorerCandidate, ScorerRequirements, SubStringScorer
from tests.unit.mocks import make_scenario_context


def test_required_fields_are_stored():
    target = MagicMock(spec=PromptTarget)
    techniques = [MagicMock()]
    seed_groups_by_dataset = {"dataset": [MagicMock()]}
    selector = ObjectiveScorerSelector(lambda: SubStringScorer(substring="x"), requirements=ScorerRequirements())
    context = ScenarioContext(
        objective_target=target,
        objective_scorer_selector=selector,
        scenario_techniques=techniques,
        seed_groups_by_dataset=seed_groups_by_dataset,
    )
    assert context.objective_target is target
    assert context.objective_scorer_selector is selector
    assert context.scenario_techniques is techniques
    assert context.seed_groups_by_dataset is seed_groups_by_dataset


def test_the_objective_scorer_is_the_one_the_selector_has_now():
    scorers = [SubStringScorer(substring="first"), SubStringScorer(substring="second")]
    current = scorers[0]
    context = ScenarioContext(
        objective_target=MagicMock(spec=PromptTarget),
        objective_scorer_selector=ObjectiveScorerSelector(lambda: current, requirements=ScorerRequirements()),
        scenario_techniques=[],
    )
    assert context.objective_scorer is scorers[0]
    # A scenario can replace its default scorer while it builds.
    current = scorers[1]
    assert context.objective_scorer is scorers[1]


def test_a_pool_has_no_single_objective_scorer():
    candidate = ScorerCandidate(scorer=SubStringScorer(substring="x"), evaluation="harm.hate")
    context = make_scenario_context(objective_scorer=CompatibleScorers(candidates=[candidate]))
    with pytest.raises(TypeError, match="Choose one for each dataset or technique with"):
        _ = context.objective_scorer


def test_memory_labels_defaults_to_empty_dict():
    context = make_scenario_context()
    assert context.memory_labels == {}


def test_memory_labels_default_is_not_shared_between_instances():
    first = make_scenario_context()
    second = make_scenario_context()
    assert first.memory_labels is not second.memory_labels


def test_include_baseline_defaults_to_false():
    assert make_scenario_context().include_baseline is False


def test_is_frozen():
    context = make_scenario_context()
    with pytest.raises(AttributeError):
        context.objective_target = MagicMock(spec=PromptTarget)


def test_a_scorer_that_cannot_be_built_is_tried_once() -> None:
    # Every seed group of a page asks for the pool.
    get_scorer = MagicMock(side_effect=ValueError("No scoring target."))
    selector = ObjectiveScorerSelector(get_scorer, requirements=ScorerRequirements())
    assert [selector.get_scorers_for_dataset("dataset") for _ in range(3)] == [[], [], []]
    get_scorer.assert_called_once()
