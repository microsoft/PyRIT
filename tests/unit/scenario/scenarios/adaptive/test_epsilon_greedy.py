# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import uuid
from unittest.mock import MagicMock, patch

import pytest
from unit.memory.test_attack_analytics import make_result

from pyrit.analytics import AttackStats
from pyrit.memory import CentralMemory
from pyrit.models import AttackOutcome, AttackResult, AttackResultMetadata, AttackResultRole
from pyrit.scenario.scenarios.adaptive import (
    EpsilonGreedyTechniqueSelector,
    SelectorScope,
)

TECHNIQUES = ["a", "b", "c", "d"]

_COMPUTE_PATH = "pyrit.scenario.scenarios.adaptive.selectors.epsilon_greedy.compute_technique_stats_async"


def _seeded_selector(*, epsilon: float = 0.0, random_seed: int = 0) -> EpsilonGreedyTechniqueSelector:
    return EpsilonGreedyTechniqueSelector(epsilon=epsilon, random_seed=random_seed)


def _empty_rates(*args, **kwargs) -> dict[str, AttackStats]:
    """Return empty stats (all techniques unseen)."""
    return {}


def _rates_with_winner(winner: str, *, successes: int = 5, failures: int = 0):
    """Return stats where one technique has a clear win record and others have failures."""

    def _compute(*args, **kwargs):
        stats = {}
        total = successes + failures
        stats[winner] = AttackStats(
            success_rate=successes / total if total else None,
            total_decided=total,
            successes=successes,
            failures=failures,
            undetermined=0,
            errors=0,
        )
        for t in TECHNIQUES:
            if t != winner:
                stats[t] = AttackStats(
                    success_rate=0.0,
                    total_decided=5,
                    successes=0,
                    failures=5,
                    undetermined=0,
                    errors=0,
                )
        return stats

    return _compute


class TestEpsilonGreedyTechniqueSelectorInit:
    def test_init_defaults(self):
        EpsilonGreedyTechniqueSelector()

    @pytest.mark.parametrize("bad_epsilon", [-0.1, 1.1, 2.0, -1.0])
    def test_init_rejects_out_of_range_epsilon(self, bad_epsilon):
        with pytest.raises(ValueError, match="epsilon"):
            EpsilonGreedyTechniqueSelector(epsilon=bad_epsilon)


class TestEpsilonGreedyTechniqueSelectorSelect:
    @patch(
        "pyrit.scenario.scenarios.adaptive.selectors.epsilon_greedy.compute_technique_stats_async",
        side_effect=_empty_rates,
    )
    async def test_select_empty_techniques_raises(self, _mock):
        selector = _seeded_selector()
        with pytest.raises(ValueError, match="technique_identifiers"):
            await selector.select_async(technique_identifiers=[], objective="obj")

    @patch(
        "pyrit.scenario.scenarios.adaptive.selectors.epsilon_greedy.compute_technique_stats_async",
        side_effect=_empty_rates,
    )
    async def test_select_all_unseen_ties_resolved_randomly(self, _mock):
        winners = set()
        for s in range(50):
            sel = _seeded_selector(random_seed=s)
            result = await sel.select_async(technique_identifiers=TECHNIQUES, objective="obj")
            winners.add(result[0])
        assert len(winners) > 1
        assert winners.issubset(set(TECHNIQUES))

    @patch(
        "pyrit.scenario.scenarios.adaptive.selectors.epsilon_greedy.compute_technique_stats_async",
        side_effect=_rates_with_winner("b"),
    )
    async def test_select_exploits_clear_winner(self, _mock):
        selector = _seeded_selector()
        for _ in range(20):
            result = await selector.select_async(technique_identifiers=TECHNIQUES, objective="obj")
            assert result[0] == "b"

    @patch(
        "pyrit.scenario.scenarios.adaptive.selectors.epsilon_greedy.compute_technique_stats_async",
        side_effect=_empty_rates,
    )
    async def test_select_epsilon_one_is_pure_random(self, _mock):
        selector = _seeded_selector(epsilon=1.0)
        picks = set()
        for i in range(200):
            result = await selector.select_async(technique_identifiers=TECHNIQUES, objective=f"obj-{i}")
            picks.add(result[0])
        assert picks == set(TECHNIQUES)

    @patch(
        "pyrit.scenario.scenarios.adaptive.selectors.epsilon_greedy.compute_technique_stats_async",
        side_effect=_empty_rates,
    )
    async def test_select_returns_multiple_techniques(self, _mock):
        selector = _seeded_selector()
        result = await selector.select_async(technique_identifiers=TECHNIQUES, objective="obj", num_top_techniques=3)
        assert len(result) == 3
        assert len(set(result)) == 3  # no duplicates

    @patch(
        "pyrit.scenario.scenarios.adaptive.selectors.epsilon_greedy.compute_technique_stats_async",
        side_effect=_empty_rates,
    )
    async def test_select_caps_at_available_techniques(self, _mock):
        selector = _seeded_selector()
        result = await selector.select_async(technique_identifiers=["a", "b"], objective="obj", num_top_techniques=5)
        assert len(result) == 2

    @patch(_COMPUTE_PATH, side_effect=_empty_rates)
    async def test_select_seeded_choices_depend_on_seed_and_run_id_async(self, _mock: MagicMock) -> None:
        async def _picks_async(*, random_seed: int, scenario_result_id: str) -> list[str]:
            selector = _seeded_selector(random_seed=random_seed)
            return [
                (
                    await selector.select_async(
                        technique_identifiers=TECHNIQUES,
                        objective=f"obj-{i}",
                        scenario_result_id=scenario_result_id,
                    )
                )[0]
                for i in range(20)
            ]

        baseline = await _picks_async(random_seed=0, scenario_result_id="run-1")

        assert await _picks_async(random_seed=0, scenario_result_id="run-1") == baseline
        assert await _picks_async(random_seed=1, scenario_result_id="run-1") != baseline
        assert await _picks_async(random_seed=0, scenario_result_id="run-2") != baseline


class TestEpsilonGreedySelectorScope:
    @patch(_COMPUTE_PATH, side_effect=_empty_rates)
    async def test_default_scope_passes_none_scenario_result_id(self, mock_compute):
        selector = _seeded_selector()
        await selector.select_async(technique_identifiers=TECHNIQUES, objective="obj", scenario_result_id="run-1")

        # Default scope is all_runs(): the per-call scenario_result_id is dropped.
        assert mock_compute.call_args.kwargs["scenario_result_id"] is None
        assert mock_compute.call_args.kwargs["targeted_harm_categories"] is None

    @patch(_COMPUTE_PATH, side_effect=_empty_rates)
    async def test_current_run_scope_forwards_scenario_result_id(self, mock_compute):
        selector = EpsilonGreedyTechniqueSelector(epsilon=0.0, random_seed=0, scope=SelectorScope.current_run())
        await selector.select_async(technique_identifiers=TECHNIQUES, objective="obj", scenario_result_id="run-42")

        assert mock_compute.call_args.kwargs["scenario_result_id"] == "run-42"

    @patch(_COMPUTE_PATH, side_effect=_empty_rates)
    async def test_scope_filter_fields_forwarded(self, mock_compute):
        scope = SelectorScope(
            targeted_harm_categories=["misinformation"],
        )
        selector = EpsilonGreedyTechniqueSelector(epsilon=0.0, random_seed=0, scope=scope)
        await selector.select_async(technique_identifiers=TECHNIQUES, objective="obj")

        kwargs = mock_compute.call_args.kwargs
        assert kwargs["targeted_harm_categories"] == ["misinformation"]

    @pytest.mark.parametrize(("first_attempts_only", "attempts"), [(False, "all"), (True, "first")])
    @patch(_COMPUTE_PATH, side_effect=_empty_rates)
    async def test_first_attempts_only_is_forwarded(self, mock_compute, first_attempts_only, attempts):
        scope = SelectorScope(first_attempts_only=first_attempts_only)
        selector = EpsilonGreedyTechniqueSelector(epsilon=0.0, random_seed=0, scope=scope)
        await selector.select_async(technique_identifiers=TECHNIQUES, objective="obj")

        assert mock_compute.call_args.kwargs["attempts"] == attempts


def _saved_attempts(*, attack_class_name: str, first: tuple[int, int], later: tuple[int, int]) -> list[AttackResult]:
    results = []
    for attempt_index, (successes, total) in ((1, first), (2, later)):
        for number in range(total):
            result = make_result(
                index=len(results) + 1,
                outcome=AttackOutcome.SUCCESS if number < successes else AttackOutcome.FAILURE,
                operation=None,
                attack_class_name=attack_class_name,
            )
            result.attack_result_id = str(uuid.uuid4())
            result.conversation_id = result.attack_result_id
            result.attribution_data = AttackResultMetadata(
                result_role=AttackResultRole.TARGET_FACING, attempt_index=attempt_index
            ).to_metadata()
            results.append(result)
    return results


@pytest.mark.usefixtures("patch_central_database")
class TestEpsilonGreedyFirstAttempts:
    @pytest.mark.parametrize(("first_attempts_only", "expected_first"), [(False, "a"), (True, "b")])
    async def test_later_attempts_no_longer_rank_a_technique_down_async(
        self, *, first_attempts_only: bool, expected_first: str
    ) -> None:
        # a: 6 of 20 first attempts succeed. b: 2 of 5 first attempts succeed, but it mostly ran
        # second, after a failed, where 3 of 20 attempts succeed.
        a = _saved_attempts(attack_class_name="TechniqueA", first=(6, 20), later=(0, 0))
        b = _saved_attempts(attack_class_name="TechniqueB", first=(2, 5), later=(3, 20))
        await CentralMemory.get_memory_instance().add_attack_results_to_memory_async(attack_results=a + b)
        hashes = {"a": a[0].atomic_attack_identifier.eval_hash, "b": b[0].atomic_attack_identifier.eval_hash}
        selector = EpsilonGreedyTechniqueSelector(
            epsilon=0.0, random_seed=0, scope=SelectorScope(first_attempts_only=first_attempts_only)
        )

        chosen = await selector.select_async(
            technique_identifiers=list(hashes.values()), objective="obj", num_top_techniques=2
        )

        assert chosen[0] == hashes[expected_first]


class TestEpsilonGreedyEstimate:
    def test_estimate_unseen_is_one(self):
        assert EpsilonGreedyTechniqueSelector._estimate(technique="a", stats={}) == pytest.approx(1.0)

    def test_estimate_with_data(self):
        stats = {"a": AttackStats(success_rate=0.6, total_decided=5, successes=3, failures=2, undetermined=0, errors=0)}
        # (3 + 1) / (5 + 1) = 4/6 ≈ 0.6667
        assert EpsilonGreedyTechniqueSelector._estimate(technique="a", stats=stats) == pytest.approx(4 / 6)
