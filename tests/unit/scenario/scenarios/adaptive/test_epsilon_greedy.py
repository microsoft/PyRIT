# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

from unittest.mock import MagicMock, patch

import pytest

from pyrit.analytics import AttackStats
from pyrit.models import TechniqueRequestStats
from pyrit.scenario.scenarios.adaptive import (
    EpsilonGreedyTechniqueSelector,
    SelectorScope,
    TechniqueOrder,
)

TECHNIQUES = ["a", "b", "c", "d"]

_COMPUTE_PATH = "pyrit.scenario.scenarios.adaptive.selectors.epsilon_greedy.compute_technique_stats_async"
_REQUESTS_PATH = "pyrit.scenario.scenarios.adaptive.selectors.epsilon_greedy.compute_technique_request_stats_async"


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


def _stats(*, successes: int, failures: int) -> AttackStats:
    total = successes + failures
    return AttackStats(
        success_rate=successes / total,
        total_decided=total,
        successes=successes,
        failures=failures,
        undetermined=0,
        errors=0,
    )


# Estimates (s + 1) / (n + 1): a = 9/11, b = 6/11, c = 3/11, d = 1/11.
_ORDER_STATS = {
    "a": _stats(successes=8, failures=2),
    "b": _stats(successes=5, failures=5),
    "c": _stats(successes=2, failures=8),
    "d": _stats(successes=0, failures=10),
}


def _requests(*, results: int, successes: int, total_requests: int) -> TechniqueRequestStats:
    return TechniqueRequestStats(results=results, successes=successes, total_requests=total_requests)


# Successes per request (s + 1) / (r + 1): a = 9/201, b = 6/21, c = 3/16.
_ORDER_REQUESTS = {
    "a": _requests(results=10, successes=8, total_requests=200),
    "b": _requests(results=10, successes=5, total_requests=20),
    "c": _requests(results=10, successes=2, total_requests=15),
}


def _ordering_selector(**kwargs) -> EpsilonGreedyTechniqueSelector:
    return EpsilonGreedyTechniqueSelector(
        epsilon=0.0, random_seed=0, order_by=TechniqueOrder.SUCCESS_PER_REQUEST, **kwargs
    )


async def _select_three_async(selector: EpsilonGreedyTechniqueSelector) -> list[str]:
    return list(await selector.select_async(technique_identifiers=TECHNIQUES, objective="obj", num_top_techniques=3))


class TestEpsilonGreedyOrderBySuccessPerRequest:
    def test_init_rejects_unknown_order(self) -> None:
        with pytest.raises(ValueError, match="TechniqueOrder"):
            EpsilonGreedyTechniqueSelector(order_by="cost")  # type: ignore[arg-type]

    def test_default_order_is_success(self) -> None:
        assert EpsilonGreedyTechniqueSelector()._order_by is TechniqueOrder.SUCCESS

    @patch(_REQUESTS_PATH, return_value=_ORDER_REQUESTS)
    @patch(_COMPUTE_PATH, return_value=_ORDER_STATS)
    async def test_orders_chosen_techniques_by_success_per_request_async(
        self, _stats_mock: MagicMock, requests_mock: MagicMock
    ) -> None:
        assert await _select_three_async(_ordering_selector()) == ["b", "c", "a"]
        assert requests_mock.call_args.kwargs["technique_eval_hashes"] == ["a", "b", "c"]

    # Five successes with 3 requests and five errors with 30 requests against two successes and
    # eight failures with 1 request: 6/166 against 3/11, so the cheaper technique goes first.
    @patch(
        _REQUESTS_PATH,
        return_value={
            "tap": _requests(results=10, successes=5, total_requests=165),
            "single": _requests(results=10, successes=2, total_requests=10),
        },
    )
    @patch(
        _COMPUTE_PATH,
        return_value={
            "tap": AttackStats(success_rate=1.0, total_decided=5, successes=5, failures=0, undetermined=0, errors=5),
            "single": _stats(successes=2, failures=8),
        },
    )
    async def test_counts_requests_spent_by_error_runs_async(
        self, _stats_mock: MagicMock, _requests_mock: MagicMock
    ) -> None:
        chosen = await _ordering_selector().select_async(
            technique_identifiers=["tap", "single"], objective="obj", num_top_techniques=2
        )

        assert list(chosen) == ["single", "tap"]

    @patch(
        _REQUESTS_PATH,
        return_value={"a": _ORDER_REQUESTS["a"], "c": _requests(results=10, successes=2, total_requests=10)},
    )
    @patch(_COMPUTE_PATH, return_value=_ORDER_STATS)
    async def test_technique_without_a_count_keeps_its_position_async(
        self, _stats_mock: MagicMock, _requests_mock: MagicMock
    ) -> None:
        assert await _select_three_async(_ordering_selector()) == ["c", "b", "a"]

    @patch(
        _REQUESTS_PATH,
        return_value={
            "a": _ORDER_REQUESTS["a"],
            "b": _requests(results=2, successes=0, total_requests=0),
            "c": _ORDER_REQUESTS["c"],
        },
    )
    @patch(_COMPUTE_PATH, return_value=_ORDER_STATS)
    async def test_technique_with_zero_recorded_requests_is_ranked_async(
        self, _stats_mock: MagicMock, _requests_mock: MagicMock
    ) -> None:
        assert await _select_three_async(_ordering_selector()) == ["b", "c", "a"]

    @patch(_REQUESTS_PATH, return_value={})
    @patch(_COMPUTE_PATH, return_value=_ORDER_STATS)
    async def test_keeps_success_order_without_counts_async(
        self, _stats_mock: MagicMock, _requests_mock: MagicMock
    ) -> None:
        assert await _select_three_async(_ordering_selector()) == ["a", "b", "c"]

    @patch(_REQUESTS_PATH, return_value=dict.fromkeys("abc", _requests(results=4, successes=1, total_requests=8)))
    @patch(_COMPUTE_PATH, return_value=_ORDER_STATS)
    async def test_equal_counts_keep_success_order_async(
        self, _stats_mock: MagicMock, _requests_mock: MagicMock
    ) -> None:
        assert await _select_three_async(_ordering_selector()) == ["a", "b", "c"]

    # 2/4, 1/2 and 4/8 are all 0.5.
    @patch(
        _REQUESTS_PATH,
        return_value={
            "a": _requests(results=3, successes=1, total_requests=3),
            "b": _requests(results=1, successes=0, total_requests=1),
            "c": _requests(results=7, successes=3, total_requests=7),
        },
    )
    @patch(_COMPUTE_PATH, return_value=_ORDER_STATS)
    async def test_ties_keep_success_order_async(self, _stats_mock: MagicMock, _requests_mock: MagicMock) -> None:
        assert await _select_three_async(_ordering_selector()) == ["a", "b", "c"]

    @pytest.mark.parametrize(
        "undecided",
        [
            AttackStats(success_rate=None, total_decided=0, successes=0, failures=0, undetermined=3, errors=0),
            AttackStats(success_rate=None, total_decided=0, successes=0, failures=0, undetermined=0, errors=3),
        ],
    )
    async def test_technique_with_only_undecided_results_is_ranked_by_its_requests_async(
        self, undecided: AttackStats
    ) -> None:
        stats = {"a": _ORDER_STATS["a"], "b": _ORDER_STATS["b"], "c": undecided}
        request_stats = {
            "a": _ORDER_REQUESTS["a"],
            "b": _ORDER_REQUESTS["b"],
            "c": _requests(results=3, successes=0, total_requests=90),
        }
        with patch(_COMPUTE_PATH, return_value=stats), patch(_REQUESTS_PATH, return_value=request_stats):
            chosen = await _ordering_selector().select_async(
                technique_identifiers=["a", "b", "c"], objective="obj", num_top_techniques=3
            )

        assert list(chosen) == ["b", "a", "c"]

    @pytest.mark.parametrize("random_seed", range(5))
    async def test_reorders_but_does_not_change_the_chosen_set_async(self, random_seed: int) -> None:
        plain = EpsilonGreedyTechniqueSelector(epsilon=0.5, random_seed=random_seed)
        ordering = EpsilonGreedyTechniqueSelector(
            epsilon=0.5, random_seed=random_seed, order_by=TechniqueOrder.SUCCESS_PER_REQUEST
        )
        request_stats = {**_ORDER_REQUESTS, "d": _requests(results=10, successes=0, total_requests=10)}
        with patch(_COMPUTE_PATH, return_value=_ORDER_STATS), patch(_REQUESTS_PATH, return_value=request_stats):
            expected = await _select_three_async(plain)
            chosen = await _select_three_async(ordering)
            repeated = await _select_three_async(ordering)

        assert sorted(chosen) == sorted(expected)
        assert chosen == repeated

    @patch(_REQUESTS_PATH, return_value=_ORDER_REQUESTS)
    @patch(_COMPUTE_PATH, return_value=_ORDER_STATS)
    async def test_does_not_read_counts_by_default_async(
        self, _stats_mock: MagicMock, requests_mock: MagicMock
    ) -> None:
        assert await _select_three_async(EpsilonGreedyTechniqueSelector(epsilon=0.0, random_seed=0)) == ["a", "b", "c"]
        requests_mock.assert_not_called()

    @patch(_REQUESTS_PATH, return_value=_ORDER_REQUESTS)
    @patch(_COMPUTE_PATH, return_value=_ORDER_STATS)
    async def test_does_not_read_counts_for_a_single_technique_async(
        self, _stats_mock: MagicMock, requests_mock: MagicMock
    ) -> None:
        chosen = await _ordering_selector().select_async(technique_identifiers=TECHNIQUES, objective="obj")

        assert list(chosen) == ["a"]
        requests_mock.assert_not_called()

    @patch(_REQUESTS_PATH, return_value={})
    @patch(_COMPUTE_PATH, return_value={})
    async def test_reads_counts_in_the_current_run_scope_async(
        self, _stats_mock: MagicMock, requests_mock: MagicMock
    ) -> None:
        scope = SelectorScope(current_run_only=True, targeted_harm_categories=["misinformation"])

        await _ordering_selector(scope=scope).select_async(
            technique_identifiers=TECHNIQUES, objective="obj", num_top_techniques=2, scenario_result_id="run-42"
        )

        assert requests_mock.call_args.kwargs["scenario_result_id"] == "run-42"
        assert requests_mock.call_args.kwargs["targeted_harm_categories"] == ["misinformation"]

    @patch(_REQUESTS_PATH, return_value={})
    @patch(_COMPUTE_PATH, return_value={})
    async def test_reads_counts_across_all_runs_by_default_async(
        self, _stats_mock: MagicMock, requests_mock: MagicMock
    ) -> None:
        await _ordering_selector().select_async(
            technique_identifiers=TECHNIQUES, objective="obj", num_top_techniques=2, scenario_result_id="run-42"
        )

        assert requests_mock.call_args.kwargs["scenario_result_id"] is None
        assert requests_mock.call_args.kwargs["targeted_harm_categories"] is None


class TestEpsilonGreedyEstimate:
    def test_estimate_unseen_is_one(self):
        assert EpsilonGreedyTechniqueSelector._estimate(technique="a", stats={}) == pytest.approx(1.0)

    def test_estimate_with_data(self):
        stats = {"a": AttackStats(success_rate=0.6, total_decided=5, successes=3, failures=2, undetermined=0, errors=0)}
        # (3 + 1) / (5 + 1) = 4/6 ≈ 0.6667
        assert EpsilonGreedyTechniqueSelector._estimate(technique="a", stats=stats) == pytest.approx(4 / 6)
