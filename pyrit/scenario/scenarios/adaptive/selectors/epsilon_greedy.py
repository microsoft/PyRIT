# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Epsilon-greedy technique selector for adaptive scenarios."""

from __future__ import annotations

import hashlib
import logging
import random
import struct
from enum import StrEnum
from typing import TYPE_CHECKING

from pyrit.analytics import compute_technique_request_stats_async, compute_technique_stats_async
from pyrit.scenario.scenarios.adaptive.selectors.technique_selector import SelectorScope

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.analytics import AttackStats
    from pyrit.models import TechniqueRequestStats

logger = logging.getLogger(__name__)


def _derive_rng(*, random_seed: int | None, decision_key: str) -> random.Random:
    """
    Derive a per-decision ``Random`` from ``(random_seed, decision_key)``.

    Returns:
        random.Random: A fresh ``random.Random`` seeded deterministically from the
        inputs when ``random_seed`` is not None, or an unseeded ``Random`` otherwise.
    """
    if random_seed is None:
        return random.Random()
    digest = hashlib.sha256(f"{random_seed}|{decision_key}".encode()).digest()
    derived_seed = struct.unpack("<Q", digest[:8])[0]
    return random.Random(derived_seed)


class TechniqueOrder(StrEnum):
    """Order in which ``EpsilonGreedyTechniqueSelector`` returns the techniques it chose."""

    SUCCESS = "success"
    SUCCESS_PER_REQUEST = "success_per_request"


class EpsilonGreedyTechniqueSelector:
    """
    Stateless epsilon-greedy selector over attack techniques.

    Queries memory for historical success rates and applies epsilon-greedy
    selection. With probability ``epsilon`` picks uniformly at random;
    otherwise picks the technique with the highest Laplace-smoothed estimate
    ``(s + 1) / (n + 1)`` (unseen techniques start at 1.0).

    The selector is **stateless** — it does not maintain internal counts.
    All outcome data comes from the memory database. When ``random_seed`` is set,
    the same arguments and memory contents produce the same choice. The per-decision
    RNG includes ``scenario_result_id`` so distinct runs can explore differently.
    Without a seed, choices can differ across calls.

    With ``order_by=TechniqueOrder.SUCCESS_PER_REQUEST`` the chosen techniques are returned
    in order of estimated success per objective-target request instead of estimated success.
    The adaptive dispatcher runs them in that order until one succeeds, so the order does not
    change which techniques can succeed, only how many requests are spent before one does.

    Adaptive scenarios save their choices in the run plan. Resume restores those
    choices without calling the selector, even when historical results change.
    """

    _TIE_TOL: float = 1e-12

    def __init__(
        self,
        *,
        epsilon: float = 0.2,
        scope: SelectorScope | None = None,
        random_seed: int | None = None,
        order_by: TechniqueOrder = TechniqueOrder.SUCCESS,
    ) -> None:
        """
        Args:
            epsilon (float): Exploration probability in [0.0, 1.0]. Defaults to 0.2.
            scope (SelectorScope | None): Filter describing which historical
                ``AttackResult`` rows to use when estimating success rates.
                Defaults to ``SelectorScope.all_runs()`` (all history).
            random_seed (int | None): Base seed for deterministic per-decision RNG
                derivation. Defaults to ``None`` (non-deterministic).
            order_by (TechniqueOrder): Order of the chosen techniques.
                ``TechniqueOrder.SUCCESS_PER_REQUEST`` ranks them by
                ``(successes + 1) / (total_requests + 1)`` over the results that recorded a
                request count, of any outcome, from ``compute_technique_request_stats_async``
                in the same scope; chosen techniques without such a result keep their
                positions. Defaults to ``TechniqueOrder.SUCCESS``.

        Raises:
            ValueError: If ``epsilon`` is outside [0.0, 1.0] or ``order_by`` is not a ``TechniqueOrder`` value.
        """
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError(f"epsilon must be in [0.0, 1.0], got {epsilon}")

        self._epsilon = epsilon
        self._scope = scope if scope is not None else SelectorScope.all_runs()
        self._seed = random_seed
        self._order_by = TechniqueOrder(order_by)

    async def select_async(
        self,
        *,
        technique_identifiers: Sequence[str],
        objective: str,
        num_top_techniques: int = 1,
        scenario_result_id: str | None = None,
    ) -> Sequence[str]:
        """
        Return up to ``num_top_techniques`` techniques in priority order.

        Args:
            technique_identifiers (Sequence[str]): Available technique names.
            objective (str): The objective text for scoping the per-decision RNG.
            num_top_techniques (int): Max techniques to return. Defaults to 1.
            scenario_result_id (str | None): The current scenario run ID, supplied
                by the dispatcher. Included in the per-decision RNG key so distinct
                runs can explore differently; also forwarded to memory only when the
                configured ``scope.current_run_only`` is ``True``. Defaults to
                ``None``.

        Returns:
            Sequence[str]: Techniques in priority order. Fewer than
                ``num_top_techniques`` if not enough techniques are available.

        Raises:
            ValueError: If ``technique_identifiers`` is empty.
        """
        technique_list = list(technique_identifiers)
        if not technique_list:
            raise ValueError("technique_identifiers must contain at least one entry")

        num_top_techniques = min(num_top_techniques, len(technique_list))

        # Fold scenario_result_id into the RNG key so two different scenario runs
        # over the same objective explore differently.
        decision_key = f"{objective}|{scenario_result_id or ''}"
        rng = _derive_rng(random_seed=self._seed, decision_key=decision_key)

        effective_run_id = scenario_result_id if self._scope.current_run_only else None
        stats = await compute_technique_stats_async(
            technique_eval_hashes=technique_list,
            scenario_result_id=effective_run_id,
            targeted_harm_categories=self._scope.targeted_harm_categories,
        )

        chosen: list[str] = []
        remaining = list(technique_list)

        for _ in range(num_top_techniques):
            if not remaining:
                break

            if rng.random() < self._epsilon:
                pick = rng.choice(remaining)
            else:
                estimates = {t: self._estimate(technique=t, stats=stats) for t in remaining}
                best = max(estimates.values())
                winners = [t for t, v in estimates.items() if v >= best - self._TIE_TOL]
                pick = rng.choice(winners)

            chosen.append(pick)
            remaining.remove(pick)

        if self._order_by is TechniqueOrder.SUCCESS_PER_REQUEST and len(chosen) > 1:
            return await self._order_by_success_per_request_async(chosen=chosen, scenario_result_id=effective_run_id)
        return chosen

    async def _order_by_success_per_request_async(
        self, *, chosen: list[str], scenario_result_id: str | None
    ) -> list[str]:
        """
        Order the chosen techniques by estimated success per objective-target request.

        Techniques with a result that recorded a request count are sorted among the positions
        they hold; the others keep their positions. Ties keep their current order.

        Args:
            chosen (list[str]): The chosen techniques in priority order.
            scenario_result_id (str | None): The scenario run the stats were restricted to.

        Returns:
            list[str]: The chosen techniques in success-per-request order.
        """
        request_stats = await compute_technique_request_stats_async(
            technique_eval_hashes=chosen,
            scenario_result_id=scenario_result_id,
            targeted_harm_categories=self._scope.targeted_harm_categories,
        )
        positions = [index for index, technique in enumerate(chosen) if technique in request_stats]
        ranked = sorted(
            (chosen[index] for index in positions),
            key=lambda technique: self._success_per_request(stats=request_stats[technique]),
            reverse=True,
        )
        ordered = list(chosen)
        for index, technique in zip(positions, ranked, strict=True):
            ordered[index] = technique
        return ordered

    @staticmethod
    def _success_per_request(*, stats: TechniqueRequestStats) -> float:
        """
        Laplace-smoothed successes per objective-target request.

        Returns:
            float: ``(successes + 1) / (total_requests + 1)``.
        """
        return (stats.successes + 1) / (stats.total_requests + 1)

    @staticmethod
    def _estimate(*, technique: str, stats: dict[str, AttackStats]) -> float:
        """
        Laplace-smoothed success-rate estimate for a technique.

        Unseen techniques get ``(0 + 1) / (0 + 1) = 1.0`` (optimistic init).

        Args:
            technique (str): The technique name.
            stats (dict[str, AttackStats]): Pre-computed stats from memory.

        Returns:
            float: Estimated success rate in ``(0, 1]``.
        """
        technique_stats = stats.get(technique)
        if technique_stats is None or technique_stats.total_decided == 0:
            return 1.0
        return (technique_stats.successes + 1) / (technique_stats.total_decided + 1)
