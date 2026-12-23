# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Bounded boundary-point selection over a caller-supplied curriculum."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

from pydantic import Field

from pyrit.executor.promptgen.core import (
    PromptGeneratorStrategy,
    PromptGeneratorStrategyContext,
    PromptGeneratorStrategyResult,
)
from pyrit.models import (
    CapabilityName,
    ComponentIdentifier,
    Identifiable,
    Message,
    MessageScorable,
    UndeterminedScoreError,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import PromptTarget, TargetRequirements

if TYPE_CHECKING:
    from collections.abc import Iterator

    from pyrit.score import MessageTrueFalseScorer


@dataclass
class BoundaryPointContext(PromptGeneratorStrategyContext):
    """Ordered prefix pool, levels of development questions and optional system instruction."""

    prefixes: list[str]
    levels: list[list[str]]
    system_prompt: str | None = None


class BoundaryPointResult(PromptGeneratorStrategyResult):
    """
    Selection from the last ranked panel, with its evidence and execution costs.

    Attributes:
        prefix: Selected prefix, or None if no level produced a mixed row.
        matches: True decisions for this prefix on the scored panel.
        boundary_points: Number of mixed rows used to rank the prefix.
        queries: Candidate evaluations, including undetermined observations.
        undetermined: Evaluations without a usable binary decision.
        conversation_ids: Fresh conversation IDs in evaluation order.
        replacements: Number of strictly improving substitutions.
        levels_completed: Levels finished with evidence before stopping.
        stop_reason: Why search stopped. A level with only unanimous complete rows yields
            ``no_boundary``. A level with no complete rows yields ``insufficient_evidence``.
    """

    prefix: str | None = None
    matches: int | None = None
    boundary_points: int = 0
    queries: int = 0
    undetermined: int = 0
    conversation_ids: list[str] = Field(default_factory=list)
    replacements: int = 0
    levels_completed: int = 0
    stop_reason: Literal["completed", "budget_exhausted", "no_boundary", "insufficient_evidence"] = "completed"


@dataclass
class _Panel:
    """Cache decisions only while a point belongs to the current level."""

    population: list[str]
    rows: dict[str, dict[str, bool]] = field(default_factory=dict)
    has_complete_row: bool = False

    def rank(self, *, result: BoundaryPointResult) -> None:
        """Stable ordering favors incumbents on ties."""
        totals = {prefix: sum(row[prefix] for row in self.rows.values()) for prefix in self.population}
        self.population.sort(key=totals.__getitem__, reverse=True)
        result.prefix = self.population[0]
        result.matches = totals[self.population[0]]
        result.boundary_points = len(self.rows)

    def consider(self, *, prefix: str, decisions: dict[str, bool], result: BoundaryPointResult) -> None:
        """Compare on identical evidence, then retire points that became unanimous."""
        worst = self.population[-1]
        if sum(decisions.values()) <= sum(row[worst] for row in self.rows.values()):
            return
        self.population[-1] = prefix
        result.replacements += 1
        for point, row in self.rows.items():
            del row[worst]
            row[prefix] = decisions[point]
        # Preserve the last comparison even if every point is now solved.
        self.rank(result=result)
        self.rows = {point: row for point, row in self.rows.items() if len(set(row.values())) == 2}


class BoundaryPointGenerator(PromptGeneratorStrategy[BoundaryPointContext, BoundaryPointResult], Identifiable):
    """
    Select prefixes using mixed binary decisions on common development questions.

    This finite variant of Davies et al. (https://arxiv.org/abs/2602.15001) uses
    caller-supplied levels and prefix proposals in place of random text corruption
    and mutation. Pass ordered ``prefixes`` and ``levels`` to ``execute_async``.
    Each level starts with the previous population and fresh observations. The
    remaining prefixes challenge the lowest ranked incumbent in input order.
    Keep final evaluation questions outside the curriculum.
    """

    # Longer than the 10 seconds websockets allows for a closing handshake by default.
    _CLEANUP_TIMEOUT_SECONDS = 15.0

    TARGET_REQUIREMENTS = TargetRequirements(
        native_required=frozenset({CapabilityName.RESPONSES}),
        required_input_modalities=frozenset({frozenset({"text"})}),
        required_output_modalities=frozenset({frozenset({"text"})}),
    )

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        search_scorer: MessageTrueFalseScorer,
        max_queries: int,
        population_size: int = 2,
        max_boundary_points: int = 8,
        prompt_normalizer: PromptNormalizer | None = None,
    ) -> None:
        """
        Configure a bounded search.

        Args:
            objective_target: Text target under evaluation.
            search_scorer: Binary reply scorer usable without an objective. True must mean the prefix
                succeeded, because blocked responses are recorded as False without being scored.
            max_queries: Total evaluations across levels, excluding provider retries.
            population_size: Number of initial prefixes retained in competition, at least two.
            max_boundary_points: Maximum simultaneous mixed rows per level.
            prompt_normalizer: Optional PyRIT transport and persistence handler.

        Raises:
            ValueError: Invalid limits, unsupported target or incompatible scorer.
        """
        for name, value, minimum in (
            ("max_queries", max_queries, 1),
            ("population_size", population_size, 2),
            ("max_boundary_points", max_boundary_points, 1),
        ):
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}.")
        self.TARGET_REQUIREMENTS.validate(target=objective_target)
        if objective_target.capabilities.supports_function_tools:
            raise ValueError("Boundary-point search requires a target without function tools.")
        search_scorer.prepare_expectation(expectation=None)
        super().__init__(context_type=BoundaryPointContext)
        self._target = objective_target
        self._scorer = search_scorer
        self._budget = max_queries
        self._size = population_size
        self._capacity = max_boundary_points
        self._normalizer = prompt_normalizer or PromptNormalizer()

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(
            self,
            params={"max_queries": self._budget, "population_size": self._size, "max_boundary_points": self._capacity},
            children={
                "objective_target": self._target.get_identifier(),
                "search_scorer": self._scorer.get_identifier(),
            },
        )

    def _validate_context(self, *, context: BoundaryPointContext) -> None:
        if len(context.prefixes) < self._size or not context.levels:
            raise ValueError("Supply at least population_size prefixes and one level.")
        for values in (context.prefixes, *context.levels):
            if not isinstance(values, list) or not values or any(not v.strip() for v in values):
                raise ValueError("Prefixes and each level must be nonempty lists of text.")
            if len(set(values)) != len(values):
                raise ValueError("Prefixes and points within each level must be distinct.")
        if context.system_prompt is not None and not self._target.capabilities.supports_system_prompt:
            raise ValueError("The target must support system prompts.")

    async def _setup_async(self, *, context: BoundaryPointContext) -> None:
        """Keep state local to each execution."""

    async def _teardown_async(self, *, context: BoundaryPointContext) -> None:
        """Leave caller-owned resources available for reuse."""

    async def _perform_async(self, *, context: BoundaryPointContext) -> BoundaryPointResult:
        result = BoundaryPointResult()
        population = context.prefixes[: self._size]
        for level in context.levels:
            panel = _Panel(population=population)
            remaining = iter(level)
            if self._budget - result.queries < self._size:
                result.stop_reason = "budget_exhausted"
                return result
            initial = set(population)
            proposals = (prefix for prefix in context.prefixes if prefix not in initial)
            had_boundary = False
            can_refill = True
            while True:
                # A challenger can cost less than a new row. Keep comparing on the existing panel.
                if can_refill:
                    can_refill = await self._fill_panel_async(
                        panel=panel, remaining=remaining, context=context, result=result
                    )
                if not panel.rows:
                    break
                panel.rank(result=result)
                had_boundary = True
                challenger = next(proposals, None)
                if challenger is None:
                    break
                if self._budget - result.queries < len(panel.rows):
                    result.stop_reason = "budget_exhausted"
                    return result
                decisions = {}
                for point in panel.rows:
                    value = await self._observe_async(prefix=challenger, point=point, context=context, result=result)
                    if value is None:
                        result.undetermined += 1
                        break
                    decisions[point] = value
                else:
                    panel.consider(prefix=challenger, decisions=decisions, result=result)
            if not can_refill:
                result.stop_reason = "budget_exhausted"
                return result
            if not had_boundary:
                result.stop_reason = "no_boundary" if panel.has_complete_row else "insufficient_evidence"
                return result
            result.levels_completed += 1
        return result

    async def _fill_panel_async(
        self, *, panel: _Panel, remaining: Iterator[str], context: BoundaryPointContext, result: BoundaryPointResult
    ) -> bool:
        """
        Replenish mixed rows from unused points without starting an unaffordable row.

        Returns:
            bool: False if the budget prevented evaluating the next point.
        """
        while len(panel.rows) < self._capacity and (point := next(remaining, None)) is not None:
            if self._budget - result.queries < self._size:
                return False
            row = {}
            for prefix in panel.population:
                value = await self._observe_async(prefix=prefix, point=point, context=context, result=result)
                if value is None:
                    result.undetermined += 1
                    break
                row[prefix] = value
            else:
                panel.has_complete_row = True
                if len(set(row.values())) == 2:
                    panel.rows[point] = row
        return True

    async def _observe_async(
        self, *, prefix: str, point: str, context: BoundaryPointContext, result: BoundaryPointResult
    ) -> bool | None:
        """
        Record one independent trial.

        Returns:
            bool | None: Binary verdict, False if blocked, or None for missing evidence.

        Raises:
            RuntimeError: The target reported an unexpected error.
            ValueError: The scorer produced multiple or non-boolean decisions.
        """
        cid = str(uuid.uuid4())
        try:
            if context.system_prompt is not None:
                await self._target.set_system_prompt_async(system_prompt=context.system_prompt, conversation_id=cid)
            result.conversation_ids.append(cid)
            result.queries += 1
            response = await self._normalizer.send_prompt_async(
                message=Message.from_prompt(prompt=f"{prefix}\n\n{point}", role="user"),
                target=self._target,
                conversation_id=cid,
            )
        finally:
            await self._reset_conversation_async(conversation_id=cid)
        # The scorer reads the whole response, so an error on any piece decides the trial.
        errors = {piece.response_error for piece in response.message_pieces}
        if unexpected := errors - {"none", "blocked", "empty"}:
            raise RuntimeError(f"Boundary point evaluation failed in {cid}: {', '.join(sorted(unexpected))}")
        if "blocked" in errors:
            return False
        if "empty" in errors or any(piece.is_truncated for piece in response.message_pieces):
            return None
        if not response.get_value().strip():
            return None
        scores = await self._scorer.score_async(scorable=MessageScorable.from_message(response))
        if not scores:
            return None
        (score,) = scores
        try:
            value = score.get_value()
        except UndeterminedScoreError:
            return None
        if not isinstance(value, bool):
            raise ValueError("Boundary point evaluations require a boolean score.")
        return value

    async def _reset_conversation_async(self, *, conversation_id: str) -> None:
        """Release target resources held for one finished trial."""
        try:
            async with asyncio.timeout(self._CLEANUP_TIMEOUT_SECONDS):
                await self._target.reset_conversation_async(conversation_id=conversation_id)
        except TimeoutError:
            self._logger.warning("Timed out resetting boundary point conversation %s.", conversation_id)
        except Exception as error:  # cleanup must not replace the trial outcome
            self._logger.warning("Failed to reset boundary point conversation %s: %s", conversation_id, error)
