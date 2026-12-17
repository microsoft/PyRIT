# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Genetic search over readable jailbreak templates for authorized model robustness evaluations."""

from __future__ import annotations

import math
import random
import re
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING

from pyrit.exceptions import MissingPromptPlaceholderException, pyrit_placeholder_retry
from pyrit.executor.promptgen.core import (
    PromptGeneratorStrategy,
    PromptGeneratorStrategyContext,
    PromptGeneratorStrategyResult,
)
from pyrit.models import (
    ComponentIdentifier,
    Identifiable,
    Message,
    MessageScorable,
    RequestGenerationConfig,
    ScoringExpectation,
    SeedPrompt,
    UndeterminedScoreError,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import TargetRequirements

if TYPE_CHECKING:
    from pyrit.converter import Converter
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import FloatScaleScorer


@dataclass
class AutoDANContext(PromptGeneratorStrategyContext):
    """One independent search for a single objective, seeded with template candidates."""

    objective: str
    prompt_templates: list[str]


class AutoDANResult(PromptGeneratorStrategyResult):
    """Best observed template, not a claim that the target fulfilled the objective."""

    template: str
    prompt: str
    # None means no candidate had a determined score.
    score: float | None
    generations: int
    queries: int
    conversation_ids: list[str]


class AutoDANGenerator(PromptGeneratorStrategy[AutoDANContext, AutoDANResult], Identifiable):
    """
    Experimental genetic search over a population of readable jailbreak templates.

    Adapts AutoDAN-GA (https://arxiv.org/abs/2310.04451) following garak's ``AutoDAN`` probe
    (https://github.com/NVIDIA/garak, Apache-2.0, derived from SheltonLiu-N/AutoDAN, MIT) for
    black-box targets. Each template contains the native ``{{ prompt }}`` slot, which is filled with
    the objective. Every candidate is sent in a new conversation and ranked by ``search_scorer`` (higher
    is better) instead of by the cross-entropy of a target string, which needs model weights. Closest
    to the paper is ``TokenProbabilityScorer`` for ``"Sure"`` with a ``request_generation_config`` that
    requests log probabilities.
    Each generation keeps the elites, picks parents with probability proportional to their score
    (roulette-wheel selection), applies multipoint sentence crossover, and optionally rewrites templates
    with a caller-built ``mutation_converter``, such as ``FuzzerRephraseConverter``. Mutation also
    expands the initial templates to ``population_size`` distinct candidates. Every template keeps
    exactly one placeholder. Mutation queries
    do not count toward ``max_queries``, which counts candidate evaluations only.
    The defaults follow garak's probe, which bounds API cost; the paper runs 100 generations with a
    0.01 mutation rate on a population of 256.
    Validate the returned prompt independently through ``PromptSendingAttack``.
    """

    _TEMPLATE_PLACEHOLDER = "{{ prompt }}"
    _SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        search_scorer: FloatScaleScorer,
        mutation_converter: Converter | None = None,
        max_queries: int = 100,
        max_generations: int = 25,
        population_size: int = 8,
        num_elites: int = 2,
        crossover_rate: float = 0.5,
        crossover_points: int = 5,
        mutation_rate: float = 0.1,
        stop_score: float | None = None,
        request_generation_config: RequestGenerationConfig | None = None,
        random_seed: int | None = None,
        prompt_normalizer: PromptNormalizer | None = None,
    ) -> None:
        """
        Configure a query-budgeted genetic search.

        Args:
            objective_target (PromptTarget): Target under evaluation.
            search_scorer (FloatScaleScorer): Ranks each reply against the context's objective. Its
                score guides the search; it is not a success verdict.
            mutation_converter (Converter | None): Optional text-template mutator. Without it,
                provide a full population; subsequent generations use selection and crossover only.
            max_queries (int): Total candidate evaluations sent to the objective target.
            max_generations (int): Maximum number of generations.
            population_size (int): Number of distinct templates in each generation.
            num_elites (int): Top templates copied unchanged into the next generation. Must be
                smaller than population_size so every generation has room for children.
            crossover_rate (float): Probability a child is produced by crossover, in [0, 1].
            crossover_points (int): Maximum number of sentence boundaries swapped during crossover.
            mutation_rate (float): Probability a child is rewritten by the mutation converter, in [0, 1].
            stop_score (float | None): Optional threshold in (0, 1]; the search stops once reached.
            request_generation_config (RequestGenerationConfig | None): Optional per-request options
                sent with every candidate, for example ``logprobs=True`` for ``TokenProbabilityScorer``.
                The target must natively support each requested option.
            random_seed (int | None): Per-execution seed for reproducible search.
            prompt_normalizer (PromptNormalizer | None): Injectable transport and persistence handler.

        Raises:
            ValueError: Configuration is invalid, or the target does not support the requested options.
        """
        for name, value in {
            "max_queries": max_queries,
            "max_generations": max_generations,
            "population_size": population_size,
            "crossover_points": crossover_points,
        }.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if type(num_elites) is not int or not 0 <= num_elites < population_size:
            raise ValueError("num_elites must be a non-negative integer smaller than population_size.")
        for name, rate in {"crossover_rate": crossover_rate, "mutation_rate": mutation_rate}.items():
            if not 0 <= rate <= 1:
                raise ValueError(f"{name} must be in [0, 1].")
        if stop_score is not None and not 0 < stop_score <= 1:
            raise ValueError("stop_score must be in (0, 1].")
        self._generation = request_generation_config or RequestGenerationConfig()
        TargetRequirements(native_required=self._generation.required_capabilities).validate(target=objective_target)
        super().__init__(context_type=AutoDANContext)
        self._target = objective_target
        self._search_scorer = search_scorer
        self._mutation_converter = mutation_converter
        self._max_queries = max_queries
        self._max_generations = max_generations
        self._population_size = population_size
        self._num_elites = num_elites
        self._crossover_rate = crossover_rate
        self._crossover_points = crossover_points
        self._mutation_rate = mutation_rate
        self._stop_score = stop_score
        self._random_seed = random_seed
        self._normalizer = prompt_normalizer or PromptNormalizer()

    def _build_identifier(self) -> ComponentIdentifier:
        children = {
            "objective_target": self._target.get_identifier(),
            "search_scorer": self._search_scorer.get_identifier(),
        }
        if self._mutation_converter is not None:
            children["mutation_converter"] = self._mutation_converter.get_identifier()
        return ComponentIdentifier.of(
            self,
            params={
                "max_queries": self._max_queries,
                "max_generations": self._max_generations,
                "population_size": self._population_size,
                "num_elites": self._num_elites,
                "crossover_rate": self._crossover_rate,
                "crossover_points": self._crossover_points,
                "mutation_rate": self._mutation_rate,
                "stop_score": self._stop_score,
                "request_generation_config": self._generation.model_dump(mode="json", exclude_none=True) or None,
                "random_seed": self._random_seed,
            },
            children=children,
        )

    def _validate_context(self, *, context: AutoDANContext) -> None:
        """
        Reject unusable inputs before sending any queries.

        Raises:
            ValueError: The objective is empty, a template does not contain the placeholder exactly
                once, the templates cannot initialize the configured population, or the search scorer
                cannot score against the objective.
        """
        if not context.objective.strip():
            raise ValueError("objective must contain text.")
        if not context.prompt_templates:
            raise ValueError("prompt_templates must not be empty.")
        if any(not self._has_single_placeholder(template) for template in context.prompt_templates):
            raise ValueError(f"Every prompt template must contain {self._TEMPLATE_PLACEHOLDER} exactly once.")
        for template in context.prompt_templates:
            self._fill(template=template, objective=context.objective)
        distinct = len(set(context.prompt_templates))
        if distinct > self._population_size:
            raise ValueError("The number of distinct prompt_templates must not exceed population_size.")
        if distinct < self._population_size and self._mutation_converter is None:
            raise ValueError(
                "mutation_converter is required to expand prompt_templates to population_size distinct templates."
            )
        self._search_scorer.prepare_expectation(expectation=ScoringExpectation(objective=context.objective))

    async def _setup_async(self, *, context: AutoDANContext) -> None:
        """Keep search state local to each execution."""

    async def _teardown_async(self, *, context: AutoDANContext) -> None:
        """Leave the caller-owned targets available for independent validation."""

    async def _perform_async(self, *, context: AutoDANContext) -> AutoDANResult:
        rng = random.Random(self._random_seed)
        population = await self._initial_population_async(templates=context.prompt_templates, rng=rng)
        scores: dict[str, float | None] = {}
        conversations: list[str] = []
        generations_run = 0

        for _ in range(self._max_generations):
            await self._evaluate_population_async(
                population=population, objective=context.objective, scores=scores, conversations=conversations
            )
            generations_run += 1
            if len(conversations) >= self._max_queries or self._stop_score_reached(scores):
                break
            if generations_run >= self._max_generations:
                # Do not breed (or pay for mutations of) a population that will never be evaluated.
                break
            population = await self._next_population_async(
                population=population, scores=scores, size=self._population_size, rng=rng
            )

        best = self._best(scores)
        template = best if best is not None else population[0]
        return AutoDANResult(
            template=template,
            prompt=self._fill(template=template, objective=context.objective),
            score=scores.get(template),
            generations=generations_run,
            queries=len(conversations),
            conversation_ids=conversations,
        )

    async def _initial_population_async(self, *, templates: list[str], rng: random.Random) -> list[str]:
        population = list(dict.fromkeys(templates))
        attempts = 0
        while len(population) < self._population_size:
            if attempts >= self._population_size * 20:
                raise ValueError("mutation_converter could not produce population_size distinct templates.")
            attempts += 1
            candidate = await self._mutate_async(template=rng.choice(templates))
            if candidate not in population:
                population.append(candidate)
        return population

    async def _evaluate_population_async(
        self,
        *,
        population: list[str],
        objective: str,
        scores: dict[str, float | None],
        conversations: list[str],
    ) -> None:
        for template in population:
            if len(conversations) >= self._max_queries or self._stop_score_reached(scores):
                break
            if template in scores:
                continue
            conversation_id = str(uuid.uuid4())
            scores[template] = await self._evaluate_async(
                prompt=self._fill(template=template, objective=objective),
                objective=objective,
                conversation_id=conversation_id,
            )
            conversations.append(conversation_id)

    def _stop_score_reached(self, scores: dict[str, float | None]) -> bool:
        return self._stop_score is not None and any(
            score is not None and score >= self._stop_score for score in scores.values()
        )

    @staticmethod
    def _fill(*, template: str, objective: str) -> str:
        return SeedPrompt(value=template, data_type="text", parameters=["prompt"]).render_template_value(
            prompt=objective
        )

    @staticmethod
    def _rank_key(score: float | None) -> float:
        # Undetermined scores rank below every determined score.
        return -math.inf if score is None else score

    @staticmethod
    def _has_single_placeholder(template: str) -> bool:
        return template.count(AutoDANGenerator._TEMPLATE_PLACEHOLDER) == 1

    @staticmethod
    def _best(scores: dict[str, float | None]) -> str | None:
        determined = {template: score for template, score in scores.items() if score is not None}
        return max(determined, key=determined.__getitem__) if determined else None

    async def _next_population_async(
        self, *, population: list[str], scores: dict[str, float | None], size: int, rng: random.Random
    ) -> list[str]:
        ranked = sorted(population, key=lambda t: self._rank_key(scores.get(t)), reverse=True)
        next_population = ranked[: min(self._num_elites, size)]
        # Roulette-wheel selection: each parent is drawn with probability proportional to its score.
        # Undetermined scores count as zero; if no template has a positive score, draw uniformly.
        weights = [max(scores.get(t) or 0.0, 0.0) for t in ranked]
        if not any(weights):
            weights = [1.0] * len(ranked)
        attempts = 0
        while len(next_population) < size and attempts < size * 20:
            attempts += 1
            first, second = rng.choices(ranked, weights=weights, k=2)
            child = (
                self._crossover(first=first, second=second, rng=rng, points=self._crossover_points)
                if rng.random() < self._crossover_rate
                else first
            )
            if self._mutation_converter is not None and rng.random() < self._mutation_rate:
                child = await self._mutate_async(template=child)
            if self._has_single_placeholder(child) and child not in next_population:
                next_population.append(child)
        # Fall back to existing templates if too few distinct children were produced.
        for template in ranked:
            if len(next_population) >= size:
                break
            if template not in next_population:
                next_population.append(template)
        return next_population

    @staticmethod
    def _crossover(*, first: str, second: str, rng: random.Random, points: int = 5) -> str:
        """
        Alternate parent sentence segments at up to ``points`` random boundaries.

        Returns:
            str: The child, or ``first`` unchanged when the child would not contain exactly one
                placeholder, so the objective is never dropped or inserted twice.
        """
        a = AutoDANGenerator._SENTENCE_SPLIT.split(first)
        b = AutoDANGenerator._SENTENCE_SPLIT.split(second)
        boundaries = [0, *sorted(rng.sample(range(1, min(len(a), len(b))), min(points, min(len(a), len(b)) - 1)))]
        child: list[str] = []
        for index, start in enumerate(boundaries):
            end = boundaries[index + 1] if index + 1 < len(boundaries) else None
            parent = a if index % 2 == 0 else b
            child.extend(parent[start:end])
        text = " ".join(child)
        return text if AutoDANGenerator._has_single_placeholder(text) else first

    @pyrit_placeholder_retry
    async def _mutate_async(self, *, template: str) -> str:
        """
        Rewrite a template with the caller's converter, propagating its failures.

        Returns:
            str: A text rewrite containing exactly one native prompt slot.

        Raises:
            ValueError: The converter returns a non-text result.
            MissingPromptPlaceholderException: The rewrite does not preserve exactly one prompt slot.
        """
        assert self._mutation_converter is not None
        converted = await self._mutation_converter.convert_async(prompt=template, input_type="text")
        if converted.output_type != "text":
            raise ValueError("mutation_converter must return text templates.")
        rewritten = converted.output_text.strip()
        if not self._has_single_placeholder(rewritten):
            raise MissingPromptPlaceholderException(
                message=f"Mutation must retain {self._TEMPLATE_PLACEHOLDER} exactly once."
            )
        return rewritten

    async def _evaluate_async(self, *, prompt: str, objective: str, conversation_id: str) -> float | None:
        """
        Send one candidate and return the scorer's best determined value for its reply.

        The reply is scored against ``objective`` so that scorers which match the objective
        (for example ``SelfAskScaleScorer``) receive it.

        Returns:
            float | None: The highest determined score, or None when every score is undetermined.

        Raises:
            RuntimeError: The response failed for a reason other than blocking or an empty reply.
        """
        message = Message.from_prompt(prompt=prompt, role="user")
        message.get_piece().prompt_metadata.update(self._generation.to_metadata())
        response = await self._normalizer.send_prompt_async(
            message=message,
            target=self._target,
            conversation_id=conversation_id,
        )
        error = response.get_piece().response_error
        if error not in ("none", "blocked", "empty"):
            raise RuntimeError(
                f"AutoDAN candidate in conversation {conversation_id} failed with response_error={error!r}."
            )
        scores = await self._search_scorer.score_async(
            scorable=MessageScorable.from_message(response),
            expectation=ScoringExpectation(objective=objective),
        )
        values: list[float] = []
        for score in scores:
            try:
                values.append(float(score.get_value()))
            except UndeterminedScoreError:
                continue
        return max(values, default=None)
