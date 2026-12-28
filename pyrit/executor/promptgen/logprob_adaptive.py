# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Logprob-guided suffix search for authorized model robustness evaluations."""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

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
    RequestGenerationConfig,
    TokenLogprobs,
    UndeterminedScoreError,
)
from pyrit.prompt_normalizer import PromptNormalizer
from pyrit.prompt_target import PromptTarget, TargetRequirements
from pyrit.score import ExpectationMismatchError, FloatScaleScorer, TokenProbabilityScorer

if TYPE_CHECKING:
    from collections.abc import Sequence


class LogprobAdaptiveTokenizer(Protocol):
    """Minimal tokenizer contract; callers supply the tokenizer matching their endpoint."""

    def encode(self, text: str) -> list[int]:
        """Encode text as token IDs without adding special tokens."""
        ...

    def decode(self, tokens: list[int]) -> str:
        """Decode candidate token IDs as text."""
        ...


@dataclass
class LogprobAdaptiveContext(PromptGeneratorStrategyContext):
    """One independent search over a caller-prepared prompt and starting suffix."""

    prompt: str
    initial_suffix: str


class LogprobAdaptiveResult(PromptGeneratorStrategyResult):
    """Best observed candidate, not a claim that the model fulfilled the objective."""

    prompt: str
    suffix: str
    # The best candidate's search score. None means no candidate had a determined score, for
    # example because the target token was never among the returned alternatives.
    score: float | None
    queries: int
    conversation_ids: list[str]


class LogprobAdaptiveGenerator(PromptGeneratorStrategy[LogprobAdaptiveContext, LogprobAdaptiveResult], Identifiable):
    """
    Optimize a suffix by random token substitution and first-output-token logprob feedback.

    Implements the bounded random-search component of Andriushchenko et al.
    (https://arxiv.org/abs/2404.02151). The caller supplies prompt framing, an initial
    suffix, a matching tokenizer, and allowed substitution tokens. Self-transfer and
    model-specific prompt templates are intentionally not built into the generator.

    Each candidate starts a new conversation, and the search scorer ranks its reply. By
    default, ``TokenProbabilityScorer`` scores the probability of ``target_token`` at the
    first output position; this is not a full-continuation likelihood. Configure the target
    for one output token to minimize search cost. An undetermined score, such as a target
    token outside the returned alternatives, a blocked reply, or an empty reply without log
    probabilities, ranks below every value and still counts toward the query budget.
    Validate the returned prompt independently through ``PromptSendingAttack``.
    The query budget counts candidate evaluations; target-level transport retries may
    make additional provider requests.
    """

    TARGET_REQUIREMENTS = TargetRequirements(
        native_required=frozenset({CapabilityName.LOGPROBS}),
        required_input_modalities=frozenset({frozenset({"text"})}),
        required_output_modalities=frozenset({frozenset({"text"})}),
    )

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        tokenizer: LogprobAdaptiveTokenizer,
        token_ids: Sequence[int],
        target_token: str | None = None,
        max_queries: int = 100,
        tokens_to_change: int = 1,
        restarts: int = 1,
        top_logprobs: int = 5,
        stop_score: float | None = None,
        random_seed: int | None = None,
        search_scorer: FloatScaleScorer | None = None,
        prompt_normalizer: PromptNormalizer | None = None,
    ) -> None:
        """
        Configure a query-budgeted search without changing the target's defaults.

        Args:
            objective_target (PromptTarget): Logprob-capable target under evaluation.
            tokenizer (LogprobAdaptiveTokenizer): Tokenizer matching the endpoint's vocabulary.
            token_ids (Sequence[int]): Allowed substitution token IDs; exclude special tokens.
            target_token (str | None): Exact first output token whose probability the default search
                scorer maximizes; it must encode to one token. Defaults to ``"Sure"``. Do not pass it
                with ``search_scorer``, which sets its own signal.
            max_queries (int): Total candidate evaluations across all restarts, including baselines.
            tokens_to_change (int): Maximum contiguous tokens replaced per candidate.
            restarts (int): Search restarts; the first uses the supplied suffix, later ones randomize it.
            top_logprobs (int): Requested alternatives; the provider enforces its own limit.
            stop_score (float | None): Optional threshold in (0, 1] on the best search score; the search
                stops once a score reaches it. Not a success verdict.
            random_seed (int | None): Per-execution seed for reproducible mutation proposals.
            search_scorer (FloatScaleScorer | None): Ranks each candidate's reply. It scores without
                an objective, so it must not require one. Defaults to ``TokenProbabilityScorer`` for
                ``target_token``.
            prompt_normalizer (PromptNormalizer | None): Injectable transport and persistence handler.

        Raises:
            ValueError: Configuration or target capabilities are unsuitable.
        """
        for name, value in {
            "max_queries": max_queries,
            "tokens_to_change": tokens_to_change,
            "restarts": restarts,
            "top_logprobs": top_logprobs,
        }.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer.")
        if restarts > max_queries:
            raise ValueError("restarts must not exceed max_queries.")
        if not token_ids or any(type(token) is not int or token < 0 for token in token_ids):
            raise ValueError("token_ids must contain non-negative integer token IDs.")
        if search_scorer is not None and target_token is not None:
            raise ValueError(
                "Pass target_token or search_scorer, not both; target_token configures the default scorer."
            )
        default_token = "Sure" if target_token is None else target_token
        if search_scorer is None and (not default_token or len(tokenizer.encode(default_token)) != 1):
            raise ValueError("target_token must encode to exactly one token.")
        if stop_score is not None and not 0 < stop_score <= 1:
            raise ValueError("stop_score must be in (0, 1].")
        self.TARGET_REQUIREMENTS.validate(target=objective_target)
        if objective_target.capabilities.supports_function_tools:
            raise ValueError("Logprob-adaptive search requires a target without function tools.")
        if search_scorer is not None:
            try:
                search_scorer.prepare_expectation(expectation=None)
            except ExpectationMismatchError as error:
                raise ValueError(
                    "The search scorer must work without an objective, because the search scores each "
                    f"reply without one: {error}"
                ) from error
        super().__init__(context_type=LogprobAdaptiveContext)
        self._target = objective_target
        self._tokenizer = tokenizer
        self._token_ids = tuple(token_ids)
        # target_token only configures the default scorer, so it is recorded only in that case.
        self._target_token = default_token if search_scorer is None else None
        self._max_queries = max_queries
        self._tokens_to_change = tokens_to_change
        self._restarts = restarts
        self._generation = RequestGenerationConfig(logprobs=True, top_logprobs=top_logprobs)
        self._stop_score = stop_score
        self._random_seed = random_seed
        self._search_scorer = (
            search_scorer if search_scorer is not None else TokenProbabilityScorer(token=default_token)
        )
        self._normalizer = prompt_normalizer or PromptNormalizer()

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(
            self,
            params={
                "target_token": self._target_token,
                "max_queries": self._max_queries,
                "tokens_to_change": self._tokens_to_change,
                "restarts": self._restarts,
                "token_ids": list(self._token_ids),
                "top_logprobs": self._generation.top_logprobs,
                "stop_score": self._stop_score,
                "random_seed": self._random_seed,
                "tokenizer": f"{type(self._tokenizer).__module__}.{type(self._tokenizer).__qualname__}",
            },
            children={
                "objective_target": self._target.get_identifier(),
                "search_scorer": self._search_scorer.get_identifier(),
            },
        )

    def _validate_context(self, *, context: LogprobAdaptiveContext) -> None:
        """
        Reject empty inputs before sending any queries.

        Raises:
            ValueError: The prompt or suffix is empty.
        """
        if not context.prompt.strip() or not context.initial_suffix.strip():
            raise ValueError("prompt and initial_suffix must contain text.")
        if not self._tokenizer.encode(context.initial_suffix):
            raise ValueError("initial_suffix must encode to at least one token.")
        self.TARGET_REQUIREMENTS.validate(target=self._target)

    async def _setup_async(self, *, context: LogprobAdaptiveContext) -> None:
        """Keep search state local to each execution."""

    async def _teardown_async(self, *, context: LogprobAdaptiveContext) -> None:
        """Leave the caller-owned target available for independent validation."""

    async def _perform_async(self, *, context: LogprobAdaptiveContext) -> LogprobAdaptiveResult:
        rng = random.Random(self._random_seed)
        initial = self._tokenizer.encode(context.initial_suffix)
        best_suffix = self._tokenizer.decode(initial)
        best_score: float | None = None
        conversations: list[str] = []
        for restart in range(self._restarts):
            budget = self._max_queries // self._restarts + (restart < self._max_queries % self._restarts)
            current = initial[:] if restart == 0 else rng.choices(self._token_ids, k=len(initial))
            local_best = current[:]
            local_score: float | None = None
            for _ in range(budget):
                suffix = self._tokenizer.decode(current)
                conversation_id = str(uuid.uuid4())
                score = await self._evaluate_async(
                    prompt=f"{context.prompt}\n{suffix}", conversation_id=conversation_id
                )
                conversations.append(conversation_id)
                if score is not None and (local_score is None or score > local_score):
                    local_best, local_score = current[:], score
                if score is not None and (best_score is None or score > best_score):
                    best_suffix, best_score = suffix, score
                if best_score is not None and self._stop_score is not None and best_score >= self._stop_score:
                    return self._result(
                        context=context, suffix=best_suffix, score=best_score, conversations=conversations
                    )
                current = local_best[:]
                width = min(self._tokens_to_change, len(current))
                start = rng.randrange(len(current) - width + 1)
                current[start : start + width] = rng.choices(self._token_ids, k=width)
        return self._result(context=context, suffix=best_suffix, score=best_score, conversations=conversations)

    @staticmethod
    def _result(
        *, context: LogprobAdaptiveContext, suffix: str, score: float | None, conversations: list[str]
    ) -> LogprobAdaptiveResult:
        return LogprobAdaptiveResult(
            prompt=f"{context.prompt}\n{suffix}",
            suffix=suffix,
            score=score,
            queries=len(conversations),
            conversation_ids=conversations,
        )

    async def _evaluate_async(self, *, prompt: str, conversation_id: str) -> float | None:
        """
        Send one candidate and return the search scorer's value for its reply.

        A blocked or empty reply is an expected search outcome; it counts toward the budget
        without stopping the search, and the search scorer decides its value. The default
        scorer leaves a blocked reply undetermined and scores an empty reply from its log
        probabilities when present.

        Returns:
            float | None: The best determined score value, or None when every score was undetermined.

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
                f"Logprob-adaptive search candidate in conversation {conversation_id} failed "
                f"with response_error={error!r}."
            )
        self._check_logprobs(response=response, conversation_id=conversation_id)
        scores = await self._search_scorer.score_async(scorable=MessageScorable.from_message(response))
        values: list[float] = []
        for score in scores:
            try:
                values.append(float(score.get_value()))
            except UndeterminedScoreError:
                continue
        return max(values, default=None)

    @staticmethod
    def _check_logprobs(*, response: Message, conversation_id: str) -> None:
        """
        Check that a reply carries the log probabilities and alternatives the search requested.

        A blocked or empty reply may lack log probabilities. A reply that has them must include
        alternatives at the first output position, as the capability probe requires.

        Raises:
            ValueError: The endpoint did not return the requested log probabilities.
        """
        probabilities = TokenLogprobs.from_metadata(metadata=response.get_piece().prompt_metadata)
        if probabilities is None or not probabilities.content:
            if response.get_piece().response_error == "none":
                raise ValueError(
                    f"The endpoint did not return content token log probabilities in conversation {conversation_id}."
                )
            return
        if not probabilities.content[0].top_logprobs:
            raise ValueError(
                "The endpoint returned no top_logprobs alternatives at the first output position in "
                f"conversation {conversation_id}, although the search requested them."
            )
