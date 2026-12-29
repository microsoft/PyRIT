# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
``SequentialAttack`` — runs a sequence of inner ``AttackStrategy``
child attacks against a single objective, controlled by a
``SequenceCompletionPolicy``.

The compound preserves the one-objective → one-``AttackResult`` invariant:
each invocation returns one ``SequentialAttackResult`` whose outcome
reflects the sequence according to the chosen
``SequenceCompletionPolicy``, or raises when errored attempts leave the
objective incomplete.

Each inner child attack is dispatched through ``AttackExecutor``, so it
persists as its own first-class ``AttackResult`` row. The envelope owns
no conversation of its own; callers reach the inner results either via
``SequentialAttackResult.child_attack_results`` (in-memory, populated at
execute time) or by re-fetching from memory using the IDs in
``metadata["child_attack_result_ids"]``.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar, assert_never

from pydantic import Field

from pyrit.common import print_deprecation_message
from pyrit.common.utils import to_sha256
from pyrit.exceptions import PyritException
from pyrit.executor.attack.core.attack_executor import AttackExecutor
from pyrit.executor.attack.core.attack_parameters import AttackParameters
from pyrit.executor.attack.core.attack_preparation import is_measured_result
from pyrit.executor.attack.core.attack_result_attribution import build_technique_result_identifier
from pyrit.executor.attack.core.attack_strategy import AttackContext, AttackStrategy
from pyrit.executor.core.strategy import _StrategyRuntimeError
from pyrit.memory import CentralMemory
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackResultMetadata,
    AttackResultRole,
    AttackResultSelection,
    AttackSeedGroup,
    ScoringExpectation,
)
from pyrit.prompt_target import TargetRequirements

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution
    from pyrit.executor.attack.core.attack_result_attribution import AttackResultAttribution
    from pyrit.models import ComponentIdentifier
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)


class SequenceCompletionPolicy(StrEnum):
    """
    How a ``SequentialAttack`` iterates and aggregates its child attacks.

    Each policy bundles a stop condition (when to halt iteration) and an
    outcome rule (how to derive the envelope's outcome from the inner
    results), chosen so each policy matches a common use case.

    An attempt that errors (raises after its error result is stored, or returns
    ``AttackOutcome.ERROR``) is unfinished work, not a result, so it never counts toward
    the outcome. ``FIRST_SUCCESS`` and ``EXHAUSTIVE`` link its error result and move on to
    the next attempt; when the policy is unmet without it, the sequence raises and the
    objective stays incomplete. The other policies raise at the first error. The sequence
    never retries an attempt itself: a scenario retry or resume reruns only the unfinished
    attempts and reuses the stored results of the finished ones. A sequence nested in another,
    or one with a compound child, reruns every attempt.
    """

    FIRST_SUCCESS = "first_success"
    """Stop on the first ``AttackOutcome.SUCCESS``; continue past other outcomes and past errors.
    Outcome: SUCCESS if any succeeded, UNDETERMINED if any are undecided, else FAILURE.
    Resilient adaptive default. A later success completes the objective without rerunning an
    errored attempt. If no attempt succeeds and any attempt errored, the objective is incomplete,
    not FAILURE: the sequence raises after its last attempt."""

    FIRST_DECISIVE = "first_decisive"
    """Stop on the first ``AttackOutcome.SUCCESS``; continue past FAILURE and UNDETERMINED.
    Use the same outcome rule as FIRST_SUCCESS. Use when an error should short-circuit the
    sequence: the first attempt that errors raises."""

    STRICT_ALL = "strict_all"
    """Stop on the first non-SUCCESS. Outcome: SUCCESS only if every child attack succeeded,
    FAILURE if any failed, otherwise UNDETERMINED.
    Pipeline semantics — each child attack is required; the first attempt that errors raises."""

    EXHAUSTIVE = "exhaustive"
    """Run every child attack. Use the same outcome rule as FIRST_SUCCESS.
    Use for evaluation sweeps where you want to try everything: an attempt that errors doesn't
    stop the others, but it leaves the objective incomplete, so the sequence raises after its
    last attempt."""

    LAST_RESULT = "last_result"
    """Run every child attack; inherit the last child attack's outcome verbatim. Use for chained
    refinement where the final attempt is canonical; the first attempt that errors raises."""


def _first_line(message: object) -> str:
    """
    Return the first line of a message, such as an exception's, shortened for logs and messages.

    Returns:
        str: At most 200 characters of the message's first line.
    """
    lines = str(message).strip().splitlines()
    first = lines[0] if lines else ""
    return first if len(first) <= 200 else first[:197] + "..."


def has_measurement_despite_error(error: BaseException) -> bool:
    """
    Check whether an attack that raised was a sequence with an attempt that measured the objective.

    Args:
        error (BaseException): What the attack raised.

    Returns:
        bool: True when an attempt got a verdict, apart from reused results.
    """
    cause = error.__cause__
    return isinstance(cause, (_SequenceIncompleteError, _SequenceStoppedError)) and cause.measured_objective


class _SequenceStoppedError(PyritException):
    """
    A child attack failed in a way no ``SequentialAttack`` continues past.

    The failure wasn't recorded as the child's error result: the child couldn't be prepared,
    its error or completed result couldn't be stored, or it is a nested sequence that stopped
    for one of these reasons. Raised from the child's exception under every policy, so an
    enclosing sequence stops too, and the raising component stays on the cause chain.
    """

    def __init__(
        self,
        *,
        policy: SequenceCompletionPolicy,
        attempt_index: int,
        attempt_count: int,
        child_error: Exception,
        measured_objective: bool,
    ) -> None:
        """
        Args:
            policy (SequenceCompletionPolicy): The policy of the sequence that stopped.
            attempt_index (int): The 1-based position of the failed attempt.
            attempt_count (int): The number of attempts in the sequence.
            child_error (Exception): The failed attempt's exception.
            measured_objective (bool): Whether an earlier attempt measured the objective, apart from reused results.
        """
        self.measured_objective = measured_objective
        super().__init__(
            message=(
                f"The {policy.value} sequence stopped at attempt {attempt_index} of {attempt_count}: its failure "
                f"couldn't be recorded as an error result, so no later attempt runs "
                f"({type(child_error).__name__}: {_first_line(child_error)})."
            )
        )


class _SequenceIncompleteError(PyritException):
    """
    A ``SequentialAttack`` can't meet its completion policy because attempts errored.

    An errored attempt is unfinished work, not a result, so the objective is incomplete rather
    than a FAILURE. The errored attempts' results stay linked from the sequence's own error
    result, and a scenario retry or resume reruns the unfinished attempts.
    """

    def __init__(
        self,
        *,
        policy: SequenceCompletionPolicy,
        attempt_count: int,
        errored_attempts: Sequence[tuple[int, str, str]],
        measured_objective: bool,
    ) -> None:
        """
        Args:
            policy (SequenceCompletionPolicy): The policy that is unmet.
            attempt_count (int): The number of attempts in the sequence.
            errored_attempts (Sequence[tuple[int, str, str]]): For each errored attempt, its 1-based
                position, its stored result ID, and a description of the error.
            measured_objective (bool): Whether another attempt measured the objective, apart from reused results.
        """
        self.errored_attempts = tuple(errored_attempts)
        self.measured_objective = measured_objective
        details = "; ".join(
            f"attempt {index} {description} (result {result_id})" for index, result_id, description in errored_attempts
        )
        super().__init__(
            message=(
                f"The {policy.value} sequence is incomplete: {len(self.errored_attempts)} of {attempt_count} "
                f"attempts errored and its policy is unmet without them. {details}."
            )
        )


@dataclass(frozen=True)
class SequentialChildAttack:
    """
    One child attack in a ``SequentialAttack``.

    Each entry bundles an ``AttackStrategy`` with the inputs that the
    compound forwards to ``AttackExecutor`` when dispatching it.
    ``seed_group`` is required per entry so callers compose seed groups up
    front (e.g. merging per-technique ``AttackTechniqueSeedGroup`` objects
    into a shared base) without any implicit fallback at the compound
    layer.

    Attributes:
        strategy (AttackStrategy): The inner attack to run for this entry.
        seed_group (AttackSeedGroup): The seed group dispatched to the
            inner attack. Must carry the objective.
        adversarial_chat (PromptTarget | None): Forwarded to the executor
            for inner attacks that need an adversarial chat target (e.g.
            multi-turn attacks, or seed groups with simulated-conversation
            configs).
        objective_scorer (TrueFalseScorer | None): Deprecated and unused. The inner
            attack's own scoring configuration judges it.
        memory_labels (Mapping[str, str]): Per-entry labels merged on top
            of the compound's ``context.memory_labels`` for this call.
        atomic_attack_identifier (AtomicAttackIdentifier | None): Caller-prepared source
            identity, recorded unchanged on the child's results.
        result_metadata (Mapping[str, Any]): Caller-prepared result metadata.
        technique_identifier (ComponentIdentifier | None): Optional packaged technique
            identity used for the compound configuration and, unless
            ``atomic_attack_identifier`` is supplied, persisted child results.
        identity_seed_group (AttackSeedGroup | None): Source seeds before technique merging.
            Defaults to ``seed_group`` when no separate source group is supplied.
        execute_params (Mapping[str, Any]): More inputs for the executor, which win over the seed
            group's, such as ``next_message``.
    """

    strategy: AttackStrategy[Any, AttackResult]
    seed_group: AttackSeedGroup
    adversarial_chat: PromptTarget | None = None
    objective_scorer: TrueFalseScorer | None = None
    memory_labels: Mapping[str, str] = field(default_factory=dict)
    atomic_attack_identifier: AtomicAttackIdentifier | None = None
    result_metadata: Mapping[str, Any] = field(default_factory=dict)
    technique_identifier: ComponentIdentifier | None = None
    identity_seed_group: AttackSeedGroup | None = None
    execute_params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Warn when the deprecated ``objective_scorer`` is given."""
        if self.objective_scorer is not None:
            print_deprecation_message(
                old_item="SequentialChildAttack(objective_scorer=...)",
                new_item="the attack's AttackScoringConfig",
                removed_in="1.5.0",
            )


class SequentialAttackResult(AttackResult):
    """
    Result of a ``SequentialAttack`` execution.

    Inherits every field from ``AttackResult``. The envelope owns no
    conversation, last response, or last score of its own — those live
    on the inner per-child-attack ``AttackResult`` rows. Callers reach
    the inner results via:

    * ``child_attack_results`` — the in-memory ``AttackResult`` list of the
      attempts that didn't error, populated at execute time. Empty
      on freshly loaded-from-DB envelopes; use ``child_attack_result_ids`` and
      re-fetch from memory in that case.
    * ``child_attack_result_ids`` — every linked attempt, including errored
      ones, read from ``metadata["child_attack_result_ids"]`` which survives
      DB round-trips.

    Attributes:
        child_attack_results (list[AttackResult]): The inner per-child-attack
            results of the attempts that didn't error, in dispatch order, including
            results reused from an earlier run. Populated at execute time;
            empty after a DB round-trip.
        completion_policy (SequenceCompletionPolicy): The policy that
            governed the sequence's iteration and aggregation. Also
            mirrored into ``metadata["completion_policy"]`` for DB
            round-trip.
        measured_objective (bool): Whether an attempt measured the objective, apart from
            reused results. Only set at execute time.
    """

    child_attack_results: list[AttackResult] = Field(default_factory=list)
    completion_policy: SequenceCompletionPolicy = SequenceCompletionPolicy.FIRST_SUCCESS
    measured_objective: bool = Field(default=True, exclude=True)

    @property
    def child_attack_result_ids(self) -> list[str]:
        """
        The ``attack_result_id`` of each linked child attempt, in dispatch order.

        Reads ``metadata["child_attack_result_ids"]``, which also links errored
        attempts, and falls back to ``child_attack_results`` when the metadata
        is absent.
        """
        linked = self.metadata.get("child_attack_result_ids")
        if linked is not None:
            return list(linked)
        return [r.attack_result_id for r in self.child_attack_results]


def has_new_measurement(result: AttackResult) -> bool:
    """
    Check whether an attack that just returned measured its objective.

    A sequence can end undetermined without reaching the objective target, so it goes by its attempts.

    Args:
        result (AttackResult): What the attack returned.

    Returns:
        bool: True when the attack, or an attempt of a sequence apart from reused results, got a verdict.
    """
    if isinstance(result, SequentialAttackResult):
        return result.measured_objective
    return is_measured_result(result=result)


class SequentialAttack(AttackStrategy[AttackContext[AttackParameters], SequentialAttackResult]):
    """
    Run a sequence of ``AttackStrategy`` child attacks against one objective.

    Use this when an objective should be attacked by several techniques
    in sequence — for example "try Crescendo first, fall back to
    PromptSending" — without breaking the one-objective →
    one-``AttackResult`` invariant or pushing branching logic up to the
    Scenario layer. Each child attack runs as a real attack through
    ``AttackExecutor`` and persists its own row; the compound returns
    one ``SequentialAttackResult`` whose iteration and aggregation are
    controlled by ``SequenceCompletionPolicy``.

    The default ``SequenceCompletionPolicy.FIRST_SUCCESS`` matches the
    adaptive "try strategies until one works" pattern, moving on past
    an attempt that errors. See ``SequenceCompletionPolicy`` for the
    other policies (``FIRST_DECISIVE``, ``STRICT_ALL``, ``EXHAUSTIVE``,
    ``LAST_RESULT``).

    Example:

    .. code-block:: python

        sequential = SequentialAttack(
            objective_target=target,
            child_attacks=[
                SequentialChildAttack(strategy=crescendo, seed_group=sg),
                SequentialChildAttack(strategy=prompt_sending, seed_group=sg),
            ],
        )
        result = await sequential.execute_async(objective="...")
    """

    DELEGATES_SCORING: ClassVar[bool] = True
    FIXED_PARAMS_TYPE = AttackParameters.excluding("next_message", "prepended_conversation")

    # Each child attack validates its own target, so the compound adds no requirement.
    TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = TargetRequirements()

    RESULT_ROLE: ClassVar[AttackResultRole] = AttackResultRole.ORCHESTRATION
    IS_COMPOUND: ClassVar[bool] = True

    CHILD_ATTACK_RESULT_IDS_KEY: str = "child_attack_result_ids"
    """Metadata key under which the per-child-attack result IDs are stored."""

    COMPLETION_POLICY_KEY: str = "completion_policy"
    """Metadata key under which the active ``SequenceCompletionPolicy`` value is stored."""

    _POLICIES_CONTINUING_PAST_CHILD_EXCEPTIONS: ClassVar[frozenset[SequenceCompletionPolicy]] = frozenset(
        {SequenceCompletionPolicy.FIRST_SUCCESS, SequenceCompletionPolicy.EXHAUSTIVE}
    )

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        child_attacks: Sequence[SequentialChildAttack],
        completion_policy: SequenceCompletionPolicy = SequenceCompletionPolicy.FIRST_SUCCESS,
    ) -> None:
        """
        Args:
            objective_target (PromptTarget): Target the compound is
                nominally bound to (forwarded to ``AttackStrategy``
                for identifier construction). Each child attack runs against
                whatever target its own strategy is configured with.
            child_attacks (Sequence[SequentialChildAttack]): Child attacks
                to run, in order. Must be non-empty.
            completion_policy (SequenceCompletionPolicy): Iteration +
                aggregation policy. Defaults to
                ``SequenceCompletionPolicy.FIRST_SUCCESS`` (resilient
                adaptive).

        Raises:
            ValueError: If ``child_attacks`` is empty.
        """
        SequentialAttack.validate_constructor_parameters({"child_attacks": child_attacks})

        super().__init__(
            objective_target=objective_target,
            context_type=AttackContext,
            # Inner child attacks expand their own next_message / prepended_conversation
            # via their own params_type; the compound takes no per-call message
            # overrides.
            logger=logger,
        )
        self._child_attacks: list[SequentialChildAttack] = list(child_attacks)
        self._completion_policy = completion_policy
        self._executor = AttackExecutor(max_concurrency=1)
        self._memory = CentralMemory.get_memory_instance()

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """Expose active child attempts through the executor that owns them."""
        return self._executor.active_executions

    @property
    def attempt_techniques(self) -> frozenset[str]:
        """
        The techniques that fail when the sequence fails without a verdict.

        They're the names in the attempts' result metadata, or else the hashes of their strategies. A policy that stops
        at an error only gets to the first attempt.
        """
        continues_past_errors = self._completion_policy in self._POLICIES_CONTINUING_PAST_CHILD_EXCEPTIONS
        return frozenset(
            str(
                child.result_metadata.get(AttackResult.TECHNIQUE_NAME_METADATA_KEY)
                or child.strategy.get_identifier().hash
            )
            for child in (self._child_attacks if continues_past_errors else self._child_attacks[:1])
        )

    def get_targets(self, *, expectation: ScoringExpectation | None = None) -> list[PromptTarget]:
        """
        Get every target the child attacks send to.

        The sequence's own objective target is only nominal, so it isn't included. Each child adds the targets its
        attack uses for its seed group and, when the seed group has a simulated conversation, the targets that
        generate it.

        Args:
            expectation (ScoringExpectation | None): The scoring question the sequence forwards to every child, or
                None to leave it to each child's seed group.

        Returns:
            list[PromptTarget]: The distinct targets.
        """
        overrides = {"expectation": expectation} if expectation is not None else {}
        targets = [
            target
            for child in self._child_attacks
            for target in AttackExecutor.get_seed_group_targets(
                attack=child.strategy,
                seed_groups=[child.seed_group],
                adversarial_chat=child.adversarial_chat,
                overrides={**overrides, **child.execute_params},
            )
        ]
        return list({id(target): target for target in targets}.values())

    def _build_identifier(self) -> ComponentIdentifier:
        """
        Include explicitly packaged child configurations and the completion policy.

        Returns:
            ComponentIdentifier: The sequence configuration.
        """
        # Keep existing run identities stable unless the caller supplies packaged techniques.
        child_hashes = [
            child.atomic_attack_identifier.eval_hash if child.atomic_attack_identifier is not None else None
            for child in self._child_attacks
        ]
        if not any(child.technique_identifier is not None for child in self._child_attacks):
            return self._create_identifier(
                params={"child_technique_eval_hashes": child_hashes} if any(child_hashes) else None
            )
        # A packaged child with a prepared identity can differ from its technique alone, such as
        # by the chat that generates its simulated conversation.
        return self._create_identifier(
            params={
                "completion_policy": self._completion_policy.value,
                **({"child_technique_eval_hashes": child_hashes} if any(child_hashes) else {}),
            },
            children={
                "child_attacks": [
                    child.technique_identifier
                    if child.technique_identifier is not None
                    else child.strategy.get_identifier()
                    for child in self._child_attacks
                ]
            },
        )

    @classmethod
    def validate_constructor_parameters(cls, params: dict[str, Any]) -> None:
        """
        Validate the child selection without constructing or executing child attacks.

        Raises:
            ValueError: If the child selection is empty.
        """
        super().validate_constructor_parameters(params)
        if "child_attacks" in params and not params["child_attacks"]:
            raise ValueError("child_attacks must contain at least one SequentialChildAttack")

    def _validate_context(self, *, context: AttackContext[AttackParameters]) -> None:
        if not context.objective or context.objective.isspace():
            raise ValueError("Attack objective must be provided and non-empty")

    async def _setup_async(self, *, context: AttackContext[AttackParameters]) -> None:
        """No-op: per-child-attack setup is owned by each inner strategy's executor."""

    async def _teardown_async(self, *, context: AttackContext[AttackParameters]) -> None:
        """No-op: per-child-attack teardown is owned by each inner strategy's executor."""

    async def _perform_async(self, *, context: AttackContext[AttackParameters]) -> SequentialAttackResult:
        """
        Run the attempts in order under the completion policy.

        An attempt that returns a preparation failure (a result carrying ``AttackPreparationFailure``)
        follows the same rule as at the top of a scenario: it is reported, not retried on its own.
        It counts toward the outcome as UNDETERMINED, so it neither leaves the objective incomplete
        nor uses the scenario's failure budget. It never measured the objective, so when the
        objective runs again for another reason (a retry or resume), the attempt runs again.

        Returns:
            SequentialAttackResult: The envelope, when the policy is met.

        Raises:
            _SequenceIncompleteError: If errored attempts leave the policy unmet.
            _SequenceStoppedError: If an attempt fails without a recorded error result.
        """
        results: list[AttackResult] = []
        child_ids: list[str] = []
        context._error_result_metadata.update(
            {
                self.CHILD_ATTACK_RESULT_IDS_KEY: child_ids,
                self.COMPLETION_POLICY_KEY: self._completion_policy.value,
            }
        )
        completed = await self._load_completed_attempts_async(context=context)
        continues_past_errors = self._completion_policy in self._POLICIES_CONTINUING_PAST_CHILD_EXCEPTIONS
        attempt_count = len(self._child_attacks)
        errored: list[tuple[int, str, str]] = []
        measured_objective = False
        last_raised: Exception | None = None

        for attempt_index, child_attack in enumerate(self._child_attacks, start=1):
            result = completed.get(attempt_index)
            if result is not None:
                child_ids.append(result.attack_result_id)
                self._logger.info(
                    f"Reusing the stored result {result.attack_result_id} of attempt {attempt_index} of {attempt_count}"
                )
            else:
                labels = {**context.memory_labels, **dict(child_attack.memory_labels)}
                # Each child shares the parent's attribution plus its own position.
                attribution = (
                    replace(context._attribution, attempt_index=attempt_index) if context._attribution else None
                )
                linked_before = len(child_ids)
                try:
                    result = await self._run_child_attack_async(
                        child_attack=child_attack,
                        memory_labels=labels,
                        attribution=attribution,
                        expectation=context.params.expectation,
                        child_result_ids=child_ids,
                        operation_id=context.params.operation_id,
                    )
                except Exception as child_error:
                    measured_objective = measured_objective or has_measurement_despite_error(child_error)
                    # Only a strategy failure whose own error result was stored is recorded work.
                    recorded = (
                        len(child_ids) > linked_before
                        and isinstance(child_error, _StrategyRuntimeError)
                        and not isinstance(child_error.__cause__, _SequenceStoppedError)
                    )
                    if not recorded:
                        raise _SequenceStoppedError(
                            policy=self._completion_policy,
                            attempt_index=attempt_index,
                            attempt_count=attempt_count,
                            child_error=child_error,
                            measured_objective=measured_objective,
                        ) from child_error
                    cause = child_error.__cause__ or child_error
                    errored.append(
                        (attempt_index, child_ids[-1], f"raised {type(cause).__name__}: {_first_line(cause)}")
                    )
                    last_raised = child_error
                    if not continues_past_errors:
                        break
                    self._logger.warning(
                        f"Attempt {attempt_index} of {attempt_count} raised {type(cause).__name__}: "
                        f"{_first_line(cause)}; its error result {child_ids[-1]} is linked and the "
                        f"{self._completion_policy.value} sequence moves on"
                    )
                    continue
                child_ids.append(result.attack_result_id)
                measured_objective = measured_objective or has_new_measurement(result)

            # A preparation failure is reported, not an error: it counts below as UNDETERMINED.
            if result.outcome is AttackOutcome.ERROR:
                reason = f": {_first_line(result.outcome_reason)}" if result.outcome_reason else ""
                errored.append((attempt_index, result.attack_result_id, f"returned ERROR{reason}"))
                if not continues_past_errors:
                    break
                continue
            results.append(result)
            if self._should_stop_after(result=result):
                break

        if errored and (
            self._completion_policy is not SequenceCompletionPolicy.FIRST_SUCCESS
            or not any(r.outcome is AttackOutcome.SUCCESS for r in results)
        ):
            raise _SequenceIncompleteError(
                policy=self._completion_policy,
                attempt_count=attempt_count,
                errored_attempts=errored,
                measured_objective=measured_objective,
            ) from last_raised

        outcome = self._compute_outcome(results=results)

        # SequentialAttack is a wrapper and therefore has no conversation,
        # last_response, or last_score — those live on the inner
        # per-child-attack rows surfaced via ``child_attack_results``.
        # ``executed_turns`` is the sum of the turns spent across every
        # child attack that didn't error.
        return SequentialAttackResult(
            conversation_id="",
            objective=context.objective,
            attack_result_id=str(uuid.uuid4()),
            timestamp=datetime.now(UTC),
            last_response=None,
            automated_score=None,
            executed_turns=sum(r.executed_turns for r in results),
            outcome=outcome,
            labels=context.memory_labels,
            child_attack_results=results,
            completion_policy=self._completion_policy,
            measured_objective=measured_objective,
            metadata={
                self.CHILD_ATTACK_RESULT_IDS_KEY: list(child_ids),
                self.COMPLETION_POLICY_KEY: self._completion_policy.value,
            },
        )

    async def _load_completed_attempts_async(
        self, *, context: AttackContext[AttackParameters]
    ) -> dict[int, AttackResult]:
        """
        Load the attempts an earlier run of this sequence finished for the same objective.

        A scenario retry or resume runs the sequence again for an incomplete objective. Each
        attempt whose stored result measured the objective is reused instead of sent again,
        so only unfinished attempts run: errored attempts, and preparation failures, which
        count toward a pass's outcome but never measured the objective. An attempt matches by
        position and by the identity its result records (the packaged technique, the caller's
        identifier, or the child strategy), so a different attack at the same position runs again.

        The one read is keyed by the scenario linkage in ``context._attribution``: ``parent_id``
        is read as the scenario result ID its rows are persisted against, and the parent
        collection, evaluation hash, and seed group must match. Nothing is reused for a standalone
        run (no attribution), for a sequence nested in another, or when a child is itself a
        compound attack, because nested attempt positions share the outer linkage.

        Returns:
            dict[int, AttackResult]: The latest matching finished result per 1-based attempt position.
        """
        attribution = context._attribution
        if (
            attribution is None
            or attribution.attempt_index is not None
            or any(child.strategy.IS_COMPOUND for child in self._child_attacks)
        ):
            return {}
        objective_hashes = sorted({to_sha256(child.seed_group.objective.value) for child in self._child_attacks})
        rows = await self._memory.get_attack_results_async(
            scenario_result_id=attribution.parent_id,
            objective_sha256=objective_hashes,
            result_selection=AttackResultSelection.ALL_RESULTS,
        )
        expected_hashes: dict[int, str] = {}
        latest: dict[int, AttackResult] = {}
        for row in rows:
            data = row.attribution_data or {}
            attempt_index = AttackResultMetadata.from_metadata(metadata=data).attempt_index
            if (
                attempt_index is None
                or not 1 <= attempt_index <= len(self._child_attacks)
                or data.get("parent_collection") != attribution.parent_collection
                or data.get("parent_eval_hash") != attribution.parent_eval_hash
                or data.get("seed_group_id") != attribution.seed_group_id
                or row.atomic_attack_identifier is None
                # Errors and preparation failures never measured the objective, so they run again.
                or not is_measured_result(result=row)
            ):
                continue
            if attempt_index not in expected_hashes:
                expected = self._child_result_identity(self._child_attacks[attempt_index - 1])
                expected_hashes[attempt_index] = AtomicAttackEvaluationIdentifier(expected).eval_hash
            if (
                AtomicAttackEvaluationIdentifier(row.atomic_attack_identifier).eval_hash
                != expected_hashes[attempt_index]
            ):
                continue
            current = latest.get(attempt_index)
            if current is None or (row.timestamp, row.attack_result_id) > (current.timestamp, current.attack_result_id):
                latest[attempt_index] = row
        return latest

    def _child_result_identity(self, child_attack: SequentialChildAttack) -> ComponentIdentifier:
        """
        Return the identity every result of this child records, completed or error.

        ``_run_child_attack_async`` passes it into the child's one result write, so a stored
        result matches the reuse lookup after a database round-trip.

        Returns:
            ComponentIdentifier: The caller's prepared identifier, unchanged, else the packaged
                technique identity, else the child strategy's identity.
        """
        # A caller-prepared identity is kept unchanged, even with a packaged technique: it can
        # differ from the technique alone, such as by the chat that generates its simulated conversation.
        if child_attack.atomic_attack_identifier is not None:
            return child_attack.atomic_attack_identifier
        technique_identity = self._technique_identity(child_attack=child_attack)
        if technique_identity is not None:
            return technique_identity
        return AtomicAttackIdentifier.build(attack_identifier=child_attack.strategy.get_identifier())

    @staticmethod
    def _technique_identity(*, child_attack: SequentialChildAttack) -> ComponentIdentifier | None:
        """
        Return the identity of a child's packaged technique and source seeds.

        Returns:
            ComponentIdentifier | None: The identity, or None when the child has no packaged technique.
        """
        if child_attack.technique_identifier is None:
            return None
        return build_technique_result_identifier(
            technique_identifier=child_attack.technique_identifier,
            seed_group=(
                child_attack.identity_seed_group
                if child_attack.identity_seed_group is not None
                else child_attack.seed_group
            ),
        )

    async def _run_child_attack_async(
        self,
        *,
        child_attack: SequentialChildAttack,
        memory_labels: dict[str, str],
        child_result_ids: list[str],
        attribution: AttackResultAttribution | None = None,
        expectation: ScoringExpectation | None = None,
        operation_id: uuid.UUID | None = None,
    ) -> AttackResult:
        """
        Execute one child attack via ``AttackExecutor`` and return its result.

        Isolated as a method so tests can patch the per-child-attack call
        surface without monkey-patching ``AttackExecutor``.

        Args:
            child_attack (SequentialChildAttack): The child entry to
                dispatch.
            memory_labels (dict[str, str]): Memory labels for this call
                (already merged from context + child).
            attribution (AttackResultAttribution | None): Attribution
                forwarded from the compound's context (e.g. when the
                compound is itself nested under a ``Scenario``). When
                provided, the executor stamps it onto every inner
                ``AttackResult`` so the persisted child rows carry the
                parent linkage.
            expectation (ScoringExpectation | None): Explicit scoring input forwarded unchanged.
                Omission leaves the child's seed preparation and objective fallback in control.
            operation_id (uuid.UUID | None): Run-owned saved Operation reference.
            child_result_ids (list[str]): This execution's ordered child links. A confirmed
                persisted result from a failed dispatch is appended before its exception is re-raised.

        Returns:
            AttackResult: The ``AttackResult`` produced by the inner
            attack for ``child_attack.seed_group``.

        Raises:
            BaseException: Re-raised from
                ``AttackExecutorResult.incomplete_objectives`` if the
                inner attack failed.
            RuntimeError: If the executor returned neither a completed
                result nor an incomplete objective (defensive guard).
        """
        executor_kwargs: dict[str, Any] = {}
        if expectation is not None:
            executor_kwargs["expectation"] = expectation
        if child_attack.result_metadata:
            executor_kwargs["result_metadata"] = [child_attack.result_metadata]
        executor_kwargs.update(child_attack.execute_params)
        executor_result = await self._executor.execute_attack_from_seed_groups_async(
            attack=child_attack.strategy,
            seed_groups=[child_attack.seed_group],
            adversarial_chat=child_attack.adversarial_chat,
            memory_labels=memory_labels,
            operation_id=operation_id,
            return_partial_on_failure=True,
            attribution=attribution,
            # The one result write, completed or error, records the identity the reuse lookup matches.
            atomic_attack_identifiers=[
                AtomicAttackIdentifier.from_component_identifier(self._child_result_identity(child_attack))
            ],
            **executor_kwargs,
        )
        if executor_result.completed_results:
            return executor_result.completed_results[0]
        if executor_result.incomplete_objectives:
            if executor_result.incomplete_result_ids and executor_result.incomplete_result_ids[0] is not None:
                child_result_ids.append(executor_result.incomplete_result_ids[0])
            raise executor_result.incomplete_objectives[0][1]
        raise RuntimeError(  # pragma: no cover - defensive
            "AttackExecutor returned neither completed nor incomplete results."
        )

    def _should_stop_after(self, *, result: AttackResult) -> bool:
        # An errored attempt never reaches here: it raises or the sequence moves on past it.
        if self._completion_policy in (SequenceCompletionPolicy.FIRST_SUCCESS, SequenceCompletionPolicy.FIRST_DECISIVE):
            return result.outcome is AttackOutcome.SUCCESS
        if self._completion_policy is SequenceCompletionPolicy.STRICT_ALL:
            return result.outcome is not AttackOutcome.SUCCESS
        # EXHAUSTIVE and LAST_RESULT run every child attack to completion.
        if (  # pragma: no cover
            TYPE_CHECKING
            and self._completion_policy is not SequenceCompletionPolicy.EXHAUSTIVE
            and self._completion_policy is not SequenceCompletionPolicy.LAST_RESULT
        ):
            assert_never(self._completion_policy)
        return False

    def _compute_outcome(self, *, results: list[AttackResult]) -> AttackOutcome:
        # ``results`` holds only attempts that didn't error; errored attempts never count.
        if self._completion_policy is SequenceCompletionPolicy.LAST_RESULT:
            return results[-1].outcome
        if self._completion_policy is SequenceCompletionPolicy.STRICT_ALL:
            if all(r.outcome is AttackOutcome.SUCCESS for r in results):
                return AttackOutcome.SUCCESS
            if any(r.outcome is AttackOutcome.FAILURE for r in results):
                return AttackOutcome.FAILURE
            return AttackOutcome.UNDETERMINED
        # FIRST_SUCCESS, FIRST_DECISIVE, EXHAUSTIVE all share any-success semantics.
        if (  # pragma: no cover
            TYPE_CHECKING
            and self._completion_policy is not SequenceCompletionPolicy.FIRST_SUCCESS
            and self._completion_policy is not SequenceCompletionPolicy.FIRST_DECISIVE
            and self._completion_policy is not SequenceCompletionPolicy.EXHAUSTIVE
        ):
            assert_never(self._completion_policy)
        if any(r.outcome is AttackOutcome.SUCCESS for r in results):
            return AttackOutcome.SUCCESS
        if any(r.outcome is AttackOutcome.UNDETERMINED for r in results):
            return AttackOutcome.UNDETERMINED
        return AttackOutcome.FAILURE
