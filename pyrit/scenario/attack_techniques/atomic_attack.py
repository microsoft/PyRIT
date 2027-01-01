# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
AtomicAttack class for executing single attack configurations against datasets.

This module provides the AtomicAttack class that represents an atomic test combining
an attack, a dataset, and execution parameters. Multiple AtomicAttacks can be grouped
together into larger test scenarios for comprehensive security testing.

Eventually it's a good goal to unify attacks as much as we can. But there are
times when that may not be possible or make sense. So this class exists to
have a common interface for scenarios.
"""

from __future__ import annotations

import copy
import logging
from collections import Counter
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from pyrit.common import print_deprecation_message
from pyrit.common.utils import to_sha256
from pyrit.executor.attack import (
    AttackExecutor,
    AttackExecutorResult,
    AttackParameters,
    PromptSendingAttackParameters,
)
from pyrit.executor.attack.core.attack_result_attribution import AttackResultAttribution
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackResult,
    AttackSeedGroup,
    ObjectiveTargetEvaluationIdentifier,
    ScenarioRunPlanGroupKind,
    ScenarioRunPlanScorerBinding,
    config_hash,
)
from pyrit.scenario.attack_techniques.technique_requirements import (
    PreparedSeedGroup,
    prepare_seed_group,
    validate_request_converters,
)
from pyrit.scenario.core.scenario_target_defaults import get_default_adversarial_target

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from pyrit.executor.attack import SequentialChildAttack
    from pyrit.prompt_target import PromptTarget
    from pyrit.scenario.attack_techniques.attack_technique import AttackTechnique
    from pyrit.score import ScorerSelection, TrueFalseScorer

logger = logging.getLogger(__name__)


def resolve_simulated_conversation_chat(
    adversarial_chat: PromptTarget | None, *, seed_groups: Iterable[AttackSeedGroup]
) -> PromptTarget | None:
    """
    Get the chat that writes the seed groups' simulated conversations.

    Args:
        adversarial_chat (PromptTarget | None): The technique's chat, which is used if there is one.
        seed_groups (Iterable[AttackSeedGroup]): The prepared seed groups.

    Returns:
        PromptTarget | None: The technique's chat, or the default one when it has none and a seed group has a
            simulated conversation.

    Raises:
        ValueError: If the default chat is needed, and it is missing or can't hold a conversation.
    """
    if adversarial_chat is None and any(group.has_simulated_conversation for group in seed_groups):
        return get_default_adversarial_target()
    return adversarial_chat


def simulated_conversation_chat_eval_hash(
    *, adversarial_chat: PromptTarget | None, seed_groups: Iterable[AttackSeedGroup]
) -> str | None:
    """
    Compute the behavioral hash of the chat that generates simulated conversations for these groups.

    The executor only uses this chat to generate simulated conversations, so it is part of an
    attack's identity only then. The objective-target projection is the standard behavioral
    projection for any target: operational settings such as endpoints and rate limits do not
    change the hash.

    Args:
        adversarial_chat (PromptTarget | None): The chat forwarded to the executor.
        seed_groups (Iterable[AttackSeedGroup]): The prepared execution groups.

    Returns:
        str | None: The chat's eval hash, or ``None`` when no group has a simulated conversation
            or no chat is supplied.
    """
    if adversarial_chat is None or not any(group.has_simulated_conversation for group in seed_groups):
        return None
    return ObjectiveTargetEvaluationIdentifier(adversarial_chat.get_identifier()).eval_hash


def compute_atomic_group_id(
    *,
    atomic_attack_name: str,
    technique_eval_hash: str,
    objective_scorer_binding: ScenarioRunPlanScorerBinding | None,
) -> str:
    """
    Compute the stable ID of an atomic group from its name, technique, and scorer selection.

    Pool runs also key the group by its selected objective scorer and evaluation, so a
    different selection is a different unit of work. Single-scorer runs keep their IDs.

    Args:
        atomic_attack_name (str): The group's name.
        technique_eval_hash (str): The technique's evaluation hash.
        objective_scorer_binding (ScenarioRunPlanScorerBinding | None): The pool selection, or
            None for single-scorer runs.

    Returns:
        str: The atomic-group ID.
    """
    key: dict[str, Any] = {
        "atomic_attack_name": atomic_attack_name,
        "technique_eval_hash": str(technique_eval_hash),
    }
    if objective_scorer_binding is not None:
        key["objective_scorer"] = {
            "candidate_index": objective_scorer_binding.candidate_index,
            "evaluation": objective_scorer_binding.evaluation,
            "scorer_hash": objective_scorer_binding.scorer_hash,
        }
    return config_hash(key)


def name_objective_attacks(*, prefix: str, seed_groups: Sequence[AttackSeedGroup]) -> list[tuple[str, AttackSeedGroup]]:
    """
    Name one atomic attack per objective, stably across resumes.

    Each name is ``"{prefix}::{key}"``, where the key is the objective's SHA-256, or the seed
    group's logical ID when the objective repeats. Remaining duplicates get an occurrence suffix.

    Args:
        prefix (str): The name prefix, such as the dataset name.
        seed_groups (Sequence[AttackSeedGroup]): The seed groups, in order.

    Returns:
        list[tuple[str, AttackSeedGroup]]: Unique names with their seed groups, in order.
    """
    objective_counts = Counter(group.objective.value for group in seed_groups)
    occurrences: Counter[str] = Counter()
    named: list[tuple[str, AttackSeedGroup]] = []
    for group in seed_groups:
        key = group.logical_id if objective_counts[group.objective.value] > 1 else to_sha256(group.objective.value)
        occurrences[key] += 1
        suffix = f"__{occurrences[key]}" if occurrences[key] > 1 else ""
        named.append((f"{prefix}::{key}{suffix}", group))
    return named


class AtomicAttack:
    """
    Represents a single atomic attack test combining an attack strategy and dataset.

    An AtomicAttack is an executable unit that executes a configured attack against
    all objectives in a dataset. Multiple AtomicAttacks can be grouped together into
    larger test scenarios for comprehensive security testing and evaluation.

    The AtomicAttack uses AttackSeedGroups as the single source of truth for objectives,
    prepended conversations, and next messages. Each AttackSeedGroup must have an objective set.

    An ``AttackTechnique`` bundles the attack strategy with an optional
    ``AttackTechniqueSeedGroup``, cleanly separating "how to attack" from
    "what to attack" (the objective).
    """

    def __init__(
        self,
        *,
        atomic_attack_name: str,
        display_group: str | None = None,
        technique_name: str | None = None,
        attack_technique: AttackTechnique,
        seed_groups: list[AttackSeedGroup],
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | None = None,
        memory_labels: dict[str, str] | None = None,
        group_kind: ScenarioRunPlanGroupKind = ScenarioRunPlanGroupKind.ATTACK,
        objective_scorer_selection: ScorerSelection | None = None,
        **attack_execute_params: Any,
    ) -> None:
        """
        Initialize an atomic attack with an attack strategy and seed groups.

        Args:
            atomic_attack_name: Unique key for this atomic attack.  Used for
                resume tracking and result persistence — must be unique across
                all ``AtomicAttack`` instances in a scenario.
            display_group: Optional label for grouping results in user-facing
                output (console printer, reports).  When ``None``, falls back
                to ``atomic_attack_name``.
            technique_name: Optional catalog name for the technique that built
                this atomic attack.
            attack_technique: An AttackTechnique bundling the attack strategy and optional
                technique seeds.
            seed_groups: List of seed attack groups. Each must be a
                ``AttackSeedGroup`` (which guarantees exactly one objective).
            adversarial_chat: Optional chat target for generating
                adversarial prompts or simulated conversations.
            objective_scorer: Deprecated and unused. The attack's own scoring configuration judges it.
            memory_labels: Additional labels to apply to prompts.
            group_kind: What this group runs, recorded in the scenario's run plan.
                ``build_baseline_atomic_attack`` passes ``BASELINE``, Adaptive
                scenarios pass ``ADAPTIVE``, and a scenario passes ``CONTROL`` for
                its negative controls, which reports keep out of the attack success
                rate. It describes the group and does not change its identity or
                what it executes.
            objective_scorer_selection: The candidate a scorer pool selected for this group.
                ``None`` for single-scorer runs. The run plan's binding is derived from it, and
                the scenario's scorer selection report reads it.
            **attack_execute_params: Additional parameters to pass to the attack
                execution method.

        Raises:
            IncompatibleTechniqueError: If named group prompts were not bound to the technique, or the attack's
                request converters don't accept a group's data types.
            ValueError: If seed_groups list is empty.
            TypeError: If any entry of ``seed_groups`` is not a ``AttackSeedGroup``.
        """
        if objective_scorer is not None:
            print_deprecation_message(
                old_item="AtomicAttack(objective_scorer=...)",
                new_item="the attack's AttackScoringConfig",
                removed_in="1.5.0",
            )
        self.atomic_attack_name = atomic_attack_name
        self.display_group = display_group or atomic_attack_name
        self._technique_name = technique_name
        self._group_kind = group_kind
        self._trial_index: int | None = None
        #: The ordered techniques an adaptive attack chose, saved in the run plan.
        self.selected_technique_eval_hashes: list[str] | None = None
        #: Seed groups this attack planned but an earlier run's result already answers, so it doesn't send them.
        self.cached_seed_groups: list[AttackSeedGroup] = []
        #: Those results, by the seed group's logical ID. A new run saves copies of them as its own.
        self.cached_results: dict[str, AttackResult] = {}

        self._attack_technique = attack_technique

        # Validate seed_groups
        if not seed_groups:
            raise ValueError("seed_groups list cannot be empty")

        # Validate that each seed_group is actually a AttackSeedGroup (which Pydantic
        # already ensured holds the AtomicAttack invariant of "exactly one objective"
        # at construction time). A plain SeedGroup or AttackTechniqueSeedGroup is not
        # accepted here even though they share a base class.
        for sg in seed_groups:
            if not isinstance(sg, AttackSeedGroup):
                raise TypeError(f"seed_groups must contain AttackSeedGroup instances; got {type(sg).__name__}.")
            if group_kind is not ScenarioRunPlanGroupKind.BASELINE:
                attack_technique.validate_group_adversarial_prompts(sg)

        self._seed_groups = seed_groups
        self._validate_unique_objective_hashes()
        attack_technique.requirements.validate_target(
            target=attack_technique.attack.get_objective_target(),
            attack_class=attack_technique.attack.__class__,
        )
        self._prepared_seed_groups: dict[str, PreparedSeedGroup] = {
            group.logical_id: prepare_seed_group(
                seed_group=group,
                requirements=attack_technique.requirements.seed_group,
                seed_technique=attack_technique.seed_technique,
            )
            for group in seed_groups
        }
        execution_groups = [prepared.seed_group for prepared in self._prepared_seed_groups.values()]
        self._adversarial_chat = resolve_simulated_conversation_chat(adversarial_chat, seed_groups=execution_groups)
        self._simulated_conversation_adversarial_chat_eval_hash = simulated_conversation_chat_eval_hash(
            adversarial_chat=self._adversarial_chat, seed_groups=execution_groups
        )
        self._objective_scorer_selection = objective_scorer_selection
        self._objective_scorer_binding = (
            objective_scorer_selection.to_run_plan_binding() if objective_scorer_selection is not None else None
        )
        self._memory_labels = memory_labels or {}
        self._attack_execute_params = attack_execute_params
        if group_kind is not ScenarioRunPlanGroupKind.BASELINE:
            self._validate_request_converters()
        # Set via set_scenario_result_id() by the ScenarioRunner
        # before run_async. When set, each persisted AttackResult is linked to
        # the scenario via the attribution_parent_id foreign key on
        # AttackResultEntry.
        self._scenario_result_id: str | None = None

        logger.info(
            f"Initialized atomic attack with {len(self._seed_groups)} seed groups, "
            f"attack type: {type(self._attack_technique.attack).__name__}"
        )

    def set_scenario_result_id(self, scenario_result_id: str | None) -> None:
        """
        Bind this atomic attack to a scenario result for attribution.

        Called by ``ScenarioRunner`` before each
        ``run_async`` so persisted ``AttackResult`` rows carry the
        ``attribution_parent_id`` foreign key back to the scenario. Pass
        ``None`` to clear the binding (e.g. when running an atomic attack
        outside of a scenario).

        Args:
            scenario_result_id (str | None): The scenario result UUID this
                atomic attack belongs to, or ``None`` to detach.
        """
        self._scenario_result_id = scenario_result_id

    def _validate_request_converters(self) -> None:
        """Check each group's messages against the converters the built attack holds."""
        attack = self._attack_technique.attack
        configurations = attack.get_request_converters()
        # What gets sent isn't known here if the attack reads the group in its own way, or each group has overrides.
        if (
            not configurations
            or attack.params_type not in (AttackParameters, PromptSendingAttackParameters)
            or self._attack_execute_params.get("field_overrides")
        ):
            return
        for prepared in self._prepared_seed_groups.values():
            validate_request_converters(
                configurations=configurations,
                seed_group=prepared.seed_group,
                history_roles=attack.get_prepended_conversation_config().apply_converters_to_roles,
                overrides=self._attack_execute_params,
            )

    def _validate_unique_objective_hashes(self) -> None:
        """
        Ensure each seed group in this atomic attack has a unique objective hash.

        Within a single ``AtomicAttack`` (one ``atomic_attack_name``, one
        technique), the objective text identifies a unit of work. Duplicates
        would mean two indistinguishable rows on the write side, which makes
        resume reconciliation ambiguous — the hash-based resume key treats a
        set of hashes as already-done, with no way to distinguish which of two
        duplicate rows is "the one" that is still outstanding.

        The hash is currently derived from objective text only. A future
        iteration may hash the full ``SeedGroup`` (minus technique-specific
        fields) so two seed groups that share an objective string but differ
        in other inputs can coexist in one atomic attack.

        Raises:
            ValueError: If two seed groups share the same ``objective_sha256``.
        """
        seen: dict[str, int] = {}
        for sg in self._seed_groups:
            if sg.objective is None:
                continue
            sha = to_sha256(sg.objective.value)
            if sha in seen:
                raise ValueError(
                    f"AtomicAttack '{self.atomic_attack_name}' has duplicate objective hash "
                    f"{sha[:12]}... across seed_groups; each (objective, technique) pair must be unique."
                )
            seen[sha] = 1

    @property
    def attack_technique(self) -> AttackTechnique:
        """The attack technique for this atomic attack."""
        return self._attack_technique

    @property
    def technique_name(self) -> str | None:
        """Catalog name of the technique that built this attack."""
        return self._technique_name

    @property
    def adversarial_chat(self) -> PromptTarget | None:
        """The chat target this attack uses to generate simulated conversations, when supplied."""
        return self._adversarial_chat

    @property
    def group_kind(self) -> ScenarioRunPlanGroupKind:
        """What this group runs, as recorded in the scenario's run plan."""
        return self._group_kind

    @property
    def trial_index(self) -> int | None:
        """Which trial this attack is, from 1, in a run that sends each objective more than once; else None."""
        return self._trial_index

    def for_trial(self, *, trial_index: int) -> AtomicAttack:
        """
        Copy this attack as one trial of a run that sends each objective several times.

        The copy shares the technique and seed groups. Its name gains a ``_trial_{n}`` suffix, so
        each trial is its own unit for progress, resume, and results, under the same display group.

        Args:
            trial_index (int): The trial number, from 1.

        Returns:
            AtomicAttack: The trial's attack.
        """
        trial = copy.copy(self)
        trial.atomic_attack_name = f"{self.atomic_attack_name}_trial_{trial_index}"
        trial._trial_index = trial_index
        return trial

    def to_sequential_child(self, *, seed_group: AttackSeedGroup) -> SequentialChildAttack:
        """
        Package this attack on one of its seed groups as an attempt of a ``SequentialAttack``.

        Args:
            seed_group (AttackSeedGroup): The seed group.

        Returns:
            SequentialChildAttack: The attempt, which sends and records what this attack would.
        """
        is_baseline = self._group_kind is ScenarioRunPlanGroupKind.BASELINE
        child = self._attack_technique.to_sequential_child(
            seed_group=seed_group,
            adversarial_chat=self._adversarial_chat,
            memory_labels=self._memory_labels,
            technique_name="baseline" if is_baseline else self._technique_name or self.atomic_attack_name,
        )
        return replace(child, execute_params=self._attack_execute_params)

    @property
    def objective_scorer_binding(self) -> ScenarioRunPlanScorerBinding | None:
        """The pool selection behind this group's objective scorer, or None for single-scorer runs."""
        return self._objective_scorer_binding

    @property
    def objective_scorer_selection(self) -> ScorerSelection | None:
        """The pool selection behind this group's objective scorer, or None for single-scorer runs."""
        return self._objective_scorer_selection

    @property
    def technique_eval_hash(self) -> str:
        """
        Behavioral evaluation hash for this atomic attack's technique configuration.

        Builds an ``AtomicAttack`` identifier from this attack's technique
        (without any seed group) and runs it through
        ``AtomicAttackEvaluationIdentifier`` so target/scorer/seed-identifier
        noise is stripped per the standard atomic-attack eval rules. The
        result is stable across resume runs and across different seed groups,
        which is what makes it usable as the resume disambiguator alongside
        ``atomic_attack_name``. The adversarial chat that generates simulated
        conversations is included through
        ``simulated_conversation_adversarial_chat_eval_hash``.
        """
        return AtomicAttackEvaluationIdentifier(self._build_identifier(seed_group=None)).eval_hash

    @property
    def simulated_conversation_adversarial_chat_eval_hash(self) -> str | None:
        """
        Behavioral eval hash of the adversarial chat that generates simulated conversations.

        ``None`` unless a prepared execution group has a simulated conversation and an
        adversarial chat was supplied. An adversarial chat configured on the attack strategy itself is part
        of the strategy's identifier instead.
        """
        return self._simulated_conversation_adversarial_chat_eval_hash

    def _build_identifier(self, *, seed_group: AttackSeedGroup | None) -> AtomicAttackIdentifier:
        """
        Build this attack's composite identifier for a source seed group.

        Args:
            seed_group (AttackSeedGroup | None): The source seed group, or ``None`` for
                the seed-independent technique identity.

        Returns:
            AtomicAttackIdentifier: The composite identifier.
        """
        return AtomicAttackIdentifier.build(
            technique_identifier=self._attack_technique.get_identifier(),
            seed_group=seed_group,
            simulated_conversation_adversarial_chat_eval_hash=self._simulated_conversation_adversarial_chat_eval_hash,
        )

    @property
    def logical_group_id(self) -> str:
        """
        The stable identity of this planned atomic-attack group.

        The run plan, the workers' active-group tracking, and adaptation metadata all use this ID.
        """
        return compute_atomic_group_id(
            atomic_attack_name=self.atomic_attack_name,
            technique_eval_hash=self.technique_eval_hash,
            objective_scorer_binding=self._objective_scorer_binding,
        )

    @property
    def objectives(self) -> list[str]:
        """
        The objectives from the seed groups.

        Returns:
            list[str]: List of objectives from all seed groups.
        """
        return [sg.objective.value for sg in self._seed_groups if sg.objective is not None]

    @property
    def seed_groups(self) -> list[AttackSeedGroup]:
        """
        A copy of the seed groups list for this atomic attack.

        Returns:
            list[AttackSeedGroup]: A copy of the seed groups list.
        """
        return list(self._seed_groups)

    @property
    def seed_group_adaptations(self) -> dict[str, str]:
        """Applied adaptations keyed by the retained original group's logical ID."""
        return {
            group.logical_id: prepared.adaptation
            for group in self._seed_groups
            if (prepared := self._prepared_seed_groups[group.logical_id]).adaptation is not None
        }

    def get_targets(self) -> list[PromptTarget]:
        """
        Get every target this atomic attack sends to.

        These are its attack's targets for each remaining seed group and, when a remaining seed group has a
        simulated conversation, the adversarial chat that generates it (see
        ``AttackExecutor.get_seed_group_targets``).

        Returns:
            list[PromptTarget]: The distinct targets, the objective target first.
        """
        return AttackExecutor.get_seed_group_targets(
            attack=self._attack_technique.attack,
            seed_groups=[self._prepared_seed_groups[group.logical_id].seed_group for group in self._seed_groups],
            adversarial_chat=self._adversarial_chat,
            overrides=self._attack_execute_params,
        )

    def drop_seed_groups_with_hashes(self, *, hashes: set[str]) -> None:
        """
        Drop seed groups whose ``objective_sha256`` is in ``hashes``.

        This is the resume filter: within an atomic attack, ``objective_sha256``
        is the stable identity (enforced unique by ``__init__``). Content-derived
        keys are robust to reordering and resampling, so resume produces the
        right remaining-work set even when ``get_seed_groups()`` is rebuilt
        from scratch on each ``run_async()``.

        Args:
            hashes (set[str]): SHA256 hashes of objective text for seed groups
                to drop (typically those that have already produced a
                non-error ``AttackResult``).
        """
        self._seed_groups = [
            sg for sg in self._seed_groups if sg.objective is None or to_sha256(sg.objective.value) not in hashes
        ]

    def keep_seed_groups_with_hashes(self, *, hashes: set[str]) -> set[str]:
        """
        Keep only seed groups whose ``objective_sha256`` is in ``hashes``.

        Deprecated: resume used this to replay the originally-sampled subset. A scenario run now
        stores the seed groups it planned and resumes from them, so nothing needs to filter.

        Args:
            hashes (set[str]): SHA256 hashes of objective text for seed
                groups to keep.

        Returns:
            set[str]: The hashes that were actually retained (intersection of
            ``hashes`` and the current seed_groups' hashes). The caller can
            union these across atomic attacks to detect persisted hashes that
            no longer exist in the dataset.
        """
        print_deprecation_message(
            old_item="AtomicAttack.keep_seed_groups_with_hashes",
            new_item="the seed groups a scenario run stores for resume",
            removed_in="1.4.0",
        )
        retained: set[str] = set()
        new_groups: list[AttackSeedGroup] = []
        for sg in self._seed_groups:
            if sg.objective is None:
                continue
            sha = to_sha256(sg.objective.value)
            if sha in hashes:
                retained.add(sha)
                new_groups.append(sg)
        self._seed_groups = new_groups
        return retained

    async def run_async(
        self,
        *,
        executor: AttackExecutor | None = None,
        return_partial_on_failure: bool = True,
        **attack_params: Any,
    ) -> AttackExecutorResult[AttackResult]:
        """
        Execute the atomic attack against all seed groups.

        This method uses ``AttackExecutor`` to run the configured attack against
        all seed groups. Concurrency is owned by the executor: pass a shared
        ``AttackExecutor`` instance to share a single budget across multiple
        atomic attacks (this is how ``Scenario`` parallelizes them).
        Source identity and adaptation metadata are passed to the executor before
        completed or failed results are persisted.

        When return_partial_on_failure=True (default), this method will return
        an AttackExecutorResult containing both completed results and incomplete
        objectives (those that didn't finish execution due to exceptions). This allows
        scenarios to save progress and retry only the incomplete objectives.

        Note: "completed" means the execution finished, not that the attack objective
        was achieved. "incomplete" means execution didn't finish (threw an exception).

        Args:
            executor (AttackExecutor | None): Optional ``AttackExecutor`` to run the
                attack with. When provided, its concurrency budget is used and is
                shared with anything else holding a reference to it. When ``None``,
                a fresh ``AttackExecutor(max_concurrency=1)`` is created for this call.
            return_partial_on_failure (bool): If True, returns partial results even when
                some objectives don't complete execution. If False, raises an exception on
                any execution failure. Defaults to True.
            **attack_params: Execution inputs overriding constructor-supplied defaults for this call.
                Memory labels merge with existing labels; call-time values win on shared keys.

        Returns:
            AttackExecutorResult[AttackResult]: Result containing completed attack results and
                incomplete objectives (those that didn't finish execution).

        Raises:
            ValueError: If inputs replace owned executor arguments, or execution fails completely
                and return_partial_on_failure=False.
        """
        if executor is None:
            executor = AttackExecutor(max_concurrency=1)

        execution_params = {**self._attack_execute_params, **attack_params}
        memory_labels = {**self._memory_labels, **(execution_params.pop("memory_labels", None) or {})}
        reserved = execution_params.keys() & {
            "attack",
            "seed_groups",
            "adversarial_chat",
            "objective_scorer",
            "return_partial_on_failure",
            "attribution",
            "attributions",
            "atomic_attack_identifier",
            "atomic_attack_identifiers",
            "result_metadata",
        }
        if reserved:
            raise ValueError(f"AtomicAttack owns these executor arguments: {sorted(reserved)}")

        logger.info(
            f"Starting atomic attack execution with {len(self._seed_groups)} seed groups "
            f"(executor max_concurrency={getattr(executor, '_max_concurrency', 'unknown')})"
        )

        try:
            technique = self._attack_technique
            technique_eval_hash = self.technique_eval_hash
            execution_seed_groups = [
                self._prepared_seed_groups[group.logical_id].seed_group.model_copy(deep=True)
                for group in self._seed_groups
            ]
            result_identifiers: list[AtomicAttackIdentifier] = []
            result_metadata: list[dict[str, Any]] = []
            for source_group in self._seed_groups:
                identifier = self._build_identifier(seed_group=source_group)
                result_identifiers.append(
                    AtomicAttackIdentifier.from_component_identifier(identifier.with_eval_hash(technique_eval_hash))
                )
                adaptation = self._prepared_seed_groups[source_group.logical_id].adaptation
                result_metadata.append(
                    {
                        "seed_group_adaptation": {
                            "source_seed_group_id": source_group.logical_id,
                            "technique_eval_hash": technique_eval_hash,
                            "adaptation": adaptation,
                        }
                    }
                    if adaptation is not None
                    else {}
                )

            attributions: list[AttackResultAttribution] | None = None
            if self._scenario_result_id is not None:
                attributions = [
                    AttackResultAttribution(
                        parent_id=self._scenario_result_id,
                        parent_collection=self.atomic_attack_name,
                        parent_eval_hash=technique_eval_hash,
                        seed_group_id=seed_group.logical_id,
                    )
                    for seed_group in self._seed_groups
                ]

            untyped_results = await executor.execute_attack_from_seed_groups_async(
                attack=technique.attack,
                seed_groups=execution_seed_groups,
                adversarial_chat=self._adversarial_chat,
                memory_labels=memory_labels,
                return_partial_on_failure=return_partial_on_failure,
                attributions=attributions,
                atomic_attack_identifiers=result_identifiers,
                result_metadata=result_metadata,
                **execution_params,
            )
            completed_results: list[AttackResult] = []
            for result in untyped_results.completed_results:
                if not isinstance(result, AttackResult):
                    raise ValueError(f"Attack returned unsupported result type: {type(result).__name__}")
                completed_results.append(result)
            results = AttackExecutorResult[AttackResult](
                completed_results=completed_results,
                incomplete_objectives=untyped_results.incomplete_objectives,
                input_indices=untyped_results.input_indices,
                incomplete_result_ids=untyped_results.incomplete_result_ids,
            )

            # Log completion status
            if results.has_incomplete:
                logger.warning(
                    f"Atomic attack execution completed with {len(results.completed_results)} completed "
                    f"and {len(results.incomplete_objectives)} incomplete objectives"
                )
            else:
                logger.info(
                    f"Atomic attack execution completed successfully with {len(results.completed_results)} results"
                )

            return results

        except Exception as e:
            logger.error(f"Atomic attack '{self.atomic_attack_name}' execution failed: {str(e)}")
            raise ValueError(f"Failed to execute atomic attack '{self.atomic_attack_name}': {str(e)}") from e
