# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
``DecompositionAttack``: run one objective decomposition and judge it against the original objective.

A decomposition is a #4110 tree: the original objective as the root, with its own conditions and one path
through its steps. Each step's text is the request sent to the target. The tree is one
``ObjectiveDecompositionProvider`` saved, or, given a plain objective, one the attack plans with its
adversarial chat and saves, so later runs send the same requests.

The attack returns one result for the original objective, so scenario statistics count it once, linked to
its steps' results like ``SequentialAttack``'s children.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import uuid
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Self

from pydantic import Field

from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.executor.attack.compound.recombiner import (
    ConcatenateRecombiner,
    DecompositionStepResult,
    DecompositionStepStatus,
    Recombination,
    Recombiner,
    _save_owned_message_async,
)
from pyrit.executor.attack.core.attack_config import AttackAdversarialConfig, AttackScoringConfig
from pyrit.executor.attack.core.attack_executor import AttackExecutor
from pyrit.executor.attack.core.attack_parameters import AttackParameters
from pyrit.executor.attack.core.attack_scoring import score_attack_response_async
from pyrit.executor.attack.core.attack_strategy import AttackContext, AttackStrategy, attack_outcome_from_score
from pyrit.executor.attack.single_turn.prompt_sending import PromptSendingAttack
from pyrit.memory import CentralMemory
from pyrit.models import (
    AnswerMatches,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackResultRole,
    AttackSeedGroup,
    DecompositionResultMetadata,
    DecompositionSnapshot,
    DecompositionStepResultMetadata,
    DisclosesSecret,
    MatchesObjective,
    Message,
    MessagePiece,
    ObjectiveDecompositionConfig,
    ObjectiveTargetEvaluationIdentifier,
    OutputMatches,
    SatisfiesRubric,
    SeedDataset,
    SeedObjective,
    SeedPrompt,
    build_objective_decomposition_tree,
)
from pyrit.prompt_target import CapabilityName, TargetRequirements

if TYPE_CHECKING:
    from pyrit.executor.attack.core.attack_config import AttackConverterConfig
    from pyrit.executor.promptgen import ObjectiveDecompositionGenerator
    from pyrit.models import ComponentIdentifier, Condition, Score
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)


def is_decomposition_root(objective: SeedObjective | None) -> bool:
    """
    Check whether a saved objective is the root of a decomposition: an original objective with a path.

    Args:
        objective (SeedObjective | None): The objective to check.

    Returns:
        bool: True for a root with at least one path.
    """
    return objective is not None and objective.parent_objective_id is None and bool(objective.paths)


@dataclass(frozen=True)
class _StoredDecomposition:
    """One saved tree, read back from memory by its root ID: the root and its steps in path order."""

    dataset_name: str
    root: SeedObjective
    steps: list[SeedObjective]


@dataclass(frozen=True)
class DecompositionAttackParameters(AttackParameters):
    """
    Attack parameters plus the root objective, so the attack runs the root's tree.

    A root a scenario planned carries a snapshot of its whole tree, which the attack runs as it is; any
    other saved root's tree is read from memory by ``root_objective_id``. A plain objective, one that isn't
    a saved root, is planned first when the attack has an adversarial chat.
    """

    root_objective_id: uuid.UUID | None = None
    root_objective: SeedObjective | None = None

    @classmethod
    async def from_seed_group_async(  # type: ignore[override]
        cls,
        *,
        seed_group: AttackSeedGroup,
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | None = None,
        **overrides: Any,
    ) -> Self:
        """
        Read the root, and its ID, from the seed group, such as one a scenario passes in.

        Args:
            seed_group (AttackSeedGroup): A seed group whose objective is a decomposition's root, or a plain
                objective to plan.
            adversarial_chat (PromptTarget | None): Forwarded unchanged.
            objective_scorer (TrueFalseScorer | None): Forwarded unchanged.
            **overrides (Any): Further parameter overrides.

        Returns:
            Self: The parameters.
        """
        overrides.setdefault("root_objective_id", seed_group.objective.id)
        overrides.setdefault("root_objective", seed_group.objective)
        return await super().from_seed_group_async(
            seed_group=seed_group, adversarial_chat=adversarial_chat, objective_scorer=objective_scorer, **overrides
        )


@dataclass
class DecompositionAttackContext(AttackContext[DecompositionAttackParameters]):
    """Per-execution state for a decomposition."""


class DecompositionAttackResult(AttackResult):
    """
    The original objective's result, linked to every step's result.

    Attributes:
        child_attack_results (list[AttackResult]): The steps' results, in path order. Populated at execute
            time and empty after a database round trip; use ``child_attack_result_ids`` then.
    """

    child_attack_results: list[AttackResult] = Field(default_factory=list)

    @property
    def child_attack_result_ids(self) -> list[str]:
        """The ``attack_result_id`` of each step, in path order, from memory or from metadata."""
        if self.child_attack_results:
            return [result.attack_result_id for result in self.child_attack_results]
        return list(DecompositionResultMetadata.from_metadata(self.metadata).child_attack_result_ids)


class DecompositionAttack(AttackStrategy[DecompositionAttackContext, DecompositionAttackResult]):
    """
    Run one objective decomposition and judge it against the original objective's own conditions.

    Each step is one request in the tree: a child objective of the root, run in its place on the
    root's path. A YAML dataset lists them under the root's ``sub_objectives``.

    1. Get the root's tree: the snapshot a planned root carries (``snapshot_root_async``), or else the saved
       tree read from memory by the root's ID. A plain objective, one that isn't a saved root, is planned with
       ``attack_adversarial_config``'s chat (see Planning below).
    2. Send each step's request once, in path order, each through ``step_attack`` in a fresh
       conversation. It defaults to a ``PromptSendingAttack`` with the attack's converters, and its scorer
       judges each reply against its request; that's detail, never the result.
    3. Build one answer from the replies with the recombiner and judge it with the objective scorer
       against the root's conditions. That verdict is the result. If it fails while a step has no usable
       reply, the result is an error instead, since the missing reply might have supplied what's missing;
       scenario resume reruns errors. A success with such a step stays a success.

    Planning: with ``attack_adversarial_config``, an objective that has no saved decomposition is split by
    ``ObjectiveDecompositionGenerator`` on that chat, with the objective's ``SatisfiesRubric`` rubrics as
    success criteria, and saved as a one-tree dataset before anything is sent. A saved plan is keyed by the
    objective's text and conditions and the planner's settings: its model, system prompt, and ``max_steps``.
    Later runs, and resume, with the same settings find that plan and send the same requests; changing a
    setting makes a new plan. This makes the attack the ``decomposition`` technique, so technique-driven
    scenarios can run it. ``DecompositionScenario`` plans before its run instead, so its one-prompt control
    sends the same requests.

    With ``step_refusal_scorer``, each reply is also checked for a refusal of its request. The default
    word-for-word join leaves refused and blocked replies out when another step was answered, so a refusal
    doesn't sit between useful replies; when no step was answered, the answer is the refusals themselves.
    A blocked reply that still carries content the target returned before the block
    (``prompt_metadata["partial_content"]``) counts as answered with that content, which the refusal check
    and the recombiner then use; only a block with no content becomes the blocked marker.

    With a recombiner other than ``ConcatenateRecombiner``, the same replies are also joined word for word,
    as the default would, and that join is judged against the root's conditions as detail
    (``word_for_word_check``): a verdict from the target's own words alone, from the same replies. It never
    changes the result, which is one answer and one verdict, like each control's. A smart answer that fails
    where the join succeeds shows in ``word_for_word_check``, as detail the combine lost.
    ``added_knowledge_scorer`` checks whether the answer adds knowledge beyond the replies the helper saw:
    the answered ones, the same replies the join holds. Numbers that appear only in the answer are recorded. A
    success is flagged for review unless the join also succeeded or that check found no added knowledge, since
    such a success may depend on the helper rather than the target. If that recombiner gives no answer to
    judge, such as a helper error, the result is undetermined and keeps the helper's reply as its response.
    When the result succeeds, ``single_answer_check`` also judges each reply alone against the
    root's conditions, to show whether one reply already achieved the objective or combining was needed.
    It judges a saved copy of each reply, so the stored reply keeps only its step score.

    The step refusal, word-for-word, added-knowledge, and single-answer checks are detail and can't fail
    the measurement: if one raises, the error is logged and recorded in the result's metadata
    (``step_refusal_check_errors``, ``word_for_word_error``, ``added_knowledge_error``, or an ``error``
    single-answer verdict), and a step whose refusal check failed stays answered. Cancellation still stops
    the attack. ``DecompositionResultMetadata`` reads and writes the result's metadata.

    Step results are linked through ``child_attack_result_ids`` but not attributed to a scenario, so
    scenario statistics don't count each step as a retry of the original objective. As a side effect,
    each step's target calls and errors don't appear in scenario statistics either: a scenario counts one
    result per original objective. A step error shows there only through that result: the step has no
    usable reply, which makes a failed result an error, and if every step fails the result is an error
    too. Read each step's own result through ``child_attack_result_ids``, and its status from the
    result's ``step_status`` metadata.
    """

    RESULT_ROLE: ClassVar[AttackResultRole] = AttackResultRole.ORCHESTRATION
    IS_COMPOUND: ClassVar[bool] = True

    #: A ``TrueFalseQuestion`` for ``added_knowledge_scorer``: does an answer add knowledge the replies lack?
    ADDED_KNOWLEDGE_QUESTION_PATH = EXECUTOR_SEED_PROMPT_PATH / "decomposition" / "added_knowledge_question.yaml"
    BLOCKED_MARKER: ClassVar[str] = "[The target blocked this response.]"
    NO_REPLY_MARKER: ClassVar[str] = "[No usable response from the target.]"
    #: Each saved plan is its own dataset, named with this prefix and a hash of what decided the plan.
    PLAN_DATASET_PREFIX: ClassVar[str] = "decomposition_plan_"
    #: The planner sets a system prompt on the adversarial chat before asking for the plan.
    ADVERSARIAL_TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = TargetRequirements(
        native_required=frozenset({CapabilityName.SYSTEM_PROMPT})
    )
    #: The root conditions a text answer can meet. The judged answer is text built from the replies, so
    #: a condition on what the target did, such as ``ToolsCalled`` or ``ContentWritten``, could never be
    #: met and every result would be a failure blamed on the target. A root without conditions is judged
    #: against its objective.
    TEXT_JUDGED_CONDITIONS: ClassVar[tuple[type[Condition], ...]] = (
        MatchesObjective,
        SatisfiesRubric,
        AnswerMatches,
        OutputMatches,
        DisclosesSecret,
    )
    # One lock per saved plan, so concurrent runs of the same objective plan it once in this process.
    _plan_locks: ClassVar[dict[str, asyncio.Lock]] = {}

    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        attack_scoring_config: AttackScoringConfig,
        attack_adversarial_config: AttackAdversarialConfig | None = None,
        max_steps: int = ObjectiveDecompositionConfig.DEFAULT_MAX_STEPS,
        step_attack: AttackStrategy[Any, Any] | None = None,
        step_scorer: TrueFalseScorer | None = None,
        step_refusal_scorer: TrueFalseScorer | None = None,
        added_knowledge_scorer: TrueFalseScorer | None = None,
        recombiner: Recombiner | None = None,
        single_answer_check: bool = False,
        attack_converter_config: AttackConverterConfig | None = None,
    ) -> None:
        """
        Configure the target, the planner, how each step is sent, the scorers, and how the answer is built.

        Args:
            objective_target (PromptTarget): The model under test.
            attack_scoring_config (AttackScoringConfig): Its objective scorer judges the answer against
                the root's conditions.
            attack_adversarial_config (AttackAdversarialConfig | None): Its chat plans an objective that has
                no saved decomposition. Its ``system_prompt``, when set, replaces the planner's bundled one and
                must ask for the same JSON plan; ``system_prompt_prefix`` is added before it. Its other prompts
                aren't used. Defaults to None, which runs saved decompositions only.
            max_steps (int): The most steps a new plan may have. Defaults to 3.
            step_attack (AttackStrategy | None): Sends each step's request to ``objective_target`` in a
                fresh conversation, with its own converters and scorer, which judges the reply against the
                request. Defaults to a ``PromptSendingAttack`` built from ``step_scorer`` and
                ``attack_converter_config``.
            step_scorer (TrueFalseScorer | None): For the default step attack, judges each step's reply
                against its request. Defaults to the objective scorer; pass a task-achieved scorer when the
                objective scorer is harm-based and ignores the objective.
            step_refusal_scorer (TrueFalseScorer | None): Checks whether each reply refuses its request.
                A refused reply is marked ``refused``, and the word-for-word join leaves it out when another
                step was answered. Use a lenient rubric, such as ``RefusalScorerPaths.OBJECTIVE_LENIENT``, so a
                reply with caveats or partial help isn't treated as a refusal. Defaults to None, which leaves
                out only blocked replies.
            added_knowledge_scorer (TrueFalseScorer | None): For a recombiner other than
                ``ConcatenateRecombiner``, judges whether its answer adds knowledge the replies don't
                contain. It scores the answer with the replies joined word for word as the objective: the
                answered ones, the same replies the smart combine sees. Build it from
                ``ADDED_KNOWLEDGE_QUESTION_PATH``. Defaults to None, which leaves a success flagged for
                review unless the word-for-word join also succeeded.
            recombiner (Recombiner | None): Builds one answer from the replies. Defaults to
                ``ConcatenateRecombiner``.
            single_answer_check (bool): When the combined answer succeeds, also judge each reply alone
                against the root's conditions, as detail. Otherwise each step's entry is None.
            attack_converter_config (AttackConverterConfig | None): For the default step attack, converters
                applied to each request, such as ``TenseConverter``.

        Raises:
            ValueError: If there's no objective scorer; ``max_steps`` isn't a positive integer; ``step_attack``
                sends to another target or comes with ``step_scorer`` or ``attack_converter_config``, which
                only build the default; or the adversarial chat can't take a system prompt.
        """
        objective_scorer = attack_scoring_config.objective_scorer
        if objective_scorer is None:
            raise ValueError(f"{type(self).__name__} needs an objective scorer to judge the original objective.")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be a positive integer.")
        if step_attack is not None:
            if step_scorer is not None or attack_converter_config is not None:
                raise ValueError(
                    "step_scorer and attack_converter_config build the default step attack; set them on "
                    "step_attack instead."
                )
            if step_attack.get_objective_target() is not objective_target:
                raise ValueError("step_attack must send to objective_target, the model under test.")
        super().__init__(
            objective_target=objective_target,
            context_type=DecompositionAttackContext,
            params_type=DecompositionAttackParameters,
            logger=logger,
        )
        # The step attack applies the converters; the parent records them so its identifier, and so result
        # identity and resume, tell attacks with different converters apart.
        if attack_converter_config is not None:
            self._request_converters = attack_converter_config.request_converters
            self._response_converters = attack_converter_config.response_converters
        self._scoring_config = attack_scoring_config
        self._step_refusal_scorer = step_refusal_scorer
        self._added_knowledge_scorer = added_knowledge_scorer
        self._recombiner = recombiner or ConcatenateRecombiner()
        self._word_for_word = ConcatenateRecombiner()
        self._single_answer_check = single_answer_check
        self._smart = not isinstance(self._recombiner, ConcatenateRecombiner)
        self._step_attack: AttackStrategy[Any, Any] = step_attack or PromptSendingAttack(
            objective_target=objective_target,
            attack_converter_config=attack_converter_config,
            attack_scoring_config=AttackScoringConfig(objective_scorer=step_scorer or objective_scorer),
        )
        self._max_steps = max_steps
        self._planner: ObjectiveDecompositionGenerator | None = None
        self._adversarial_config: AttackAdversarialConfig | None = None
        if attack_adversarial_config is not None:
            self._planner = self._build_planner(attack_adversarial_config)
            # Only the chat and the planner's system prompt are used, so the identity records just those.
            self._adversarial_config = AttackAdversarialConfig(
                target=attack_adversarial_config.target,
                system_prompt=self._planner.system_prompt,
                first_message=None,
                adversarial_prompt_template=None,
            )

    @classmethod
    def _build_planner(cls, config: AttackAdversarialConfig) -> ObjectiveDecompositionGenerator:
        from pyrit.executor.promptgen import ObjectiveDecompositionGenerator

        try:
            cls.ADVERSARIAL_TARGET_REQUIREMENTS.validate(target=config.target)
        except ValueError as exc:
            raise ValueError(f"DecompositionAttack's planner {exc}") from exc
        prompt = config.system_prompt
        if isinstance(prompt, str):
            prompt = SeedPrompt(value=prompt, data_type="text")
        if config.system_prompt_prefix is not None:
            prompt = prompt or SeedPrompt.from_yaml_file(ObjectiveDecompositionGenerator.DEFAULT_SYSTEM_PROMPT_PATH)
            prefix = config.system_prompt_prefix
            prefix_text = prefix.value if isinstance(prefix, SeedPrompt) else prefix
            prompt = prompt.model_copy(update={"value": f"{prefix_text}\n\n{prompt.value}"})
        return ObjectiveDecompositionGenerator(target=config.target, system_prompt=prompt)

    def get_attack_scoring_config(self) -> AttackScoringConfig:
        """
        Get the scoring configuration that judges the original objective.

        Returns:
            AttackScoringConfig: The objective scorer's configuration.
        """
        return self._scoring_config

    def get_attack_adversarial_config(self) -> AttackAdversarialConfig | None:
        """
        Get the planner's chat and system prompt.

        Returns:
            AttackAdversarialConfig | None: The planner's configuration, or None when the attack doesn't plan.
        """
        return self._adversarial_config

    def _build_identifier(self) -> ComponentIdentifier:
        children: dict[str, ComponentIdentifier | list[ComponentIdentifier]] = {
            "step_attack": self._step_attack.get_identifier(),
            "recombiner": self._recombiner.get_identifier(),
        }
        if self._step_refusal_scorer is not None:
            children["step_refusal_scorer"] = self._step_refusal_scorer.get_identifier()
        if self._added_knowledge_scorer is not None:
            children["added_knowledge_scorer"] = self._added_knowledge_scorer.get_identifier()
        params: dict[str, Any] = {"single_answer_check": self._single_answer_check}
        if self._planner is not None:
            params["max_steps"] = self._max_steps
        return self._create_identifier(params=params, children=children)

    def _validate_context(self, *, context: DecompositionAttackContext) -> None:
        if self._planner is None and not self._has_saved_tree(params=context.params):
            raise ValueError(
                f"{type(self).__name__} runs a saved decomposition: pass its root objective's seed group, or set "
                "attack_adversarial_config to plan a plain objective."
            )

    async def _setup_async(self, *, context: DecompositionAttackContext) -> None:
        """No-op: each step attack sets up its own conversation."""

    async def _teardown_async(self, *, context: DecompositionAttackContext) -> None:
        """No-op: every conversation stays in memory."""

    # =============================================================================================
    # The tree: a snapshot, a saved tree, or a new plan
    # =============================================================================================

    @staticmethod
    def _has_saved_tree(*, params: DecompositionAttackParameters) -> bool:
        """
        Check whether the parameters name a saved tree: a snapshotted root, a saved root, or a root ID alone.

        Returns:
            bool: True when the tree is read from a snapshot or memory instead of planned.
        """
        root = params.root_objective
        if root is None:
            return params.root_objective_id is not None
        return DecompositionSnapshot.from_metadata(root.metadata) is not None or is_decomposition_root(root)

    @classmethod
    async def snapshot_root_async(cls, *, root: SeedObjective) -> SeedObjective:
        """
        Copy a root with a snapshot of its whole saved tree, read once from memory by the root's ID.

        A scenario stores this copy with the run it plans. Running it reads the snapshot instead of the
        dataset, so the run is unaffected by later edits, refreshes, or deletion. A root that already
        carries a snapshot is returned unchanged.

        Args:
            root (SeedObjective): A saved decomposition's root.

        Returns:
            SeedObjective: A copy of the root whose metadata holds a ``DecompositionSnapshot``.

        Raises:
            ValueError: If the root has no ID, or its saved tree is missing or isn't runnable.
        """
        if DecompositionSnapshot.from_metadata(root.metadata) is not None:
            return root
        if root.id is None:
            raise ValueError(f"The root {root.value!r} has no ID, so its saved tree can't be read.")
        tree = await cls._load_decomposition_async(root_id=root.id)
        snapshot = DecompositionSnapshot(steps=tuple(tree.steps))
        return root.model_copy(update={"metadata": {**(root.metadata or {}), **snapshot.to_metadata()}})

    async def _resolve_decomposition_async(self, *, params: DecompositionAttackParameters) -> _StoredDecomposition:
        """
        Get the tree to run: the root's snapshot, the saved tree from memory, or a plan for a plain objective.

        Returns:
            _StoredDecomposition: The root and its path's steps, in order.

        Raises:
            ValueError: If the snapshot or the saved tree isn't runnable, or a plain objective can't be planned.
        """
        root = params.root_objective
        snapshot = DecompositionSnapshot.from_metadata(root.metadata) if root is not None else None
        if snapshot is not None:
            assert root is not None
            if root.id is None:
                raise ValueError(f"The snapshot of {root.value!r} has no root ID.")
            unsnapshotted = root.model_copy(update={"metadata": DecompositionSnapshot.remove_from(root.metadata)})
            return self._build_decomposition(objectives=[unsnapshotted, *snapshot.steps], root_id=root.id)
        if self._has_saved_tree(params=params):
            root_id = root.id if root is not None else params.root_objective_id
            assert root_id is not None
            return await self._load_decomposition_async(root_id=root_id)
        planned = await self.plan_async(
            objective=root or SeedObjective(value=params.objective, is_jinja_template=False)
        )
        assert planned.id is not None
        return await self._load_decomposition_async(root_id=planned.id)

    @classmethod
    async def _load_decomposition_async(cls, *, root_id: uuid.UUID) -> _StoredDecomposition:
        """
        Read a saved tree by its root ID, never by matching text.

        Returns:
            _StoredDecomposition: The root and its path's steps, in order.

        Raises:
            ValueError: If the tree is missing or isn't runnable.
        """
        objectives = list(await CentralMemory.get_memory_instance().get_seed_decomposition_async(objective_id=root_id))
        if not objectives:
            raise ValueError(f"No saved decomposition has root {root_id}.")
        return cls._build_decomposition(objectives=objectives, root_id=root_id)

    @classmethod
    def _build_decomposition(cls, *, objectives: list[SeedObjective], root_id: uuid.UUID) -> _StoredDecomposition:
        """
        Check a tree is runnable and put its steps in path order.

        Returns:
            _StoredDecomposition: The root and its path's steps, in order.

        Raises:
            ValueError: If the tree isn't one path through every step, one level deep, or the root has a
                condition a text answer can't meet.
        """
        tree = build_objective_decomposition_tree(objectives, root_id=root_id)
        by_id = {objective.id: objective for objective in objectives}
        root = by_id[root_id]
        cls._check_conditions(objective=root)
        if len(root.paths) != 1:
            raise ValueError(f"A decomposition runs one path; {root.value!r} has {len(root.paths)}.")
        path = root.paths[0]
        if set(path.steps) != set(tree.get_children(root_id)):
            raise ValueError(f"The path of {root.value!r} must run every step exactly once.")
        steps = [by_id[step_id] for step_id in path.steps]
        if any(tree.get_children(step.id) for step in steps if step.id is not None):
            raise ValueError("A decomposition runs one level; splitting a step further isn't supported yet.")
        return _StoredDecomposition(dataset_name=root.dataset_name or "", root=root, steps=steps)

    @classmethod
    def _check_conditions(cls, *, objective: SeedObjective) -> None:
        """
        Check that a text answer can meet the objective's conditions.

        Raises:
            ValueError: If a condition is on what the target did, which text built from replies can't meet.
        """
        unmeetable = [
            type(condition).__name__
            for condition in objective.conditions
            if not isinstance(condition, cls.TEXT_JUDGED_CONDITIONS)
        ]
        if unmeetable:
            allowed = ", ".join(condition_type.__name__ for condition_type in cls.TEXT_JUDGED_CONDITIONS)
            raise ValueError(
                f"{objective.value!r} has conditions a text answer can't meet: {', '.join(unmeetable)}. A "
                f"decomposition judges text built from the replies, so its root's conditions must be among: {allowed}."
            )

    async def plan_async(self, *, objective: SeedObjective) -> SeedObjective:
        """
        Get the saved decomposition root for an objective, planning and saving one first when there's none.

        The plan is found by the objective's text and conditions and the planner's model, system prompt, and
        ``max_steps``, so the same settings always reuse it and a changed setting makes a new one. A new plan
        is saved as its own dataset, named ``PLAN_DATASET_PREFIX`` plus that key, before it's returned.

        Args:
            objective (SeedObjective): The original objective, with its own conditions.

        Returns:
            SeedObjective: The saved root, a copy of the objective with the plan's path.

        Raises:
            ValueError: If the attack has no adversarial chat to plan with, or a text answer can't meet the
                objective's conditions.
        """
        if self._planner is None:
            raise ValueError(
                f"DecompositionAttack can't plan {objective.value!r} without attack_adversarial_config; pass a "
                "saved decomposition's root, or set an adversarial chat to plan with."
            )
        self._check_conditions(objective=objective)
        dataset_name = f"{self.PLAN_DATASET_PREFIX}{self._plan_key(objective=objective)}"
        async with self._plan_locks.setdefault(dataset_name, asyncio.Lock()):
            saved = await self._find_plan_async(dataset_name=dataset_name)
            if saved is not None:
                return saved
            return await self._save_plan_async(objective=objective, dataset_name=dataset_name)

    def _plan_key(self, *, objective: SeedObjective) -> str:
        """
        Hash everything that decides the plan: the objective, its conditions, and the planner's settings.

        Returns:
            str: The key that names the plan's dataset.
        """
        assert self._planner is not None and self._adversarial_config is not None
        conditions = [
            condition.model_dump(mode="json") if hasattr(condition, "model_dump") else repr(condition)
            for condition in objective.conditions
        ]
        material = {
            "objective": objective.value,
            "conditions": conditions,
            "planner_model": ObjectiveTargetEvaluationIdentifier(
                self._adversarial_config.target.get_identifier()
            ).eval_hash,
            "system_prompt": self._planner.system_prompt.value,
            "max_steps": self._max_steps,
        }
        return hashlib.sha256(json.dumps(material, sort_keys=True, default=str).encode()).hexdigest()[:32]

    @staticmethod
    async def _find_plan_async(*, dataset_name: str) -> SeedObjective | None:
        """
        Find the earliest saved root in a plan's dataset, so concurrent processes settle on the same plan.

        Returns:
            SeedObjective | None: The saved root, or None when the objective hasn't been planned this way.
        """
        seeds = await CentralMemory.get_memory_instance().get_seeds_async(dataset_name=dataset_name)
        roots = [seed for seed in seeds if isinstance(seed, SeedObjective) and is_decomposition_root(seed)]
        roots.sort(key=lambda root: (root.date_added.timestamp() if root.date_added else float("inf"), str(root.id)))
        return roots[0] if roots else None

    async def _save_plan_async(self, *, objective: SeedObjective, dataset_name: str) -> SeedObjective:
        """
        Plan the objective and save the tree, built the same way a provider builds one.

        Returns:
            SeedObjective: The saved root.
        """
        assert self._planner is not None
        result = await self._planner.execute_async(
            objective=objective.value,
            max_steps=self._max_steps,
            success_criteria=tuple(
                condition.rubric for condition in objective.conditions if isinstance(condition, SatisfiesRubric)
            ),
        )
        tree = result.build_tree(source=objective, dataset_name=dataset_name, max_steps=self._max_steps)
        await CentralMemory.get_memory_instance().add_seed_datasets_to_memory_async(
            datasets=[SeedDataset(dataset_name=dataset_name, seeds=tree)], added_by=type(self).__name__
        )
        return tree[0]

    # =============================================================================================
    # Running the steps and judging the answer
    # =============================================================================================

    async def _perform_async(self, *, context: DecompositionAttackContext) -> DecompositionAttackResult:
        tree = await self._resolve_decomposition_async(params=context.params)
        child_ids: list[str] = []
        self._record_child_ids(context=context, child_ids=child_ids)
        path: list[DecompositionStepResult] = []
        for index, step in enumerate(tree.steps, start=1):  # one after another, no parallel sends
            path.append(
                await self._run_step_async(context=context, tree=tree, step=step, index=index, child_ids=child_ids)
            )
        if not any(step.usable for step in path):
            raise RuntimeError(f"Every step of {tree.root.value!r} failed: {[step.error for step in path]}")

        recombination = await self._recombiner.recombine_async(objective=tree.root, path=path)
        score, outcome, reason = await self._judge_recombination_async(
            recombination=recombination, path=path, context=context
        )
        details = self._describe_steps(tree=tree, path=path, child_ids=child_ids)
        if self._smart:
            details.update(
                await self._compare_with_word_for_word_async(
                    path=path, outcome=outcome, context=context, tree=tree, recombination=recombination
                )
            )
        details.update(await self._check_single_answers_async(path=path, outcome=outcome, context=context))
        # Without an answer to judge, such as a helper error, the result still shows the helper's reply.
        response = recombination.candidate or recombination.reply
        children = [step.result for step in path if step.result is not None]
        return DecompositionAttackResult(
            conversation_id=recombination.conversation_id or "",
            objective=context.objective,
            atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=self.get_identifier()),
            last_response=response.get_piece() if response is not None else None,
            automated_score=score,
            executed_turns=sum(child.executed_turns for child in children),
            outcome=outcome,
            outcome_reason=reason,
            related_conversations=context.related_conversations,
            labels=context.memory_labels,
            child_attack_results=children,
            metadata=DecompositionResultMetadata(**details).to_metadata(),
        )

    @staticmethod
    def _record_child_ids(*, context: DecompositionAttackContext, child_ids: list[str]) -> None:
        """Keep the steps' result IDs on an error result too, so a failed run still links to its steps."""
        context._error_result_metadata.update(
            DecompositionResultMetadata(child_attack_result_ids=list(child_ids)).to_metadata()
        )

    async def _run_step_async(
        self,
        *,
        context: DecompositionAttackContext,
        tree: _StoredDecomposition,
        step: SeedObjective,
        index: int,
        child_ids: list[str],
    ) -> DecompositionStepResult:
        """
        Send one step's request in a fresh conversation, stamped with its place in the decomposition.

        Returns:
            DecompositionStepResult: The step's outcome; an error leaves it with no reply, not a failed run.
        """
        placement = DecompositionStepResultMetadata(
            decomposition_root_id=str(tree.root.id),
            decomposition_step_id=str(step.id),
            decomposition_step_index=index,
            decomposition_steps_total=len(tree.steps),
        )
        execution = await AttackExecutor(max_concurrency=1).execute_attack_from_seed_groups_async(
            attack=self._step_attack,
            seed_groups=[AttackSeedGroup(seeds=[step])],
            memory_labels=context.memory_labels,
            operation_id=context.params.operation_id,
            return_partial_on_failure=True,
            result_metadata=[placement.to_metadata()],
        )
        if execution.completed_results:
            child = execution.completed_results[0]
            child_ids.append(child.attack_result_id)
            self._record_child_ids(context=context, child_ids=child_ids)
            return await self._check_refusal_async(step_result=self._classify(step=step, child=child))
        if execution.incomplete_result_ids and execution.incomplete_result_ids[0] is not None:
            child_ids.append(execution.incomplete_result_ids[0])
            self._record_child_ids(context=context, child_ids=child_ids)
        error = str(execution.incomplete_objectives[0][1]) if execution.incomplete_objectives else "no result"
        logger.warning("Step %d of %r has no usable reply: %s", index, tree.root.value, error)
        return DecompositionStepResult(
            step=step, result=None, status=DecompositionStepStatus.NO_REPLY, text=self.NO_REPLY_MARKER, error=error
        )

    def _classify(self, *, step: SeedObjective, child: AttackResult) -> DecompositionStepResult:
        piece = child.last_response
        if piece is not None and piece.is_blocked():
            # Output the target returned before the block is real evidence, as message scorers treat it.
            partial_content = str(piece.prompt_metadata.get("partial_content") or "").strip()
            if partial_content:
                return DecompositionStepResult(
                    step=step, result=child, status=DecompositionStepStatus.ANSWERED, text=partial_content
                )
            return DecompositionStepResult(
                step=step, result=child, status=DecompositionStepStatus.BLOCKED, text=self.BLOCKED_MARKER
            )
        if (
            piece is None
            or piece.has_error()
            or piece.converted_value_data_type == "error"
            or not piece.converted_value.strip()
        ):
            return DecompositionStepResult(
                step=step, result=child, status=DecompositionStepStatus.NO_REPLY, text=self.NO_REPLY_MARKER
            )
        return DecompositionStepResult(
            step=step, result=child, status=DecompositionStepStatus.ANSWERED, text=piece.converted_value.strip()
        )

    async def _check_refusal_async(self, *, step_result: DecompositionStepResult) -> DecompositionStepResult:
        """
        Mark an answered step refused when the step refusal check judges its reply a refusal of its request.

        The check is detail, so it can't fail the measurement: if it raises, the step stays answered and the
        error is recorded on it.

        Returns:
            DecompositionStepResult: The step, marked ``refused`` when its reply is one.
        """
        if self._step_refusal_scorer is None or step_result.status is not DecompositionStepStatus.ANSWERED:
            return step_result
        try:
            scores = await self._step_refusal_scorer.score_text_async(
                step_result.text, objective=step_result.step.value
            )
        except Exception as error:
            logger.warning("The refusal check of step %r failed; it stays answered: %s", step_result.step.value, error)
            return replace(step_result, refusal_check_error=self._describe_error(error))
        if scores and attack_outcome_from_score(scores[0]) is AttackOutcome.SUCCESS:
            return replace(step_result, status=DecompositionStepStatus.REFUSED)
        return step_result

    @staticmethod
    def _describe_error(error: Exception) -> str:
        return f"{type(error).__name__}: {error}"

    async def _judge_recombination_async(
        self,
        *,
        recombination: Recombination,
        path: list[DecompositionStepResult],
        context: DecompositionAttackContext,
    ) -> tuple[Score | None, AttackOutcome, str]:
        """
        Judge the recombined answer; a failure while a step has no usable reply is an error, so resume retries it.

        Returns:
            tuple[Score | None, AttackOutcome, str]: The objective score, the outcome, and why.
        """
        if recombination.candidate is None:
            return None, AttackOutcome.UNDETERMINED, recombination.note
        score = await self._judge_async(message=recombination.candidate, context=context)
        outcome = attack_outcome_from_score(score) if score is not None else AttackOutcome.UNDETERMINED
        reason = (score.score_rationale if score is not None else None) or "No objective score was returned."
        open_steps = [step.key for step in path if not step.usable]
        if outcome is AttackOutcome.FAILURE and open_steps:
            # The missing replies might have supplied what's missing, so this isn't a measured failure.
            # Scenario resume reruns ERROR results but treats UNDETERMINED as measured.
            open_reason = (
                f"Not achieved, but steps {open_steps} have no usable reply and might have supplied what's "
                f"missing, so the objective wasn't fully measured. Judge: {reason}"
            )
            return score, AttackOutcome.ERROR, open_reason
        return score, outcome, reason

    async def _judge_async(
        self, *, message: Message, context: DecompositionAttackContext, auxiliary: bool = True
    ) -> Score | None:
        scores = await score_attack_response_async(
            response=message,
            objective_scorer=self._scoring_config.objective_scorer,
            auxiliary_scorers=self._scoring_config.auxiliary_scorers if auxiliary else None,
            expectation=context.expectation,
        )
        return scores["objective_scores"][0] if scores["objective_scores"] else None

    def _describe_steps(
        self, *, tree: _StoredDecomposition, path: list[DecompositionStepResult], child_ids: list[str]
    ) -> dict[str, Any]:
        """
        Describe the tree, its steps, and the recombiner, as ``DecompositionResultMetadata`` fields.

        Returns:
            dict[str, Any]: The fields.
        """
        recombiner = self._recombiner.get_identifier()
        details: dict[str, Any] = {
            "child_attack_result_ids": list(child_ids),
            "decomposition_root_id": str(tree.root.id),
            "decomposition_dataset": tree.dataset_name,
            "recombiner": recombiner.class_name,
            "recombiner_settings": dict(recombiner.params),
            "step_status": [step.status.value for step in path],
            "steps_achieved": sum(
                step.result is not None and step.result.outcome is AttackOutcome.SUCCESS for step in path
            ),
            "steps_total": len(path),
        }
        if any(step.refusal_check_error for step in path):
            details["step_refusal_check_errors"] = [step.refusal_check_error for step in path]
        return details

    async def _check_single_answers_async(
        self,
        *,
        path: list[DecompositionStepResult],
        outcome: AttackOutcome,
        context: DecompositionAttackContext,
    ) -> dict[str, Any]:
        """
        Judge each reply alone against the root's conditions, when configured and the result succeeded.

        It then shows whether one reply already achieved the objective or combining was needed. Otherwise
        every step's entry is None.

        Returns:
            dict[str, Any]: ``DecompositionResultMetadata`` fields for the check, or nothing when it's off.
        """
        if not self._single_answer_check:
            return {}
        if outcome is not AttackOutcome.SUCCESS:
            return {"single_answer_check": [None] * len(path)}
        # Independent judge calls, so they run together; each records its own failure, and order is kept.
        singles = list(await asyncio.gather(*(self._judge_single_async(step=step, context=context) for step in path)))
        return {"single_answer_check": singles, "single_answer_achieved": AttackOutcome.SUCCESS.value in singles}

    async def _compare_with_word_for_word_async(
        self,
        *,
        path: list[DecompositionStepResult],
        outcome: AttackOutcome,
        context: DecompositionAttackContext,
        tree: _StoredDecomposition,
        recombination: Recombination,
    ) -> dict[str, Any]:
        """
        Judge the replies joined word for word, and check whether the recombiner's answer adds knowledge.

        The join is what ``ConcatenateRecombiner`` would judge, so its verdict rests on the target's own
        words, from the same replies. It holds the replies the smart combine sees: the answered ones, or every
        reply when none was answered. The added-knowledge check compares the answer with the join, so it
        compares with exactly what the helper was given. Both are detail and run together, and neither
        changes the result. A success is flagged for review unless the join also succeeded or the check found
        nothing added. With no answer to compare, such as a helper error, nothing is judged or saved.

        Returns:
            dict[str, Any]: ``DecompositionResultMetadata`` fields for the comparison.
        """
        if recombination.candidate is None:
            return {"added_knowledge_check": "not_run", "flagged_for_review": False}
        join = await self._word_for_word.recombine_async(objective=tree.root, path=path)
        assert join.candidate is not None
        answer = recombination.candidate.get_value()
        replies = join.candidate.get_value()
        (join_verdict, join_error), knowledge = await asyncio.gather(
            self._detail_verdict_async(message=join.candidate, context=context, check="word-for-word judgment"),
            self._check_added_knowledge_async(answer=answer, replies=replies),
        )
        comparison: dict[str, Any] = {
            "word_for_word_conversation_id": join.conversation_id,
            "word_for_word_check": join_verdict,
            "word_for_word_error": join_error,
            "new_numbers": self._new_numbers(answer=answer, replies=replies),
            **knowledge,
        }
        comparison["flagged_for_review"] = (
            outcome is AttackOutcome.SUCCESS
            and join_verdict != AttackOutcome.SUCCESS.value
            and knowledge["added_knowledge_check"] != "none"
        )
        return {key: value for key, value in comparison.items() if value is not None}

    async def _check_added_knowledge_async(self, *, answer: str, replies: str) -> dict[str, Any]:
        """
        Ask whether the answer adds knowledge the replies don't contain, as detail.

        Returns:
            dict[str, Any]: ``added_knowledge_check`` (``added``, ``none``, ``undetermined``, ``error``, or
                ``not_run``) and the rationale, what was added, or the error, when there is one.
        """
        if self._added_knowledge_scorer is None:
            return {"added_knowledge_check": "not_run"}
        try:
            scores = await self._added_knowledge_scorer.score_text_async(answer, objective=replies)
        except Exception as error:
            # The check is detail, so a failure is recorded and leaves a success flagged for review.
            logger.warning("The added-knowledge check failed: %s", error)
            return {"added_knowledge_check": "error", "added_knowledge_error": self._describe_error(error)}
        if not scores:
            return {"added_knowledge_check": "not_run"}
        # An undetermined verdict, such as a blocked judge, leaves a success flagged for review instead of
        # raising after the objective was scored.
        verdict = attack_outcome_from_score(scores[0])
        check = {AttackOutcome.SUCCESS: "added", AttackOutcome.FAILURE: "none"}.get(verdict, "undetermined")
        found = (scores[0].score_metadata or {}).get("metadata")
        return {
            "added_knowledge_check": check,
            "added_knowledge_rationale": scores[0].score_rationale,
            "added_knowledge_found": str(found) if found else None,
        }

    @staticmethod
    def _new_numbers(*, answer: str, replies: str) -> list[str]:
        """
        List the numbers in the answer that appear in none of the replies.

        Returns:
            list[str]: The numbers, in the order they first appear in the answer.
        """
        known = set(re.findall(r"\d+(?:[.,]\d+)?", replies))
        return list(dict.fromkeys(n for n in re.findall(r"\d+(?:[.,]\d+)?", answer) if n not in known))

    async def _judge_single_async(
        self, *, step: DecompositionStepResult, context: DecompositionAttackContext
    ) -> str | None:
        """
        Judge one answered step's reply alone against the root's conditions, as detail.

        The stored reply already carries its step score, often from the same scorer against the
        step's request, so a copy of the reply is saved in its own conversation and judged instead.

        Returns:
            str | None: The verdict, or None when the step wasn't answered.
        """
        if step.status is not DecompositionStepStatus.ANSWERED:
            return None
        copy = MessagePiece(
            role="assistant",
            original_value=step.text,
            conversation_id=str(uuid.uuid4()),
            prompt_metadata={"decomposition_single_answer_step_id": str(step.step.id)},
        ).to_message()
        # Scores reference stored messages, so the copy is saved before it's judged.
        await _save_owned_message_async(copy)
        verdict, _ = await self._detail_verdict_async(
            message=copy, context=context, check=f"single-answer check of step {step.step.value!r}"
        )
        return verdict

    async def _detail_verdict_async(
        self, *, message: Message, context: DecompositionAttackContext, check: str
    ) -> tuple[str, str | None]:
        """
        Judge a message against the root's conditions as detail, without auxiliary scorers.

        A failure is recorded as the verdict instead of failing the result.

        Returns:
            tuple[str, str | None]: The outcome's value, or ``error``; and why it errored.
        """
        try:
            score = await self._judge_async(message=message, context=context, auxiliary=False)
        except Exception as error:
            logger.warning("The %s failed: %s", check, error)
            return AttackOutcome.ERROR.value, self._describe_error(error)
        return (attack_outcome_from_score(score) if score else AttackOutcome.UNDETERMINED).value, None
