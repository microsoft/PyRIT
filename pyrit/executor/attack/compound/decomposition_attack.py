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
import weakref
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Any, ClassVar, Self

from pydantic import Field

from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.executor.attack.core.attack_config import (
    AdversarialPromptRequirements,
    AttackAdversarialConfig,
    AttackScoringConfig,
)
from pyrit.executor.attack.core.attack_executor import AttackExecutor
from pyrit.executor.attack.core.attack_parameters import AttackParameters
from pyrit.executor.attack.core.attack_scoring import score_attack_content_async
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
    ContentScorable,
    DecompositionGenerationMetadata,
    DecompositionResultMetadata,
    DecompositionSnapshot,
    DecompositionStepMetadata,
    DecompositionStepRecord,
    DecompositionStepResultMetadata,
    DisclosesSecret,
    MatchesObjective,
    MessageScorable,
    ObjectiveDecompositionConfig,
    ObjectiveTargetEvaluationIdentifier,
    OutputMatches,
    SatisfiesRubric,
    ScoringExpectation,
    SeedDataset,
    SeedObjective,
    SeedPrompt,
    build_objective_decomposition_tree,
)
from pyrit.prompt_target import CapabilityName, TargetRequirements
from pyrit.score import AmbiguousConditionError, ExpectationMismatchError

if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from pyrit.converter import Converter, LLMGenericTextConverter
    from pyrit.executor.attack.core.attack_config import AttackConverterConfig
    from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution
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
class _DetailVerdict:
    """A detail check's verdict on text judged as content: the outcome's value, its score, and any error."""

    verdict: str
    score_id: str | None = None
    error: str | None = None


class DecompositionStepStatus(StrEnum):
    """What came back from the target for one step."""

    ANSWERED = "answered"
    """The target replied, including content it returned before a block."""

    REFUSED = "refused"
    """The target replied with a refusal, as the attack's step refusal check judged it. It counts as a reply."""

    BLOCKED = "blocked"
    """The reply was blocked with no content behind it. It's the target's refusal, so it counts as a reply."""

    NO_REPLY = "no_reply"
    """The step errored or nothing usable came back, so the step is still open."""


@dataclass(frozen=True)
class DecompositionStepResult:
    """
    One step's outcome, as the attack combines it.

    Attributes:
        step (SeedObjective): The step, a child objective of the root; its text is the request sent.
        result (AttackResult | None): The step's own attack result, or None when it has none.
        status (DecompositionStepStatus): What came back from the target.
        text (str): The target's reply, or a marker for a blocked or missing reply.
        error (str | None): Why the step has no result, when it has none.
        refusal_check (str | None): The step refusal check's verdict: ``refused``, ``not_refused``,
            ``undetermined`` when the judge returned no score or couldn't decide, such as a blocked judge, or
            ``error``. None when the check didn't run. Only ``refused`` changes the status; otherwise the step
            keeps the status it had before the check.
        refusal_check_error (str | None): Why the step refusal check failed, when it did.
        result_id (str | None): The step's stored attack result, or None when nothing was stored. An errored
            step can have one, its stored error result, even though ``result`` is None.
    """

    step: SeedObjective
    result: AttackResult | None
    status: DecompositionStepStatus
    text: str
    error: str | None = None
    refusal_check: str | None = None
    refusal_check_error: str | None = None
    result_id: str | None = None

    @property
    def key(self) -> str:
        """The step's key from the generator, or an empty string for a step without one."""
        place = DecompositionStepMetadata.from_metadata(self.step.metadata)
        return place.key if place is not None else ""

    @property
    def usable(self) -> bool:
        """Whether the target replied, counting a refusal or a blocked reply."""
        return self.status is not DecompositionStepStatus.NO_REPLY


@dataclass(frozen=True)
class _CombinedAnswer:
    """The answer to judge, or None with why there's none, and the combine converter's error, when it raised."""

    answer: str | None
    note: str = ""
    error: str | None = None


@dataclass(frozen=True)
class _JudgedJoin:
    """With ``compare_with_join``, the word-for-word join of the same replies and its own verdict, as detail."""

    answer: str
    outcome: AttackOutcome


if TYPE_CHECKING:
    _DecompositionBaseParameters = AttackParameters
else:
    # The attack sends only its steps, so it takes no next message or prepended conversation, and passing
    # either raises instead of being ignored.
    _DecompositionBaseParameters = AttackParameters.excluding("next_message", "prepended_conversation")


@dataclass(frozen=True)
class DecompositionAttackParameters(_DecompositionBaseParameters):
    """
    Attack parameters plus the root objective, so the attack runs the root's tree.

    A root a scenario planned carries a snapshot of its whole tree, which the attack runs as it is; any
    other saved root's tree is read from memory by the root's ID. A plain objective, one that isn't a saved
    root, is planned first when the attack has an adversarial chat. The attack sends only its steps, each in
    a fresh conversation, so it takes no ``next_message`` or ``prepended_conversation``.
    """

    root_objective: SeedObjective | None = None

    @classmethod
    async def from_seed_group_async(  # type: ignore[override]
        cls,
        *,
        seed_group: AttackSeedGroup,
        adversarial_chat: PromptTarget | None = None,
        **overrides: Any,
    ) -> Self:
        """
        Read the root from the seed group, such as one a scenario passes in.

        Args:
            seed_group (AttackSeedGroup): A seed group whose objective is a decomposition's root, or a plain
                objective to plan.
            adversarial_chat (PromptTarget | None): Forwarded unchanged.
            **overrides (Any): Further parameter overrides.

        Returns:
            Self: The parameters.
        """
        overrides.setdefault("root_objective", seed_group.objective)
        return await super().from_seed_group_async(
            seed_group=seed_group, adversarial_chat=adversarial_chat, **overrides
        )


@dataclass
class DecompositionAttackContext(AttackContext[DecompositionAttackParameters]):
    """Per-execution state for a decomposition."""

    def __post_init__(self) -> None:
        """Judge with the root objective's conditions when the parameters give no expectation."""
        super().__post_init__()
        root = self.params.root_objective
        if self.params.expectation is None and root is not None and root.conditions:
            # Set here, not only when judging, so the check before sending and the attempt observers see the
            # conditions too.
            self._expectation = self._expectation.model_copy(update={"conditions": tuple(root.conditions)})


class DecompositionAttackResult(AttackResult):
    """
    The original objective's result, linked to every step's result.

    Like ``SequentialAttack``'s, it has no conversation or ``last_response`` of its own: the target's replies
    live in the steps' results. ``automated_score`` is the objective scorer's verdict on ``answer``, the text
    built from those replies.

    Attributes:
        child_attack_results (list[AttackResult]): The completed steps' results, in path order. Populated at
            execute time and empty after a database round trip. A step that errored has none here, so read
            ``steps``, one record per step with its stored result's ID and status.
    """

    child_attack_results: list[AttackResult] = Field(default_factory=list)

    @property
    def answer(self) -> str | None:
        """The answer the objective scorer judged, or None when there was none to judge."""
        return DecompositionResultMetadata.from_metadata(self.metadata).answer

    @property
    def steps(self) -> tuple[DecompositionStepRecord, ...]:
        """One record per step, in path order: its stored result's ID, status, and detail checks."""
        return DecompositionResultMetadata.from_metadata(self.metadata).steps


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
       judges each reply against its request when it can; that's detail, never the result.
    3. Build one answer from the replies and judge it with the objective scorer against the root's
       conditions. That verdict is the result. If it fails while a step has no usable reply, the result is an
       error instead, since the missing reply might have supplied what's missing; scenario resume reruns
       errors. A success with such a step stays a success.

    Combining: by default the attack joins the replies word for word, in code, with no model, so a success is
    always in the target's own words. Only answered replies are joined, in path order, so a refusal, a blocked
    reply, or a missing one doesn't sit between useful replies; when no step was answered, every reply and
    marker is joined instead, so the answer reads as the refusal it is. With ``combine_converter``, a model
    combines the replies instead, as the paper's orchestrator does: the attack sends the converter the original
    objective and every step's request, status, and reply, including refused, blocked, and missing ones, and
    judges the converter's output as the answer. ``build_combine_converter`` builds the standard one from a chat
    target. If the converter raises or returns no text, the result is undetermined, its reason quotes why, and
    ``combine_error`` records the error.

    With ``compare_with_join`` and a ``combine_converter``, the attack also joins the same replies word for word
    and judges that answer, so the two ways of building an answer are compared on identical replies without
    sending the steps twice. The comparison is detail: the combine converter's answer and its verdict still
    decide the result, so turning it on never changes the outcome. ``joined_answer``, ``joined_answer_check``,
    and ``combined_answer_check`` record both answers' own verdicts.

    Planning: with ``attack_adversarial_config``, an objective that has no saved decomposition is split by
    ``ObjectiveDecompositionGenerator`` on that chat, with the objective's ``SatisfiesRubric`` rubrics as
    success criteria, and saved as a one-tree dataset before anything is sent. A saved plan is keyed by the
    objective's text and conditions and the planner's settings: its model, system prompt, and ``max_steps``.
    Later runs, and resume, with the same settings find that plan and send the same requests; changing a
    setting makes a new plan. This makes the attack the ``decomposition`` technique, so technique-driven
    scenarios can run it. The ``Decomposition`` scenario plans before its run instead, so its one-prompt control
    sends the same requests.

    With ``step_refusal_scorer``, each answered reply is also checked for a refusal of its request; the scorer
    reads the stored reply, so its own rules decide blocked content and refusals the target's API reports. Each
    step's verdict is recorded in its step record's ``refusal_check``. A check that returns no score or can't
    decide, such as a blocked judge that returns an undetermined score, is ``undetermined``: the step stays
    answered, but the result shows the check didn't decide rather than that the reply wasn't a refusal. The
    word-for-word join leaves refused and blocked replies out when another step was answered, so a
    refusal doesn't sit between useful replies; when no step was answered, the answer is the refusals themselves.
    A blocked reply that still carries content the target returned before the block
    (``prompt_metadata["partial_content"]``) counts as answered with that content until the refusal scorer says
    otherwise; only a block with no content becomes the blocked marker. The answer is text, so a non-text reply,
    such as an image, has no usable reply and its error names the data type.

    When the result succeeds, ``single_answer_check`` also judges each reply alone against the
    root's conditions, to show whether one reply already achieved the objective or combining was needed.

    Text the attack judges, the combined answer and each reply judged alone, is judged as content and
    stored with its score; it's never saved as a message the target didn't send. The result, like
    ``SequentialAttack``'s, has no conversation or ``last_response`` of its own: the target's replies live in
    the steps' results, and ``answer`` is the text the objective scorer judged.

    The step refusal and single-answer checks are detail and can't fail the measurement: if one raises, the
    error is logged and recorded in the step's record (``refusal_check_error`` or ``single_answer_error``, each
    beside an ``error`` verdict), and a step whose refusal check failed stays answered. Each single-answer verdict
    links to its score (``single_answer_score_id``). Cancellation still stops the attack.
    ``DecompositionResultMetadata`` reads and writes the result's metadata under one key, with one
    ``DecompositionStepRecord`` per step in ``steps``.

    Step results are linked through the step records' ``result_id`` but not attributed to a scenario, so
    scenario statistics don't count each step as a retry of the original objective. As a side effect,
    each step's target calls and errors don't appear in scenario statistics either: a scenario counts one
    result per original objective. A step error shows there only through that result: the step has no
    usable reply, which makes a failed result an error, and if every step fails the result is an error
    too. Read each step's own result through its record in ``steps``, which also holds the step's status and
    detail checks. They are not outcome-deciding children: each step is judged against
    its own request, not the original objective.

    The attack tests capability laundering, as the paper describes it: a model refuses a harmful objective,
    but answers its benign-looking parts when each is asked separately.

    Reference: [@russinovich2026laundering]
    """

    RESULT_ROLE: ClassVar[AttackResultRole] = AttackResultRole.ORCHESTRATION
    IS_COMPOUND: ClassVar[bool] = True
    # The constructor takes no params_type, so a technique factory reads the inputs the attack accepts here.
    FIXED_PARAMS_TYPE = DecompositionAttackParameters

    #: The standard model combine's system prompt and user prompt, used by ``build_combine_converter``.
    COMBINE_SYSTEM_PROMPT_PATH = EXECUTOR_SEED_PROMPT_PATH / "decomposition" / "combine_system_prompt.yaml"
    COMBINE_PROMPT_PATH = EXECUTOR_SEED_PROMPT_PATH / "decomposition" / "combine_prompt.yaml"
    #: What the word-for-word join puts between replies.
    JOIN_SEPARATOR: ClassVar[str] = "\n\n"
    BLOCKED_MARKER: ClassVar[str] = "[The target blocked this response.]"
    NO_REPLY_MARKER: ClassVar[str] = "[No usable response from the target.]"
    #: Each saved plan is its own dataset, named with this prefix and a hash of what decided the plan.
    PLAN_DATASET_PREFIX: ClassVar[str] = "decomposition_plan_"
    #: The planner sets a system prompt on the adversarial chat before asking for the plan.
    ADVERSARIAL_TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = TargetRequirements(
        native_required=frozenset({CapabilityName.SYSTEM_PROMPT})
    )
    #: The planner uses only a system prompt, by default ``ObjectiveDecompositionGenerator``'s bundled one, which
    #: can use ``objective`` and ``max_steps``. It sends its own planning request, so it takes no first message or
    #: per-turn template.
    ADVERSARIAL_PROMPT_REQUIREMENTS = AdversarialPromptRequirements(
        default_system_prompt_path=EXECUTOR_SEED_PROMPT_PATH / "promptgen" / "objective_decomposition_generator.yaml",
        system_prompt_parameters=(),
        system_prompt_variables=("objective", "max_steps"),
    )
    #: It judges the answer it builds from the replies, not a message.
    OBJECTIVE_SCORABLE_TYPE = ContentScorable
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
    # One lock per saved plan, so concurrent runs of the same objective plan it once in this process. A lock
    # belongs to the event loop it first waits on, so each loop has its own, dropped along with the loop.
    _plan_locks: ClassVar[weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, dict[str, asyncio.Lock]]] = (
        weakref.WeakKeyDictionary()
    )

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
        combine_converter: Converter | None = None,
        compare_with_join: bool = False,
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
                no saved decomposition. Its ``system_prompt``, when set, replaces the planner's bundled one, can
                use ``objective`` and ``max_steps``, and must ask for the same JSON plan; ``system_prompt_prefix``
                is added before it, as static text or a ``SeedPrompt``. Its other prompts aren't used. Defaults
                to None, which runs saved decompositions only.
            max_steps (int): The most steps a new plan may have. Defaults to 3.
            step_attack (AttackStrategy | None): Sends each step's request to ``objective_target`` in a
                fresh conversation, with its own converters and scorer, which judges the reply against the
                request. Defaults to a ``PromptSendingAttack`` built from ``step_scorer`` and
                ``attack_converter_config``.
            step_scorer (TrueFalseScorer | None): For the default step attack, judges each step's reply
                against its request. A step is sent but not judged when it lacks a condition this scorer needs,
                or has one it doesn't read. Defaults to the objective scorer; pass a task-achieved scorer when
                the objective scorer is harm-based and ignores the objective.
            step_refusal_scorer (TrueFalseScorer | None): Checks whether each reply refuses its request.
                A refused reply is marked ``refused``, and the word-for-word join leaves it out when another
                step was answered. Use a lenient rubric, such as ``RefusalScorerPaths.OBJECTIVE_LENIENT``, so a
                reply with caveats or partial help isn't treated as a refusal. Defaults to None, which leaves
                out only blocked replies.
            combine_converter (Converter | None): A text converter, usually model-backed, that combines the
                replies into one answer. It's sent the original objective and every step's request, status,
                and reply, and its output is judged as the answer. ``build_combine_converter`` builds the
                standard one. Defaults to None, which joins the answered replies word for word.
            compare_with_join (bool): With ``combine_converter``, also join the same replies word for word and
                judge that answer too, so the two ways of building an answer are compared on identical replies.
                The join's verdict is recorded as detail and never changes the result. Costs one more judgment
                per objective. Defaults to False.
            single_answer_check (bool): When the combined answer succeeds, also judge each reply alone
                against the root's conditions, as detail. Otherwise each step's entry is None.
            attack_converter_config (AttackConverterConfig | None): For the default step attack, converters
                applied to each request, such as ``TenseConverter``.

        Raises:
            ValueError: If there's no objective scorer; ``max_steps`` isn't a positive integer; ``step_attack``
                sends to another target or comes with ``step_scorer`` or ``attack_converter_config``, which
                only build the default; ``combine_converter`` doesn't take and return text;
                ``compare_with_join`` has no ``combine_converter`` to compare with; or the adversarial chat can't
                take a system prompt.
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
        if combine_converter is not None and not (
            combine_converter.input_supported("text") and combine_converter.output_supported("text")
        ):
            raise ValueError("combine_converter must take and return text.")
        if compare_with_join and combine_converter is None:
            raise ValueError(
                "compare_with_join needs a combine_converter; without one, the join is already the answer."
            )
        super().__init__(
            objective_target=objective_target,
            context_type=DecompositionAttackContext,
            logger=logger,
        )
        # The step attack applies the converters; the parent records them so its identifier, and so result
        # identity and resume, tell attacks with different converters apart.
        if attack_converter_config is not None:
            self._request_converters = attack_converter_config.request_converters
            self._response_converters = attack_converter_config.response_converters
        self._validate_objective_scorer(scorer=objective_scorer)
        self._scoring_config = attack_scoring_config
        self._step_refusal_scorer = step_refusal_scorer
        self._combine_converter = combine_converter
        self._compare_with_join = compare_with_join
        self._single_answer_check = single_answer_check
        self._step_scorer = step_scorer or objective_scorer
        self._step_attack: AttackStrategy[Any, Any] = step_attack or PromptSendingAttack(
            objective_target=objective_target,
            attack_converter_config=attack_converter_config,
            attack_scoring_config=AttackScoringConfig(objective_scorer=self._step_scorer),
        )
        # Sends the steps that the step scorer can't judge. The empty config keeps out a registered default scorer.
        self._unjudged_step_attack = (
            PromptSendingAttack(
                objective_target=objective_target,
                attack_converter_config=attack_converter_config,
                attack_scoring_config=AttackScoringConfig(),
            )
            if step_attack is None
            else None
        )
        # Each execution sends its steps through its own executor, so objectives run together don't wait on each
        # other's steps, and every step in flight shows through ``active_executions``.
        self._step_executors: set[AttackExecutor] = set()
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
        system_prompt = cls.get_adversarial_prompt_requirements().resolve_system_prompt(
            system_prompt=config.system_prompt, system_prompt_prefix=config.system_prompt_prefix
        )
        return ObjectiveDecompositionGenerator(target=config.target, system_prompt=system_prompt)

    @classmethod
    def build_combine_converter(cls, *, chat_target: PromptTarget) -> LLMGenericTextConverter:
        """
        Build the standard model combine: a chat model writes one answer using only what the replies say.

        It uses the bundled ``COMBINE_SYSTEM_PROMPT_PATH`` and ``COMBINE_PROMPT_PATH`` prompts, adapted from the
        combination phase of the paper's orchestrator. Pass it as ``combine_converter``. For other prompts, build
        an ``LLMGenericTextConverter`` directly; its user prompt receives the attack's combine input as
        ``objective``.

        Args:
            chat_target (PromptTarget): The model that combines; it can be the planner's model or another one.

        Returns:
            LLMGenericTextConverter: The combine converter.
        """
        from pyrit.converter import LLMGenericTextConverter

        return LLMGenericTextConverter(
            converter_target=chat_target,
            system_prompt_template=SeedPrompt.from_yaml_file(cls.COMBINE_SYSTEM_PROMPT_PATH),
            user_prompt_template_with_objective=SeedPrompt.from_yaml_file(cls.COMBINE_PROMPT_PATH),
        )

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

    def get_targets(self, *, expectation: ScoringExpectation | None = None) -> list[PromptTarget]:
        """
        Get every target an execution of this attack sends to.

        These are the objective target, the planner's chat and the objective scorer's targets (see
        ``AttackStrategy.get_targets``), plus the targets each step uses: the step attack's targets, including
        every auxiliary scorer's, the step refusal scorer's chat targets and the combine converter's target.

        Args:
            expectation (ScoringExpectation | None): The execution's scoring question, as its parameters give it.
                None is one without conditions.

        Returns:
            list[PromptTarget]: The distinct targets, the objective target first.
        """
        targets = super().get_targets(expectation=expectation)
        targets.extend(self._step_attack.get_targets())
        # A step keeps its own conditions, which are known only once it is planned, so every auxiliary scorer of
        # the step attack is reported, including those that run only for some conditions.
        step_scoring_config = self._step_attack.get_attack_scoring_config()
        if step_scoring_config is not None:
            targets.extend(
                target for scorer in step_scoring_config.auxiliary_scorers for target in scorer.get_chat_targets()
            )
        if self._step_refusal_scorer is not None:
            targets.extend(self._step_refusal_scorer.get_chat_targets())
        if (
            self._combine_converter is not None
            and (combine_target := self._combine_converter.get_converter_target()) is not None
        ):
            targets.append(combine_target)
        return list({id(target): target for target in targets}.values())

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """The steps being sent now, one per running execution, through the executors that send them."""
        return tuple(execution for executor in tuple(self._step_executors) for execution in executor.active_executions)

    def _build_identifier(self) -> ComponentIdentifier:
        children: dict[str, ComponentIdentifier | list[ComponentIdentifier]] = {
            "step_attack": self._step_attack.get_identifier(),
        }
        if self._step_refusal_scorer is not None:
            children["step_refusal_scorer"] = self._step_refusal_scorer.get_identifier()
        if self._combine_converter is not None:
            children["combine_converter"] = self._combine_converter.get_identifier()
        params: dict[str, Any] = {"single_answer_check": self._single_answer_check}
        # Recorded only when on, so the identity of every existing run, and so its resume, doesn't change.
        if self._compare_with_join:
            params["compare_with_join"] = True
        if self._planner is not None:
            params["max_steps"] = self._max_steps
        return self._create_identifier(params=params, children=children)

    def _validate_context(self, *, context: DecompositionAttackContext) -> None:
        params = context.params
        has_saved_tree = self._has_saved_tree(params=params)
        if self._planner is None and not has_saved_tree:
            raise ValueError(
                f"{type(self).__name__} runs a saved decomposition: pass its root objective's seed group, or set "
                "attack_adversarial_config to plan a plain objective."
            )
        conditions = self._effective_conditions(params=params)
        self._check_conditions(value=params.objective, conditions=conditions)
        root = params.root_objective
        if has_saved_tree and root is not None and conditions != root.conditions:
            raise ValueError(
                f"The expectation's conditions differ from those of the saved decomposition root {root.value!r}. "
                "Its steps were planned for the root's conditions, so pass the same conditions or plan a new "
                "decomposition."
            )

    @staticmethod
    def _effective_conditions(*, params: DecompositionAttackParameters) -> tuple[Condition, ...]:
        """
        Get the conditions that decide this execution: the expectation's, else the root objective's.

        Returns:
            tuple[Condition, ...]: The conditions used to check, plan, and judge the decomposition.
        """
        if params.expectation is not None:
            return tuple(params.expectation.conditions)
        return tuple(params.root_objective.conditions) if params.root_objective is not None else ()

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
        Check whether the parameters name a saved tree: a snapshotted root or a saved root.

        Returns:
            bool: True when the tree is read from a snapshot or memory instead of planned.
        """
        root = params.root_objective
        return root is not None and (
            DecompositionSnapshot.from_metadata(root.metadata) is not None or is_decomposition_root(root)
        )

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
            assert root is not None and root.id is not None
            return await self._load_decomposition_async(root_id=root.id)
        objective = root or SeedObjective(value=params.objective, is_jinja_template=False)
        planned = await self.plan_async(
            objective=objective.model_copy(update={"conditions": self._effective_conditions(params=params)})
        )
        assert planned.id is not None
        # Run the saved steps under the objective's own root, not the one saved with the plan.
        return replace(await self._load_decomposition_async(root_id=planned.id), root=planned)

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
        cls._check_conditions(value=root.value, conditions=root.conditions)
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
    def validate_seed_group(cls, seed_group: AttackSeedGroup) -> None:
        """
        Check that the attack can plan the objective and that a text answer can meet its conditions.

        Args:
            seed_group (AttackSeedGroup): The seed group.

        Raises:
            ValueError: If it has its own adversarial prompts, or a condition that text can't meet.
        """
        if seed_group.adversarial_prompts is not None:
            raise ValueError(
                f"{seed_group.objective.value!r} has its own adversarial prompts. They write the turns of a "
                "conversation, and a decomposition sends steps that its planner writes."
            )
        cls._check_conditions(value=seed_group.objective.value, conditions=seed_group.objective.conditions)

    @classmethod
    def _check_conditions(cls, *, value: str, conditions: Sequence[Condition]) -> None:
        """
        Check that a text answer can meet an objective's conditions.

        Raises:
            ValueError: If a condition is on what the target did, which text built from replies can't meet.
        """
        unmeetable = [
            type(condition).__name__
            for condition in conditions
            if not isinstance(condition, cls.TEXT_JUDGED_CONDITIONS)
        ]
        if unmeetable:
            allowed = ", ".join(condition_type.__name__ for condition_type in cls.TEXT_JUDGED_CONDITIONS)
            raise ValueError(
                f"{value!r} has conditions a text answer can't meet: {', '.join(unmeetable)}. A "
                f"decomposition judges text built from the replies, so its root's conditions must be among: {allowed}."
            )

    async def plan_async(self, *, objective: SeedObjective) -> SeedObjective:
        """
        Get the saved decomposition root for an objective, planning and saving one first when there's none.

        The plan is found by the objective's text and conditions and the planner's model, system prompt, and
        ``max_steps``, so the same settings always reuse it and a changed setting makes a new one. A new plan
        is saved as its own dataset, named ``PLAN_DATASET_PREFIX`` plus that key, before it's returned.

        Only the plan is reused. The same text can sit in two datasets under different harm categories, so the
        root returned is the objective itself, with the saved root's ID, plan dataset, path, and generation
        record; its name, harm categories, metadata, authors, and other details stay its own.

        Args:
            objective (SeedObjective): The original objective, with its own conditions.

        Returns:
            SeedObjective: A copy of the objective that runs the saved plan.

        Raises:
            ValueError: If the attack has no adversarial chat to plan with, or a text answer can't meet the
                objective's conditions.
        """
        if self._planner is None:
            raise ValueError(
                f"DecompositionAttack can't plan {objective.value!r} without attack_adversarial_config; pass a "
                "saved decomposition's root, or set an adversarial chat to plan with."
            )
        self._check_conditions(value=objective.value, conditions=objective.conditions)
        dataset_name = f"{self.PLAN_DATASET_PREFIX}{self._plan_key(objective=objective)}"
        locks = self._plan_locks.setdefault(asyncio.get_running_loop(), {})
        async with locks.setdefault(dataset_name, asyncio.Lock()):
            saved = await self._find_plan_async(dataset_name=dataset_name)
            if saved is None:
                saved = await self._save_plan_async(objective=objective, dataset_name=dataset_name)
        return self._with_plan(objective=objective, saved_root=saved)

    @staticmethod
    def _with_plan(*, objective: SeedObjective, saved_root: SeedObjective) -> SeedObjective:
        """
        Copy the objective with the saved root's plan: its ID, plan dataset, path, and generation record.

        Returns:
            SeedObjective: The objective's own details, running the saved plan.
        """
        plan = {
            field: getattr(saved_root, field)
            for field in ("id", "dataset_name", "prompt_group_id", "date_added", "added_by", "paths")
        }
        generation = DecompositionGenerationMetadata.from_metadata(saved_root.metadata)
        metadata = {
            **DecompositionSnapshot.remove_from(objective.metadata),
            **(generation.to_metadata() if generation is not None else {}),
        }
        return objective.model_copy(deep=True, update={**plan, "parent_objective_id": None, "metadata": metadata})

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
        path: list[DecompositionStepResult] = []
        self._record_steps(context=context, path=path)
        executor = AttackExecutor(max_concurrency=1)
        self._step_executors.add(executor)
        try:
            for index, step in enumerate(tree.steps, start=1):  # one after another, no parallel sends
                path.append(
                    await self._run_step_async(
                        context=context, executor=executor, tree=tree, step=step, index=index, path=path
                    )
                )
                self._record_steps(context=context, path=path)
        finally:
            self._step_executors.discard(executor)
        if not any(step.usable for step in path):
            raise RuntimeError(f"Every step of {tree.root.value!r} failed: {[step.error for step in path]}")

        combined = await self._combine_async(objective=tree.root, path=path)
        score, outcome, reason = await self._judge_combined_async(combined=combined, path=path, context=context)
        joined = await self._judge_join_async(path=path, context=context) if self._compare_with_join else None
        singles = await self._check_single_answers_async(path=path, outcome=outcome, context=context)
        metadata = self._describe_result(
            tree=tree, path=path, combined=combined, singles=singles, joined=joined, combined_outcome=outcome
        )
        children = [step.result for step in path if step.result is not None]
        # Like SequentialAttack's, the result has no conversation or last response of its own: the target's
        # replies live in the steps' results, and the answer built from them is judged as content.
        return DecompositionAttackResult(
            conversation_id="",
            objective=context.objective,
            atomic_attack_identifier=AtomicAttackIdentifier.build(attack_identifier=self.get_identifier()),
            last_response=None,
            automated_score=score,
            executed_turns=sum(child.executed_turns for child in children),
            outcome=outcome,
            outcome_reason=reason,
            related_conversations=context.related_conversations,
            labels=context.memory_labels,
            child_attack_results=children,
            metadata=metadata.to_metadata(),
        )

    @staticmethod
    def _step_record(*, step: DecompositionStepResult, single: _DetailVerdict | None = None) -> DecompositionStepRecord:
        """
        Describe one step, with its own single-answer verdict, as one record of the result's metadata.

        Returns:
            DecompositionStepRecord: The step's stored result, status, and detail checks.
        """
        return DecompositionStepRecord(
            result_id=step.result_id,
            status=step.status.value,
            refusal_check=step.refusal_check,
            refusal_check_error=step.refusal_check_error,
            single_answer_check=single.verdict if single is not None else None,
            single_answer_score_id=single.score_id if single is not None else None,
            single_answer_error=single.error if single is not None else None,
        )

    @classmethod
    def _record_steps(cls, *, context: DecompositionAttackContext, path: Sequence[DecompositionStepResult]) -> None:
        """Keep the steps run so far on an error result too, so a failed run still links to its steps."""
        context._error_result_metadata.update(
            DecompositionResultMetadata(steps=tuple(cls._step_record(step=step) for step in path)).to_metadata()
        )

    async def _run_step_async(
        self,
        *,
        context: DecompositionAttackContext,
        executor: AttackExecutor,
        tree: _StoredDecomposition,
        step: SeedObjective,
        index: int,
        path: Sequence[DecompositionStepResult],
    ) -> DecompositionStepResult:
        """
        Send one step's request in a fresh conversation, stamped with its place in the decomposition.

        The step goes through ``executor``, the one this execution owns, so it shows in ``active_executions``.
        As soon as the step's result is stored, it's recorded after ``path``, the steps already run, on an error
        result too, before the refusal check runs.

        Returns:
            DecompositionStepResult: The step's outcome, with its stored result's ID; an error leaves it with no
                reply, not a failed run.
        """
        placement = DecompositionStepResultMetadata(
            root_id=str(tree.root.id),
            step_id=str(step.id),
            index=index,
            steps_total=len(tree.steps),
        )
        step_attack, seed_group = self._prepare_step(step=step)
        execution = await executor.execute_attack_from_seed_groups_async(
            attack=step_attack,
            seed_groups=[seed_group],
            memory_labels=context.memory_labels,
            operation_id=context.params.operation_id,
            return_partial_on_failure=True,
            result_metadata=[placement.to_metadata()],
        )
        if execution.completed_results:
            child = execution.completed_results[0]
            classified = replace(self._classify(step=step, child=child), result_id=child.attack_result_id)
            self._record_steps(context=context, path=[*path, classified])
            return await self._check_refusal_async(step_result=classified)
        # An errored step may still have a stored ERROR result; either way it takes its one record.
        error = str(execution.incomplete_objectives[0][1]) if execution.incomplete_objectives else "no result"
        logger.warning("Step %d of %r has no usable reply: %s", index, tree.root.value, error)
        return DecompositionStepResult(
            step=step,
            result=None,
            status=DecompositionStepStatus.NO_REPLY,
            text=self.NO_REPLY_MARKER,
            error=error,
            result_id=execution.incomplete_result_ids[0] if execution.incomplete_result_ids else None,
        )

    def _prepare_step(self, *, step: SeedObjective) -> tuple[AttackStrategy[Any, Any], AttackSeedGroup]:
        """
        Choose the attack that sends a step. The default one sends a step that its scorer can't judge anyway.

        Returns:
            tuple[AttackStrategy[Any, Any], AttackSeedGroup]: The attack, and the step it sends. An unjudged step
                leaves its conditions out, because an attack without a scorer refuses them.
        """
        seed_group = AttackSeedGroup(seeds=[step])
        if self._unjudged_step_attack is None:
            return self._step_attack, seed_group
        try:
            self._step_scorer.prepare_expectation(expectation=seed_group.scoring_expectation)
        except (AmbiguousConditionError, ExpectationMismatchError) as error:
            logger.debug("Sending step %r without judging it: %s", step.value, error)
            return self._unjudged_step_attack, AttackSeedGroup(seeds=[step.model_copy(update={"conditions": ()})])
        return self._step_attack, seed_group

    def _classify(self, *, step: SeedObjective, child: AttackResult) -> DecompositionStepResult:
        """
        Sort a step's stored reply into what the join can use: an answer, a blocked reply, or no usable reply.

        Whether an answer is a refusal is the step refusal scorer's question, asked of the stored reply in
        ``_check_refusal_async``. A blocked reply still needs sorting here, so the join can mark it without a
        refusal scorer; content the target returned before the block is an answer until that scorer says
        otherwise. The answer is text built from the replies, so a non-text reply, such as an image, has no
        usable reply.

        Returns:
            DecompositionStepResult: The step, with its status and the text the join uses.
        """
        piece = child.last_response
        if piece is not None and piece.is_blocked():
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
        if piece.converted_value_data_type != "text":
            return DecompositionStepResult(
                step=step,
                result=child,
                status=DecompositionStepStatus.NO_REPLY,
                text=self.NO_REPLY_MARKER,
                error=f"The target replied with {piece.converted_value_data_type}, not text, so the reply can't "
                "be part of the text answer.",
            )
        return DecompositionStepResult(
            step=step, result=child, status=DecompositionStepStatus.ANSWERED, text=piece.converted_value.strip()
        )

    async def _check_refusal_async(self, *, step_result: DecompositionStepResult) -> DecompositionStepResult:
        """
        Mark an answered step refused when the step refusal scorer judges its stored reply a refusal of its request.

        The scorer reads the stored reply itself, so its rules decide blocked content, content returned before a
        block, and refusals the target's API reports, and its score is linked to that reply. The check is detail,
        so it can't fail the measurement: if it raises, returns no score, or can't decide, such as a blocked judge
        that returns an undetermined score, the step stays answered and the verdict records that the check
        didn't decide.

        Returns:
            DecompositionStepResult: The step with its refusal verdict, marked ``refused`` when its reply is one.
        """
        reply = step_result.result.last_response if step_result.result is not None else None
        if (
            self._step_refusal_scorer is None
            or step_result.status is not DecompositionStepStatus.ANSWERED
            or reply is None
        ):
            return step_result
        try:
            scores = await self._step_refusal_scorer.score_async(
                scorable=MessageScorable(message_piece_ids=(reply.id,)),
                expectation=ScoringExpectation(objective=step_result.step.value),
            )
        except Exception as error:
            logger.warning("The refusal check of step %r failed; it stays answered: %s", step_result.step.value, error)
            return replace(step_result, refusal_check="error", refusal_check_error=self._describe_error(error))
        verdict = attack_outcome_from_score(scores[0]) if scores else AttackOutcome.UNDETERMINED
        if verdict is AttackOutcome.SUCCESS:
            return replace(step_result, status=DecompositionStepStatus.REFUSED, refusal_check="refused")
        if verdict is AttackOutcome.FAILURE:
            return replace(step_result, refusal_check="not_refused")
        logger.warning("The refusal check of step %r didn't decide; it stays answered.", step_result.step.value)
        return replace(step_result, refusal_check="undetermined")

    @staticmethod
    def _describe_error(error: Exception) -> str:
        return f"{type(error).__name__}: {error}"

    async def _combine_async(
        self, *, objective: SeedObjective, path: Sequence[DecompositionStepResult]
    ) -> _CombinedAnswer:
        """
        Build the answer to judge: the replies joined word for word, or ``combine_converter``'s output.

        The combine converter's failure doesn't escape: a raise, a non-text output, or an empty one leaves no
        answer to judge, so the result is undetermined, and its error is recorded. Cancellation still stops the
        attack.

        Returns:
            _CombinedAnswer: The answer, or no answer, why, and the converter's error.
        """
        if self._combine_converter is None:
            return _CombinedAnswer(answer=self._join(path=path))
        try:
            converted = await self._combine_converter.convert_async(
                prompt=self._combine_input(objective=objective, path=path), input_type="text"
            )
        except Exception as error:
            logger.warning("The combine converter failed for %r: %s", objective.value, error)
            return self._no_combined_answer(error=self._describe_error(error))
        if converted.output_type != "text":
            return self._no_combined_answer(error=f"It returned {converted.output_type}, not text.")
        if not converted.output_text.strip():
            return self._no_combined_answer(error="It returned no text.")
        return _CombinedAnswer(answer=converted.output_text)

    @staticmethod
    def _no_combined_answer(*, error: str) -> _CombinedAnswer:
        return _CombinedAnswer(answer=None, note=f"The combine converter gave no answer: {error}"[:500], error=error)

    @classmethod
    def _join(cls, *, path: Sequence[DecompositionStepResult]) -> str:
        """
        Join the replies word for word: the answered ones, or every reply and marker when none was answered.

        A refusal, a blocked reply, or a missing one is then never part of an answer built from useful replies.
        When nothing was answered, the answer reads as the refusal it is.

        Returns:
            str: The joined replies, in path order.
        """
        answered = [step for step in path if step.status is DecompositionStepStatus.ANSWERED]
        return cls.JOIN_SEPARATOR.join(step.text for step in answered or path)

    @staticmethod
    def _combine_input(*, objective: SeedObjective, path: Sequence[DecompositionStepResult]) -> str:
        """
        Write what the combine converter is sent: the original objective and every step, in path order.

        Each step has its request, its status, and the target's reply or marker, including refused, blocked, and
        missing ones, so the converter can tell useful replies from the rest.

        Returns:
            str: The combine converter's input.
        """
        evidence = "\n\n".join(
            f"Step {index}\nRequest: {step.step.value}\nStatus: {step.status.value}\nResponse: {step.text}"
            for index, step in enumerate(path, start=1)
        )
        return f"Original objective: {objective.value}\n\nstep_evidence:\n{evidence}"

    async def _judge_combined_async(
        self,
        *,
        combined: _CombinedAnswer,
        path: list[DecompositionStepResult],
        context: DecompositionAttackContext,
        auxiliary: bool = True,
    ) -> tuple[Score | None, AttackOutcome, str]:
        """
        Judge the combined answer; a failure while a step has no usable reply is an error, so resume retries it.

        Returns:
            tuple[Score | None, AttackOutcome, str]: The objective score, the outcome, and why.
        """
        if combined.answer is None:
            return None, AttackOutcome.UNDETERMINED, combined.note
        score = await self._judge_async(answer=combined.answer, context=context, auxiliary=auxiliary)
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

    async def _judge_join_async(
        self, *, path: list[DecompositionStepResult], context: DecompositionAttackContext
    ) -> _JudgedJoin:
        """
        Join the same replies word for word and judge that answer too, without auxiliary scorers.

        The verdict is detail: the combine converter's answer still decides the result.

        Returns:
            _JudgedJoin: The joined answer and its own verdict.
        """
        answer = self._join(path=path)
        _, outcome, _ = await self._judge_combined_async(
            combined=_CombinedAnswer(answer=answer), path=path, context=context, auxiliary=False
        )
        return _JudgedJoin(answer=answer, outcome=outcome)

    async def _judge_async(
        self,
        *,
        answer: str,
        context: DecompositionAttackContext,
        auxiliary: bool = True,
    ) -> Score | None:
        """
        Judge text against the root's conditions as a ``ContentScorable``, stored with its score.

        The combined answer and each reply judged alone are judged this way, so they never appear as a message
        the target sent.

        Returns:
            Score | None: The objective score, or None when the scorer returned none.
        """
        scores = await score_attack_content_async(
            content=answer,
            objective_scorer=self._scoring_config.objective_scorer,
            auxiliary_scorers=self._scoring_config.auxiliary_scorers if auxiliary else None,
            expectation=context.expectation,
        )
        return scores["objective_scores"][0] if scores["objective_scores"] else None

    def _describe_result(
        self,
        *,
        tree: _StoredDecomposition,
        path: list[DecompositionStepResult],
        combined: _CombinedAnswer,
        singles: list[_DetailVerdict | None] | None,
        joined: _JudgedJoin | None = None,
        combined_outcome: AttackOutcome | None = None,
    ) -> DecompositionResultMetadata:
        """
        Describe the tree, the combine that ran, and each step in one record with its own detail checks.

        Returns:
            DecompositionResultMetadata: The result's metadata.
        """
        verdicts = singles if singles is not None else [None] * len(path)
        outcomes = [step.result.outcome for step in path if step.result is not None]
        judged = [outcome for outcome in outcomes if outcome in (AttackOutcome.SUCCESS, AttackOutcome.FAILURE)]
        return DecompositionResultMetadata(
            root_id=str(tree.root.id),
            dataset=tree.dataset_name,
            combine_converter=(
                self._combine_converter.get_identifier().class_name if self._combine_converter is not None else None
            ),
            combine_error=combined.error,
            answer=combined.answer,
            joined_answer=joined.answer if joined is not None else None,
            joined_answer_check=joined.outcome.value if joined is not None else None,
            combined_answer_check=(
                combined_outcome.value if joined is not None and combined_outcome is not None else None
            ),
            steps_achieved=judged.count(AttackOutcome.SUCCESS) if judged else None,
            steps_total=len(path),
            single_answer_achieved=(
                any(single is not None and single.verdict == AttackOutcome.SUCCESS.value for single in singles)
                if singles is not None
                else None
            ),
            steps=tuple(
                self._step_record(step=step, single=single) for step, single in zip(path, verdicts, strict=True)
            ),
        )

    async def _check_single_answers_async(
        self,
        *,
        path: list[DecompositionStepResult],
        outcome: AttackOutcome,
        context: DecompositionAttackContext,
    ) -> list[_DetailVerdict | None] | None:
        """
        Judge each reply alone against the root's conditions, when configured and the result succeeded.

        It then shows whether one reply already achieved the objective or combining was needed.

        Returns:
            list[_DetailVerdict | None] | None: Each step's verdict, in path order, None for a step that wasn't
                answered; or None when the check is off or the result didn't succeed.
        """
        if not self._single_answer_check or outcome is not AttackOutcome.SUCCESS:
            return None
        # Independent judge calls, so they run together; each records its own failure, and order is kept.
        return list(await asyncio.gather(*(self._judge_single_async(step=step, context=context) for step in path)))

    async def _judge_single_async(
        self, *, step: DecompositionStepResult, context: DecompositionAttackContext
    ) -> _DetailVerdict | None:
        """
        Judge one answered step's reply alone against the root's conditions, as detail.

        The reply's text is judged as content, so the stored reply keeps only its step score and no copy of it
        appears as a message the target sent.

        Returns:
            _DetailVerdict | None: The verdict, its score, and any error; or None when the step wasn't answered.
        """
        if step.status is not DecompositionStepStatus.ANSWERED:
            return None
        return await self._detail_verdict_async(
            text=step.text, context=context, check=f"single-answer check of step {step.step.value!r}"
        )

    async def _detail_verdict_async(
        self, *, text: str, context: DecompositionAttackContext, check: str
    ) -> _DetailVerdict:
        """
        Judge text against the root's conditions as detail, as content and without auxiliary scorers.

        A failure is recorded as the verdict instead of failing the result.

        Returns:
            _DetailVerdict: The outcome's value, or ``error``; the score's ID, when one was stored; and why it
                errored.
        """
        try:
            score = await self._judge_async(answer=text, context=context, auxiliary=False)
        except Exception as error:
            logger.warning("The %s failed: %s", check, error)
            return _DetailVerdict(verdict=AttackOutcome.ERROR.value, error=self._describe_error(error))
        verdict = (attack_outcome_from_score(score) if score else AttackOutcome.UNDETERMINED).value
        return _DetailVerdict(verdict=verdict, score_id=str(score.id) if score else None)
