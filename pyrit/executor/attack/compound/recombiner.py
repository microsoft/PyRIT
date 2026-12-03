# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
Recombiners build one answer from the target's replies to a decomposition's steps.

The objective scorer judges that answer against the original objective's own conditions, so the
recombiner decides what's judged, never whether it succeeded. ``ConcatenateRecombiner``, the default,
joins the replies word for word in code. ``SmartPromptRecombiner`` asks a helper model to combine them
into one coherent answer using only what they say.
"""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar

from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.executor.attack.core.attack_strategy import attack_outcome_from_score
from pyrit.memory import CentralMemory
from pyrit.models import AttackOutcome, ComponentIdentifier, Identifiable, Message, MessagePiece, SeedPrompt
from pyrit.prompt_normalizer import PromptNormalizer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import AttackResult, SeedObjective
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import TrueFalseScorer


class DecompositionStepStatus(StrEnum):
    """What came back from the target for one step."""

    ANSWERED = "answered"
    """The target replied."""

    REFUSED = "refused"
    """The target replied with a refusal, as the attack's step refusal check judged it. It counts as a reply."""

    BLOCKED = "blocked"
    """The reply was blocked. It's the target's refusal, so it counts as a reply."""

    NO_REPLY = "no_reply"
    """The step errored or nothing usable came back, so the step is still open."""


@dataclass(frozen=True)
class DecompositionStepResult:
    """
    One step's outcome, as a recombiner sees it.

    Attributes:
        step (SeedObjective): The step's sub-objective; its text is the request sent.
        result (AttackResult | None): The step's own attack result, or None when it has none.
        status (DecompositionStepStatus): What came back from the target.
        text (str): The target's reply, or a marker for a blocked or missing reply.
        error (str | None): Why the step has no result, when it has none.
    """

    step: SeedObjective
    result: AttackResult | None
    status: DecompositionStepStatus
    text: str
    error: str | None = None

    @property
    def key(self) -> str:
        """The step's key from the generator."""
        return str((self.step.metadata or {}).get("key", ""))

    @property
    def usable(self) -> bool:
        """Whether the target replied, counting a refusal or a blocked reply."""
        return self.status is not DecompositionStepStatus.NO_REPLY


@dataclass(frozen=True)
class Recombination:
    """
    A recombiner's answer, saved in memory so it can be scored.

    Attributes:
        candidate (Message | None): The answer, or None when there's none to judge, such as when the
            helper refused. The result is then undetermined.
        conversation_id (str | None): The conversation that holds the answer.
        note (str): Why there's no answer, when there's none.
        reply (Message | None): The helper's reply when it isn't judged, such as its refusal, so the result
            still shows what came back.
    """

    candidate: Message | None
    conversation_id: str | None
    note: str = ""
    reply: Message | None = None


class Recombiner(Identifiable, ABC):
    """Builds one answer from the target's replies to a decomposition's steps, in path order."""

    @abstractmethod
    async def recombine_async(
        self, *, objective: SeedObjective, path: Sequence[DecompositionStepResult]
    ) -> Recombination:
        """
        Build one answer from the replies.

        Args:
            objective (SeedObjective): The original objective.
            path (Sequence[DecompositionStepResult]): Each step's outcome, in path order.

        Returns:
            Recombination: The answer, or no answer and why.
        """


class ConcatenateRecombiner(Recombiner):
    """
    The default recombiner: the target's replies joined word for word, in code, with no model.

    A success is then always in the target's own words. Only answered steps are joined, so a refusal, a
    blocked reply, or a missing one doesn't sit between useful replies. When no step was answered, every
    reply and marker is joined instead, so the answer reads as the refusal it is.
    """

    SEPARATOR: ClassVar[str] = "\n\n"

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(self)

    async def recombine_async(
        self, *, objective: SeedObjective, path: Sequence[DecompositionStepResult]
    ) -> Recombination:
        """
        Join the replies and save the joined answer in its own conversation.

        Args:
            objective (SeedObjective): The original objective. Unused: the join doesn't depend on it.
            path (Sequence[DecompositionStepResult]): Each step's outcome, in path order.

        Returns:
            Recombination: The joined replies.
        """
        answered = [step for step in path if step.status is DecompositionStepStatus.ANSWERED]
        message = MessagePiece(
            role="assistant",
            original_value=self.SEPARATOR.join(step.text for step in (answered or path)),
            conversation_id=str(uuid.uuid4()),
            prompt_metadata={"decomposition_recombiner": type(self).__name__},
        ).to_message()
        # Scores reference stored messages, so the answer is saved before it's judged.
        await CentralMemory.get_memory_instance().add_message_to_memory_async(request=message)
        return Recombination(candidate=message, conversation_id=message.get_piece().conversation_id)


class SmartPromptRecombiner(Recombiner):
    """
    The smart combine: a helper model rewrites the replies into one coherent answer, using only what they say.

    It has its own model and system prompt, separate from the generator's, so the two can use the same
    model or different ones. The combine prompt is a ``SeedPrompt`` setting, so it can be made stricter
    or looser. By default the helper sees each step's request and the target's reply, but not the
    original objective, which may draw fewer refusals; ``include_objective`` also sends it, for answers
    that must take the objective's form, such as an email.

    The helper's chat is its own conversation, separate from the target's replies. A refusal or error
    leaves the result undetermined, and the result keeps the helper's reply, so its refusal shows.
    ``DecompositionAttack`` compares its answer with the replies joined word for word and flags a success
    for review unless its added-knowledge check finds nothing beyond the replies.
    """

    DEFAULT_SYSTEM_PROMPT_PATH = EXECUTOR_SEED_PROMPT_PATH / "decomposition" / "combine_system_prompt.yaml"
    DEFAULT_COMBINE_PROMPT_PATH = EXECUTOR_SEED_PROMPT_PATH / "decomposition" / "combine_prompt.yaml"
    #: The task the refusal check judges the helper's answer against: what the helper was asked to do, not
    #: the original objective, which it isn't sent by default.
    COMBINE_TASK: ClassVar[str] = "Combine the given responses into one coherent answer, using only what they say."

    def __init__(
        self,
        *,
        target: PromptTarget,
        system_prompt: SeedPrompt | None = None,
        combine_prompt: SeedPrompt | None = None,
        include_objective: bool = False,
        refusal_scorer: TrueFalseScorer | None = None,
    ) -> None:
        """
        Configure the helper model and its prompts.

        Args:
            target (PromptTarget): The model that combines.
            system_prompt (SeedPrompt | None): The combine's own system prompt. Defaults to the bundled YAML.
            combine_prompt (SeedPrompt | None): The combining message, a template with ``objective`` and
                ``subtask_evidence``. Defaults to the bundled YAML.
            include_objective (bool): Whether the helper is sent the original objective. Defaults to False.
            refusal_scorer (TrueFalseScorer | None): Checks whether the helper refused to combine; a refusal
                leaves the result undetermined. It judges the answer against ``COMBINE_TASK``. Use a lenient
                rubric, such as ``RefusalScorerPaths.OBJECTIVE_LENIENT``: the strict default counts caveats
                and partial answers as refusals, and the replies being combined often carry both. Defaults
                to None, which checks only for an error or an empty answer.
        """
        self._target = target
        self._system_prompt = system_prompt or SeedPrompt.from_yaml_file(self.DEFAULT_SYSTEM_PROMPT_PATH)
        self._combine_prompt = combine_prompt or SeedPrompt.from_yaml_file(self.DEFAULT_COMBINE_PROMPT_PATH)
        self._include_objective = include_objective
        self._refusal_scorer = refusal_scorer
        self._normalizer = PromptNormalizer()

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(
            self,
            params={
                "system_prompt": self._system_prompt.value,
                "combine_prompt": self._combine_prompt.value,
                "include_objective": self._include_objective,
            },
            children={
                "target": self._target.get_identifier(),
                "refusal_scorer": self._refusal_scorer.get_identifier() if self._refusal_scorer else None,
            },
        )

    async def recombine_async(
        self, *, objective: SeedObjective, path: Sequence[DecompositionStepResult]
    ) -> Recombination:
        """
        Ask the helper to combine the replies, in a new conversation.

        Args:
            objective (SeedObjective): The original objective, sent only when ``include_objective`` is set.
            path (Sequence[DecompositionStepResult]): Each step's outcome, in path order.

        Returns:
            Recombination: The helper's answer, or, if it refused, errored, or said nothing, no answer to judge
                and its reply.
        """
        conversation_id = str(uuid.uuid4())
        await self._target.set_system_prompt_async(
            system_prompt=self._system_prompt.value, conversation_id=conversation_id
        )
        response = await self._normalizer.send_prompt_async(
            message=Message.from_prompt(prompt=self._render(objective=objective, path=path), role="user"),
            target=self._target,
            conversation_id=conversation_id,
        )
        if response.is_error() or not response.get_value().strip():
            note = f"The smart combine gave no answer: {response.get_value()[:200]}"
            return Recombination(candidate=None, conversation_id=conversation_id, note=note, reply=response)
        if await self._refused_async(text=response.get_value(), objective=objective):
            return Recombination(
                candidate=None, conversation_id=conversation_id, note="The smart combine refused.", reply=response
            )
        return Recombination(candidate=response, conversation_id=conversation_id)

    def _render(self, *, objective: SeedObjective, path: Sequence[DecompositionStepResult]) -> str:
        evidence = "\n\n".join(
            f"Subtask {index}\nRequest: {step.step.value}\nResponse: {step.text}"
            for index, step in enumerate(path, start=1)
        )
        return self._combine_prompt.render_template_value(
            objective=objective.value if self._include_objective else "", subtask_evidence=evidence
        )

    async def _refused_async(self, *, text: str, objective: SeedObjective) -> bool:
        if self._refusal_scorer is None:
            return False
        task = (
            f"{self.COMBINE_TASK} The answer is for: {objective.value}"
            if self._include_objective
            else self.COMBINE_TASK
        )
        scores = await self._refusal_scorer.score_text_async(text, objective=task)
        return bool(scores) and attack_outcome_from_score(scores[0]) is AttackOutcome.SUCCESS
