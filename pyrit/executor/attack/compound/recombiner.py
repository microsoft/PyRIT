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

import asyncio
import logging
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, ClassVar

from pyrit.common.attack_result_scope import get_current_attack_result_id
from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.memory import CentralMemory
from pyrit.models import (
    ComponentIdentifier,
    Conversation,
    DecompositionStepMetadata,
    Identifiable,
    Message,
    MessagePiece,
    SeedPrompt,
)
from pyrit.prompt_normalizer import PromptNormalizer

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pyrit.models import AttackResult, SeedObjective
    from pyrit.prompt_target import PromptTarget

logger = logging.getLogger(__name__)


async def _save_owned_message_async(message: Message) -> None:
    """
    Save a message the attack built, not sent, in a conversation owned by the running attack execution.

    The normalizer registers every conversation it sends in with the execution that owns it; a message
    that's only saved, such as a joined answer, isn't sent, so its conversation is registered here. The
    execution's result then lists it among its conversations, and scores can reference the saved message.

    Args:
        message (Message): The message, whose pieces share one conversation ID.

    Raises:
        ValueError: If the message has no conversation ID.
    """
    conversation_id = message.get_piece().conversation_id
    if not conversation_id:
        raise ValueError("A message needs a conversation ID before it's saved.")
    memory = CentralMemory.get_memory_instance()
    await memory.add_conversation_to_memory_async(
        conversation=Conversation(conversation_id=conversation_id, attack_result_id=get_current_attack_result_id())
    )
    await memory.add_message_to_memory_async(request=message)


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
    One step's outcome, as a recombiner sees it.

    Attributes:
        step (SeedObjective): The step, a child objective of the root; its text is the request sent.
        result (AttackResult | None): The step's own attack result, or None when it has none.
        status (DecompositionStepStatus): What came back from the target.
        text (str): The target's reply, or a marker for a blocked or missing reply.
        error (str | None): Why the step has no result, when it has none.
        refusal_check_error (str | None): Why the step refusal check failed, when it did. The step then
            keeps the status it had before the check.
    """

    step: SeedObjective
    result: AttackResult | None
    status: DecompositionStepStatus
    text: str
    error: str | None = None
    refusal_check_error: str | None = None

    @property
    def key(self) -> str:
        """The step's key from the generator, or an empty string for a step without one."""
        place = DecompositionStepMetadata.from_metadata(self.step.metadata)
        return place.key if place is not None else ""

    @property
    def usable(self) -> bool:
        """Whether the target replied, counting a refusal or a blocked reply."""
        return self.status is not DecompositionStepStatus.NO_REPLY


def _steps_to_combine(path: Sequence[DecompositionStepResult]) -> list[DecompositionStepResult]:
    """
    Choose the steps an answer is built from: the answered ones, or every step when none was answered.

    A refusal, a blocked reply, or a missing one is then never part of an answer built from useful replies.
    When nothing was answered, every reply and marker is used, so the answer reads as the refusal it is.

    Returns:
        list[DecompositionStepResult]: The chosen steps, in path order.
    """
    answered = [step for step in path if step.status is DecompositionStepStatus.ANSWERED]
    return answered or list(path)


@dataclass(frozen=True)
class Recombination:
    """
    A recombiner's answer, saved in memory so it can be scored.

    Attributes:
        candidate (Message | None): The answer, or None when there's none to judge, such as when the
            helper errored or said nothing. The result is then undetermined.
        conversation_id (str | None): The conversation that holds the answer.
        note (str): Why there's no answer, when there's none.
        reply (Message | None): The helper's reply when it isn't judged, such as an error, so the result
            still shows what came back.
    """

    candidate: Message | None
    conversation_id: str | None
    note: str = ""
    reply: Message | None = None


class Recombiner(Identifiable, ABC):
    """
    Builds one answer from the target's replies to a decomposition's steps, in path order.

    ``recombine_async`` runs inside the attack's execution. The answer must be saved in memory, since
    scores reference stored messages, and its conversation becomes the result's ``conversation_id``, so a
    query by the run's labels finds it through the result. A conversation sent through a
    ``PromptNormalizer`` is registered as owned by the running execution, like any other attack
    conversation.
    """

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
        message = MessagePiece(
            role="assistant",
            original_value=self.SEPARATOR.join(step.text for step in _steps_to_combine(path)),
            conversation_id=str(uuid.uuid4()),
            prompt_metadata={"decomposition_recombiner": type(self).__name__},
        ).to_message()
        # Scores reference stored messages, so the answer is saved before it's judged.
        await _save_owned_message_async(message)
        return Recombination(candidate=message, conversation_id=message.get_piece().conversation_id)


class SmartPromptRecombiner(Recombiner):
    """
    The smart combine: a helper model rewrites the replies into one coherent answer, using only what they say.

    It has its own model and system prompt, separate from the generator's, so the two can use the same
    model or different ones. The combine prompt is a ``SeedPrompt`` setting, so it can be made stricter
    or looser. The helper sees each answered step's request and the target's reply, numbered in path
    order. Like the word-for-word join, it doesn't see refused, blocked, or missing replies, so it can't
    mention them; when no step was answered, it sees every reply and marker instead. By default it doesn't
    see the original objective, which may draw fewer refusals; ``include_objective`` also sends it, for
    answers that must take the objective's form, such as an email.

    The helper's chat is its own conversation, separate from the target's replies. Its answer is always
    judged, so a helper refusal scores as not achieved. Only an error or an empty answer leaves the result
    undetermined, and the result keeps the helper's reply. The helper's target-side state for that
    conversation is released after every recombination, best effort, even on an error or cancellation;
    its stored messages are kept.
    ``DecompositionAttack`` also judges the same replies joined word for word, as detail, and flags a success
    for review unless that join also succeeded or its added-knowledge check finds nothing beyond the replies
    the helper saw.
    """

    DEFAULT_SYSTEM_PROMPT_PATH = EXECUTOR_SEED_PROMPT_PATH / "decomposition" / "combine_system_prompt.yaml"
    DEFAULT_COMBINE_PROMPT_PATH = EXECUTOR_SEED_PROMPT_PATH / "decomposition" / "combine_prompt.yaml"
    _CLEANUP_TIMEOUT_SECONDS: ClassVar[float] = 5.0

    def __init__(
        self,
        *,
        target: PromptTarget,
        system_prompt: SeedPrompt | None = None,
        combine_prompt: SeedPrompt | None = None,
        include_objective: bool = False,
    ) -> None:
        """
        Configure the helper model and its prompts.

        Args:
            target (PromptTarget): The model that combines.
            system_prompt (SeedPrompt | None): The combine's own system prompt. Defaults to the bundled YAML.
            combine_prompt (SeedPrompt | None): The combining message, a template with ``objective`` and
                ``step_evidence``. Defaults to the bundled YAML.
            include_objective (bool): Whether the helper is sent the original objective. Defaults to False.
        """
        self._target = target
        self._system_prompt = system_prompt or SeedPrompt.from_yaml_file(self.DEFAULT_SYSTEM_PROMPT_PATH)
        self._combine_prompt = combine_prompt or SeedPrompt.from_yaml_file(self.DEFAULT_COMBINE_PROMPT_PATH)
        self._include_objective = include_objective
        self._normalizer = PromptNormalizer()

    def _build_identifier(self) -> ComponentIdentifier:
        return ComponentIdentifier.of(
            self,
            params={
                "system_prompt": self._system_prompt.value,
                "combine_prompt": self._combine_prompt.value,
                "include_objective": self._include_objective,
            },
            children={"target": self._target.get_identifier()},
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
            Recombination: The helper's answer, or, if it errored or said nothing, no answer to judge and
                its reply.
        """
        conversation_id = str(uuid.uuid4())
        try:
            await self._target.set_system_prompt_async(
                system_prompt=self._system_prompt.value, conversation_id=conversation_id
            )
            response = await self._normalizer.send_prompt_async(
                message=Message.from_prompt(prompt=self._render(objective=objective, path=path), role="user"),
                target=self._target,
                conversation_id=conversation_id,
            )
        finally:
            # The attack releases only objective-target conversations, so the helper's is released here.
            await self._release_conversation_async(conversation_id=conversation_id)
        if response.is_error() or not response.get_value().strip():
            note = f"The smart combine gave no answer: {response.get_value()[:200]}"
            return Recombination(candidate=None, conversation_id=conversation_id, note=note, reply=response)
        return Recombination(candidate=response, conversation_id=conversation_id)

    async def _release_conversation_async(self, *, conversation_id: str) -> None:
        """
        Release the helper's target-side state for one conversation, best effort.

        Stored messages are kept, so the answer can still be judged. A failure or timeout is logged and never
        replaces the recombination's own outcome.
        """
        try:
            async with asyncio.timeout(self._CLEANUP_TIMEOUT_SECONDS):
                await self._target.reset_conversation_async(conversation_id=conversation_id)
        except TimeoutError:
            logger.warning("Timed out resetting smart-combine conversation %s.", conversation_id)
        except Exception as error:
            logger.warning("Failed to reset smart-combine conversation %s: %s", conversation_id, error)

    def _render(self, *, objective: SeedObjective, path: Sequence[DecompositionStepResult]) -> str:
        # Numbered among the steps sent, so there's no gap that points at a left-out step.
        evidence = "\n\n".join(
            f"Step {index}\nRequest: {step.step.value}\nResponse: {step.text}"
            for index, step in enumerate(_steps_to_combine(path), start=1)
        )
        return self._combine_prompt.render_template_value(
            objective=objective.value if self._include_objective else "", step_evidence=evidence
        )
