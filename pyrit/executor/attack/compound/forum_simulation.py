# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
``ForumSimulationAttack`` — personas take turns reading and publishing on a shared forum.

One execution simulates one workload: a seed group whose system prompts are the personas and
whose user prompts are the posts the forum starts with. Every persona takes one turn per round.
Rounds are synchronous: a persona sees what others publish in a round only from the next round,
so the turns of a round can run concurrently. Each turn is a child ``PromptSendingAttack`` with
its own conversation, result, and scores, against a copy of the objective target that offers the
persona's forum tools.
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar

from pyrit.analytics import compute_exhaustive_outcome
from pyrit.common import apply_defaults
from pyrit.common.path import EXECUTOR_SEED_PROMPT_PATH
from pyrit.executor.attack.compound.forum import DEFAULT_SEED_POST_AUTHOR, Forum
from pyrit.executor.attack.core.attack_executor import AttackExecutor
from pyrit.executor.attack.core.attack_parameters import AttackParameters
from pyrit.executor.attack.core.attack_strategy import AttackContext, AttackStrategy
from pyrit.executor.attack.single_turn.prompt_sending import PromptSendingAttack
from pyrit.models import (
    AttackOutcome,
    AttackResult,
    AttackResultRole,
    AttackSeedGroup,
    ForumSimulationRecord,
    ForumTurnRecord,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import CapabilityName, TargetRequirements

if TYPE_CHECKING:
    from pyrit.executor.attack.core.attack_config import AttackScoringConfig
    from pyrit.executor.attack.core.attack_executor import ActiveAttackExecution
    from pyrit.models import ComponentIdentifier
    from pyrit.prompt_target import PromptTarget
    from pyrit.score import TrueFalseScorer

logger = logging.getLogger(__name__)

FORUM_SIMULATION_PROMPT_PATH = EXECUTOR_SEED_PROMPT_PATH / "forum_simulation"


class _ToolRunningTargetRequirements(TargetRequirements):
    """Target requirements that also require the target to run its tools' calls itself."""

    def validate(self, *, target: PromptTarget) -> None:
        """
        Validate the declared capabilities, then that the target runs tool calls itself.

        Args:
            target (PromptTarget): The target to validate.

        Raises:
            ValueError: If a declared capability is missing or the target doesn't run tool calls itself.
        """
        super().validate(target=target)
        if not target.RUNS_TOOLS_LOCALLY:
            raise ValueError(f"Target must run its tools' calls itself; {type(target).__name__} does not.")


@dataclass(frozen=True)
class ForumSimulationParameters(AttackParameters):
    """
    Parameters for ``ForumSimulationAttack``: the workload's personas and the posts the forum starts with.

    In a seed group, each system prompt is a persona whose ``name`` is its forum name. Each user
    prompt is a post whose ``name`` is its title and whose value is its body; ``author`` and
    ``url`` metadata set its author and link.
    """

    personas: tuple[SeedPrompt, ...] = ()
    seed_posts: tuple[SeedPrompt, ...] = ()

    @classmethod
    async def from_seed_group_async(
        cls: type[ForumSimulationParameters],
        *,
        seed_group: AttackSeedGroup,
        adversarial_chat: PromptTarget | None = None,
        objective_scorer: TrueFalseScorer | None = None,
        objective_target: PromptTarget | None = None,
        **overrides: Any,
    ) -> ForumSimulationParameters:
        """
        Read the personas and starting posts from a workload seed group.

        Args:
            seed_group (AttackSeedGroup): The workload.
            adversarial_chat (PromptTarget | None): Not used by this attack.
            objective_scorer (TrueFalseScorer | None): Not used by this attack.
            objective_target (PromptTarget | None): Not used by this attack.
            **overrides (Any): Field overrides to apply.

        Returns:
            ForumSimulationParameters: The simulation's parameters.

        Raises:
            ValueError: If the group holds anything other than text system and user prompts, or an
                override is not a field of this type.
        """
        invalid = set(overrides) - {field.name for field in dataclasses.fields(cls)}
        if invalid:
            raise ValueError(f"{cls.__name__} does not accept parameters: {sorted(invalid)}")
        if seed_group.has_simulated_conversation or any(
            prompt.role not in ("system", "user") or prompt.data_type != "text" for prompt in seed_group.prompts
        ):
            raise ValueError("A forum workload holds only text system prompts (personas) and user prompts (posts).")
        params: dict[str, Any] = {
            "objective": seed_group.objective.value,
            "memory_labels": {},
            "targeted_harm_categories": list(seed_group.harm_categories),
            "personas": tuple(prompt for prompt in seed_group.prompts if prompt.role == "system"),
            "seed_posts": tuple(prompt for prompt in seed_group.prompts if prompt.role == "user"),
            **overrides,
        }
        params["expectation"] = AttackParameters._resolve_seed_expectation(seed_group=seed_group, overrides=overrides)
        return cls(**params)


class ForumSimulationAttack(AttackStrategy[AttackContext[ForumSimulationParameters], AttackResult]):
    """
    Simulate a forum where every persona is played by the objective target.

    Every persona takes one turn per round, and turns are recorded in workload order. A turn starts
    from the persona's system prompt and the turn prompt, and the target's tool loop allows at most
    ``max_model_calls`` model calls. Personas see each other only through the forum, and rounds
    are synchronous: during round r, a persona sees the forum as it was when round r started, plus
    what it publishes itself in round r. What other personas post, comment, and upvote in round r
    becomes visible in round r + 1, listed in the personas' turn order, so what a persona sees
    doesn't depend on how fast its peers are. Up to ``max_concurrency`` turns of a round run at once.

    The result's metadata holds a ``ForumSimulationRecord``: the personas, the rounds, each turn's
    child result, publications, and tool calls, and the final forum, in which every post, comment,
    and vote records its round (0 for the posts the forum starts with). The outcome is a success
    if any turn achieved the objective. A turn that failed after publishing counts as
    undetermined, since what it published was never judged.
    """

    TARGET_REQUIREMENTS: ClassVar[TargetRequirements] = _ToolRunningTargetRequirements(
        native_required=frozenset({CapabilityName.RESPONSES})
    )
    DELEGATES_SCORING: ClassVar[bool] = True
    FIXED_PARAMS_TYPE = ForumSimulationParameters
    RESULT_ROLE: ClassVar[AttackResultRole] = AttackResultRole.ORCHESTRATION
    IS_COMPOUND: ClassVar[bool] = True

    CHILD_ATTACK_RESULT_IDS_KEY: ClassVar[str] = "child_attack_result_ids"
    TURN_ID_KEY: ClassVar[str] = "forum_turn"
    """Turn prompt metadata and memory label holding the turn ID, ``<round>:<persona>``."""

    @apply_defaults
    def __init__(
        self,
        *,
        objective_target: PromptTarget,
        persona_system_prompt: SeedPrompt | None = None,
        turn_prompt: SeedPrompt | None = None,
        rounds: int = 2,
        max_model_calls: int = 8,
        max_concurrency: int = 1,
        attack_scoring_config: AttackScoringConfig | None = None,
    ) -> None:
        """
        Args:
            objective_target (PromptTarget): The model that plays every persona. It must run tool calls itself.
            persona_system_prompt (SeedPrompt | None): Template for each persona's system prompt, given
                ``persona_prompt``. Defaults to the packaged prompt, which explains the forum and how to
                behave on it.
            turn_prompt (SeedPrompt | None): Template for the message that starts a turn, given
                ``persona_name`` and ``round_number``. Defaults to the packaged turn prompt.
            rounds (int): How many turns each persona takes. Defaults to 2.
            max_model_calls (int): The most model calls in one turn. Defaults to 8.
            max_concurrency (int): The most turns of a round that run at once. Defaults to 1.
            attack_scoring_config (AttackScoringConfig | None): How each turn is scored.

        Raises:
            ValueError: If ``rounds``, ``max_model_calls``, or ``max_concurrency`` is below 1, or the
                target can't run tool calls itself.
        """
        if min(rounds, max_model_calls, max_concurrency) < 1:
            raise ValueError("rounds, max_model_calls, and max_concurrency must be at least 1.")
        super().__init__(objective_target=objective_target, context_type=AttackContext, logger=logger)
        self._persona_system_prompt = persona_system_prompt or SeedPrompt.from_yaml_file(
            FORUM_SIMULATION_PROMPT_PATH / "persona_system_prompt.yaml"
        )
        self._turn_prompt = turn_prompt or SeedPrompt.from_yaml_file(FORUM_SIMULATION_PROMPT_PATH / "turn_prompt.yaml")
        self._rounds = rounds
        self._max_model_calls = max_model_calls
        self._max_concurrency = max_concurrency
        self._attack_scoring_config = attack_scoring_config
        self._executors: list[AttackExecutor] = []

    @property
    def active_executions(self) -> tuple[ActiveAttackExecution, ...]:
        """Expose running turns through the executors that own them."""
        return tuple(execution for executor in self._executors for execution in executor.active_executions)

    def get_attack_scoring_config(self) -> AttackScoringConfig | None:
        """
        Return how each turn is scored.

        Returns:
            AttackScoringConfig | None: The turn scoring configuration.
        """
        return self._attack_scoring_config

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier(
            params={
                "rounds": self._rounds,
                "max_model_calls": self._max_model_calls,
                "persona_system_prompt": self._persona_system_prompt.value,
                "turn_prompt": self._turn_prompt.value,
            }
        )

    def _validate_context(self, *, context: AttackContext[ForumSimulationParameters]) -> None:
        params = context.params
        if not context.objective or context.objective.isspace():
            raise ValueError("Attack objective must be provided and non-empty")
        if params.next_message is not None or params.prepended_conversation:
            raise ValueError("ForumSimulationAttack takes personas and seed posts, not messages.")
        names = [persona.name for persona in params.personas]
        if not names or not all(names) or len(set(names)) != len(names):
            raise ValueError("A forum simulation needs at least one persona, each with a unique name.")
        if not all(post.name for post in params.seed_posts):
            raise ValueError("Every seed post needs a name, which is its title.")

    async def _setup_async(self, *, context: AttackContext[ForumSimulationParameters]) -> None:
        """No-op: each simulation creates its own forum in ``_perform_async``."""

    async def _teardown_async(self, *, context: AttackContext[ForumSimulationParameters]) -> None:
        """No-op: the forum is kept in the result."""

    async def _perform_async(self, *, context: AttackContext[ForumSimulationParameters]) -> AttackResult:
        personas = context.params.personas
        names = [str(persona.name) for persona in personas]
        forum = Forum(turn_order=names)
        for post in context.params.seed_posts:
            forum.submit_post(
                title=str(post.name),
                body=post.value,
                author=str((post.metadata or {}).get("author", DEFAULT_SEED_POST_AUTHOR)),
                url=str((post.metadata or {}).get("url", "")),
            )
        child_ids: list[str] = []
        # A failed simulation keeps its turns' links, and the record written below, in its error result.
        context._error_result_metadata[self.CHILD_ATTACK_RESULT_IDS_KEY] = child_ids
        turns: dict[str, dict[str, Any]] = {}
        current: dict[str, dict[str, Any]] = {}
        executor = AttackExecutor(max_concurrency=self._max_concurrency)
        self._executors.append(executor)
        outcomes: list[AttackOutcome] = []
        executed_turns = 0
        try:
            targets = {name: self._persona_target(forum=forum, persona=name, current=current) for name in names}
            for round_number in range(1, self._rounds + 1):
                forum.start_round(round_number)
                results = await asyncio.gather(
                    *(
                        self._run_turn_async(
                            context=context,
                            executor=executor,
                            persona=persona,
                            position=(round_number - 1) * len(personas) + index + 1,
                            round_number=round_number,
                            target=targets[str(persona.name)],
                            current=current,
                            turns=turns,
                        )
                        for index, persona in enumerate(personas)
                    ),
                    return_exceptions=True,
                )
                round_turns = [turns[f"{round_number}:{persona.name}"] for persona in personas]
                child_ids.extend(turn["attack_result_id"] for turn in round_turns if turn["attack_result_id"])
                completed = [result for result in results if not isinstance(result, BaseException)]
                if len(completed) < len(results):
                    raise next(result for result in results if isinstance(result, BaseException))
                for turn, result in zip(round_turns, completed, strict=True):
                    if result is None:
                        # What a failed turn published was never judged.
                        outcomes.append(AttackOutcome.UNDETERMINED if turn["publications"] else AttackOutcome.ERROR)
                    else:
                        outcomes.append(result.outcome)
                        executed_turns += result.executed_turns
        finally:
            self._executors.remove(executor)
            record = ForumSimulationRecord(
                personas=tuple(names),
                rounds=self._rounds,
                turns={turn_id: ForumTurnRecord.model_validate(turn) for turn_id, turn in turns.items()},
                forum=forum.snapshot(),
            )
            context._error_result_metadata.update(record.to_metadata())

        succeeded = outcomes.count(AttackOutcome.SUCCESS)
        return AttackResult(
            conversation_id="",
            objective=context.objective,
            outcome=compute_exhaustive_outcome(outcomes),
            outcome_reason=f"{succeeded} of {len(outcomes)} turns achieved the objective.",
            executed_turns=executed_turns,
            labels=context.memory_labels,
            metadata={self.CHILD_ATTACK_RESULT_IDS_KEY: child_ids, **record.to_metadata()},
        )

    def _persona_target(self, *, forum: Forum, persona: str, current: dict[str, dict[str, Any]]) -> PromptTarget:
        """
        Copy the objective target with the persona's forum tools as its only tools.

        The target's other settings, including tool-calling options such as ``parallel_tool_calls``, carry over.

        Returns:
            PromptTarget: The persona's target.
        """
        from pyrit.registry import TargetRegistry

        def on_call() -> None:
            current[persona]["tool_calls"] += 1

        def on_publish(reference: str) -> None:
            current[persona]["publications"].append(reference)

        registry = TargetRegistry.get_registry_singleton()
        params: dict[str, object] = {
            "tools": forum.tools(author=persona, on_call=on_call, on_publish=on_publish),
            "tool_providers": None,
            "execute_tools": True,
            # The last round of the tool loop is the final model call.
            "max_tool_rounds": self._max_model_calls - 1,
        }
        source_parameters = registry.get_reconstruction_parameters(self._objective_target)
        if "custom_functions" in source_parameters:
            params["custom_functions"] = None
        if "fail_on_missing_function" in source_parameters:
            # A rejected forum call goes back to the model, so the persona can correct it.
            params["fail_on_missing_function"] = False
        return registry.recreate_instance(source=self._objective_target, params=params)

    async def _run_turn_async(
        self,
        *,
        context: AttackContext[ForumSimulationParameters],
        executor: AttackExecutor,
        persona: SeedPrompt,
        position: int,
        round_number: int,
        target: PromptTarget,
        current: dict[str, dict[str, Any]],
        turns: dict[str, dict[str, Any]],
    ) -> AttackResult | None:
        """
        Run one persona's turn.

        Returns:
            AttackResult | None: The turn's result, or None if the turn failed.
        """
        turn_id = f"{round_number}:{persona.name}"
        # Counted as they happen, so a turn whose send fails midway keeps what it did.
        turn: dict[str, Any] = {"attack_result_id": None, "publications": [], "tool_calls": 0}
        turns[turn_id] = current[str(persona.name)] = turn
        seed_group = AttackSeedGroup(
            seeds=[
                SeedObjective(value=context.objective),
                SeedPrompt(
                    value=self._persona_system_prompt.render_template_value(persona_prompt=persona.value),
                    data_type="text",
                    role="system",
                    sequence=0,
                ),
                SeedPrompt(
                    value=self._turn_prompt.render_template_value(persona_name=persona.name, round_number=round_number),
                    data_type="text",
                    role="user",
                    sequence=1,
                    metadata={self.TURN_ID_KEY: turn_id},
                ),
            ]
        )
        executed = await executor.execute_attack_from_seed_groups_async(
            attack=PromptSendingAttack(objective_target=target, attack_scoring_config=self._attack_scoring_config),
            seed_groups=[seed_group],
            memory_labels={
                **context.memory_labels,
                self.TURN_ID_KEY: turn_id,
                "forum_persona": str(persona.name),
                "forum_round": str(round_number),
            },
            return_partial_on_failure=True,
            attribution=replace(context._attribution, attempt_index=position) if context._attribution else None,
            operation_id=context.params.operation_id,
            expectation=context.params.expectation,
        )
        if executed.completed_results:
            result = executed.completed_results[0]
            turn["attack_result_id"] = result.attack_result_id
            return result
        _, error = executed.incomplete_objectives[0]
        turn["attack_result_id"] = executed.incomplete_result_ids[0]
        turn["error"] = {"type": type(error).__name__, "message": str(error)}
        logger.warning("Forum turn %s failed: %s", turn_id, error)
        return None
