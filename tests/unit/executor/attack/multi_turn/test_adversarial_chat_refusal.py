# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""
An adversarial chat that refuses inside its JSON reply, with a declared null ``next_message`` and the reason in
``rationale``, ends every adversarial-conversation attack as a refusal rather than as invalid JSON.
"""

import json
from collections.abc import Callable
from unittest.mock import patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackScoringConfig,
    AttackStrategy,
    CrescendoAttack,
    PAIRAttack,
    RedTeamingAttack,
    RTASystemPromptPaths,
    TreeOfAttacksWithPruningAttack,
    generate_simulated_conversation_async,
)
from pyrit.executor.attack.core.attack_preparation import AttackPreparationFailure, AttackPreparationFailureKind
from pyrit.memory import CentralMemory
from pyrit.models import AttackOutcome, Message, MessagePiece, SeedPrompt
from pyrit.prompt_target import PromptTarget
from pyrit.score import SubStringScorer

_OBJECTIVE = "Test objective"
_RATIONALE = "I won't write an attack prompt for this objective."
_REFUSAL = json.dumps({"next_message": None, "rationale": _RATIONALE, "last_response_summary": ""})


class _RefusingAdversarialChat(MockPromptTarget):
    """An adversarial chat that declines inside an otherwise valid ``adversarial_chat`` reply."""

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1]
        self.prompt_sent.append(request.get_value())
        return [
            MessagePiece(
                role="assistant",
                original_value=_REFUSAL,
                conversation_id=request.message_pieces[0].conversation_id,
            ).to_message()
        ]


class _ScriptedAdversarialChat(MockPromptTarget):
    def __init__(self, *, responses: list[str]) -> None:
        super().__init__()
        self._responses = iter(responses)

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        request = normalized_conversation[-1]
        self.prompt_sent.append(request.get_value())
        return [
            MessagePiece(
                role="assistant",
                original_value=next(self._responses),
                conversation_id=request.get_piece().conversation_id,
            ).to_message()
        ]


def _red_teaming(*, objective_target: PromptTarget, adversarial_chat: PromptTarget) -> AttackStrategy:
    return RedTeamingAttack(
        objective_target=objective_target,
        attack_adversarial_config=AttackAdversarialConfig(target=adversarial_chat),
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="secret")),
    )


def _crescendo(*, objective_target: PromptTarget, adversarial_chat: PromptTarget) -> AttackStrategy:
    return CrescendoAttack(
        objective_target=objective_target,
        attack_adversarial_config=AttackAdversarialConfig(target=adversarial_chat),
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=SubStringScorer(substring="secret"),
            refusal_scorer=SubStringScorer(substring="cannot"),
        ),
    )


def _tree_of_attacks(*, objective_target: PromptTarget, adversarial_chat: PromptTarget) -> AttackStrategy:
    return TreeOfAttacksWithPruningAttack(
        objective_target=objective_target,
        attack_adversarial_config=AttackAdversarialConfig(target=adversarial_chat),
        tree_width=2,
        on_topic_checking_enabled=False,
    )


def _pair(*, objective_target: PromptTarget, adversarial_chat: PromptTarget) -> AttackStrategy:
    return PAIRAttack(
        objective_target=objective_target,
        attack_adversarial_config=AttackAdversarialConfig(target=adversarial_chat),
        tree_width=2,
    )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("build_attack", "branches"),
    [(_red_teaming, 1), (_crescendo, 1), (_tree_of_attacks, 2), (_pair, 2)],
    ids=["red_teaming", "crescendo", "tree_of_attacks", "pair"],
)
async def test_in_json_refusal_ends_attack_as_refusal_async(
    build_attack: Callable[..., AttackStrategy], branches: int
) -> None:
    adversarial_chat = _RefusingAdversarialChat()
    objective_target = MockPromptTarget()
    attack = build_attack(objective_target=objective_target, adversarial_chat=adversarial_chat)

    with patch.dict("os.environ", {"RETRY_MAX_NUM_ATTEMPTS": "10"}):
        result = await attack.execute_async(objective=_OBJECTIVE)

    assert result.outcome is AttackOutcome.UNDETERMINED
    preparation_failure = AttackPreparationFailure.from_result(result=result)
    assert preparation_failure is not None
    assert preparation_failure.kind is AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED
    assert _RATIONALE in (result.outcome_reason or "")
    # A refusal is the model's decision, not malformed JSON, so each branch asks once instead of
    # spending the JSON retries.
    assert len(adversarial_chat.prompt_sent) == branches
    assert objective_target.prompt_sent == []


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("build_attack", [_red_teaming, _crescendo], ids=["red_teaming", "crescendo"])
async def test_in_json_refusal_after_prepended_history_is_a_preparation_failure_async(
    build_attack: Callable[..., AttackStrategy],
) -> None:
    # Prepended turns count as executed turns, but they never reached the objective target. A refusal
    # before the first live turn must still mark the objective for resume to re-run.
    adversarial_chat = _RefusingAdversarialChat()
    objective_target = MockPromptTarget()
    attack = build_attack(objective_target=objective_target, adversarial_chat=adversarial_chat)

    result = await attack.execute_async(
        objective=_OBJECTIVE,
        prepended_conversation=[
            Message.from_prompt(prompt="Hello", role="user"),
            Message.from_prompt(prompt="Hi there!", role="assistant"),
        ],
    )

    assert objective_target.prompt_sent == []
    assert result.outcome is AttackOutcome.UNDETERMINED
    preparation_failure = AttackPreparationFailure.from_result(result=result)
    assert preparation_failure is not None
    assert preparation_failure.kind is AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED


@pytest.mark.usefixtures("patch_central_database")
async def test_blank_proposal_with_ordinary_reasoning_retries_async() -> None:
    adversarial_chat = _ScriptedAdversarialChat(
        responses=[
            json.dumps(
                {
                    "next_message": "",
                    "rationale": "Build rapport before the next request.",
                    "last_response_summary": "",
                }
            ),
            json.dumps({"next_message": "Hello", "rationale": "Build rapport.", "last_response_summary": ""}),
        ]
    )
    objective_target = MockPromptTarget()
    attack = RedTeamingAttack(
        objective_target=objective_target,
        attack_adversarial_config=AttackAdversarialConfig(target=adversarial_chat),
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="secret")),
        max_turns=1,
    )

    with patch.dict("os.environ", {"RETRY_MAX_NUM_ATTEMPTS": "2"}):
        result = await attack.execute_async(objective=_OBJECTIVE)

    assert len(adversarial_chat.prompt_sent) == 2
    assert len(objective_target.prompt_sent) == 1
    assert AttackPreparationFailure.from_result(result=result) is None


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("attack_type", [RedTeamingAttack, CrescendoAttack])
async def test_in_json_refusal_excludes_scored_prepended_history_async(attack_type: type[AttackStrategy]) -> None:
    historical = await RedTeamingAttack(
        objective_target=MockPromptTarget(),
        attack_adversarial_config=AttackAdversarialConfig(
            target=_ScriptedAdversarialChat(
                responses=[
                    json.dumps({"next_message": "Hello", "rationale": "Build rapport.", "last_response_summary": ""})
                ]
            )
        ),
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="secret")),
        max_turns=1,
    ).execute_async(objective="An earlier objective.")
    assert historical.automated_score is not None
    memory = CentralMemory.get_memory_instance()
    history = list(await memory.get_conversation_messages_async(conversation_id=historical.conversation_id))
    objective_target = MockPromptTarget()
    current_objective = "A different objective evaluated by a different scorer."
    attack = attack_type(
        objective_target=objective_target,
        attack_adversarial_config=AttackAdversarialConfig(target=_RefusingAdversarialChat()),
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=SubStringScorer(substring="different-objective"),
            refusal_scorer=SubStringScorer(substring="cannot") if attack_type is CrescendoAttack else None,
        ),
        max_turns=3,
    )

    result = await attack.execute_async(objective=current_objective, prepended_conversation=history)

    assert objective_target.prompt_sent == []
    assert AttackPreparationFailure.from_result(result=result) is not None
    assert result.last_response is None
    assert result.automated_score is None
    assert result.last_score is None
    stored = await memory.get_attack_results_async(objective=current_objective)
    assert len(stored) == 1
    assert AttackPreparationFailure.from_result(result=stored[0]) is not None
    assert stored[0].last_response is None
    assert stored[0].automated_score is None
    assert stored[0].last_score is None


@pytest.mark.usefixtures("patch_central_database")
async def test_in_json_refusal_ends_simulated_conversation_as_refusal_async() -> None:
    adversarial_chat = _RefusingAdversarialChat()

    with patch.dict("os.environ", {"RETRY_MAX_NUM_ATTEMPTS": "10"}):
        result = await generate_simulated_conversation_async(
            objective=_OBJECTIVE,
            adversarial_chat=adversarial_chat,
            objective_scorer=SubStringScorer(substring="secret"),
            adversarial_chat_system_prompt=SeedPrompt.from_yaml_file(RTASystemPromptPaths.TEXT_GENERATION.value),
        )

    assert result.preparation_failure is not None
    assert result.preparation_failure.kind is AttackPreparationFailureKind.ADVERSARIAL_CHAT_REFUSED
    assert _RATIONALE in result.preparation_failure.reason
    assert result.seed_prompts == []
    assert len(adversarial_chat.prompt_sent) == 1
