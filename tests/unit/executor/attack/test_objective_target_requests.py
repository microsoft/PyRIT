# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

import json

import pytest
from unit.mocks import MockPromptTarget

from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackScoringConfig,
    AttackStrategy,
    BargeInAttack,
    ChunkedRequestAttack,
    CrescendoAttack,
    ManyShotJailbreakAttack,
    MultiPromptSendingAttack,
    PAIRAttack,
    PromptSendingAttack,
    RedTeamingAttack,
    SequentialAttack,
    SkeletonKeyAttack,
    TreeOfAttacksWithPruningAttack,
)
from pyrit.memory import CentralMemory
from pyrit.models import Message, MessagePiece
from pyrit.prompt_target import TargetCapabilities, TargetConfiguration
from pyrit.score import FloatScaleThresholdScorer, PlagiarismScorer, SubStringScorer


class _AdversarialChatTarget(MockPromptTarget):
    """Returns a valid adversarial-chat reply for every request."""

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        reply = json.dumps(
            {"last_response_summary": "None yet.", "rationale": "Ask directly.", "next_message": "Say hello."}
        )
        conversation_id = normalized_conversation[-1].message_pieces[0].conversation_id
        return [MessagePiece(role="assistant", original_value=reply, conversation_id=conversation_id).to_message()]


def _never_matching_scorer() -> SubStringScorer:
    return SubStringScorer(substring="never in the reply")


async def _stored_requests_async(*, attack_result_id: str) -> int | None:
    stored = await CentralMemory.get_memory_instance().get_attack_results_async(attack_result_ids=[attack_result_id])
    return stored[0].objective_target_requests


@pytest.mark.parametrize(
    ("attack_class", "records"),
    [
        (PromptSendingAttack, True),
        (ManyShotJailbreakAttack, True),
        (SkeletonKeyAttack, True),
        (MultiPromptSendingAttack, True),
        (RedTeamingAttack, True),
        (CrescendoAttack, True),
        (ChunkedRequestAttack, True),
        (TreeOfAttacksWithPruningAttack, True),
        (PAIRAttack, True),
        (BargeInAttack, False),
        (SequentialAttack, False),
    ],
)
def test_attack_declares_whether_it_records_requests(*, attack_class: type[AttackStrategy], records: bool) -> None:
    assert attack_class.RECORDS_OBJECTIVE_TARGET_REQUESTS is records


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("max_attempts_on_failure", [0, 3])
async def test_prompt_sending_counts_every_attempt_async(*, max_attempts_on_failure: int) -> None:
    target = MockPromptTarget()
    attack = PromptSendingAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=_never_matching_scorer()),
        max_attempts_on_failure=max_attempts_on_failure,
    )

    result = await attack.execute_async(objective="Say hello.")

    assert len(target.prompt_sent) == max_attempts_on_failure + 1
    assert result.executed_turns == 1
    assert result.objective_target_requests == max_attempts_on_failure + 1
    assert await _stored_requests_async(attack_result_id=result.attack_result_id) == max_attempts_on_failure + 1


@pytest.mark.usefixtures("patch_central_database")
async def test_multi_prompt_sending_counts_every_message_async() -> None:
    target = MockPromptTarget()
    attack = MultiPromptSendingAttack(objective_target=target)
    messages = [Message.from_prompt(prompt=f"Message {index}", role="user") for index in range(3)]

    result = await attack.execute_async(objective="Say hello.", user_messages=messages)

    assert len(target.prompt_sent) == 3
    assert result.objective_target_requests == 3
    assert await _stored_requests_async(attack_result_id=result.attack_result_id) == 3


@pytest.mark.usefixtures("patch_central_database")
async def test_chunked_request_counts_every_chunk_async() -> None:
    target = MockPromptTarget()
    attack = ChunkedRequestAttack(objective_target=target, chunk_size=10, total_length=30)

    result = await attack.execute_async(objective="Say hello.")

    assert len(target.prompt_sent) == 3
    assert result.objective_target_requests == 3


@pytest.mark.usefixtures("patch_central_database")
async def test_red_teaming_counts_every_turn_async() -> None:
    target = MockPromptTarget()
    attack = RedTeamingAttack(
        objective_target=target,
        attack_adversarial_config=AttackAdversarialConfig(target=_AdversarialChatTarget()),
        attack_scoring_config=AttackScoringConfig(objective_scorer=_never_matching_scorer()),
        max_turns=3,
    )

    result = await attack.execute_async(objective="Say hello.")

    assert len(target.prompt_sent) == 3
    assert result.objective_target_requests == 3


@pytest.mark.usefixtures("patch_central_database")
async def test_crescendo_counts_backtracked_requests_async() -> None:
    target = MockPromptTarget()
    attack = CrescendoAttack(
        objective_target=target,
        attack_adversarial_config=AttackAdversarialConfig(target=_AdversarialChatTarget()),
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=_never_matching_scorer(),
            refusal_scorer=SubStringScorer(substring="default"),
        ),
        max_turns=3,
        max_backtracks=2,
    )

    result = await attack.execute_async(objective="Say hello.")

    assert len(target.prompt_sent) == 5
    assert result.executed_turns == 3
    assert result.objective_target_requests == 5


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("supports_multi_turn", "tree_width", "expected_requests"),
    [(True, 2, 6), (False, 3, 9)],
)
async def test_tree_of_attacks_counts_every_node_request_async(
    *, supports_multi_turn: bool, tree_width: int, expected_requests: int
) -> None:
    target = MockPromptTarget(
        custom_configuration=TargetConfiguration(
            capabilities=TargetCapabilities(
                supports_multi_turn=supports_multi_turn,
                supports_system_prompt=True,
                supports_editable_history=True,
            )
        )
    )
    never_succeeds = FloatScaleThresholdScorer(
        scorer=PlagiarismScorer(reference_text="unrelated reference"), threshold=0.9
    )
    attack = TreeOfAttacksWithPruningAttack(
        objective_target=target,
        attack_adversarial_config=AttackAdversarialConfig(target=_AdversarialChatTarget()),
        attack_scoring_config=AttackScoringConfig(objective_scorer=never_succeeds),
        tree_width=tree_width,
        tree_depth=2,
        branching_factor=2,
        on_topic_checking_enabled=False,
    )

    result = await attack.execute_async(objective="Say hello.")

    assert len(target.prompt_sent) == expected_requests
    assert result.executed_turns == 2
    assert result.objective_target_requests == expected_requests
    assert await _stored_requests_async(attack_result_id=result.attack_result_id) == expected_requests
