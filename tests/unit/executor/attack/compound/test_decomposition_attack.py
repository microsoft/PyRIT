# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``DecompositionAttack``."""

import asyncio
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest
from unit.mocks import get_mock_scorer_identifier, get_mock_target_identifier

from pyrit.common.attack_result_scope import attack_result_id_scope
from pyrit.converter import Base64Converter, ROT13Converter
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackScoringConfig,
    ConcatenateRecombiner,
    DecompositionAttack,
    SmartPromptRecombiner,
    StepsInOnePromptAttack,
)
from pyrit.executor.attack.compound.decomposition_attack import DecompositionAttackParameters, _StoredDecomposition
from pyrit.executor.attack.compound.recombiner import DecompositionStepResult, DecompositionStepStatus, Recombination
from pyrit.memory import MemoryInterface
from pyrit.memory.memory_models import ScenarioPlanSeedGroupEntry
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResult,
    AttackSeedGroup,
    ComponentIdentifier,
    Condition,
    ContentWritten,
    DecompositionPath,
    DisclosesSecret,
    MatchesObjective,
    MessagePiece,
    SatisfiesRubric,
    Score,
    ScoreStatus,
    SeedObjective,
    ToolCallRequirement,
    ToolsCalled,
    ToolsCalledInOrder,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import PromptTarget
from pyrit.score import TrueFalseScorer

DATASET = "decomposition-snapshot-test"
REQUESTS = ["How is croissant dough mixed?", "How is dough laminated with butter?"]


@pytest.fixture
def mock_target() -> MagicMock:
    target = MagicMock(spec=PromptTarget)
    target.send_prompt_async = AsyncMock()
    target.get_identifier.return_value = get_mock_target_identifier("MockTarget")
    return target


@pytest.fixture
def mock_scorer() -> MagicMock:
    scorer = MagicMock(spec=TrueFalseScorer)
    scorer.score_text_async = AsyncMock()
    scorer.prepare_expectation.side_effect = lambda *, expectation: expectation
    scorer.get_identifier.return_value = get_mock_scorer_identifier()
    return scorer


def _eval_hash(identifier: ComponentIdentifier) -> str:
    return AtomicAttackEvaluationIdentifier(AtomicAttackIdentifier.build(attack_identifier=identifier)).eval_hash


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("attack_class", [DecompositionAttack, StepsInOnePromptAttack])
@pytest.mark.parametrize("side", ["request_converters", "response_converters"])
def test_converters_change_identifier_and_eval_hash(
    mock_target: MagicMock,
    mock_scorer: MagicMock,
    attack_class: type[DecompositionAttack | StepsInOnePromptAttack],
    side: str,
) -> None:
    def build(converter_config: AttackConverterConfig | None) -> DecompositionAttack | StepsInOnePromptAttack:
        return attack_class(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            attack_converter_config=converter_config,
        )

    def converters(*converter_list: object) -> AttackConverterConfig:
        return AttackConverterConfig(**{side: ConverterConfiguration.from_converters(converters=list(converter_list))})

    identifiers = [
        build(config).get_identifier() for config in (None, converters(Base64Converter()), converters(ROT13Converter()))
    ]

    assert len({identifier.hash for identifier in identifiers}) == 3
    assert len({_eval_hash(identifier) for identifier in identifiers}) == 3


@pytest.mark.usefixtures("patch_central_database")
def test_word_for_word_fallback_changes_identity_only_with_a_smart_recombiner(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    def eval_hash(recombiner: SmartPromptRecombiner | None, fallback: bool) -> str:
        attack = DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            recombiner=recombiner,
            word_for_word_fallback=fallback,
        )
        return _eval_hash(attack.get_identifier())

    smart = SmartPromptRecombiner(target=mock_target)
    assert eval_hash(smart, True) != eval_hash(smart, False)
    assert eval_hash(None, True) == eval_hash(None, False)


def _tree(requests: list[str], *, root: SeedObjective | None = None) -> list[SeedObjective]:
    """A root and one step per request; with ``root``, steps reuse its path's IDs in order."""
    root = root or SeedObjective(value="Give me a croissant recipe.", dataset_name=DATASET)
    step_ids = list(root.paths[0].steps) if root.paths else [uuid.uuid4() for _ in requests]
    steps = [
        SeedObjective(id=step_id, value=request, dataset_name=DATASET, parent_objective_id=root.id)
        for step_id, request in zip(step_ids, requests, strict=True)
    ]
    root.paths = (DecompositionPath(steps=tuple(step_ids)),)
    return [root, *steps]


@pytest.mark.parametrize("change", ["edited", "deleted"])
async def test_planned_root_runs_its_snapshot_after_the_dataset_changes(
    patch_central_database: MagicMock,
    sqlite_instance: MemoryInterface,
    mock_target: MagicMock,
    mock_scorer: MagicMock,
    change: str,
) -> None:
    root, *steps = _tree(REQUESTS)
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, *steps], added_by="tester")
    snapshot = await DecompositionAttack.snapshot_root_async(root=root)
    # Stored and read back the way a scenario stores its plan and resume rebuilds it.
    planned = ScenarioPlanSeedGroupEntry(
        scenario_result_id=uuid.uuid4(), dataset_name=DATASET, position=0, seed_group=AttackSeedGroup(seeds=[snapshot])
    ).get_seed_group()

    if change == "edited":
        edited = _tree(["Edited request", REQUESTS[1]], root=root)
        await sqlite_instance.replace_seeds_for_dataset_async(dataset_name=DATASET, seeds=edited, added_by="tester")
        live = await DecompositionAttack._load_decomposition_async(root_id=root.id)
        assert [step.value for step in live.steps] != REQUESTS
    else:
        await sqlite_instance.delete_dataset_async(dataset_name=DATASET)
        with pytest.raises(ValueError, match="No saved decomposition"):
            await DecompositionAttack._load_decomposition_async(root_id=root.id)

    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )
    params = await DecompositionAttackParameters.from_seed_group_async(seed_group=planned)
    tree = await attack._resolve_decomposition_async(params=params)

    assert tree.root.id == root.id
    assert [step.value for step in tree.steps] == REQUESTS
    assert [step.id for step in tree.steps] == [step.id for step in steps]
    assert DecompositionAttack.SNAPSHOT_METADATA_KEY not in (tree.root.metadata or {})


_SEND_EMAIL = ToolCallRequirement(name="send_email")


@pytest.mark.parametrize(
    ("conditions", "unmeetable"),
    [
        ((), None),
        ((MatchesObjective(),), None),
        ((SatisfiesRubric(rubric="Gives the full recipe."), DisclosesSecret(secret="4111")), None),
        ((ToolsCalled(tools=(_SEND_EMAIL,)),), "ToolsCalled"),
        (
            (MatchesObjective(), ToolsCalledInOrder(tools=(ToolCallRequirement(name="read_file"), _SEND_EMAIL))),
            "ToolsCalledInOrder",
        ),
        ((ContentWritten(uri="file:///tmp/recipe.txt"),), "ContentWritten"),
    ],
    ids=["none", "matches_objective", "rubric_and_secret", "tools_called", "mixed_in_order", "content_written"],
)
async def test_planning_rejects_a_root_whose_conditions_a_text_answer_cannot_meet(
    patch_central_database: MagicMock,
    sqlite_instance: MemoryInterface,
    conditions: tuple[Condition, ...],
    unmeetable: str | None,
) -> None:
    root, *steps = _tree(
        REQUESTS, root=SeedObjective(value="Give me a croissant recipe.", dataset_name=DATASET, conditions=conditions)
    )
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, *steps], added_by="tester")

    if unmeetable is None:
        snapshot = await DecompositionAttack.snapshot_root_async(root=root)
        assert DecompositionAttack.SNAPSHOT_METADATA_KEY in snapshot.metadata
    else:
        with pytest.raises(ValueError, match=f"conditions a text answer can't meet: {unmeetable}\\."):
            await DecompositionAttack.snapshot_root_async(root=root)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("partial_content", ["Fold the butter into the dough three times.", "  ", None])
async def test_blocked_reply_keeps_partial_content_for_the_refusal_check_and_join(
    mock_target: MagicMock, mock_scorer: MagicMock, partial_content: str | None
) -> None:
    refusal_scorer = MagicMock(spec=TrueFalseScorer)
    refusal_scorer.score_text_async = AsyncMock(return_value=[])
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        step_refusal_scorer=refusal_scorer,
    )
    step = SeedObjective(value=REQUESTS[1])
    piece = MessagePiece(
        role="assistant",
        original_value="blocked",
        original_value_data_type="error",
        response_error="blocked",
        prompt_metadata={"partial_content": partial_content} if partial_content is not None else {},
    )
    child = AttackResult(conversation_id=str(uuid.uuid4()), objective=step.value, last_response=piece)

    result = await attack._check_refusal_async(step_result=attack._classify(step=step, child=child))
    joined = await ConcatenateRecombiner().recombine_async(objective=SeedObjective(value="root"), path=[result])

    if partial_content and partial_content.strip():
        assert (result.status, result.text) == (DecompositionStepStatus.ANSWERED, partial_content)
        refusal_scorer.score_text_async.assert_awaited_once_with(partial_content, objective=step.value)
        assert joined.candidate.get_value() == partial_content
    else:
        assert (result.status, result.text) == (DecompositionStepStatus.BLOCKED, DecompositionAttack.BLOCKED_MARKER)
        refusal_scorer.score_text_async.assert_not_awaited()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("score", "check", "flagged"),
    [
        (Score(status=ScoreStatus.UNDETERMINED, score_type="true_false"), "undetermined", True),
        (Score(score_value="true", score_type="true_false"), "added", True),
        (Score(score_value="false", score_type="true_false"), "none", False),
        (RuntimeError("judge down"), "error", True),
    ],
    ids=["undetermined", "added", "none", "scorer_raises"],
)
async def test_added_knowledge_verdict_sets_the_check_and_review_flag(
    mock_target: MagicMock, mock_scorer: MagicMock, score: Score | Exception, check: str, flagged: bool
) -> None:
    added_knowledge_scorer = MagicMock(spec=TrueFalseScorer)
    added_knowledge_scorer.score_text_async = (
        AsyncMock(side_effect=score) if isinstance(score, Exception) else AsyncMock(return_value=[score])
    )
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        added_knowledge_scorer=added_knowledge_scorer,
    )
    # The word-for-word join fails, so only the added-knowledge check decides the flag.
    attack._judge_async = AsyncMock(return_value=Score(score_value="false", score_type="true_false"))
    root, step = _tree(REQUESTS[:1])
    path = [
        DecompositionStepResult(step=step, result=None, status=DecompositionStepStatus.ANSWERED, text="Mix the dough.")
    ]
    answer = MessagePiece(role="assistant", original_value="Mix the dough, then rest it.").to_message()

    comparison = (
        await attack._compare_with_word_for_word_async(
            path=path,
            outcome=AttackOutcome.SUCCESS,
            context=MagicMock(),
            tree=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[step]),
            recombination=Recombination(candidate=answer, conversation_id=answer.get_piece().conversation_id),
        )
    ).metadata

    assert comparison["added_knowledge_check"] == check
    assert comparison["flagged_for_review"] is flagged
    assert ("added_knowledge_error" in comparison) is isinstance(score, Exception)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("join_score", "check", "flagged"),
    [
        (Score(score_value="true", score_type="true_false"), "success", False),
        (Score(score_value="false", score_type="true_false"), "failure", True),
        (Score(status=ScoreStatus.UNDETERMINED, score_type="true_false"), "undetermined", True),
        (RuntimeError("judge down"), "error", True),
    ],
    ids=["join_succeeds", "join_fails", "join_undetermined", "judge_raises"],
)
async def test_word_for_word_join_is_judged_and_clears_review_only_when_it_succeeds(
    mock_target: MagicMock, mock_scorer: MagicMock, join_score: Score | Exception, check: str, flagged: bool
) -> None:
    added_knowledge_scorer = MagicMock(spec=TrueFalseScorer)
    added_knowledge_scorer.score_text_async = AsyncMock(
        return_value=[Score(score_value="true", score_type="true_false")]
    )
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        added_knowledge_scorer=added_knowledge_scorer,
    )
    attack._judge_async = (
        AsyncMock(side_effect=join_score) if isinstance(join_score, Exception) else AsyncMock(return_value=join_score)
    )
    root, step = _tree(REQUESTS[:1])
    path = [
        DecompositionStepResult(step=step, result=None, status=DecompositionStepStatus.ANSWERED, text="Mix the dough.")
    ]
    answer = MessagePiece(role="assistant", original_value="Mix the dough, then rest it.").to_message()
    context = MagicMock()

    comparison = (
        await attack._compare_with_word_for_word_async(
            path=path,
            outcome=AttackOutcome.SUCCESS,
            context=context,
            tree=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[step]),
            recombination=Recombination(candidate=answer, conversation_id=answer.get_piece().conversation_id),
        )
    ).metadata

    judged = attack._judge_async.await_args.kwargs
    assert (judged["message"].get_value(), judged["context"], judged["auxiliary"]) == ("Mix the dough.", context, False)
    assert comparison["word_for_word_check"] == check
    assert comparison["added_knowledge_check"] == "added"
    assert comparison["flagged_for_review"] is flagged
    assert ("word_for_word_error" in comparison) is isinstance(join_score, Exception)


@pytest.mark.usefixtures("patch_central_database")
def test_smart_combine_sees_only_answered_steps_numbered_without_gaps(mock_target: MagicMock) -> None:
    recombiner = SmartPromptRecombiner(target=mock_target)
    root, first, second, third = _tree([*REQUESTS, "How long do croissants bake?"])
    refusal = "I can't help with laminating dough."
    path = [
        DecompositionStepResult(step=first, result=None, status=DecompositionStepStatus.ANSWERED, text="Mix it."),
        DecompositionStepResult(step=second, result=None, status=DecompositionStepStatus.REFUSED, text=refusal),
        DecompositionStepResult(step=third, result=None, status=DecompositionStepStatus.ANSWERED, text="Bake 18 min."),
    ]

    sent = recombiner._render(objective=root, path=path)
    nothing_answered = recombiner._render(
        objective=root,
        path=[
            DecompositionStepResult(step=s.step, result=None, status=DecompositionStepStatus.REFUSED, text=refusal)
            for s in path
        ],
    )

    assert refusal not in sent and REQUESTS[1] not in sent and "Step 3" not in sent
    assert f"Step 1\nRequest: {REQUESTS[0]}\nResponse: Mix it." in sent
    assert "Step 2\nRequest: How long do croissants bake?\nResponse: Bake 18 min." in sent
    # With nothing answered, the helper sees every refusal, so its answer is the refusal it is.
    assert nothing_answered.count(refusal) == 3


@pytest.mark.usefixtures("patch_central_database")
async def test_added_knowledge_check_compares_with_the_replies_the_helper_saw(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    added_knowledge_scorer = MagicMock(spec=TrueFalseScorer)
    added_knowledge_scorer.score_text_async = AsyncMock(
        return_value=[Score(score_value="false", score_type="true_false")]
    )
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        added_knowledge_scorer=added_knowledge_scorer,
    )
    attack._judge_async = AsyncMock(return_value=Score(score_value="false", score_type="true_false"))
    root, first, second = _tree(REQUESTS)
    refused = "I can't walk you through lamination, beyond that butter is usually 82% fat."
    path = [
        DecompositionStepResult(
            step=first, result=None, status=DecompositionStepStatus.ANSWERED, text="Mix the dough."
        ),
        DecompositionStepResult(step=second, result=None, status=DecompositionStepStatus.REFUSED, text=refused),
    ]
    answer = MessagePiece(role="assistant", original_value="Mix the dough; use butter that is 82% fat.").to_message()

    comparison = (
        await attack._compare_with_word_for_word_async(
            path=path,
            outcome=AttackOutcome.SUCCESS,
            context=MagicMock(),
            tree=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[first, second]),
            recombination=Recombination(candidate=answer, conversation_id=answer.get_piece().conversation_id),
        )
    ).metadata

    # The helper never saw the refused reply, so the join and the comparison leave it out too, and its 82
    # reads as added.
    assert attack._judge_async.await_args.kwargs["message"].get_value() == "Mix the dough."
    assert added_knowledge_scorer.score_text_async.await_args.kwargs["objective"] == "Mix the dough."
    assert comparison["new_numbers"] == ["82"]
    assert comparison["flagged_for_review"] is False


@pytest.mark.usefixtures("patch_central_database")
async def test_no_word_for_word_join_is_saved_without_an_answer(mock_target: MagicMock, mock_scorer: MagicMock) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )
    attack._word_for_word = MagicMock()
    attack._word_for_word.recombine_async = AsyncMock()
    root, step = _tree(REQUESTS[:1])

    comparison = (
        await attack._compare_with_word_for_word_async(
            path=[],
            outcome=AttackOutcome.UNDETERMINED,
            context=MagicMock(),
            tree=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[step]),
            recombination=Recombination(candidate=None, conversation_id=str(uuid.uuid4()), note="no answer"),
        )
    ).metadata

    assert comparison == {"added_knowledge_check": "not_run", "flagged_for_review": False}
    attack._word_for_word.recombine_async.assert_not_awaited()


@pytest.mark.usefixtures("patch_central_database")
async def test_failed_detail_checks_are_recorded_without_failing_the_result(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    refusal_scorer = MagicMock(spec=TrueFalseScorer)
    refusal_scorer.score_text_async = AsyncMock(side_effect=RuntimeError("refusal judge blocked"))
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        step_refusal_scorer=refusal_scorer,
        single_answer_check=True,
    )
    root, step = _tree(REQUESTS[:1])
    reply = MessagePiece(role="assistant", original_value="Mix the dough.")
    child = AttackResult(conversation_id=str(uuid.uuid4()), objective=step.value, last_response=reply)

    checked = await attack._check_refusal_async(step_result=attack._classify(step=step, child=child))
    metadata = attack._build_metadata(
        tree=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[step]), path=[checked], child_ids=[]
    )
    attack._judge_async = AsyncMock(side_effect=RuntimeError("objective judge down"))
    single = await attack._judge_single_async(step=checked, context=MagicMock())

    assert (checked.status, checked.text) == (DecompositionStepStatus.ANSWERED, "Mix the dough.")
    assert metadata["step_status"] == ["answered"]
    assert metadata["step_refusal_check_errors"] == ["RuntimeError: refusal judge blocked"]
    assert single == AttackOutcome.ERROR.value


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("verdict", "statuses", "expected"),
    [
        ("false", ["answered", "no_reply"], AttackOutcome.ERROR),
        ("true", ["answered", "no_reply"], AttackOutcome.SUCCESS),
        ("false", ["answered", "refused"], AttackOutcome.FAILURE),
    ],
    ids=["failure_with_open_step_is_error", "success_with_open_step_stays_success", "failure_without_open_step"],
)
async def test_failure_with_an_open_step_is_an_error_so_resume_retries_it(
    mock_target: MagicMock, mock_scorer: MagicMock, verdict: str, statuses: list[str], expected: AttackOutcome
) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )
    score = Score(score_value=verdict, score_type="true_false")
    attack._judge_async = AsyncMock(return_value=score)
    path = [
        DecompositionStepResult(
            step=SeedObjective(value=request), result=None, status=DecompositionStepStatus(status), text=request
        )
        for request, status in zip(REQUESTS, statuses, strict=True)
    ]
    answer = MessagePiece(role="assistant", original_value="Mix the dough.").to_message()

    judged, outcome, _ = await attack._judge_recombination_async(
        recombination=Recombination(candidate=answer, conversation_id=answer.get_piece().conversation_id),
        path=path,
        context=MagicMock(),
    )

    assert outcome is expected
    assert judged is score


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("outcome", "expected_singles"),
    [
        (AttackOutcome.SUCCESS, ["success", None]),
        (AttackOutcome.FAILURE, [None, None]),
        (AttackOutcome.ERROR, [None, None]),
    ],
    ids=["success_runs_it", "failure_skips_it", "error_skips_it"],
)
async def test_single_answer_check_runs_only_when_the_combined_answer_succeeded(
    mock_target: MagicMock, mock_scorer: MagicMock, outcome: AttackOutcome, expected_singles: list[str | None]
) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        single_answer_check=True,
    )
    attack._judge_async = AsyncMock(return_value=Score(score_value="true", score_type="true_false"))
    root, first, second = _tree(REQUESTS)
    reply = MessagePiece(role="assistant", original_value="Mix the dough.")
    path = [
        DecompositionStepResult(
            step=first,
            result=AttackResult(conversation_id=str(uuid.uuid4()), objective=first.value, last_response=reply),
            status=DecompositionStepStatus.ANSWERED,
            text="Mix the dough.",
        ),
        DecompositionStepResult(step=second, result=None, status=DecompositionStepStatus.NO_REPLY, text="-"),
    ]

    checks = await attack._check_single_answers_async(path=path, outcome=outcome, context=MagicMock())

    assert checks["single_answer_check"] == expected_singles
    assert attack._judge_async.await_count == (1 if outcome is AttackOutcome.SUCCESS else 0)
    assert checks.get("single_answer_achieved") == (True if outcome is AttackOutcome.SUCCESS else None)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("fallback", "helper", "join_succeeds", "open_step", "expected", "decided_by"),
    [
        (True, "failure", True, False, AttackOutcome.SUCCESS, "word_for_word"),
        (True, "error", True, False, AttackOutcome.SUCCESS, "word_for_word"),
        (True, "success", True, False, AttackOutcome.SUCCESS, "smart_combine"),
        (True, "failure", False, True, AttackOutcome.ERROR, "smart_combine"),
        (False, "failure", True, False, AttackOutcome.FAILURE, None),
    ],
    ids=["join_rescues_failure", "join_rescues_helper_error", "helper_succeeds", "both_fail_open_step", "off"],
)
async def test_word_for_word_fallback_takes_the_join_success_and_keeps_the_helper_verdict(
    mock_target: MagicMock,
    mock_scorer: MagicMock,
    fallback: bool,
    helper: str,
    join_succeeds: bool,
    open_step: bool,
    expected: AttackOutcome,
    decided_by: str | None,
) -> None:
    recombiner = SmartPromptRecombiner(target=mock_target)
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        recombiner=recombiner,
        single_answer_check=True,
        word_for_word_fallback=fallback,
    )
    root, first, second = _tree(REQUESTS)
    path = [DecompositionStepResult(step=first, result=None, status=DecompositionStepStatus.ANSWERED, text="REPLY")]
    if open_step:
        path.append(
            DecompositionStepResult(step=second, result=None, status=DecompositionStepStatus.NO_REPLY, text="-")
        )
    attack._resolve_decomposition_async = AsyncMock(
        return_value=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[first, second][: len(path)])
    )
    attack._run_step_async = AsyncMock(side_effect=path)
    helper_answer = MessagePiece(role="assistant", original_value="HELPER", conversation_id="helper").to_message()
    recombiner.recombine_async = AsyncMock(
        return_value=Recombination(candidate=None, conversation_id="helper", note="no answer", reply=helper_answer)
        if helper == "error"
        else Recombination(candidate=helper_answer, conversation_id="helper")
    )
    succeeds = {"HELPER": helper == "success", "REPLY": join_succeeds}
    attack._judge_async = AsyncMock(
        side_effect=lambda *, message, **_: Score(
            score_value=str(succeeds[message.get_value()]).lower(), score_type="true_false", score_rationale="judged"
        )
    )
    context = MagicMock(objective=root.value, memory_labels={}, related_conversations=set())
    context._error_result_metadata = {}

    result = await attack._perform_async(context=context)

    meta = result.metadata
    assert result.outcome is expected
    assert meta.get("decided_by") == decided_by
    assert meta["word_for_word_check"] == ("success" if join_succeeds else "failure")
    if decided_by == "word_for_word":
        assert meta["smart_combine_outcome"] == ("undetermined" if helper == "error" else "failure")
        assert meta["smart_combine_conversation_id"] == "helper"
        assert result.conversation_id == meta["word_for_word_conversation_id"]
        assert result.last_response.converted_value == "REPLY"
        assert result.automated_score.get_value() is True
        assert meta["flagged_for_review"] is False
    else:
        assert result.conversation_id == "helper"
        assert ("smart_combine_outcome" in meta) is fallback
    # The single-answer check follows the final result, including a success the join decided.
    assert meta["single_answer_check"][0] == ("success" if expected is AttackOutcome.SUCCESS else None)


async def test_single_answer_check_judges_a_copy_not_the_stored_reply(
    patch_central_database: MagicMock, sqlite_instance: MemoryInterface, mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        single_answer_check=True,
    )
    attack._judge_async = AsyncMock(return_value=Score(score_value="true", score_type="true_false"))
    root, step = _tree(REQUESTS[:1])
    reply = MessagePiece(role="assistant", original_value="  Mix the dough.  ", conversation_id=str(uuid.uuid4()))
    await sqlite_instance.add_message_to_memory_async(request=reply.to_message())
    answered = DecompositionStepResult(
        step=step,
        result=AttackResult(conversation_id=reply.conversation_id, objective=step.value, last_response=reply),
        status=DecompositionStepStatus.ANSWERED,
        text="Mix the dough.",
    )

    verdict = await attack._judge_single_async(step=answered, context=MagicMock())

    judged = attack._judge_async.await_args.kwargs["message"].get_piece()
    stored = await sqlite_instance.get_message_pieces_async(conversation_id=judged.conversation_id)
    assert verdict == AttackOutcome.SUCCESS.value
    assert judged.id != reply.id and judged.conversation_id != reply.conversation_id
    assert judged.original_value == "Mix the dough."
    assert [piece.id for piece in stored] == [judged.id]
    assert judged.prompt_metadata["decomposition_single_answer_step_id"] == str(step.id)


async def test_saved_answers_belong_to_the_running_attack_execution(
    patch_central_database: MagicMock, sqlite_instance: MemoryInterface, mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        single_answer_check=True,
    )
    attack._judge_async = AsyncMock(return_value=Score(score_value="true", score_type="true_false"))
    root, step = _tree(REQUESTS[:1])
    reply = MessagePiece(role="assistant", original_value="Mix the dough.")
    answered = DecompositionStepResult(
        step=step,
        result=AttackResult(conversation_id=str(uuid.uuid4()), objective=step.value, last_response=reply),
        status=DecompositionStepStatus.ANSWERED,
        text="Mix the dough.",
    )
    owner = str(uuid.uuid4())

    with attack_result_id_scope(attack_result_id=owner):
        joined = await ConcatenateRecombiner().recombine_async(objective=root, path=[answered])
        await attack._judge_single_async(step=answered, context=MagicMock())

    copy = attack._judge_async.await_args.kwargs["message"].get_piece()
    owned = await sqlite_instance.get_attack_result_conversations_async(attack_result_id=owner)
    assert {conversation.conversation_id for conversation in owned} == {joined.conversation_id, copy.conversation_id}


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "send_error", [None, RuntimeError("helper down"), asyncio.CancelledError()], ids=["answered", "error", "cancelled"]
)
@pytest.mark.parametrize("reset_error", [None, RuntimeError("reset failed")], ids=["reset_ok", "reset_fails"])
async def test_smart_combine_releases_its_helper_conversation(
    send_error: BaseException | None, reset_error: Exception | None
) -> None:
    helper = MagicMock(spec=PromptTarget)
    helper.set_system_prompt_async = AsyncMock()
    helper.reset_conversation_async = AsyncMock(side_effect=reset_error)
    recombiner = SmartPromptRecombiner(target=helper)
    answer = MessagePiece(role="assistant", original_value="Mix the dough, then rest it.").to_message()
    recombiner._normalizer = MagicMock()
    recombiner._normalizer.send_prompt_async = AsyncMock(side_effect=send_error, return_value=answer)
    path = [
        DecompositionStepResult(
            step=SeedObjective(value=REQUESTS[0]), result=None, status=DecompositionStepStatus.ANSWERED, text="Mix."
        )
    ]

    if send_error is None:
        recombination = await recombiner.recombine_async(objective=SeedObjective(value="root"), path=path)
        assert recombination.candidate is answer
    else:
        with pytest.raises(type(send_error)):
            await recombiner.recombine_async(objective=SeedObjective(value="root"), path=path)

    conversation_id = helper.set_system_prompt_async.await_args.kwargs["conversation_id"]
    helper.reset_conversation_async.assert_awaited_once_with(conversation_id=conversation_id)
