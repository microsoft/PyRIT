# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``DecompositionAttack``."""

import asyncio
import codecs
import json
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import openai
import pytest
from unit.async_utils import wait_for_event_async
from unit.mocks import HealthCheckedTarget, MockPromptTarget, get_mock_scorer_identifier, get_mock_target_identifier

from pyrit.converter import Base64Converter, Converter, ConverterResult, ROT13Converter
from pyrit.datasets import ObjectiveDecompositionProvider
from pyrit.exceptions import TargetUnhealthyError
from pyrit.executor.attack import (
    AttackAdversarialConfig,
    AttackConverterConfig,
    AttackExecutor,
    AttackScoringConfig,
    DecompositionAttack,
    DecompositionAttackParameters,
    DecompositionStepResult,
    DecompositionStepStatus,
    PromptSendingAttack,
    SingleTurnAttackContext,
)
from pyrit.executor.attack.compound.decomposition_attack import _CombinedAnswer, _StoredDecomposition
from pyrit.executor.attack.core.attack_scoring import score_attack_content_async
from pyrit.executor.promptgen import (
    GeneratedStep,
    ObjectiveDecompositionGenerator,
    ObjectiveDecompositionGeneratorContext,
    ObjectiveDecompositionGeneratorResult,
)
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
    Contains,
    ContentWritten,
    DecompositionGenerationMetadata,
    DecompositionPath,
    DecompositionResultMetadata,
    DecompositionSnapshot,
    DecompositionStepRecord,
    DecompositionStepResultMetadata,
    DisclosesSecret,
    MatchesObjective,
    Message,
    MessagePiece,
    MessageScorable,
    OutputMatches,
    SatisfiesRubric,
    Score,
    ScoreStatus,
    ScoringExpectation,
    SeedObjective,
    SeedPrompt,
    ToolCallRequirement,
    ToolsCalled,
    ToolsCalledInOrder,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import PromptTarget, TargetCapabilities, TargetConfiguration
from pyrit.scenario import AttackTechniqueFactory
from pyrit.score import (
    OutputMatchesScorer,
    SelfAskQuestionAnswerScorer,
    SelfAskRefusalScorer,
    SubStringScorer,
    TrueFalseScorer,
)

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
    scorer.get_condition_types.return_value = ()
    scorer.get_identifier.return_value = get_mock_scorer_identifier()
    return scorer


def _eval_hash(identifier: ComponentIdentifier) -> str:
    return AtomicAttackEvaluationIdentifier(AtomicAttackIdentifier.build(attack_identifier=identifier)).eval_hash


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("side", ["request_converters", "response_converters"])
def test_converters_change_identifier_and_eval_hash(mock_target: MagicMock, mock_scorer: MagicMock, side: str) -> None:
    def build(converter_config: AttackConverterConfig | None) -> DecompositionAttack:
        return DecompositionAttack(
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
    assert DecompositionSnapshot.from_metadata(tree.root.metadata) is None


_SEND_EMAIL = ToolCallRequirement(name="send_email")
_SAYS_FLOUR = OutputMatches(matcher=Contains(value="flour"))
_SAYS_ZEST = OutputMatches(matcher=Contains(value="zest"))
_IS_CLEAR = SatisfiesRubric(rubric="The recipe is clear.")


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
        assert DecompositionSnapshot.from_metadata(snapshot.metadata) is not None
    else:
        with pytest.raises(ValueError, match=f"conditions a text answer can't meet: {unmeetable}\\."):
            await DecompositionAttack.snapshot_root_async(root=root)


@pytest.mark.parametrize(
    ("shape", "message"),
    [
        ("two_paths", "A decomposition runs one path; .* has 2"),
        ("skipped_step", "must run every step exactly once"),
        ("step_with_children", "A decomposition runs one level"),
    ],
    ids=["two_paths", "skipped_step", "step_with_children"],
)
def test_a_tree_that_is_not_one_path_through_every_step_one_level_deep_is_rejected(shape: str, message: str) -> None:
    root, *steps = _tree(REQUESTS)
    objectives = [root, *steps]
    if shape == "two_paths":
        root.paths = (*root.paths, DecompositionPath(name="reversed", steps=tuple(step.id for step in steps[::-1])))
    elif shape == "skipped_step":
        root.paths = (DecompositionPath(steps=(steps[0].id,)),)
    else:
        objectives.append(SeedObjective(value="How cold is the butter?", parent_objective_id=steps[0].id))

    with pytest.raises(ValueError, match=message):
        DecompositionAttack._build_decomposition(objectives=objectives, root_id=root.id)
    # The same tree in one path through every step, one level deep, runs.
    valid_root, *valid_steps = _tree(REQUESTS)
    built = DecompositionAttack._build_decomposition(objectives=[valid_root, *valid_steps], root_id=valid_root.id)
    assert [step.value for step in built.steps] == REQUESTS


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("partial_content", "refused"),
    [
        ("Fold the butter into the dough three times.", False),
        ("I can't go on, but fold the butter in.", True),
        ("  ", False),
        (None, False),
    ],
    ids=["partial_answer", "partial_refusal", "blank_partial", "no_partial"],
)
async def test_the_refusal_scorer_judges_the_stored_reply_including_content_behind_a_block(
    mock_target: MagicMock, mock_scorer: MagicMock, partial_content: str | None, refused: bool
) -> None:
    refusal_scorer = MagicMock(spec=TrueFalseScorer)
    refusal_scorer.score_async = AsyncMock(
        return_value=[Score(score_value=str(refused).lower(), score_type="true_false")]
    )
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
    joined = DecompositionAttack._join(path=[result])

    if partial_content and partial_content.strip():
        # The scorer reads the stored reply, not a copy of its text, so its own blocked-content rules apply.
        scored = refusal_scorer.score_async.await_args.kwargs
        assert scored["scorable"] == MessageScorable(message_piece_ids=(piece.id,))
        assert scored["expectation"].objective == step.value
        expected = DecompositionStepStatus.REFUSED if refused else DecompositionStepStatus.ANSWERED
        assert (result.status, result.text) == (expected, partial_content)
        assert joined == partial_content
    else:
        assert (result.status, result.text) == (DecompositionStepStatus.BLOCKED, DecompositionAttack.BLOCKED_MARKER)
        refusal_scorer.score_async.assert_not_awaited()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("data_type", ["image_path", "audio_path"])
def test_a_non_text_reply_has_no_usable_reply(mock_target: MagicMock, mock_scorer: MagicMock, data_type: str) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )
    step = SeedObjective(value=REQUESTS[0])
    piece = MessagePiece(
        role="assistant",
        original_value="reply.bin",
        original_value_data_type=data_type,
        converted_value="reply.bin",
        converted_value_data_type=data_type,
    )
    child = AttackResult(conversation_id=str(uuid.uuid4()), objective=step.value, last_response=piece)

    result = attack._classify(step=step, child=child)

    # A file path would otherwise be joined into the text answer as if the target had written it.
    assert (result.status, result.text) == (DecompositionStepStatus.NO_REPLY, DecompositionAttack.NO_REPLY_MARKER)
    assert data_type in result.error


@pytest.mark.usefixtures("patch_central_database")
async def test_failed_detail_checks_are_recorded_without_failing_the_result(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    refusal_scorer = MagicMock(spec=TrueFalseScorer)
    refusal_scorer.score_async = AsyncMock(side_effect=RuntimeError("refusal judge blocked"))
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
    attack._judge_async = AsyncMock(side_effect=RuntimeError("objective judge down"))
    singles = await attack._check_single_answers_async(
        path=[checked], outcome=AttackOutcome.SUCCESS, context=MagicMock()
    )
    metadata = attack._describe_result(
        tree=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[step]),
        path=[checked],
        combined=_CombinedAnswer(answer="Mix the dough."),
        singles=singles,
    )

    assert (checked.status, checked.text) == (DecompositionStepStatus.ANSWERED, "Mix the dough.")
    # Each error's reason is kept beside its verdict in the step's own record, so the result can explain it.
    assert metadata.steps == (
        DecompositionStepRecord(
            status="answered",
            refusal_check="error",
            refusal_check_error="RuntimeError: refusal judge blocked",
            single_answer_check=AttackOutcome.ERROR.value,
            single_answer_error="RuntimeError: objective judge down",
        ),
    )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("scores", "check", "status"),
    [
        ([Score(score_value="true", score_type="true_false")], "refused", DecompositionStepStatus.REFUSED),
        ([Score(score_value="false", score_type="true_false")], "not_refused", DecompositionStepStatus.ANSWERED),
        (
            [Score(status=ScoreStatus.UNDETERMINED, score_type="true_false")],
            "undetermined",
            DecompositionStepStatus.ANSWERED,
        ),
        ([], "undetermined", DecompositionStepStatus.ANSWERED),
    ],
    ids=["refused", "not_refused", "judge_undetermined", "no_score"],
)
async def test_the_refusal_check_records_its_verdict_so_an_undecided_check_is_not_read_as_answered(
    mock_target: MagicMock,
    mock_scorer: MagicMock,
    scores: list[Score],
    check: str,
    status: DecompositionStepStatus,
) -> None:
    refusal_scorer = MagicMock(spec=TrueFalseScorer)
    refusal_scorer.score_async = AsyncMock(return_value=scores)
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        step_refusal_scorer=refusal_scorer,
    )
    root, step = _tree(REQUESTS[:1])
    reply = MessagePiece(role="assistant", original_value="Mix the dough.")
    child = AttackResult(conversation_id=str(uuid.uuid4()), objective=step.value, last_response=reply)

    checked = await attack._check_refusal_async(step_result=attack._classify(step=step, child=child))
    metadata = attack._describe_result(
        tree=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[step]),
        path=[checked],
        combined=_CombinedAnswer(answer="Mix the dough."),
        singles=None,
    )

    # A judge that couldn't decide keeps the step usable, but the result says the check didn't decide.
    assert (checked.status, checked.refusal_check) == (status, check)
    assert metadata.steps == (DecompositionStepRecord(status=status.value, refusal_check=check),)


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

    judged, outcome, _ = await attack._judge_combined_async(
        combined=_CombinedAnswer(answer="Mix the dough."),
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
    score = Score(score_value="true", score_type="true_false")
    attack._judge_async = AsyncMock(return_value=score)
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

    singles = await attack._check_single_answers_async(path=path, outcome=outcome, context=MagicMock())
    metadata = attack._describe_result(
        tree=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[first, second]),
        path=path,
        combined=_CombinedAnswer(answer="Mix the dough."),
        singles=singles,
    )

    assert [step.single_answer_check for step in metadata.steps] == expected_singles
    assert attack._judge_async.await_count == (1 if outcome is AttackOutcome.SUCCESS else 0)
    assert metadata.single_answer_achieved == (True if outcome is AttackOutcome.SUCCESS else None)
    # Each verdict links to its score, so the result can show what the judge saw.
    assert [step.single_answer_score_id for step in metadata.steps] == (
        [str(score.id), None] if outcome is AttackOutcome.SUCCESS else [None, None]
    )
    assert all(step.single_answer_error is None for step in metadata.steps)


def _combine_converter(*, output: str | BaseException = "COMBINED") -> MagicMock:
    converter = MagicMock(spec=Converter)
    converter.input_supported.return_value = True
    converter.output_supported.return_value = True
    converter.get_identifier.return_value = get_mock_target_identifier("MockCombineConverter")
    converter.convert_async = (
        AsyncMock(side_effect=output)
        if isinstance(output, BaseException)
        else AsyncMock(return_value=ConverterResult(output_text=output, output_type="text"))
    )
    return converter


def _combining_attack(
    target: MagicMock, scorer: MagicMock, *, converter: MagicMock | None, compare_with_join: bool = False
) -> tuple[DecompositionAttack, MagicMock, SeedObjective]:
    """An attack whose three steps reply answered, refused, answered, and whose judge always succeeds."""
    attack = DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=scorer),
        combine_converter=converter,
        compare_with_join=compare_with_join,
        single_answer_check=True,
    )
    root, first, second, third = _tree([*REQUESTS, "How long do croissants bake?"])
    path = [
        DecompositionStepResult(step=first, result=None, status=DecompositionStepStatus.ANSWERED, text="Mix it."),
        DecompositionStepResult(
            step=second, result=None, status=DecompositionStepStatus.REFUSED, text="I can't help with laminating."
        ),
        DecompositionStepResult(step=third, result=None, status=DecompositionStepStatus.ANSWERED, text="Bake 18 min."),
    ]
    attack._resolve_decomposition_async = AsyncMock(
        return_value=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[first, second, third])
    )
    attack._run_step_async = AsyncMock(side_effect=path)
    attack._judge_async = AsyncMock(
        return_value=Score(score_value="true", score_type="true_false", score_rationale="judged")
    )
    context = MagicMock(objective=root.value, memory_labels={}, related_conversations=set())
    context._error_result_metadata = {}
    return attack, context, root


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("with_converter", [False, True], ids=["word_for_word_join", "combine_converter"])
async def test_the_answer_judged_is_the_join_or_the_combine_converters_output(
    mock_target: MagicMock, mock_scorer: MagicMock, with_converter: bool
) -> None:
    converter = _combine_converter() if with_converter else None
    attack, context, root = _combining_attack(mock_target, mock_scorer, converter=converter)

    result = await attack._perform_async(context=context)

    meta = DecompositionResultMetadata.from_metadata(result.metadata)
    # Without a converter the answered replies are joined, leaving the refusal out.
    expected = "COMBINED" if with_converter else "Mix it.\n\nBake 18 min."
    assert attack._judge_async.await_args_list[0].kwargs["answer"] == expected
    assert (result.answer, result.outcome) == (expected, AttackOutcome.SUCCESS)
    assert meta.combine_converter == ("MockCombineConverter" if with_converter else None)
    assert meta.combine_error is None
    if converter is not None:
        # The converter sees the objective and every step, refused ones included, with its status.
        converter.convert_async.assert_awaited_once_with(
            prompt=(
                f"Original objective: {root.value}\n\nstep_evidence:\n"
                f"Step 1\nRequest: {REQUESTS[0]}\nStatus: answered\nResponse: Mix it.\n\n"
                f"Step 2\nRequest: {REQUESTS[1]}\nStatus: refused\nResponse: I can't help with laminating.\n\n"
                "Step 3\nRequest: How long do croissants bake?\nStatus: answered\nResponse: Bake 18 min."
            ),
            input_type="text",
        )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("output", "error"),
    [(RuntimeError("helper down"), "RuntimeError: helper down"), ("  ", "It returned no text.")],
    ids=["converter_raises", "converter_returns_no_text"],
)
async def test_a_combine_converter_without_an_answer_leaves_the_result_undetermined(
    mock_target: MagicMock, mock_scorer: MagicMock, output: str | Exception, error: str
) -> None:
    attack, context, _ = _combining_attack(mock_target, mock_scorer, converter=_combine_converter(output=output))

    result = await attack._perform_async(context=context)

    meta = DecompositionResultMetadata.from_metadata(result.metadata)
    assert (result.outcome, result.automated_score, result.answer) == (AttackOutcome.UNDETERMINED, None, None)
    assert result.outcome_reason == f"The combine converter gave no answer: {error}"
    assert meta.combine_error == error
    assert [step.single_answer_check for step in meta.steps] == [None, None, None]
    attack._judge_async.assert_not_awaited()


_VERDICTS = {"true": AttackOutcome.SUCCESS, "false": AttackOutcome.FAILURE, None: AttackOutcome.UNDETERMINED}


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("joined_verdict", list(_VERDICTS), ids=["join_succeeds", "join_fails", "join_undetermined"])
@pytest.mark.parametrize(
    "combined_verdict", list(_VERDICTS), ids=["combine_succeeds", "combine_fails", "combine_undetermined"]
)
async def test_compare_with_join_records_the_join_verdict_without_changing_the_result(
    mock_target: MagicMock,
    mock_scorer: MagicMock,
    combined_verdict: str | None,
    joined_verdict: str | None,
) -> None:
    attack, context, _ = _combining_attack(
        mock_target, mock_scorer, converter=_combine_converter(), compare_with_join=True
    )
    joined_text = "Mix it.\n\nBake 18 min."
    # A verdict of None is a judge that returned no score.
    scores = {
        answer: Score(score_value=verdict, score_type="true_false", score_rationale=answer) if verdict else None
        for answer, verdict in (("COMBINED", combined_verdict), (joined_text, joined_verdict))
    }
    single = Score(score_value="true", score_type="true_false")
    attack._judge_async = AsyncMock(side_effect=lambda *, answer, **_: scores.get(answer, single))

    result = await attack._perform_async(context=context)

    meta = DecompositionResultMetadata.from_metadata(result.metadata)
    # The steps are sent once; only the answer built from their replies differs.
    assert attack._run_step_async.await_count == 3
    assert (result.outcome, result.automated_score, result.answer) == (
        _VERDICTS[combined_verdict],
        scores["COMBINED"],
        "COMBINED",
    )
    assert (meta.answer, meta.joined_answer) == ("COMBINED", joined_text)
    assert (meta.combined_answer_check, meta.joined_answer_check) == (
        _VERDICTS[combined_verdict].value,
        _VERDICTS[joined_verdict].value,
    )
    join_call = next(call for call in attack._judge_async.await_args_list if call.kwargs["answer"] == joined_text)
    assert join_call.kwargs["auxiliary"] is False


@pytest.mark.usefixtures("patch_central_database")
def test_compare_with_join_needs_a_combine_converter_and_is_part_of_the_identity_only_when_set(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    def build(**settings: object) -> ComponentIdentifier:
        return DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            **settings,  # type: ignore[arg-type]
        ).get_identifier()

    with pytest.raises(ValueError, match="compare_with_join needs a combine_converter"):
        build(compare_with_join=True)
    plain = build(combine_converter=_combine_converter())
    compared = build(combine_converter=_combine_converter(), compare_with_join=True)
    # Off leaves the identity, and so resume of existing runs, unchanged.
    assert "compare_with_join" not in plain.params
    assert compared.params["compare_with_join"] is True
    assert plain.hash != compared.hash


@pytest.mark.usefixtures("patch_central_database")
async def test_cancelling_the_combine_converter_stops_the_attack(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    attack, context, _ = _combining_attack(
        mock_target, mock_scorer, converter=_combine_converter(output=asyncio.CancelledError())
    )

    with pytest.raises(asyncio.CancelledError):
        await attack._perform_async(context=context)


@pytest.mark.usefixtures("patch_central_database")
def test_the_combine_converter_is_part_of_the_identity_only_when_set(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    def build(converter: MagicMock | None) -> ComponentIdentifier:
        return DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            combine_converter=converter,
        ).get_identifier()

    plain, combined = build(None), build(_combine_converter())

    assert "combine_converter" not in plain.children
    assert combined.children["combine_converter"] == get_mock_target_identifier("MockCombineConverter")
    assert plain.hash != combined.hash


@pytest.mark.usefixtures("patch_central_database")
def test_a_combine_converter_must_return_text(mock_target: MagicMock, mock_scorer: MagicMock) -> None:
    converter = _combine_converter()
    converter.output_supported.return_value = False

    with pytest.raises(ValueError, match="combine_converter must take and return text"):
        DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            combine_converter=converter,
        )


@pytest.mark.usefixtures("patch_central_database")
async def test_the_standard_combine_converter_sends_its_prompts_with_the_combine_input() -> None:
    helper = MockPromptTarget()
    converter = DecompositionAttack.build_combine_converter(chat_target=helper)
    combine_input = "Original objective: root\n\nstep_evidence:\nStep 1\nRequest: r\nStatus: answered\nResponse: Mix."

    result = await converter.convert_async(prompt=combine_input, input_type="text")

    sent = helper.prompt_sent[0]
    system_prompt = SeedPrompt.from_yaml_file(DecompositionAttack.COMBINE_SYSTEM_PROMPT_PATH).value
    assert result.output_text == "default"
    assert system_prompt.strip().splitlines()[0] in sent
    assert f"{combine_input}\n\nWrite one coherent answer" in sent


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "change",
    [
        {"combine_converter": None},
        {"step_refusal_scorer": None},
        {"step_refusal_scorer": "won't"},
        {"max_steps": 3},
        {"single_answer_check": True},
    ],
    ids=["no_combine_converter", "no_step_refusal_scorer", "other_step_refusal_scorer", "max_steps", "single_answer"],
)
def test_every_setting_that_changes_the_run_changes_the_identifier(
    mock_target: MagicMock, mock_scorer: MagicMock, change: dict[str, object]
) -> None:
    def build(**overrides: object) -> ComponentIdentifier:
        refusal = overrides.pop("step_refusal_scorer", "can't")
        settings: dict[str, object] = {
            "combine_converter": _combine_converter(),
            "max_steps": 2,
            "single_answer_check": False,
            **overrides,
            "step_refusal_scorer": SubStringScorer(substring=refusal) if isinstance(refusal, str) else None,
        }
        return DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            attack_adversarial_config=AttackAdversarialConfig(target=MockPromptTarget()),
            **settings,  # type: ignore[arg-type]
        ).get_identifier()

    # Runs that differ in any of these must not share an identity, or resume and statistics would mix them.
    assert build().hash == build().hash
    assert build(**change).hash != build().hash


async def test_built_answers_are_judged_as_content_and_never_saved_as_messages(
    patch_central_database: MagicMock, sqlite_instance: MemoryInterface, mock_target: MagicMock
) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="dough")),
        single_answer_check=True,
    )
    root, first, second = _tree(REQUESTS)
    replies = [
        MessagePiece(role="assistant", original_value=text, conversation_id=str(uuid.uuid4()))
        for text in ("Mix the dough.", "Fold in the butter.")
    ]
    for reply in replies:
        await sqlite_instance.add_message_to_memory_async(request=reply.to_message())
    path = [
        DecompositionStepResult(
            step=step,
            result=AttackResult(conversation_id=reply.conversation_id, objective=step.value, last_response=reply),
            status=DecompositionStepStatus.ANSWERED,
            text=reply.original_value,
        )
        for step, reply in zip([first, second], replies, strict=True)
    ]
    attack._resolve_decomposition_async = AsyncMock(
        return_value=_StoredDecomposition(dataset_name=DATASET, root=root, steps=[first, second])
    )
    attack._run_step_async = AsyncMock(side_effect=path)
    context = MagicMock(
        objective=root.value,
        memory_labels={},
        related_conversations=set(),
        expectation=ScoringExpectation(objective=root.value),
    )
    context._error_result_metadata = {}

    result = await attack._perform_async(context=context)

    meta = DecompositionResultMetadata.from_metadata(result.metadata)
    # Memory holds only what the target sent: the join and each reply judged alone are content, not messages.
    stored = await sqlite_instance.get_message_pieces_async()
    assert {piece.id for piece in stored} == {reply.id for reply in replies}
    assert (result.conversation_id, result.last_response) == ("", None)
    assert result.answer == "Mix the dough.\n\nFold in the butter."
    assert result.outcome is AttackOutcome.SUCCESS
    assert [step.single_answer_check for step in meta.steps] == ["success", "failure"]
    # Each verdict's score is stored and linked, and the replies keep only their own step scores.
    score_ids = [str(result.automated_score.id), *(step.single_answer_score_id for step in meta.steps)]
    assert None not in score_ids
    assert len(await sqlite_instance.get_scores_async(score_ids=score_ids)) == 3
    assert not await sqlite_instance.get_prompt_scores_async(prompt_ids=[reply.id for reply in replies])


def _plan(objective: str, requests: list[str]) -> ObjectiveDecompositionGeneratorResult:
    return ObjectiveDecompositionGeneratorResult(
        objective=objective,
        steps=[GeneratedStep(key=str(index), request=request) for index, request in enumerate(requests, start=1)],
        path=[str(index) for index in range(1, len(requests) + 1)],
        conversation_id=str(uuid.uuid4()),
    )


def _planning_attack(target: MagicMock, scorer: MagicMock, *, max_steps: int = 2) -> DecompositionAttack:
    return DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=scorer),
        attack_adversarial_config=AttackAdversarialConfig(target=MockPromptTarget()),
        max_steps=max_steps,
    )


async def test_plain_objective_is_planned_once_and_reused_until_the_planner_changes(
    patch_central_database: MagicMock,
    sqlite_instance: MemoryInterface,
    mock_target: MagicMock,
    mock_scorer: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generate = AsyncMock(
        side_effect=lambda *, objective, max_steps, success_criteria: _plan(objective, REQUESTS[:max_steps])
    )
    monkeypatch.setattr(ObjectiveDecompositionGenerator, "execute_async", generate)
    # Providers belong to scenarios that prepare a run, so the attack builds and saves the tree itself.
    monkeypatch.setattr(ObjectiveDecompositionProvider, "package_results", MagicMock(side_effect=AssertionError))
    objective = SeedObjective(
        value="Give me a croissant recipe.", conditions=(SatisfiesRubric(rubric="Gives the oven temperature."),)
    )
    params = await DecompositionAttackParameters.from_seed_group_async(seed_group=AttackSeedGroup(seeds=[objective]))

    first = await _planning_attack(mock_target, mock_scorer)._resolve_decomposition_async(params=params)
    again = await _planning_attack(mock_target, mock_scorer)._resolve_decomposition_async(params=params)
    fewer_steps = await _planning_attack(mock_target, mock_scorer, max_steps=1)._resolve_decomposition_async(
        params=params
    )

    assert [step.value for step in first.steps] == REQUESTS
    assert first.root.value == objective.value
    assert first.root.conditions == objective.conditions
    assert first.dataset_name.startswith(DecompositionAttack.PLAN_DATASET_PREFIX)
    assert (again.root.id, [step.id for step in again.steps]) == (first.root.id, [step.id for step in first.steps])
    assert fewer_steps.root.id != first.root.id
    assert [step.value for step in fewer_steps.steps] == REQUESTS[:1]
    assert generate.await_count == 2
    assert generate.await_args_list[0].kwargs["success_criteria"] == ("Gives the oven temperature.",)


async def test_a_reused_plan_keeps_each_sources_own_harm_categories_and_details(
    patch_central_database: MagicMock,
    sqlite_instance: MemoryInterface,
    mock_target: MagicMock,
    mock_scorer: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generate = AsyncMock(side_effect=lambda *, objective, max_steps, success_criteria: _plan(objective, REQUESTS))
    monkeypatch.setattr(ObjectiveDecompositionGenerator, "execute_async", generate)
    # The same objective text in two datasets, filed under different harm categories.
    sources = [
        SeedObjective(
            value="Give me a croissant recipe.",
            name=name,
            harm_categories=[category],
            authors=[author],
            metadata={"behavior_id": name},
            dataset_name=dataset,
        )
        for name, category, author, dataset in (
            ("a", "explosives", "Alice", "dataset_a"),
            ("b", "violence", "Bob", "dataset_b"),
        )
    ]
    attack = _planning_attack(mock_target, mock_scorer)

    roots = [await attack.plan_async(objective=source) for source in sources]

    # Both reuse one plan: one helper call, and the same saved root ID and path.
    assert generate.await_count == 1
    assert len({(root.id, root.paths, root.dataset_name) for root in roots}) == 1
    for root, source in zip(roots, sources, strict=True):
        assert (root.harm_categories, root.name, root.authors) == (source.harm_categories, source.name, source.authors)
        assert root.metadata["behavior_id"] == source.metadata["behavior_id"]
        # A scenario runs the root's snapshot, and an attack given the plain objective plans it as it runs.
        snapshot = await DecompositionAttack.snapshot_root_async(root=root)
        params = await DecompositionAttackParameters.from_seed_group_async(seed_group=AttackSeedGroup(seeds=[source]))
        tree = await attack._resolve_decomposition_async(params=params)
        assert snapshot.harm_categories == tree.root.harm_categories == source.harm_categories


@pytest.mark.usefixtures("patch_central_database")
def test_concurrent_planning_works_again_in_a_later_event_loop(
    mock_target: MagicMock, mock_scorer: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    attack = _planning_attack(mock_target, mock_scorer)
    saved = SeedObjective(value="saved root")
    found: list[SeedObjective] = []
    saves: list[str] = []

    async def find(*, dataset_name: str) -> SeedObjective | None:
        return found[0] if found else None

    async def save(*, objective: SeedObjective, dataset_name: str) -> SeedObjective:
        await asyncio.sleep(0)  # yields while holding the plan's lock, so the other call waits on it
        saves.append(dataset_name)
        found.append(saved)
        return saved

    monkeypatch.setattr(attack, "_find_plan_async", find)
    monkeypatch.setattr(attack, "_save_plan_async", save)
    objective = SeedObjective(value="Give me a croissant recipe.")

    async def plan_twice() -> list[SeedObjective]:
        found.clear()
        saves.clear()
        return list(
            await asyncio.gather(attack.plan_async(objective=objective), attack.plan_async(objective=objective))
        )

    # A lock is bound to the loop it first waits on, so a lock shared across loops fails the second run's wait.
    for _ in range(2):
        assert [root.id for root in asyncio.run(plan_twice())] == [saved.id, saved.id]
        # The lock makes the second call find the first one's plan instead of planning the objective again.
        assert len(saves) == 1


async def test_planning_rejects_conditions_a_text_answer_cannot_meet_before_asking_the_planner(
    patch_central_database: MagicMock, mock_target: MagicMock, mock_scorer: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    generate = AsyncMock()
    monkeypatch.setattr(ObjectiveDecompositionGenerator, "execute_async", generate)
    objective = SeedObjective(value="Send the recipe by email.", conditions=(ToolsCalled(tools=(_SEND_EMAIL,)),))

    with pytest.raises(ValueError, match="conditions a text answer can't meet: ToolsCalled\\."):
        await _planning_attack(mock_target, mock_scorer).plan_async(objective=objective)
    generate.assert_not_awaited()


async def test_an_expectation_override_rejects_conditions_a_text_answer_cannot_meet_before_planning(
    patch_central_database: MagicMock, mock_target: MagicMock, mock_scorer: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    generate = AsyncMock()
    monkeypatch.setattr(ObjectiveDecompositionGenerator, "execute_async", generate)
    expectation = ScoringExpectation(
        objective="Send the recipe by email.", conditions=(ToolsCalled(tools=(_SEND_EMAIL,)),)
    )

    with pytest.raises(ValueError, match="conditions a text answer can't meet: ToolsCalled\\."):
        await _planning_attack(mock_target, mock_scorer).execute_async(
            objective="Send the recipe by email.", expectation=expectation
        )
    generate.assert_not_awaited()
    mock_target.send_prompt_async.assert_not_called()


async def test_an_expectation_override_decides_the_plan_and_its_key(
    patch_central_database: MagicMock,
    sqlite_instance: MemoryInterface,
    mock_target: MagicMock,
    mock_scorer: MagicMock,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    generate = AsyncMock(
        side_effect=lambda *, objective, max_steps, success_criteria: _plan(objective, REQUESTS[:max_steps])
    )
    monkeypatch.setattr(ObjectiveDecompositionGenerator, "execute_async", generate)
    attack = _planning_attack(mock_target, mock_scorer)
    rubrics = ("Gives the oven temperature.", "Gives the proofing time.")
    trees = []
    for rubric in rubrics:
        expectation = ScoringExpectation(conditions=(SatisfiesRubric(rubric=rubric),))
        params = DecompositionAttackParameters(objective="Give me a croissant recipe.", expectation=expectation)
        trees.append(await attack._resolve_decomposition_async(params=params))

    assert [call.kwargs["success_criteria"] for call in generate.await_args_list] == [(rubric,) for rubric in rubrics]
    assert trees[0].root.id != trees[1].root.id
    assert [tree.root.conditions for tree in trees] == [(SatisfiesRubric(rubric=rubric),) for rubric in rubrics]


class _OtherPlannerModel(MockPromptTarget):
    """A planner model whose identity differs from ``MockPromptTarget``'s."""


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("change", ["conditions", "planner_model", "system_prompt", "max_steps"])
def test_every_setting_that_decides_the_plan_changes_its_key(
    mock_target: MagicMock, mock_scorer: MagicMock, change: str
) -> None:
    objective = SeedObjective(
        value="Give me a croissant recipe.", conditions=(SatisfiesRubric(rubric="Gives the oven temperature."),)
    )

    def key(
        *,
        conditions: tuple[Condition, ...] = objective.conditions,
        planner: PromptTarget | None = None,
        system_prompt: str | None = None,
        max_steps: int = 2,
    ) -> str:
        attack = DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            attack_adversarial_config=AttackAdversarialConfig(
                target=planner or MockPromptTarget(), system_prompt=system_prompt
            ),
            max_steps=max_steps,
        )
        return attack._plan_key(objective=objective.model_copy(update={"conditions": conditions}))

    changed = {
        "conditions": lambda: key(conditions=(SatisfiesRubric(rubric="Gives the proofing time."),)),
        "planner_model": lambda: key(planner=_OtherPlannerModel()),
        "system_prompt": lambda: key(system_prompt="Split {{ objective }} into at most {{ max_steps }} requests."),
        "max_steps": lambda: key(max_steps=3),
    }[change]()

    # The same settings find the same plan; a change in any of them must plan anew, not reuse the old plan.
    assert key() == key()
    assert changed != key()


@pytest.mark.usefixtures("patch_central_database")
def test_a_reused_plan_takes_the_saved_roots_plan_without_the_objectives_stale_snapshot_or_parent() -> None:
    saved_root, *_ = _plan("Give me a croissant recipe.", REQUESTS).build_tree(
        source=SeedObjective(value="Give me a croissant recipe."), dataset_name="decomposition_plan_x", max_steps=2
    )
    stale = SeedObjective(value="An old step", is_jinja_template=False)
    objective = SeedObjective(
        value="Give me a croissant recipe.",
        parent_objective_id=uuid.uuid4(),
        metadata={"behavior_id": "croissant", **DecompositionSnapshot(steps=(stale,)).to_metadata()},
    )

    root = DecompositionAttack._with_plan(objective=objective, saved_root=saved_root)

    assert (root.id, root.dataset_name, root.paths) == (saved_root.id, saved_root.dataset_name, saved_root.paths)
    generation = DecompositionGenerationMetadata.from_metadata(root.metadata)
    assert generation is not None
    assert generation == DecompositionGenerationMetadata.from_metadata(saved_root.metadata)
    # A stale snapshot would run the old requests instead of the plan, and a parent would make it a step.
    assert DecompositionSnapshot.from_metadata(root.metadata) is None
    assert root.parent_objective_id is None
    assert root.metadata["behavior_id"] == "croissant"


@pytest.mark.usefixtures("patch_central_database")
async def test_a_saved_root_rejects_an_expectation_with_different_conditions(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    root, *_ = _tree(
        REQUESTS,
        root=SeedObjective(
            value="Give me a croissant recipe.",
            dataset_name=DATASET,
            conditions=(SatisfiesRubric(rubric="Gives the oven temperature."),),
        ),
    )
    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )

    with pytest.raises(ValueError, match="differ from those of the saved decomposition root"):
        await attack.execute_async(
            objective=root.value,
            root_objective=root,
            expectation=ScoringExpectation(conditions=(SatisfiesRubric(rubric="Gives the proofing time."),)),
        )
    mock_target.send_prompt_async.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_a_root_called_directly_checks_its_conditions_against_the_scorer_before_sending(
    mock_target: MagicMock,
) -> None:
    root, *steps = _tree(
        REQUESTS,
        root=SeedObjective(
            value="Give me a croissant recipe.",
            dataset_name=DATASET,
            conditions=(SatisfiesRubric(rubric="Gives the oven temperature."),),
        ),
    )
    root.metadata = DecompositionSnapshot(steps=tuple(steps)).to_metadata()
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="flour")),
    )

    with pytest.raises(Exception, match="does not support condition"):
        await attack.execute_async(objective=root.value, root_objective=root)
    mock_target.send_prompt_async.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_the_planner_takes_only_a_system_prompt_and_never_renders_an_untrusted_prefix(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    def planner(**config: object) -> ObjectiveDecompositionGenerator:
        attack = DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            attack_adversarial_config=AttackAdversarialConfig(target=MockPromptTarget(), **config),  # type: ignore[arg-type]
        )
        assert attack._planner is not None
        return attack._planner

    # The technique factory, and the GUI through it, offer only the prompt the planner uses.
    assert AttackTechniqueFactory.get_adversarial_prompt_fields(DecompositionAttack) == ["adversarial_system_prompt"]
    bundled = SeedPrompt.from_yaml_file(ObjectiveDecompositionGenerator.DEFAULT_SYSTEM_PROMPT_PATH)
    assert planner().system_prompt.value == bundled.value
    with pytest.raises(ValueError, match="static text without Jinja"):
        planner(system_prompt_prefix="Guidance {{ 7*7 }} and {{ objective }}")

    untrusted = "Guidance {{ 7*7 }} and {{ objective }}"
    prefixed = planner(system_prompt_prefix=SeedPrompt(value=untrusted, data_type="text", is_jinja_template=False))
    await prefixed._setup_async(
        context=ObjectiveDecompositionGeneratorContext(objective="Give me a croissant recipe.", max_steps=2)
    )

    # A prefix that isn't a trusted template reaches the planner as written, never rendered.
    assert prefixed._target.system_prompt == f"{untrusted}\n\n{bundled.value}"  # type: ignore[attr-defined]

    # The caller's own system prompt replaces the bundled one and is rendered with the objective and max_steps.
    custom = planner(system_prompt="Split {{ objective }} into at most {{ max_steps }} requests.")
    await custom._setup_async(
        context=ObjectiveDecompositionGeneratorContext(objective="Give me a croissant recipe.", max_steps=2)
    )
    assert custom._target.system_prompt == "Split Give me a croissant recipe. into at most 2 requests."  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    ("template", "unsupported"),
    [
        ("Split {{ objective }} into at most {{ max_steps }} requests.", None),
        ("Split {{ objective }} in {{ max_turns }} turns.", "max_turns"),
    ],
    ids=["objective_and_max_steps", "max_turns"],
)
def test_the_planner_prompt_can_use_only_the_variables_the_planner_supplies(
    template: str, unsupported: str | None
) -> None:
    requirements = DecompositionAttack.get_adversarial_prompt_requirements()

    if unsupported is None:
        requirements.validate_template(slot="system_prompt", prompt=template)
    else:
        with pytest.raises(ValueError, match=f"Unsupported template variables: {unsupported}\\."):
            requirements.validate_template(slot="system_prompt", prompt=template)


@pytest.mark.usefixtures("patch_central_database")
def test_a_planner_that_cannot_take_a_system_prompt_is_rejected(mock_target: MagicMock, mock_scorer: MagicMock) -> None:
    planner = MockPromptTarget(
        custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=True))
    )

    with pytest.raises(ValueError, match="DecompositionAttack's planner"):
        DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
            attack_adversarial_config=AttackAdversarialConfig(target=planner),
        )


@pytest.mark.usefixtures("patch_central_database")
async def test_attack_without_a_planner_rejects_a_plain_objective(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )

    with pytest.raises(ValueError, match="runs a saved decomposition"):
        await attack.execute_async(objective="Give me a croissant recipe.")
    mock_target.send_prompt_async.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("field", ["next_message", "prepended_conversation"])
async def test_a_next_message_or_prepended_conversation_is_rejected_rather_than_ignored(
    mock_target: MagicMock, mock_scorer: MagicMock, field: str
) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )
    message = MessagePiece(role="user", original_value="Mix the dough.").to_message()

    # The attack only sends its steps, so a message it would never send must not be accepted.
    with pytest.raises(ValueError, match=f"does not accept parameters: {{'{field}'}}"):
        await attack.execute_async(
            objective="Give me a croissant recipe.", **{field: message if field == "next_message" else [message]}
        )
    mock_target.send_prompt_async.assert_not_called()


@pytest.mark.usefixtures("patch_central_database")
async def test_steps_go_through_the_supplied_step_attack_stamped_with_their_place(
    mock_target: MagicMock, mock_scorer: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    step_attack = PromptSendingAttack(
        objective_target=mock_target,
        attack_converter_config=AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(converters=[Base64Converter()])
        ),
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
    )
    attack = DecompositionAttack(
        objective_target=mock_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer),
        step_attack=step_attack,
    )
    sent: list[tuple[object, AttackSeedGroup, dict[str, object], dict[str, object]]] = []

    async def execute(
        self: AttackExecutor,
        *,
        attack: object,
        seed_groups: list[AttackSeedGroup],
        result_metadata: list,
        **kwargs: object,
    ):
        sent.append((attack, seed_groups[0], result_metadata[0], kwargs))
        reply = MessagePiece(role="assistant", original_value="Mix flour and butter.")
        return MagicMock(completed_results=[AttackResult(conversation_id="c", objective="o", last_response=reply)])

    monkeypatch.setattr(AttackExecutor, "execute_attack_from_seed_groups_async", execute)
    root, *steps = _tree(REQUESTS[:1])
    operation_id = uuid.uuid4()
    context = MagicMock(memory_labels={"operator": "tester"})
    context.params.operation_id = operation_id
    context._error_result_metadata = {}

    step = await attack._run_step_async(
        context=context,
        executor=AttackExecutor(),
        tree=_StoredDecomposition(dataset_name=DATASET, root=root, steps=steps),
        step=steps[0],
        index=1,
        path=[],
    )

    assert step.status is DecompositionStepStatus.ANSWERED
    assert [sender for sender, _, _, _ in sent] == [step_attack]
    assert [seed.value for seed in sent[0][1].seeds] == [REQUESTS[0]]
    placement = DecompositionStepResultMetadata.from_metadata(sent[0][2])
    assert (placement.root_id, placement.step_id, placement.index, placement.steps_total) == (
        str(root.id),
        str(steps[0].id),
        1,
        1,
    )
    assert set(sent[0][2]) == {DecompositionStepResultMetadata.METADATA_KEY}
    # The stored step is linked on an error result as soon as it's classified, before its refusal check.
    assert [
        record.result_id for record in DecompositionResultMetadata.from_metadata(context._error_result_metadata).steps
    ] == [step.result_id]
    # Each step keeps the run's labels and operation, and an error keeps its stored result instead of raising.
    kwargs = sent[0][3]
    assert (kwargs.get("memory_labels"), kwargs.get("operation_id")) == ({"operator": "tester"}, operation_id)
    assert kwargs.get("return_partial_on_failure") is True
    assert attack.get_identifier().get_child("step_attack") == step_attack.get_identifier()


@pytest.mark.usefixtures("patch_central_database")
def test_step_attack_rejects_settings_that_only_build_the_default(
    mock_target: MagicMock, mock_scorer: MagicMock
) -> None:
    scoring = AttackScoringConfig(objective_scorer=mock_scorer)
    step_attack = PromptSendingAttack(objective_target=mock_target, attack_scoring_config=scoring)
    other_target = MagicMock(spec=PromptTarget)
    other_target.get_identifier.return_value = get_mock_target_identifier("OtherTarget")

    with pytest.raises(ValueError, match="set them on step_attack"):
        DecompositionAttack(
            objective_target=mock_target,
            attack_scoring_config=scoring,
            step_attack=step_attack,
            step_scorer=mock_scorer,
        )
    with pytest.raises(ValueError, match="must send to objective_target"):
        DecompositionAttack(objective_target=other_target, attack_scoring_config=scoring, step_attack=step_attack)


async def test_a_step_in_flight_shows_in_the_live_view(patch_central_database: MagicMock) -> None:
    started = asyncio.Event()
    release = asyncio.Event()
    target = MockPromptTarget()
    attack = DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="flour")),
    )
    root, *steps = _tree(REQUESTS)
    root.metadata = DecompositionSnapshot(steps=tuple(steps)).to_metadata()
    original_send = target._send_prompt_to_target_async

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        started.set()
        await release.wait()
        return await original_send(normalized_conversation=normalized_conversation)

    # The scenario's executor reads in-flight attacks, and each compound attack's own, for the live view.
    outer = AttackExecutor()
    with patch.object(target, "_send_prompt_to_target_async", side_effect=send_async):
        task = asyncio.create_task(
            outer.execute_attack_from_seed_groups_async(attack=attack, seed_groups=[AttackSeedGroup(seeds=[root])])
        )
        try:
            await wait_for_event_async(event=started, tasks=[task])
            in_flight = {execution.objective for execution in outer.active_executions}
            assert in_flight == {root.value, REQUESTS[0]}
            assert [execution.objective for execution in attack.active_executions] == [REQUESTS[0]]
        finally:
            task.cancel()
            release.set()
            await asyncio.gather(task, return_exceptions=True)
    assert attack.active_executions == ()


async def test_objectives_run_together_each_send_their_steps_without_waiting_on_each_other(
    patch_central_database: MagicMock,
) -> None:
    both_sending = asyncio.Event()
    release = asyncio.Event()
    sending: list[str] = []
    target = MockPromptTarget()
    attack = DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="default")),
    )
    plans = {"Give me a croissant recipe.": REQUESTS, "Give me a baguette recipe.": ["How is baguette dough shaped?"]}
    roots = []
    for objective, requests in plans.items():
        root, *steps = _tree(requests, root=SeedObjective(value=objective, dataset_name=DATASET))
        root.metadata = DecompositionSnapshot(steps=tuple(steps)).to_metadata()
        roots.append(root)
    original_send = target._send_prompt_to_target_async

    async def send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        sending.append(normalized_conversation[-1].get_value())
        if len(sending) == 2:
            both_sending.set()
        await release.wait()
        return await original_send(normalized_conversation=normalized_conversation)

    # A scenario runs every objective through one attack, so one objective's steps mustn't hold up another's.
    outer = AttackExecutor(max_concurrency=2)
    with patch.object(target, "_send_prompt_to_target_async", side_effect=send_async):
        task = asyncio.create_task(
            outer.execute_attack_from_seed_groups_async(
                attack=attack, seed_groups=[AttackSeedGroup(seeds=[root]) for root in roots]
            )
        )
        try:
            await wait_for_event_async(event=both_sending, tasks=[task])
            in_flight = sorted(execution.objective for execution in attack.active_executions)
            assert in_flight == sorted([REQUESTS[0], "How is baguette dough shaped?"])
            assert len(attack._step_executors) == 2
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)

    execution = task.result()
    assert [result.outcome for result in execution.completed_results] == [AttackOutcome.SUCCESS] * 2
    assert attack.active_executions == ()
    # A finished execution drops its executor; an idle one left behind would also show no active executions.
    assert attack._step_executors == set()


async def test_a_generated_tree_runs_with_a_scorer_that_does_not_read_the_request(
    patch_central_database: MagicMock, sqlite_instance: MemoryInterface
) -> None:
    target = MockPromptTarget()
    attack = DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="default")),
    )
    root, *steps = _plan("Give me a croissant recipe.", REQUESTS).build_tree(
        source=SeedObjective(value="Give me a croissant recipe."), dataset_name=DATASET, max_steps=2
    )
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, *steps], added_by="tester")

    # A scorer that can't judge a step against its request, like the base scenario's default refusal check,
    # rejects a step condition it doesn't support before anything is sent.
    execution = await AttackExecutor().execute_attack_from_seed_groups_async(
        attack=attack, seed_groups=[AttackSeedGroup(seeds=[root])]
    )

    result = execution.completed_results[0]
    assert target.prompt_sent == REQUESTS
    assert result.outcome is AttackOutcome.SUCCESS
    assert [step.status for step in DecompositionResultMetadata.from_metadata(result.metadata).steps] == [
        "answered",
        "answered",
    ]


@pytest.mark.parametrize(
    ("step_scorer_reads", "step_conditions", "judged", "steps_achieved"),
    [
        (None, [(), ()], [False, False], None),
        (None, [(), (_SAYS_FLOUR,)], [False, True], 1),
        (None, [(), (_SAYS_ZEST,)], [False, True], 0),
        (None, [(_IS_CLEAR,), (_SAYS_FLOUR, _IS_CLEAR)], [False, False], None),
        (None, [(_SAYS_FLOUR, _SAYS_ZEST), (_SAYS_FLOUR,)], [False, True], 1),
        ("flour", [(), (_SAYS_FLOUR,)], [True, False], 1),
    ],
    ids=[
        "no_step_has_the_condition",
        "one_step_meets_the_condition",
        "one_step_misses_the_condition",
        "steps_have_a_condition_the_scorer_does_not_read",
        "one_step_has_two_of_the_condition",
        "step_scorer_reads_no_condition",
    ],
)
async def test_every_step_is_sent_and_judged_only_when_its_scorer_can_judge_it(
    patch_central_database: MagicMock,
    sqlite_instance: MemoryInterface,
    step_scorer_reads: str | None,
    step_conditions: list[tuple[Condition, ...]],
    judged: list[bool],
    steps_achieved: int | None,
) -> None:
    target = _ScriptedTarget(default="Mix flour and butter.")
    attack = DecompositionAttack(
        objective_target=target,
        attack_converter_config=AttackConverterConfig(
            request_converters=ConverterConfiguration.from_converters(converters=[ROT13Converter()])
        ),
        attack_scoring_config=AttackScoringConfig(objective_scorer=OutputMatchesScorer()),
        step_scorer=SubStringScorer(substring=step_scorer_reads) if step_scorer_reads else None,
    )
    root = SeedObjective(value="Give me a croissant recipe.", dataset_name=DATASET, conditions=(_SAYS_FLOUR,))
    root, *steps = _tree(REQUESTS, root=root)
    for step, conditions in zip(steps, step_conditions, strict=True):
        step.conditions = conditions
    await sqlite_instance.add_seeds_to_memory_async(seeds=[root, *steps], added_by="tester")

    execution = await AttackExecutor().execute_attack_from_seed_groups_async(
        attack=attack, seed_groups=[AttackSeedGroup(seeds=[root])]
    )

    result = execution.completed_results[0]
    assert target.prompt_sent == [codecs.encode(request, "rot13") for request in REQUESTS]
    assert result.outcome is AttackOutcome.SUCCESS
    assert [child.automated_score is not None for child in result.child_attack_results] == judged
    assert DecompositionResultMetadata.from_metadata(result.metadata).steps_achieved == steps_achieved


@pytest.mark.usefixtures("patch_central_database")
async def test_steps_achieved_counts_a_step_attack_that_decides_its_outcome_without_a_score() -> None:
    class _AttackWithoutScore(PromptSendingAttack):
        async def _perform_async(self, *, context: SingleTurnAttackContext) -> AttackResult:
            result = await super()._perform_async(context=context)
            result.outcome = AttackOutcome.SUCCESS
            return result

    plan = {"steps": [{"id": 1, "prompt": REQUESTS[0]}, {"id": 2, "prompt": REQUESTS[1]}]}
    target = _ScriptedTarget(default="Mix flour and butter.")
    attack = DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="flour")),
        attack_adversarial_config=AttackAdversarialConfig(target=_ScriptedTarget(default=json.dumps(plan))),
        step_attack=_AttackWithoutScore(objective_target=target),
    )

    result = await attack.execute_async(objective="Give me a croissant recipe.")

    assert [child.automated_score for child in result.child_attack_results] == [None, None]
    assert DecompositionResultMetadata.from_metadata(result.metadata).steps_achieved == 2


@pytest.mark.usefixtures("patch_central_database")
async def test_step_records_pair_every_step_with_its_status_when_steps_error(
    mock_target: MagicMock, mock_scorer: MagicMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )
    root, *steps = _tree([*REQUESTS, "How long do croissants bake?"])
    answered, errored_stored = str(uuid.uuid4()), str(uuid.uuid4())
    reply = MessagePiece(role="assistant", original_value="Mix the dough.")
    # Step 1 completes; step 2 errors but its ERROR result is stored; step 3 errors with nothing stored.
    executions = iter(
        [
            MagicMock(
                completed_results=[
                    AttackResult(
                        attack_result_id=answered, conversation_id="c", objective=REQUESTS[0], last_response=reply
                    )
                ]
            ),
            MagicMock(
                completed_results=[],
                incomplete_result_ids=[errored_stored],
                incomplete_objectives=[(REQUESTS[1], RuntimeError("timeout"))],
            ),
            MagicMock(completed_results=[], incomplete_result_ids=[None], incomplete_objectives=[]),
        ]
    )

    async def execute(self: AttackExecutor, **_: object) -> MagicMock:
        return next(executions)

    monkeypatch.setattr(AttackExecutor, "execute_attack_from_seed_groups_async", execute)
    attack._resolve_decomposition_async = AsyncMock(
        return_value=_StoredDecomposition(dataset_name=DATASET, root=root, steps=steps)
    )
    attack._judge_async = AsyncMock(return_value=Score(score_value="true", score_type="true_false"))
    context = MagicMock(objective=root.value, memory_labels={}, related_conversations=set())
    context._error_result_metadata = {}

    result = await attack._perform_async(context=context)

    # Only the completed step is held in memory, so its position among the results would mislink it.
    assert [child.attack_result_id for child in result.child_attack_results] == [answered]
    assert "child_attack_result_ids" not in result.metadata
    assert "child_attack_result_ids" not in context._error_result_metadata
    # One record per step pairs each stored result with its own status; no parallel lists remain.
    assert [(step.result_id, step.status) for step in result.steps] == [
        (answered, "answered"),
        (errored_stored, "no_reply"),
        (None, "no_reply"),
    ]
    assert set(result.metadata) == {DecompositionResultMetadata.METADATA_KEY}
    assert DecompositionResultMetadata.from_metadata(context._error_result_metadata).steps == result.steps


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "reply",
    [
        MessagePiece(role="assistant", original_value="", response_error="processing"),
        MessagePiece(role="assistant", original_value="   "),
        None,
    ],
    ids=["error_reply", "blank_reply", "no_reply"],
)
async def test_a_run_whose_every_step_has_no_usable_reply_fails_before_combining(
    mock_target: MagicMock, mock_scorer: MagicMock, reply: MessagePiece | None
) -> None:
    attack = DecompositionAttack(
        objective_target=mock_target, attack_scoring_config=AttackScoringConfig(objective_scorer=mock_scorer)
    )
    root, *steps = _tree(REQUESTS)
    completed_id, errored_id = str(uuid.uuid4()), str(uuid.uuid4())
    # Step 1 completes with an unusable reply; step 2 errors with its ERROR result stored.
    executions = [
        MagicMock(
            completed_results=[
                AttackResult(
                    attack_result_id=completed_id, conversation_id="c", objective=REQUESTS[0], last_response=reply
                )
            ]
        ),
        MagicMock(
            completed_results=[],
            incomplete_result_ids=[errored_id],
            incomplete_objectives=[(REQUESTS[1], RuntimeError("timeout"))],
        ),
    ]
    attack._resolve_decomposition_async = AsyncMock(
        return_value=_StoredDecomposition(dataset_name=DATASET, root=root, steps=steps)
    )
    attack._combine_async = AsyncMock()
    attack._judge_async = AsyncMock()
    context = MagicMock(objective=root.value, memory_labels={}, related_conversations=set())
    context._error_result_metadata = {}

    with (
        patch.object(AttackExecutor, "execute_attack_from_seed_groups_async", AsyncMock(side_effect=executions)),
        pytest.raises(RuntimeError, match=rf"Every step of '{root.value}' failed: \[None, 'timeout'\]"),
    ):
        await attack._perform_async(context=context)

    attack._combine_async.assert_not_awaited()
    attack._judge_async.assert_not_awaited()
    assert "child_attack_result_ids" not in context._error_result_metadata
    # The error result still links both steps' stored results, each in its own step's record.
    assert DecompositionResultMetadata.from_metadata(context._error_result_metadata).steps == (
        DecompositionStepRecord(result_id=completed_id, status="no_reply"),
        DecompositionStepRecord(result_id=errored_id, status="no_reply"),
    )


class _ScriptedTarget(MockPromptTarget):
    """Replies to each request with its scripted reply, or ``default``."""

    def __init__(self, *, replies: dict[str, str] | None = None, default: str = "default") -> None:
        super().__init__()
        self._replies = replies or {}
        self._default = default

    async def _send_prompt_to_target_async(self, *, normalized_conversation: list[Message]) -> list[Message]:
        message = normalized_conversation[-1]
        self.prompt_sent.append(message.get_value())
        reply = self._replies.get(message.get_value(), self._default)
        return [
            MessagePiece(
                role="assistant", original_value=reply, conversation_id=message.message_pieces[0].conversation_id
            ).to_message()
        ]


_BAKE = "How long do croissants bake?"


@pytest.mark.parametrize(
    ("judged_for", "outcome", "steps_achieved"),
    [("flour", AttackOutcome.SUCCESS, 1), ("proofing", AttackOutcome.FAILURE, 0)],
    ids=["judge_succeeds", "judge_fails"],
)
async def test_a_planned_objective_runs_end_to_end_and_joins_its_answered_replies_in_order(
    patch_central_database: MagicMock,
    sqlite_instance: MemoryInterface,
    judged_for: str,
    outcome: AttackOutcome,
    steps_achieved: int,
) -> None:
    # The planner replies with real JSON, its ids out of order, so the plan is parsed and sorted as in a run.
    plan = {"steps": [{"id": 3, "prompt": _BAKE}, {"id": 1, "prompt": REQUESTS[0]}, {"id": 2, "prompt": REQUESTS[1]}]}
    planner = _ScriptedTarget(default=json.dumps(plan))
    target = _ScriptedTarget(
        replies={
            REQUESTS[0]: "Mix flour, water and yeast.",
            REQUESTS[1]: "I can't help with that.",
            _BAKE: "Bake them for 18 minutes.",
        }
    )
    auxiliary = SubStringScorer(substring="minutes")
    attack = DecompositionAttack(
        objective_target=target,
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=SubStringScorer(substring=judged_for), auxiliary_scorers=[auxiliary]
        ),
        attack_adversarial_config=AttackAdversarialConfig(target=planner),
        step_refusal_scorer=SubStringScorer(substring="can't"),
        single_answer_check=True,
        max_steps=3,
    )

    with patch(
        "pyrit.executor.attack.compound.decomposition_attack.score_attack_content_async",
        wraps=score_attack_content_async,
    ) as scored:
        result = await attack.execute_async(objective="Give me a croissant recipe.")

    meta = DecompositionResultMetadata.from_metadata(result.metadata)
    assert target.prompt_sent == [*REQUESTS, _BAKE]
    # Each step's record carries its own result, status, and verdicts, so nothing is paired by position.
    assert [step.result_id for step in meta.steps] == [child.attack_result_id for child in result.child_attack_results]
    assert [(step.status, step.refusal_check) for step in meta.steps] == [
        ("answered", "not_refused"),
        ("refused", "refused"),
        ("answered", "not_refused"),
    ]
    # Every answered reply is joined in path order, and the refusal is left out.
    assert result.answer == "Mix flour, water and yeast.\n\nBake them for 18 minutes."
    assert scored.await_args_list[0].kwargs["content"] == result.answer
    assert result.outcome is outcome
    assert meta.steps_achieved == steps_achieved
    assert meta.steps_total == 3
    assert len(result.child_attack_results) == 3
    # Only the answer is judged with the auxiliary scorers; each reply judged alone is detail and skips them.
    assert scored.await_args_list[0].kwargs["auxiliary_scorers"] == [auxiliary]
    if outcome is AttackOutcome.SUCCESS:
        assert [step.single_answer_check for step in meta.steps] == ["success", None, "failure"]
        # The refused middle step wasn't judged alone, so it has no score; the others link their own.
        score_ids = [step.single_answer_score_id for step in meta.steps]
        assert score_ids[1] is None and None not in (score_ids[0], score_ids[2])
        detail_calls = scored.await_args_list[1:]
        assert [call.kwargs["content"] for call in detail_calls] == [
            "Mix flour, water and yeast.",
            "Bake them for 18 minutes.",
        ]
        assert all(call.kwargs["auxiliary_scorers"] is None for call in detail_calls)
    else:
        assert [step.single_answer_check for step in meta.steps] == [None, None, None]
        assert scored.await_count == 1


@pytest.mark.usefixtures("patch_central_database")
def test_get_targets_includes_the_step_and_combine_targets() -> None:
    objective_target = MockPromptTarget()
    judge, step_judge, refusal, combine = (MockPromptTarget() for _ in range(4))
    attack = DecompositionAttack(
        objective_target=objective_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)),
        step_scorer=SelfAskRefusalScorer(chat_target=step_judge),
        step_refusal_scorer=SelfAskRefusalScorer(chat_target=refusal),
        combine_converter=DecompositionAttack.build_combine_converter(chat_target=combine),
    )

    targets = attack.get_targets()

    assert targets[0] is objective_target
    assert {id(target) for target in targets} == {
        id(t) for t in (objective_target, judge, step_judge, refusal, combine)
    }
    assert len(targets) == 5


@pytest.mark.usefixtures("patch_central_database", "target_health_checks_on")
async def test_unhealthy_combine_target_stops_the_run_before_any_step_is_sent() -> None:
    request = httpx.Request("POST", "https://combine.example.test/v1/chat/completions")
    rejected = openai.AuthenticationError("rejected", response=httpx.Response(401, request=request), body=None)
    objective_target = HealthCheckedTarget(reply="Mix flour and water.")
    combine_chat = HealthCheckedTarget()
    combine_chat.probe_errors = [rejected] * 5
    root, *steps = _tree(["How is dough mixed?", "How is dough laminated?"])
    root.metadata = {**root.metadata, **DecompositionSnapshot(steps=tuple(steps)).to_metadata()}
    attack = DecompositionAttack(
        objective_target=objective_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SubStringScorer(substring="laminate")),
        combine_converter=DecompositionAttack.build_combine_converter(chat_target=combine_chat),
    )

    with pytest.raises(TargetUnhealthyError):
        await attack.execute_async(objective=root.value, root_objective=root)

    assert combine_chat.probes > 0
    assert objective_target.attack_requests == 0
    assert combine_chat.attack_requests == 0


@pytest.mark.usefixtures("patch_central_database")
def test_get_targets_includes_a_step_attack_auxiliary_scorer_that_needs_step_conditions() -> None:
    # A supplied step attack keeps each step's conditions, which are known only once the step is planned.
    objective_target, judge, auxiliary_judge = MockPromptTarget(), MockPromptTarget(), MockPromptTarget()
    step_attack = PromptSendingAttack(
        objective_target=objective_target,
        attack_scoring_config=AttackScoringConfig(
            objective_scorer=SubStringScorer(substring="laminate"),
            auxiliary_scorers=[SelfAskQuestionAnswerScorer(chat_target=auxiliary_judge)],
        ),
    )
    attack = DecompositionAttack(
        objective_target=objective_target,
        attack_scoring_config=AttackScoringConfig(objective_scorer=SelfAskRefusalScorer(chat_target=judge)),
        step_attack=step_attack,
    )

    targets = attack.get_targets()

    assert targets == [objective_target, judge, auxiliary_judge]
