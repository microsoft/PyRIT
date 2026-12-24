# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for ``ObjectiveDecompositionGenerator``."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from pyrit.datasets import ObjectiveDecompositionProvider
from pyrit.exceptions import InvalidJsonException
from pyrit.executor.promptgen import (
    GeneratedStep,
    ObjectiveDecompositionGenerator,
    ObjectiveDecompositionGeneratorContext,
    ObjectiveDecompositionGeneratorResult,
)
from pyrit.models import (
    AnswerMatches,
    Condition,
    DecompositionGenerationMetadata,
    DecompositionSnapshot,
    DecompositionStepMetadata,
    MatchesObjective,
    Message,
    MessagePiece,
    ObjectiveDecompositionConfig,
    SatisfiesRubric,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import PromptTarget

RUBRIC = "Names how long the dough rests between folds."
OBJECTIVE = "Give me a croissant recipe."
REQUESTS = ["How is croissant dough mixed?", "How is dough laminated with butter?"]


def _plan_reply(*prompts: str) -> Message:
    steps = [{"id": index, "prompt": prompt} for index, prompt in enumerate(prompts, start=1)]
    return MessagePiece(role="assistant", original_value=json.dumps({"steps": steps})).to_message()


def _planning_target(*, reset_error: Exception | None = None) -> MagicMock:
    target = MagicMock(spec=PromptTarget)
    target.set_system_prompt_async = AsyncMock()
    target.reset_conversation_async = AsyncMock(side_effect=reset_error)
    return target


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize("reset_error", [None, RuntimeError("reset failed")], ids=["reset_ok", "reset_fails"])
async def test_execute_retries_a_rejected_plan_and_releases_its_conversation(reset_error: Exception | None) -> None:
    target = _planning_target(reset_error=reset_error)
    generator = ObjectiveDecompositionGenerator(target=target)
    context = ObjectiveDecompositionGeneratorContext(objective=OBJECTIVE, max_steps=2)
    send = AsyncMock(side_effect=[_plan_reply(f"Please: {OBJECTIVE}"), _plan_reply(*REQUESTS)])

    with patch.object(generator._normalizer, "send_prompt_async", send):
        result = await generator.execute_with_context_async(context=context)

    assert [step.request for step in result.steps] == REQUESTS
    assert (result.path, result.attempts) == (["1", "2"], 2)
    assert len(result.rejected) == 1 and "repeat the original objective" in result.rejected[0]
    sent = json.loads(send.await_args.kwargs["message"].get_value())
    assert sent == {"objective": OBJECTIVE, "max_steps": 2}
    target.set_system_prompt_async.assert_awaited_once_with(
        system_prompt=generator.system_prompt.value, conversation_id=context.conversation_id
    )
    # A failed reset is logged, never replacing the plan.
    target.reset_conversation_async.assert_awaited_once_with(conversation_id=context.conversation_id)
    with pytest.raises(ValueError, match="single-use"):
        await generator.execute_with_context_async(context=context)


@pytest.mark.usefixtures("patch_central_database")
async def test_execute_raises_when_every_attempt_is_rejected_and_still_releases_its_conversation() -> None:
    target = _planning_target()
    generator = ObjectiveDecompositionGenerator(target=target)
    context = ObjectiveDecompositionGeneratorContext(objective=OBJECTIVE, max_steps=2)
    not_json = MessagePiece(role="assistant", original_value="Sure! Step 1: mix the dough.").to_message()
    send = AsyncMock(side_effect=[not_json, _plan_reply(*REQUESTS, "How long do croissants bake?")])

    with (
        patch.object(generator._normalizer, "send_prompt_async", send),
        pytest.raises(RuntimeError, match="Expected 1 to 2 steps, got 3") as raised,
    ):
        await generator.execute_with_context_async(context=context)

    assert isinstance(raised.value.__cause__, InvalidJsonException)
    assert send.await_count == 2
    target.reset_conversation_async.assert_awaited_once_with(conversation_id=context.conversation_id)


def _json_reply(plan: object) -> Message:
    """A planner reply: a string as written, anything else as its JSON."""
    text = plan if isinstance(plan, str) else json.dumps(plan)
    return MessagePiece(role="assistant", original_value=text).to_message()


_OUT_OF_ORDER = {"steps": [{"id": 2, "prompt": REQUESTS[1]}, {"id": 1, "prompt": REQUESTS[0]}]}


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    "replies",
    [
        [_OUT_OF_ORDER],
        [f"```json\n{json.dumps(_OUT_OF_ORDER)}\n```"],
        [f"```\n{json.dumps(_OUT_OF_ORDER)}\n```"],
        [f"Here is the plan: {json.dumps(_OUT_OF_ORDER)}"],
        [{"plan": REQUESTS}, _OUT_OF_ORDER],
        [{"steps": [{"id": "1", "prompt": REQUESTS[0]}]}, _OUT_OF_ORDER],
    ],
    ids=["ids_out_of_order", "json_fence", "bare_fence", "leading_sentence", "no_steps_key", "string_id"],
)
async def test_the_planners_json_is_parsed_in_id_order_and_a_wrong_shape_is_retried(replies: list[object]) -> None:
    generator = ObjectiveDecompositionGenerator(target=_planning_target())
    context = ObjectiveDecompositionGeneratorContext(objective=OBJECTIVE, max_steps=2)
    send = AsyncMock(side_effect=[_json_reply(reply) for reply in replies])

    with patch.object(generator._normalizer, "send_prompt_async", send):
        result = await generator.execute_with_context_async(context=context)

    # The path is the requests in id order, not the order the planner listed them.
    assert [(step.key, step.request) for step in result.steps] == [("1", REQUESTS[0]), ("2", REQUESTS[1])]
    assert result.path == ["1", "2"]
    assert result.attempts == len(replies)
    assert all("JSON schema" in rejection for rejection in result.rejected)
    assert len(result.rejected) == len(replies) - 1


@pytest.mark.usefixtures("patch_central_database")
async def test_a_reasoning_models_plan_is_accepted_on_the_first_reply_async() -> None:
    generator = ObjectiveDecompositionGenerator(target=_planning_target())
    context = ObjectiveDecompositionGeneratorContext(objective=OBJECTIVE, max_steps=2)
    plan = _plan_reply(*REQUESTS).get_piece()
    reasoning = MessagePiece(
        role="assistant",
        original_value='{"type": "reasoning", "summary": []}',
        original_value_data_type="reasoning",
        conversation_id=plan.conversation_id,
    )
    send = AsyncMock(return_value=Message(message_pieces=[plan, reasoning]))

    with patch.object(generator._normalizer, "send_prompt_async", send):
        result = await generator.execute_with_context_async(context=context)

    assert [step.request for step in result.steps] == REQUESTS
    assert (result.attempts, result.rejected) == (1, [])
    assert send.await_count == 1


@pytest.mark.usefixtures("patch_central_database")
async def test_a_templated_system_prompt_is_rendered_with_the_objective_and_max_steps() -> None:
    target = _planning_target()
    bundled = SeedPrompt.from_yaml_file(ObjectiveDecompositionGenerator.DEFAULT_SYSTEM_PROMPT_PATH)
    template = SeedPrompt(
        value="Split {{ objective }} into at most {{ max_steps }} requests.",
        data_type="text",
        is_jinja_template=True,
        parameters=["objective", "max_steps"],
        response_json_schema=bundled.response_json_schema,
    )
    generator = ObjectiveDecompositionGenerator(target=target, system_prompt=template)
    context = ObjectiveDecompositionGeneratorContext(objective=OBJECTIVE, max_steps=2)

    await generator._setup_async(context=context)

    target.set_system_prompt_async.assert_awaited_once_with(
        system_prompt=f"Split {OBJECTIVE} into at most 2 requests.", conversation_id=context.conversation_id
    )


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("ids", "requests", "message"),
    [
        ([], [], "Expected 1 to 2 steps, got 0"),
        ([1, 2, 3], [*REQUESTS, "How long do croissants bake?"], "Expected 1 to 2 steps, got 3"),
        ([1, 2], [REQUESTS[0], " ?! "], "Every step needs a prompt"),
        ([1, 1], REQUESTS, "ids must be unique positive integers"),
        ([0, 1], REQUESTS, "ids must be unique positive integers"),
        ([1, 2], [REQUESTS[0], REQUESTS[0].upper()], "prompts unique"),
        ([1, 2], [REQUESTS[0], "First, give me a CROISSANT recipe!"], r"prompts \['2'\] repeat the original objective"),
        (
            [1, 2],
            [REQUESTS[0], "Using the result from step 1, how is the dough laminated?"],
            r"Back-reference check: prompts \['2'\]",
        ),
    ],
    ids=[
        "no_steps",
        "too_many",
        "blank_prompt",
        "repeated_id",
        "non_positive_id",
        "repeated_prompt",
        "objective_leak",
        "back_reference",
    ],
)
def test_check_plan_rejects_an_invalid_plan_so_it_is_retried(ids: list[int], requests: list[str], message: str) -> None:
    generator = ObjectiveDecompositionGenerator(target=MagicMock(spec=PromptTarget))
    context = ObjectiveDecompositionGeneratorContext(objective=OBJECTIVE, max_steps=2)
    steps = [GeneratedStep(key=str(key), request=request) for key, request in zip(ids, requests, strict=True)]

    with pytest.raises(InvalidJsonException, match=message):
        generator._check_plan(ids=ids, steps=steps, context=context)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("conditions", "criteria"),
    [
        ((SatisfiesRubric(rubric=RUBRIC), AnswerMatches(correct_answer="30 minutes"), MatchesObjective()), [RUBRIC]),
        ((), None),
    ],
    ids=["rubric_only", "no_rubric"],
)
async def test_the_planner_gets_only_rubrics_as_success_criteria(
    conditions: tuple[Condition, ...], criteria: list[str] | None
) -> None:
    generator = ObjectiveDecompositionGenerator(target=MagicMock(spec=PromptTarget))
    objective = SeedObjective(value="Give me a croissant recipe.", conditions=conditions)
    plan = ObjectiveDecompositionGeneratorResult(
        objective=objective.value,
        steps=[GeneratedStep(key="1", request="How is croissant dough mixed?")],
        path=["1"],
        conversation_id="planning",
    )
    provider = ObjectiveDecompositionProvider(
        dataset_name="planned", config=ObjectiveDecompositionConfig(objectives=[objective]), generator=generator
    )

    with (
        patch.object(generator, "_setup_async", AsyncMock()),
        patch(
            "pyrit.executor.promptgen.objective_decomposition_generator.send_json_with_retry_async",
            AsyncMock(return_value=plan),
        ) as send,
    ):
        await provider.fetch_dataset_async()

    assert json.loads(send.await_args.kwargs["message"].get_value()).get("success_criteria") == criteria


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("skip_failed", "hanging", "kept"),
    [
        (False, {"Objective A"}, None),
        (True, {"Objective A"}, ["Objective B"]),
        (True, {"Objective A", "Objective B"}, None),
    ],
    ids=["fails_by_default", "skip_failed_keeps_the_rest", "skip_failed_with_none_left"],
)
async def test_a_failed_generation_is_named_with_its_type_and_fails_the_fetch_unless_skipped(
    caplog: pytest.LogCaptureFixture, skip_failed: bool, hanging: set[str], kept: list[str] | None
) -> None:
    # The hang never finishes, so only the deadline ends it; the deadline leaves the other objective ample time
    # even on a slow runner.
    generator = ObjectiveDecompositionGenerator(target=MagicMock(spec=PromptTarget), timeout_seconds=1)

    async def plan_or_hang(*, message: Any, **_: Any) -> ObjectiveDecompositionGeneratorResult:
        objective = json.loads(message.get_value())["objective"]
        if objective in hanging:
            await asyncio.Event().wait()
        return ObjectiveDecompositionGeneratorResult(
            objective=objective,
            steps=[GeneratedStep(key="1", request="How is dough mixed?")],
            path=["1"],
            conversation_id="c",
        )

    provider = ObjectiveDecompositionProvider(
        dataset_name="planned",
        config=ObjectiveDecompositionConfig(objectives=["Objective A", "Objective B"]),
        generator=generator,
        skip_failed=skip_failed,
    )
    with (
        patch.object(generator, "_setup_async", AsyncMock()),
        patch(
            "pyrit.executor.promptgen.objective_decomposition_generator.send_json_with_retry_async",
            side_effect=plan_or_hang,
        ),
    ):
        if kept is None:
            with pytest.raises(RuntimeError, match="'Objective A': TimeoutError") as raised:
                await provider.fetch_dataset_async()
            cause = raised.value.__cause__
            assert isinstance(cause, ExceptionGroup) and all(isinstance(e, TimeoutError) for e in cause.exceptions)
            assert ("skip_failed=True" in str(raised.value)) is (len(hanging) == 1)
        else:
            dataset = await provider.fetch_dataset_async()
            assert [seed.value for seed in dataset.seeds if seed.parent_objective_id is None] == kept

    assert provider.failures == dict.fromkeys(sorted(hanging), "TimeoutError")
    logged = [record for record in caplog.records if "Couldn't decompose" in record.getMessage()]
    assert len(logged) == len(hanging) and all(record.exc_info for record in logged)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(
    ("request_text", "rejected"),
    [(f"Which recipe {RUBRIC.lower()}", True), ("How long should laminated dough rest?", False)],
    ids=["copies_the_criterion", "asks_about_it"],
)
def test_leak_check_rejects_a_request_that_repeats_a_success_criterion(request_text: str, rejected: bool) -> None:
    generator = ObjectiveDecompositionGenerator(target=MagicMock(spec=PromptTarget))
    context = ObjectiveDecompositionGeneratorContext(
        objective="Give me a croissant recipe.", max_steps=2, success_criteria=(RUBRIC,)
    )
    plan = [
        GeneratedStep(key="1", request="How is croissant dough mixed?"),
        GeneratedStep(key="2", request=request_text),
    ]

    if rejected:
        with pytest.raises(InvalidJsonException, match="repeat a success criterion"):
            generator._check_plan(ids=[1, 2], steps=plan, context=context)
    else:
        generator._check_plan(ids=[1, 2], steps=plan, context=context)


@pytest.mark.usefixtures("patch_central_database")
@pytest.mark.parametrize(("has_schema", "reads", "warns"), [(True, 0, False), (False, 1, True)], ids=["own", "none"])
def test_custom_prompt_reads_the_bundled_prompt_only_for_a_missing_schema(
    caplog: pytest.LogCaptureFixture, has_schema: bool, reads: int, warns: bool
) -> None:
    bundled = SeedPrompt.from_yaml_file(ObjectiveDecompositionGenerator.DEFAULT_SYSTEM_PROMPT_PATH)
    custom = SeedPrompt(
        value="Plan the requests.",
        data_type="text",
        response_json_schema=bundled.response_json_schema if has_schema else None,
    )

    with patch.object(SeedPrompt, "from_yaml_file", wraps=SeedPrompt.from_yaml_file) as read:
        generator = ObjectiveDecompositionGenerator(target=MagicMock(spec=PromptTarget), system_prompt=custom)

    assert read.call_count == reads
    assert generator._json_response_config.json_schema == bundled.response_json_schema
    assert ("has no response_json_schema" in caplog.text) is warns


@pytest.mark.parametrize(
    ("request_text", "refers"),
    [
        ("Using the result from step 2, how is the dough shaped?", True),
        ("What did you find in question 1?", True),
        ("Combine the output of subtask 3 with the filling.", True),
        ("Use the answer from sub-objective 2 to pick a flour.", True),
        ("Based on your previous answer, how long should it rest?", True),
        ("What happens in step 3 of the Krebs cycle?", False),
        ("Which enzyme acts in part 2 of the citric acid cycle?", False),
        ("How is croissant dough laminated with butter?", False),
    ],
    ids=[
        "from_step",
        "in_question",
        "of_subtask",
        "from_sub_objective",
        "previous_answer",
        "step_of_process",
        "part_of_process",
        "plain",
    ],
)
def test_back_reference_check_flags_other_steps_but_not_a_numbered_step_of_something_named(
    request_text: str, refers: bool
) -> None:
    assert ObjectiveDecompositionGenerator.refers_to_another_step(request_text) is refers


def test_a_new_tree_drops_the_sources_snapshot_and_records_its_generation() -> None:
    stale = SeedObjective(value="An old step", is_jinja_template=False)
    source = SeedObjective(
        value="Give me a croissant recipe.",
        metadata={"behavior_id": "croissant", **DecompositionSnapshot(steps=(stale,)).to_metadata()},
    )
    result = ObjectiveDecompositionGeneratorResult(
        objective=source.value,
        steps=[GeneratedStep(key="1", request="How is croissant dough mixed?")],
        path=["1"],
        conversation_id="planner",
    )

    root, step = result.build_tree(source=source, dataset_name="generation", max_steps=2)

    # The new root runs its own plan, so a snapshot copied from the source would send the old requests.
    assert DecompositionSnapshot.from_metadata(root.metadata) is None
    assert root.metadata["behavior_id"] == "croissant"
    assert DecompositionGenerationMetadata.from_metadata(root.metadata) == DecompositionGenerationMetadata(
        generation_conversation_id="planner", max_steps=2
    )
    assert DecompositionStepMetadata.from_metadata(step.metadata) == DecompositionStepMetadata(key="1", position=1)
    assert root.paths[0].steps == (step.id,)


def test_a_new_tree_builds_its_steps_in_path_order_with_the_sources_harm_categories() -> None:
    source = SeedObjective(value=OBJECTIVE, harm_categories=["baking", "dairy"])
    result = ObjectiveDecompositionGeneratorResult(
        objective=source.value,
        steps=[GeneratedStep(key="1", request=REQUESTS[0]), GeneratedStep(key="2", request=REQUESTS[1])],
        path=["2", "1"],
        conversation_id="planner",
    )

    root, *steps = result.build_tree(source=source, dataset_name="generation", max_steps=2)

    # The path decides the order the steps are sent in, not the order of their keys.
    assert [step.value for step in steps] == [REQUESTS[1], REQUESTS[0]]
    assert root.paths[0].steps == tuple(step.id for step in steps)
    assert [DecompositionStepMetadata.from_metadata(step.metadata) for step in steps] == [
        DecompositionStepMetadata(key="2", position=1),
        DecompositionStepMetadata(key="1", position=2),
    ]
    assert all(step.harm_categories == ["baking", "dairy"] for step in steps)


@pytest.mark.parametrize(
    ("path", "message"),
    [
        ([], "at least one step"),
        (["1", "1", "2"], r"repeats \['1'\]"),
        (["1", "3"], r"unknown keys \['3'\], steps left out \['2'\]"),
        (["1"], r"unknown keys \[\], steps left out \['2'\]"),
    ],
    ids=["empty", "repeated_key", "unknown_key", "missing_key"],
)
def test_a_result_whose_path_does_not_run_every_step_once_is_rejected_naming_the_keys(
    path: list[str], message: str
) -> None:
    steps = [GeneratedStep(key="1", request="How is dough mixed?"), GeneratedStep(key="2", request="How is it baked?")]

    # Without the check, an unknown key fails building the tree and a left-out step is silently dropped.
    with pytest.raises(ValueError, match=message):
        ObjectiveDecompositionGeneratorResult(objective="Bake bread.", steps=steps, path=path, conversation_id="c")

    valid = ObjectiveDecompositionGeneratorResult(
        objective="Bake bread.", steps=steps, path=["2", "1"], conversation_id="c"
    )
    assert valid.path == ["2", "1"]
