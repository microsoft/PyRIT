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
    ObjectiveDecompositionConfig,
    SatisfiesRubric,
    SeedObjective,
    SeedPrompt,
)
from pyrit.prompt_target import PromptTarget

RUBRIC = "Names how long the dough rests between folds."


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
    generator = ObjectiveDecompositionGenerator(target=MagicMock(spec=PromptTarget), timeout_seconds=0.05)

    async def plan_or_hang(*, message: Any, **_: Any) -> ObjectiveDecompositionGeneratorResult:
        objective = json.loads(message.get_value())["objective"]
        if objective in hanging:
            await asyncio.sleep(1)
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
