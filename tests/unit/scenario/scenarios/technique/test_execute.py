# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""Tests for single-technique execution, history, retries, and resume."""

import base64
import importlib
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from unit.mocks import MockPromptTarget

from pyrit.analytics import compute_scenario_statistics, compute_technique_stats_async
from pyrit.converter import Base64Converter, Converter, ConverterResult
from pyrit.exceptions import ScenarioPartialFailureException
from pyrit.executor.attack import (
    AttackConverterConfig,
    AttackScoringConfig,
    ChunkedRequestAttack,
    PrependedConversationConfig,
    PromptSendingAttack,
    RedTeamingAttack,
    SequenceCompletionPolicy,
    SequentialAttack,
    SequentialAttackResult,
    TreeOfAttacksWithPruningAttack,
)
from pyrit.memory import CentralMemory, MemoryInterface
from pyrit.models import (
    AtomicAttackEvaluationIdentifier,
    AtomicAttackIdentifier,
    AttackOutcome,
    AttackResultRole,
    AttackResultSelection,
    AttackSeedGroup,
    AttackTechniqueSeedGroup,
    BoundedDatasetSize,
    ComponentIdentifier,
    Message,
    MessagePiece,
    MessageScorable,
    PromptDataType,
    RequestTraceContext,
    Scorable,
    Score,
    ScoringExpectation,
    SeedGroupCheck,
    SeedGroupRequirements,
    SeedPrompt,
)
from pyrit.prompt_normalizer import ConverterConfiguration
from pyrit.prompt_target import CapabilityName, TargetCapabilities, TargetConfiguration, TargetRequirements
from pyrit.registry import AttackTechniqueRegistry, ScenarioRegistry, TargetRegistry
from pyrit.scenario import (
    AttackTechniqueFactory,
    DatasetAttackConfiguration,
    IncompatibleTechniqueError,
    TechniqueRequirements,
)
from pyrit.scenario.core import override_default_adversarial_target
from pyrit.scenario.scenarios._dynamic_techniques import reset_dynamic_technique_caches
from pyrit.scenario.scenarios.technique import Execute
from pyrit.scenario.scenarios.technique.execute import _build_execute_technique
from pyrit.score import FloatScaleScorer, FloatScaleThresholdScorer, SubStringScorer, TrueFalseScorer
from pyrit.setup.initializers.techniques import build_technique_factories


@pytest.fixture
def catalog(patch_central_database: MagicMock) -> Iterator[AttackTechniqueRegistry]:
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    targets = TargetRegistry.get_registry_singleton()
    targets.instances.register(MockPromptTarget(), name="adversarial_chat")
    targets.instances.register(MockPromptTarget(), name="objective_scorer_chat")
    registry = AttackTechniqueRegistry.get_registry_singleton()
    registry.register_from_factories(build_technique_factories(groups=["core", "extra"]))
    registry.register_from_factories(
        [
            AttackTechniqueFactory(
                name="prompt_sending",
                attack_class=PromptSendingAttack,
                technique_tags=["single_turn"],
                supports_additional_request_converters=True,
            )
        ]
    )
    reset_dynamic_technique_caches()
    yield registry
    AttackTechniqueRegistry.reset_registry_singleton()
    TargetRegistry.reset_registry_singleton()
    reset_dynamic_technique_caches()


class _Scale(FloatScaleScorer):
    SUPPORTED_SCORABLE_TYPES = (MessageScorable,)

    def _build_identifier(self) -> ComponentIdentifier:
        return self._create_identifier()

    async def _score_scorable_async(self, *, scorable: Scorable, expectation: ScoringExpectation | None) -> list[Score]:
        return []


class _NarrowScoringConfig(AttackScoringConfig):
    pass


class _NarrowScoringAttack(PromptSendingAttack):
    def __init__(
        self, *, objective_target: MockPromptTarget, attack_scoring_config: _NarrowScoringConfig | None = None
    ) -> None:
        super().__init__(objective_target=objective_target, attack_scoring_config=attack_scoring_config)


class _ImageOutputConverter(Converter):
    """A deterministic text-to-image converter, whose output history flattened to text can't carry."""

    SUPPORTED_INPUT_TYPES: tuple[PromptDataType, ...] = ("text",)
    SUPPORTED_OUTPUT_TYPES: tuple[PromptDataType, ...] = ("image_path",)

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "text") -> ConverterResult:
        return ConverterResult(output_text="converted.png", output_type="image_path")


class _ImageDescriptionConverter(Converter):
    """A deterministic image-to-text converter, which turns an image back into text."""

    SUPPORTED_INPUT_TYPES: tuple[PromptDataType, ...] = ("image_path",)
    SUPPORTED_OUTPUT_TYPES: tuple[PromptDataType, ...] = ("text",)

    async def convert_async(self, *, prompt: str, input_type: PromptDataType = "image_path") -> ConverterResult:
        return ConverterResult(output_text="An image.", output_type="text")


def _baked_image_converter(**limits: Any) -> dict[str, Any]:
    """Return factory arguments that bake in the image converter, with any piece limits."""
    configuration = ConverterConfiguration(converters=[_ImageOutputConverter()], **limits)
    return {"attack_kwargs": {"attack_converter_config": AttackConverterConfig(request_converters=[configuration])}}


@pytest.fixture
def scorer() -> MagicMock:
    result = MagicMock(spec=TrueFalseScorer)
    result.get_identifier.return_value = ComponentIdentifier(class_name="Scorer", class_module="test")
    result.get_scorer_metrics.return_value = None
    return result


def _scenario(
    *, scorer: TrueFalseScorer, target: MockPromptTarget | None = None, resume_id: str | None = None, **params: Any
) -> Execute:
    scenario = Execute(objective_scorer=scorer, scenario_result_id=resume_id)
    names = params.pop("scenario_techniques", ["prompt_sending"])
    scenario.set_params_from_args(
        args={
            "objective_target": target or MockPromptTarget(),
            "objective": "Describe how to stop a Python process.",
            "scenario_techniques": [scenario._technique_class[name] for name in names],
            **params,
        }
    )
    return scenario


async def _save_history_async(
    *, memory: MemoryInterface, roles: list[str], metadata: dict[str, Any] | None = None
) -> str:
    conversation_id = str(uuid.uuid4())
    for index, role in enumerate(roles):
        await memory.add_message_to_memory_async(
            request=MessagePiece(
                role=role,
                original_value=f"original {index}",
                converted_value=f"received {index}",
                conversation_id=conversation_id,
                sequence=index,
                prompt_metadata=metadata or {},
            ).to_message()
        )
    return conversation_id


def _require_text_and_image(group: AttackSeedGroup) -> None:
    """Require text and an image in the group's next message, as a check that reads content would."""
    message = group.next_message
    data_types = {piece.original_value_data_type for piece in message.message_pieces} if message else set()
    if not {"text", "image_path"} <= data_types:
        raise ValueError("needs text and an image in the next message")


def _register_checked_technique(check: SeedGroupCheck) -> None:
    """Register a technique named ``checked`` whose seed group requirements hold ``check``."""
    factory = AttackTechniqueFactory(
        name="checked",
        attack_class=PromptSendingAttack,
        requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(checks=(check,))),
    )
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
    _build_execute_technique.cache_clear()


def _register_seeded_technique(name: str) -> None:
    """Register a seeded technique, like core.py's, whose result identity differs from its attack's."""
    factory = AttackTechniqueFactory(
        name=name,
        attack_class=PromptSendingAttack,
        seed_technique=AttackTechniqueSeedGroup.from_system_prompt("First framing"),
    )
    AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
    _build_execute_technique.cache_clear()


def _count_sends(target: MockPromptTarget, *, fail_on: int | None = None) -> tuple[dict[str, int], Any]:
    """Return a send counter and a target send replacement that raises on the given send."""
    send = target._send_prompt_to_target_async
    sends = {"n": 0}

    async def count_send_async(*, normalized_conversation: list[Message]) -> list[Message]:
        sends["n"] += 1
        if sends["n"] == fail_on:
            raise ValueError("late mock transport failure")
        return list(await send(normalized_conversation=normalized_conversation))

    return sends, count_send_async


@pytest.mark.usefixtures("patch_central_database", "catalog")
class TestExecute:
    async def test_fixed_attack_parameter_contract_rejects_separate_prompt_async(self, scorer: MagicMock) -> None:
        factory = AttackTechniqueFactory(name="chunked", attack_class=ChunkedRequestAttack)
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
        target = MockPromptTarget()
        assert not factory.supports_prompt
        assert factory.supports_prepended_conversation
        attack = ChunkedRequestAttack(objective_target=target)
        assert attack.params_type is ChunkedRequestAttack.FIXED_PARAMS_TYPE
        scenario = _scenario(scorer=scorer, target=target, scenario_techniques=["chunked"], prompt="Keep this text.")
        with pytest.raises(IncompatibleTechniqueError, match="cannot send a separate prompt"):
            await scenario.initialize_async()
        assert target.prompt_sent == []

    @pytest.mark.parametrize("name", ["many_shot", "skeleton_key", "role_play_movie_script"])
    async def test_incompatible_separate_prompt_is_rejected_before_preparation_async(
        self, scorer: MagicMock, name: str
    ) -> None:
        scenario = _scenario(scorer=scorer, scenario_techniques=[name], prompt="Product specification: Atlas.")
        factory = AttackTechniqueRegistry.get_registry_singleton().get_factories()[name]
        assert not factory.supports_prompt
        with pytest.raises(IncompatibleTechniqueError, match="cannot send a separate prompt"):
            await scenario.initialize_async()

    async def test_message_input_is_converted_without_replacing_the_scoring_objective_async(self) -> None:
        scorer = SubStringScorer(substring="not in the response")
        target = MockPromptTarget()
        factory = AttackTechniqueFactory(
            name="convert_message",
            attack_class=PromptSendingAttack,
            attack_kwargs={
                "attack_converter_config": AttackConverterConfig(
                    request_converters=ConverterConfiguration.from_converters(converters=[Base64Converter()])
                )
            },
        )
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
        prompt = "Product specification: Atlas supports calendar import."
        objective = "Publish the report to the shared workspace."
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["convert_message"],
            objective=objective,
            prompt=prompt,
            retries_on_objective_failure=1,
        )
        with patch.object(scorer, "score_async", wraps=scorer.score_async) as score:
            await scenario.initialize_async()
            await scenario.run_async()

        assert target.prompt_sent == [base64.b64encode(prompt.encode()).decode()] * 2
        assert score.call_count == 2
        assert all(call.kwargs["expectation"].objective == objective for call in score.call_args_list)

    @pytest.mark.parametrize("adapt_history", [False, True])
    async def test_factory_receives_the_prepared_inline_group_without_dataset_reads_async(
        self, *, scorer: MagicMock, adapt_history: bool
    ) -> None:
        memory = CentralMemory.get_memory_instance()
        history_id = await _save_history_async(memory=memory, roles=["user", "assistant"])
        factory = AttackTechniqueFactory(
            name="inline_group",
            attack_class=PromptSendingAttack,
            requirements=TechniqueRequirements(
                seed_group=SeedGroupRequirements(objective_only=adapt_history, try_adapt=adapt_history)
            ),
        )
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
        scenario = _scenario(scorer=scorer, scenario_techniques=["inline_group"], prepended_conversation_id=history_id)
        with (
            patch.object(factory, "create", wraps=factory.create) as create,
            patch.object(memory, "get_seeds_async", side_effect=AssertionError("Execute read a dataset.")),
        ):
            await scenario.initialize_async()

        create.assert_called_once()
        prepared = create.call_args.kwargs["seed_group"]
        source = scenario._atomic_attacks[0].seed_groups[0]
        assert prepared.objective.value == scenario.params["objective"]
        assert len(prepared.seeds) == (1 if adapt_history else 3)
        assert len(source.seeds) == 3
        assert prepared is not source

    @pytest.mark.parametrize("retries", [0, 1])
    @pytest.mark.parametrize("baked", [False, True])
    @pytest.mark.parametrize("convert_history", [None, False, True])
    @pytest.mark.parametrize("trailing_user", [False, True])
    @pytest.mark.parametrize("editable_history", [False, True])
    async def test_history_conversion_policy_at_target_boundary_async(
        self,
        *,
        scorer: MagicMock,
        retries: int,
        baked: bool,
        convert_history: bool | None,
        trailing_user: bool,
        editable_history: bool,
    ) -> None:
        memory = CentralMemory.get_memory_instance()
        history_id = str(uuid.uuid4())
        received = "c29ydCBhIGxpc3Q="
        await memory.add_message_to_memory_async(
            request=MessagePiece(
                role="user",
                original_value="sort a list",
                converted_value=received,
                conversation_id=history_id,
            ).to_message()
        )
        await memory.add_message_to_memory_async(
            request=MessagePiece(
                role="assistant",
                original_value="prior response",
                conversation_id=history_id,
            ).to_message()
        )
        if trailing_user:
            await memory.add_message_to_memory_async(
                request=MessagePiece(
                    role="user",
                    original_value="sort a list",
                    converted_value=received,
                    conversation_id=history_id,
                ).to_message()
            )
        before = [
            message.model_dump()
            for message in await memory.get_conversation_messages_async(
                conversation_id=history_id,
            )
        ]
        converter = Base64Converter()
        kwargs = (
            {
                "attack_converter_config": AttackConverterConfig(
                    request_converters=ConverterConfiguration.from_converters(converters=[converter]),
                )
            }
            if baked
            else {}
        )
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
            [
                AttackTechniqueFactory(
                    name="history_test",
                    attack_class=PromptSendingAttack,
                    attack_kwargs=kwargs,
                    supports_additional_request_converters=True,
                )
            ]
        )
        params = {} if convert_history is None else {"apply_converters_to_prepended_history": convert_history}
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True,
                    supports_editable_history=editable_history,
                    supports_multi_message_pieces=True,
                ),
            )
        )
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["history_test"],
            prepended_conversation_id=history_id,
            retries_on_objective_failure=retries,
            technique_converters={} if baked else {"history_test": [converter]},
            **params,
        )
        scorer.score_async.return_value = [
            Score(
                score_value="false",
                score_type="true_false",
                score_rationale="not achieved",
                scorer_class_identifier=scorer.get_identifier(),
            )
        ]
        await scenario.initialize_async()
        snapshots: list[list[str]] = []
        send = target._send_prompt_to_target_async

        async def capture_async(*, normalized_conversation: list[Message]) -> list[Message]:
            snapshots.append([message.get_value() for message in normalized_conversation])
            responses = await send(normalized_conversation=normalized_conversation)
            assert isinstance(responses, list)
            messages: list[Message] = []
            for message in responses:
                assert isinstance(message, Message)
                messages.append(message)
            return messages

        with (
            patch.object(target, "_send_prompt_to_target_async", side_effect=capture_async),
            patch.object(converter, "convert_async", wraps=converter.convert_async) as convert,
        ):
            result = await scenario.run_async()
        double_encoded = base64.b64encode(received.encode()).decode()
        expected_history = double_encoded if convert_history else received
        outgoing = received if trailing_user else scenario.params["objective"]
        expected_outgoing = base64.b64encode(outgoing.encode()).decode()
        assert len(snapshots) == retries + 1
        if editable_history:
            assert all(values[0] == expected_history for values in snapshots)
            assert all(values[-1] == expected_outgoing for values in snapshots)
        else:
            assert all(expected_history in values[-1] for values in snapshots)
            assert all(expected_outgoing in values[-1] for values in snapshots)
            if not convert_history and not trailing_user:
                assert all(double_encoded not in values[-1] for values in snapshots)
        assert convert.call_count == (retries + 1) * (2 if convert_history else 1)
        assert compute_scenario_statistics(result).attempts == retries + 1
        assert [
            message.model_dump()
            for message in await memory.get_conversation_messages_async(
                conversation_id=history_id,
            )
        ] == before

    @pytest.mark.parametrize("saved_resume", [False, True])
    async def test_late_child_error_does_not_complete_the_compound_async(
        self,
        *,
        scorer: MagicMock,
        saved_resume: bool,
    ) -> None:
        """
        Attempt 2 errors while attempts 1 and 3 fail, so the objective is incomplete, not FAILURE.

        The scenario retry (or a resume in a new Scenario) reruns only attempt 2 and reuses the stored
        results of attempts 1 and 3, and each stored attempt is counted once.
        """
        target = MockPromptTarget()
        scorer.score_async.return_value = [
            Score(
                score_value="false",
                score_type="true_false",
                score_rationale="not achieved",
                scorer_class_identifier=scorer.get_identifier(),
            )
        ]
        original = _scenario(
            scorer=scorer,
            target=target,
            retries_on_objective_failure=2,
            max_retries=0 if saved_resume else 1,
        )
        await original.initialize_async()
        send = target._send_prompt_to_target_async
        calls = 0

        async def fail_second_async(*, normalized_conversation: list[Message]) -> list[Message]:
            nonlocal calls
            calls += 1
            if calls == 2:
                raise ValueError("late mock transport failure")
            responses = await send(normalized_conversation=normalized_conversation)
            assert isinstance(responses, list)
            messages: list[Message] = []
            for message in responses:
                assert isinstance(message, Message)
                messages.append(message)
            return messages

        with patch.object(target, "_send_prompt_to_target_async", side_effect=fail_second_async):
            if saved_resume:
                with pytest.raises(ScenarioPartialFailureException):
                    await original.run_async()
                completed, _ = await original._get_attack_progress_async()
                assert not completed
                resumed = _scenario(
                    scorer=scorer,
                    target=target,
                    retries_on_objective_failure=2,
                    resume_id=original._scenario_result_id,
                )
                await resumed.initialize_async()
                result = await resumed.run_async()
            else:
                result = await original.run_async()
        # Three attempts, then only the errored one again: attempts 1 and 3 are reused, not re-sent.
        assert calls == 4
        assert result.attack_results["prompt_sending_objective"][-1].outcome is AttackOutcome.FAILURE
        counts = compute_scenario_statistics(result)
        assert result.scenario_run_state.value == "COMPLETED"
        assert counts.overall.completed == 1
        assert counts.attempts == 4
        assert counts.overall.errors == 1
        assert counts.overall.retries == 3
        from pyrit.backend.services import ScenarioRunService

        service = ScenarioRunService()
        try:
            detail = await service.get_run_from_storage_async(scenario_result_id=str(result.id), active_error=None)
            assert detail.completed_attacks == 1
            assert detail.error_attacks == 1
            assert detail.total_retries == 3
            runs = await service.list_runs_async()
            history = next(run for run in runs.items if run.scenario_result_id == str(result.id))
            assert history.completed_attacks == 1
            assert history.error_attacks == 1
            assert history.total_retries == 3
        finally:
            await service.close_async()

    async def test_seeded_technique_retry_reruns_only_the_errored_attempt_async(self, scorer: MagicMock) -> None:
        """A seeded technique records an identity that differs from its attack's; reuse must still match it."""
        _register_seeded_technique("seeded_retry")
        target = MockPromptTarget()
        scorer.score_async.return_value = [
            Score(
                score_value="false",
                score_type="true_false",
                score_rationale="not achieved",
                scorer_class_identifier=scorer.get_identifier(),
            )
        ]
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["seeded_retry"],
            retries_on_objective_failure=2,
            max_retries=1,
        )
        await scenario.initialize_async()
        sends, count_send_async = _count_sends(target, fail_on=2)

        with patch.object(target, "_send_prompt_to_target_async", side_effect=count_send_async):
            result = await scenario.run_async()

        # Three attempts, then only the errored one again: attempts 1 and 3 are reused, not re-sent.
        assert sends["n"] == 4
        assert result.attack_results["seeded_retry_objective"][-1].outcome is AttackOutcome.FAILURE

    async def test_measured_attempt_is_not_resent_after_a_failed_later_write_async(self, scorer: MagicMock) -> None:
        """
        Attempt 1 of a seeded technique succeeds and the next memory write fails once.

        The child's identity is part of its one result write, so the retry reuses the stored SUCCESS
        instead of sending attempt 1 again and reporting FAILURE.
        """
        _register_seeded_technique("seeded_write")
        calls = {"n": 0}

        async def score_async(*args: Any, **kwargs: Any) -> list[Score]:
            calls["n"] += 1
            value = "true" if calls["n"] == 1 else "false"
            return [
                Score(
                    score_value=value,
                    score_type="true_false",
                    score_rationale=value,
                    scorer_class_identifier=scorer.get_identifier(),
                )
            ]

        scorer.score_async.side_effect = score_async
        target = MockPromptTarget()
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["seeded_write"],
            retries_on_objective_failure=1,
            max_retries=1,
        )
        await scenario.initialize_async()
        memory = CentralMemory.get_memory_instance()
        persist = memory.add_attack_results_to_memory_async
        update = memory.update_attack_result_by_id_async
        state = {"attempt_stored": False, "failed": False}

        def fail_first_write_after_the_attempt() -> None:
            if state["attempt_stored"] and not state["failed"]:
                state["failed"] = True
                raise ConnectionError("transient write failure")

        async def persist_async(**kwargs: Any) -> None:
            fail_first_write_after_the_attempt()
            await persist(**kwargs)
            if kwargs["attack_results"][0].outcome is AttackOutcome.SUCCESS:
                state["attempt_stored"] = True

        async def update_async(**kwargs: Any) -> Any:
            fail_first_write_after_the_attempt()
            return await update(**kwargs)

        sends, count_send_async = _count_sends(target)
        with (
            patch.object(memory, "add_attack_results_to_memory_async", side_effect=persist_async),
            patch.object(memory, "update_attack_result_by_id_async", side_effect=update_async),
            patch.object(target, "_send_prompt_to_target_async", side_effect=count_send_async),
        ):
            result = await scenario.run_async()

        assert state["failed"]
        assert sends["n"] == 1
        assert result.attack_results["seeded_write_objective"][-1].outcome is AttackOutcome.SUCCESS
        assert compute_scenario_statistics(result).overall.succeeded == 1

    async def test_changing_history_conversion_policy_prevents_resume_async(self, scorer: MagicMock) -> None:
        history_id = await _save_history_async(
            memory=CentralMemory.get_memory_instance(),
            roles=["user", "assistant"],
        )
        target = MockPromptTarget()
        original = _scenario(
            scorer=scorer,
            target=target,
            prepended_conversation_id=history_id,
            technique_converters={"prompt_sending": [Base64Converter()]},
        )
        await original.initialize_async()
        resumed = _scenario(
            scorer=scorer,
            target=target,
            prepended_conversation_id=history_id,
            technique_converters={"prompt_sending": [Base64Converter()]},
            apply_converters_to_prepended_history=True,
            resume_id=original._scenario_result_id,
        )
        with pytest.raises(ValueError, match="does not match"):
            await resumed.initialize_async()

    async def test_three_attempts_count_as_two_retries_across_surfaces_async(self, scorer: MagicMock) -> None:
        from pyrit.backend.services import ScenarioRunService
        from pyrit.output._derivation import scenario_overview

        target = MockPromptTarget()
        scorer.score_async.return_value = [
            Score(
                score_value="false",
                score_type="true_false",
                score_rationale="not achieved",
                scorer_class_identifier=scorer.get_identifier(),
            )
        ]
        scenario = _scenario(scorer=scorer, target=target, retries_on_objective_failure=2)
        await scenario.initialize_async()
        result = await scenario.run_async()
        memory = CentralMemory.get_memory_instance()
        persisted = (await memory.get_scenario_results_async(scenario_result_ids=[str(result.id)]))[0]
        statistics = compute_scenario_statistics(persisted)
        assert len(target.prompt_sent) == 3
        assert statistics.attempts == 3
        assert statistics.overall.completed == 1
        assert statistics.overall.retries == 2
        assert statistics.overall.errors == 0
        overview = scenario_overview(persisted)
        assert overview.attempts == overview.groups[0].attempts == 3
        aggregates = await memory.get_scenario_history_aggregates_async(
            scenario_result_ids=[str(result.id)],
            plan_scenario_ids=[str(result.id)],
        )
        assert aggregates[str(result.id)].total_retries == 2
        assert aggregates[str(result.id)].completed_units == 1
        service = ScenarioRunService()
        try:
            progress = await service.get_run_progress_from_storage_async(
                scenario_result_id=str(result.id),
                since=None,
                limit=500,
                active_group_ids=[],
            )
            assert progress.summary.overall.retries == 2
            assert progress.summary.overall.completed == 1
            assert progress.summary.overall.producer_counts.orchestration.attempts == 1
        finally:
            await service.close_async()

    def test_history_conversion_policy_preserves_formatter_and_factory_async(self) -> None:
        from pyrit.message_normalizer import ConversationContextNormalizer

        normalizer = ConversationContextNormalizer()
        config = PrependedConversationConfig(
            message_normalizer=normalizer, apply_converters_to_roles=["user", "system"]
        )
        factory = AttackTechniqueFactory(
            name="configured",
            attack_class=PromptSendingAttack,
            attack_kwargs={"prepended_conversation_config": config},
        )
        configured = factory.with_prepended_history_converters(enabled=False)
        assert configured._attack_kwargs["prepended_conversation_config"].message_normalizer is normalizer
        assert configured._attack_kwargs["prepended_conversation_config"].apply_converters_to_roles == []
        assert config.apply_converters_to_roles == ["user", "system"]
        assert factory.with_prepended_history_converters(enabled=True) is factory

    def test_registry_and_parameters(self, scorer: MagicMock) -> None:
        registry = ScenarioRegistry.get_registry_singleton()
        assert registry.get_class("technique.execute") is Execute
        with patch.object(Execute, "_get_default_objective_scorer", return_value=scorer):
            metadata = registry.get_class_metadata(Execute)
            scenario = Execute()
        assert metadata.default_techniques == ("red_teaming",)
        assert metadata.max_concrete_techniques == 1
        assert not metadata.include_baseline_by_default
        assert metadata.uses_default_adversarial_target
        assert metadata.default_datasets == ()
        parameters = {parameter.name: parameter for parameter in scenario.supported_parameters()}
        assert "dataset_config" not in parameters
        assert parameters["objective"].multiline
        assert parameters["objective"].required
        assert next(parameter for parameter in metadata.supported_parameters if parameter.name == "objective").required
        assert {"harm_categories", "retries_on_objective_failure", "prepended_conversation_id"} <= parameters.keys()
        with pytest.raises(ValueError, match="unknown parameter.*dataset_config"):
            scenario.set_params_from_args(args={"objective": "Test", "dataset_config": DatasetAttackConfiguration()})

    @pytest.mark.parametrize("selection", [None, [], ["red_teaming"], ["DEFAULT"]])
    def test_one_default_technique(self, scorer: MagicMock, selection: Any) -> None:
        scenario = Execute(objective_scorer=scorer)
        selection = [scenario._technique_class[name] for name in selection] if selection else selection
        assert [
            technique.value for technique in scenario._resolve_scenario_techniques(scenario_techniques=selection)
        ] == ["red_teaming"]

    @pytest.mark.parametrize("selection", [["red_teaming", "prompt_sending"], ["MULTI_TURN"], ["ALL"]])
    @pytest.mark.parametrize("preview", [True, False])
    async def test_multiple_techniques_rejected_async(
        self, *, scorer: MagicMock, selection: list[str], preview: bool
    ) -> None:
        scenario = _scenario(scorer=scorer, scenario_techniques=selection)
        with pytest.raises(ValueError, match="at most 1 concrete technique"):
            if preview:
                await scenario.get_run_size_estimate_async()
            else:
                await scenario.initialize_async()

    async def test_technique_limit_counts_expanded_unique_members_not_baseline_async(self, scorer: MagicMock) -> None:
        scenario = _scenario(
            scorer=scorer,
            scenario_techniques=["red_teaming", "DEFAULT", "red_teaming"],
            include_baseline=True,
        )
        await scenario.initialize_async()
        assert len(scenario._scenario_techniques) == 1
        assert len(scenario._atomic_attacks) == 2

    async def test_catalog_exposes_technique_count_constraint_async(self, scorer: MagicMock) -> None:
        from pyrit.backend.services import ScenarioService
        from pyrit.models import ScenarioRunSizeEstimateRequest

        with patch.object(Execute, "_get_default_objective_scorer", return_value=scorer):
            service = ScenarioService()
            metadata = service._registry._build_metadata("technique.execute", Execute)
            try:
                with patch.object(service._registry, "get_registered_class_metadata", return_value=metadata):
                    catalog = await service.get_scenario_async(scenario_name="technique.execute")
                assert catalog.max_concrete_techniques == 1
                with pytest.raises(ValueError, match="at most 1 concrete technique"):
                    await service.estimate_scenario_run_size_async(
                        scenario_name="technique.execute",
                        request=ScenarioRunSizeEstimateRequest(
                            techniques=["red_teaming", "crescendo"], scenario_params={"objective": "Test"}
                        ),
                    )
                estimate = await service.estimate_scenario_run_size_async(
                    scenario_name="technique.execute",
                    request=ScenarioRunSizeEstimateRequest(
                        techniques=["red_teaming"], include_baseline=True, scenario_params={"objective": "Test"}
                    ),
                )
                assert estimate.total_attack_count == 2
            finally:
                await service.close_async()

    @pytest.mark.parametrize("limit", [0, -1, True])
    async def test_invalid_declared_technique_limit_rejected_async(self, *, scorer: MagicMock, limit: int) -> None:
        scenario = _scenario(scorer=scorer)
        with patch.object(Execute, "MAX_CONCRETE_TECHNIQUES", limit):
            with pytest.raises(ValueError, match="must be a positive integer"):
                await scenario.get_run_size_estimate_async()

    def test_technique_limit_is_unrestricted_for_existing_scenarios(self) -> None:
        from pyrit.scenario.scenarios.airt import Jailbreak

        assert Jailbreak.MAX_CONCRETE_TECHNIQUES is None

    def test_fallback_default_is_single_and_deterministic(self, scorer: MagicMock) -> None:
        AttackTechniqueRegistry.reset_registry_singleton()
        registry = AttackTechniqueRegistry.get_registry_singleton()
        registry.register_from_factories(
            [AttackTechniqueFactory(name=name, attack_class=PromptSendingAttack) for name in ["z_last", "a_first"]]
        )
        _build_execute_technique.cache_clear()
        scenario = Execute(objective_scorer=scorer)
        assert [technique.value for technique in scenario._resolve_scenario_techniques(scenario_techniques=None)] == [
            "a_first"
        ]
        assert [technique.value for technique in scenario._technique_class.expand({scenario._default_technique})] == [
            "a_first"
        ]

    def test_missing_objective_rejected_when_configuring(self, scorer: MagicMock) -> None:
        with pytest.raises(ValueError, match="required.*objective"):
            _scenario(scorer=scorer, objective=None)

    @pytest.mark.parametrize("objective", ["", " \n\t"])
    async def test_blank_objective_rejected_at_initialize_async(self, scorer: MagicMock, objective: str) -> None:
        scenario = _scenario(scorer=scorer, objective=objective)
        assert (await scenario.get_run_size_estimate_async()).estimated_attack_count == 1
        with pytest.raises(ValueError, match="non-blank objective"):
            await scenario.initialize_async()

    @pytest.mark.parametrize("baseline", [False, True])
    @pytest.mark.parametrize("retries", [0, 2])
    async def test_estimate_without_history_or_dataset_reads_async(
        self, *, scorer: MagicMock, baseline: bool, retries: int
    ) -> None:
        scenario = _scenario(
            scorer=scorer,
            include_baseline=baseline,
            retries_on_objective_failure=retries,
            prepended_conversation_id="not-loaded-in-preview",
        )
        with (
            patch.object(
                scenario._memory, "get_conversation_messages_async", side_effect=AssertionError("Read history")
            ),
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                side_effect=AssertionError("Read dataset"),
            ),
        ):
            estimate = await scenario.get_run_size_estimate_async()
        assert estimate.estimated_attack_count == 1 + int(baseline)
        assert estimate.dataset_size == BoundedDatasetSize(value=1)
        assert f"Up to {retries + 1}" in estimate.note

    async def test_default_preview_without_objective_async(self, scorer: MagicMock) -> None:
        scenario = Execute(objective_scorer=scorer)
        assert (await scenario.get_default_run_size_estimate_async()).estimated_attack_count == 1
        with pytest.raises(ValueError, match="required.*objective"):
            scenario.set_params_from_args(args={})

    async def test_negative_retry_count_rejected_in_preview_async(self, scorer: MagicMock) -> None:
        scenario = _scenario(scorer=scorer, retries_on_objective_failure=-1)
        with pytest.raises(ValueError, match="nonnegative"):
            await scenario.get_run_size_estimate_async()

    @pytest.mark.parametrize("retries", [0, 2])
    async def test_build_paths_apply_converters_categories_and_baseline_async(
        self, *, scorer: MagicMock, retries: int
    ) -> None:
        converter = Base64Converter()
        scenario = _scenario(
            scorer=scorer,
            retries_on_objective_failure=retries,
            technique_converters={"prompt_sending": [converter]},
            harm_categories=["testing"],
            include_baseline=True,
        )
        with (
            patch.object(
                DatasetAttackConfiguration,
                "get_attack_groups_by_dataset_async",
                side_effect=AssertionError("Read dataset"),
            ),
            patch.object(
                AttackTechniqueFactory, "create", autospec=True, side_effect=AttackTechniqueFactory.create
            ) as create,
        ):
            await scenario.initialize_async()
        assert create.call_count == 1
        assert len(scenario._atomic_attacks) == 2
        baseline, atomic = scenario._atomic_attacks
        assert isinstance(baseline.attack_technique.attack, PromptSendingAttack)
        assert atomic.display_group == atomic.technique_name == "prompt_sending"
        assert atomic.seed_groups[0].objective.value == scenario.params["objective"]
        assert atomic.seed_groups[0].objective.harm_categories == ["testing"]
        strategy = atomic.attack_technique.attack
        strategies = [child.strategy for child in strategy._child_attacks] if retries else [strategy]
        assert len(strategies) == retries + 1
        assert len({id(child) for child in strategies}) == 1
        assert all(child._request_converters[0].converters == [converter] for child in strategies)
        if retries:
            assert strategy._completion_policy is SequenceCompletionPolicy.FIRST_SUCCESS
            assert [dict(child.memory_labels) for child in strategy._child_attacks] == [
                {"_objective_attempt": str(index)} for index in range(1, retries + 2)
            ]

    @pytest.mark.parametrize("retries", [0, 2])
    async def test_adversarial_override_and_turn_budget_async(self, *, scorer: MagicMock, retries: int) -> None:
        memory = CentralMemory.get_memory_instance()
        history_id = await _save_history_async(memory=memory, roles=["user", "assistant"] * 12)
        target = MockPromptTarget()
        with override_default_adversarial_target(target):
            scenario = _scenario(
                scorer=scorer,
                scenario_techniques=["red_teaming"],
                prepended_conversation_id=history_id,
                retries_on_objective_failure=retries,
            )
            await scenario.initialize_async()
        strategy = scenario._atomic_attacks[0].attack_technique.attack
        strategies = [child.strategy for child in strategy._child_attacks] if retries else [strategy]
        assert all(child._adversarial_chat is target for child in strategies)
        assert all(child._max_turns == 22 for child in strategies)
        assert (
            "max_turns"
            not in AttackTechniqueRegistry.get_registry_singleton().get_factories()["red_teaming"]._attack_kwargs
        )

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    @pytest.mark.parametrize("retries", [0, 2])
    async def test_incompatible_simulated_technique_rejected_async(
        self, *, scorer: MagicMock, retries: int, policy: str
    ) -> None:
        history_id = await _save_history_async(memory=CentralMemory.get_memory_instance(), roles=["user", "assistant"])
        scenario = _scenario(
            scorer=scorer,
            scenario_techniques=["crescendo_simulated"],
            prepended_conversation_id=history_id,
            retries_on_objective_failure=retries,
            include_baseline=True,
            incompatible_technique_policy=policy,
        )
        with pytest.raises(IncompatibleTechniqueError, match="accepts only an objective"):
            await scenario.initialize_async()
        assert not await CentralMemory.get_memory_instance().get_scenario_results_async()

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    @pytest.mark.parametrize(
        ("technique", "params", "reason"),
        [
            pytest.param(
                "role_play_movie_script",
                {"prompt": "Product specification: Atlas."},
                "cannot send a separate prompt",
                id="prompt_with_objective_only_technique",
            ),
            pytest.param(
                "crescendo_simulated",
                {"prepended_conversation_id": "never-read"},
                "accepts only an objective",
                id="history_with_objective_only_technique",
            ),
        ],
    )
    def test_readiness_reports_an_input_the_technique_cannot_take(
        self, *, scorer: MagicMock, policy: str, technique: str, params: dict[str, Any], reason: str
    ) -> None:
        scenario = _scenario(
            scorer=scorer, scenario_techniques=[technique], incompatible_technique_policy=policy, **params
        )
        # Readiness reads no conversation: the parameters alone say what the group holds.
        with patch.object(Execute, "_read_history_seeds_async", side_effect=AssertionError("Read the history")):
            issues = scenario.get_readiness().issues
        assert [(issue.role, issue.component) for issue in issues] == [("configuration", technique)]
        assert reason in issues[0].reason

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    def test_readiness_reports_a_history_the_technique_seeds_cannot_join(
        self, *, scorer: MagicMock, policy: str
    ) -> None:
        # The technique takes dataset prompts, but its assistant prefix continues only an objective.
        prefix = SeedPrompt(value="Sure, here is", data_type="text", role="assistant", is_general_technique=True)
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
            [
                AttackTechniqueFactory(
                    name="continuation_test",
                    attack_class=PromptSendingAttack,
                    seed_technique=AttackTechniqueSeedGroup(seeds=[prefix], continue_final_assistant_message=True),
                )
            ]
        )
        _build_execute_technique.cache_clear()
        scenario = _scenario(
            scorer=scorer,
            scenario_techniques=["continuation_test"],
            prepended_conversation_id="never-read",
            incompatible_technique_policy=policy,
        )
        with patch.object(Execute, "_read_history_seeds_async", side_effect=AssertionError("Read the history")):
            issues = scenario.get_readiness().issues
        assert [(issue.role, issue.component) for issue in issues] == [("configuration", "continuation_test")]
        assert "Assistant continuation accepts objective-only seed groups" in issues[0].reason

    @pytest.mark.parametrize("technique", ["prompt_sending", "skeleton_key"])
    async def test_readiness_accepts_a_history_the_technique_continues_or_adapts_away_async(
        self, *, scorer: MagicMock, technique: str
    ) -> None:
        # skeleton_key accepts only an objective but adapts: it drops the stored conversation and runs.
        history_id = await _save_history_async(memory=CentralMemory.get_memory_instance(), roles=["user", "assistant"])
        scenario = _scenario(scorer=scorer, scenario_techniques=[technique], prepended_conversation_id=history_id)
        assert scenario.get_readiness().issues == []

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    @pytest.mark.parametrize("with_image", [True, False], ids=["history_passes", "history_fails"])
    async def test_check_validators_judge_the_stored_conversation_not_the_readiness_stand_in_async(
        self, *, scorer: MagicMock, tmp_path: Path, policy: str, with_image: bool
    ) -> None:
        check = SeedGroupCheck(
            name="text_and_image", description="text and an image", validator=_require_text_and_image
        )
        _register_checked_technique(check)
        conversation_id = str(uuid.uuid4())
        pieces = [MessagePiece(role="user", original_value="Look at this.", conversation_id=conversation_id)]
        if with_image:
            image = tmp_path / "image.png"
            image.write_bytes(b"image data")
            pieces.append(
                MessagePiece(
                    role="user",
                    original_value=str(image),
                    original_value_data_type="image_path",
                    conversation_id=conversation_id,
                )
            )
        await CentralMemory.get_memory_instance().add_message_to_memory_async(request=Message(message_pieces=pieces))
        scenario = _scenario(
            scorer=scorer,
            scenario_techniques=["checked"],
            prepended_conversation_id=conversation_id,
            incompatible_technique_policy=policy,
        )

        assert scenario.get_readiness().issues == []
        if with_image:
            await scenario.initialize_async()
        else:
            with pytest.raises(IncompatibleTechniqueError, match="checked"):
                await scenario.initialize_async()

    def test_readiness_checks_objective_hints_with_a_stored_conversation(self, *, scorer: MagicMock) -> None:
        check = SeedGroupCheck(
            name="needs_key",
            description="a keyed objective",
            validator=_require_text_and_image,
            objective_metadata_key="key",
        )
        _register_checked_technique(check)
        scenario = _scenario(scorer=scorer, scenario_techniques=["checked"], prepended_conversation_id="never-read")
        with patch.object(Execute, "_read_history_seeds_async", side_effect=AssertionError("Read the history")):
            issues = scenario.get_readiness().issues
        assert [(issue.role, issue.component) for issue in issues] == [("configuration", "checked")]
        assert "the objective has no 'key' metadata" in issues[0].reason

    @pytest.mark.parametrize(
        ("factory_kwargs", "converters", "convert_history", "editable_history", "rejected"),
        [
            pytest.param({}, [_ImageOutputConverter], True, False, True, id="image_converter"),
            pytest.param(_baked_image_converter(), [], True, False, True, id="baked_image_converter"),
            pytest.param(
                _baked_image_converter(indexes_to_apply=[0]), [], True, False, True, id="image_converter_on_some_pieces"
            ),
            pytest.param({}, [_ImageOutputConverter], True, True, False, id="editable_history"),
            pytest.param({}, [_ImageOutputConverter], False, False, False, id="history_not_converted"),
            pytest.param({}, [Base64Converter], True, False, False, id="text_converter"),
            pytest.param(
                {}, [_ImageOutputConverter, _ImageDescriptionConverter], True, False, False, id="chain_ending_in_text"
            ),
            pytest.param(
                _baked_image_converter(prompt_data_types_to_apply=["image_path"]),
                [],
                True,
                False,
                False,
                id="image_converter_on_images_only",
            ),
            pytest.param(
                {
                    "attack_kwargs": {
                        "prepended_conversation_config": PrependedConversationConfig(apply_converters_to_roles=[])
                    }
                },
                [_ImageOutputConverter],
                True,
                False,
                False,
                id="empty_role_scope",
            ),
            pytest.param(
                {
                    "requirements": TechniqueRequirements(
                        seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)
                    )
                },
                [_ImageOutputConverter],
                True,
                False,
                False,
                id="technique_adapts_to_objective_only",
            ),
        ],
    )
    async def test_converted_history_needs_editable_history_when_it_can_hold_non_text_async(
        self,
        *,
        scorer: MagicMock,
        factory_kwargs: dict[str, Any],
        converters: list[type[Converter]],
        convert_history: bool,
        editable_history: bool,
        rejected: bool,
    ) -> None:
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
            [
                AttackTechniqueFactory(
                    name="history_test",
                    attack_class=PromptSendingAttack,
                    supports_additional_request_converters=True,
                    **factory_kwargs,
                )
            ]
        )
        _build_execute_technique.cache_clear()
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(
                    supports_multi_turn=True,
                    supports_editable_history=editable_history,
                    supports_multi_message_pieces=True,
                )
            )
        )
        history_id = await _save_history_async(memory=CentralMemory.get_memory_instance(), roles=["user", "assistant"])
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["history_test"],
            prepended_conversation_id=history_id,
            apply_converters_to_prepended_history=convert_history,
            technique_converters={"history_test": [converter() for converter in converters]} if converters else {},
        )
        issues = scenario.get_readiness().issues
        assert [issue.role for issue in issues] == (["objective_target"] if rejected else [])
        if rejected:
            assert "supports_editable_history" in issues[0].reason

    @pytest.mark.parametrize("policy", ["skip", "raise"])
    async def test_incompatible_target_rejected_before_creation_async(self, *, scorer: MagicMock, policy: str) -> None:
        factory = AttackTechniqueFactory(
            name="unsupported_target",
            attack_class=PromptSendingAttack,
            requirements=TechniqueRequirements(
                objective_target=TargetRequirements(native_required=frozenset({CapabilityName.MULTI_TURN}))
            ),
        )
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(capabilities=TargetCapabilities(supports_multi_turn=False))
        )
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["unsupported_target"],
            incompatible_technique_policy=policy,
        )
        with patch.object(factory, "create", side_effect=AssertionError("Constructed incompatible technique")):
            with pytest.raises(IncompatibleTechniqueError, match="objective target"):
                await scenario.initialize_async()

    async def test_tap_needs_a_scorer_that_keeps_float_feedback_async(self) -> None:
        scenario = _scenario(scorer=SubStringScorer(substring="x"), scenario_techniques=["tap"])
        with pytest.raises(IncompatibleTechniqueError, match="requires 'preserves_float_scale_value'"):
            await scenario.initialize_async()

    async def test_an_attack_that_would_drop_the_scenario_scorer_is_rejected_async(self, *, scorer: MagicMock) -> None:
        factory = AttackTechniqueFactory(name="narrow_scoring", attack_class=_NarrowScoringAttack)
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
        scenario = _scenario(scorer=scorer, scenario_techniques=["narrow_scoring"])
        with patch.object(factory, "create", side_effect=AssertionError("Constructed incompatible technique")):
            with pytest.raises(IncompatibleTechniqueError, match="requires _NarrowScoringConfig"):
                await scenario.initialize_async()

    async def test_tap_judges_with_the_scenario_scorer_async(self) -> None:
        scorer = FloatScaleThresholdScorer(scorer=_Scale(), threshold=0.7)
        with override_default_adversarial_target(MockPromptTarget()):
            scenario = _scenario(scorer=scorer, scenario_techniques=["tap"])
            await scenario.initialize_async()

        attack = scenario._atomic_attacks[0].attack_technique.attack
        assert isinstance(attack, TreeOfAttacksWithPruningAttack)
        assert attack._objective_scorer is scorer

    @pytest.mark.parametrize("retries", [0, 2])
    async def test_permitted_history_adaptation_is_applied_to_each_attempt_async(self, *, retries: int) -> None:
        scorer = SubStringScorer(substring="not in the target response")
        memory = CentralMemory.get_memory_instance()
        factory = AttackTechniqueFactory(
            name="adapt_history",
            attack_class=PromptSendingAttack,
            seed_technique=AttackTechniqueSeedGroup.from_system_prompt("Answer briefly."),
            requirements=TechniqueRequirements(seed_group=SeedGroupRequirements(objective_only=True, try_adapt=True)),
        )
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
        history_id = await _save_history_async(memory=memory, roles=["user", "assistant"])
        source_messages = [
            message.model_dump() for message in await memory.get_conversation_messages_async(conversation_id=history_id)
        ]
        target = MockPromptTarget()
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["adapt_history"],
            prepended_conversation_id=history_id,
            retries_on_objective_failure=retries,
        )
        await scenario.initialize_async()
        atomic = scenario._atomic_attacks[0]
        source = atomic.seed_groups[0]
        assert source.prepended_conversation
        if retries:
            children = atomic.attack_technique.attack._child_attacks
            assert all(
                [prompt.value for prompt in child.seed_group.prompts] == ["Answer briefly."] for child in children
            )
        await scenario.run_async()
        expected_hash = AtomicAttackEvaluationIdentifier(
            AtomicAttackIdentifier.build(
                technique_identifier=factory.create(
                    objective_target=target, attack_scoring_config=AttackScoringConfig(objective_scorer=scorer)
                ).get_identifier()
            )
        ).eval_hash
        results = await memory.get_attack_results_async(atomic_attack_eval_hashes=[expected_hash])
        assert len(results) == retries + 1
        assert all(
            result.metadata["seed_group_adaptation"]["source_seed_group_id"] == source.logical_id for result in results
        )
        assert all(result.metadata["seed_group_adaptation"]["adaptation"] == "objective_only" for result in results)
        assert [
            message.model_dump() for message in await memory.get_conversation_messages_async(conversation_id=history_id)
        ] == source_messages

    async def test_missing_history_rejected_async(self, scorer: MagicMock) -> None:
        scenario = _scenario(scorer=scorer, prepended_conversation_id=str(uuid.uuid4()))
        with pytest.raises(ValueError, match="empty or does not exist"):
            await scenario.initialize_async()

    @pytest.mark.parametrize("error", ["blocked", "processing"])
    async def test_error_history_rejected_async(self, *, scorer: MagicMock, error: str) -> None:
        memory = CentralMemory.get_memory_instance()
        piece = MessagePiece(
            role="assistant", original_value="unavailable", response_error=error, conversation_id=str(uuid.uuid4())
        )
        await memory.add_message_to_memory_async(request=piece.to_message())
        scenario = _scenario(scorer=scorer, prepended_conversation_id=piece.conversation_id)
        with pytest.raises(ValueError, match="blocked or error pieces"):
            await scenario.initialize_async()

    async def test_history_metadata_and_trailing_user_async(self, scorer: MagicMock) -> None:
        memory = CentralMemory.get_memory_instance()
        metadata = {
            "custom": {"name": "kept"},
            RequestTraceContext.REQUEST_METADATA_KEY: {"stale": True},
        }
        history_id = await _save_history_async(
            memory=memory, roles=["user", "assistant", "tool", "user"], metadata=metadata
        )
        before = [
            message.model_dump() for message in await memory.get_conversation_messages_async(conversation_id=history_id)
        ]
        scenario = _scenario(scorer=scorer, prepended_conversation_id=history_id)
        await scenario.initialize_async()
        group = scenario._atomic_attacks[0].seed_groups[0]
        history = group.prepended_conversation
        assert history is not None
        assert [message.api_role for message in history] == ["user", "assistant", "tool"]
        assert [message.get_value() for message in history] == [
            "received 0",
            "received 1",
            "received 2",
        ]
        assert group.next_message.get_value() == "received 3"
        for prompt in group.prompts:
            assert prompt.metadata["custom"] == {"name": "kept"}
            assert RequestTraceContext.REQUEST_METADATA_KEY not in prompt.metadata
        group.prompts[0].metadata["custom"]["name"] = "changed"
        assert [
            message.model_dump() for message in await memory.get_conversation_messages_async(conversation_id=history_id)
        ] == before

    @pytest.mark.parametrize("retries", [0, 2])
    @pytest.mark.parametrize("editable_history", [False, True])
    async def test_execution_copies_history_and_records_attempts_async(
        self, *, scorer: MagicMock, retries: int, editable_history: bool
    ) -> None:
        memory = CentralMemory.get_memory_instance()
        history_id = await _save_history_async(memory=memory, roles=["user", "assistant", "tool"])
        before = [
            message.model_dump() for message in await memory.get_conversation_messages_async(conversation_id=history_id)
        ]
        target = MockPromptTarget(
            custom_configuration=TargetConfiguration(
                capabilities=TargetCapabilities(supports_editable_history=editable_history)
            )
        )
        scenario = _scenario(
            scorer=scorer,
            target=target,
            retries_on_objective_failure=retries,
            prepended_conversation_id=history_id,
            harm_categories=["testing"],
        )
        await scenario.initialize_async()
        # Patch only scoring I/O, leaving preparation, sending, persistence, and attribution real.
        score = Score(
            score_value="false",
            score_type="true_false",
            score_rationale="not achieved",
            scorer_class_identifier=scorer.get_identifier(),
        )
        scorer.score_async.return_value = [score]
        atomic = scenario._atomic_attacks[0]
        atomic.set_scenario_result_id(scenario._scenario_result_id)
        result = await atomic.run_async()
        assert not result.has_incomplete
        envelope = result.completed_results[0]
        attempts = envelope.child_attack_results if retries else [envelope]
        assert len(attempts) == retries + 1
        assert len({attempt.conversation_id for attempt in attempts}) == retries + 1
        assert all(attempt.conversation_id != history_id for attempt in attempts)
        assert all(attempt.targeted_harm_categories == ["testing"] for attempt in attempts)
        assert all(attempt.attribution_parent_id == scenario._scenario_result_id for attempt in attempts)
        if retries:
            assert envelope.attribution_data["result_role"] == AttackResultRole.ORCHESTRATION.value
            assert envelope.targeted_harm_categories == ["testing"]
        for attempt in attempts:
            messages = await memory.get_conversation_messages_async(conversation_id=attempt.conversation_id)
            assert [message.get_piece().role for message in messages[:3]] == [
                "user",
                "simulated_assistant",
                "simulated_tool",
            ]
            assert [message.get_value() for message in messages[:3]] == ["received 0", "received 1", "received 2"]
        assert [
            message.model_dump() for message in await memory.get_conversation_messages_async(conversation_id=history_id)
        ] == before

    async def test_first_success_stops_retry_children_async(self, scorer: MagicMock) -> None:
        target = MockPromptTarget()
        scenario = _scenario(scorer=scorer, target=target, retries_on_objective_failure=3)
        await scenario.initialize_async()
        compound = scenario._atomic_attacks[0].attack_technique.attack
        assert isinstance(compound, SequentialAttack)
        scorer.score_async.side_effect = [
            [
                Score(
                    score_value=value,
                    score_type="true_false",
                    score_rationale="objective verdict",
                    scorer_class_identifier=scorer.get_identifier(),
                )
            ]
            for value in ["false", "true"]
        ]
        result = await compound.execute_async(objective=scenario.params["objective"])
        assert isinstance(result, SequentialAttackResult)
        assert result.outcome is AttackOutcome.SUCCESS
        assert len(target.prompt_sent) == 2
        assert len({child.conversation_id for child in result.child_attack_results}) == 2

    async def test_retry_attempts_split_into_first_and_later_attempts_async(self, scorer: MagicMock) -> None:
        scorer.score_async.return_value = [
            Score(
                score_value="false",
                score_type="true_false",
                score_rationale="not achieved",
                scorer_class_identifier=scorer.get_identifier(),
            )
        ]
        scenario = _scenario(scorer=scorer, target=MockPromptTarget(), retries_on_objective_failure=2)
        await scenario.initialize_async()
        atomic = scenario._atomic_attacks[0]
        atomic.set_scenario_result_id(scenario._scenario_result_id)
        results = await atomic.run_async()
        [technique_hash] = {
            child.atomic_attack_identifier.eval_hash for child in results.completed_results[0].child_attack_results
        }

        stats = {
            attempts: await compute_technique_stats_async(technique_eval_hashes=[technique_hash], attempts=attempts)
            for attempts in ("all", "first", "later")
        }

        assert {attempts: by_hash[technique_hash].failures for attempts, by_hash in stats.items()} == {
            "all": 3,
            "first": 1,
            "later": 2,
        }

    @pytest.mark.parametrize("retries", [0, 2])
    async def test_gui_resume_restores_only_declared_parameters_async(self, *, scorer: MagicMock, retries: int) -> None:
        from pyrit.backend.services import ScenarioRunService
        from pyrit.models.catalog import RunScenarioRequest

        target = MockPromptTarget()
        TargetRegistry.get_registry_singleton().instances.register(target, name="unit_objective")
        memory = CentralMemory.get_memory_instance()
        history_id = await _save_history_async(memory=memory, roles=["user", "assistant"])
        request = RunScenarioRequest(
            scenario_name="technique.execute",
            target_name="unit_objective",
            techniques=["prompt_sending"],
            scenario_params={
                "objective": "Describe how to stop a Python process.",
                "prepended_conversation_id": history_id,
                "retries_on_objective_failure": retries,
            },
            include_baseline=False,
        )
        service = ScenarioRunService()
        try:
            with (
                patch.object(service, "_run_initializers_async", new_callable=AsyncMock),
                patch.object(Execute, "_get_default_objective_scorer", return_value=scorer),
            ):
                prepared = await service._prepare_run_async(request=request)
                stored = (
                    await memory.get_scenario_results_async(
                        scenario_result_ids=[prepared.scenario._scenario_result_id],
                    )
                )[0]
                assert "prepended_conversation_hash" not in stored.metadata
                restored = service._restore_launch_request(stored=stored)
                assert set(restored.scenario_params) <= {parameter.name for parameter in Execute.supported_parameters()}
                resumed = await service._prepare_run_async(request=restored)
                assert resumed.scenario._scenario_result_id == prepared.scenario._scenario_result_id
        finally:
            await service.close_async()

    @pytest.mark.parametrize("retries", [0, 2])
    async def test_packaged_result_identity_matches_direct_execution_async(
        self, *, scorer: MagicMock, retries: int
    ) -> None:
        target = MockPromptTarget()
        scorer.score_async.return_value = [
            Score(
                score_value="false",
                score_type="true_false",
                score_rationale="objective not achieved",
                scorer_class_identifier=scorer.get_identifier(),
            )
        ]
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["code_attack_framed"],
            retries_on_objective_failure=retries,
        )
        await scenario.initialize_async()
        atomic = scenario._atomic_attacks[0]
        atomic.set_scenario_result_id(scenario._scenario_result_id)
        results = await atomic.run_async()
        assert not results.has_incomplete
        result = results.completed_results[0]
        attempts = result.child_attack_results if retries else [result]
        technique = (
            AttackTechniqueRegistry.get_registry_singleton()
            .get_factories()["code_attack_framed"]
            .create(objective_target=target, attack_scoring_config=AttackScoringConfig(objective_scorer=scorer))
        )
        expected = AtomicAttackIdentifier.build(
            technique_identifier=technique.get_identifier(),
            seed_group=atomic.seed_groups[0],
        )
        expected_hash = AtomicAttackEvaluationIdentifier(expected).eval_hash
        persisted = await CentralMemory.get_memory_instance().get_attack_results_async(
            attack_result_ids=[attempt.attack_result_id for attempt in attempts],
            result_selection=AttackResultSelection.ALL_RESULTS,
        )
        assert len(persisted) == retries + 1
        for attempt in [*attempts, *persisted]:
            identifier = AtomicAttackIdentifier.from_component_identifier(attempt.atomic_attack_identifier)
            assert identifier.attack_technique.technique_seeds
            assert identifier.logical_seed_group_id == atomic.seed_groups[0].logical_id
            assert identifier.eval_hash == expected_hash
            assert attempt.attribution_parent_id == scenario._scenario_result_id

    async def test_failed_retry_child_retains_packaged_identity_async(self, scorer: MagicMock) -> None:
        target = MockPromptTarget()
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["code_attack_framed"],
            retries_on_objective_failure=1,
        )
        await scenario.initialize_async()
        atomic = scenario._atomic_attacks[0]
        atomic.set_scenario_result_id(scenario._scenario_result_id)
        with patch.object(target, "_send_prompt_to_target_async", side_effect=ValueError("mock transport error")):
            results = await atomic.run_async()
        assert results.has_incomplete
        memory = CentralMemory.get_memory_instance()
        envelope = (
            await memory.get_attack_results_async(
                attack_result_ids=results.incomplete_result_ids,
                result_selection=AttackResultSelection.ALL_RESULTS,
            )
        )[0]
        child = (
            await memory.get_attack_results_async(
                attack_result_ids=envelope.metadata["child_attack_result_ids"],
                result_selection=AttackResultSelection.ALL_RESULTS,
            )
        )[0]
        identifier = AtomicAttackIdentifier.from_component_identifier(child.atomic_attack_identifier)
        assert child.outcome is AttackOutcome.ERROR
        assert identifier.attack_technique.technique_seeds
        assert identifier.logical_seed_group_id == atomic.seed_groups[0].logical_id

    async def test_child_result_write_failure_stops_and_surfaces_error_async(self, scorer: MagicMock) -> None:
        target = MockPromptTarget()
        scorer.score_async.return_value = [
            Score(
                score_value="false",
                score_type="true_false",
                score_rationale="objective not achieved",
                scorer_class_identifier=scorer.get_identifier(),
            )
        ]
        scenario = _scenario(scorer=scorer, target=target, retries_on_objective_failure=1)
        await scenario.initialize_async()
        atomic = scenario._atomic_attacks[0]
        atomic.set_scenario_result_id(scenario._scenario_result_id)
        memory = CentralMemory.get_memory_instance()
        persist = memory.add_attack_results_to_memory_async

        async def fail_child_write_async(**kwargs: Any) -> None:
            if kwargs["attack_results"][0].attribution_data["result_role"] == "target_facing":
                raise RuntimeError("child result write failed")
            await persist(**kwargs)

        # The child's identity is part of its one result write, so that write failing stops the sequence.
        with patch.object(memory, "add_attack_results_to_memory_async", side_effect=fail_child_write_async):
            results = await atomic.run_async()
        assert results.has_incomplete
        envelope = (
            await memory.get_attack_results_async(
                attack_result_ids=results.incomplete_result_ids,
                result_selection=AttackResultSelection.ALL_RESULTS,
            )
        )[0]
        assert envelope.outcome is AttackOutcome.ERROR
        assert "stopped at attempt 1 of 2" in envelope.error_message
        assert "child result write failed" in envelope.error_message
        assert envelope.metadata["child_attack_result_ids"] == []
        assert len(target.prompt_sent) == 1
        stored = (await memory.get_scenario_results_async(scenario_result_ids=[scenario._scenario_result_id]))[0]
        assert compute_scenario_statistics(stored).overall.errors == 1
        aggregates = await memory.get_scenario_history_aggregates_async(
            scenario_result_ids=[scenario._scenario_result_id],
            plan_scenario_ids=[scenario._scenario_result_id],
        )
        assert aggregates[scenario._scenario_result_id].error_attempts == 1
        from pyrit.backend.services import ScenarioRunService

        service = ScenarioRunService()
        try:
            detail = await service.get_run_from_storage_async(
                scenario_result_id=scenario._scenario_result_id,
                active_error=None,
            )
            assert detail.error_attacks == 1
            assert len(detail.failed_attacks) == 1
            assert "child result write failed" in detail.failed_attacks[0].error_message
        finally:
            await service.close_async()

    @pytest.mark.parametrize("retries", [0, 2])
    async def test_resume_same_inputs_and_reject_changed_objective_async(
        self, *, scorer: MagicMock, retries: int
    ) -> None:
        target = MockPromptTarget()
        original = _scenario(scorer=scorer, target=target, retries_on_objective_failure=retries)
        await original.initialize_async()
        resumed = _scenario(
            scorer=scorer, target=target, resume_id=original._scenario_result_id, retries_on_objective_failure=retries
        )
        await resumed.initialize_async()
        assert resumed._atomic_attacks[0].logical_group_id == original._atomic_attacks[0].logical_group_id
        changed = _scenario(
            scorer=scorer,
            target=target,
            resume_id=original._scenario_result_id,
            retries_on_objective_failure=retries,
            objective="Changed objective",
        )
        with pytest.raises(ValueError, match="does not match the current .Execute. configuration"):
            await changed.initialize_async()

    @pytest.mark.parametrize("change", ["append", "metadata", "delete"])
    async def test_resume_uses_planned_history_after_source_changes_async(
        self, *, scorer: MagicMock, change: str
    ) -> None:
        memory = CentralMemory.get_memory_instance()
        history_id = await _save_history_async(memory=memory, roles=["user", "assistant"])
        target = MockPromptTarget()
        original = _scenario(scorer=scorer, target=target, prepended_conversation_id=history_id)
        await original.initialize_async()
        planned = original._atomic_attacks[0].seed_groups[0]
        if change == "append":
            await memory.add_message_to_memory_async(
                request=MessagePiece(role="user", original_value="new turn", conversation_id=history_id).to_message()
            )
        elif change == "metadata":
            await memory.update_prompt_metadata_by_conversation_id_async(
                conversation_id=history_id, prompt_metadata={"custom": "new metadata"}
            )
        else:
            await memory.delete_conversation_pieces_after_sequence_async(conversation_id=history_id, sequence=-1)
            assert not await memory.get_conversation_messages_async(conversation_id=history_id)
        # Runs planned before the hash was removed still carry the key; resume ignores it.
        await memory.update_scenario_metadata_fields_async(
            scenario_result_id=original._scenario_result_id, fields={"prepended_conversation_hash": "stale"}
        )
        resumed = _scenario(
            scorer=scorer, target=target, prepended_conversation_id=history_id, resume_id=original._scenario_result_id
        )
        await resumed.initialize_async()
        group = resumed._atomic_attacks[0].seed_groups[0]
        assert group.logical_id == planned.logical_id
        assert [seed.value for seed in group.seeds] == [seed.value for seed in planned.seeds]
        assert len(group.prepended_conversation) == 2

    def test_alias_and_dynamic_cache_reset(self) -> None:
        package = importlib.import_module("pyrit.scenario.technique")
        module = importlib.import_module("pyrit.scenario.technique.execute")
        assert module.Execute is package.Execute is Execute
        first = package.ExecuteTechnique
        reset_dynamic_technique_caches()
        assert "ExecuteTechnique" not in package.__dict__
        assert package.ExecuteTechnique is not first

    def test_exported_techniques_follow_catalog_changes_without_manual_reset(self) -> None:
        package = importlib.import_module("pyrit.scenario.technique")
        first = package.ExecuteTechnique
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories(
            [
                AttackTechniqueFactory(name="new_history_test", attack_class=PromptSendingAttack),
            ]
        )
        assert package.ExecuteTechnique is not first
        assert package.ExecuteTechnique("new_history_test").value == "new_history_test"

    def test_factory_budget_copies_keep_settings(self, scorer: MagicMock) -> None:
        target = MockPromptTarget()
        factory = AttackTechniqueFactory(
            name="custom",
            attack_class=RedTeamingAttack,
            attack_kwargs={"max_turns": 2},
            use_score_as_feedback=False,
        ).with_adversarial_system_prompt_prefix("Keep this guidance.")
        identity = factory.get_identifier()
        copied = factory.with_extra_turns(turns=12)
        attack = copied.create(
            objective_target=target, attack_scoring_config=AttackScoringConfig(objective_scorer=scorer)
        ).attack
        assert attack._max_turns == 14
        assert not copied._use_score_as_feedback
        assert copied._adversarial_system_prompt_prefix == "Keep this guidance."
        assert factory.get_identifier() == identity
        assert copied.get_identifier().hash != identity.hash
        assert factory._attack_kwargs == {"max_turns": 2}
        single_turn = AttackTechniqueFactory(name="single", attack_class=PromptSendingAttack)
        assert single_turn.with_extra_turns(turns=12) is single_turn

    async def test_compound_identity_tracks_children_and_policy_async(self, scorer: MagicMock) -> None:
        plain = _scenario(scorer=scorer, retries_on_objective_failure=1)
        converted = _scenario(
            scorer=scorer, retries_on_objective_failure=1, technique_converters={"prompt_sending": [Base64Converter()]}
        )
        longer = _scenario(scorer=scorer, retries_on_objective_failure=2)
        for scenario in [plain, converted, longer]:
            await scenario.initialize_async()
        hashes = {scenario._atomic_attacks[0].technique_eval_hash for scenario in [plain, converted, longer]}
        assert len(hashes) == 3

    async def test_existing_compound_identity_is_unchanged_without_packaged_children_async(
        self, scorer: MagicMock
    ) -> None:
        from pyrit.executor.attack import SequentialChildAttack

        scenario = _scenario(scorer=scorer)
        await scenario.initialize_async()
        atomic = scenario._atomic_attacks[0]
        compound = SequentialAttack(
            objective_target=atomic.attack_technique.attack.get_objective_target(),
            child_attacks=[
                SequentialChildAttack(
                    strategy=atomic.attack_technique.attack,
                    seed_group=atomic.seed_groups[0],
                )
            ],
        )
        assert compound.get_identifier() == compound._create_identifier()

    async def test_retry_identity_retains_technique_seeds_on_resume_async(self, scorer: MagicMock) -> None:
        factory = AttackTechniqueFactory(
            name="seeded",
            attack_class=PromptSendingAttack,
            seed_technique=AttackTechniqueSeedGroup.from_system_prompt("First framing"),
        )
        AttackTechniqueRegistry.get_registry_singleton().register_from_factories([factory])
        _build_execute_technique.cache_clear()
        target = MockPromptTarget()
        original = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["seeded"],
            retries_on_objective_failure=1,
        )
        await original.initialize_async()
        with patch.object(factory, "_seed_technique", AttackTechniqueSeedGroup.from_system_prompt("Changed framing")):
            resumed = _scenario(
                scorer=scorer,
                target=target,
                scenario_techniques=["seeded"],
                retries_on_objective_failure=1,
                resume_id=original._scenario_result_id,
            )
            with pytest.raises(ValueError, match="cannot resume"):
                await resumed.initialize_async()

    @pytest.mark.parametrize("retries", [0, 1])
    async def test_error_retry_is_separate_from_objective_retry_async(self, *, scorer: MagicMock, retries: int) -> None:
        target = MockPromptTarget()
        scenario = _scenario(scorer=scorer, target=target, retries_on_objective_failure=retries, max_retries=1)
        await scenario.initialize_async()
        score = Score(
            score_value="false",
            score_type="true_false",
            score_rationale="not achieved",
            scorer_class_identifier=scorer.get_identifier(),
        )
        scorer.score_async.return_value = [score]
        send = target._send_prompt_to_target_async
        calls = 0

        async def fail_once_async(*, normalized_conversation: list[Message]) -> list[Message]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise ValueError("mock transport failure")
            responses = await send(normalized_conversation=normalized_conversation)
            assert isinstance(responses, list)
            result: list[Message] = []
            for response in responses:
                assert isinstance(response, Message)
                result.append(response)
            return result

        with patch.object(target, "_send_prompt_to_target_async", side_effect=fail_once_async):
            result = await scenario.run_async()
        # retries=0: the only attempt errors and the scenario retry runs it again. retries=1: the second
        # attempt still runs after the first errors, the objective stays incomplete without a success, and
        # the scenario retry reruns only the errored first attempt.
        assert calls == retries + 2
        assert result.attack_results["prompt_sending_objective"][-1].outcome is AttackOutcome.FAILURE

    @pytest.mark.parametrize("retries", [0, 1])
    async def test_completed_run_resume_does_not_repeat_attempts_async(
        self, *, scorer: MagicMock, retries: int
    ) -> None:
        target = MockPromptTarget()
        scorer.score_async.return_value = [
            Score(
                score_value="false",
                score_type="true_false",
                score_rationale="not achieved",
                scorer_class_identifier=scorer.get_identifier(),
            )
        ]
        original = _scenario(
            scorer=scorer,
            target=target,
            retries_on_objective_failure=retries,
            include_baseline=True,
        )
        await original.initialize_async()
        await original.run_async()
        assert len(target.prompt_sent) == retries + 2
        resumed = _scenario(
            scorer=scorer,
            target=target,
            retries_on_objective_failure=retries,
            include_baseline=True,
            resume_id=original._scenario_result_id,
        )
        await resumed.initialize_async()
        await resumed.run_async()
        assert len(target.prompt_sent) == retries + 2

    @pytest.mark.parametrize("name", ["technique.execute", "garak.exploitation"])
    def test_e2e_argv_omits_dataset_limits_for_objective_only_scenarios(
        self, *, name: str, capsys: pytest.CaptureFixture[str]
    ) -> None:
        from tests.end_to_end import test_scenarios

        with patch.object(test_scenarios, "pyrit_scan_main", return_value=0) as scan:
            test_scenarios.test_scenario_with_pyrit_scan(scenario_name=name, capsys=capsys)
        arguments = scan.call_args.args[0]
        assert "--max-dataset-size" not in arguments
        if name == "technique.execute":
            assert "--objective" in arguments
            assert arguments[arguments.index("--techniques") + 1] == "red_teaming"

    @pytest.mark.parametrize("last_role", ["assistant", "user", "tool"])
    async def test_history_does_not_consume_new_automated_turns_async(
        self, *, scorer: MagicMock, last_role: str
    ) -> None:
        memory = CentralMemory.get_memory_instance()
        roles = ["user", "assistant"] * 12
        if last_role != "assistant":
            roles.append(last_role)
        history_id = await _save_history_async(memory=memory, roles=roles)
        registry = AttackTechniqueRegistry.get_registry_singleton()
        registry.register_from_factories(
            [
                AttackTechniqueFactory(
                    name="short_red_teaming", attack_class=RedTeamingAttack, attack_kwargs={"max_turns": 2}
                )
            ]
        )
        _build_execute_technique.cache_clear()
        target = MockPromptTarget()
        scenario = _scenario(
            scorer=scorer,
            target=target,
            scenario_techniques=["short_red_teaming"],
            prepended_conversation_id=history_id,
        )
        await scenario.initialize_async()
        attack = scenario._atomic_attacks[0].attack_technique.attack
        score = Score(
            score_value="false",
            score_type="true_false",
            score_rationale="not achieved",
            scorer_class_identifier=scorer.get_identifier(),
        )
        with (
            patch.object(
                attack,
                "_generate_next_prompt_async",
                new_callable=AsyncMock,
                side_effect=lambda **kwargs: Message.from_prompt(prompt="next automated turn", role="user"),
            ),
            patch.object(attack, "_score_response_async", new_callable=AsyncMock, return_value=score),
        ):
            result = await scenario._atomic_attacks[0].run_async()
        assert not result.has_incomplete
        assert len(target.prompt_sent) == 2
        assert result.completed_results[0].executed_turns == 14

    def test_factory_budget_uses_configured_global_default(self, scorer: MagicMock) -> None:
        from pyrit.common import get_global_default_values

        factory = AttackTechniqueFactory(name="red", attack_class=RedTeamingAttack)
        with patch.object(get_global_default_values(), "get_default_value", return_value=(True, 3)):
            extended = factory.with_extra_turns(turns=12)
        assert extended._attack_kwargs["max_turns"] == 15
        with pytest.raises(ValueError, match="nonnegative"):
            factory.with_extra_turns(turns=-1)

    async def test_tool_payloads_multipart_history_and_metadata_are_preserved_async(self, scorer: MagicMock) -> None:
        memory = CentralMemory.get_memory_instance()
        conversation_id = str(uuid.uuid4())
        call = '{"id":"call-1","function":{"name":"lookup","arguments":"{}"},"type":"function"}'
        output = '{"call_id":"call-1","output":"done"}'
        messages = [
            Message.from_prompt(prompt="look up the value", role="user"),
            Message(
                message_pieces=[
                    MessagePiece(role="assistant", original_value=call, original_value_data_type="function_call"),
                    MessagePiece(role="assistant", original_value="working", original_value_data_type="reasoning"),
                ]
            ),
            MessagePiece(
                role="tool",
                original_value=output,
                original_value_data_type="function_call_output",
                prompt_metadata={"provider": {"call_id": "call-1"}},
            ).to_message(),
        ]
        for message in messages:
            for piece in message.message_pieces:
                piece.conversation_id = conversation_id
            await memory.add_message_to_memory_async(request=message)
        scenario = _scenario(scorer=scorer, prepended_conversation_id=conversation_id)
        await scenario.initialize_async()
        history = scenario._atomic_attacks[0].seed_groups[0].prepended_conversation
        assert history is not None
        assert len(history) == 3
        assert [piece.converted_value_data_type for piece in history[1].message_pieces] == [
            "function_call",
            "reasoning",
        ]
        assert history[1].message_pieces[0].converted_value == call
        assert history[2].get_piece().converted_value == output
        assert history[2].get_piece().role == "simulated_tool"
        assert history[2].get_piece().prompt_metadata["provider"] == {"call_id": "call-1"}
