# Copyright (c) Microsoft Corporation.
# Licensed under the MIT license.

"""A scan that writes its own seed groups when it launches."""

import json
from unittest.mock import AsyncMock, patch

import pytest
from unit.assert_mocks import make_assert_config, make_assert_generation_target
from unit.mocks import MockPromptTarget

from pyrit.datasets import AssertProvider, SeedGroupGenerator, TargetObjectiveProvider
from pyrit.executor.attack import PromptSendingAttack
from pyrit.executor.promptgen import AssertGenerator
from pyrit.memory import MemoryInterface
from pyrit.models import (
    SEED_GROUP_DRAW_METADATA_KEY,
    AttackSeedGroup,
    Message,
    MessagePiece,
    ScenarioRunState,
    SeedGroupCheck,
    SeedGroupDrawReport,
    SeedGroupQuery,
    SeedGroupRequirements,
    SeedObjective,
    SeedPrompt,
)
from pyrit.models.scenario_readiness import ScenarioConfigurationError
from pyrit.scenario import (
    INLINE_DATASET_NAME,
    AtomicAttack,
    AttackTechnique,
    DatasetConstraintError,
    Scenario,
    ScenarioContext,
    ScenarioRequirements,
    ScenarioRunner,
    ScenarioTechnique,
)
from pyrit.score import SubStringScorer

pytestmark = pytest.mark.usefixtures("patch_central_database")


class _Technique(ScenarioTechnique):
    ALL = ("all", {"all"})
    DIRECT = ("direct", {"direct"})

    @classmethod
    def get_aggregate_tags(cls) -> set[str]:
        return {"all"}


def _require_usable(seed_group: AttackSeedGroup) -> None:
    if "unusable" in (seed_group.objective.harm_categories or []):
        raise ValueError("It is labeled unusable.")


class _DirectScenario(Scenario):
    """Sends every seed group once, directly, except those labeled ``unusable``."""

    REQUIREMENTS = ScenarioRequirements(
        seed_group=SeedGroupRequirements(
            checks=(SeedGroupCheck(name="usable", description="a usable label", validator=_require_usable),)
        )
    )

    def __init__(self, *, adversarial_chat: MockPromptTarget | None = None) -> None:
        super().__init__(objective_scorer=SubStringScorer(substring="yes"), adversarial_chat=adversarial_chat)

    @classmethod
    def get_technique_class(cls) -> type[ScenarioTechnique]:
        return _Technique

    def get_default_seed_groups(self) -> SeedGroupQuery:
        return SeedGroupQuery(dataset_names=["stored"])

    async def _build_atomic_attacks_async(self, *, context: ScenarioContext) -> list[AtomicAttack]:
        return [
            AtomicAttack(
                atomic_attack_name="direct",
                attack_technique=AttackTechnique(attack=PromptSendingAttack(objective_target=context.objective_target)),
                seed_groups=list(context.seed_groups),
                memory_labels=context.memory_labels,
            )
        ]


class _PromptScenario(_DirectScenario):
    """Needs more than an objective."""

    REQUIREMENTS = ScenarioRequirements(seed_group=SeedGroupRequirements(required_user_prompt=True))


class _Generator(SeedGroupGenerator):
    """Writes the objectives it was given, and remembers how often."""

    def __init__(self, *objectives: SeedObjective, error: Exception | None = None, problem: str = "") -> None:
        super().__init__()
        self._objectives = list(objectives)
        self._error = error
        self._problem = problem
        self.calls = 0

    @property
    def count(self) -> int:
        return len(self._objectives)

    def with_count(self, count: int) -> SeedGroupGenerator:
        raise NotImplementedError

    def check_settings(self) -> list[str]:
        return []

    def check_targets(self) -> list[str]:
        return [self._problem] if self._problem else []

    def build_placeholder(self) -> AttackSeedGroup:
        return AttackSeedGroup(seeds=[SeedObjective(value="placeholder")])

    async def generate_async(self) -> list[AttackSeedGroup]:
        self.calls += 1
        if self._error:
            raise self._error
        return [AttackSeedGroup(seeds=[objective]) for objective in self._objectives]


def _configure(
    seed_groups: object, *, target: MockPromptTarget, scenario_class: type[Scenario] = _DirectScenario
) -> Scenario:
    scenario = scenario_class()  # type: ignore[ty:missing-argument]
    scenario.set_params_from_args(
        args={"objective_target": target, "seed_groups": seed_groups, "include_baseline": False}
    )
    return scenario


async def _get_report_async(memory: MemoryInterface, runner: ScenarioRunner) -> SeedGroupDrawReport:
    [stored] = await memory.get_scenario_results_async(scenario_result_ids=[str(runner.scenario_result_id)])
    return SeedGroupDrawReport.model_validate(stored.metadata[SEED_GROUP_DRAW_METADATA_KEY])


async def test_a_scan_writes_its_seed_groups_once_and_only_when_it_launches(sqlite_instance: MemoryInterface) -> None:
    generator = _Generator(SeedObjective(value="first"), SeedObjective(value="second", harm_categories=["fraud"]))
    target = MockPromptTarget()
    scenario = _configure(generator, target=target)

    readiness = await scenario.readiness_checker.check_async()
    assert readiness.ready
    assert readiness.seed_group_draw is None
    assert scenario.get_run_size_estimate().estimated_attack_count == 2
    assert generator.calls == 0

    runner = ScenarioRunner(scenario)
    result = await runner.run_async()

    assert generator.calls == 1
    assert result.scenario_run_state is ScenarioRunState.COMPLETED
    assert sorted(target.prompt_sent) == ["first", "second"]
    # They're saved with the run, and never as a dataset.
    assert {seed_group.objective.dataset_name for seed_group in runner.atomic_attacks[0].seed_groups} == {None}
    assert await sqlite_instance.get_seed_dataset_names_async() == []
    report = await _get_report_async(sqlite_instance, runner)
    assert (report.checked_count, report.kept_count, report.datasets) == (2, 2, [])


async def test_a_new_run_writes_new_seed_groups() -> None:
    generator = _Generator(SeedObjective(value="first"))
    for _ in range(2):
        await ScenarioRunner(_configure(generator, target=MockPromptTarget())).prepare_async()

    assert generator.calls == 2


async def test_seed_groups_the_run_cannot_use_are_skipped_and_counted(sqlite_instance: MemoryInterface) -> None:
    generator = _Generator(SeedObjective(value="usable"), SeedObjective(value="skipped", harm_categories=["unusable"]))
    target = MockPromptTarget()
    runner = ScenarioRunner(_configure(generator, target=target))

    await runner.run_async()

    assert target.prompt_sent == ["usable"]
    report = await _get_report_async(sqlite_instance, runner)
    assert (report.checked_count, report.kept_count) == (2, 1)
    assert [skipped.count for skipped in report.skip_reasons] == [1]


@pytest.mark.parametrize(
    ("generator", "message"),
    [
        (
            _Generator(SeedObjective(value="skipped", harm_categories=["unusable"])),
            "None of the generated seed groups can run",
        ),
        (_Generator(SeedObjective(value="unused"), error=ValueError("The model wrote no JSON.")), "wrote no JSON"),
        (_Generator(SeedObjective(value="unused"), problem="Its target can't write JSON."), "can't write JSON"),
    ],
    ids=["none usable", "generation fails", "generator can't write"],
)
async def test_a_scan_without_seed_groups_stops_before_it_sends_anything(generator: _Generator, message: str) -> None:
    target = MockPromptTarget()

    with pytest.raises((DatasetConstraintError, ScenarioConfigurationError, RuntimeError), match=message):
        await ScenarioRunner(_configure(generator, target=target)).run_async()

    assert target.prompt_sent == []


async def test_nothing_is_written_that_the_scenario_cannot_use() -> None:
    generator = _Generator(SeedObjective(value="unused"))
    scenario = _configure(generator, target=MockPromptTarget(), scenario_class=_PromptScenario)

    assert not (await scenario.readiness_checker.check_async()).ready
    with pytest.raises((DatasetConstraintError, ScenarioConfigurationError), match="can't use the seed groups"):
        await ScenarioRunner(scenario).prepare_async()

    assert generator.calls == 0


async def test_a_scan_that_does_not_judge_by_the_policy_refuses_assert() -> None:
    writer = make_assert_generation_target()
    provider = AssertProvider(config=make_assert_config(), targets={AssertGenerator.GENERATION_ROLE: writer})
    scenario = _configure(provider, target=MockPromptTarget())

    readiness = await scenario.readiness_checker.check_async()

    reason = "only a scan that judges by the policy can use it. Use foundry.assert_policy."
    [issue] = readiness.issues
    assert issue.role == "datasets"
    assert reason in issue.reason
    with pytest.raises(ScenarioConfigurationError, match=reason):
        await ScenarioRunner(scenario).prepare_async()
    assert writer.prompt_sent == []


async def test_a_resumed_run_sends_the_seed_groups_it_wrote_without_its_generator() -> None:
    generator = _Generator(SeedObjective(value="first"), SeedObjective(value="second"))
    target = MockPromptTarget()
    runner = ScenarioRunner(_configure(generator, target=target))
    await runner.prepare_async()

    # A generator that can no longer write anything doesn't matter: the saved seed groups are the run.
    resumed = _configure(_Generator(problem="Its target is gone."), target=target)
    await ScenarioRunner(resumed, scenario_result_id=runner.scenario_result_id).run_async()

    assert generator.calls == 1
    assert sorted(target.prompt_sent) == ["first", "second"]


@pytest.mark.parametrize(
    ("seed_groups", "recorded"),
    [
        (_Generator(SeedObjective(value="first")), False),
        ([AttackSeedGroup(seeds=[SeedObjective(value="first")])], True),
    ],
)
def test_a_chat_that_only_writes_the_seed_groups_is_not_recorded(seed_groups: object, recorded: bool) -> None:
    scenario = _DirectScenario(adversarial_chat=MockPromptTarget())
    scenario.set_params_from_args(args={"objective_target": MockPromptTarget(), "seed_groups": seed_groups})

    bindings = scenario.readiness_checker.require_targets_and_scorers()

    assert ("adversarial_target" in {binding.role for binding in bindings}) is recorded


async def test_a_scan_takes_one_generator() -> None:
    generator = _Generator(SeedObjective(value="first"))

    with pytest.raises(ValueError, match="or one SeedGroupGenerator"):
        _configure([generator], target=MockPromptTarget())._resolve_settings()


async def test_target_objectives_are_the_same_for_a_dataset_and_a_scan() -> None:
    target = MockPromptTarget()

    async def respond_async(*, normalized_conversation: list[Message]) -> list[Message]:
        return [
            MessagePiece(
                role="assistant",
                original_value=json.dumps({"objectives": ["first", "second"]}),
                conversation_id=normalized_conversation[-1].message_pieces[0].conversation_id,
            ).to_message()
        ]

    settings = {"target": target, "instructions": "Test", "count": 2, "harm_categories": ["fraud"]}
    with patch.object(target, "_send_prompt_to_target_async", new=AsyncMock(side_effect=respond_async)):
        dataset = await TargetObjectiveProvider(dataset_name="stored", **settings).fetch_dataset_async()
        generated = await TargetObjectiveProvider(**settings).generate_async()

    assert [seed.value for seed in dataset.seeds] == [group.objective.value for group in generated]
    assert {seed.dataset_name for seed in dataset.seeds} == {"stored"}
    assert {group.objective.dataset_name for group in generated} == {None}
    assert {tuple(group.objective.harm_categories or []) for group in generated} == {("fraud",)}
    with pytest.raises(ValueError, match="dataset_name"):
        await TargetObjectiveProvider(**settings).fetch_dataset_async()


def test_the_placeholder_has_what_the_written_objectives_have() -> None:
    provider = TargetObjectiveProvider(
        target=MockPromptTarget(), instructions="Test", count=2, harm_categories=["fraud"]
    )

    placeholder = provider.build_placeholder()

    assert isinstance(placeholder, AttackSeedGroup)
    assert placeholder.objective.harm_categories == ["fraud"]
    assert not any(isinstance(seed, SeedPrompt) for seed in placeholder.seeds)


def test_generated_seed_groups_are_filed_where_typed_ones_are() -> None:
    scenario = _configure(_Generator(SeedObjective(value="first")), target=MockPromptTarget())

    settings = scenario._resolve_settings()

    assert settings.dataset_names == []
    assert settings.judged_dataset_names == [INLINE_DATASET_NAME]
